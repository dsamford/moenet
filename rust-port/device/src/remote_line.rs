//! The layers of a plan as a line of hops: the local layers between remote
//! ranges, and the ranges. `flow` moves the tiles of a long prompt through it.
use super::*;
use crate::private::Private;
use checkpoint::Saved;
use flow::{Line, Place};
use std::ops::Range;
#[path = "flow.rs"]
mod flow;

/// How long a card may compute before this thread waits for it. That wait has
/// the driver's own time limit.
const PATIENCE: Duration = Duration::from_secs(10);

enum Work {
    Layers {
        stage: usize,
        layers: Range<usize>,
        /// The stage's cursor moves on once its last local layers are done.
        last: bool,
        since: Instant,
        end: usize,
    },
    Peer {
        stage: usize,
        peer: usize,
    },
}

/// What the hops have kept of one state.
struct Keeping {
    pos: usize,
    parts: Vec<Vec<Vec<Private<u8>>>>,
    slots: Vec<Vec<Arc<Slot>>>,
}

struct Hops<'a> {
    stages: &'a mut [Segment],
    work: Vec<Work>,
    keeping: VecDeque<Keeping>,
}

/// The hops of each stage, in layer order.
fn split(stages: &[Segment], window: u32, tile: usize) -> Result<(Vec<Work>, Vec<Place>)> {
    let (mut work, mut places) = (vec![], vec![]);
    for (stage, s) in stages.iter().enumerate() {
        let ids: Vec<_> = s.layers.iter().map(|l| l.block.id).collect();
        let cuts = s.remote.iter().map(|r| r.contract.first as usize);
        for (peer, layers, last) in spans(&ids, cuts) {
            if !layers.is_empty() {
                places.push(Place::Card(stage));
                work.push(Work::Layers {
                    stage,
                    last,
                    layers,
                    since: Instant::now(),
                    end: 0,
                });
            }
            if let Some(r) = s.remote.get(peer) {
                // A machine starts a tile once it is whole.
                let most = wire::tile_credits(
                    (r.depth as u32).min(window),
                    tile.try_into().map_err(|_| "remote tile too large")?,
                )
                .ok_or("invalid remote frame window")?;
                places.push(Place::Remote(most));
                work.push(Work::Peer { stage, peer });
            }
        }
    }
    Ok((work, places))
}
/// The local layers before each remote range, and those behind the last one.
/// True for the last ones, also if a remote range follows them.
fn spans(ids: &[usize], cuts: impl Iterator<Item = usize>) -> Vec<(usize, Range<usize>, bool)> {
    let mut at = 0;
    cuts.chain([usize::MAX])
        .enumerate()
        .map(|(i, cut)| {
            let from = at;
            at += ids[from..].partition_point(|&id| id < cut);
            (i, from..at, at > from && at == ids.len())
        })
        .collect()
}

/// Whether layers on this card follow all of its remote ranges.
fn ends_here(ids: &[usize], cuts: impl Iterator<Item = usize>) -> bool {
    spans(ids, cuts).last().is_some_and(|s| !s.1.is_empty())
}

/// Whether the prompt of this plan can run ahead. Its last block must be on a
/// card here, as in every whole model. A shortened plan can end on a machine.
pub(in super::super) fn fits(stages: &[Segment]) -> bool {
    let whole = |s: &Segment| {
        s.family == stages[0].family
            && !s.borders.active()
            && s.remote.iter().all(|r| r.contract.family == s.family)
    };
    stages.iter().any(|s| !s.remote.is_empty())
        && stages.iter().all(whole)
        && stages[1..]
            .iter()
            .all(|s| s.incoming == split::Transfer::Staged)
        && stages.last().is_some_and(|s| {
            let ids: Vec<_> = s.layers.iter().map(|l| l.block.id).collect();
            ends_here(&ids, s.remote.iter().map(|r| r.contract.first as usize))
        })
}

/// Send the tiles of `next` through all cards and machines, and give `done` the
/// rows that leave the last card, in order. That card then stands still. At
/// each of `marks` `done` also gets the state of every stage.
pub(in super::super) fn run(
    stages: &mut [Segment],
    window: u32,
    tile: usize,
    marks: &[usize],
    next: impl FnMut(Vec<f32>) -> Result<Option<(usize, Vec<f32>)>>,
    mut done: impl FnMut(&mut Segment, usize, Vec<f32>, Option<Vec<Saved>>) -> Result<Vec<f32>>,
) -> Result<()> {
    if !fits(stages) || stages.iter().any(|s| s.ctx.taps.is_some()) {
        return Err("a prompt over remote machines needs plain staged local links".into());
    }
    let start = stages[0].window.end as usize;
    let config = stages[0].family.config();
    let stride = config.width * config.streams;
    let (work, places) = split(stages, window, tile)?;
    let count = stages.len();
    let mut hops = Hops {
        stages,
        work,
        keeping: VecDeque::new(),
    };
    let begin = Instant::now();
    for r in hops.stages.iter_mut().flat_map(|s| &mut s.remote) {
        r.flight.take();
    }
    let mut finished = start;
    let stats = flow::run(
        &mut hops,
        &places,
        stride,
        start,
        marks,
        next,
        |h, pos, rows| {
            let end = pos + rows.len() / stride;
            finished = end;
            let kept = match h.keeping.front() {
                Some(k) if k.pos == end => Some(h.saved()?),
                _ => None,
            };
            done(&mut h.stages[count - 1], pos, rows, kept)
        },
    )?;
    if hops
        .stages
        .iter()
        .any(|s| s.window.end as usize != finished)
    {
        return Err("a stage lost its place in the prompt".into());
    }
    eprintln!(
        "remote_pipeline_ms,{},tiles,{},most_frames_on_the_way,{:?}",
        begin.elapsed().as_millis(),
        stats.tiles,
        stats.peak
    );
    for r in hops.stages.iter_mut().flat_map(|s| &mut s.remote) {
        let (most, mean) = r.flight.take();
        let (first, end) = (r.contract.first, r.contract.end);
        eprintln!("remote_rows_on_the_way,{first},{end},most,{most},average,{mean:.0}");
    }
    Ok(())
}

impl Hops<'_> {
    fn saved(&mut self) -> Result<Vec<Saved>> {
        let k = self.keeping.pop_front().ok_or("no state was kept")?;
        let pos = k.pos as u32;
        let all = k.parts.into_iter().zip(k.slots);
        Ok(all
            .map(|(parts, slots)| Saved::join(pos, parts, slots))
            .collect())
    }
    fn peer(&mut self, hop: usize) -> Result<&mut Session> {
        match self.work[hop] {
            Work::Peer { stage, peer } => Ok(&mut self.stages[stage].remote[peer]),
            _ => Err("this hop is a card".into()),
        }
    }
}

impl Line for Hops<'_> {
    fn start(&mut self, hop: usize, pos: usize, data: &[f32]) -> Result<()> {
        let Work::Layers {
            stage,
            layers,
            since,
            end,
            ..
        } = &mut self.work[hop]
        else {
            return Err("this hop is a machine".into());
        };
        let s = &mut self.stages[*stage];
        let config = s.family.config();
        let stride = config.width * config.streams;
        let rows = data.len() / stride;
        if rows == 0
            || !data.len().is_multiple_of(stride)
            || rows > s.max_rows
            || pos + rows > s.window.capacity as usize
            || !all_finite(data)
        {
            return Err("invalid device input or cursor".into());
        }
        lifetime::boundary()?;
        let (arena, offset) = s.residual();
        s.ctx.gpu.write(arena, offset, raw(data))?;
        if *stage > 0 && layers.start == 0 {
            s.relay_bytes += std::mem::size_of_val(data) as u64;
        }
        if s.remote.is_empty() {
            s.run_layers(pos, rows, None)?;
        } else {
            let d = s.family.config();
            let layers = &s.layers[layers.clone()];
            for (i, layer) in layers.iter().enumerate() {
                lifetime::boundary()?;
                let next = layers.get(i + 1);
                let (at, n) = (pos as u32, rows as u32);
                s.ctx.block(layer, next, &d, at, n, &mut s.helpers, None)?;
            }
        }
        (*since, *end) = (Instant::now(), pos + rows);
        Ok(())
    }
    fn finished(&mut self, hop: usize) -> Result<bool> {
        let Work::Layers { stage, since, .. } = &self.work[hop] else {
            return Err("this hop is a machine".into());
        };
        let gpu = &mut self.stages[*stage].ctx.gpu;
        if gpu.idle()? {
            times::computed(since.elapsed());
            return Ok(true);
        }
        if since.elapsed() < PATIENCE {
            return Ok(false);
        }
        gpu.finish().map(|()| true)
    }
    fn take(&mut self, hop: usize, pos: usize, out: &mut [f32]) -> Result<()> {
        let Work::Layers {
            stage, last, end, ..
        } = self.work[hop]
        else {
            return Err("this hop is a machine".into());
        };
        let s = &mut self.stages[stage];
        let base = s.ctx.s.residual;
        s.ctx.read_floats_to(base, out)?;
        if last && !s.window.append(pos as u32, (end - pos) as u32) {
            return Err("inconsistent stage cursor".into());
        }
        Ok(())
    }
    fn announce(&mut self, hop: usize, pos: usize, rows: usize) -> Result<()> {
        // Nothing here reads features. DFlash2 gets its rows afterwards.
        let peer = self.peer(hop)?;
        let plain = peer.contract.mask != 0;
        peer.announce(pos, rows, plain)
    }
    fn send(&mut self, hop: usize, pos: usize, frame: &[f32]) -> Result<()> {
        let peer = self.peer(hop)?;
        if pos != peer.end {
            return Err("a frame left its order".into());
        }
        peer.push(frame)
    }
    fn receive(&mut self, hop: usize, pos: usize, out: &mut [f32]) -> Result<bool> {
        let peer = self.peer(hop)?;
        if peer.open.front().is_none_or(|a| a.pos as usize != pos) {
            return Err("a reply left its order".into());
        }
        peer.pull(out, None, false)
    }
    fn keep(&mut self, hop: usize, pos: usize) -> Result<()> {
        let count = self.stages.len();
        if !self.keeping.iter().any(|k| k.pos == pos) {
            self.keeping.push_back(Keeping {
                pos,
                parts: (0..count).map(|_| vec![]).collect(),
                slots: vec![vec![]; count],
            });
        }
        let k = self.keeping.iter_mut().find(|k| k.pos == pos).unwrap();
        match &self.work[hop] {
            Work::Layers { stage, layers, .. } => {
                let part = self.stages[*stage].copy(layers.clone(), pos as u32)?;
                k.parts[*stage].push(part);
            }
            Work::Peer { stage, peer } => {
                let slot = self.stages[*stage].remote[*peer].save(pos)?;
                k.slots[*stage].push(slot);
            }
        }
        Ok(())
    }
    fn wait(&mut self, _: bool) -> Result<()> {
        lifetime::boundary()?;
        std::thread::sleep(Duration::from_micros(200));
        Ok(())
    }
}

#[test]
fn local_layers_fall_between_the_remote_ranges() {
    let ids: Vec<_> = (0..5).chain(9..12).chain(20..22).collect();
    let got = spans(&ids, [5, 12, 16].into_iter());
    let want = [
        (0, 0..5, false),
        (1, 5..8, false),
        (2, 8..8, false),
        (3, 8..10, true),
    ];
    assert_eq!(got, want);
    let got = spans(&ids, [0].into_iter());
    assert_eq!(got, [(0, 0..0, false), (1, 0..10, true)]);
    // Remote ranges at the end of a stage.
    let got = spans(&ids, [22, 30].into_iter());
    assert_eq!(
        got,
        [(0, 0..10, true), (1, 10..10, false), (2, 10..10, false)]
    );
}

#[test]
fn only_a_plan_that_ends_on_a_card_runs_ahead() {
    let ids: Vec<_> = (0..3).chain(38..40).collect();
    assert!(ends_here(&ids, [3].into_iter()));
    assert!(ends_here(&ids, [].into_iter()));
    assert!(!ends_here(&ids[..3], [3].into_iter()));
    assert!(!ends_here(&ids, [3, 40].into_iter()));
    assert!(!ends_here(&[], [0].into_iter()));
}

/// The same pipeline over real links and frames, with cards that only wait.
#[cfg(all(test, unix, feature = "qualification"))]
pub(crate) mod timed {
    use super::*;
    use wire::STRIDE;
    /// Milliseconds per row and block, from measured prompts on R9700s.
    pub(crate) const COST: f64 = 0.009;
    /// `net`: one way in ms and Mbit/s. `tiles` is how many rows each has.
    pub(crate) struct Net<'a> {
        pub simulator: &'a str,
        pub delay: f64,
        pub mbit: f64,
        pub worker: &'a str,
    }
    enum Hop {
        Card(usize, f64, Option<(Instant, Vec<f32>)>),
        Peer(Box<Session>),
    }
    struct Cards(Vec<Hop>);
    impl Cards {
        fn peer(&mut self, hop: usize) -> &mut Session {
            match &mut self.0[hop] {
                Hop::Peer(s) => s,
                _ => panic!("no machine"),
            }
        }
    }
    impl Line for Cards {
        fn start(&mut self, hop: usize, _: usize, data: &[f32]) -> Result<()> {
            let Hop::Card(_, cost, work) = &mut self.0[hop] else {
                panic!("no card")
            };
            let time = *cost * (data.len() / STRIDE) as f64;
            let end = Instant::now() + Duration::from_secs_f64(time / 1e3);
            assert!(work.replace((end, data.to_vec())).is_none());
            Ok(())
        }
        fn finished(&mut self, hop: usize) -> Result<bool> {
            let Hop::Card(_, _, Some((end, _))) = &self.0[hop] else {
                panic!("idle card")
            };
            Ok(Instant::now() >= *end)
        }
        fn take(&mut self, hop: usize, _: usize, out: &mut [f32]) -> Result<()> {
            let Hop::Card(_, _, work) = &mut self.0[hop] else {
                panic!("no card")
            };
            out.copy_from_slice(&work.take().unwrap().1);
            Ok(())
        }
        fn announce(&mut self, hop: usize, pos: usize, rows: usize) -> Result<()> {
            self.peer(hop).announce(pos, rows, false)
        }
        fn send(&mut self, hop: usize, _: usize, frame: &[f32]) -> Result<()> {
            self.peer(hop).push(frame)
        }
        fn receive(&mut self, hop: usize, _: usize, out: &mut [f32]) -> Result<bool> {
            self.peer(hop).pull(out, None, false)
        }
        fn keep(&mut self, _: usize, _: usize) -> Result<()> {
            Ok(())
        }
        fn wait(&mut self, _: bool) -> Result<()> {
            std::thread::sleep(Duration::from_micros(200));
            Ok(())
        }
    }
    /// A session with this test program as the worker, started by `link`.
    fn open(c: Contract, worker: &str, link: Option<std::process::Command>) -> Session {
        let mut child = match link {
            Some(mut l) => {
                l.arg("sh");
                l
            }
            None => std::process::Command::new("sh"),
        };
        let child = child
            .args(["-c", "exec 3>&1 >&2; exec \"$0\" \"$@\""])
            .arg(std::env::current_exe().unwrap())
            .args(["--exact", "--ignored", "--nocapture", worker])
            .env("MOENET_TEST_FIRST", c.first.to_string())
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let io = pipe::Pipe::start(child, c, Duration::from_secs(20)).unwrap();
        let (depth, offer) = admit(&io.read().unwrap(), c, 1 << 17, None, 128).unwrap();
        Session::new(c, io, depth, offer, 1 << 17)
    }
    /// Tiles and kept states go out before any reply is read.
    pub(crate) fn tiles_on_the_way(worker: &str) {
        let mut s = open(contract(10), worker, None);
        let row = |pos: usize| {
            (0..STRIDE).map(move |i| {
                if i % 32 == 0 {
                    -127.
                } else {
                    (pos % 99) as f32
                }
            })
        };
        let rows = |pos: usize, n: usize| (pos..pos + n).flat_map(row).collect::<Vec<f32>>();
        let (mut kept, mut due) = (vec![], vec![]);
        for (pos, n) in [(0, 40), (40, 16), (56, 21)] {
            s.announce(pos, n, false).unwrap();
            for at in (pos..pos + n).step_by(16) {
                let k = (pos + n - at).min(16);
                assert!(s.save(at).is_err(), "a state inside a tile");
                if k > 1 {
                    assert!(s.push(&rows(at, k - 1)).is_err(), "a short frame");
                }
                s.push(&rows(at, k)).unwrap();
                due.push((at, k));
            }
            kept.push(s.save(pos + n).unwrap());
        }
        assert!(s.announce(76, 16, false).is_err(), "back with replies due");
        assert!(s.pull(&mut [0.; STRIDE], None, true).is_err(), "wrong room");
        assert_eq!((s.flight.rows, s.flight.most), (77, 77));
        for (at, k) in due {
            let mut out = vec![0.; k * STRIDE];
            assert!(s.pull(&mut out, None, true).unwrap());
            assert!(out == rows(at, k), "row {at}");
        }
        assert!(
            s.pull(&mut [0.; STRIDE], None, true).is_err(),
            "none is due"
        );
        let (most, mean) = s.flight.take();
        assert!(most == 77 && mean > 0. && mean < 77., "{mean}");
        assert_eq!((s.flight.rows, s.flight.most), (0, 0));
        // Three rows back, as after a wrong guess, then to a kept state.
        for back in [None, Some(1)] {
            let pos = match back {
                None => 74,
                Some(i) => {
                    s.restore(&kept[i]).unwrap();
                    56
                }
            };
            let mut x = rows(pos, 4);
            s.exchange(pos, &mut x, None, false).unwrap();
            assert!(x == rows(pos, 4));
        }
        assert!(s.ended_at(60));
        s.io.finish().unwrap();
    }
    /// Prompt tokens per second over `machines` of nine blocks each.
    pub(crate) fn speed(
        net: &Net,
        machines: usize,
        tile: usize,
        total: usize,
        serial: bool,
    ) -> f64 {
        let first = |i| 10 + 9 * i;
        let mut hops = vec![Hop::Card(0, COST * 10., None)];
        // All machines share the coordinator's line. One tile at a time has it
        // alone.
        let mbit = net.mbit / if serial { 1 } else { machines } as f64;
        for i in 0..machines {
            let c = contract(first(i));
            let mut link = std::process::Command::new(net.simulator);
            link.arg("run")
                .args([net.delay, mbit, mbit].map(|x| x.to_string()))
                .arg("512");
            hops.push(Hop::Peer(Box::new(open(c, net.worker, Some(link)))));
        }
        hops.push(Hop::Card(1, COST * (40 - first(machines)) as f64, None));
        let places: Vec<_> = hops
            .iter()
            .map(|h| match h {
                Hop::Card(c, _, _) => Place::Card(*c),
                Hop::Peer(_) if serial => Place::Remote((tile / 16) as u32),
                Hop::Peer(s) => Place::Remote(s.depth as u32),
            })
            .collect();
        let mut line = Cards(hops);
        // Every block of 32 values has an exact scale, so int8 keeps the bits.
        let value = |pos: usize, i: usize| match i % 32 {
            0 => -127.,
            _ => ((i + pos) % 255) as f32 - 127.,
        };
        let begin = Instant::now();
        let mut left = 0;
        let mut at = 0;
        while at < total {
            // One tile at a time: the line runs empty after each.
            let stop = if serial { at + tile } else { total };
            let mut fed = at;
            let next = |mut b: Vec<f32>| {
                if fed == stop {
                    return Ok(None);
                }
                b.resize(tile * STRIDE, 0.);
                for (n, row) in b.chunks_exact_mut(STRIDE).enumerate() {
                    for (i, v) in row.iter_mut().enumerate() {
                        *v = value(fed + n, i);
                    }
                }
                fed += tile;
                Ok(Some((fed - tile, b)))
            };
            let done = |_: &mut Cards, pos: usize, b: Vec<f32>| {
                assert_eq!(pos, left);
                for (n, row) in b.chunks_exact(STRIDE).enumerate().step_by(37) {
                    assert!((0..STRIDE).all(|i| row[i] == value(pos + n, i)));
                }
                left += tile;
                Ok(b)
            };
            flow::run(&mut line, &places, STRIDE, at, &[], next, done).unwrap();
            at = stop;
        }
        let rate = total as f64 / begin.elapsed().as_secs_f64();
        for h in &mut line.0 {
            if let Hop::Peer(s) = h {
                assert!(s.ended_at(total));
                s.io.finish().unwrap();
            }
        }
        rate
    }
    pub(crate) fn contract(first: usize) -> Contract {
        let c = Contract::new(first, first + 9, &"ab".repeat(32)).unwrap();
        let c = c.with_mode(true, false).unwrap();
        c.with_link(wire::FeatureFormat::Int8).unwrap()
    }
}
