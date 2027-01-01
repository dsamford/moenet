use super::*;
use std::collections::BTreeMap;

/// Small deterministic generator, so a failing case can be repeated.
struct Dice(u64);
impl Dice {
    fn roll(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

const STRIDE: usize = 3;

/// A hop whose output depends on every row it has seen, in order.
#[derive(Clone, Default)]
struct State {
    sum: u32,
    end: usize,
}
impl State {
    fn compute(&mut self, hop: usize, pos: usize, data: &mut [f32]) {
        assert_eq!(pos, self.end, "hop {hop} got a position twice or too early");
        for row in data.chunks_exact_mut(STRIDE) {
            for v in row {
                self.sum = (self.sum * 31 + *v as u32 + hop as u32) % 65_521;
                *v = self.sum as f32;
            }
            self.end += 1;
        }
    }
}

/// Ready at, position, rows.
type Work = (u64, usize, Vec<f32>);

#[derive(Default)]
struct Machine {
    rows: usize,
    first: usize,
    got: Vec<f32>,
    replies: VecDeque<Work>,
    free: u64,
}

type Kept = BTreeMap<usize, Vec<Option<u32>>>;
type Output = Vec<(usize, Vec<f32>)>;

/// Cards and machines in simulated time.
struct Fake {
    now: u64,
    dice: Dice,
    slow: u64,
    /// Time on the way to a machine and back.
    lag: u64,
    states: Vec<State>,
    cards: Vec<Option<Work>>,
    machines: Vec<Machine>,
    kept: Kept,
    calls: u64,
    fail: u64,
    away: Vec<u32>,
    most: Vec<u32>,
}
impl Fake {
    fn new(hops: usize, seed: u64, slow: u64, fail: u64) -> Self {
        Self {
            now: 0,
            dice: Dice(seed * 2 + 1),
            slow,
            lag: 0,
            states: vec![State::default(); hops],
            cards: vec![None; hops],
            machines: (0..hops).map(|_| Machine::default()).collect(),
            kept: BTreeMap::new(),
            calls: 0,
            fail,
            away: vec![0; hops],
            most: vec![0; hops],
        }
    }
    fn call(&mut self) -> Result<()> {
        self.calls += 1;
        if self.calls == self.fail {
            return Err("planted failure".into());
        }
        Ok(())
    }
}
impl Line for Fake {
    fn start(&mut self, hop: usize, pos: usize, data: &[f32]) -> Result<()> {
        self.call()?;
        assert!(self.cards[hop].is_none());
        let mut data = data.to_vec();
        self.states[hop].compute(hop, pos, &mut data);
        let end = self.now + 1 + self.dice.roll(self.slow);
        self.cards[hop] = Some((end, pos, data));
        Ok(())
    }
    fn finished(&mut self, hop: usize) -> Result<bool> {
        Ok(self.cards[hop].as_ref().unwrap().0 <= self.now)
    }
    fn take(&mut self, hop: usize, pos: usize, out: &mut [f32]) -> Result<()> {
        self.call()?;
        let (end, at, data) = self.cards[hop].take().unwrap();
        assert!(end <= self.now && at == pos);
        out.copy_from_slice(&data);
        Ok(())
    }
    fn announce(&mut self, hop: usize, pos: usize, rows: usize) -> Result<()> {
        self.call()?;
        let m = &mut self.machines[hop];
        assert!(m.got.is_empty(), "the tile before is not complete");
        (m.first, m.rows) = (pos, rows);
        Ok(())
    }
    fn send(&mut self, hop: usize, pos: usize, frame: &[f32]) -> Result<()> {
        self.call()?;
        self.away[hop] += 1;
        self.most[hop] = self.most[hop].max(self.away[hop]);
        let late = 1 + self.dice.roll(self.slow);
        let m = &mut self.machines[hop];
        assert_eq!(pos, m.first + m.got.len() / STRIDE);
        m.got.extend_from_slice(frame);
        let rows = m.got.len() / STRIDE;
        assert!(rows == m.rows || rows < m.rows && frame.len() == FRAME * STRIDE);
        if rows == m.rows {
            let mut data = std::mem::take(&mut m.got);
            self.states[hop].compute(hop, m.first, &mut data);
            m.free = m.free.max(self.now) + late;
            for (i, part) in data.chunks(FRAME * STRIDE).enumerate() {
                m.free += 1;
                let at = m.first + i * FRAME;
                m.replies.push_back((m.free + self.lag, at, part.to_vec()));
            }
        }
        Ok(())
    }
    fn receive(&mut self, hop: usize, pos: usize, out: &mut [f32]) -> Result<bool> {
        let here = |r: &Work| r.0 <= self.now;
        if !self.machines[hop].replies.front().is_some_and(here) {
            return Ok(false);
        }
        self.call()?;
        let (_, at, data) = self.machines[hop].replies.pop_front().unwrap();
        assert_eq!(at, pos);
        out.copy_from_slice(&data);
        self.away[hop] -= 1;
        Ok(true)
    }
    fn keep(&mut self, hop: usize, pos: usize) -> Result<()> {
        self.call()?;
        let s = &self.states[hop];
        assert_eq!(s.end, pos, "hop {hop} ran past a mark");
        let hops = self.states.len();
        let all = self.kept.entry(pos).or_insert_with(|| vec![None; hops]);
        assert!(all[hop].replace(s.sum).is_none());
        Ok(())
    }
    fn wait(&mut self, computing: bool) -> Result<()> {
        assert_eq!(computing, self.cards.iter().any(Option::is_some));
        let cards = self.cards.iter().flatten().map(|c| c.0);
        let links = self.machines.iter().filter_map(|m| m.replies.front());
        let later = cards.chain(links.map(|r| r.0)).filter(|&t| t > self.now);
        self.now = later.min().expect("nothing will ever happen again");
        Ok(())
    }
}

/// The same tiles, one after the other.
fn serial(hops: usize, ends: &[usize], marks: &[usize]) -> (Output, Kept) {
    let mut states = vec![State::default(); hops];
    let (mut out, mut kept, mut pos) = (vec![], BTreeMap::new(), 0);
    for &end in ends {
        let mut data: Vec<f32> = (pos * STRIDE..end * STRIDE).map(|v| v as f32).collect();
        for (hop, s) in states.iter_mut().enumerate() {
            s.compute(hop, pos, &mut data);
        }
        if marks.contains(&end) {
            kept.insert(end, states.iter().map(|s| Some(s.sum)).collect());
        }
        out.push((pos, data));
        pos = end;
    }
    (out, kept)
}

fn flow(
    fake: &mut Fake,
    places: &[Place],
    ends: &[usize],
    marks: &[usize],
) -> Result<(Output, Stats)> {
    let (mut out, mut at, mut ends) = (vec![], 0, ends.iter());
    let next = |mut data: Vec<f32>| {
        Ok(ends.next().map(|&end| {
            data.clear();
            data.extend((at * STRIDE..end * STRIDE).map(|v| v as f32));
            (std::mem::replace(&mut at, end), data)
        }))
    };
    let stats = run(fake, places, STRIDE, 0, marks, next, |line, pos, rows| {
        let end = pos + rows.len() / STRIDE;
        if marks.contains(&end) {
            assert!(line.kept[&end].iter().all(Option::is_some));
        }
        out.push((pos, rows.clone()));
        Ok(rows)
    })?;
    Ok((out, stats))
}

/// Up to six hops on three cards and any machines, tiles with short ones in
/// between, and some of their ends as marks.
fn random(dice: &mut Dice) -> (Vec<Place>, Vec<usize>, Vec<usize>) {
    let mut places = vec![];
    for _ in 0..dice.roll(6) {
        places.push(if dice.roll(2) == 0 {
            Place::Card(dice.roll(3) as usize)
        } else {
            Place::Remote([4, 8, 9, 31, 128][dice.roll(5) as usize])
        });
    }
    places.push(Place::Card(dice.roll(3) as usize));
    let tile = [16, 48, 64][dice.roll(3) as usize];
    let (mut ends, mut at) = (vec![], 0);
    for _ in 0..=dice.roll(12) {
        at += if dice.roll(3) == 0 {
            1 + dice.roll(tile) as usize
        } else {
            tile as usize
        };
        ends.push(at);
    }
    let marks = ends.iter().copied().filter(|_| dice.roll(3) == 0).collect();
    (places, ends, marks)
}

#[test]
fn every_line_gives_the_results_of_one_tile_after_the_other() {
    for seed in 1..4000 {
        let mut dice = Dice(seed * 7919);
        let (places, ends, marks) = random(&mut dice);
        let slow = [1, 5, 300][dice.roll(3) as usize];
        let mut fake = Fake::new(places.len(), seed, slow, 0);
        let (out, stats) = flow(&mut fake, &places, &ends, &marks).unwrap();
        let (want, kept) = serial(places.len(), &ends, &marks);
        assert!(out == want && fake.kept == kept, "seed {seed}");
        assert_eq!((stats.tiles, &stats.peak), (ends.len(), &fake.most));
        for (p, &most) in places.iter().zip(&fake.most) {
            assert!(!matches!(p, Place::Remote(d) if most > *d), "seed {seed}");
        }
    }
}

#[test]
fn a_failure_at_any_point_ends_the_line() {
    for seed in 1..60 {
        let mut dice = Dice(seed * 104_729);
        let (places, ends, marks) = random(&mut dice);
        let mut fake = Fake::new(places.len(), seed, 20, 0);
        flow(&mut fake, &places, &ends, &marks).unwrap();
        for fail in 1..=fake.calls {
            let mut fake = Fake::new(places.len(), seed, 20, fail);
            let e = flow(&mut fake, &places, &ends, &marks).unwrap_err();
            assert_eq!(e, "planted failure");
        }
    }
}

#[test]
fn a_distant_machine_gets_a_full_window() {
    let ends: Vec<_> = (1..=40).map(|n| n * 64).collect();
    let time = |depth| {
        let mut fake = Fake::new(3, 1, 2, 0);
        fake.lag = 1000;
        let places = [Place::Card(0), Place::Remote(depth), Place::Card(0)];
        let (_, stats) = flow(&mut fake, &places, &ends, &[]).unwrap();
        assert_eq!(stats.peak, [0, depth, 0]);
        fake.now
    };
    // 4 frames a tile: one tile at a time, and up to eight on the way.
    let (one, eight) = (time(4), time(32));
    assert!(one > 40_000 && eight < one / 7, "{one} {eight}");
}

#[test]
fn impossible_lines_are_refused() {
    let card = Place::Card(0);
    for (places, ends, why) in [
        (vec![card, Place::Remote(8)], vec![16], "end on a card"),
        (vec![], vec![16], "end on a card"),
        (vec![Place::Remote(0), card], vec![16], "invalid number"),
        (vec![Place::Remote(129), card], vec![16], "invalid number"),
        (vec![Place::Remote(3), card], vec![64], "exceeds the window"),
        (vec![card], vec![16, 16], "follow each other"),
    ] {
        let mut fake = Fake::new(places.len(), 1, 1, 0);
        let e = flow(&mut fake, &places, &ends, &[]).unwrap_err();
        assert!(e.contains(why), "{e}");
    }
}
