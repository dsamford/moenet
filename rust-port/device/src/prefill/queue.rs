//! Receive, execute and retire in order. Each live frame owns one slot
//! until the writer has flushed its response, including during a GPU call.
use super::{
    slots::Slots,
    wire::{Frame, Input, Reader},
    Settings,
};
use crate::{lifetime, stage::remote_wire::control::Control};
use moenet_reference::{
    prefill::{can_append, reply_span},
    Result,
};
use std::{
    io::{Read, Write},
    sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

#[derive(Default)]
pub(super) struct Links {
    pub slots: Option<Arc<Slots>>,
    pub border: Option<moenet_reference::border::Receiver>,
    /// True once the input said that this link has ended. Then waiting work is
    /// dropped, and a half message is no error.
    pub over: Arc<AtomicBool>,
}

pub(super) enum Extra {
    Border(Vec<u8>),
    Taps(crate::stage::remote_wire::Batch),
}
/// Work for the cards, in the order of arrival.
pub(super) enum Job<'a> {
    Rows(&'a Frame, &'a [f32]),
    State(&'a Control),
}
type Response = Result<(Vec<f32>, Option<Extra>)>;
struct Reply {
    completed: Instant,
    extra: Option<Extra>,
    frames: Vec<Frame>,
    data: Vec<f32>,
}

fn receive(
    mut source: Reader<impl Read>,
    slots: Receiver<Vec<f32>>,
    tx: SyncSender<Input>,
    barrier: Receiver<()>,
) -> Result<()> {
    while let Ok(mut data) = slots.recv() {
        let frame = loop {
            match source.next(data)? {
                Some(Input::Frame(frame)) => break frame,
                Some(Input::Control(c, buffer)) => {
                    if tx.send(Input::Control(c, Vec::new())).is_err() {
                        return Ok(());
                    }
                    data = buffer;
                }
                None => return Ok(()),
            }
        };
        let wait = !frame.join;
        if tx.send(Input::Frame(frame)).is_err() || wait && barrier.recv().is_err() {
            break;
        }
    }
    Ok(())
}

// Take only frames already available at dispatch. One lookahead holds
// the first frame of a new group, never an additional read from the pipe.
fn collect(
    head: Frame,
    rx: &Receiver<Input>,
    pending: &mut Option<Input>,
    s: Settings,
) -> Result<Vec<Frame>> {
    let mut group = vec![head];
    if !group[0].join {
        return Ok(group);
    }
    // The coordinator named the tile. Its other frames follow for certain, and
    // the reader has checked that they belong together.
    while let Some(left) = group.last().unwrap().tile {
        if left == 0 {
            return Ok(group);
        }
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(Input::Frame(next)) => group.push(next),
            Err(RecvTimeoutError::Timeout) => lifetime::boundary()?,
            _ => return Err("tile ended early".into()),
        }
    }
    let mut rows = group[0].rows;
    while rows < s.cap {
        let next = match rx.try_recv() {
            Ok(Input::Frame(next)) => next,
            Ok(other) => {
                *pending = Some(other);
                break;
            }
            Err(_) => break,
        };
        if !next.join
            || next.tile.is_some()
            || next.action != super::wire::Action::Append
            || group.last().unwrap().seq.checked_add(1) != Some(next.seq)
            || !can_append(group[0].pos, rows, next.pos, next.rows, s.cap, s.capacity)
        {
            *pending = Some(Input::Frame(next));
            break;
        }
        rows += next.rows;
        group.push(next);
    }
    Ok(group)
}

pub(super) fn write_words(w: &mut impl Write, data: &[f32]) -> std::io::Result<()> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: f32 has no padding. The output is borrowed only until write_all returns.
        let b = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data))
        };
        w.write_all(b)
    }
    #[cfg(target_endian = "big")]
    {
        for word in data {
            w.write_all(&word.to_le_bytes())?;
        }
        Ok(())
    }
}

fn retire(
    mut output: impl Write,
    s: Settings,
    replies: Receiver<Reply>,
    local: Option<Arc<Slots>>,
    slots: SyncSender<Vec<f32>>,
    barrier: SyncSender<()>,
) -> Result<()> {
    for Reply {
        frames,
        data,
        extra,
        completed,
    } in replies
    {
        let writing = Instant::now();
        let first = frames[0].seq;
        let count = frames.len();
        let receive: Duration = frames
            .iter()
            .map(|f| f.ready.duration_since(f.received))
            .sum();
        let rows = data.len() as u32 / s.stride;
        let mut offset = 0;
        for frame in frames {
            let (lo, hi) =
                reply_span(rows, offset, frame.rows, s.stride).ok_or("invalid output partition")?;
            let payload = &data[lo as usize..hi as usize];
            if let Some(local) = &local {
                local.give(frame.seq, frame.header, payload)?;
            }
            output
                .write_all(&frame.header)
                .map_err(|_| "worker header write failed")?;
            if local.is_none() {
                if let Some(contract) = s.remote {
                    contract.write_residual(&mut output, payload)?;
                } else {
                    write_words(&mut output, payload).map_err(|_| "worker reply failed")?;
                }
            }
            if let Some(Extra::Taps(batch)) = &extra {
                batch.send(&mut output, frame.seq, frame.pos, frame.rows)?;
            }
            if let Some(Extra::Border(m)) = &extra {
                output.write_all(m).map_err(|_| "border write failed")?;
            }
            output.flush().map_err(|_| "worker reply flush failed")?;
            offset += frame.rows;
            let _ = slots.send(frame.data);
            if !frame.join {
                let _ = barrier.send(());
            }
        }
        if s.timing {
            eprintln!(
                "MOENET_GPU_RETIRE {first} {count} {:.3} {:.3} {:.3}",
                ms(receive),
                ms(writing.duration_since(completed)),
                ms(writing.elapsed())
            );
        }
        if offset != rows {
            return Err("incomplete output partition".into());
        }
    }
    Ok(())
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.
}

fn execute(
    frames: Vec<Frame>,
    s: Settings,
    packed: &mut Vec<f32>,
    finished: Instant,
    compute: &mut impl FnMut(Job) -> Response,
) -> Result<Reply> {
    let head = &frames[0];
    let rows = frames.iter().map(|f| f.rows).sum::<u32>();
    let start = Instant::now();
    let input = if frames.len() == 1 {
        &head.data
    } else {
        packed.clear();
        packed.reserve((rows * s.stride) as usize);
        for f in &frames {
            packed.extend_from_slice(&f.data);
        }
        packed
    };
    let called = Instant::now();
    let (data, extra) = compute(Job::Rows(head, input))?;
    if matches!(extra, Some(Extra::Border(_))) && frames.len() != 1 {
        return Err("border frame cannot join".into());
    }
    let decode = ms(called.elapsed());
    if data.len() != input.len() {
        return Err("worker returned wrong number of rows".into());
    }
    if s.timing {
        let service = ms(start.elapsed());
        if s.cap > s.tile {
            let queued = ms(start.saturating_duration_since(head.ready));
            let wait = ms(start.saturating_duration_since(head.ready.max(finished)));
            eprintln!(
                "MOENET_GPU_BATCH {} {} {rows} {service:.3} {decode:.3} {wait:.3} {queued:.3}",
                head.seq,
                frames.len()
            );
        }
        let share = service / frames.len() as f64;
        use std::fmt::Write as _;
        let mut records = String::new();
        for f in &frames {
            writeln!(
                records,
                "MOENET_GPU_SEGMENT {} {} {} {share:.3}",
                f.seq, f.pos, f.rows
            )
            .unwrap();
        }
        eprint!("{records}");
    }
    Ok(Reply {
        frames,
        data,
        extra,
        completed: Instant::now(),
    })
}

#[cfg(test)]
pub(super) fn run(
    s: Settings,
    depth: u32,
    input: impl Read + Send + 'static,
    output: impl Write + Send + 'static,
    mut compute: impl FnMut(super::wire::Action, u32, &[f32]) -> Result<Vec<f32>>,
) -> Result<()> {
    serve(s, depth, input, output, Links::default(), |job| match job {
        Job::Rows(f, x) => Ok((compute(f.action, f.pos, x)?, None)),
        Job::State(_) => Err("no states here".into()),
    })
}

/// What this worker did, printed when it ends, also after an error.
#[derive(Default)]
struct Total {
    frames: u64,
    rows: u64,
    busy: Duration,
    /// How often this many rows were one computation.
    batches: std::collections::BTreeMap<u32, u64>,
    request: super::request::Request,
}
impl Drop for Total {
    fn drop(&mut self) {
        // The peak of the card's memory isn't known, hence the 0.
        eprintln!(
            "segment_total,{},{},{},0",
            self.frames,
            self.rows,
            self.busy.as_micros()
        );
        let sizes = self.batches.iter().map(|(n, k)| format!(",{n}:{k}"));
        eprintln!("segment_batches{}", sizes.collect::<String>());
    }
}

pub(super) fn serve(
    s: Settings,
    depth: u32,
    input: impl Read + Send + 'static,
    output: impl Write + Send + 'static,
    links: Links,
    mut compute: impl FnMut(Job) -> Response,
) -> Result<()> {
    let mut source = Reader::new(input, s);
    source.slots = links.slots.clone();
    source.border = links.border;
    let over = || links.over.load(Ordering::Acquire);
    // Room for two joined tiles, as priced at admission. Single-frame
    // workers can have just one frame of host memory available.
    let tiles = s
        .offer
        .filter(|o| o.tile > s.tile)
        .map_or(0, |o| 2 * o.tile.div_ceil(s.tile));
    let count = depth.max(tiles) as usize;
    let (release, slots) = sync_channel(count);
    for _ in 0..count {
        release.send(Vec::new()).unwrap();
    }
    let (ack, barrier) = sync_channel(1);
    let (tx, rx) = sync_channel(count);
    let (send, replies) = sync_channel(count);
    let places = links.slots.clone();
    // A failed GPU request terminates this worker process. In that case a
    // reader waiting for its parent must not hold up error propagation.
    let reader = thread::Builder::new()
        .spawn(move || receive(source, slots, tx, barrier))
        .map_err(|_| "cannot start worker reader")?;
    let writer = thread::Builder::new()
        .spawn(move || retire(output, s, replies, places, release, ack))
        .map_err(|_| "cannot start worker writer")?;
    let mut total = Total::default();
    let mut pending = None;
    let mut finished = Instant::now();
    let mut packed = Vec::new();
    loop {
        lifetime::boundary()?;
        if writer.is_finished() {
            return Err("worker output stopped".into());
        }
        if over() {
            break;
        }
        let input = if let Some(f) = pending.take() {
            f
        } else {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(input) => input,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        };
        let frame = match input {
            Input::Frame(frame) => frame,
            Input::Control(c, _) => {
                compute(Job::State(&c))?;
                continue;
            }
        };
        let frames = match collect(frame, &rx, &mut pending, s) {
            // Half a tile. Nothing of it is computed.
            Err(_) if over() => break,
            frames => frames?,
        };
        let start = Instant::now();
        let reply = execute(frames, s, &mut packed, finished, &mut compute)?;
        total.busy += start.elapsed();
        total.frames += reply.frames.len() as u64;
        let rows = reply.frames.iter().map(|f| f.rows).sum();
        total.rows += u64::from(rows);
        *total.batches.entry(rows).or_default() += 1;
        total.request.batch(rows, start.elapsed());
        send.send(reply).map_err(|_| "worker output stopped")?;
        finished = Instant::now();
    }
    drop(send);
    let input_result = reader.join().map_err(|_| "worker input failed")?;
    // Never enter an uninterruptible join when a peer closed its input
    // and stopped consuming replies. A healthy peer has no deadline.
    if !writer.is_finished() {
        let mut stopped = None;
        while !writer.is_finished() {
            if lifetime::boundary().is_err()
                && stopped.get_or_insert_with(Instant::now).elapsed() >= Duration::from_secs(3)
            {
                return Err("stopped while draining worker output".into());
            }
            thread::sleep(Duration::from_millis(5));
        }
    }
    writer.join().map_err(|_| "worker output failed")??;
    if over() {
        return Ok(());
    }
    input_result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefill::tests::{message, settings};
    use std::io::Cursor;
    // The reader owns only the pipe and its frame credit. A GPU failure
    // must surface even with a live parent blocked halfway through MSG1.
    #[test]
    fn partial_next_handoff_does_not_hide_compute_error() {
        struct Partial {
            data: Cursor<Vec<u8>>,
            started: SyncSender<()>,
            release: Receiver<()>,
        }
        impl Read for Partial {
            fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                let n = self.data.read(out)?;
                if n == 0 {
                    let _ = self.started.send(());
                    let _ = self.release.recv_timeout(Duration::from_secs(8));
                }
                Ok(n)
            }
        }
        let mut data = message(1, 0, 16);
        data.extend_from_slice(&message(2, 16, 16)[..7]);
        let (started, blocked) = sync_channel(1);
        let (release, hold) = sync_channel(1);
        let input = Partial {
            data: Cursor::new(data),
            started,
            release: hold,
        };
        let (done, result) = sync_channel(1);
        let task = thread::spawn(move || {
            let error = run(settings(), 4, input, std::io::sink(), |_, _, _| {
                blocked
                    .recv_timeout(Duration::from_secs(3))
                    .map_err(|_| "reader never blocked")?;
                Err("original decode error".into())
            });
            let _ = done.send(error);
        });
        let response = result.recv_timeout(Duration::from_secs(5));
        drop(release);
        task.join().unwrap();
        assert_eq!(response.unwrap().unwrap_err(), "original decode error");
    }

    #[test]
    fn only_ready_consecutive_frames_belong_to_a_group() {
        let s = Settings {
            prompt: 512,
            ..settings()
        };
        let (tx, rx) = sync_channel(16);
        // Third group begins after skipped sequence. Fourth starts from
        // zero even though the previous prompt did not use its full cap.
        let mut reader = Reader::new(
            Cursor::new(
                [
                    (1, 0),
                    (2, 16),
                    (3, 32),
                    (4, 48),
                    (5, 64),
                    (6, 80),
                    (8, 96),
                    (9, 0),
                    (10, 16),
                ]
                .into_iter()
                .flat_map(|(seq, pos)| message(seq, pos, 16))
                .collect::<Vec<_>>(),
            ),
            s,
        );
        while let Some(f) = reader.next(Vec::new()).unwrap() {
            tx.send(f).unwrap_or_else(|_| panic!("queue closed"));
        }
        let mut pending = None;
        let mut actual = Vec::new();
        while let Some(Input::Frame(head)) = pending.take().or_else(|| rx.try_recv().ok()) {
            let list = collect(head, &rx, &mut pending, s).unwrap();
            actual.push(list.iter().map(|f| f.seq).collect::<Vec<_>>());
            let n = list.len() * 48;
            let output = execute(list, s, &mut Vec::new(), Instant::now(), &mut |job| {
                let Job::Rows(_, input) = job else {
                    unreachable!()
                };
                assert_eq!(input.len(), n);
                Ok((input.to_vec(), None))
            })
            .unwrap();
            assert_eq!(
                output.data,
                output
                    .frames
                    .iter()
                    .flat_map(|f| f.data.iter().copied())
                    .collect::<Vec<_>>()
            );
        }
        assert_eq!(
            actual,
            vec![vec![1, 2, 3, 4], vec![5, 6], vec![8], vec![9, 10]]
        );
        // tx is still open. An empty queue did not delay the final group.
        drop(tx);
    }
}
