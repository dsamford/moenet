//! Load the stages of one process at the same time.
//!
//! The cards open one after the other. Then each stage fills its own card on
//! its own thread: reading the file, page-locking its expert store and the
//! copies depend on no other card. `MOENET_LOAD=serial` loads in turn.
use super::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// A whole stage on its way to another thread.
struct Whole<T>(T);

// SAFETY: a stage is not Send because its HIP hosts share queues by `Rc` and
// its HIP and OpenCL hosts hold raw handles. All clones of those Rcs are
// inside the one stage that moves: queues of different stages are only linked
// in `Segment::connect`, after every thread here has ended. Exactly one thread
// uses a stage at any time, with a join or a lock between two of them. HIP
// handles are valid in the whole process, and every HIP call that depends on
// the thread's current device selects it first. OpenCL has no current device.
// Each OpenCL host has its own context, queues and kernels, and OpenCL calls
// are thread-safe except for setting arguments of one kernel in two threads.
// `load_all` moves only stages with such cards.
unsafe impl Send for Whole<Opened<'_>> {}
// SAFETY: as above. A new segment has no remote session.
unsafe impl Send for Whole<Segment> {}

/// Tensors that one stage keeps in the system's memory while it loads: one as
/// it is in the file and one prepared for the card.
fn beside(largest: u64, room: u64, stages: usize) -> usize {
    let fit = room / largest.saturating_mul(2).max(1);
    usize::try_from(fit).unwrap_or(usize::MAX).clamp(1, stages)
}

fn serial() -> Result<bool> {
    match std::env::var("MOENET_LOAD").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("parallel") => Ok(false),
        Ok("serial") => Ok(true),
        _ => Err("expected MOENET_LOAD=parallel or serial".into()),
    }
}

/// The first real failure by the order of the stages. A stage that only
/// stopped because of another one has None.
fn first<T>(results: Vec<Option<Result<T>>>) -> Result<Vec<T>> {
    let mut done = Vec::with_capacity(results.len());
    let mut missing = false;
    for r in results {
        match r {
            Some(r) => done.push(r?),
            None => missing = true,
        }
    }
    if missing {
        return Err("a stage stopped loading without a reason".into());
    }
    Ok(done)
}

impl Opened<'_> {
    fn moves(&self) -> bool {
        let helpers = self.stage.helpers.iter().map(|h| &h.device);
        std::iter::once(&self.stage.device)
            .chain(helpers)
            .all(|c| matches!(c.backend.as_str(), "hip" | "intel"))
    }
    /// Bytes of the largest tensor that is read whole.
    fn largest(&self, files: &[Gguf]) -> Result<u64> {
        let d = self.family.config();
        let mut most = 0;
        for l in &self.plan.layers {
            let paged = self.stage.expert_slots.is_some() && l.split.is_none() && !self.half;
            for t in self.borders.shapes(&d, l.block)? {
                if t.m == 512 && paged {
                    continue;
                }
                let name = format!("blk.{}.{}", l.block.id, t.name);
                let bytes = files.iter().find_map(|f| f.tensor_bytes(&name).ok());
                most = most.max(bytes.ok_or("missing planned tensor")?);
            }
        }
        Ok(most)
    }
}

impl Segment {
    /// Open every stage and load them, side by side where that is possible.
    /// The first one may have borders and an open card.
    pub(crate) fn open_all<'a>(
        stages: impl IntoIterator<Item = &'a Stage>,
        f: Family,
        files: &mut [Gguf],
        limits: Limits,
        multi: bool,
        (borders, probe): (Borders, Option<Probe>),
    ) -> Result<Vec<Self>> {
        let serial = serial()?;
        let mut used = BTreeSet::new();
        let (mut borders, mut probe) = (Some(borders), probe);
        let mut opened = vec![];
        for s in stages {
            let (b, p) = (borders.take().unwrap_or_default(), probe.take());
            let multi = multi || !s.helpers.is_empty();
            opened.push(Opened::new(s, f, files, limits, multi, &mut used, b, p)?);
        }
        let host = expert_store::Host::new(opened.iter().map(Opened::paged).sum());
        let count = opened.len();
        let threads = if serial || count < 2 || !opened.iter().all(Opened::moves) {
            1
        } else {
            let largest = opened.iter().map(|o| o.largest(files));
            let largest = largest.collect::<Result<Vec<_>>>()?;
            let largest = largest.into_iter().max().unwrap_or(0);
            beside(largest, crate::host_room::room(), count)
        };
        let began = std::time::Instant::now();
        let files = Mutex::new(files);
        let out = if threads < 2 {
            let load = |o: Opened| o.load(&files, &host, &|| Ok(()));
            opened.into_iter().map(load).collect::<Result<Vec<_>>>()?
        } else {
            load_all(opened, threads, &files, &host)?
        };
        if count > 1 {
            let ns = began.elapsed().as_nanos();
            eprintln!("stages_load_ns,{ns},stages,{count},at_once,{threads}");
        }
        Ok(out)
    }
}

fn load_all(
    opened: Vec<Opened<'_>>,
    threads: usize,
    files: &Mutex<&mut [Gguf]>,
    host: &expert_store::Host,
) -> Result<Vec<Segment>> {
    let waiting: Vec<_> = opened
        .into_iter()
        .map(|o| Mutex::new(Some(Whole(o))))
        .collect();
    let done: Vec<_> = waiting.iter().map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let work = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        let Some(seat) = waiting.get(i) else { break };
        let Some(stage) = seat.lock().ok().and_then(|mut s| s.take()) else {
            break;
        };
        let stopped = std::cell::Cell::new(false);
        let go_on = || {
            if failed.load(Ordering::Acquire) {
                stopped.set(true);
                return Err("another stage failed".into());
            }
            Ok(())
        };
        let Whole(stage) = stage;
        let result = go_on().and_then(|()| stage.load(files, host, &go_on));
        if stopped.get() {
            break;
        }
        if result.is_err() {
            failed.store(true, Ordering::Release);
        }
        if let Ok(mut place) = done[i].lock() {
            *place = Some(result.map(Whole));
        }
    };
    let mut panicked = false;
    std::thread::scope(|s| {
        let all: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
        for t in all {
            panicked |= t.join().is_err();
        }
    });
    let results = done
        .into_iter()
        .map(|d| d.into_inner().unwrap_or(None))
        .collect();
    // An error that a stage reported says more than the panic of another.
    match first(results) {
        Ok(all) => Ok(all.into_iter().map(|Whole(s)| s).collect()),
        Err(_) if panicked => Err("a thread that loads a stage panicked".into()),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn little_memory_loads_fewer_stages_at_once() {
        assert_eq!(beside(2 << 30, 100 << 30, 5), 5);
        assert_eq!(beside(2 << 30, 9 << 30, 5), 2);
        assert_eq!(beside(2 << 30, 0, 5), 1);
        assert_eq!(beside(0, 0, 5), 1);
        assert_eq!(beside(u64::MAX, u64::MAX, 5), 1);
    }

    #[test]
    fn the_first_stage_with_a_reason_names_the_failure() {
        assert_eq!(first(vec![Some(Ok(1)), Some(Ok(2))]).unwrap(), [1, 2]);
        let e = first(vec![Some(Ok(1)), None, Some(Err("full card".into()))]);
        assert_eq!(e.unwrap_err(), "full card");
        assert!(first(vec![Some(Ok(1)), None]).is_err());
        assert!(
            first::<u8>(vec![Some(Err("a".into())), Some(Err("b".into()))])
                .is_err_and(|e| e == "a")
        );
    }
}
