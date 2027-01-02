//! When to keep an Apple GPU busy in short pauses.
//!
//! macOS lowers the GPU's clock in every pause, already within 40 ms, and a
//! batch of a few rows then takes twice as long or more (measured with the
//! C++ backend on an M4). In pauses of seconds it also takes back the
//! residency of buffers. Output that travels between machines has a pause in
//! every round. Apple documents no way to ask for a higher clock. So a
//! thread keeps one small kernel counting, without gaps, from the end of a
//! batch to the next one, but not for long, and not in Low Power Mode, when
//! the Mac is hot or, unless asked for, on battery. It has its own queue and
//! buffer, so it cannot change a result.
use super::Result;
use std::{
    ffi::OsStr,
    sync::{Arc, Condvar, Mutex, MutexGuard},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Mode {
    /// Only ask for residency again.
    Never,
    /// Unless the Mac runs on its battery.
    Mains,
    Always,
}

/// The setting MOENET_GPU_KEEP_AWAKE of the C++ worker.
pub(super) fn mode(raw: Option<&OsStr>) -> Result<Mode> {
    match raw.map(OsStr::to_str) {
        None | Some(Some("")) => Ok(Mode::Mains),
        Some(Some("0")) => Ok(Mode::Never),
        Some(Some("1")) => Ok(Mode::Always),
        _ => Err("MOENET_GPU_KEEP_AWAKE must be 0 or 1 on a Mac".into()),
    }
}

/// What the thread asks the system for.
pub(super) trait System: Send + 'static {
    type Job;
    /// Make all buffers resident again.
    fn residency(&mut self);
    fn battery(&mut self) -> bool;
    fn low_power(&mut self) -> bool;
    fn hot(&mut self) -> bool;
    /// Send the counting kernel. None if that failed.
    fn start(&mut self) -> Option<Self::Job>;
    /// Wait for it. False if it failed.
    fn wait(&mut self, job: Self::Job) -> bool;
    fn say(&mut self, state: &str);
}

#[derive(Clone, Copy)]
pub(super) struct Times {
    /// Keep the GPU busy this long after a batch.
    hold: Duration,
    /// Ask for residency this often, for as long as `resident`.
    request: Duration,
    resident: Duration,
    /// Look at the power source at most this often.
    look: Duration,
}
/// The rule of the C++ backend.
pub(super) const TIMES: Times = Times {
    hold: Duration::from_millis(900),
    request: Duration::from_millis(500),
    resident: Duration::from_secs(180),
    look: Duration::from_secs(1),
};

#[derive(Default)]
struct State {
    /// Queues with unfinished work. Several can use one GPU.
    busy: usize,
    /// The end of the last batch. None before the first one and after
    /// `resident`.
    ended: Option<Instant>,
    stop: bool,
}
impl State {
    fn pause(&self) -> Option<Instant> {
        self.ended.filter(|_| self.busy == 0 && !self.stop)
    }
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}
impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

pub(super) struct Awake {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}
impl Awake {
    pub(super) fn start(system: impl System, mode: Mode, times: Times) -> Result<Self> {
        let shared = Arc::new(Shared::default());
        let seen = Arc::clone(&shared);
        let keeper = Keeper {
            system,
            mode,
            times,
            looked: None,
            battery: false,
            said: "on",
            works: mode != Mode::Never,
        };
        let thread = thread::Builder::new()
            .name("metal-keep-awake".into())
            .spawn(move || keeper.run(&seen))
            .map_err(|_| "could not start the Metal keep-awake thread")?;
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }
    /// A queue sends its first batch after a pause.
    pub(super) fn begin(&self) {
        self.shared.lock().busy += 1;
    }
    /// The same queue has nothing left to do.
    pub(super) fn end(&self) {
        let mut state = self.shared.lock();
        state.busy = state.busy.saturating_sub(1);
        state.ended = Some(Instant::now());
        drop(state);
        self.shared.changed.notify_all();
    }
}
impl Drop for Awake {
    fn drop(&mut self) {
        self.shared.lock().stop = true;
        self.shared.changed.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

struct Keeper<S> {
    system: S,
    mode: Mode,
    times: Times,
    looked: Option<Instant>,
    battery: bool,
    said: &'static str,
    /// Whether the counting kernel can run.
    works: bool,
}
impl<S: System> Keeper<S> {
    fn look(&mut self) {
        let now = Instant::now();
        let soon = self.looked.is_some_and(|t| now < t + self.times.look);
        if self.mode == Mode::Mains && !soon {
            self.looked = Some(now);
            self.battery = self.system.battery();
        }
    }
    /// One line whenever the answer changes.
    fn allowed(&mut self) -> bool {
        let now = if self.battery {
            "off, battery"
        } else if self.system.low_power() {
            "off, Low Power Mode"
        } else if self.system.hot() {
            "off, hot"
        } else {
            "on"
        };
        if now != self.said {
            self.system.say(now);
            self.said = now;
        }
        now == "on"
    }
    fn run(mut self, shared: &Shared) {
        let t = self.times;
        let mut asked = None;
        let mut state = shared.lock();
        while !state.stop {
            let Some(end) = state.pause() else {
                state = shared
                    .changed
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
                continue;
            };
            let now = Instant::now();
            if now >= end + t.resident {
                state.ended = None;
                continue;
            }
            // No call into the system while a batch may wait for the lock.
            drop(state);
            let due = |asked: Option<Instant>| asked.map_or(end, |a| a.max(end)) + t.request;
            if now >= due(asked) {
                self.system.residency();
                asked = Some(Instant::now());
            }
            if self.battery || self.looked.is_none() {
                self.look();
            }
            let next = due(asked);
            if self.works && now < end + t.hold && self.allowed() {
                self.count(shared, next.min(end + t.hold));
                state = shared.lock();
                continue;
            }
            state = shared.lock();
            if state.pause().is_some() {
                let rest = next.saturating_duration_since(Instant::now());
                state = shared
                    .changed
                    .wait_timeout(state, rest)
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
        }
    }
    /// Count until a batch begins or `until`. Two jobs at a time: the next
    /// one is ready on the GPU when one ends.
    fn count(&mut self, shared: &Shared, until: Instant) {
        let (mut first, mut second) = (self.system.start(), self.system.start());
        // May take a moment, so not before the GPU is busy.
        self.look();
        while first.is_some() && second.is_some() {
            if self.battery || Instant::now() >= until || shared.lock().pause().is_none() {
                // Nothing stays behind, and the next pause starts afresh.
                for job in [first, second].into_iter().flatten() {
                    self.works &= self.system.wait(job);
                }
                return;
            }
            let done = first.take().is_some_and(|job| self.system.wait(job));
            first = second.take().filter(|_| done);
            second = first.as_ref().and_then(|_| self.system.start());
        }
        // Only slower without it. A real fault shows up in the next batch.
        self.works = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

    #[derive(Default)]
    struct Seen {
        jobs: AtomicUsize,
        running: AtomicUsize,
        most: AtomicUsize,
        asked: AtomicUsize,
        battery: AtomicBool,
        low_power: AtomicBool,
        hot: AtomicBool,
        broken: AtomicBool,
        said: Mutex<Vec<String>>,
    }
    struct Fake(Arc<Seen>);
    impl System for Fake {
        type Job = ();
        fn residency(&mut self) {
            self.0.asked.fetch_add(1, SeqCst);
        }
        fn battery(&mut self) -> bool {
            self.0.battery.load(SeqCst)
        }
        fn low_power(&mut self) -> bool {
            self.0.low_power.load(SeqCst)
        }
        fn hot(&mut self) -> bool {
            self.0.hot.load(SeqCst)
        }
        fn start(&mut self) -> Option<()> {
            self.0.jobs.fetch_add(1, SeqCst);
            let now = self.0.running.fetch_add(1, SeqCst) + 1;
            self.0.most.fetch_max(now, SeqCst);
            Some(())
        }
        fn wait(&mut self, (): ()) -> bool {
            thread::sleep(Duration::from_millis(1));
            self.0.running.fetch_sub(1, SeqCst);
            !self.0.broken.load(SeqCst)
        }
        fn say(&mut self, state: &str) {
            self.0.said.lock().unwrap().push(state.into());
        }
    }
    const FAST: Times = Times {
        hold: Duration::from_millis(200),
        request: Duration::from_millis(50),
        resident: Duration::from_millis(400),
        look: Duration::from_millis(10),
    };
    fn start(mode: Mode, set: impl FnOnce(&Seen)) -> (Awake, Arc<Seen>) {
        let seen = Arc::new(Seen::default());
        set(&seen);
        let awake = Awake::start(Fake(Arc::clone(&seen)), mode, FAST).unwrap();
        (awake, seen)
    }
    fn within(what: &str, mut yes: impl FnMut() -> bool) {
        let begin = Instant::now();
        while !yes() {
            assert!(begin.elapsed() < Duration::from_secs(20), "{what}");
            thread::sleep(Duration::from_millis(1));
        }
    }
    /// The number stays the same for a while.
    fn still(count: &AtomicUsize) -> bool {
        let before = count.load(SeqCst);
        thread::sleep(Duration::from_millis(60));
        before == count.load(SeqCst)
    }

    #[test]
    fn the_setting_is_the_one_of_the_other_worker() {
        let read = |s: &str| mode(Some(OsStr::new(s)));
        assert_eq!(mode(None).unwrap(), Mode::Mains);
        assert_eq!(read("").unwrap(), Mode::Mains);
        assert_eq!(read("0").unwrap(), Mode::Never);
        assert_eq!(read("1").unwrap(), Mode::Always);
        for bad in ["2", "50", "on", " 1", "01"] {
            assert!(read(bad).is_err());
        }
    }

    #[test]
    fn a_pause_sees_residency_and_power_before_counting_ends() {
        assert!(TIMES.request < TIMES.hold && TIMES.hold < TIMES.look);
        assert!(TIMES.hold < TIMES.resident);
    }

    #[test]
    fn it_counts_only_in_pauses_and_not_for_long() {
        let (awake, seen) = start(Mode::Mains, |_| {});
        assert!(still(&seen.jobs) && seen.jobs.load(SeqCst) == 0);
        awake.begin();
        assert!(still(&seen.jobs));
        awake.end();
        within("counting", || seen.jobs.load(SeqCst) > 4);
        awake.begin();
        // What was sent before may still end.
        within("stops for a batch", || still(&seen.jobs));
        awake.end();
        within("counting again", || !still(&seen.jobs));
        within("stops after `hold`", || still(&seen.jobs));
        for _ in 0..50 {
            awake.begin();
            awake.end();
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(seen.said.lock().unwrap().len(), 0);
        drop(awake);
        assert_eq!(seen.running.load(SeqCst), 0);
        assert_eq!(seen.most.load(SeqCst), 2);
    }

    #[test]
    fn another_queue_that_works_is_no_pause() {
        let (awake, seen) = start(Mode::Always, |_| {});
        awake.begin();
        awake.begin();
        awake.end();
        assert!(still(&seen.jobs) && seen.jobs.load(SeqCst) == 0);
        awake.end();
        within("counting", || seen.jobs.load(SeqCst) > 2);
    }

    #[test]
    fn residency_is_asked_for_longer_and_then_no_more() {
        let (awake, seen) = start(Mode::Never, |_| {});
        awake.begin();
        awake.end();
        within("asks again", || seen.asked.load(SeqCst) >= 2);
        within("ends", || {
            awake.shared.lock().ended.is_none() && still(&seen.asked)
        });
        assert_eq!(seen.jobs.load(SeqCst), 0);
    }

    #[test]
    fn battery_heat_and_low_power_turn_it_off() {
        type Set = fn(&Seen) -> &AtomicBool;
        let cases: [(Mode, Set, &str); 4] = [
            (Mode::Mains, |s| &s.battery, "off, battery"),
            (Mode::Mains, |s| &s.hot, "off, hot"),
            (Mode::Always, |s| &s.hot, "off, hot"),
            (Mode::Always, |s| &s.low_power, "off, Low Power Mode"),
        ];
        for (mode, set, line) in cases {
            let (awake, seen) = start(mode, |s| set(s).store(true, SeqCst));
            awake.begin();
            awake.end();
            within(line, || seen.said.lock().unwrap().len() == 1);
            assert!(still(&seen.jobs) && seen.jobs.load(SeqCst) == 0);
            assert_eq!(*seen.said.lock().unwrap(), [line]);
            set(&seen).store(false, SeqCst);
            within("on again", || {
                awake.begin();
                awake.end();
                thread::sleep(Duration::from_millis(20));
                seen.jobs.load(SeqCst) > 0
            });
            assert_eq!(*seen.said.lock().unwrap(), [line, "on"]);
        }
        // It was asked for on battery too.
        let (awake, seen) = start(Mode::Always, |s| s.battery.store(true, SeqCst));
        awake.begin();
        awake.end();
        within("counting", || seen.jobs.load(SeqCst) > 2);
    }

    #[test]
    fn unplugging_stops_it_in_the_middle_of_a_pause() {
        let (awake, seen) = start(Mode::Mains, |_| {});
        awake.begin();
        awake.end();
        within("counting", || seen.jobs.load(SeqCst) > 2);
        seen.battery.store(true, SeqCst);
        within("stops", || {
            awake.begin();
            awake.end();
            still(&seen.jobs)
        });
        assert_eq!(*seen.said.lock().unwrap(), ["off, battery"]);
    }

    #[test]
    fn a_failed_job_turns_it_off_for_good() {
        let (awake, seen) = start(Mode::Always, |s| s.broken.store(true, SeqCst));
        for _ in 0..3 {
            awake.begin();
            awake.end();
            thread::sleep(Duration::from_millis(20));
        }
        // Two were sent before the first one failed.
        assert_eq!(seen.jobs.load(SeqCst), 2);
    }
}
