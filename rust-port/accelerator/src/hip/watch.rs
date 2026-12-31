//! Stream polling gives the normal cancellation and timeout path. A
//! dedicated worker can additionally opt into a process backstop for HIP
//! calls which never return to the poller, including synchronous memcpy.
use super::Result;
use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

static CANCEL: OnceLock<fn() -> bool> = OnceLock::new();
static WORKER: AtomicBool = AtomicBool::new(false);

/// Install a process-wide, nonblocking shutdown predicate before opening
/// the first device. It may also be called on a watchdog thread.
pub fn set_hip_cancel_check(check: fn() -> bool) {
    let _ = CANCEL.set(check);
}

/// Only for a disposable worker process. Abort that process if a HIP driver
/// operation fails to return within the deadline plus cleanup grace.
pub fn enable_hip_worker_watchdog() {
    WORKER.store(true, Ordering::Release);
}

pub(super) fn cancelled() -> bool {
    CANCEL.get().is_some_and(|check| check())
}

fn timeout(value: Option<&str>) -> Result<Duration> {
    let raw = value.unwrap_or("30000");
    let ms = raw
        .parse::<u64>()
        .ok()
        .filter(|n| (1..=600_000).contains(n) && n.to_string() == raw)
        .ok_or("MOENET_HIP_TIMEOUT_MS must be 1..600000 milliseconds")?;
    Ok(Duration::from_millis(ms))
}

struct Timer {
    epoch: Instant,
    deadline: AtomicU64,
}

// A stop closes admission immediately. Existing GPU work gets the rest
// of its original budget, capped at 20 s. The independent hard backstop
// gives the poller two more seconds to report timeout and quarantine.
pub(super) const STOP_DRAIN: Duration = Duration::from_secs(20);
const GRACE_MS: u64 = 2_000;
const TICK: Duration = Duration::from_millis(25);

impl Timer {
    fn now(&self) -> u64 {
        self.epoch.elapsed().as_millis() as u64
    }
    fn expired(&self, now: u64, cancel: bool) -> bool {
        let deadline = self.deadline.load(Ordering::Acquire);
        if deadline == 0 {
            return false;
        }
        // The worker may have returned and re-armed in the meantime.
        let next = if now >= deadline {
            0
        } else if cancel {
            deadline.min(now.saturating_add(STOP_DRAIN.as_millis() as u64 + GRACE_MS))
        } else {
            return false;
        };
        self.deadline
            .compare_exchange(deadline, next, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
            && next == 0
    }
}

pub(super) struct Watch {
    pub timeout: Duration,
    timer: Option<Arc<Timer>>,
}

pub(super) struct Guard(Option<Arc<Timer>>);

impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(timer) = &self.0 {
            timer.deadline.store(0, Ordering::Release);
        }
    }
}

impl Watch {
    pub fn new() -> Result<Self> {
        let setting = std::env::var("MOENET_HIP_TIMEOUT_MS");
        let timeout = timeout(match &setting {
            Ok(s) => Some(s),
            Err(std::env::VarError::NotPresent) => None,
            Err(_) => return Err("invalid MOENET_HIP_TIMEOUT_MS".into()),
        })?;
        let mut watch = Self {
            timeout,
            timer: None,
        };
        if WORKER.load(Ordering::Acquire) {
            let timer = Arc::new(Timer {
                epoch: Instant::now(),
                deadline: AtomicU64::new(0),
            });
            let weak = Arc::downgrade(&timer);
            std::thread::Builder::new()
                .name("hip-watch".into())
                .spawn(move || loop {
                    std::thread::sleep(TICK);
                    let Some(timer) = weak.upgrade() else { break };
                    if timer.expired(timer.now(), cancelled()) {
                        // Do not unwind, lock stderr, run HIP teardown or reset any GPU.
                        #[cfg(not(test))]
                        std::process::abort();
                        // Only the isolated child-process test opts into a
                        // real watchdog in this crate's unit-test executable.
                        #[cfg(test)]
                        std::process::exit(124);
                    }
                })
                .map_err(|e| format!("HIP watchdog unavailable: {e}"))?;
            watch.timer = Some(timer);
        }
        Ok(watch)
    }

    // Overlapping scopes on this single-threaded owner inherit the first
    // deadline. Returning to a controller between requests disarms the timer.
    pub fn arm(&self) -> Guard {
        let Some(t) = &self.timer else {
            return Guard(None);
        };
        let deadline = t.now() + self.timeout.as_millis() as u64 + GRACE_MS;
        if t.deadline
            .compare_exchange(0, deadline, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            Guard(Some(Arc::clone(t)))
        } else {
            Guard(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validate_timeout_and_watchdog_scopes() {
        for bad in [
            "",
            "0",
            "00",
            "-1",
            " 10",
            "1.5",
            "600001",
            "18446744073709551616",
        ] {
            assert!(timeout(Some(bad)).is_err());
        }
        assert_eq!(timeout(None).unwrap(), Duration::from_secs(30));
        assert_eq!(timeout(Some("1")).unwrap(), Duration::from_millis(1));
        let t = Arc::new(Timer {
            epoch: Instant::now(),
            deadline: AtomicU64::new(0),
        });
        let w = Watch {
            timeout: timeout(None).unwrap(),
            timer: Some(t.clone()),
        };
        assert!(!t.expired(99999, true));
        let outer = w.arm();
        drop(w.arm());
        assert!(!t.expired(12, true));
        assert_eq!(t.deadline.load(Ordering::Acquire), 22_012);
        assert!(!t.expired(512, true));
        assert!(!t.expired(2012, true));
        assert!(!t.expired(22_011, true));
        assert!(t.expired(22_012, true));
        // A stop cannot extend an earlier watchdog deadline.
        t.deadline.store(2500, Ordering::Release);
        assert!(!t.expired(200, true));
        assert_eq!(t.deadline.load(Ordering::Acquire), 2500);
        assert!(t.expired(2500, true));
        drop(outer);
        let guard = w.arm();
        drop(guard);
        assert!(!t.expired(u64::MAX, false));
    }
}

// A wedged call never returns to the normal polling loop. Verify real timer
// expiry in a private, bounded subprocess without loading ROCm.
#[test]
fn watchdog_terminates_only_the_stalled_child() {
    const CHILD: &str = "MOENET_TEST_STALLED_HIP_CHILD";
    if std::env::var_os(CHILD).is_some() {
        enable_hip_worker_watchdog();
        let w = Watch::new().unwrap();
        let _guard = w.arm();
        std::thread::sleep(Duration::from_secs(8));
        panic!("watchdog missed a stuck call");
    }
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "hip::watch::watchdog_terminates_only_the_stalled_child",
        ])
        .env(CHILD, "1")
        .env("MOENET_HIP_TIMEOUT_MS", "100")
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(124));
}
