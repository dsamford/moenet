//! A queue and every stream still able to read its buffers form one
//! outstanding transfer group. Hosts cannot be sent between threads.
//! No stream can receive another command during a drain.
use super::{Ptr, Result};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    time::{Duration, Instant},
};

pub(super) struct Queue {
    pub ordinal: i32,
    pub stream: Ptr,
    // Strong edges keep every handle accounted for until drain or quarantine.
    peers: RefCell<Vec<Rc<Queue>>>,
    failed: Cell<bool>,
    quarantined: Cell<bool>,
    closed: Cell<bool>,
}

impl Queue {
    pub fn new(ordinal: i32, stream: Ptr) -> Rc<Self> {
        Rc::new(Self {
            ordinal,
            stream,
            peers: RefCell::new(Vec::new()),
            failed: Cell::new(false),
            quarantined: Cell::new(false),
            closed: Cell::new(false),
        })
    }

    pub fn ready(&self) -> Result<()> {
        if self.failed.get() {
            return Err(format!("HIP queue {} failed, retire worker", self.ordinal));
        }
        if super::watch::cancelled() {
            return Err("HIP work cancelled".into());
        }
        Ok(())
    }

    /// The stream is about to be destroyed. Nobody may query it again.
    pub fn close(&self) {
        self.closed.set(true);
    }
    pub fn broken(&self) -> bool {
        self.failed.get()
    }

    pub fn alone(&self) -> bool {
        self.peers.borrow().is_empty()
    }

    // Link BEFORE the first event. Even a failing driver call may already
    // have submitted work. Index by stream identity, never by PCI ordinal.
    pub fn link(self: &Rc<Self>, peer: &Rc<Self>) {
        if !peer.closed.get() && !self.peers.borrow().iter().any(|p| Rc::ptr_eq(p, peer)) {
            self.peers.borrow_mut().push(Rc::clone(peer));
            peer.peers.borrow_mut().push(Rc::clone(self));
        }
    }

    fn group(self: &Rc<Self>) -> Vec<Rc<Self>> {
        let mut all = vec![Rc::clone(self)];
        let mut i = 0;
        while i < all.len() {
            let queue = Rc::clone(&all[i]);
            for other in queue.peers.borrow().iter() {
                if !all.iter().any(|q| Rc::ptr_eq(q, other)) {
                    all.push(Rc::clone(other));
                }
            }
            i += 1;
        }
        all
    }

    pub fn reject(self: &Rc<Self>) {
        for q in self.group() {
            q.failed.set(true);
        }
    }

    /// After an ambiguous query nobody knows what the device still uses.
    pub fn quarantine(self: &Rc<Self>) {
        for q in self.group() {
            q.complete(false);
        }
    }

    // The caller selects the right device for each query. Reusing storage
    // after an ambiguous query is forbidden, including on a later Drop.
    pub fn drain(
        self: &Rc<Self>,
        timeout: Duration,
        mut query: impl FnMut(&Queue) -> Result<bool>,
        cancel: impl Fn() -> bool,
    ) -> Result<()> {
        if self.quarantined.get() {
            return Err(format!("HIP queue {} quarantined", self.ordinal));
        }
        let start = Instant::now();
        let mut budget = timeout;
        let mut stopping = false;
        let mut wait = |q: &Queue| {
            let mut polls = 0u32;
            let mut check = || {
                let elapsed = start.elapsed();
                if !stopping && cancel() {
                    // A cancellation requests shutdown. It says nothing
                    // about whether a DMA reader is still active. Drain
                    // every linked queue under the same bounded grace.
                    stopping = true;
                    budget = budget.min(elapsed.saturating_add(super::watch::STOP_DRAIN));
                }
                if elapsed >= budget {
                    Err(format!(
                        "HIP wait timed out after {} ms on device {}",
                        budget.as_millis(),
                        q.ordinal
                    ))
                } else {
                    Ok(())
                }
            };
            loop {
                check()?;
                if query(q)? {
                    return check();
                }
                // Keep short kernel waits cheap, then let other host work run.
                polls = polls.saturating_add(1);
                match polls {
                    1..=32 => std::hint::spin_loop(),
                    33..=128 => std::thread::yield_now(),
                    _ => std::thread::sleep(Duration::from_micros(100)),
                }
            }
        };
        // Avoid a graph allocation on the normal single-device / staged path.
        if self.peers.borrow().is_empty() {
            let result = wait(self);
            self.complete(result.is_ok());
            return result;
        }
        let all = self.group();
        let result = all.iter().try_for_each(|q| wait(q));
        for q in all {
            q.complete(result.is_ok());
        }
        result
    }

    fn complete(&self, safe: bool) {
        if !safe {
            self.failed.set(true);
            self.quarantined.set(true);
        }
        self.peers.borrow_mut().clear();
    }
}

// HIP 6, 7 and 10.1 have only one retryable stream-query result.
pub(super) fn query_status(device: i32, status: i32) -> Result<bool> {
    match status {
        0 => Ok(true),
        600 => Ok(false), // hipErrorNotReady
        other => Err(format!(
            "HIP stream query failed on device {device} ({other})"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pair() -> [Rc<Queue>; 2] {
        let a = Queue::new(0, std::ptr::null_mut());
        let b = Queue::new(1, std::ptr::null_mut());
        a.link(&b);
        [a, b]
    }
    const LIMIT: Duration = Duration::from_secs(1);

    #[test]
    fn both_streams_confirmed_before_either_release_on_partial_submission() {
        for first in 0..2 {
            let q = pair();
            q[0].reject();
            let mut calls = vec![];
            q[first]
                .drain(
                    LIMIT,
                    |s| {
                        calls.push(s.ordinal);
                        query_status(s.ordinal, if calls.len() % 2 == 0 { 0 } else { 600 })
                    },
                    || false,
                )
                .unwrap();
            let a = first as i32;
            assert_eq!(calls, [a, a, 1 - a, 1 - a]);
            for s in q {
                assert!(s.ready().is_err());
                assert!(!s.quarantined.get());
                assert!(s.peers.borrow().is_empty());
            }
        }
    }

    #[test]
    fn stream_fault_or_timeout_never_releases_either_side() {
        for first in 0..2 {
            for code in [600, 700, 1, -1] {
                let q = pair();
                let timeout = if code == 600 {
                    Duration::from_millis(3)
                } else {
                    LIMIT
                };
                let err = q[first]
                    .drain(
                        timeout,
                        |s| {
                            query_status(
                                s.ordinal,
                                if s.ordinal == first as i32 { 0 } else { code },
                            )
                        },
                        || false,
                    )
                    .unwrap_err();
                assert!(err.contains(if code == 600 {
                    "timed out"
                } else {
                    "query failed"
                }));
                for s in q {
                    assert!(s.ready().is_err());
                    assert!(s
                        .drain(LIMIT, |_| panic!("unsafe retry"), || false)
                        .is_err());
                    assert!(s.quarantined.get());
                }
            }
        }
    }

    #[test]
    fn stop_during_last_query_allows_confirmed_group_release() {
        let [a, b] = pair();
        let c = Queue::new(2, std::ptr::null_mut());
        c.link(&b);
        b.link(&c);
        let cancelled = Cell::new(false);
        a.drain(
            LIMIT,
            |s| {
                cancelled.set(s.ordinal == 2);
                Ok(true)
            },
            || cancelled.get(),
        )
        .unwrap();
        assert!(cancelled.get());
        for s in [a, b, c] {
            assert!(!s.quarantined.get());
            assert!(!s.failed.get());
            assert_eq!(Rc::strong_count(&s), 1);
        }
    }

    #[test]
    fn stop_waits_for_half_second_of_healthy_inflight_work() {
        let [a, b] = pair();
        let stopped = Cell::new(false);
        let mut observed = [false; 2];
        let start = Instant::now();
        let running = Duration::from_millis(500);
        a.drain(
            Duration::from_secs(10),
            |q| {
                stopped.set(true);
                let idle = q.ordinal == 0 || start.elapsed() >= running;
                observed[q.ordinal as usize] = idle;
                Ok(idle)
            },
            || stopped.get(),
        )
        .unwrap();
        assert!(stopped.get() && start.elapsed() >= running);
        assert_eq!(observed, [true; 2]);
        for q in [a, b] {
            assert!(!q.quarantined.get() && !q.failed.get());
            assert!(q.peers.borrow().is_empty());
        }
    }

    #[test]
    fn stopped_queue_still_quarantines_on_real_timeout_or_fault() {
        for code in [600, 700] {
            let [a, b] = pair();
            let limit = if code == 600 {
                Duration::from_millis(3)
            } else {
                LIMIT
            };
            let err = a
                .drain(limit, |q| query_status(q.ordinal, code), || true)
                .unwrap_err();
            assert!(err.contains(if code == 600 {
                "timed out"
            } else {
                "query failed"
            }));
            for q in [a, b] {
                assert!(q.failed.get() && q.quarantined.get());
                assert!(q.drain(LIMIT, |_| panic!("unsafe retry"), || true).is_err());
            }
        }
    }
}
