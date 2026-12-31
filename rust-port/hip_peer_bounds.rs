//! Policy model for one HIP peer transfer after the last submission attempt.
//! Both streams are closed to further work for the duration of this drain.
//! HIP status reporting, driver calls, clocks, signal delivery and the actual
//! ownership of streams and allocations are outside this proof.
use vstd::prelude::*;

verus! {

/// None means keep polling. Some(false) is a terminal, uncertain drain.
/// An expired or cancelled query cannot establish idleness, even at status 0.
pub fn poll(status: i32, expired: bool, cancelled: bool) -> (result: Option<bool>)
    ensures
        (result == Some(true)) == (!expired && !cancelled && status == 0),
        result.is_none() == (!expired && !cancelled && status == 600),
        (result == Some(false)) == (expired || cancelled || (status != 0 && status != 600)),
{
    if expired || cancelled {
        Some(false)
    } else if status == 600 {
        None
    } else {
        Some(status == 0)
    }
}

/// A failed enqueue or fence invalidates the result, even when both queues
/// can later be drained safely. An uncertain drain also forbids release.
struct Pair {
    source_idle: bool,
    destination_idle: bool,
    failed: bool,
    quarantined: bool,
}

impl Pair {
    fn begin(forward: bool, copy: bool, reverse: bool) -> (s: Self)
        ensures
            !s.source_idle && !s.destination_idle && !s.quarantined,
            s.failed == !(forward && copy && reverse),
    {
        Self {
            source_idle: false,
            destination_idle: false,
            failed: !(forward && copy && reverse),
            quarantined: false,
        }
    }

    /// Evidence from one endpoint can never discharge the other endpoint.
    /// These postconditions apply at every step, including repeated polls.
    fn observe(&mut self, source: bool, result: Option<bool>)
        ensures
            final(self).quarantined == (old(self).quarantined || result == Some(false)),
            final(self).failed == (old(self).failed || final(self).quarantined),
            final(self).source_idle == (old(self).source_idle
                || (!old(self).quarantined && source && result == Some(true))),
            final(self).destination_idle == (old(self).destination_idle
                || (!old(self).quarantined && !source && result == Some(true))),
            old(self).quarantined ==> final(self).quarantined && final(self).failed,
            old(self).failed ==> final(self).failed,
    {
        if !self.quarantined {
            match result {
                None => {},
                Some(false) => self.quarantined = true,
                Some(true) => {
                    if source {
                        self.source_idle = true;
                    } else {
                        self.destination_idle = true;
                    }
                },
            }
        }
        if self.quarantined {
            self.failed = true;
        }
    }

    fn release(&self) -> (allowed: bool)
        ensures allowed == (self.source_idle && self.destination_idle && !self.quarantined),
    {
        !self.quarantined && self.source_idle && self.destination_idle
    }

    fn publish(&self) -> (allowed: bool)
        ensures
            allowed == (!self.failed && self.source_idle && self.destination_idle
                && !self.quarantined),
    {
        !self.failed && self.release()
    }
}

/// Either owner may be dropped first. Re-observing that stream alone never
/// releases the pair. Even two successful drains cannot resurrect a bad copy.
pub fn drain_pair(
    forward: bool, copy: bool, reverse: bool, source_first: bool,
    first: Option<bool>, second: Option<bool>,
) -> (out: (bool, bool))
    ensures
        out.0 == (first == Some(true) && second == Some(true)),
        out.1 == (out.0 && forward && copy && reverse),
{
    let mut pair = Pair::begin(forward, copy, reverse);
    pair.observe(source_first, first);
    let early = (pair.release(), pair.publish());
    assert(!early.0 && !early.1);
    pair.observe(!source_first, second);
    (pair.release(), pair.publish())
}

/// A stream can participate in several peer copies. Model the single release
/// decision for the entire connected component. The caller must enumerate
/// every linked queue and supply one terminal wait result per queue.
pub fn drain_group(idle: &[bool]) -> (release_all: bool)
    ensures
        release_all == (idle.len() > 0
            && forall|i: int| 0 <= i < idle.len() ==> #[trigger] idle[i]),
{
    let mut i = 0usize;
    while i < idle.len()
        invariant
            i <= idle.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] idle[j],
        decreases idle.len() - i,
    {
        if !idle[i] {
            assert(!(forall|j: int| 0 <= j < idle.len() ==> #[trigger] idle[j])) by {
                if forall|j: int| 0 <= j < idle.len() ==> #[trigger] idle[j] {
                    assert(idle[i as int]);
                }
            }
            return false;
        }
        i += 1;
    }
    i > 0
}

}

// Offline regression checks use HIP's numeric statuses, including unexpected
// codes. No HIP runtime is loaded and no query is issued on a real device.
pub fn check() {
    assert!(!drain_group(&[]));
    for n in 1..=6 {
        for mask in 0..(1 << n) {
            let idle: Vec<bool> = (0..n).map(|i| mask & (1 << i) != 0).collect();
            assert_eq!(drain_group(&idle), mask == (1 << n) - 1);
        }
    }
    let codes = [0, 1, 600, 601, -1, i32::MIN, i32::MAX];
    for flags in 0..256 {
        let a = flags & 1 != 0;
        let b = flags & 2 != 0;
        let c = flags & 4 != 0;
        let source_first = flags & 8 != 0;
        for i in codes {
            let first = poll(i, flags & 16 != 0, flags & 32 != 0);
            for j in codes {
                let second = poll(j, flags & 64 != 0, flags & 128 != 0);
                let safe = flags < 16 && (i, j) == (0, 0);
                assert_eq!(drain_pair(a, b, c, source_first, first, second),
                    (safe, safe && flags & 7 == 7));
                let mut pair = Pair::begin(a, b, c);
                pair.observe(source_first, first);
                pair.observe(source_first, second);
                assert!(!pair.release() && !pair.publish());
                // Simulate stale successes arriving after a terminal failure.
                pair.observe(true, Some(true));
                pair.observe(false, Some(true));
                let certain = flags < 16 && [0, 600].contains(&i) && [0, 600].contains(&j);
                assert_eq!(pair.release(), certain);
                assert_eq!(pair.publish(), certain && flags & 7 == 7);
            }
        }
    }
    println!("Passed HIP peer drop orders, sticky failures and group drains up to six streams.");
}
