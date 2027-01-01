//! Policy model for one HIP peer transfer after the last submission attempt.
//! Both streams are closed to further work for the duration of this drain.
//! Models the verifier's byte coverage and host acceptance of status words.
//! Assumes faithful kernel execution, data visibility and HIP reporting.
//! Driver calls, clocks, signal delivery and the actual ownership of streams
//! and allocations are outside this proof.
use vstd::prelude::*;

verus! {

/// Every byte belongs to a 16-byte comparison or the final short range.
/// Construct its workgroup, lane and grid-stride iteration. Both the
/// status index and the final loop increment fit their respective buffers
/// and arithmetic widths, including a partial last workgroup.
proof fn compare_byte(groups: int, len: int, byte: int)
    requires 1 <= groups <= 256, 0 <= byte < len <= i64::MAX,
    ensures ({
        let stride = groups * 4096;
        let local = byte % stride;
        let group = local / 4096;
        let lane = (local % 4096) / 16;
        let first = stride * (byte / stride) + (group * 256 + lane) * 16;
        &&& 0 <= group < groups && 0 <= lane < 256
        &&& 0 <= group * 8 && group * 8 + 8 <= 2048
        &&& 0 <= first <= byte < first + 16
        &&& first < len && first + stride <= u64::MAX
    }),
{
    let stride = groups * 4096;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(byte, stride);
    vstd::arithmetic::div_mod::lemma_mod_bound(byte, stride);
    assert(0 <= stride * (byte / stride)) by(nonlinear_arith)
        requires stride > 0, byte / stride >= 0;
}

/// Zero (cleared, missing, or rejected status) and a previous launch's
/// acknowledgement cannot stand in for the current copy's stamp.
fn checked_status(serial: u64, marks: &[u64]) -> (ok: bool)
    ensures
        ok == (serial < u64::MAX && 1 <= marks.len() <= 256
           && forall|i:int| 0 <= i < marks.len() ==> #[trigger] marks[i] == u64::MAX - serial),
        ok ==> forall|i:int| 0 <= i < marks.len() ==> #[trigger] marks[i] > 0,
{
    let expected = u64::MAX - serial;
    if expected == 0 || marks.len() == 0 || marks.len() > 256 { return false; }
    let mut i = 0usize;
    while i < marks.len()
        invariant
            i <= marks.len(),
            expected == u64::MAX - serial,
            forall|j:int| 0 <= j < i ==> #[trigger] marks[j] == expected,
        decreases marks.len() - i,
    {
        if marks[i] != expected {
            assert(!(forall|j:int| 0 <= j < marks.len() ==> #[trigger] marks[j] == u64::MAX - serial)) by {
                if forall|j:int| 0 <= j < marks.len() ==> #[trigger] marks[j] == u64::MAX - serial {
                    assert(marks[i as int] == expected);
                }
            }
            return false;
        }
        i += 1;
    }
    true
}

/// None means keep polling. Some(false) is a terminal, uncertain drain.
/// Cancellation suppresses publication without breaking the drain. A
/// separate bounded shutdown interval starts when stop is observed.
pub fn poll(status: i32, expired: bool, stop_ms: Option<u64>) -> (result: Option<bool>)
    ensures
        (result == Some(true)) == (status == 0 && !expired
            && (stop_ms.is_some() ==> stop_ms.unwrap() < 20000)),
        result.is_none() == (status == 600 && !expired
            && (stop_ms.is_some() ==> stop_ms.unwrap() < 20000)),
        (status != 0 && status != 600) ==> result == Some(false),
{
    let deadline = expired || match stop_ms { Some(ms) => ms >= 20000, None => false };
    if deadline {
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
    fn observe(&mut self, source: bool, result: Option<bool>, cancelled: bool)
        ensures
            final(self).quarantined == (old(self).quarantined || result == Some(false)),
            final(self).failed == (old(self).failed || final(self).quarantined || cancelled),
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
        if self.quarantined || cancelled {
            self.failed = true;
        }
    }

    fn release(&self) -> (allowed: bool)
        ensures allowed == (self.source_idle && self.destination_idle && !self.quarantined),
    {
        !self.quarantined && self.source_idle && self.destination_idle
    }

    fn publish(&self, bytes_match: bool) -> (allowed: bool)
        ensures
            allowed == (bytes_match && !self.failed && self.source_idle && self.destination_idle
                && !self.quarantined),
    {
        bytes_match && !self.failed && self.release()
    }
}

/// Either owner may be dropped first. Re-observing that stream alone never
/// releases the pair. Even two successful drains cannot resurrect a bad copy.
pub fn drain_pair(
    forward: bool, copy: bool, reverse: bool, source_first: bool,
    first: Option<bool>, second: Option<bool>, cancelled: bool, bytes_match: bool,
) -> (out: (bool, bool))
    ensures
        out.0 == (first == Some(true) && second == Some(true)),
        out.1 == (out.0 && forward && copy && reverse && !cancelled && bytes_match),
{
    let mut pair = Pair::begin(forward, copy, reverse);
    pair.observe(source_first, first, cancelled);
    let early = (pair.release(), pair.publish(bytes_match));
    assert(!early.0 && !early.1);
    pair.observe(!source_first, second, false);
    (pair.release(), pair.publish(bytes_match))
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
    assert!(!checked_status(0, &[]));
    assert!(!checked_status(0, &[u64::MAX; 257]));
    assert!(!checked_status(u64::MAX, &[0]));
    for n in 1..=256 {
        let mut marks = vec![u64::MAX; n];
        assert!(checked_status(0, &marks));
        assert!(!checked_status(1, &marks));
        marks[n - 1] = 0;
        assert!(!checked_status(0, &marks));
    }
    assert!(!drain_group(&[]));
    for n in 1..=6 {
        for mask in 0..(1 << n) {
            let idle: Vec<bool> = (0..n).map(|i| mask & (1 << i) != 0).collect();
            assert_eq!(drain_group(&idle), mask == (1 << n) - 1);
        }
    }
    let codes = [0, 1, 600, 601, -1, i32::MIN, i32::MAX];
    for delay in [0, 1, 19999, 20000, 20001, u64::MAX] {
        assert_eq!(poll(0, false, Some(delay)), Some(delay < 20000));
        assert_eq!(poll(600, false, Some(delay)), (delay >= 20000).then_some(false));
    }
    for flags in 0..512 {
        let a = flags & 1 != 0;
        let b = flags & 2 != 0;
        let c = flags & 4 != 0;
        let source_first = flags & 8 != 0;
        for i in codes {
            let cancel_first = flags & 32 != 0;
            let cancel_second = flags & 128 != 0;
            let bytes_match = flags & 256 == 0;
            let first = poll(i, flags & 16 != 0, cancel_first.then_some(0));
            for j in codes {
                let second = poll(j, flags & 64 != 0, cancel_second.then_some(0));
                let live = flags & 80 == 0;
                let safe = live && (i, j) == (0, 0);
                let cancelled = cancel_first || cancel_second;
                assert_eq!(drain_pair(a, b, c, source_first, first, second, cancelled, bytes_match),
                    (safe, safe && flags & 7 == 7 && !cancelled && bytes_match));
                let mut pair = Pair::begin(a, b, c);
                pair.observe(source_first, first, cancel_first);
                pair.observe(source_first, second, cancel_second);
                assert!(!pair.release() && !pair.publish(bytes_match));
                // Simulate stale successes arriving after a terminal failure.
                pair.observe(true, Some(true), false);
                pair.observe(false, Some(true), false);
                let certain = live && [0, 600].contains(&i) && [0, 600].contains(&j);
                assert_eq!(pair.release(), certain);
                assert_eq!(pair.publish(bytes_match), certain && flags & 7 == 7 && !cancelled && bytes_match);
            }
        }
    }
    println!("Passed HIP peer drop orders, silent losses, stop deadlines and group drains up to six streams.");
}
