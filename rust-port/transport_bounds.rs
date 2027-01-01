//! Transport decision model. Inputs are the TLS verifier's decisions, the
//! observed leaf digest, parsed headers and monotonic elapsed times. This
//! does not prove the provider, asynchronous I/O or process scheduling.
use vstd::prelude::*;

verus! {

/// Equality of public DER fingerprints, conditional on correct digest
/// computation. Absence, truncation and extension are all rejected.
fn same_pin(expected: &[u8], observed: &[u8]) -> (ok: bool)
    ensures ok == (expected.len() == 32 && expected@ == observed@),
{
    if expected.len() != 32 || observed.len() != 32 { return false; }
    let mut i = 0usize;
    while i < 32
        invariant
            i <= 32, expected.len() == 32, observed.len() == 32,
            forall|j:int| 0 <= j < i ==> expected@[j] == observed@[j],
        decreases 32 - i,
    {
        if expected[i] != observed[i] { return false; }
        i += 1;
    }
    assert(expected@ =~= observed@);
    true
}

/// The chain protocol has no prefill admission exchange. Both prefill
/// versions must match the plan in addition to authenticating the peer.
struct Evidence {
    mutual_tls13: bool,
    exact_san: bool,
    matching_alpn: bool,
    prefill: bool,
    plan_match: bool,
}

impl Evidence {
    spec fn accepted(self, expected: Seq<u8>, observed: Seq<u8>) -> bool {
        self.mutual_tls13 && self.exact_san && self.matching_alpn
            && expected.len() == 32 && expected == observed
            && (!self.prefill || self.plan_match)
    }
}

struct Listener {
    active: u8,
    chosen: bool,
}

impl Listener {
    spec fn valid(self) -> bool {
        self.active <= 8 && (self.chosen ==> self.active == 0)
    }

    /// A full pool cannot admit another unauthenticated connection.
    fn reserve(&mut self, open: bool) -> (ok: bool)
        requires old(self).valid(),
        ensures
            final(self).valid(),
            ok == (open && !old(self).chosen && old(self).active < 8),
            ok ==> final(self).active == old(self).active + 1 && !final(self).chosen,
            !ok ==> *final(self) == *old(self),
    {
        if !open || self.chosen || self.active == 8 { return false; }
        self.active += 1;
        true
    }

    /// A failed or expired candidate releases one slot. A winner closes
    /// admission and cancels the remaining attempts as one logical step.
    fn resolve(&mut self, evidence: &Evidence, expected: &[u8], observed: &[u8],
               before_login_timeout: bool, before_overall_timeout: bool) -> (won: bool)
        requires old(self).valid(), old(self).active > 0,
        ensures
            final(self).valid(),
            won == (before_login_timeout && before_overall_timeout
                && evidence.accepted(expected@, observed@)),
            final(self).chosen == won,
            !won ==> final(self).active + 1 == old(self).active && final(self).active < 8,
    {
        if before_login_timeout && before_overall_timeout && evidence.mutual_tls13
            && evidence.exact_san && evidence.matching_alpn
            && (!evidence.prefill || evidence.plan_match) && same_pin(expected, observed) {
            self.active = 0;
            self.chosen = true;
            true
        } else {
            self.active -= 1;
            false
        }
    }
}

/// Durations in milliseconds after default selection. Legacy byte streams
/// carry no transport heartbeat. v2 reserves at least three beats per idle
/// interval. This does not guarantee timely delivery.
fn limits(idle: u64, handshake: u64, shutdown: u64, framed: bool, beat: Option<u64>) -> (ok: bool)
    ensures
        ok == (1 <= idle <= 600000 && 1 <= handshake <= 10000 && 1 <= shutdown <= 60000
            && framed == beat.is_some() && (beat.is_some() ==> 1 <= beat.unwrap() && 3 * beat.unwrap() <= idle)),
{
    if idle == 0 || idle > 600000 || handshake == 0 || handshake > 10000
        || shutdown == 0 || shutdown > 60000 { return false; }
    match beat {
        Some(dt) => framed && dt > 0 && dt <= idle / 3,
        None => !framed,
    }
}

/// One v2 receive direction, after reading the big-endian length and any
/// data it declares. A zero-length control can never inject worker bytes.
/// An invalid frame or an expired timer ends this direction without output.
fn deliver(closed: &mut bool, length: u32, received: u32, elapsed: u64, idle: u64)
    -> (forwarded: Option<u32>)
    ensures
        forwarded.is_some() == (!*old(closed) && elapsed < idle
            && ((length <= 65536 && received == length)
                || (length == u32::MAX && received == 0))),
        forwarded.is_some() ==> forwarded.unwrap() == received && received <= 65536,
        forwarded.is_some() && (length == 0 || length == u32::MAX) ==> forwarded.unwrap() == 0,
        *final(closed) == (forwarded.is_none() || length == u32::MAX),
        *old(closed) ==> *final(closed) && forwarded.is_none(),
{
    if *closed || elapsed >= idle {
        *closed = true;
        return None;
    }
    if length == u32::MAX {
        *closed = true;
        return if received == 0 { Some(0) } else { None };
    }
    if length > 65536 || received != length {
        *closed = true;
        return None;
    }
    Some(received)
}

/// A supervisor owns its child until a wait completes. Track observation
/// of exit separately from initiating termination. Progress depends on the
/// OS eventually returning a wait result, even after a forced stop.
struct Child {
    input_closed: bool,
    forced: bool,
    reaped: bool,
}

impl Child {
    fn close_input(&mut self)
        ensures final(self).input_closed, final(self).forced == old(self).forced,
            final(self).reaped == old(self).reaped,
    {
        self.input_closed = true;
    }

    /// Elapsed is measured from input closure. Exit observation wins over
    /// an expired grace period, including during an active relay.
    fn step(&mut self, waited: bool, elapsed: u128, grace: u128) -> (force_now: bool)
        requires grace >= 1,
        ensures
            final(self).input_closed == old(self).input_closed,
            final(self).reaped == (old(self).reaped || waited),
            final(self).forced == (old(self).forced || force_now),
            force_now == (old(self).input_closed && !old(self).forced
                && !old(self).reaped && !waited && elapsed >= grace),
            force_now ==> !final(self).reaped,
            old(self).reaped ==> *final(self) == *old(self),
    {
        if waited { self.reaped = true; }
        if self.input_closed && !self.reaped && !self.forced && elapsed >= grace {
            self.forced = true;
            return true;
        }
        false
    }

    /// Closing a child's stdout alone cannot authorize a clean tunnel FIN.
    fn clean_fin(&self, stdout_eof: bool, success: bool) -> (permit: bool)
        ensures permit == (stdout_eof && self.input_closed && !self.forced && self.reaped && success),
    {
        stdout_eof && self.input_closed && !self.forced && self.reaped && success
    }
}

/// A late supervisor wakeup can delay SIGTERM. The OS observation here
/// is the successful signal time relative to stdin closure. Even a signal
/// past the planned deadline must leave the worker its full drain window.
fn force_deadline(grace: u64, signalled: Option<u64>) -> (deadline: u128)
    requires 1 <= grace <= 60000,
    ensures
        deadline >= grace,
        signalled.is_none() ==> deadline == grace,
        signalled.is_some() ==> deadline >= signalled.unwrap() + 20000,
        deadline > grace ==> signalled.is_some() && deadline == signalled.unwrap() + 20000,
{
    let grace = grace as u128;
    match signalled {
        Some(t) => {
            let after = t as u128 + 20000;
            if after > grace { after } else { grace }
        }
        None => grace,
    }
}

/// Successful wait is the only terminal transition. A kill request alone
/// cannot discharge the obligation to reap.
fn shutdown(grace: u64, signalled: Option<u64>, exited_early: bool, final_wait: bool)
    -> (out: (bool, bool))
    requires 1 <= grace <= 60000,
    ensures out.0 == !exited_early, out.1 == (exited_early || final_wait),
{
    let grace = force_deadline(grace, signalled);
    let mut worker = Child { input_closed: false, forced: false, reaped: false };
    let premature = worker.step(false, grace, grace);
    assert(!premature);
    worker.close_input();
    let early = worker.step(exited_early, grace - 1, grace);
    assert(!early);
    let forced = worker.step(false, grace, grace);
    if forced {
        assert(!worker.reaped);
        let repeated = worker.step(final_wait, grace, grace);
        assert(!repeated);
    }
    let clean = worker.clean_fin(true, true);
    assert(clean == exited_early);
    let failed = worker.clean_fin(true, false);
    assert(!failed);
    (worker.forced, worker.reaped)
}

}

pub fn check() {
    let pin = [13u8; 32];
    for flags in 0..128 {
        let e = Evidence {
            mutual_tls13: flags & 1 != 0,
            exact_san: flags & 2 != 0,
            matching_alpn: flags & 4 != 0,
            prefill: flags & 8 != 0,
            plan_match: flags & 16 != 0,
        };
        for changed in 0..=32 {
            let mut observed = pin;
            if changed < 32 { observed[changed] ^= 1; }
            let mut pool = Listener { active: 0, chosen: false };
            for _ in 0..8 { assert!(pool.reserve(true)); }
            assert!(!pool.reserve(true));
            let ok = pool.resolve(&e, &pin, &observed, flags & 32 != 0, flags & 64 != 0);
            assert_eq!(ok, flags & 103 == 103 && (!e.prefill || e.plan_match) && changed == 32);
            assert_eq!(pool.reserve(true), !ok);
        }
    }
    assert!(!same_pin(&[], &[]));
    assert!(!same_pin(&pin, &pin[..31]));
    assert!(!same_pin(&pin, &[13; 33]));
    for idle in [0, 1, 2, 3, 4, 999, 600000, 600001, u64::MAX] {
        for interval in [0, 1, idle/3, idle/3 + 1, u64::MAX] {
            let valid = interval > 0 && 3 * interval as u128 <= idle as u128 && idle <= 600000;
            assert_eq!(limits(idle, 3000, 30000, true, Some(interval)), valid);
            assert!(!limits(idle, 3000, 30000, false, Some(interval)));
        }
    }
    assert!(limits(1, 10000, 60000, false, None));
    assert!(!limits(1, 10001, 60000, false, None));
    assert!(!limits(1, 10000, 60001, false, None));
    for length in [0, 1, 65535, 65536, 65537, u32::MAX - 1, u32::MAX] {
        for received in [0, 1, 65535, 65536, 65537, u32::MAX] {
            for elapsed in [0, 29, 30, 31, u64::MAX] {
                let mut closed = false;
                let bytes = deliver(&mut closed, length, received, elapsed, 30);
                let valid = elapsed < 30 && ((length == received && length <= 65536)
                    || (length == u32::MAX && received == 0));
                assert_eq!(bytes, valid.then_some(received));
                assert_eq!(deliver(&mut closed, 0, 0, 0, 30).is_some(), valid && length != u32::MAX);
            }
        }
    }
    for grace in [1, 5000, 25000, 30000, 60000] {
        for signal in [None, Some(5000), Some(15000), Some(u64::MAX)] {
            assert_eq!(force_deadline(grace,signal),
                (grace as u128).max(signal.map_or(0, |ms| ms as u128 + 20000)));
            for early in [true, false] {
                for waited in [true, false] {
                    assert_eq!(shutdown(grace, signal, early, waited), (!early, early || waited));
                }
            }
        }
    }
    println!("Passed admission slots, certificate pins, framing, deadlines and child shutdown.");
}
