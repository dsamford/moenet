//! Limits of the shared session report. The numbers come from other machines:
//! sums never overflow, a full report always fits into one note, and only a
//! session's own workers have a place in it.
// Verus needs `&Vec`.
#![allow(clippy::ptr_arg)]
#[allow(unused_imports)]
use vstd::prelude::*;

verus! {

/// Largest number in a report. JSON readers keep integers exact up to here.
pub const MOST: u64 = 0x1f_ffff_ffff_ffff;
/// A note has at most 64 KiB, and its frame around the report needs some.
pub const BODY: usize = 64 * 1024 - 512;
/// Upper limits in bytes for the parts of a report. A test measures them.
pub const HEAD: usize = 2048;
pub const SITE: usize = 1536;
pub const LINE: usize = 232;
pub const SITES: usize = 8;
/// Sessions that `serve` remembers, the finished ones included.
pub const OPEN: usize = 8;

pub fn fine(x: u64) -> (ok: bool)
    ensures ok == (x <= MOST),
{
    x <= MOST
}

/// A sum that stops at the limit.
pub fn add(a: u64, b: u64) -> (sum: u64)
    ensures
        sum <= MOST,
        a + b <= MOST ==> sum == a + b,
        a + b > MOST ==> sum == MOST,
{
    if a > MOST || b > MOST - a { MOST } else { a + b }
}

/// How many requests keep a line of their own.
pub fn lines(sites: usize) -> (n: usize)
    requires sites <= SITES,
    ensures
        HEAD + sites * SITE + n * LINE <= BODY,
        HEAD + sites * SITE + (n + 1) * LINE > BODY,
        n >= 200,
{
    assert(sites * SITE <= SITES * SITE) by(nonlinear_arith) requires sites <= SITES;
    let left = BODY - HEAD - sites * SITE;
    let n = left / LINE;
    assert(n * LINE <= left && (n + 1) * LINE > left) by(nonlinear_arith) requires n == left / LINE, LINE == 232;
    assert(n >= 200) by(nonlinear_arith) requires (n + 1) * LINE > left, LINE == 232, left >= 50000;
    n
}

/// Whether the numbers of a received report fit its own limits.
pub fn shape(sites: usize, ranges: usize, requests: usize) -> (ok: bool)
    ensures ok ==> 0 < sites <= SITES && ranges == sites && HEAD + sites * SITE + requests * LINE <= BODY,
{
    if sites == 0 || sites > SITES || ranges != sites { return false; }
    let n = lines(sites);
    if requests > n { return false; }
    assert(requests * LINE <= n * LINE) by(nonlinear_arith) requires requests <= n;
    true
}

/// The place of a worker in its session. None for everybody else.
#[allow(clippy::ptr_arg)] // Verus knows Vec
pub fn place(workers: &Vec<u128>, code: u128) -> (at: Option<usize>)
    ensures match at {
        Some(i) => i < workers@.len() && workers@[i as int] == code,
        None => !workers@.contains(code),
    },
{
    let mut i = 0;
    while i < workers.len()
        invariant i <= workers.len(), forall|j: int| 0 <= j < i ==> workers@[j] != code,
        decreases workers.len() - i,
    {
        if workers[i] == code { return Some(i); }
        i += 1;
    }
    None
}

/// Which remembered session makes room for a new one: none while there is
/// room, otherwise a finished one. Err if all are still open.
#[allow(clippy::ptr_arg)]
pub fn room(finished: &Vec<bool>) -> (r: Result<Option<usize>, ()>)
    ensures match r {
        Ok(None) => finished@.len() < OPEN,
        Ok(Some(i)) => finished@.len() >= OPEN && i < finished@.len() && finished@[i as int],
        Err(()) => finished@.len() >= OPEN && forall|j: int| 0 <= j < finished@.len() ==> !finished@[j],
    },
{
    if finished.len() < OPEN { return Ok(None); }
    let mut i = 0;
    while i < finished.len()
        invariant i <= finished.len(), finished@.len() >= OPEN, forall|j: int| 0 <= j < i ==> !finished@[j],
        decreases finished.len() - i,
    {
        if finished[i] { return Ok(Some(i)); }
        i += 1;
    }
    Err(())
}

} // verus!

#[allow(dead_code)]
pub fn check() {
    assert!(fine(MOST) && !fine(MOST + 1));
    assert!(add(MOST - 1, 1) == MOST && add(MOST, 1) == MOST && add(u64::MAX, u64::MAX) == MOST && add(2, 3) == 5);
    for sites in 0..=SITES {
        let n = lines(sites);
        assert!(shape(sites, sites, n) == (sites > 0) && !shape(sites, sites, n + 1));
    }
    assert!(!shape(SITES + 1, SITES + 1, 0) && !shape(2, 1, 0) && !shape(1, 1, usize::MAX));
    assert!(place(&vec![5, 7], 7) == Some(1) && place(&vec![5, 7], 6).is_none());
    assert!(room(&vec![false; OPEN - 1]) == Ok(None) && room(&vec![false; OPEN]) == Err(()));
    let mut all = vec![false; OPEN];
    all[3] = true;
    assert!(room(&all) == Ok(Some(3)));
}
