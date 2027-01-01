// Which layers each machine gets, checked before anything starts. Used by the
// controller on both sides and proven with Verus.
#![allow(clippy::ptr_arg, clippy::len_zero)]
#[allow(unused_imports)]
use vstd::prelude::*;

verus! {

/// Routed layers [first, end) on one card. Its engine said that ranges from
/// `first` fit up to `most`.
#[derive(Clone, Copy)]
pub struct Part { pub first: usize, pub end: usize, pub most: usize }

pub open spec fn has(p: Part, layer: int) -> bool { p.first <= layer < p.end }

pub open spec fn adjacent(s: Seq<Part>, n: int) -> bool {
    &&& s.len() > 0 && s[0].first == 0 && s[s.len() - 1].end == n
    &&& forall|i: int| 0 <= i < s.len() ==> (#[trigger] s[i]).first < s[i].end && s[i].end <= s[i].most
    &&& forall|i: int| 1 <= i < s.len() ==> (#[trigger] s[i]).first == s[i - 1].end
}

/// Every layer once, in order, and no card with more than fits.
pub fn complete(parts: &Vec<Part>, n: usize) -> (ok: bool)
    ensures ok == adjacent(parts@, n as int),
{
    let mut i = 0;
    let mut at = 0;
    while i < parts.len()
        invariant
            i <= parts.len(),
            i == 0 ==> at == 0,
            i > 0 ==> parts@[0].first == 0 && at == parts@[i - 1].end,
            forall|j: int| 0 <= j < i ==> (#[trigger] parts@[j]).first < parts@[j].end && parts@[j].end <= parts@[j].most,
            forall|j: int| 1 <= j < i ==> (#[trigger] parts@[j]).first == parts@[j - 1].end,
        decreases parts.len() - i,
    {
        let p = parts[i];
        if p.first != at || p.first >= p.end || p.end > p.most {
            proof { let q = parts@[i as int]; assert(q == p); }
            return false;
        }
        at = p.end;
        i += 1;
    }
    parts.len() > 0 && at == n
}

proof fn ordered(s: Seq<Part>, n: int, i: int, j: int)
    requires adjacent(s, n), 0 <= i < j < s.len(),
    ensures s[i].end <= s[j].first,
    decreases j - i,
{
    assert(s[j].first == s[j - 1].end);
    assert(s[j - 1].first < s[j - 1].end);
    if i < j - 1 { ordered(s, n, i, j - 1); }
}

proof fn reaches(s: Seq<Part>, n: int, layer: int, i: int) -> (at: int)
    requires adjacent(s, n), 0 <= i < s.len(), 0 <= layer < s[i].end,
    ensures 0 <= at < s.len(), has(s[at], layer),
    decreases i,
{
    if s[i].first <= layer { i } else {
        assert(s[i].first == s[i - 1].end);
        reaches(s, n, layer, i - 1)
    }
}

/// What `complete` means: exactly one card has each layer.
pub proof fn exactly_once(s: Seq<Part>, n: int, layer: int) -> (at: int)
    requires adjacent(s, n), 0 <= layer < n,
    ensures
        0 <= at < s.len(), has(s[at], layer),
        forall|j: int| 0 <= j < s.len() && has(#[trigger] s[j], layer) ==> j == at,
{
    let at = reaches(s, n, layer, s.len() - 1);
    assert forall|j: int| 0 <= j < s.len() && has(#[trigger] s[j], layer) implies j == at by {
        if j < at { ordered(s, n, j, at); }
        if at < j { ordered(s, n, at, j); }
    }
    at
}

/// For each layer, where the longest range from there ends. Another machine
/// wrote this list.
pub open spec fn table(ends: Seq<usize>, n: int) -> bool {
    &&& ends.len() == n
    &&& forall|i: int| 0 <= i < n ==> i <= #[trigger] ends[i] <= n
}

pub fn sound(ends: &Vec<usize>, n: usize) -> (ok: bool)
    ensures ok == table(ends@, n as int),
{
    if ends.len() != n { return false; }
    let mut i = 0;
    while i < n
        invariant
            i <= n, ends.len() == n,
            forall|j: int| 0 <= j < i ==> j <= #[trigger] ends@[j] <= n,
        decreases n - i,
    {
        let e = ends[i];
        if e < i || e > n {
            proof { assert(ends@[i as int] == e); }
            return false;
        }
        i += 1;
    }
    true
}

pub open spec fn two_power(c: u32) -> bool { c & sub(c, 1) == 0 }

/// The worker's own check of what a coordinator asks for.
pub fn allowed(first: usize, end: usize, n: usize, capacity: u32, most: u32) -> (ok: bool)
    ensures ok == (0 < first && first < end && end <= n && 4096 <= capacity && capacity <= most && two_power(capacity)),
{
    0 < first && allowed_flash(first, end, n, capacity, most)
}

/// Flash keeps its embedding, prefix, suffix and head locally even when
/// workers own every routed layer. Zero here is a routed ordinal, not block 0.
pub fn allowed_flash(first: usize, end: usize, n: usize, capacity: u32, most: u32) -> (ok: bool)
    ensures ok == (first < end && end <= n && 4096 <= capacity && capacity <= most && two_power(capacity)),
{
    first < end && end <= n && 4096 <= capacity && capacity <= most
        && capacity & (capacity - 1) == 0
}

/// Where a worker's range changes from one of its cards to the next.
pub open spec fn inside(cuts: Seq<usize>, first: int, end: int) -> bool {
    &&& forall|i: int| 0 <= i < cuts.len() ==> first < #[trigger] cuts[i] < end
    &&& forall|i: int, j: int| 0 <= i < j < cuts.len() ==> cuts[i] < cuts[j]
}

/// With increasing cuts inside of the range, every card has at least one
/// block, and no two cards have the same one.
pub fn rising(cuts: &Vec<usize>, first: usize, end: usize) -> (ok: bool)
    ensures ok == inside(cuts@, first as int, end as int),
{
    let mut at = first;
    let mut i = 0;
    while i < cuts.len()
        invariant
            i <= cuts.len(),
            at == if i == 0 { first } else { cuts@[i - 1] },
            forall|j: int| 0 <= j < i ==> first < #[trigger] cuts@[j] < end,
            forall|j: int, k: int| 0 <= j < k < i ==> cuts@[j] < cuts@[k],
        decreases cuts.len() - i,
    {
        let c = cuts[i];
        if c <= at || c >= end {
            proof {
                assert(cuts@[i as int] == c);
                if i > 0 { assert(cuts@[i - 1] == at); }
            }
            return false;
        }
        at = c;
        i += 1;
    }
    true
}

} // verus!

#[allow(dead_code)]
pub fn check() {
    // Flash has 36 routed layers. Exercise all coordinator/worker cuts,
    // including the last group beyond Nano's reach.
    assert!(allowed_flash(0, 36, 36, 4096, 4096));
    assert!(complete(&vec![Part { first: 0, end: 36, most: 36 }], 36));
    assert!(!allowed(0, 28, 28, 4096, 4096));
    for (first, end, cap) in [(0,0,4096), (0,37,4096), (1,0,4096), (0,36,2048), (0,36,4097), (0,36,16384)] {
        assert!(!allowed_flash(first, end, 36, cap, 8192));
    }
    for cut in 1..36 {
        let front = Part { first: 0, end: cut, most: cut };
        let worker = Part { first: cut, end: 36, most: 36 };
        assert!(complete(&vec![front, worker], 36));
        assert!(allowed(cut, 36, 36, 1048576, 1048576));
        assert!(!allowed(cut, 36, 28, 1048576, 1048576));
        assert!(!complete(&vec![front, Part { most: 35, ..worker }], 36));
    }
    let mut reach = vec![36; 36];
    assert!(sound(&reach, 36));
    assert!(!sound(&reach, 28));
    reach[35] = 37;
    assert!(!sound(&reach, 36));
    let p = |first, end| Part { first, end, most: 28 };
    assert!(complete(&vec![p(0, 9), p(9, 28)], 28));
    for bad in [vec![], vec![p(0, 27)], vec![p(1, 28)], vec![p(0, 9), p(10, 28)], vec![p(0, 9), p(8, 28)], vec![p(0, 0), p(0, 28)],
        vec![p(9, 28), p(0, 9)], vec![Part { most: 27, ..p(0, 28) }]] {
        assert!(!complete(&bad, 28));
    }
    assert!(sound(&vec![2, 1, 3], 3) && sound(&vec![], 0));
    for bad in [vec![2, 1], vec![2, 0, 3], vec![4, 1, 3], vec![2, 1, 3, 3]] {
        assert!(!sound(&bad, 3));
    }
    for good in [vec![], vec![4], vec![4, 5, 8]] {
        assert!(rising(&good, 3, 9));
    }
    for bad in [vec![3], vec![9], vec![5, 5], vec![5, 4], vec![2], vec![4, 10]] {
        assert!(!rising(&bad, 3, 9));
    }
    assert!(allowed(1, 28, 28, 65536, 65536));
    for (a, b, c) in [(0, 9, 65536), (9, 9, 65536), (1, 29, 65536), (1, 9, 131072), (1, 9, 2048), (1, 9, 50000)] {
        assert!(!allowed(a, b, 28, c, 65536));
    }
}
