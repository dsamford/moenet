// Which layers each machine gets, checked before anything starts. Used by the
// controller on both sides and proven with Verus.
#![allow(clippy::ptr_arg, clippy::len_zero)]
#[allow(unused_imports)]
use vstd::prelude::*;

verus! {

/// Routed layers [first, end) on one card.
#[derive(Clone, Copy)]
pub struct Part { pub first: usize, pub end: usize, pub need: u64, pub budget: u64 }

pub open spec fn has(p: Part, layer: int) -> bool { p.first <= layer < p.end }

pub open spec fn adjacent(s: Seq<Part>, n: int) -> bool {
    &&& s.len() > 0 && s[0].first == 0 && s[s.len() - 1].end == n
    &&& forall|i: int| 0 <= i < s.len() ==> (#[trigger] s[i]).first < s[i].end && s[i].need <= s[i].budget
    &&& forall|i: int| 1 <= i < s.len() ==> (#[trigger] s[i]).first == s[i - 1].end
}

/// Every layer once, in order, and no card above its limit.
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
            forall|j: int| 0 <= j < i ==> (#[trigger] parts@[j]).first < parts@[j].end && parts@[j].need <= parts@[j].budget,
            forall|j: int| 1 <= j < i ==> (#[trigger] parts@[j]).first == parts@[j - 1].end,
        decreases parts.len() - i,
    {
        let p = parts[i];
        if p.first != at || p.first >= p.end || p.need > p.budget {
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

pub open spec fn two_power(c: u32) -> bool { c & sub(c, 1) == 0 }

/// The worker's own check of what a coordinator asks for.
pub fn allowed(first: usize, end: usize, n: usize, capacity: u32, most: u32) -> (ok: bool)
    ensures ok == (0 < first && first < end && end <= n && 4096 <= capacity && capacity <= most && two_power(capacity)),
{
    0 < first && first < end && end <= n && 4096 <= capacity && capacity <= most
        && capacity & (capacity - 1) == 0
}

} // verus!

#[allow(dead_code)]
pub fn check() {
    let p = |first, end| Part { first, end, need: 1, budget: 1 };
    assert!(complete(&vec![p(0, 9), p(9, 28)], 28));
    for bad in [vec![], vec![p(0, 27)], vec![p(1, 28)], vec![p(0, 9), p(10, 28)], vec![p(0, 9), p(8, 28)], vec![p(0, 0), p(0, 28)],
        vec![p(9, 28), p(0, 9)], vec![Part { need: 2, ..p(0, 28) }]] {
        assert!(!complete(&bad, 28));
    }
    assert!(allowed(1, 28, 28, 65536, 65536));
    for (a, b, c) in [(0, 9, 65536), (9, 9, 65536), (1, 29, 65536), (1, 9, 131072), (1, 9, 2048), (1, 9, 50000)] {
        assert!(!allowed(a, b, 28, c, 65536));
    }
}
