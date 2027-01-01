// When the way to another machine counts as a local network. Used by the
// controller on both sides and proven with Verus.
#[allow(unused_imports)]
use vstd::prelude::*;

verus! {

/// What one side says. `chosen`: its owner decided, not the program.
#[derive(Clone, Copy)]
pub struct Side { pub chosen: bool, pub local: bool }

pub open spec fn both(a: Side, b: Side) -> bool {
    if a.chosen == b.chosen { a.local && b.local } else if a.chosen { a.local } else { b.local }
}

/// An owner's choice beats what the other side found. In every other case it
/// takes two to call it local.
pub fn local(a: Side, b: Side) -> (r: bool)
    ensures r == both(a, b),
{
    if a.chosen == b.chosen { a.local && b.local } else if a.chosen { a.local } else { b.local }
}

/// Both sides calculate the same, each with its own view first.
pub proof fn same(a: Side, b: Side)
    ensures both(a, b) == both(b, a),
{}

/// Nobody can overrule an owner who chose "internet".
pub proof fn fixed(own: Side, other: Side)
    requires own.chosen, !own.local,
    ensures !both(own, other), !both(other, own),
{}

/// Whether this side may use its own limit for local networks. The other
/// side's choice alone isn't enough.
pub fn lifts(own: Side, other: Side) -> (r: bool)
    ensures r == (own.local && both(own, other)),
{
    own.local && local(own, other)
}

pub const NEAR_US: u64 = 5000;

/// What the program finds by itself: a short delay alone means nothing.
pub fn found(here_private: bool, there_private: bool, rtt_us: u64) -> (r: bool)
    ensures r == (here_private && there_private && rtt_us <= NEAR_US),
{
    here_private && there_private && rtt_us <= NEAR_US
}

} // verus!

#[allow(dead_code)]
pub fn check() {
    let all = [(false, false), (false, true), (true, false), (true, true)].map(|(chosen, local)| Side { chosen, local });
    let want = [false, false, false, true, false, true, false, true, false, false, false, false, true, true, false, true];
    for (i, a) in all.into_iter().enumerate() {
        for (j, b) in all.into_iter().enumerate() {
            assert_eq!(local(a, b), want[4 * i + j]);
            assert_eq!(lifts(a, b), a.local && want[4 * i + j]);
        }
    }
    for n in 0..8 {
        let us = if n & 4 == 0 { NEAR_US } else { NEAR_US + 1 };
        assert_eq!(found(n & 1 != 0, n & 2 != 0, us), n == 3);
    }
}
