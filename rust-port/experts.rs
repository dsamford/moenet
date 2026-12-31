//! Native ID order and GGML score order for one top-k router row.
use vstd::prelude::*;

verus! {

pub open spec fn step(ids: Seq<u32>, i: int, experts: u32) -> bool {
    ids[i] < experts && (i == 0 || ids[i-1] < ids[i])
}

pub open spec fn native_row(ids: Seq<u32>, k: u32, experts: u32) -> bool {
    &&& 0 < k <= experts
    &&& ids.len() == k
    &&& forall|i: int| 0 <= i < ids.len() ==> step(ids, i, experts)
}

// first is the first ID on the helper. first == experts is the unsplit case.
// Empty halves require no work. Both halves borrow the SAME latent row.
pub fn split_row(ids: &[u32], k: u32, experts: u32, first: u32) -> (r: Option<usize>)
    ensures
        r.is_some() == (0 < first <= experts && native_row(ids@, k, experts)),
        r.is_some() ==> r.unwrap() <= ids.len(),
        r.is_some() ==> forall|j: int| 0 <= j < ids.len() ==>
            ((j < r.unwrap()) == (ids@[j] < first)),
{
    if first == 0 || first > experts || k == 0 || k > experts || ids.len() != k as usize {
        return None;
    }
    let mut i = 0usize;
    let mut cut = 0usize;
    while i < ids.len()
        invariant
            0 < first <= experts, 0 < k <= experts, ids.len() == k,
            cut <= i <= ids.len(),
            cut == i || ids@[i-1] >= first,
            forall|j: int| 0 <= j < i ==> step(ids@, j, experts),
            forall|j: int| 0 <= j < i ==> ((j < cut) == (ids@[j] < first)),
        decreases ids.len() - i,
    {
        if ids[i] >= experts || (i > 0 && ids[i-1] >= ids[i]) {
            assert(!native_row(ids@, k, experts)) by {
                if native_row(ids@, k, experts) {
                    assert(step(ids@, i as int, experts));
                }
            }
            return None;
        }
        assert(step(ids@, i as int, experts));
        if ids[i] < first {
            if i > 0 { assert(ids@[i-1] < first); }
            assert(cut == i);
            cut += 1;
        }
        i += 1;
    }
    Some(cut)
}

pub fn matrix(id: u32, first: u32, _experts: u32) -> (slot: (bool, u32))
    requires 0 < first <= _experts, id < _experts,
    ensures
        slot.0 == (id >= first),
        slot.0 ==> slot.1 < _experts - first && slot.1 + first == id,
        !slot.0 ==> slot.1 < first && slot.1 == id,
{
    if id >= first { (true, id - first) } else { (false, id) }
}

// Nano and Flash suffix geometry. Eligibility must be established separately.
// Keep the executable guards in the same arithmetic fragment as the proof.
#[allow(clippy::manual_range_contains, clippy::manual_is_multiple_of)]
pub fn suffix_boundary_512(moved: u32) -> (first: Option<u32>)
    ensures
        first.is_some() == (32 <= moved <= 480 && moved % 32 == 0),
        first.is_some() ==> first.unwrap() + moved == 512 && 32 <= first.unwrap() <= 480,
{
    if moved < 32 || moved > 480 || moved % 32 != 0 { None } else { Some(512 - moved) }
}

// One disjoint pair after ordinary reservations. The owner may initially
// exceed its budget. Its unmovable state cannot pay for a weight transfer.
#[allow(clippy::too_many_arguments)]
pub fn fits_pair(owner: u64, helper: u64, owner_limit: u64, helper_limit: u64,
                 movable: u64, transfer: u64, ipc: u64, margin: u64) -> (ok: bool)
    ensures ok == (
        0 < transfer <= movable <= owner
        && owner - transfer + ipc + margin <= owner_limit
        && helper + transfer + ipc + margin <= helper_limit
    ),
{
    if transfer == 0 || transfer > movable || movable > owner
        || ipc > owner_limit || ipc > helper_limit {
        return false;
    }
    let a = owner_limit - ipc;
    let b = helper_limit - ipc;
    if margin > a || margin > b || helper > b - margin { return false; }
    owner - transfer <= a - margin && transfer <= b - margin - helper
}

// The scalar reference checks each row with this oracle. Use finite,
// monotonic score keys AFTER the model-specific bias and rounding operation.
pub open spec fn dominates(scores: Seq<u32>, ids: Seq<u32>) -> bool {
    forall|i: int, j: int| #![trigger ids[i], scores[j]] 0 <= i < ids.len() && 0 <= j < scores.len()
        && !ids.contains(j as u32) ==>
        (scores[ids[i] as int] > scores[j] ||
            (scores[ids[i] as int] == scores[j] && ids[i] < j))
}

fn listed(ids: &[u32], id: u32) -> (yes: bool)
    ensures yes == ids@.contains(id),
{
    let mut i = 0usize;
    while i < ids.len()
        invariant
            i <= ids.len(),
            forall|p: int| 0 <= p < i ==> ids@[p] != id,
        decreases ids.len() - i,
    {
        if ids[i] == id {
            assert(ids@.contains(id)) by { assert(ids@[i as int] == id); }
            return true;
        }
        i += 1;
    }
    false
}

pub fn exact_set(scores: &[u32], ids: &[u32], k: u32) -> (ok: bool)
    requires scores.len() <= u32::MAX,
    ensures ok == (native_row(ids@, k, scores.len() as u32) && dominates(scores@, ids@)),
{
    let n = scores.len() as u32;
    if split_row(ids, k, n, n).is_none() { return false; }
    let mut j = 0usize;
    while j < scores.len()
        invariant
            j <= scores.len() <= u32::MAX,
            native_row(ids@, k, scores.len() as u32),
            forall|a: int, b: int| #![trigger ids@[a], scores@[b]] 0 <= a < ids.len() && 0 <= b < j
                && !ids@.contains(b as u32) ==>
                (scores@[ids@[a] as int] > scores@[b] ||
                    (scores@[ids@[a] as int] == scores@[b] && ids@[a] < b)),
        decreases scores.len() - j,
    {
        if !listed(ids, j as u32) {
            let mut i = 0usize;
            while i < ids.len()
                invariant
                    j < scores.len() <= u32::MAX, i <= ids.len(),
                    !ids@.contains(j as u32),
                    native_row(ids@, k, scores.len() as u32),
                    forall|a: int| #![trigger ids@[a]] 0 <= a < i ==>
                        (scores@[ids@[a] as int] > scores@[j as int] ||
                            (scores@[ids@[a] as int] == scores@[j as int] && ids@[a] < j)),
                decreases ids.len() - i,
            {
                assert(step(ids@, i as int, scores.len() as u32));
                let id = ids[i];
                let s = scores[id as usize];
                if s < scores[j] || (s == scores[j] && id >= j as u32) {
                    assert(!dominates(scores@, ids@)) by {
                        if dominates(scores@, ids@) {
                            assert(scores@[ids@[i as int] as int] > scores@[j as int] ||
                                (scores@[ids@[i as int] as int] == scores@[j as int] && ids@[i as int] < j));
                        }
                    }
                    return false;
                }
                i += 1;
            }
        }
        j += 1;
    }
    true
}

pub open spec fn included(a: Seq<u32>, b: Seq<u32>) -> bool {
    forall|i: int| 0 <= i < a.len() ==> b.contains(#[trigger] a[i])
}

fn subset(a: &[u32], b: &[u32]) -> (ok: bool)
    ensures ok == included(a@, b@),
{
    let mut i = 0usize;
    while i < a.len()
        invariant
            i <= a.len(),
            forall|j: int| 0 <= j < i ==> b@.contains(#[trigger] a@[j]),
        decreases a.len() - i,
    {
        if !listed(b, a[i]) {
            assert(!included(a@, b@));
            return false;
        }
        i += 1;
    }
    true
}

proof fn preserve(a: Seq<u32>, b: Seq<u32>, id: u32)
    requires included(a, b), a.contains(id),
    ensures b.contains(id),
{
    let i = choose|i: int| 0 <= i < a.len() && a[i] == id;
    assert(b.contains(a[i]));
}

pub open spec fn ahead(scores: Seq<u32>, left: u32, right: u32) -> bool {
    scores[left as int] > scores[right as int] ||
        (scores[left as int] == scores[right as int] && left < right)
}

pub open spec fn ranked_prefix(scores: Seq<u32>, ids: Seq<u32>, n: int) -> bool {
    &&& forall|i: int| 0 <= i < n ==> #[trigger] ids[i] < scores.len()
    &&& forall|i: int, j: int| #![trigger ids[i], ids[j]] 0 <= i < j < n ==>
        ahead(scores, ids[i], ids[j])
}

// Check adjacent pairs at runtime. Transitivity gives strict order across
// the entire prefix, excluding repeated IDs even at nonadjacent positions.
fn score_order(scores: &[u32], ids: &[u32]) -> (ok: bool)
    ensures ok == ranked_prefix(scores@, ids@, ids.len() as int),
{
    let mut i = 0usize;
    while i < ids.len()
        invariant
            i <= ids.len(),
            ranked_prefix(scores@, ids@, i as int),
        decreases ids.len() - i,
    {
        let id = ids[i];
        if id as usize >= scores.len() {
            assert(!ranked_prefix(scores@, ids@, ids.len() as int));
            return false;
        }
        if i > 0 {
            let prev = ids[i-1];
            let l = scores[prev as usize];
            let r = scores[id as usize];
            if l < r || (l == r && prev >= id) {
                assert(!ahead(scores@, prev, id));
                assert(!ranked_prefix(scores@, ids@, ids.len() as int));
                return false;
            }
            assert forall|j: int| 0 <= j < i implies
                ahead(scores@, #[trigger] ids@[j], id) by {
                if j < i - 1 {
                    assert(ahead(scores@, ids@[j], prev));
                }
            }
        }
        assert(ranked_prefix(scores@, ids@, i + 1));
        i += 1;
    }
    true
}

// Verify the selected set AND its score-ordered permutation. Neither the
// partition nor either ordinary Rust sort is trusted by this check.
pub fn exact_ranked(scores: &[u32], original: &[u32], ranked: &[u32], k: u32) -> (ok: bool)
    ensures
        ok == (scores.len() <= u32::MAX && ranked.len() == k &&
            native_row(original@, k, scores.len() as u32) && dominates(scores@, original@) &&
            included(original@, ranked@) && included(ranked@, original@) &&
            ranked_prefix(scores@, ranked@, ranked.len() as int)),
        ok ==> forall|id: u32| original@.contains(id) == ranked@.contains(id),
{
    if scores.len() > u32::MAX as usize || ranked.len() != k as usize ||
        !exact_set(scores, original, k) || !score_order(scores, ranked) ||
        !subset(original, ranked) || !subset(ranked, original) {
        return false;
    }
    assert forall|id: u32| original@.contains(id) == ranked@.contains(id) by {
        if original@.contains(id) { preserve(original@, ranked@, id); }
        if ranked@.contains(id) { preserve(ranked@, original@, id); }
    }
    true
}

// Explicit, non-replicated pools. Concatenate the owner and helper tables
// in device order. Each packed slot names one original ID and vice versa.
// Validate both directions so an omitted or duplicated weight fails closed.
pub open spec fn left_inverse(a: Seq<u32>, b: Seq<u32>) -> bool {
    forall|i: int| 0 <= i < a.len() ==>
        (#[trigger] a[i] < b.len() && b[a[i] as int] == i)
}

fn inverse(a: &[u32], b: &[u32]) -> (ok: bool)
    ensures ok == left_inverse(a@, b@),
{
    let mut i = 0usize;
    while i < a.len()
        invariant
            i <= a.len(),
            forall|j: int| 0 <= j < i ==>
                (#[trigger] a@[j] < b.len() && b@[a@[j] as int] == j),
        decreases a.len() - i,
    {
        let j = a[i] as usize;
        if j >= b.len() || b[j] as usize != i {
            assert(!left_inverse(a@, b@)) by {
                if left_inverse(a@, b@) {
                    assert(a@[i as int] < b.len() && b@[a@[i as int] as int] == i);
                }
            }
            return false;
        }
        i += 1;
    }
    true
}

pub fn valid_pool(packed: &[u32], slot_for: &[u32], experts: u32) -> (ok: bool)
    ensures ok == (experts > 0 && packed.len() == experts && slot_for.len() == experts
                && left_inverse(packed@, slot_for@) && left_inverse(slot_for@, packed@)),
{
    experts > 0 && packed.len() == experts as usize && slot_for.len() == experts as usize
        && inverse(packed, slot_for) && inverse(slot_for, packed)
}

// Compile the location table once during admission. Checking here keeps
// even a non-verified caller from supplying an unchecked inverse map.
pub fn address(packed: &[u32], slot_for: &[u32], cuts: &[u32], n: u32,
               id: u32) -> (r: Option<(usize, u32)>)
    ensures
        r.is_some() == (0 < n && id < n && packed.len() == n && slot_for.len() == n
          && left_inverse(packed@, slot_for@) && left_inverse(slot_for@, packed@)
          && crate::pipeline::covers(cuts@, n)),
        r.is_some() ==> ({
            let i = r.unwrap().0 as int;
            let base = if i == 0 { 0int } else { cuts@[i-1] as int };
            let slot = slot_for@[id as int] as int;
            &&& crate::pipeline::owns(cuts@, i, slot)
            &&& slot == base + r.unwrap().1
            &&& slot < packed.len()
            &&& packed@[slot] == id
            &&& forall|j:int| crate::pipeline::owns(cuts@, j, slot) ==> i == j
        }),
{
    if id >= n || !valid_pool(packed,slot_for,n) || !crate::pipeline::valid_cuts(cuts,n) {
        return None;
    }
    let slot=slot_for[id as usize];
    assert(slot < n && packed@[slot as int] == id);
    let i=crate::pipeline::owner(cuts,n,slot);
    let base=if i==0 {0} else {cuts[i-1]};
    Some((i,slot-base))
}

} // verus!
