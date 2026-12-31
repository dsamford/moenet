//! Pure admission and commit decisions. No allocator, model, driver or I/O.
use vstd::prelude::*;

verus! {

// cuts[i] is the exclusive end of stage i in routed-group space.
pub open spec fn increasing(cuts: Seq<u32>, i: int) -> bool {
    (if i == 0 { 0int } else { cuts[i-1] as int }) < cuts[i] as int
}

pub open spec fn covers(cuts: Seq<u32>, groups: u32) -> bool {
    &&& cuts.len() > 0
    &&& cuts.last() == groups
    &&& forall|i: int| 0 <= i < cuts.len() ==> increasing(cuts, i)
}

pub fn valid_cuts(cuts: &[u32], groups: u32) -> (ok: bool)
    ensures ok == covers(cuts@, groups),
{
    let mut i = 0usize;
    let mut prev = 0u32;
    while i < cuts.len()
        invariant
            i <= cuts.len(),
            prev == (if i == 0 { 0int } else { cuts@[i-1] as int }),
            forall|j: int| 0 <= j < i ==> increasing(cuts@, j),
        decreases cuts.len() - i,
    {
        let end = cuts[i];
        if end <= prev {
            assert(!covers(cuts@, groups)) by {
                if covers(cuts@, groups) {
                    assert(increasing(cuts@, i as int));
                }
            }
            return false;
        }
        assert(increasing(cuts@, i as int));
        prev = end;
        i += 1;
    }
    i > 0 && prev == groups
}

pub open spec fn owns(cuts: Seq<u32>, i: int, g: int) -> bool {
    &&& 0 <= i < cuts.len()
    &&& (if i == 0 { 0int } else { cuts[i-1] as int }) <= g < cuts[i]
}

proof fn monotone(cuts: Seq<u32>, groups: u32, a: int, b: int)
    requires covers(cuts, groups), 0 <= a <= b < cuts.len(),
    ensures cuts[a] <= cuts[b],
    decreases b - a,
{
    if a < b {
        monotone(cuts, groups, a, b-1);
        assert(increasing(cuts, b));
    }
}

pub fn owner(cuts: &[u32], _groups: u32, g: u32) -> (index: usize)
    requires covers(cuts@, _groups), g < _groups,
    ensures
        owns(cuts@, index as int, g as int),
        forall|j: int| owns(cuts@, j, g as int) ==> j == index,
{
    let mut i = 0usize;
    while cuts[i] <= g
        invariant
            covers(cuts@, _groups), g < _groups,
            i < cuts.len(), i == 0 || cuts@[i-1] <= g,
        decreases cuts.len() - i,
    {
        assert(i + 1 < cuts.len());
        i += 1;
    }
    assert forall|j: int| owns(cuts@, j, g as int) implies j == i by {
        if j < i {
            monotone(cuts@, _groups, j, i-1);
        } else if j > i {
            monotone(cuts@, _groups, i as int, j-1);
        }
    }
    i
}

// State of one live worker since reset/seek. Separate from the wire cursor.
pub struct Window {
    pub base: u32,
    pub end: u32,
    pub top: u32,
    pub capacity: u32,
    pub depth: u32,
}

impl Window {
    pub fn seek(pos:u32, capacity:u32, depth:u32) -> (w: Self)
        requires pos <= capacity,
        ensures w.valid(), w.base == pos, w.top == pos, w.end == pos,
                w.depth == depth, w.capacity == capacity,
    {
        Window { base:pos, end:pos, top:pos, capacity, depth }
    }

    pub open spec fn valid(self) -> bool {
        &&& self.base <= self.end <= self.top <= self.capacity
        &&& self.top - self.end <= self.depth
    }

    // Call only after a completed decode. A backend failure poisons the worker.
    pub fn append(&mut self, pos: u32, rows: u32) -> (ok: bool)
        requires old(self).valid(),
        ensures
            ok == (pos == old(self).end && rows > 0 && pos + rows <= old(self).capacity),
            final(self).valid(),
            !ok ==> *final(self) == *old(self),
            ok ==> final(self).end == pos + rows,
            ok ==> final(self).top == if final(self).end > old(self).top { final(self).end } else { old(self).top },
            final(self).base == old(self).base, final(self).depth == old(self).depth,
            final(self).capacity == old(self).capacity,
    {
        if pos != self.end || rows == 0 || rows > self.capacity - pos {
            return false;
        }
        self.end = pos + rows;
        if self.end > self.top { self.top = self.end; }
        true
    }

    pub fn rewind(&mut self, pos: u32) -> (ok: bool)
        requires old(self).valid(),
        ensures
            ok == (old(self).base <= pos <= old(self).end
                   && old(self).top - pos <= old(self).depth),
            final(self).valid(),
            !ok ==> *final(self) == *old(self),
            ok ==> final(self).end == pos,
            final(self).top == old(self).top, final(self).base == old(self).base,
            final(self).depth == old(self).depth, final(self).capacity == old(self).capacity,
    {
        if pos < self.base || pos > self.end || self.top - pos > self.depth {
            return false;
        }
        self.end = pos;
        true
    }
}

// A verification batch consumed [pending, draft...]. Retain pending and
// precisely the matching drafts. The emitted bonus/correction is still pending.
pub fn commit_prefix(w: &mut Window, draft: &[u32], target: &[u32]) -> (r: Option<usize>)
    requires old(w).valid(),
    ensures
        final(w).valid(),
        r.is_none() ==> *final(w) == *old(w),
        r.is_some() ==> {
            let n = r.unwrap();
            &&& target.len() == draft.len() + 1
            &&& n <= draft.len()
            &&& final(w).end + draft.len() == old(w).end + n
            &&& final(w).top == old(w).top
            &&& forall|i:int| 0 <= i < n ==> draft@[i] == target@[i]
            &&& n < draft.len() ==> draft@[n as int] != target@[n as int]
        },
{
    if target.is_empty() || target.len()-1 != draft.len()
        || target.len() > (w.end - w.base) as usize { return None; }
    let n = matched(draft, target);
    let pos = w.end - (draft.len() - n) as u32;
    if w.rewind(pos) { Some(n) } else { None }
}

// Longest matching draft prefix, excluding the target correction/bonus.
// Caller applies EOG/output limits and advances the evaluated-input cursor.
pub fn matched(draft: &[u32], target: &[u32]) -> (n: usize)
    requires target.len() == draft.len() + 1,
    ensures
        n <= draft.len(), n < target.len(),
        forall|i: int| 0 <= i < n ==> draft@[i] == target@[i],
        n < draft.len() ==> draft@[n as int] != target@[n as int],
{
    let mut n = 0usize;
    while n < draft.len()
        invariant
            n <= draft.len(), target.len() == draft.len() + 1,
            forall|i: int| 0 <= i < n ==> draft@[i] == target@[i],
        decreases draft.len() - n,
    {
        if draft[n] != target[n] { return n; }
        n += 1;
    }
    n
}

/// Number of target outputs to emit and inputs to retain after a proposal.
/// A shortened submission may verify any prefix, including zero proposals.
/// The last output is the target correction or bonus, never a draft guess.
pub fn verified_rows(draft: &[u32], target: &[u32]) -> (r: Option<usize>)
    ensures
        r.is_some() == (draft.len() <= 7 && 1 <= target.len() <= draft.len() + 1),
        r.is_some() ==> {
            let k = r.unwrap() as int;
            &&& 1 <= k <= target.len()
            &&& forall|i:int| 0 <= i < k-1 ==> draft@[i] == target@[i]
            &&& k < target.len() ==> draft@[k-1] != target@[k-1]
        }
{
    if draft.len() > 7 || target.len() == 0 || target.len() > draft.len() + 1 {
        return None;
    }
    let prefix = &draft[..target.len()-1];
    Some(matched(prefix,target)+1)
}

/// DFlash2 verification is limited by its 16-row anchor and mask frame.
pub fn verified_block(draft: &[u32], target: &[u32]) -> (r: Option<usize>)
    ensures
        r.is_some() == (draft.len() <= 15 && 1 <= target.len() <= draft.len() + 1),
        r.is_some() ==> {
            let k = r.unwrap() as int;
            &&& 1 <= k <= target.len()
            &&& forall|i:int| 0 <= i < k-1 ==> draft@[i] == target@[i]
            &&& k < target.len() ==> draft@[k-1] != target@[k-1]
        }
{
    if draft.len() > 15 || target.len() == 0 || target.len() > draft.len() + 1 {
        return None;
    }
    let prefix = &draft[..target.len()-1];
    Some(matched(prefix,target)+1)
}

// Flash data frames after header/tag and session validation. A rollback
// moves the evaluated end but never reuses a physical sequence number.
pub struct Cursor {
    pub seq: u32,
    pub last: u32,
    pub end: u32,
}

impl Cursor {
    pub open spec fn valid(self, capacity: u32) -> bool {
        &&& self.end <= capacity
        &&& if self.seq == 0 { self.last == 0 && self.end == 0 } else { self.last < self.end }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn admit(&mut self, seq: u32, pos: u32, rows: u32, wide: bool,
                 capacity: u32, tile: u32, depth: u32) -> (ok: bool)
        requires old(self).valid(capacity),
        ensures
            ok == (seq == old(self).seq + 1 && (wide == (pos >= 65536))
                && 0 < rows <= tile && pos + rows <= capacity
                && pos <= old(self).end && old(self).end - pos <= depth
                && (old(self).seq == 0 || old(self).last < pos)),
            final(self).valid(capacity),
            !ok ==> *final(self) == *old(self),
            ok ==> final(self).seq == seq && final(self).last == pos && final(self).end == pos + rows,
    {
        if self.seq == u32::MAX || seq != self.seq + 1 || wide != (pos >= 65536)
            || rows == 0 || rows > tile || pos > self.end || self.end - pos > depth
            || rows > capacity - pos || (self.seq != 0 && pos <= self.last) {
            return false;
        }
        self.seq = seq;
        self.last = pos;
        self.end = pos + rows;
        true
    }
}

// Trial copies keep both decisions atomic. In particular, a legal rewind
// relative to the most recent end may still exceed retained physical history.
pub fn advance(c: &mut Cursor, w: &mut Window, seq:u32, pos:u32, rows:u32,
               wide:bool, tile:u32) -> (ok:bool)
    requires
        old(w).valid(), old(c).valid(old(w).capacity), old(c).end == old(w).end,
    ensures
        final(w).valid(), final(c).valid(final(w).capacity), final(c).end == final(w).end,
        final(w).depth == old(w).depth, final(w).capacity == old(w).capacity,
        final(w).base == old(w).base,
        !ok ==> *final(c) == *old(c) && *final(w) == *old(w),
        ok == (seq == old(c).seq + 1 && (wide == (pos >= 65536))
            && 0 < rows <= tile && pos + rows <= old(w).capacity
            && old(w).base <= pos <= old(w).end && old(w).top - pos <= old(w).depth
            && (old(c).seq == 0 || old(c).last < pos)),
        ok ==> final(c).seq == seq && final(c).last == pos && final(c).end == pos + rows,
        ok ==> final(w).top == if pos + rows > old(w).top { pos + rows } else { old(w).top as int },
{
    let mut next = Cursor { seq:c.seq, last:c.last, end:c.end };
    let mut trial = Window { base:w.base, end:w.end, top:w.top, capacity:w.capacity, depth:w.depth };
    if !next.admit(seq, pos, rows, wide, w.capacity, tile, w.depth) { return false; }
    if !trial.rewind(pos) || !trial.append(pos, rows) { return false; }
    *w = trial;
    *c = next;
    true
}

} // verus!
