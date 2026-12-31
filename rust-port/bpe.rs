//! Structural check for a candidate from the BPE heap. Rank lookup,
//! UTF-8 splitting and application to the symbol array remain ordinary Rust.
use vstd::prelude::*;

verus! {

#[derive(Clone,Copy)]
pub struct Symbol {
    pub id:u32,
    pub prev:u32,
    pub next:u32,
}

// Revalidate both links. A symbol can be consumed while its rule remains
// in the heap. The replacement spans the two live neighbors. Its successor
// is either the one-past-end sentinel or a strictly later symbol.
pub fn merge_plan(left:u32, a:Symbol, b:Symbol, len:usize,
                  queued:u32, current:u32, merged:u32) -> (plan:Option<(Symbol,Symbol)>)
    ensures
        plan.is_some() == (queued==current && a.id!=u32::MAX && b.id!=u32::MAX
            && merged!=u32::MAX && b.prev==left && left < a.next < b.next <= len
            && (a.prev==u32::MAX || a.prev<left)),
        plan.is_some() ==> {
            let p=plan.unwrap();
            &&& left < len && a.next < len
            &&& p.0.prev==a.prev && p.0.next==b.next && p.0.id==merged
            &&& p.0.id!=u32::MAX && left < p.0.next <= len
            &&& p.1.id==u32::MAX && p.1.prev==b.prev && p.1.next==b.next
            &&& p.0.next!=len ==> a.next < p.0.next < len
        },
{
    if queued!=current || a.id==u32::MAX || b.id==u32::MAX || merged==u32::MAX
        || b.prev!=left || left>=a.next || a.next>=b.next || (b.next as usize)>len
        || (a.prev!=u32::MAX && a.prev>=left) { return None; }
    Some((Symbol{id:merged,prev:a.prev,next:b.next},
          Symbol{id:u32::MAX,prev:b.prev,next:b.next}))
}
} // verus!
