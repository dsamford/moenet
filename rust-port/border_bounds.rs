//! Executable bounds for the direct, single-message Flash MBL1 protocol.
use vstd::prelude::*;

verus! {

pub struct Layout {
    pub weights: usize,
    pub places: usize,
    pub products: usize,
    pub end: usize,
    pub bytes: usize,
}

/// The count field describes real products. Only the total length uses
/// padded slots. Padding before the payload is at most one half-word.
#[allow(clippy::manual_div_ceil)]
pub fn layout(rows:usize, n:usize, bucket:bool, full:bool) -> (out:Option<Layout>)
    ensures
        out.is_some() == (1<=rows<=16 && n<=10*rows),
        out.is_some() ==> ({
            let x=out.unwrap();
            let rounded=if n==0 {16int} else {16*((n+15)/16)};
            let slots=if full {10*rows} else if !bucket {n as int} else if rounded>10*rows {10*rows} else {rounded};
            &&& n<=slots<=10*rows
            &&& x.weights==48+20*rows
            &&& x.places==x.weights+40*rows
            &&& x.places+2*n<=x.products<=x.places+2*n+2
            &&& x.products%4==0
            &&& x.end==x.products+6144*n
            &&& x.bytes==x.places+4*((slots+1)/2)+6144*slots
            &&& x.end<=x.bytes<=984368
            &&& !bucket && !full ==> x.end==x.bytes
        }),
{
    if rows==0 || rows>16 || n>10*rows {return None;}
    let rounded=if n==0 {16} else {16*((n+15)/16)};
    let slots=if full {10*rows} else if !bucket {n} else if rounded>10*rows {10*rows} else {rounded};
    let weights=48+20*rows;
    let places=weights+40*rows;
    let products=places+4*((n+1)/2);
    Some(Layout {weights, places, products, end:products+6144*n,
                 bytes:places+4*((slots+1)/2)+6144*slots})
}

/// Rollback can decrease position but may never repeat a batch within a request.
pub fn follows(previous:Option<(u32,u32)>, request:u32, batch:u32) -> (ok:bool)
    ensures ok == (previous.is_none() || previous.unwrap().0!=request || previous.unwrap().1<batch),
{
    match previous {
        None=>true,
        Some((r,b))=>r!=request || b<batch,
    }
}

/// A border can transfer only the first routed group of the second
/// worker and never starts at the coordinator (routed group one).
pub fn adjacent(first_begin:u32, first_end:u32, second_begin:u32, layer:u32) -> (ok:bool)
    ensures ok == (1<first_begin<=first_end<layer<=36
                   && first_end+1==layer && second_begin==layer),
{
    first_begin>1 && first_begin<=first_end && layer<=36
        && first_end<layer && first_end+1==layer && second_begin==layer
}

/// Compact every selected first-side job, preserving row-major order.
/// A successful result contains *all and only* first-side positions.
#[allow(clippy::manual_is_multiple_of)]
pub fn selected(ids:&[u32], held:&[bool]) -> (out:Option<Vec<u32>>)
    ensures
        out.is_some() ==> ({
            let p=out.unwrap()@;
            &&& 0<ids.len()<=160 && ids.len()%10==0 && held.len()==512
            &&& p.len()<=ids.len()
            &&& forall|j:int| 0<=j<ids.len() ==> #[trigger] ids@[j]<512
                && (j%10!=0 ==> ids@[j-1]<ids@[j])
            &&& forall|j:int| 0<=j<p.len() ==> #[trigger] p[j]<ids.len()
                && held@[ids@[p[j] as int] as int]
            &&& forall|j:int,k:int| 0<=j<k<p.len() ==> p[j]<p[k]
            &&& forall|j:int| 0<=j<ids.len() && #[trigger] held@[ids@[j] as int]
                ==> p.contains(j as u32)
        }),
{
    if ids.len()==0 || ids.len()>160 || ids.len()%10!=0 || held.len()!=512 {return None;}
    let mut p=Vec::<u32>::new();
    let mut i=0usize;
    while i<ids.len()
        invariant
            0<ids.len()<=160, ids.len()%10==0, held.len()==512,
            p.len()<=i<=ids.len(),
            forall|j:int| 0<=j<i ==> #[trigger] ids@[j]<512
                && (j%10!=0 ==> ids@[j-1]<ids@[j]),
            forall|j:int| 0<=j<p.len() ==> #[trigger] p@[j]<i
                && held@[ids@[p@[j] as int] as int],
            forall|j:int,k:int| 0<=j<k<p.len() ==> p@[j]<p@[k],
            forall|j:int| 0<=j<i && #[trigger] held@[ids@[j] as int] ==> p@.contains(j as u32),
        decreases ids.len()-i,
    {
        let id=ids[i];
        if id>=512 || (i%10!=0 && ids[i-1]>=id) {return None;}
        if held[id as usize] {
            let ghost before=p@;
            p.push(i as u32);
            assert(p@[before.len() as int]==i as u32);
            assert(p@.contains(i as u32));
            assert forall|j:int| 0<=j<i && #[trigger] held@[ids@[j] as int]
                implies p@.contains(j as u32) by {
                assert(before.contains(j as u32));
                let k=choose|k:int| 0<=k<before.len() && before[k]==j as u32;
                assert(p@[k]==j as u32);
            }
        }
        i+=1;
    }
    Some(p)
}

}
