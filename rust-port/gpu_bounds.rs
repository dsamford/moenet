//! Host-side preconditions used at the CUDA / transport boundary.
use vstd::prelude::*;

verus! {

pub fn wire_step(seq:u64) -> (next:Option<u64>)
    ensures
        next.is_some() == (seq < u64::MAX),
        next.is_some() ==> next.unwrap() == seq+1 && next.unwrap()>seq,
{
    if seq==u64::MAX {None} else {Some(seq+1)}
}

pub fn wire_shape(rows:u32,jobs:u32,width:u32) -> (out:Option<(u32,u32)>)
    ensures
        out.is_some() == (1<=rows<=16 && 1<=jobs<=rows*10 && (width==768 || width==1536)),
        out.is_some() ==> out.unwrap().0 == rows*width && out.unwrap().1 == jobs*width,
        out.is_some() ==> out.unwrap().0<=24576 && out.unwrap().1<=245760,
{
    if rows==0 || rows>16 || jobs==0 || jobs>rows*10 {return None;}
    if width==768 {Some((rows*768,jobs*768))}
    else if width==1536 {Some((rows*1536,jobs*1536))}
    else {None}
}

/// A frame consists of a fixed header, ordered (row,id) descriptors,
/// and one binary32 array. Keep even a full Flash reply below 1 MiB.
pub fn frame_bytes(jobs:usize, values:usize) -> (n:Option<usize>)
    ensures
        n.is_some() == (1<=jobs<=160 && 1<=values<=245760),
        n.is_some() ==> n.unwrap() == 64+4*(jobs+values),
        n.is_some() ==> n.unwrap()<=983744,
{
    if jobs==0 || jobs>160 || values==0 || values>245760 {None}
    else {Some(64+4*(jobs+values))}
}

/// A detector word and bit uniquely identify the logical expert in a row.
/// Keep the conversion to usize outside the proof on the host.
pub fn expert_bit(id:u32) -> (out:Option<(u32,u32)>)
    ensures
        out.is_some() == (id<512),
        out.is_some() ==> out.unwrap().0 < 8 && out.unwrap().1 < 64,
        out.is_some() ==> out.unwrap().0 * 64 + out.unwrap().1 == id,
{
    if id>=512 {None} else {Some((id/64,id%64))}
}

/// An existing expert can always be reused by a later row in a full
/// wave. The first unseen expert past the cap starts the next wave.
pub fn wave_admit(used:usize,cap:usize,seen:bool) -> (out:Option<usize>)
    ensures
        out.is_some() == (used<cap || (used==cap && seen && cap>0)),
        out.is_some() ==> out.unwrap()<=cap,
        out.is_some() ==> out.unwrap()==used + if seen {0int} else {1int},
{
    if cap==0 || used>cap {None}
    else if seen {Some(used)}
    else if used==cap {None}
    else {Some(used+1)}
}

/// One m16n8 tile can reuse a matrix for eight jobs. The caller has
/// already partitioned the batch into runs that share the same expert.
/// Reject an overlong run before doing any addition in machine integers.
pub fn group_span(start:usize, remaining:usize, total:usize) -> (span:Option<usize>)
    ensures
        span.is_some() == (1<=remaining && start+remaining<=total<=160),
        span.is_some() ==> span.unwrap()==(if remaining<8 {remaining as int} else {8int}),
        span.is_some() ==> 1<=span.unwrap()<=8 && span.unwrap()<=remaining,
        span.is_some() ==> start<start+span.unwrap()<=total,
        span.is_some() ==> (start+span.unwrap())+(remaining-span.unwrap())==start+remaining,
        span.is_some() ==> 0<=remaining-span.unwrap()<remaining,
{
    if total>160 || remaining==0 || start>total || remaining>total-start {None}
    else if remaining<8 {Some(remaining)}
    else {Some(8)}
}

/// Reference index model for the four accumulator registers of each
/// m16n8 lane. The inverse equations make collisions impossible.
#[allow(dead_code)]
pub fn mma_coord(lane:u32, frag:u32) -> (rc:Option<(u32,u32)>)
    ensures
        rc.is_some() == (lane<32 && frag<4),
        rc.is_some() ==> {
            let (row,col)=rc.unwrap();
            &&& row<16 && col<8
            &&& row == lane/4 + (frag/2)*8
            &&& col == (lane%4)*2 + frag%2
            &&& (row%8)*4 + col/2 == lane
            &&& (row/8)*2 + col%2 == frag
        },
{
    if lane>=32 || frag>=4 {None}
    else {Some((lane/4 + (frag/2)*8, (lane%4)*2 + frag%2))}
}

/// Every output in a full tile has a producing lane and register.
#[allow(dead_code)]
pub fn mma_fragment(row:u32, col:u32) -> (lf:Option<(u32,u32)>)
    ensures
        lf.is_some() == (row<16 && col<8),
        lf.is_some() ==> {
            let (lane,frag)=lf.unwrap();
            &&& lane<32 && frag<4
            &&& lane == (row%8)*4 + col/2
            &&& frag == (row/8)*2 + col%2
            &&& lane/4 + (frag/2)*8 == row
            &&& (lane%4)*2 + frag%2 == col
        },
{
    if row>=16 || col>=8 {None}
    else {Some(((row%8)*4 + col/2, (row/8)*2 + col%2))}
}

/// Any partial sum of a zero-initialized signed m16n8k32 dot fits
/// INT32 and the consecutive-integer range of binary32. This proves
/// the range before scale application, assuming the intended inputs.
/// PTX behavior and floating-point rounding are outside this model.
pub proof fn mma_s8_prefix(a:Seq<i8>, b:Seq<i8>, n:nat)
    requires n<=32, n<=a.len(), n<=b.len(),
    ensures
        -(16384*(n as int)) <= crate::iqdot::prefix(a,b,n) <= 16384*n,
        i32::MIN <= crate::iqdot::prefix(a,b,n) <= i32::MAX,
        -16777216 <= crate::iqdot::prefix(a,b,n) <= 16777216,
    decreases n,
{
    if n>0 {
        mma_s8_prefix(a,b,(n-1) as nat);
        let x=a[n-1];
        let y=b[n-1];
        assert(-16384<=x*y<=16384) by (nonlinear_arith)
            requires -128<=x<=127, -128<=y<=127;
        reveal_with_fuel(crate::iqdot::prefix,2);
    }
}

/// The context and display headroom must fit independently. Scratch is
/// already allocated at the time free memory is sampled.
pub fn payload(budget:u64,scratch:u64,free:u64,reserve:u64) -> (n:u64)
    ensures
        n>0 ==> n+scratch<=budget && n+reserve<=free,
        budget<=scratch || free<=reserve ==> n==0,
        n>0 ==> n+scratch==budget || n+reserve==free,
        budget>scratch && free>reserve ==> n>0,
{
    if budget<=scratch||free<=reserve {0}
    else if budget-scratch<free-reserve {budget-scratch}
    else {free-reserve}
}

/// The allocator only admits full pairs. A slot's down matrix starts at
/// the end of its up matrix, and the following slot starts after both.
/// Admitted sizes are the two geometries in MXFP4, Q8_0 and F16.
pub fn slot(id:u32,size:u32,limit:u64) -> (v:Option<(u64,u64)>)
    ensures
        v.is_some() == ((size==1671168 || size==5849088 || size==3342336 || size==11698176 || size==6291456 || size==22020096)
                            && (id+1)*2*size <= limit),
        v.is_some() ==> v.unwrap().0 == id*2*size,
        v.is_some() ==> v.unwrap().1 == v.unwrap().0 + size,
        v.is_some() ==> v.unwrap().1 + size <= limit,
{
    if size!=1671168 && size!=5849088 && size!=3342336 && size!=11698176 && size!=6291456 && size!=22020096 {return None;}
    let bytes=size as u64;
    let at=(id as u64)*2*bytes;
    if at+2*bytes<=limit {Some((at,at+bytes))} else {None}
}

}
