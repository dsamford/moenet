//! Checked launch geometry and ownership for CUDA prompt attention.
//! The head groups are independent of the selected dense/sparse key IDs.
//! Floating-point equivalence is checked separately on the device.
use vstd::prelude::*;

verus! {

#[allow(clippy::manual_div_ceil)]
pub fn attention_reuse_grid(rows:u32, heads:u32, visible:u32) -> (out:Option<(u32,u32)>)
    ensures
        out.is_some() == (1<=rows<=256 && (heads==16 || heads==32) && 1<=visible<=2048),
        out.is_some() ==> ({
            let (score, value)=out.unwrap();
            &&& 1<=value<=2048
            &&& value*4==rows*heads
            &&& 1<=score<=65536
            &&& score==value*((visible+63)/64)
        }),
{
    if rows==0 || rows>256 || (heads!=16 && heads!=32) || visible==0 || visible>2048 {
        return None;
    }
    let value=if heads==16 {rows*4} else {rows*8};
    let chunks=(visible+63)/64;
    proof {
        assert(1<=value<=2048);
        assert(value*4==rows*heads) by(nonlinear_arith)
            requires (heads==16 && value==rows*4) || (heads==32 && value==rows*8);
        assert(1<=value*chunks<=65536) by(nonlinear_arith)
            requires 1<=value<=2048, 1<=chunks<=32;
    }
    Some((value*chunks,value))
}

/// The first XOR pair retains the high head bit according to lane
/// parity. The second retains the low head bit according to lane/2.
/// Higher XOR offsets pair lanes carrying the same head.
pub proof fn score_exchange(lane:int)
    requires 0<=lane<32,
    ensures ({
        let high=lane%2;
        let low=(lane/2)%2;
        let head=2*high+low;
        let peer1=lane+1-2*high;
        let peer2=lane+2-4*low;
        &&& 0<=head<4
        &&& 0<=peer1<32 && peer1%2==1-high
        &&& peer1/2==lane/2
        &&& 0<=peer2<32 && peer2%2==high && peer2/2%2==1-low
        &&& peer2/4==lane/4
        &&& 2*(head%2)+head/2==lane%4
        &&& 2*((lane+4)%2)+(lane+4)/2%2==head
        &&& 2*((lane+8)%2)+(lane+8)/2%2==head
        &&& 2*((lane+16)%2)+(lane+16)/2%2==head
    }),
{}

/// Model each eight-term dot product by its bit pattern and addition by
/// an arbitrary ordered function of two bit patterns. No associativity,
/// commutativity or real-number arithmetic is assumed here.
#[allow(dead_code)] // Proof-only function arguments are erased in the worker.
pub type ScoreFn = spec_fn(int,int) -> int;

/// Lane-local operands a,b are the retained and sent heads on an even
/// lane. The peer supplies the opposite half of the exchange.
pub open spec fn xor_pair(add:ScoreFn, upper:bool, a:int, b:int, peer_a:int, peer_b:int) -> int {
    if upper {add(peer_b,b)} else {add(a,peer_a)}
}

pub open spec fn first_xor(leaf:ScoreFn, add:ScoreFn, lane:int, low:int) -> int {
    let peer=lane+1-2*(lane%2);
    xor_pair(add,lane%2==1,
        leaf(low,lane),leaf(low+2,lane),
        leaf(low,peer),leaf(low+2,peer))
}

pub open spec fn second_xor(leaf:ScoreFn, add:ScoreFn, lane:int) -> int {
    let peer=lane+2-4*(lane/2%2);
    xor_pair(add,lane/2%2==1,
        first_xor(leaf,add,lane,0),first_xor(leaf,add,lane,1),
        first_xor(leaf,add,peer,0),first_xor(leaf,add,peer,1))
}

pub open spec fn reference_four(leaf:ScoreFn, add:ScoreFn, head:int, base:int) -> int {
    add(
        add(leaf(head,base),leaf(head,base+1)),
        add(leaf(head,base+2),leaf(head,base+3)))
}

proof fn score_four_order(leaf:ScoreFn, add:ScoreFn, group:int, owner:int)
    requires 0<=group<8, 0<=owner<4,
    ensures second_xor(leaf,add,4*group+owner)==reference_four(leaf,add,2*(owner%2)+owner/2,4*group),
{
    if owner==0 {} else if owner==1 {} else if owner==2 {} else {}
}

/// XOR distances 4, 8 and 16 preserve the low two lane bits. In a
/// writing lane these three stages combine the eight four-lane roots
/// below in this precise order.
pub open spec fn remaining_xors(add:ScoreFn,a:int,b:int,c:int,d:int,e:int,f:int,g:int,h:int) -> int {
    add(add(add(a,b),add(c,d)),add(add(e,f),add(g,h)))
}

pub proof fn score_tree_order(leaf:ScoreFn,add:ScoreFn,owner:int)
    requires 0<=owner<4,
    ensures ({
        let head=2*(owner%2)+owner/2;
        remaining_xors(add,
            second_xor(leaf,add,owner),second_xor(leaf,add,4+owner),
            second_xor(leaf,add,8+owner),second_xor(leaf,add,12+owner),
            second_xor(leaf,add,16+owner),second_xor(leaf,add,20+owner),
            second_xor(leaf,add,24+owner),second_xor(leaf,add,28+owner))
        ==remaining_xors(add,
            reference_four(leaf,add,head,0),reference_four(leaf,add,head,4),
            reference_four(leaf,add,head,8),reference_four(leaf,add,head,12),
            reference_four(leaf,add,head,16),reference_four(leaf,add,head,20),
            reference_four(leaf,add,head,24),reference_four(leaf,add,head,28))
    }),
{
    score_four_order(leaf,add,0,owner);
    score_four_order(leaf,add,1,owner);
    score_four_order(leaf,add,2,owner);
    score_four_order(leaf,add,3,owner);
    score_four_order(leaf,add,4,owner);
    score_four_order(leaf,add,5,owner);
    score_four_order(leaf,add,6,owner);
    score_four_order(leaf,add,7,owner);
}

/// Recover the unique writer of a score, even in a partial last warp
/// strip. The logical group q is a quartet of adjacent query heads.
pub proof fn score_reuse_owner(groups:int, q:int, slot:int, keys:int, col:int)
    requires 0<=q<groups<=2048, 0<=slot<4, 0<=col<keys<=2048,
    ensures ({
        let chunks=(keys+63)/64;
        let group=q*chunks+col/64;
        let tid=col%64/16*32+2*(slot%2)+slot/2;
        let head=2*(tid%2)+tid/2%2;
        let word=(q*4+slot)*2048+col;
        &&& 0<=group<groups*chunks<=65536 && group/chunks==q
        &&& 0<=tid<128 && tid%32<4 && head==slot
        &&& (group%chunks)*64+(tid/32)*16+col%16==col
        &&& 0<=word<16777216 && word/2048==q*4+head && word%2048==col
    }),
{
    let chunks=(keys+63)/64;
    assert(0<=q*chunks+col/64<groups*chunks<=65536) by(nonlinear_arith)
        requires 0<=q<groups<=2048, 0<=col/64<chunks<=32;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        q*chunks+col/64,chunks,q,col/64);
}

/// A live ordinal has one chunk, half, lane and group of four loads.
/// Every source lane owns exactly that ordinal after the tail clamp.
/// Both 32-key halves accumulate into the same 64-key partial.
pub proof fn value_broadcast(keys:int, col:int)
    requires 0<=col<keys<=2048,
    ensures ({
        let chunk=col/64;
        let half=col%64/32;
        let first=chunk*64+half*32;
        let live=if keys-first<32 {keys-first} else {32int};
        let lane=col%32;
        &&& 0<=chunk<32 && 0<=half<2
        &&& first+lane==col && 0<=lane<live<=32
        &&& first+live<=keys
        &&& (lane/4)*4+lane%4==lane
        &&& lane<live/4*4 ==> (lane/4)*4+3<live
        &&& lane>=live/4*4 ==> live-lane<=3
    }),
{}

/// The same quartet permutation selects one query position instead of a
/// head in the indexer. Every live (row, key) belongs to one warp and lane,
/// including the last partial tile. Visibility is checked before publishing.
pub proof fn index_reuse_owner(rows:int, row:int, col:int, capacity:int)
    requires 1<=rows<=256, 0<=row<rows, 0<=col<capacity<=1048576,
    ensures ({
        let tiles=(rows+7)/8;
        let group=(col/8)*tiles+row/8;
        let part=row%8/4;
        let slot=row%4;
        let lane=slot/2+(slot%2)*2;
        let tid=col%8*32+lane;
        let published=(group%tiles)*8+part*4+(lane%2)*2+(lane/2)%2;
        &&& 0<=group<4194304 && 0<=tid<256 && 0<=lane<4
        &&& 0<=part<2 && tid%32==lane
        &&& published==row
        &&& (group/tiles)*8+tid/32==col
        &&& col*128+127<134217728
        &&& 0<=row*capacity+col<268435456
    }),
{
    let tiles=(rows+7)/8;
    assert(1<=tiles<=32 && 0<=row/8<tiles);
    assert(0<=(col/8)*tiles+row/8<4194304) by(nonlinear_arith)
        requires 0<=col/8<=131071, 1<=tiles<=32, 0<=row/8<tiles;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        (col/8)*tiles+row/8,tiles,col/8,row/8);
    assert(0<=row*capacity+col<268435456) by(nonlinear_arith)
        requires 0<=row<256, 0<=col<capacity<=1048576;
}

/// Every packed V word is read by the owner of its two output coordinates.
/// Each head in the quartet has its own accumulator and destination.
pub proof fn value_reuse_owner(q:int, slot:int, key:int, coordinate:int)
    requires 0<=q<2048, 0<=slot<4, 0<=key<1048576, 0<=coordinate<256,
    ensures ({
        let tid=coordinate/2;
        let half=coordinate%2;
        let word=key*128+tid;
        let index=slot*2+half;
        let output=(q*4+slot)*256+2*tid+half;
        &&& 0<=tid<128 && 0<=half<2
        &&& 0<=word<134217728 && 2*word+half==key*256+coordinate
        &&& 0<=index<8 && index/2==slot && index%2==half
        &&& 0<=output<2097152
        &&& output/256/4==q && output/256%4==slot && output%256==coordinate
    }),
{}

}
