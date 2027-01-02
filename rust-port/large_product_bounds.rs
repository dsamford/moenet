//! CUDA Q8_0 prompt products. Each block replaces two consecutive
//! sixteen-row batches for the same group of 64 output channels.
use vstd::prelude::*;

verus! {

/// Small projections never read a partial tile. Dense input has one job;
/// the routed launch has one possible record per slot, before compaction.
pub fn short_shape(k:u32,n:u32,jobs:u32,routed:bool) -> (ok:bool)
    ensures
        ok ==> 1<=k/32<=2048 && k/32%4==0 && k/32*32==k,
        ok ==> 1<=n/16<=16384 && n/16*16==n,
        ok ==> if routed { 1<=jobs/10<=4 && jobs/10*10==jobs } else { jobs==1 },
{
    128<=k && k<=65536 && k%128==0 && 16<=n && n<=262144 && n%16==0 &&
        if routed { 10<=jobs && jobs<=40 && jobs%10==0 } else { jobs==1 }
}

/// In a singleton record all eight B vectors are the same. Only lane
/// 4*g can store either of columns g, g+8, as in the generic projection.
pub proof fn singleton(col:int)
    requires 0<=col<16,
    ensures ({
        let tid=col%8*4;
        &&& 0<=tid<32 && tid%4==0
        &&& tid/4+col/8*8==col
        &&& 0<=col/8<=1
    }),
{}

/// Four neighbouring blocks use the same 64-column tile. The outer
/// quotient still enumerates all tiles once per strip of 128 rows.
pub fn full_strips(rows:u32) -> (ok:bool)
    ensures ok ==> 1<=rows/128<=32 && rows/128*4==rows/32 && rows/32*32==rows,
{
    128<=rows && rows<=4096 && rows%128==0
}

/// With q the flattened (strip,tile) ordinal, the four low group values
/// are in bijection with the four consecutive 32-row panels of that tile.
pub proof fn strip(q:int,s:int,lane:int)
    requires 0<=q<268435456, 0<=s<32, 0<=lane<4,
    ensures ({
        let group=q*4+lane;
        let panel=s*4+group%4;
        &&& 0<=group<1073741824 && group/4==q
        &&& 0<=panel<128 && panel/4==s && panel%4==lane
        &&& panel*32+31<(s+1)*128
    }),
{}

/// The dense and bundle callers have already validated a sixteen-row grid.
/// An odd number of batches, a short tail or an undersubscribed grid stays
/// on the original path. There is no padding in the thirty-two-row kernel.
pub fn grid(rows:u32,k:u32,old:u32) -> (r:Option<u32>)
    ensures
        r.is_some() == (128<=rows<=4096 && rows%32==0 &&
            128<=k<=65536 && k%128==0 && 640<=old<=2147483647 && old%2==0),
        r.is_some() ==> ({
            &&& 320<=r.unwrap()<=1073741823
            &&& r.unwrap()*2==old
            &&& rows/32*2==(rows+15)/16
            &&& k/32*32==k && k/32%4==0
        }),
{
    if rows<128 || rows>4096 || rows%32!=0 || k<128 || k>65536 || k%128!=0 ||
        old<640 || old>2147483647 || old%2!=0 {
        None
    } else {
        Some(old/2)
    }
}

/// Inverse of the device store. Each lane writes four 8-row panels, two
/// 16-column panels and four MMA registers per panel pair. The forward map
/// reconstructs both coordinates, independently of row stride.
pub proof fn writer(row:int,col:int)
    requires 0<=row<32, 0<=col<64,
    ensures ({
        let tid = col/32*32 + col%8*4 + row%8/2;
        let panel = row/8;
        let right = col%32/16;
        let reg = col%16/8*2 + row%2;
        &&& 0<=tid<64 && 0<=panel<4 && 0<=right<2 && 0<=reg<4
        &&& tid/32*32 + right*16 + tid%32/4 + reg/2*8 == col
        &&& panel*8 + tid%4*2 + reg%2 == row
    })
{
    let part=row%8/2;
    let tid=col/32*32 + col%8*4 + part;
    let reg=col%16/8*2 + row%2;
    assert(0<=part<4);
    assert(0<=col%8*4 + part<32);
    assert(tid%32==col%8*4 + part);
    assert(tid/32==col/32);
    assert(tid%32/4==col%8 && tid%4==part);
    assert(col==col/32*32 + col%32/16*16 + col%16);
    assert(reg/2==col%16/8 && reg%2==row%2);
    assert(row/8*8 + part*2 + row%2==row);
    assert(col%16==col%16/8*8+col%8);
}

/// Inverting the forward map also gives the original writer, so two
/// distinct lane, panel or register tuples cannot race on an output.
pub proof fn unique(tid:int,panel:int,right:int,reg:int)
    requires 0<=tid<64, 0<=panel<4, 0<=right<2, 0<=reg<4,
    ensures ({
        let col = tid/32*32 + right*16 + tid%32/4 + reg/2*8;
        let row = panel*8 + tid%4*2 + reg%2;
        &&& 0<=row<32 && 0<=col<64
        &&& col/32*32 + col%8*4 + row%8/2 == tid
        &&& row/8==panel && col%32/16==right && col%16/8*2+row%2==reg
    })
{
    let col = tid/32*32 + right*16 + tid%32/4 + reg/2*8;
    let row = panel*8 + tid%4*2 + reg%2;
    assert(col/32==tid/32 && col%32/16==right);
    assert(col%16/8==reg/2 && col%8==tid%32/4);
    assert(tid%32/4*4 + tid%4 == tid%32);
    assert(row/8==panel && row%8/2==tid%4 && row%2==reg%2);
}

/// Every K step consumes one full pair of 32-code blocks, in the original
/// increasing order. The two operands are never reduced together.
pub proof fn k_pair(k:int,b:int)
    requires 128<=k<=65536, k%128==0, 0<=b<k/32, b%2==0,
    ensures b+1<k/32, b*32+63<k, (b+1)*32==b*32+32,
{}

/// The A tile loads 16 signed bytes per lane, followed by two half
/// precision scales. The B loads in all four panels stay in their rows.
pub proof fn fragment(lane:int,panel:int)
    requires 0<=lane<32, 0<=panel<4,
    ensures
        lane*4+3<128,
        256+lane/4+8<272,
        0<=panel*8+lane/4<32,
        lane%4+4<8,
        0<=panel*8+lane%4*2 && panel*8+lane%4*2+1<32,
{}
}
