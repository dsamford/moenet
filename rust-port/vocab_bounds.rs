//! CUDA Q8 vocabulary and mixer fragments shared across 16 dense rows.
//! Executable guards are shared with the host dispatch.
use vstd::prelude::*;

verus! {

/// Pair consecutive eight-row grids. Only Nano and Flash mixer K values
/// are supported. The caller computes groups by summing per-piece grids.
pub fn mixer16(rows:u32,k:u32,groups:u32) -> (out:Option<u32>)
    ensures
        out.is_some() == (16<=rows<=4096 && rows%16==0 && (k==3072 || k==5632)
            && 2<=groups<=12582912 && groups%2==0),
        out.is_some() ==> ({
            &&& 1<=out.unwrap()<=6291456
            &&& 2*out.unwrap()==groups
            &&& rows/16*2==(rows+7)/8
            &&& k/32==96 || k/32==176
            &&& (k/32)%4==0
        }),
{
    if rows<16 || rows>4096 || rows%16!=0 || (k!=3072 && k!=5632)
        || groups<2 || groups>12582912 || groups%2!=0 {
        return None;
    }
    Some(groups/2)
}

/// Each half is one original mixer batch. Every old batch has a unique
/// new batch and half. Column and descriptor ownership stay unchanged.
pub proof fn paired_mixer_batch(rows:int,old:int,part:int,reg:int)
    requires 16<=rows<=4096, rows%16==0, 0<=old<(rows+7)/8,
        0<=part<4, 0<=reg<4,
    ensures ({
        let batch=old/2;
        let half=old%2;
        let row=batch*16+half*8+part*2+reg%2;
        &&& 0<=batch<rows/16 && 0<=half<2
        &&& row==old*8+part*2+reg%2 && 0<=row<rows
        &&& row/16==batch && row%16/8==half
    }),
{}

/// The packed weight bank is [16384, K/32, 136] in u32 words. Both
/// supported K values permit a four-block loop with no padding.
pub fn grid(p:&[u32]) -> (out:Option<(u32,u32)>)
    ensures
        out.is_some() == (p.len()==16 && (p[4]==3072 || p[4]==5632)
            && p[5]==262144 && p[6]==262144 && p[7]==8 && p[8]==0
            && p[10]==0 && p[11]==1 && p[12]==0 && p[13]==16),
        out.is_some() ==> ({
            let (groups,threads) = out.unwrap();
            let blocks = p[4] / 32;
            &&& groups==4096 && threads==128
            &&& groups*64==p[5] && groups*threads*8==p[5]*p[13]
            &&& blocks==96 || blocks==176
            &&& blocks%4==0 && blocks*32==p[4]
            &&& 16384 * blocks * 136 * 4 == p[5]*blocks*34 <= u32::MAX
        }),
{
    if p.len()!=16 || (p[4]!=3072 && p[4]!=5632) || p[5]!=262144 || p[6]!=262144
        || p[7]!=8 || p[8]!=0 || p[10]!=0 || p[11]!=1 || p[12]!=0 || p[13]!=16 {
        return None;
    }
    Some((4096,128))
}

/// Each output has an exact inverse writer in one of two eight-row fragments.
/// The warp maps its 32 lanes and eight result registers to 256 distinct
/// output positions. Relative addresses are in FP32 words.
#[verifier::rlimit(40)]
pub proof fn writer(cta:int,tid:int,half:int,reg:int)
    requires 0<=cta<4096, 0<=tid<128, 0<=half<2, 0<=reg<4,
    ensures ({
        let col = cta*64 + tid/32*16 + tid%32/4 + reg/2*8;
        let row = half*8 + tid%4*2 + reg%2;
        &&& 0 <= row < 16 && 0 <= col < 262144
        &&& 0 <= row*262144 + col < 4194304
        &&& col/64==cta && row/8==half
        &&& col%64/16*32 + col%8*4 + row%8/2==tid
        &&& col%16/8*2 + row%2==reg
    })
{
    assert(tid % 32 == tid%32/4*4 + tid%4);
    assert(reg == reg/2*2 + reg%2);
}

/// Conversely no vocabulary cell is omitted. The second MMA uses the same
/// operand A and the same two weight scales as the first.
pub proof fn covers(row:int,col:int)
    requires 0<=row<16,0<=col<262144,
    ensures ({
        let cta = col/64;
        let tid = col%64/16*32 + col%8*4 + row%8/2;
        let half = row/8;
        let reg = col%16/8*2 + row%2;
        &&& 0<=cta<4096 && 0<=tid<128 && 0<=half<2 && 0<=reg<4
        &&& cta*64 + tid/32*16 + tid%32/4 + reg/2*8 == col
        &&& half*8 + tid%4*2 + reg%2 == row
    })
{
    let warp = col%64/16;
    let g = col%8;
    let part = row%8/2;
    let tid = warp*32 + g*4 + part;
    let reg = col%16/8*2 + row%2;
    assert(0<=warp<4 && 0<=g<8 && 0<=part<4);
    assert(tid/32==warp && tid%32/4==g && tid%4==part);
    assert(reg/2==col%16/8 && reg%2==row%2);
    assert(col/64*64 + warp*16 + col%16==col);
    assert(col%16 == col%16/8*8 + g);
    assert(row/8*8 + part*2 + row%2==row);
}

/// The lower/upper B and scale displacements reproduce the old independent
/// dense launches. Every load, including the final 128-bit weight vector,
/// falls inside its exact packed region. No head padding is assumed.
pub proof fn inputs(blocks:int,warp:int,lane:int,half:int,b:int)
    requires blocks==96 || blocks==176,
        0<=warp<16384,0<=lane<32,0<=half<2,0<=b<blocks,
    ensures ({
        let w = (warp*blocks+b)*136;
        let c = lane/4*blocks*8 + lane%4 + b*8 + half*64*blocks;
        let s = lane%4*2*blocks + b + half*8*blocks;
        &&& 0<=w && w+lane*4+3 < w+128
        &&& w*2 + 256 + lane/4 + 8 < (w+136)*2 <= 16384*blocks*272
        &&& c == ((half*8+lane/4)*blocks + b)*8 + lane%4
        &&& s == (half*8+lane%4*2)*blocks + b
        &&& 0<=c && c+4 < 16*blocks*8
        &&& 0<=s && s+blocks < 16*blocks
    })
{
    if blocks==96 {} else {}
}

/// The eight-query index launch writes every valid causal score once.
/// Number of rows is the live tile, not the total prompt length.
pub proof fn find_writer(pos:int,rows:int,row:int,col:int)
    requires 0<=pos, 1<=rows<=256, pos+rows<=1048576,
        0<=row<rows, 0<=col<pos+row+1,
    ensures ({
        let tiles=(rows+7)/8;
        let group=col/8*tiles + row/8;
        &&& 1<=tiles<=32
        &&& 0<=group<tiles*((pos+rows+7)/8)<=4194304
        &&& group%tiles*8 + row%8 == row
        &&& group/tiles*8 + col%8 == col
        &&& row*1048576+col<268435456
    })
{
    let tiles=(rows+7)/8;
    assert(0<=row/8<tiles);
    let rank=col/8;
    assert(rank+1 <= (pos+rows+7)/8);
    vstd::arithmetic::mul::lemma_mul_upper_bound(tiles,32,(pos+rows+7)/8,131072);
    vstd::arithmetic::mul::lemma_mul_inequality(rank+1,(pos+rows+7)/8,tiles);
    assert((rank+1)*tiles==rank*tiles+tiles) by(nonlinear_arith);
    assert((pos+rows+7)/8*tiles==tiles*((pos+rows+7)/8)) by(nonlinear_arith);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        rank*tiles + row/8,tiles,rank,row/8);
}

/// Histogram replicas are disjoint. One counter per active lane is
/// equivalent to one update per equal-digit peer set of the same size.
pub proof fn histogram(tid:int,digit:int,other:int)
    requires 0<=tid<256,0<=digit<256,0<=other<256,
    ensures 0<=tid/64*256+digit<1024,
        (tid/64!=other/64) ==> tid/64*256+digit != other/64*256+digit,
        tid/32<8 && tid%32<32,
{}

/// Descending exclusive counts select exactly one digit. Within its bucket,
/// the selected rank remains one-based, bounded by the bucket population.
pub proof fn radix_digit(prefix:int,population:int,rank:int,next:int)
    requires 0<=prefix<rank<=prefix+population<=1048576,
        prefix+population<=next<=1048576,
    ensures 1<=rank-prefix<=population,
        !(next < rank),
        prefix + (rank-prefix)==rank,
{}

/// At the last digit, needed=top-count(greater). Store exactly the first
/// needed ties. Any earlier rejected tie contributes nothing to position.
pub proof fn stable_rank(top:int,needed:int,greater:int,equal:int,above:bool)
    requires 1<=needed<=top<=2048, 0<=equal<=1048576, 0<=greater<=top-needed,
        if above { greater<top-needed } else { equal<needed },
    ensures ({
        let rank=greater+if equal<needed {equal} else {needed};
        let next_equal=if above {equal} else {equal+1};
        let next_greater=if above {greater+1} else {greater};
        &&& 0<=rank<top
        &&& rank+1 == next_greater + if next_equal<needed {next_equal} else {needed}
    })
{}

} // verus!
