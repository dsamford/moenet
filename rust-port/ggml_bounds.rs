//! Geometry of the b13735 CUDA draft kernels. These lemmas cover element
//! ownership, staging and relative addresses. They do not model the CUDA
//! compiler, instruction rounding, or synchronization of a running GPU.
use vstd::prelude::*;

verus! {

/// Every valid 512-way router result has exactly one unmasked writer.
/// The last CTA row group may contain fewer than eight live tokens.
pub proof fn gate_cover(rows:int, row:int, col:int)
    requires 1<=rows<=16, 0<=row<rows, 0<=col<512,
    ensures ({
        let group = row/8*32 + col/16;
        let tid = row%8*16 + col%16;
        &&& 0<=group<32*((rows+7)/8)<=64
        &&& 0<=tid<128
        &&& group/32*8 + tid/16 == row
        &&& group%32*16 + tid%16 == col
        &&& 0<=row*512+col<rows*512<=8192
    })
{}

pub proof fn gate_writer(rows:int, group:int, tid:int)
    requires 1<=rows<=16, 0<=group<32*((rows+7)/8), 0<=tid<128,
        group/32*8 + tid/16 < rows,
    ensures ({
        let row = group/32*8 + tid/16;
        let col = group%32*16 + tid%16;
        &&& 0<=row<rows && 0<=col<512
        &&& row/8*32 + col/16 == group
        &&& row%8*16 + col%16 == tid
    })
{}

/// A TF32 fragment stores four results per lane, distributed at offsets
/// 0, 16, 8 and 24. The inverse identifies its warp, lane and register.
pub proof fn gate_fragment(warp:int, lane:int, reg:int)
    requires 0<=warp<8, 0<=lane<32, 0<=reg<4,
    ensures ({
        let row = lane%4*2 + reg%2;
        let col = lane/4 + reg/2*8;
        let slot = warp*128 + lane%4*32 + lane/4 + reg%2*16 + reg/2*8;
        &&& 0<=slot<1024
        &&& 0<=row<8 && 0<=col<16
        &&& slot == warp*128 + row*16 + col
        &&& slot/128==warp
        &&& col%8*4 + row/2 == lane
        &&& col/8*2 + row%2 == reg
    })
{}

/// Every term read by a writer is initialized by one fragment in each warp.
pub proof fn gate_reduction(warp:int, tid:int)
    requires 0<=warp<8, 0<=tid<128,
    ensures ({
        let lane = tid%8*4 + (tid/16)/2;
        let reg = tid%16/8*2 + tid/16%2;
        &&& 0<=lane<32 && 0<=reg<4
        &&& warp*128 + lane%4*32 + lane/4 + reg%2*16 + reg/2*8 == warp*128 + tid
        &&& warp*128 + tid < 1024
    })
{}

/// K is partitioned into cyclic 32-element chunks. The two operands for
/// one fragment have displacement 0 or 4, with no padded payload reads.
pub proof fn gate_input(k:int, col:int, row:int, rows:int, j:int)
    requires k==3072 || k==5632, 0<=col<512, 0<=row<rows<=16, 0<=j<k,
    ensures ({
        let warp = j%256/32;
        let block = (j/256)*256 + warp*32;
        let part = j%32/8;
        let half = j%8/4;
        let sub = j%4;
        &&& 0<=warp<8 && 0<=block && block+31<k
        &&& 0<=part<4 && 0<=half<2 && 0<=sub<4
        &&& block + part*8 + half*4 + sub == j
        &&& 0<=row*k+j<rows*k<=90112
        &&& 0<=col*k+j<512*k<=2883584
    })
{
    if k==3072 {} else {}
}

/// MMVQ splits one block over four lanes for Q8_0, two for MXFP4.
/// Each pair of packed words has a unique thread and loop iteration.
pub proof fn mmvq_owner(warps:int, lanes:int, b:int, segment:int)
    requires warps==1 || warps==2 || warps==4,
        lanes==2 || lanes==4, 0<=b<352, 0<=segment<lanes,
    ensures ({
        let step = (warps*32)/lanes;
        let tid = (b%step)*lanes + segment;
        &&& 0<step<=64
        &&& 0<=tid<warps*32<=128
        &&& tid%lanes==segment
        &&& tid/lanes + (b/step)*step == b
        &&& 512+tid<1024
    })
{
    if lanes==2 {
        if warps==1 {} else if warps==2 {} else {}
    } else {
        if warps==1 {} else if warps==2 {} else {}
    }
}

/// proj_word may fetch a second aligned u32 to span an unaligned pair.
/// The active GGUF bank ends on a four-byte boundary. Neither load crosses
/// its end, even in the last block. The activation has eight u32 per block.
pub proof fn mmvq_mx_reads(blocks:int, b:int, segment:int)
    requires 0<=b<blocks, blocks%4==0,
        0<=segment<2, blocks*17<=u32::MAX,
    ensures ({
        let last = b*17 + 1 + segment*8 + 7;
        let code = b*8 + 2*segment;
        &&& 0<=b*17<=last<(b+1)*17<=blocks*17
        &&& (last/4)*4+3 < blocks*17 <= u32::MAX
        &&& b*8<=code && code+5<(b+1)*8
    })
{}

pub proof fn mmvq_q8_reads(blocks:int, b:int, segment:int)
    requires 0<=b<blocks, blocks%4==0,
        0<=segment<4, blocks*34<=u32::MAX,
    ensures ({
        let last = b*34 + 2 + segment*8 + 7;
        let code = b*8 + 2*segment;
        &&& 0<=b*34<=last<(b+1)*34<=blocks*34
        &&& (last/4)*4+3 < blocks*34 <= u32::MAX
        &&& b*8<=code && code+1<(b+1)*8
    })
{}

/// Split a float4 column into complete logical passes.
proof fn rms_pass(size:int, col:int)
    requires size==256 || size==512 || size==1024, 0<=col<5632,
    ensures 0<=col/4%size<size,
        (col/4%size)*4 + col/4/size*(size*4) + col%4 == col,
{
    if size==256 {
        assert((col/4%256)*4 + col/4/256*1024 + col%4 == col);
    } else if size==512 {
        assert((col/4%512)*4 + col/4/512*2048 + col%4 == col);
    } else {
        assert((col/4%1024)*4 + col/4/1024*4096 + col%4 == col);
    }
}

/// Each active 512-value chunk of the few-row MMQ path has 16 complete
/// Q8_0 blocks. Threads 0..3 accumulate exactly the staged chunk they own.
pub proof fn mmq_stage(blocks:int, b:int)
    requires 64<=blocks<=352, blocks%16==0, 0<=b<blocks,
    ensures ({
        let first = b/64*64;
        let writer = b%64*4;
        let warp = b%64/16;
        &&& 0<=writer && writer+3<256
        &&& first+writer/4 == b
        &&& 0<=warp<4
        &&& first+warp*16<=b<first+(warp+1)*16<=blocks
        &&& 512+writer/4==512+b%64<576
    })
{}

/// Logical RMS lanes operate on groups of four floats. A 256-thread
/// launch runs up to four passes and stores at most 32 warp totals.
pub proof fn rms_column(width:int, col:int)
    requires width==768 || width==1536 || width==3072 || width==5632,
        0<=col<width,
    ensures ({
        let size:int = if width>2048 {1024} else if width>1024 {512} else {256};
        let logical = col/4%size;
        let tid = logical%256;
        let pass = logical/256;
        &&& 0<=tid<256 && 0<=pass<4
        &&& tid+pass*256 == logical < size
        &&& 512+logical/32 < 544
        &&& logical*4 + col/4/size*(size*4) + col%4 == col
        &&& col/4*4+3 < width
    })
{
    let size:int = if width>2048 {1024} else if width>1024 {512} else {256};
    rms_pass(size,col);
}

/// Nano W4A4 quantization writes 16 packed bytes per QK=32 activation
/// block. The upper half is provided by the partner lane at distance 16.
pub proof fn mx_pack(rows:int, b:int, lane:int)
    requires 8<=rows<=16, 0<=b<rows*24, 0<=lane<16,
    ensures ({
        let addr = b*16 + lane;
        &&& 0<=addr<rows*384<=6144
        &&& addr/16==b && addr%16==lane
        &&& b*32<=b*32+lane && b*32+lane+16 < (b+1)*32<=rows*768
        &&& (b/8)*8 + (b%8*32 + lane)/32 == b
    })
{}

/// Each MXFP4 instruction consumes two complete blocks of each operand.
/// The odd lanes supply the scale pair of the second output row. The
/// final unaligned four-byte load ends within the raw, unpadded bank.
pub proof fn mx_operand(
    rows:int, job:int, expert:int, bank:int, tile:int, lane:int, block:int
)
    requires 8<=rows<=16, 0<=job<rows*10, 0<=expert<bank<=512,
        0<=tile<256, 0<=lane<32, 0<=block<24, block%2==0,
    ensures ({
        let col = tile*16 + lane/4;
        let src = job/10*24 + block;
        let w = ((expert*4096 + col)*24 + block)*17;
        let hi = w + 8*24*17;
        let scale = w + lane%2*8*24*17;
        let end = hi + lane%4*4 + 1 + 17 + 3;
        &&& 0<=col && col+8<4096
        &&& 0<=w<=scale<=hi
        &&& hi+17<end
        &&& end/4*4+3<bank*4096*24*17<=u32::MAX
        &&& 0<=src && src+1<rows*24
        &&& src*4 + lane%4 + 4 < rows*24*4
    })
{}

/// Replicating the input across eight MMA columns leaves one writer
/// per result. Lane mod four is always zero for both result registers.
pub proof fn mx_writer(rows:int, job:int, col:int)
    requires 8<=rows<=16, 0<=job<rows*10, 0<=col<4096,
    ensures ({
        let group = job*256 + col/16;
        let lane = col%8*4;
        let reg = col%16/8;
        &&& 0<=group<rows*10*256<=40960
        &&& 0<=lane<32 && lane%4==0 && 0<=reg<2
        &&& group/256==job
        &&& group%256*16 + lane/4 + reg*8==col
        &&& job*4096+col<rows*10*4096
    })
{}

/// A full-MMQ tile is partitioned by the same integer intervals as
/// Stream-K. The 5090 supplies at most 170 CTAs. Both latent-up matrices
/// have a whole number of 128-output tiles and 256-input chunks.
pub proof fn stream_nano(col:int, chunk:int)
    requires 0<=col<3072, 0<=chunk<3,
    ensures ({
        let start = col/128*3;
        let unit = start+chunk;
        let owner = ((unit+1)*72 - 1)/72;
        let lower = owner*72/72;
        let upper = (owner+1)*72/72;
        &&& 0<=unit<72
        &&& owner==unit
        &&& lower==unit && upper==unit+1
        &&& 512+chunk*8+7 < 576 && 576+chunk < 582
    })
{}

pub proof fn stream_flash(col:int, chunk:int)
    requires 0<=col<5632, 0<=chunk<6,
    ensures ({
        let start = col/128*6;
        let unit = start+chunk;
        let owner = ((unit+1)*170 - 1)/264;
        let lower = owner*264/170;
        let upper = (owner+1)*264/170;
        &&& 0<=unit<264
        &&& 0<=owner<170
        &&& 0<=lower<=unit<upper<=264
        &&& lower>=start-1 && upper<=start+7
        &&& 512+chunk*8+7 < 576 && 576+chunk < 582
    })
{}

} // verus!
