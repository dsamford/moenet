//! Native workgroup shapes and logical signed-byte operand ownership.
//! The host validates geometry before it accepts a compiled device's tile.
//! These integer models assume the advertised subgroup width and ISA
//! fragment layout. They do not verify the driver or generated machine code.
use vstd::prelude::*;

verus! {

pub const CUDA_IMMA:u32 = 1;
pub const AMD_WMMA:u32 = 2;
pub const AMD_MFMA:u32 = 3;
pub const INTEL_DPAS:u32 = 4;
pub const APPLE_SIMD:u32 = 5;
pub const APPLE_TENSOR:u32 = 6;

/// Reject geometries that happen to fit the generic grid calculation
/// but would leave holes or produce overlapping writers on this backend.
#[inline]
pub fn native_tile(kind:u32, columns:u32, threads:u32) -> (ok:bool)
    ensures
        ok == (
            (kind == CUDA_IMMA && (columns==32 || columns==64 || columns==128)
                && threads == 2 * columns)
            || (columns == 64 && (
                ((kind==AMD_WMMA || kind==APPLE_SIMD) && threads==128)
                || (kind==AMD_MFMA && threads==256)
                || (kind==INTEL_DPAS && threads==64)
                || (kind==APPLE_TENSOR && threads==32)))),
        ok ==> 32 <= columns <= 128 && 32 <= threads <= 256,
        ok && kind==CUDA_IMMA ==> columns / 16 == threads / 32,
        ok && kind==AMD_WMMA ==> threads / 32 == 4,
        ok && kind==AMD_MFMA ==> threads / 64 == 4,
        ok && kind==INTEL_DPAS ==> threads / 16 == 4 && threads / 8 == 8,
{
    if kind == CUDA_IMMA {
        return (columns==32 || columns==64 || columns==128) && threads==columns*2;
    }
    if columns != 64 { return false; }
    if kind==AMD_WMMA || kind==APPLE_SIMD { threads==128 }
    else if kind==AMD_MFMA { threads==256 }
    else if kind==INTEL_DPAS { threads==64 }
    else { kind==APPLE_TENSOR && threads==32 }
}

/// Offsets of the two possible four-byte GGUF weight loads, relative
/// to the start of the current block. MXFP4 uses a one-byte exponent
/// and two nibbles per byte. Q8_0 uses a two-byte scale and one signed
/// byte per element. Neither word may cross into the next block.
pub open spec fn gguf_load(k:int,mx:int,shift:int,q8:int,byte:int) -> bool {
    &&& 0 <= k < 32 && 0 <= byte < 4
    &&& 1 <= mx && mx + 4 <= 17
    &&& mx + byte == 1 + k%16
    &&& shift == 4*(k/16)
    &&& 2 <= q8 && q8 + 4 <= 34
    &&& q8 + byte == 2 + k
}

/// Direct path, including gfx906. Four adjacent lanes share one output.
/// Each lane reads one four-byte word from each half. XOR deltas 1 and
/// 2 stay inside the same quartet, wave and logical output column.
#[allow(dead_code)]
pub fn dot_source(column:u32, k:u32) -> (out:Option<(u32,u32,u32)>)
    ensures
        out.is_some() == (column < 64 && k < 32),
        out.is_some() ==> {
            let (tid,word,byte) = out.unwrap();
            &&& tid < 256 && word < 8 && byte < 4
            &&& tid / 4 == column
            &&& word % 4 == tid % 4
            &&& 4 * word + byte == k
            &&& (word / 4) * 16 + (tid % 4) * 4 + byte == k
            &&& gguf_load(k as int, 1+(tid%4)*4, (word/4)*4,
                         2+(word/4)*16+(tid%4)*4, byte as int)
        },
{
    if column >= 64 || k >= 32 { return None; }
    Some((column*4+(k%16)/4,k/4,k%4))
}

proof fn same_subgroups(a:int,b:int)
    requires a/4==b/4,
    ensures a/8==b/8, a/16==b/16, a/32==b/32, a/64==b/64,
{}

pub proof fn dot_quartet(t:u32)
    requires t < 256,
    ensures
        (t^1u32)/4 == t/4, (t^2u32)/4 == t/4, (t^3u32)/4 == t/4,
        (t^1u32)/8 == t/8, (t^2u32)/8 == t/8, (t^3u32)/8 == t/8,
        (t^1u32)/16 == t/16, (t^2u32)/16 == t/16, (t^3u32)/16 == t/16,
        (t^1u32)/32 == t/32, (t^2u32)/32 == t/32, (t^3u32)/32 == t/32,
        (t^1u32)/64 == t/64, (t^2u32)/64 == t/64, (t^3u32)/64 == t/64,
        ((t^2u32)^1u32) == (t^3u32),
        t!=(t^1u32), t!=(t^2u32), t!=(t^3u32),
        (t^1u32)!=(t^2u32), (t^1u32)!=(t^3u32), (t^2u32)!=(t^3u32),
{
    assert((t^1u32)/4 == t/4 && (t^2u32)/4 == t/4 && (t^3u32)/4 == t/4
        && ((t^2u32)^1u32) == (t^3u32)
        && t!=(t^1u32) && t!=(t^2u32) && t!=(t^3u32)
        && (t^1u32)!=(t^2u32) && (t^1u32)!=(t^3u32) && (t^2u32)!=(t^3u32))
        by (bit_vector);
    same_subgroups(t as int,(t^1u32) as int);
    same_subgroups(t as int,(t^2u32) as int);
    same_subgroups(t as int,(t^3u32) as int);
}

/// Any tree of signed 4-, 8-, 16- or 32-term partial dots is bounded by
/// the sum of the per-term bounds. Applies before the block is rescaled.
pub proof fn dot_term(x:int, y:int)
    requires -128 <= x <= 127, -128 <= y <= 127,
    ensures -16384 <= x*y <= 16384,
{
    assert(-16384 <= x*y <= 16384) by (nonlinear_arith)
        requires -128 <= x <= 127, -128 <= y <= 127;
}

pub proof fn dot_merge(left:int, right:int, x:int, y:int)
    requires 0 <= left, 0 <= right, left+right <= 32,
             -16384 * left <= x <= 16384 * left,
             -16384 * right <= y <= 16384 * right,
    ensures
        -16384 * (left+right) <= x+y <= 16384 * (left+right),
        -524288 <= x+y <= 524288,
        i32::MIN < x+y < i32::MAX,
        -16777216 < x+y < 16777216,
{}

/// SM80+ signed MMA. Columns are partitioned into 16-column warps,
/// each of which uses the same m16n8k32 fragment and four accumulators.
/// The row is an activation job and the column is a weight row.
#[allow(dead_code)]
pub fn cuda_writer(columns:u32, row:u32, col:u32) -> (out:Option<(u32,u32)>)
    ensures
        out.is_some() == ((columns==32 || columns==64 || columns==128) && row<8 && col<columns),
        out.is_some() ==> {
            let (tid,reg) = out.unwrap();
            &&& tid < columns*2 && reg < 4
            &&& tid/32 == col/16
            &&& (tid%4)*2 + reg%2 == row
            &&& (tid/32)*16 + (tid%32)/4 + (reg/2)*8 == col
        },
{
    if !(columns==32 || columns==64 || columns==128) || row>=8 || col>=columns {
        return None;
    }
    Some(((col/16)*32+(col%8)*4+row/2,(col%16)/8*2+row%2))
}

pub proof fn cuda_inverse(threads:int, tid:int, reg:int)
    requires threads==64 || threads==128 || threads==256, 0<=tid<threads, 0<=reg<4,
    ensures ({
        let row = (tid%4)*2 + reg%2;
        let col = (tid/32)*16 + (tid%32)/4 + (reg/2)*8;
        &&& 0<=row<8 && 0<=col<threads/2
        &&& (col/16)*32+(col%8)*4+row/2 == tid
        &&& (col%16)/8*2+row%2 == reg
    }),
{}

/// Layout 0: wave64 MFMA K16 twice (gfx908/gfx90a).
/// Layout 1: wave64 MFMA K32 once (gfx942/gfx950).
/// Layout 2: wave32 RDNA4 WMMA K16 twice, eight bytes per lane.
/// Layout 3: wave32 RDNA3 WMMA K16 twice. Each half wave supplies
/// identical 16-byte panels. Model both copies, even for a short batch.
/// Axis is the activation row or weight column within a 16x16 instruction.
#[allow(dead_code)]
pub fn amd_source(layout:u32, axis:u32, k:u32, replica:u32)
    -> (out:Option<(u32,u32,u32)>)
    ensures
        out.is_some() == (layout<4 && axis<16 && k<32
            && (replica==0 || (layout==3 && replica==1))),
        out.is_some() ==> {
            let (round,lane,byte) = out.unwrap();
            &&& lane%16 == axis
            &&& (layout<2 ==> lane<64)
            &&& (layout>=2 ==> lane<32)
            &&& (layout==0 ==> round<2 && byte<4 && round*16 + (lane/16)*4 + byte == k)
            &&& (layout==1 ==> round==0 && byte<8 && (lane/16)*8 + byte == k)
            &&& (layout==2 ==> round<2 && byte<8 && round*16 + (lane/16)*8 + byte == k)
            &&& (layout==3 ==> round<2 && byte<16 && round*16 + byte == k && lane/16 == replica)
        },
{
    if layout>=4 || axis>=16 || k>=32 || !(replica==0 || (layout==3 && replica==1)) {
        return None;
    }
    if layout==0 {Some((k/16,(k%16)/4*16+axis,k%4))}
    else if layout==1 {Some((0,k/8*16+axis,k%8))}
    else if layout==2 {Some((k/16,(k%16)/8*16+axis,k%8))}
    else {Some((k/16,replica*16+axis,k%16))}
}

/// The inverse reconstructs the signed byte at every lane position, so
/// no K slice can be dropped or counted twice per replica.
pub proof fn amd_inverse(layout:int, round:int, lane:int, byte:int)
    requires
        0<=layout<4, 0<=lane, 0<=round, 0<=byte,
        layout<2 ==> lane<64,
        layout>=2 ==> lane<32,
        layout==0 ==> round<2 && byte<4,
        layout==1 ==> round==0 && byte<8,
        layout==2 ==> round<2 && byte<8,
        layout==3 ==> round<2 && byte<16,
    ensures ({
        let k = round*16+byte+if layout==0 {(lane/16)*4}
            else if layout==3 {0int} else {(lane/16)*8};
        let part = lane/16;
        let mx = if layout==0 {part*4} else if layout==3 {0int} else {(part%2)*8};
        let shift = if layout==1 {(part/2)*4} else {round*4};
        let q8 = round*16 + if layout==0 {part*4} else if layout==3 {0int} else {part*8};
        let word = (byte/4)*4;
        &&& 0<=k<32
        &&& gguf_load(k,1+mx+word,shift,2+q8+word,byte%4)
        &&& (layout!=1 ==> round==k/16)
        &&& (layout==0 ==> lane/16==(k%16)/4 && byte==k%4)
        &&& (layout==1 ==> lane/16==k/8 && byte==k%8)
        &&& (layout==2 ==> lane/16==(k%16)/8 && byte==k%8)
        &&& (layout==3 ==> byte==k%16 && 0<=lane/16<2)
        &&& (lane/16)*16+lane%16==lane
    }),
{
    if layout==0 {} else if layout==1 {} else if layout==2 {} else {}
}

/// Four AMD waves. Round-robin accumulator rows for RDNA3, contiguous
/// accumulator rows on the other three layouts. Upper padding never stores.
#[allow(dead_code)]
pub fn amd_writer(layout:u32, count:u32, row:u32, col:u32)
    -> (out:Option<(u32,u32)>)
    ensures
        out.is_some() == (layout<4 && row<count<=8 && col<64),
        out.is_some() ==> {
            let (tid,reg) = out.unwrap();
            &&& tid%16==col%16
            &&& (layout<2 ==> tid<256 && tid/64==col/16 && reg<4 && (tid%64)/16*4+reg==row)
            &&& (layout>=2 ==> tid<128 && tid/32==col/16 && reg<8)
            &&& (layout==2 ==> (tid%32)/16*8+reg==row)
            &&& (layout==3 ==> (tid%32)/16+2*reg==row)
            &&& row*4 < 32
        },
{
    if layout>=4 || count>8 || row>=count || col>=64 {return None;}
    if layout<2 {Some((col/16*64+row/4*16+col%16,row%4))}
    else if layout==2 {Some((col/16*32+col%16,row))}
    else {Some((col/16*32+row%2*16+col%16,row/2))}
}

pub proof fn rdna3_writer_inverse(tid:int,reg:int,count:int)
    requires 0<=tid<128, 0<=reg<8, 1<=count<=8,
             tid%32/16+2*reg < count,
    ensures ({
        let row = tid%32/16+2*reg;
        let col = tid/32*16+tid%16;
        &&& 0<=row<count && 0<=col<64
        &&& col/16*32+row%2*16+col%16==tid && row/2==reg
    }),
{}


/// Intel XMX A is distributed across the subgroup. Each lane supplies
/// four bytes per job at SIMD8 and two bytes per job at SIMD16. B holds
/// eight signed words per column on either width. The two operands
/// reconstruct exactly the same byte in K irrespective of the output lane.
#[allow(dead_code)]
pub fn intel_source(sg:u32, col:u32, k:u32) -> (out:Option<(u32,u32,u32,u32)>)
    ensures
        out.is_some()==((sg==8 || sg==16) && col<64 && k<32),
        out.is_some() ==> {
            let (a,byte,word,offset)=out.unwrap();
            &&& a<64 && a/sg==col/sg
            &&& word<8 && offset<4 && word*4+offset==k
            &&& gguf_load(k as int,1+(word%4)*4,(word/4)*4,2+word*4,offset as int)
            &&& (sg==8 ==> byte<4 && (a%8)*4+byte==k && a%8==word)
            &&& (sg==16 ==> byte<2 && (a%16)*2+byte==k
                    && (a%16)/2==word && (a%2)*2+byte==offset)
        },
{
    if col>=64 || k>=32 {return None;}
    if sg==8 {Some((col/8*8+k/4,k%4,k/4,k%4))}
    else if sg==16 {Some((col/16*16+k/2,k%2,k/4,k%4))}
    else {None}
}

/// Small routed groups use the smallest supported DPAS M. Any extra
/// activation lanes are padded with the first live job. The result bit
/// is also the exact store mask and excludes all repeated jobs.
#[allow(dead_code)]
pub fn dpas_slot(count:u32,row:u32) -> (out:Option<(u32,u32,bool)>)
    ensures
        out.is_some()==(1<=count<=8 && row<8
            && (row<count || (count==3 && row<4) || count>4)),
        out.is_some() ==> {
            let (m,src,write) = out.unwrap();
            &&& m==1 || m==2 || m==4 || m==8
            &&& m/2 < count <= m && row<m
            &&& src < count
            &&& write == (row<count)
            &&& write ==> src==row
            &&& !write ==> src==0
        },
{
    if count==0 || count>8 {return None;}
    let m=if count==1 {1u32} else if count==2 {2u32} else if count<=4 {4u32} else {8u32};
    if row>=m {None} else {Some((m,if row<count {row} else {0},row<count))}
}

pub proof fn dpas_inverse(sg:int,tid:int,byte:int,col:int)
    requires (sg==8 || sg==16), 0<=tid<64, 0<=col<64, tid/sg==col/sg,
             0<=byte, sg==8 ==> byte<4, sg==16 ==> byte<2,
    ensures ({
        let k = if sg==8 {(tid%8)*4+byte} else {(tid%16)*2+byte};
        &&& 0<=k<32
        &&& (sg==8 ==> col/8*8+k/4==tid && k%4==byte)
        &&& (sg==16 ==> col/16*16+k/2==tid && k%2==byte)
        &&& 4*(k/4)+k%4 == k
    }),
{
    if sg==8 {} else {}
}

}
