//! Reference arithmetic for the CUDA m16n8k32 projections. The equations
//! model the PTX register layout and the GGUF conversion in device/matrix.rs.
//! They do not model the CUDA compiler, the MMA instruction or FP32 rounding.
use vstd::prelude::*;

verus! {

/// The mixer descriptors occupy 4 words each after an 8-word header.
/// Each descriptor contributes its own rounded-up tile count. Rounding
/// the sum of widths instead could lose a partial tile at every boundary.
pub open spec fn tiles(ns:Seq<u32>,i:int) -> int
    decreases i,
{
    if i <= 0 || i > ns.len() { 0 }
    else { tiles(ns,i-1) + (ns[i-1] as int + 63) / 64 }
}

pub open spec fn widths(ns:Seq<u32>) -> bool {
    &&& 1 <= ns.len() <= 6
    &&& forall|j:int| 0 <= j < ns.len() ==>
        8 <= #[trigger] ns[j] <= 262144 && ns[j] % 8 == 0
}

/// Equivalent to the six piece! calls with zero-filled unused descriptors.
pub fn bundle(ns:&[u32], rank:u32) -> (result:Option<(usize,u32)>)
    requires widths(ns@),
    ensures
        result.is_some() == (rank < tiles(ns@,ns.len() as int)),
        result.is_some() ==> {
            let (i,tile) = result.unwrap();
            &&& i < ns.len() && 8 + 4*i + 3 < 32
            &&& tiles(ns@,i as int) + tile == rank < tiles(ns@,i as int + 1)
            &&& 64 * tile < ns[i as int]
        },
{
    let mut tile=rank;
    let mut i=0usize;
    while i < ns.len()
        invariant
            widths(ns@), i <= ns.len(),
            tiles(ns@,i as int) + tile == rank,
        decreases ns.len() - i,
    {
        let n = ns[i];
        let width = (n+63)/64;
        assert(tiles(ns@,i as int+1) == tiles(ns@,i as int) + width);
        if tile < width {
            proof { ordered(ns@,i as int+1,ns.len() as int); }
            return Some((i,tile));
        }
        tile -= width;
        i += 1;
    }
    None
}

proof fn ordered(ns:Seq<u32>,i:int,j:int)
    requires widths(ns), 0 <= i <= j <= ns.len(),
    ensures i + tiles(ns,j) >= j + tiles(ns,i),
        tiles(ns,j) - tiles(ns,i) <= 4096 * (j-i),
    decreases j-i,
{
    if i < j {
        ordered(ns,i,j-1);
        assert(8 <= ns[j-1] <= 262144);
    }
}

/// Distinct piece ranks occupy disjoint half-open ranges. Both the number
/// of pieces and the aggregate launched grid are bounded on the host.
pub proof fn disjoint(ns:Seq<u32>,i:int,j:int,rows:int)
    requires widths(ns), 0 <= i <= j < ns.len(), 1 <= rows <= 4096,
    ensures
        i < j ==> tiles(ns,i+1) <= tiles(ns,j),
        1 <= tiles(ns,ns.len() as int) <= 24576,
        1 <= tiles(ns,ns.len() as int) * ((rows+7)/8) <= 12582912,
        tiles(ns,ns.len() as int) * ((rows+7)/8) * 128 <= u32::MAX,
{
    if i<j { ordered(ns,i+1,j); }
    ordered(ns,0,ns.len() as int);
    let t = tiles(ns,ns.len() as int);
    let batches = (rows+7)/8;
    assert(1 <= t*batches <= 12582912) by (nonlinear_arith)
        requires 1 <= t <= 24576, 1 <= batches <= 512;
}

/// A producer for every requested live cell, inverse to mixer_store.
/// rank is local to the selected descriptor, before adding its tile prefix.
pub proof fn mixer_owner(n:int, rows:int, row:int, col:int)
    requires 8 <= n <= 262144, n%8 == 0, 1 <= rows <= 4096,
        0 <= row < rows, 0 <= col < n,
    ensures ({
        let batch = row / 8;
        let tile = col / 64;
        let tid = col % 64 / 16 * 32 + col % 8 * 4 + row % 8 / 2;
        let frag = col % 16 / 8 * 2 + row % 2;
        let start = tile*64 + tid/32*16;
        &&& 0 <= batch < (rows+7)/8 && 0 <= tile < (n+63)/64
        &&& 0 <= tid < 128 && 0 <= frag < 4 && start < n
        &&& start + tid%32/4 + frag/2*8 == col
        &&& batch*8 + tid%4*2 + frag%2 == row
    }),
{
    let warp = col % 64 / 16;
    let g = col % 8;
    let part = row % 8 / 2;
    let tid = warp * 32 + g * 4 + part;
    let frag = col % 16 / 8 * 2 + row % 2;
    assert(0<=warp<4 && 0<=g<8 && 0<=part<4);
    assert(tid/32==warp && tid%32/4==g && tid%4==part);
    assert(frag/2==col%16/8 && frag%2==row%2);
    assert(col/64*64 + warp*16 + col%16==col);
    assert(col%16 == col%16/8*8 + g);
    assert(row/8*8 + part*2 + row%2==row);
}

/// A descriptor's address survives its two-word argument representation.
/// This does not establish validity or ownership of a device pointer.
pub proof fn split_pointer(addr:u64)
    ensures (addr as u32) as u64 | ((((addr >> 32) as u32) as u64) << 32) == addr,
{
    assert((addr as u32) as u64 | ((((addr >> 32) as u32) as u64) << 32) == addr)
        by (bit_vector);
}

/// The sum of the individual matrix_grid results equals the number of
/// bundled CTAs: one CTA per piece tile for each group of eight rows.
pub open spec fn groups(ns:Seq<u32>, i:int, rows:int) -> int
    decreases i,
{
    if i <= 0 || i > ns.len() { 0 }
    else { groups(ns,i-1,rows) + ((ns[i-1] as int + 63) / 64)*((rows+7)/8) }
}

pub proof fn aggregate(ns:Seq<u32>,i:int,rows:int)
    requires widths(ns), 0 <= i <= ns.len(), 1 <= rows <= 4096,
    ensures groups(ns,i,rows) == tiles(ns,i) * ((rows+7)/8),
        0 <= groups(ns,i,rows) <= 12582912,
    decreases i,
{
    ordered(ns,0,i);
    let batches = (rows+7)/8;
    let t = tiles(ns,i);
    if i > 0 {
        aggregate(ns,i-1,rows);
        let prev = tiles(ns,i-1);
        let add = (ns[i-1] as int + 63)/64;
        assert(t == prev + add);
        assert(groups(ns,i,rows) == groups(ns,i-1,rows) + add*batches);
        assert(groups(ns,i-1,rows) == prev*batches);
        assert((prev+add)*batches == prev*batches + add*batches) by (nonlinear_arith);
        assert(groups(ns,i,rows) == t*batches);
    } else {
        assert(t == 0 && groups(ns,i,rows) == 0);
        assert(t*batches == 0) by (nonlinear_arith) requires t==0;
    }
    assert(0 <= t*batches <= 12582912) by (nonlinear_arith)
        requires 0 <= t <= 24576, 1 <= batches <= 512;
}

/// Validate each live 16-column warp and its output stores. The caller
/// supplies either (stride=n,off=0) for distinct arrays, or a subinterval
/// of a single row of the shared recurrent mixer. Rank recovers both the
/// row and its within-row offset, so disjoint intervals cannot alias.
#[verifier::rlimit(20)]
pub proof fn mixer_store(n:int, off:int, stride:int, rows:int, batch:int,
                         tile:int, tid:int, frag:int)
    requires
        8 <= n <= 262144, n%8 == 0, 0 <= off, off+n <= stride <= 1572864,
        1 <= rows <= 4096, rows*stride <= u32::MAX, 0 <= batch < (rows+7)/8,
        0 <= tile < (n+63)/64, 0 <= tid < 128, 0 <= frag < 4,
        tile*64 + tid/32*16 < n,
    ensures ({
        let start=tile*64+tid/32*16;
        let g=tid%32/4;
        let col=start+g+frag/2*8;
        let row=batch*8+tid%4*2+frag%2;
        let rank=row*stride+off+col;
        &&& start+g < n
        &&& n%16 == 0 ==> start+15 < n
        &&& n%16 != 0 ==> (if start+8 < n-8 {start+8} else {n-8}) + g < n
        &&& row < rows && col < n ==> {
            &&& 0 <= rank < rows*stride <= u32::MAX
            &&& rank/stride == row && rank%stride == off+col
            &&& row/8 == batch && col/64 == tile
            &&& col%64/16*32 + col%8*4 + row%8/2 == tid
            &&& col%16/8*2 + row%2 == frag
        }
    }),
{
    let start=tile*64+tid/32*16;
    let g=tid%32/4;
    let col=start+g+frag/2*8;
    let row=batch*8+tid%4*2+frag%2;
    compact_tail(n,start,g);
    if row < rows && col < n {
        assert(0 <= row*stride+off+col < rows*stride <= u32::MAX)
            by (nonlinear_arith)
            requires 0 <= row < rows <= 4096, 0 <= off+col < stride <= 1572864,
                     rows*stride <= u32::MAX;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            row*stride+off+col,stride,row,off+col);
    }
}

/// One 128-thread router CTA handles four columns across four positions.
/// The inverse recovers a unique storing warp and local row from each cell.
pub fn router_writer(rows:u32,row:u32,col:u32) -> (out:Option<(u32,u32,u32)>)
    ensures
        out.is_some() == (4 <= rows <= 4096 && row < rows && col < 512),
        out.is_some() ==> {
            let (group,tid,local)=out.unwrap();
            &&& group < (rows+3)/4*128 && tid < 128 && tid%32 == 0 && local < 4
            &&& group%128*4 + tid/32 == col
            &&& group/128*4 + local == row
            &&& group/128*4*512+col+local*512 == row*512+col < rows*512 <= 2097152
        },
{
    if rows<4 || rows>4096 || row>=rows || col>=512 { return None; }
    Some((row/4*128+col/4,col%4*32,row%4))
}

/// Four consecutive unrolled stripes visit the same K indices in the
/// same per-lane order as the original warp loop, including the last K.
pub proof fn router_stripe(width:int, col:int, lane:int, step:int, rows:int, first:int, i:int)
    requires
        width == 3072 || width == 5632, 0 <= col < 512, 0 <= lane < 32,
        0 <= step < width/32, 4 <= rows <= 4096, 0 <= first < rows, 0 <= i < 4,
    ensures ({
        let row = if first+i < rows {first+i} else {rows-1};
        let k = step/4*128 + step%4*32 + lane;
        &&& k == step*32+lane
        &&& 0 <= k < width && k%32 == lane && k/32 == step
        &&& 0 <= col*width+k < 512*width
        &&& 0 <= row*width+k < rows*width
        &&& first+i < rows ==> row == first+i
    }),
{
    if width == 3072 {} else {}
}

/// router_project_eight: the same columns, eight positions a group.
pub proof fn router_eight(rows:int,row:int,col:int)
    requires 1 <= rows <= 4096, 0 <= row < rows, 0 <= col < 512,
    ensures ({
        let group = row/8*128 + col/4;
        &&& 0 <= group < (rows+7)/8*128
        &&& group%128*4 + col%4 == col && group/128*8 + row%8 == row
        &&& 0 <= row*512+col < rows*512
    }),
{}

/// The sixteen-row dense kernels: 64 columns and sixteen rows a group. Each
/// warp leader quad writes the lower and the upper eight rows of its tile.
pub proof fn sixteen_owner(n:int,rows:int,row:int,col:int)
    requires 8 <= n <= 262144, n%8 == 0, 1 <= rows <= 4096,
        0 <= row < rows, 0 <= col < n,
    ensures ({
        let batch = row/16;
        let tile = col/64;
        let tid = col%64/16*32 + col%8*4 + row%8/2;
        let start = tile*64 + tid/32*16;
        let part = tid%4;
        &&& 0 <= batch < (rows+15)/16 && 0 <= tile < (n+63)/64
        &&& 0 <= tid < 128 && start < n
        &&& start + tid%32/4 + col%16/8*8 == col
        &&& batch*16 + part*2 + row%2 + row%16/8*8 == row
    }),
{
    let warp = col%64/16;
    let g = col%8;
    let part = row%8/2;
    let tid = warp*32 + g*4 + part;
    assert(0<=warp<4 && 0<=g<8 && 0<=part<4);
    assert(tid/32==warp && tid%32/4==g && tid%4==part);
    assert(col/64*64 + warp*16 + col%16==col);
    assert(col%16 == col%16/8*8 + g);
    assert(row/16*16 + row%16==row);
    assert(row%16 == row%16/8*8 + part*2 + row%2);
}

/// Bit-level model of stage::all_finite, including the empty input. An
/// exponent of 255 catches both infinities and all NaNs of either sign.
pub fn all_finite(bits:&[u32]) -> (ok:bool)
    ensures ok == (forall|i:int| 0 <= i < bits.len() ==>
        ((#[trigger] bits[i] >> 23) & 255u32) != 255u32),
{
    let mut m = 0u32;
    let mut i = 0usize;
    while i < bits.len()
        invariant
            i <= bits.len(),
            (m < 0x7f80_0000u32) == (forall|j:int| 0 <= j < i ==>
                ((#[trigger] bits[j] >> 23) & 255u32) != 255u32),
        decreases bits.len() - i,
    {
        let v = bits[i];
        let n = v & 0x7fff_ffff;
        assert((n < 0x7f80_0000u32) == (((v >> 23) & 255u32) != 255u32))
            by (bit_vector) requires n == v & 0x7fff_ffffu32;
        if n > m { m = n; }
        i += 1;
    }
    m < 0x7f80_0000
}

/// The 256-thread pack kernel uses eight warps. Every live tile and lane
/// has one writer, even when the last group has inactive warps.
pub fn pack_writer(count:u32, tile:u32, lane:u32) -> (out:Option<(u32,u32)>)
    ensures
        out.is_some() == (tile < count && lane < 32),
        out.is_some() ==> {
            let (group,tid) = out.unwrap();
            &&& group < (count as int + 7) / 8 && tid < 256
            &&& group * 8 + tid / 32 == tile
            &&& tid % 32 == lane
            &&& group == tile / 8 && tid == tile % 8 * 32 + lane
        },
{
    if tile >= count || lane >= 32 { return None; }
    Some((tile / 8, tile % 8 * 32 + lane))
}

pub proof fn upload_lane(group:int, tid:int, hi:int)
    requires 0 <= group, 0 <= tid < 256, 0 <= hi < 2,
    ensures ({
        let tile = group * 8 + tid / 32;
        let lane = tid % 32;
        let row = lane / 4 + hi * 8;
        &&& tile / 8 == group && tile % 8 * 32 + lane == tid
        &&& 0 <= row < 16 && row % 8 * 4 + lane % 4 == lane
        &&& row / 8 == hi
        &&& (lane % 4 == 0) == (lane == row % 8 * 4)
    }),
{}

/// The aligned Pair and Quad vector loads stop exactly at the scale
/// region. All 16 scalar loads also remain within the same tile.
pub proof fn vectors(tile:int,lane:int)
    requires 0 <= tile, 0 <= lane < 32,
    ensures ({
        let mx = (tile * 68 + lane * 2) * 4;
        let q8 = (tile * 136 + lane * 4) * 4;
        let scale = tile * 272 + 256 + lane / 4;
        &&& mx % 8 == 0 && tile * 272 <= mx && mx + 8 <= tile * 272 + 256
        &&& q8 % 16 == 0 && tile * 544 <= q8 && q8 + 16 <= tile * 544 + 512
        &&& tile * 272 + 256 <= scale && scale + 8 < (tile + 1) * 272
        &&& tile * 544 + 512 <= scale * 2 && (scale + 8) * 2 + 1 < (tile + 1) * 544
    }),
{}

/// Four GGUF bytes encode eight MXFP4 nibbles. The CUDA upload transposes
/// them into a pair of 16-bit PRMT selectors. This is the same expression
/// as selectors() on device. The executable checker guards against drift.
pub fn selectors(v:u32) -> (out:u32)
    ensures forall|j:u32| j < 8 ==> (#[trigger] (out >> (j * 4) as u32) & 15u32)
        == ((v >> ((j % 4 * 8 + j / 4 * 4) as u32)) & 15u32),
{
    let lo = (v & 0x0f0f_0f0f) | ((v >> 4) & 0x00f0_00f0);
    let hi = ((v >> 4) & 0x0f0f_0f0f) | ((v >> 8) & 0x00f0_00f0);
    let result = (lo & 255) | ((lo >> 8) & 0xff00) | ((hi & 255) << 16) | ((hi & 0xff0000) << 8);
    assert forall|j:u32| j < 8 implies (#[trigger] (result >> (j * 4) as u32) & 15u32)
            == ((v >> ((j % 4 * 8 + j / 4 * 4) as u32)) & 15u32) by {
        assert(((result >> (j * 4u32) as u32) & 15u32)
            == ((v >> ((j % 4u32 * 8u32 + j / 4u32 * 4u32) as u32)) & 15u32)) by (bit_vector)
            requires
                j < 8,
                lo == (v & 0x0f0f_0f0fu32) | ((v >> 4) & 0x00f0_00f0u32),
                hi == ((v >> 4) & 0x0f0f_0f0fu32) | ((v >> 8) & 0x00f0_00f0u32),
                result == (lo & 255u32) | ((lo >> 8) & 0xff00u32)
                    | ((hi & 255u32) << 16) | ((hi & 0xff0000u32) << 8);
    }
    result
}

/// Non-negative selector bytes refer to non-negative magnitudes. Biasing
/// the positive bytes before subtraction keeps each borrow inside its byte.
pub fn combine(pos:u32, neg:u32) -> (out:u32)
    requires pos & 0x8080_8080u32 == 0, neg & 0x8080_8080u32 == 0,
    ensures forall|j:u32| j <= 24 && j%8==0 ==> (#[trigger] (out >> j) & 255u32)
        == ((((pos >> j) & 255u32) + 256 - ((neg >> j) & 255u32)) % 256),
{
    assert((pos | 0x8080_8080u32) >= neg) by (bit_vector)
        requires neg & 0x8080_8080u32 == 0;
    let result = ((pos | 0x8080_8080) - neg) ^ 0x8080_8080;
    assert forall|j:u32| j <= 24 && j%8==0 implies (#[trigger] (result >> j) & 255u32)
        == ((((pos >> j) & 255u32) + 256 - ((neg >> j) & 255u32)) % 256) by {
        assert(((result >> j) & 255u32)
            == ((((pos >> j) & 255u32) + 256 - ((neg >> j) & 255u32)) % 256)) by (bit_vector)
            requires
                j <= 24, j % 8u32 == 0u32,
                pos & 0x8080_8080u32 == 0, neg & 0x8080_8080u32 == 0,
                result == (((pos | 0x8080_8080u32) - neg) as u32) ^ 0x8080_8080u32;
    }
    result
}

/// Each output accumulator uses an A (weight) row and a B (job) column.
/// For each K, locate the two supplier lanes and their individual registers.
/// Both sides select byte k%4. Register pairs split K in half and the A
/// registers interleave rows 0..7 and 8..15.
pub fn suppliers(lane:u32, frag:u32, k:u32) -> (out:Option<(u32,u32,u32,u32)>)
    ensures
        out.is_some() == (lane < 32 && frag < 4 && k < 32),
        out.is_some() ==> {
            let (al,ar,bl,br) = out.unwrap();
            let row = lane / 4 + (frag / 2) * 8;
            let job = (lane % 4) * 2 + frag % 2;
            &&& al < 32 && bl < 32 && ar < 4 && br < 2
            &&& al / 4 + (ar % 2) * 8 == row
            &&& bl / 4 == job
            &&& (al % 4) * 4 + (ar / 2) * 16 + k % 4 == k
            &&& (bl % 4) * 4 + br * 16 + k % 4 == k
            &&& al % 4 == bl % 4
            &&& al * 2 + ar % 2 == (row % 8 * 4 + k % 16 / 4) * 2 + row / 8
            &&& al * 4 + ar == (row % 8 * 4 + k % 16 / 4) * 4 + row / 8 + 2 * (k / 16)
        },
{
    if k >= 32 { return None; }
    let (row, job) = match crate::gpu_bounds::mma_coord(lane,frag) {
        Some(rc) => rc,
        None => return None,
    };
    let part = k % 16 / 4;
    Some((row % 8 * 4 + part, row / 8 + 2 * (k / 16), job * 4 + part, k / 16))
}

/// Packed tile offsets in bytes. MXFP4 stores the low four nibbles of the
/// original word, then the high four. Q8_0 uses separate register words.
/// Scale bytes follow all code words, in the original row order.
pub open spec fn location(mx:bool, row:int, k:int) -> (int,int,int) {
    let lane = row % 8 * 4 + k % 16 / 4;
    if mx {
        ((lane * 2 + row / 8) * 4 + k / 16 * 2 + k % 4 / 2, k % 2, 256 + row)
    } else {
        ((lane * 4 + row / 8 + k / 16 * 2) * 4 + k % 4, 0, 512 + row * 2)
    }
}

pub open spec fn source(mx:bool, byte:int, half:int) -> (int,int) {
    let word = byte / 4;
    let lane = if mx { word / 2 } else { word / 4 };
    let upper = if mx { byte % 4 / 2 } else { word % 4 / 2 };
    let j = if mx { byte % 2 * 2 + half } else { byte % 4 };
    (lane / 4 + word % 2 * 8, lane % 4 * 4 + upper * 16 + j)
}

proof fn decode_word(mx:bool, lane:int, hi:int, upper:int, j:int)
    requires 0 <= lane < 32, 0 <= hi < 2, 0 <= upper < 2, 0 <= j < 4,
    ensures ({
        let word = if mx {lane * 2 + hi} else {lane * 4 + hi + upper * 2};
        let byte = word * 4 + if mx {upper * 2 + j / 2} else {j};
        let half = if mx {j % 2} else {0int};
        &&& source(mx,byte,half)
            == (lane / 4 + hi * 8, lane % 4 * 4 + upper * 16 + j)
    }),
{
    if mx {
        assert((lane * 2 + hi) / 2 == lane && (lane * 2 + hi) % 2 == hi);
    } else {
        let w = lane * 4 + hi + upper * 2;
        assert(w / 4 == lane && w % 2 == hi && w % 4 / 2 == upper);
    }
}

/// The left inverse precludes collisions, including the negative-zero nibble.
#[verifier::rlimit(20)]
pub fn packed(mx:bool, row:u32, k:u32) -> (out:Option<(u32,u32,u32)>)
    ensures
        out.is_some() == (row < 16 && k < 32),
        out.is_some() ==> {
            let (byte,half,scale) = out.unwrap();
            &&& (byte as int,half as int,scale as int) == location(mx,row as int,k as int)
            &&& source(mx,byte as int,half as int) == (row as int,k as int)
            &&& mx ==> byte < 256 <= scale < 272 && half < 2
            &&& !mx ==> byte < 512 <= scale && scale + 1 < 544 && half == 0
        },
{
    if row >= 16 || k >= 32 { return None; }
    let lane = row % 8 * 4 + k % 16 / 4;
    proof {
        assert(lane / 4 + row / 8 * 8 == row);
        assert(lane % 4 * 4 + k / 16 * 16 + k % 4 == k);
        decode_word(mx,lane as int,row as int / 8,k as int / 16,k as int % 4);
    }
    if mx {
        Some(((lane * 2 + row / 8) * 4 + k / 16 * 2 + k % 4 / 2, k % 2, 256 + row))
    } else {
        Some(((lane * 4 + row / 8 + k / 16 * 2) * 4 + k % 4, 0, 512 + row * 2))
    }
}

/// The right inverse rules out holes in the packed code region.
pub proof fn all_codes(mx:bool, byte:int, half:int)
    requires
        0 <= byte < (if mx {256int} else {512int}),
        0 <= half < (if mx {2int} else {1int}),
    ensures ({
        let (row,k) = source(mx,byte,half);
        &&& 0 <= row < 16 && 0 <= k < 32
        &&& location(mx,row,k).0 == byte && location(mx,row,k).1 == half
    }),
{
    let word = byte / 4;
    let lane = if mx { word / 2 } else { word / 4 };
    let upper = if mx { byte % 4 / 2 } else { word % 4 / 2 };
    let j = if mx { byte % 2 * 2 + half } else { byte % 4 };
    let (row,k) = source(mx,byte,half);
    assert(0 <= lane < 32 && 0 <= upper < 2);
    assert(row % 8 == lane / 4 && row / 8 == word % 2);
    assert(k % 16 / 4 == lane % 4 && k / 16 == upper && k % 4 == j);
    assert(row % 8 * 4 + k % 16 / 4 == lane);
    if mx {
        assert(lane * 2 + row / 8 == word);
    } else {
        assert(lane * 4 + row / 8 + k / 16 * 2 == word);
    }
}

/// The eight-row layout drops the alternating A-row bit. A narrow tile
/// still stores every signed byte or nibble once, with its own scales.
pub fn compact(mx:bool, row:u32, k:u32) -> (out:Option<(u32,u32,u32)>)
    ensures
        out.is_some() == (row < 8 && k < 32),
        out.is_some() ==> {
            let (byte,half,scale) = out.unwrap();
            &&& mx ==> {
                &&& byte < 128 <= scale < 136 && half < 2
                &&& byte / 16 == row && scale == 128 + row
                &&& byte / 4 % 4 * 4 + byte % 4 / 2 * 16 + byte % 2 * 2 + half == k
            }
            &&& !mx ==> {
                &&& byte < 256 <= scale && scale + 1 < 272 && half == 0
                &&& byte / 32 == row && scale == 256 + row * 2
                &&& byte / 8 % 4 * 4 + byte % 8 / 4 * 16 + byte % 4 == k
            }
        },
{
    if row >= 8 || k >= 32 { return None; }
    let lane = row * 4 + k % 16 / 4;
    assert(lane / 4 == row && lane % 4 == k % 16 / 4);
    assert(k % 4 / 2 * 2 + k % 2 == k % 4);
    assert(lane % 4 * 4 + k / 16 * 16 + k % 4 == k);
    if mx {
        let byte = lane * 4 + k / 16 * 2 + k % 4 / 2;
        assert(byte / 4 == lane && byte % 4 / 2 == k / 16 && byte % 2 == k % 4 / 2);
        assert(byte / 16 == row && byte / 4 % 4 == lane % 4);
        Some((byte,k % 2,128 + row))
    } else {
        let byte = (lane * 2 + k / 16) * 4 + k % 4;
        assert(byte / 8 == lane && byte % 8 / 4 == k / 16 && byte % 4 == k % 4);
        assert(byte / 32 == row && byte / 8 % 4 == lane % 4);
        Some((byte,0,256 + row * 2))
    }
}

/// Read a real second half or duplicate the last eight weight rows for
/// a partial warp. The duplicate is never committed by a live column.
pub proof fn compact_tail(n:int, start:int, g:int)
    requires 0 <= start < n, start % 16 == 0, n % 8 == 0, 0 <= g < 8,
    ensures ({
        let second = if start + 8 < n - 8 { start + 8 } else { n - 8 };
        &&& start + g < n
        &&& second % 8 == 0 && start <= second && second + g < n
        &&& start + 8 + g < n ==> second == start + 8
        &&& start + 8 + g >= n ==> second == start
    }),
{}

/// Every row of a bank belongs to one complete 16-row group. A projection
/// can safely address the packed tile and its row-major source.
pub proof fn bank_tile(groups:int, blocks:int, row:int, b:int, bytes:int)
    requires
        0 < groups, 0 < blocks, 0 <= row < 16 * groups, 0 <= b < blocks,
        bytes == 17 || bytes == 34,
        groups * blocks * (16 * bytes) <= u32::MAX,
    ensures ({
        let tile = (row / 16) * blocks + b;
        let original = row * blocks + b;
        &&& 0 <= tile < groups * blocks
        &&& 0 <= original < 16 * groups * blocks
        &&& 0 <= tile * (16 * bytes) < (tile + 1) * (16 * bytes) <= u32::MAX
        &&& 0 <= original * bytes < (original + 1) * bytes <= u32::MAX
        &&& (tile * (16 * bytes)) % 4 == 0
    }),
{
    assert(0 <= (row / 16) * blocks + b < groups * blocks) by (nonlinear_arith)
        requires 0 <= row / 16 < groups, 0 <= b < blocks;
    assert(0 <= row * blocks + b < 16 * groups * blocks) by (nonlinear_arith)
        requires 0 <= row < 16 * groups, 0 <= b < blocks;
    let tile = (row / 16) * blocks + b;
    let original = row * blocks + b;
    let total = groups * blocks;
    assert(16 * groups * blocks == total * 16) by (nonlinear_arith)
        requires total == groups * blocks;
    assert(0 <= tile * (16 * bytes) < (tile + 1) * (16 * bytes) <= total * (16 * bytes)
        && 0 <= original * bytes < (original + 1) * bytes <= total * (16 * bytes)) by (nonlinear_arith)
        requires 0 <= tile < total, 0 <= original < total * 16, 0 < bytes;
    if bytes == 17 {
        assert(tile * (16 * bytes) == tile * 272);
    } else {
        assert(tile * (16 * bytes) == tile * 544);
    }
}

/// A chunk starts on a whole 16-row group. The upload kernel reads the
/// intended original block and writes the tile used by matrix_run.
pub proof fn chunk(base:int, tile:int, blocks:int, lane:int, hi:int)
    requires
        0 <= base, 0 <= tile, 0 < blocks, 0 <= lane < 32, 0 <= hi < 2,
    ensures ({
        let first = (tile / blocks * 16 + lane / 4) * blocks + tile % blocks;
        let block = first + hi * 8 * blocks;
        let row = tile / blocks * 16 + lane / 4 + hi * 8;
        let global_row = base * 16 + row;
        &&& block == row * blocks + tile % blocks
        &&& (global_row / 16) * blocks + tile % blocks == base * blocks + tile
        &&& global_row % 16 == lane / 4 + hi * 8
    }),
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(tile,blocks);
    let part = tile / blocks;
    let offset = lane / 4;
    assert((base * 16 + part * 16 + offset + hi * 8) / 16 == base + part);
    assert((part * 16 + offset) * blocks + hi * 8 * blocks
            == (part * 16 + offset + hi * 8) * blocks) by (nonlinear_arith);
    assert((base + part) * blocks + tile % blocks == base * blocks + tile)
        by (nonlinear_arith) requires tile == blocks * part + tile % blocks;
}

}
