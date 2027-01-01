//! Launch guards shared with the target graph, and index proofs for the
//! fused kernels. Addresses below are relative to checked arena slices.
//! The model assumes ordered launches, correctly placed barriers and the
//! original arithmetic for each element. FP32 equivalence is tested separately.
use vstd::prelude::*;

verus! {

#[inline]
pub fn dual_read_groups(rows: u32, width: u32) -> (out: Option<u32>)
    ensures
        out.is_some() == (1 <= rows <= 4096 && (width == 3072 || width == 5632)),
        out.is_some() ==> out.unwrap() == 2 * rows <= 8192
            && 0 < 3 * rows * width <= u32::MAX,
{
    if rows == 0 || rows > 4096 || (width != 3072 && width != 5632) {
        return None;
    }
    proof { if width == 3072 {} else {} }
    Some(2 * rows)
}

/// Two readers may share the immutable triple of streams. The arena
/// allocator reserves X before Q, each at least rows * width words.
pub proof fn read_pair(rows: int, width: int, g: int, col: int, x: int, q: int)
    requires 1 <= rows <= 4096, width == 3072 || width == 5632,
        0 <= g < 2 * rows, 0 <= col < width,
        0 <= x, x + rows * width <= q, q + rows * width <= u32::MAX,
    ensures ({
        let row = if g < rows {g} else {g - rows};
        let idx = row * width + col;
        &&& 0 <= row < rows && (if g < rows {row} else {row + rows}) == g
        &&& 0 <= idx * 3 && idx * 3 + 2 < 3 * rows * width
        &&& x <= x + idx < x + rows * width <= q
        &&& q <= q + idx < q + rows * width <= u32::MAX
        &&& idx / width == row && idx % width == col
    }),
{
    if width == 3072 {} else {}
}

/// A virtual thread reads columns tid, tid+1024, ... in their original
/// order. The in-place stream writer and the virtual reader are always
/// the same physical thread, including the four passes on smaller groups.
pub proof fn residual_column(width: int, threads: int, col: int)
    requires width == 3072 || width == 5632, threads == 256 || threads == 1024,
        0 <= col < width,
    ensures ({
        let tid = col % 1024;
        let id = col % threads;
        &&& 0 <= id < threads
        &&& tid % threads == id && id + (tid / threads) * threads == tid
        &&& 0 <= tid / threads < 1024int / threads
        &&& tid + col / 1024 * 1024 == col
        &&& tid % 32 == id % 32 && 512 <= 512 + tid / 32 < 544
        &&& id + (col / threads) * threads == col
    }),
{
    if threads == 256 {} else {}
}

#[inline]
#[allow(clippy::manual_is_multiple_of)]
pub fn packed_blocks(rows: u32, k: u32) -> (out: Option<u32>)
    ensures
        out.is_some() == (1 <= rows <= 4096 && 0 < k <= 65536 && k % 256 == 0),
        out.is_some() ==> ({
            let blocks = out.unwrap();
            &&& blocks == rows * (k / 32)
            &&& 8 <= blocks <= 8388608 && blocks % 8 == 0
            &&& blocks * 32 == rows * k <= u32::MAX
            &&& blocks / 8 + 1 <= 1048577
        }),
{
    if rows == 0 || rows > 4096 || k == 0 || k > 65536 || k % 256 != 0 {
        return None;
    }
    proof {
        let r = rows as int;
        let units = k as int / 256;
        assert(1 <= units <= 256 && k == units * 256 && k / 32 == units * 8);
        assert(1 <= r * units <= 1048576) by (nonlinear_arith)
            requires 1 <= r <= 4096, 1 <= units <= 256;
        assert(r * (units * 8) == (r * units) * 8) by (nonlinear_arith);
        assert(r * (units * 256) == (r * units) * 256) by (nonlinear_arith);
    }
    Some(rows * (k / 32))
}

/// The activated expert row no longer lives in global scratch. The private
/// input pack is disjoint from the down codes/scales and mixer workspace.
/// Return the input scale offset in words and the down scale count.
#[inline]
pub fn expert_pack(rows:u32, k:u32, n:u32) -> (out:Option<(u32,u32)>)
    ensures
        out.is_some() == (1 <= rows <= 4096 &&
            ((k == 768 && (n == 4096 || n == 2048)) ||
             (k == 1536 && (n == 7168 || n == 3584)))),
        out.is_some() ==> ({
            let (offset, blocks) = out.unwrap();
            &&& n % 64 == 0
            &&& offset * 4 == rows * k
            &&& offset + rows * (k / 32) == rows * (k / 32) * 9 <= u32::MAX
            &&& blocks * 32 == rows * 10 * n
            &&& blocks * 8 <= u32::MAX
        }),
{
    if rows == 0 || rows > 4096 { return None; }
    if !((k == 768 && (n == 4096 || n == 2048)) ||
         (k == 1536 && (n == 7168 || n == 3584))) { return None; }
    proof {
        assert(k == 32 * (k / 32) && n == 32 * (n / 32) && n % 64 == 0);
        assert(rows * (k / 32) <= 4096 * 48) by(nonlinear_arith)
            requires 1 <= rows <= 4096, 1 <= k / 32 <= 48;
        assert(rows * (n / 32) <= 4096 * 224) by(nonlinear_arith)
            requires 1 <= rows <= 4096, 1 <= n / 32 <= 224;
        assert(rows * (k / 32) * 8 * 4 == rows * k) by(nonlinear_arith)
            requires k == 32 * (k / 32);
        assert(rows * (n / 32) * 10 * 32 == rows * 10 * n) by(nonlinear_arith)
            requires n == 32 * (n / 32);
    }
    Some((rows * (k / 32) * 8, rows * (n / 32) * 10))
}

/// Tiles of up to 64 jobs of one expert and 128 columns. At most
/// jobs/64 tiles are full and 512 are not. Their list reuses the
/// histogram of the counting sort, 512 words for each 128 jobs.
#[allow(clippy::manual_range_contains, clippy::manual_is_multiple_of)]
pub fn expert_many(rows:u32, n:u32) -> (out:Option<(u32,u32)>)
    ensures
        out.is_some() == (32 <= rows <= 4096 && 128 <= n <= 7168 && n % 128 == 0),
        out.is_some() ==> ({
            let (tiles, groups) = out.unwrap();
            &&& tiles == rows * 10 / 64 + 512
            &&& tiles <= (rows * 10 + 127) / 128 * 512
            &&& groups == tiles * (n / 128) && 0 < groups * 256 <= u32::MAX
        }),
{
    if rows < 32 || rows > 4096 || n < 128 || n > 7168 || n % 128 != 0 { return None; }
    let tiles = rows * 10 / 64 + 512;
    proof {
        assert(1 <= n / 128 <= 56 && 512 <= tiles <= 1152);
        assert(512 <= tiles * (n / 128) <= 1152 * 56) by(nonlinear_arith)
            requires 1 <= n / 128 <= 56, 512 <= tiles <= 1152;
    }
    Some((tiles, tiles * (n / 128)))
}

/// Only for kernels with an explicit upper bound before any memory access.
#[allow(clippy::manual_range_contains)]
pub fn expert_grid(groups:u32, threads:u32) -> (grid:u32)
    ensures
        groups <= grid <= groups + 7,
        threads == 256 ==> !(253 <= grid <= 256),
        threads == 128 ==> !(506 <= grid <= 512),
        grid != groups ==> (threads == 256 && 253 <= groups <= 256) ||
                           (threads == 128 && 506 <= groups <= 512),
{
    if threads == 256 && 253 <= groups && groups <= 256 { 257 }
    else if threads == 128 && 506 <= groups && groups <= 512 { 513 }
    else { groups }
}

pub proof fn expert_sum_slot(row:int, rows:int, slot:int, col:int, latent:int)
    requires 0 <= row < rows <= 4096, 0 <= slot < 10,
             latent == 768 || latent == 1536, 0 <= col < latent,
    ensures
        0 <= row * 10 + slot < rows * 10,
        0 <= (row * 10 + slot) * latent + col < rows * 10 * latent <= u32::MAX,
        0 <= row * latent + col < rows * latent <= u32::MAX,
{
    if latent == 768 {} else {}
}

/// Transposition after the group barrier. A K32 consumer lane maps back
/// to one of four 16-column waves and its original accumulator element.
pub proof fn expert_pack_tile(count:int, half_row:int, lane:int)
    requires 1 <= count <= 16, 0 <= half_row < count * 2, 0 <= lane < 32,
    ensures ({
        let job = half_row / 2;
        let col = (half_row % 2) * 32 + lane;
        let wave = col / 16;
        let source = (job / 8) * 16 + col % 16;
        &&& 0 <= wave < 4 && 0 <= source < 32
        &&& 0 <= job < count
        &&& (source / 16) * 8 + job % 8 == job
        &&& wave * 16 + source % 16 == col
        &&& 0 <= job * 64 + col == half_row * 32 + lane < 1024
    }),
{}

/// One complete group iteration covers eight K32 blocks of codes. Every
/// writer's output word, block and lane are those of standalone packing.
/// 'base' is the first word of the row relative to the activation slice.
pub proof fn packed_column(base: int, k: int, step: int, id: int)
    requires 0 <= base, base % 256 == 0, base + k <= 268435456,
        0 < k <= 65536, k % 256 == 0, 0 <= step < k / 256, 0 <= id < 256,
    ensures ({
        let e = step * 256 + id;
        let block = (base + e) / 32;
        let lane = id % 32;
        let word = block * 8 + lane / 4;
        &&& 0 <= e < k && 0 <= block < (base + k) / 32
        &&& block == base / 32 + step * 8 + id / 32
        &&& block * 32 + lane == base + e
        &&& 0 <= word < (base + k) / 4 && word * 4 + lane % 4 == base + e
        &&& 512 <= 512 + id < 768
        &&& lane % 4 == 0 ==> 512 + id + 3 < 768 && (id + 3) / 32 == id / 32
        &&& lane == 0 ==> block * 32 == base + e
    })
{}

/// resid_row strides over whole groups, even on Flash's final 512 of
/// 1024 threads. Every logical warp is either entirely live or entirely
/// padding. The limit is the end of this row, even when another follows.
pub proof fn row_tail(base: int, width: int, step: int, id: int)
    requires 0 <= base, base % 32 == 0, base + width <= 268435456,
        0 < width <= 65536, width % 32 == 0, 0 <= step < width,
        step % 32 == 0, 0 <= id < 1024,
    ensures ({
        let col = step + id;
        let block = (base + col) / 32;
        let limit = (base + width) / 32;
        let first = step + id / 32 * 32;
        &&& base + col <= u32::MAX
        &&& (block < limit) == (col < width)
        &&& (block < limit) == (first + 31 < width)
        &&& block >= limit ==> first >= width
        &&& block < limit ==> base / 4 <= block * 8 + id % 32 / 4 < (base + width) / 4
        &&& block * 32 + id % 32 == base + col
        &&& id % 4 == 0 ==> block * 8 + id % 32 / 4 == (base + col) / 4
    })
{}

/// An inverse writer exists for every packed byte. The upper 3 bytes of
/// each word are written by the same lane as its low byte, so two lanes
/// can never concurrently commit a word.
pub proof fn byte_writer(word: int, b: int)
    requires 0 <= word < 67108864, 0 <= b < 4,
    ensures ({
        let e = word * 4 + b;
        let group = e / 256;
        let writer = e % 256 / 4 * 4;
        &&& 0 <= group < 1048576 && 0 <= writer <= 252 && writer % 4 == 0
        &&& group * 256 + writer + b == e
        &&& group == word / 64 && writer == word % 64 * 4
        &&& (group * 8 + writer / 32) * 8 + writer % 32 / 4 == word
    })
{}

/// Each step of the packed scale reduction reads within its own warp.
pub proof fn xor_partner(id: u32, step: u32)
    requires id < 1024, step < 32,
    ensures (id ^ step) < 1024, (id ^ step) / 32 == id / 32,
        id < 256 ==> (id ^ step) < 256,
{
    assert((id ^ step) < 1024 && (id ^ step) / 32 == id / 32)
        by (bit_vector) requires id < 1024, step < 32;
}

/// A store lane of pack_epilogue obtains exactly the bytes the original
/// pack_codes_group loaded from four consecutive shared memory indices.
pub proof fn gather(id: u32, b: u32)
    requires id < 1024, (id & 3u32) == 0, b < 4,
    ensures (id ^ b) == id + b, (id ^ b) / 32 == id / 32,
        ((id & 31u32) >> 2) == (id % 32) / 4,
{
    xor_partner(id, b);
    assert((id ^ b) == id + b && ((id & 31u32) >> 2) == (id % 32) / 4)
        by (bit_vector) requires id < 1024, (id & 3u32) == 0, b < 4;
}

/// Assuming the same unsigned results from the shared round8 operation,
/// the emitted little-endian integer carries all four codes without overlap.
pub proof fn pack_word(a: u32, b: u32, c: u32, d: u32)
    requires a < 256, b < 256, c < 256, d < 256,
    ensures ({
        let word = a | (b << 8) | (c << 16) | (d << 24);
        &&& (word & 255u32) == a && ((word >> 8) & 255u32) == b
        &&& ((word >> 16) & 255u32) == c && (word >> 24) == d
    }),
{
    assert({
        let word = a | (b << 8) | (c << 16) | (d << 24);
        (word & 255u32) == a && ((word >> 8) & 255u32) == b
            && ((word >> 16) & 255u32) == c && (word >> 24) == d
    }) by (bit_vector) requires a < 256, b < 256, c < 256, d < 256;
}

/// The recurrent epilogue produces two consecutive K32 blocks per warp.
/// The source address uniquely reconstructs group, physical lane and half.
pub proof fn recurrent_pair(groups: int, g: int, id: int, half: int)
    requires 1 <= groups <= 524288, 0 <= g < groups, 0 <= id < 256, 0 <= half < 2,
    ensures ({
        let unit = (g * 256 + id) / 32;
        let idx = unit * 64 + id % 32 + half * 32;
        &&& 0 <= idx < groups * 512 <= 268435456
        &&& idx / 32 == unit * 2 + half && idx % 32 == id % 32
        &&& idx / 512 == g && idx / 32 % 2 == half
        &&& idx % 512 / 64 * 32 + idx % 32 == id
    })
{
    let lane = id % 32;
    let warp = id / 32;
    let local = warp * 64 + lane + half * 32;
    assert(0 <= warp < 8 && warp * 32 + lane == id);
    assert(0 <= lane + half * 32 < 64 && 0 <= local < 512);
    assert(local / 64 == warp && local % 32 == lane);
    assert((g * 256 + id) / 32 == g * 8 + warp);
    assert((g * 512 + local) % 512 == local);
    assert((g * 512 + local) / 32 == (g * 8 + warp) * 2 + half);
}

/// The final workgroup can group ten experts per row independently of
/// packing, provided the ID and record regions are separate from packing.
pub proof fn grouping_grid(blocks: int, rows: int, g: int, id: int)
    requires 8 <= blocks <= 8388608, blocks % 8 == 0, 1 <= rows <= 16,
        0 <= g < blocks / 8 + 1, 0 <= id < 256,
    ensures
        g < blocks / 8 ==> 0 <= g * 8 + id / 32 < blocks,
        g >= blocks / 8 ==> g == blocks / 8 && g * 8 + id / 32 >= blocks,
        rows * 10 <= 256,
        id < rows * 10 ==> 0 <= id * 10 && id * 10 + 9 < rows * 100,
{}
}
