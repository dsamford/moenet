//! Shared by the coordinator and worker. Only Nano's four intermediate taps
//! travel remotely. The final normalized state is always local. A valid
//! interval may contain no taps, so validate the interval separately.
use vstd::prelude::*;

verus! {

/// No packed stream, including the optional Nano tap stream, may be paired
/// with the alternate attention reduction. Flash only admits exact kernels.
#[inline]
pub fn needs_exact(flash: bool, residual_int8: bool, features_int8: bool) -> (exact: bool)
    ensures !exact <==> !flash && !residual_int8 && !features_int8,
{
    flash || residual_int8 || features_int8
}

/// A worker cannot return a named tile before receiving all its frames.
/// Grant exactly the larger of the negotiated window and a single tile.
#[allow(clippy::manual_div_ceil)]
pub fn tile_credits(depth: u32, tile: u32) -> (out: Option<u32>)
    ensures
        out.is_some() <==> (1 <= depth <= 128 && 1 <= tile <= 1024),
        out.is_some() ==> (
            depth <= out.unwrap() <= 128 &&
            tile <= 16 * out.unwrap() &&
            (out.unwrap() == depth || 16 * (out.unwrap() - 1) < tile)
        ),
{
    if depth == 0 || depth > 128 || tile == 0 || tile > 1024 {
        return None;
    }
    let frames = (tile + 15) / 16;
    Some(if depth < frames { frames } else { depth })
}

/// Return the MSG tag and packed position/row word. MSG1's 16-bit
/// position is used through 65,535. MSG2 encodes rows minus one.
/// Both layouts round-trip and reject ranges outside the model context.
#[inline]
pub fn packed_header(seq: u32, pos: u32, rows: u32) -> (out: Option<(u32, u32)>)
    ensures
        out.is_some() == (seq > 0 && 1 <= rows <= 16 && pos + rows <= 1048576),
        out.is_some() ==> ({
            let (tag, word) = out.unwrap();
            if pos < 65536 {
                &&& tag == 0x3147534d
                &&& word / 65536 == pos && word % 65536 == rows
            } else {
                &&& tag == 0x3247534d
                &&& word / 64 == pos && word % 64 + 1 == rows
                &&& word < 67108864
            }
        }),
{
    if seq == 0 || rows == 0 || rows > 16 || pos > 1048576 - rows { return None; }
    if pos < 65536 {
        Some((0x3147534d, pos * 65536 + rows))
    } else {
        Some((0x3247534d, pos * 64 + (rows - 1)))
    }
}

#[inline]
pub fn mask(first: u32, end: u32) -> (bits: u32)
    ensures
        bits < 16,
        (bits % 2 == 1) == (3 <= first <= 3 < end <= 38),
        (bits / 2 % 2 == 1) == (3 <= first <= 12 < end <= 38),
        (bits / 4 % 2 == 1) == (3 <= first <= 22 < end <= 38),
        (bits / 8 == 1) == (3 <= first <= 32 < end <= 38),
        !(3 <= first < end <= 38) ==> bits == 0,
{
    if first < 3 || first >= end || end > 38 {
        return 0;
    }
    let a = if first == 3 { 1u32 } else { 0u32 };
    let b = if first <= 12 && 12 < end { 2u32 } else { 0u32 };
    let c = if first <= 22 && 22 < end { 4u32 } else { 0u32 };
    let d = if first <= 32 && 32 < end { 8u32 } else { 0u32 };
    a + b + c + d
}

// Rank is the number of remotely produced taps before a given training
// slot. Slot four is the local final normalized readout in all layouts.
pub open spec fn rank(bits: u32, slot: int) -> int {
    let bits = bits as int;
    (if slot > 0 { bits % 2 } else { 0int })
    + (if slot > 1 { bits / 2 % 2 } else { 0int })
    + (if slot > 2 { bits / 4 % 2 } else { 0int })
    + (if slot > 3 { bits / 8 % 2 } else { 0int })
}

pub open spec fn remote(bits: u32, slot: int) -> bool {
    0 <= slot < 4 && rank(bits, slot + 1) == rank(bits, slot) + 1
}

/// MSG header, three FP32 residual streams per row, state header, then
/// normalized 3,072-word tap rows grouped in block order. Reject before
/// using a mask, count or size from the received header as an allocation.
#[inline]
pub fn frame_bytes(first: u32, end: u32, bits: u32, rows: u32) -> (n: Option<u32>)
    ensures
        n.is_some() == (3 <= first < end <= 38 && 1 <= rows <= 16
            && bits < 16
            && remote(bits, 0) == (first <= 3 < end)
            && remote(bits, 1) == (first <= 12 < end)
            && remote(bits, 2) == (first <= 22 < end)
            && remote(bits, 3) == (first <= 32 < end)),
        n.is_some() ==> n.unwrap() == 16 + 3 * rows * 12288 + 32 + rank(bits, 4) * rows * 12288,
        n.is_some() ==> 48 < n.unwrap() <= 1376304,
        n.is_some() ==> !remote(bits, 4),
{
    if first < 3 || first >= end || end > 38 || rows == 0 || rows > 16
        || bits != mask(first, end) { return None; }
    let count = bits % 2 + bits / 2 % 2 + bits / 4 % 2 + bits / 8;
    proof {
        assert(count == rank(bits, 4));
        vstd::arithmetic::mul::lemma_mul_upper_bound(count as int,4,rows as int,16);
    }
    Some(16 + 3 * rows * 12288 + 32 + count * rows * 12288)
}

/// A tap occupies rows * (3072 codes + 96 four-byte scales). The
/// residual stays FP32. The same full-mask validation as the FP32 route
/// excludes suppressed taps, even during prompt prefill.
#[inline]
pub fn int8_reply_bytes(first: u32, end: u32, bits: u32, rows: u32) -> (n: Option<u32>)
    ensures
        n.is_some() == (3 <= first < end <= 38 && 1 <= rows <= 16
            && bits < 16
            && remote(bits, 0) == (first <= 3 < end)
            && remote(bits, 1) == (first <= 12 < end)
            && remote(bits, 2) == (first <= 22 < end)
            && remote(bits, 3) == (first <= 32 < end)),
        n.is_some() ==> n.unwrap() == 48 + rows * 36864 + rank(bits, 4) * rows * 3456,
        n.is_some() ==> 48 < n.unwrap() <= 811056,
{
    if frame_bytes(first, end, bits, rows).is_none() { return None; }
    let count = bits % 2 + bits / 2 % 2 + bits / 4 % 2 + bits / 8;
    proof {
        assert(count == rank(bits, 4));
        vstd::arithmetic::mul::lemma_mul_upper_bound(count as int, 4, rows as int, 16);
    }
    Some(48 + rows * 36864 + count * rows * 3456)
}

/// Within each tap the complete code plane precedes the complete
/// scale plane. Trimming a rejected suffix never shortens the source
/// plane strides. Every live code and its K32 scale stay within this
/// tap and round-trip to the same row and channel group.
pub proof fn int8_tap_span(bits: u32, slot: int, rows: int, kept: int, row: int, col: int,
                           stride: int)
    requires bits < 16, remote(bits, slot), 0 <= row < kept <= rows <= 16, 0 <= col < 3072,
        stride == 36864 || stride == 10368,
    ensures ({
        let payload = 48 + rows * stride;
        let first = payload + rank(bits, slot) * rows * 3456;
        let scales = first + rows * 3072;
        let end = first + rows * 3456;
        let code = first + row * 3072 + col;
        let scale = scales + (row * 96 + col / 32) * 4;
        &&& payload <= first <= code < scales <= scale
        &&& scale + 4 <= end <= payload + rank(bits, 4) * rows * 3456 <= 811056
        &&& scale % 4 == 0
        &&& (code - first) / 3072 == row && (code - first) % 3072 == col
        &&& (scale - scales) / 384 == row && (scale - scales) % 384 / 4 == col / 32
        &&& (code - first) / 32 == (scale - scales) / 4
    }),
{
    let r = rank(bits, slot);
    let count = rank(bits, 4);
    if stride == 36864 {} else {}
    assert(0 <= r < count <= 4);
    vstd::arithmetic::mul::lemma_mul_upper_bound(count, 4, rows, 16);
    vstd::arithmetic::mul::lemma_mul_inequality(0, r, rows);
    vstd::arithmetic::mul::lemma_mul_inequality(r + 1, count, rows);
    assert((r + 1) * rows == r * rows + rows) by (nonlinear_arith);
}

/// Only a separately admitted residual-only contract may replace the
/// trained feature mask with zero. Keep both headers and the target pin.
#[inline]
pub fn reply_bytes(first:u32, end:u32, bits:u32, rows:u32, residual_only:bool) -> (n:Option<u32>)
    ensures
        n.is_some() == (3 <= first < end <= 38 && 1 <= rows <= 16 && bits < 16
            && remote(bits, 0) == (!residual_only && first <= 3 < end)
            && remote(bits, 1) == (!residual_only && first <= 12 < end)
            && remote(bits, 2) == (!residual_only && first <= 22 < end)
            && remote(bits, 3) == (!residual_only && first <= 32 < end)),
        n.is_some() ==> n.unwrap() == 48 + 3 * rows * 12288 + rank(bits,4) * rows * 12288,
        n.is_some() ==> 48 < n.unwrap() <= 1376304,
        n.is_some() && residual_only ==> bits == 0 && n.unwrap() <= 589872,
{
    if !residual_only { return frame_bytes(first,end,bits,rows); }
    if first < 3 || first >= end || end > 38 || rows == 0 || rows > 16 || bits != 0 {
        return None;
    }
    proof {
        assert(rank(bits,4) == 0);
        assert(rank(bits,4) * rows == 0) by (nonlinear_arith)
            requires rank(bits,4) == 0;
    }
    Some(48 + 3 * rows * 12288)
}

/// The request has one 16-byte MSG header and three 3,072-wide streams.
/// Compression is chosen by the authenticated plan, never an on-wire size.
#[inline]
pub fn request_bytes(rows: u32, link_int8: bool) -> (n: Option<u32>)
    ensures
        n.is_some() == (1 <= rows <= 16),
        n.is_some() ==> n.unwrap() == 16 + rows * (if link_int8 {10368int} else {36864int}),
        n.is_some() ==> 16 < n.unwrap() <= 589840,
        n.is_some() && link_int8 ==> n.unwrap() <= 165904,
{
    if rows == 0 || rows > 16 { return None; }
    let stride = if link_int8 { 10368u32 } else { 36864u32 };
    Some(16 + rows * stride)
}

/// DFR2 carries only the three Flash residual streams. INT8 groups use
/// one FP32 scale per 32 codes. Neither peer supplies a row byte count.
#[inline]
pub fn flash_request_bytes(rows: u32, packed: bool) -> (n: Option<u32>)
    ensures
        n.is_some() == (1 <= rows <= 16),
        n.is_some() ==> n.unwrap() == 16 + rows * (if packed {19008int} else {67584int}),
        n.is_some() && packed ==> n.unwrap() == 16 + rows * 16896 + rows * 528 * 4,
        n.is_some() && !packed ==> n.unwrap() == 16 + rows * 16896 * 4,
        n.is_some() ==> 16 < n.unwrap() <= 1081360,
        n.is_some() && packed ==> n.unwrap() <= 304144,
{
    if rows == 0 || rows > 16 { return None; }
    let stride = if packed { 19008u32 } else { 67584u32 };
    Some(16 + rows * stride)
}

/// The same frame returns with a fixed state header and no feature plane.
/// Blocks 0..3 and 50..52 must remain on the coordinator.
#[inline]
#[allow(clippy::manual_map)]
pub fn flash_reply_bytes(first: u32, end: u32, rows: u32, packed: bool) -> (n: Option<u32>)
    ensures
        n.is_some() == (3 <= first < end <= 50 && 1 <= rows <= 16),
        n.is_some() ==> n.unwrap() == 48 + rows * (if packed {19008int} else {67584int}),
        n.is_some() ==> 48 < n.unwrap() <= 1081392,
        n.is_some() && packed ==> n.unwrap() <= 304176,
{
    if first < 3 || first >= end || end > 50 { return None; }
    match flash_request_bytes(rows, packed) {
        Some(size) => Some(size + 32),
        None => None,
    }
}

/// Flash uses stream-major codes, interleaved native FP32 cells and a
/// separate scale plane. Each scale lies wholly before the state header.
pub proof fn flash_residual_span(rows: int, row: int, stream: int, col: int)
    requires 0 <= row < rows <= 16, 0 <= stream < 3, 0 <= col < 5632,
    ensures ({
        let cell = row * 16896 + col * 3 + stream;
        let code = 16 + row * 16896 + stream * 5632 + col;
        let scales = 16 + rows * 16896;
        let scale = scales + (row * 528 + stream * 176 + col / 32) * 4;
        &&& 16 <= 16 + 4 * cell < 16 + 4 * cell + 4 <= 16 + rows * 67584
        &&& cell / 16896 == row && cell % 16896 / 3 == col && cell % 3 == stream
        &&& 16 <= code < scales <= scale && scale + 4 <= 16 + rows * 19008
        &&& (code - 16) / 16896 == row && (code - 16) % 16896 / 5632 == stream
        &&& (code - 16) % 5632 == col && (code - 16) / 32 == (scale - scales) / 4
        &&& scale % 4 == 0
    })
{}

/// The residual plane packs each row in stream order while the native
/// tensor interleaves three values per channel. Both addresses have an
/// inverse. All scale words follow the codes and precede any TAP1 fields.
pub proof fn int8_residual_span(rows: int, row: int, stream: int, col: int)
    requires 0 <= row < rows <= 16, 0 <= stream < 3, 0 <= col < 3072,
    ensures ({
        let native = row * 9216 + col * 3 + stream;
        let code = 16 + row * 9216 + stream * 3072 + col;
        let scales = 16 + rows * 9216;
        let scale = scales + (row * 288 + stream * 96 + col / 32) * 4;
        &&& 0 <= native < rows * 9216
        &&& native / 9216 == row && native % 9216 / 3 == col && native % 3 == stream
        &&& 16 <= code < scales <= scale && scale + 4 <= 16 + rows * 10368
        &&& (code - 16) / 9216 == row && (code - 16) % 9216 / 3072 == stream
        &&& (code - 16) % 3072 == col && (code - 16) / 32 == (scale - scales) / 4
        &&& scale % 4 == 0
    })
{}

/// Residual and feature precisions are pinned independently. An omitted
/// plane has no precision. Keep the full-mask checks from the selected
/// readout path and replace only the bytes belonging to the residual.
#[inline]
pub fn link_reply_bytes(first: u32, end: u32, bits: u32, rows: u32,
                        residual_only: bool, features_int8: bool, link_int8: bool)
    -> (n: Option<u32>)
    ensures
        n.is_some() == (!(residual_only && features_int8)
            && 3 <= first < end <= 38 && 1 <= rows <= 16 && bits < 16
            && remote(bits, 0) == (!residual_only && first <= 3 < end)
            && remote(bits, 1) == (!residual_only && first <= 12 < end)
            && remote(bits, 2) == (!residual_only && first <= 22 < end)
            && remote(bits, 3) == (!residual_only && first <= 32 < end)),
        n.is_some() ==> n.unwrap() == 48 + rows * (if link_int8 {10368int} else {36864int})
            + rank(bits, 4) * rows * (if features_int8 {3456int} else {12288int}),
        n.is_some() ==> 48 < n.unwrap() <= 1376304,
        n.is_some() && residual_only ==> bits == 0,
{
    if residual_only && features_int8 { return None; }
    let total = if features_int8 {
        int8_reply_bytes(first, end, bits, rows)
    } else {
        reply_bytes(first, end, bits, rows, residual_only)
    };
    let n = match total {
        Some(n) => n,
        None => return None,
    };
    proof {
        vstd::arithmetic::mul::lemma_mul_inequality(0, rank(bits, 4), rows as int);
        assert(48 + rows * 36864 <= n);
    }
    // Each compressed stream saves 12,288 - 3,456 bytes per row.
    if link_int8 { Some(n - rows * 26496) } else { Some(n) }
}

/// Only validated replies release credit. A coordinator chunk contains
/// at most 16 original frames and each retirement admits at most one more.
#[inline]
pub fn window_end(total:u32, retired:u32, depth:u32) -> (n:Option<u32>)
    ensures
        n.is_some() == (retired < total <= 16 && 1 <= depth <= 128),
        n.is_some() ==> retired < n.unwrap() <= total,
        n.is_some() ==> n.unwrap() - retired <= depth,
        n.is_some() ==> n.unwrap() == total || n.unwrap() - retired == depth,
        n.is_some() && retired > 0 ==> n.unwrap() ==
            if retired-1+depth >= total {total as int} else {retired-1+depth+1},
{
    if retired >= total || total > 16 || depth == 0 || depth > 128 { return None; }
    let end = retired + depth;
    Some(if end < total {end} else {total})
}

}
