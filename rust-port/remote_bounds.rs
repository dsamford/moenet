//! Shared by the Nano coordinator and worker. Only four intermediate taps
//! travel remotely. The final normalized state is always local. A valid
//! interval may contain no taps, so validate the interval separately.
use vstd::prelude::*;

verus! {

/// Return the MSG tag and packed position/row word. MSG1's 16-bit
/// position is used through 65,535. MSG2 encodes rows minus one.
/// Both layouts round-trip and reject ranges outside the Nano context.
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

}
