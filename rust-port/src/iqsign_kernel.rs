//! Packed IQ2 sign application on eight unsigned magnitudes.
//! The caller supplies positive IQ2 codebook entries and expands each
//! sign bit to an all-zero or all-one byte. The exhaustive table test
//! checks these two caller obligations. Only the reduction is verified.
use vstd::prelude::*;

verus! {
pub open spec fn byte(x:u64, shift:u64) -> u64 {
    (x>>shift) & 255u64
}

#[inline(always)]
pub fn apply(x:u64,m:u64) -> (result:u64)
    requires
        forall|j:u64| (j<=56 && j%8==0) ==>
            (1 <= #[trigger] byte(x,j) <= 127),
        forall|j:u64| (j<=56 && j%8==0) ==>
            (#[trigger] byte(m,j) == 255 || byte(m,j) == 0),
    ensures
        forall|j:u64| (j<=56 && j%8==0) ==>
            (if byte(m,j)==0 { #[trigger] byte(result,j)==byte(x,j) }
             else { byte(result,j)+byte(x,j)==256 }),
{
    let sign = m & 0x0101010101010101u64;
    let result = (x ^ m).wrapping_add(sign);
    // Instantiate each byte precondition for the bit-vector query.
    assert(1<=byte(x,0)<=127 && (byte(m,0)==255 || byte(m,0)==0));
    assert(1<=byte(x,8)<=127 && (byte(m,8)==255 || byte(m,8)==0));
    assert(1<=byte(x,16)<=127 && (byte(m,16)==255 || byte(m,16)==0));
    assert(1<=byte(x,24)<=127 && (byte(m,24)==255 || byte(m,24)==0));
    assert(1<=byte(x,32)<=127 && (byte(m,32)==255 || byte(m,32)==0));
    assert(1<=byte(x,40)<=127 && (byte(m,40)==255 || byte(m,40)==0));
    assert(1<=byte(x,48)<=127 && (byte(m,48)==255 || byte(m,48)==0));
    assert(1<=byte(x,56)<=127 && (byte(m,56)==255 || byte(m,56)==0));
    assert forall|j:u64| (j<=56 && j%8==0) implies
            (if byte(m,j)==0 { #[trigger] byte(result,j)==byte(x,j) }
             else { byte(result,j)+byte(x,j)==256 }) by {
        assert(
            if ((m >> j) & 255u64) == 0u64 {
                ((result >> j) & 255u64) == ((x >> j) & 255u64)
            } else {
                (((result >> j) & 255u64) as int)+(((x >> j) & 255u64) as int)==256
            }
        ) by (bit_vector)
            requires
            j<=56, j%8u64==0u64,
            result == (x^m).wrapping_add(m & 0x0101010101010101u64),
            1u64 <= ((x >> 0) & 255u64) <= 127u64,
            ((m >> 0) & 255u64) == 255u64 || ((m >> 0) & 255u64) == 0u64,
            1u64 <= ((x >> 8) & 255u64) <= 127u64,
            ((m >> 8) & 255u64) == 255u64 || ((m >> 8) & 255u64) == 0u64,
            1u64 <= ((x >> 16) & 255u64) <= 127u64,
            ((m >> 16) & 255u64) == 255u64 || ((m >> 16) & 255u64) == 0u64,
            1u64 <= ((x >> 24) & 255u64) <= 127u64,
            ((m >> 24) & 255u64) == 255u64 || ((m >> 24) & 255u64) == 0u64,
            1u64 <= ((x >> 32) & 255u64) <= 127u64,
            ((m >> 32) & 255u64) == 255u64 || ((m >> 32) & 255u64) == 0u64,
            1u64 <= ((x >> 40) & 255u64) <= 127u64,
            ((m >> 40) & 255u64) == 255u64 || ((m >> 40) & 255u64) == 0u64,
            1u64 <= ((x >> 48) & 255u64) <= 127u64,
            ((m >> 48) & 255u64) == 255u64 || ((m >> 48) & 255u64) == 0u64,
            1u64 <= ((x >> 56) & 255u64) <= 127u64,
            ((m >> 56) & 255u64) == 255u64 || ((m >> 56) & 255u64) == 0u64;
    }
    result
}
}
