//! Exact signed-byte dot products for IQ1_S and IQ2 octets and MXFP4 blocks.
//! Scale, bias and floating-point operations remain with the caller.
use vstd::prelude::*;

verus! {

pub open spec fn prefix(a: Seq<i8>, b: Seq<i8>, n: nat) -> int
    recommends n <= a.len(), n <= b.len(),
    decreases n,
{
    if n == 0 { 0 }
    else { prefix(a, b, (n - 1) as nat) + a[n - 1] * b[n - 1] }
}

// Fixed input widths and a wrapping reduction let LLVM vectorize checked
// release builds. The invariant proves that no addition actually wraps.
#[inline(always)]
pub fn dot8(a: &[i8; 8], b: &[i8; 8]) -> (sum: i32)
    ensures sum == prefix(a@, b@, 8), -131072 <= sum <= 131072,
{
    let mut total = 0i32;
    let mut i = 0usize;
    while i < 8
        invariant
            i <= 8,
            -(16384 * (i as int)) <= total <= 16384 * i,
            total == prefix(a@, b@, i as nat),
        decreases 8 - i,
    {
        let x = a[i];
        let y = b[i];
        assert(-16384 <= (x as int) * (y as int) <= 16384) by (nonlinear_arith)
            requires -128 <= x <= 127, -128 <= y <= 127;
        let product = (x as i32) * (y as i32);
        assert(prefix(a@, b@, (i + 1) as nat) == total + product);
        total = total.wrapping_add(product);
        i += 1;
    }
    total
}

// The AVX2 path applies the activation sign to the decoded weight.
// Model PABSB's result as unsigned, including 128 for the input -128.
pub open spec fn magnitude(x: i8) -> int {
    if x < 0 { -(x as int) } else { x as int }
}

pub open spec fn signed_mx(w: i8, x: i8) -> int {
    if x < 0 { -(w as int) } else if x == 0 { 0 } else { w as int }
}

proof fn mx_transfer(w: i8, x: i8)
    requires -12 <= w <= 12,
    ensures
        0 <= magnitude(x) <= 128,
        -12 <= signed_mx(w, x) <= 12,
        magnitude(x) * signed_mx(w, x) == w * x,
        -1536 <= w * x <= 1536,
{
    assert(-1536 <= w * x <= 1536) by (nonlinear_arith)
        requires -12 <= w <= 12, -128 <= x <= 127;
    if x < 0 {
        assert((-(x as int)) * (-(w as int)) == w * x) by (nonlinear_arith);
    } else if x > 0 {
        assert(x * w == w * x) by (nonlinear_arith);
    }
}

pub open spec fn mx_pair(w: i8, v: i8, x: i8, y: i8) -> int {
    magnitude(x) * signed_mx(w, x) + magnitude(y) * signed_mx(v, y)
}

// Each adjacent pair fits in the signed 16-bit result of VPMADDUBSW.
// The subsequent multiply-add by ones fits in the signed 32-bit lane.
proof fn mx_pair_exact(w: i8, v: i8, x: i8, y: i8)
    requires -12 <= w <= 12, -12 <= v <= 12,
    ensures
        mx_pair(w, v, x, y) == w * x + v * y,
        -3072 <= mx_pair(w, v, x, y) <= 3072,
{
    mx_transfer(w, x);
    mx_transfer(v, y);
}

pub proof fn mx_lane(w: [i8; 4], x: [i8; 4])
    requires forall |i:int| 0 <= i < 4 ==> -12 <= #[trigger] w[i] <= 12,
    ensures ({
        let lane = mx_pair(w[0], w[1], x[0], x[1]) + mx_pair(w[2], w[3], x[2], x[3]);
        &&& lane == w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3]
        &&& -6144 <= lane <= 6144
    }),
{
    mx_pair_exact(w[0], w[1], x[0], x[1]);
    mx_pair_exact(w[2], w[3], x[2], x[3]);
}

// MXFP4 starts with a scale byte. Packed byte j+1 supplies the coefficients
// at positions j and j+16, with the lower nibble first.
pub open spec fn mx_prefix(w: Seq<u8>, x: Seq<i8>, table: Seq<i8>, n: nat) -> int
    recommends n <= 16, w.len() == 17, x.len() == 32, table.len() == 16,
    decreases n,
{
    if n == 0 { 0 }
    else {
        mx_prefix(w, x, table, (n - 1) as nat)
            + table[(w[n as int] & 15u8) as int] * x[n - 1]
            + table[(w[n as int] >> 4) as int] * x[n as int + 15]
    }
}

#[inline(always)]
pub fn mx_dot(w: &[u8; 17], x: &[i8; 32], table: &[i8; 16]) -> (out: i32)
    ensures out == mx_prefix(w@, x@, table@, 16), -524288 <= out <= 524288,
{
    let mut total = 0i32;
    let mut j = 0usize;
    while j < 16
        invariant
            j <= 16,
            -(32768 * (j as int)) <= total <= 32768 * j,
            total == mx_prefix(w@, x@, table@, j as nat),
        decreases 16 - j,
    {
        let byte = w[j + 1];
        assert((byte & 15u8) < 16 && (byte >> 4) < 16) by (bit_vector);
        let lo = table[(byte & 15) as usize];
        let hi = table[(byte >> 4) as usize];
        let a = x[j];
        let b = x[j + 16];
        assert(-16384 <= (lo as int) * (a as int) <= 16384) by (nonlinear_arith)
            requires -128 <= lo <= 127, -128 <= a <= 127;
        assert(-16384 <= (hi as int) * (b as int) <= 16384) by (nonlinear_arith)
            requires -128 <= hi <= 127, -128 <= b <= 127;
        let pair = (lo as i32) * (a as i32) + (hi as i32) * (b as i32);
        assert(mx_prefix(w@, x@, table@, (j + 1) as nat) == total + pair);
        total = total.wrapping_add(pair);
        j += 1;
    }
    total
}

}

#[cfg(test)]
mod tests {
    #[test]
    fn packed_pairs_use_both_halves_and_skip_the_scale() {
        let table: [i8; 16] = std::array::from_fn(|i| (i as i8 - 8) * 13);
        let x: [i8; 32] = std::array::from_fn(|i| (i * 7) as i8);
        for byte in 0u8..=255 {
            let mut block = [byte; 17];
            block[0] = !byte;
            let expected: i32 = (0..32)
                .map(|j| {
                    let code = if j < 16 { byte & 15 } else { byte >> 4 };
                    i32::from(x[j]) * i32::from(table[code as usize])
                })
                .sum();
            assert_eq!(super::mx_dot(&block, &x, &table), expected);
        }
    }

    #[test]
    fn all_signed_pairs_and_lane_order() {
        for a in i8::MIN..=i8::MAX {
            for b in i8::MIN..=i8::MAX {
                assert_eq!(
                    super::dot8(&[a; 8], &[b; 8]),
                    8 * i32::from(a) * i32::from(b)
                );
            }
        }
        let a = [-128, 127, -43, 43, -1, 0, 1, 5];
        for i in 0..8 {
            let mut b = [0; 8];
            b[i] = -128;
            assert_eq!(super::dot8(&a, &b), -128 * i32::from(a[i]));
        }
    }
}
