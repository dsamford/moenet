//! Signed four-product groups in GGML lane order. The general path
//! widens before multiplying, including -128 * -128. Neither a pair
//! (<= 32768) nor a group (<= 65536) can overflow i32.
use crate::weights::MX;
use wide::{i16x16, i32x8, i8x16};

#[inline(always)]
fn signed(b: &[u8]) -> i8x16 {
    i8x16::from_array(<[u8; 16]>::try_from(b).unwrap().map(|v| v as i8))
}

#[inline(always)]
fn groups(lo: i8x16, hi: i8x16, x: &[i8; 32]) -> [i32; 8] {
    let parts = x.as_chunks::<16>().0;
    let pairs = |v: i8x16, a: [i8; 16]| -> i32x8 {
        i16x16::from(v).dot(i16x16::from(i8x16::from_array(a)))
    };
    let l = pairs(lo, parts[0]).to_array();
    let h = pairs(hi, parts[1]).to_array();
    [
        l[0].wrapping_add(l[1]),
        l[2].wrapping_add(l[3]),
        l[4].wrapping_add(l[5]),
        l[6].wrapping_add(l[7]),
        h[0].wrapping_add(h[1]),
        h[2].wrapping_add(h[3]),
        h[4].wrapping_add(h[5]),
        h[6].wrapping_add(h[7]),
    ]
}

#[inline(always)]
pub(crate) fn q8(b: &[u8; 34], x: &[i8; 32]) -> [i32; 8] {
    let lanes = groups(signed(&b[2..18]), signed(&b[18..]), x);
    debug_assert_eq!(sum(lanes), crate::quant::q8_dot(b, x));
    lanes
}

/// GGML prechecks the shared activation once per projection. Keeping the
/// full i8 range for the *weight* lets -128 decode as unsigned 128.
/// The generic q8() above handles untrusted activations containing -128.
#[cfg(target_feature = "avx2")]
#[inline(always)]
pub(crate) fn q8_symmetric(b: &[u8; 34], x: &[i8; 32]) -> [i32; 8] {
    use safe_arch::*;
    debug_assert!(!x.contains(&i8::MIN));
    let weight = m256i::from(<[u8; 32]>::try_from(&b[2..]).unwrap());
    let pairs = mul_u8i8_add_horizontal_saturating_m256i(
        abs_i8_m256i(weight),
        sign_apply_i8_m256i(m256i::from(*x), weight),
    );
    mul_i16_horizontal_add_m256i(pairs, m256i::from([1i16; 16])).into()
}

#[inline(always)]
pub(crate) fn mx(b: &[u8; 17], x: &[i8; 32]) -> [i32; 8] {
    let lanes = mx_groups(b, x);
    debug_assert_eq!(sum(lanes), crate::iqdot::mx_dot(b, x, &MX));
    lanes
}

#[cfg(target_feature = "avx2")]
#[inline(always)]
fn mx_groups(b: &[u8; 17], x: &[i8; 32]) -> [i32; 8] {
    use safe_arch::*;
    let low = m128i::from(<[u8; 16]>::try_from(&b[1..]).unwrap());
    let high = shr_imm_u16_m128i::<4>(low);
    let codes = insert_m128i_to_m256i::<1>(zero_extend_m128i(low), high) & m256i::from([15u8; 32]);
    let weights = shuffle_av_i8z_half_m256i(splat_m128i_m256i(m128i::from(MX)), codes);
    // Transfer the activation sign to the small weights. abs(-128)
    // becomes unsigned 128. Negation stays in [-12,12], so no pair can
    // saturate in VPMADDUBSW (2 * 128 * 12 = 3072).
    let input = m256i::from(*x);
    let pairs = mul_u8i8_add_horizontal_saturating_m256i(
        abs_i8_m256i(input),
        sign_apply_i8_m256i(weights, input),
    );
    mul_i16_horizontal_add_m256i(pairs, m256i::from([1i16; 16])).into()
}

#[cfg(not(target_feature = "avx2"))]
#[inline(always)]
fn mx_groups(b: &[u8; 17], x: &[i8; 32]) -> [i32; 8] {
    use wide::u8x16;
    let p = u8x16::from_array(b[1..].try_into().unwrap());
    let table = i8x16::from_array(MX);
    let mask = u8x16::splat(15);
    groups(table.shuffle(p & mask), table.shuffle(p >> 4u32), x)
}

#[inline(always)]
pub(crate) fn sum(groups: [i32; 8]) -> i32 {
    i32x8::from_array(groups).reduce_add()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[cfg(target_feature = "avx2")]
    fn q8_activation_sign_transfer_extrema() {
        for byte in 0..=u8::MAX {
            for v in -127i8..=127 {
                let w = [byte; 34];
                assert_eq!(q8_symmetric(&w, &[v; 32]), q8(&w, &[v; 32]));
            }
        }
    }
    #[test]
    fn mx_activation_sign_transfer_and_pair_extrema() {
        for byte in 0..=u8::MAX {
            let b = [byte; 17];
            for input in i8::MIN..=i8::MAX {
                let got = mx(&b, &[input; 32]);
                let expected = [byte & 15, byte >> 4]
                    .map(|i| 4 * i32::from(MX[i as usize]) * i32::from(input));
                assert_eq!(got, std::array::from_fn(|i| expected[i / 4]));
            }
        }
    }
    #[test]
    fn check_each_lane_and_verified_total() {
        let mut rng = 0x65787072u32;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rng as u8
        };
        for i in 0..8192 {
            let bytes: [u8; 34] = std::array::from_fn(|_| if i < 256 { i as u8 } else { next() });
            let input = std::array::from_fn(|_| if i < 256 { -128 } else { next() as i8 });
            let block = (&bytes[..17]).try_into().unwrap();
            let a = q8(&bytes, &input);
            let b = mx(block, &input);
            // Independent scales and both halves of the K and IQ path.
            let data = std::array::from_fn(|j| bytes[j + 2] as i8);
            let scales = [i32::from(bytes[0] as i8), i32::from(bytes[1] as i8)];
            let scaled = crate::iq2::combine_dots(crate::iq2::pair_dots(&data, &input, scales));
            for j in 0..8 {
                assert_eq!(scaled[j], a[j] * scales[j / 4]);
            }
            assert_eq!(sum(a), crate::quant::q8_dot(&bytes, &input));
            assert_eq!(sum(b), crate::iqdot::mx_dot(block, &input, &MX));
            for lane in 0..8 {
                let dot = |w: &dyn Fn(usize) -> i8| {
                    (lane * 4..lane * 4 + 4)
                        .map(|j| i32::from(w(j)) * i32::from(input[j]))
                        .sum::<i32>()
                };
                assert_eq!(a[lane], dot(&|j| bytes[j + 2] as i8));
                assert_eq!(
                    b[lane],
                    dot(&|j| MX[usize::from((bytes[1 + j % 16] >> (4 * (j / 16))) & 15)])
                );
            }
        }
    }
}
