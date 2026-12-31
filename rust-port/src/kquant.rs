//! K-quant companions used in the Nano IQ2_XXS checkpoint. The reduction
//! can follow b13735's generic or AVX2/FMA accumulation order.
use crate::{
    iq2::Q8K,
    weights::{half_to_f32, DType},
};

#[inline]
fn half(b: &[u8]) -> f32 {
    half_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

struct Block {
    d: f32,
    offset: f32,
    scales: [i8; 16],
    mins: [u8; 16],
    codes: [i8; 256],
}

#[inline(always)]
fn unpack(kind: DType, b: &[u8]) -> Block {
    let mut t = Block {
        d: 0.,
        offset: 0.,
        scales: [0; 16],
        mins: [0; 16],
        codes: [0; 256],
    };
    if kind == DType::Q6K {
        let b: &[u8; 210] = b.try_into().expect("validated Q6_K");
        t.d = half(&b[208..]);
        for (s, &v) in t.scales.iter_mut().zip(&b[192..208]) {
            *s = v as i8;
        }
        // One high-byte load serves the four corresponding low nibbles.
        // Fixed shift distances and extents let LLVM vectorize the unpack.
        for (part, codes) in t.codes.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            let lo = &b[64 * part..][..64];
            let hi = &b[128 + 32 * part..][..32];
            for i in 0..32 {
                let h = hi[i];
                codes[i] = crate::quant::q6(lo[i], h);
                codes[i + 32] = crate::quant::q6(lo[i + 32], h >> 2);
                codes[i + 64] = crate::quant::q6(lo[i] >> 4, h >> 4);
                codes[i + 96] = crate::quant::q6(lo[i + 32] >> 4, h >> 6);
            }
        }
    } else {
        t.d = half(b);
        t.offset = half(&b[2..]);
        let scales = &b[4..16];
        let five = kind == DType::Q5K;
        let low = &b[if five { 48 } else { 16 }..][..128];
        for g in 0..8 {
            let (scale, min) = if g < 4 {
                (scales[g] & 63, scales[g + 4] & 63)
            } else {
                (
                    (scales[g + 4] & 15) | ((scales[g - 4] >> 6) << 4),
                    (scales[g + 4] >> 4) | ((scales[g] >> 6) << 4),
                )
            };
            t.scales[2 * g..2 * g + 2].fill(scale as i8);
            t.mins[2 * g..2 * g + 2].fill(min);
        }
        // Q4_K is Q5_K with a zero bit plane. Consume two bits per
        // position while unpacking a pair of consecutive groups.
        let mut high = [0u8; 32];
        if five {
            high.copy_from_slice(&b[16..48]);
        }
        for (q, codes) in low
            .as_chunks::<32>()
            .0
            .iter()
            .zip(t.codes.as_chunks_mut::<64>().0)
        {
            for i in 0..32 {
                codes[i] = ((q[i] & 15) | ((high[i] & 1) << 4)) as i8;
                codes[i + 32] = ((q[i] >> 4) | ((high[i] & 2) << 3)) as i8;
                high[i] >>= 2;
            }
        }
    }
    t
}

fn size(kind: DType) -> usize {
    match kind {
        DType::Q4K => 144,
        DType::Q5K => 176,
        DType::Q6K => 210,
        _ => unreachable!("wrong K block"),
    }
}

pub(crate) fn decode(kind: DType, bytes: &[u8], out: &mut Vec<f32>) {
    for b in bytes.chunks_exact(size(kind)) {
        let w = unpack(kind, b);
        for (i, group) in w.codes.chunks_exact(16).enumerate() {
            let scale = w.d * f32::from(w.scales[i]);
            let bias = w.offset * f32::from(w.mins[i]);
            out.extend(group.iter().map(|&q| scale * f32::from(q) - bias));
        }
    }
}

pub(crate) fn dot(kind: DType, bytes: &[u8], input: &[Q8K]) -> f32 {
    match kind {
        DType::Q4K => generic(DType::Q4K, bytes, input),
        DType::Q5K => generic(DType::Q5K, bytes, input),
        DType::Q6K => generic(DType::Q6K, bytes, input),
        _ => unreachable!(),
    }
}
#[inline(always)]
fn generic(kind: DType, bytes: &[u8], input: &[Q8K]) -> f32 {
    let mut sums = [0f32; 8];
    let mut base = 0f32;
    for (b, a) in bytes.chunks_exact(size(kind)).zip(input) {
        let w = unpack(kind, b);
        let lanes = crate::kdot::dot(&w.codes, &a.qs, &w.scales);
        let offset = crate::kdot::bias(&w.mins, &a.bsums);
        base -= w.offset * a.d * offset as f32;
        for (sum, v) in sums.iter_mut().zip(lanes) {
            *sum += w.d * a.d * v as f32;
        }
    }
    sums.into_iter().fold(base, |s, v| s + v)
}

// Keep the unpack and products together. Specializing the format outside
// the block loop lets LLVM fold the shifts and skip the temporary code array.
#[cfg(feature = "simd")]
#[inline(always)]
fn packed_lanes(kind: DType, w: &Block, a: &Q8K) -> [i32; 8] {
    let mut lanes = {
        let codes: &[[i8; 32]; 8] = w.codes.as_chunks::<32>().0.try_into().unwrap();
        let aqs: &[[i8; 32]; 8] = a.qs.as_chunks::<32>().0.try_into().unwrap();
        // Fixed group indices let the compiler feed unpacked codes directly
        // into the dot products. Q4_K and Q5_K share one scale per 32 codes.
        let add = |g: usize| {
            let scale = i32::from(w.scales[2 * g]);
            if kind == DType::Q6K {
                let shifted = wide::i8x32::from_array(codes[g]) + wide::i8x32::splat(32);
                crate::iq2::pair_dots(
                    &shifted.to_array(),
                    &aqs[g],
                    [scale, i32::from(w.scales[2 * g + 1])],
                )
            } else {
                crate::iq2::pair_dots(&codes[g], &aqs[g], [scale, scale])
            }
        };
        let pairs = add(0) + add(1) + add(2) + add(3) + add(4) + add(5) + add(6) + add(7);
        crate::iq2::combine_dots(pairs)
    };

    if kind == DType::Q6K {
        use wide::{i16x16, i32x8, i8x16};
        let correction = i16x16::from(i8x16::from_array(w.scales)).dot(i16x16::from_array(a.bsums));
        lanes = (i32x8::from_array(lanes) - (correction << 5u32)).to_array();
    }
    lanes
}

#[cfg(any(test, not(feature = "simd")))]
#[inline(always)]
fn scalar_lanes(kind: DType, w: &Block, a: &Q8K) -> [i32; 8] {
    let mut lanes = [0i32; 8];
    let shift = if kind == DType::Q6K { 32 } else { 0 };
    for (g, &scale) in w.scales.iter().enumerate() {
        let lane = 4 * (g & 1);
        for l in 0..4 {
            let mut partial = 0i32;
            for j in 0..4 {
                let i = 16 * g + 4 * l + j;
                let code = i32::from(w.codes[i]) + shift;
                partial = partial.wrapping_add(code * i32::from(a.qs[i]));
            }
            lanes[lane + l] = lanes[lane + l].wrapping_add(partial.wrapping_mul(i32::from(scale)));
        }
    }

    if kind == DType::Q6K {
        let corr = |i: usize| i32::from(w.scales[i]) * i32::from(a.bsums[i]);
        for (i, v) in lanes.iter_mut().enumerate() {
            *v -= 32 * (corr(2 * i) + corr(2 * i + 1));
        }
    }
    lanes
}

/// GGML b13735 x86 uses eight lanes of four consecutive products. Its
/// Q6_K zero point is subtracted using block sums *after* lane formation,
/// so putting signed Q6 codes directly into these lanes changes rounding.
pub(crate) fn ggml_dot(kind: DType, bytes: &[u8], input: &[Q8K]) -> f32 {
    match kind {
        DType::Q4K => ggml_inner(DType::Q4K, bytes, input),
        DType::Q5K => ggml_inner(DType::Q5K, bytes, input),
        DType::Q6K => ggml_inner(DType::Q6K, bytes, input),
        _ => unreachable!(),
    }
}
#[inline(always)]
fn ggml_inner(kind: DType, bytes: &[u8], input: &[Q8K]) -> f32 {
    let mut sums = [0f32; 8];
    let mut mins = [0f32; 4];
    let mut offset = 0f32;
    for (b, a) in bytes.chunks_exact(size(kind)).zip(input) {
        let w = unpack(kind, b);
        #[cfg(feature = "simd")]
        let lanes = packed_lanes(kind, &w, a);
        #[cfg(not(feature = "simd"))]
        let lanes = scalar_lanes(kind, &w, a);
        match kind {
            DType::Q6K => {}
            DType::Q5K => {
                let correction = crate::kdot::bias(&w.mins, &a.bsums);
                offset -= w.offset * a.d * correction as f32;
            }
            DType::Q4K => {
                let corr = |i: usize| i32::from(w.mins[i]) * i32::from(a.bsums[i]);
                for (i, m) in mins.iter_mut().enumerate() {
                    let j = 4 * i;
                    let correction = corr(j) + corr(j + 1) + corr(j + 2) + corr(j + 3);
                    *m = (-w.offset * a.d).mul_add(correction as f32, *m);
                }
            }
            _ => unreachable!("expected K superblock"),
        }
        crate::ggml_dot::add_groups(&mut sums, w.d * a.d, lanes);
    }
    let value = crate::ggml_dot::reduce(sums);
    match kind {
        DType::Q6K => value,
        DType::Q5K => value + offset,
        _ => value + ((mins[0] + mins[2]) + (mins[1] + mins[3])),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k_lanes_cover_signed_extremes_and_all_paired_offsets() {
        let full = [i8::MIN; 256];
        assert_eq!(
            crate::kdot::dot(&full, &full, &[i8::MIN; 16]),
            [-67_108_864; 8]
        );
        assert_eq!(crate::kdot::bias(&[255; 16], &[i16::MIN; 16]), -133_693_440);
        let w = std::array::from_fn(|i| i as i8);
        let x = std::array::from_fn(|i| (i * 137 + 13) as i8);
        let scales = std::array::from_fn(|i| (i * 113 + 173) as i8);
        let mut expected = [0i64; 8];
        for i in 0..256 {
            expected[i % 8] += i64::from(w[i]) * i64::from(x[i]) * i64::from(scales[i / 16]);
        }
        assert_eq!(crate::kdot::dot(&w, &x, &scales).map(i64::from), expected);
    }

    #[cfg(feature = "simd")]
    #[test]
    fn packed_k_lanes_match_scalar_including_zero_point() {
        let mut state = 0x65ba2140u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        };
        for kind in [DType::Q4K, DType::Q5K, DType::Q6K] {
            for i in 0..1024 {
                let mut data = [0; 210];
                let block = &mut data[..size(kind)];
                for byte in block.iter_mut() {
                    *byte = if i < 256 { i as u8 } else { next() };
                }
                let w = unpack(kind, block);
                let a = Q8K {
                    d: 1.,
                    qs: std::array::from_fn(|_| if i < 256 { -128 } else { next() as i8 }),
                    bsums: std::array::from_fn(|_| {
                        if i < 256 {
                            i16::MIN
                        } else {
                            i16::from_le_bytes([next(), next()])
                        }
                    }),
                };
                assert_eq!(
                    packed_lanes(kind, &w, &a),
                    scalar_lanes(kind, &w, &a),
                    "{kind:?} row {i}"
                );
            }
        }
    }

    #[test]
    fn q4_q5_high_scale_bits_and_negative_minima() {
        for ty in [DType::Q4K, DType::Q5K] {
            let mut b = vec![0xff; size(ty)];
            b[..4].copy_from_slice(&[0, 60, 0, 56]);
            let mut v = vec![];
            decode(ty, &b, &mut v);
            let q = if ty == DType::Q5K { 31. } else { 15. };
            assert_eq!(v, vec![63. * q - 31.5; 256]);
            let x = Q8K {
                d: 1.,
                qs: [1; 256],
                bsums: [16; 16],
            };
            assert_eq!(dot(ty, &b, &[x]), v.iter().sum::<f32>());
        }
    }
    #[test]
    fn q6_stripes_use_two_bits_per_quarter() {
        let mut b = [0u8; 210];
        b[128..192].fill(0xe4);
        b[192..208].fill(255);
        b[208..].copy_from_slice(&[0, 60]);
        let mut v = vec![];
        decode(DType::Q6K, &b, &mut v);
        for (i, g) in v.chunks_exact(32).enumerate() {
            assert_eq!(g, &[32. - 16. * (i % 4) as f32; 32]);
        }
    }
}
