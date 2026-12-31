//! Portable emulation of b13735 ggml-cpu/arch/x86/quants.c with AVX2,
//! FMA enabled and weight repacking disabled. Explicit binary32
//! mul_add and the reduction tree preserve the architecture's rounding.
#[cfg(not(feature = "simd"))]
use crate::weights::MX;
use crate::weights::{f32_to_half, half_to_f32, mx_scale, row_bytes, DType};
use crate::Result;

struct Block {
    step: f32,
    codes: [i8; 32],
}

/// The same Q8_0 activation row can feed multiple experts.
pub(crate) struct Input(Vec<Block>);

impl Input {
    #[cfg(feature = "cuda")]
    pub(crate) fn into_codes(self) -> (Vec<i8>, Vec<f32>) {
        let mut a = Vec::with_capacity(self.0.len() * 32);
        let mut d = Vec::with_capacity(self.0.len());
        for block in self.0 {
            a.extend(block.codes);
            d.push(block.step)
        }
        (a, d)
    }
    pub(crate) fn new(x: &[f32]) -> Result<Self> {
        if x.is_empty() || !x.len().is_multiple_of(32) {
            return Err("incomplete GGML Q8_0 input".into());
        }
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(x.len() / 32)
            .map_err(|_| "GGML Q8_0 allocation failed")?;
        for chunk in x.chunks_exact(32) {
            let mut peak = 0f32;
            for &v in chunk {
                if !v.is_finite() {
                    return Err("nonfinite GGML Q8_0 input".into());
                }
                peak = peak.max(v.abs());
            }
            // Store the scale in binary16. Round codes using 127/max, not
            // the reciprocal of either the binary16 or binary32 step.
            let step = half_to_f32(f32_to_half(peak / 127.));
            if !step.is_finite() {
                return Err("GGML Q8_0 scale overflow".into());
            }
            let mut codes = [0i8; 32];
            if peak != 0. {
                let inv = 127. / peak;
                if !inv.is_finite() {
                    if step == 0. {
                        // A finite subnormal peak can overflow 127/peak.
                        // Its stored binary16 scale is exactly zero. No code
                        // contributes a nonzero dot, so avoid the invalid cast.
                        blocks.push(Block { step, codes });
                        continue;
                    }
                    return Err("GGML Q8_0 reciprocal overflow".into());
                }
                for (code, &v) in codes.iter_mut().zip(chunk) {
                    *code = (v * inv).round_ties_even() as i8;
                }
            }
            blocks.push(Block { step, codes });
        }
        Ok(Self(blocks))
    }

    pub(crate) fn project(
        &self,
        kind: DType,
        bytes: &[u8],
        stride: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if !matches!(kind, DType::Q8_0 | DType::MxFp4)
            || stride != row_bytes(kind, k)?
            || bytes.is_empty()
            || !bytes.len().is_multiple_of(stride)
            || !self.0.len().is_multiple_of(k / 32)
        {
            return Err("invalid GGML projection format or shape".into());
        }
        let count = (bytes.len() / stride)
            .checked_mul(self.0.len() / (k / 32))
            .ok_or("GGML output size overflow")?;
        let mut result = Vec::new();
        result
            .try_reserve_exact(count)
            .map_err(|_| "GGML output allocation failed")?;
        for row in self.0.chunks_exact(k / 32) {
            if kind == DType::Q8_0 {
                #[cfg(all(feature = "simd", target_feature = "avx2"))]
                if row.iter().all(|block| !block.codes.contains(&i8::MIN)) {
                    crate::weights::append_rows(&mut result, bytes, stride, |w| {
                        dot_q8::<true>(w, row)
                    });
                    continue;
                }
                crate::weights::append_rows(&mut result, bytes, stride, |w| {
                    dot_q8::<false>(w, row)
                });
            } else {
                crate::weights::append_rows(&mut result, bytes, stride, |w| dot_mx(w, row));
            }
        }
        if result.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite GGML projection".into());
        }
        Ok(result)
    }
}

pub(crate) fn linear(
    kind: DType,
    bytes: &[u8],
    stride: usize,
    k: usize,
    x: &[f32],
) -> Result<Vec<f32>> {
    Input::new(x)?.project(kind, bytes, stride, k)
}

#[inline]
pub(crate) fn reduce(v: [f32; 8]) -> f32 {
    ((v[4] + v[0]) + (v[6] + v[2])) + ((v[5] + v[1]) + (v[7] + v[3]))
}

// ggml_vec_dot_f32 uses four AVX2 accumulators and two horizontal
// additions. BF16 has a different final shuffle and no FMA.
#[inline]
fn dot32<W: Copy>(x: &[f32], weight: &[W], decode: impl Fn(W) -> f32, kind: DType) -> f32 {
    debug_assert_eq!(x.len(), weight.len());
    let bf16 = kind == DType::BF16;
    let (xs, tail) = x.as_chunks::<32>();
    let (ws, w_tail) = weight.as_chunks::<32>();
    let mut sums = [0f32; 32];
    for (block, row) in xs.iter().zip(ws) {
        #[cfg(all(feature = "simd", target_feature = "fma", target_feature = "avx2"))]
        if !bf16 {
            use wide::f32x8;
            for ((acc, x), w) in sums
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(block.as_chunks::<8>().0)
                .zip(row.as_chunks::<8>().0)
            {
                let value = f32x8::from_array(*x);
                let weight = f32x8::from_array(w.map(&decode));
                *acc = value.mul_add(weight, f32x8::from_array(*acc)).to_array();
            }
            continue;
        }
        for j in 0..32 {
            let w = decode(row[j]);
            sums[j] = if bf16 {
                sums[j] + block[j] * w
            } else {
                block[j].mul_add(w, sums[j])
            };
        }
    }
    // b13735 vec.cpp ggml_vec_dot_f16_f32 (AVX/F16C) folds any
    // remaining vectors into acc0, then pairs acc0+acc1 and acc2+acc3.
    // Both the pairing and the final shuffle differ from the F32 dot.
    if kind == DType::F16 {
        let (xs, rest) = tail.as_chunks::<8>();
        let (ws, w_rest) = w_tail.as_chunks::<8>();
        for (block, row) in xs.iter().zip(ws) {
            for i in 0..8 {
                sums[i] = block[i].mul_add(decode(row[i]), sums[i]);
            }
        }
        let lanes =
            std::array::from_fn(|i| (sums[i] + sums[i + 8]) + (sums[i + 16] + sums[i + 24]));
        return rest
            .iter()
            .zip(w_rest)
            .fold(f64::from(reduce(lanes)), |sum, (&a, &b)| {
                sum + f64::from(a * decode(b))
            }) as f32;
    }
    tail.iter()
        .zip(w_tail)
        .fold(finish_dot(&sums, bf16), |sum, (&a, &b)| sum + a * decode(b))
}

#[inline]
fn finish_dot(sums: &[f32; 32], bf16: bool) -> f32 {
    let lanes: [f32; 8] =
        std::array::from_fn(|i| (sums[i] + sums[i + 16]) + (sums[i + 8] + sums[i + 24]));
    if bf16 {
        reduce(lanes)
    } else {
        ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
            + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]))
    }
}

#[inline]
pub(crate) fn f32_dot(x: &[f32], y: &[f32]) -> f32 {
    dot32(x, y, std::convert::identity, DType::F32)
}

pub(crate) fn floats(kind: DType, bytes: &[u8], x: &[f32]) -> f32 {
    match kind {
        DType::F32 => dot32(x, bytes.as_chunks::<4>().0, f32::from_le_bytes, kind),
        DType::BF16 => dot32(
            x,
            bytes.as_chunks::<2>().0,
            |w| f32::from_bits(u32::from(u16::from_le_bytes(w)) << 16),
            kind,
        ),
        DType::F16 => dot32(
            x,
            bytes.as_chunks::<2>().0,
            |w| half_to_f32(u16::from_le_bytes(w)),
            kind,
        ),
        _ => unreachable!("expected float weights"),
    }
}

// Wide's fallback mul_add rounds twice. On targets without hardware
// FMA use f32::mul_add to preserve the CPU reference's single rounding.
#[inline]
pub(crate) fn add_groups(lanes: &mut [f32; 8], scale: f32, groups: [i32; 8]) {
    #[cfg(all(feature = "simd", target_feature = "fma", target_feature = "avx2"))]
    {
        use wide::{f32x8, i32x8};
        let group = i32x8::from_array(groups).round_float();
        *lanes = f32x8::splat(scale)
            .mul_add(group, f32x8::from_array(*lanes))
            .to_array();
    }
    #[cfg(not(all(feature = "simd", target_feature = "fma", target_feature = "avx2")))]
    for (v, g) in lanes.iter_mut().zip(groups) {
        *v = scale.mul_add(g as f32, *v);
    }
}

#[inline]
fn dot_q8<const SYMMETRIC: bool>(bytes: &[u8], input: &[Block]) -> f32 {
    let mut lanes = [0f32; 8];
    for (b, x) in bytes.as_chunks::<34>().0.iter().zip(input) {
        let scale = half_to_f32(u16::from_le_bytes([b[0], b[1]])) * x.step;
        #[cfg(all(feature = "simd", target_feature = "avx2"))]
        if SYMMETRIC {
            add_groups(&mut lanes, scale, crate::packed::q8_symmetric(b, &x.codes));
            continue;
        }
        #[cfg(feature = "simd")]
        add_groups(&mut lanes, scale, crate::packed::q8(b, &x.codes));
        #[cfg(not(feature = "simd"))]
        for (i, lane) in lanes.iter_mut().enumerate() {
            let mut partial = 0i32;
            for j in 4 * i..4 * i + 4 {
                // Four products of signed bytes fit in an i32.
                partial = partial.wrapping_add(i32::from(b[j + 2] as i8) * i32::from(x.codes[j]));
            }
            *lane = scale.mul_add(partial as f32, *lane);
        }
    }
    reduce(lanes)
}

#[inline]
#[cfg(feature = "simd")]
fn mx_groups(b: &[u8; 17], x: &Block) -> [i32; 8] {
    crate::packed::mx(b, &x.codes)
}

#[inline]
#[cfg(not(feature = "simd"))]
fn mx_groups(b: &[u8; 17], x: &Block) -> [i32; 8] {
    let mut groups = [0i32; 8];
    for i in 0..4 {
        for j in 4 * i..4 * i + 4 {
            let pair = b[j + 1];
            groups[i] =
                groups[i].wrapping_add(i32::from(MX[(pair & 15) as usize]) * i32::from(x.codes[j]));
            groups[i + 4] = groups[i + 4]
                .wrapping_add(i32::from(MX[(pair >> 4) as usize]) * i32::from(x.codes[j + 16]));
        }
    }
    groups
}

#[inline]
fn dot_mx(bytes: &[u8], input: &[Block]) -> f32 {
    // Even and odd superblocks use separate accumulators until the join.
    let mut lanes = [[0f32; 8]; 2];
    for (pair, rows) in bytes
        .as_chunks::<34>()
        .0
        .iter()
        .zip(input.as_chunks::<2>().0)
    {
        for ((acc, b), x) in lanes.iter_mut().zip(pair.as_chunks::<17>().0).zip(rows) {
            let scale = x.step * mx_scale(b[0]);
            add_groups(acc, scale, mx_groups(b, x));
        }
    }
    let mut total = reduce(std::array::from_fn(|i| lanes[0][i] + lanes[1][i]));
    if input.len() % 2 == 1 {
        let b = bytes.as_chunks::<17>().0.last().unwrap();
        let x = &input[input.len() - 1];
        total += (x.step * mx_scale(b[0])) * mx_groups(b, x).iter().sum::<i32>() as f32;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_minimum_activation_uses_widened_path() {
        let input = Input(vec![Block {
            step: 1.,
            codes: [i8::MIN; 32],
        }]);
        let mut weight = [128; 34];
        weight[..2].copy_from_slice(&f32_to_half(1.).to_le_bytes());
        assert_eq!(
            input.project(DType::Q8_0, &weight, 34, 32).unwrap(),
            [524288.]
        );
    }
    #[test]
    fn full_precision_lanes_fuse_and_bf16_rounds_before_tail() {
        // The second product contains a 2^-30 bit that only survives
        // cancellation when the multiply and add are fused. The last
        // scalar belongs to the tail after the two complete blocks.
        let mut x = [0.; 65];
        let mut w = [1f32; 65];
        let residual = 1. / (1u32 << 30) as f32;
        x[0] = -(1. + 1. / 128. + f32::EPSILON);
        x[32] = 1. + f32::EPSILON;
        x[64] = 2. * residual;
        w[32] = 1. + 1. / 128.;
        let full: Vec<_> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bf: Vec<_> = w
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        assert_eq!(f32_dot(&x, &w), 3. * residual);
        assert_eq!(floats(DType::F32, &full, &x), 3. * residual);
        assert_eq!(floats(DType::BF16, &bf, &x), 2. * residual);
    }

    #[test]
    fn ggml_rounds_only_the_stored_step_and_keeps_direct_division() {
        let mut x = [0f32; 32];
        x[0] = f32::from_bits(0x41024925);
        x[1] = f32::from_bits(0x3e2423b6);
        let q = Input::new(&x).unwrap();
        let (native, steps) = crate::weights::quantize(&x).unwrap();
        assert_eq!(native[1], 2);
        assert_eq!(q.0[0].codes[1], 3);
        assert_eq!(q.0[0].step, half_to_f32(f32_to_half(steps[0])));
        assert_ne!(q.0[0].step, steps[0]);
        let zero = Input::new(&[0.; 32]).unwrap();
        assert_eq!(zero.0[0].codes, [0; 32]);
    }

    #[test]
    fn bad_geometry_and_nonfinite_arithmetic_fail() {
        assert!(Input::new(&[]).is_err());
        assert!(Input::new(&[0.; 31]).is_err());
        assert!(Input::new(&[f32::NAN; 32]).is_err());
        assert!(Input::new(&[f32::MAX; 32]).is_err());
        let tiny = Input::new(&[f32::from_bits(1); 32]).unwrap();
        assert_eq!(tiny.project(DType::Q8_0, &[1; 34], 34, 32).unwrap(), [0.0]);
        assert_eq!(
            tiny.project(DType::MxFp4, &[127; 17], 17, 32).unwrap(),
            [0.0]
        );
        let q = Input::new(&[1.; 32]).unwrap();
        assert!(q.project(DType::Q8_0, &[0; 34], 34, 64).is_err());
        assert!(q.project(DType::MxFp4, &[0; 17], 0, 32).is_err());
        assert!(q.project(DType::Q8_0, &[0; 35], 34, 32).is_err());
        assert!(q.project(DType::F32, &[0; 128], 128, 32).is_err());
        let mut w = [0; 34];
        w[..2].copy_from_slice(&0x7e00u16.to_le_bytes());
        assert!(q.project(DType::Q8_0, &w, 34, 32).is_err());
    }

    #[test]
    fn ggml_avx2_fused_lanes_even_odd_and_reusable_input() {
        // Captured via ggml_get_type_traits_cpu from the local b13735
        // moenet-cpu.dll, AVX2, FMA enabled, no repacking.
        for (n, mut seed, q8_expected, mx_expected) in [
            (32, 0x12345678u32, 0x46befaf7, 0xc33b1f30),
            (96, 0x8c76318fu32, 0xc633cc96, 0x40ab4de6),
            (768, 0xf0ed348au32, 0x472211fa, 0xc2ba6558),
            (1024, 0xfe08dcebu32, 0xc7930b06, 0x41b3c9a0),
            (3072, 0x8b1432d4u32, 0xc8265481, 0x44234b6f),
            (4096, 0x42ed8e1cu32, 0x4814b0b1, 0x44bbe972),
            (7168, 0x43b9ca3du32, 0xc88e719b, 0x446f17b2),
            (8192, 0xaa0237c9u32, 0x469b8120, 0x45ceff4b),
        ] {
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed
            };
            let input = (0..n)
                .map(|_| ((next() % 2_000_001) as i32 - 1_000_000) as f32 / 9973.)
                .collect::<Vec<_>>();
            let (mut q8, mut mx) = (Vec::new(), Vec::new());
            for _ in 0..n / 32 {
                let step = (next() % 9901 + 1) as f32 / 10321.;
                q8.extend(f32_to_half(step).to_le_bytes());
                mx.push((116 + next() % 11) as u8);
                q8.extend((0..32).map(|_| next() as u8));
                mx.extend((0..16).map(|_| next() as u8));
            }
            let cached = Input::new(&input).unwrap();
            for (kind, w, bits) in [
                (DType::Q8_0, q8, q8_expected),
                (DType::MxFp4, mx, mx_expected),
            ] {
                let stride = w.len();
                assert_eq!(
                    cached.project(kind, &w, stride, n).unwrap()[0].to_bits(),
                    bits
                );
                let repeated = linear(kind, &w.repeat(2), stride, n, &input.repeat(2)).unwrap();
                assert_eq!(repeated, vec![f32::from_bits(bits); 4]);
            }
        }
    }
}
