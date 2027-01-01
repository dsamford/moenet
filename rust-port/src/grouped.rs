//! Calibrated rows with one scale per 128 consecutive columns.
//!
//! Three encodings share the group width. Each stores its scale in front of
//! its codes, as Q8_0 does, so a row is one contiguous run of blocks.
//!
//! * `Int8Rotated`: BF16 scale, 128 INT8 codes. The codes describe the weight
//!   after a 128-wide Walsh-Hadamard rotation (Sylvester order, unnormalized)
//!   of its columns. The factor 1/128 of the inverse is already in the scale.
//!   The input must be rotated the same way before it is rounded.
//! * `Int8Group`: the same block without a rotation.
//! * `Uint2Group`: binary16 scale, integer zero point, 128 two-bit codes,
//!   lowest bits first. A weight is `(code - zero) * scale`.
//!
//! Inputs are rounded to INT8 with one step per 128 values. All sums over a
//! group are exact integers.
use crate::weights::{half_to_f32, DType};
use crate::Result;

pub(crate) const GROUP: usize = 128;
const INT8: usize = 2 + GROUP;
const UINT2: usize = 3 + GROUP / 4;

/// Encoded bytes of one group, or `None` for every other kind.
pub(crate) fn block_bytes(kind: DType) -> Option<usize> {
    match kind {
        DType::Int8Rotated | DType::Int8Group => Some(INT8),
        DType::Uint2Group => Some(UINT2),
        _ => None,
    }
}

/// In place, unnormalized, strides 1 to 64. The order fixes the binary32
/// rounding, so every backend has to add in this order.
pub(crate) fn rotate(x: &mut [f32; GROUP]) {
    let mut h = 1;
    while h < GROUP {
        for pair in x.chunks_exact_mut(2 * h) {
            let (lo, hi) = pair.split_at_mut(h);
            for (a, b) in lo.iter_mut().zip(hi) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        h *= 2;
    }
}

/// INT8 codes and one step per group. Ties go to even, a zero group has step 0.
pub(crate) fn quantize(x: &[f32], rotated: bool) -> Result<(Vec<i8>, Vec<f32>)> {
    let (groups, tail) = x.as_chunks::<GROUP>();
    if groups.is_empty() || !tail.is_empty() {
        return Err("expected whole blocks of 128 activations".into());
    }
    let mut codes = Vec::with_capacity(x.len());
    let mut steps = Vec::with_capacity(groups.len());
    for group in groups {
        let mut v = *group;
        if rotated {
            rotate(&mut v);
        }
        if !v.iter().all(|v| v.is_finite()) {
            return Err("nonfinite activation".into());
        }
        let step = v.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.;
        let (step, inverse) = if step < f32::MIN_POSITIVE {
            (0., 0.)
        } else {
            (step, 1. / step)
        };
        steps.push(step);
        codes.extend(v.iter().map(|v| (v * inverse).round_ties_even() as i8));
    }
    Ok((codes, steps))
}

fn bf16(b: &[u8]) -> f32 {
    f32::from_le_bytes([0, 0, b[0], b[1]])
}

fn code2(block: &[u8; UINT2], j: usize) -> i32 {
    i32::from(block[3 + j / 4] >> (2 * (j % 4)) & 3)
}

/// One weight row times one row of input codes.
pub(crate) fn dot(kind: DType, row: &[u8], codes: &[i8], steps: &[f32]) -> f32 {
    let inputs = codes.as_chunks::<GROUP>().0.iter().zip(steps);
    let mut y = 0f64;
    if kind == DType::Uint2Group {
        for (b, (a, &step)) in row.as_chunks::<UINT2>().0.iter().zip(inputs) {
            let zero = i32::from(b[2]);
            let s: i32 = (0..GROUP)
                .map(|j| (code2(b, j) - zero) * i32::from(a[j]))
                .sum();
            y += f64::from(s)
                * (f64::from(half_to_f32(u16::from_le_bytes([b[0], b[1]]))) * f64::from(step));
        }
    } else {
        for (b, (a, &step)) in row.as_chunks::<INT8>().0.iter().zip(inputs) {
            let s: i32 = b[2..]
                .iter()
                .zip(a)
                .map(|(&w, &a)| i32::from(w as i8) * i32::from(a))
                .sum();
            y += f64::from(s) * (f64::from(bf16(b)) * f64::from(step));
        }
    }
    y as f32
}

/// The weight itself, in the original basis. Rotated codes add up to at most
/// 128 * 128, and a BF16 scale has 8 significant bits, so binary32 holds every
/// decoded value exactly (barring underflow).
pub(crate) fn decode(kind: DType, row: &[u8], out: &mut Vec<f32>) {
    if kind == DType::Uint2Group {
        for b in row.as_chunks::<UINT2>().0 {
            let scale = half_to_f32(u16::from_le_bytes([b[0], b[1]]));
            out.extend((0..GROUP).map(|j| (code2(b, j) - i32::from(b[2])) as f32 * scale));
        }
        return;
    }
    for b in row.as_chunks::<INT8>().0 {
        let mut v: [f32; GROUP] = std::array::from_fn(|j| f32::from(b[2 + j] as i8));
        if kind == DType::Int8Rotated {
            rotate(&mut v);
        }
        let scale = bf16(b);
        out.extend(v.iter().map(|v| v * scale));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::{row_bytes, Weight};

    // A fixed generator. No test here depends on its quality.
    fn noise(seed: u32) -> impl FnMut() -> i32 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 16) as i32
        }
    }
    fn int8_row(seed: u32, groups: usize) -> Vec<u8> {
        let mut r = noise(seed);
        let mut row = vec![];
        for g in 0..groups {
            let scale = (1. + (g % 7) as f32 / 8.) / 1024.;
            row.extend(&scale.to_le_bytes()[2..]);
            row.extend((0..GROUP).map(|_| (r() % 255 - 127) as i8 as u8));
        }
        row
    }
    fn input(seed: u32, n: usize) -> Vec<f32> {
        let mut r = noise(seed);
        (0..n).map(|_| (r() % 2001 - 1000) as f32 / 311.).collect()
    }
    fn exact(w: &[f32], x: &[f32]) -> f64 {
        w.iter()
            .zip(x)
            .map(|(&w, &x)| f64::from(w) * f64::from(x))
            .sum()
    }

    #[test]
    fn rotation_is_the_sylvester_matrix_and_its_own_inverse_times_128() {
        for j in 0..GROUP {
            let mut x = [0f32; GROUP];
            x[j] = 1.;
            rotate(&mut x);
            for (i, &v) in x.iter().enumerate() {
                let sign = if (i & j).count_ones() % 2 == 0 {
                    1.
                } else {
                    -1.
                };
                assert_eq!(v, sign);
            }
            rotate(&mut x);
            assert!(x
                .iter()
                .enumerate()
                .all(|(i, &v)| v == if i == j { 128. } else { 0. }));
        }
    }

    #[test]
    fn groups_keep_their_own_step_ties_go_to_even_and_zero_stays_zero() {
        let mut x = vec![0f32; 3 * GROUP];
        x[0] = 127.;
        x[1] = 2.5;
        x[2] = -3.5;
        x[GROUP] = 254.;
        x[GROUP + 1] = 5.;
        let (codes, steps) = quantize(&x, false).unwrap();
        assert_eq!(steps, [1., 2., 0.]);
        assert_eq!(codes[..3], [127, 2, -4]);
        assert_eq!(codes[GROUP..GROUP + 2], [127, 2]);
        assert!(codes[2 * GROUP..].iter().all(|&c| c == 0));
        assert!(quantize(&x[..96], false).is_err());
        assert!(quantize(&[], true).is_err());
        x[5] = f32::NAN;
        assert!(quantize(&x, true).is_err());
        // Finite inputs whose rotation overflows must not turn into codes.
        assert!(quantize(&[f32::MAX; GROUP], true).is_err());
    }

    #[test]
    fn a_rotated_product_equals_the_decoded_weight_when_the_input_is_exact() {
        let row = int8_row(5, 4);
        let w = Weight::new(DType::Int8Rotated, 512, 1, 1, row.clone()).unwrap();
        // Columns of the rotation itself: their images have one nonzero code.
        for j in [0, 1, 77, 127, 128, 300, 511] {
            let mut x = vec![0f32; 512];
            x[j] = 1.;
            let group = j / GROUP * GROUP;
            let mut v: [f32; GROUP] = x[group..group + GROUP].try_into().unwrap();
            rotate(&mut v);
            x[group..group + GROUP].copy_from_slice(&v);
            let y = w.linear(&x, 0, false).unwrap()[0];
            let want = exact(&w.row(0, 0).unwrap(), &x);
            assert!(
                (f64::from(y) - want).abs() <= want.abs() * 1e-6,
                "{j}: {y} {want}"
            );
        }
        // Ordinary inputs differ only by the rounding to 127 steps.
        let x = input(9, 512);
        let want = exact(&w.row(0, 0).unwrap(), &x);
        let y = f64::from(w.linear(&x, 0, false).unwrap()[0]);
        let size = exact(
            &w.row(0, 0)
                .unwrap()
                .iter()
                .map(|v| v.abs())
                .collect::<Vec<_>>(),
            &x.iter().map(|v| v.abs()).collect::<Vec<_>>(),
        );
        assert!((y - want).abs() < size * 3e-3, "{y} {want} {size}");
        // Planted error: the same bytes read without their rotation.
        let plain = Weight::new(DType::Int8Group, 512, 1, 1, row).unwrap();
        let wrong = f64::from(plain.linear(&x, 0, false).unwrap()[0]);
        assert!((wrong - want).abs() > size * 3e-3);
    }

    #[test]
    fn two_bit_codes_subtract_their_zero_and_read_low_bits_first() {
        let mut row = vec![];
        for (scale, zero) in [(0x3c00u16, 1u8), (0x4000, 2)] {
            row.extend(scale.to_le_bytes());
            row.push(zero);
            row.extend([0b11_10_01_00u8; GROUP / 4]);
        }
        let w = Weight::new(DType::Uint2Group, 256, 1, 1, row.clone()).unwrap();
        let v = w.row(0, 0).unwrap();
        assert_eq!(v[..4], [-1., 0., 1., 2.]);
        assert_eq!(v[GROUP..GROUP + 4], [-4., -2., 0., 2.]);
        let mut x = vec![0f32; 256];
        (x[2], x[3], x[129]) = (127., 1., 127.);
        assert_eq!(w.linear(&x, 0, false).unwrap(), [127. + 2. - 254.]);
        // Planted error: a forgotten zero point.
        row[2] = 0;
        let w = Weight::new(DType::Uint2Group, 256, 1, 1, row).unwrap();
        assert_ne!(w.linear(&x, 0, false).unwrap(), [127. + 2. - 254.]);
    }

    #[test]
    fn rows_and_shared_inputs_keep_their_order_and_bounds() {
        for kind in [DType::Int8Rotated, DType::Int8Group, DType::Uint2Group] {
            let size = block_bytes(kind).unwrap();
            assert_eq!(row_bytes(kind, 256).unwrap(), 2 * size);
            assert!(row_bytes(kind, 96).is_err());
            assert!(row_bytes(kind, 0).is_err());
            assert_eq!(row_bytes(kind, usize::MAX - 127).is_err(), size > GROUP);
            assert!(Weight::new(kind, 128, 1, 1, vec![0; size - 1]).is_err());
        }
        let data: Vec<_> = (0..5).flat_map(|i| int8_row(i, 2)).collect();
        let w = Weight::new(DType::Int8Rotated, 256, 5, 1, data).unwrap();
        let x = input(3, 512);
        let both = w.linear(&x, 0, false).unwrap();
        for t in 0..2 {
            let x = &x[t * 256..(t + 1) * 256];
            assert_eq!(w.linear(x, 0, false).unwrap(), both[t * 5..(t + 1) * 5]);
            let shared = crate::weights::LatentRow::new(x);
            assert_eq!(
                shared.project(&w, 0, false).unwrap(),
                both[t * 5..(t + 1) * 5]
            );
        }
    }
}
