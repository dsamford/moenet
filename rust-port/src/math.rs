//! Native scalar math and the opt-in GGML b13735 AVX2 arithmetic profile.
use crate::{Config, Result, Weights};

// b13735 CPU rms_norm_f32 rounds each square, mean and rescale to
// binary32. Only the sum and its division by the row size use ggml_float.
pub(crate) fn ggml_scale(x: &[f32], eps: f32) -> f32 {
    let sum = x.iter().map(|&v| f64::from(v * v)).sum::<f64>();
    1. / ((sum / x.len() as f64) as f32 + eps).sqrt()
}
pub(crate) fn ggml_norm(x: &mut [f32], norm: &[f32], eps: f32) {
    let scale = ggml_scale(x, eps);
    for (v, &weight) in x.iter_mut().zip(norm) {
        *v = *v * scale * weight;
    }
}

// ggml_vec_dot_f32 uses its scalar tail for the three stream weights.
fn streams_dot(x: &[f32], w: &[f32]) -> f32 {
    x.iter().zip(w).fold(0f32, |s, (&v, &k)| s + v * k)
}

pub(crate) fn ggml_readout(x: &[f32], read: &[f32], norm: &[f32], eps: f32) -> Result<Vec<f32>> {
    let stride = read
        .len()
        .checked_mul(norm.len())
        .ok_or("readout size overflow")?;
    if stride == 0
        || x.is_empty()
        || !x.len().is_multiple_of(stride)
        || !eps.is_finite()
        || eps <= 0.
    {
        return Err("invalid GGML readout shape".into());
    }
    let mut y: Vec<f32> = x
        .chunks_exact(read.len())
        .map(|s| streams_dot(s, read))
        .collect();
    for r in y.chunks_exact_mut(norm.len()) {
        ggml_norm(r, norm, eps);
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite GGML readout".into());
    }
    Ok(y)
}

// The patched CPU backend in runtime/wan/cpu-math.h uses a fixed
// binary64 polynomial to make scalar nonlinearities reproducible.
fn exp64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 89. {
        return f64::INFINITY;
    }
    if x < -104. {
        return 0.;
    }
    let n = (x * std::f64::consts::LOG2_E + if x < 0. { -0.5 } else { 0.5 }) as i32;
    let r = x - f64::from(n) * std::f64::consts::LN_2;
    exp_poly(r) * f64::from_bits(((n + 1023) as u64) << 52)
}
#[inline]
fn exp_poly(r: f64) -> f64 {
    let mut p = 1. / 6227020800.;
    for k in [
        479001600., 39916800., 3628800., 362880., 40320., 5040., 720., 120., 24., 6., 2., 1., 1.,
    ] {
        p = 1. / k + r * p;
    }
    p
}
pub(crate) fn ggml_exp(x: f32) -> f32 {
    exp64(f64::from(x)) as f32
}

pub(crate) fn ggml_softplus(x: f32) -> f32 {
    if x > 20. {
        return x;
    }
    let mut d = f64::from(ggml_exp(x));
    let mut n = 0;
    if d > std::f64::consts::SQRT_2 - 1. {
        // All such 1+d are normal positive doubles, so frexp only needs
        // the biased exponent and the normalized mantissa.
        let bits = (1. + d).to_bits();
        n = (bits >> 52) as i32 - 1022;
        let mut m = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1022u64 << 52));
        if m < std::f64::consts::FRAC_1_SQRT_2 {
            m *= 2.;
            n -= 1;
        }
        d = m - 1.;
    }
    let t = d / (2. + d);
    let s = t * t;
    let mut p = 1. / 19.;
    for k in (1..=17).rev().step_by(2) {
        p = 1. / f64::from(k) + s * p;
    }
    (f64::from(n) * std::f64::consts::LN_2 + 2. * t * p) as f32
}

// Per-lane form of b13735 vec.h ggml_v_expf (AVX2/FMA, GGML MIT
// license reproduced in iq2.rs). GGML SiLU uses a vector polynomial
// distinct from the fork's scalar sigmoid. Both model widths are multiples
// of eight. The bit constants preserve the source binary32 literals.
fn simd_exp(x: f32) -> f32 {
    let shift = 12_582_912.;
    let z = x.mul_add(f32::from_bits(0x3fb8aa3b), shift);
    let n = z - shift;
    let b = (-n).mul_add(
        f32::from_bits(0x35bfbe8e),
        (-n).mul_add(f32::from_bits(0x3f317200), x),
    );
    let e = z.to_bits() << 23;
    let u = b * b;
    let hi = f32::from_bits(0x3c072010).mul_add(b, f32::from_bits(0x3d2b9f17));
    let lo = f32::from_bits(0x3e2aaf33).mul_add(b, f32::from_bits(0x3efffedb));
    let j = hi.mul_add(u, lo).mul_add(u, f32::from_bits(0x3f7ffff6) * b);
    if n.abs() <= 126. {
        let k = f32::from_bits(e.wrapping_add(1f32.to_bits()));
        return j.mul_add(k, k);
    }
    let g = if n <= 0. { 0x82000000u32 } else { 0 };
    let s1 = f32::from_bits(g.wrapping_add(0x7f000000));
    let s2 = f32::from_bits(e.wrapping_sub(g));
    if n.abs() > 192. {
        s1 * s1
    } else {
        s2.mul_add(j, s2) * s1
    }
}
pub(crate) fn ggml_silu(x: f32) -> f32 {
    x / (1. + simd_exp(-x))
}

pub(crate) fn ggml_layer_norm(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() as f32 / x.len() as f32;
    for v in x.iter_mut() {
        *v -= mean;
    }
    // ggml_vec_cvar_f32 sums each eight-wide group in binary32.
    let (groups, rest) = x.as_chunks::<8>();
    let mut sum = 0f64;
    for g in groups {
        sum += f64::from(crate::ggml_dot::reduce(g.map(|v| v * v)));
    }
    for &v in rest {
        sum += f64::from(v * v);
    }
    let scale = 1. / ((sum / x.len() as f64) as f32 + eps).sqrt();
    for ((v, &k), &bias) in x.iter_mut().zip(w).zip(b) {
        *v = *v * scale * k + bias;
    }
}

// ReLU follows the soft cap, so negative lanes map to zero. Evaluate
// the small-argument and ratio polynomials independently to allow
// vectorization without changing the rounding of either branch.
// Only the ratio branch consumes exp(-2a), with input in [-20, 0].
#[inline]
fn capped_relu_sq(x: f32, limit: f32, inv: f32) -> f32 {
    let a = f64::from((x * inv).max(0.));
    let z = a * a;
    let mut p = -1382. / 155925.;
    for c in [62. / 2835., -17. / 315., 2. / 15., -1. / 3., 1.] {
        p = c + z * p;
    }
    let t = -2. * a.min(10.);
    // t <= 0, so truncation implements exp64's nearest integer
    // with ties away from zero. n is in [-29, 0].
    let n = (t * std::f64::consts::LOG2_E - 0.5).trunc();
    let r = t - n * std::f64::consts::LN_2;
    let e = exp_poly(r) * f64::from_bits(((1023. + n) as u64) << 52);
    let capped = if a <= 0.0625 {
        a * p
    } else if a > 10. {
        1.
    } else {
        (1. - e) / (1. + e)
    };
    let y = (capped as f32 * limit).max(0.);
    y * y
}

pub(crate) fn ggml_act(x: &mut [f32], limit: f32) -> Result<()> {
    if x.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite feed-forward output".into());
    }
    if limit > 0. {
        let inv = 1. / limit;
        for v in x {
            *v = capped_relu_sq(*v, limit, inv);
        }
    } else {
        for v in x {
            let y = v.max(0.);
            *v = y * y;
        }
    }
    Ok(())
}
pub(crate) fn rms_norm(x: &mut [f32], w: &[f32], eps: f64) {
    let sum = x.iter().fold(0., |a, &v| a + f64::from(v) * f64::from(v));
    let s = 1. / (sum / x.len() as f64 + eps).sqrt();
    for (v, &k) in x.iter_mut().zip(w) {
        *v = (f64::from(*v) * s * f64::from(k)) as f32;
    }
}
pub(crate) fn layer_norm(x: &mut [f32], w: &[f32], b: &[f32], eps: f64) {
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / x.len() as f64;
    let var = x.iter().fold(0., |a, &v| {
        let z = f64::from(v) - mean;
        a + z * z
    });
    let s = 1. / (var / x.len() as f64 + eps).sqrt();
    for ((v, &k), &bias) in x.iter_mut().zip(w).zip(b) {
        *v = ((f64::from(*v) - mean) * s * f64::from(k) + f64::from(bias)) as f32;
    }
}
pub(crate) fn act(x: &mut [f32], limit: f32) -> Result<()> {
    let c = f64::from(limit);
    for v in x {
        if !v.is_finite() {
            return Err("nonfinite feed-forward output".into());
        }
        let y = (c * (f64::from(*v) / c).tanh()).max(0.) as f32;
        *v = y * y;
    }
    Ok(())
}
pub(crate) fn read(x: &[f32], d: &Config, w: &Weights, mix: &str, norm: &str) -> Result<Vec<f32>> {
    let weights = w.values(mix)?;
    if w.ggml {
        return ggml_readout(x, weights, w.values(norm)?, d.rms_eps);
    }
    let mut y: Vec<f32> = x
        .chunks_exact(d.streams)
        .map(|s| dot(s, weights) as f32)
        .collect();
    for row in y.chunks_exact_mut(d.width) {
        rms_norm(row, w.values(norm)?, d.rms_eps as f64)
    }
    Ok(y)
}
fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0., |s, (&x, &y)| s + f64::from(x) * f64::from(y))
}
pub(crate) fn write(x: &mut [f32], w: &Weights, mix: &str, update: &str, y: &[f32]) -> Result<()> {
    let m = w.values(mix)?;
    let bf16 = w.ggml && w.get(mix)?.kind() == crate::weights::DType::BF16;
    let scales = w.values(update)?;
    let mut temp = vec![0.; scales.len()];
    if x.len() != y.len() * temp.len() {
        return Err("residual shape mismatch".into());
    }
    for (streams, &value) in x.chunks_exact_mut(scales.len()).zip(y) {
        for ((next, &scale), row) in temp
            .iter_mut()
            .zip(scales)
            .zip(m.chunks_exact(scales.len()))
        {
            *next = if bf16 {
                // In the GGML graph both operands of a BF16 mix are BF16.
                // Three products use the scalar tail's binary64 accumulator.
                let s = row
                    .iter()
                    .zip(streams.iter())
                    .map(|(&a, &b)| f64::from(a * crate::weights::round_bf16(b)))
                    .sum::<f64>();
                s as f32 + scale * value
            } else if w.ggml {
                streams_dot(row, streams) + scale * value
            } else {
                let mut s = f64::from(scale) * f64::from(value);
                for (&a, &b) in row.iter().zip(streams.iter()) {
                    s += f64::from(a) * f64::from(b);
                }
                s as f32
            };
            if !next.is_finite() {
                return Err("nonfinite residual".into());
            }
        }
        streams.copy_from_slice(&temp);
    }
    Ok(())
}

/// Final native head uses a double intermediate, unlike a block read.
pub fn readout(x: &[f32], read: &[f32], norm: &[f32], eps: f32) -> Result<Vec<f32>> {
    let stride = read
        .len()
        .checked_mul(norm.len())
        .ok_or("readout size overflow")?;
    if stride == 0
        || x.is_empty()
        || !x.len().is_multiple_of(stride)
        || !eps.is_finite()
        || eps <= 0.
    {
        return Err("invalid readout shape".into());
    }
    let mut y = Vec::with_capacity(x.len() / read.len());
    for row in x.chunks_exact(stride) {
        let hidden: Vec<_> = row.chunks_exact(read.len()).map(|s| dot(s, read)).collect();
        let scale = 1.
            / (hidden.iter().map(|v| v * v).sum::<f64>() / norm.len() as f64 + f64::from(eps))
                .sqrt();
        y.extend(
            hidden
                .iter()
                .zip(norm)
                .map(|(&v, &n)| (v * scale * f64::from(n)) as f32),
        );
    }
    if !y.iter().all(|v| v.is_finite()) {
        return Err("nonfinite readout".into());
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggml_nonlinearities_match_pinned_scalar_and_avx2_paths() {
        // Generated with b13735 vec.h ggml_v_silu and runtime/wan/cpu-math.h,
        // MSVC x64 /arch:AVX2 /fp:precise, using synthetic inputs.
        let x = [-134., -88., -2.4, -0.00002, 0., 0.13, 1.2, 21.];
        assert_eq!(
            x.map(ggml_silu).map(f32::to_bits),
            [
                0x80000000, 0x83354ddc, 0xbe4c67bb, 0xb727c53e, 0, 0x3d8dc2b9, 0x3f6c1740,
                0x41a80000,
            ]
        );
        assert_eq!(
            x.map(ggml_exp).map(f32::to_bits),
            [
                0, 0x0041edc4, 0x3db9ca54, 0x3f7ffeb0, 0x3f800000, 0x3f91c521, 0x40547ccc,
                0x4e9d3710,
            ]
        );
        assert_eq!(
            x.map(ggml_softplus).map(f32::to_bits),
            [
                0, 0x0041edc4, 0x3db1d726, 0x3f317170, 0x3f317218, 0x3f42a048, 0x3fbb4cd7,
                0x41a80000,
            ]
        );
        let mut y = x;
        ggml_act(&mut y, 16.).unwrap();
        assert_eq!(
            y.map(f32::to_bits),
            [0, 0, 0, 0, 0, 0x3c8a704e, 0x3fb7a18a, 0x433f8116]
        );
        assert!(ggml_act(&mut [f32::NAN], 16.).is_err());
    }

    #[test]
    fn ggml_readout_rounds_streams_before_each_rows_rms() {
        let x = [1e8, 1., -1e8, 1.25, -2.03, 0.5, 0.12, -0.2, -0.41];
        let r = [1.; 3];
        let w = [-1., 1.1, 0.45];
        let y = ggml_readout(&x.repeat(2), &r, &w, 1e-5).unwrap();
        for row in y.as_chunks::<3>().0 {
            assert_eq!(row.map(f32::to_bits), [0x80000000, 0xbf71fa66, 0xbf2d3bff]);
        }
        assert_ne!(readout(&x, &r, &w, 1e-5).unwrap()[0], y[0]);
        assert!(ggml_readout(&x[1..], &r, &w, 1e-5).is_err());
        assert!(ggml_readout(&x, &[], &w, 1e-5).is_err());
        assert!(ggml_readout(&x, &r, &w, f32::NAN).is_err());
        assert!(ggml_readout(&[f32::NAN; 9], &r, &w, 1e-5).is_err());
    }
}
