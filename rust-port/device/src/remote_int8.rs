//! INT8 bodies for Nano DFlash2 taps and three-stream residual links.
//! Wire order is row, stream, column, with all signed code bytes before
//! all little-endian binary32 scales. Local residuals interleave streams.
use super::{Family, Result, FLASH_WIDTH, WIDTH};

const BLOCK: usize = 32;
const fn row_bytes(width: usize) -> usize {
    width + 4 * (width / BLOCK)
}

fn rows(len: usize, stride: usize) -> Result<usize> {
    let n = len / stride;
    if !len.is_multiple_of(stride) || !(1..=16).contains(&n) {
        return Err("invalid INT8 body length".into());
    }
    Ok(n)
}

pub(super) fn encode(x: &[f32]) -> Result<Vec<u8>> {
    encode_streams::<WIDTH, 1>(x)
}

pub(super) fn decode(bytes: &[u8]) -> Result<Vec<f32>> {
    decode_streams::<WIDTH, 1>(bytes)
}

pub(super) fn encode_residual(family: Family, x: &[f32]) -> Result<Vec<u8>> {
    match family {
        Family::Nano => encode_streams::<WIDTH, 3>(x),
        Family::Flash => encode_streams::<FLASH_WIDTH, 3>(x),
    }
}

pub(super) fn decode_residual(family: Family, bytes: &[u8]) -> Result<Vec<f32>> {
    match family {
        Family::Nano => decode_streams::<WIDTH, 3>(bytes),
        Family::Flash => decode_streams::<FLASH_WIDTH, 3>(bytes),
    }
}

// First local index of a wire block. Subsequent lanes advance by STREAMS.
fn block_start<const W: usize, const STREAMS: usize>(k: usize) -> usize {
    let first = k * BLOCK;
    let row = first / (W * STREAMS);
    let stream = first / W % STREAMS;
    let col = first % W;
    (row * W + col) * STREAMS + stream
}

/// Adding it to a small number leaves that number, rounded to an integer with
/// ties to even, in the low bits. `round_ties_even` gives the same, but is a
/// function call for each value on x86 processors without SSE4.1.
const ROUND: f32 = 12_582_912.0;

fn encode_streams<const W: usize, const STREAMS: usize>(x: &[f32]) -> Result<Vec<u8>> {
    let n = rows(x.len(), W * STREAMS)?;
    let mut body = vec![0; n * row_bytes(W) * STREAMS];
    let (codes, scales) = body.split_at_mut(x.len());
    for (k, (out, scale_bytes)) in codes
        .as_chunks_mut::<BLOCK>()
        .0
        .iter_mut()
        .zip(scales.as_chunks_mut::<4>().0)
        .enumerate()
    {
        let base = block_start::<W, STREAMS>(k);
        let lanes = &x[base..][..(BLOCK - 1) * STREAMS + 1];
        let values: [f32; BLOCK] = std::array::from_fn(|lane| lanes[lane * STREAMS]);
        // Positive floats and their bits have the same order.
        let peak = values
            .iter()
            .fold(0, |m, v| m.max((v.to_bits() & 0x7fff_ffff) as i32));
        let peak = f32::from_bits(peak as u32);
        if !peak.is_finite() {
            return Err("nonfinite INT8 input".into());
        }
        let scale = peak / 127.0;
        if !(scale * 127.0).is_finite() {
            return Err("INT8 reconstruction overflow".into());
        }
        if scale < f32::MIN_POSITIVE {
            // Preserve the initialized positive zero scale and zero codes.
            continue;
        }
        *scale_bytes = scale.to_le_bytes();
        // The wire codec rounds the binary32 quotient before rounding
        // to an integer. Multiplication by a rounded reciprocal differs.
        *out = values.map(|v| (v / scale + ROUND).to_bits() as u8);
    }
    Ok(body)
}

fn decode_streams<const W: usize, const STREAMS: usize>(bytes: &[u8]) -> Result<Vec<f32>> {
    let count = rows(bytes.len(), row_bytes(W) * STREAMS)? * W * STREAMS;
    let (codes, scales) = bytes.split_at(count);
    let mut out = vec![0.0; count];
    for (k, (block, scale_bytes)) in codes
        .as_chunks::<BLOCK>()
        .0
        .iter()
        .zip(scales.as_chunks::<4>().0)
        .enumerate()
    {
        let base = block_start::<W, STREAMS>(k);
        let scale = f32::from_le_bytes(*scale_bytes);
        if scale.is_sign_negative() || scale.is_subnormal() || !(scale * 127.0).is_finite() {
            return Err("invalid INT8 scale".into());
        }
        let lowest = block.iter().fold(false, |bad, &b| bad | (b == 128));
        let any = block.iter().fold(0, |all, &b| all | b);
        if lowest || (scale == 0.0 && any != 0) {
            return Err("invalid INT8 code".into());
        }
        let values = block.map(|b| f32::from(b as i8) * scale);
        let lanes = &mut out[base..][..(BLOCK - 1) * STREAMS + 1];
        for (lane, v) in values.into_iter().enumerate() {
            lanes[lane * STREAMS] = v;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    const ROW_BYTES: usize = row_bytes(WIDTH);

    /// The plain form of the codec, one value at a time.
    mod plain {
        use super::super::*;
        pub fn encode_streams<const W: usize, const STREAMS: usize>(x: &[f32]) -> Result<Vec<u8>> {
            let n = rows(x.len(), W * STREAMS)?;
            let mut body = vec![0; n * row_bytes(W) * STREAMS];
            let (codes, scales) = body.split_at_mut(x.len());
            for (k, (out, scale_bytes)) in codes
                .chunks_exact_mut(BLOCK)
                .zip(scales.chunks_exact_mut(4))
                .enumerate()
            {
                let base = block_start::<W, STREAMS>(k);
                let mut peak = 0.0f32;
                for lane in 0..BLOCK {
                    let value = x[base + lane * STREAMS];
                    if !value.is_finite() {
                        return Err("nonfinite INT8 input".into());
                    }
                    peak = peak.max(value.abs());
                }
                let scale = peak / 127.0;
                if !(scale * 127.0).is_finite() {
                    return Err("INT8 reconstruction overflow".into());
                }
                if scale < f32::MIN_POSITIVE {
                    // Preserve the initialized positive zero scale and zero codes.
                    continue;
                }
                scale_bytes.copy_from_slice(&scale.to_le_bytes());
                for (lane, byte) in out.iter_mut().enumerate() {
                    // The wire codec rounds the binary32 quotient before rounding
                    // to an integer. Multiplication by a rounded reciprocal differs.
                    *byte = (x[base + lane * STREAMS] / scale).round_ties_even() as i8 as u8;
                }
            }
            Ok(body)
        }

        pub fn decode_streams<const W: usize, const STREAMS: usize>(
            bytes: &[u8],
        ) -> Result<Vec<f32>> {
            let count = rows(bytes.len(), row_bytes(W) * STREAMS)? * W * STREAMS;
            let (codes, scales) = bytes.split_at(count);
            let mut out = vec![0.0; count];
            for (k, (block, scale_bytes)) in codes
                .chunks_exact(BLOCK)
                .zip(scales.chunks_exact(4))
                .enumerate()
            {
                let base = block_start::<W, STREAMS>(k);
                let scale = f32::from_le_bytes(scale_bytes.try_into().unwrap());
                if scale.is_sign_negative() || scale.is_subnormal() || !(scale * 127.0).is_finite()
                {
                    return Err("invalid INT8 scale".into());
                }
                for (lane, &byte) in block.iter().enumerate() {
                    let code = byte as i8;
                    if code == i8::MIN || (scale == 0.0 && code != 0) {
                        return Err("invalid INT8 code".into());
                    }
                    out[base + lane * STREAMS] = f32::from(code) * scale;
                }
            }
            Ok(out)
        }
    }

    /// Values of all sizes, exact ties, zeros, and now and then a bad one.
    fn mixed(len: usize, seed: &mut u64) -> Vec<f32> {
        let mut next = || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed
        };
        let bad = next() % 8 == 0;
        let mut x = vec![0.0; len];
        for block in x.chunks_mut(96) {
            let kind = next() % 6;
            let size = 2f32.powi((next() % 250) as i32 - 125);
            for v in block {
                let r = next();
                let unit = (r >> 40) as f32 / (1 << 23) as f32 - 1.0;
                *v = match kind {
                    0 => 0.0,
                    1 => ((r >> 40) % 255) as f32 * 0.5 - 63.5,
                    2 => f32::from_bits((r >> 32) as u32 & 0x80ff_ffff),
                    _ => unit * size,
                };
            }
        }
        if bad {
            x[(next() % len as u64) as usize] = [f32::NAN, f32::INFINITY, f32::MAX][len % 3];
        }
        x
    }

    #[test]
    fn the_fast_codec_has_the_same_bits_as_the_plain_one() {
        fn check<const W: usize, const S: usize>(seed: &mut u64) {
            for n in [1, 2, 16] {
                let x = mixed(n * W * S, seed);
                let (a, b) = (
                    encode_streams::<W, S>(&x),
                    plain::encode_streams::<W, S>(&x),
                );
                assert_eq!(a, b);
                let Ok(mut wire) = a else { continue };
                // Damage a byte in every other round.
                if *seed & 1 == 0 {
                    let at = (*seed >> 8) as usize % wire.len();
                    wire[at] = (*seed >> 1) as u8;
                }
                let bits = |r: Result<Vec<f32>>| {
                    r.map(|x| x.into_iter().map(f32::to_bits).collect::<Vec<_>>())
                };
                let fast = bits(decode_streams::<W, S>(&wire));
                assert_eq!(fast, bits(plain::decode_streams::<W, S>(&wire)));
            }
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..40 {
            check::<WIDTH, 1>(&mut seed);
            check::<WIDTH, 3>(&mut seed);
            check::<FLASH_WIDTH, 3>(&mut seed);
        }
    }

    #[test]
    #[ignore = "a measurement, for a release build"]
    fn time_per_row() {
        let mut x = vec![0.0; 16 * 3 * FLASH_WIDTH];
        let mut v = 0.3f32;
        x.iter_mut().for_each(|x| {
            v = (v * 3.7 + 0.11).sin();
            *x = v;
        });
        let time = |name: &str, step: &dyn Fn() -> usize| {
            let (begin, mut n) = (std::time::Instant::now(), 0);
            (0..200).for_each(|_| n += std::hint::black_box(step()));
            let us = begin.elapsed().as_secs_f64() * 1e6 / (200. * 16.);
            println!("{name} {us:.1} us per Flash row, {n}");
        };
        let wire = encode_residual(Family::Flash, &x).unwrap();
        let f = || encode_residual(Family::Flash, &x).unwrap().len();
        time("encode", &f);
        let f = || plain::encode_streams::<FLASH_WIDTH, 3>(&x).unwrap().len();
        time("encode, plain", &f);
        let f = || decode_residual(Family::Flash, &wire).unwrap().len();
        time("decode", &f);
        let f = || {
            plain::decode_streams::<FLASH_WIDTH, 3>(&wire)
                .unwrap()
                .len()
        };
        time("decode, plain", &f);
    }

    #[test]
    fn flash_residual_planes_have_independent_scales_through_the_last_block() -> Result<()> {
        let mut x = vec![0.; 16 * 3 * FLASH_WIDTH];
        let mut expected = vec![0; 16 * 19008];
        for row in 0..16 {
            for stream in 0..3 {
                for col in [0, 31, 63, 3072, 5631] {
                    let scale = (1 << ((row + stream + col / BLOCK) % 7)) as f32;
                    let code: i8 = if col == 31 { -3 } else { 127 };
                    x[(row * FLASH_WIDTH + col) * 3 + stream] = scale * f32::from(code);
                    let pos = (row * 3 + stream) * FLASH_WIDTH + col;
                    expected[pos] = code as u8;
                    let at = x.len() + (pos / BLOCK) * 4;
                    expected[at..at + 4].copy_from_slice(&scale.to_le_bytes());
                }
            }
        }
        assert_eq!(encode_residual(Family::Flash, &x)?, expected);
        assert_eq!(decode_residual(Family::Flash, &expected)?, x);
        assert!(decode_residual(Family::Nano, &expected).is_err());
        expected[x.len() - 1] = 128;
        assert!(decode_residual(Family::Flash, &expected).is_err());
        Ok(())
    }

    #[test]
    fn residual_streams_transpose_within_each_row_and_keep_independent_scales() {
        let mut x = vec![0.0; 2 * 3 * WIDTH];
        let mut wire = vec![0; 2 * 3 * 3456];
        for (row, stream, col, code, scale) in [
            (0, 0, 0, 127i8, 1.0f32),
            (0, 1, 0, -127, 0.5),
            (0, 2, 31, 127, 2.0),
            (0, 2, 32, -127, 4.0),
            (1, 0, 0, -127, 0.25),
            (1, 1, 63, 127, 16.0),
            (1, 2, WIDTH - 1, -127, 8.0),
        ] {
            x[row * 3 * WIDTH + 3 * col + stream] = f32::from(code) * scale;
            let pos = (row * 3 + stream) * WIDTH + col;
            wire[pos] = code as u8;
            let offset = x.len() + 4 * (pos / 32);
            wire[offset..offset + 4].copy_from_slice(&scale.to_le_bytes());
        }
        assert_eq!(encode_residual(Family::Nano, &x).unwrap(), wire);
        assert_eq!(decode_residual(Family::Nano, &wire).unwrap(), x);
        assert!(encode_residual(Family::Nano, &x[..WIDTH]).is_err());
        assert!(decode_residual(Family::Nano, &wire[..3456]).is_err());
        assert!(encode_residual(Family::Nano, &vec![0.0; 17 * 3 * WIDTH]).is_err());
        assert!(decode_residual(Family::Nano, &vec![0; 17 * 3 * 3456]).is_err());
    }

    #[test]
    fn known_tail_bytes_round_ties_and_keep_scales_after_all_rows() {
        let mut x = vec![-0.0f32; WIDTH * 2];
        x[..8].copy_from_slice(&[127., -127., 0.5, -0.5, 1.5, -1.5, 2.5, -2.5]);
        x[32] = 1.;
        x[33] = f32::from_bits(0x3f30_60c1); // quotient rounds to 87.5, reciprocal gives 87
        x[WIDTH] = -63.5;
        x[WIDTH + 1] = 3.5;
        let mut wire = vec![0; 2 * 3456];
        wire[..8].copy_from_slice(&[127, 129, 0, 0, 2, 254, 2, 254]);
        wire[32..34].copy_from_slice(&[127, 88]);
        wire[WIDTH..WIDTH + 2].copy_from_slice(&[129, 7]);
        let scales = &mut wire[2 * WIDTH..];
        scales[..8].copy_from_slice(&[0, 0, 128, 63, 4, 2, 1, 60]);
        scales[384..388].copy_from_slice(&[0, 0, 0, 63]);
        assert_eq!(encode(&x).unwrap(), wire);
        let mut expected = vec![0.0f32; 2 * WIDTH];
        expected[..8].copy_from_slice(&[127., -127., 0., 0., 2., -2., 2., -2.]);
        expected[32] = 1.;
        expected[33] = f32::from_bits(0x3f31_62c6);
        expected[WIDTH..WIDTH + 2].copy_from_slice(&[-63.5, 3.5]);
        let actual = decode(&wire).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (i, (got, want)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "tap word {i}");
        }
    }

    #[test]
    fn smallest_normal_scale_and_last_block_of_sixteen_rows() {
        let mut x = vec![0.0f32; WIDTH * 16];
        let threshold = 127.0 * f32::MIN_POSITIVE;
        x[0] = f32::from_bits(threshold.to_bits() - 1);
        *x.last_mut().unwrap() = -threshold;
        let wire = encode(&x).unwrap();
        assert_eq!(wire.len(), 16 * 3456);
        assert!(wire[..x.len() - 1].iter().all(|&b| b == 0));
        assert_eq!(wire[x.len() - 1], 129);
        assert!(wire[x.len()..wire.len() - 4].iter().all(|&b| b == 0));
        assert_eq!(&wire[wire.len() - 4..], &[0, 0, 128, 0]);
        let decoded = decode(&wire).unwrap();
        assert_eq!(decoded[0].to_bits(), 0);
        assert_eq!(decoded.last().unwrap().to_bits(), (-threshold).to_bits());
    }

    #[test]
    fn reject_malformed_taps_before_exposing_values() {
        for n in [0, WIDTH - 1, WIDTH + 1, 17 * WIDTH] {
            assert!(encode(&vec![0.; n]).is_err());
        }
        for n in [0, ROW_BYTES - 1, ROW_BYTES + 1, 17 * ROW_BYTES] {
            assert!(decode(&vec![0; n]).is_err());
        }
        let mut x = vec![0.0; WIDTH];
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
            x[WIDTH - 1] = bad;
            assert!(encode(&x).is_err());
        }
        let mut body = vec![0; ROW_BYTES];
        for bad in [
            f32::NAN,
            f32::INFINITY,
            -1.,
            -0.,
            f32::from_bits(1),
            f32::MAX,
        ] {
            body[ROW_BYTES - 4..].copy_from_slice(&bad.to_le_bytes());
            assert!(decode(&body).is_err());
        }
        body[ROW_BYTES - 4..].copy_from_slice(&1.0f32.to_le_bytes());
        body[WIDTH - 1] = 128;
        assert!(decode(&body).is_err());
        body[ROW_BYTES - 4..].fill(0);
        body[WIDTH - 1] = 1;
        assert!(decode(&body).is_err());
    }
}
