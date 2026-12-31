//! Independent dense arithmetic probes, separate from the MXFP4 kernels.
//! No checkpoint, quantization scales, tensor cores or throughput claims.
use super::{param, Device, Handle, Image, Result};
use std::mem::size_of_val;
use std::ptr::null_mut;

const SHAPES: [(usize, usize); 4] = [(768, 4096), (4096, 768), (1536, 7168), (7168, 1536)];
const INPUTS: usize = 2;

#[derive(Clone, Copy, Debug)]
enum Precision {
    Int8,
    Fp16,
}

struct Case {
    kind: Precision,
    weights: Vec<u8>,
    inputs: Vec<u8>,
    expected: Vec<u32>,
}

// A deterministic stream with different successive rows, independent of
// platform RNG and thread ordering. Include specific boundary cases below.
fn samples() -> impl Iterator<Item = u16> {
    let mut state = 0x1938_a27du32;
    std::iter::from_fn(move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        Some(state as u16)
    })
}

fn int8(k: usize, n: usize) -> Case {
    let mut bytes = samples().map(|v| v as u8);
    let mut weights: Vec<_> = bytes.by_ref().take(n * k).collect();
    let mut inputs: Vec<_> = bytes.take(INPUTS * k).collect();
    inputs[..8].copy_from_slice(&[128, 127, 255, 0, 1, 129, 126, 2]);
    inputs[k..].fill(128);
    inputs[k] = 129; // -127
    weights[..2 * k].fill(128);
    weights[k] = 127;
    weights[2 * k..3 * k].fill(127);
    // Use scalar signed bytes and a wider accumulator than the GPU. Even
    // 7168 products of -128 * -128 fit in a signed 32-bit result.
    let mut expected = Vec::with_capacity(INPUTS * n);
    for x in inputs.chunks_exact(k) {
        for row in weights.chunks_exact(k) {
            let dot: i64 = row
                .iter()
                .zip(x)
                .map(|(&a, &b)| i64::from(a as i8) * i64::from(b as i8))
                .sum();
            expected.push(i32::try_from(dot).unwrap() as u32);
        }
    }
    // An odd sum above 2^24 for the larger K values catches a float detour.
    assert_eq!(expected[n + 1], (k as u32 - 1) * 16384 - 127 * 127);
    Case {
        kind: Precision::Int8,
        weights,
        inputs,
        expected,
    }
}

// Every finite binary16 converts exactly. For subnormals the unit is 2^-24.
fn widen(bits: u16) -> f32 {
    let e = u32::from((bits >> 10) & 31);
    let m = bits & 1023;
    let magnitude = if e == 0 {
        f32::from(m) / 16_777_216.
    } else {
        f32::from_bits(((e + 112) << 23) | (u32::from(m) << 13))
    };
    if bits & 0x8000 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

fn fp16(k: usize, n: usize) -> Case {
    let mut finite = samples().map(|v| if v & 0x7c00 == 0x7c00 { v ^ 0x0400 } else { v });
    let mut weights: Vec<_> = finite.by_ref().take(n * k).collect();
    let mut inputs: Vec<_> = finite.take(INPUTS * k).collect();
    inputs[..11].copy_from_slice(&[
        0x3c00, 0x0c00, 0x3c00, 1, 0x03ff, 0x8001, 0x8000, 0x7bff, 0xfbff, 0x0400, 0xbc00,
    ]);
    inputs[k..].fill(0xfbff);
    weights[..6 * k].fill(0);
    weights[..2].copy_from_slice(&[0x3c00, 0x0c00]); // 1 + half an ulp
    weights[k..k + 3].copy_from_slice(&[0x3c00, 0x1000, 1]); // 1 + 1.5 ulps
    weights[2 * k + 3] = 1;
    weights[3 * k + 5] = 1;
    weights[4 * k..4 * k + 4].copy_from_slice(&[0x7bff, 0, 0xfbff, 0x3c00]);
    weights[5 * k..5 * k + 3].copy_from_slice(&[0x3c00, 0x0c00, 0xbc00]);
    weights[6 * k..7 * k].fill(0x7bff);
    weights[7 * k..8 * k].fill(0xfbff);
    let mut expected = Vec::with_capacity(INPUTS * n);
    for x in inputs.chunks_exact(k) {
        let x: Vec<_> = x.iter().copied().map(widen).collect();
        for row in weights.chunks_exact(k) {
            // Binary16 products are exact in f32 (at most 22 significant
            // bits). Round each addition once in ascending column order.
            let mut sum = 0f32;
            for (&a, &b) in row.iter().zip(&x) {
                sum += widen(a) * b;
            }
            assert!(sum.is_finite());
            expected.push(sum.to_bits());
        }
    }
    assert_eq!(
        &expected[..6],
        &[
            0x3f80_0000,
            0x3f80_0002,
            0x2780_0000,
            0xa780_0000,
            0x3380_0000,
            0
        ]
    );
    Case {
        kind: Precision::Fp16,
        weights: weights.into_iter().flat_map(u16::to_le_bytes).collect(),
        inputs: inputs.into_iter().flat_map(u16::to_le_bytes).collect(),
        expected,
    }
}

struct Probe<'a> {
    device: &'a Device,
    int8: Handle,
    fp16: Handle,
}

impl<'a> Probe<'a> {
    fn load(device: &'a Device) -> Result<Self> {
        let ptx = Image::select(device.capability())?.probes()?;
        device.ctx.run(|api| {
            let (mut module, mut int8, mut fp16) = (null_mut(), null_mut(), null_mut());
            // SAFETY: only the fixed, embedded test module is admitted.
            // Its context owns the module for the lifetime of this probe.
            unsafe {
                api.check(
                    "load test PTX",
                    (api.load_module)(&mut module, ptx.as_ptr().cast()),
                )?;
                api.check(
                    "resolve INT8",
                    (api.function)(&mut int8, module, c"test_i8".as_ptr()),
                )?;
                api.check(
                    "resolve FP16",
                    (api.function)(&mut fp16, module, c"test_f16".as_ptr()),
                )?;
            }
            Ok(Self { device, int8, fp16 })
        })
    }

    fn check(&self, k: usize, n: usize, case: Case) -> Result<()> {
        assert!(SHAPES.contains(&(k, n)));
        let (function, width) = match case.kind {
            Precision::Int8 => (self.int8, 1),
            Precision::Fp16 => (self.fp16, 2),
        };
        let weight_bytes = k * n * width;
        let input_bytes = k * INPUTS * width;
        assert_eq!(case.weights.len(), weight_bytes);
        assert_eq!(case.inputs.len(), input_bytes);
        assert_eq!(case.expected.len(), INPUTS * n);
        let mut got = vec![0u32; INPUTS * n];
        let output_bytes = size_of_val(got.as_slice());
        let output_offset = weight_bytes + input_bytes;
        let mut memory = self.device.alloc(output_offset + output_bytes)?;
        memory.write(0, &case.weights)?;
        memory.write(weight_bytes, &case.inputs)?;
        // Poison missing writes with a value beyond either result bound.
        memory.write(output_offset, &vec![0x7f; output_bytes])?;
        let ctx = &self.device.ctx;
        let mut w = memory.address(ctx, 0, weight_bytes)?;
        let mut x = memory.address(ctx, weight_bytes, input_bytes)?;
        let mut y = memory.address(ctx, output_offset, output_bytes)?;
        let (mut cols, mut rows) = (k as u32, n as u32);
        ctx.run(|api| {
            let mut args = [
                param(&mut w),
                param(&mut x),
                param(&mut y),
                param(&mut cols),
                param(&mut rows),
            ];
            // SAFETY: fixed 3 x u64 + 2 x u32 ABI. Every admitted N is a
            // multiple of 128 and every K a multiple of four. Each output
            // thread reads K elements from its own aligned weight row and
            // input vector. All three regions are disjoint and remain live
            // under the context gate through the synchronous download.
            unsafe {
                api.check(
                    "precision probe",
                    (api.launch)(
                        function,
                        rows / 128,
                        INPUTS as u32,
                        1,
                        128,
                        1,
                        1,
                        0,
                        null_mut(),
                        args.as_mut_ptr(),
                        null_mut(),
                    ),
                )?;
                api.check("precision synchronize", (api.sync)())?;
                api.check(
                    "precision download",
                    (api.download)(got.as_mut_ptr().cast(), y, output_bytes),
                )?;
            }
            Ok(())
        })?;
        for (i, (actual, expected)) in got.iter().zip(&case.expected).enumerate() {
            assert_eq!(
                actual,
                expected,
                "{:?} K={k} N={n} input={} row={} actual={actual:08x} expected={expected:08x}",
                case.kind,
                i / n,
                i % n,
            );
        }
        eprintln!("{:?} K={k} N={n}: {} exact outputs", case.kind, got.len());
        Ok(())
    }
}

#[test]
#[ignore = "requires a native SM61+ CUDA device and available VRAM"]
fn native_int8_and_fp16() -> Result<()> {
    let ordinal = std::env::var("MOENET_CUDA_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .map_err(|_| "invalid MOENET_CUDA_DEVICE")?;
    let gpu = Device::open(ordinal)?;
    eprintln!("CUDA {ordinal} {} {:?}", gpu.name(), gpu.capability());
    let probe = Probe::load(&gpu)?;
    for (k, n) in SHAPES {
        probe.check(k, n, int8(k, n))?;
        probe.check(k, n, fp16(k, n))?;
    }
    Ok(())
}
