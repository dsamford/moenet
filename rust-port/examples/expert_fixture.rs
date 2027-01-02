//! Writes the input of one pinned expert product, without a GPU or its driver:
//! expert_fixture nano|flash mxfp4|q8_0|f16 ROWS USED EXPERTS NEW_FILE
//! The bytes are those of `cuda_experts fixture`. `moenet-gpu check` compares
//! their SHA-256 with tests/native/vectors.json before it uses them.
//! expert_fixture judge nano|flash mxfp4|q8_0|f16 ROWS USED EXPERTS PRODUCTS_FILE
//! Compares the products of any GPU with the processor. Makers round `exp2`
//! differently, so the bytes of mxfp4 differ between them.
use moenet_reference::{
    weights::{row_bytes, DType, Weight},
    Family,
};
use std::{fs::File, io::Write};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut args: Vec<_> = args.iter().map(String::as_str).collect();
    let judged = args.first() == Some(&"judge");
    if judged {
        args.remove(0);
    }
    let [family, dtype, rows, used, experts, file] = args[..] else {
        return Err("expert_fixture [judge] FAMILY TYPE ROWS USED EXPERTS FILE".into());
    };
    let family = match family {
        "nano" => Family::Nano,
        "flash" => Family::Flash,
        _ => return Err("unknown family".into()),
    };
    let dtype = match dtype {
        "mxfp4" => DType::MxFp4,
        "q8_0" => DType::Q8_0,
        "f16" => DType::F16,
        _ => return Err("unknown type".into()),
    };
    let (rows, used, experts): (usize, usize, usize) =
        (rows.parse()?, used.parse()?, experts.parse()?);
    if !(1..=16).contains(&rows) || !(1..=10).contains(&used) || !(used..=512).contains(&experts) {
        return Err("numbers out of range".into());
    }
    let d = family.config();
    let mut out = Vec::new();
    let mut state = 0x6a09_e667_u32 ^ d.latent as u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut matrix = vec![0u8; row_bytes(dtype, d.latent)? * d.expert_width];
    for _ in 0..2 * experts {
        match dtype {
            DType::MxFp4 => {
                for b in matrix.chunks_exact_mut(17) {
                    b[0] = 117 + (next() % 8) as u8;
                    for codes in b[1..].chunks_exact_mut(4) {
                        codes.copy_from_slice(&next().to_le_bytes());
                    }
                }
            }
            DType::Q8_0 => {
                for b in matrix.chunks_exact_mut(34) {
                    let scale = 0x0800 + (next() % 0xc00) as u16;
                    b[..2].copy_from_slice(&scale.to_le_bytes());
                    for codes in b[2..].chunks_exact_mut(4) {
                        codes.copy_from_slice(&next().to_le_bytes());
                    }
                }
                matrix[2..4].copy_from_slice(&[0x80, 0x7f]);
                matrix[34..36].copy_from_slice(&1u16.to_le_bytes());
            }
            _ => {
                for b in matrix.chunks_exact_mut(2) {
                    let bits = 0x1c00 + (next() as u16 & 0x8fff);
                    b.copy_from_slice(&bits.to_le_bytes());
                }
                let edge = [0x7bffu16, 0xfbff, 1, 0x8001, 0x03ff, 0x83ff, 0, 0x8000];
                for (b, bits) in matrix.chunks_exact_mut(2).zip(edge) {
                    b.copy_from_slice(&bits.to_le_bytes());
                }
            }
        }
        out.write_all(&matrix)?;
    }
    for row in 0..rows {
        let gain = [1., 0.25, 2., 0.5][row % 4];
        for _ in 0..d.latent {
            let x = (next() as i16 as f32) * (gain / 32768.);
            out.write_all(&x.to_le_bytes())?;
        }
    }
    for row in 0..rows {
        for slot in 0..used {
            out.write_all(&(((row + slot) % experts) as u32).to_le_bytes())?;
        }
    }
    if !judged {
        return Ok(File::create_new(file)?.write_all(&out)?);
    }
    let size = matrix.len();
    let (weights, inputs) = out.split_at(2 * experts * size);
    let inputs = floats(&inputs[..rows * d.latent * 4]);
    let actual = floats(&std::fs::read(file)?);
    if actual.len() != rows * used * d.latent {
        return Err("wrong number of products".into());
    }
    let product = |job: usize| -> Result<Vec<f32>> {
        let (row, expert) = (job / used, (job / used + job % used) % experts);
        let weight =
            |i: usize, k, n| Weight::new(dtype, k, n, 1, weights[i * size..][..size].into());
        let x = &inputs[row * d.latent..][..d.latent];
        let mut x = weight(2 * expert, d.latent, d.expert_width)?.linear(x, 0, false)?;
        for v in &mut x {
            *v = (16. * (f64::from(*v) / 16.).tanh()).max(0.).powi(2) as f32;
        }
        Ok(weight(2 * expert + 1, d.expert_width, d.latent)?.linear(&x, 0, false)?)
    };
    let (mut worst, mut largest, mut edges) = (0f64, 0f64, 0);
    for (job, actual) in actual.chunks_exact(d.latent).enumerate() {
        let expected = product(job)?;
        let (mut error, mut norm) = (0., 0.);
        for (&x, &y) in actual.iter().zip(&expected) {
            error += (f64::from(x) - f64::from(y)).powi(2);
            norm += f64::from(y).powi(2);
            largest = largest.max((f64::from(x) - f64::from(y)).abs());
        }
        let error = (error / norm).sqrt();
        // Also true for NaN.
        if error.is_nan() || error > EDGE {
            return Err(
                format!("product {job}: relative error {error:.2e}, limit {EDGE:e}").into(),
            );
        }
        edges += usize::from(error > LIMIT);
        worst = worst.max(error);
    }
    println!("worst relative error {worst:.2e}, largest difference {largest:.2e}, {edges} of {} products above {LIMIT:e}", rows * used);
    if edges > EDGES {
        return Err(format!("more than {EDGES} products above {LIMIT:e}").into());
    }
    Ok(())
}

/// Relative error of one product that only comes from rounding sums.
const LIMIT: f64 = 1e-5;
/// A value on the edge between two 8-bit steps may take the other one, as the
/// GPUs approximate `tanh`. An RTX 4090 and an R9700 had up to 3 such products
/// in one file, with up to 7e-4.
const EDGE: f64 = 1e-3;
const EDGES: usize = 4;

fn floats(bytes: &[u8]) -> Vec<f32> {
    let value = |b: &[u8]| f32::from_le_bytes(b.try_into().unwrap());
    bytes.chunks_exact(4).map(value).collect()
}
