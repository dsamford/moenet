//! Compare blocks of Nano on a GPU with the CPU reference, without another
//! program and without a second GPU. Made-up activations, always the same.
//!
//! block_check reference MODEL FIRST END ROWS NEW_INPUT NEW_RESULT
//! block_check judge INPUT RESULT GPU_RESULT
//!
//! In between, `moenet-gpu run PLAN NEW_GPU_RESULT` computes the same blocks
//! from the same input. The limits are those of the controller's self-test.
use moenet_reference::{
    gguf::Gguf,
    load::{load_segment, Limits},
    Family,
};
use std::{error::Error, fs, path::Path, process::ExitCode};
type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// One row of Nano's activations: width times streams.
const ROW: usize = 3072 * 3;
const WORST: f64 = 0.03;
const MIDDLE: f64 = 0.008;

fn inputs(rows: usize) -> Vec<f32> {
    let mut noise = 0x6d6f_656e_6574u64;
    let mut next = || {
        noise ^= noise << 13;
        noise ^= noise >> 7;
        noise ^= noise << 17;
        (noise >> 40) as f32 / (1 << 24) as f32
    };
    (0..rows * ROW)
        .map(|_| (0..12).map(|_| next()).sum::<f32>() - 6.)
        .collect()
}
fn write(path: &str, x: &[f32]) -> Result<()> {
    let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    Ok(fs::write(path, bytes)?)
}
fn read(path: &str) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    if bytes.is_empty() || !bytes.len().is_multiple_of(4 * ROW) {
        return Err(format!("{path} has no whole rows").into());
    }
    let values = bytes.chunks_exact(4);
    Ok(values
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}
fn length(a: &[f32], b: &[f32]) -> f64 {
    let pairs = a.iter().zip(b);
    pairs
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn main() -> Result<ExitCode> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        ["reference", model, first, end, rows, input, result] => {
            let blocks = first.parse()?..end.parse()?;
            let x = inputs(rows.parse()?);
            let limits = Limits {
                capacity: 4096,
                max_rows: 4,
                max_rollback: 0,
                max_bytes: 3 << 30,
            };
            let mut shard = [Gguf::open(Path::new(model))?];
            let mut s = load_segment(Family::Nano, &mut shard, blocks, limits)?;
            let mut y = Vec::with_capacity(x.len());
            for x in x.chunks(4 * ROW) {
                y.extend(s.decode(s.end(), x)?);
            }
            write(input, &x)?;
            write(result, &y)?;
        }
        ["judge", input, result, gpu] => {
            let (x, y, z) = (read(input)?, read(result)?, read(gpu)?);
            if x.len() != y.len() || y.len() != z.len() {
                return Err("the files have different lengths".into());
            }
            // The error of a row, as a share of the change that the blocks make.
            let rows = x.chunks(ROW).zip(y.chunks(ROW)).zip(z.chunks(ROW));
            let mut all: Vec<f64> = rows
                .map(|((x, y), z)| length(y, z) / length(y, x))
                .collect();
            all.sort_by(f64::total_cmp);
            let (middle, worst) = (all[all.len() / 2], all[all.len() - 1]);
            // Not a number is never fine.
            let good = middle <= MIDDLE && worst <= WORST;
            println!(
                "{} rows, middle {middle:.2e} of {MIDDLE}, worst {worst:.2e} of {WORST}: {}",
                all.len(),
                if good { "passed" } else { "FAILED" }
            );
            if !good {
                return Ok(ExitCode::FAILURE);
            }
        }
        _ => return Err("block_check reference MODEL FIRST END ROWS NEW_INPUT NEW_RESULT, or judge INPUT RESULT GPU_RESULT".into()),
    }
    Ok(ExitCode::SUCCESS)
}
