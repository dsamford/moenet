//! Writes the input of one pinned expert product, without a GPU or its driver:
//! expert_fixture nano|flash mxfp4|q8_0|f16 ROWS USED EXPERTS NEW_FILE
//! The bytes are those of `cuda_experts fixture`. `moenet-gpu check` compares
//! their SHA-256 with tests/native/vectors.json before it uses them.
use moenet_reference::{
    weights::{row_bytes, DType},
    Family,
};
use std::{
    fs::File,
    io::{BufWriter, Write},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    let [family, dtype, rows, used, experts, file] = args[..] else {
        return Err("expert_fixture FAMILY TYPE ROWS USED EXPERTS NEW_FILE".into());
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
    let mut out = BufWriter::new(File::create_new(file)?);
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
    Ok(out.flush()?)
}
