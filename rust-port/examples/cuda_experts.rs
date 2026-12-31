//! Resident expert-pair comparison with tests/native/cuda_experts.cu.
//! Binary layout and measurement boundaries are in tests/native/CUDA.md.
use moenet_reference::{
    cuda::{Cuda, Kernel},
    execution::{loopback, Executor},
    expert_wire::{Job, Profile, Session},
    weights::{row_bytes, DType},
    Family, Result,
};
use std::{
    ffi::OsString,
    fs::File,
    io::{BufWriter, Read, Write},
    sync::Arc,
    time::Instant,
};

const USAGE: &str = "cuda_experts fixture FAMILY ROWS USED EXPERTS FILE [TYPE] | cuda_experts FAMILY MODE ROWS USED EXPERTS WARM_RUNS FILE OUTPUT [DEVICE [TYPE]] (TYPE=mxfp4|q8_0|f16)";

fn number(s: &OsString, low: usize, high: usize) -> Result<usize> {
    s.to_str()
        .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse().ok())
        .filter(|n| (low..=high).contains(n))
        .ok_or_else(|| "invalid numeric argument".into())
}

struct Shape {
    family: Family,
    dtype: DType,
    rows: usize,
    used: usize,
    experts: usize,
    latent: usize,
    matrix: usize,
}

fn io<T>(r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| format!("fixture I/O failed ({})", e.kind()))
}

struct Batch {
    pairs: Vec<(Vec<u8>, Vec<u8>)>,
    jobs: Vec<Job>,
    latent: Vec<f32>,
}

impl Shape {
    fn new(
        family: &OsString,
        rows: &OsString,
        used: &OsString,
        experts: &OsString,
        kind: &[OsString],
    ) -> Result<Self> {
        let family = match family.to_str() {
            Some("nano") => Family::Nano,
            Some("flash") => Family::Flash,
            _ => return Err(USAGE.into()),
        };
        let dtype = match kind {
            [] => DType::MxFp4,
            [s] if s == "mxfp4" => DType::MxFp4,
            [s] if s == "q8_0" => DType::Q8_0,
            [s] if s == "f16" => DType::F16,
            _ => return Err(USAGE.into()),
        };
        let used = number(used, 1, 10)?;
        let d = family.config();
        Ok(Self {
            family,
            dtype,
            rows: number(rows, 1, 16)?,
            used,
            experts: number(experts, used, 512)?,
            latent: d.latent,
            matrix: row_bytes(dtype, d.latent)? * d.expert_width,
        })
    }

    fn generate(&self, path: &OsString) -> Result<()> {
        let mut out = BufWriter::new(io(File::create_new(path))?);
        // Shape-independent prefix per family and type. Preserve the
        // original MXFP4 byte stream for comparison with earlier runs.
        let mut state = 0x6a09_e667_u32 ^ self.latent as u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut matrix = vec![0u8; self.matrix];
        for _ in 0..2 * self.experts {
            match self.dtype {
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
                DType::F16 => {
                    for b in matrix.chunks_exact_mut(2) {
                        let bits = 0x1c00 + (next() as u16 & 0x8fff);
                        b.copy_from_slice(&bits.to_le_bytes());
                    }
                    // Only one edge vector per matrix to keep the rest
                    // of the weights in the usual small-magnitude range.
                    let edge = [0x7bffu16, 0xfbff, 1, 0x8001, 0x03ff, 0x83ff, 0, 0x8000];
                    for (b, bits) in matrix.chunks_exact_mut(2).zip(edge) {
                        b.copy_from_slice(&bits.to_le_bytes());
                    }
                }
                _ => unreachable!(),
            }
            io(out.write_all(&matrix))?;
        }
        for row in 0..self.rows {
            let gain = [1., 0.25, 2., 0.5][row % 4];
            for _ in 0..self.latent {
                let x = (next() as i16 as f32) * (gain / 32768.);
                io(out.write_all(&x.to_le_bytes()))?;
            }
        }
        // Rotate IDs per row. Equal bank size and fan-out exercise
        // shared reads with different output slots for the same expert.
        for row in 0..self.rows {
            for slot in 0..self.used {
                let id = ((row + slot) % self.experts) as u32;
                io(out.write_all(&id.to_le_bytes()))?;
            }
        }
        io(out.flush())
    }

    fn read(&self, path: &OsString) -> Result<Batch> {
        let mut file = io(File::open(path))?;
        let length = 2 * self.matrix as u64 * self.experts as u64
            + 4 * (self.rows * (self.latent + self.used)) as u64;
        if io(file.metadata())?.len() != length {
            return Err("wrong fixture length".into());
        }
        let mut pairs = Vec::with_capacity(self.experts);
        for _ in 0..self.experts {
            let mut up = vec![0; self.matrix];
            let mut down = vec![0; self.matrix];
            io(file.read_exact(&mut up))?;
            io(file.read_exact(&mut down))?;
            pairs.push((up, down));
        }
        let mut tail = vec![0; 4 * self.rows * (self.latent + self.used)];
        io(file.read_exact(&mut tail))?;
        let (x, ids) = tail.split_at(4 * self.rows * self.latent);
        let latent: Vec<_> = x
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        if !latent.iter().all(|v| v.is_finite()) {
            return Err("nonfinite latent".into());
        }
        let mut jobs = Vec::with_capacity(self.rows * self.used);
        for (row, list) in ids.chunks_exact(4 * self.used).enumerate() {
            let mut seen = [false; 512];
            for b in list.chunks_exact(4) {
                let id = u32::from_le_bytes(b.try_into().unwrap());
                if id as usize >= self.experts || std::mem::replace(&mut seen[id as usize], true) {
                    return Err("bad expert assignment".into());
                }
                jobs.push(Job { row, id });
            }
        }
        Ok(Batch {
            pairs,
            latent,
            jobs,
        })
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if let [cmd, f, r, k, n, path, kind @ ..] = args.as_slice() {
        if cmd == "fixture" {
            return Shape::new(f, r, k, n, kind)?.generate(path);
        }
    }
    let [family, mode, r, k, n, runs, path, output, device @ ..] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let repeats = number(runs, 1, 100000)?;
    let (ordinal, kind) = match device.split_first() {
        None => (0, device),
        Some((s, kind)) => (number(s, 0, 65535)? as u32, kind),
    };
    let shape = Shape::new(family, r, k, n, kind)?;
    let (wire, profile) = match mode.to_str() {
        Some("matrix" | "direct") => (false, Profile::Cuda),
        Some("wire") => (true, Profile::Cuda),
        Some("ggml") => (false, Profile::Ggml),
        Some("wire-ggml") => (true, Profile::Ggml),
        Some("cpu") => (false, Profile::Cpu),
        Some("wire-cpu") => (true, Profile::Cpu),
        _ => return Err(USAGE.into()),
    };
    if shape.dtype != DType::MxFp4 && profile != Profile::Cuda {
        return Err("q8_0 and f16 fixtures require matrix or wire mode".into());
    }
    let Batch {
        pairs,
        jobs,
        latent,
    } = shape.read(path)?;
    let block = shape.family.routed()[0];
    let session = Session {
        family: shape.family,
        profile,
        epoch: 1,
        digest: match shape.dtype {
            DType::MxFp4 => [42; 32],
            DType::Q8_0 => [43; 32],
            DType::F16 => [44; 32],
            _ => unreachable!(),
        },
    };
    let start = Instant::now();
    let kernel = match mode.to_str() {
        Some("matrix") => Kernel::Grouped,
        Some("direct") => Kernel::Direct,
        _ => Kernel::Auto,
    };
    let gpu = Arc::new(Cuda::fixture_with_kernel(
        session,
        ordinal,
        block,
        pairs,
        shape.dtype,
        kernel,
    )?);
    let exec: Arc<dyn Executor> = if wire {
        loopback(gpu.clone())?
    } else {
        gpu.clone()
    };
    let load = start.elapsed().as_nanos();
    let (major, minor) = gpu.capability()?;
    eprintln!("kernel,sm_{major}{minor},{:?}", gpu.kernel()?);
    let run = || -> Result<_> {
        let start = Instant::now();
        let result = exec.execute(block, &jobs, &latent)?;
        Ok((result, start.elapsed().as_nanos()))
    };
    let (first, first_ns) = run()?;
    if first.len() != jobs.len() * shape.latent || !first.iter().all(|v| v.is_finite()) {
        return Err("invalid expert output".into());
    }
    let mut timings = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let (again, ns) = run()?;
        if again.len() != first.len()
            || !first
                .iter()
                .zip(again)
                .all(|(&a, b)| a.to_bits() == b.to_bits())
        {
            return Err("warm replay changed bits".into());
        }
        timings.push(ns);
    }
    eprintln!(
        "{:?} {:?} {:?} rows={} used={} experts={} device={} {:?}",
        shape.family,
        mode,
        shape.dtype,
        shape.rows,
        shape.used,
        shape.experts,
        ordinal,
        gpu.stats()?
    );
    let mut out = BufWriter::new(io(File::create_new(output))?);
    for value in first {
        io(out.write_all(&value.to_le_bytes()))?;
    }
    io(out.flush())?;
    println!("load_ns,{load}\nfirst_ns,{first_ns}");
    for (i, ns) in timings.into_iter().enumerate() {
        println!("warm_ns,{i},{ns}");
    }
    Ok(())
}
