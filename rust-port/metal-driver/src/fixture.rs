//! CPU-side shape and dispatch control. No model math.
#[cfg(test)]
mod tests;
use std::{
    ffi::OsString,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    MxFp4,
    Q8,
    F16,
}
impl Dtype {
    pub fn block_bytes(self) -> usize {
        match self {
            Self::MxFp4 => 17,
            Self::Q8 => 34,
            Self::F16 => 64,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Matrix,
    Direct,
}

pub struct Case {
    pub k: usize,
    pub n: usize,
    pub rows: usize,
    pub used: usize,
    pub experts: usize,
    pub repeats: usize,
    pub dtype: Dtype,
    pub mode: Mode,
    input: PathBuf,
    pub output: PathBuf,
}

fn number(x: &OsString, low: usize, high: usize) -> Result<usize, String> {
    x.to_str()
        .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse().ok())
        .filter(|n| (low..=high).contains(n))
        .ok_or_else(|| super::USAGE.into())
}

impl Case {
    pub fn parse(args: &[OsString]) -> Result<Self, String> {
        let [family, mode, rows, used, experts, repeats, input, output, tail @ ..] = args else {
            return Err(super::USAGE.into());
        };
        let (k, n) = match family.to_str() {
            Some("nano") => (768, 4096),
            Some("flash") => (1536, 7168),
            _ => return Err(super::USAGE.into()),
        };
        let mode = match mode.to_str() {
            Some("matrix") => Mode::Matrix,
            Some("direct") => Mode::Direct,
            _ => return Err(super::USAGE.into()),
        };
        let dtype = match tail {
            [] => Dtype::MxFp4,
            [dev] if dev == "0" => Dtype::MxFp4,
            [dev, ty] if dev == "0" => match ty.to_str() {
                Some("mxfp4") => Dtype::MxFp4,
                Some("q8_0") => Dtype::Q8,
                Some("f16") => Dtype::F16,
                _ => return Err(super::USAGE.into()),
            },
            _ => return Err(super::USAGE.into()),
        };
        if input == output {
            return Err("need distinct input and output paths".into());
        }
        let rows = number(rows, 1, 16)?;
        let used = number(used, 1, 10)?;
        let experts = number(experts, used, 512)?;
        let repeats = number(repeats, 1, 100000)?;
        Ok(Self {
            k,
            n,
            rows,
            used,
            experts,
            repeats,
            dtype,
            mode,
            input: input.into(),
            output: output.into(),
        })
    }
    pub fn jobs(&self) -> usize {
        self.rows * self.used
    }
    pub fn bank_bytes(&self) -> usize {
        self.k / 32 * self.n * 2 * self.dtype.block_bytes() * self.experts
    }
    pub fn read(&self) -> Result<(File, Vec<u8>, Vec<u32>), String> {
        let mut f = File::open(&self.input).map_err(|_| "cannot open fixture")?;
        let len = self.bank_bytes();
        let data = self.k * self.rows * 4;
        let mut tail = vec![0u8; data + self.jobs() * 4];
        let info = f.metadata().map_err(|_| "cannot stat fixture")?;
        if !info.is_file() || info.len() != (len + tail.len()) as u64 {
            return Err("invalid fixture size".into());
        }
        f.seek(SeekFrom::Start(len as u64))
            .and_then(|_| f.read_exact(&mut tail))
            .and_then(|_| f.rewind())
            .map_err(|_| "cannot read fixture")?;
        let ids = tail[data..]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        tail.truncate(data);
        if tail
            .chunks_exact(4)
            .any(|b| !f32::from_le_bytes(b.try_into().unwrap()).is_finite())
        {
            return Err("nonfinite latent".into());
        }
        Ok((f, tail, ids))
    }
}

// Each record has six u32s (expert, valid count, four logical slots).
// Repeat the final valid source for unused lanes, but suppress their stores.
pub struct JobMap {
    pub groups: Vec<[u32; 6]>,
    pub width: usize,
}
impl JobMap {
    pub fn new(case: &Case, ids: &[u32]) -> Result<Self, String> {
        if ids.len() != case.jobs() {
            return Err("invalid slot count".into());
        }
        let mut slots = vec![Vec::new(); case.experts];
        for (row, chunk) in ids.chunks_exact(case.used).enumerate() {
            for (i, &id) in chunk.iter().enumerate() {
                if id as usize >= case.experts || chunk[..i].contains(&id) {
                    return Err("duplicate or invalid expert".into());
                }
                slots[id as usize].push((row * case.used + i) as u32);
            }
        }
        // Preserve reuse on short prompts without touching two extra
        // activations per weight when the busiest expert has only two jobs.
        let width = match (
            case.mode,
            slots.iter().map(Vec::len).max().unwrap_or_default(),
        ) {
            (Mode::Matrix, 3..) => 4,
            (Mode::Matrix, 2) => 2,
            _ => 1,
        };
        let mut groups = vec![];
        for (expert, jobs) in slots.iter().enumerate() {
            for part in jobs.chunks(width) {
                let mut record = [part[part.len() - 1]; 6];
                record[0] = expert as u32;
                record[1] = part.len() as u32;
                record[2..2 + part.len()].copy_from_slice(part);
                groups.push(record);
            }
        }
        Ok(Self { groups, width })
    }
    pub fn bytes(&self) -> Vec<u8> {
        self.groups
            .iter()
            .flatten()
            .flat_map(|n| n.to_le_bytes())
            .collect()
    }
}
