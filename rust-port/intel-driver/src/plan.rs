use super::{Result, USAGE};
#[cfg(test)]
mod tests;
use std::{
    ffi::OsString,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
};

pub struct Case {
    pub k: usize,
    pub n: usize,
    pub rows: usize,
    pub used: usize,
    pub experts: usize,
    pub repeats: usize,
    pub device: usize,
    pub block: usize,
    pub grouped: bool,
    input: PathBuf,
    pub output: PathBuf,
}

fn number(arg: &OsString, min: usize, max: usize) -> Result<usize> {
    arg.to_str()
        .filter(|v| v.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|v| v.parse().ok())
        .filter(|v| (min..=max).contains(v))
        .ok_or_else(|| USAGE.into())
}
impl Case {
    pub fn parse(args: &[OsString]) -> Result<Self> {
        let [family, mode, rows, used, experts, repeats, input, output, tail @ ..] = args else {
            return Err(USAGE.into());
        };
        let (k, n) = match family.to_str() {
            Some("nano") => (768, 4096),
            Some("flash") => (1536, 7168),
            _ => return Err(USAGE.into()),
        };
        let grouped = match mode.to_str() {
            Some("matrix") => true,
            Some("direct") => false,
            _ => return Err(USAGE.into()),
        };
        let (device, block) = match tail {
            [] => (0, 17),
            [dev] => (number(dev, 0, 65535)?, 17),
            [dev, dtype] => (
                number(dev, 0, 65535)?,
                match dtype.to_str() {
                    Some("mxfp4") => 17,
                    Some("q8_0") => 34,
                    Some("f16") => 64,
                    _ => return Err(USAGE.into()),
                },
            ),
            _ => return Err(USAGE.into()),
        };
        let used = number(used, 1, 10)?;
        if input == output {
            return Err("need distinct paths".into());
        }
        Ok(Self {
            k,
            n,
            rows: number(rows, 1, 16)?,
            used,
            experts: number(experts, used, 512)?,
            repeats: number(repeats, 1, 100000)?,
            device,
            block,
            grouped,
            input: input.into(),
            output: output.into(),
        })
    }
    pub fn pair(&self) -> usize {
        2 * self.k * self.n / 32 * self.block
    }
    pub fn is_f16(&self) -> bool {
        self.block == 64
    }
    pub fn jobs(&self) -> usize {
        self.rows * self.used
    }
    pub fn read(&self) -> Result<(File, Vec<u8>, Vec<u32>)> {
        let mut bank = File::open(&self.input).map_err(|_| "cannot open input")?;
        let bytes = self.pair() * self.experts;
        let x = self.rows * self.k * 4;
        let mut tail = vec![0u8; x + 4 * self.jobs()];
        let info = bank.metadata().map_err(|_| "cannot stat input")?;
        if !info.is_file() || info.len() != (bytes + tail.len()) as u64 {
            return Err("wrong fixture length".into());
        }
        bank.seek(SeekFrom::Start(bytes as u64))
            .and_then(|_| bank.read_exact(&mut tail))
            .and_then(|_| bank.rewind())
            .map_err(|_| "cannot read fixture")?;
        let ids: Vec<u32> = tail[x..]
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        self.validate(&ids)?;
        tail.truncate(x);
        if tail
            .chunks_exact(4)
            .any(|v| !f32::from_le_bytes(v.try_into().unwrap()).is_finite())
        {
            return Err("nonfinite latent".into());
        }
        Ok((bank, tail, ids))
    }
    fn validate(&self, ids: &[u32]) -> Result<()> {
        if ids.len() != self.jobs() {
            return Err("invalid route length".into());
        }
        for row in ids.chunks_exact(self.used) {
            for (i, &id) in row.iter().enumerate() {
                if id as usize >= self.experts || row[..i].contains(&id) {
                    return Err("invalid expert or duplicate".into());
                }
            }
        }
        Ok(())
    }
}

// One launch covers a contiguous span of records in a single allocation.
// The first u32 of every record is local to that allocation.
pub struct Span {
    pub bank: usize,
    pub first: usize,
    pub count: usize,
}
pub struct Plan {
    pub per_bank: usize,
    pub width: usize,
    pub spans: Vec<Span>,
    pub records: Vec<[u32; 10]>,
}

impl Plan {
    pub fn make(case: &Case, ids: &[u32], limit: usize) -> Result<Self> {
        case.validate(ids)?;
        let per_bank = (limit.min(i32::MAX as usize) / case.pair()).min(case.experts);
        if per_bank == 0 {
            return Err("one pair exceeds maximum device allocation".into());
        }
        let mut slots = vec![Vec::new(); case.experts];
        for (i, &id) in ids.iter().enumerate() {
            slots[id as usize].push(i as u32)
        }
        let width = if case.grouped {
            slots
                .iter()
                .map(Vec::len)
                .max()
                .unwrap_or(1)
                .next_power_of_two()
                .min(8)
        } else {
            1
        };
        let mut spans = vec![];
        let mut records = vec![];
        for (bank, list) in slots.chunks(per_bank).enumerate() {
            let first = records.len();
            for (local, indices) in list.iter().enumerate() {
                for part in indices.chunks(width) {
                    let mut record = [part[part.len() - 1]; 10];
                    record[0] = local as u32;
                    record[1] = part.len() as u32;
                    record[2..2 + part.len()].copy_from_slice(part);
                    records.push(record);
                }
            }
            let count = records.len() - first;
            if count != 0 {
                spans.push(Span { bank, first, count })
            }
        }
        Ok(Self {
            per_bank,
            width,
            spans,
            records,
        })
    }
    pub fn bytes(&self) -> Vec<u8> {
        self.records
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect()
    }
}
