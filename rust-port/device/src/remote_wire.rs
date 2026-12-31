//! Opt-in Nano readout protocol. The residual and every tap use the same
//! frame cut. No network length controls an allocation.
use super::{
    all_finite,
    draft::speculate::{Tap, BLOCKS},
    Family, Result,
};
use std::io::{Read, Write};
#[path = "../../remote_bounds.rs"]
mod bounds;

pub(crate) const WIDTH: usize = 3072;
pub(crate) const STRIDE: usize = 3 * WIDTH;
pub(crate) const FLAG: u32 = 1 << 24;
pub(crate) const READY: u32 = FLAG | (7 << 16) | (16 << 8);
const DFR1: u32 = u32::from_le_bytes(*b"DFR1");
const TAP1: u32 = u32::from_le_bytes(*b"TAP1");

#[derive(Clone, Copy, Debug)]
pub(crate) struct Contract {
    pub first: u32,
    pub end: u32,
    pub mask: u32,
    sha: [u8; 32],
}
pub(crate) fn words<const N: usize>(a: [u32; N]) -> Vec<u8> {
    a.into_iter().flat_map(u32::to_le_bytes).collect()
}
pub(crate) fn msg(seq: u32, first: u32, pos: u32, rows: u32) -> Result<Vec<u8>> {
    let (tag, packed) = bounds::packed_header(seq, pos, rows).ok_or("invalid DFlash2 frame")?;
    Ok(words([tag, seq, first, packed]))
}
impl Contract {
    pub fn new(first: usize, end: usize, sha: &str) -> Result<Self> {
        let routes = Family::Nano.routed();
        if !routes.contains(&first)
            || first >= end
            || !(end == 38 || routes.contains(&end))
            || sha.len() != 64
            || !sha.bytes().all(|x| x.is_ascii_hexdigit())
        {
            return Err("invalid Nano remote interval or target hash".into());
        }
        let mut hash = [0u8; 32];
        for (i, b) in hash.iter_mut().enumerate() {
            *b = u8::from_str_radix(&sha[2 * i..2 * i + 2], 16).map_err(|_| "target digest")?;
        }
        let (first, end) = (first as u32, end as u32);
        Ok(Self {
            first,
            end,
            mask: bounds::mask(first, end),
            sha: hash,
        })
    }
    pub fn hello(self, prompt: u32, depth: u32) -> Vec<u8> {
        let mut b = words([
            DFR1,
            self.first,
            self.end,
            self.mask,
            WIDTH as u32,
            prompt,
            depth,
            0,
        ]);
        b.extend(self.sha);
        b
    }
    pub fn layers(self) -> u32 {
        Family::Nano
            .routed()
            .iter()
            .filter(|&&b| (self.first as usize..self.end as usize).contains(&b))
            .count() as u32
    }
    pub fn blocks(self) -> impl Iterator<Item = usize> {
        BLOCKS
            .into_iter()
            .enumerate()
            .filter(move |(slot, _)| self.mask & (1 << slot) != 0)
            .map(|(_, b)| b)
    }
    fn tap_header(self, seq: u32, pos: u32, rows: u32) -> Vec<u8> {
        words([
            TAP1,
            seq,
            pos,
            rows,
            self.first,
            self.end,
            self.mask,
            WIDTH as u32,
        ])
    }
    pub fn reply_size(self, rows: u32) -> Result<usize> {
        bounds::frame_bytes(self.first, self.end, self.mask, rows)
            .map(|n| n as usize)
            .ok_or_else(|| "invalid remote frame geometry".into())
    }
    pub fn parse(
        self,
        bytes: &[u8],
        seq: u32,
        pos: u32,
        rows: u32,
    ) -> Result<(Vec<f32>, Vec<Tap>)> {
        let header = msg(seq, self.first, pos, rows)?;
        let n = rows as usize;
        let end = 16 + 4 * STRIDE * n;
        if bytes.len() != self.reply_size(rows)?
            || bytes[..16] != header
            || bytes[end..end + 32] != self.tap_header(seq, pos, rows)
        {
            return Err("unmatched DFlash2 frame or feature mask".into());
        }
        let mut taps = Vec::new();
        for (b, buf) in self
            .blocks()
            .zip(bytes[end + 32..].chunks_exact(n * WIDTH * 4))
        {
            taps.push((b, pos as usize, floats(buf)?));
        }
        Ok((floats(&bytes[16..end])?, taps))
    }
}
fn floats(bytes: &[u8]) -> Result<Vec<f32>> {
    let data: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if !all_finite(&data) {
        return Err("nonfinite remote state".into());
    }
    Ok(data)
}
pub(crate) fn write_words(w: &mut impl Write, x: &[f32]) -> std::io::Result<()> {
    #[cfg(target_endian = "little")]
    {
        w.write_all(super::raw(x))
    }
    #[cfg(target_endian = "big")]
    {
        for f in x {
            w.write_all(&f.to_le_bytes())?;
        }
        Ok(())
    }
}

pub(crate) struct Batch {
    contract: Contract,
    pos: u32,
    rows: u32,
    taps: Vec<Tap>,
}
impl Batch {
    pub fn capture(contract: Contract, pos: u32, rows: u32, taps: Vec<Tap>) -> Result<Self> {
        if rows == 0
            || rows > 1024
            || pos > 1048576 - rows
            || taps.len() != contract.mask.count_ones() as usize
            || contract.blocks().zip(&taps).any(|(block, (b, at, x))| {
                block != *b
                    || *at != pos as usize
                    || x.len() != WIDTH * rows as usize
                    || !all_finite(x)
            })
        {
            return Err("invalid joined Nano readouts".into());
        }
        Ok(Self {
            contract,
            pos,
            rows,
            taps,
        })
    }
    pub fn send(&self, mut out: impl Write, seq: u32, pos: u32, rows: u32) -> Result<()> {
        msg(seq, self.contract.first, pos, rows)?;
        if pos < self.pos || pos + rows > self.pos + self.rows {
            return Err("readout outside joined batch".into());
        }
        out.write_all(&self.contract.tap_header(seq, pos, rows))
            .map_err(|_| "tap header write failed")?;
        let start = (pos - self.pos) as usize * WIDTH;
        for (_, _, x) in &self.taps {
            write_words(&mut out, &x[start..start + rows as usize * WIDTH])
                .map_err(|_| "tap write failed")?;
        }
        Ok(())
    }
}

pub(crate) fn exact(mut r: impl Read, n: usize) -> Result<Vec<u8>> {
    let mut x = vec![0; n];
    r.read_exact(&mut x)
        .map_err(|_| "short remote worker response")?;
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_frame_bounds_and_mask_partitions() {
        let key = "ab".repeat(32);
        let mut mask = 0;
        for (a, b) in [(3, 7), (7, 12), (12, 22), (22, 32), (32, 38)] {
            let c = Contract::new(a, b, &key).unwrap();
            assert_eq!(mask & c.mask, 0);
            assert_eq!(c.blocks().count(), c.mask.count_ones() as usize);
            mask |= c.mask;
        }
        assert_eq!(mask, 15);
        for (a, b) in [(0, 3), (3, 39), (3, 6), (6, 7), (7, 4), (12, 12)] {
            assert!(Contract::new(a, b, &key).is_err());
        }
        assert!(Contract::new(3, 38, &key[1..]).is_err());
        for (s, p, n) in [
            (0, 1, 1),
            (1, 0, 17),
            (1, 0, 0),
            (1, 1048561, 16),
            (1, u32::MAX, 1),
        ] {
            assert!(msg(s, 3, p, n).is_err());
        }
        assert_eq!(
            msg(8, 3, 1048560, 16).unwrap(),
            words([0x3247534d, 8, 3, 1048560 << 6 | 15])
        );
    }
    #[test]
    fn split_joined_features_at_long_positions_and_reject_invalid_bytes() {
        let c = Contract::new(12, 32, &"a1".repeat(32)).unwrap();
        let taps = || {
            c.blocks()
                .map(|b| {
                    (
                        b,
                        65520,
                        (0..32 * WIDTH)
                            .map(|i| (b * 100 + i / WIDTH) as f32)
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>()
        };
        let batch = Batch::capture(c, 65520, 32, taps()).unwrap();
        for (seq, pos) in [(1, 65520), (2, 65536)] {
            let mut bytes = msg(seq, c.first, pos, 16).unwrap();
            bytes.resize(16 + 16 * 4 * STRIDE, 0);
            let tap = bytes.len();
            batch.send(&mut bytes, seq, pos, 16).unwrap();
            let parse = |b: &[u8]| c.parse(b, seq, pos, 16);
            let (x, v) = parse(&bytes).unwrap();
            assert_eq!(&bytes[..4], if seq == 1 { b"MSG1" } else { b"MSG2" });
            assert_eq!(x.len(), STRIDE * 16);
            assert_eq!(v.len(), 2);
            for ((b, at, data), block) in v.into_iter().zip([12, 22]) {
                assert_eq!((b, at), (block, pos as usize));
                for (row, chunk) in data.chunks_exact(WIDTH).enumerate() {
                    assert!(chunk
                        .iter()
                        .all(|&n| n == (b * 100 + at - 65520 + row) as f32));
                }
            }
            assert!(parse(&bytes[1..]).is_err());
            for i in [
                0,
                4,
                8,
                12,
                tap,
                tap + 4,
                tap + 8,
                tap + 12,
                tap + 16,
                tap + 20,
                tap + 24,
                tap + 28,
            ] {
                bytes[i] ^= 1;
                assert!(parse(&bytes).is_err());
                bytes[i] ^= 1;
            }
            for i in [16, tap + 32, bytes.len() - 4] {
                let mut bad = bytes.clone();
                bad[i..i + 4].copy_from_slice(&f32::NAN.to_le_bytes());
                assert!(parse(&bad).is_err());
            }
        }
        assert!(batch.send(Vec::new(), 1, 65537, 16).is_err());
        let mut bad = taps();
        bad.reverse();
        assert!(Batch::capture(c, 65520, 32, bad).is_err());
        assert!(Batch::capture(c, 65520, 32, vec![]).is_err());
    }
}
