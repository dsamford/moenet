//! Opt-in Nano readout protocol. The residual and every tap use the same
//! frame cut. No network length controls an allocation.
use super::{
    all_finite,
    draft::speculate::{Tap, BLOCKS},
    Family, Result,
};
use std::io::{Read, Write};
// The Verus model exposes the failure branches explicitly for its proofs.
#[allow(clippy::question_mark)]
#[path = "../../remote_bounds.rs"]
mod bounds;
#[path = "remote_control.rs"]
pub(crate) mod control;
#[path = "remote_int8.rs"]
mod int8;
pub(crate) use bounds::window_end;

pub(crate) const WIDTH: usize = 3072;
pub(crate) const STRIDE: usize = 3 * WIDTH;
pub(crate) const FLAG: u32 = 1 << 24;
pub(crate) const READY: u32 = FLAG | (7 << 16) | (16 << 8);
const DFR1: u32 = u32::from_le_bytes(*b"DFR1");
const TAP1: u32 = u32::from_le_bytes(*b"TAP1");

const TAP8: u32 = u32::from_le_bytes(*b"TAP8");

#[derive(Clone, Copy, Debug, Default, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Network {
    #[default]
    Lan,
    Wan,
}

#[derive(Clone, Copy, Debug, Default, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum FeatureFormat {
    #[default]
    #[serde(skip)]
    Unset,
    Float32,
    Int8,
}
impl FeatureFormat {
    fn resolve(self, packed: bool) -> Self {
        match self {
            Self::Unset if packed => Self::Int8,
            Self::Unset => Self::Float32,
            other => other,
        }
    }
    /// Whether a link with this setting carries 8-bit rows.
    pub fn packed(self, network: Network) -> bool {
        self.resolve(network == Network::Wan) == Self::Int8
    }
    pub fn label(self) -> &'static str {
        if self == Self::Int8 {
            "int8"
        } else {
            "float32"
        }
    }
    pub fn bytes(self) -> usize {
        if self == Self::Int8 {
            WIDTH + WIDTH / 8
        } else {
            WIDTH * 4
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Contract {
    pub first: u32,
    pub end: u32,
    pub mask: u32,
    pub residual_only: bool,
    pub feature_format: FeatureFormat,
    pub link_format: FeatureFormat,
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
            residual_only: false,
            feature_format: FeatureFormat::Float32,
            link_format: FeatureFormat::Float32,
            sha: hash,
        })
    }
    pub fn with_mode(mut self, residual_only: bool, dflash2: bool) -> Result<Self> {
        if residual_only && (dflash2 || self.feature_format == FeatureFormat::Int8) {
            return Err("DFlash2 requires full remote target readouts".into());
        }
        self.residual_only = residual_only;
        self.mask = if residual_only {
            0
        } else {
            bounds::mask(self.first, self.end)
        };
        Ok(self)
    }
    pub fn with_format(mut self, f: FeatureFormat) -> Result<Self> {
        if f == FeatureFormat::Unset || (self.residual_only && f == FeatureFormat::Int8) {
            return Err("invalid feature format for remote interval".into());
        }
        self.feature_format = f;
        Ok(self)
    }
    pub fn with_link(mut self, f: FeatureFormat) -> Result<Self> {
        if f == FeatureFormat::Unset {
            return Err("unresolved link format".into());
        }
        self.link_format = f;
        Ok(self)
    }
    // These pinned Nano sessions are MXFP4. There is no implicit detection
    // of network location from the address of a local TLS subprocess.
    pub fn formats(
        self,
        network: Network,
        link: FeatureFormat,
        features: FeatureFormat,
    ) -> Result<Self> {
        let wan = network == Network::Wan;
        self.with_format(features.resolve(wan && !self.residual_only))?
            .with_link(link.resolve(wan))
    }
    pub fn packed(self) -> bool {
        self.link_format == FeatureFormat::Int8
    }
    pub fn request_size(self, rows: u32) -> Result<usize> {
        bounds::request_bytes(rows, self.packed())
            .map(|n| n as usize)
            .ok_or_else(|| "invalid residual frame geometry".into())
    }
    pub fn header(self, seq: u32, pos: u32, rows: u32) -> Result<Vec<u8>> {
        let mut h = msg(seq, self.first, pos, rows)?;
        if self.packed() {
            h[1] = b'F';
            h[2] = h[3];
            h[3] = 2;
        }
        Ok(h)
    }
    pub fn canonical_magic(self, magic: u32) -> Result<u32> {
        match (self.packed(), magic.to_le_bytes()) {
            (false, [b'M', b'S', b'G', b'1' | b'2']) => Ok(magic),
            (true, [b'M', b'F', v @ (b'1' | b'2'), 2]) => {
                Ok(u32::from_le_bytes([b'M', b'S', b'G', v]))
            }
            _ => Err("wrong pinned residual format".into()),
        }
    }
    pub fn write_residual(self, mut out: impl Write, x: &[f32]) -> Result<()> {
        if self.packed() {
            out.write_all(&int8::encode_residual(x)?)
        } else {
            write_words(&mut out, x)
        }
        .map_err(|_| "residual write failed".into())
    }
    pub fn read_packed(self, r: impl Read, rows: u32) -> Result<Vec<f32>> {
        if !self.packed() {
            return Err("unexpected packed residual".into());
        }
        int8::decode_residual(&exact(r, self.request_size(rows)? - 16)?)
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
            u32::from(self.residual_only)
                | (u32::from(self.feature_format == FeatureFormat::Int8) << 1)
                | (u32::from(self.packed()) << 2),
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
            if self.feature_format == FeatureFormat::Int8 {
                TAP8
            } else {
                TAP1
            },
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
        bounds::link_reply_bytes(
            self.first,
            self.end,
            self.mask,
            rows,
            self.residual_only,
            self.feature_format == FeatureFormat::Int8,
            self.packed(),
        )
        .map(|n| n as usize)
        .ok_or_else(|| "invalid remote frame geometry".into())
    }
    /// For the tiles whose features nobody needs.
    pub fn plain(self) -> Self {
        Self {
            mask: 0,
            residual_only: true,
            feature_format: FeatureFormat::Float32,
            ..self
        }
    }
    /// Bytes of a reply whose features are those in this header.
    pub fn announced(self, tap_header: &[u8], rows: u32) -> Result<usize> {
        match tap_header[24..28] {
            [0, 0, 0, 0] => self.plain().reply_size(rows),
            _ => self.reply_size(rows),
        }
    }
    pub fn parse(
        self,
        bytes: &[u8],
        seq: u32,
        pos: u32,
        rows: u32,
    ) -> Result<(Vec<f32>, Vec<Tap>)> {
        let header = self.header(seq, pos, rows)?;
        let n = rows as usize;
        let end = self.request_size(rows)?;
        if bytes.len() != self.reply_size(rows)?
            || bytes[..16] != header
            || bytes[end..end + 32] != self.tap_header(seq, pos, rows)
        {
            return Err("unmatched DFlash2 frame or feature mask".into());
        }
        let mut taps = Vec::new();
        for (b, buf) in self
            .blocks()
            .zip(bytes[end + 32..].chunks_exact(n * self.feature_format.bytes()))
        {
            let data = if self.feature_format == FeatureFormat::Int8 {
                int8::decode(buf)?
            } else {
                floats(buf)?
            };
            taps.push((b, pos as usize, data));
        }
        let data = if self.packed() {
            int8::decode_residual(&bytes[16..end])?
        } else {
            floats(&bytes[16..end])?
        };
        Ok((data, taps))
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
            let slice = &x[start..start + rows as usize * WIDTH];
            if self.contract.feature_format == FeatureFormat::Int8 {
                out.write_all(&int8::encode(slice)?)
            } else {
                write_words(&mut out, slice)
            }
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
    fn int8_frames_match_untouched_fork_for_both_stream_layouts() {
        use sha2::{Digest, Sha256};
        let fixtures: Vec<serde_json::Value> =
            serde_json::from_str(include_str!("../../tests/native/int8-wire.json")).unwrap();
        assert_eq!(fixtures.len(), 8);
        let c = Contract::new(3, 38, &"ab".repeat(32))
            .unwrap()
            .formats(Network::Wan, FeatureFormat::Unset, FeatureFormat::Unset)
            .unwrap();
        for v in fixtures {
            let rows = v["rows"].as_u64().unwrap() as u32;
            let streams = v["streams"].as_u64().unwrap() as usize;
            let pos = v["pos"].as_u64().unwrap() as u32;
            let mut x: Vec<_> = (0..rows as usize * WIDTH * streams)
                .map(|i| {
                    let i = i as u32;
                    let u = (i + 1).wrapping_mul(0x9e3779b9) ^ (i >> 3);
                    let exp = 108 + ((u >> 24) % 33);
                    f32::from_bits((u & 0x807fffff) | (exp << 23))
                })
                .collect();
            for s in 0..streams {
                for j in 0..32 {
                    x[j * streams + s] = [127., 1.5, -2.5, -3.5, -0., 0.5][j % 6];
                    x[(j + 32) * streams + s] = f32::MIN_POSITIVE;
                }
            }
            let mut wire = c.header(9, pos, rows).unwrap();
            let y = if streams == 3 {
                c.write_residual(&mut wire, &x).unwrap();
                assert_eq!(wire.len(), c.request_size(rows).unwrap());
                c.read_packed(&wire[16..], rows).unwrap()
            } else {
                wire.extend(int8::encode(&x).unwrap());
                int8::decode(&wire[16..]).unwrap()
            };
            assert_eq!(v["wire"], format!("{:x}", Sha256::digest(wire)));
            let mut bytes = Vec::new();
            write_words(&mut bytes, &y).unwrap();
            assert_eq!(v["decoded"], format!("{:x}", Sha256::digest(bytes)));
        }
    }

    #[test]
    fn wire_formats_are_pinned_and_joined_taps_use_each_frames_scale_plane() {
        let base = Contract::new(3, 38, &"ab".repeat(32)).unwrap();
        let mut hellos = std::collections::HashSet::new();
        for link in [FeatureFormat::Float32, FeatureFormat::Int8] {
            for features in [FeatureFormat::Float32, FeatureFormat::Int8] {
                let c = base.formats(Network::Lan, link, features).unwrap();
                assert!(hellos.insert(c.hello(32, 4)));
                let make = |b: usize, at: usize| ((b + at + 1) as f32) * 127.;
                let taps = c
                    .blocks()
                    .map(|b| {
                        (
                            b,
                            65520,
                            (0..32 * WIDTH).map(|i| make(b, i / WIDTH)).collect(),
                        )
                    })
                    .collect();
                let batch = Batch::capture(c, 65520, 32, taps).unwrap();
                for (seq, pos) in [(1, 65520), (2, 65536)] {
                    let mut frame = c.header(seq, pos, 16).unwrap();
                    c.write_residual(&mut frame, &vec![127.; 16 * STRIDE])
                        .unwrap();
                    let n = frame.len();
                    batch.send(&mut frame, seq, pos, 16).unwrap();
                    assert_eq!(frame.len(), c.reply_size(16).unwrap());
                    let (x, taps) = c.parse(&frame, seq, pos, 16).unwrap();
                    assert!(x.iter().all(|&v| v == 127.));
                    assert_eq!(taps.len(), 4);
                    for (b, at, data) in taps {
                        assert!(data
                            .iter()
                            .enumerate()
                            .all(|(i, &v)| v == make(b, at - 65520 + i / WIDTH)));
                    }
                    frame[n + 3] ^= 1;
                    assert!(c.parse(&frame, seq, pos, 16).is_err());
                    frame[n + 3] ^= 1;
                    if c.packed() {
                        assert!(base.parse(&frame, seq, pos, 16).is_err());
                        frame[16] = 128;
                        assert!(c.parse(&frame, seq, pos, 16).is_err());
                    }
                }
            }
        }
    }
    #[test]
    fn controls_return_only_a_validated_header_after_the_residual() {
        let original = Contract::new(3, 38, &"ab".repeat(32)).unwrap();
        let c = original.with_mode(true, false).unwrap();
        assert_eq!(c.reply_size(16).unwrap(), 589872);
        assert_eq!(original.reply_size(16).unwrap(), 1376304);
        assert!(c.reply_size(17).is_err());
        let batch = Batch::capture(c, 65536, 16, vec![]).unwrap();
        assert!(Batch::capture(c, 65536, 16, vec![(3, 65536, vec![0.0; 16 * WIDTH])]).is_err());
        let mut reply = msg(7, 3, 65536, 16).unwrap();
        reply.resize(16 + STRIDE * 16 * 4, 0);
        batch.send(&mut reply, 7, 65536, 16).unwrap();
        assert_eq!(reply.len(), c.reply_size(16).unwrap());
        assert!(c.parse(&reply, 7, 65536, 16).unwrap().1.is_empty());
        assert!(original.parse(&reply, 7, 65536, 16).is_err());
        let mask = reply.len() - 8;
        reply[mask] = 15;
        assert!(c.parse(&reply, 7, 65536, 16).is_err());
        reply[mask] = 0;
        reply.extend([0; 4]);
        assert!(c.parse(&reply, 7, 65536, 16).is_err());
    }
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
