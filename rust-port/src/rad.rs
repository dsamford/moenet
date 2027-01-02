//! Bounded reader for Radiance's `.rad` container, version 2, as written for
//! NemoChonk. It gives the same [Weights] as a GGUF block, under the same
//! names, so the rest of the engine does not know where a block came from.
//!
//! Nothing is rounded here. Codes, scales and zero points keep their bits. A
//! tensor's rows may move (see [Rows::by_step]) and the two nibbles of an
//! MXFP4 byte may belong to other columns. Only the stream gates and the
//! decay constants are computed, because the file stores their logits.
//!
//! [Rad::open] checks the directory, not the identity of the file. Use
//! [Rad::open_pinned] with the published digest before trusting the payload.
use crate::grouped::GROUP;
use crate::load::Limits;
use crate::weights::{half_to_f32, row_bytes, DType, Weight};
use crate::{Block, Config, Family, Ffn, MixerKind, Result, Segment, Weights};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;

/// `nemochonk-nano-heretic-iq8r-mtp-df2.rad`, 59,939,555,328 bytes.
pub const NANO_IQ8R_SHA256: &str =
    "f7e46236f2f67e7f201ca7e4f27e6c75ca3627a0d9898b347850956a75632e92";

const MAGIC: u32 = 0x3144_4152;
const HEADER: u64 = 248;
const ENTRY: u64 = 136;
const PLANE: u64 = 16;
const ENCODING: u64 = 568;
const META: u64 = 24;
const MAX_STRINGS: u64 = 64 << 20;
const MAX_ENTRIES: u64 = 1_000_000;
const MAX_NAME: usize = 256;

/// How a tensor's planes are encoded. Each one is an exact match of a whole
/// encoding record, so an unknown variant is refused, never approximated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Rotated,
    Grouped,
    TwoBit,
    MxFp4,
    Bf16,
    F32,
}

impl Format {
    fn kind(self) -> DType {
        match self {
            Self::Rotated => DType::Int8Rotated,
            Self::Grouped => DType::Int8Group,
            Self::TwoBit => DType::Uint2Group,
            Self::MxFp4 => DType::MxFp4,
            Self::Bf16 => DType::BF16,
            Self::F32 => DType::F32,
        }
    }

    /// Bytes of each plane for `n` rows of `k` columns.
    fn planes(self, n: u64, k: u64) -> Result<Vec<u64>> {
        let group = match self {
            Self::Bf16 | Self::F32 => 1,
            Self::MxFp4 => 32,
            _ => GROUP as u64,
        };
        let count = n.checked_mul(k).ok_or("RAD tensor size overflow")?;
        if count == 0 || count > 1 << 40 || !k.is_multiple_of(group) {
            return Err("invalid RAD tensor shape".into());
        }
        let g = count / group;
        Ok(match self {
            Self::Rotated | Self::Grouped => vec![count, 2 * g],
            Self::TwoBit => vec![count / 4, 2 * g, g],
            Self::MxFp4 => vec![count / 2, g],
            Self::Bf16 => vec![2 * count],
            Self::F32 => vec![4 * count],
        })
    }
}

/// Sublayers of a block's mixer and of its feed-forward part.
type Place = (usize, usize);

#[derive(Clone)]
struct Entry {
    format: Format,
    shape: Vec<u64>,
    planes: Vec<Range<u64>>,
}

pub struct Rad<R = File> {
    file: R,
    tensors: BTreeMap<String, Entry>,
    text: BTreeMap<String, String>,
    numbers: BTreeMap<String, f64>,
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("four bytes"))
}
fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("eight bytes"))
}

/// A NUL-terminated string that starts inside the string table.
fn string(table: &[u8], at: u64, limit: usize) -> Result<&str> {
    let tail = usize::try_from(at)
        .ok()
        .and_then(|at| table.get(at..))
        .ok_or("RAD string outside its table")?;
    let end = tail
        .iter()
        .take(limit + 1)
        .position(|&b| b == 0)
        .ok_or("unterminated or excessive RAD string")?;
    std::str::from_utf8(&tail[..end]).map_err(|_| "invalid UTF-8 in RAD string".into())
}

/// The fixed-width, zero-padded text fields of an encoding record.
fn label(b: &[u8]) -> Result<&str> {
    let end = b.iter().position(|&b| b == 0).ok_or("unterminated label")?;
    if b[end..].iter().any(|&b| b != 0) {
        return Err("garbage after a RAD label".into());
    }
    std::str::from_utf8(&b[..end]).map_err(|_| "invalid RAD label".into())
}

fn encoding(b: &[u8]) -> Result<Format> {
    let count = u32_at(b, 48) as usize;
    if !(1..=8).contains(&count) || u32_at(b, 52) != 0 {
        return Err("invalid RAD encoding record".into());
    }
    let mut planes = Vec::new();
    for (i, p) in b[56..].chunks_exact(64).enumerate() {
        if i >= count {
            if p.iter().any(|&b| b != 0) {
                return Err("garbage after the RAD planes".into());
            }
            continue;
        }
        // Role, element type, kind, block rows and columns, two extents.
        let tail: [u64; 4] = std::array::from_fn(|i| u64_at(p, 32 + 8 * i));
        if u32_at(p, 28) != 0 || tail[0] != 1 || tail[2..] != [0, 0] {
            return Err("unsupported RAD plane layout".into());
        }
        planes.push((label(&p[..24])?, u32_at(p, 24), tail[1]));
    }
    match (label(&b[..24])?, label(&b[24..48])?, &planes[..]) {
        ("affine", "fwht128", [("codes", 8, 1), ("scale", 3, 128)]) => Ok(Format::Rotated),
        ("affine", "", [("codes", 8, 1), ("scale", 3, 128)]) => Ok(Format::Grouped),
        ("affine", "", [("codes", 20, 1), ("scale", 2, 128), ("zero", 9, 128)]) => {
            Ok(Format::TwoBit)
        }
        ("affine", "", [("codes", 18, 1), ("scale", 21, 32)]) => Ok(Format::MxFp4),
        ("plain", "", [("codes", 3, 1)]) => Ok(Format::Bf16),
        ("plain", "", [("codes", 1, 1)]) => Ok(Format::F32),
        (scheme, transform, _) => Err(format!(
            "unsupported RAD encoding {scheme:?} with transform {transform:?}"
        )),
    }
}

/// What a block tensor of the engine is made of: a stored tensor of the
/// block's mixer or feed-forward sublayer, or values that are computed.
enum Origin {
    Mixer(&'static str),
    Ffn(&'static str),
    Computed(DType),
}

fn origin(name: &str) -> Option<Origin> {
    use Origin::*;
    Some(match name {
        "hc_attn_mix.weight" | "hc_ffn_mix.weight" => Computed(DType::BF16),
        "ssm_a.weight" | "hc_moe_read.weight" => Computed(DType::F32),
        "hc_attn_read.weight" | "hc_ffn_read.weight" => Computed(DType::F32),
        "hc_attn_write.weight" | "hc_ffn_write.weight" => Computed(DType::F32),
        "attn_norm.weight" => Mixer("attn_read_norm.weight"),
        "attn_gate.weight" => Mixer("gdp_in.weight"),
        "ssm_alpha.weight" | "ssm_beta.weight" => Mixer("gdp_ab.weight"),
        "ssm_conv1d.weight" => Mixer("gdp_conv1d.weight"),
        "ssm_dt.bias" => Mixer("gdp_dt.bias"),
        "ssm_norm.weight" => Mixer("gdp_norm.weight"),
        "indexer.attn_k.weight" | "indexer.proj.weight" => Mixer("attn_idx_wkw.weight"),
        "indexer.attn_q_b.weight" => Mixer("attn_idx_wq_b.weight"),
        "indexer.k_norm.weight" => Mixer("attn_idx_knorm.weight"),
        "indexer.k_norm.bias" => Mixer("attn_idx_knorm.bias"),
        "indexer.q_norm.weight" => Mixer("attn_idx_qnorm.weight"),
        "indexer.q_norm.bias" => Mixer("attn_idx_qnorm.bias"),
        "ffn_norm.weight" => Ffn("ffn_read_norm.weight"),
        "ffn_up.weight" => Ffn("ffn_up.weight"),
        "ffn_down.weight" => Ffn("ffn_down.weight"),
        "ffn_pre_exp_norm.weight" => Ffn("route_read_norm.weight"),
        "ffn_gate_inp.weight" => Ffn("glm_router.weight"),
        "exp_probs_b.bias" => Ffn("glm_router.correction"),
        "ffn_latent_down.weight" => Ffn("ffn_latent_in.weight"),
        "ffn_latent_up.weight" => Ffn("ffn_latent_out.weight"),
        "ffn_routed_norm.weight" => Ffn("ffn_latent_norm.weight"),
        "ffn_up_shexp.weight" => Ffn("ffn_up_shexp.weight"),
        "ffn_down_shexp.weight" => Ffn("ffn_down_shexp.weight"),
        "ffn_up_exps.weight" => Ffn("ffn_gate_up_exps.0.weight"),
        "ffn_down_exps.weight" => Ffn("ffn_down_exps.0.weight"),
        _ => return None,
    })
}

/// The 2-bit matrix that ranks the MTP drafter's tokens.
const DRAFT_HEAD: &str = "mtp.draft_head.weight";

/// What the MTP drafter has besides its block: GGUF name, RAD name, columns
/// in model widths, and whether it is a matrix or one row.
const MTP_INPUTS: [(&str, &str, usize, bool); 4] = [
    ("nextn.enorm.weight", "mtp.enorm.weight", 1, false),
    ("nextn.hnorm.weight", "mtp.hnorm.weight", 1, false),
    (
        "nextn.shared_head_norm.weight",
        "mtp.output_norm.weight",
        1,
        false,
    ),
    ("nextn.eh_proj.weight", "mtp.eh_proj.weight", 2, true),
];

/// Encoding and `[k, n, m]` of one tensor in the engine's layout.
pub(crate) type Listing = BTreeMap<String, (DType, [usize; 3])>;
/// Encoding and stored shape of every tensor of a drafter.
pub type Drafter = BTreeMap<String, (DType, Vec<usize>)>;

impl Rad<File> {
    /// The same authenticated file through the same handle. Both readers
    /// move one file position, so only one of them may read at a time.
    pub(crate) fn share(&self) -> Result<Self> {
        Ok(Self {
            file: self.file.try_clone().map_err(|e| e.to_string())?,
            tensors: self.tensors.clone(),
            text: self.text.clone(),
            numbers: self.numbers.clone(),
        })
    }

    pub fn open(path: &Path) -> Result<Self> {
        Self::read(File::open(path).map_err(|_| "cannot open RAD file")?)
    }

    /// Whether a file starts like a RAD file.
    pub fn magic(path: &Path) -> Result<bool> {
        Self::starts(&mut File::open(path).map_err(|_| "cannot open model file")?)
    }

    /// The same for an open file, which is at its beginning afterwards.
    pub fn starts(file: &mut File) -> Result<bool> {
        let mut head = [0; 4];
        let whole = file.rewind().and_then(|()| file.read_exact(&mut head));
        file.rewind().map_err(|_| "cannot read model file")?;
        Ok(whole.is_ok() && u32::from_le_bytes(head) == MAGIC)
    }

    /// Hash every byte, then read the directory through the same handle. A
    /// file that replaces the path in between is never looked at.
    pub fn open_pinned(path: &Path, sha256: &str) -> Result<Self> {
        let mut file = File::open(path).map_err(|_| "cannot open RAD file")?;
        pinned(&mut file, sha256)?;
        Self::read(file)
    }
}

fn pinned(file: &mut impl Read, sha256: &str) -> Result<()> {
    if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("expected a trusted SHA-256".into());
    }
    let mut sha = Sha256::new();
    let mut buf = vec![0; 4 << 20];
    loop {
        let n = file.read(&mut buf).map_err(|_| "cannot hash RAD file")?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
    }
    if !format!("{:x}", sha.finalize()).eq_ignore_ascii_case(sha256) {
        return Err("RAD digest mismatch".into());
    }
    Ok(())
}

impl<R: Read + Seek> Rad<R> {
    pub fn read(mut file: R) -> Result<Self> {
        let size = file.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
        let head = section(&mut file, size, 0, 1, HEADER, 1)?;
        if u32_at(&head, 0) != MAGIC || u32_at(&head, 4) != 2 {
            return Err("not a version 2 RAD file".into());
        }
        let field = |i: usize| u64_at(&head, 8 + 8 * i);
        if field(0) != size || (24..30).any(|i| field(i) != 0) {
            return Err("truncated RAD file or unknown header fields".into());
        }
        let strings = section(&mut file, size, field(6), field(7), 1, MAX_STRINGS)?;
        let meta = section(&mut file, size, field(8), field(9), META, MAX_ENTRIES)?;
        let dir = section(&mut file, size, field(10), field(11), ENTRY, MAX_ENTRIES)?;
        let planes = section(
            &mut file,
            size,
            field(12),
            field(13),
            PLANE,
            4 * MAX_ENTRIES,
        )?;
        let encodings = section(&mut file, size, field(14), field(15), ENCODING, 256)?;
        let data = field(20)
            ..field(20)
                .checked_add(field(21))
                .filter(|&end| end <= size)
                .ok_or("RAD data outside the file")?;

        let formats = encodings
            .chunks_exact(ENCODING as usize)
            .map(encoding)
            .collect::<Vec<_>>();
        let (mut text, mut numbers) = (BTreeMap::new(), BTreeMap::new());
        for kv in meta.chunks_exact(META as usize) {
            let key = string(&strings, u64_at(kv, 0), MAX_NAME)?.to_owned();
            let value = u64_at(kv, 16);
            let fresh = match u32_at(kv, 8) {
                1 => numbers.insert(key, value as i64 as f64).is_none(),
                100 => numbers.insert(key, f64::from_bits(value)).is_none(),
                2 => {
                    let v = string(&strings, value, MAX_STRINGS as usize)?;
                    text.insert(key, v.to_owned()).is_none()
                }
                _ => return Err("unknown RAD metadata type".into()),
            };
            if !fresh {
                return Err("duplicate RAD metadata key".into());
            }
        }

        let count = (planes.len() as u64) / PLANE;
        let mut tensors = BTreeMap::new();
        let mut spans = Vec::with_capacity(count as usize);
        for e in dir.chunks_exact(ENTRY as usize) {
            let name = string(&strings, u64_at(e, 0), MAX_NAME)?;
            let format = formats
                .get(u32_at(e, 24) as usize)
                .ok_or("RAD tensor without an encoding")?
                .clone()
                .map_err(|e| format!("{name}: {e}"))?;
            let rank = u32_at(e, 28) as usize;
            if !(1..=6).contains(&rank) || name.is_empty() {
                return Err("invalid RAD tensor rank or name".into());
            }
            let shape: Vec<_> = (0..rank).map(|i| u64_at(e, 32 + 8 * i)).collect();
            let rows = shape[..rank - 1]
                .iter()
                .try_fold(1u64, |a, &b| a.checked_mul(b))
                .ok_or("RAD tensor size overflow")?;
            let sizes = format.planes(rows, shape[rank - 1])?;
            let first = u64_at(e, 96);
            let body = u64_at(e, 104)
                ..u64_at(e, 104)
                    .checked_add(u64_at(e, 112))
                    .ok_or("RAD tensor offset overflow")?;
            if u32_at(e, 92) as usize != sizes.len()
                || first
                    .checked_add(sizes.len() as u64)
                    .is_none_or(|n| n > count)
            {
                return Err(format!("wrong RAD plane count for {name}"));
            }
            let mut ranges = Vec::with_capacity(sizes.len());
            for (i, size) in sizes.into_iter().enumerate() {
                let p = (first as usize + i) * PLANE as usize;
                let (lo, len) = (u64_at(&planes, p), u64_at(&planes, p + 8));
                let hi = lo.checked_add(len).ok_or("RAD plane offset overflow")?;
                if len != size || lo < body.start.max(data.start) || hi > body.end.min(data.end) {
                    return Err(format!("wrong RAD plane bounds for {name}"));
                }
                spans.push((lo, hi));
                ranges.push(lo..hi);
            }
            let entry = Entry {
                format,
                shape,
                planes: ranges,
            };
            if tensors.insert(name.to_owned(), entry).is_some() {
                return Err(format!("duplicate RAD tensor {name}"));
            }
        }
        spans.sort_unstable();
        if spans.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err("overlapping RAD planes".into());
        }
        Ok(Self {
            file,
            tensors,
            text,
            numbers,
        })
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Sublayers that hold each block's mixer and feed-forward tensors. A
    /// pattern letter `M` (recurrent) or `*` (attention) starts a block. A
    /// dense part `-` after it is stored under its own number, a routed part
    /// `E`, which also reads the mixer's input, under the mixer's.
    fn layers(&self, family: Family) -> Result<Vec<Place>> {
        let pattern = self.field("hybrid_layer_pattern")?;
        let mut blocks: Vec<(Place, MixerKind, Ffn)> = Vec::new();
        for (i, c) in pattern.bytes().enumerate() {
            let ffn = match c {
                b'M' => {
                    blocks.push(((i, i), MixerKind::Recurrent, Ffn::None));
                    continue;
                }
                b'*' => {
                    blocks.push(((i, i), MixerKind::Attention, Ffn::None));
                    continue;
                }
                b'-' => Ffn::Dense,
                b'E' => Ffn::Routed,
                _ => return Err("unknown letter in the RAD layer pattern".into()),
            };
            match blocks.last_mut() {
                Some(b) if b.2 == Ffn::None => {
                    b.2 = ffn;
                    if ffn == Ffn::Dense {
                        b.0 .1 = i;
                    }
                }
                _ => return Err("feed-forward layer without a mixer".into()),
            }
        }
        if blocks.len() != family.blocks() {
            return Err("RAD layer pattern belongs to another model".into());
        }
        for (id, &(_, mixer, ffn)) in blocks.iter().enumerate() {
            if family.block(id)? != (Block { id, mixer, ffn }) {
                return Err(format!("RAD layer pattern differs at block {id}"));
            }
        }
        Ok(blocks.into_iter().map(|b| b.0).collect())
    }

    /// Every trunk tensor under its GGUF name, without reading a payload.
    pub(crate) fn listing(&self, family: Family) -> Result<Listing> {
        let d = family.config();
        let layers = self.model(family, &d)?;
        let kind = |name: &str| {
            self.tensors
                .get(name)
                .map(|e| e.format.kind())
                .ok_or_else(|| format!("missing RAD tensor {name}"))
        };
        let mut out = Listing::new();
        for (id, place) in layers.iter().enumerate() {
            let b = family.block(id)?;
            for t in d.shapes(b)? {
                let from = match (t.name, b.mixer) {
                    ("attn_output.weight", MixerKind::Recurrent) => Origin::Mixer("gdp_out.weight"),
                    ("attn_output.weight", _) => Origin::Mixer(t.name),
                    ("attn_q.weight" | "attn_k.weight" | "attn_v.weight", MixerKind::Recurrent) => {
                        Origin::Mixer("gdp_in.weight")
                    }
                    ("attn_q.weight" | "attn_k.weight" | "attn_v.weight", _) => {
                        Origin::Mixer("attn_qkv.weight")
                    }
                    _ => origin(t.name).ok_or_else(|| format!("no RAD source for {}", t.name))?,
                };
                let kind = match from {
                    Origin::Computed(kind) => kind,
                    Origin::Mixer(name) => kind(&format!("blk.{}.{name}", place.0))?,
                    Origin::Ffn(name) => kind(&format!("blk.{}.{name}", place.1))?,
                };
                out.insert(format!("blk.{id}.{}", t.name), (kind, [t.k, t.n, t.m]));
            }
        }
        for (name, n) in [
            ("token_embd.weight", 262_144),
            ("output.weight", 262_144),
            ("output_norm.weight", 1),
        ] {
            out.insert(name.into(), (kind(name)?, [d.width, n, 1]));
        }
        out.insert(
            "hc_head_read.weight".into(),
            (DType::F32, [d.streams, 1, 1]),
        );
        Ok(out)
    }

    fn field(&self, name: &str) -> Result<&str> {
        self.text
            .get(name)
            .map(String::as_str)
            .ok_or_else(|| format!("missing RAD metadata {name}"))
    }

    /// Compare the geometry and every arithmetic choice with the engine's
    /// own constants. Returns the block to sublayer map.
    fn model(&self, family: Family, d: &Config) -> Result<Vec<Place>> {
        let layers = self.layers(family)?;
        let pattern = self.field("hybrid_layer_pattern")?.len();
        for (name, expected) in [
            ("n_layers", pattern),
            ("dim", d.width),
            ("hidden_dim", d.dense_width),
            ("head_dim", d.head_dim),
            ("n_heads", d.heads),
            ("n_kv_heads", 1),
            ("vocab_size", 262_144),
            ("dsa.topk", d.index_top_k),
            ("dsa.n_heads", d.index_heads),
            ("dsa.head_dim", d.index_dim),
            ("gdp.n_qk_heads", d.rnn_heads),
            ("gdp.n_v_heads", d.rnn_heads),
            ("gdp.qk_head_dim", d.rnn_key),
            ("gdp.v_head_dim", d.rnn_value),
            ("gdp.conv_kernel_size", d.rnn_conv),
            ("gdp.num_householder", d.rnn_steps),
            ("moe.num_experts", d.experts),
            ("moe.num_experts_per_tok", d.experts_used),
            ("moe.num_expert_groups", 1),
            ("moe.num_shared_experts", 1),
            ("moe.expert_hidden_dim", d.expert_width),
            ("moe.expert_latent_dim", d.latent),
            ("residual.wide_residual.num_residuals", d.streams),
        ] {
            if self.field(name)?.parse() != Ok(expected) {
                return Err(format!("wrong RAD geometry for {name}"));
            }
        }
        for (name, expected) in [
            ("norm_eps", d.rms_eps),
            ("dsa.norm_eps", d.norm_eps),
            ("moe.routed_scale", d.expert_scale),
            ("squared_relu_tanh_clamp_scale", d.relu_clamp),
        ] {
            // The file prints binary64, the engine holds binary32.
            if self.field(name)?.parse().map(|v: f64| v as f32) != Ok(expected) {
                return Err(format!("wrong RAD parameter {name}"));
            }
        }
        let space = match family {
            Family::Nano => "score",
            Family::Flash => "logit",
        };
        for (name, expected) in [
            ("moe.router_bias_space", space),
            ("moe.renorm_strategy", "NORMALIZED_SIGMOID"),
            ("ffn_type", "squared_relu"),
            ("gdp.output_gate", "mamba2"),
            ("gdp.decay.activation", "softplus"),
            ("nope", "nope"),
        ] {
            if self.field(name)? != expected {
                return Err(format!("unsupported RAD choice {name}"));
            }
        }
        // The converter counts the matrices it rounded without statistics.
        if self.numbers.get("radiance.rtn-without-calib") != Some(&0.) {
            return Err("RAD file has, or does not rule out, uncalibrated weights".into());
        }
        Ok(layers)
    }

    fn stored(&self, place: Place) -> impl Iterator<Item = &Entry> {
        let prefixes = [place.0, place.1].map(|i| format!("blk.{i}."));
        self.tensors
            .iter()
            .filter(move |(name, _)| prefixes.iter().any(|p| name.starts_with(p)))
            .map(|(_, e)| e)
    }

    /// Encoded bytes of one block.
    fn block_bytes(&self, place: Place) -> u64 {
        self.stored(place)
            .flat_map(|e| &e.planes)
            .map(|p| p.end - p.start)
            .sum()
    }

    pub fn load_block(&mut self, family: Family, id: usize, max_bytes: u64) -> Result<Weights> {
        let d = family.config();
        let place = *self
            .model(family, &d)?
            .get(id)
            .ok_or("block outside trunk")?;
        if self.block_bytes(place) > max_bytes {
            return Err("RAD block exceeds the byte budget".into());
        }
        self.block(&d, family.block(id)?, place)
    }

    /// The counterpart of [crate::load::load_segment].
    pub fn load_segment(
        &mut self,
        family: Family,
        span: Range<usize>,
        settings: Limits,
    ) -> Result<Segment> {
        if span.is_empty() || span.end > family.blocks() {
            return Err("requested block span is empty or outside the trunk".into());
        }
        let d = Config {
            capacity: settings.capacity,
            max_rows: settings.max_rows,
            max_rollback: settings.max_rollback,
            ..family.config()
        };
        let layers = self.model(family, &d)?;
        let mut bytes = 0u64;
        for id in span.clone() {
            bytes = d
                .state_bytes(family.block(id)?.mixer)?
                .checked_add(self.block_bytes(layers[id]))
                .and_then(|n| n.checked_add(bytes))
                .ok_or("segment byte overflow")?;
        }
        if bytes > settings.max_bytes {
            return Err(format!(
                "segment requires {bytes} bytes, exceeds CPU budget"
            ));
        }
        let blocks = span
            .map(|id| {
                let b = family.block(id)?;
                Ok((b, self.block(&d, b, layers[id])?))
            })
            .collect::<Result<Vec<_>>>()?;
        Segment::new(d, blocks)
    }

    /// Embedding, output matrix, final norm and final stream gates, under
    /// their GGUF names.
    pub fn global(&mut self, family: Family, name: &str) -> Result<Weight> {
        let d = family.config();
        self.model(family, &d)?;
        match name {
            "token_embd.weight" | "output.weight" => {
                self.matrix(name, 262_144, d.width)?.take(0..262_144)
            }
            "output_norm.weight" => self.matrix(name, 1, d.width)?.take(0..1),
            "hc_head_read.weight" => gate(&self.values("output_read.logit", d.streams)?, 1.),
            _ => Err(format!("unknown global tensor {name}")),
        }
    }

    fn block(&mut self, d: &Config, b: Block, place: Place) -> Result<Weights> {
        let stored = self.stored(place).count();
        let mut r = Reader {
            file: self,
            prefix: format!("blk.{}.", place.0),
            seen: BTreeSet::new(),
            out: Weights::new(),
        };
        let w = d.width;
        r.copy("attn_norm.weight", "attn_read_norm.weight", 1, w)?;
        r.streams(d, "attn")?;
        match b.mixer {
            MixerKind::Recurrent => r.recurrent(d)?,
            MixerKind::Attention => r.attention(d)?,
        }
        r.prefix = format!("blk.{}.", place.1);
        if b.ffn != Ffn::None {
            r.copy("ffn_norm.weight", "ffn_read_norm.weight", 1, w)?;
            r.streams(d, "ffn")?;
        }
        match b.ffn {
            Ffn::None => (),
            Ffn::Dense => {
                r.copy("ffn_up.weight", "ffn_up.weight", d.dense_width, w)?;
                r.copy("ffn_down.weight", "ffn_down.weight", w, d.dense_width)?;
            }
            Ffn::Routed => {
                let read = r.values("route_read.logit", d.streams)?;
                r.out.insert("hc_moe_read.weight", gate(&read, 1.)?)?;
                r.copy("ffn_pre_exp_norm.weight", "route_read_norm.weight", 1, w)?;
                r.router(d)?;
                r.experts(d)?
            }
        }
        if r.seen.len() != stored {
            return Err(format!("unexpected RAD tensors in block {}", b.id));
        }
        Ok(r.out)
    }

    /// Compare a drafter's metadata with the engine's own constants.
    fn expect(&self, part: &str, fields: &[(&str, &str)]) -> Result<()> {
        for (name, expected) in fields {
            let name = format!("{part}.{name}");
            if self.field(&name)? != *expected {
                return Err(format!("unsupported RAD drafter choice {name}"));
            }
        }
        Ok(())
    }

    /// Check the MTP drafter's metadata. Returns its block's name prefix.
    fn mtp(&self, family: Family, d: &Config) -> Result<String> {
        if family != Family::Nano {
            return Err("no RAD drafter for this model".into());
        }
        self.model(family, d)?;
        self.expect(
            "mtp",
            &[
                ("n_layers", "1"),
                ("target_activation_layers", "-1"),
                ("norm_strategy", "megatron"),
                ("is_moe", "1"),
                ("nope", "nope"),
                ("shortcut_moe", "1"),
                ("dsa.topk", &d.index_top_k.to_string()),
                ("dsa.n_heads", &d.index_heads.to_string()),
                ("dsa.head_dim", &d.index_dim.to_string()),
                ("dsa.rope_head_dim", "0"),
                ("dsa.match_nope", "1"),
                ("dsa.ssmax_scaling", "0"),
            ],
        )?;
        if self
            .field("mtp.dsa.norm_eps")?
            .parse()
            .map(|v: f64| v as f32)
            != Ok(d.norm_eps)
        {
            return Err("wrong RAD parameter mtp.dsa.norm_eps".into());
        }
        let layers = self.field("hybrid_layer_pattern")?.len();
        Ok(format!("mtp.blk.{layers}."))
    }

    /// The MTP drafter's tensors under the names of its own GGUF, where its
    /// block follows the trunk. It shares the embedding and output matrices
    /// with the trunk.
    pub(crate) fn mtp_listing(&self, family: Family) -> Result<Listing> {
        let d = family.config();
        let w = d.width;
        let stored = self.mtp(family, &d)?;
        let id = family.blocks();
        let b = Block {
            id,
            mixer: MixerKind::Attention,
            ffn: Ffn::Routed,
        };
        let mut all = Vec::new();
        for t in d.shapes(b)? {
            let from = match t.name {
                name if name.starts_with("hc_") => continue,
                "attn_norm.weight" | "attn_output.weight" | "ffn_norm.weight" => t.name,
                "attn_q.weight" | "attn_k.weight" | "attn_v.weight" => "attn_qkv.weight",
                "ffn_pre_exp_norm.weight" => "route_norm.weight",
                name => match origin(name) {
                    Some(Origin::Mixer(from) | Origin::Ffn(from)) => from,
                    _ => return Err(format!("no RAD source for {name}")),
                },
            };
            let outer = if from.starts_with("glm_router.") {
                "mtp."
            } else {
                ""
            };
            let name = format!("blk.{id}.{}", t.name);
            all.push((name, format!("{outer}{stored}{from}"), [t.k, t.n, t.m]));
        }
        for (to, from, k, matrix) in MTP_INPUTS {
            let n = if matrix { w } else { 1 };
            all.push((format!("blk.{id}.{to}"), from.into(), [k * w, n, 1]));
        }
        for name in ["token_embd.weight", "output.weight"] {
            all.push((name.into(), name.into(), [w, 262_144, 1]));
        }
        all.into_iter()
            .map(|(to, from, shape)| {
                let e = self
                    .tensors
                    .get(&from)
                    .ok_or_else(|| format!("missing RAD tensor {from}"))?;
                Ok((to, (e.format.kind(), shape)))
            })
            .collect()
    }

    pub(crate) fn load_mtp(&mut self, family: Family) -> Result<Weights> {
        let d = family.config();
        let w = d.width;
        let prefix = self.mtp(family, &d)?;
        // The 2-bit draft matrix is read on its own.
        let stored = self.tensors.keys().filter(|n| n.starts_with("mtp."));
        let stored = stored.filter(|n| *n != DRAFT_HEAD).count();
        let mut r = Reader {
            file: self,
            prefix: prefix.clone(),
            seen: BTreeSet::new(),
            out: Weights::new(),
        };
        r.copy("attn_norm.weight", "attn_norm.weight", 1, w)?;
        r.attention(&d)?;
        r.copy("ffn_norm.weight", "ffn_norm.weight", 1, w)?;
        r.copy("ffn_pre_exp_norm.weight", "route_norm.weight", 1, w)?;
        r.experts(&d)?;
        r.prefix = format!("mtp.{prefix}");
        r.router(&d)?;
        r.prefix.clear();
        for (to, from, k, matrix) in MTP_INPUTS {
            r.copy(to, from, if matrix { w } else { 1 }, k * w)?;
        }
        if r.seen.len() != stored {
            return Err("unexpected RAD tensors in the MTP drafter".into());
        }
        Ok(r.out)
    }

    /// Names, encodings and shapes of the DFlash2 drafter's tensors, without `dflash.`.
    pub(crate) fn dflash_listing(&self) -> Result<Drafter> {
        self.model(Family::Nano, &Family::Nano.config())?;
        self.expect(
            "draft",
            &[
                ("architectures", "DFlash2DraftModel"),
                ("hidden_size", "3072"),
                ("intermediate_size", "6144"),
                ("num_hidden_layers", "5"),
                ("num_attention_heads", "16"),
                ("num_key_value_heads", "2"),
                ("head_dim", "128"),
                ("hidden_act", "silu"),
                ("rope_theta", "10000"),
                ("sliding_window", "2048"),
                ("attention_bias", "0"),
                ("dflash_config.block_size", "16"),
                ("dflash_config.mask_token_id", "999"),
                ("dflash_config.target_layer_ids", "2 11 21 31 39"),
                ("dflash_config.tap_mode", "block_readout"),
                ("dflash_config.conv_kernel_size", "2"),
                ("dflash_config.conv_group_size", "16"),
                ("dflash_config.selector_rank", "256"),
                ("dflash_config.selector_top_k", "32"),
            ],
        )?;
        if self
            .field("draft.rms_norm_eps")?
            .parse()
            .map(|v: f64| v as f32)
            != Ok(1e-6)
        {
            return Err("wrong RAD parameter draft.rms_norm_eps".into());
        }
        Ok(self
            .tensors
            .iter()
            .filter_map(|(name, e)| {
                let shape = e.shape.iter().map(|&n| n as usize).collect();
                Some((
                    name.strip_prefix("dflash.")?.to_owned(),
                    (e.format.kind(), shape),
                ))
            })
            .collect())
    }

    /// One tensor of the DFlash2 drafter, with all row extents in one.
    pub(crate) fn dflash(&mut self, name: &str) -> Result<Weight> {
        let full = format!("dflash.{name}");
        let shape = self.tensors.get(&full).map(|e| &e.shape[..]);
        let (k, rows) = shape
            .and_then(<[u64]>::split_last)
            .ok_or_else(|| format!("missing RAD tensor {full}"))?;
        let (k, n) = (*k as usize, rows.iter().product::<u64>() as usize);
        self.matrix(&full, n, k)?.take(0..n)
    }

    fn plane(&mut self, span: &Range<u64>) -> Result<Vec<u8>> {
        let len = usize::try_from(span.end - span.start)
            .map_err(|_| "RAD plane exceeds address space")?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| "cannot allocate RAD plane")?;
        self.file
            .seek(SeekFrom::Start(span.start))
            .map_err(|e| e.to_string())?;
        (&mut self.file)
            .take(len as u64)
            .read_to_end(&mut data)
            .map_err(|e| e.to_string())?;
        if data.len() != len {
            return Err("truncated RAD payload".into());
        }
        Ok(data)
    }

    /// All rows of a tensor, each as one run of this crate's blocks.
    /// The 2-bit output matrix for the MTP drafter. Token rows, lowest code
    /// bits first, see `grouped`.
    pub fn draft_head(&mut self, n: usize, k: usize) -> Result<Weight> {
        let rows = self.matrix(DRAFT_HEAD, n, k)?;
        if rows.kind != DType::Uint2Group {
            return Err("the draft matrix is not 2-bit".into());
        }
        Weight::new(rows.kind, k, n, 1, rows.data)
    }

    fn matrix(&mut self, name: &str, n: usize, k: usize) -> Result<Rows> {
        let e = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing RAD tensor {name}"))?;
        let (format, spans) = (e.format, e.planes.clone());
        // `read` has checked that the product of the row extents fits.
        let (columns, rows) = e.shape.split_last().ok_or("RAD tensor without a shape")?;
        if (*columns, rows.iter().product::<u64>()) != (k as u64, n as u64) {
            return Err(format!("wrong RAD shape for {name}"));
        }
        let planes = spans
            .iter()
            .map(|s| self.plane(s))
            .collect::<Result<Vec<_>>>()?;
        let data = join(format, &planes).map_err(|e| format!("{name}: {e}"))?;
        let kind = format.kind();
        let stride = row_bytes(kind, k)?;
        if stride.checked_mul(n) != Some(data.len()) {
            return Err(format!("wrong RAD row bytes for {name}"));
        }
        Ok(Rows {
            kind,
            k,
            stride,
            data,
        })
    }

    fn values(&mut self, name: &str, len: usize) -> Result<Vec<f32>> {
        self.matrix(name, 1, len)?.take(0..1)?.floats()
    }
}

/// `count` records of `size` bytes, after checking them against the file.
fn section(
    file: &mut (impl Read + Seek),
    total: u64,
    offset: u64,
    count: u64,
    size: u64,
    limit: u64,
) -> Result<Vec<u8>> {
    if count > limit {
        return Err("excessive RAD section".into());
    }
    let len = count * size;
    if offset.checked_add(len).is_none_or(|end| end > total) {
        return Err("RAD section outside the file".into());
    }
    let mut data = vec![0; len as usize];
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| e.to_string())?;
    file.read_exact(&mut data)
        .map_err(|_| "truncated RAD section")?;
    Ok(data)
}

/// The text side of a vocabulary section: pieces in the GPT-2 byte alphabet
/// and BPE rules as pairs of token IDs, in rank order.
pub(crate) struct Vocabulary {
    pub tokens: Vec<String>,
    pub merges: Vec<[u32; 2]>,
}

/// Read the vocabulary without the tensor directory. `controls` counts the
/// control tokens, which have to come first.
pub(crate) fn vocabulary(
    mut file: impl Read + Seek,
    count: usize,
    controls: usize,
    merges: usize,
) -> Result<Vocabulary> {
    let size = file.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
    let head = section(&mut file, size, 0, 1, HEADER, 1)?;
    if u32_at(&head, 0) != MAGIC || u32_at(&head, 4) != 2 {
        return Err("not a version 2 RAD file".into());
    }
    let field = |i: usize| u64_at(&head, 8 + 8 * i);
    let strings = section(&mut file, size, field(6), field(7), 1, MAX_STRINGS)?;
    let end = field(16)
        .checked_add(field(17))
        .ok_or("RAD vocabulary outside the file")?;
    let info = section(&mut file, end.min(size), field(16), 1, 128, 1)?;
    // Version, sizes and the byte-level BPE family, then the special tokens
    // (start, end, end of turn, padding, unknown) and the two insertion flags.
    if [0, 4, 8, 12].map(|at| u32_at(&info, at)) != [1, count as u32, merges as u32, 3]
        || [56, 60, 64, 68, 72].map(|at| u32_at(&info, at)) != [1, 2, 2, 11, 0]
        || [80, 84].map(|at| u32_at(&info, at)) != [1, 0]
    {
        return Err("unsupported RAD vocabulary".into());
    }
    let mut part = |at: usize, n: usize, width: u64| {
        if u64_at(&info, at) < field(16) + 128 {
            return Err("RAD vocabulary table outside its section".into());
        }
        section(
            &mut file,
            end.min(size),
            u64_at(&info, at),
            n as u64,
            width,
            n as u64,
        )
    };
    let (names, kinds, pairs) = (
        part(16, count, 8)?,
        part(32, count, 1)?,
        part(40, merges, 8)?,
    );
    let kind = |i: usize| if i < controls { 3 } else { 1 };
    if kinds.iter().enumerate().any(|(i, &k)| k != kind(i)) {
        return Err("wrong RAD control token layout".into());
    }
    let tokens = names
        .chunks_exact(8)
        .map(|b| string(&strings, u64_at(b, 0), 4096).map(str::to_owned))
        .collect::<Result<_>>()?;
    let merges: Vec<_> = pairs
        .chunks_exact(8)
        .map(|b| [u32_at(b, 0), u32_at(b, 4)])
        .collect();
    if merges.iter().flatten().any(|&id| id as usize >= count) {
        return Err("RAD merge rule outside the vocabulary".into());
    }
    Ok(Vocabulary { tokens, merges })
}

/// Put each group's scale in front of its codes.
fn join(format: Format, planes: &[Vec<u8>]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let total = planes.iter().map(Vec::len).sum();
    out.try_reserve_exact(total)
        .map_err(|_| "cannot allocate RAD tensor")?;
    match (format, planes) {
        (Format::Bf16 | Format::F32, [values]) => return Ok(values.clone()),
        (Format::Rotated | Format::Grouped, [codes, scales]) => {
            for (c, s) in codes
                .as_chunks::<GROUP>()
                .0
                .iter()
                .zip(scales.as_chunks::<2>().0)
            {
                scale_ok(f32::from_le_bytes([0, 0, s[0], s[1]]))?;
                // Symmetric codes. Some integer dot products rely on it.
                if c.contains(&0x80) {
                    return Err("INT8 code -128".into());
                }
                out.extend(s);
                out.extend(c);
            }
        }
        (Format::TwoBit, [codes, scales, zeros]) => {
            for ((c, s), &z) in codes
                .as_chunks::<{ GROUP / 4 }>()
                .0
                .iter()
                .zip(scales.as_chunks::<2>().0)
                .zip(zeros)
            {
                scale_ok(half_to_f32(u16::from_le_bytes(*s)))?;
                out.extend(s);
                out.push(z);
                out.extend(c);
            }
        }
        (Format::MxFp4, [codes, scales]) => {
            for (c, &e) in codes.as_chunks::<16>().0.iter().zip(scales) {
                if e == 255 {
                    return Err("NaN block scale".into());
                }
                out.push(e);
                out.extend(nibbles(c));
            }
        }
        _ => return Err("inconsistent RAD planes".into()),
    }
    Ok(out)
}

fn scale_ok(v: f32) -> Result<()> {
    if !v.is_finite() || v < 0. {
        return Err("invalid group scale".into());
    }
    Ok(())
}

/// RAD packs neighboring columns into one byte, low nibble first. GGUF puts
/// column `j` next to column `j + 16`.
fn nibbles(c: &[u8; 16]) -> [u8; 16] {
    let at = |j: usize| (c[j / 2] >> (4 * (j % 2))) & 15;
    std::array::from_fn(|j| at(j) | at(j + 16) << 4)
}

fn sigmoid(x: f32) -> f64 {
    1. / (1. + (-f64::from(x)).exp())
}

fn vector(values: impl Iterator<Item = f64>) -> Result<Weight> {
    let data: Vec<_> = values.flat_map(|v| (v as f32).to_le_bytes()).collect();
    Weight::new(DType::F32, data.len() / 4, 1, 1, data)
}

fn gate(logits: &[f32], gain: f64) -> Result<Weight> {
    vector(logits.iter().map(|&x| gain * sigmoid(x)))
}

struct Rows {
    kind: DType,
    k: usize,
    stride: usize,
    data: Vec<u8>,
}

impl Rows {
    fn take(&self, span: Range<usize>) -> Result<Weight> {
        let n = span.len();
        let data = self
            .data
            .get(span.start * self.stride..span.end * self.stride)
            .ok_or("row range outside RAD tensor")?
            .to_vec();
        Weight::new(self.kind, self.k, n, 1, data)
    }

    /// Mistral orders the rows of a recurrent layer's keys, values and write
    /// strengths by (head, step, channel). The engine, like GGUF, wants
    /// (step, head, channel). Shapes are equal either way: nothing but the
    /// output reveals a missing reorder.
    fn by_step(&self, span: Range<usize>, heads: usize, steps: usize) -> Result<Vec<u8>> {
        let part = span.len() / (heads * steps);
        if part == 0 || part * heads * steps != span.len() {
            return Err("rows do not split into heads and steps".into());
        }
        let bytes = self
            .data
            .get(span.start * self.stride..span.end * self.stride)
            .ok_or("row range outside RAD tensor")?;
        let size = part * self.stride;
        let mut out = Vec::with_capacity(bytes.len());
        for step in 0..steps {
            for head in 0..heads {
                let at = (head * steps + step) * size;
                out.extend(&bytes[at..at + size]);
            }
        }
        Ok(out)
    }

    fn stepped(&self, span: Range<usize>, heads: usize, steps: usize) -> Result<Weight> {
        let n = span.len();
        Weight::new(self.kind, self.k, n, 1, self.by_step(span, heads, steps)?)
    }
}

struct Reader<'a, R> {
    file: &'a mut Rad<R>,
    /// Start of the stored names, such as `blk.7.`.
    prefix: String,
    seen: BTreeSet<String>,
    out: Weights,
}

impl<R: Read + Seek> Reader<'_, R> {
    fn rows(&mut self, name: &str, n: usize, k: usize) -> Result<Rows> {
        let full = format!("{}{name}", self.prefix);
        let rows = self.file.matrix(&full, n, k)?;
        self.seen.insert(full);
        Ok(rows)
    }
    fn values(&mut self, name: &str, len: usize) -> Result<Vec<f32>> {
        self.rows(name, 1, len)?.take(0..1)?.floats()
    }
    fn copy(&mut self, to: &str, from: &str, n: usize, k: usize) -> Result<()> {
        let w = self.rows(from, n, k)?.take(0..n)?;
        self.out.insert(to, w)
    }

    /// Read gates are sigmoids, write gates twice a sigmoid. Each stream
    /// keeps `1 - 0.1 * sigmoid(-r)` of itself and nothing of the others.
    ///
    /// The kept share is rounded to BF16, as Mistral's implementation and the
    /// GGUF do. It is close to 0.9, so that rounding moves it by up to 0.2%
    /// of the whole stream, and leaving it out changes the output visibly.
    fn streams(&mut self, d: &Config, part: &str) -> Result<()> {
        let s = d.streams;
        let read = self.values(&format!("{part}_read.logit"), s)?;
        let write = self.values(&format!("{part}_write.write_logit"), s)?;
        let keep = self.values(&format!("{part}_write.retention_logit"), s)?;
        let forget = self
            .file
            .field("residual.wide_residual.retention.max_forget")?
            .parse::<f64>()
            .ok()
            .filter(|v| (0.0..=1.0).contains(v))
            .ok_or("invalid RAD retention limit")?;
        let mix = (0..s * s).map(|i| {
            if i / s == i % s {
                1. - forget * sigmoid(-keep[i / s])
            } else {
                0.
            }
        });
        let mix: Vec<_> = mix
            .map(|v| (crate::weights::round_bf16(v as f32).to_bits() >> 16) as u16)
            .flat_map(u16::to_le_bytes)
            .collect();
        let name = |x: &str| format!("hc_{part}_{x}.weight");
        self.out.insert(&name("read"), gate(&read, 1.)?)?;
        self.out.insert(&name("write"), gate(&write, 2.)?)?;
        self.out
            .insert(&name("mix"), Weight::new(DType::BF16, s, s, 1, mix)?)
    }

    fn recurrent(&mut self, d: &Config) -> Result<()> {
        let (h, s, w) = (d.rnn_heads, d.rnn_steps, d.width);
        let (q, v) = (h * d.rnn_key, h * d.rnn_value);
        let (k_end, v_end) = (q + s * q, q + s * (q + v));
        let all = self.rows("gdp_in.weight", v_end + v, w)?;
        for (name, weight) in [
            ("attn_q.weight", all.take(0..q)?),
            ("attn_k.weight", all.stepped(q..k_end, h, s)?),
            ("attn_v.weight", all.stepped(k_end..v_end, h, s)?),
            ("attn_gate.weight", all.take(v_end..v_end + v)?),
        ] {
            self.out.insert(name, weight)?;
        }
        drop(all);
        let ab = self.rows("gdp_ab.weight", h * (1 + s), w)?;
        self.out.insert("ssm_alpha.weight", ab.take(0..h)?)?;
        self.out
            .insert("ssm_beta.weight", ab.stepped(h..h * (1 + s), h, s)?)?;
        let conv = self.rows("gdp_conv1d.weight", v_end, d.rnn_conv)?;
        let mut data = conv.data[..q * conv.stride].to_vec();
        data.extend(conv.by_step(q..k_end, h, s)?);
        data.extend(conv.by_step(k_end..v_end, h, s)?);
        self.out.insert(
            "ssm_conv1d.weight",
            Weight::new(conv.kind, d.rnn_conv, v_end, 1, data)?,
        )?;
        let decay = self.values("gdp_a_log", h)?;
        self.out.insert(
            "ssm_a.weight",
            vector(decay.iter().map(|&x| -f64::from(x).exp()))?,
        )?;
        self.copy("ssm_dt.bias", "gdp_dt.bias", 1, h)?;
        self.copy("ssm_norm.weight", "gdp_norm.weight", 1, v)?;
        self.copy("attn_output.weight", "gdp_out.weight", w, v)
    }

    fn attention(&mut self, d: &Config) -> Result<()> {
        let (w, q, h, i) = (d.width, d.heads * d.head_dim, d.head_dim, d.index_dim);
        let qkv = self.rows("attn_qkv.weight", q + 2 * h, w)?;
        self.out.insert("attn_q.weight", qkv.take(0..q)?)?;
        self.out.insert("attn_k.weight", qkv.take(q..q + h)?)?;
        self.out
            .insert("attn_v.weight", qkv.take(q + h..q + 2 * h)?)?;
        self.copy("attn_output.weight", "attn_output.weight", w, q)?;
        let keys = self.rows("attn_idx_wkw.weight", i + d.index_heads, w)?;
        self.out.insert("indexer.attn_k.weight", keys.take(0..i)?)?;
        self.out
            .insert("indexer.proj.weight", keys.take(i..i + d.index_heads)?)?;
        let queries = i * d.index_heads;
        self.copy(
            "indexer.attn_q_b.weight",
            "attn_idx_wq_b.weight",
            queries,
            w,
        )?;
        for part in ["weight", "bias"] {
            let (k, q) = (
                format!("attn_idx_knorm.{part}"),
                format!("attn_idx_qnorm.{part}"),
            );
            self.copy(&format!("indexer.k_norm.{part}"), &k, 1, i)?;
            self.copy(&format!("indexer.q_norm.{part}"), &q, 1, w)?;
        }
        Ok(())
    }

    fn router(&mut self, d: &Config) -> Result<()> {
        let (to, from) = ("ffn_gate_inp.weight", "glm_router.weight");
        self.copy(to, from, d.experts, d.width)?;
        self.copy("exp_probs_b.bias", "glm_router.correction", 1, d.experts)
    }

    fn experts(&mut self, d: &Config) -> Result<()> {
        let (w, l, f) = (d.width, d.latent, d.expert_width);
        for (to, from, n, k) in [
            ("ffn_latent_down.weight", "ffn_latent_in.weight", l, w),
            ("ffn_latent_up.weight", "ffn_latent_out.weight", w, l),
            ("ffn_routed_norm.weight", "ffn_latent_norm.weight", 1, l),
            ("ffn_up_shexp.weight", "ffn_up_shexp.weight", f, w),
            ("ffn_down_shexp.weight", "ffn_down_shexp.weight", w, f),
        ] {
            self.copy(to, from, n, k)?;
        }
        for (to, from, n, k) in [
            ("ffn_up_exps.weight", "ffn_gate_up_exps", f, l),
            ("ffn_down_exps.weight", "ffn_down_exps", l, f),
        ] {
            let mut bank = Vec::new();
            bank.try_reserve_exact(row_bytes(DType::MxFp4, k)? * n * d.experts)
                .map_err(|_| "cannot allocate RAD expert bank")?;
            for id in 0..d.experts {
                let rows = self.rows(&format!("{from}.{id}.weight"), n, k)?;
                if rows.kind != DType::MxFp4 {
                    return Err("expert is not MXFP4".into());
                }
                bank.extend(rows.data);
            }
            self.out
                .insert(to, Weight::new(DType::MxFp4, k, n, d.experts, bank)?)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "rad_tests.rs"]
mod tests;
