//! CPU segment admission. The caller authenticates source digests and revision
//! before opening files. A valid geometry cannot identify a particular checkpoint.
use crate::gguf::Gguf;
use crate::weights::{DType, Weight};
use crate::{Block, Config, Family, Ffn, MixerKind, Result, Segment, Weights};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek};
use std::ops::Range;
use std::path::PathBuf;

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub capacity: usize,
    pub max_rows: usize,
    pub max_rollback: usize,
    /// Encoded tensors and persistent mixer state. Allow separate headroom
    /// for decoded constants, allocator overhead and transient activations.
    pub max_bytes: u64,
}

// runtime/wan/flash-model.mjs, source revision 0ae3ff0111b4c61970dbc979d863cb626a465179.
// Header bytes, complete shard length including alignment, tensor count.
const FLASH_SHARDS: [(u64, u64, usize); 3] = [
    (19_185_408, 98_845_376_256, 33),
    (2_816, 98_826_193_664, 33),
    (102_720, 35_673_117_280, 1282),
];

/// Check the three Flash MXFP4 source headers in manifest order, excluding
/// the separate MTP file. The caller authenticates header SHA-256 values.
/// This estimates the full target including global tensors and persistent
/// state. The prefix files cannot back a live segment or streamed bank.
pub fn flash_headers(paths: &[PathBuf], limits: Limits) -> Result<u64> {
    if paths.len() != FLASH_SHARDS.len() {
        return Err("expected all three Flash headers in shard order".into());
    }
    let mut files = Vec::with_capacity(FLASH_SHARDS.len());
    for (part, (path, (header, full, tensors))) in paths.iter().zip(FLASH_SHARDS).enumerate() {
        let f = Gguf::header_image(path, header, full)?;
        if f.numbers("split.no")? != [part as f64]
            || f.numbers("split.count")? != [3.]
            || f.numbers("split.tensors.count")? != [1348.]
            || f.tensor_names().len() != tensors
            || (part != 0) != f.continuation()
        {
            return Err(format!("wrong Flash directory for shard {}", part + 1));
        }
        for name in f.tensor_names() {
            let expected = match name {
                "token_embd.weight" | "output.weight" => DType::Q8_0,
                "output_norm.weight" | "hc_head_read.weight" => DType::F32,
                _ => {
                    let (_, short) = name
                        .strip_prefix("blk.")
                        .and_then(|s| s.split_once('.'))
                        .ok_or_else(|| format!("unknown Flash global {name}"))?;
                    match short {
                        "ffn_up_exps.weight" | "ffn_down_exps.weight" => DType::MxFp4,
                        "hc_attn_mix.weight" | "hc_ffn_mix.weight" | "indexer.proj.weight" => {
                            DType::BF16
                        }
                        "ssm_beta.weight"
                        | "ssm_alpha.weight"
                        | "attn_k.weight"
                        | "attn_output.weight"
                        | "attn_gate.weight"
                        | "attn_q.weight"
                        | "attn_v.weight"
                        | "ffn_up.weight"
                        | "ffn_down.weight"
                        | "indexer.attn_k.weight"
                        | "indexer.attn_q_b.weight"
                        | "ffn_latent_down.weight"
                        | "ffn_latent_up.weight"
                        | "ffn_up_shexp.weight"
                        | "ffn_down_shexp.weight" => DType::Q8_0,
                        // The common block validator below rejects unknown names.
                        _ => DType::F32,
                    }
                }
            };
            if f.tensor_shape(name)?.0 != expected {
                return Err(format!("wrong Flash source encoding for {name}"));
            }
        }
        files.push(f);
    }
    crate::Target::bytes(Family::Flash, &files, limits)
}

fn model<R: Read + Seek>(family: Family, d: &Config, file: &Gguf<R>) -> Result<()> {
    if let Some(f) = file.rad_family() {
        // Opening it compared every parameter.
        return if f == family {
            Ok(())
        } else {
            Err("RAD file of another model".into())
        };
    }
    let space = match family {
        Family::Nano => "score",
        Family::Flash => "logit",
    };
    if file.text("general.architecture")? != "nemochonk" || file.text("router_bias_space")? != space
    {
        return Err("wrong GGUF architecture or router bias space".into());
    }
    for (name, expected) in [
        ("block_count", family.blocks()),
        ("context_length", 1 << 20),
        ("embedding_length", d.width),
        ("hyper_connection.count", d.streams),
        ("vocab_size", 262144),
        ("attention.head_count", d.heads),
        ("attention.key_length", d.head_dim),
        ("attention.value_length", d.head_dim),
        ("attention.indexer.head_count", d.index_heads),
        ("attention.indexer.key_length", d.index_dim),
        ("attention.indexer.top_k", d.index_top_k),
        ("ssm.group_count", d.rnn_heads),
        ("ssm.state_size", d.rnn_key),
        ("ssm.inner_size", d.rnn_heads * d.rnn_value),
        ("ssm.conv_kernel", d.rnn_conv),
        ("expert_count", d.experts),
        ("expert_used_count", d.experts_used),
        ("expert_shared_count", 1),
        ("expert_weights_norm", 1),
        ("expert_gating_func", 2),
        ("moe_latent_size", d.latent),
    ] {
        if file.numbers(name)? != [expected as f64] {
            return Err(format!("wrong {family:?} geometry for {name}"));
        }
    }
    for (name, expected) in [
        ("attention.layer_norm_rms_epsilon", d.rms_eps),
        ("attention.layer_norm_epsilon", d.norm_eps),
        ("expert_weights_scale", d.expert_scale),
        ("ssm.decay_min", d.decay_min),
    ] {
        if name == "ssm.decay_min" && family == Family::Nano && !file.has_field(name) {
            continue;
        }
        if file.numbers(name)? != [f64::from(expected)] {
            return Err(format!("wrong {family:?} parameter {name}"));
        }
    }
    for (name, kind, width) in [
        ("attention.head_count_kv", None, 1),
        ("feed_forward_length", Some(Ffn::Dense), d.dense_width),
        (
            "expert_feed_forward_length",
            Some(Ffn::Routed),
            d.expert_width,
        ),
    ] {
        let list = file.numbers(name)?;
        if list.len() != family.blocks() {
            return Err(format!("wrong {family:?} list length for {name}"));
        }
        for (id, &v) in list.iter().enumerate() {
            let b = family.block(id)?;
            let applies = match kind {
                None => b.mixer == MixerKind::Attention,
                Some(ffn) => b.ffn == ffn,
            };
            if v != if applies { width as f64 } else { 0. } {
                return Err(format!("wrong {family:?} block {id} field {name}"));
            }
        }
    }
    Ok(())
}

/// Standalone Moenet layer files each repeat the model metadata. Raw GGUF
/// continuations (notably Flash block 24) may carry only the split fields.
fn validate_files<R: Read + Seek>(family: Family, d: &Config, files: &[Gguf<R>]) -> Result<()> {
    if files.is_empty() {
        return Err("empty GGUF input".into());
    }
    let mut parts = BTreeSet::new();
    let total = files.iter().try_fold(0usize, |sum, f| {
        sum.checked_add(f.tensor_names().len())
            .ok_or("tensor count overflow")
    })?;
    for f in files {
        let field = |name, default: usize| -> Result<usize> {
            if !f.has_field(name) {
                return Ok(default);
            }
            match f.numbers(name)? {
                &[v] if v >= 0. && v <= u32::MAX as f64 && v.fract() == 0. => Ok(v as usize),
                _ => Err(format!("invalid GGUF {name}")),
            }
        };
        let count = field("split.count", 1)?;
        let part = field("split.no", if count == 1 { 0 } else { usize::MAX })?;
        let local = f.tensor_names().len();
        let declared = field("split.tensors.count", if count == 1 { local } else { 0 })?;
        if part >= count {
            return Err("out-of-range GGUF shard".into());
        }
        if count == 1 {
            if declared != local {
                return Err("wrong GGUF tensor count".into());
            }
        } else if count != files.len() || declared != total || !parts.insert(part) {
            return Err("incomplete or conflicting GGUF shard set".into());
        }
        if part == 0 || !f.continuation() {
            model(family, d, f)?;
        }
        if f.blocks().any(|b| b >= family.blocks()) {
            return Err("GGUF contains a non-trunk block".into());
        }
    }
    if !parts.is_empty() && parts.len() != files.len() {
        return Err("cannot mix raw GGUF shards with standalone layers".into());
    }
    Ok(())
}

struct Plan {
    config: Config,
    blocks: Vec<(Block, Vec<usize>)>,
    bytes: u64,
}

fn plan<R: Read + Seek>(
    family: Family,
    files: &[Gguf<R>],
    span: Range<usize>,
    settings: Limits,
) -> Result<Plan> {
    if span.is_empty() || span.end > family.blocks() {
        return Err("requested block span is empty or outside the trunk".into());
    }
    let config = Config {
        capacity: settings.capacity,
        max_rows: settings.max_rows,
        max_rollback: settings.max_rollback,
        ..family.config()
    };
    config.validate()?;
    validate_files(family, &config, files)?;
    let mut bytes = 0u64;
    let mut blocks = Vec::with_capacity(span.len());
    for id in span {
        let block = family.block(id)?;
        bytes = bytes
            .checked_add(config.state_bytes(block.mixer)?)
            .ok_or("state byte overflow")?;
        let mut sources = Vec::new();
        let mut expected = config
            .shapes(block)?
            .into_iter()
            .map(|s| (s.name, s))
            .collect::<BTreeMap<_, _>>();
        let prefix = format!("blk.{id}.");
        for (i, f) in files.iter().enumerate() {
            if !f.blocks().any(|b| b == id) {
                continue;
            }
            sources.push(i);
            for name in f.tensor_names() {
                let Some(short) = name.strip_prefix(&prefix) else {
                    continue;
                };
                let s = expected
                    .remove(short)
                    .ok_or_else(|| format!("duplicate or unexpected GGUF tensor {name}"))?;
                let (dtype, k, n, m) = f.tensor_shape(name)?;
                if (k, n, m) != (s.k, s.n, s.m)
                    || !s.linear && !matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
                {
                    return Err(format!("wrong GGUF shape or encoding for {name}"));
                }
                bytes = bytes
                    .checked_add(f.tensor_bytes(name)?)
                    .ok_or("weight byte overflow")?;
            }
        }
        if let Some(name) = expected.keys().next() {
            return Err(format!("missing GGUF tensor {prefix}{name}"));
        }
        blocks.push((block, sources));
    }
    if bytes > settings.max_bytes {
        return Err(format!(
            "segment requires {bytes} bytes, exceeds CPU budget"
        ));
    }
    Ok(Plan {
        config,
        blocks,
        bytes,
    })
}

/// Preflight the same contiguous native block span as [load_segment], with
/// no tensor payload reads. Use u64::MAX for an unconstrained estimate.
pub fn segment_bytes(
    family: Family,
    files: &[Gguf],
    span: Range<usize>,
    settings: Limits,
) -> Result<u64> {
    Ok(plan(family, files, span, settings)?.bytes)
}

pub fn load_segment(
    family: Family,
    files: &mut [Gguf],
    span: Range<usize>,
    settings: Limits,
) -> Result<Segment> {
    let plan = plan(family, files, span, settings)?;
    let mut layers = Vec::with_capacity(plan.blocks.len());
    for (block, sources) in plan.blocks {
        let mut weights = Weights::new();
        for source in sources {
            let partial = files[source].load_block(block.id, settings.max_bytes)?;
            for (name, weight) in partial.map {
                weights.insert(&name, weight)?;
            }
        }
        layers.push((block, weights));
    }
    Segment::new(plan.config, layers)
}

fn expert(name: &str) -> bool {
    matches!(name, "ffn_up_exps.weight" | "ffn_down_exps.weight")
}

/// Replace all resident banks with the peak live matrix pairs.
pub(crate) fn stream_bytes(
    family: Family,
    files: &[Gguf],
    total: u64,
    mode: crate::ExpertRead,
) -> Result<u64> {
    let mut resident = total;
    let mut peak = 0;
    for id in family.routed() {
        let mut pair = 0u64;
        for short in ["ffn_up_exps.weight", "ffn_down_exps.weight"] {
            let name = format!("blk.{id}.{short}");
            let size = files
                .iter()
                .find_map(|f| f.tensor_bytes(&name).ok())
                .ok_or("missing bank")?;
            resident = resident
                .checked_sub(size)
                .ok_or("inconsistent bank budget")?;
            pair += size / family.config().experts as u64;
        }
        peak = peak.max(pair);
    }
    crate::resident::reserved_cost(resident, peak, mode.prefetch(), mode.cache_bytes())
        .ok_or_else(|| "expert working set overflow".into())
}

/// Consumes every handle so no outside seek can race a bank read.
pub(crate) fn stream_segment(
    family: Family,
    mut files: Vec<Gguf>,
    settings: Limits,
    mode: crate::ExpertRead,
) -> Result<Segment> {
    let plan = plan(
        family,
        &files,
        0..family.blocks(),
        Limits {
            max_bytes: u64::MAX,
            ..settings
        },
    )?;
    let handles = files.iter().map(Gguf::share).collect::<Result<Vec<_>>>()?;
    // One cache per target. Never reset the allowance per layer or shard.
    let cache = matches!(mode, crate::ExpertRead::Resident { .. })
        .then(|| crate::residency::Cache::shared(mode.cache_bytes()));
    let mut layers = Vec::new();
    for (block, sources) in plan.blocks {
        let mut weights = Weights::new();
        weights.prefetch = mode.prefetch();
        weights.cache.clone_from(&cache);
        for i in sources {
            let prefix = format!("blk.{}.", block.id);
            let names: Vec<_> = files[i]
                .tensor_names()
                .filter(|name| name.starts_with(&prefix))
                .map(str::to_owned)
                .collect();
            for name in names {
                let short = &name[prefix.len()..];
                if expert(short) {
                    weights
                        .banks
                        .insert(short.into(), files[i].bank(&name, &handles[i])?);
                } else {
                    weights.insert(short, files[i].load_tensor(&name, settings.max_bytes)?)?;
                }
            }
        }
        layers.push((block, weights));
    }
    Segment::new(plan.config, layers)
}

/// Keep global tensors disjoint from the segment budget. Never choose the
/// first matching copy when multiple sources claim the same global.
fn global_source<R: Read + Seek>(files: &[Gguf<R>], name: &str) -> Result<usize> {
    if name.starts_with("blk.") {
        return Err(format!("expected a global tensor, got {name}"));
    }
    let mut sources = files
        .iter()
        .enumerate()
        .filter(|(_, file)| file.tensor_bytes(name).is_ok());
    let (index, _) = sources
        .next()
        .ok_or_else(|| format!("missing global tensor {name}"))?;
    if sources.next().is_some() {
        return Err(format!("duplicate global tensor {name}"));
    }
    Ok(index)
}

/// Check a unique global's `[k, n, m]` shape before allocating its payload.
pub fn global_bytes(files: &[Gguf], name: &str, shape: [usize; 3]) -> Result<u64> {
    let file = &files[global_source(files, name)?];
    let (_, k, n, m) = file.tensor_shape(name)?;
    if [k, n, m] != shape {
        return Err(format!("wrong GGUF shape for global {name}"));
    }
    file.tensor_bytes(name)
}

pub fn global_kind(files: &[Gguf], name: &str) -> Result<DType> {
    Ok(files[global_source(files, name)?].tensor_shape(name)?.0)
}

pub fn global(files: &mut [Gguf], name: &str, limit_bytes: u64) -> Result<Weight> {
    let source = global_source(files, name)?;
    files[source].load_tensor(name, limit_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{self, Cursor, SeekFrom};

    // Advertise the true file length without allocating a multi-GiB layer.
    // No actual weight payload is available to the admission code.
    struct Directory(Cursor<Vec<u8>>, u64);
    impl Read for Directory {
        fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
            self.0.read(b)
        }
    }
    impl Seek for Directory {
        fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
            if to == SeekFrom::End(0) {
                self.0.seek(SeekFrom::Start(self.1))
            } else {
                self.0.seek(to)
            }
        }
    }

    fn text(out: &mut Vec<u8>, value: &str) {
        out.extend((value.len() as u64).to_le_bytes());
        out.extend(value.as_bytes());
    }

    fn fixture(family: Family, id: usize, part: Option<u32>, space: &str) -> Gguf<Directory> {
        let d = family.config();
        let shapes = d.shapes(family.block(id).unwrap()).unwrap();
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.resize(24, 0);
        let mut fields = 0u64;
        if let Some(no) = part {
            for (key, value) in [
                ("split.no", no),
                ("split.count", 2),
                ("split.tensors.count", shapes.len() as u32),
            ] {
                text(&mut out, key);
                out.extend(4u32.to_le_bytes());
                out.extend(value.to_le_bytes());
                fields += 1;
            }
        }
        if part != Some(1) {
            for (key, value) in [
                ("general.architecture", "nemochonk"),
                ("nemochonk.router_bias_space", space),
            ] {
                text(&mut out, key);
                out.extend(8u32.to_le_bytes());
                text(&mut out, value);
                fields += 1;
            }
            for (key, value) in [
                ("block_count", family.blocks()),
                ("context_length", 1048576),
                ("embedding_length", d.width),
                ("hyper_connection.count", 3),
                ("vocab_size", 262144),
                ("attention.head_count", d.heads),
                ("attention.key_length", 256),
                ("attention.value_length", 256),
                ("attention.indexer.head_count", d.index_heads),
                ("attention.indexer.key_length", 128),
                ("attention.indexer.top_k", 2048),
                ("ssm.group_count", d.rnn_heads),
                ("ssm.state_size", 128),
                ("ssm.inner_size", d.rnn_heads * 64),
                ("ssm.conv_kernel", 4),
                ("expert_count", 512),
                ("expert_used_count", 10),
                ("expert_shared_count", 1),
                ("expert_weights_norm", 1),
                ("expert_gating_func", 2),
                ("moe_latent_size", d.latent),
            ] {
                text(&mut out, &format!("nemochonk.{key}"));
                out.extend(4u32.to_le_bytes());
                out.extend((value as u32).to_le_bytes());
                fields += 1;
            }
            for (key, value) in [
                ("attention.layer_norm_rms_epsilon", 1e-5f32),
                ("attention.layer_norm_epsilon", 1e-6),
                ("expert_weights_scale", 3.16),
                ("ssm.decay_min", -20.),
            ] {
                if family == Family::Nano && key == "ssm.decay_min" {
                    continue;
                }
                text(&mut out, &format!("nemochonk.{key}"));
                out.extend(6u32.to_le_bytes());
                out.extend(value.to_le_bytes());
                fields += 1;
            }
            for key in [
                "attention.head_count_kv",
                "feed_forward_length",
                "expert_feed_forward_length",
            ] {
                text(&mut out, &format!("nemochonk.{key}"));
                out.extend(9u32.to_le_bytes());
                out.extend(4u32.to_le_bytes());
                out.extend((family.blocks() as u64).to_le_bytes());
                for i in 0..family.blocks() {
                    let b = family.block(i).unwrap();
                    let value = match key {
                        "attention.head_count_kv" => usize::from(b.mixer == MixerKind::Attention),
                        "feed_forward_length" if b.ffn == Ffn::Dense => d.dense_width,
                        "expert_feed_forward_length" if b.ffn == Ffn::Routed => d.expert_width,
                        _ => 0,
                    };
                    out.extend((value as u32).to_le_bytes());
                }
                fields += 1;
            }
        }
        let mut payload = 0u64;
        let mut count = 0u64;
        for (i, s) in shapes.iter().enumerate() {
            if part.is_some_and(|no| i % 2 != no as usize) {
                continue;
            }
            text(&mut out, &format!("blk.{id}.{}", s.name));
            out.extend(3u32.to_le_bytes());
            for dim in [s.k, s.n, s.m] {
                out.extend((dim as u64).to_le_bytes());
            }
            let (ty, bytes) = if s.m == 512 {
                (39u32, s.k / 32 * 17 * s.n * s.m)
            } else {
                (0u32, s.k * s.n * s.m * 4)
            };
            out.extend(ty.to_le_bytes());
            out.extend(payload.to_le_bytes());
            payload += (bytes as u64).next_multiple_of(32);
            count += 1;
        }
        out[8..16].copy_from_slice(&count.to_le_bytes());
        out[16..24].copy_from_slice(&fields.to_le_bytes());
        let size = (out.len() as u64).next_multiple_of(32) + payload;
        Gguf::parse(Directory(Cursor::new(out), size)).unwrap()
    }

    const LIMITS: Limits = Limits {
        capacity: 4096,
        max_rows: 16,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };

    #[test]
    fn complete_split_flash_block_is_charged_once() {
        let family = Family::Flash;
        let files = [
            fixture(family, 24, Some(1), "logit"),
            fixture(family, 24, Some(0), "logit"),
        ];
        let state = family.config().state_bytes(MixerKind::Recurrent).unwrap();
        let expected = state
            + files
                .iter()
                .map(|f| f.block_bytes(24).unwrap())
                .sum::<u64>();
        assert!(expected > 5 * 1024 * 1024 * 1024u64);
        let exact = Limits {
            max_bytes: expected,
            ..LIMITS
        };
        assert_eq!(plan(family, &files, 24..25, exact).unwrap().bytes, expected);
        assert!(plan(
            family,
            &files,
            24..25,
            Limits {
                max_bytes: expected - 1,
                ..LIMITS
            }
        )
        .is_err());
        assert!(plan(family, &files[..1], 24..25, LIMITS).is_err());
        assert!(plan(family, &files[1..], 24..25, LIMITS).is_err());
        assert!(plan(family, &files, 24..26, LIMITS).is_err());
    }

    #[test]
    fn nano_requires_the_right_router_unique_sources_and_a_valid_span() {
        let family = Family::Nano;
        let files = [
            fixture(family, 3, None, "score"),
            fixture(family, 3, None, "score"),
        ];
        let s = plan(family, &files[..1], 3..4, LIMITS).unwrap();
        assert_eq!(s.bytes, files[0].block_bytes(3).unwrap() + 4096 * 1280);
        assert!(plan(family, &files, 3..4, LIMITS).is_err());
        assert!(plan(family, &files, 3..3, LIMITS).is_err());
        assert!(plan(family, &files, 40..41, LIMITS).is_err());
        assert!(plan(Family::Flash, &files[..1], 3..4, LIMITS).is_err());
        assert!(plan(family, &[fixture(family, 3, None, "logit")], 3..4, LIMITS).is_err());
    }
}
