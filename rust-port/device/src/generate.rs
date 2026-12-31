//! Qualification-only incremental greedy target generation. Bounded prefill
//! tiles and one persistent KV history, with the vocabulary GEMV on the last
//! device. Stop at EOG, never silently wrap the position or reset a window.
use super::*;
use crate::{topology, verify, Plan, VOCAB};
use moenet_reference::{readout, tokenizer::Tokenizer};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
    time::Instant,
};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    plan: Plan,
    cap: Option<usize>,
    prompt: String,
}
use crate::device_bounds::generation_fits as valid;

pub fn run(path: &Path, output: &Path) -> Result<()> {
    let input = File::open(path).map_err(|e| e.to_string())?;
    let Request {
        plan: mut p,
        cap,
        prompt,
    } = serde_json::from_reader(input.take(16 << 20)).map_err(|e| e.to_string())?;
    let family = match p.family.as_str() {
        "nano" => Family::Nano,
        "flash" => Family::Flash,
        _ => return Err("unsupported target".into()),
    };
    if p.shards.is_empty()
        || !p.tokens.is_empty()
        || p.input.is_some()
        || p.tile < 8
        || !p.logits
        || prompt.is_empty()
    {
        return Err(
            "generation requires complete target, logits, 8+ row tile, prompt and empty token list"
                .into(),
        );
    }
    let start = Instant::now();
    let mut files = vec![];
    for shard in &p.shards {
        verify(&shard.file, &shard.sha256)?;
        #[cfg(windows)]
        files.push(Gguf::open_mapped(&shard.file)?);
        #[cfg(not(windows))]
        files.push(Gguf::open(&shard.file)?);
    }
    let tok = Tokenizer::open(&p.shards[0].file)?;
    p.tokens = tok.prompt(&prompt)?;
    topology(&p, family)?;
    let cap = cap.unwrap_or(p.capacity - p.tokens.len());
    if !valid(p.tokens.len(), cap, p.capacity) {
        return Err("reserve the complete generation window".into());
    }
    let cfg = family.config();
    let limits = Limits {
        capacity: p.capacity,
        max_rows: p.tile,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    let stride = cfg.width * cfg.streams;
    let embedding = load::global(&mut files, "token_embd.weight", 4 << 30)?;
    let read = load::global(&mut files, "hc_head_read.weight", 1 << 20)?.floats()?;
    let norm = load::global(&mut files, "output_norm.weight", 1 << 20)?.floats()?;
    let head = load::global(&mut files, "output.weight", 4 << 30)?;
    let kind = dtype(head.kind())?;
    let shape = Shape {
        name: "output.weight",
        k: cfg.width,
        n: VOCAB,
        m: 1,
        linear: true,
    };
    if head.encoded().len() != moenet_reference::weights::row_bytes(head.kind(), cfg.width)? * VOCAB
        || p.tile * 10 * cfg.expert_width < VOCAB
    {
        return Err("invalid target head".into());
    }
    let mut estimates = Vec::new();
    for (i, s) in p.stages.iter().enumerate() {
        let mut bytes = preflight(s, family, &files, limits)?;
        if i + 1 == p.stages.len() {
            bytes += head.encoded().len() as u64
        }
        if bytes > s.device.budget()? {
            return Err(format!(
                "target including vocabulary requires {bytes} bytes on stage {i}"
            ));
        }
        estimates.push(bytes);
    }
    eprintln!("generation_allocations,{estimates:?}");
    let mut out = File::create_new(output).map_err(|e| e.to_string())?;
    let mut stages = vec![];
    let mut used = BTreeSet::new();
    for s in &p.stages {
        stages.push(Segment::new(
            s,
            family,
            &mut files,
            limits,
            p.stages.len() > 1 || !s.helpers.is_empty(),
            &mut used,
        )?);
    }
    let matrix = stages
        .last_mut()
        .unwrap()
        .ctx
        .upload(&shape, kind, head.encoded(), None)?;
    let opened = start.elapsed().as_millis();
    let mut pos = 0;
    let mut x = vec![0f32; stride * p.tile];
    let mut residual = vec![];
    let mut evaluate = |tokens: &[u32], stages: &mut [Segment], pos: usize| -> Result<Vec<f32>> {
        for (&id, row) in tokens.iter().zip(x.chunks_exact_mut(stride)) {
            for (v, dst) in embedding
                .row(0, id as usize)?
                .iter()
                .zip(row.chunks_exact_mut(cfg.streams))
            {
                dst.fill(*v);
            }
        }
        Segment::pipeline(stages, pos, &x[..stride * tokens.len()])
    };
    for chunk in p.tokens.chunks(p.tile) {
        residual = evaluate(chunk, &mut stages, pos)?;
        pos += chunk.len();
    }
    let prefilled = start.elapsed().as_millis();
    let mut tokens = Vec::new();
    let mut logits = vec![0u8; VOCAB * 4];
    let mut sha = Sha256::new();
    let mut stopped = false;
    for _ in 0..cap {
        let ctx = &mut stages.last_mut().unwrap().ctx;
        let s = ctx.s;
        let v = readout(
            &residual[residual.len() - stride..],
            &read,
            &norm,
            cfg.rms_eps,
        )?;
        ctx.gpu.write(ctx.arena, s.x as usize * 4, raw(&v))?;
        ctx.project(&matrix, s.x, s.hidden, VOCAB as u32, 1, 0, false)?;
        ctx.gpu
            .read(ctx.arena, s.hidden as usize * 4, &mut logits)?;
        let mut best = f32::NEG_INFINITY;
        let mut id = 0u32;
        for (j, word) in logits.chunks_exact(4).enumerate() {
            let z = f32::from_le_bytes(word.try_into().unwrap());
            if !z.is_finite() {
                return Err("nonfinite target logit".into());
            }
            if z > best {
                best = z;
                id = j as u32;
            }
        }
        sha.update(id.to_le_bytes());
        tokens.push(id);
        if tokens.len() % 128 == 0 || tokens.len() == 1 {
            eprintln!(
                "generation_progress,{pos},{},{},{}",
                tokens.len(),
                start.elapsed().as_millis(),
                ctx.gpu.free_bytes().unwrap_or_default()
            );
        }
        stopped = tok.eog().contains(&id);
        if stopped || tokens.len() == cap {
            break;
        }
        residual = evaluate(&[id], &mut stages, pos)?;
        pos += 1;
    }
    for stage in &stages {
        stage.audit()?;
    }
    let report = json!({"family":p.family,"prompt_tokens":p.tokens.len(),"generated":tokens.len(),"cap":cap,"eog":stopped,
        "last_input_exclusive":pos,"token_sha256":format!("{:x}",sha.finalize()),"capacity":p.capacity,"device_bytes":estimates,
        "setup_ms":opened,"prefill_ms":prefilled-opened,"wall_ms":start.elapsed().as_millis()});
    out.write_all(report.to_string().as_bytes())
        .map_err(|e| e.to_string())?;
    println!("{report}");
    Ok(())
}

#[test]
fn reserve_complete_generation() {
    assert!(valid(1_000_000, 48_576, 1 << 20));
    assert!(!valid(1_000_001, 48_576, 1 << 20));
    assert!(!valid(1, usize::MAX, 1 << 20));
    assert!(!valid(0, 2, 4096));
    assert!(!valid(1, 0, 4096));
}
