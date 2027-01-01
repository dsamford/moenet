//! Qualification-only greedy or sampled generation. Bounded prefill
//! tiles and one persistent KV history, with the vocabulary head on the last
//! device. Stop at EOG, never silently wrap the position or reset a window.
use super::*;
use crate::{open_shards, topology, Plan, VOCAB};
use moenet_reference::prefill::CoordinatorBatch;
use moenet_reference::{readout, tokenizer::Tokenizer};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
    time::Instant,
};
#[path = "remote.rs"]
pub(crate) mod remote;
#[path = "sampling.rs"]
mod sampling;
#[path = "target_prefill.rs"]
mod target_prefill;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    plan: Plan,
    #[serde(default)]
    remote: Vec<remote::Peer>,
    #[serde(default)]
    return_completion: bool,
    draft: Option<draft::speculate::Options>,
    sampling: Option<sampling::Options>,
    pipeline: Option<u32>,
    cap: Option<usize>,
    #[serde(default)]
    prompt: String,
    /// Exact token IDs in place of a text, for comparisons between engines.
    #[serde(default)]
    prompt_ids: Vec<u32>,
}
use crate::device_bounds::generation_fits as valid;

fn option(name: &str) -> Result<Option<String>> {
    std::env::var_os(name)
        .map(|s| s.into_string().map_err(|_| format!("invalid {name}")))
        .transpose()
}

fn prefix_check(setting: Option<&str>, prompt: usize) -> Result<bool> {
    if setting.is_some_and(|s| s != prompt.to_string()) {
        return Err("unexpected MOENET_PREFIX_CHECK token count".into());
    }
    Ok(setting.is_some())
}

fn greedy(logits: &[u8]) -> Result<u32> {
    if logits.len() != VOCAB * 4 {
        return Err("incomplete target logits".into());
    }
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
    Ok(id)
}

/// Bytes of every stage on its owner and helpers, checked against their
/// budgets. The last owner also holds the vocabulary head.
fn price(
    stages: &[Stage],
    family: Family,
    files: &[Gguf],
    limits: Limits,
    head: u64,
) -> Result<Vec<Vec<u64>>> {
    let mut estimates = Vec::new();
    for (i, s) in stages.iter().enumerate() {
        let mut bytes = footprint(s, family, files, limits)?;
        if i + 1 == stages.len() {
            bytes[0] = bytes[0]
                .checked_add(head)
                .ok_or("target head budget overflow")?;
        }
        if bytes[0] > s.device.budget()? {
            return Err(format!(
                "target including vocabulary requires {} bytes on stage {i}",
                bytes[0]
            ));
        }
        estimates.push(bytes);
    }
    Ok(estimates)
}

pub fn run(path: &Path, output: &Path) -> Result<()> {
    let input = File::open(path).map_err(|e| e.to_string())?;
    let Request {
        plan: mut p,
        remote,
        return_completion,
        mut draft,
        sampling,
        pipeline,
        cap,
        prompt,
        prompt_ids,
    } = serde_json::from_reader(input.take(16 << 20)).map_err(|e| e.to_string())?;
    if let Some(options) = sampling {
        options.validate()?;
    }
    let family = match p.family.as_str() {
        "nano" => Family::Nano,
        "flash" => Family::Flash,
        _ => return Err("unsupported target".into()),
    };
    if p.shards.is_empty()
        || !p.tokens.is_empty()
        || p.input.is_some()
        || (p.tile != 0 && p.tile < 8)
        || !p.logits
        || prompt.is_empty() == prompt_ids.is_empty()
    {
        return Err(
            "generation requires complete target, logits, 8+ row tile, prompt and empty token list"
                .into(),
        );
    }
    let setting = option("MOENET_COORDINATOR_ROWS")?;
    let local = target_prefill::Local::policy(
        family,
        remote.is_empty() && pipeline.is_none() && setting.is_none(),
        &p.stages,
        draft.as_ref().map(|d| d.backend()),
    );
    if p.tile >= 512 && draft.is_some() && local == target_prefill::Local::Frame {
        return Err("512+ prompt rows with a draft require local Nano without a pipeline".into());
    }
    let start = Instant::now();
    let mut files = open_shards(&p.shards)?;
    let tok = Tokenizer::open(&p.shards[0].file)?;
    p.tokens = if prompt_ids.is_empty() {
        tok.prompt(&prompt)?
    } else {
        prompt_ids
    };
    if p.tokens.iter().any(|&id| id as usize >= VOCAB) {
        return Err("prompt ID outside the vocabulary".into());
    }
    let cfg = family.config();
    let limits = |rows| Limits {
        capacity: p.capacity,
        max_rows: rows,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    let head_bytes = device_bytes(
        load::global_kind(&files, "output.weight")?,
        load::global_bytes(&files, "output.weight", [cfg.width, VOCAB, 1])?,
    );
    p.stages.last_mut().ok_or("no stages")?.later = head_bytes;
    let automatic = p.tile == 0;
    let shared = match &draft {
        Some(d) if (automatic && local != target_prefill::Local::Frame) || p.tile >= 512 => {
            d.room(&p.stages)?
        }
        _ => None,
    };
    if automatic {
        if local == target_prefill::Local::Cuda {
            for stage in &mut p.stages {
                stage.limit_cuda_prefill()?;
            }
        }
        let mut admit = |rows| -> Result<()> {
            let target = price(&p.stages, family, &files, limits(rows), head_bytes)?;
            if let Some(d) = &mut draft {
                if let Some(room) = shared {
                    d.beside(&p.stages, &target, room)?;
                }
                d.fits(family, &files, p.capacity, rows as u32)?;
            }
            Ok(())
        };
        p.tile = target_prefill::choose(local.ceiling(p.tokens.len()), |rows| {
            admit(rows)
                .inspect_err(|e| eprintln!("prompt_rows_refused,{rows},{e}"))
                .is_ok()
        });
        if local != target_prefill::Local::Frame && p.tile == 16 {
            admit(16)?;
        }
        eprintln!("prompt_rows,{},automatic", p.tile);
    }
    let policy = target_prefill::Prompt::new(family, p.tile, pipeline, setting.as_deref())?;
    topology(&p, family)?;
    remote::place(&mut p, family, &remote)?;
    let audit = prefix_check(option("MOENET_PREFIX_CHECK")?.as_deref(), p.tokens.len())?;
    let cap = cap.unwrap_or(p.capacity - p.tokens.len());
    if !valid(p.tokens.len(), cap, p.capacity) {
        return Err("reserve the complete generation window".into());
    }
    let limits = Limits {
        capacity: p.capacity,
        max_rows: policy.width as usize,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    let stride = cfg.width * cfg.streams;
    for (name, k, n) in [
        ("token_embd.weight", cfg.width, VOCAB),
        ("hc_head_read.weight", cfg.streams, 1),
        ("output_norm.weight", cfg.width, 1),
    ] {
        load::global_bytes(&files, name, [k, n, 1])?;
    }
    let estimates = price(&p.stages, family, &files, limits, head_bytes)?;
    if let Some(d) = &mut draft {
        // Also for a width from the user: refuse before the target loads.
        if !automatic {
            if let Some(room) = shared {
                d.beside(&p.stages, &estimates, room)?;
            }
        }
        d.fits(family, &files, p.capacity, policy.width)?;
    }
    let estimates: Vec<_> = estimates.iter().map(|bytes| bytes[0]).collect();
    eprintln!("generation_allocations,{estimates:?}");
    let embedding = load::global(&mut files, "token_embd.weight", 4 << 30)?;
    let read = load::global(&mut files, "hc_head_read.weight", 1 << 20)?.floats()?;
    let norm = load::global(&mut files, "output_norm.weight", 1 << 20)?.floats()?;
    let head = load::global(&mut files, "output.weight", 4 << 30)?;
    let (kind, head_rows) = device_rows(&head)?;
    let shape = Shape {
        name: "output.weight",
        k: cfg.width,
        n: VOCAB,
        m: 1,
        linear: true,
    };
    if head.encoded().len() != moenet_reference::weights::row_bytes(head.kind(), cfg.width)? * VOCAB
        || limits.max_rows * 10 * cfg.expert_width < VOCAB
    {
        return Err("invalid target head".into());
    }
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
        .upload(&shape, kind, &head_rows, None)?;
    Segment::connect(&mut stages)?;
    let mut draft = draft
        .map(|o| {
            draft::speculate::Coordinator::open(
                o,
                family,
                &mut files,
                &mut stages,
                p.capacity,
                policy.width,
            )
        })
        .transpose()?;
    remote::connect(&p, &mut stages, remote, policy.depth)?;
    let mut out = File::create_new(output).map_err(|e| e.to_string())?;
    let opened = start.elapsed().as_millis();
    let mut pos = 0;
    let mut x = vec![0f32; stride * limits.max_rows];
    let mut residual = vec![];
    let mut evaluate = |tokens: &[u32],
                        stages: &mut [Segment],
                        pos: usize,
                        batch: Option<&CoordinatorBatch>|
     -> Result<Vec<f32>> {
        for (&id, row) in tokens.iter().zip(x.chunks_exact_mut(stride)) {
            spread(&embedding.row(0, id as usize)?, row);
        }
        let input = &x[..stride * tokens.len()];
        match batch {
            Some(batch) => target_prefill::wide(stages, input, batch),
            None => Segment::pipeline(stages, pos, input),
        }
    };
    // Index draws by the next token position. Prefix checks and discarded
    // candidate rows cannot advance a random stream or affect a later pick.
    let decide = |ctx: &mut Engine, rows: &[f32], at: usize, logits: &mut Vec<u8>| {
        let v = readout(rows, &read, &norm, cfg.rms_eps)?;
        sampling::project(ctx, &matrix, &v, at, sampling, audit, logits)
    };
    let mut logits = vec![];
    let mut prefixes = Vec::new();
    // 1: a card takes its next tile once its last one has left. 2: both wait
    // on the card, so that it never stands still. The bits are the same.
    let overlapped = match option("MOENET_LOCAL_OVERLAP")?.as_deref() {
        None | Some("0") => false,
        Some("1" | "2") if policy.width == policy.frame => true,
        Some("1" | "2") => return Err("overlapped prefill has no wider coordinator".into()),
        _ => return Err("invalid MOENET_LOCAL_OVERLAP".into()),
    };
    // Wall time at each 8,192 positions shows how the rate changes with context.
    let progress = |before: usize, after: usize| {
        if before / 8192 != after / 8192 || after == p.tokens.len() {
            eprintln!("prefill_progress,{after},{}", start.elapsed().as_millis());
        }
    };
    if overlapped {
        // Whole tiles keep the serial boundaries. The serial loop below takes
        // the last rows. For DFlash2 these fill its window and it captures
        // their features. MTP gets every earlier tile as it leaves the cards.
        let end = match &draft {
            Some(c) => target_prefill::overlap_end(
                p.tokens.len(),
                limits.max_rows,
                c.window().unwrap_or(1),
            ),
            None => p.tokens.len(),
        };
        for stage in &mut stages {
            stage.ctx.taps = None;
        }
        let mut chunks = p.tokens[..end].chunks(limits.max_rows);
        let mut fed = 0;
        let still = audit || draft.is_some();
        let next = |mut input: Vec<f32>| {
            let Some(chunk) = chunks.next() else {
                return Ok(None);
            };
            let at = fed;
            fed += chunk.len();
            input.resize(stride * chunk.len(), 0.);
            for (&id, row) in chunk.iter().zip(input.chunks_exact_mut(stride)) {
                spread(&embedding.row(0, id as usize)?, row);
            }
            Ok(Some((at, input)))
        };
        let done = |stage: &mut Segment, at: usize, rows: Vec<f32>| {
            let n = rows.len() / stride;
            if at != pos {
                return Err("overlapped tiles left their order".into());
            }
            if audit {
                for end in target_prefill::checkpoints(None, pos, n, p.tokens.len()) {
                    let to = (end - pos) * stride;
                    let id = decide(&mut stage.ctx, &rows[to - stride..to], end, &mut logits)?[0];
                    prefixes.push((end, id, format!("{:x}", Sha256::digest(&logits))));
                }
            }
            if let Some(c) = draft.as_mut().filter(|c| c.window().is_none()) {
                // The earlier stages may be one tile ahead. MTP reads only
                // the last one's output.
                let last = readout(&rows, &read, &norm, cfg.rms_eps)?;
                let chunk = &p.tokens[pos..pos + n];
                c.commit(std::slice::from_mut(stage), chunk, last, 0, 0)?;
            }
            progress(pos, pos + n);
            pos += n;
            Ok(std::mem::replace(&mut residual, rows))
        };
        if super::run_ahead() && Segment::has_boxes(&stages) {
            Segment::overlap_ahead(&mut stages, still, next, done)?;
        } else {
            Segment::overlap(&mut stages, next, done)?;
        }
        if let Some(c) = draft.as_mut().filter(|c| c.window().is_some()) {
            c.skip(&mut stages, pos, p.tokens.len())?;
        }
    }
    // Keep the per-tile wall clock opt-in. Record into memory and serialize
    // only after decode, so a slow stderr reader cannot stall the GPU.
    let mut tiles = std::env::var_os("MOENET_GPU_TIMING")
        .filter(|s| !s.is_empty())
        .map(|_| Vec::with_capacity(p.tokens.len().div_ceil(limits.max_rows)));
    for chunk in p.tokens[pos..].chunks(limits.max_rows) {
        let began = tiles.as_ref().map(|_| start.elapsed());
        let batch = policy.batch(pos, chunk.len())?;
        residual = evaluate(chunk, &mut stages, pos, batch.as_ref())?;
        if audit {
            let ctx = &mut stages.last_mut().unwrap().ctx;
            for at in target_prefill::checkpoints(batch.as_ref(), pos, chunk.len(), p.tokens.len())
            {
                let end = (at - pos) * stride;
                let id = decide(ctx, &residual[end - stride..end], at, &mut logits)?[0];
                prefixes.push((at, id, format!("{:x}", Sha256::digest(&logits))));
            }
        }
        if let Some(c) = &mut draft {
            if pos + chunk.len() != p.tokens.len() {
                let last = readout(&residual, &read, &norm, cfg.rms_eps)?;
                c.commit(&mut stages, chunk, last, 0, 0)?;
            }
        }
        progress(pos, pos + chunk.len());
        if let (Some(times), Some(at)) = (&mut tiles, began) {
            times.push((
                pos,
                chunk.len(),
                at.as_nanos(),
                (start.elapsed() - at).as_nanos(),
            ));
        }
        pos += chunk.len();
    }
    if audit && (prefixes.len() != pos.div_ceil(64) || prefixes.last().map(|p| p.0) != Some(pos)) {
        return Err("incomplete target prefix checkpoints".into());
    }
    let pending = match prefixes.last() {
        Some(p) => p.1,
        None => decide(
            &mut stages.last_mut().unwrap().ctx,
            &residual[residual.len() - stride..],
            pos,
            &mut logits,
        )?[0],
    };
    let prefilled = start.elapsed();
    let mut tokens = vec![pending];
    let mut sha = Sha256::new();
    let mut decode_logits = Sha256::new();
    sha.update(pending.to_le_bytes());
    if audit {
        decode_logits.update(&logits);
    }
    let mut stopped = tok.eog().contains(&pending);
    let mut input = &p.tokens[pos - residual.len() / stride..];
    let mut kept = Vec::new();
    eprintln!(
        "generation_progress,{pos},1,{},{}",
        prefilled.as_millis(),
        stages
            .last()
            .unwrap()
            .ctx
            .gpu
            .free_bytes()
            .unwrap_or_default()
    );
    while !stopped && tokens.len() < cap {
        let anchor = *tokens.last().unwrap();
        let mut batch = vec![anchor];
        if let Some(c) = &mut draft {
            let last = readout(&residual, &read, &norm, cfg.rms_eps)?;
            batch.extend(c.commit(&mut stages, input, last, anchor, cap - tokens.len())?);
        }
        residual = evaluate(&batch, &mut stages, pos, None)?;
        let mut target = vec![];
        let decisions = decide(
            &mut stages.last_mut().unwrap().ctx,
            &residual,
            pos + 1,
            &mut logits,
        )?;
        for (i, id) in decisions.into_iter().enumerate() {
            target.push(id);
            if audit {
                decode_logits.update(&logits[i * VOCAB * 4..(i + 1) * VOCAB * 4]);
            }
            stopped = tok.eog().contains(&id);
            if stopped || batch.get(i + 1) != Some(&id) {
                break;
            }
        }
        let n = match &mut draft {
            Some(c) => c.verify(&mut stages, &batch[1..], &target, pos)?,
            None => 1,
        };
        if n != target.len() {
            return Err("verification consumed an unconfirmed output".into());
        }
        kept.clear();
        kept.extend_from_slice(&batch[..n]);
        input = &kept;
        residual.truncate(n * stride);
        pos += n;
        for id in target {
            tokens.push(id);
            sha.update(id.to_le_bytes());
            if tokens.len().is_multiple_of(128) {
                eprintln!(
                    "generation_progress,{pos},{},{},{}",
                    tokens.len(),
                    start.elapsed().as_millis(),
                    stages
                        .last()
                        .unwrap()
                        .ctx
                        .gpu
                        .free_bytes()
                        .unwrap_or_default()
                );
            }
        }
    }
    let decoded = start.elapsed();
    let exchanges = remote::close(&mut stages)?;
    for stage in &stages {
        stage.audit()?;
    }
    let mut report = json!({"family":p.family,"prompt_tokens":p.tokens.len(),"generated":tokens.len(),"cap":cap,"eog":stopped,
        "batchRows":policy.frame,"batchRowsAutomatic":automatic,"coordinatorRows":policy.width,"pipeline":policy.depth,
        "last_input_exclusive":pos,"token_sha256":format!("{:x}",sha.finalize()),"capacity":p.capacity,"device_bytes":estimates,
        "setup_ms":opened,"prefill_ms":prefilled.as_millis()-opened,"decode_ns":(decoded-prefilled).as_nanos(),"ttft_ns":prefilled.as_nanos(),"wall_ms":start.elapsed().as_millis()});
    if !exchanges.is_empty() {
        report["remote"] = json!(exchanges);
    }
    if let Some(times) = tiles {
        report["prefill_tiles_ns"] = json!(times);
    }
    if let Some(c) = draft {
        report["speculation"] = c.report();
    }
    if let Some(o) = sampling {
        report["sampling"] = json!(o);
    }
    if audit {
        report["prefixes"] = json!(prefixes);
        report["decode_logits_sha256"] = json!(format!("{:x}", decode_logits.finalize()));
    }
    // Keep answer data out of progress logs and out of the measured hot path.
    let summary = report.to_string();
    let result = if return_completion {
        let bytes = tok.decode(&tokens, false)?;
        report["completion"] = completion(&tokens, &bytes);
        Some(report.to_string())
    } else {
        None
    };
    out.write_all(result.as_ref().unwrap_or(&summary).as_bytes())
        .map_err(|e| e.to_string())?;
    println!("{summary}");
    Ok(())
}

fn completion(tokens: &[u32], bytes: &[u8]) -> serde_json::Value {
    // A generation cap can bisect a UTF-8 sequence. Keep the exact IDs in
    // all cases and flag any replacement characters introduced for display.
    let text = String::from_utf8_lossy(bytes);
    let exact = matches!(text, std::borrow::Cow::Borrowed(_));
    json!({"ids":tokens,"text":text,"valid_utf8":exact})
}

#[test]
fn completion_preserves_ids_and_marks_truncated_unicode() {
    let valid = completion(&[9, 2], "π".as_bytes());
    assert_eq!(valid, json!({"ids":[9,2],"text":"π","valid_utf8":true}));
    let cut = completion(&[31], &[0xcf]);
    assert_eq!(cut, json!({"ids":[31],"text":"�","valid_utf8":false}));
}

#[test]
fn reserve_complete_generation() {
    assert!(valid(1_000_000, 48_576, 1 << 20));
    assert!(!valid(1_000_001, 48_576, 1 << 20));
    assert!(!valid(1, usize::MAX, 1 << 20));
    assert!(!valid(0, 2, 4096));
    assert!(!valid(1, 0, 4096));
}

#[test]
fn prefix_audit_requires_the_exact_token_count_and_all_scores() -> Result<()> {
    assert!(!prefix_check(None, 131)?);
    assert!(prefix_check(Some("131"), 131)?);
    for setting in ["", "130", "132", "0131", "131 "] {
        assert!(prefix_check(Some(setting), 131).is_err());
    }
    let mut scores = vec![0u8; VOCAB * 4];
    scores[20..24].copy_from_slice(&f32::MAX.to_le_bytes());
    scores[48..52].copy_from_slice(&f32::MAX.to_le_bytes());
    assert_eq!(greedy(&scores)?, 5);
    assert!(greedy(&scores[..scores.len() - 4]).is_err());
    scores[(VOCAB - 1) * 4..].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(greedy(&scores).is_err());
    Ok(())
}
/// Write an embedding to every stream of its residual row. The fixed width
/// for three streams lets the compiler copy whole vectors.
fn spread(row: &[f32], out: &mut [f32]) {
    let streams = out.len() / row.len();
    if streams == 3 {
        for (v, dst) in row.iter().zip(out.as_chunks_mut::<3>().0) {
            *dst = [*v; 3];
        }
    } else {
        for (v, dst) in row.iter().zip(out.chunks_exact_mut(streams)) {
            dst.fill(*v);
        }
    }
}
