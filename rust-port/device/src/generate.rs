//! One greedy or sampled answer for a request file. Bounded prefill
//! tiles and one persistent KV history, with the vocabulary head on the last
//! device. Stop at EOG, never silently wrap the position or reset a window.
use super::*;
use crate::Plan;
use answer::{limited::Limited, Checked, Loaded, Quiet, Setup, Stop, Turn};
use moenet_reference::{grammar::Spec, tokenizer::Tokenizer};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
    sync::Arc,
    time::Instant,
};
#[path = "answer.rs"]
pub(crate) mod answer;
use crate::driver::r9700::Attention;
pub(crate) use answer::{remote, sampling};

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
    /// A grammar or JSON schema for the answer.
    constraint: Option<Spec>,
    /// Attention kernels. With remote layers both ends have to name the same.
    attention: Option<Attention>,
}
use crate::device_bounds::generation_fits as valid;

fn prefix_check(setting: Option<&str>, prompt: usize) -> Result<bool> {
    if setting.is_some_and(|s| s != prompt.to_string()) {
        return Err("unexpected MOENET_PREFIX_CHECK token count".into());
    }
    Ok(setting.is_some())
}

pub fn run(path: &Path, output: &Path) -> Result<()> {
    let input = File::open(path).map_err(|e| e.to_string())?;
    let Request {
        plan: mut p,
        remote,
        return_completion,
        draft,
        sampling,
        pipeline,
        cap,
        prompt,
        prompt_ids,
        constraint,
        attention,
    } = serde_json::from_reader(input.take(16 << 20)).map_err(|e| e.to_string())?;
    if let Some(options) = sampling {
        options.validate()?;
    }
    answer::family(&p)?;
    if p.shards.is_empty() || !p.tokens.is_empty() || prompt.is_empty() == prompt_ids.is_empty() {
        return Err("generation requires a complete target, prompt and empty token list".into());
    }
    answer::check_layout(&p.stages, p.tile, &remote, draft.as_ref())?;
    let start = Instant::now();
    let (files, checks) = crate::stage::open_target(&p.shards, &p.family, &p.stages)?;
    let tok = Arc::new(Tokenizer::read(checks.first()?)?);
    let rules = match constraint {
        Some(c) => c.rules(tok.clone())?,
        None => None,
    };
    let tokens = if prompt_ids.is_empty() {
        tok.prompt(&prompt)?
    } else {
        prompt_ids
    };
    p.tokens = tokens.clone();
    let audit = prefix_check(
        answer::option("MOENET_PREFIX_CHECK")?.as_deref(),
        tokens.len(),
    )?;
    let cap = cap.unwrap_or(p.capacity.saturating_sub(tokens.len()));
    if !valid(tokens.len(), cap, p.capacity) {
        return Err("reserve the complete generation window".into());
    }
    let (name, capacity) = (p.family.clone(), p.capacity);
    let mut loaded = Loaded::open(
        Setup {
            plan: p,
            remote,
            draft,
            pipeline,
            longest: tokens.len(),
            state_bytes: 0,
            chat_bytes: Some(0),
            many: false,
            attention,
        },
        files,
        &tok,
    )?;
    if let Err(e) = checks.finish() {
        loaded.close()?;
        return Err(e);
    }
    let mut out = File::create_new(output).map_err(|e| e.to_string())?;
    let opened = start.elapsed().as_millis();
    let mut limited = rules.as_ref().map(|r| Limited::new(r, &tokens, sampling));
    let a = loaded.answer(
        Turn {
            prompt: &tokens,
            cap,
            sampling,
            rule: limited.as_mut().map(|l| Checked::new(l)),
            audit,
            newest: None,
            cuts: Default::default(),
            key: None,
            clock: start,
        },
        &mut Quiet,
    )?;
    let negotiated = loaded.remote_rows();
    let exchanges = loaded.close()?;
    let mut sha = Sha256::new();
    for id in &a.tokens {
        sha.update(id.to_le_bytes());
    }
    let [frame, width, depth] = loaded.rows();
    let (prefilled, decoded) = (a.prefilled, a.decoded);
    let mut report = json!({"family":name,"prompt_tokens":tokens.len(),"generated":a.tokens.len(),"cap":cap,"eog":a.stop==Stop::Eog,
        "batchRows":frame,"batchRowsAutomatic":loaded.automatic,"coordinatorRows":width,"pipeline":depth,
        "last_input_exclusive":a.end,"token_sha256":format!("{:x}",sha.finalize()),"capacity":capacity,"device_bytes":loaded.estimates,
        "setup_ms":opened,"prefill_ms":prefilled.as_millis()-opened,"decode_ns":(decoded-prefilled).as_nanos(),"ttft_ns":prefilled.as_nanos(),"wall_ms":start.elapsed().as_millis()});
    if !exchanges.is_empty() {
        report["remote"] = json!(exchanges);
        report["remote_prompt"] = json!(negotiated);
    }
    if let Some(times) = a.tiles {
        report["prefill_tiles_ns"] = json!(times);
    }
    if let Some(c) = loaded.draft_report() {
        report["speculation"] = c;
    }
    if let Some(o) = sampling {
        report["sampling"] = json!(o);
    }
    if let (Some(l), Some(r)) = (&limited, &rules) {
        let c = l.constraint();
        report["constraint"] =
            json!({"counts":c.counts(),"complete":c.complete(),"ignored":r.ignored});
        if let Stop::Rule(why) = &a.stop {
            report["constraint"]["stopped"] = json!(why);
        }
    }
    if audit {
        report["prefixes"] = json!(a.prefixes);
        report["decode_logits_sha256"] = json!(a.decode_logits);
    }
    let tokens = a.tokens;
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
fn prefix_audit_requires_the_exact_token_count() -> Result<()> {
    assert!(!prefix_check(None, 131)?);
    assert!(prefix_check(Some("131"), 131)?);
    for setting in ["", "130", "132", "0131", "131 "] {
        assert!(prefix_check(Some(setting), 131).is_err());
    }
    Ok(())
}
