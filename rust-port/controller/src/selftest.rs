//! Checks a card before its first use. The engine computes a block
//! of each kind of the owner's own model from made-up inputs, and the
//! reference in Rust does the same on the CPU. A pass is kept for exactly this engine, model,
//! card and driver. A failure isn't kept, and it ends the program.
use crate::{crypto, mac, offer::{self, Allowed, Attention}, platform, report::{self, Kernels, Tested, Verdict}, state, Final, Result};
use moenet_reference::{
    gguf::Gguf,
    load::{load_segment, Limits},
    rad::Rad,
    Family, Ffn, MixerKind,
};
use moenet_transport::verify;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    path::Path,
    process::Stdio,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, BufReader},
    process::Command,
    sync::watch,
    time::timeout,
};

/// Another version of this test makes earlier passes worthless.
const VERSION: u32 = 4;
/// Rows per batch, and all rows. The last batch of each run is a short one,
/// so these are batches of 16, 1, 128 and 4 rows. The engine itself repeats
/// every batch, and its last 7 rows once more after taking them back.
const RUNS: [(usize, usize); 2] = [(16, 17), (128, 132)];
const ROWS: usize = 132;
fn row(family: Family) -> usize {
    let d = family.config();
    d.width * d.streams
}
const CAPACITY: usize = 4096;
/// Largest error of a row and of the middle row, as a share of the change
/// that the block makes. If only the last bit of its input changes, the
/// reference differs from itself by up to 0.0086 and 0.0038 (Nano's 28
/// routed blocks, these batches).
const WORST: f64 = 0.03;
const MIDDLE: f64 = 0.008;
/// Host memory of the reference.
const REFERENCE_MIB: u64 = 5 << 10;
/// Passes that stay on disk.
const KEPT: usize = 32;

/// What is tested.
pub struct Subject<'a> {
    pub engine: &'a offer::File,
    pub family: Family,
    pub shards: &'a [offer::File],
    /// The files of single layers instead of the whole model.
    pub layer_files: bool,
    pub expert_slots: Option<usize>,
    /// As in the session's plan for the engine, also with the same path.
    pub device: Value,
    /// The owner's choice of attention kernels.
    pub attention: Option<Attention>,
    /// The owner's decision to go without.
    pub skip: bool,
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
struct Pass {
    passed_s: u64,
    product: String,
    blocks: Vec<usize>,
    kernels: Kernels,
    middle_error: f64,
    worst_error: f64,
}

/// The results for all kernels that a worker's owner allows, by their `path`.
pub type Results = Vec<(String, Tested)>;

/// Tests a worker's cards with each of them. None if the owner stops it.
pub async fn all(folder: &Path, a: &Allowed, stop: watch::Receiver<bool>) -> Result<Option<Results>> {
    let mut all = vec![];
    for path in a.paths() {
        let Some(tested) = each(folder, a.subjects(&path), &stop).await? else { return Ok(None) };
        all.push((path, tested));
    }
    Ok(Some(all))
}

/// One card after the other, and one result for the report.
pub async fn each(folder: &Path, cards: Vec<Subject<'_>>, stop: &watch::Receiver<bool>) -> Result<Option<Tested>> {
    let mut all: Option<Tested> = None;
    for card in cards {
        let Some(t) = check(folder, card, stop.clone()).await? else { return Ok(None) };
        all = Some(all.map_or(t, |a| a.and(t)));
    }
    Ok(all)
}

/// None if the owner stops the program meanwhile.
pub async fn check(folder: &Path, mut s: Subject<'_>, stop: watch::Receiver<bool>) -> Result<Option<Tested>> {
    if s.skip {
        eprintln!("moenet_warning,the owner switched the card's self-test off. Wrong results stay unnoticed");
        return Ok(Some(Tested::SKIPPED));
    }
    let e = s.engine.clone();
    tokio::task::spawn_blocking(move || verify(&e.file, moenet_transport::digest(&e.sha256)?))
        .await?
        .map_err(|_| Final("the engine is missing or changed".into()))?;
    let text = |k: &str| s.device[k].as_str().unwrap_or_default();
    let index = s.device["index"].as_u64().unwrap_or_default().to_string();
    let card = offer::ask(&s.engine.file, &["probe", text("backend"), &index], "").await?;
    if card["product"] != s.device["product"] || card["pci"] != s.device["pci"] {
        return Err(Final("the card isn't the one in the owner's file".into()).into());
    }
    let dir = state::folder(folder).join("selftests");
    std::fs::create_dir_all(&dir)?;
    let file = dir.join(format!("{}.json", identity(&s, &card, &system()?)?));
    let passed = |p: Pass| Ok(Some(Tested { verdict: Verdict::Passed, kernels: Some(p.kernels) }));
    if let Ok(p) = state::load::<Pass>(&file) {
        return passed(p);
    }
    if mac::is(text("backend")) {
        // The owner's limit is for a whole session. This needs less, but the
        // reference takes its part of the same memory.
        let limit = s.device["budget_mib"].as_u64().unwrap_or_default();
        s.device["budget_mib"] = mac::allowance("metal", limit, card["free"].as_u64(), offer::HEADROOM, REFERENCE_MIB)?.into();
    }
    let text = |k: &str| s.device[k].as_str().unwrap_or_default();
    let began = Instant::now();
    eprintln!("moenet_selftest,{},first use with this version. Checks one routed block at a time on the card. It covers short contexts only, up to {} rows", text("product"), ROWS);
    let attention = if s.family == Family::Flash { Some(Attention::Exact) } else { s.attention };
    let pass = match examine(&dir, &s, &kinds(&card, text("path"), attention), stop).await {
        Ok(Some(p)) => p,
        Ok(None) => return Ok(None),
        Err(e) => return Err(Final(format!("this card failed its self-test and isn't used: {e}. Its owner can use it anyway, with \"skip_selftest\": true, but its answers may be wrong")).into()),
    };
    eprintln!("moenet_selftest,passed,{} kernels,{:.0} s,error {:.1e} at most {:.1e},contexts up to {ROWS} rows only: errors that appear only in longer ones stay unnoticed", report::word(&pass.kernels), began.elapsed().as_secs_f64(), pass.middle_error, pass.worst_error);
    state::save(&file, &pass)?;
    thin(&dir);
    passed(pass)
}

/// Everything that could change the card's results.
pub(crate) fn identity(s: &Subject, card: &Value, system: &[String]) -> Result<String> {
    let mut card = card.clone();
    // This one changes all the time.
    card.as_object_mut().ok_or("unexpected answer from the engine")?.remove("free");
    let mut names: Vec<_> = std::env::vars_os()
        .map(|(k, v)| (k.to_string_lossy().into_owned(), v.to_string_lossy().into_owned()))
        .filter(|(k, _)| ["MOENET_", "HSA_", "HIP_", "CUDA_", "SYCL_", "UR_", "ZE_"].iter().any(|p| k.starts_with(p)))
        .collect();
    names.sort();
    let model = if s.layer_files {
        json!(s.shards.iter().map(|f| &f.sha256).collect::<Vec<_>>())
    } else {
        json!(offer::pin(s.family, s.shards)?)
    };
    let all = json!([VERSION, s.engine.sha256, offer::family::name(s.family), model, s.expert_slots, s.device, s.attention, card, names, system]);
    Ok(crypto::text(crypto::sha(all.to_string().as_bytes())))
}

/// The versions of the system and its drivers.
#[cfg(target_os = "macos")]
pub(crate) fn system() -> Result<Vec<String>> {
    // Metal's compiler and driver are parts of macOS. The chip's name is the
    // product. Without the number, an update would go unnoticed.
    Ok(vec![moenet_macos::build()?])
}

#[cfg(not(any(windows, target_os = "macos")))]
pub(crate) fn system() -> Result<Vec<String>> {
    let files = ["/proc/version", "/proc/driver/nvidia/version", "/sys/module/amdgpu/srcversion", "/sys/module/xe/srcversion",
        "/sys/module/i915/srcversion", "/sys/module/nvidia/srcversion"];
    Ok(files.iter().map(|f| std::fs::read_to_string(f).unwrap_or_default()).collect())
}

#[cfg(windows)]
pub(crate) fn system() -> Result<Vec<String>> {
    let root = std::env::var_os("SystemRoot").unwrap_or_default();
    let script = "Get-CimInstance Win32_VideoController | Sort-Object PNPDeviceID | ForEach-Object { $_.PNPDeviceID + ' ' + $_.DriverVersion }; [Environment]::OSVersion.Version.ToString()";
    let out = std::process::Command::new(Path::new(&root).join(r"System32\WindowsPowerShell\v1.0\powershell.exe"))
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .output();
    Ok(vec![out.map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default()])
}

/// The oldest passes make room.
fn thin(dir: &Path) {
    let all = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path());
    let mut all: Vec<_> = all.filter(|f| f.extension().is_some_and(|e| e == "json"))
        .map(|f| (f.metadata().and_then(|m| m.modified()).ok(), f)).collect();
    all.sort();
    for (_, f) in all.iter().rev().skip(KEPT) {
        let _ = std::fs::remove_file(f);
    }
}

/// One routed block with each kind of mixer, if the file has them. They run
/// alone: one block's rounding would hide errors of the other.
fn choose(family: Family, blocks: &[usize]) -> Vec<usize> {
    let kind = |id: usize| family.block(id).ok().filter(|b| b.ffn == Ffn::Routed).map(|b| b.mixer);
    let first = |m| blocks.iter().copied().filter(|id| kind(*id) == Some(m)).min();
    [MixerKind::Attention, MixerKind::Recurrent].into_iter().filter_map(first).collect()
}

fn attends(family: Family, block: usize) -> bool {
    family.block(block).is_ok_and(|b| b.mixer == MixerKind::Attention)
}

/// The attention kernels that a session can ask this card for. None: an engine
/// that can't be told.
pub(crate) fn kinds(card: &Value, path: &str, owner: Option<Attention>) -> Vec<Option<&'static str>> {
    match offer::attention(std::slice::from_ref(card), path, owner) {
        Some(Attention::Precise) => vec![Some("exact"), Some("precise")],
        Some(Attention::Exact) => vec![Some("exact")],
        None => vec![None],
    }
}

pub(crate) fn open(family: Family, files: &[offer::File]) -> moenet_reference::Result<Vec<Gguf>> {
    files.iter().map(|f| {
        if Rad::magic(&f.file)? { Gguf::from_rad(Rad::open(&f.file)?, family) } else { Gguf::open(&f.file) }
    }).collect()
}

/// Made-up activations, always the same: sums of 12 even numbers are nearly
/// normally distributed.
pub(crate) fn inputs(family: Family, rows: usize) -> Vec<f32> {
    let mut noise = 0x6d6f_656e_6574u64;
    let mut next = || {
        noise ^= noise << 13;
        noise ^= noise >> 7;
        noise ^= noise << 17;
        (noise >> 40) as f32 / (1 << 24) as f32
    };
    (0..rows * row(family)).map(|_| (0..12).map(|_| next()).sum::<f32>() - 6.).collect()
}

/// The reference. Smaller batches than the card's give the same numbers here.
fn reference(family: Family, model: &[offer::File], block: usize, x: &[f32], stop: &AtomicBool) -> Result<Vec<f32>> {
    let limits = Limits { capacity: CAPACITY, max_rows: 4, max_rollback: 0, max_bytes: if family == Family::Flash { 8 << 30 } else { 3 << 30 } };
    fn failed(e: impl std::fmt::Display) -> String {
        format!("the reference failed: {e}")
    }
    let mut s = load_segment(family, &mut open(family,model).map_err(failed)?, block..block + 1, limits).map_err(failed)?;
    let mut y = Vec::with_capacity(x.len());
    for x in x.chunks(4 * row(family)) {
        if stop.load(Ordering::Relaxed) {
            return Err("stopped".into());
        }
        y.extend(s.decode(s.end(), x).map_err(failed)?);
    }
    Ok(y)
}

/// The middle and the largest error of a row.
fn judge(family: Family, x: &[f32], right: &[f32], got: &[f32]) -> Result<(f64, f64)> {
    let width = row(family);
    if got.len() != right.len() || x.len() < got.len() || got.is_empty() || !got.len().is_multiple_of(width) {
        return Err("rows are missing in the card's result".into());
    }
    let length = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2)).sum::<f64>().sqrt();
    let rows = x.chunks(width).zip(right.chunks(width)).zip(got.chunks(width));
    let mut all: Vec<f64> = rows.map(|((x, r), g)| length(r, g) / length(r, x)).collect();
    let worst = all.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or_default();
    all.sort_by(f64::total_cmp);
    let middle = all[all.len() / 2];
    // Not a number is never fine.
    if middle <= MIDDLE && worst.1 <= WORST {
        return Ok((middle, worst.1));
    }
    Err(format!("its results differ too much from the CPU's: middle row {middle:.1e} of {MIDDLE}, row {} {:.1e} of {WORST}", worst.0, worst.1).into())
}

async fn examine(dir: &Path, s: &Subject<'_>, kinds: &[Option<&str>], mut stop: watch::Receiver<bool>) -> Result<Option<Pass>> {
    // Another program may test at the same time. What is left of a killed
    // one goes after a day.
    for old in std::fs::read_dir(dir)?.flatten().map(|e| e.path()).filter(|f| f.is_dir()) {
        let age = old.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok());
        if age.is_some_and(|a| a > Duration::from_secs(86_400)) {
            let _ = std::fs::remove_dir_all(old);
        }
    }
    let _awake = platform::awake();
    let dir = dir.join(format!("run-{}", report::session()?));
    std::fs::create_dir(&dir)?;
    let result = async {
        let family = s.family;
        let blocks = choose(family, &open(family, s.shards)?.iter().flat_map(Gguf::blocks).collect::<Vec<_>>());
        if blocks.is_empty() {
            return Err("the model's file has no block for it".into());
        }
        let x = Arc::new(inputs(family, ROWS));
        let end = Ended(Arc::default());
        // On the CPU while the card works.
        // A single Flash expert block already needs several GiB. Serialize
        // its CPU references while the GPU runs, retaining Nano's parallelism.
        let gate = Arc::new(std::sync::Mutex::new(()));
        let right: Vec<_> = blocks.iter().map(|&block| {
            let (model, rows, end, gate) = (s.shards.to_vec(), x.clone(), end.0.clone(), gate.clone());
            tokio::task::spawn_blocking(move || {
                let _one = (family == Family::Flash).then(|| gate.lock().unwrap_or_else(|p| p.into_inner()));
                if end.load(Ordering::Relaxed) { return Err("stopped".into()); }
                reference(family, &model, block, &rows, &end)
            })
        }).collect();
        let mut errors = (0., 0.);
        // The card's other attention kernels need a start of their own. They
        // change nothing in a recurrent block.
        let (mut results, mut chosen) = (vec![], vec![]);
        for (i, kind) in kinds.iter().enumerate() {
            let blocks: Vec<_> = blocks.iter().copied().filter(|b| i == 0 || attends(family, *b)).collect();
            if blocks.is_empty() {
                continue;
            }
            let Some((more, k)) = run(&dir, s, *kind, &blocks, &x, &mut stop).await? else { return Ok(None) };
            results.extend(more);
            chosen.extend(k);
        }
        let kernels = chosen.first().copied().or(Kernels::named(&s.device)).ok_or("the engine doesn't say which kernels it used")?;
        if chosen.iter().any(|k| *k != kernels) {
            return Err("the engine changed its kernels during the test".into());
        }
        for (right, block) in right.into_iter().zip(&blocks) {
            let right = tokio::select! {
                r = right => r??,
                _ = stop.wait_for(|s| *s) => return Ok(None),
            };
            if right.len() != x.len() {
                return Err("the reference failed".into());
            }
            for (_, kind, y) in results.iter().filter(|r| r.0 == *block) {
                let name = kind.filter(|_| attends(family, *block)).map_or(String::new(), |k| format!(" with {k} attention"));
                let (middle, worst) = judge(family, &x, &right[..y.len().min(right.len())], y).map_err(|e| format!("block {block}{name}: {e}"))?;
                eprintln!("moenet_selftest,tested,block {block}{name}, {} rows,error {middle:.1e} at most {worst:.1e}", y.len() / row(family));
                errors = (f64::max(errors.0, middle), f64::max(errors.1, worst));
            }
        }
        let product = s.device["product"].as_str().unwrap_or_default().into();
        Ok(Some(Pass { passed_s: report::now(), product, blocks, kernels, middle_error: errors.0, worst_error: errors.1 }))
    }
    .await;
    let _ = std::fs::remove_dir_all(&dir);
    result
}

/// Ends the reference's threads, however the test ends.
struct Ended(Arc<AtomicBool>);

impl Drop for Ended {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

pub(crate) fn bytes(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A block, the attention kernels' name, and the rows that came out.
type Output<'a> = (usize, Option<&'a str>, Vec<f32>);

/// The results of each of `RUNS` for every block.
/// One start of the engine for all, so that it checks the model's digest only
/// once. It is asked to stop, but never killed: the card
/// may be working.
async fn run<'a>(
    dir: &Path,
    s: &Subject<'_>,
    kind: Option<&'a str>,
    blocks: &[usize],
    x: &[f32],
    stop: &mut watch::Receiver<bool>,
) -> Result<Option<(Vec<Output<'a>>, Vec<Kernels>)>> {
    let mut outputs = vec![];
    let mut files = vec![];
    for &block in blocks {
        for (tile, rows) in RUNS {
            let path = |name: &str| dir.join(format!("{name}-{}-{block}-{tile}", kind.unwrap_or("any")));
            let x = bytes(&x[..rows * row(s.family)]);
            std::fs::write(path("in"), &x)?;
            let mut plan = json!({
                "family": offer::family::name(s.family), "shards": s.shards, "capacity": CAPACITY, "tile": tile, "tokens": vec![1; rows],
                "stages": [{"first": block, "end": block + 1, "device": s.device}],
                "input": {"file": path("in"), "sha256": crypto::text(crypto::sha(&x))},
            });
            if s.layer_files {
                plan["layer_files"] = true.into();
            }
            if let Some(n) = s.expert_slots {
                plan["stages"][0]["expert_slots"] = n.into();
            }
            if let Some(kind) = kind {
                plan["attention"] = kind.into();
            }
            state::save(&path("plan"), &plan)?;
            files.extend([path("plan"), path("out")]);
            outputs.push((block, path("out"), x.len()));
        }
    }
    let mut engine = Command::new(&s.engine.file);
    let ask = platform::engine(&mut engine)?;
    let mut child = engine
        .arg("run")
        .args(files)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|_| "the engine doesn't start")?;
    let log = child.stderr.take().map(|l| tokio::spawn(read(l)));
    let mut stopped = *stop.borrow();
    if stopped {
        ask.ask(&child)?;
    }
    let status = loop {
        tokio::select! {
            r = timeout(Duration::from_secs(60), child.wait()) => match r {
                Ok(r) => break r?,
                Err(_) => eprintln!("moenet_waiting,the self-test still works"),
            },
            _ = stop.wait_for(|s| *s), if !stopped => {
                stopped = true;
                ask.ask(&child)?;
            }
        }
    };
    if stopped {
        return Ok(None);
    }
    let (last, kernels) = match log {
        Some(l) => timeout(Duration::from_secs(5), l).await.ok().and_then(|r| r.ok()).unwrap_or_default(),
        None => Default::default(),
    };
    if !status.success() {
        return Err(format!("the engine ended with {status}: {last}").into());
    }
    let mut all = vec![];
    for (block, out, length) in outputs {
        if std::fs::metadata(&out).map_err(|_| "the engine gave no result")?.len() != length as u64 {
            return Err("rows are missing in the card's result".into());
        }
        let y = std::fs::read(&out)?;
        all.push((block, kind, y.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()));
    }
    Ok(Some((all, kernels)))
}

/// From one line of the engine's log: whether a limit on the experts in the
/// card's memory was tested. Without replaced ones it shows nothing.
fn residency(line: &str) -> Option<String> {
    let all: Vec<_> = line.strip_prefix("expert_residency,")?.split(',').collect();
    let value = |k: &str| all.chunks_exact(2).find(|p| p[0] == k)?[1].parse::<u64>().ok();
    let (block, slots, loads) = (value("block")?, value("slots")?, value("misses")?);
    Some(format!("block {block}, room for {slots}, {loads} loaded, {} replaced", loads.saturating_sub(slots)))
}

/// The engine's last line, and the kernels that it chose, once each in a row.
async fn read(log: impl tokio::io::AsyncRead + Unpin) -> (String, Vec<Kernels>) {
    let mut kernels = vec![];
    let (mut log, mut line, mut last) = (BufReader::new(log), vec![], String::new());
    while let Ok(1..) = (&mut log).take(4096).read_until(b'\n', &mut line).await {
        let text = String::from_utf8_lossy(&line);
        if !text.trim().is_empty() {
            last = text.trim_end().into();
            if let Some(experts) = residency(&last) {
                eprintln!("moenet_selftest,experts,{experts}");
            }
            if let Some(k) = Kernels::chosen(&last).filter(|k| kernels.last() != Some(k)) {
                // More than a few changes say nothing new.
                if kernels.len() < 4 { kernels.push(k); }
            }
        }
        line.clear();
    }
    (last, kernels)
}

#[cfg(test)]
#[path = "selftest_tests.rs"]
mod tests;
