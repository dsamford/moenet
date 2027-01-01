//! `moenet-net session`: asks the connected workers what they offer, divides
//! the layers, and keeps one engine running with that plan. The interface
//! between this program and the engine is described in README.md.
use crate::{
    crypto,
    link::call,
    offer::{self, Assignment, File, Offer, Speed},
    plan::{self, Card, Link, Remote},
    platform,
    rules::pause,
    state, Final, Result,
};
use moenet_transport::verify;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, BufReader},
    process::{Child, ChildStdin, Command},
    sync::{mpsc, watch},
    time::{sleep, timeout},
};

/// The coordinator's owner writes this file.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Session {
    engine: File,
    /// The engine's own configuration for `serve`, without `remote`.
    serve: Value,
    /// Memory on this machine's card for routed layers.
    layers_mib: u64,
    layer_ms: Speed,
    /// "wan" sends 8-bit values, "lan" sends 32-bit values.
    network: String,
    timeout_ms: u64,
    /// Codes of workers that have to take part. Others may.
    #[serde(default)]
    required: Vec<String>,
}

const FAMILY: &str = "nano";
/// So many starts in a row without success end this program.
const TRIES: u32 = 5;
/// A run of this length counts as a success.
const STABLE: Duration = Duration::from_secs(60);
/// A lost worker may come back for so long. Then others may take its layers.
const AWAY: Duration = Duration::from_secs(30);
const LOOK: Duration = Duration::from_secs(5);

impl Session {
    fn open(path: &Path) -> Result<Self> {
        let s: Self = state::load(path)?;
        s.engine.check()?;
        s.layer_ms.check()?;
        offer::check_timeout(s.timeout_ms)?;
        for id in &s.required {
            crypto::parse_code(id)?;
        }
        if !["lan", "wan"].contains(&s.network.as_str()) || s.layers_mib == 0 || s.layers_mib > 1 << 24 {
            return Err("invalid network or layers_mib in the session file".into());
        }
        if s.serve.get("remote").is_some() {
            return Err("`serve` must not contain `remote`. This program writes it".into());
        }
        let p = &s.serve["plan"];
        let stages = p["stages"].as_array().map_or(0, Vec::len);
        if p["family"] != FAMILY || stages != 1 || p["stages"][0]["first"] != 0 || p["stages"][0]["end"] != 40 {
            return Err("`serve.plan` needs family nano and one stage with all 40 blocks".into());
        }
        s.target()?;
        let c = s.capacity()?;
        if c < 4096 || !c.is_power_of_two() {
            return Err("the context has to be a power of two from 4096".into());
        }
        Ok(s)
    }

    fn target(&self) -> Result<&str> {
        let sha = self.serve["plan"]["shards"][0]["sha256"].as_str().ok_or("`serve.plan` names no model")?;
        crypto::digest(sha)?;
        Ok(sha)
    }

    fn capacity(&self) -> Result<u32> {
        let c = self.serve["plan"]["capacity"].as_u64().and_then(|c| c.try_into().ok());
        c.ok_or_else(|| "`serve.plan` has no capacity".into())
    }
}

#[derive(Clone)]
struct Candidate {
    id: String,
    fingerprint: String,
    offer: Offer,
    link: Link,
}

/// A chosen chain. Its files are written only when no engine uses the old ones.
struct Chosen {
    all: Vec<Candidate>,
    ranges: Vec<plan::Range>,
}

/// Connected workers with a fitting offer. The others are named with a reason,
/// but only the first time. Workers that the running engine still uses can't
/// answer now, so their last offer counts.
async fn candidates(folder: &Path, s: &Session, engine: Option<u32>, old: &[Candidate]) -> Result<Vec<Candidate>> {
    let (_, list) = call(folder, json!({"command": "list"})).await?;
    let quiet = !old.is_empty();
    let mut all = vec![];
    for w in list["workers"].as_array().into_iter().flatten() {
        let text = |k: &str| w[k].as_str().unwrap_or_default().to_string();
        let (id, fingerprint) = (text("id"), text("fingerprint"));
        if text("status") == "running" {
            all.extend(old.iter().find(|c| c.id == id && c.fingerprint == fingerprint).cloned());
        }
        if text("status") != "ready" {
            continue;
        }
        let asked = json!({"command": "inspect", "id": id, "peer_sha256": fingerprint});
        let answer = match call(folder, asked).await {
            Ok((_, v)) => v,
            Err(e) => {
                skipped(quiet, &id, &e.to_string());
                continue;
            }
        };
        let offer: Option<Offer> = serde_json::from_value(answer["offer"].clone())?;
        let link: Option<Link> = serde_json::from_value(answer["link"].clone())?;
        let (Some(offer), Some(link)) = (offer, link) else {
            skipped(quiet, &id, "no offer");
            continue;
        };
        let why = if offer.model_sha256 != s.target()? {
            "another model"
        } else if offer.capacity < s.capacity()? {
            "a smaller context"
        } else if !offer::same_engine((engine, &s.engine.sha256), (offer.session, &offer.engine_sha256)) {
            "another engine version"
        } else {
            if !quiet {
                eprintln!(
                    "moenet_offer,{id},{},{} MiB,{:.1} ms,{:.0} Mbit/s to it,{:.0} Mbit/s back",
                    offer.product, offer.budget_mib, link.rtt_ms, link.up_mbps, link.down_mbps
                );
            }
            all.push(Candidate { id, fingerprint, offer, link });
            continue;
        };
        skipped(quiet, &id, why);
    }
    Ok(all)
}

fn skipped(quiet: bool, id: &str, why: &str) {
    if !quiet {
        eprintln!("moenet_skipped,{id},{why}");
    }
}

/// Writes the files of one session and returns the engine's configuration.
fn write(folder: &Path, s: &Session, Chosen { all, ranges }: &Chosen) -> Result<PathBuf> {
    let dir = std::path::absolute(state::folder(folder))?.join("session");
    platform::private_dir(&dir)?;
    let transport = std::env::current_exe()?;
    let transport = json!({"file": transport, "sha256": file_digest(&transport)?});
    let mut remote = vec![];
    let readouts = s.serve["draft"]["strategy"] == "dflash2";
    for (i, r) in ranges.iter().enumerate() {
        let w = &all[r.worker];
        let a = Assignment {
            version: 1,
            family: FAMILY.into(),
            target_sha256: s.target()?.into(),
            first: r.first,
            end: r.end,
            capacity: s.capacity()?,
            network: s.network.clone(),
            readouts,
        };
        let text = serde_json::to_string(&a)?;
        let link = json!({
            "direction": "dial", "protocol": "moenet-prefill/2",
            "plan_sha256": crypto::text(crypto::sha(text.as_bytes())), "peer_sha256": w.fingerprint,
            "state": std::path::absolute(folder)?, "worker": w.id, "timeout_ms": s.timeout_ms, "assignment": text,
        });
        let file = dir.join(format!("link-{i}.json"));
        state::save(&file, &link)?;
        let link = json!({"file": file, "sha256": file_digest(&file)?});
        remote.push(json!({"first": r.first, "end": r.end, "network": s.network, "residual_only": !readouts,
            "endpoint": {"transport": transport, "link": link, "timeout_ms": s.timeout_ms}}));
    }
    let mut config = s.serve.clone();
    config["remote"] = remote.into();
    // A signal would also cut its links, and it would report a failure.
    config["stop_with_stdin"] = true.into();
    let file = dir.join("serve.json");
    state::save(&file, &config)?;
    Ok(file)
}

fn file_digest(path: &Path) -> Result<String> {
    Ok(crypto::text(crypto::sha(&std::fs::read(path)?)))
}

pub async fn run(folder: PathBuf, path: &Path, mut stop: watch::Receiver<bool>) -> Result<()> {
    let s = Session::open(path)?;
    let mut failures = 0;
    let mut next = None;
    loop {
        let began = Instant::now();
        match once(&folder, &s, next.take(), &mut stop).await {
            Ok(None) => return Ok(()),
            Ok(chosen) => {
                next = chosen;
                failures = 0;
                continue;
            }
            Err(e) if e.is::<Final>() => return Err(e),
            Err(e) => eprintln!("moenet_session,failed,{e}"),
        }
        failures = if began.elapsed() > STABLE { 1 } else { failures + 1 };
        if failures >= TRIES {
            return Err(format!("{TRIES} starts in a row failed").into());
        }
        let ms = pause(failures, u32::from_ne_bytes(crypto::random()?));
        tokio::select! {
            _ = sleep(Duration::from_millis(ms)) => (),
            _ = stop.wait_for(|s| *s) => return Ok(()),
        }
    }
}

/// None after the owner's stop, or the chain for the next engine. An engine
/// that ends by itself is an error.
async fn once(folder: &Path, s: &Session, next: Option<Chosen>, stop: &mut watch::Receiver<bool>) -> Result<Option<Chosen>> {
    let chosen = match next {
        Some(c) => c,
        None => tokio::select! {
            r = prepare(folder, s, &[]) => r?,
            _ = stop.wait_for(|s| *s) => return Ok(None),
        },
    };
    let config = write(folder, s, &chosen)?;
    let mut engine = Command::new(&s.engine.file);
    // Ctrl-C in a terminal is for this program only.
    #[cfg(unix)]
    engine.process_group(0);
    let mut child = engine
        .arg("serve")
        .arg(&config)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|_| "the engine doesn't start")?;
    // `wait` would close it, and that means stop.
    let stdin = child.stdin.take();
    let log = child.stderr.take().ok_or("no log from the engine")?;
    let (lost, mut losses) = mpsc::channel(1);
    let serving = Arc::new(AtomicBool::new(false));
    let log = tokio::spawn(follow(log, lost, serving.clone()));
    let next = tokio::select! {
        r = child.wait() => {
            let _ = timeout(Duration::from_secs(5), log).await;
            return Err(format!("the engine ended with {}", r?).into());
        }
        _ = stop.wait_for(|s| *s) => None,
        c = replacement(folder, s, &chosen, &mut losses) => Some(c),
    };
    finish(&mut child, stdin, serving.load(Ordering::Relaxed)).await?;
    let _ = timeout(Duration::from_secs(5), log).await;
    eprintln!("moenet_session,{}", if next.is_some() { "changed" } else { "ok" });
    Ok(next)
}

/// Ends only with a better chain, after a worker was lost and stayed away.
/// Until then the engine keeps its layers, and uses the old links again once
/// the worker is back.
async fn replacement(folder: &Path, s: &Session, chosen: &Chosen, losses: &mut mpsc::Receiver<()>) -> Chosen {
    loop {
        if losses.recv().await.is_none() {
            return std::future::pending().await;
        }
        let mut since = Instant::now();
        loop {
            match all_here(folder, chosen).await {
                Ok(true) => break,
                Ok(false) if since.elapsed() > AWAY => {
                    if let Ok(c) = prepare(folder, s, &chosen.all).await {
                        return c;
                    }
                    since = Instant::now();
                }
                _ => (),
            }
            sleep(LOOK).await;
        }
    }
}

/// Whether every worker of the chain is connected.
async fn all_here(folder: &Path, chosen: &Chosen) -> Result<bool> {
    let (_, list) = call(folder, json!({"command": "list"})).await?;
    let workers = list["workers"].as_array().ok_or("no workers")?;
    let here = |id: &str| workers.iter().any(|w| w["id"] == id && ["ready", "running"].iter().any(|s| w["status"] == *s));
    Ok(chosen.ranges.iter().all(|r| here(&chosen.all[r.worker].id)))
}

async fn prepare(folder: &Path, s: &Session, old: &[Candidate]) -> Result<Chosen> {
    let e = s.engine.clone();
    tokio::task::spawn_blocking(move || verify(&e.file, moenet_transport::digest(&e.sha256)?))
        .await?
        .map_err(|_| Final("the engine is missing or changed".into()))?;
    let all = candidates(folder, s, offer::version(&s.engine.file).await, old).await?;
    if let Some(id) = s.required.iter().find(|id| !all.iter().any(|c| c.id == **id)) {
        return Err(format!("the required worker {id} isn't ready").into());
    }
    if all.is_empty() {
        return Err("no worker is ready".into());
    }
    let card = |mib: u64, speed| Card { budget: mib << 20, speed };
    let remotes = all.iter().map(|c| Remote {
        card: card(c.offer.budget_mib, c.offer.layer_ms.unwrap_or(s.layer_ms)),
        link: c.link,
        required: s.required.contains(&c.id),
    });
    let remotes: Vec<Remote> = remotes.collect();
    let plan = plan::choose(card(s.layers_mib, s.layer_ms), &remotes, s.capacity()?, s.network == "wan")?;
    for r in &plan.ranges {
        eprintln!("moenet_range,{},{},{}", all[r.worker].id, r.first, r.end);
    }
    eprintln!("moenet_estimate,{:.0} ms per round,{:.1} ms per 16 prompt rows", plan.round_ms, plan.batch_ms);
    Ok(Chosen { all, ranges: plan.ranges })
}

/// The engine ends its links in order. It is never killed: a card may be
/// working.
async fn finish(child: &mut Child, stdin: Option<ChildStdin>, serving: bool) -> Result<()> {
    drop(stdin);
    if !serving {
        // While it loads, it doesn't look at its input yet.
        platform::stop(child)?;
    }
    loop {
        match timeout(STABLE, child.wait()).await {
            Ok(r) => {
                return if r?.success() { Ok(()) } else { Err(Final("the engine didn't end in order".into()).into()) }
            }
            Err(_) => eprintln!("moenet_waiting,the engine still works"),
        }
    }
}

/// The engine's log goes to ours. Long lines are cut.
async fn follow(log: impl tokio::io::AsyncRead + Unpin, lost: mpsc::Sender<()>, serving: Arc<AtomicBool>) {
    let mut log = BufReader::new(log);
    let mut line = vec![];
    while let Ok(1..) = (&mut log).take(4096).read_until(b'\n', &mut line).await {
        let text = String::from_utf8_lossy(&line);
        eprintln!("{}", text.trim_end());
        if let Some(address) = text.strip_prefix("serving,") {
            serving.store(true, Ordering::Relaxed);
            eprintln!("moenet_serving,{}", address.trim_end());
        }
        if text.starts_with("remote_lost,") {
            // One waiting message is enough.
            let _ = lost.try_send(());
        }
        line.clear();
    }
}
