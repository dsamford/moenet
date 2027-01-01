//! What a worker's owner allows, and how a coordinator's request becomes the
//! engine's start file. Only the owner names programs, files and cards.
use crate::{crypto, report, session_rules, state, wire::LIMITS, Result};
use moenet_reference::Family;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::{process::Command, time::timeout};

/// What the engine keeps free on every card.
const HEADROOM: u64 = 2 << 30;
const PROBE: Duration = Duration::from_secs(60);

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct File {
    pub file: PathBuf,
    pub sha256: String,
}

impl File {
    pub fn check(&self) -> Result<()> {
        crypto::digest(&self.sha256)?;
        if !self.file.is_absolute() || !self.file.is_file() {
            return Err("expected an absolute path of an existing file".into());
        }
        Ok(())
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Device {
    pub backend: String,
    pub index: usize,
    pub product: String,
    pub pci: String,
    pub budget_mib: u64,
}

/// The owner's file for `work --offer`.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Allowed {
    pub engine: File,
    /// The target's GGUF. The engine checks its digest at every start.
    pub model: File,
    pub device: Device,
    /// The largest context.
    pub capacity: u32,
    /// Host memory for waiting batches.
    pub available_mib: u64,
    #[serde(default)]
    pub layer_ms: Option<Speed>,
}

/// Time of one layer: 16 prompt rows, and a short batch of an answer.
#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
pub struct Speed {
    pub prompt: f64,
    pub answer: f64,
}

impl Speed {
    pub fn check(self) -> Result<Self> {
        let fine = |v: f64| (0.001..=10_000.).contains(&v);
        if fine(self.prompt) && fine(self.answer) { Ok(self) } else { Err("invalid layer_ms".into()) }
    }
}

/// What the worker tells its coordinator. No paths, no PCI address.
#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Offer {
    pub engine_sha256: String,
    /// Version of the engine's messages, if the engine reports one.
    pub session: Option<u32>,
    pub model_sha256: String,
    pub product: String,
    /// Free now, and allowed by the owner.
    pub budget_mib: u64,
    pub capacity: u32,
    pub layer_ms: Option<Speed>,
}

impl Offer {
    /// A member wrote this, but it still gets into logs and sums.
    pub fn check(self) -> Result<Self> {
        crypto::digest(&self.engine_sha256)?;
        crypto::digest(&self.model_sha256)?;
        self.layer_ms.map(Speed::check).transpose()?;
        let printable = self.product.bytes().all(|b| b == b' ' || b.is_ascii_graphic());
        if self.product.len() > 128 || !printable || self.budget_mib > 1 << 24 {
            return Err("invalid offer".into());
        }
        Ok(self)
    }
}

/// The coordinator's request. Its exact bytes are the session's plan, and
/// their SHA-256 is the `plan_sha256` that the engine's link names.
#[derive(Clone, Serialize, Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Assignment {
    pub version: u32,
    pub family: String,
    pub target_sha256: String,
    /// Model blocks, as in the engine's stages.
    pub first: usize,
    pub end: usize,
    pub capacity: u32,
    pub network: String,
    /// Only the DFlash2 drafter needs the states inside of the range.
    pub readouts: bool,
    /// The session's random number, for its report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
}

/// Cuts between routed layers as model blocks.
pub fn block(layer: usize) -> Option<usize> {
    let routed = Family::Nano.routed();
    routed.get(layer).copied().or((layer == routed.len()).then_some(38))
}

fn layer(block: usize) -> Option<usize> {
    (0..=Family::Nano.routed().len()).find(|&l| self::block(l) == Some(block))
}

impl Allowed {
    pub fn open(path: &Path) -> Result<Self> {
        let a: Self = state::load(path)?;
        a.engine.check()?;
        a.model.check()?;
        a.layer_ms.map(Speed::check).transpose()?;
        let d = &a.device;
        if d.budget_mib == 0 || d.budget_mib > 1 << 24 || d.product.is_empty() || d.pci.is_empty() || d.backend.starts_with('-') {
            return Err("invalid device in the offer".into());
        }
        if a.capacity < 4096 || !a.capacity.is_power_of_two() || a.available_mib == 0 || a.available_mib > 1 << 24 {
            return Err("invalid capacity or available_mib in the offer".into());
        }
        Ok(a)
    }

    pub async fn verify(&self) -> Result<()> {
        let e = self.engine.clone();
        tokio::task::spawn_blocking(move || moenet_transport::verify(&e.file, moenet_transport::digest(&e.sha256)?)).await?
    }

    /// The owner's limit, or less if the card has less free memory.
    async fn budget(&self) -> Result<u64> {
        let d = &self.device;
        let v = ask(&self.engine.file, &["probe", &d.backend, &d.index.to_string()]).await?;
        if v["product"] != d.product.as_str() || v["pci"] != d.pci.as_str() {
            return Err("the card isn't the one in the offer".into());
        }
        let free = match v["free"].as_u64() {
            Some(n) => n.saturating_sub(HEADROOM) >> 20,
            None => d.budget_mib,
        };
        match d.budget_mib.min(free) {
            0 => Err("the card has no free memory".into()),
            n => Ok(n),
        }
    }

    pub async fn offer(&self) -> Result<Offer> {
        self.verify().await?;
        Offer {
            engine_sha256: self.engine.sha256.clone(),
            session: version(&self.engine.file).await,
            model_sha256: self.model.sha256.clone(),
            product: self.device.product.clone(),
            budget_mib: self.budget().await?,
            capacity: self.capacity,
            layer_ms: self.layer_ms,
        }
        .check()
    }

    /// Refuses every request outside of the offer.
    pub fn accept(&self, text: &str) -> Result<Assignment> {
        let a: Assignment = serde_json::from_str(text).map_err(|_| "invalid assignment")?;
        let n = Family::Nano.routed().len();
        let (Some(first), Some(end)) = (layer(a.first), layer(a.end)) else {
            return Err("the assignment cuts through a layer".into());
        };
        if a.version != 1 || a.family != "nano" || !["lan", "wan"].contains(&a.network.as_str()) {
            return Err("unsupported assignment".into());
        }
        a.session.as_deref().map(report::check_session).transpose()?;
        if a.target_sha256 != self.model.sha256 {
            return Err("the assignment is for another model".into());
        }
        if !session_rules::allowed(first, end, n, a.capacity, self.capacity) {
            return Err("the assignment is outside of what the owner allows".into());
        }
        Ok(a)
    }

    /// The engine's start file.
    pub async fn admission(&self, a: &Assignment) -> Result<Value> {
        let d = &self.device;
        Ok(json!({
            "family": "nano",
            "shards": [self.model],
            "stage": {"first": a.first, "end": a.end, "device": {"backend": d.backend, "index": d.index,
                "product": d.product, "pci": d.pci, "budget_mib": self.budget().await?}},
            "capacity": a.capacity, "rows": 16, "rollback": 7, "prompt_tokens": 0,
            "depth": "auto", "prefillWindowRows": 2048, "peers": [{"v": 1, "rows": 2048}],
            "host_cards": 1, "available_bytes": self.available_mib << 20,
            "dflash2_target_sha256": a.target_sha256, "network": a.network, "residual_only": !a.readouts,
        }))
    }
}

/// One JSON line from a short run of the engine.
async fn ask(exe: &Path, args: &[&str]) -> Result<Value> {
    let run = Command::new(exe).args(args).stdin(std::process::Stdio::null()).output();
    // Not killed after the time limit: it may be inside a card's driver.
    let out = timeout(PROBE, tokio::spawn(run)).await.map_err(|_| "the engine doesn't answer")???;
    if !out.status.success() || out.stdout.len() > 64 << 10 {
        return Err("the engine's check of the card failed".into());
    }
    serde_json::from_slice(&out.stdout).map_err(|_| "unexpected answer from the engine".into())
}

/// None for an engine without this command.
pub async fn version(exe: &Path) -> Option<u32> {
    let v = ask(exe, &["version"]).await.ok()?;
    v["session"].as_u64().and_then(|n| n.try_into().ok())
}

/// Both ends must speak the same messages. Engines without a version have to
/// be the same file.
pub fn same_engine(a: (Option<u32>, &str), b: (Option<u32>, &str)) -> bool {
    match (a.0, b.0) {
        (Some(x), Some(y)) => x == y,
        (None, None) => a.1 == b.1,
        _ => false,
    }
}

pub fn check_timeout(ms: u64) -> Result<u64> {
    if LIMITS.contains(&ms) { Ok(ms) } else { Err("timeout_ms must be between 1000 and 600000".into()) }
}
