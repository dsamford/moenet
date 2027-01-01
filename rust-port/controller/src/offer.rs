//! What a worker's owner allows, and how a coordinator's request becomes the
//! engine's start file. Only the owner names programs, files and cards.
use crate::{class::Format, crypto, report, selftest::Subject, session_rules, state, wire::LIMITS, Result};
use moenet_reference::{prefill, Family};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::{io::AsyncWriteExt, process::Command, time::timeout};

/// What the engine keeps free on every card.
pub const HEADROOM: u64 = 2 << 30;
const PROBE: Duration = Duration::from_secs(60);

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct File {
    pub file: PathBuf,
    pub sha256: String,
}

pub mod family {
    use super::Family;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn nano() -> Family {
        Family::Nano
    }

    pub fn is_nano(f: &Family) -> bool {
        *f == Family::Nano
    }

    pub fn name(f: Family) -> &'static str {
        match f {
            Family::Nano => "nano",
            Family::Flash => "flash",
        }
    }

    pub fn serialize<S: Serializer>(f: &Family, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(name(*f))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Family, D::Error> {
        match String::deserialize(d)?.as_str() {
            "nano" => Ok(Family::Nano),
            "flash" => Ok(Family::Flash),
            _ => Err(serde::de::Error::custom("expected nano or flash")),
        }
    }
}

fn files<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Vec<File>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Model {
        Single(File),
        Shards(Vec<File>),
    }
    Ok(match Model::deserialize(d)? {
        Model::Single(f) => vec![f],
        Model::Shards(files) => files,
    })
}

pub fn pin(family: Family, files: &[File]) -> Result<String> {
    let hashes = files.iter().map(|f| f.sha256.as_str()).collect::<Vec<_>>();
    Ok(moenet_reference::target_pin(family, &hashes)?)
}

impl File {
    pub async fn verify(&self) -> Result<()> {
        let e = self.clone();
        tokio::task::spawn_blocking(move || moenet_transport::verify(&e.file, moenet_transport::digest(&e.sha256)?)).await?
    }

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
    /// Kernels that a coordinator may ask for.
    #[serde(default = "paths")]
    pub paths: Vec<String>,
}

fn paths() -> Vec<String> {
    vec!["auto".into()]
}

/// The engine's names for its kernels.
pub fn known_path(name: &str) -> bool {
    ["auto", "matrix", "direct"].contains(&name)
}

/// Which attention kernels calculate. All machines of a chain use the same.
#[derive(Clone, Copy, Serialize, Deserialize, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum Attention {
    /// The same bits as the portable kernels. Every engine has them.
    #[default]
    Exact,
    /// Faster on some cards, with other small differences.
    Precise,
}

impl Attention {
    /// The only place that says over which links a kind may be used. `precise`
    /// has passed the questions, but not together with 8-bit values.
    pub fn fits(self, network: &str) -> bool {
        self == Self::Exact || network == "lan"
    }

    pub fn is_exact(&self) -> bool {
        *self == Self::Exact
    }
}

/// The best kind that this card may use, from the engine's `probe`. None for
/// an engine that can't be told, which always uses the exact kernels.
pub fn attention(probe: &Value, path: &str, owner: Option<Attention>) -> Option<Attention> {
    let all = probe["attention"].as_array()?;
    // The engine refuses a start file that contradicts these.
    let own = ["MOENET_GFX1201", "MOENET_KERNELS"].iter().any(|k| std::env::var_os(k).is_some());
    let precise = all.iter().any(|k| k == "precise") && path != "direct" && owner != Some(Attention::Exact) && !own;
    Some(if precise { Attention::Precise } else { Attention::Exact })
}

/// The owner's file for `work --offer`.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Allowed {
    pub engine: File,
    #[serde(default = "family::nano", with = "family")]
    pub family: Family,
    /// One Nano file or all three Flash shards in order. The engine checks each digest at start.
    #[serde(deserialize_with = "files")]
    pub model: Vec<File>,
    /// Optional expert residency limit per routed layer, set only by the card owner.
    #[serde(default)]
    pub expert_slots: Option<usize>,
    pub device: Device,
    /// The largest context.
    pub capacity: u32,
    /// Host memory for waiting batches.
    pub available_mib: u64,
    #[serde(default)]
    pub layer_ms: Option<Speed>,
    /// Most prompt rows at once. Fewer leave room for a little more context.
    #[serde(default = "rows")]
    pub tile_rows: u32,
    /// Host memory for the states of the coordinator's conversations.
    #[serde(default)]
    pub states_mib: Option<u64>,
    /// Host memory for its waiting conversations.
    #[serde(default)]
    pub chats_mib: Option<u64>,
    /// True: the owner goes without the card's test before its first use.
    #[serde(default)]
    pub skip_selftest: bool,
    /// "exact" keeps the faster attention kernels out.
    #[serde(default)]
    pub attention: Option<Attention>,
}

impl Allowed {
    /// What an assignment may cost apart from the card, for the owner's log.
    /// The engine sets the last two itself if they are missing.
    pub fn memory(&self) -> String {
        let chats = match self.chats_mib {
            Some(n) => n.to_string(),
            None => format!("a quarter of the free memory (at most {CHATS})"),
        };
        format!("{} for batches + {} for states + {chats} for waiting chats", self.available_mib, self.states_mib.unwrap_or(STATES))
    }
}

/// The engine's own limits in MiB, see SERVICE.md.
const STATES: u64 = 1024;
const CHATS: u64 = 4096;

pub fn rows() -> u32 {
    512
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
    #[serde(default = "family::nano", with = "family", skip_serializing_if = "family::is_nano")]
    pub family: Family,
    pub engine_sha256: String,
    /// Version of the engine's messages, if the engine reports one.
    pub session: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flash_remote: Option<u32>,
    pub model_sha256: String,
    pub product: String,
    /// Free now, and allowed by the owner.
    pub budget_mib: u64,
    pub capacity: u32,
    pub layer_ms: Option<Speed>,
    pub paths: Vec<String>,
    /// The best kind that a coordinator may ask for. Older programs don't know
    /// the word, so the usual one isn't sent.
    #[serde(default, skip_serializing_if = "Attention::is_exact")]
    pub attention: Attention,
    /// For each context from 4096 up to `capacity`, doubled each time.
    pub reach: Vec<Vec<usize>>,
}

/// Contexts of `reach`.
fn contexts(capacity: u32) -> Vec<u32> {
    (12..32).map(|b| 1 << b).take_while(|c| *c <= capacity).collect()
}

impl Offer {
    /// For each layer, where the longest range from there ends that fits.
    pub fn ends(&self, capacity: u32) -> Option<&Vec<usize>> {
        let at = contexts(self.capacity).iter().position(|c| *c == capacity)?;
        self.reach.get(at)
    }

    /// A member wrote this, but it still gets into logs and sums.
    pub fn check(self) -> Result<Self> {
        crypto::digest(&self.engine_sha256)?;
        crypto::digest(&self.model_sha256)?;
        self.layer_ms.map(Speed::check).transpose()?;
        let printable = self.product.bytes().all(|b| b == b' ' || b.is_ascii_graphic());
        if !(1..=3).contains(&self.paths.len()) || !self.paths.iter().all(|p| known_path(p)) {
            return Err("unknown kernels in the offer".into());
        }
        if !(4096..=1_048_576).contains(&self.capacity) || !self.capacity.is_power_of_two() || self.product.len() > 128 || !printable || self.budget_mib > 1 << 24 {
            return Err("invalid offer".into());
        }
        check_version(self.family,self.session,self.flash_remote)?;
        if self.family == Family::Flash && self.attention != Attention::Exact {
            return Err("Flash requires exact attention".into());
        }
        let n = self.family.routed().len();
        if self.reach.len() != contexts(self.capacity).len() || !self.reach.iter().all(|e| session_rules::sound(e, n)) {
            return Err("invalid list of layers in the offer".into());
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
    #[serde(with = "family")]
    pub family: Family,
    pub target_sha256: String,
    /// Model blocks, as in the engine's stages.
    pub first: usize,
    pub end: usize,
    pub capacity: u32,
    pub network: String,
    /// Flash keeps network locality independent of representation. Nano uses the v1 convention.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link_format: Option<Format>,
    /// Only the DFlash2 drafter needs the states inside of the range.
    pub readouts: bool,
    /// One of the kernels that the owner allows.
    pub path: String,
    /// The session's random number, for its report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
    #[serde(default, skip_serializing_if = "Attention::is_exact")]
    pub attention: Attention,
}

/// Cuts between routed layers as model blocks.
pub fn block(family: Family, layer: usize) -> Option<usize> {
    let routed = family.routed();
    routed.get(layer).copied().or((layer == routed.len()).then_some(family.blocks() - 2))
}

fn layer(family: Family, block: usize) -> Option<usize> {
    (0..=family.routed().len()).find(|&l| self::block(family, l) == Some(block))
}

impl Allowed {
    pub fn open(path: &Path) -> Result<Self> {
        let a: Self = state::load(path)?;
        a.engine.check()?;
        pin(a.family, &a.model)?;
        for shard in &a.model {
            shard.check()?;
        }
        if a.family == Family::Flash && a.attention == Some(Attention::Precise) {
            return Err("Flash requires exact attention".into());
        }
        if a.expert_slots.is_some_and(|n| !(1..=a.family.config().experts).contains(&n)) {
            return Err("invalid expert_slots in the offer".into());
        }
        a.layer_ms.map(Speed::check).transpose()?;
        let d = &a.device;
        if d.budget_mib == 0 || d.budget_mib > 1 << 24 || d.product.is_empty() || d.pci.is_empty() || d.backend.starts_with('-') {
            return Err("invalid device in the offer".into());
        }
        if !(1..=3).contains(&d.paths.len()) || !d.paths.iter().all(|p| known_path(p)) {
            return Err("`paths` may name auto, matrix and direct".into());
        }
        if !(4096..=1_048_576).contains(&a.capacity) || !a.capacity.is_power_of_two() || a.available_mib == 0 || a.available_mib > 1 << 24 {
            return Err("invalid capacity or available_mib in the offer".into());
        }
        if !(16..=1024).contains(&a.tile_rows) || !a.tile_rows.is_power_of_two() {
            return Err("tile_rows must be a power of two from 16 to 1024".into());
        }
        if a.states_mib.max(a.chats_mib).is_some_and(|m| m > 1 << 24) {
            return Err("invalid states_mib or chats_mib in the offer".into());
        }
        a.quoted_rows()?;
        Ok(a)
    }

    /// Mirror the engine's FP32 host queue reservation. The credit window and
    /// the two named tile buffers are independent of the WAN representation.
    fn quoted_rows(&self) -> Result<u32> {
        if self.family == Family::Nano {
            return Ok(self.tile_rows);
        }
        let queue = std::env::var_os("MOENET_PREFILL_QUEUE_MIB").map(|v| {
            v.to_str().and_then(|s| s.parse().ok()).ok_or("invalid MOENET_PREFILL_QUEUE_MIB")
        }).transpose()?.unwrap_or(prefill::DEFAULT_QUEUE_MIB);
        self.flash_rows(queue)
    }

    fn flash_rows(&self, queue: u32) -> Result<u32> {
        let local = prefill::offer_with_readouts(Family::Flash,1,0,self.available_mib << 20,queue,0)?;
        let peer = prefill::Offer { v:1,rows:prefill::MAX_PREFILL_ROWS };
        let window = prefill::negotiate(Family::Flash,16,prefill::Pipeline::Auto,&[peer],local,peer.rows,16)?;
        window.check_offer(local)?;
        prefill::remote_ceiling(self.tile_rows,local.rows).ok_or_else(|| "insufficient Flash host memory for one tile".into())
    }

    /// For the test before the first use, with one of the allowed `paths`.
    pub fn subject(&self, path: &str) -> Subject<'_> {
        let mut device = json!(self.device);
        if let Some(d) = device.as_object_mut() {
            d.remove("paths");
            d.insert("path".into(), path.into()); // as in `stage`
        }
        Subject { engine: &self.engine, family: self.family, shards: &self.model, expert_slots: self.expert_slots, device, attention: self.attention, skip: self.skip_selftest }
    }

    pub async fn verify(&self) -> Result<()> {
        self.engine.verify().await?;
        if self.family == Family::Flash {
            version(&self.engine.file,self.family).await?;
        }
        Ok(())
    }

    /// The owner's limit, or less if the card has less free memory.
    /// Also what the engine says about the card.
    async fn budget(&self) -> Result<(u64, Value)> {
        let d = &self.device;
        let v = probe(&self.engine.file, &d.backend, d.index).await?;
        if v["product"] != d.product.as_str() || v["pci"] != d.pci.as_str() {
            return Err("the card isn't the one in the offer".into());
        }
        let free = match v["free"].as_u64() {
            Some(n) => n.saturating_sub(HEADROOM) >> 20,
            None => d.budget_mib,
        };
        match d.budget_mib.min(free) {
            0 => Err("the card has no free memory".into()),
            n => Ok((n, v)),
        }
    }

    fn stage(&self, first: usize, end: usize, budget: u64, path: &str) -> Value {
        let d = &self.device;
        let mut stage = json!({"first": first, "end": end, "device": {"backend": d.backend, "index": d.index,
            "product": d.product, "pci": d.pci, "path": path, "budget_mib": budget}});
        if let Some(slots) = self.expert_slots {
            stage["expert_slots"] = slots.into();
        }
        stage
    }

    async fn reach(&self, budget: u64, path: &str, contexts: &[u32]) -> Result<Vec<Vec<usize>>> {
        // Flash can admit a narrow tile even when a wide arena would exceed
        // the device budget. The engine grows the worker tile at load time.
        let cap = self.quoted_rows()?;
        let rows = if self.family == Family::Flash { 16 } else { cap };
        reach(&self.engine.file, self.family, &self.model, self.stage(0, 1, budget, path), contexts, rows, false).await
    }

    pub async fn offer(&self) -> Result<Offer> {
        self.engine.verify().await?;
        let session = version(&self.engine.file,self.family).await?;
        let (budget_mib, card) = self.budget().await?;
        Offer {
            engine_sha256: self.engine.sha256.clone(),
            session,
            flash_remote: (self.family == Family::Flash).then_some(FLASH_REMOTE),
            family: self.family,
            model_sha256: pin(self.family, &self.model)?,
            product: self.device.product.clone(),
            budget_mib,
            capacity: self.capacity,
            layer_ms: self.layer_ms,
            paths: self.device.paths.clone(),
            attention: self.attention(&card, None).unwrap_or_default(),
            reach: self.reach(budget_mib, &self.device.paths[0], &contexts(self.capacity)).await?,
        }
        .check()
    }

    /// For the kernels `path`, or for all that the owner allows.
    fn attention(&self, card: &Value, path: Option<&str>) -> Option<Attention> {
        if self.family == Family::Flash {
            return Some(Attention::Exact);
        }
        let other = || self.device.paths.iter().find(|p| *p != "direct").map_or("direct", String::as_str);
        attention(card, path.unwrap_or_else(other), self.attention)
    }

    /// Refuses every request outside of the offer.
    pub fn accept(&self, text: &str) -> Result<Assignment> {
        let a: Assignment = serde_json::from_str(text).map_err(|_| "invalid assignment")?;
        let n = self.family.routed().len();
        let (Some(first), Some(end)) = (layer(self.family, a.first), layer(self.family, a.end)) else {
            return Err("the assignment cuts through a layer".into());
        };
        if a.version != 1 || a.family != self.family || !["lan", "wan"].contains(&a.network.as_str()) {
            return Err("unsupported assignment".into());
        }
        match a.family {
            Family::Flash if a.readouts || a.attention != Attention::Exact => return Err("Flash requires exact attention and residuals only".into()),
            Family::Nano if a.link_format.is_some() => return Err("unsupported Nano link override".into()),
            _ => {}
        }
        a.session.as_deref().map(report::check_session).transpose()?;
        if !a.attention.fits(&a.network) {
            return Err("the assignment asks for attention kernels that don't fit its link".into());
        }
        if a.target_sha256 != pin(self.family, &self.model)? {
            return Err("the assignment is for another model".into());
        }
        if !self.device.paths.contains(&a.path) {
            return Err("the assignment asks for kernels that the owner doesn't allow".into());
        }
        let allowed = match self.family {
            Family::Nano => session_rules::allowed,
            Family::Flash => session_rules::allowed_flash,
        };
        if !allowed(first, end, n, a.capacity, self.capacity) {
            return Err("the assignment is outside of what the owner allows".into());
        }
        Ok(a)
    }

    /// The engine's start file, or a refusal before it reads the whole model.
    pub async fn admission(&self, a: &Assignment) -> Result<Value> {
        let (budget, card) = self.budget().await?;
        let best = self.attention(&card, Some(&a.path));
        if a.attention != Attention::Exact && best != Some(a.attention) {
            return Err("the assignment asks for attention kernels that this card or its owner doesn't allow".into());
        }
        let ends = self.reach(budget, &a.path, &[a.capacity]).await?.pop().ok_or("no answer from the engine")?;
        let first = layer(self.family, a.first).ok_or("the assignment cuts through a layer")?;
        if ends.get(first).is_none_or(|most| Some(a.end) > block(self.family, *most)) {
            return Err("these layers don't fit on the card".into());
        }
        Ok(self.start_plan(a, budget, best.is_some(), self.quoted_rows()?))
    }

    /// All file names and resource limits come from the local offer.
    fn start_plan(&self, a: &Assignment, budget: u64, attention: bool, tile: u32) -> Value {
        let mut v = json!({
            "family": family::name(self.family),
            "shards": self.model,
            "stage": self.stage(a.first, a.end, budget, &a.path), "tile_rows": tile,
            "capacity": a.capacity, "rows": 16, "rollback": 7, "prompt_tokens": 0,
            "depth": "auto", "prefillWindowRows": 2048, "peers": [{"v": 1, "rows": 2048}],
            "host_cards": 1, "available_bytes": self.available_mib << 20,
            "network": a.network, "residual_only": !a.readouts,
        });
        match self.family {
            Family::Nano => v["dflash2_target_sha256"] = json!(a.target_sha256),
            Family::Flash => {
                v["target_sha256"] = json!(a.target_sha256);
                v["link_format"] = json!(a.link_format.unwrap_or(if a.network == "wan" { crate::class::DEFAULT } else { Format::Float32 }));
            }
        }
        for (name, mib) in [("states_mib", self.states_mib), ("chats_mib", self.chats_mib)] {
            if let Some(mib) = mib {
                v[name] = mib.into();
            }
        }
        if attention {
            v["attention"] = json!(a.attention);
        }
        v
    }
}

/// Which layers fit, for each context. The engine reads the model's header
/// and calculates as it does at the start of a worker. With `whole`, the
/// stage is the coordinator's, which holds the rest of the model too.
pub async fn reach(exe: &Path, family: Family, model: &[File], stage: Value, contexts: &[u32], rows: u32, whole: bool) -> Result<Vec<Vec<usize>>> {
    #[derive(Deserialize)]
    struct One {
        capacity: u32,
        ends: Vec<usize>,
    }
    let shards = model.iter().map(|f| &f.file).collect::<Vec<_>>();
    let question = json!({"family": family::name(family), "shards": shards, "stage": stage, "capacities": contexts, "rows": [rows], "rollback": 7, "whole": whole});
    let mut v = ask(exe, &["reach"], &question.to_string())
        .await
        .map_err(|e| format!("the engine can't say which layers fit, maybe because it is an older one. {e}"))?;
    let all: Vec<One> = serde_json::from_value(v["reach"].take())?;
    let n = family.routed().len();
    if !all.iter().map(|o| o.capacity).eq(contexts.iter().copied()) || !all.iter().all(|o| session_rules::sound(&o.ends, n)) {
        return Err("unexpected answer from the engine".into());
    }
    Ok(all.into_iter().map(|o| o.ends).collect())
}

/// What the engine says about one card.
pub async fn probe(exe: &Path, backend: &str, index: usize) -> Result<Value> {
    ask(exe, &["probe", backend, &index.to_string()], "").await
}

/// One JSON line from a short run of the engine.
pub async fn ask(exe: &Path, args: &[&str], question: &str) -> Result<Value> {
    let mut child = Command::new(exe).args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    let (mut input, question) = (child.stdin.take().ok_or("no input")?, question.to_string());
    let run = async move {
        // An engine that doesn't read it ends with its own answer.
        let _ = input.write_all(question.as_bytes()).await;
        drop(input);
        child.wait_with_output().await
    };
    // Not killed after the time limit: it may be inside a card's driver.
    let out = timeout(PROBE, tokio::spawn(run)).await.map_err(|_| "the engine doesn't answer")???;
    if !out.status.success() || out.stdout.len() > 64 << 10 {
        let why = String::from_utf8_lossy(&out.stderr);
        let why = why.lines().last().unwrap_or_default().chars().filter(|c| !c.is_control()).take(200);
        return Err(format!("the engine's check failed: {}", why.collect::<String>()).into());
    }
    serde_json::from_slice(&out.stdout).map_err(|_| "unexpected answer from the engine".into())
}

const FLASH_REMOTE: u32 = 1;

fn check_version(family: Family, session: Option<u32>, flash_remote: Option<u32>) -> Result<()> {
    if family == Family::Flash && (session != Some(2) || flash_remote != Some(FLASH_REMOTE)) {
        return Err("Flash requires engine session 2 and flash_remote 1".into());
    }
    Ok(())
}

/// A legacy Nano engine without this command still uses its file digest.
pub async fn version(exe: &Path, family: Family) -> Result<Option<u32>> {
    let v = match ask(exe, &["version"], "").await {
        Ok(v) => v,
        Err(_) if family == Family::Nano => return Ok(None),
        Err(e) => return Err(e),
    };
    let field = |name: &str| v[name].as_u64().and_then(|n| n.try_into().ok());
    let session = field("session");
    check_version(family,session,field("flash_remote"))?;
    Ok(session)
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

#[cfg(test)]
#[path = "offer_tests.rs"]
mod tests;
