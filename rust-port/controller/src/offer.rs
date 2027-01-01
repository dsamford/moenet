//! What a worker's owner allows, and how a coordinator's request becomes the
//! engine's start file. Only the owner names programs, files and cards.
use crate::{crypto, report, selftest::Subject, session_rules, state, wire::LIMITS, Result};
use moenet_reference::Family;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::{io::AsyncWriteExt, process::Command, time::timeout};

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
    /// Kernels that a coordinator may ask for.
    #[serde(default = "paths")]
    pub paths: Vec<String>,
    /// If this card isn't as fast as the file's `layer_ms` says.
    #[serde(default)]
    pub layer_ms: Option<Speed>,
}

/// One card, or a list. Each card of the list gets layers.
fn cards<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Vec<Device>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged, expecting = "expected one card or a list of cards in `device`")]
    enum Cards {
        One(Device),
        Many(Vec<Device>),
    }
    Ok(match Cards::deserialize(d)? {
        Cards::One(d) => vec![d],
        Cards::Many(all) => all,
    })
}

/// Most cards of one worker.
pub const CARDS: usize = 8;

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

/// The best kind that all these cards of a computer may use, from the
/// engine's `probe` for each. None for an engine that can't be told, which
/// always uses the exact kernels.
pub fn attention(cards: &[Value], path: &str, owner: Option<Attention>) -> Option<Attention> {
    let all: Option<Vec<_>> = cards.iter().map(|c| c["attention"].as_array()).collect();
    let all = all.filter(|a| !a.is_empty())?;
    // The engine refuses a start file that contradicts these.
    let own = ["MOENET_GFX1201", "MOENET_KERNELS"].iter().any(|k| std::env::var_os(k).is_some());
    let precise = all.iter().all(|c| c.iter().any(|k| k == "precise")) && path != "direct" && owner != Some(Attention::Exact) && !own;
    Some(if precise { Attention::Precise } else { Attention::Exact })
}

/// The owner's file for `work --offer`.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Allowed {
    pub engine: File,
    /// The target's GGUF. The engine checks its digest at every start.
    pub model: File,
    #[serde(deserialize_with = "cards")]
    pub device: Vec<Device>,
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
    pub engine_sha256: String,
    /// Version of the engine's messages, if the engine reports one.
    pub session: Option<u32>,
    pub model_sha256: String,
    pub capacity: u32,
    /// Allowed on all of its cards.
    pub paths: Vec<String>,
    /// The best kind that a coordinator may ask for, on all of its cards.
    /// Older programs don't know the word, so the usual one isn't sent.
    #[serde(default, skip_serializing_if = "Attention::is_exact")]
    pub attention: Attention,
    /// In the order in which they get layers. The worker uses all or none.
    pub cards: Vec<Card>,
}

#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Card {
    pub product: String,
    /// Free now, and allowed by the owner.
    pub budget_mib: u64,
    pub layer_ms: Option<Speed>,
    /// For each context from 4096 up to the offer's, doubled each time.
    pub reach: Vec<Vec<usize>>,
}

/// One text for all cards of a computer, with "2x" for equal ones.
pub fn products<'a>(names: impl Iterator<Item = &'a str>) -> String {
    let mut all: Vec<(&str, u32)> = vec![];
    for name in names {
        match all.iter_mut().find(|(n, _)| *n == name) {
            Some((_, count)) => *count += 1,
            None => all.push((name, 1)),
        }
    }
    let text = |(name, count): &(&str, u32)| if *count == 1 { name.to_string() } else { format!("{count}x {name}") };
    let all = all.iter().map(text).collect::<Vec<_>>().join(" + ");
    // The report allows no longer one.
    all.chars().take(128).collect()
}

/// Contexts of `reach`.
fn contexts(capacity: u32) -> Vec<u32> {
    (12..32).map(|b| 1 << b).take_while(|c| *c <= capacity).collect()
}

impl Offer {
    /// For each card and layer, where the longest range from there ends that
    /// fits.
    pub fn ends(&self, capacity: u32) -> Option<Vec<&Vec<usize>>> {
        let at = contexts(self.capacity).iter().position(|c| *c == capacity)?;
        self.cards.iter().map(|c| c.reach.get(at)).collect()
    }

    pub fn products(&self) -> String {
        products(self.cards.iter().map(|c| c.product.as_str()))
    }

    /// A member wrote this, but it still gets into logs and sums.
    pub fn check(self) -> Result<Self> {
        crypto::digest(&self.engine_sha256)?;
        crypto::digest(&self.model_sha256)?;
        if !(1..=3).contains(&self.paths.len()) || !self.paths.iter().all(|p| known_path(p)) {
            return Err("unknown kernels in the offer".into());
        }
        if !(1..=CARDS).contains(&self.cards.len()) {
            return Err("invalid number of cards in the offer".into());
        }
        let n = Family::Nano.routed().len();
        for c in &self.cards {
            c.layer_ms.map(Speed::check).transpose()?;
            let printable = c.product.bytes().all(|b| b == b' ' || b.is_ascii_graphic());
            if c.product.len() > 128 || !printable || c.budget_mib > 1 << 24 {
                return Err("invalid offer".into());
            }
            if c.reach.len() != contexts(self.capacity).len() || !c.reach.iter().all(|e| session_rules::sound(e, n)) {
                return Err("invalid list of layers in the offer".into());
            }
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
    /// Where the worker's next card begins, one less than it has cards.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cuts: Vec<usize>,
    pub capacity: u32,
    pub network: String,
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
        if !(1..=CARDS).contains(&a.device.len()) {
            return Err(format!("expected 1 to {CARDS} cards in the offer").into());
        }
        for (i, d) in a.device.iter().enumerate() {
            if d.budget_mib == 0 || d.budget_mib > 1 << 24 || d.product.is_empty() || d.pci.is_empty() || d.backend.starts_with('-') {
                return Err("invalid device in the offer".into());
            }
            if !(1..=3).contains(&d.paths.len()) || !d.paths.iter().all(|p| known_path(p)) {
                return Err("`paths` may name auto, matrix and direct".into());
            }
            d.layer_ms.map(Speed::check).transpose()?;
            if a.device[..i].iter().any(|o| o.pci.eq_ignore_ascii_case(&d.pci)) {
                return Err("the offer names a card twice".into());
            }
        }
        if a.paths().is_empty() {
            return Err("the cards of the offer have no kernels in common".into());
        }
        if a.capacity < 4096 || !a.capacity.is_power_of_two() || a.available_mib == 0 || a.available_mib > 1 << 24 {
            return Err("invalid capacity or available_mib in the offer".into());
        }
        if !(16..=1024).contains(&a.tile_rows) || !a.tile_rows.is_power_of_two() {
            return Err("tile_rows must be a power of two from 16 to 1024".into());
        }
        if a.states_mib.max(a.chats_mib).is_some_and(|m| m > 1 << 24) {
            return Err("invalid states_mib or chats_mib in the offer".into());
        }
        Ok(a)
    }

    /// Every card for the test before the first use, with one of `paths`.
    pub fn subjects(&self, path: &str) -> Vec<Subject<'_>> {
        let subject = |d: &Device| {
            let mut device = json!(d);
            if let Some(d) = device.as_object_mut() {
                d.remove("paths");
                d.insert("path".into(), path.into()); // as in `stage`
            }
            Subject { engine: &self.engine, model: &self.model, device, attention: self.attention, skip: self.skip_selftest }
        };
        self.device.iter().map(subject).collect()
    }

    pub async fn verify(&self) -> Result<()> {
        let e = self.engine.clone();
        tokio::task::spawn_blocking(move || moenet_transport::verify(&e.file, moenet_transport::digest(&e.sha256)?)).await?
    }

    /// Kernels that the owner allows on every card.
    pub fn paths(&self) -> Vec<String> {
        let all = |p: &&String| self.device.iter().all(|d| d.paths.contains(p));
        self.device[0].paths.iter().filter(all).cloned().collect()
    }

    /// The owner's limit, or less if the card has less free memory.
    /// Also what the engine says about the card.
    async fn budget(&self, d: &Device) -> Result<(u64, Value)> {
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

    fn stage(d: &Device, first: usize, end: usize, budget: u64, path: &str) -> Value {
        json!({"first": first, "end": end, "device": {"backend": d.backend, "index": d.index,
            "product": d.product, "pci": d.pci, "path": path, "budget_mib": budget}})
    }

    async fn reach(&self, d: &Device, budget: u64, path: &str, contexts: &[u32]) -> Result<Vec<Vec<usize>>> {
        reach(&self.engine.file, &self.model.file, Self::stage(d, 0, 1, budget, path), contexts, self.tile_rows, Place::Worker).await
    }

    pub async fn offer(&self) -> Result<Offer> {
        self.verify().await?;
        let (paths, contexts) = (self.paths(), contexts(self.capacity));
        let (mut cards, mut all) = (vec![], vec![]);
        for d in &self.device {
            let (budget_mib, card) = self.budget(d).await?;
            all.push(card);
            let reach = self.reach(d, budget_mib, &paths[0], &contexts).await?;
            cards.push(Card { product: d.product.clone(), budget_mib, layer_ms: d.layer_ms.or(self.layer_ms), reach });
        }
        let path = paths.iter().find(|p| *p != "direct").map_or("direct", String::as_str);
        let attention = attention(&all, path, self.attention).unwrap_or_default();
        Offer {
            engine_sha256: self.engine.sha256.clone(),
            session: version(&self.engine.file).await,
            model_sha256: self.model.sha256.clone(),
            capacity: self.capacity,
            attention,
            paths,
            cards,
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
        if !a.attention.fits(&a.network) {
            return Err("the assignment asks for attention kernels that don't fit its link".into());
        }
        if a.target_sha256 != self.model.sha256 {
            return Err("the assignment is for another model".into());
        }
        if !self.paths().contains(&a.path) {
            return Err("the assignment asks for kernels that the owner doesn't allow".into());
        }
        if !session_rules::allowed(first, end, n, a.capacity, self.capacity) {
            return Err("the assignment is outside of what the owner allows".into());
        }
        if a.cuts.len() + 1 != self.device.len() || !session_rules::rising(&a.cuts, a.first, a.end) || a.cuts.iter().any(|b| layer(*b).is_none()) {
            return Err("the assignment doesn't fit the worker's cards".into());
        }
        Ok(a)
    }

    /// The engine's start file, or a refusal before it reads the whole model.
    pub async fn admission(&self, a: &Assignment) -> Result<Value> {
        let bounds: Vec<usize> = [a.first].into_iter().chain(a.cuts.iter().copied()).chain([a.end]).collect();
        let mut stages = vec![];
        let mut cards = vec![];
        for (d, r) in self.device.iter().zip(bounds.windows(2)) {
            let (budget, card) = self.budget(d).await?;
            cards.push(card);
            let ends = self.reach(d, budget, &a.path, &[a.capacity]).await?.pop().ok_or("no answer from the engine")?;
            let first = layer(r[0]).ok_or("the assignment cuts through a layer")?;
            if ends.get(first).is_none_or(|most| Some(r[1]) > block(*most)) {
                return Err("these layers don't fit on the card".into());
            }
            stages.push(Self::stage(d, r[0], r[1], budget, &a.path));
        }
        let best = attention(&cards, &a.path, self.attention);
        if a.attention != Attention::Exact && best != Some(a.attention) {
            return Err("the assignment asks for attention kernels that these cards or their owner don't allow".into());
        }
        let cards = stages.len();
        let more = stages.split_off(1);
        let mut v = json!({
            "family": "nano",
            "shards": [self.model],
            "stage": stages.pop(), "more": more, "tile_rows": self.tile_rows,
            "capacity": a.capacity, "rows": 16, "rollback": 7, "prompt_tokens": 0,
            "depth": "auto", "prefillWindowRows": 2048, "peers": [{"v": 1, "rows": 2048}],
            "host_cards": cards, "available_bytes": self.available_mib << 20,
            "dflash2_target_sha256": a.target_sha256, "network": a.network, "residual_only": !a.readouts,
        });
        for (name, mib) in [("states_mib", self.states_mib), ("chats_mib", self.chats_mib)] {
            if let Some(mib) = mib {
                v[name] = mib.into();
            }
        }
        if best.is_some() {
            v["attention"] = json!(a.attention);
        }
        Ok(v)
    }
}

/// The coordinator's first card also holds the blocks before the routed
/// layers, and its last card those after them and the output matrix.
pub enum Place {
    Worker,
    Coordinator { front: bool, tail: bool },
}

/// Which layers fit, for each context. The engine reads the model's header
/// and calculates as it does at the start of a worker.
pub async fn reach(exe: &Path, model: &Path, stage: Value, contexts: &[u32], rows: u32, place: Place) -> Result<Vec<Vec<usize>>> {
    #[derive(Deserialize)]
    struct One {
        capacity: u32,
        ends: Vec<usize>,
    }
    let (front, tail) = match place {
        Place::Worker => (false, false),
        Place::Coordinator { front, tail } => (front, tail),
    };
    let question = json!({"family": "nano", "shards": [model], "stage": stage, "capacities": contexts, "rows": [rows], "rollback": 7, "front": front, "tail": tail});
    let mut v = ask(exe, &["reach"], &question.to_string())
        .await
        .map_err(|e| format!("the engine can't say which layers fit, maybe because it is an older one. {e}"))?;
    let all: Vec<One> = serde_json::from_value(v["reach"].take())?;
    let n = Family::Nano.routed().len();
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

/// None for an engine without this command.
pub async fn version(exe: &Path) -> Option<u32> {
    let v = ask(exe, &["version"], "").await.ok()?;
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
