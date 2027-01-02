//! What a worker's owner allows, and how a coordinator's request becomes the
//! engine's start file. Only the owner names programs, files and cards.
use crate::{crypto, mac, report, selftest::Subject, session_rules, speed, state, wire::LIMITS, Result};
use moenet_reference::Family;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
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
    /// Further cards that hold some experts of this card's layers.
    #[serde(default)]
    pub helpers: Vec<Helper>,
}

/// A card with experts only. Its owner chooses them, for each model block by
/// their numbers. Nobody else can.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Helper {
    pub backend: String,
    pub index: usize,
    pub product: String,
    pub pci: String,
    pub budget_mib: u64,
    #[serde(deserialize_with = "blocks")]
    pub blocks: BTreeMap<usize, Vec<usize>>,
}

/// Inside of `Cards`, serde can't read numbers as names by itself.
fn blocks<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<BTreeMap<usize, Vec<usize>>, D::Error> {
    let named = BTreeMap::<String, Vec<usize>>::deserialize(d)?;
    let number = |(name, ids): (String, _)| {
        let n: usize = name.parse().ok().filter(|n: &usize| n.to_string() == name)?;
        Some((n, ids))
    };
    named.into_iter().map(number).collect::<Option<_>>().ok_or_else(|| serde::de::Error::custom("expected block numbers in `blocks`"))
}

impl Device {
    /// As the engine's files describe a card.
    fn engine(&self, budget: u64, path: &str) -> Value {
        json!({"backend": self.backend, "index": self.index, "product": self.product, "pci": self.pci, "path": path, "budget_mib": budget})
    }

    /// The card itself, then its helpers. They calculate with its kernels.
    pub fn all(&self) -> impl Iterator<Item = Self> + '_ {
        let helper = |h: &Helper| Self {
            backend: h.backend.clone(), index: h.index, product: h.product.clone(), pci: h.pci.clone(), budget_mib: h.budget_mib,
            paths: self.paths.clone(), layer_ms: None, helpers: vec![],
        };
        std::iter::once(Self { helpers: vec![], ..self.clone() }).chain(self.helpers.iter().map(helper))
    }

    /// Every expert has one place, and the card itself keeps some of each layer.
    fn check_helpers(&self) -> Result<()> {
        let routed = Family::Nano.routed();
        let mut away: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for h in &self.helpers {
            if h.blocks.is_empty() {
                return Err("a helper card needs experts in `blocks`".into());
            }
            for (block, ids) in &h.blocks {
                let all = away.entry(*block).or_default();
                if !routed.contains(block) || ids.is_empty() || !ids.iter().all(|i| *i < EXPERTS && all.insert(*i)) {
                    return Err(format!("the helper cards' experts of block {block} are empty, unknown or named twice").into());
                }
                if all.len() == EXPERTS {
                    return Err(format!("the card itself has to keep some experts of block {block}").into());
                }
            }
        }
        Ok(())
    }
}

/// Experts of each routed block.
const EXPERTS: usize = 512;

/// Gives a stage its blocks. Experts of other blocks don't stay on helpers,
/// and a helper without any isn't used, as in the engine.
pub fn place(stage: &mut Value, first: usize, end: usize) {
    stage["first"] = first.into();
    stage["end"] = end.into();
    let Some(helpers) = stage.get_mut("helpers").and_then(Value::as_array_mut) else { return };
    helpers.retain_mut(|h| {
        let whole = h["tensor_parallel"] == true || h["half_width"] == true;
        let Some(blocks) = h.get_mut("blocks").and_then(Value::as_object_mut) else { return true };
        // The engine refuses other names itself.
        blocks.retain(|b, _| b.parse().map_or(true, |b| (first..end).contains(&b)));
        whole || !blocks.is_empty()
    });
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

/// Most cards of one worker, helpers included.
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
    /// has passed the questions, but missed their limit together with 8-bit values.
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
    /// How many seconds the model stays on the card after a lost connection.
    /// 0: not at all.
    #[serde(default)]
    pub keep_s: Option<u64>,
    /// For cards without the owner's `layer_ms`.
    #[serde(skip)]
    pub known: speed::Known,
}

impl Allowed {
    /// Host memory in MiB that a session may fill. Automatic waiting chats only
    /// get a share of what is left once the layers are loaded.
    fn kept_mib(&self) -> u64 {
        self.available_mib + self.states_mib.unwrap_or(STATES) + self.chats_mib.unwrap_or(0)
    }

    /// How long the engine waits for its coordinator after a lost connection.
    pub fn keep(&self) -> Duration {
        Duration::from_secs(self.keep_s.unwrap_or(crate::keep::SECONDS).min(3600))
    }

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

/// What the worker tells its coordinator. No paths, no PCI address. Fields
/// from a newer worker are dropped.
#[derive(Clone, Serialize, Deserialize, Debug)]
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
pub struct Card {
    pub product: String,
    /// Free now, and allowed by the owner.
    pub budget_mib: u64,
    pub layer_ms: Option<Speed>,
    /// The same with the exact attention kernels, if `layer_ms` is for others.
    /// Older programs refuse an offer that has it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_ms: Option<Speed>,
    /// How many further cards hold experts of its layers.
    #[serde(default, skip_serializing_if = "none")]
    pub helpers: usize,
    /// For each context from 4096 up to the offer's, doubled each time.
    pub reach: Vec<Vec<usize>>,
}

fn none(n: &usize) -> bool {
    *n == 0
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
        let helper = |c: &Card| vec!["helper card"; c.helpers.min(CARDS)];
        products(self.cards.iter().map(|c| c.product.as_str()).chain(self.cards.iter().flat_map(helper)))
    }

    /// A member wrote this, but it still gets into logs and sums.
    pub fn check(self) -> Result<Self> {
        crypto::digest(&self.engine_sha256)?;
        crypto::digest(&self.model_sha256)?;
        if !(1..=3).contains(&self.paths.len()) || !self.paths.iter().all(|p| known_path(p)) {
            return Err("unknown kernels in the offer".into());
        }
        let helpers = self.cards.iter().fold(0usize, |n, c| n.saturating_add(c.helpers));
        if self.cards.is_empty() || self.cards.len().saturating_add(helpers) > CARDS {
            return Err("invalid number of cards in the offer".into());
        }
        let n = Family::Nano.routed().len();
        for c in &self.cards {
            for speed in [c.layer_ms, c.exact_ms].into_iter().flatten() {
                speed.check()?;
            }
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
        state::load::<Self>(path)?.check()
    }

    pub fn check(self) -> Result<Self> {
        let a = self;
        a.engine.check()?;
        a.model.check()?;
        a.layer_ms.map(Speed::check).transpose()?;
        let all: Vec<Device> = a.cards().collect();
        if !(1..=CARDS).contains(&all.len()) {
            return Err(format!("expected 1 to {CARDS} cards in the offer, helpers included").into());
        }
        a.device.iter().try_for_each(Device::check_helpers)?;
        for (i, d) in all.iter().enumerate() {
            if d.budget_mib == 0 || d.budget_mib > 1 << 24 || d.product.is_empty() || d.pci.is_empty() || d.backend.starts_with('-') {
                return Err("invalid device in the offer".into());
            }
            mac::check(&d.backend, d.index, &d.pci)?;
            if !(1..=3).contains(&d.paths.len()) || !d.paths.iter().all(|p| known_path(p)) {
                return Err("`paths` may name auto, matrix and direct".into());
            }
            d.layer_ms.map(Speed::check).transpose()?;
            if all[..i].iter().any(|o| o.pci.eq_ignore_ascii_case(&d.pci)) {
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
        let subject = |d: Device| {
            let device = d.engine(d.budget_mib, path);
            Subject { engine: &self.engine, model: &self.model, device, attention: self.attention(), skip: self.skip_selftest }
        };
        self.cards().map(subject).collect()
    }

    /// Every card that the engine may use.
    pub fn cards(&self) -> impl Iterator<Item = Device> + '_ {
        self.device.iter().flat_map(Device::all)
    }

    /// The owner's choice. Nobody has tried `precise` with helper cards yet.
    fn attention(&self) -> Option<Attention> {
        if self.device.iter().any(|d| !d.helpers.is_empty()) { Some(Attention::Exact) } else { self.attention }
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
        Ok((mac::allowance(&d.backend, d.budget_mib, v["free"].as_u64(), HEADROOM, self.kept_mib())?, v))
    }

    /// A card and its helpers with what each can use now, for `place`, and what
    /// the engine says about the card itself.
    async fn stage(&self, d: &Device, path: &str) -> Result<(Value, Value)> {
        let (budget, card) = self.budget(d).await?;
        let mut stage = json!({"first": 0, "end": 1, "device": d.engine(budget, path)});
        let mut helpers = vec![];
        for (card, h) in d.all().skip(1).zip(&d.helpers) {
            helpers.push(json!({"device": card.engine(self.budget(&card).await?.0, path), "blocks": h.blocks}));
        }
        if !helpers.is_empty() {
            stage["helpers"] = helpers.into();
        }
        Ok((stage, card))
    }

    async fn reach(&self, stage: &Value, contexts: &[u32]) -> Result<Vec<Vec<usize>>> {
        reach(&self.engine.file, &self.model.file, stage.clone(), contexts, self.tile_rows, Place::Worker).await
    }

    /// `newer`: the coordinator agreed on `wire::TUNNEL`.
    pub async fn offer(&self, newer: bool) -> Result<Offer> {
        self.verify().await?;
        let (paths, contexts) = (self.paths(), contexts(self.capacity));
        let (mut cards, mut all) = (vec![], vec![]);
        for d in &self.device {
            let (stage, card) = self.stage(d, &paths[0]).await?;
            all.push(card);
            let reach = self.reach(&stage, &contexts).await?;
            let budget_mib = stage["device"]["budget_mib"].as_u64().unwrap_or_default();
            cards.push(Card { product: d.product.clone(), budget_mib, layer_ms: None, exact_ms: None, helpers: d.helpers.len(), reach });
        }
        let path = paths.iter().find(|p| *p != "direct").map_or("direct", String::as_str);
        let attention = attention(&all, path, self.attention()).unwrap_or_default();
        for (card, d) in cards.iter_mut().zip(&self.device) {
            let speed = |kind| self.known.speed(d, self.layer_ms, kind);
            card.layer_ms = speed(attention);
            card.exact_ms = speed(Attention::Exact).filter(|s| newer && card.layer_ms != Some(*s));
        }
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
    /// Also whether the engine can outlive a lost connection.
    pub async fn admission(&self, a: &Assignment) -> Result<(Value, bool)> {
        let bounds: Vec<usize> = [a.first].into_iter().chain(a.cuts.iter().copied()).chain([a.end]).collect();
        let mut stages = vec![];
        let mut cards = vec![];
        for (d, r) in self.device.iter().zip(bounds.windows(2)) {
            let (mut stage, card) = self.stage(d, &a.path).await?;
            cards.push(card);
            let ends = self.reach(&stage, &[a.capacity]).await?.pop().ok_or("no answer from the engine")?;
            let first = layer(r[0]).ok_or("the assignment cuts through a layer")?;
            if ends.get(first).is_none_or(|most| Some(r[1]) > block(*most)) {
                return Err("these layers don't fit on the card".into());
            }
            place(&mut stage, r[0], r[1]);
            stages.push(stage);
        }
        let keeps = cards.iter().all(|c| c["keep"] == true);
        let best = attention(&cards, &a.path, self.attention());
        if a.attention != Attention::Exact && best != Some(a.attention) {
            return Err("the assignment asks for attention kernels that these cards or their owner don't allow".into());
        }
        let cards: usize = stages.iter().map(|s| 1 + s["helpers"].as_array().map_or(0, Vec::len)).sum();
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
        Ok((v, keeps))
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

#[cfg(test)]
#[path = "offer_tests.rs"]
mod tests;
