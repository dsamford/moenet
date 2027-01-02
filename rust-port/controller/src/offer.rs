//! What a worker's owner allows, and how a coordinator's request becomes the
//! engine's start file. Only the owner names programs, files and cards.
use crate::{class::Format, crypto, mac, report, selftest::{self, Subject}, session_rules, speed, state, wire::LIMITS, Final, Result};
use moenet_reference::{prefill, Family};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::{io::AsyncWriteExt, process::Command, sync::watch, time::timeout};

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
    /// If this card isn't as fast as the file's `layer_ms` says.
    #[serde(default)]
    pub layer_ms: Option<Speed>,
    /// For this card instead of the file's `expert_slots`.
    #[serde(default)]
    pub expert_slots: Option<usize>,
    /// For this card instead of the file's `block_slots`.
    #[serde(default)]
    pub block_slots: Option<BlockSlots>,
    /// Further cards that hold some experts of this card's layers.
    #[serde(default)]
    pub helpers: Vec<Helper>,
}

/// As in the engine's own stages.
#[derive(Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Store {
    Mib(u32),
    Auto(Auto),
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Auto {
    Auto,
}

/// As in the engine's own stages.
#[derive(Clone, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BlockSlots {
    Auto,
    #[serde(untagged)]
    Blocks(BTreeMap<usize, usize>),
}

/// By hand, as serde's untagged enums can't read numbers as keys.
impl<'de> serde::Deserialize<'de> for BlockSlots {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let v = serde_json::Value::deserialize(d)?;
        if v == "auto" {
            return Ok(Self::Auto);
        }
        let blocks = serde_json::from_value(v).map_err(|_| {
            serde::de::Error::custom("`block_slots` must be \"auto\" or a number of slots per block")
        })?;
        Ok(Self::Blocks(blocks))
    }
}

impl BlockSlots {
    fn check(&self, family: Family) -> Result<()> {
        let Self::Blocks(slots) = self else { return Ok(()) };
        let (routed, experts) = (family.routed(), family.config().experts);
        if slots.is_empty() || slots.iter().any(|(b, n)| !routed.contains(b) || !(1..=experts).contains(n)) {
            return Err("`block_slots` needs \"auto\" or a number of slots for blocks with experts".into());
        }
        Ok(())
    }
}

/// What "auto" means for the blocks that a stage got. As in the engine, the
/// model's first three routed blocks get up to twice the slots of the others,
/// within the memory of the even split.
pub fn favour(stage: &mut Value, family: Family) {
    if stage["block_slots"] != "auto" {
        return;
    }
    let bound = |key: &str| stage[key].as_u64().unwrap_or(0) as usize;
    let (range, even) = (bound("first")..bound("end"), bound("expert_slots"));
    let here = |blocks: &[usize]| blocks.iter().filter(|b| range.contains(b)).copied().collect::<Vec<_>>();
    let (early, all) = (here(&family.routed()[..3]), here(family.routed()).len());
    let most = family.config().experts;
    stage.as_object_mut().map(|s| s.remove("block_slots"));
    let fits = |n: &usize| n * (all - early.len()) + (2 * n).min(most) * early.len() <= even * all;
    if !(64..most).contains(&even) || early.is_empty() {
        return;
    }
    if let Some(n) = (1..=even).rev().find(fits).filter(|n| 2 * n > even) {
        stage["expert_slots"] = n.into();
        stage["block_slots"] = early.iter().map(|b| (b.to_string(), json!((2 * n).min(most)))).collect::<serde_json::Map<_, _>>().into();
    }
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
            paths: self.paths.clone(), layer_ms: None, expert_slots: self.expert_slots, block_slots: None, helpers: vec![],
        };
        std::iter::once(Self { helpers: vec![], ..self.clone() }).chain(self.helpers.iter().map(helper))
    }

    /// Every expert has one place, and the card itself keeps some of each layer.
    fn check_helpers(&self, family: Family) -> Result<()> {
        let (routed, experts) = (family.routed(), family.config().experts);
        let mut away: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for h in &self.helpers {
            if h.blocks.is_empty() {
                return Err("a helper card needs experts in `blocks`".into());
            }
            for (block, ids) in &h.blocks {
                let all = away.entry(*block).or_default();
                if !routed.contains(block) || ids.is_empty() || !ids.iter().all(|i| *i < experts && all.insert(*i)) {
                    return Err(format!("the helper cards' experts of block {block} are empty, unknown or named twice").into());
                }
                if all.len() == experts {
                    return Err(format!("the card itself has to keep some experts of block {block}").into());
                }
            }
        }
        Ok(())
    }
}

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
pub const CARDS: usize = 16;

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
    #[serde(default = "family::nano", with = "family")]
    pub family: Family,
    /// One Nano file or all three Flash shards in order. The engine checks each digest at start.
    #[serde(deserialize_with = "files")]
    pub model: Vec<File>,
    /// True: `model` has one file for each layer that this worker offers, and
    /// the owner names the whole model with `target_sha256`. Flash only.
    #[serde(default)]
    pub layer_files: bool,
    #[serde(default)]
    pub target_sha256: Option<String>,
    /// The first routed layer in these files.
    #[serde(skip)]
    pub base: usize,
    /// Optional expert residency limit per routed layer on each card, set only by the owner.
    #[serde(default)]
    pub expert_slots: Option<usize>,
    /// Another number of slots for single blocks, or "auto".
    #[serde(default)]
    pub block_slots: Option<BlockSlots>,
    /// Most host memory for the experts of each card that don't stay on it,
    /// or "auto". Only for the engine here. Without it, the engine decides.
    #[serde(default)]
    pub expert_store_mib: Option<Store>,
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
    #[serde(default = "family::nano", with = "family", skip_serializing_if = "family::is_nano")]
    pub family: Family,
    pub engine_sha256: String,
    /// Version of the engine's messages, if the engine reports one.
    pub session: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flash_remote: Option<u32>,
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
        if !(4096..=1_048_576).contains(&self.capacity) || !self.capacity.is_power_of_two() {
            return Err("invalid offer".into());
        }
        let helpers = self.cards.iter().fold(0usize, |n, c| n.saturating_add(c.helpers));
        if self.cards.is_empty() || self.cards.len().saturating_add(helpers) > CARDS {
            return Err("invalid number of cards in the offer".into());
        }
        check_version(self.family, self.session, self.flash_remote)?;
        if self.family == Family::Flash && self.attention != Attention::Exact {
            return Err("Flash requires exact attention".into());
        }
        let n = self.family.routed().len();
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
    #[serde(with = "family")]
    pub family: Family,
    pub target_sha256: String,
    /// Model blocks, as in the engine's stages.
    pub first: usize,
    pub end: usize,
    /// Where the worker's next card begins, one less than it has cards.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cuts: Vec<usize>,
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
        state::load::<Self>(path)?.check()
    }

    pub fn check(self) -> Result<Self> {
        let mut a = self;
        a.engine.check()?;
        a.target()?;
        for shard in &a.model {
            shard.check()?;
        }
        if a.layer_files {
            let files = selftest::open(a.family, &a.model)?;
            a.arrange(files.iter().map(|f| f.blocks().collect()).collect())?;
        }
        if a.family == Family::Flash && a.attention == Some(Attention::Precise) {
            return Err("Flash requires exact attention".into());
        }
        let slots = a.device.iter().map(|d| d.expert_slots).chain([a.expert_slots]);
        if slots.flatten().any(|n| !(1..=a.family.config().experts).contains(&n)) {
            return Err("invalid expert_slots in the offer".into());
        }
        for d in &a.device {
            if let Some(slots) = a.block_slots(d) {
                slots.check(a.family)?;
                if a.slots(d).is_none() {
                    return Err("`block_slots` in the offer needs `expert_slots` for each card".into());
                }
            }
        }
        if a.expert_store_mib.is_some() && a.device.iter().any(|d| a.slots(d).is_none()) {
            return Err("`expert_store_mib` in the offer needs `expert_slots` for each card".into());
        }
        a.layer_ms.map(Speed::check).transpose()?;
        let all: Vec<Device> = a.cards().collect();
        if !(1..=CARDS).contains(&all.len()) {
            return Err(format!("expected 1 to {CARDS} cards in the offer, helpers included").into());
        }
        a.device.iter().try_for_each(|d| d.check_helpers(a.family))?;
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

    /// What names the whole model to the other machines. With single layers,
    /// that is the owner's word. Each file still has its own digest.
    fn target(&self) -> Result<String> {
        match (self.layer_files, &self.target_sha256) {
            (false, None) => pin(self.family, &self.model),
            (false, Some(_)) => Err("`target_sha256` in the offer is only for `layer_files`".into()),
            (true, _) if self.family != Family::Flash => Err("`layer_files` in the offer needs the family flash".into()),
            (true, None) => Err("`layer_files` in the offer needs `target_sha256` of the whole model".into()),
            (true, Some(sha)) => {
                crypto::digest(sha)?;
                Ok(sha.clone())
            }
        }
    }

    /// Puts the files of single layers in order, from the blocks in each.
    fn arrange(&mut self, blocks: Vec<BTreeSet<usize>>) -> Result<()> {
        let cut = |l| block(self.family, l).unwrap_or_default();
        let of = |ids: &BTreeSet<usize>| (0..self.family.routed().len()).find(|&l| ids.iter().copied().eq(cut(l)..cut(l + 1)));
        let layers: Option<Vec<usize>> = blocks.iter().map(of).collect();
        let layers = layers.ok_or("with `layer_files`, each file in `model` needs all blocks of exactly one routed layer")?;
        let mut files: Vec<_> = layers.into_iter().zip(std::mem::take(&mut self.model)).collect();
        files.sort_by_key(|(l, _)| *l);
        if files.is_empty() || files.windows(2).any(|w| w[0].0 + 1 != w[1].0) {
            return Err("with `layer_files`, `model` needs one file for each layer, without a gap".into());
        }
        self.base = files[0].0;
        self.model = files.into_iter().map(|(_, f)| f).collect();
        Ok(())
    }

    /// The files that the engine needs for the routed layers [first, end).
    fn files(&self, first: usize, end: usize) -> Option<&[File]> {
        if !self.layer_files {
            return Some(&self.model);
        }
        self.model.get(first.checked_sub(self.base)?..end.checked_sub(self.base)?)
    }

    fn slots(&self, d: &Device) -> Option<usize> {
        d.expert_slots.or(self.expert_slots)
    }

    fn block_slots<'a>(&'a self, d: &'a Device) -> Option<&'a BlockSlots> {
        d.block_slots.as_ref().or(self.block_slots.as_ref())
    }

    /// Every card for the test before the first use, with one of `paths`.
    pub fn subjects(&self, path: &str) -> Vec<Subject<'_>> {
        let subject = |d: Device| {
            let device = d.engine(d.budget_mib, path);
            Subject { engine: &self.engine, family: self.family, shards: &self.model, layer_files: self.layer_files, expert_slots: self.slots(&d), device, attention: self.attention(), skip: self.skip_selftest }
        };
        self.cards().map(subject).collect()
    }

    /// Every card that the engine may use.
    pub fn cards(&self) -> impl Iterator<Item = Device> + '_ {
        self.device.iter().flat_map(Device::all)
    }

    /// The owner's choice. Nobody has tried `precise` with helper cards yet,
    /// and Flash never uses it.
    fn attention(&self) -> Option<Attention> {
        if self.family == Family::Flash || self.device.iter().any(|d| !d.helpers.is_empty()) { Some(Attention::Exact) } else { self.attention }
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
        let local = prefill::offer_with_readouts(Family::Flash,self.cards().count() as u32,0,self.available_mib << 20,queue,0)?;
        let peer = prefill::Offer { v:1,rows:prefill::MAX_PREFILL_ROWS };
        let window = prefill::negotiate(Family::Flash,16,prefill::Pipeline::Auto,&[peer],local,peer.rows,16)?;
        window.check_offer(local)?;
        prefill::remote_ceiling(self.tile_rows,local.rows).ok_or_else(|| "insufficient Flash host memory for one tile".into())
    }

    pub async fn verify(&self) -> Result<()> {
        self.engine.verify().await?;
        if self.family == Family::Flash {
            version(&self.engine.file,self.family).await?;
        }
        Ok(())
    }

    /// The digests of single layers, before the coordinator hears of them. With
    /// whole shards that would take minutes, and every worker has the same
    /// ones. The engine checks all its files again when it loads. False if the
    /// owner stops the program meanwhile.
    pub async fn verify_layers(&self, stop: &watch::Receiver<bool>) -> Result<bool> {
        if !self.layer_files {
            return Ok(true);
        }
        eprintln!("moenet_files,checking the digests of {} layer files", self.model.len());
        for f in &self.model {
            if *stop.borrow() {
                return Ok(false);
            }
            let (path, sha) = (f.file.clone(), moenet_transport::digest(&f.sha256)?);
            tokio::task::spawn_blocking(move || moenet_transport::verify(&path, sha))
                .await?
                .map_err(|_| Final(format!("{} is missing, or its digest isn't the one in the offer", f.file.display())))?;
        }
        Ok(!*stop.borrow())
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

    /// One card's stage, before `place`.
    fn part(&self, d: &Device, budget: u64, path: &str) -> Value {
        let mut stage = json!({"first": 0, "end": 1, "device": d.engine(budget, path)});
        if let Some(slots) = self.slots(d) {
            stage["expert_slots"] = slots.into();
        }
        if let Some(slots) = self.block_slots(d) {
            stage["block_slots"] = json!(slots);
        }
        if let Some(store) = &self.expert_store_mib {
            stage["expert_store_mib"] = json!(store);
        }
        stage
    }

    /// A card and its helpers with what each can use now, for `place`, and what
    /// the engine says about the card itself.
    async fn stage(&self, d: &Device, path: &str) -> Result<(Value, Value)> {
        let (budget, card) = self.budget(d).await?;
        let mut stage = self.part(d, budget, path);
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
        // Flash can admit a narrow tile even when a wide arena would exceed
        // the device budget. The engine grows the worker tile at load time.
        let cap = self.quoted_rows()?;
        let rows = if self.family == Family::Flash { 16 } else { cap };
        reach(&self.engine.file, self.family, &self.model, stage.clone(), contexts, rows, Place::Worker).await
    }

    /// `newer`: the coordinator agreed on `wire::TUNNEL`.
    pub async fn offer(&self, newer: bool) -> Result<Offer> {
        self.engine.verify().await?;
        let session = version(&self.engine.file, self.family).await?;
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
            session,
            flash_remote: (self.family == Family::Flash).then_some(FLASH_REMOTE),
            family: self.family,
            model_sha256: self.target()?,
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
        if a.target_sha256 != self.target()? {
            return Err("the assignment is for another model".into());
        }
        if !self.paths().contains(&a.path) {
            return Err("the assignment asks for kernels that the owner doesn't allow".into());
        }
        let allowed = match self.family {
            Family::Nano => session_rules::allowed,
            Family::Flash => session_rules::allowed_flash,
        };
        if !allowed(first, end, n, a.capacity, self.capacity) {
            return Err("the assignment is outside of what the owner allows".into());
        }
        if self.files(first, end).is_none() {
            return Err("the assignment has layers without a file here".into());
        }
        if a.cuts.len() + 1 != self.device.len() || !session_rules::rising(&a.cuts, a.first, a.end) || a.cuts.iter().any(|b| layer(self.family, *b).is_none()) {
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
            let first = layer(self.family, r[0]).ok_or("the assignment cuts through a layer")?;
            if ends.get(first).is_none_or(|most| Some(r[1]) > block(self.family, *most)) {
                return Err("these layers don't fit on the card".into());
            }
            place(&mut stage, r[0], r[1]);
            favour(&mut stage, self.family);
            stages.push(stage);
        }
        let keeps = cards.iter().all(|c| c["keep"] == true);
        let best = attention(&cards, &a.path, self.attention());
        if a.attention != Attention::Exact && best != Some(a.attention) {
            return Err("the assignment asks for attention kernels that these cards or their owner don't allow".into());
        }
        let attention = best.is_some() || self.family == Family::Flash;
        Ok((self.start_plan(a, stages, attention, self.quoted_rows()?), keeps))
    }

    /// All file names and resource limits come from the local offer.
    fn start_plan(&self, a: &Assignment, mut stages: Vec<Value>, attention: bool, tile: u32) -> Value {
        let cards: usize = stages.iter().map(|s| 1 + s["helpers"].as_array().map_or(0, Vec::len)).sum();
        let more = stages.split_off(1);
        let mut v = json!({
            "family": family::name(self.family),
            // `accept` has checked the range.
            "shards": layer(self.family, a.first).zip(layer(self.family, a.end)).and_then(|(first, end)| self.files(first, end)),
            "stage": stages.pop(), "more": more, "tile_rows": tile,
            "capacity": a.capacity, "rows": 16, "rollback": 7, "prompt_tokens": 0,
            "depth": "auto", "prefillWindowRows": 2048, "peers": [{"v": 1, "rows": 2048}],
            "host_cards": cards, "available_bytes": self.available_mib << 20,
            "network": a.network, "residual_only": !a.readouts,
        });
        if self.layer_files {
            v["layer_files"] = true.into();
        }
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

/// The coordinator's first and last cards keep the dense ends. Only an
/// explicit head placement can separate the output matrix from the tail.
pub enum Place {
    Worker,
    Coordinator { front: bool, tail: bool, head: bool },
}

impl Place {
    fn write(self, question: &mut Value) {
        let (front, tail, head) = match self {
            Self::Worker => (false, false, false),
            Self::Coordinator { front, tail, head } => (front, tail, head),
        };
        question["front"] = front.into();
        question["tail"] = tail.into();
        // Keep ordinary requests compatible with engines that don't know
        // this field. Older engines reject a relocated head before loading.
        if head != tail {
            question["head"] = head.into();
        }
    }
}

/// Which layers fit, for each context. The engine reads the model's header
/// and calculates as it does at the start of a worker.
pub async fn reach(exe: &Path, family: Family, model: &[File], stage: Value, contexts: &[u32], rows: u32, place: Place) -> Result<Vec<Vec<usize>>> {
    #[derive(Deserialize)]
    struct One {
        capacity: u32,
        ends: Vec<usize>,
    }
    let shards = model.iter().map(|f| &f.file).collect::<Vec<_>>();
    let mut question = json!({"family": family::name(family), "shards": shards, "stage": stage, "capacities": contexts, "rows": [rows], "rollback": 7});
    place.write(&mut question);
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
