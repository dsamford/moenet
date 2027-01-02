//! `moenet-net session`: asks the connected workers what they offer, divides
//! the layers, and keeps one engine running with that plan. The interface
//! between this program and the engine is described in README.md.
use crate::{
    class::{self, Class, Format, Way},
    crypto,
    link::{self, call},
    offer::{self, Assignment, Attention, File, Offer, Place, Speed},
    plan::{self, Absent, Card, Link, Remote},
    platform,
    report::{self, Kernels, Own, Reason, Shared, Teller, Tested},
    rules::pause,
    selftest::{self, Subject},
    speed,
    state, Final, Result,
};
use moenet_reference::{gguf::Gguf, weights::DType, Family};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        Arc, Mutex, OnceLock,
    },
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, BufReader},
    process::{Child, ChildStdin, Command},
    sync::watch,
    time::{sleep, timeout},
};

/// The coordinator's owner writes this file.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Session {
    engine: File,
    /// The engine's own configuration for `serve`, without `remote`.
    serve: Value,
    /// The owner's number for every card without one. It isn't measured then.
    layer_ms: Option<Speed>,
    /// Without it, each link uses what its two sides agreed on, see class.rs.
    /// "wan" makes all of them internet links, "lan" local ones.
    network: Option<String>,
    /// What all links send in both directions, whatever the owner has set for
    /// their kind.
    link_format: Option<Format>,
    timeout_ms: u64,
    /// "exact" keeps the faster attention kernels out.
    attention: Option<Attention>,
    /// Codes of workers that have to take part. Others may.
    #[serde(default)]
    required: Vec<String>,
    /// From older files, only to refuse it with a reason.
    #[serde(default)]
    layers_mib: Value,
    /// True: the owner goes without the card's test before its first use.
    #[serde(default)]
    skip_selftest: bool,
    #[serde(skip)]
    tested: Option<Tested>,
    /// Of each stage's card.
    #[serde(skip)]
    speeds: Vec<speed::Speeds>,
}

/// So many starts in a row without success end this program.
const TRIES: u32 = 5;
/// The same part may fail this often in a row while it loads. Then the cause
/// stays, for example too little memory, and loading again only takes time.
const LOADS: u32 = 2;
/// An engine that answered for so long counts as a success.
const STABLE: Duration = Duration::from_secs(60);
/// A lost worker may come back for so long. Then others may take its layers.
const AWAY: Duration = Duration::from_secs(30);
const LOOK: Duration = Duration::from_secs(5);
/// A worker whose part failed twice in this time isn't chosen again, if the
/// others can hold all layers. The same counts for one that was lost `LOSSES`
/// times, even if it came back each time.
const LOSSES: usize = 3;
const DOUBT: Duration = Duration::from_secs(10 * 60);

impl Session {
    fn open(path: &Path) -> Result<Self> {
        let mut s: Self = state::load(path)?;
        if !s.layers_mib.is_null() {
            return Err("remove `layers_mib` from the session file. `budget_mib` of the stage's device now limits everything on this card except a drafter".into());
        }
        s.engine.check()?;
        if let Some(name) = drafter(s.family().unwrap_or(Family::Nano), &s.serve["draft"])? {
            // The engine and the workers' links have to agree on it.
            s.serve["draft"]["strategy"] = name.into();
        }
        s.layer_ms.map(Speed::check).transpose()?;
        offer::check_timeout(s.timeout_ms)?;
        for id in &s.required {
            crypto::parse_code(id)?;
        }
        if !matches!(s.network.as_deref(), None | Some("lan" | "wan")) {
            return Err("invalid network in the session file".into());
        }
        if s.serve.get("remote").is_some() {
            return Err("`serve` must not contain `remote`. This program writes it".into());
        }
        if s.serve.get("attention").is_some() {
            return Err("write `attention` beside `serve`, not in it".into());
        }
        let family = s.family().map_err(|_| "`serve.plan` needs family nano or flash")?;
        if !(1..=offer::CARDS).contains(&s.stages().len()) {
            return Err("`serve.plan` needs one stage for each card of this computer".into());
        }
        if family == Family::Flash {
            if s.layer_ms.is_none() {
                return Err("write `layer_ms` in the session file. Cards are only measured for Nano, and the speed for Flash is another one".into());
            }
            s.check_flash()?;
        }
        // The planner decides which blocks each one gets.
        for stage in s.serve["plan"]["stages"].as_array_mut().into_iter().flatten() {
            let stage = stage.as_object_mut().ok_or("invalid stage in `serve.plan`")?;
            stage.insert("first".into(), 0.into());
            stage.insert("end".into(), family.blocks().into());
        }
        s.target()?;
        s.kernels()?;
        let c = s.capacity()?;
        if !(4096..=1_048_576).contains(&c) || !c.is_power_of_two() {
            return Err("the context has to be a power of two from 4096 to 1048576".into());
        }
        Ok(s)
    }

    /// Fail before worker discovery or a self-test starts reading Flash files.
    fn check_flash(&self) -> Result<()> {
        let serve = &self.serve;
        let p = &serve["plan"];
        let listen = serve["listen"].as_str().ok_or("missing serve.listen")?;
        let local = listen.parse::<std::net::SocketAddr>().is_ok_and(|a| a.ip().is_loopback());
        let unix = cfg!(unix) && listen.strip_prefix("unix:").is_some_and(|s| Path::new(s).is_absolute());
        if !local && !unix {
            return Err("serve.listen needs a loopback address or an absolute Unix socket".into());
        }
        if p["tokens"].as_array().is_none_or(|a| !a.is_empty()) || p["logits"] != true || !p["input"].is_null() {
            return Err("Flash serve.plan requires tokens [], logits true and no input".into());
        }
        if !serve["pipeline"].is_null() && serve["pipeline"].as_u64().is_none_or(|n| !(1..=128).contains(&n)) {
            return Err("invalid coordinator pipeline depth".into());
        }
        for file in self.shards()? {
            file.check()?;
        }
        let valid_device = |d: &Value| {
            d["backend"].as_str().is_some_and(|s| !s.is_empty() && !s.starts_with('-'))
                && d["index"].as_u64().is_some()
                && d["product"].as_str().is_some_and(|s| !s.is_empty())
                && d["budget_mib"].as_u64().is_some_and(|m| (1..=1<<24).contains(&m))
        };
        for (i, stage) in self.stages().iter().enumerate() {
            if !stage["first"].is_null() && stage["first"] != 0 || !stage["end"].is_null() && stage["end"] != Family::Flash.blocks() {
                return Err(format!("leave `first` and `end` out of Flash stages, or set 0 and {}", Family::Flash.blocks()).into());
            }
            if !valid_device(&stage["device"]) {
                return Err("each Flash target and draft device needs backend, index, product and budget_mib".into());
            }
            if !stage["pass_rows"].is_null() || !stage["expert_pool_slots"].is_null() {
                return Err("remote Flash requires per-layer expert_slots, without pass_rows or expert_pool_slots".into());
            }
            if !stage["expert_slots"].is_null() && stage["expert_slots"].as_u64().is_none_or(|n| !(1..=512).contains(&n)) {
                return Err("invalid Flash stage.expert_slots".into());
            }
            if i == 0 && stage["transfer"] == "peer" {
                return Err("the first Flash stage has no incoming peer".into());
            }
        }
        let head_stage = self.head_stage()?;
        let draft = &serve["draft"];
        if !draft.is_null() {
            let card = &draft["device"];
            if !valid_device(card) {
                return Err("each Flash target and draft device needs backend, index, product and budget_mib".into());
            }
            let cuda = card["backend"] == "cuda";
            if !draft["expert_slots"].is_null()
                && (!cuda || draft["expert_slots"].as_u64().is_none_or(|n| !(1..=512).contains(&n)))
            {
                return Err("Flash draft.expert_slots needs CUDA and 1 to 512 slots".into());
            }
            if (draft["target_head"] == true || draft["host_embeddings"] == true)
                && !cuda && card["backend"] != "hip"
            {
                return Err("host_embeddings and target_head need HIP or CUDA".into());
            }
            let head = &self.stages()[head_stage]["device"];
            if draft["target_head"] == true && (head["backend"] != card["backend"] || head["index"] != card["index"])
            {
                return Err("Flash target_head requires the target and MTP on the same card".into());
            }
        }
        if self.attention == Some(Attention::Precise) {
            return Err("Flash requires exact attention".into());
        }
        if !p["tile"].is_null() && p["tile"].as_u64().is_none_or(|n| n > 1024 || !n.is_multiple_of(16)) {
            return Err("remote Flash tile must be a multiple of 16 up to 1024".into());
        }
        if !draft.is_null() && !matches!(self.rows(), 16 | 64 | 128 | 256) {
            return Err("Flash MTP requires a tile of 16, 64, 128 or 256".into());
        }
        self.decode_rows()?;
        self.local_minimum()?;
        Ok(())
    }

    /// The engine accepts one named head on an owner without helpers.
    /// The default quote keeps it on the last local card, as before.
    fn head_stage(&self) -> Result<usize> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Part { stage: usize }
        let last = self.stages().len().checked_sub(1).ok_or("missing local card")?;
        let Some(head) = self.serve["plan"].get("head") else { return Ok(last) };
        let parts: Vec<Part> = serde_json::from_value(head.clone()).map_err(|_| "invalid serve.plan.head")?;
        match parts.as_slice() {
            [] => Ok(last),
            [part] => {
                let stage = self.stages().get(part.stage).ok_or("head names no local stage")?;
                if stage["helpers"].as_array().is_some_and(|helpers| !helpers.is_empty()) {
                    return Err("head does not support a stage with helpers yet".into());
                }
                Ok(part.stage)
            }
            _ => Err("head does not support more than one part yet".into()),
        }
    }

    /// Flash only: explicit helper expert lists are bound to the local stage.
    /// Tensor parallel helpers have an empty map and do not pin a routed prefix.
    fn local_minimum(&self) -> Result<usize> {
        let family = self.family()?;
        let mut minimum = 0;
        if family == Family::Nano {
            return Ok(minimum);
        }
        for (i, stage) in self.stages().iter().enumerate() {
            for helper in stage["helpers"].as_array().into_iter().flatten() {
                for block in helper["blocks"].as_object().into_iter().flat_map(|m| m.keys()) {
                    let id = block.parse::<usize>().map_err(|_| "invalid helper block")?;
                    let index = family.routed().binary_search(&id).map_err(|_| "helper block is not routed")?;
                    // Its blocks depend on where the card before it ends.
                    if i > 0 {
                        return Err("only the first Flash card of this computer can have helpers with experts".into());
                    }
                    minimum = minimum.max(index + 1);
                }
            }
        }
        Ok(minimum)
    }

    fn family(&self) -> Result<Family> {
        Ok(offer::family::deserialize(&self.serve["plan"]["family"])?)
    }

    fn shards(&self) -> Result<Vec<File>> {
        serde_json::from_value(self.serve["plan"]["shards"].clone()).map_err(|_| "invalid model shards in `serve.plan`".into())
    }

    fn target(&self) -> Result<String> {
        offer::pin(self.family()?, &self.shards()?)
    }

    fn decode_rows(&self) -> Result<usize> {
        if self.family()? == Family::Nano {
            return Ok(4);
        }
        let d = &self.serve["draft"];
        if d.is_null() {
            return Ok(1);
        }
        let n = d["depth"].as_u64().filter(|n| (1..=7).contains(n)).ok_or("Flash MTP needs depth 1..7")?;
        Ok(n as usize + 1)
    }

    /// This machine's cards, one stage each.
    fn stages(&self) -> &[Value] {
        self.serve["plan"]["stages"].as_array().map_or(&[], Vec::as_slice)
    }

    /// Every card here, those that only hold experts included.
    fn devices(&self) -> impl Iterator<Item = &Value> {
        self.stages().iter().flat_map(devices)
    }

    /// What every card of the chain calculates with.
    fn kernels(&self) -> Result<&str> {
        let mut all = self.devices().map(|d| match &d["path"] {
            Value::Null => Some("auto"),
            p => p.as_str(),
        });
        match all.next().flatten().filter(|k| offer::known_path(k)) {
            Some(k) if all.all(|p| p == Some(k)) => Ok(k),
            _ => Err("`path` of each stage's device must be auto, matrix or direct, and the same for all".into()),
        }
    }

    /// The best kind for this machine, or why it's the exact one. None for an
    /// engine that can't be told.
    async fn attention(&self) -> Result<Option<std::result::Result<(), &'static str>>> {
        let p = &self.serve["plan"];
        if self.family()? == Family::Flash {
            return Ok(Some(Err("Flash requires exact attention")));
        }
        let mut cards = vec![];
        for s in self.stages() {
            let d = &s["device"];
            let (Some(backend), Some(index)) = (d["backend"].as_str(), d["index"].as_u64()) else { return Ok(None) };
            cards.push(offer::probe(&self.engine.file, backend, index.try_into()?).await?);
        }
        let helped = self.stages().iter().any(|s| s["helpers"].as_array().is_some_and(|h| !h.is_empty()));
        let Some(best) = offer::attention(&cards, self.kernels()?, self.attention) else { return Ok(None) };
        let model = PathBuf::from(p["shards"][0]["file"].as_str().ok_or("`serve.plan` names no model")?);
        let eight = move || Gguf::open(&model).and_then(|m| m.tensor_shape("output.weight")).is_ok_and(|t| t.0 == DType::Q8_0);
        Ok(Some(if best.is_exact() {
            Err("this machine's card, owner or variables don't allow more")
        } else if helped {
            Err("several cards share one of this machine's layers")
        } else if !tokio::task::spawn_blocking(eight).await? {
            Err("the model isn't a Q8_0 file")
        } else {
            Ok(())
        }))
    }

    /// Most prompt rows at once. The engine would choose them as if all layers
    /// were here, so this program does.
    fn rows(&self) -> u32 {
        let rows = self.serve["plan"]["tile"].as_u64().and_then(|n| n.try_into().ok());
        let default = if self.serve["plan"]["family"] == "flash" && !self.serve["draft"].is_null() { 256 } else { offer::rows() };
        rows.filter(|n| *n > 0).unwrap_or(default)
    }

    /// Most messages with prompt rows on the way to a worker. Every worker of
    /// this program allows the engine's usual number.
    fn frames(&self) -> u32 {
        self.serve["pipeline"].as_u64().map_or(128, |n| n.try_into().unwrap_or(u32::MAX))
    }

    /// Which layers fit beside the rest on each of this machine's cards.
    async fn ends(&self, resident: Option<&Chosen>) -> Result<Vec<Vec<usize>>> {
        // The free memory says nothing while an engine holds its part of it.
        if let Some(chosen) = resident {
            return Ok(chosen.local_ends.clone());
        }
        let p = &self.serve["plan"];
        let (family, shards) = (self.family()?, self.shards()?);
        let mut stages = p["stages"].as_array().cloned().unwrap_or_default();
        self.leave_draft(&mut stages).await?;
        let (last, mut ends) = (stages.len() - 1, vec![]);
        let head = self.head_stage()?;
        for (i, stage) in stages.into_iter().enumerate() {
            let place = Place::Coordinator { front: i == 0, tail: i == last, head: i == head };
            let mut all = offer::reach(&self.engine.file, family, &shards, stage, &[self.capacity()?], self.rows(), place).await?;
            ends.push(all.pop().ok_or("no answer from the engine")?);
        }
        Ok(ends)
    }

    /// Waits while a card lacks the free memory for its budget. The engine
    /// would refuse that too, but only after the workers have loaded.
    async fn room(&self) -> Result<()> {
        for d in self.devices() {
            let (Some(backend), Some(index), Some(budget)) = (d["backend"].as_str(), d["index"].as_u64(), d["budget_mib"].as_u64()) else { continue };
            let v = offer::probe(&self.engine.file, backend, index.try_into()?).await?;
            let Some(free) = v["free"].as_u64().map(|n| n.saturating_sub(offer::HEADROOM) >> 20) else { continue };
            if budget > free {
                let name = d["product"].as_str().unwrap_or("card");
                return Err(Absent(format!(
                    "this machine's {name} ({backend} {index}) has room for {free} MiB now, and its `budget_mib` is {budget}. Close other programs that use it, or start again with a smaller budget"
                )).into());
            }
        }
        Ok(())
    }

    /// Takes the drafter's budget off the quotes for its card.
    async fn leave_draft(&self, stages: &mut [Value]) -> Result<()> {
        let draft = &self.serve["draft"]["device"];
        let (Some(backend), Some(index)) = (draft["backend"].as_str(), draft["index"].as_u64()) else { return Ok(()) };
        if !self.devices().any(|d| d["backend"] == backend && d["index"] == index) {
            return Ok(());
        }
        let probe = offer::probe(&self.engine.file, backend, index.try_into()?).await?;
        let Some(free) = probe["free"].as_u64() else {
            return if backend == "cuda" { Err("CUDA free memory unavailable for shared draft admission".into()) } else { Ok(()) };
        };
        for stage in stages {
            reserve_draft(&mut stage["device"], draft, free)?;
            for h in stage.get_mut("helpers").and_then(Value::as_array_mut).into_iter().flatten() {
                reserve_draft(&mut h["device"], draft, free)?;
            }
        }
        Ok(())
    }

    fn capacity(&self) -> Result<u32> {
        let c = self.serve["plan"]["capacity"].as_u64().and_then(|c| c.try_into().ok());
        c.ok_or_else(|| "`serve.plan` has no capacity".into())
    }
}

/// A stage's card, then its helpers.
fn devices(stage: &Value) -> impl Iterator<Item = &Value> {
    let helpers = stage.get("helpers").and_then(Value::as_array).into_iter().flatten();
    std::iter::once(&stage["device"]).chain(helpers.map(|h| &h["device"]))
}

/// Only limits the quote. The engine checks the real sizes against the owner's
/// own budgets before it loads. The same rule as its Card::admit_beside.
fn reserve_draft(card: &mut Value, draft: &Value, free: u64) -> Result<()> {
    if card["backend"] != draft["backend"] || card["index"] != draft["index"] {
        return Ok(());
    }
    let own = card["budget_mib"].as_u64().ok_or("missing target budget_mib")?;
    let reserved = draft["budget_mib"].as_u64().ok_or("missing draft budget_mib")?;
    let runtime = if draft["backend"] == "hip" { 384 } else { 0 };
    let room = free.saturating_sub(offer::HEADROOM) >> 20;
    if own > room {
        return Err("target budget leaves insufficient headroom".into());
    }
    let usable = own.min(room.saturating_sub(runtime).saturating_sub(reserved));
    if usable == 0 {
        return Err("no target memory left beside the draft budget".into());
    }
    card["budget_mib"] = usable.into();
    Ok(())
}

/// The engine's rule for its drafter, applied once. Without a strategy, a
/// DFlash2 file counts before the MTP checkpoint.
fn drafter(family: Family, draft: &Value) -> Result<Option<&'static str>> {
    if draft.is_null() {
        return Ok(None);
    }
    let named = |key: &str| draft[key].as_str().map(Path::new);
    let name = match draft.get("strategy").map_or(Some("auto"), Value::as_str) {
        Some("auto") if family == Family::Flash || draft["dflash2"].is_null() => "mtp",
        Some("dflash2") if family == Family::Flash => return Err("DFlash2 requires Nano; Flash uses MTP".into()),
        Some("auto" | "dflash2") => "dflash2",
        Some("mtp") => "mtp",
        _ => return Err("`serve.draft` needs the strategy auto, dflash2 or mtp".into()),
    };
    let file = named(if name == "mtp" { "checkpoint" } else { "dflash2" });
    if family == Family::Flash && file.is_none() {
        return Err("Flash needs a separate MTP checkpoint".into());
    }
    // Without a file, the drafter is a part of the target's own file.
    if file.is_some_and(|f| !f.is_file()) {
        return Err(format!("the file of the {name} drafter is missing").into());
    }
    Ok(Some(name))
}

#[derive(Clone)]
struct Candidate {
    id: String,
    fingerprint: String,
    offer: Offer,
    link: Link,
    way: Way,
}

impl Candidate {
    /// Nano uses the old format convention. Flash carries locality and format separately.
    fn network(&self) -> &'static str {
        if self.offer.family == Family::Flash {
            return if self.way.local { "lan" } else { "wan" };
        }
        match self.way.format {
            Format::Int8 => "wan",
            Format::Float32 => "lan",
        }
    }
}

/// A chosen chain. Its files are written only when no engine uses the old ones.
struct Chosen {
    /// What each card here can hold, asked while no engine ran.
    local_ends: Vec<Vec<usize>>,
    all: Vec<Candidate>,
    plan: plan::Plan,
    /// What this machine may use, see `Session::attention`.
    best: Option<std::result::Result<(), &'static str>>,
    /// Workers whose parts failed repeatedly, used or not.
    doubted: Vec<String>,
}

impl Chosen {
    /// The kind that all machines use, and why it isn't the faster one.
    fn attention(&self) -> (Attention, &'static str) {
        let used = || self.plan.ranges.iter().map(|r| &self.all[r.worker]);
        let why = match self.best {
            None => "this machine's engine has no other",
            Some(Err(why)) => why,
            Some(Ok(())) if used().any(|w| w.offer.attention.is_exact()) => "a worker's card, owner or engine doesn't allow more",
            Some(Ok(())) if used().any(|w| !Attention::Precise.fits(w.network())) => "not allowed with this link's format",
            Some(Ok(())) => return (Attention::Precise, ""),
        };
        (Attention::Exact, why)
    }

    fn uses(&self, id: &str) -> bool {
        self.plan.ranges.iter().any(|r| self.all[r.worker].id == id)
    }

    fn tell(&self) {
        for id in &self.doubted {
            eprintln!("moenet_doubt,{id},its part failed repeatedly,{}", if self.uses(id) { "used" } else { "left out" });
        }
        for r in &self.plan.ranges {
            eprintln!("moenet_range,{},{},{}", self.all[r.worker].id, r.first, r.end);
        }
        let uses = |f| self.plan.ranges.iter().any(|r| self.all[r.worker].way.format == f);
        if uses(Format::Float32) {
            eprintln!("moenet_format,float32");
        }
        if uses(Format::Int8) {
            eprintln!("moenet_format,int8");
        }
        match self.attention() {
            (Attention::Precise, _) => eprintln!("moenet_attention,precise"),
            (Attention::Exact, why) => eprintln!("moenet_attention,exact,{why}"),
        }
        eprintln!("moenet_estimate,{:.0} ms per round,{:.1} ms per 16 prompt rows", self.plan.round_ms, self.plan.batch_ms);
    }

    fn chain(&self) -> Value {
        let ranges = self.plan.ranges.iter().map(|r| json!([self.all[r.worker].id, r.first, r.end, r.cuts]));
        json!([self.plan.cuts, ranges.collect::<Vec<_>>()])
    }

    /// The workers whose own links couldn't be opened again. Others may have
    /// lost theirs once at the same time, which says nothing about them. One
    /// that wasn't connected refused nothing, and may be back in a moment.
    fn refusing<'a>(&'a self, broken: &Broken) -> impl Iterator<Item = &'a str> {
        let b = broken.lock().unwrap();
        let (down, away): (Vec<u32>, _) = (b.down.iter().filter(|(_, n)| **n > 1).map(|(first, _)| *first).collect(), b.away.clone());
        self.workers(down).filter(move |id| !away.contains(*id))
    }

    /// The workers that were lost again and again.
    fn failing<'a>(&'a self, broken: &Broken) -> impl Iterator<Item = &'a str> {
        let often: Vec<u32> = {
            let mut b = broken.lock().unwrap();
            b.lost.retain(|_, of| {
                of.retain(|t| t.elapsed() < DOUBT);
                !of.is_empty()
            });
            b.lost.iter().filter(|(_, of)| of.len() >= LOSSES).map(|(first, _)| *first).collect()
        };
        self.workers(often)
    }

    fn workers(&self, firsts: Vec<u32>) -> impl Iterator<Item = &str> {
        let of = self.plan.ranges.iter().filter(move |r| firsts.contains(&(r.first as u32)));
        of.map(|r| self.all[r.worker].id.as_str())
    }
}

/// When each worker's part failed, by its code.
#[derive(Default)]
struct Doubts(Mutex<HashMap<String, Vec<Instant>>>);

impl Doubts {
    fn add(&self, id: &str, times: usize) {
        let mut all = self.0.lock().unwrap();
        let of = all.entry(id.into()).or_default();
        of.retain(|t| t.elapsed() < DOUBT);
        of.extend(vec![Instant::now(); times]);
    }

    /// The workers whose parts failed repeatedly.
    fn all(&self) -> Vec<String> {
        let all = self.0.lock().unwrap();
        let often = all.iter().filter(|(_, of)| of.iter().filter(|t| t.elapsed() < DOUBT).count() > 1);
        let mut ids: Vec<String> = often.map(|(id, _)| id.clone()).collect();
        ids.sort();
        ids
    }

    fn about(&self, id: &str) -> bool {
        self.all().iter().any(|d| d == id)
    }
}

/// A worker of the chain is connected again, so there is nothing to replace.
#[derive(Debug)]
struct Back;

impl std::fmt::Display for Back {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a worker is back")
    }
}
impl std::error::Error for Back {}

/// Connected workers with a fitting offer. The others are named with a reason,
/// but only the first time. Workers that the running engine still uses can't
/// answer now, so their last offer counts.
/// The second list has the workers that are there, but can't take part.
async fn candidates(folder: &Path, s: &Session, engine: Option<u32>, old: &[Candidate], still: &HashSet<String>, away: &[String]) -> Result<(Vec<Candidate>, Vec<String>)> {
    let (_, list) = call(folder, json!({"command": "list"})).await?;
    if list["workers"].as_array().into_iter().flatten().any(|w| w["status"] == "ready" && away.iter().any(|id| w["id"] == **id)) {
        return Err(Back.into());
    }
    let quiet = !old.is_empty();
    let kernels = s.kernels()?;
    let (mut all, mut refused) = (vec![], vec![]);
    for w in list["workers"].as_array().into_iter().flatten() {
        let text = |k: &str| w[k].as_str().unwrap_or_default().to_string();
        let (id, fingerprint) = (text("id"), text("fingerprint"));
        let known = || old.iter().find(|c| c.id == id && c.fingerprint == fingerprint).cloned();
        let status = text("status");
        if status != "ready" {
            if status == "running" || still.contains(&id) {
                all.extend(known());
            }
            continue;
        }
        let asked = json!({"command": "inspect", "id": id, "peer_sha256": fingerprint});
        let answer = match call(folder, asked).await {
            Ok((_, v)) => v,
            Err(e) => {
                match known().filter(|_| still.contains(&id)) {
                    Some(c) => all.push(c),
                    None => skipped(quiet, &id, &e.to_string(), &mut refused),
                }
                continue;
            }
        };
        let offer: Option<Offer> = serde_json::from_value(answer["offer"].clone())?;
        let link: Option<Link> = serde_json::from_value(answer["link"].clone())?;
        let (Some(offer), Some(link)) = (offer, link) else {
            skipped(quiet, &id, "no offer", &mut refused);
            continue;
        };
        let why = if offer.family != s.family()? || offer.model_sha256 != s.target()? {
            "another model"
        } else if offer.capacity < s.capacity()? {
            "a smaller context"
        } else if !offer::same_engine((engine, &s.engine.sha256), (offer.session, &offer.engine_sha256)) {
            "another engine version"
        } else if !offer.paths.iter().any(|p| p == kernels) {
            "its owner doesn't allow these kernels"
        } else {
            let way = way(folder, s, &id, old).await?;
            if !quiet {
                let kind = if way.local { "local" } else { "internet" };
                eprintln!("moenet_way,{id},{kind},{:?}", way.format);
                eprintln!(
                    "moenet_offer,{id},{},{} MiB,{:.1} ms,{:.0} Mbit/s to it,{:.0} Mbit/s back",
                    offer.products(), offer.cards.iter().map(|c| c.budget_mib).sum::<u64>(), link.rtt_ms, link.up_mbps, link.down_mbps
                );
            }
            all.push(Candidate { id, fingerprint, offer, link, way });
            continue;
        };
        skipped(quiet, &id, why, &mut refused);
    }
    Ok((all, refused))
}

/// The two sides agree within a few round trips after they connect. If the
/// connection for notes is lost again and again, the last result counts.
async fn way(folder: &Path, s: &Session, id: &str, old: &[Candidate]) -> Result<Way> {
    let fixed = |class| Way::of(class, class::Rules::open(folder)?.formats(class), s.link_format);
    match s.network.as_deref() {
        Some("lan") => return fixed(Class::Local),
        Some(_) => return fixed(Class::Internet),
        None => (),
    }
    let asked = json!({"command": "module", "module": class::NAME, "body": {"id": id}});
    for _ in 0..20 {
        if let Ok((_, v)) = call(folder, asked.clone()).await {
            if let Some(w) = Way::read(&v, s.link_format)? {
                return Ok(w);
            }
        }
        sleep(Duration::from_millis(250)).await;
    }
    if let Some(c) = old.iter().find(|c| c.id == id) {
        return Ok(c.way);
    }
    eprintln!("moenet_warning,{id} hasn't agreed on its kind of link. It counts as internet");
    fixed(Class::Internet)
}

fn skipped(quiet: bool, id: &str, why: &str, refused: &mut Vec<String>) {
    refused.push(id.into());
    if !quiet {
        eprintln!("moenet_skipped,{id},{why}");
    }
}

/// Writes the files of one session and returns the engine's configuration.
fn write(folder: &Path, s: &Session, chosen: &Chosen, session: &str) -> Result<PathBuf> {
    let Chosen { all, plan, .. } = chosen;
    let (attention, _) = chosen.attention();
    let dir = std::path::absolute(state::folder(folder))?.join("session");
    platform::private_dir(&dir)?;
    let transport = std::env::current_exe()?;
    let transport = json!({"file": transport, "sha256": file_digest(&transport)?});
    let mut remote = vec![];
    let readouts = s.serve["draft"]["strategy"] == "dflash2";
    for (i, r) in plan.ranges.iter().enumerate() {
        let w = &all[r.worker];
        let a = Assignment {
            version: 1,
            family: s.family()?,
            link_format: (s.family()? == Family::Flash).then_some(w.way.format),
            target_sha256: s.target()?,
            first: r.first,
            end: r.end,
            cuts: r.cuts.clone(),
            capacity: s.capacity()?,
            network: w.network().into(),
            readouts,
            path: s.kernels()?.into(),
            session: Some(session.into()),
            attention,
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
        let mut peer = json!({"first": r.first, "end": r.end, "network": w.network(), "residual_only": !readouts,
            "endpoint": {"transport": transport, "link": link, "timeout_ms": s.timeout_ms}});
        if a.family == Family::Flash {
            // The first reply waits for all three shard checks and the cold
            // load, which takes long with slow disks or cards. A lost worker is
            // still noticed by its missing signs of life. Keep the owner's
            // shorter deadline for ongoing traffic.
            peer["endpoint"]["startup_timeout_ms"] = 1_800_000.into();
        }
        if let Some(format) = a.link_format {
            peer["link_format"] = json!(format);
        }
        remote.push(peer);
    }
    let mut config = s.serve.clone();
    config["remote"] = remote.into();
    config["plan"]["tile"] = s.rows().into();
    let stages = config["plan"]["stages"].as_array_mut().ok_or("`serve.plan` has no stages")?;
    for (i, stage) in stages.iter_mut().enumerate() {
        let first = i.checked_sub(1).map_or(0, |i| plan.cuts[i]);
        offer::place(stage, first, plan.cuts.get(i).copied().unwrap_or(s.family()?.blocks()));
    }
    if chosen.best.is_some() {
        config["attention"] = json!(attention);
    }
    // A signal would also cut its links, and it would report a failure.
    config["stop_with_stdin"] = true.into();
    let file = dir.join("serve.json");
    state::save(&file, &config)?;
    Ok(file)
}

fn file_digest(path: &Path) -> Result<String> {
    Ok(crypto::text(crypto::sha(&std::fs::read(path)?)))
}

pub async fn run(folder: PathBuf, path: &Path, stop: watch::Receiver<bool>) -> Result<()> {
    let mut s = Session::open(path)?;
    platform::one_engine(&folder)?;
    if s.family()? == Family::Flash {
        s.engine.verify().await?;
        offer::version(&s.engine.file, Family::Flash).await?;
    }
    let _awake = platform::awake();
    // The engine's own default may be the portable kernels.
    for stage in s.serve["plan"]["stages"].as_array_mut().into_iter().flatten() {
        let auto = |d: &mut Value| {
            if let Some(d) = d.as_object_mut() {
                d.entry("path").or_insert("auto".into());
            }
        };
        auto(&mut stage["device"]);
        for h in stage.get_mut("helpers").and_then(Value::as_array_mut).into_iter().flatten() {
            auto(&mut h["device"]);
        }
    }
    let shards = s.shards()?;
    let card = |(stage, device): (&Value, &Value)| {
        let expert_slots = serde_json::from_value(stage["expert_slots"].clone())?;
        Ok(Subject { engine: &s.engine, family: s.family()?, shards: &shards, layer_files: false, expert_slots, device: device.clone(), attention: s.attention, skip: s.skip_selftest })
    };
    let own = s.stages().iter().map(|stage| Ok((card((stage, &stage["device"]))?, stage["helpers"].as_array().is_some_and(|h| !h.is_empty())))).collect::<Result<_>>()?;
    let cards = s.stages().iter().flat_map(|stage| devices(stage).map(move |d| (stage, d))).map(card).collect::<Result<_>>()?;
    let Some(tested) = selftest::each(&folder, cards, &stop).await? else { return Ok(()) };
    let Some(speeds) = speed::coordinator(&folder, own, s.layer_ms, &stop).await? else { return Ok(()) };
    (s.tested, s.speeds) = (Some(tested), speeds);
    let mut last = None;
    let result = engines(&folder, &s, stop, &mut last).await;
    if let Some(session) = last {
        report::wait(&folder, &session).await;
    }
    result
}

/// `last` is the number of the newest session.
async fn engines(folder: &Path, s: &Session, mut stop: watch::Receiver<bool>, last: &mut Option<String>) -> Result<()> {
    let mut failures = 0;
    let mut starts = Starts::default();
    let mut next = None;
    let doubts = Doubts::default();
    let mut said = String::new();
    loop {
        match once(folder, s, next.take(), &doubts, &mut starts, &mut stop, last).await {
            Ok(None) => return Ok(()),
            Ok(chosen) => {
                next = chosen;
                failures = 0;
                continue;
            }
            Err(e) if e.is::<Final>() => return Err(e),
            Err(e) if e.is::<Absent>() => {
                let e = e.to_string();
                if e != said {
                    eprintln!("moenet_waiting,{e}");
                    said = e;
                }
                tokio::select! {
                    _ = sleep(LOOK) => continue,
                    _ = stop.wait_for(|s| *s) => return Ok(()),
                }
            }
            Err(e) => {
                said.clear();
                eprintln!("moenet_session,failed,{e}");
                failures = if starts.stable() { 1 } else { failures + 1 };
                if failures >= TRIES {
                    return Err(format!("{TRIES} starts in a row failed, the last one: {e}").into());
                }
            }
        }
        let ms = pause(failures, u32::from_ne_bytes(crypto::random()?));
        tokio::select! {
            _ = sleep(Duration::from_millis(ms)) => (),
            _ = stop.wait_for(|s| *s) => return Ok(()),
        }
    }
}

/// What earlier starts tell about the next one.
#[derive(Default)]
struct Starts {
    /// Failures while loading since an engine last served, by the worker
    /// whose part it was. None is this machine.
    loads: HashMap<Option<String>, u32>,
    /// When the last engine began to serve.
    serving: Option<Instant>,
}

impl Starts {
    /// The time for loading doesn't count, or a large model that never loads
    /// would be tried for ever.
    fn stable(&self) -> bool {
        self.serving.is_some_and(|t| t.elapsed() > STABLE)
    }

    fn ended(&mut self, serving: Option<Instant>, part: Option<&str>) {
        self.serving = serving;
        if serving.is_some() {
            self.loads.clear();
        } else {
            *self.loads.entry(part.map(Into::into)).or_default() += 1;
        }
    }

    fn hopeless(&self, part: Option<&str>) -> bool {
        self.loads.get(&part.map(Into::into)).is_some_and(|n| *n >= LOADS)
    }
}

/// The first chain of an engine, without a worker whose part never loads.
async fn start(folder: &Path, s: &Session, doubts: &Doubts, starts: &Starts) -> Result<Chosen> {
    s.room().await?;
    let began = Instant::now();
    loop {
        let chosen = prepare(folder, s, None, &HashSet::new(), &[], doubts).await?;
        // `prepare` has left it out if it could.
        let Some(id) = chosen.all.iter().map(|c| &c.id).find(|id| chosen.uses(id) && starts.hopeless(Some(id))) else {
            return Ok(chosen);
        };
        // The others may be connecting again after the failed start.
        if s.required.contains(id) || began.elapsed() > AWAY {
            return Err(Final(format!("the part of worker {id} failed {LOADS} times while it loaded, and no chain without it is possible. Its log says why. Too little free memory on its card is one cause")).into());
        }
        eprintln!("moenet_waiting,there is no chain without worker {id} now");
        sleep(LOOK).await;
    }
}

/// None after the owner's stop, or the chain for the next engine. An engine
/// that ends by itself is an error.
async fn once(
    folder: &Path,
    s: &Session,
    next: Option<Chosen>,
    doubts: &Doubts,
    starts: &mut Starts,
    stop: &mut watch::Receiver<bool>,
    last: &mut Option<String>,
) -> Result<Option<Chosen>> {
    // Otherwise, a failure before the next engine starts would count as one of
    // the last engine.
    starts.serving = None;
    let chosen = match next {
        Some(c) => tokio::select! {
            // The last engine has ended, so its memory counts again.
            r = s.ends(None) => {
                let ends = r?;
                if ends == c.local_ends { c } else { select(s, c.all, ends, c.best, doubts)? }
            },
            _ = stop.wait_for(|s| *s) => return Ok(None),
        },
        None => tokio::select! {
            r = start(folder, s, doubts, starts) => r?,
            _ = stop.wait_for(|s| *s) => return Ok(None),
        },
    };
    chosen.tell();
    let session = report::session()?;
    let config = write(folder, s, &chosen, &session)?;
    let teller = teller(folder, s, &chosen, session);
    *last = Some(teller.session.clone());
    let result = engine(folder, s, &chosen, &config, doubts, starts, teller.own.clone(), stop).await;
    let reason = match &result {
        Ok(None) => Reason::Stopped,
        Ok(Some(_)) => Reason::Changed,
        Err(_) => Reason::Failed,
    };
    teller.end(reason).await;
    result
}

fn teller(folder: &Path, s: &Session, chosen: &Chosen, session: String) -> Teller {
    let whole = |x: f64| x.clamp(0., 1e12) as u64;
    let range = |r: &plan::Range| {
        let Candidate { link, way, .. } = &chosen.all[r.worker];
        let network = match way.format {
            Format::Int8 => report::Network::Wan,
            Format::Float32 => report::Network::Lan,
        };
        report::Range {
            first: r.first as u32, end: r.end as u32, network, rtt_us: whole(link.rtt_ms * 1000.), there_kbit: whole(link.up_mbps * 1000.),
            back_kbit: whole(link.down_mbps * 1000.), links: 0, lost: 0, stream: None,
        }
    };
    let product = offer::products(s.devices().filter_map(|d| d["product"].as_str()));
    let capacity = s.capacity().unwrap_or_default();
    let mut own = report::own(&product, s.tested.unwrap_or(Tested::UNKNOWN), capacity, chosen.plan.ranges.iter().map(range).collect());
    own.kernels = Kernels::named(&s.serve["plan"]["stages"][0]["device"]);
    own.attention = Some(chosen.attention().0);
    let workers = chosen.plan.ranges.iter().map(|r| chosen.all[r.worker].id.clone()).collect();
    Teller::start(folder, session, workers, own)
}

/// Runs one engine until the owner's stop, its own end or a better chain.
#[allow(clippy::too_many_arguments)]
async fn engine(
    folder: &Path,
    s: &Session,
    chosen: &Chosen,
    config: &Path,
    doubts: &Doubts,
    starts: &mut Starts,
    own: Shared<Own>,
    stop: &mut watch::Receiver<bool>,
) -> Result<Option<Chosen>> {
    let mut engine = Command::new(&s.engine.file);
    // Ctrl-C in a terminal is for this program only.
    let ask = platform::engine(&mut engine)?;
    let mut child = engine
        .arg("serve")
        .arg(config)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|_| "the engine doesn't start")?;
    // `wait` would close it, and that means stop.
    let stdin = child.stdin.take();
    let log = child.stderr.take().ok_or("no log from the engine")?;
    let broken = Arc::new(Broken::default());
    let serving = Arc::new(OnceLock::new());
    let failed = Arc::new(Mutex::new(None));
    let log = tokio::spawn(follow(log, broken.clone(), failed.clone(), serving.clone(), own));
    let next = tokio::select! {
        r = child.wait() => {
            let _ = timeout(Duration::from_secs(5), log).await;
            let mut why = format!("the engine ended with {}", r?);
            let failed: Option<String> = failed.lock().unwrap().take();
            starts.ended(serving.get().copied(), failed.as_deref());
            if serving.get().is_none() {
                if let Some(id) = failed {
                    doubts.add(&id, 1);
                    why += &format!(", because the part of worker {id} failed. Its log says why");
                } else if starts.hopeless(None) {
                    return Err(Final(format!("{why} {LOADS} times while it loaded. Its last lines say why")).into());
                }
            }
            return Err(why.into());
        }
        _ = stop.wait_for(|s| *s) => None,
        c = replacement(folder, s, chosen, &broken, doubts) => Some(c),
    };
    let serving = serving.get().is_some();
    if serving {
        starts.loads.clear();
    }
    if !finish(&mut child, stdin, &ask, serving).await? {
        // After a lost worker, and while it loads, an engine often can't end
        // without an error. It has ended, and that is enough here.
        if next.is_none() && serving {
            return Err(Final("the engine didn't end in order".into()).into());
        }
        eprintln!("moenet_warning,the engine ended with an error");
    }
    let _ = timeout(Duration::from_secs(5), log).await;
    eprintln!("moenet_session,{}", if next.is_some() { "changed" } else { "ok" });
    Ok(next)
}

/// What the engine said about its links, by the first block of their range.
type Broken = Mutex<Troubles>;

#[derive(Default)]
struct Troubles {
    /// The links that are down. The number counts the messages about it since
    /// the link last worked.
    down: BTreeMap<u32, u32>,
    /// When links that had worked were lost.
    lost: BTreeMap<u32, Vec<Instant>>,
    /// The workers that weren't connected at the last try, by their codes.
    away: HashSet<String>,
}

impl Troubles {
    /// Why a part failed: the worker's code and the reason.
    fn part(&mut self, text: &str) {
        let (id, why) = text.split_once(',').unwrap_or((text, ""));
        if why.trim_end() == link::AWAY {
            self.away.insert(id.into());
        } else {
            self.away.remove(id);
        }
    }

    fn lost(&mut self, first: u32) {
        let n = self.down.entry(first).or_default();
        *n += 1;
        if *n == 1 {
            self.lost.entry(first).or_default().push(Instant::now());
        }
    }

    fn back(&mut self, first: u32) {
        self.down.remove(&first);
    }
}

/// Ends only with another chain, for a worker that was lost and stays away,
/// refuses its part now, or was lost again and again. Until then the engine
/// keeps its layers, and uses the old links again once it can.
async fn replacement(folder: &Path, s: &Session, chosen: &Chosen, broken: &Broken, doubts: &Doubts) -> Chosen {
    let mut since = None;
    let (mut said, mut pause, mut looks) = (String::new(), LOOK, 0);
    loop {
        sleep(pause).await;
        // The engine opens links only for a request. So the first message
        // says that a link ended. Another one says that for 30 s it couldn't
        // open it again. Then the worker refuses, unless it isn't connected.
        // A worker that always comes back and fails again is connected most of
        // the time, so its losses are counted too.
        // No chain can do without a required one, and looking for another would
        // free the cards that wait for its next connection.
        let failing: Vec<&str> = chosen.failing(broken).filter(|id| !s.required.iter().any(|r| r == id)).collect();
        if failing.is_empty() && broken.lock().unwrap().down.is_empty() {
            since = None;
            (pause, looks) = (LOOK, 0);
            said.clear();
            continue;
        }
        let blamed: Vec<&str> = chosen.refusing(broken).chain(failing.iter().copied()).collect();
        let here = all_here(folder, chosen).await;
        // The next absence is news again.
        if matches!(here, Ok(true)) && said.starts_with("away") {
            said.clear();
        }
        match here {
            // One that fails again and again may be away at each look.
            Ok(here) if here && !blamed.is_empty() || !failing.is_empty() => {
                since = None;
                blamed.iter().filter(|id| !doubts.about(id)).for_each(|id| doubts.add(id, 2));
            }
            Ok(true) => {
                since = None;
                continue;
            }
            Ok(false) if since.get_or_insert_with(Instant::now).elapsed() > AWAY => (),
            _ => continue,
        }
        // Asking the others for a new plan frees their cards. Without a
        // required worker there is none, so they keep their models meanwhile.
        let seen = settled(folder, chosen, &failing).await;
        let chain = chosen.plan.ranges.iter().map(|r| &chosen.all[r.worker].id);
        let missing: Vec<_> = chain.filter(|id| !seen.contains(*id)).cloned().collect();
        if missing.iter().any(|id| s.required.contains(id)) {
            let why = format!("away: {}", missing.join(" and "));
            if why != said {
                eprintln!("moenet_waiting,{why}");
                said = why;
            }
            continue;
        }
        // The last one came back a moment ago. The next request goes on with
        // this chain, and another one would only load everything again.
        if missing.is_empty() && blamed.is_empty() {
            continue;
        }
        // Each new request opens all links again. If they come quickly, a
        // healthy worker is hardly ever free to be asked. What it said for
        // this engine still counts then.
        let still: HashSet<String> = seen.into_iter().filter(|id| !blamed.contains(&id.as_str())).collect();
        let away = if blamed.is_empty() { &missing[..] } else { &[] };
        match prepare(folder, s, Some(chosen), &still, away, doubts).await {
            // With fewer layers, a worker that refuses its part may take it.
            // One that fails again and again wouldn't get better. Another
            // worker may only be connecting again, so this looks a few times.
            Ok(c) if failing.iter().any(|id| c.uses(id)) => {
                eprintln!("moenet_waiting,there is no chain without worker {} now", failing.join(" and "));
                looks += 1;
                if looks % 6 != 0 {
                    continue;
                }
            }
            // They came back while this asked the others. Small differences
            // between two measurements can move a cut, which is no reason. At
            // this moment their links may just be opening, so the new chain
            // tells it more surely than the list of connections.
            Ok(c) if blamed.is_empty() && (missing.iter().all(|id| c.uses(id)) || matches!(all_here(folder, chosen).await, Ok(true))) => {
                since = None;
                continue;
            }
            // Loading everything again for the same chain helps nobody.
            Ok(c) if (c.chain(), c.attention().0) != (chosen.chain(), chosen.attention().0) => return c,
            Ok(_) => eprintln!("moenet_waiting,there is no better chain than the present one"),
            Err(e) if e.is::<Back>() => {
                since = None;
                continue;
            }
            // Each look measures the links, so later the pauses grow.
            Err(e) => {
                // The plan alone would only complain about too little memory.
                let e = if missing.is_empty() { e.to_string() } else { without(&missing, &e.to_string()) };
                if e != said {
                    eprintln!("moenet_waiting,{e}");
                    said = e;
                }
                looks += 1;
                if looks > 6 {
                    pause = (pause * 2).min(AWAY);
                }
                continue;
            }
        }
        since = None;
        let mut b = broken.lock().unwrap();
        b.down.values_mut().for_each(|n| *n = 1);
        b.lost.clear();
    }
}

fn without(missing: &[String], why: &str) -> String {
    let ids = missing.join(" and ");
    if missing.len() > 1 { format!("workers {ids} are away, and without them {why}") } else { format!("worker {ids} is away, and without it {why}") }
}

/// The workers of the chain that are connected.
async fn here(folder: &Path, chosen: &Chosen) -> Result<Vec<String>> {
    let (_, list) = call(folder, json!({"command": "list"})).await?;
    let workers = list["workers"].as_array().ok_or("no workers")?;
    let here = |id: &str| workers.iter().any(|w| w["id"] == id && ["ready", "running"].iter().any(|s| w["status"] == *s));
    let chain = chosen.plan.ranges.iter().map(|r| &chosen.all[r.worker].id);
    Ok(chain.filter(|id| here(id)).cloned().collect())
}

async fn all_here(folder: &Path, chosen: &Chosen) -> Result<bool> {
    Ok(here(folder, chosen).await?.len() == chosen.plan.ranges.len())
}

/// A lost link ends all links of a session, so for a moment healthy workers
/// are away too. This waits until all that were seen meanwhile are here at
/// the same time, for 10 s at most. Returns everyone who was seen.
async fn settled(folder: &Path, chosen: &Chosen, failing: &[&str]) -> HashSet<String> {
    let began = Instant::now();
    let others = chosen.plan.ranges.len().saturating_sub(failing.len());
    let (mut seen, mut all) = (HashSet::new(), HashSet::new());
    while began.elapsed() < LOOK * 2 {
        let mut now: HashSet<String> = here(folder, chosen).await.unwrap_or_default().into_iter().collect();
        all.extend(now.iter().cloned());
        now.retain(|id| !failing.contains(&id.as_str()));
        seen.extend(now.iter().cloned());
        if now.len() == others || began.elapsed() > LOOK && now == seen {
            return all;
        }
        sleep(Duration::from_millis(250)).await;
    }
    all
}

/// The best chain now. `resident` is the one whose engine still runs, and its
/// workers in `still` were connected a moment ago. Those in `away` weren't. If
/// one is back, this asks nobody: a question frees the card that it kept loaded.
async fn prepare(folder: &Path, s: &Session, resident: Option<&Chosen>, still: &HashSet<String>, away: &[String], doubts: &Doubts) -> Result<Chosen> {
    s.engine.verify().await.map_err(|_| Final("the engine is missing or changed".into()))?;
    let version = offer::version(&s.engine.file, s.family()?).await?;
    let old = resident.map_or(&[][..], |c| c.all.as_slice());
    let (all, refused) = candidates(folder, s, version, old, still, away).await?;
    if let Some(id) = s.required.iter().find(|id| !all.iter().any(|c| c.id == **id)) {
        let why = format!("the required worker {id} isn't ready");
        return Err(if refused.contains(id) { why.into() } else { Absent(why).into() });
    }
    if all.is_empty() {
        let why = "no worker is ready";
        return Err(if refused.is_empty() { Absent(why.into()).into() } else { why.into() });
    }
    let ends = s.ends(resident).await?;
    let best = match resident { Some(c) => c.best, None => s.attention().await? };
    select(s,all,ends,best,doubts)
}

fn select(
    s: &Session, all: Vec<Candidate>, ends: Vec<Vec<usize>>, best: Option<std::result::Result<(), &'static str>>, doubts: &Doubts
) -> Result<Chosen> {
    let capacity = s.capacity()?;
    if s.speeds.len() != ends.len() {
        return Err("a card without a speed".into());
    }
    let (family, decode_rows, minimum) = (s.family()?, s.decode_rows()?, s.local_minimum()?);
    let choose = |without: bool, kind: Attention| {
        let local: Vec<_> = ends.iter().zip(&s.speeds).map(|(ends, s)| Card { ends: ends.clone(), speed: s.with(kind) }).collect();
        let remotes = all.iter().map(|c| {
            let required = s.required.contains(&c.id);
            let out = without && !required && doubts.about(&c.id);
            let ends = c.offer.ends(capacity).filter(|_| !out).unwrap_or_default();
            let card = |(i, card): (usize, &offer::Card)| {
                let ends = ends.get(i).map(|e| e.to_vec()).unwrap_or_default();
                let known = card.exact_ms.filter(|_| kind.is_exact()).or(card.layer_ms);
                Card { ends, speed: known.or(s.layer_ms).unwrap_or_else(|| speed::slowest(&s.speeds, kind)) }
            };
            Remote { cards: c.offer.cards.iter().enumerate().map(card).collect(), link: c.link, way: c.way, required }
        });
        plan::choose(family, &local, &remotes.collect::<Vec<_>>(), s.rows(), s.frames(), decode_rows, minimum)
    };
    let plan = |kind| choose(true, kind).or_else(|_| choose(false, kind));
    let (fast, exact) = (plan(Attention::Precise)?, plan(Attention::Exact)?);
    // One that isn't connected at this moment is left out too.
    let mut chosen = Chosen { all: all.clone(), plan: fast, best, doubted: doubts.all(), local_ends: ends.clone() };
    // The chain decides which kernels all its machines can use, and they decide its speed.
    if chosen.attention().0.is_exact() {
        chosen.plan = exact;
    }
    Ok(chosen)
}

/// The engine ends its links in order. It is never killed: a card may be
/// working. False if it reported an error.
async fn finish(child: &mut Child, stdin: Option<ChildStdin>, ask: &platform::Stop, serving: bool) -> Result<bool> {
    drop(stdin);
    if !serving {
        // While it loads, it doesn't look at its input yet.
        ask.ask(child)?;
    }
    loop {
        match timeout(STABLE, child.wait()).await {
            Ok(r) => return Ok(r?.success()),
            Err(_) => eprintln!("moenet_waiting,the engine still works"),
        }
    }
}

/// The engine's log goes to ours. Long lines are cut.
async fn follow(
    log: impl tokio::io::AsyncRead + Unpin,
    broken: Arc<Broken>,
    failed: Arc<Mutex<Option<String>>>,
    serving: Arc<OnceLock<Instant>>,
    own: Shared<Own>,
) {
    let mut log = BufReader::new(log);
    let mut line = vec![];
    while let Ok(1..) = (&mut log).take(4096).read_until(b'\n', &mut line).await {
        let text = String::from_utf8_lossy(&line);
        eprintln!("{}", text.trim_end());
        report::lock(&own).line(text.trim_end());
        if let Some(address) = text.strip_prefix("serving,") {
            serving.get_or_init(Instant::now);
            eprintln!("moenet_serving,{}", address.trim_end());
        }
        let first = |s: &str| s.split(',').next().and_then(|n| n.trim_end().parse().ok());
        if let Some(first) = text.strip_prefix("remote_lost,").and_then(first) {
            broken.lock().unwrap().lost(first);
        } else if let Some(first) = text.strip_prefix("remote_back,").and_then(first) {
            broken.lock().unwrap().back(first);
        } else if let Some(part) = text.strip_prefix(link::PART) {
            broken.lock().unwrap().part(part);
            // The engine ends after the first one, and that breaks the others.
            failed.lock().unwrap().get_or_insert_with(|| part.split(',').next().unwrap_or_default().into());
        }
        line.clear();
    }
}

#[test]
fn a_worker_is_doubted_after_two_failures() {
    let d = Doubts::default();
    d.add("a", 1);
    assert!(!d.about("a") && !d.about("b"));
    d.add("a", 1);
    d.add("b", 2);
    assert!(d.about("a") && d.about("b"));
}

#[test]
fn a_part_that_never_loads_ends_the_session() {
    let mut s = Starts::default();
    for part in [None, Some("a")] {
        s.ended(None, part);
        assert!(!s.hopeless(part) && !s.stable());
        s.ended(None, part);
        // Also after a long time, because only serving counts.
        assert!(s.hopeless(part) && !s.stable());
    }
    assert!(!s.hopeless(Some("b")));
    s.ended(Some(Instant::now()), None);
    assert!(!s.hopeless(None) && !s.hopeless(Some("a")) && !s.stable());
    if let Some(t) = Instant::now().checked_sub(2 * STABLE) {
        s.ended(Some(t), None);
        assert!(s.stable());
    }
}

#[test]
fn only_a_range_that_failed_twice_counts() {
    let worker = |id: &str| Candidate {
        id: id.into(),
        fingerprint: String::new(),
        offer: serde_json::from_value(json!({"engine_sha256": "", "session": 1, "model_sha256": "", "cards": [], "capacity": 4096, "paths": []})).unwrap(),
        link: Link { rtt_ms: 1., up_mbps: 100., down_mbps: 100. },
        way: Way { local: true, format: Format::Float32 },
    };
    let ranges = vec![plan::Range { worker: 1, first: 3, end: 17, cuts: vec![] }, plan::Range { worker: 0, first: 17, end: 38, cuts: vec![] }];
    let chosen = Chosen { local_ends: vec![], all: vec![worker("a"), worker("b")], plan: plan::Plan { cuts: vec![], ranges, round_ms: 0., batch_ms: 0. }, best: None, doubted: vec![] };
    for (counts, want) in [(vec![], vec![]), (vec![(3, 1), (17, 1)], vec![]), (vec![(3, 1), (17, 2)], vec!["a"]), (vec![(3, 3), (17, 2)], vec!["b", "a"])] {
        let broken = Mutex::new(Troubles { down: counts.into_iter().collect(), ..Default::default() });
        assert_eq!(chosen.refusing(&broken).collect::<Vec<_>>(), want);
        // Somebody who isn't connected can't refuse. Each try counts anew.
        broken.lock().unwrap().part("a,this worker isn't connected\n");
        assert!(!chosen.refusing(&broken).any(|id| id == "a"));
        broken.lock().unwrap().part("a,the worker's card is missing or full\n");
        assert_eq!(chosen.refusing(&broken).collect::<Vec<_>>(), want);
    }
    // One that came back each time. Repeated messages about one loss, and
    // losses long ago, don't count.
    let broken = Broken::default();
    let lose = |first, times| {
        for _ in 0..times {
            broken.lock().unwrap().lost(first);
            broken.lock().unwrap().lost(first);
            broken.lock().unwrap().back(first);
        }
    };
    lose(3, 2);
    lose(17, 2);
    assert_eq!(chosen.failing(&broken).count(), 0);
    lose(17, 1);
    assert_eq!(chosen.failing(&broken).collect::<Vec<_>>(), ["a"]);
    if let Some(old) = Instant::now().checked_sub(DOUBT) {
        broken.lock().unwrap().lost.get_mut(&17).unwrap()[0] = old;
        assert_eq!(chosen.failing(&broken).count(), 0);
    }
}

#[test]
fn quotes_leave_the_drafter_its_budget_on_the_same_card_only() {
    for (backend, expect) in [("cuda", 18432), ("hip", 18048)] {
        let mut card = json!({"backend":backend,"index":0,"budget_mib":20000});
        let mut draft = json!({"backend":backend,"index":1,"budget_mib":4096});
        reserve_draft(&mut card, &draft, 24576 << 20).unwrap();
        assert_eq!(card["budget_mib"], 20000);
        draft["index"] = 0.into();
        reserve_draft(&mut card, &draft, 32768 << 20).unwrap();
        assert_eq!(card["budget_mib"], 20000);
        reserve_draft(&mut card, &draft, 24576 << 20).unwrap();
        assert_eq!(card["budget_mib"], expect);
        draft["budget_mib"] = 22528.into();
        assert!(reserve_draft(&mut card, &draft, 24576 << 20).is_err());
    }
    // Seen with the real engine: 26567702184 bytes of layers for the first budget, refused beside this drafter.
    let (mut card, draft) = (json!({"backend":"hip","index":0,"budget_mib":27000}), json!({"backend":"hip","index":0,"budget_mib":5000}));
    reserve_draft(&mut card, &draft, 33_500_954_624).unwrap();
    assert_eq!(card["budget_mib"], 24517);
}

#[test]
fn the_drafter_is_resolved_once() {
    let here = std::env::current_exe().unwrap();
    let name = |v: Value| drafter(Family::Nano, &v).map_err(|e| e.to_string());
    assert_eq!(name(Value::Null), Ok(None));
    for strategy in [None, Some("auto"), Some("dflash2"), Some("mtp")] {
        for file in [false, true] {
            let mut v = json!({"checkpoint": here});
            if let Some(s) = strategy {
                v["strategy"] = s.into();
            }
            if file {
                v["dflash2"] = json!(here);
            }
            let dflash2 = strategy == Some("dflash2") || file && strategy != Some("mtp");
            assert_eq!(name(v), Ok(Some(if dflash2 { "dflash2" } else { "mtp" })));
        }
    }
    for bad in [json!({"strategy": "x"}), json!({"strategy": 1}), json!({"dflash2": "/missing"}), json!({"checkpoint": "/missing"})] {
        assert!(name(bad).is_err());
    }
}

#[cfg(test)]
#[path = "session_flash_tests.rs"]
mod flash_tests;
