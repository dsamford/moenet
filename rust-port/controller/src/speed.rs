//! How fast this computer's cards are, for the planner. The owner's own number
//! always wins. Without it, a card's speed is measured once with the real
//! engine and model, and finished requests correct it, prompts and answers
//! apart. Everything stays in this computer's state folder. Only two numbers
//! per card go into an offer.
//!
//! Only Nano is measured and learned. Flash has other blocks, so Nano's
//! numbers would be wrong for it. There only the owner's number counts.
use crate::{
    crypto,
    offer::{self, Allowed, Assignment, Attention, Device, Speed},
    platform, report,
    selftest::{self, Subject},
    state, Result,
};
use moenet_reference::{Family, Ffn, MixerKind};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Arc, Mutex},
    time::{Duration, SystemTime},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, BufReader},
    process::Command,
    sync::watch,
    time::timeout,
};

/// Prompt rows of a large batch. The usual `tile_rows`.
const LARGE: usize = 512;
/// A short batch of an answer has at most so many.
const SHORT: u32 = 16;
/// Nothing is learned with fewer layers: as many as are measured.
const FEW: usize = 4;
/// Files that stay on disk.
const KEPT: usize = 128;

/// What a number is about. Another card in the same slot or another way to
/// use the card has numbers of its own.
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq, Debug)]
#[serde(deny_unknown_fields)]
struct Key {
    family: String,
    backend: String,
    product: String,
    pci: String,
    placement: Placement,
    /// Routed layers in a row.
    layers: usize,
    attention: Option<Attention>,
}

#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
enum Placement {
    /// The card has all of its layers.
    Whole,
    /// Helper cards hold some of their experts.
    Split,
}

/// ms of one layer, as in `Speed`.
#[derive(Clone, Copy, Default, Serialize, Deserialize, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
struct Phase {
    /// From the newest request, or from the measurement.
    last: Option<f64>,
    /// Two requests in a row agreed, or it was measured.
    sure: Option<f64>,
}

impl Phase {
    /// Within a tenth, like `admission::phase_agrees`.
    fn learn(&mut self, ms: f64) {
        if let Some(last) = self.last.filter(|l| l.max(ms) * 0.9 <= l.min(ms)) {
            self.sure = Some((last + ms) / 2.);
        }
        self.last = Some(ms);
    }
}

#[derive(Clone, Serialize, Deserialize, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
struct Record {
    key: Key,
    /// Engine and model file, driver, settings: as for a self-test's pass.
    identity: String,
    /// False: from finished requests.
    measured: bool,
    changed_s: u64,
    prompt: Phase,
    answer: Phase,
}

/// Where a number comes from.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Source {
    Owner,
    Requests,
    Measured,
}

/// This computer's numbers.
#[derive(Clone, Default)]
pub struct Known(Arc<Mutex<Inner>>);

#[derive(Default)]
struct Inner {
    records: Vec<Record>,
    /// Of each card by its PCI address. Without it, nothing is learned.
    identities: BTreeMap<String, String>,
}

impl Known {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The newest of each phase. A finished request counts more than the
    /// measurement, if it used the card in the same way. Numbers for other
    /// attention kernels only count without any for these.
    fn of(&self, pci: &str, placement: Placement, kind: Option<Attention>) -> Option<(Speed, Source)> {
        let all = &self.lock().records;
        let pick = |phase: fn(&Record) -> Phase| {
            let fits = |r: &&Record| r.key.pci == pci && phase(r).sure.is_some() && (r.measured || r.key.placement == placement);
            let r = all.iter().filter(fits).max_by_key(|r| (r.key.attention == kind, !r.measured, r.changed_s))?;
            Some((phase(r).sure?, r.measured))
        };
        let ((prompt, a), (answer, b)) = (pick(|r| r.prompt)?, pick(|r| r.answer)?);
        Some((Speed { prompt, answer }, if a && b { Source::Measured } else { Source::Requests }))
    }

    /// For the offer: the owner's number, or the best known one.
    pub fn speed(&self, d: &Device, all: Option<Speed>, kind: Attention) -> Option<Speed> {
        d.layer_ms.or(all).or_else(|| Some(self.of(&d.pci, placement(!d.helpers.is_empty()), Some(kind))?.0))
    }

    fn has(&self, pci: &str, placement: Placement, kind: Option<Attention>) -> bool {
        self.lock().records.iter().any(|r| r.key.pci == pci && r.key.attention == kind && r.prompt.sure.and(r.answer.sure).is_some() && (r.measured || r.key.placement == placement))
    }
}

fn placement(helped: bool) -> Placement {
    if helped { Placement::Split } else { Placement::Whole }
}

fn tell(product: &str, kind: Option<Attention>, speed: Option<(Speed, Source)>) {
    match speed {
        Some((s, from)) => {
            let from = match from {
                Source::Owner => "the owner's numbers",
                Source::Requests => "from finished requests",
                Source::Measured => "measured",
            };
            let kind = match kind {
                Some(k) if from != "the owner's numbers" => format!(",{k:?} attention").to_lowercase(),
                _ => String::new(),
            };
            eprintln!("moenet_speed,{product},{:.3} ms per layer and 16 prompt rows,{:.3} ms per layer for a short batch,{from}{kind}", s.prompt, s.answer);
        }
        None => eprintln!("moenet_speed,{product},unknown,a coordinator counts with its own number"),
    }
}

/// Whole blocks with the model's own mix of layers. Nano has 8 blocks with
/// attention, 20 with a recurrent mixer and 7 without experts, Flash 12, 24
/// and 11. Gives the blocks and how many layers they are.
fn sample(family: Family, blocks: &[usize]) -> Option<(std::ops::Range<usize>, usize)> {
    let (attention, recurrent, bare) = match family {
        Family::Nano => (1, 3, 1),
        Family::Flash => (1, 2, 1),
    };
    let length = attention + recurrent + bare;
    let fits = |first: &usize| {
        let all = (*first..first + length).map(|id| family.block(id).ok().filter(|_| blocks.contains(&id)));
        let Some(all) = all.collect::<Option<Vec<_>>>() else { return false };
        let count = |ffn, mixer| all.iter().filter(|b| b.ffn == ffn && b.mixer == mixer).count();
        count(Ffn::Routed, MixerKind::Attention) == attention && count(Ffn::Routed, MixerKind::Recurrent) == recurrent && count(Ffn::None, MixerKind::Recurrent) == bare
    };
    let first = blocks.iter().copied().filter(fits).min()?;
    Some((first..first + length, attention + recurrent))
}

fn dir(folder: &Path) -> PathBuf {
    state::folder(folder).join("speeds")
}

fn file(folder: &Path, r: &Record) -> Result<PathBuf> {
    let name = crypto::text(crypto::sha(&serde_json::to_vec(&r.key)?));
    Ok(dir(folder).join(format!("{name}.json")))
}

fn save(folder: &Path, r: &Record) -> Result<()> {
    std::fs::create_dir_all(dir(folder))?;
    state::save(&file(folder, r)?, r)
}

/// Numbers that still count, and nothing else stays on disk for ever.
fn load(folder: &Path, identity: &str) -> Vec<Record> {
    let files = std::fs::read_dir(dir(folder)).into_iter().flatten().flatten().map(|e| e.path());
    let mut files: Vec<_> = files.map(|f| (f.metadata().and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH), f)).collect();
    files.sort();
    let old = |t: &SystemTime| t.elapsed().is_ok_and(|a| a > Duration::from_secs(86_400));
    let many = files.len().saturating_sub(KEPT);
    let mut all = vec![];
    for (i, (time, f)) in files.iter().enumerate() {
        if f.is_dir() {
            // Left by a killed program. Another one may be measuring now.
            if old(time) {
                let _ = std::fs::remove_dir_all(f);
            }
        } else if f.extension().is_none_or(|e| e != "json") {
            // A number that is being written now, or was when a program was killed.
            if old(time) {
                let _ = std::fs::remove_file(f);
            }
        } else if i < many {
            let _ = std::fs::remove_file(f);
        } else if let Some(r) = state::load::<Record>(f).ok().filter(|r| r.identity == identity) {
            all.push(r);
        }
    }
    all
}

/// One of this computer's cards that gets layers.
struct Own<'a> {
    subject: Subject<'a>,
    owners: Option<Speed>,
    helped: bool,
}

/// Like the self-test's, but another memory limit doesn't change the speed.
fn same(s: &Subject<'_>, card: &Value) -> Result<String> {
    let mut device = s.device.clone();
    device.as_object_mut().ok_or("expected a device")?.remove("budget_mib");
    selftest::identity(&Subject { engine: s.engine, family: s.family, shards: s.shards, layer_files: s.layer_files, expert_slots: s.expert_slots, device, attention: s.attention, skip: s.skip }, card, &selftest::system()?)
}

/// Measures every card that has no number yet, with each kind of attention
/// that a session can ask it for. None after the owner's stop.
async fn cards(folder: &Path, known: &Known, all: Vec<Own<'_>>, stop: &watch::Receiver<bool>) -> Result<Option<Vec<Option<Speeds>>>> {
    let mut speeds = vec![];
    for own in all {
        let (s, text) = (&own.subject, |k: &str| own.subject.device[k].as_str().unwrap_or_default());
        let (product, pci) = (text("product"), text("pci"));
        let from_requests = placement(own.helped);
        let mut kinds: Vec<(Option<&str>, Option<Attention>)> = vec![];
        if own.owners.is_none() && s.family == Family::Nano {
            let index = s.device["index"].as_u64().unwrap_or_default().to_string();
            let card = offer::ask(&s.engine.file, &["probe", text("backend"), &index], "").await?;
            let identity = same(s, &card)?;
            {
                let mut now = known.lock();
                now.records.extend(load(folder, &identity).into_iter().filter(|r| r.key.pci == pci));
                now.identities.insert(pci.into(), identity.clone());
            }
            let typed = |k: Option<&'static str>| (k, k.and_then(|k| serde_json::from_value(json!(k)).ok()));
            kinds.extend(selftest::kinds(&card, text("path"), s.attention).into_iter().map(typed));
            // Who leaves out the test wants no other work on the card either.
            let missing: Vec<_> = kinds.iter().filter(|k| !s.skip && !known.has(pci, from_requests, k.1)).collect();
            if !missing.is_empty() {
                eprintln!("moenet_speed,{product},measured now and kept. It takes up to a minute, longer with a slow disk, and about 8 GiB on the card");
            }
            // The best kind first: a session prefers it.
            for &&(kind, attention) in missing.iter().rev() {
                match real(folder, s, kind, stop.clone()).await {
                    Ok(None) => return Ok(None),
                    Ok(Some((speed, layers))) => {
                        let sure = |ms| Phase { last: Some(ms), sure: Some(ms) };
                        let key = Key { family: "nano".into(), backend: text("backend").into(), product: product.into(), pci: pci.into(), placement: Placement::Whole, layers, attention };
                        let r = Record { key, identity: identity.clone(), measured: true, changed_s: report::now(), prompt: sure(speed.prompt), answer: sure(speed.answer) };
                        save(folder, &r)?;
                        known.lock().records.push(r);
                    }
                    // The card works. Only the plan gets worse without it.
                    Err(e) => {
                        eprintln!("moenet_warning,this card's speed couldn't be measured: {e}. The next start tries again. Its owner can write `layer_ms` instead");
                        break;
                    }
                }
            }
        }
        let speed = |kind| own.owners.map(|s| (s, Source::Owner)).or_else(|| known.of(pci, from_requests, kind));
        // The newest kind is what a session prefers.
        let best = kinds.last().and_then(|k| k.1);
        for kind in [best, Some(Attention::Exact)].into_iter().take(kinds.len().clamp(1, 2)) {
            tell(product, kind, speed(kind));
        }
        speeds.push(speed(best).zip(speed(Some(Attention::Exact))).map(|(best, exact)| Speeds { best: best.0, exact: exact.0 }));
    }
    Ok(Some(speeds))
}

/// Before a worker connects. False after the owner's stop.
pub async fn worker(folder: &Path, a: &Allowed, stop: &watch::Receiver<bool>) -> Result<bool> {
    // An offer doesn't say it for each path, so the portable kernels only count without others.
    let paths = a.paths();
    let path = paths.iter().find(|p| *p != "direct").map_or("direct", String::as_str);
    let mut subjects = a.subjects(path).into_iter();
    let mut all = vec![];
    for d in &a.device {
        let Some(subject) = subjects.next() else { break };
        // Helpers have no layers of their own.
        d.helpers.iter().for_each(|_| drop(subjects.next()));
        all.push(Own { subject, owners: d.layer_ms.or(a.layer_ms), helped: !d.helpers.is_empty() });
    }
    Ok(cards(folder, &a.known, all, stop).await?.is_some())
}

/// The coordinator's own cards, in the order of `stages`, each with whether it
/// has helpers. None after the owner's stop. A plan needs all of them.
pub async fn coordinator(folder: &Path, stages: Vec<(Subject<'_>, bool)>, owners: Option<Speed>, stop: &watch::Receiver<bool>) -> Result<Option<Vec<Speeds>>> {
    let all = stages.into_iter().map(|(subject, helped)| Own { subject, owners, helped }).collect();
    let Some(speeds) = cards(folder, &Known::default(), all, stop).await? else { return Ok(None) };
    speeds.into_iter().collect::<Option<_>>().map(Some).ok_or_else(|| {
        crate::Final("the plan needs the speed of this computer's cards. Write `layer_ms` in the session file".into()).into()
    })
}

/// One card's numbers for the best attention kernels that it may use, and for
/// the exact ones.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Speeds {
    pub best: Speed,
    pub exact: Speed,
}

impl Speeds {
    pub fn with(&self, kind: Attention) -> Speed {
        if kind.is_exact() { self.exact } else { self.best }
    }
}

/// For cards without any number: the slowest one here.
pub fn slowest(all: &[Speeds], kind: Attention) -> Speed {
    let most = |of: fn(&Speed) -> f64| all.iter().map(|s| of(&s.with(kind))).fold(0.001, f64::max);
    Speed { prompt: most(|s| s.prompt), answer: most(|s| s.answer) }
}

/// With the owner's model file, which has to be the right one.
async fn real(folder: &Path, s: &Subject<'_>, kind: Option<&str>, stop: watch::Receiver<bool>) -> Result<Option<(Speed, usize)>> {
    let e = s.engine.clone();
    tokio::task::spawn_blocking(move || moenet_transport::verify(&e.file, moenet_transport::digest(&e.sha256)?)).await??;
    let blocks: Vec<usize> = selftest::open(s.family, s.shards)?.iter().flat_map(|g| g.blocks()).collect();
    measure(folder, s, &blocks, kind, stop).await
}

/// Time of one layer on this card, and how many layers were measured. None
/// after the owner's stop.
async fn measure(folder: &Path, s: &Subject<'_>, blocks: &[usize], kind: Option<&str>, mut stop: watch::Receiver<bool>) -> Result<Option<(Speed, usize)>> {
    #[derive(Deserialize)]
    struct Times {
        prompt_ns: Option<u64>,
        answer_ns: Option<u64>,
    }
    let (blocks, layers) = sample(Family::Nano, blocks).ok_or("the model's file has too few layers in a row for it")?;
    let dir = dir(folder).join(format!("run-{}", report::session()?));
    std::fs::create_dir_all(&dir)?;
    let result = async {
        let x = selftest::bytes(&selftest::inputs(Family::Nano, LARGE));
        std::fs::write(dir.join("in"), &x)?;
        let mut plan = json!({
            "family": "nano", "shards": s.shards, "capacity": 4096, "tile": LARGE, "tokens": vec![1; LARGE],
            "stages": [{"first": blocks.start, "end": blocks.end, "device": s.device}],
            "input": {"file": dir.join("in"), "sha256": crypto::text(crypto::sha(&x))},
        });
        if let Some(n) = s.expert_slots {
            plan["stages"][0]["expert_slots"] = n.into();
        }
        if let Some(kind) = kind {
            plan["attention"] = kind.into();
        }
        state::save(&dir.join("plan"), &plan)?;
        if !engine(&s.engine.file, &[Path::new("speed"), &dir.join("plan"), &dir.join("out")], &mut stop).await? {
            return Ok(None);
        }
        let t: Times = state::load(&dir.join("out"))?;
        let (Some(prompt), Some(answer)) = (t.prompt_ns, t.answer_ns) else {
            return Err("its times vary too much, so something else probably uses the card".into());
        };
        let ms = |ns: u64| ns as f64 / 1e6 / layers as f64;
        let speed = Speed { prompt: ms(prompt) * 16. / LARGE as f64, answer: ms(answer) }.check()?;
        Ok(Some((speed, layers)))
    }
    .await;
    let _ = std::fs::remove_dir_all(&dir);
    result
}

/// One short run. False after the owner's stop. The engine is asked to stop,
/// but never killed: the card may be working.
async fn engine(exe: &Path, args: &[&Path], stop: &mut watch::Receiver<bool>) -> Result<bool> {
    let mut engine = Command::new(exe);
    let ask = platform::engine(&mut engine)?;
    let mut child = engine.args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()).spawn()
        .map_err(|_| "the engine doesn't start")?;
    let log = child.stderr.take().map(|l| tokio::spawn(last(l)));
    let mut stopped = false;
    let status = loop {
        tokio::select! {
            r = timeout(Duration::from_secs(60), child.wait()) => match r {
                Ok(r) => break r?,
                Err(_) => eprintln!("moenet_waiting,the card's speed is still being measured"),
            },
            _ = stop.wait_for(|s| *s), if !stopped => {
                stopped = true;
                ask.ask(&child)?;
            }
        }
    };
    if stopped {
        return Ok(false);
    }
    if !status.success() {
        let why = match log {
            Some(l) => timeout(Duration::from_secs(5), l).await.ok().and_then(|r| r.ok()).unwrap_or_default(),
            None => String::new(),
        };
        return Err(if why.contains("expected version,") { "this engine is an older one".into() } else { why.into() });
    }
    Ok(true)
}

/// The log's last line, at most a part of it.
async fn last(log: impl tokio::io::AsyncRead + Unpin) -> String {
    let (mut log, mut line, mut last) = (BufReader::new(log), vec![], String::new());
    while let Ok(1..) = (&mut log).take(4096).read_until(b'\n', &mut line).await {
        let text: String = String::from_utf8_lossy(&line).trim().chars().filter(|c| !c.is_control()).take(200).collect();
        if !text.is_empty() {
            last = text;
        }
        line.clear();
    }
    last
}

/// Learns from the requests of one connection, through the engine's log.
pub struct Learner {
    folder: PathBuf,
    known: Known,
    record: Record,
    helped: bool,
    /// Rows of a full prompt batch.
    full: u32,
    /// For the file. One task after the other writes it, in any order, so each
    /// takes the newest.
    newest: Arc<Mutex<Record>>,
    writing: Arc<Mutex<()>>,
}

impl Learner {
    /// None for Flash, if the owner gave the number, if several cards share the time, or
    /// with so few layers that a batch's fixed cost would count as theirs.
    pub fn new(folder: &Path, a: &Allowed, asked: &Assignment) -> Option<Self> {
        let (Family::Nano, [d]) = (a.family, &a.device[..]) else { return None };
        if d.layer_ms.or(a.layer_ms).is_some() {
            return None;
        }
        let layers = Family::Nano.routed().iter().filter(|b| (asked.first..asked.end).contains(b)).count();
        if layers < FEW {
            return None;
        }
        let helped = d.helpers.iter().any(|h| h.blocks.keys().any(|b| (asked.first..asked.end).contains(b)));
        let key = Key {
            family: offer::family::name(asked.family).into(), backend: d.backend.clone(), product: d.product.clone(), pci: d.pci.clone(), placement: placement(helped), layers,
            attention: Some(asked.attention),
        };
        let known = a.known.clone();
        let record = {
            let all = known.lock();
            let identity = all.identities.get(&d.pci)?.clone();
            all.records.iter().find(|r| !r.measured && r.key == key).cloned().unwrap_or(Record {
                key, identity, measured: false, changed_s: 0, prompt: Phase::default(), answer: Phase::default(),
            })
        };
        let newest = Arc::new(Mutex::new(record.clone()));
        Some(Self { folder: folder.into(), known, record, newest, helped, full: a.tile_rows, writing: Arc::default() })
    }

    /// `segment_request,ROWS:BATCHES:MEDIAN_US,...` after each request.
    pub fn line(&mut self, line: &str) {
        let Some((prompt, answer)) = request(line, self.full, self.record.key.layers) else { return };
        let before = self.record.clone();
        prompt.into_iter().for_each(|ms| self.record.prompt.learn(ms));
        answer.into_iter().for_each(|ms| self.record.answer.learn(ms));
        if self.record == before {
            return;
        }
        self.record.changed_s = report::now();
        {
            let mut all = self.known.lock();
            all.records.retain(|r| r.measured || r.key != self.record.key);
            all.records.push(self.record.clone());
        }
        if (self.record.prompt.sure, self.record.answer.sure) != (before.prompt.sure, before.answer.sure) {
            let (key, kind) = (&self.record.key, self.record.key.attention);
            tell(&key.product, kind, self.known.of(&key.pci, placement(self.helped), kind));
        }
        // The disk may be slow, and the session's data shouldn't wait for it.
        *report::lock(&self.newest) = self.record.clone();
        let (folder, newest, writing) = (self.folder.clone(), self.newest.clone(), self.writing.clone());
        tokio::task::spawn_blocking(move || {
            let _one = report::lock(&writing);
            let record = report::lock(&newest).clone();
            // A newer connection may have been first.
            if state::load::<Record>(&file(&folder, &record)?).is_ok_and(|r| r.identity == record.identity && r.changed_s > record.changed_s) {
                return Ok(());
            }
            save(&folder, &record)
        });
    }
}

/// ms of one layer per 16 rows of full prompt batches, and per short batch.
fn request(line: &str, full: u32, layers: usize) -> Option<(Option<f64>, Option<f64>)> {
    /// Fewer say little.
    const ENOUGH: u64 = 8;
    let mut sizes = vec![];
    for one in line.trim_end().strip_prefix("segment_request,")?.split(',') {
        let mut n = one.split(':').map(|n| n.parse::<u64>().ok());
        let (Some(Some(rows)), Some(Some(batches)), Some(Some(us)), None) = (n.next(), n.next(), n.next(), n.next()) else { return None };
        if !(1..=4096).contains(&rows) || !(1..=600_000_000).contains(&us) || batches > 1 << 32 {
            return None;
        }
        sizes.push((rows, batches, us));
    }
    if layers == 0 {
        return None;
    }
    let ms = |us: f64| us / 1000. / layers as f64;
    let prompt = sizes.iter().find(|(rows, batches, _)| *rows == u64::from(full) && *batches >= ENOUGH && full > SHORT);
    let short: Vec<_> = sizes.iter().filter(|(rows, ..)| *rows <= u64::from(SHORT)).collect();
    let batches: u64 = short.iter().map(|s| s.1).sum();
    let sum: f64 = short.iter().map(|s| s.1 as f64 * s.2 as f64).sum();
    Some((
        prompt.map(|(rows, _, us)| ms(*us as f64) * 16. / *rows as f64),
        (batches >= ENOUGH).then(|| ms(sum / batches as f64)),
    ))
}

#[cfg(test)]
#[path = "speed_tests.rs"]
mod tests;
