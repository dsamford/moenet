//! One loaded target with its drafter, and the single loop that reads a
//! prompt and generates from it. `generate` answers one request with it and
//! exits, `serve` answers many. A later request continues from a saved tile
//! boundary of the sequence on the cards, or starts from an empty history. In
//! both cases it runs the same tiles as a new process, so an answer never
//! depends on earlier requests.
use super::*;
use crate::driver::r9700::{self, Attention};
use crate::driver::times;
use crate::private::Private;
use crate::stage::expert_plan::{Paged, EARLY};
use crate::stage::remote_wire::control::Control;
use crate::{topology, HeadPart, Plan, VOCAB};
use chats::{Cards, Chats};
use line::{Line, Point};
use moenet_reference::prefill::CoordinatorBatch;
use moenet_reference::{readout, tokenizer::Tokenizer};
use sha2::{Digest, Sha256};
use std::time::{Duration, Instant};
#[path = "chats.rs"]
pub(crate) mod chats;
#[path = "limited.rs"]
pub(crate) mod limited;
#[path = "line.rs"]
mod line;
#[path = "remote.rs"]
pub(crate) mod remote;
#[path = "sampling.rs"]
pub(crate) mod sampling;
#[path = "target_prefill.rs"]
mod target_prefill;

/// Most guesses that every block can take back.
const ROLLBACK: usize = 7;

/// Limits the tokens of one answer, for example to a grammar. The object
/// belongs to one request. It sees only tokens of the answer, in order.
pub(crate) trait Rule {
    /// The guesses to verify, at most `most`, made from the drafter's.
    fn draft(&mut self, guesses: &[u32], most: usize) -> Result<Vec<u32>>;
    /// Confirm or replace the free choice for one row. `position` is the
    /// absolute position of the chosen token, as in `sampling::Options`.
    /// `scores` copies the complete row of scores from the card.
    fn choose(
        &mut self,
        picked: u32,
        position: usize,
        scores: &mut dyn FnMut() -> Result<Vec<u8>>,
    ) -> Result<u32>;
    /// A token became part of the answer.
    fn accept(&mut self, token: u32) -> Result<()>;
}
/// A rule's own error ends one answer. An error of the card while the rule
/// reads scores is a fault of the worker.
pub(crate) struct Checked<'a> {
    rule: &'a mut dyn Rule,
    failed: Option<String>,
}
impl<'a> Checked<'a> {
    pub(crate) fn new(rule: &'a mut dyn Rule) -> Self {
        Self { rule, failed: None }
    }
    fn note<T>(&mut self, result: Result<T>) -> Option<T> {
        result.map_err(|e| self.failed = Some(e)).ok()
    }
    /// The checked token, or None after an error of the rule.
    fn choose(
        &mut self,
        picked: u32,
        position: usize,
        mut scores: impl FnMut() -> Result<Vec<u8>>,
    ) -> Result<Option<u32>> {
        let mut fault = None;
        let chosen = self.rule.choose(picked, position, &mut || {
            scores().inspect_err(|e| fault = Some(e.clone()))
        });
        if let Some(e) = fault {
            return Err(e);
        }
        let chosen = chosen.and_then(|id| {
            if id as usize >= VOCAB {
                return Err("rule chose no token of the vocabulary".into());
            }
            Ok(id)
        });
        Ok(self.note(chosen))
    }
}

/// Receives an answer while it grows.
pub(crate) trait Sink {
    /// New tokens of the answer, at least one. False ends the answer.
    fn tokens(&mut self, new: &[u32]) -> bool;
    /// Asked between tiles and rounds only, where the cards are idle.
    fn cancelled(&mut self) -> bool;
}
/// For a caller that reads the whole answer at the end.
pub(crate) struct Quiet;
impl Sink for Quiet {
    fn tokens(&mut self, _: &[u32]) -> bool {
        true
    }
    fn cancelled(&mut self) -> bool {
        false
    }
}

pub(crate) struct Turn<'a> {
    pub(crate) prompt: &'a [u32],
    pub(crate) cap: usize,
    pub(crate) sampling: Option<sampling::Options>,
    pub(crate) rule: Option<Checked<'a>>,
    /// Hash the scores of every checkpoint and of every kept token.
    pub(crate) audit: bool,
    /// Where the newest message begins. A state is then saved before it and at
    /// the end of the prompt. None saves nothing.
    pub(crate) newest: Option<usize>,
    pub(crate) cuts: Cuts<'a>,
    /// Only requests with the same key use each other's states.
    pub(crate) key: Option<[u8; 32]>,
    /// Start of all reported times.
    pub(crate) clock: Instant,
}
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Stop {
    Eog,
    Cap,
    /// The sink had enough.
    Sink,
    Cancelled,
    /// The rule could not go on. Its own message.
    Rule(String),
}
pub(crate) struct Answer {
    pub(crate) tokens: Vec<u32>,
    pub(crate) stop: Stop,
    /// Prompt rows that were not read again.
    pub(crate) reused: usize,
    /// Rows in the target's history at the end.
    pub(crate) end: usize,
    pub(crate) prefilled: Duration,
    pub(crate) decoded: Duration,
    /// Position, rows, start and duration of each serial tile.
    pub(crate) tiles: Option<Vec<(usize, usize, u128, u128)>>,
    pub(crate) prefixes: Vec<(usize, u32, String)>,
    pub(crate) decode_logits: String,
}
impl Answer {
    /// The client left before any row was computed.
    fn cancelled(since: Instant) -> Self {
        Self {
            tokens: vec![],
            stop: Stop::Cancelled,
            reused: 0,
            end: 0,
            prefilled: Duration::ZERO,
            decoded: since.elapsed(),
            tiles: None,
            prefixes: vec![],
            decode_logits: String::new(),
        }
    }
}

/// What the plan decides before anything is loaded.
pub(crate) struct Setup {
    pub(crate) plan: Plan,
    pub(crate) remote: Vec<remote::Peer>,
    pub(crate) draft: Option<draft::speculate::Options>,
    pub(crate) pipeline: Option<u32>,
    /// Longest expected prompt, for the automatic tile.
    pub(crate) longest: usize,
    /// Host bytes for saved states.
    pub(crate) state_bytes: usize,
    /// None sizes waiting chats after loading target weights, pinned experts and draft.
    pub(crate) chat_bytes: Option<usize>,
    /// More than one answer, of any length.
    pub(crate) many: bool,
    /// None: precise where `scored` allows it and nothing is remote.
    pub(crate) attention: Option<Attention>,
}

struct Head {
    /// The vocabulary in order, on one card or in halves on two.
    matrices: Vec<Matrix>,
    /// Their cards.
    places: Vec<Place>,
    read: Vec<f32>,
    norm: Vec<f32>,
    eps: f32,
}
impl Head {
    fn readout(&self, rows: &[f32]) -> Result<Vec<f32>> {
        readout(rows, &self.read, &self.norm, self.eps)
    }
}

pub(crate) struct Loaded {
    pub(crate) capacity: usize,
    pub(crate) automatic: bool,
    policy: target_prefill::Prompt,
    pub(crate) estimates: Vec<u64>,
    stages: Vec<Segment>,
    draft: Option<draft::speculate::Coordinator>,
    embedding: moenet_reference::weights::Weight,
    head: Head,
    eog: Vec<u32>,
    stride: usize,
    tile: usize,
    overlapped: bool,
    /// Most frames on the way to a remote machine while it reads a prompt. 1:
    /// one tile at a time.
    window: u32,
    x: Vec<f32>,
    line: Line,
    chats: Chats,
    links: remote::Links,
}

pub(crate) fn option(name: &str) -> Result<Option<String>> {
    std::env::var_os(name)
        .map(|s| s.into_string().map_err(|_| format!("invalid {name}")))
        .transpose()
}

/// A target that ends early, for tests of the program on a slow device. Its
/// text has no meaning.
pub(crate) fn shortened() -> bool {
    cfg!(feature = "qualification") && std::env::var_os("MOENET_TEST_SHORT_TARGET").is_some()
}

fn greedy(logits: &[u8]) -> Result<u32> {
    if logits.len() != VOCAB * 4 {
        return Err("incomplete target logits".into());
    }
    let mut best = f32::NEG_INFINITY;
    let mut id = 0u32;
    for (j, word) in logits.chunks_exact(4).enumerate() {
        let z = f32::from_le_bytes(word.try_into().unwrap());
        if !z.is_finite() {
            return Err("nonfinite target logit".into());
        }
        if z > best {
            best = z;
            id = j as u32;
        }
    }
    Ok(id)
}

/// Bytes of every stage on its owner and helpers, checked against their
/// budgets, with the parts of the vocabulary head on the cards at `places`.
fn price(
    stages: &[Stage],
    family: Family,
    files: &[Gguf],
    limits: Limits,
    head: &[u64],
    places: &[Place],
) -> Result<Vec<Vec<u64>>> {
    let mut estimates = Vec::new();
    for (i, s) in stages.iter().enumerate() {
        let mut bytes = footprint(s, family, files, limits)?;
        for (card, (total, device)) in bytes.iter_mut().zip(s.cards()).enumerate() {
            if let Some(part) = places.iter().position(|p| *p == (i, card)) {
                *total = crate::device_bounds::price_head(*total, head[part])
                    .ok_or("target head budget overflow")?;
            } else if card > 0 {
                continue;
            }
            if *total > device.budget()? {
                return Err(format!(
                    "target including vocabulary requires {total} bytes on stage {i}"
                ));
            }
        }
        estimates.push(bytes);
    }
    Ok(estimates)
}

fn head_bytes(files: &[Gguf], family: Family) -> Result<u64> {
    Ok(device_bytes(
        load::global_kind(files, "output.weight")?,
        load::global_bytes(files, "output.weight", [family.config().width, VOCAB, 1])?,
    ))
}

/// Price a coordinator stage with its optional head, omitting blocks
/// assigned to other machines. Only its owner can hold a named head.
pub(crate) fn fits_without(
    stage: &mut Stage,
    away: std::ops::Range<usize>,
    head_here: bool,
    family: Family,
    files: &[Gguf],
    limits: Limits,
) -> Result<Vec<u64>> {
    let head = if head_here {
        head_bytes(files, family)?
    } else {
        0
    };
    stage.later = head;
    stage.keep_helpers(|b| !away.contains(&b));
    stage.offloaded = Some(away).filter(|a| !a.is_empty()).into_iter().collect();
    let stages = std::slice::from_ref(stage);
    price(stages, family, files, limits, &[head], &[(0, 0)]).map(|mut all| all.remove(0))
}

/// MOENET_HEAD_SPLIT=1: two local cards share the output matrix, and with
/// `target_head` the MTP drafter's 2-bit matrix too. The bits are the same.
pub(crate) fn head_split() -> Result<bool> {
    match option("MOENET_HEAD_SPLIT")?.as_deref() {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err("invalid MOENET_HEAD_SPLIT".into()),
    }
}

/// A card: its stage, and there 0 for the owner or a helper's number.
pub(in crate::stage) type Place = (usize, usize);

/// Every set of places that the vocabulary head may take, the usual one
/// first. Each set has one place per part, lowest IDs first. The bits do not
/// depend on the place. On Intel any owner may hold the head, because the
/// cards of one computer often differ several times in memory speed.
fn head_choices(
    stages: &[Stage],
    parts: usize,
    named: &[HeadPart],
    draft: Option<&draft::speculate::Options>,
    fixed: bool,
) -> Result<Vec<Vec<Place>>> {
    match named {
        [] => {}
        [part] if parts == 1 => {
            let stage = stages.get(part.stage).ok_or("head names no stage")?;
            if !stage.helpers.is_empty() {
                return Err("head does not support a stage with helpers yet".into());
            }
            if let Some(d) = draft.filter(|d| d.borrows_head()) {
                if d.budget_on(&stage.device)? == 0 {
                    return Err("target_head needs the head on the draft's card".into());
                }
            }
            return Ok(vec![vec![(part.stage, 0)]]);
        }
        [_] => return Err("use either head or MOENET_HEAD_SPLIT".into()),
        _ => return Err("head does not support more than one part yet".into()),
    }
    let mut all = vec![head_places(stages, parts)?];
    let free = |s: &Stage| s.device.backend == "intel" && s.helpers.is_empty();
    if parts == 1 && !fixed && stages.iter().all(free) {
        all.extend((0..stages.len() - 1).rev().map(|i| vec![(i, 0)]));
    }
    Ok(all)
}

/// The choices that fit, with the bytes of every stage.
type Seats = Vec<(Vec<Place>, Vec<Vec<u64>>)>;
fn seats(
    choices: &[Vec<Place>],
    mut admit: impl FnMut(&[Place]) -> Result<Vec<Vec<u64>>>,
) -> Result<Seats> {
    let (mut fit, mut why) = (vec![], None);
    for places in choices {
        match admit(places) {
            Ok(bytes) => fit.push((places.clone(), bytes)),
            Err(e) => why = why.or(Some(e)),
        }
    }
    if fit.is_empty() {
        return Err(why.unwrap_or("no card for the vocabulary".into()));
    }
    Ok(fit)
}

/// Bytes per second at which this card multiplies one row with its own
/// matrices of this kind and width. It writes only scratch.
fn product_rate(stage: &mut Segment, kind: u32, width: u32) -> Result<Option<f64>> {
    const ENOUGH: u64 = 256 << 20;
    let Segment { ctx, layers, .. } = stage;
    let s = ctx.s;
    let room = s.latent - s.hidden;
    let (mut bytes, mut set) = (0u64, vec![]);
    let all = layers.iter().flat_map(|l| l.matrices.values());
    for m in all.filter(|m| (m.kind, m.k) == (kind, width) && (1024..=room).contains(&m.n)) {
        if bytes < ENOUGH {
            bytes += u64::from(m.k) * u64::from(m.n);
            set.push(m);
        }
    }
    if set.is_empty() {
        return Ok(None);
    }
    let mut best = f64::INFINITY;
    // The first passes also wake the card up.
    for _ in 0..8 {
        let began = Instant::now();
        for m in &set {
            ctx.project(m, s.x, s.hidden, m.n, 1, 0, false)?;
        }
        ctx.gpu.finish()?;
        best = best.min(began.elapsed().as_secs_f64());
    }
    Ok(Some(bytes as f64 / best))
}

/// The seat whose card reads the head soonest and has memory for it beside
/// the draft. The usual card keeps it unless another one is clearly faster.
fn fastest(
    seats: &mut Seats,
    stages: &mut [Segment],
    plan: &[Stage],
    head: u64,
    kind: u32,
    width: u32,
    draft: Option<&draft::speculate::Options>,
) -> Result<(Vec<Place>, Vec<Vec<u64>>)> {
    let mut best = (0, 0.);
    for (i, (places, _)) in seats.iter().enumerate() {
        if seats.len() == 1 {
            break;
        }
        let at = places[0].0;
        let other = draft.map_or(Ok(0), |d| d.budget_on(&plan[at].device))?;
        let free = stages[at].ctx.gpu.unallocated().unwrap_or(0) as u64;
        if free < head.saturating_add(other) {
            eprintln!("vocabulary_card,{at},full");
            continue;
        }
        let rate = product_rate(&mut stages[at], kind, width)?.unwrap_or(0.);
        eprintln!("vocabulary_card,{at},bytes_per_second,{rate:.3e}");
        if rate > best.1 * 1.1 {
            best = (i, rate);
        }
    }
    Ok(seats.swap_remove(best.0))
}

/// Stage and card of every part of the vocabulary head, lowest IDs first.
fn head_places(stages: &[Stage], parts: usize) -> Result<Vec<Place>> {
    let last = stages.len().checked_sub(1).ok_or("no stages")?;
    let owner = &stages[last];
    let mut places = vec![(last, 0)];
    if parts == 2 {
        let other = match owner.helpers.as_slice() {
            [h] if h.half_width => (last, 1),
            _ if last > 0 => (last - 1, 0),
            _ => return Err("MOENET_HEAD_SPLIT needs a second card".into()),
        };
        let card = stages[other.0].cards().nth(other.1).ok_or("no card")?;
        if card.backend != owner.device.backend || card.same(&owner.device) {
            return Err("MOENET_HEAD_SPLIT needs two cards of one backend".into());
        }
        places.push(other);
    } else if parts != 1 {
        return Err("invalid number of vocabulary parts".into());
    }
    Ok(places)
}

/// The engines of these places, in the same order.
pub(in crate::stage) fn head_cards<'a>(
    stages: &'a mut [Segment],
    places: &[Place],
) -> Result<Vec<&'a mut Engine>> {
    let mut found: Vec<Option<&mut Engine>> = places.iter().map(|_| None).collect();
    for (i, s) in stages.iter_mut().enumerate() {
        for (j, engine) in std::iter::once(&mut s.ctx)
            .chain(&mut s.helpers)
            .enumerate()
        {
            if let Some(part) = places.iter().position(|p| *p == (i, j)) {
                found[part] = Some(engine);
            }
        }
    }
    let all: Option<Vec<_>> = found.into_iter().collect();
    all.ok_or("no card for the vocabulary".into())
}

pub(crate) fn family(plan: &Plan) -> Result<Family> {
    match plan.family.as_str() {
        "nano" => Ok(Family::Nano),
        "flash" => Ok(Family::Flash),
        _ => Err("unsupported target".into()),
    }
}

/// Prompt rows per tile with experts in system memory. Wide tiles use each
/// expert more often after its upload.
const PAGED_TILE: usize = 1024;

/// MOENET_LOCAL_OVERLAP. 1: a card takes its next tile once its last one has
/// left. 2: both wait on the card, so that it never stands still. The bits
/// are the same.
fn overlap() -> Result<bool> {
    match option("MOENET_LOCAL_OVERLAP")?.as_deref() {
        None | Some("0") => Ok(false),
        Some("1" | "2") => Ok(true),
        _ => Err("invalid MOENET_LOCAL_OVERLAP".into()),
    }
}

/// Refuse combinations that nobody has checked, before any file is read.
pub(crate) fn check_layout(
    stages: &[Stage],
    tile: usize,
    remote: &[remote::Peer],
    draft: Option<&draft::speculate::Options>,
) -> Result<()> {
    admit_layout(stages, tile, remote, draft, overlap()?)
}

fn admit_layout(
    stages: &[Stage],
    tile: usize,
    remote: &[remote::Peer],
    draft: Option<&draft::speculate::Options>,
    overlapped: bool,
) -> Result<()> {
    if stages.iter().any(|s| s.pass_rows.is_some())
        && (stages.len() != 1 || !remote.is_empty() || overlapped)
    {
        return Err("pass_rows needs a single local stage without overlapped prefill".into());
    }
    let known = stages.iter().all(|s| s.halved() || s.plain());
    if stages.iter().any(Stage::halved) {
        if draft.is_some_and(|d| d.taps_target()) {
            return Err("half_width does not support DFlash2 yet, use the mtp drafter".into());
        }
        // The stricter limit of a `.rad` file follows with its price.
        crate::stage::halves::admit_rows(tile, false)?;
        if !known {
            return Err("half_width does not support stages with expert_slots or other helpers in the same plan yet".into());
        }
        if !remote.is_empty() {
            return Err("half_width does not support remote blocks yet".into());
        }
    }
    if overlapped {
        if !known {
            return Err("MOENET_LOCAL_OVERLAP does not support expert_slots or helpers other than half_width yet".into());
        }
        if !remote.is_empty() {
            return Err("MOENET_LOCAL_OVERLAP does not support remote blocks".into());
        }
        if stages.iter().skip(1).any(Stage::wants_peer) {
            return Err("MOENET_LOCAL_OVERLAP needs \"transfer\":\"staged\"".into());
        }
    }
    Ok(())
}

/// Tokens that end a message, and the fewest rows between two cuts.
#[derive(Clone, Copy, Default)]
pub(crate) struct Cuts<'a> {
    pub(crate) ends: &'a [u32],
    pub(crate) least: usize,
}
/// Where the tiles of a prompt end, from a boundary on. A tile also ends with
/// a message, so that the next turn can continue there. Each boundary follows
/// from the tokens before it alone: a prompt and its continuation share them.
fn bounds(prompt: &[u32], from: usize, tile: usize, cuts: Cuts) -> Vec<usize> {
    let (mut at, mut bounds) = (from, vec![]);
    while at < prompt.len() {
        let most = (at + tile).min(prompt.len());
        let mut ends = at + cuts.least.max(1)..=most;
        at = ends
            .find(|&e| cuts.ends.contains(&prompt[e - 1]))
            .unwrap_or(most);
        bounds.push(at);
    }
    bounds
}
/// Whether a longer prompt would also have the last boundary.
fn lasting(prompt: &[u32], start: usize, tile: usize, cuts: Cuts) -> bool {
    let rows = prompt.len() - start;
    rows == tile || rows >= cuts.least && prompt.last().is_some_and(|t| cuts.ends.contains(t))
}
/// Boundaries of a prompt to save: the last one before its newest message, and
/// the last one that leaves a row for the first decision.
fn marks(bounds: &[usize], total: usize, newest: usize) -> Vec<usize> {
    let last = total.saturating_sub(1);
    let before = |most: usize| bounds.iter().copied().rfind(|&n| n <= most);
    let mut marks: Vec<_> = before(newest.min(last))
        .into_iter()
        .chain(before(last))
        .collect();
    marks.dedup();
    marks
}

/// Whether `online,precise` attention passed the paired 840 questions in a
/// session like this one. Anything else, also a half-width stage, keeps the
/// kernels that write the same bits as the earlier ones.
fn scored(family: Family, head: DType, stages: &[Stage]) -> bool {
    family == Family::Nano
        && head == DType::Q8_0
        && !stages.is_empty()
        && stages.iter().all(Stage::scored)
}

/// Move experts that do not fit to system memory, unless the plan says where
/// they go. `beside` is what a drafter leaves on a stage's card. `price` gets
/// a stage without the blocks that other machines take. A linked session only pages if the plan asks for
/// it: there, another machine can take more blocks instead.
fn page_experts(
    stages: &mut [Stage],
    peers: &[remote::Peer],
    early: &[usize],
    (capacity, rows, sweeps, room): (usize, (usize, usize), bool, u64),
    beside: impl Fn(&Stage) -> Result<Option<u64>>,
    ceiling: impl Fn(&Stage) -> Result<Option<u64>>,
    price: impl Fn(usize, &Stage, usize) -> Result<u64>,
) -> Result<Paged> {
    let mut paged = Paged::No;
    for (i, stage) in stages.iter_mut().enumerate() {
        if peers.is_empty() || stage.pages() {
            // A drafter that had to go leaves its memory to the later stages.
            let left = match paged {
                Paged::Alone => None,
                _ => beside(stage)?,
            };
            let price = |s: &Stage, tile| price(i, &remote::kept(s, peers), tile);
            let limits = (room, left, ceiling(stage)?);
            let now = stage.page_if_needed(capacity, rows, sweeps, limits, price)?;
            if stage.asks_to_favour() {
                // Other machines hold the blocks between.
                let away = |b: &usize| peers.iter().any(|p| p.holds(*b));
                let early: Vec<usize> = early.iter().filter(|b| !away(b)).copied().collect();
                stage.favour(&early, |s| {
                    let mut s = s.clone();
                    s.unlimited();
                    price(&s, rows.1)
                })?;
            }
            match now {
                Paged::No => {}
                Paged::Yes if paged == Paged::Alone => {}
                now => paged = now,
            }
        }
    }
    Ok(paged)
}

impl Loaded {
    /// Load once. `files` are the plan's own shards, already authenticated.
    pub(crate) fn open(setup: Setup, mut files: Vec<Gguf>, tok: &Tokenizer) -> Result<Self> {
        let Setup {
            plan: mut p,
            remote,
            mut draft,
            pipeline,
            longest,
            state_bytes,
            chat_bytes,
            many,
            attention,
        } = setup;
        let family = family(&p)?;
        if p.input.is_some() || (p.tile != 0 && p.tile < 8) || !p.logits {
            return Err("generation requires a complete target, logits and an 8+ row tile".into());
        }
        let setting = option("MOENET_COORDINATOR_ROWS")?;
        let local = target_prefill::Local::policy(
            family,
            pipeline.is_none() && setting.is_none(),
            &p.stages,
            draft.as_ref().map(|d| d.backend()),
        );
        use target_prefill::Local;
        if p.tile >= 512 && draft.is_some() && matches!(local, Local::Frame | Local::Intel) {
            return Err(
                "512+ prompt rows with a draft require local Nano on AMD or NVIDIA cards, without a pipeline"
                    .into(),
            );
        }
        let cfg = family.config();
        let capacity = p.capacity;
        let limits = |rows| Limits {
            capacity,
            max_rows: rows,
            max_rollback: 7,
            max_bytes: u64::MAX,
        };
        let head = load::global_kind(&files, "output.weight")?;
        let fits = scored(family, head, &p.stages);
        let exact = remote.iter().any(|peer| peer.needs_exact(family));
        match attention.or_else(|| exact.then_some(Attention::Exact)) {
            None if fits && remote.is_empty() => r9700::scored_session()?,
            None => {}
            Some(Attention::Precise) if !fits => {
                return Err(
                    "precise attention needs Nano in Q8_0 with whole layers on R9700s".into(),
                );
            }
            Some(Attention::Precise) if exact => {
                return Err("precise attention needs float32 links".into());
            }
            Some(kind) => r9700::attention(kind)?,
        }
        let head_bytes = head_bytes(&files, family)?;
        let split = head_split()?;
        let parts = if split { 2 } else { 1 };
        if split && !(remote.is_empty() && head_bytes.is_multiple_of(2)) {
            return Err("MOENET_HEAD_SPLIT needs local stages only".into());
        }
        let mut head_bytes = vec![head_bytes / parts as u64; parts];
        if let (Some(d), [_, far]) = (&draft, head_bytes.as_mut_slice()) {
            *far += d.far_bytes(cfg.width);
        }
        let overlapped = overlap()?;
        // A prefix check of overlapped tiles reads the head while other cards work.
        let fixed = option("MOENET_PREFIX_CHECK")?.is_some();
        let named = std::mem::take(&mut p.head);
        let choices = head_choices(&p.stages, parts, &named, draft.as_ref(), fixed)?;
        for &(stage, card) in choices.iter().flatten() {
            if card == 0 {
                p.stages[stage].later = head_bytes[0];
            }
        }
        let automatic = p.tile == 0;
        let shared = match &draft {
            Some(d) => d.room(&p.stages)?,
            None => None,
        };
        // Experts that do not fit move to system memory, unless the plan says
        // where they go.
        let sweeps = p.stages.len() == 1 && remote.is_empty() && !overlap()? && pipeline.is_none();
        let tile = match automatic {
            true if local == target_prefill::Local::Frame => 16,
            true => PAGED_TILE,
            false => p.tile,
        };
        let count = p.stages.len();
        // The stages load one after the other, so each gets a fixed share.
        let room = crate::host_room::unasked_room() / count.max(1) as u64;
        let rows = (if automatic { 16 } else { tile }, tile);
        let paged = page_experts(
            &mut p.stages,
            &remote,
            &family.routed()[..EARLY],
            (p.capacity, rows, sweeps, room),
            |s| match &draft {
                Some(d) => d.leaves(s, shared),
                None => Ok(None),
            },
            Stage::ceiling,
            |i, s, tile| {
                // The usual places come first. Only Intel has others.
                let parts = choices.first().into_iter().flatten().zip(&head_bytes);
                let stage = footprint(s, family, &files, limits(tile))?[0];
                let total = parts
                    .filter(|(p, _)| **p == (i, 0))
                    .try_fold(stage, |sum, (_, &bytes)| {
                        crate::device_bounds::price_head(sum, bytes)
                    })
                    .ok_or("target head budget overflow")?;
                Ok(total)
            },
        )?;
        if paged == Paged::Alone {
            draft = None;
        }
        let paged = paged != Paged::No;
        let automatic = automatic && !paged;
        if paged {
            p.tile = tile;
        }
        if automatic {
            if local == target_prefill::Local::Cuda {
                for stage in &mut p.stages {
                    stage.limit_cuda_prefill()?;
                }
            }
            let mut admit = |rows| -> Result<()> {
                seats(&choices, |places| {
                    let limits = limits(rows);
                    let target = price(&p.stages, family, &files, limits, &head_bytes, places)?;
                    if let (Some(d), Some(room)) = (&draft, shared) {
                        d.beside(&p.stages, &target, room)?;
                    }
                    Ok(target)
                })?;
                if let Some(d) = &mut draft {
                    d.fits(family, &files, p.capacity, rows as u32)?;
                }
                Ok(())
            };
            p.tile = target_prefill::choose(local.ceiling(longest), |rows| {
                admit(rows)
                    .inspect_err(|e| eprintln!("prompt_rows_refused,{rows},{e}"))
                    .is_ok()
            });
            if local != target_prefill::Local::Frame && p.tile == 16 {
                admit(16)?;
            }
            eprintln!("prompt_rows,{},automatic", p.tile);
        }
        let policy = target_prefill::Prompt::new(family, p.tile, pipeline, setting.as_deref())?;
        if overlapped && policy.width != policy.frame {
            return Err("overlapped prefill has no wider coordinator".into());
        }
        if policy.framed() && p.stages.iter().any(|s| s.pass_rows.is_some()) {
            return Err("pass_rows does not support a wider coordinator".into());
        }
        if policy.width != policy.frame && p.stages.iter().any(Stage::halved) {
            return Err("half_width does not support MOENET_COORDINATOR_ROWS yet".into());
        }
        if shortened() {
            p.logits = false;
            // Flash is identified by all three.
            if family == Family::Nano {
                p.shards.truncate(1);
            }
        }
        topology(&p, family)?;
        remote::place(&mut p, family, &remote)?;
        let limits = limits(policy.width as usize);
        for (name, k, n) in [
            ("token_embd.weight", cfg.width, VOCAB),
            ("hc_head_read.weight", cfg.streams, 1),
            ("output_norm.weight", cfg.width, 1),
        ] {
            load::global_bytes(&files, name, [k, n, 1])?;
        }
        let mut seats = seats(&choices, |places| {
            let target = price(&p.stages, family, &files, limits, &head_bytes, places)?;
            // At every width, also with remote blocks: the draft's whole budget
            // has to be free after the target. Refuse before the target loads.
            if let (Some(d), Some(room)) = (&draft, shared) {
                d.beside(&p.stages, &target, room)?;
            }
            Ok(target)
        })?;
        if let Some(d) = &mut draft {
            d.fits(family, &files, p.capacity, policy.width)?;
            // All local cards compete for the same physical memory. Price
            // this once, after the final width and drafter are known.
            #[cfg(all(windows, feature = "cuda"))]
            {
                let pending = d.host_bytes()?;
                if d.backend() == "cuda" {
                    crate::cuda::Device::check_host(pending)?;
                }
                for stage in &mut p.stages {
                    stage.pending_host = pending;
                }
            }
        }
        let owners = |all: &[Vec<u64>]| all.iter().map(|b| b[0]).collect::<Vec<_>>();
        eprintln!("generation_allocations,{:?}", owners(&seats[0].1));
        let embedding = load::global(&mut files, "token_embd.weight", 4 << 30)?;
        let read = load::global(&mut files, "hc_head_read.weight", 1 << 20)?.floats()?;
        let norm = load::global(&mut files, "output_norm.weight", 1 << 20)?.floats()?;
        let head = load::global(&mut files, "output.weight", 4 << 30)?;
        let (kind, head_rows) = device_rows(&head)?;
        let shape = Shape {
            name: "output.weight",
            k: cfg.width,
            n: VOCAB / parts,
            m: 1,
            linear: true,
        };
        if head.encoded().len()
            != moenet_reference::weights::row_bytes(head.kind(), cfg.width)? * VOCAB
            || limits.max_rows * 10 * cfg.expert_width < VOCAB
        {
            return Err("invalid target head".into());
        }
        let several = p.stages.len() > 1;
        let first = Default::default();
        let mut stages = Segment::open_all(&p.stages, family, &mut files, limits, several, first)?;
        if let Some(kind) = attention {
            for s in &stages {
                if s.precise()? != (kind == Attention::Precise) {
                    return Err("a card can't run the attention in the plan".into());
                }
            }
        }
        let (places, estimates) = fastest(
            &mut seats,
            &mut stages,
            &p.stages,
            head_bytes[0],
            kind,
            cfg.width as u32,
            draft.as_ref(),
        )?;
        let estimates = owners(&estimates);
        if places != choices[0] || !named.is_empty() {
            eprintln!("vocabulary_places,{places:?},allocations,{estimates:?}");
        }
        let matrices = head_cards(&mut stages, &places)?
            .into_iter()
            .zip(head_rows.chunks_exact(head_rows.len() / parts))
            .map(|(ctx, rows)| ctx.upload(&shape, kind, rows, None))
            .collect::<Result<Vec<_>>>()?;
        if split {
            eprintln!("vocabulary_head,cards,{parts}");
        }
        Segment::connect(&mut stages)?;
        if overlapped {
            Segment::admit_overlap(&stages)?;
        }
        let width = policy.width;
        let draft = draft
            .map(|o| {
                draft::speculate::Coordinator::open(
                    o,
                    family,
                    &mut files,
                    &mut stages,
                    (&matrices, &places),
                    capacity,
                    width,
                )
            })
            .transpose()?;
        let known = (!many).then_some(p.tokens.len());
        let window = pipeline.unwrap_or(moenet_reference::prefill::MAX_DEPTH);
        let links = remote::Links::open(&p, &mut stages, remote, window, known)?;
        let stride = cfg.width * cfg.streams;
        Ok(Self {
            capacity,
            automatic,
            policy,
            estimates,
            stages,
            draft,
            embedding,
            head: Head {
                matrices,
                places,
                read,
                norm,
                eps: cfg.rms_eps,
            },
            eog: tok.eog().to_vec(),
            stride,
            tile: limits.max_rows,
            overlapped,
            window,
            x: vec![0f32; stride * limits.max_rows],
            line: Line::new(state_bytes),
            chats: Chats::new(match chat_bytes {
                Some(bytes) => bytes,
                None => chats::budget(None, 16)?,
            }),
            links,
        })
    }

    /// Frame rows, coordinator rows and pipeline depth.
    pub(crate) fn rows(&self) -> [u32; 3] {
        [self.policy.frame, self.policy.width, self.policy.depth]
    }
    pub(crate) fn remote_rows(&self) -> Vec<serde_json::Value> {
        remote::Links::negotiated(&self.stages, self.tile)
    }
    pub(crate) fn draft_report(&self) -> Option<serde_json::Value> {
        self.draft.as_ref().map(|c| c.report())
    }
    pub(crate) fn close(&mut self) -> Result<Vec<serde_json::Value>> {
        let exchanges = remote::close(&mut self.stages)?;
        for stage in &self.stages {
            stage.audit()?;
        }
        Ok(exchanges)
    }

    /// Answer one request. After an error the sequence on the cards counts as
    /// unknown, and the next answer begins with an empty history.
    pub(crate) fn answer(&mut self, turn: Turn, sink: &mut dyn Sink) -> Result<Answer> {
        if !crate::device_bounds::generation_fits(turn.prompt.len(), turn.cap, self.capacity) {
            return Err("reserve the complete generation window".into());
        }
        if turn.prompt.iter().any(|&id| id as usize >= VOCAB) {
            return Err("prompt ID outside the vocabulary".into());
        }
        // From here on a cancelled answer finishes at least one tile. So a worker
        // never copies chats back and forth without rows to compute.
        if sink.cancelled() {
            return Ok(Answer::cancelled(turn.clock));
        }
        // Nothing counts as known while tiles run. An early return or an
        // unwinding panic leaves the empty line.
        let mut line = self.line.take();
        let waiting = self.chats.waiting();
        let links = self
            .links
            .ready(&mut self.stages, &waiting, || sink.cancelled());
        let Some(new) = links? else {
            return Ok(Answer::cancelled(turn.clock));
        };
        // A new worker knows nothing of the rows before.
        if new {
            line = self.line.take();
            self.chats.clear();
        }
        if !turn.audit {
            let mut cards = Parts {
                stages: &mut self.stages,
                draft: &mut self.draft,
            };
            let next = self.chats.turn(line, turn.prompt, turn.key, &mut cards);
            line = next.inspect_err(|_| remote::Links::drop_all(&mut self.stages))?;
        }
        let mut cards = Parts {
            stages: &mut self.stages,
            draft: &mut self.draft,
        };
        let most = self.chats.states(&mut line, &mut cards);
        line.limit(most.inspect_err(|_| remote::Links::drop_all(&mut self.stages))?);
        match self.attempt(turn, line, sink) {
            Ok((answer, line)) => {
                self.line = line;
                Ok(answer)
            }
            Err(e) => {
                remote::Links::drop_all(&mut self.stages);
                Err(e)
            }
        }
    }

    /// Between answers: copy a part of the chat on the cards to host memory, so
    /// that another one can start at once. False: nothing is left to do.
    pub(crate) fn park(&mut self) -> Result<bool> {
        let mut line = self.line.take();
        let mut cards = Parts {
            stages: &mut self.stages,
            draft: &mut self.draft,
        };
        let before = line.stored;
        let more = self
            .chats
            .store(&mut line, &mut cards)
            .inspect_err(|_| remote::Links::drop_all(&mut self.stages))?;
        if !more && line.stored != before {
            let (chats, bytes) = self.chats.held(&line);
            eprintln!("chats_held,{chats},{}", bytes >> 20);
        }
        self.line = line;
        Ok(more)
    }

    fn attempt(
        &mut self,
        turn: Turn,
        mut line: Line,
        sink: &mut dyn Sink,
    ) -> Result<(Answer, Line)> {
        let Turn {
            prompt,
            cap,
            sampling,
            mut rule,
            audit,
            newest,
            cuts,
            clock: start,
            ..
        } = turn;
        let Self {
            policy,
            stages,
            draft,
            embedding,
            head,
            eog,
            stride,
            tile,
            overlapped,
            window,
            x,
            ..
        } = self;
        // A worker may allow smaller tiles than the cards here.
        let tile = (*tile).min(remote::Links::tile(stages));
        let (stride, total) = (*stride, prompt.len());
        // An audit covers every prompt row.
        let from = match if audit { None } else { line.find(prompt) } {
            Some(point) => {
                for (stage, saved) in stages.iter_mut().zip(&point.stages) {
                    stage.restore(saved)?;
                }
                if let (Some(c), Some(saved)) = (draft.as_mut(), &point.draft) {
                    c.restore(saved)?;
                }
                point.pos
            }
            None => {
                for stage in stages.iter_mut() {
                    stage.clear()?;
                }
                if let Some(c) = draft {
                    c.reset()?;
                }
                0
            }
        };
        line.cut(from);
        if let Some(c) = draft {
            c.listen(stages);
        }
        // A worker without room for states reads every prompt in full.
        let newest = line
            .checkpoint_turn(newest)
            .filter(|_| remote::Links::states(stages) > 0);
        let cuts = if policy.framed() {
            Cuts::default()
        } else {
            cuts
        };
        let bounds = bounds(prompt, from, tile, cuts);
        let widest = std::iter::once(&from)
            .chain(&bounds)
            .zip(&bounds)
            .map(|(begin, end)| end - begin)
            .max();
        // The tiles as they run. The plan's own width says less.
        eprintln!(
            "prompt_tiles,{},widest,{}",
            bounds.len(),
            widest.unwrap_or(0)
        );
        let marks = newest.map_or(vec![], |n| marks(&bounds, total, n));
        let last = bounds.iter().rev().nth(1).copied().unwrap_or(from);
        // A continued chat then reads only the last answer and what is new.
        let mut keep_end = newest.is_some() && lasting(prompt, last, tile, cuts);
        let mut pos = from;
        let mut residual: Vec<f32> = vec![];
        let mut logits = vec![];
        let mut prefixes = Vec::new();
        let mut tiles = None;
        macro_rules! finish {
            ($tokens:expr, $stop:expr, $prefilled:expr, $sha:expr) => {{
                times::next();
                return Ok((
                    Answer {
                        tokens: $tokens,
                        stop: $stop,
                        reused: from,
                        end: pos,
                        prefilled: $prefilled,
                        decoded: start.elapsed(),
                        tiles,
                        prefixes,
                        decode_logits: $sha,
                    },
                    line,
                ));
            }};
        }
        // Wall time at each 8,192 positions shows how the rate changes with context.
        let progress = |before: usize, after: usize| {
            if before / 8192 != after / 8192 || after == total {
                eprintln!("prefill_progress,{after},{}", start.elapsed().as_millis());
            }
        };
        let mut evaluate = |tokens: &[u32],
                            stages: &mut [Segment],
                            pos: usize,
                            batch: Option<&CoordinatorBatch>|
         -> Result<Vec<f32>> {
            for (&id, row) in tokens.iter().zip(x.chunks_exact_mut(stride)) {
                spread(&embedding.row(0, id as usize)?, row);
            }
            let input = &x[..stride * tokens.len()];
            match batch {
                Some(batch) => target_prefill::wide(stages, input, batch),
                None => Segment::pipeline(stages, pos, input),
            }
        };
        // Index draws by the next token position. Prefix checks and discarded
        // candidate rows cannot advance a random stream or affect a later pick.
        let decide = |cards: &mut [&mut Engine],
                      rows: &[f32],
                      at: usize,
                      logits: &mut Vec<u8>,
                      check: Option<(&mut Checked, &[u32])>| {
            let v = head.readout(rows)?;
            sampling::project(
                cards,
                &head.matrices,
                &v,
                at,
                sampling,
                audit,
                logits,
                check,
            )
        };
        let state = |stages: &mut [Segment],
                     draft: &mut Option<draft::speculate::Coordinator>,
                     pos: usize|
         -> Result<Point> {
            Ok(Point {
                pos,
                stages: stages
                    .iter_mut()
                    .map(Segment::save)
                    .collect::<Result<_>>()?,
                draft: draft.as_mut().map(|c| c.save(pos)).transpose()?,
            })
        };
        let far = *window > 1 && !policy.framed() && remote::line::fits(stages);
        let swept = !far && Segment::sweeps(stages);
        // The same prompt sent again goes on where a cancel ended it. A stopped
        // pass leaves the layers at different rows, so nothing is kept there.
        let keep_stopped = newest.is_some() && !swept && stages.iter().all(|s| s.remote.is_empty());
        macro_rules! cancelled {
            () => {
                if keep_stopped && pos > from && !line.holds(pos) {
                    let began = Instant::now();
                    line.add_stopped(state(stages, draft, pos)?)?;
                    eprintln!("prompt_stopped,{pos},{}", began.elapsed().as_millis());
                }
                finish!(vec![], Stop::Cancelled, start.elapsed(), String::new())
            };
        }
        let mut pooled_rows = 0;
        let places = head.places.clone();
        if (*overlapped || far || swept) && audit && places != [(stages.len() - 1, 0)] {
            return Err(
                "prefix checks of overlapped tiles need the vocabulary on the last card".into(),
            );
        }
        if *overlapped || far || swept {
            // Only the overlap paths and remote lines need a serial tail. A local
            // pass carries the target's readouts with the tile that owns them.
            let draft_window = draft.as_ref().and_then(|c| c.window()).unwrap_or(0);
            let end = match &draft {
                Some(c) if !swept => {
                    let window = c.window().unwrap_or(1);
                    target_prefill::overlap_end(&bounds, total, window).unwrap_or(from)
                }
                _ => total,
            };
            // Remote machines keep their states while the line stays filled.
            let ahead = far && remote::Links::keeps_ahead(stages);
            let stops = marks.iter().copied().filter(|&n| n < end && !ahead);
            for stop in stops.chain([end]) {
                if stop == pos {
                    continue;
                }
                for stage in stages.iter_mut() {
                    stage.ctx.taps = None;
                }
                let begin = pos;
                let mut ends = bounds.iter().copied().filter(|&n| n > begin && n <= stop);
                let mut fed = pos;
                let still = audit || draft.is_some();
                let asked = std::cell::RefCell::new(&mut *sink);
                let stopped = || asked.borrow_mut().cancelled();
                let next = |mut input: Vec<f32>| {
                    // No new tile after a cancel. The cards then run dry.
                    if fed > from && stopped() {
                        return Ok(None);
                    }
                    let Some(to) = ends.next() else {
                        return Ok(None);
                    };
                    let (at, chunk) = (fed, &prompt[fed..to]);
                    fed = to;
                    input.resize(stride * chunk.len(), 0.);
                    for (&id, row) in chunk.iter().zip(input.chunks_exact_mut(stride)) {
                        spread(&embedding.row(0, id as usize)?, row);
                    }
                    Ok(Some((at, input)))
                };
                let mut done =
                    |stage: &mut Segment,
                     at: usize,
                     rows: Vec<f32>,
                     route: Option<crate::device_bounds::DraftTile>,
                     kept: Option<Vec<checkpoint::Saved>>| {
                        let n = rows.len() / stride;
                        if at != pos {
                            return Err("overlapped tiles left their order".into());
                        }
                        if audit {
                            for end in target_prefill::checkpoints(None, pos, n, total) {
                                let to = (end - pos) * stride;
                                let row = &rows[to - stride..to];
                                let cards = &mut [&mut stage.ctx];
                                let id = decide(cards, row, end, &mut logits, None)?[0];
                                prefixes.push((end, id, format!("{:x}", Sha256::digest(&logits))));
                            }
                        }
                        let chunk = &prompt[pos..pos + n];
                        if let Some(c) = draft.as_mut() {
                            // Move the DFlash2 cursor only when its first retained
                            // tile retires. Earlier marks still describe a draft
                            // behind the target. Restores inside the window keep
                            // their saved prefix. The last tile, including its
                            // taps, goes to decode with the true first token.
                            if route.as_ref().is_some_and(|r| r.enter) && at > from {
                                c.skip_to(at, total)?;
                            }
                            if route.map_or_else(|| c.window().is_none(), |r| r.feed) {
                                let last = head.readout(&rows)?;
                                c.commit(std::slice::from_mut(stage), chunk, last, 0, 0)?;
                            }
                        }
                        progress(pos, pos + n);
                        line.rows.extend_from_slice(chunk);
                        pos += n;
                        if let Some(stages) = kept {
                            line.add(Point {
                                pos,
                                stages,
                                draft: draft.as_mut().map(|c| c.save(pos)).transpose()?,
                            })?;
                        }
                        Ok(std::mem::replace(&mut residual, rows))
                    };
                if far {
                    let marks = if ahead { &marks[..] } else { &[] };
                    remote::line::run(stages, *window, tile, marks, next, |s, at, rows, kept| {
                        done(s, at, rows, None, kept)
                    })?;
                } else if swept {
                    pooled_rows += Segment::sweep(
                        stages,
                        total,
                        draft_window,
                        next,
                        stopped,
                        |s, at, rows, route| done(s, at, rows, Some(route), None),
                    )?;
                } else {
                    let retire = |s: &mut Segment, at, rows| done(s, at, rows, None, None);
                    if super::run_ahead() && Segment::has_boxes(stages) {
                        Segment::overlap_ahead(stages, still, next, retire)?;
                    } else {
                        Segment::overlap(stages, next, retire)?;
                    }
                }
                if pos < stop || (swept && sink.cancelled()) {
                    cancelled!();
                }
                if marks.contains(&pos) && !line.holds(pos) {
                    line.add(state(stages, draft, pos)?)?;
                }
            }
            if let Some(c) = draft.as_mut().filter(|c| !swept && c.window().is_some()) {
                if pos > from {
                    c.skip(stages, pos, total)?;
                }
            }
        }
        // Keep the per-tile wall clock opt-in. Record into memory and serialize
        // only after decode, so a slow stderr reader cannot stall the GPU.
        tiles = std::env::var_os("MOENET_GPU_TIMING")
            .filter(|s| !s.is_empty())
            .map(|_| Vec::with_capacity(bounds.len()));
        let begin = pos;
        for &to in bounds.iter().filter(|&&n| n > begin) {
            let chunk = &prompt[pos..to];
            if pos > from && sink.cancelled() {
                cancelled!();
            }
            if marks.contains(&pos) && !line.holds(pos) {
                line.add(state(stages, draft, pos)?)?;
            }
            let began = tiles.as_ref().map(|_| start.elapsed());
            let batch = policy.batch(pos, chunk.len())?;
            residual = evaluate(chunk, stages, pos, batch.as_ref())?;
            if audit {
                let mut cards = head_cards(stages, &places)?;
                for at in target_prefill::checkpoints(batch.as_ref(), pos, chunk.len(), total) {
                    let end = (at - pos) * stride;
                    let row = &residual[end - stride..end];
                    let id = decide(&mut cards, row, at, &mut logits, None)?[0];
                    prefixes.push((at, id, format!("{:x}", Sha256::digest(&logits))));
                }
            }
            if let Some(c) = draft.as_mut() {
                if pos + chunk.len() != total {
                    c.commit(stages, chunk, head.readout(&residual)?, 0, 0)?;
                }
            }
            progress(pos, pos + chunk.len());
            if let (Some(times), Some(at)) = (&mut tiles, began) {
                times.push((
                    pos,
                    chunk.len(),
                    at.as_nanos(),
                    (start.elapsed() - at).as_nanos(),
                ));
            }
            line.rows.extend_from_slice(chunk);
            pos += chunk.len();
        }
        if audit
            && (prefixes.len() != pos.div_ceil(64) || prefixes.last().map(|p| p.0) != Some(pos))
        {
            return Err("incomplete target prefix checkpoints".into());
        }
        let pending = match prefixes.last() {
            Some(p) if rule.is_none() => p.1,
            _ => decide(
                &mut head_cards(stages, &places)?,
                &residual[residual.len() - stride..],
                pos,
                &mut logits,
                rule.as_mut().map(|r| (r, &[][..])),
            )?[0],
        };
        // Shows whether saved rows give the same bits as a full read.
        #[cfg(feature = "qualification")]
        if std::env::var_os("MOENET_TEST_ROW").is_some() {
            let row = &residual[residual.len() - stride..];
            let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
            let sum = Sha256::digest(bytes);
            eprintln!("prompt_row,{pos},{sum:x}");
        }
        let prefilled = start.elapsed();
        times::next();
        if swept {
            eprintln!(
                "prompt_pass,swept_rows,{},pooled_rows,{pooled_rows},serial_rows,{}",
                begin - from,
                pos - begin
            );
        }
        let mut decode_logits = Sha256::new();
        if audit {
            decode_logits.update(&logits);
        }
        let failed = |rule: &mut Option<Checked>| rule.as_mut().and_then(|r| r.failed.take());
        if let Some(r) = rule.as_mut().filter(|r| r.failed.is_none()) {
            let taken = r.rule.accept(pending);
            r.note(taken);
        }
        if let Some(e) = failed(&mut rule) {
            finish!(vec![], Stop::Rule(e), prefilled, String::new());
        }
        let mut tokens = vec![pending];
        let free = |stages: &[Segment]| {
            let gpu = &stages.last().unwrap().ctx.gpu;
            gpu.free_bytes().unwrap_or_default()
        };
        eprintln!(
            "generation_progress,{pos},1,{},{}",
            prefilled.as_millis(),
            free(stages)
        );
        let mut input = &prompt[pos - residual.len() / stride..];
        let mut kept = Vec::new();
        let mut stop = None;
        if eog.contains(&pending) {
            stop = Some(Stop::Eog);
        }
        if !sink.tokens(&tokens) && stop.is_none() {
            stop = Some(Stop::Sink);
        }
        #[cfg(feature = "qualification")]
        let mut planted = 0;
        while stop.is_none() && tokens.len() < cap {
            if sink.cancelled() {
                stop = Some(Stop::Cancelled);
                break;
            }
            let anchor = *tokens.last().unwrap();
            let mut batch = vec![anchor];
            if let Some(c) = draft.as_mut() {
                let last = head.readout(&residual)?;
                let mut guesses = c.commit(stages, input, last, anchor, cap - tokens.len())?;
                // To compare two drafters. These are tokens, so only on request.
                #[cfg(feature = "qualification")]
                if std::env::var_os("MOENET_TEST_PROPOSALS").is_some() {
                    eprintln!("draft_proposal,{pos},{anchor},{guesses:?}");
                }
                // The expected answer in place of the drafter's guesses, with a
                // wrong last one in every other round. A shortened target
                // never agrees with its drafter otherwise.
                #[cfg(feature = "qualification")]
                if let Ok(known) = std::env::var("MOENET_TEST_GUESSES") {
                    plant(&known, tokens.len(), planted, &mut guesses)?;
                    planted += 1;
                }
                // No row may ask for a token behind the cap.
                let most = ROLLBACK.min(cap - tokens.len() - 1);
                guesses = c.extend(prompt, &tokens, guesses, most);
                if let Some(r) = &mut rule {
                    let better = r.rule.draft(&guesses, most);
                    guesses = r.note(better).unwrap_or_default();
                    if guesses.len() > most {
                        return Err("a rule made too many guesses".into());
                    }
                    if let Some(e) = failed(&mut rule) {
                        stop = Some(Stop::Rule(e));
                        break;
                    }
                }
                batch.extend(guesses);
            }
            // Only now has the drafter read the whole prompt too.
            if std::mem::take(&mut keep_end) {
                line.add(state(stages, draft, pos)?)?;
            }
            residual = evaluate(&batch, stages, pos, None)?;
            let mut target = vec![];
            let decisions = decide(
                &mut head_cards(stages, &places)?,
                &residual,
                pos + 1,
                &mut logits,
                rule.as_mut().map(|r| (r, &batch[1..])),
            )?;
            if let Some(e) = failed(&mut rule) {
                stop = Some(Stop::Rule(e));
                break;
            }
            for (i, id) in decisions.into_iter().enumerate() {
                target.push(id);
                if audit {
                    decode_logits.update(&logits[i * VOCAB * 4..(i + 1) * VOCAB * 4]);
                }
                if eog.contains(&id) {
                    stop = Some(Stop::Eog);
                }
                if stop.is_some() || batch.get(i + 1) != Some(&id) {
                    break;
                }
            }
            let n = match draft.as_mut() {
                Some(c) => c.verify(stages, &batch[1..], &target, pos)?,
                None => 1,
            };
            if n != target.len() {
                return Err("verification consumed an unconfirmed output".into());
            }
            kept.clear();
            kept.extend_from_slice(&batch[..n]);
            line.rows.extend_from_slice(&kept);
            input = &kept;
            residual.truncate(n * stride);
            pos += n;
            if let Some(r) = &mut rule {
                let taken = target.iter().try_for_each(|&id| r.rule.accept(id));
                r.note(taken);
            }
            let before = tokens.len();
            tokens.extend_from_slice(&target);
            let crossed = |n: usize| before / n != tokens.len() / n;
            if crossed(128) || before < 32 && crossed(32) {
                eprintln!(
                    "generation_progress,{pos},{},{},{}",
                    tokens.len(),
                    start.elapsed().as_millis(),
                    free(stages)
                );
            }
            if let Some(e) = failed(&mut rule) {
                stop = Some(Stop::Rule(e));
            }
            if !sink.tokens(&target) && stop.is_none() {
                stop = Some(Stop::Sink);
            }
        }
        let sha = format!("{:x}", decode_logits.finalize());
        finish!(tokens, stop.unwrap_or(Stop::Cap), prefilled, sha)
    }
}

/// Guesses from a known answer, for tests without a matching drafter.
#[cfg(feature = "qualification")]
fn plant(known: &str, from: usize, round: usize, guesses: &mut [u32]) -> Result<()> {
    let known = known
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<Vec<u32>, _>>();
    let known = known.map_err(|_| "MOENET_TEST_GUESSES needs token numbers")?;
    for (g, id) in guesses.iter_mut().zip(known.iter().skip(from)) {
        *g = *id;
    }
    if let Some(last) = guesses.last_mut().filter(|_| round % 2 == 1) {
        *last ^= 1;
    }
    Ok(())
}

/// The attention rows of every stage and of an MTP drafter.
pub(crate) struct Parts<'a> {
    pub(crate) stages: &'a mut [Segment],
    pub(crate) draft: &'a mut Option<draft::speculate::Coordinator>,
}
impl Parts<'_> {
    fn tell(&mut self, c: Control) -> Result<()> {
        let mut all = self.stages.iter_mut().flat_map(|s| &mut s.remote);
        all.try_for_each(|r| r.chat(c))
    }
}
impl Cards for Parts<'_> {
    fn row_bytes(&self) -> usize {
        let draft = self.draft.as_ref().map_or(0, |d| d.row_bytes());
        draft + self.stages.iter().map(Segment::row_bytes).sum::<usize>()
    }
    fn read(&mut self, at: usize, rows: usize) -> Result<Vec<Private<u8>>> {
        let stages = self.stages.iter_mut().map(|s| s.read_rows(at, rows));
        let draft = self.draft.iter_mut().map(|d| d.read_rows(at, rows));
        stages.chain(draft).collect()
    }
    fn write(&mut self, at: usize, rows: usize, parts: &[Private<u8>]) -> Result<()> {
        let (stages, draft) = parts
            .split_at_checked(self.stages.len())
            .ok_or("incomplete copy of a chat")?;
        for (s, data) in self.stages.iter_mut().zip(stages) {
            s.write_rows(at, rows, data)?;
        }
        for (d, data) in self.draft.iter_mut().zip(draft) {
            d.write_rows(at, rows, data)?;
        }
        Ok(())
    }
    fn chunks(&self) -> usize {
        if self.stages.iter().any(|s| s.borders.active()) {
            return 0;
        }
        remote::Links::chunks(self.stages)
    }
    fn states(&self) -> usize {
        remote::Links::states(self.stages)
    }
    fn keep(&mut self, chat: usize, rows: usize) -> Result<()> {
        let (chat, rows) = (chat as u32, rows as u32);
        self.tell(Control::Keep { chat, rows })
    }
    fn load(&mut self, chat: usize, rows: usize) -> Result<()> {
        let (chat, rows) = (chat as u32, rows as u32);
        self.tell(Control::Load { chat, rows })
    }
    fn forget(&mut self, chat: usize) -> Result<()> {
        self.tell(Control::Forget { chat: chat as u32 })
    }
}

/// Write an embedding to every stream of its residual row. The fixed width
/// for three streams lets the compiler copy whole vectors.
fn spread(row: &[f32], out: &mut [f32]) {
    let streams = out.len() / row.len();
    if streams == 3 {
        for (v, dst) in row.iter().zip(out.as_chunks_mut::<3>().0) {
            *dst = [*v; 3];
        }
    } else {
        for (v, dst) in row.iter().zip(out.chunks_exact_mut(streams)) {
            dst.fill(*v);
        }
    }
}

#[test]
fn only_a_session_like_the_scored_one_takes_other_bits() -> Result<()> {
    let stage = |owner: &str, helper: Option<&str>| -> Result<Stage> {
        let card = |b: &str| json!({"backend":b,"index":0,"product":"test","budget_mib":1,"pci":"0000:01:00.0"});
        let mut s = json!({"first":0,"end":20,"device":card(owner)});
        if let Some(b) = helper {
            s["helpers"] = json!([{"device":card(b),"blocks":{}}]);
        }
        serde_json::from_value(s).map_err(|e| e.to_string())
    };
    let hip = [stage("hip", None)?, stage("hip", Some("hip"))?];
    let (nano, q8) = (Family::Nano, DType::Q8_0);
    assert!(scored(nano, q8, &hip));
    assert!(!scored(Family::Flash, q8, &hip));
    for other in [DType::BF16, DType::Int8Rotated, DType::Int8Group] {
        assert!(!scored(nano, other, &hip));
    }
    assert!(!scored(nano, q8, &[]));
    let mut split = json!({"first":0,"end":20,"device":{"backend":"hip","index":0,"product":"test","budget_mib":1,"pci":"0000:01:00.0"}});
    split["helpers"] = json!([{"half_width":true,"blocks":{},"device":{"backend":"hip","index":1,"product":"test","budget_mib":1,"pci":"0000:02:00.0"}}]);
    let split: Stage = serde_json::from_value(split).map_err(|e| e.to_string())?;
    assert!(!scored(nano, q8, &[stage("hip", None)?, split]));
    for mixed in [stage("cuda", None)?, stage("hip", Some("intel"))?] {
        assert!(!scored(nano, q8, &[stage("hip", None)?, mixed]));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A coordinator once counted the blocks of the other machine too, and
    /// moved experts to system memory although its own blocks fitted.
    #[test]
    #[cfg(target_os = "linux")]
    fn a_linked_session_never_pages_experts_unasked() -> Result<()> {
        let read = |v| serde_json::from_value(v).map_err(|e| e.to_string());
        let card = json!({"backend":"hip","index":0,"product":"card","budget_mib":28_000});
        let whole: Stage = read(json!({"first":0,"end":40,"device":card}))?;
        let file = json!({"file":"test","sha256":"ab".repeat(32)});
        let link = json!({"transport":file,"link":file,"timeout_ms":1000});
        let peer = json!([{"first":18,"end":38,"endpoint":link.clone()}]);
        let peer: Vec<remote::Peer> = serde_json::from_value(peer).map_err(|e| e.to_string())?;
        // 3 MiB per expert slot of each block that stays here.
        let go = |stage: &Stage, peers: &[remote::Peer]| -> Result<(bool, Stage, usize)> {
            let most = std::cell::Cell::new(0);
            let mut stages = [stage.clone()];
            let paged = page_experts(
                &mut stages,
                peers,
                &Family::Nano.routed()[..EARLY],
                (4096, (16, 1024), false, 64 << 30),
                |_| Ok(None),
                |_| Ok(None),
                |_, s, _| {
                    let here = s.local_blocks();
                    most.set(here.max(most.get()));
                    Ok(((here * s.slots_or(512) * 3) as u64) << 20)
                },
            )?;
            let [s] = stages;
            Ok((paged != Paged::No, s, most.get()))
        };
        assert!(go(&whole, &[])?.0, "40 blocks do not fit");
        let (paged, s, _) = go(&whole, &peer)?;
        assert!(!paged && !s.pages() && !s.stores_experts());
        // The plan may ask for it. Only the blocks here count then.
        let asked: Stage = read(json!({"first":0,"end":40,"device":card,"expert_slots":64}))?;
        let (paged, s, counted) = go(&asked, &peer)?;
        assert!(!paged && s.stores_experts());
        assert_eq!(counted, 20);
        assert_eq!(s.slots_of(3), Some(64));
        // Uneven only if the plan asks, and only for blocks that stay here.
        let asked: Stage =
            read(json!({"first":0,"end":40,"device":card,"expert_slots":64,"block_slots":"auto"}))?;
        let (_, s, _) = go(&asked, &peer)?;
        assert!(s.slots_of(3) > s.slots_of(7));
        let peer = json!([{"first":3,"end":38,"endpoint":link}]);
        let peer: Vec<remote::Peer> = serde_json::from_value(peer).map_err(|e| e.to_string())?;
        let (_, s, _) = go(&asked, &peer)?;
        assert_eq!(s.slots_of(3), Some(64));
        Ok(())
    }

    /// A planner that counts other memory than the engine either refuses what
    /// fits or promises what doesn't.
    #[test]
    #[ignore = "requires MOENET_NANO, a Nano model file. Reads only its headers"]
    fn the_planner_and_the_engine_count_the_same_for_helpers() -> Result<()> {
        let file = std::env::var("MOENET_NANO").map_err(|_| "set MOENET_NANO")?;
        let files = [Gguf::open(Path::new(&file))?];
        let limits = Limits {
            capacity: 4096,
            max_rows: 256,
            max_rollback: 7,
            max_bytes: u64::MAX,
        };
        let card =
            |i: usize| json!({"backend":"hip","index":i,"product":"test","budget_mib":1 << 20});
        let ids = |n: usize| (0..n).collect::<Vec<_>>();
        let a = json!({"file":"test","sha256":"ab".repeat(32)});
        let plan = || -> Plan {
            serde_json::from_value(json!({
                "family":"nano","tile":256,"capacity":4096,"shards":[a],"tokens":[1],"stages":[{
                    "first":0,"end":40,"device":card(0),"helpers":[
                        {"device":card(1),"blocks":{"3":ids(64),"12":ids(128),"25":ids(200)}},
                        {"device":card(2),"blocks":{"33":ids(32),"37":ids(100)}}]}]
            }))
            .unwrap()
        };
        let mut seen = vec![];
        for first in [3, 4, 13, 27, 34, 37] {
            let mut real = plan();
            let peer: remote::Peer = serde_json::from_value(json!({
                "first":first,"end":38,"endpoint":{"transport":a,"link":a,"timeout_ms":1000}
            }))
            .unwrap();
            remote::place(&mut real, Family::Nano, &[peer])?;
            let engine = price(
                &real.stages,
                Family::Nano,
                &files,
                limits,
                &[head_bytes(&files, Family::Nano)?],
                &[(real.stages.len() - 1, 0)],
            )?;
            let mut asked = plan().stages.remove(0);
            let planner = fits_without(&mut asked, first..38, true, Family::Nano, &files, limits)?;
            assert_eq!(
                engine,
                std::slice::from_ref(&planner),
                "blocks {first} to 37 away"
            );
            // Moving the head to an earlier stage leaves the tail's
            // dense blocks and remote gaps exactly where they were.
            let mut tail = plan().stages.remove(0);
            let moved = fits_without(&mut tail, first..38, false, Family::Nano, &files, limits)?;
            assert_eq!(&moved[1..], &planner[1..]);
            assert_eq!(moved[0] + head_bytes(&files, Family::Nano)?, planner[0]);
            seen.push((planner.len(), planner.iter().sum::<u64>()));
        }
        // No block with a helper, one, two, three, four of them.
        assert_eq!(
            seen.iter().map(|s| s.0).collect::<Vec<_>>(),
            [1, 2, 2, 2, 3, 3]
        );
        assert!(seen.windows(2).all(|w| w[0].1 < w[1].1), "{seen:?}");
        Ok(())
    }

    #[test]
    fn audited_scores_need_every_token_and_no_nan() -> Result<()> {
        let mut scores = vec![0u8; VOCAB * 4];
        scores[20..24].copy_from_slice(&f32::MAX.to_le_bytes());
        scores[48..52].copy_from_slice(&f32::MAX.to_le_bytes());
        assert_eq!(greedy(&scores)?, 5);
        assert!(greedy(&scores[..scores.len() - 4]).is_err());
        scores[(VOCAB - 1) * 4..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(greedy(&scores).is_err());
        Ok(())
    }

    #[test]
    fn states_are_saved_at_tile_boundaries_that_leave_a_row() {
        let marks = |total: usize, tile, newest| {
            let prompt = vec![0; total];
            super::marks(&bounds(&prompt, 0, tile, Cuts::default()), total, newest)
        };
        assert_eq!(marks(1000, 256, 700), [512, 768]);
        // Both in one tile, and a prompt that ends with a full tile.
        assert_eq!(marks(1000, 256, 900), [768]);
        assert_eq!(marks(1024, 256, 1024), [768]);
        assert_eq!(marks(1025, 256, 10), [1024]);
        assert!(marks(256, 256, 0).is_empty());
        assert!(marks(1, 16, 0).is_empty());
    }

    #[test]
    fn prompts_around_the_drafters_window_split_as_expected() {
        for tile in [256, 512, 1024] {
            let cut = |total: usize| bounds(&vec![0; total], 0, tile, Cuts::default());
            for (total, last, state) in [
                (2047, tile - 1, 2048 - tile),
                (2048, tile, 2048 - tile),
                // A tail of one row: everything before it can be continued.
                (2049, 1, 2048),
            ] {
                // The whole prompt, or its end after one more tile.
                for (total, state) in [(total, state), (total + tile, state + tile)] {
                    let all = cut(total);
                    assert_eq!(total - all[all.len() - 2], last, "{total} {tile}");
                    assert_eq!(super::marks(&all, total, 1), [state]);
                    // DFlash2 reads its last 2,048 rows one tile at a time.
                    let before = (total >= 2048 + tile).then_some(tile);
                    assert_eq!(target_prefill::overlap_end(&all, total, 2048), before);
                }
            }
        }
    }

    #[test]
    fn a_continued_prompt_has_the_boundaries_of_a_full_read() {
        let cuts = Cuts {
            ends: &[1, 2],
            least: 5,
        };
        // Message ends at many distances, some closer than `least`.
        let mut seed = 7u32;
        let prompt: Vec<u32> = std::iter::repeat_with(|| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) % 9
        })
        .take(400)
        .collect();
        let full = bounds(&prompt, 0, 16, cuts);
        assert!(full.iter().any(|n| n % 16 != 0) && full.last() == Some(&400));
        for total in 1..400 {
            let part = bounds(&prompt[..total], 0, 16, cuts);
            let start = part.iter().rev().nth(1).copied().unwrap_or(0);
            let kept = lasting(&prompt[..total], start, 16, cuts);
            assert_eq!(kept, full.contains(&total), "{total}");
            for &n in part.iter().filter(|&&n| n < total || kept) {
                assert!(full.contains(&n));
                let rest: Vec<_> = full.iter().copied().filter(|&m| m > n).collect();
                assert_eq!(bounds(&prompt, n, 16, cuts), rest);
            }
        }
        // At most one tile, and no tile shorter than `least` but the last.
        for pair in full.windows(2).take(full.len() - 2) {
            assert!((5..=16).contains(&(pair[1] - pair[0])));
        }
    }

    #[test]
    fn the_vocabulary_takes_any_card_only_where_that_is_allowed() -> Result<()> {
        use serde_json::{from_value, json};
        let read = |e: serde_json::Error| e.to_string();
        let plan = |backends: [&str; 3]| -> Result<Vec<Stage>> {
            let stage = |(i, b): (usize, &str)| json!({"first":i,"end":i+1,"device":{"backend":b,"index":i,"product":"card","budget_mib":8}});
            let all: Vec<_> = backends.into_iter().enumerate().map(stage).collect();
            from_value(all.into()).map_err(read)
        };
        let named = |all: &[usize]| -> Result<Vec<HeadPart>> {
            let all: Vec<_> = all.iter().map(|s| json!({"stage":s})).collect();
            from_value(all.into()).map_err(read)
        };
        let arc = plan(["intel"; 3])?;
        let all = [vec![(2, 0)], vec![(1, 0)], vec![(0, 0)]];
        assert_eq!(head_choices(&arc, 1, &[], None, false)?, all);
        assert_eq!(head_choices(&arc, 1, &[], None, true)?, [[(2, 0)]]);
        for other in [["hip"; 3], ["intel", "cuda", "intel"]] {
            let stages = plan(other)?;
            assert_eq!(head_choices(&stages, 1, &[], None, false)?, [[(2, 0)]]);
            let to = head_choices(&stages, 1, &named(&[0])?, None, false)?;
            assert_eq!(to, [[(0, 0)]]);
        }
        for (parts, bad) in [(1, &[3][..]), (1, &[0, 1]), (2, &[0])] {
            assert!(head_choices(&arc, parts, &named(bad)?, None, false).is_err());
        }
        // The draft borrows the matrix, so both have to be on one card.
        let draft = |index: usize, lent: bool| -> Result<draft::speculate::Options> {
            let card = json!({"backend":"intel","index":index,"product":"card","budget_mib":8});
            from_value(json!({"device":card,"depth":3,"checkpoint":"m","target_head":lent}))
                .map_err(read)
        };
        for (d, fits) in [
            (draft(0, true)?, false),
            (draft(1, true)?, true),
            (draft(0, false)?, true),
        ] {
            let to = head_choices(&arc, 1, &named(&[1])?, Some(&d), false);
            assert_eq!(to.is_ok(), fits);
        }
        // A full card is left out, and only the usual one's error is reported.
        let full = |no: &'static [usize]| {
            move |p: &[Place]| match no.contains(&p[0].0) {
                true => Err(format!("full {}", p[0].0)),
                false => Ok(vec![]),
            }
        };
        let left = |no| seats(&all, full(no)).map(|s| s.into_iter().map(|s| s.0[0].0).collect());
        assert_eq!(left(&[]), Ok(vec![2, 1, 0]));
        assert_eq!(left(&[2]), Ok(vec![1, 0]));
        assert_eq!(left(&[0, 1, 2]), Err("full 2".into()));
        Ok(())
    }

    #[test]
    fn unchecked_layouts_are_refused_before_loading() -> Result<()> {
        use serde_json::{from_value, json};
        let read = |e: serde_json::Error| e.to_string();
        let card = |i| json!({"backend":"hip","path":"matrix","index":i,"product":"card","budget_mib":1,"pci":format!("0000:0{i}:00.0")});
        let stage = |first: usize, end: usize, half: bool| {
            let helpers = if half {
                json!([{"half_width":true,"blocks":{},"device":card(2)}])
            } else {
                json!([])
            };
            json!({"first":first,"end":end,"device":card(1),"helpers":helpers})
        };
        let options = |strategy: Option<&str>, dflash2: bool| {
            let mut v = json!({"device":card(1),"depth":3,"checkpoint":"mtp.gguf"});
            if let Some(s) = strategy {
                v["strategy"] = s.into();
            }
            if dflash2 {
                v["dflash2"] = "dflash2".into();
            }
            v
        };
        let peer = |first: usize, end: usize| json!({"first":first,"end":end,"endpoint":{"transport":{"file":"t","sha256":""},"link":{"file":"l","sha256":""},"timeout_ms":1}});
        let check = |halved: bool, draft, remote: Vec<serde_json::Value>| -> Result<bool> {
            let stages: Vec<Stage> =
                from_value(json!([stage(0, 20, halved), stage(20, 40, false)])).map_err(read)?;
            let draft: Option<draft::speculate::Options> = from_value(draft).map_err(read)?;
            let remote: Vec<remote::Peer> = from_value(remote.into()).map_err(read)?;
            Ok(admit_layout(&stages, 16, &remote, draft.as_ref(), false).is_ok())
        };
        let none = serde_json::Value::Null;
        for (strategy, dflash2, fits) in [
            (Some("mtp"), false, true),
            (Some("mtp"), true, true),
            (None, false, true),
            (None, true, false),
            (Some("dflash2"), true, false),
            // From a container that holds its own drafters.
            (Some("dflash2"), false, false),
        ] {
            let draft = options(strategy, dflash2);
            assert_eq!(check(true, draft.clone(), vec![])?, fits, "{draft}");
            assert!(check(false, draft, vec![])?);
        }
        assert!(check(true, none.clone(), vec![])?);
        assert!(!check(true, none.clone(), vec![peer(20, 30)])?);
        assert!(check(false, none, vec![peer(0, 5)])?);
        for (halved, tile, fits) in [
            (true, 0, true),
            (true, 1024, true),
            (true, 2048, false),
            (false, 2048, true),
        ] {
            let stages: Vec<Stage> = from_value(json!([stage(0, 40, halved)])).map_err(read)?;
            assert_eq!(admit_layout(&stages, tile, &[], None, false).is_ok(), fits);
        }
        let with = |mut s: serde_json::Value, key: &str, v: serde_json::Value| {
            s[key] = v;
            s
        };
        let paged = with(stage(20, 40, false), "expert_slots", 64.into());
        let helped = with(
            stage(20, 40, false),
            "helpers",
            json!([{"blocks":{"20":[1, 2]},"device":card(3)}]),
        );
        let peer_link = with(stage(20, 40, false), "transfer", "peer".into());
        for (half, second, serial, overlapped) in [
            (false, stage(20, 40, false), true, true),
            (true, stage(20, 40, false), true, true),
            (true, stage(20, 40, true), true, true),
            (false, paged.clone(), true, false),
            (false, helped.clone(), true, false),
            (false, peer_link, true, false),
            (true, paged, false, false),
            (true, helped, false, false),
        ] {
            let stages: Vec<Stage> =
                from_value(json!([stage(0, 20, half), second])).map_err(read)?;
            for (on, fits) in [(false, serial), (true, overlapped)] {
                let found = admit_layout(&stages, 16, &[], None, on);
                assert_eq!(found.is_ok(), fits, "{half} {second} {on} {found:?}");
            }
        }
        let stages: Vec<Stage> = from_value(json!([stage(0, 40, false)])).map_err(read)?;
        let remote: Vec<remote::Peer> = from_value(json!([peer(0, 5)])).map_err(read)?;
        assert!(admit_layout(&stages, 16, &remote, None, true).is_err());
        let mut local = stage(0, 40, false);
        local["expert_slots"] = 128.into();
        local["pass_rows"] = 4096.into();
        let mut pass: Vec<Stage> = from_value(json!([local])).map_err(read)?;
        for strategy in ["mtp", "dflash2"] {
            let d = from_value(options(Some(strategy), strategy == "dflash2")).map_err(read)?;
            admit_layout(&pass, 512, &[], Some(&d), false)?;
        }
        assert!(admit_layout(&pass, 16, &remote, None, false).is_err());
        assert!(admit_layout(&pass, 16, &[], None, true).is_err());
        pass[0].end = 20;
        pass.push(from_value(stage(20, 40, false)).map_err(read)?);
        assert!(admit_layout(&pass, 16, &[], None, false).is_err());
        Ok(())
    }

    struct Only(u32);
    impl Rule for Only {
        fn draft(&mut self, guesses: &[u32], _: usize) -> Result<Vec<u32>> {
            Ok(guesses
                .iter()
                .copied()
                .take_while(|&g| g == self.0)
                .collect())
        }
        fn choose(
            &mut self,
            picked: u32,
            _: usize,
            scores: &mut dyn FnMut() -> Result<Vec<u8>>,
        ) -> Result<u32> {
            if picked != self.0 {
                scores()?;
            }
            Ok(self.0)
        }
        fn accept(&mut self, _: u32) -> Result<()> {
            Ok(())
        }
    }
    #[test]
    fn a_rule_ends_its_answer_and_a_card_ends_the_attempt() {
        let mut only = Only(7);
        let mut c = Checked::new(&mut only);
        assert_eq!(c.choose(7, 1, || panic!("not needed")), Ok(Some(7)));
        assert_eq!(c.choose(8, 1, || Ok(vec![])), Ok(Some(7)));
        assert!(c.choose(8, 1, || Err("read failed".into())).is_err());
        assert!(c.failed.is_none());
        let mut only = Only(u32::MAX);
        let mut c = Checked::new(&mut only);
        assert_eq!(c.choose(u32::MAX, 1, || Ok(vec![])), Ok(None));
        assert!(c.failed.is_some());
    }
}
