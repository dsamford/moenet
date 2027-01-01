//! Native DFlash2 and MTP sessions. A caller supplies only target-confirmed
//! tokens and states. Draft KV writes after the cursor are never committed.
use super::*;
use crate::private::Private;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufRead, Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[path = "dflash.rs"]
mod dflash;
#[cfg(all(test, feature = "qualification"))]
#[path = "drafter_tests.rs"]
mod drafter_tests;
#[path = "rough_head.rs"]
mod rough_head;
use rough_head::RoughHead;
#[cfg(unix)]
#[path = "draft_pipe.rs"]
mod draft_pipe;
#[path = "speculate.rs"]
pub(crate) mod speculate;

#[derive(Deserialize, Default, PartialEq, Eq, Clone, Copy, Debug)]
#[serde(rename_all = "lowercase")]
enum Strategy {
    #[default]
    Auto,
    Dflash2,
    Mtp,
}

const VOCAB: u32 = 262144;
// Verification, projection qualification and the wire frame stay at 16.
// Only confirmed prompt input can use the wider native graph.
const ROWS: u32 = 16;
/// Width that `draft_far` is written for.
const FAR_WIDTH: u32 = 3072;
const PLAN_BYTES: u64 = 512 << 20;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    #[serde(default)]
    strategy: Strategy,
    dflash2: Option<dflash::Model>,
    family: String,
    #[serde(default)]
    ggml: bool,
    #[serde(default)]
    fork_native_q8: bool,
    #[serde(default = "default_capacity")]
    capacity: u32,
    #[serde(default)]
    pipeline: Option<u32>,
    #[serde(skip)]
    prompt_rows: u32,
    #[serde(default)]
    state_digest: bool,
    #[serde(default)]
    checkpoint: PathBuf,
    /// Use the drafter inside the target's own file.
    #[serde(skip)]
    inside: bool,
    /// Radiance file with a 2-bit output matrix for the MTP drafter.
    #[serde(default)]
    draft_head: Option<PathBuf>,
    /// Keep the token embeddings in page-locked system memory. A guess reads
    /// one row of them.
    #[serde(default)]
    host_embeddings: bool,
    /// Use the target's output matrix. Only for a drafter inside `generate`.
    #[serde(skip)]
    target_head: bool,
    /// The target's output matrix and the 2-bit one lie in halves on two cards.
    #[serde(skip)]
    split_head: bool,
    /// Optional cache for the two CUDA MTP expert banks. Independent of
    /// target residency. Absence keeps the whole draft layer resident.
    #[serde(default)]
    expert_slots: Option<usize>,
    device: Card,
    #[serde(default)]
    helpers: Vec<Helper>,
    #[serde(default)]
    rounds: Vec<Round>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Round {
    tokens: Vec<u32>,
    states: Vec<f32>,
    pending: u32,
    depth: u32,
}
fn default_capacity() -> u32 {
    4096
}

fn prompt_rows(f: Family, pipeline: Option<u32>, setting: Option<&str>, ggml: bool) -> Result<u32> {
    if setting.is_some() && pipeline.is_none() {
        return Err("MOENET_COORDINATOR_ROWS requires an explicit draft plan pipeline".into());
    }
    let depth = pipeline.unwrap_or(1);
    if !(1..=moenet_reference::prefill::MAX_DEPTH).contains(&depth) {
        return Err("invalid draft pipeline depth".into());
    }
    let rows = moenet_reference::prefill::coordinator_rows(f, ROWS, depth, setting)?;
    if rows > ROWS && ggml {
        return Err("GGML draft qualification does not cover wide prompt commits".into());
    }
    Ok(rows)
}

fn request_limit(rows: u32, width: usize) -> u64 {
    // The sidecar accepts at most 256 rows, including DFlash2 taps. Local
    // generator commits never pass through the sidecar or its request buffer.
    (4 << 20).max(u64::from(rows) * width as u64 * 32 + 4096)
}

impl Round {
    fn end(&self, pos: u32, width: usize, capacity: u32) -> Result<u32> {
        self.advance(pos, width, capacity, ROWS).map(|(end, _)| end)
    }
    fn advance(&self, pos: u32, width: usize, capacity: u32, limit: u32) -> Result<(u32, u32)> {
        let rows = u32::try_from(self.tokens.len()).map_err(|_| "invalid draft rows")?;
        let next = if width == dflash::FEATURES {
            exchange_bounds::dflash_commit(pos, rows, self.depth, capacity, limit)
        } else if limit == ROWS {
            exchange_bounds::draft_window(pos, rows, self.depth, capacity)
        } else {
            exchange_bounds::draft_commit(pos, rows, self.depth, capacity, limit)
        }
        .ok_or("draft exceeds context or batch")?;
        if self.pending >= VOCAB
            || self.tokens.iter().any(|&t| t >= VOCAB)
            || self.states.len() != width * rows as usize
            || !all_finite(&self.states)
        {
            return Err("invalid confirmed tokens, states or pending token".into());
        }
        // An initial prompt can span multiple commits. The final commit
        // may immediately propose. Never reopen the wide path on rollback.
        Ok((next, if self.depth == 0 { limit } else { ROWS }))
    }
}

fn primary(family: Family, strategy: Strategy, available: bool) -> Result<bool> {
    let compatible = family == Family::Nano && available;
    match strategy {
        Strategy::Auto => Ok(compatible),
        Strategy::Dflash2 if !compatible => {
            Err("DFlash2 requires pinned Nano weights and target readouts".into())
        }
        Strategy::Dflash2 => Ok(true),
        Strategy::Mtp => Ok(false),
    }
}
impl Plan {
    fn select(&mut self, family: Family) -> Result<()> {
        if !(4096..=1048576).contains(&self.capacity) {
            return Err("invalid draft context".into());
        }
        let inside = self.inside && self.strategy == Strategy::Dflash2;
        let enabled = primary(family, self.strategy, self.dflash2.is_some() || inside)?;
        if enabled && (self.ggml || self.fork_native_q8 || !self.helpers.is_empty()) {
            return Err(
                "DFlash2 uses one native GPU. Select mtp explicitly for MTP-only profiles".into(),
            );
        }
        if !enabled && !self.inside && self.checkpoint.as_os_str().is_empty() {
            return Err("supply an MTP checkpoint for this target".into());
        }
        let native = !enabled && !self.ggml;
        if let Some(slots) = self.expert_slots {
            if !(1..=512).contains(&slots) {
                return Err("draft expert_slots must be between 1 and 512".into());
            }
            if !native
                || self.inside
                || self.fork_native_q8
                || self.device.backend != "cuda"
                || !self.helpers.is_empty()
            {
                return Err(
                    "draft expert_slots needs a GGUF MTP drafter on one native CUDA device".into(),
                );
            }
        }
        if (self.host_embeddings || self.target_head)
            && !(native && matches!(self.device.backend.as_str(), "hip" | "cuda"))
        {
            return Err(
                "host_embeddings and target_head need the native MTP drafter on HIP or CUDA".into(),
            );
        }
        self.strategy = if enabled {
            Strategy::Dflash2
        } else {
            Strategy::Mtp
        };
        if self.ggml {
            // This profile repeats GGML's own arithmetic.
            let cards = self.helpers.iter_mut().map(|h| &mut h.device);
            for card in std::iter::once(&mut self.device).chain(cards) {
                card.path.get_or_insert_with(|| "direct".into());
            }
        }
        Ok(())
    }
    fn width(&self, f: Family) -> usize {
        if self.strategy == Strategy::Dflash2 {
            dflash::FEATURES
        } else {
            f.config().width
        }
    }
    /// A pinned GGUF draft has one up and one down bank. Both use the
    /// same slot count, with all encoded scales retained.
    fn expert_bank_bytes(&self, full: u64) -> Result<u64> {
        match self.expert_slots {
            Some(slots) => super::upload_bounds::pool_bytes(full, slots)
                .ok_or_else(|| "invalid paged draft bank size".into()),
            None => Ok(full),
        }
    }
}

fn plan(path: &Path) -> Result<(Family, Plan)> {
    let f = File::open(path).map_err(|_| "cannot open draft plan")?;
    if f.metadata().map_err(|_| "cannot stat draft plan")?.len() > PLAN_BYTES {
        return Err("oversized draft plan".into());
    }
    let mut p: Plan = serde_json::from_reader(f.take(PLAN_BYTES + 1))
        .map_err(|e| format!("invalid draft plan: {e}"))?;
    let family = match p.family.as_str() {
        "nano" => Family::Nano,
        "flash" => Family::Flash,
        _ => return Err("invalid MTP family".into()),
    };
    p.select(family)?;
    let setting = std::env::var_os("MOENET_COORDINATOR_ROWS")
        .map(|value| {
            value
                .into_string()
                .map_err(|_| "invalid MOENET_COORDINATOR_ROWS")
        })
        .transpose()?;
    if p.fork_native_q8
        && (p.ggml
            || family != Family::Nano
            || !p.helpers.is_empty()
            || p.device.backend != "cuda"
            || p.device.path.as_deref() != Some("direct"))
    {
        return Err(
            "fork_native_q8 requires one direct CUDA Nano draft without another profile".into(),
        );
    }
    p.prompt_rows = prompt_rows(family, p.pipeline, setting.as_deref(), p.ggml)?;
    Ok((family, p))
}
fn choice(data: &[u8]) -> Result<(u32, u32)> {
    let token = u32::from_le_bytes(data[0..4].try_into().unwrap());
    let top = f32::from_le_bytes(data[4..8].try_into().unwrap());
    let next = f32::from_le_bytes(data[8..12].try_into().unwrap());
    if token >= VOCAB || !top.is_finite() || !next.is_finite() || next > top {
        return Err("invalid GPU draft result".into());
    }
    // Subtract in f32 and preserve the fork's double-precision llround.
    Ok((
        token,
        (1000.0 * f64::from((top - next).min(100.))).round() as u32,
    ))
}

// The optional verified protocol consumes the target's actual greedy
// decisions and hidden rows. Draft scores never select an emitted token.
#[derive(Deserialize)]
#[serde(untagged)]
enum Request {
    Confirm(Round),
    Verify(Verification),
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Verification {
    position: u32,
    target: Vec<u32>,
    states: Vec<f32>,
    depth: u32,
}
struct Proposal {
    pending: u32,
    tokens: Vec<u32>,
}
impl Verification {
    fn accept(
        mut self,
        pos: u32,
        width: usize,
        capacity: u32,
        proposal: &Proposal,
    ) -> Result<(Round, Vec<u32>)> {
        let keep = if width == dflash::FEATURES {
            moenet_reference::verified_block(&proposal.tokens, &self.target)
        } else {
            moenet_reference::verified_rows(&proposal.tokens, &self.target)
        }
        .ok_or("invalid target batch length")?;
        if self.position != pos
            || self.target.iter().any(|&id| id >= VOCAB)
            || self.states.len() != width * self.target.len()
            || !all_finite(&self.states)
        {
            return Err("invalid target verification".into());
        }
        self.target.truncate(keep);
        self.states.truncate(keep * width);
        let mut tokens = Vec::with_capacity(keep);
        tokens.push(proposal.pending);
        tokens.extend_from_slice(&self.target[..keep - 1]);
        let next = Round {
            tokens,
            states: self.states,
            pending: self.target[keep - 1],
            depth: self.depth,
        };
        next.end(pos, width, capacity)?;
        Ok((next, self.target))
    }
}

struct Session {
    device_bytes: u64,
    proposal: Option<Proposal>,
    fork_native_q8: bool,
    commit_limit: u32,
    /// Widest commit of a prompt. A proposal narrows `commit_limit`.
    prompt_rows: u32,
    state_digest: bool,
    ctx: Engine,
    helpers: Vec<Engine>,
    layer: Layer,
    config: Config,
    pos: u32,
    embeddings: u32,
    bf16_embedding: bool,
    /// Entry that reads an embedding row and prepares both inputs.
    pair: &'static str,
    tokens: u32,
    carry: u32,
    hidden: u32,
    totals: u32,
    logits: u32,
    rough: Option<RoughHead>,
    far: Option<rough_head::Far>,
}
impl Drop for Session {
    fn drop(&mut self) {
        if let Some(resident) = &self.layer.resident {
            resident.audit_draft(self.layer.block.id);
        }
        if !self.helpers.is_empty() {
            let _ = self.ctx.gpu.finish();
            for h in &mut self.helpers {
                let _ = h.gpu.finish();
            }
            if let Some(split) = &self.layer.split {
                split.audit(self.layer.block.id);
            }
            if let Some(q) = &self.layer.parallel {
                q.audit(self.layer.block.id);
            }
        }
    }
}
impl Session {
    fn open(f: Family, p: &Plan) -> Result<Self> {
        Self::load(
            f,
            p,
            &mut draft_weights::open(f, &p.checkpoint)?,
            Engine::open,
        )
    }
    /// Check the budgets of this plan against an authenticated file. Stops
    /// before opening a device.
    fn price(f: Family, p: &Plan, file: &mut Gguf) -> Result<()> {
        let mut admitted = false;
        match Self::load(f, p, file, |_, _, _, _| {
            admitted = true;
            Err("price only".into())
        }) {
            Err(e) if !admitted => Err(e),
            _ => Ok(()),
        }
    }
    fn load(
        f: Family,
        p: &Plan,
        file: &mut Gguf,
        open: impl FnMut(&Card, &Layout, bool, &mut BTreeSet<Pci>) -> Result<Engine>,
    ) -> Result<Self> {
        Self::load_beside(f, p, file, vec![], open)
    }
    /// `lent` is the target's output matrix on its card, for `target_head`, or
    /// its two halves. The first one is on the draft's card.
    fn load_beside(
        f: Family,
        p: &Plan,
        file: &mut Gguf,
        mut lent: Vec<(&mut Engine, &Matrix)>,
        mut open: impl FnMut(&Card, &Layout, bool, &mut BTreeSet<Pci>) -> Result<Engine>,
    ) -> Result<Self> {
        if !(4096..=1048576).contains(&p.capacity) {
            return Err("invalid draft context".into());
        }
        // An explicit checkpoint can itself be a RAD file. Check its
        // authenticated container before pricing or opening either device.
        if p.expert_slots.is_some() && (file.has_mtp() || file.has_drafters()) {
            return Err("draft expert_slots needs a GGUF MTP checkpoint".into());
        }
        let split = Split::draft(&p.helpers, f.blocks())?;
        let config = f.config();
        let width = config.width as u32;
        let mut plan = layout(
            0..0,
            f,
            Limits {
                capacity: p.capacity as usize,
                max_rows: p.prompt_rows as usize,
                max_rollback: 7,
                max_bytes: u64::MAX,
            },
        )?;
        let scratch = Layout {
            words: plan.words,
            s: plan.s,
            layers: vec![],
            state: vec![],
        };
        let mut alloc = |n: u32| -> Result<u32> {
            let (start, end) = reserve(plan.words, n as u64).ok_or("draft arena overflow")?;
            plan.words = crate::arena_map::after(plan.words, start, end);
            Ok(start)
        };
        let tokens = alloc(p.prompt_rows)?;
        let carry = alloc((p.prompt_rows + 1) * width)?;
        let hidden = alloc(p.prompt_rows * width)?;
        // Wide commits only update the draft KV. Vocabulary projection
        // is still singleton during speculation and <=16 in draft-check.
        let totals = alloc(ROWS * 3)?;
        let logits = alloc(ROWS * VOCAB)?;
        let mut layer = Layer {
            block: draft_weights::block(f),
            split,
            parallel: split::Parallel::plan(&p.helpers)?,
            resident: p.expert_slots.map(resident::Resident::new).transpose()?,
            persistent: [
                alloc(p.capacity * 128)?,
                alloc(p.capacity * 128)?,
                alloc(p.capacity * 64)?,
            ],
            vectors: BTreeMap::new(),
            matrices: BTreeMap::new(),
            joined: None,
            joined_rest: None,
            gate: false,
        };
        let shapes = draft_weights::shapes(f)?;
        let mut sizes = vec![4 + 4 * scratch.words as u64; 1 + p.helpers.len()];
        sizes[0] = 4;
        let mut max_tensor = 0;
        for t in &shapes {
            if !t.linear {
                layer
                    .vectors
                    .insert(t.name, alloc((t.k * t.n * t.m) as u32)?);
            } else {
                let name = draft_weights::name(f, t.name);
                let size = file.tensor_bytes(&name)?;
                max_tensor = max_tensor.max(size);
                if p.host_embeddings && t.name == "token_embd.weight"
                    || p.target_head && t.name == "output.weight"
                {
                    continue;
                }
                let size = device_bytes(file.tensor_shape(&name)?.0, size);
                if let Some(q) = &layer.parallel {
                    if q.charge(t, size, &mut sizes)? {
                        continue;
                    }
                }
                if t.m == 512 {
                    if let Some(split) = &layer.split {
                        for (dev, n) in split.shares() {
                            sizes[dev] += size / 512 * n as u64;
                        }
                        continue;
                    }
                    sizes[0] = sizes[0]
                        .checked_add(p.expert_bank_bytes(size)?)
                        .ok_or("draft size overflow")?;
                    continue;
                }
                sizes[0] += size;
            }
        }
        sizes[0] += 4 * plan.words as u64;
        let rough = match &p.draft_head {
            Some(_) if p.ggml => return Err("GGML has no 2-bit draft matrix".into()),
            Some(path) => Some(rough_head::read(path, VOCAB as usize, config.width)?),
            None => None,
        };
        // A published file brings this matrix with its drafter.
        let inside = rough.is_none() && file.has_mtp();
        if rough.is_some() || inside {
            let near = VOCAB as usize >> u32::from(p.split_head);
            sizes[0] += rough_head::bytes(near, config.width);
        } else if p.split_head {
            return Err("a split output matrix needs the 2-bit draft matrix".into());
        }
        let cards = std::iter::once(&p.device).chain(p.helpers.iter().map(|h| &h.device));
        for (size, card) in sizes.iter().zip(cards.clone()) {
            if p.ggml && card.backend != "cuda" {
                return Err("GGML CUDA profile requires all CUDA devices".into());
            }
            if *size > card.budget()? {
                return Err(format!("draft needs {size} device bytes"));
            }
        }
        let bytes = sizes.iter().sum::<u64>();
        let mut pci = BTreeSet::new();
        let mut engines = Vec::new();
        for (i, card) in cards.enumerate() {
            engines.push(open(
                card,
                if i == 0 { &plan } else { &scratch },
                !p.helpers.is_empty(),
                &mut pci,
            )?);
        }
        if p.ggml || p.fork_native_q8 {
            for e in &mut engines {
                if e.matrix || e.gpu.matrix_info().is_none() {
                    return Err("GGML diagnostic profile requires the direct CUDA path".into());
                }
                e.ggml = true;
            }
        }
        Engine::admit_helpers(&mut engines, &p.helpers)?;
        let bf16_embedding = file.tensor_shape("token_embd.weight")?.0 == DType::BF16;
        let mut embeddings = None;
        for t in &shapes {
            lifetime::boundary()?;
            if p.target_head && t.name == "output.weight" {
                let (owner, full) = lent.first_mut().ok_or("no target matrix to share")?;
                let part = Shape {
                    n: t.n >> u32::from(p.split_head),
                    ..*t
                };
                let m = engines[0].borrow(owner, full, &part)?;
                layer.matrices.insert(t.name, m);
                continue;
            }
            let name = draft_weights::name(f, t.name);
            if t.linear && t.m == 512 {
                if let Some(resident) = &mut layer.resident {
                    // Keep a view of the authenticated file. The target's
                    // pager and ordered combine also serve MTP proposals.
                    resident.add(&mut engines[0], file, &name, t)?;
                    continue;
                }
            }
            let w = file.load_tensor(&name, max_tensor)?;
            let (kind, rows) = device_rows(&w)?;
            if t.m == 512 {
                if let Some(split) = &mut layer.split {
                    split.upload(&mut engines, t, kind, &rows)?;
                    continue;
                }
            }
            if t.linear {
                if let Some(q) = &mut layer.parallel {
                    if let Some(m) = q.upload(&mut engines, t, kind, &rows)? {
                        layer.matrices.insert(t.name, m);
                        continue;
                    }
                }
            }
            let ctx = &mut engines[0];
            if !t.linear {
                ctx.gpu.write(
                    ctx.arena,
                    4 * layer.vectors[t.name] as usize,
                    raw(&w.floats()?),
                )?;
            } else if t.name == "token_embd.weight" {
                let data = w.encoded();
                let b = if p.host_embeddings {
                    eprintln!("draft_embeddings,host_bytes,{}", data.len());
                    ctx.gpu
                        .host_buffer(data.len())?
                        .ok_or("this device has no page-locked buffers")?
                } else {
                    ctx.gpu.alloc_weight(data.len())?
                };
                // Embeddings are addressed by token, never by MMA tile.
                for (i, chunk) in data.chunks(16 << 20).enumerate() {
                    ctx.gpu.write(b, i * (16 << 20), chunk)?;
                }
                embeddings = Some(b);
            } else {
                let m = ctx.upload(t, kind, &rows, None)?;
                layer.matrices.insert(t.name, m);
            }
        }
        let mut ctx = engines.remove(0);
        let rough = match rough {
            None if inside && RoughHead::supported(&ctx) => {
                let head = file.draft_head(VOCAB as usize, config.width)?;
                Some(rough_head::words(&head)?)
            }
            rough => rough,
        };
        if lent.len() != usize::from(p.target_head) + usize::from(p.split_head) {
            return Err("the target's output matrix has other parts".into());
        }
        let full = &layer.matrices["output.weight"];
        let mut far = None;
        let rough = match (rough, lent.pop().filter(|_| p.split_head)) {
            (Some(w), Some((other, upper))) => {
                let (low, high) = w.split_at(w.len() / 2);
                let near = RoughHead::new(&mut ctx, full, low, 0)?;
                let high = RoughHead::new(other, upper, high, full.n)?;
                far = Some(rough_head::Far::new(&mut ctx, other, upper, high)?);
                Some(near)
            }
            (Some(w), None) => Some(RoughHead::new(&mut ctx, full, &w, 0)?),
            (None, _) => None,
        };
        eprintln!(
            "draft_output,{},{}",
            if p.target_head { "target" } else { "own" },
            if rough.is_some() {
                "2-bit first"
            } else {
                "full"
            }
        );
        for h in &mut engines {
            h.gpu.finish()?;
        }
        ctx.gpu
            .write(ctx.arena, carry as usize * 4, &vec![0; config.width * 4])?;
        ctx.gpu.finish()?;
        eprintln!("native_draft,block,{},device_bytes,{bytes}", layer.block.id);
        if p.prompt_rows > ROWS {
            eprintln!("draft_prefill,rows,{},frame,{ROWS}", p.prompt_rows);
        }
        Ok(Self {
            device_bytes: bytes,
            proposal: None,
            fork_native_q8: p.fork_native_q8,
            commit_limit: p.prompt_rows,
            prompt_rows: p.prompt_rows,
            state_digest: p.state_digest,
            ctx,
            helpers: engines,
            layer,
            config,
            pos: 0,
            bf16_embedding,
            // CUDA reads the mapped address with the ordinary kernel.
            pair: if p.host_embeddings
                && bf16_embedding
                && width == FAR_WIDTH
                && p.device.backend == "hip"
            {
                "draft_far"
            } else {
                "draft_pair"
            },
            embeddings: embeddings.ok_or("missing embedding")?,
            tokens,
            carry,
            hidden,
            totals,
            logits,
            rough,
            far,
        })
    }
    /// The last confirmed hidden state is the only thing that later rows
    /// overwrite. The draft's K/V rows are addressed by absolute position.
    fn save(&mut self) -> Result<Vec<u8>> {
        self.read(self.carry, self.config.width as u32)
    }
    /// Continue at `pos`, or start anew at zero. Wide commits are allowed
    /// again until the next proposal.
    fn restore(&mut self, pos: u32, carry: &[u8]) -> Result<()> {
        if carry.len() != self.config.width * 4 {
            return Err("saved draft state of another plan".into());
        }
        self.ctx.settle()?;
        for h in &mut self.helpers {
            h.settle()?;
        }
        self.write(self.carry, carry)?;
        (self.pos, self.proposal, self.commit_limit) = (pos, None, self.prompt_rows);
        Ok(())
    }
    /// The K/V rows of confirmed positions, between answers only.
    fn rows(&self, at: usize, rows: usize) -> Result<[(usize, usize); 3]> {
        if at + rows > self.ctx.s.capacity as usize {
            return Err("draft rows outside the context".into());
        }
        Ok(checkpoint::cached(self.layer.persistent, at, rows))
    }
    fn read_rows(&mut self, at: usize, rows: usize) -> Result<Private<u8>> {
        let ranges = self.rows(at, rows)?;
        self.ctx.settle()?;
        self.ctx.read_ranges(&ranges)
    }
    fn write_rows(&mut self, at: usize, rows: usize, data: &[u8]) -> Result<()> {
        let ranges = self.rows(at, rows)?;
        self.ctx.settle()?;
        self.ctx.write_ranges(&ranges, data)
    }
    fn write(&mut self, offset: u32, data: &[u8]) -> Result<()> {
        self.ctx
            .gpu
            .write(self.ctx.arena, offset as usize * 4, data)
    }
    fn read(&mut self, offset: u32, words: u32) -> Result<Vec<u8>> {
        if words == 0 {
            return Ok(Vec::new());
        }
        let mut data = vec![0; words as usize * 4];
        self.ctx
            .gpu
            .read(self.ctx.arena, offset as usize * 4, &mut data)?;
        Ok(data)
    }
    // The fork's native-q8 option changes just the input projection and
    // vocabulary head. Keep GGML's middle operators and their rounding.
    fn projection(&mut self, f: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        let previous = self.ctx.ggml;
        if self.fork_native_q8 {
            self.ctx.ggml = false;
        }
        let result = f(self);
        self.ctx.ggml = previous;
        result
    }

    fn pair(&mut self, rows: u32, carry: u32) -> Result<()> {
        let s = self.ctx.s;
        let v = &self.layer.vectors;
        self.ctx.launch(
            self.pair,
            rows * 2,
            256,
            self.embeddings,
            &[
                self.tokens,
                carry,
                v["nextn.enorm.weight"],
                v["nextn.hnorm.weight"],
                s.residual,
                self.config.width as u32,
                u32::from(self.bf16_embedding),
            ],
        )?;
        self.ctx.linear(
            &self.layer,
            "nextn.eh_proj.weight",
            s.residual,
            s.more,
            rows,
        )
    }
    fn input(&mut self, rows: u32, carry: u32) -> Result<()> {
        self.projection(|session| session.pair(rows, carry))?;
        let l = &self.layer;
        let v = &l.vectors;
        let ctx = &mut self.ctx;
        let s = ctx.s;
        let e = self.config.width as u32;
        ctx.op(
            "draft_norm",
            rows,
            &[s.more, 0, 0, v["attn_norm.weight"], s.x, e, 0, 0],
        )?;
        Ok(())
    }

    fn step(&mut self, rows: u32, pos: u32, carry: u32, out: u32) -> Result<()> {
        self.input(rows, carry)?;
        let l = &self.layer;
        let v = &l.vectors;
        let ctx = &mut self.ctx;
        let s = ctx.s;
        let e = self.config.width as u32;
        let mut flash_route = s.q;
        if let Some(&norm) = v.get("ffn_pre_exp_norm.weight") {
            ctx.op("draft_norm", rows, &[s.more, 0, 0, norm, s.q, e, 0, 0])?;
            flash_route = 0;
        }
        // Nano routes from the pre-attention projection. Flash must wait
        // for the post-attention residual, then overlaps the shared branch.
        let mut pending = None;
        if let Some(split) = &l.split {
            if flash_route == 0 {
                ctx.route_experts(l, &self.config, rows)?;
                pending =
                    Some(split.submit(ctx, &mut self.helpers, rows, self.config.latent as u32)?);
            }
        }
        ctx.attention(l, &self.config, pos, rows, &mut self.helpers)?;
        ctx.op(
            "draft_norm",
            rows,
            &[
                s.more,
                s.out,
                s.residual,
                v["ffn_norm.weight"],
                s.f,
                e,
                1,
                flash_route,
            ],
        )?;
        if let Some(split) = &l.split {
            if flash_route != 0 {
                ctx.route_experts(l, &self.config, rows)?;
                pending =
                    Some(split.submit(ctx, &mut self.helpers, rows, self.config.latent as u32)?);
            }
        }
        ctx.feed_forward(l, &self.config, rows, &mut self.helpers, pending, false)?;
        ctx.op(
            "draft_norm",
            rows,
            &[
                s.residual,
                s.y,
                s.more,
                v["nextn.shared_head_norm.weight"],
                out,
                e,
                2,
                0,
            ],
        )
    }
    fn head(&mut self, rows: u32, input: u32, dst: u32, other: Option<&mut Engine>) -> Result<()> {
        if let (1, Some(r)) = (rows, &self.rough) {
            let m = &self.layer.matrices["output.weight"];
            if let Some(far) = &self.far {
                let other = other.ok_or("the second half of the output matrix is missing")?;
                let at = [input, self.logits, dst, self.tokens];
                return far.pick(&mut self.ctx, other, r, m, at);
            }
            return r.pick(&mut self.ctx, m, input, self.logits, dst, self.tokens);
        }
        if self.far.is_some() {
            return Err("a split output matrix scores single rows".into());
        }
        let tmp = self.ctx.s.hidden;
        self.ctx
            .linear(&self.layer, "output.weight", input, self.logits, rows)?;
        self.ctx.op(
            "draft_pick",
            rows * 256,
            &[self.logits, tmp, 0, self.tokens],
        )?;
        self.ctx.op("draft_pick", rows, &[tmp, dst, 1, self.tokens])
    }
    fn round(&mut self, r: &Round) -> Result<Value> {
        self.round_with(r, None)
    }
    fn round_with(&mut self, r: &Round, mut other: Option<&mut Engine>) -> Result<Value> {
        let (pos, limit) = r.advance(
            self.pos,
            self.config.width,
            self.ctx.s.capacity,
            self.commit_limit,
        )?;
        if self.ctx.ggml && pos + r.depth > 2048 {
            return Err("GGML qualification does not cover sparse draft attention".into());
        }
        let rows = r.tokens.len() as u32;
        let width = self.config.width as u32;
        let start = Instant::now();
        self.write(
            self.tokens,
            &r.tokens
                .iter()
                .flat_map(|t| t.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        // The last confirmed carry from the previous round occupies row zero.
        // For p=0 it was initialized to zero. State p belongs to token p+1.
        self.write(self.carry + width, raw(&r.states))?;
        if self.ctx.ggml && !self.fork_native_q8 {
            // The GGML trace oracle captures every intermediate tensor.
            self.step(rows, self.pos, self.carry, self.hidden)?;
        } else {
            self.input(rows, self.carry)?;
            self.ctx
                .commit_attention(&self.layer, &self.config, self.pos, rows)?;
        }
        self.write(
            self.carry,
            raw(&r.states[r.states.len() - self.config.width..]),
        )?;
        self.write(self.tokens, &r.pending.to_le_bytes())?;
        let mut src = self.carry;
        for i in 0..r.depth {
            lifetime::boundary()?;
            let output = self.hidden + i * width;
            self.step(1, pos + i, src, output)?;
            let other = other.as_deref_mut();
            self.projection(|session| session.head(1, output, session.totals + i * 3, other))?;
            src = output;
        }
        self.ctx.gpu.finish()?;
        let timing = start.elapsed().as_nanos();
        let choices = self.read(self.totals, r.depth * 3)?;
        let (tokens, gaps): (Vec<_>, Vec<_>) = choices
            .chunks_exact(12)
            .map(choice)
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        let states = self.read(self.hidden, r.depth * width)?;
        if !finite(&states) {
            return Err("nonfinite MTP hidden state".into());
        }
        let mut hash = Sha256::new();
        hash.update(choices);
        hash.update(&states);
        self.proposal = Some(Proposal {
            pending: r.pending,
            tokens: tokens.clone(),
        });
        self.pos = pos; // discard the whole speculative suffix, including pending
        self.commit_limit = limit;
        let mut result = json!({"position":pos,"tokens":tokens,"gaps":gaps,"sha256":format!("{:x}",hash.finalize()),"timing_ns":timing});
        // The fork native-Q8 picker exposes integer decisions only, so its
        // hidden states can be compared independently of the score bits.
        if self.state_digest {
            result["stateSha256"] = json!(format!("{:x}", Sha256::digest(&states)));
        }
        Ok(result)
    }
}
fn finite(bytes: &[u8]) -> bool {
    bytes
        .chunks_exact(4)
        .all(|v| f32::from_le_bytes(v.try_into().unwrap()).is_finite())
}
fn output(path: &Path, data: &[u8]) -> Result<()> {
    File::create_new(path)
        .and_then(|mut f| f.write_all(data))
        .map_err(|_| "cannot create draft output".into())
}
enum Active {
    Mtp(Box<Session>),
    Dflash(Box<dflash::Session>),
}
impl Active {
    fn open(family: Family, p: &Plan) -> Result<Self> {
        let active = if p.strategy == Strategy::Dflash2 {
            Self::Dflash(Box::new(dflash::Session::open(
                p,
                p.dflash2.as_ref().ok_or("missing DFlash2 configuration")?,
            )?))
        } else {
            Self::Mtp(Box::new(Session::open(family, p)?))
        };
        eprintln!(
            "draft_selected,{:?},features,{}",
            p.strategy,
            p.width(family)
        );
        Ok(active)
    }
    fn round(&mut self, r: &Round) -> Result<Value> {
        lifetime::boundary()?;
        match self {
            Self::Mtp(s) => s.round(r),
            Self::Dflash(s) => s.round(r),
        }
    }
    fn cursor(&self) -> (u32, u32, Option<&Proposal>) {
        match self {
            Self::Mtp(s) => (s.pos, s.commit_limit, s.proposal.as_ref()),
            Self::Dflash(s) => (s.pos, s.limit, s.proposal.as_ref()),
        }
    }
}

pub(crate) fn run(path: &Path, out: &Path) -> Result<()> {
    let (family, p) = plan(path)?;
    if p.rounds.is_empty() {
        return Err("no draft rounds".into());
    }
    let width = p.width(family);
    p.rounds
        .iter()
        .try_fold((0, p.prompt_rows), |(pos, limit), r| {
            r.advance(pos, width, p.capacity, limit)
        })?;
    let mut session = Active::open(family, &p)?;
    let rounds = p
        .rounds
        .iter()
        .map(|r| session.round(r))
        .collect::<Result<Vec<_>>>()?;
    output(out, json!({"rounds":rounds}).to_string().as_bytes())
}

// Long-lived local sidecar. Abort the session on any fault. No speculative
// token is accepted without the caller's next confirmed target batch.
pub(crate) fn serve(path: &Path) -> Result<()> {
    let (family, p) = plan(path)?;
    if !p.rounds.is_empty() {
        return Err("streamed plan cannot include rounds".into());
    }
    let mut session = Active::open(family, &p)?;
    #[cfg(unix)]
    let (mut input, mut out) = draft_pipe::open().map_err(|_| "cannot open draft pipes")?;
    #[cfg(not(unix))]
    let (mut input, mut out) = (std::io::stdin().lock(), std::io::stdout().lock());
    loop {
        lifetime::boundary()?;
        let mut line = Vec::new();
        let (position, limit, proposal) = session.cursor();
        let limit = request_limit(limit, p.width(family));
        let n = Read::by_ref(&mut input)
            .take(limit)
            .read_until(b'\n', &mut line)
            .map_err(|_| "read draft round")?;
        if n == 0 {
            return Ok(());
        }
        if n as u64 == limit {
            return Err("oversized draft request".into());
        }
        let request = serde_json::from_slice(&line).map_err(|_| "invalid draft request")?;
        let result = match request {
            Request::Confirm(r) => session.round(&r)?,
            Request::Verify(v) => {
                let proposed = proposal.ok_or("missing previous draft")?;
                let (next, emitted) = v.accept(position, p.width(family), p.capacity, proposed)?;
                match &mut session {
                    Active::Mtp(s) => s.commit_limit = ROWS,
                    Active::Dflash(s) => s.limit = ROWS,
                }
                let mut result = session.round(&next)?;
                result["emitted"] = json!(emitted);
                result
            }
        };
        lifetime::boundary()?;
        writeln!(out, "{result}")
            .and_then(|()| out.flush())
            .map_err(|_| "draft stream closed")?;
    }
}

// Qualification only. Independent dense inputs exercise the fork's two
// native draft boundaries without requiring its GGML model or logits path.
#[cfg(feature = "qualification")]
pub(crate) fn check(path: &Path, input: &Path, out: &Path, repeats: &str) -> Result<()> {
    let (family, p) = plan(path)?;
    if p.strategy != Strategy::Mtp {
        return Err("draft-check is MTP-only".into());
    }
    if p.prompt_rows != ROWS {
        return Err(
            "draft-check qualifies projections up to 16 rows, unset MOENET_COORDINATOR_ROWS".into(),
        );
    }
    let repeats = repeats
        .parse::<u32>()
        .ok()
        .filter(|r| (1..=100000).contains(r))
        .ok_or("invalid repeat count")?;
    if !p.rounds.is_empty() {
        return Err("qualification plan must omit rounds".into());
    }
    let width = family.config().width as u32;
    let size = 4 * (1 + 2 * width) as usize;
    let mut bytes = Vec::new();
    File::open(input)
        .and_then(|f| {
            f.take((size * ROWS as usize + 1) as u64)
                .read_to_end(&mut bytes)
        })
        .map_err(|_| "cannot read check input")?;
    let n = bytes.len() / size;
    if !(1..=ROWS as usize).contains(&n) || n * size != bytes.len() {
        return Err("invalid check batch".into());
    }
    let rows = n as u32;
    let (ids, data) = bytes.split_at(n * 4);
    if ids
        .chunks_exact(4)
        .any(|v| u32::from_le_bytes(v.try_into().unwrap()) >= VOCAB)
        || !finite(data)
    {
        return Err("invalid check values".into());
    }
    let (carry, hidden) = data.split_at(data.len() / 2);
    let mut s = Session::open(family, &p)?;
    s.write(s.tokens, ids)?;
    s.write(s.carry, carry)?;
    s.write(s.hidden, hidden)?;
    for name in ["input", "head"] {
        let launch = |s: &mut Session| {
            lifetime::boundary()?;
            if name == "input" {
                s.pair(rows, s.carry)
            } else {
                s.head(rows, s.hidden, s.totals, None)
            }
        };
        for _ in 0..8 {
            launch(&mut s)?;
        }
        s.ctx.gpu.finish()?;
        let start = Instant::now();
        for _ in 0..repeats {
            launch(&mut s)?;
        }
        s.ctx.gpu.finish()?;
        let wall = start.elapsed().as_secs_f64() * 1e6 / f64::from(repeats);
        println!("draft_check,{name},repeats={repeats},wall_us={wall:.6}");
    }
    let mut result = s.read(s.ctx.s.residual, rows * 2 * width)?;
    result.extend(s.read(s.ctx.s.more, rows * width)?);
    result.extend(s.read(s.logits, rows * VOCAB)?);
    for record in s.read(s.totals, rows * 3)?.chunks_exact(12) {
        let (token, gap) = choice(record)?;
        result.extend(token.to_le_bytes());
        result.extend(gap.to_le_bytes());
    }
    output(out, &result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_width_requires_nano_frames_and_explicit_depth() {
        for family in [Family::Nano, Family::Flash] {
            assert_eq!(prompt_rows(family, None, None, false), Ok(ROWS));
            assert_eq!(prompt_rows(family, Some(16), None, true), Ok(ROWS));
            for depth in [0, moenet_reference::prefill::MAX_DEPTH + 1, u32::MAX] {
                assert!(prompt_rows(family, Some(depth), None, false).is_err());
            }
        }
        for setting in ["", "0", "16", "32", " 64", "064", "512", "auto"] {
            assert!(prompt_rows(Family::Nano, Some(16), Some(setting), false).is_err());
        }
        for n in [64, 128, 256] {
            let depth = n / ROWS;
            let text = n.to_string();
            let setting = Some(text.as_str());
            assert_eq!(
                prompt_rows(Family::Nano, Some(depth), setting, false),
                Ok(n)
            );
            assert!(prompt_rows(Family::Nano, None, setting, false).is_err());
            assert!(prompt_rows(Family::Nano, Some(depth - 1), setting, false).is_err());
            assert!(prompt_rows(Family::Nano, Some(depth), setting, true).is_err());
            assert!(prompt_rows(Family::Flash, Some(depth), setting, false).is_err());
            assert!(request_limit(n, 3072) > u64::from(n) * 3072 * 24);
        }
        assert_eq!(request_limit(ROWS, 3072), 4 << 20);
    }

    #[test]
    fn dflash_precedes_mtp_only_for_compatible_targets() {
        for available in [false, true] {
            for family in [Family::Nano, Family::Flash] {
                let compatible = family == Family::Nano && available;
                assert_eq!(primary(family, Strategy::Auto, available), Ok(compatible));
                assert_eq!(primary(family, Strategy::Mtp, available), Ok(false));
                assert_eq!(
                    primary(family, Strategy::Dflash2, available).is_ok(),
                    compatible
                );
            }
        }
        let mut p: Plan = serde_json::from_value(json!({
            "family":"nano","checkpoint":"mtp",
            "dflash2":{"checkpoint":"dflash","target":[]},
            "device":{"backend":"intel","product":"Arc","index":0,"budget_mib":4000}
        }))
        .unwrap();
        p.select(Family::Nano).unwrap();
        assert_eq!(p.strategy, Strategy::Dflash2);
        assert_eq!(p.device.path(), "auto");
        assert_eq!(p.width(Family::Nano), 15360);
        p.ggml = true;
        assert!(p.select(Family::Nano).is_err());
        (p.dflash2, p.strategy) = (None, Strategy::Mtp);
        p.select(Family::Nano).unwrap();
        assert_eq!(p.device.path(), "direct");
    }

    #[test]
    fn paged_draft_rejects_helpers_and_diagnostic_or_embedded_profiles() {
        let profile = json!({
            "family":"nano","checkpoint":"mtp","expert_slots":1,
            "device":{"backend":"cuda","product":"test","index":0,"budget_mib":4096}
        });
        let plan = || serde_json::from_value::<Plan>(profile.clone()).unwrap();
        let mut p = plan();
        p.select(Family::Nano).unwrap();
        assert_eq!(p.strategy, Strategy::Mtp);
        for option in ["ggml", "fork_native_q8"] {
            let mut v = profile.clone();
            v[option] = json!(true);
            let mut p: Plan = serde_json::from_value(v).unwrap();
            assert!(p.select(Family::Nano).is_err());
        }
        let mut p = plan();
        p.inside = true;
        assert!(p.select(Family::Nano).is_err());
        let mut p = plan();
        p.helpers.push(
            serde_json::from_value(json!({
                "device":{"backend":"cuda","product":"test","index":1,"budget_mib":4096},
                "blocks":{"40":[19]}
            }))
            .unwrap(),
        );
        assert!(p.select(Family::Nano).is_err());
    }

    #[test]
    fn masked_frame_verification_retains_only_confirmed_features() {
        let width = dflash::FEATURES;
        let ids: Vec<_> = (0..15).collect();
        let proposal = Proposal {
            pending: 88,
            tokens: ids.clone(),
        };
        for matched in 0..=15 {
            let mut target = ids.clone();
            target.push(99);
            target[matched] = 999;
            let v = Verification {
                position: 80,
                target,
                states: vec![1.; 16 * width],
                depth: 15,
            };
            let (next, emitted) = v.accept(80, width, 4096, &proposal).unwrap();
            assert_eq!(next.states.len(), (matched + 1) * width);
            assert_eq!(next.tokens[1..], ids[..matched]);
            assert_eq!(next.pending, 999);
            assert_eq!(emitted[matched], 999);
        }
        assert!(moenet_reference::verified_rows(&ids, &[1]).is_none());
        assert!(moenet_reference::verified_block(&[1; 16], &[1]).is_none());
        let mut r = Round {
            tokens: vec![1],
            states: vec![1.; width],
            pending: 0,
            depth: 15,
        };
        assert_eq!(r.end(4079, width, 4096), Ok(4080));
        assert!(r.end(4080, width, 4096).is_err());
        r.depth = 16;
        assert!(r.end(0, width, 4096).is_err());
        r.depth = 0;
        assert_eq!(r.end(4095, width, 4096), Ok(4096));
        r.states.truncate(3072);
        assert!(r.end(0, width, 4096).is_err());
    }

    #[test]
    fn initial_prompt_commits_close_on_first_proposal() {
        for limit in [64u32, 128, 256, 512] {
            for n in [1, 16, 17, limit - 1, limit, limit + 1] {
                let mut r = Round {
                    tokens: vec![42; n as usize],
                    states: vec![0.5; n as usize * 4],
                    pending: 17,
                    depth: 0,
                };
                let first = r.advance(0, 4, 4096, limit);
                if n > limit {
                    assert!(first.is_err());
                    continue;
                }
                assert_eq!(first, Ok((n, limit)));
                r.depth = 7;
                let (pos, reduced) = r.advance(n, 4, 4096, limit).unwrap();
                assert_eq!((pos, reduced), (2 * n, ROWS));
                assert_eq!(r.advance(4096 - n - 7, 4, 4096, limit), Ok((4089, ROWS)));
                assert!(r.advance(4096 - n - 6, 4, 4096, limit).is_err());
                assert!(r.advance(u32::MAX, 4, 4096, limit).is_err());
                r.depth = 0;
                assert_eq!(r.advance(pos, 4, 4096, reduced).is_ok(), n <= ROWS);
                *r.states.last_mut().unwrap() = f32::NAN;
                assert!(r.advance(0, 4, 4096, limit).is_err());
            }
        }
    }

    // Keep the synthetic input invariant under repartitioning. At position
    // 2048 the sparse indexer becomes live. The final 19 confirmed tokens
    // also exercise a partial tile and the subsequent proposal rollback.
    fn fixture_round(begin: u32, end: u32, depth: u32) -> Round {
        let token = |i: u32| (177 * i + 41) % VOCAB;
        Round {
            tokens: (begin..end).map(token).collect(),
            states: (begin * 3072..end * 3072)
                .map(|k| (((k * 17 + 23) % 2039) as f32 - 1019.0) / 512.0)
                .collect(),
            pending: token(end),
            depth,
        }
    }

    #[test]
    fn wide_fixture_preserves_token_and_state_boundaries() {
        let total = 512 + 19;
        let full = fixture_round(0, total, 7);
        for n in [16u32, 64, 128, 256, 512] {
            let mut pos = 0;
            while pos < total {
                let end = total.min(pos + n);
                let r = fixture_round(pos, end, if end == total { 7 } else { 0 });
                assert_eq!(r.tokens, full.tokens[pos as usize..end as usize]);
                assert_eq!(
                    r.states,
                    full.states[pos as usize * 3072..end as usize * 3072]
                );
                assert_eq!(r.advance(pos, 3072, 4096, n).unwrap().0, end);
                pos = end;
            }
        }
    }

    #[test]
    #[ignore = "requires an idle native GPU and MOENET_DRAFT_FIXTURE with a Nano direct.plan.json"]
    fn wide_draft_matches_frames() -> Result<()> {
        let root =
            PathBuf::from(std::env::var_os("MOENET_DRAFT_FIXTURE").ok_or("missing fixture")?);
        let (family, mut p) = plan(&root.join("direct.plan.json"))?;
        if family != Family::Nano || p.ggml || p.prompt_rows != ROWS {
            return Err("use a native Nano fixture with MOENET_COORDINATOR_ROWS unset".into());
        }
        p.state_digest = true;
        let mut control = None;
        for n in [16u32, 64, 128, 256] {
            let setting = (n > ROWS).then(|| n.to_string());
            p.pipeline = Some(n / ROWS);
            p.prompt_rows = prompt_rows(family, p.pipeline, setting.as_deref(), false)?;
            let mut session = Session::open(family, &p)?;
            let mut times = 0u64;
            let mut result = Vec::new();
            let mut begin = 0;
            while begin < 2070 {
                let end = if begin == 2067 {
                    2070
                } else {
                    (begin + n).min(2067)
                };
                let depth = match end {
                    2067 => 7,
                    2070 => 3,
                    _ => 0,
                };
                let r = fixture_round(begin, end, depth);
                let mut record = session.round(&r)?;
                assert_eq!(record["position"], end);
                times += record["timing_ns"].as_u64().unwrap();
                if depth != 0 {
                    record.as_object_mut().unwrap().remove("timing_ns");
                    assert!(record["stateSha256"].is_string());
                    result.push(record);
                }
                begin = end;
            }
            eprintln!(
                "wide_draft,rows,{n},committed,2070,proposals,10,round_ns,{times},results,{}",
                json!(result)
            );
            if let Some(expected) = &control {
                assert_eq!(&result, expected, "{n}-row draft differs from 16-row mode");
            } else {
                control = Some(result);
            }
        }
        Ok(())
    }

    // This test alone opens two contexts on the same physical GPU. The
    // production loader still requires distinct, bound PCI addresses.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a pinned CUDA draft plan and its unsplit result"]
    fn split_draft_matches_unsplit() -> Result<()> {
        let root =
            PathBuf::from(std::env::var_os("MOENET_DRAFT_FIXTURE").ok_or("missing fixture")?);
        let (family, mut p) = plan(&root.join("direct.plan.json"))?;
        if !p.helpers.is_empty() || p.device.backend != "cuda" {
            return Err("expected CUDA direct fixture".into());
        }
        let expected: Value = serde_json::from_reader(
            File::open(root.join("direct.result.json")).map_err(|_| "expected results")?,
        )
        .map_err(|_| "bad result")?;
        let helper=serde_json::from_value(json!({
            "device":{"backend":"cuda","product":p.device.product,"pci":p.device.pci,"index":p.device.index,"path":"matrix","budget_mib":6144},
            "transfer":"auto","tensor_parallel":true,"blocks":{(family.blocks().to_string()):(1..512).step_by(2).collect::<Vec<_>>()}
        })).map_err(|e|e.to_string())?;
        p.helpers.push(helper);
        p.device.path = Some("matrix".into());
        let mut file = draft_weights::open(family, &p.checkpoint)?;
        let mut s = Session::load(family, &p, &mut file, |card, layout, multi, _| {
            assert!(multi);
            Engine::open(card, layout, true, &mut BTreeSet::new())
        })?;
        for (i, r) in p.rounds.iter().enumerate() {
            let result = s.round(r)?;
            for key in ["tokens", "gaps", "position", "sha256"] {
                assert_eq!(result[key], expected["rounds"][i][key], "{i} {key}");
            }
        }
        assert!(s.helpers[0].dispatches > 0);
        Ok(())
    }
    #[test]
    fn target_correction_replaces_every_rejected_suffix() {
        let proposal = Proposal {
            pending: 9,
            tokens: (10..17).collect(),
        };
        for width in [3072, 5632] {
            for submitted in 0..=7 {
                for matched in 0..=submitted {
                    let mut target = proposal.tokens[..submitted].to_vec();
                    target.push(99);
                    target[matched] = 42;
                    let states = (0..width * (submitted + 1))
                        .map(|i| i as f32)
                        .collect::<Vec<_>>();
                    let verify = Verification {
                        position: 20,
                        target: target.clone(),
                        states: states.clone(),
                        depth: 1,
                    };
                    let (confirmed, emitted) = verify.accept(20, width, 4096, &proposal).unwrap();
                    assert_eq!(emitted, target[..=matched]);
                    assert_eq!(confirmed.pending, 42);
                    assert_eq!(confirmed.tokens[0], 9);
                    assert_eq!(confirmed.tokens[1..], proposal.tokens[..matched]);
                    assert_eq!(confirmed.states, states[..(matched + 1) * width]);
                }
            }
        }
        for (position, n) in [(99, 1), (20, 0), (20, 9)] {
            let verify = Verification {
                position,
                target: vec![1; n],
                states: vec![0.; n * 4],
                depth: 1,
            };
            assert!(verify.accept(20, 4, 4096, &proposal).is_err());
        }
    }

    #[test]
    fn top_two_keeps_ties_and_fork_rounding() {
        let result = |id: u32, x: f32, y: f32| {
            choice(&[id.to_le_bytes(), x.to_le_bytes(), y.to_le_bytes()].concat())
        };
        assert_eq!(result(0, 2., 2.), Ok((0, 0)));
        assert_eq!(result(262143, 0.0625, 0.), Ok((262143, 63)));
        assert_eq!(result(5, 250., 1.), Ok((5, 100000)));
        assert!(result(VOCAB, 1., 0.).is_err());
        assert!(result(4, f32::NAN, 1.).is_err());
        assert!(result(1, 0., 1.).is_err());
    }
    #[test]
    fn reject_missing_nonfinite_or_out_of_window_states() {
        let mut r = Round {
            tokens: vec![2, 10],
            states: vec![1.; 8],
            pending: 0,
            depth: 7,
        };
        assert_eq!(r.end(4087, 4, 4096), Ok(4089));
        assert!(r.end(4088, 4, 4096).is_err());
        r.depth = 0;
        assert_eq!(r.end(4094, 4, 4096), Ok(4096));
        r.pending = VOCAB;
        assert!(r.end(0, 4, 4096).is_err());
        r.pending = 3;
        r.states[7] = f32::INFINITY;
        assert!(r.end(0, 4, 4096).is_err());
        r.states.pop();
        assert!(r.end(0, 4, 4096).is_err());
    }
}
