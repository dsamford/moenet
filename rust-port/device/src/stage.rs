//! Device memory is persistent across all tiles, rewinds and replays.
//! Unsplit stages keep residuals on device. Optional expert paging also
//! exchanges route IDs and uploads the encoded weights of cache misses.
use crate::{
    device_bounds::{bank_chunk, draft_tile, history, reserve, DraftTile},
    driver::Gpu,
    lifetime,
};
use moenet_reference::Shape;
use moenet_reference::{
    binding::Pci,
    gguf::Gguf,
    load::{self, Limits},
    weights::{DType, Weight},
    Block, Config, Family, Ffn, MixerKind, Result, Window,
};
use serde::Deserialize;
#[path = "../../attention_bounds.rs"]
mod attention_bounds;
#[path = "beside.rs"]
mod beside;
#[path = "border.rs"]
mod border;
pub(crate) use border::Borders;
use moenet_reference::border::Message;
#[path = "checkpoint.rs"]
pub(crate) mod checkpoint;
#[path = "draft.rs"]
pub(crate) mod draft;
#[path = "draft_weights.rs"]
mod draft_weights;
#[path = "../../exchange_bounds.rs"]
mod exchange_bounds;
#[path = "expert_plan.rs"]
pub(crate) mod expert_plan;
#[path = "expert_store.rs"]
mod expert_store;
#[path = "fold.rs"]
mod fold;
#[path = "gate.rs"]
mod gate;
#[path = "generate.rs"]
pub(crate) mod generate;
#[path = "halves.rs"]
mod halves;
#[path = "operators.rs"]
pub(crate) mod operators;
#[path = "remote_wire.rs"]
pub(crate) mod remote_wire;
#[path = "resident.rs"]
mod resident;
#[path = "serve.rs"]
pub(crate) mod serve;
#[path = "side_by_side.rs"]
mod side_by_side;
#[path = "split.rs"]
mod split;
#[path = "timing.rs"]
pub(crate) mod timing;
#[cfg_attr(not(all(feature = "cuda", windows)), allow(dead_code))]
#[allow(clippy::manual_is_multiple_of, clippy::manual_div_ceil)]
#[path = "../../upload_bounds.rs"]
mod upload_bounds;
use split::Split;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

/// Free device bytes that no budget may claim.
const HEADROOM: u64 = 2 << 30;
/// What the HIP runtime takes on a card beyond the bytes of the plan, from
/// before the target opens until the draft beside it has opened. Measured on
/// an R9700: 155 MB for the first engine, 4 MB for each further one, and 4 to
/// 8 MB per block, so about 300 MB for 20 blocks of an IQ8R file. Other
/// drivers have not been measured.
const HIP_RUNTIME: u64 = 384 << 20;
/// What the HIP runtime takes beside a plan for each block, as it rounds every
/// allocation up. Measured on one R9700 with 9, 15 and 21 blocks: 4.9 MiB with
/// the matrix kernels, and with the kernels of older cards, which keep more
/// tensors apart, 9.6 MiB.
const HIP_BLOCK: u64 = 5 << 20;
const HIP_BLOCK_DOT: u64 = 10 << 20;
/// The unit of large allocations.
const HIP_UNIT: u64 = 2 << 20;
/// Refuse before loading what could only fail after it. `rest` is what the
/// stage still has to put on the card, with everything its owner loads later.
fn admit_load(free: u64, rest: u64, runtime: u64) -> Result<()> {
    let need = rest.saturating_add(runtime).saturating_add(HEADROOM);
    if need > free {
        let short = (need - free).div_ceil(1 << 20);
        return Err(format!(
            "the plan needs {short} MiB more free memory on the card, with {} MiB for the HIP runtime and 2048 MiB that stay free",
            runtime >> 20
        ));
    }
    Ok(())
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Card {
    backend: String,
    index: usize,
    product: String,
    pci: Option<String>,
    budget_mib: u64,
    path: Option<String>,
}
impl Card {
    /// Without a setting, the fastest verified kernels for the card.
    fn path(&self) -> &str {
        self.path.as_deref().unwrap_or("auto")
    }
    fn budget(&self) -> Result<u64> {
        self.budget_mib
            .checked_mul(1 << 20)
            .filter(|x| *x > 0)
            .ok_or("invalid device budget".into())
    }
    fn open(&self, multi: bool, seen: &mut BTreeSet<Pci>) -> Result<Gpu> {
        let gpu = Gpu::open(&self.backend, self.index)?;
        self.check(&gpu, multi, seen)?;
        Ok(gpu)
    }
    fn same(&self, other: &Self) -> bool {
        self.backend == other.backend && self.index == other.index
    }
    /// A draft opens after the target has loaded, and its whole budget must
    /// still be free then. `target` lists the bytes on every card of the
    /// target, helpers included. `room` is what a budget may use before.
    fn admit_beside<'a>(
        &self,
        target: impl IntoIterator<Item = (&'a Card, u64)>,
        room: u64,
    ) -> Result<()> {
        let used = target
            .into_iter()
            .filter(|(card, _)| self.same(card))
            .try_fold(0u64, |sum, (_, n)| sum.checked_add(n))
            .ok_or("target size overflow")?;
        let budget = self.budget()?;
        let room = room.saturating_sub(self.runtime());
        if !exchange_bounds::shared_target_room(room, budget, used) {
            let left = room.saturating_sub(budget);
            return Err(format!(
                "the target needs {used} bytes on the draft's card, {left} are left beside the draft budget. A smaller \"budget_mib\" in \"draft\", another card or leaving out \"draft\" makes room, \"depth\" and \"extend\" do not"
            ));
        }
        Ok(())
    }
    fn runtime(&self) -> u64 {
        if self.backend == "hip" {
            HIP_RUNTIME
        } else {
            0
        }
    }
    /// The most that `admit_beside` lets a target use on the draft's card.
    fn left_beside(&self, room: u64) -> Result<u64> {
        let taken = self.runtime().saturating_add(self.budget()?);
        Ok(room.saturating_sub(taken))
    }
    /// Free bytes that a budget may use now, when the driver reports them.
    fn room(&self) -> Result<Option<u64>> {
        let free = Gpu::open(&self.backend, self.index)?.free_bytes();
        if matches!(self.backend.as_str(), "cuda" | "metal") && free.is_none() {
            let name = self.backend.to_uppercase();
            return Err(format!("{name} free memory unavailable for prefill"));
        }
        Ok(free.map(|n| n.saturating_sub(HEADROOM)))
    }
    fn check(&self, gpu: &Gpu, multi: bool, seen: &mut BTreeSet<Pci>) -> Result<()> {
        if self.product.is_empty() || self.product != gpu.name() {
            return Err("physical GPU product mismatch".into());
        }
        if self.backend == "metal" {
            // A Mac has one GPU and no PCI address. The driver names it metal:0.
            if multi {
                return Err("a Metal plan has one device".into());
            }
            let named = self.pci.is_none() || self.pci == gpu.pci();
            if self.index != 0 || !named {
                return Err("mismatched Metal device".into());
            }
        } else if let Some(address) = &self.pci {
            let found = Pci::parse(&gpu.pci().ok_or("device has no PCI binding")?)?;
            if Pci::parse(address)? != found || !seen.insert(found) {
                return Err("duplicate or mismatched PCI address".into());
            }
        } else if multi {
            return Err("multi-device plans require explicit physical bindings".into());
        }
        if let Some(free) = gpu.free_bytes() {
            let budget = self.budget()?;
            if budget > free.saturating_sub(HEADROOM) {
                return Err(format!(
                    "GPU budget leaves insufficient headroom: {budget} bytes asked, {free} free, {HEADROOM} stay free"
                ));
            }
        }
        Ok(())
    }
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stage {
    // Set only by authenticated generate placement. Never read from a stage JSON.
    #[serde(skip)]
    offloaded: Vec<std::ops::Range<usize>>,
    /// Bytes that the owner loads after this stage, such as the vocabulary
    /// head. Never read from a stage JSON.
    #[serde(skip)]
    later: u64,
    #[cfg(all(windows, feature = "cuda"))]
    #[serde(skip)]
    pending_host: u64,
    pub first: usize,
    pub end: usize,
    device: Card,
    #[serde(default)]
    transfer: split::Transfer,
    #[serde(default)]
    pub helpers: Vec<Helper>,
    /// GPU slots per unsplit layer or border owner's share. Helpers are static.
    #[serde(default)]
    expert_slots: Option<usize>,
    /// Slots of single blocks, for blocks that need more or fewer than
    /// `expert_slots`, or "auto" for more in the model's first routed blocks.
    #[serde(default)]
    block_slots: Option<expert_plan::BlockSlots>,
    /// A local CUDA stage can lend one bounded pool to every layer.
    /// Explicit pools also hold overflow jobs outside of a prompt pass.
    #[serde(default)]
    expert_pool_slots: Option<usize>,
    /// Page-locked system memory for paged experts, already in the card's
    /// layout: at most this many MiB, or "auto" for what is free. It always
    /// leaves 8 GiB of system memory. Experts beyond it are read from the
    /// checkpoint.
    #[serde(default, deserialize_with = "expert_store::limit")]
    expert_store_mib: Option<u64>,
    /// Experts of a block by use, the most used first. The store keeps them
    /// in this order. Blocks without a list keep the lowest numbers.
    #[serde(default)]
    expert_order: std::collections::BTreeMap<usize, Vec<u16>>,
    /// Prompt rows that pass through one layer before the next layer begins.
    /// A paged expert then crosses the link once per pass, not once per tile.
    #[serde(default)]
    pass_rows: Option<usize>,
}
/// A live prefill probe is single use. Only the same backend and ordinal
/// can consume it. Product, PCI uniqueness and free memory are checked again.
pub(crate) struct Probe {
    backend: String,
    index: usize,
    gpu: Gpu,
}
/// The target's files and what is left of their check. Automatic parallel
/// authentication requires a paged Flash target. Other three-file users,
/// including the standalone native worker, keep their policy.
pub(crate) fn open_target(
    shards: &[crate::Artifact],
    _family: &str,
    _stages: &[Stage],
) -> Result<(Vec<Gguf>, crate::Checks)> {
    #[cfg(all(feature = "cuda", windows, target_pointer_width = "64"))]
    if _family == "flash"
        && shards.len() == 3
        && std::env::var_os("MOENET_CUDA_SHARD_READS").is_none()
        && _stages
            .iter()
            .any(|s| s.device.backend == "cuda" && s.expert_slots.is_some())
    {
        for stage in _stages {
            if stage.flash_defaults()? {
                let open =
                    |i: usize, check: &dyn Fn() -> Result<()>| crate::open_shard(&shards[i], check);
                return crate::checked(crate::shard_triplet(2, open)?, shards);
            }
        }
    }
    crate::open_checking(shards)
}

impl Stage {
    #[cfg(feature = "cuda")]
    fn flash_defaults(&self) -> Result<bool> {
        let eligible = self.device.backend == "cuda" && self.helpers.is_empty();
        Ok(upload_bounds::flash_defaults(
            eligible,
            crate::driver::selection::baseline()?,
            crate::driver::selection::explicit("MOENET_CUDA_PAGING")?.is_some(),
            self.expert_slots.unwrap_or(0),
            self.expert_store_mib.unwrap_or(0),
        ))
    }

    #[cfg(all(feature = "qualification", feature = "cuda"))]
    pub(crate) fn resident_cuda(&self) -> bool {
        self.device.backend == "cuda" && self.helpers.is_empty() && self.expert_slots.is_none()
    }
    /// This stage with one of its blocks. Only for one card without cuts.
    #[cfg(feature = "qualification")]
    pub(crate) fn only(&self, block: usize) -> Result<Self> {
        if !self.helpers.is_empty() || self.pass_rows.is_some() || self.expert_pool_slots.is_some()
        {
            return Err("single blocks need one card and no passes".into());
        }
        let mut one = self.clone();
        (one.first, one.end) = (block, block + 1);
        one.expert_order.retain(|&b, _| b == block);
        if let Some(expert_plan::BlockSlots::Blocks(slots)) = &mut one.block_slots {
            slots.retain(|&b, _| b == block);
        }
        Ok(one)
    }
    /// The owner first, then its helpers, as in `footprint`.
    fn cards(&self) -> impl Iterator<Item = &Card> {
        std::iter::once(&self.device).chain(self.helpers.iter().map(|h| &h.device))
    }
    /// Drop the experts of all blocks but `kept`, for example because another
    /// machine has the others. Helpers without any work left go too, so that
    /// no card is charged or opened for nothing.
    pub(crate) fn keep_helpers(&mut self, kept: impl Fn(usize) -> bool) {
        self.helpers.retain_mut(|h| {
            h.blocks.retain(|&b, _| kept(b));
            h.tensor_parallel || h.half_width || !h.blocks.is_empty()
        });
    }
    /// Rows per pass, or 0 without passes.
    fn pass(&self, f: Family, edges: &Borders, limits: Limits) -> Result<usize> {
        if self.pass_rows.is_none() && self.expert_pool_slots.is_none() {
            return Ok(0);
        }
        if let Some(n) = self.expert_pool_slots {
            if self.device.backend != "cuda" || !(1..=512).contains(&n) {
                return Err("expert_pool_slots needs 1 through 512 slots on CUDA".into());
            }
        }
        if self.expert_slots.is_none()
            || !self.helpers.is_empty()
            || !self.offloaded.is_empty()
            || edges.active()
        {
            return Err("pass_rows needs paged experts on one local card".into());
        }
        let blocks = self.first..self.end;
        if !f.routed().iter().any(|id| blocks.contains(id)) {
            return Err("pass_rows needs a paged layer".into());
        }
        let Some(rows) = self.pass_rows else {
            return Ok(0);
        };
        if rows <= limits.max_rows || rows > limits.capacity {
            return Err("pass_rows must exceed the tile and fit the context".into());
        }
        Ok(rows)
    }
    /// A local automatic plan may lower a CUDA card's budget to the live
    /// allowance. The engine checks product, binding and headroom again on open.
    fn limit_cuda_prefill(&mut self) -> Result<()> {
        for card in
            std::iter::once(&mut self.device).chain(self.helpers.iter_mut().map(|h| &mut h.device))
        {
            let room = card.room()?.ok_or("CUDA prefill needs a memory reading")?;
            card.budget_mib = (card.budget()?.min(room)) >> 20;
        }
        Ok(())
    }

    // An externally supplied remainder can only lower the local budget.
    // Without that measurement, require a fresh device reading. Engine::open
    // checks binding and headroom once more before committing any allocation.
    pub(crate) fn prefill_probe(&self, probe: bool) -> Result<(&str, u64, Option<Probe>)> {
        let mut budget = self.device.budget()?;
        let mut live = None;
        if probe {
            let gpu = self.device.open(false, &mut BTreeSet::new())?;
            // Intel's driver reports nothing. 0 bytes then keep batches at 16 rows.
            budget = budget.min(gpu.free_bytes().unwrap_or(0).saturating_sub(2 << 30));
            live = Some(Probe {
                backend: self.device.backend.clone(),
                index: self.device.index,
                gpu,
            });
        }
        Ok((&self.device.backend, budget, live))
    }

    pub fn validate_incoming(&self, prev: Option<&Self>) -> Result<()> {
        if self.transfer == split::Transfer::Peer {
            let from = prev.ok_or("first stage has no incoming peer")?;
            if from.device.backend != self.device.backend
                || !matches!(self.device.backend.as_str(), "cuda" | "hip" | "intel")
            {
                return Err("required peer link needs matching native backends".into());
            }
        }
        Ok(())
    }
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Helper {
    #[serde(default)]
    tensor_parallel: bool,
    /// Run every block on both cards, each with half of the hidden channels.
    #[serde(default)]
    half_width: bool,
    #[serde(default)]
    transfer: split::Transfer,
    device: Card,
    blocks: BTreeMap<usize, Vec<usize>>,
}

#[derive(Clone, Copy)]
struct ExpertArena {
    rows: u32,
    latent: u32,
    input: u32,
    codes: u32,
    scales: u32,
    mapped_ids: u32,
}

#[derive(Clone, Copy)]
struct Scratch {
    expert: Option<ExpertArena>,
    residual: u32,
    x: u32,
    f: u32,
    q: u32,
    out: u32,
    y: u32,
    more: u32,
    hidden: u32,
    latent: u32,
    logits: u32,
    ids: u32,
    probs: u32,
    products: u32,
    combined: u32,
    codes: u32,
    scales: u32,
    groups: u32,
    mix: u32,
    mid: u32,
    norm: u32,
    attn: [u32; 6],
    scores: u32,
    picks: u32,
    found: u32,
    partials: u32,
    partial_words: u32,
    capacity: u32,
    slots: u32,
    columns: u32,
    /// Hidden values, codes and scales of the mixer's chain while the
    /// experts use the ordinary ones.
    beside: Option<[u32; 3]>,
    /// Residual rows on their way in and out while the card computes.
    boxes: Option<[u32; 2]>,
}
pub(crate) struct Bank {
    buffer: u32,
    first: u32,
    end: u32,
}
pub(crate) struct Matrix {
    amd_packed: bool,
    intel_packed: bool,
    apple_packed: bool,
    /// Tiles of 64 columns for packed dot instructions, see dot.rs.
    dot_packed: bool,
    k: u32,
    n: u32,
    kind: u32,
    banks: Vec<Bank>,
}
struct Layer {
    block: Block,
    split: Option<Split>,
    parallel: Option<split::Parallel>,
    resident: Option<resident::Resident>,
    persistent: [u32; 3],
    vectors: BTreeMap<&'static str, u32>,
    matrices: BTreeMap<&'static str, Matrix>,
    /// The first mixer products of one input as one matrix, in output
    /// order, and their number.
    joined: Option<(Matrix, usize)>,
    /// All later mixer products, if their weights are BF16, as one matrix.
    joined_rest: Option<Matrix>,
    /// A router with BF16 weights, followed by the norms of its columns.
    gate: bool,
}
/// Recurrent mixer products in the order of their columns in a mixed row.
const RECURRENT_MIXER: [&str; 6] = [
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_gate.weight",
    "ssm_alpha.weight",
    "ssm_beta.weight",
];
/// Attention products of the mixer input. Each has its own dense output.
const ATTENTION_MIXER: [&str; 4] = [
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "indexer.attn_k.weight",
];
struct Layout {
    words: u32,
    s: Scratch,
    layers: Vec<Layer>,
    state: Vec<(u32, u32)>,
}
impl Layout {
    /// Transfer boxes for `Segment::overlap_ahead`, behind everything else.
    /// A card without room for them and for `later` keeps the plan it had.
    fn add_boxes(&mut self, d: Config, limits: Limits, bytes: &mut u64, later: u64, budget: u64) {
        let words = limits.max_rows as u64 * (d.width * d.streams) as u64;
        let Some((first, middle)) = reserve(self.words, words) else {
            return;
        };
        let Some((second, end)) = reserve(middle, words) else {
            return;
        };
        // The arena's share of `bytes` grows by what alignment adds too.
        let total = *bytes + 4 * u64::from(end - self.words);
        if total.checked_add(later).is_some_and(|all| all <= budget) {
            self.s.boxes = Some([first, second]);
            self.words = end;
            *bytes = total;
        }
    }
}
fn layout(span: std::ops::Range<usize>, family: Family, limits: Limits) -> Result<Layout> {
    layout_for(span, family, limits, &Borders::default())
}
fn layout_for(
    span: std::ops::Range<usize>,
    family: Family,
    limits: Limits,
    edges: &Borders,
) -> Result<Layout> {
    layout_except(0, span, family, limits, edges, &[])
}

/// Whether overlapped prompts keep the next tile queued on every card.
pub(crate) fn run_ahead() -> bool {
    std::env::var("MOENET_LOCAL_OVERLAP").as_deref() == Ok("2")
}

fn layout_except(
    pass: usize,
    span: std::ops::Range<usize>,
    family: Family,
    limits: Limits,
    edges: &Borders,
    offloaded: &[std::ops::Range<usize>],
) -> Result<Layout> {
    layout_sized(
        pass,
        span,
        family,
        family.config(),
        limits,
        edges,
        offloaded,
    )
}

fn layout_sized(
    pass: usize,
    span: std::ops::Range<usize>,
    family: Family,
    d: Config,
    limits: Limits,
    edges: &Borders,
    offloaded: &[std::ops::Range<usize>],
) -> Result<Layout> {
    let r = u32::try_from(limits.max_rows).map_err(|_| "tile too large")?;
    let (slots, columns) = history(
        r,
        u32::try_from(limits.max_rollback).map_err(|_| "rollback")?,
    )
    .ok_or("invalid history")?;
    let (capacity, attention_rows) =
        crate::device_bounds::context(limits.capacity, r).ok_or("unsupported context or tile")?;
    let e = d.width as u32;
    let h = d.rnn_heads as u32;
    let heads = d.heads as u32;
    let g = d.index_heads as u32;
    let l = d.latent as u32;
    let a = d.expert_width as u32;
    let j = r * 10;
    let max_k = r * (10 * a).max(4 * e);
    let mut cursor = 0;
    let mut alloc = |n: u32| -> Result<u32> {
        let (start, end) =
            reserve(cursor, u64::from(n)).ok_or("GPU arena exceeds 32-bit word index")?;
        cursor = crate::arena_map::after(cursor, start, end);
        Ok(start)
    };
    let group_words = if j > 160 {
        let (_, scratch, records) =
            crate::matrix_bounds::grouped_layout(j).ok_or("invalid wide expert layout")?;
        scratch + records
    } else {
        j * 10
    };
    let rows = u32::try_from(pass).map_err(|_| "pass too long")?.max(r);
    // Both memory admission and actual allocation use this layout. The
    // CUDA branch only runs on routed layers, whose shared FFN is narrower
    // than a dense layer's. Its largest packed input can be the attention
    // output projection instead. Do not use residual pass size for scratch.
    #[cfg(feature = "cuda")]
    let cuda_mixer = if crate::cuda::step::overlap_requested()? && !span.is_empty() {
        let k = e.max(a).max(heads * 256).max(h * 64);
        Some(crate::cuda::overlap::mixer_words(r, a, k).ok_or("CUDA mixer scratch extent")?)
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    let cuda_mixer: Option<(u32, u32, u32)> = None;
    let s = Scratch {
        residual: alloc(rows.checked_mul(e * 3).ok_or("pass too long")?)?,
        x: alloc(r * e)?,
        f: alloc(r * e)?,
        q: alloc(r * e)?,
        out: alloc(r * e)?,
        y: alloc(r * e)?,
        more: alloc(r * e)?,
        hidden: alloc(max_k)?,
        latent: alloc(r * l)?,
        logits: alloc(r * 512)?,
        ids: alloc(j)?,
        probs: alloc(j)?,
        combined: alloc(r * l)?,
        codes: alloc(max_k / 4)?,
        scales: alloc(max_k / 32)?,
        groups: alloc(group_words)?,
        mix: alloc(r * h * 772)?,
        mid: alloc(r * h * 704)?,
        norm: alloc(r * e)?,
        attn: [
            alloc(r * heads * 256)?,
            alloc(r * 256)?,
            alloc(r * 256)?,
            alloc(r * 128)?,
            alloc(r * g * 128)?,
            alloc(r * g)?,
        ],
        scores: alloc(attention_rows * heads * 2048)?,
        picks: alloc(attention_rows * 2048)?,
        found: alloc(attention_rows * capacity)?,
        partials: alloc(attention_rows * heads * 32 * 256)?,
        partial_words: attention_rows * heads * 32 * 256,
        // Preserve zero-initialized inactive expert slots. The CUDA repacker
        // borrows the prefix ending before partials during initialization.
        products: alloc(j * l)?,
        beside: if crate::driver::r9700::requested(crate::driver::r9700::BESIDE) {
            Some([alloc(r * 4 * e)?, alloc(r * e)?, alloc(r * e / 8)?])
        } else if let Some((hidden, codes, scales)) = cuda_mixer {
            Some([alloc(hidden)?, alloc(codes)?, alloc(scales)?])
        } else {
            None
        },
        boxes: None,
        // Only the opt-in packed path reserves private input/output codes.
        // These follow the products, outside both the mixer's scratch and
        // the prefix borrowed for one-time weight transformation.
        expert: if crate::driver::r9700::pack_requested()? {
            Some(ExpertArena {
                rows: r,
                latent: l,
                input: alloc(r * (l / 32) * 9)?,
                codes: alloc(j * a / 4)?,
                scales: alloc(j * a / 32)?,
                mapped_ids: alloc(j)?,
            })
        } else {
            None
        },
        capacity,
        slots,
        columns,
    };
    let mut layers = vec![];
    let mut state = vec![];
    for id in span
        .filter(|id| !offloaded.iter().any(|span| span.contains(id)))
        .chain(edges.outgoing.iter().map(|s| s.block()))
    {
        let block = family.block(id)?;
        let persistent = if edges.sends(id) {
            // The next worker owns this block's mixer and rollback state.
            [0; 3]
        } else {
            match block.mixer {
                MixerKind::Recurrent => {
                    let ring = alloc(h * 704 * columns)?;
                    let slot = alloc(h * 64 * 128 * slots)?;
                    // Initial state at position zero. Convolution explicitly masks
                    // input before the base, stale later snapshots are inaccessible.
                    state.push((slot, h * 64 * 128));
                    [ring, slot, 0]
                }
                MixerKind::Attention => [
                    alloc(capacity * 128)?,
                    alloc(capacity * 128)?,
                    alloc(capacity * 64)?,
                ],
            }
        };
        let mut vectors = BTreeMap::new();
        for shape in edges.shapes(&d, block)? {
            if !shape.linear {
                vectors.insert(shape.name, alloc((shape.k * shape.n * shape.m) as u32)?);
            }
        }
        layers.push(Layer {
            block,
            split: None,
            parallel: None,
            resident: None,
            persistent,
            vectors,
            matrices: BTreeMap::new(),
            joined: None,
            joined_rest: None,
            gate: false,
        });
    }
    Ok(Layout {
        words: cursor,
        s,
        layers,
        state,
    })
}

// Validate the entire placement and exact device allocations before opening
// any context. Widened vectors already live in each layer's arena.
fn plan_segment(
    stage: &Stage,
    f: Family,
    files: &[Gguf],
    limits: Limits,
    edges: &Borders,
) -> Result<(Layout, Vec<u64>)> {
    if stage.expert_slots.is_some_and(|n| !(1..=512).contains(&n)) {
        return Err("expert_slots must be between 1 and 512".into());
    }
    if let Some(expert_plan::BlockSlots::Blocks(slots)) = &stage.block_slots {
        // An offer names blocks before it is known which ones come here.
        if slots.keys().any(|b| !f.routed().contains(b)) {
            return Err("block_slots names a block without experts".into());
        }
        if !slots.is_empty() && stage.expert_slots.is_none()
            || slots.values().any(|n| !(1..=512).contains(n))
        {
            return Err("block_slots needs expert_slots and 1 to 512 slots per block".into());
        }
    }
    if stage.expert_store_mib.is_some_and(|n| n > 0)
        && (stage.expert_slots.is_none()
            || !matches!(&*stage.device.backend, "cuda" | "hip" | "intel"))
    {
        return Err("expert_store_mib needs expert_slots on a CUDA, HIP or Intel card".into());
    }
    if !stage.expert_order.is_empty() {
        if stage.expert_store_mib.is_none() || stage.device.backend == "cuda" {
            return Err("expert_order needs expert_store_mib on a HIP or Intel card".into());
        }
        for (block, order) in &stage.expert_order {
            if !(stage.first..stage.end).contains(block) {
                return Err("expert_order names a block outside the stage".into());
            }
            expert_store::choose(Some(order), 0)?;
        }
    }
    edges.check(stage, f)?;
    if edges.active() && limits.max_rows > 16 {
        return Err("Flash borders require unjoined batches of at most 16 rows".into());
    }
    if stage.expert_slots.is_some() && files.iter().any(Gguf::has_drafters) {
        return Err("expert_slots does not support .rad files yet, use the MXFP4 GGUF file".into());
    }
    let pass = stage.pass(f, edges, limits)?;
    let extra = usize::from(edges.outgoing.is_some());
    load::segment_bytes(f, files, stage.first..stage.end + extra, limits)?;
    if halves::requested(stage, f, edges)? {
        halves::admit_rows(limits.max_rows, files.iter().any(Gguf::has_drafters))?;
        return plan_halves(stage, f, files, limits, edges);
    }
    let mut splits = Split::prepare(stage, f, edges)?;
    let scratch = layout(0..0, f, limits)?;
    let mut owner = layout_except(
        pass,
        stage.first..stage.end,
        f,
        limits,
        edges,
        &stage.offloaded,
    )?;
    let mut bytes = vec![4 + 4 * u64::from(scratch.words); stage.helpers.len() + 1];
    bytes[0] = 4 + 4 * u64::from(owner.words);
    let mut whole = 0;
    for layer in &mut owner.layers {
        let mut paged = 0;
        let b = layer.block.id;
        layer.split = splits.remove(&b);
        if !edges.sends(b) {
            layer.parallel = split::Parallel::plan(&stage.helpers)?;
        }
        for t in edges.shapes(&f.config(), layer.block)? {
            if !t.linear {
                continue;
            }
            let name = format!("blk.{b}.{}", t.name);
            let file = files
                .iter()
                .find(|file| file.tensor_bytes(&name).is_ok())
                .ok_or("missing planned tensor")?;
            let kind = file.tensor_shape(&name)?.0;
            let mut size = device_bytes(kind, file.tensor_bytes(&name)?);
            let id = dtype(kind)?;
            if t.name == "ffn_gate_inp.weight" {
                size += gate::norm_bytes(id, t.n);
            }
            if !size.is_multiple_of(t.m as u64) || !(size / t.m as u64).is_multiple_of(4) {
                return Err("invalid native weight alignment".into());
            }
            if let Some(p) = &layer.parallel {
                if p.charge(&t, size, &mut bytes)? {
                    continue;
                }
            }
            if t.m == 512 {
                if let Some(split) = &layer.split {
                    for (dev, n) in split.shares() {
                        bytes[dev] = bytes[dev]
                            .checked_add(size / 512 * n as u64)
                            .ok_or("helper size overflow")?;
                    }
                    continue;
                }
                if let Some(n) = stage.slots_of(b) {
                    bytes[0] = bytes[0]
                        .checked_add(
                            upload_bounds::pool_bytes(size, n).ok_or("invalid paged tensor")?,
                        )
                        .ok_or("paged expert size overflow")?;
                    paged = u64::checked_add(paged, size).ok_or("paged layer size overflow")?;
                    whole = whole.max(paged);
                    continue;
                }
            }
            bytes[0] = bytes[0].checked_add(size).ok_or("segment size overflow")?;
        }
    }
    if pass > 0 || stage.expert_pool_slots.is_some() {
        // One pool serves every paged layer.
        let pool = upload_bounds::pool_bytes(whole, stage.expert_pool_slots.unwrap_or(512))
            .ok_or("invalid expert pool geometry")?;
        bytes[0] = bytes[0].checked_add(pool).ok_or("expert pool overflow")?;
    }
    for (size, card) in bytes.iter().zip(stage.cards()) {
        if *size > card.budget()? {
            return Err("insufficient device budget".into());
        }
    }
    if run_ahead() {
        let budget = stage.device.budget()?;
        owner.add_boxes(f.config(), limits, &mut bytes[0], stage.later, budget);
    }
    Ok((owner, bytes))
}
/// Bytes on every card of a stage, in the order of `Stage::cards`.
fn footprint(stage: &Stage, f: Family, files: &[Gguf], limits: Limits) -> Result<Vec<u64>> {
    Ok(plan_segment(stage, f, files, limits, &Borders::default())?.1)
}
// Both cards get the same arena, and their own half of every split matrix.
fn plan_halves(
    stage: &Stage,
    f: Family,
    files: &[Gguf],
    limits: Limits,
    edges: &Borders,
) -> Result<(Layout, Vec<u64>)> {
    let span = stage.first..stage.end;
    let plan = layout_sized(0, span, f, halves::config(f), limits, edges, &[])?;
    let mut bytes = 4 + 4 * u64::from(plan.words);
    for layer in &plan.layers {
        for (full, half) in halves::shapes(f, layer.block)? {
            if !full.linear {
                continue;
            }
            let name = format!("blk.{}.{}", layer.block.id, full.name);
            let file = files
                .iter()
                .find(|file| file.tensor_bytes(&name).is_ok())
                .ok_or("missing planned tensor")?;
            let kind = file.tensor_shape(&name)?.0;
            dtype(kind)?;
            let split = (full.k, full.n) != (half.k, half.n);
            let size = device_bytes(kind, file.tensor_bytes(&name)?) / if split { 2 } else { 1 };
            if !size.is_multiple_of(4 * full.m as u64) {
                return Err("invalid native weight alignment".into());
            }
            bytes = bytes.checked_add(size).ok_or("segment size overflow")?;
        }
    }
    for card in stage.cards() {
        if bytes > card.budget()? {
            return Err("insufficient device budget".into());
        }
    }
    Ok((plan, vec![bytes; stage.helpers.len() + 1]))
}
pub fn preflight(stage: &Stage, f: Family, files: &[Gguf], limits: Limits) -> Result<u64> {
    border_preflight(stage, f, files, limits, &Borders::default())
}
pub(crate) fn border_preflight(
    stage: &Stage,
    f: Family,
    files: &[Gguf],
    limits: Limits,
    edges: &Borders,
) -> Result<u64> {
    Ok(plan_segment(stage, f, files, limits, edges)?.1[0])
}
fn dtype(t: DType) -> Result<u32> {
    match t {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(30),
        DType::Q8_0 => Ok(8),
        DType::MxFp4 => Ok(39),
        DType::Int8Rotated => Ok(ROTATED),
        DType::Int8Group => Ok(GROUPED + 1),
        _ => Err("unsupported native matrix".into()),
    }
}
/// Kinds from here on have one BF16 scale per 128 columns, stored with each of
/// their four 32-column blocks. See proj_scale in projection.rs.
const GROUPED: u32 = 40;
/// Its input is rotated. The next kind, for the output matrix, is not.
const ROTATED: u32 = GROUPED;

/// Kinds in the block layout of Q8_0, with products in the same kernels.
fn is_int8(kind: u32) -> bool {
    kind == 8 || kind >= GROUPED
}

/// Device bytes of `bytes` in the file.
fn device_bytes(t: DType, bytes: u64) -> u64 {
    match t {
        DType::Int8Rotated | DType::Int8Group => bytes / 130 * 136,
        _ => bytes,
    }
}

/// Encoded columns of the first products in `names` with the same encoding,
/// placed after each other, and their number. None for fewer than two.
type Gathered = Option<(Shape, u32, usize, Vec<u8>)>;
fn gather(
    block: usize,
    names: &[&str],
    shapes: &[Shape],
    files: &mut [Gguf],
    limits: Limits,
    wanted: fn(u32) -> bool,
) -> Result<Gathered> {
    let mut data = Vec::new();
    let (mut k, mut n, mut kind, mut count) = (0, 0, 0, 0);
    for &name in names {
        lifetime::boundary()?;
        // A border sender has no mixer.
        let Some(t) = shapes.iter().find(|t| t.name == name) else {
            return Ok(None);
        };
        let name = format!("blk.{block}.{name}");
        let file = files
            .iter_mut()
            .find(|file| file.tensor_bytes(&name).is_ok())
            .ok_or("missing planned tensor")?;
        let next = dtype(file.tensor_shape(&name)?.0)?;
        if !wanted(next) || (count > 0 && next != kind) {
            break;
        }
        let weight = file.load_large(&name, limits.max_bytes)?;
        if weight.shape() != (t.k, t.n, 1) || (n > 0 && t.k != k) {
            return Err(format!("invalid shape for {name}"));
        }
        data.extend_from_slice(&device_rows(&weight)?.1);
        (k, n, kind, count) = (t.k, n + t.n, next, count + 1);
    }
    let shape = Shape {
        name: "mixer.weight",
        k,
        n,
        m: 1,
        linear: true,
    };
    Ok((count > 1).then_some((shape, kind, count, data)))
}

#[cfg(all(test, feature = "hip"))]
pub(crate) fn router_weights(short: &[u8], k: usize) -> Vec<u8> {
    gate::narrow(30, short, k).unwrap()
}

/// Encoded rows as the kernels read them. Only the repeated scale is new, no
/// code and no scale changes.
fn device_rows(w: &Weight) -> Result<(u32, Cow<'_, [u8]>)> {
    let kind = dtype(w.kind())?;
    let data = w.encoded();
    if kind < GROUPED {
        return Ok((kind, Cow::Borrowed(data)));
    }
    let (groups, rest) = data.as_chunks::<130>();
    if !rest.is_empty() {
        return Err("incomplete group of 128 columns".into());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(groups.len() * 136)
        .map_err(|_| "cannot allocate device rows")?;
    for g in groups {
        for codes in g[2..].as_chunks::<32>().0 {
            out.extend(&g[..2]);
            out.extend(codes);
        }
    }
    Ok((kind, Cow::Owned(out)))
}
pub(crate) fn raw(x: &[f32]) -> &[u8] {
    // SAFETY: binary32 has no padding. The borrowed bytes never escape x.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), std::mem::size_of_val(x)) }
}
// A signless binary32 with all exponent bits set sorts above every
// finite number. Integer max is associative, so LLVM may vectorize this
// check without changing the treatment of NaN, infinity or signed zero.
pub(crate) fn all_finite(x: &[f32]) -> bool {
    x.iter()
        .map(|v| v.to_bits() & 0x7fff_ffff)
        .max()
        .unwrap_or(0)
        < 0x7f80_0000
}

/// Position and rows.
type Batch = (u32, u32);
struct Engine {
    taps: Option<Vec<draft::speculate::Tap>>,
    gpu: Gpu,
    arena: u32,
    dummy: u32,
    s: Scratch,
    ggml: bool,
    dispatches: u64,
    /// The fewest rows for the router's shared weight reads, see dot.rs.
    shared_from: u32,
    fusion: graph::Fusion,
    matrix: bool,
    /// Launches go here instead of to the device while a block is planned.
    chain: Option<Vec<beside::Call>>,
    carry: graph::Carry,
    /// The batch whose input residual this card holds.
    fed: Option<Batch>,
    /// Slots for all experts of one layer, during a pass.
    pool: Option<resident::Pool>,
}
impl Engine {
    fn open(card: &Card, plan: &Layout, multi: bool, pci: &mut BTreeSet<Pci>) -> Result<Self> {
        Self::open_probed(card, plan, multi, pci, None)
    }
    fn open_probed(
        card: &Card,
        plan: &Layout,
        multi: bool,
        pci: &mut BTreeSet<Pci>,
        probe: Option<Probe>,
    ) -> Result<Self> {
        let mut gpu = match probe {
            Some(p) if p.backend == card.backend && p.index == card.index => {
                card.check(&p.gpu, multi, pci)?;
                p.gpu
            }
            Some(_) => return Err("prefill probe device mismatch".into()),
            None => card.open(multi, pci)?,
        };
        eprintln!("rust_gpu,{},{},{}", card.backend, card.index, gpu.name());
        let matrix = gpu.select_path(card.path())?;
        eprintln!(
            "device_path,{},{},{}",
            card.backend,
            card.index,
            if matrix { "matrix" } else { "direct" }
        );
        if matrix {
            let (label, columns, threads) = gpu.matrix_info().ok_or("missing matrix path")?;
            eprintln!("matrix_path,{label},{columns},{threads}");
        }
        let fusion = graph::Fusion::select(&gpu, matrix)?;
        eprintln!("kernel_fusion,{fusion:?}");
        crate::arena_map::publish(plan.words)?;
        let arena = gpu.alloc(plan.words as usize * 4)?;
        let dummy = gpu.alloc(4)?;
        Ok(Self {
            gpu,
            arena,
            dummy,
            s: plan.s,
            taps: None,
            ggml: false,
            dispatches: 0,
            shared_from: 0,
            fusion,
            matrix,
            chain: None,
            carry: Default::default(),
            fed: None,
            pool: None,
        })
    }
    /// One packed matrix instead of the mixer products that share an input,
    /// so that they need one launch. Encoded columns are only placed after
    /// each other. It ends before the first one in another encoding. None
    /// keeps the separate matrices.
    fn join(
        &mut self,
        block: usize,
        names: &[&str],
        shapes: &[Shape],
        files: &mut [Gguf],
        limits: Limits,
    ) -> Result<Option<(Matrix, usize)>> {
        if !self.matrix || self.ggml || !self.gpu.gfx1201(crate::driver::r9700::JOINED) {
            return Ok(None);
        }
        let gathered = gather(block, names, shapes, files, limits, is_int8)?;
        let Some((t, kind, count, data)) = gathered else {
            return Ok(None);
        };
        Ok(Some((self.join_columns(t.k, t.n, kind, &data)?, count)))
    }
    /// The same for BF16 products after the joined ones. Their kernel treats
    /// every column alone, so the values stay the same.
    fn join_floats(
        &mut self,
        block: usize,
        names: &[&str],
        shapes: &[Shape],
        files: &mut [Gguf],
        limits: Limits,
    ) -> Result<Option<Matrix>> {
        match gather(block, names, shapes, files, limits, |kind| kind == 30)? {
            Some((t, kind, count, data)) if count == names.len() => {
                Ok(Some(self.upload(&t, kind, &data, None)?))
            }
            _ => Ok(None),
        }
    }
    /// Encoded int8 columns with the same input as one packed matrix.
    fn join_columns(&mut self, k: usize, n: usize, kind: u32, data: &[u8]) -> Result<Matrix> {
        let t = Shape {
            name: "mixer.weight",
            k,
            n,
            m: 1,
            linear: true,
        };
        let m = self.upload(&t, kind, data, None)?;
        if !m.amd_packed || m.banks.len() != 1 {
            return Err("joined mixer needs one packed bank".into());
        }
        Ok(m)
    }
    fn upload(
        &mut self,
        t: &Shape,
        kind: u32,
        data: &[u8],
        subset: Option<&[usize]>,
    ) -> Result<Matrix> {
        if t.m == 0
            || !data.len().is_multiple_of(t.m)
            || subset.is_some_and(|ids| ids.iter().any(|id| *id >= t.m))
        {
            return Err("invalid expert upload extent".into());
        }
        let size = data.len() / t.m;
        let total = u32::try_from(subset.map_or(t.m, <[usize]>::len))
            .map_err(|_| "oversized matrix count")?;
        let transfer = resident::Upload::new(self, t, kind, size, false)?;
        let mut m = Matrix {
            amd_packed: transfer.amd_packed(),
            intel_packed: transfer.intel_packed(),
            apple_packed: transfer.apple_packed(),
            dot_packed: transfer.dot_packed(),
            k: t.k as u32,
            n: t.n as u32,
            kind,
            banks: vec![],
        };
        let mut first = 0;
        while first < total {
            let (count, n) =
                bank_chunk(size as u64, total - first, self.gpu.max_allocation() as u64)
                    .ok_or("unsupported allocation or alignment")?;
            let end = first + count;
            // A device repack writes the final allocation by kernel.
            // Use an initialized buffer to preserve the driver's full
            // contiguous host-write rule for ordinary static allocations.
            let buffer = if transfer.packs() {
                self.gpu.alloc(n as usize)?
            } else {
                self.gpu.alloc_weight(n as usize)?
            };
            let mut written = 0;
            let mut upload = |offset: usize, source: &[u8]| -> Result<()> {
                let next = upload_bounds::bank_advance(n as usize, written, offset, source.len())
                    .ok_or("non-contiguous weight bank")?;
                written = transfer.write(self, buffer, n as usize, written, source)?;
                if written != next {
                    return Err("weight upload length mismatch".into());
                }
                Ok(())
            };
            if let Some(ids) = subset {
                for (i, &id) in ids[first as usize..end as usize].iter().enumerate() {
                    upload(i * size, &data[id * size..(id + 1) * size])?;
                }
            } else {
                upload(0, &data[first as usize * size..end as usize * size])?;
            }
            if written != n as usize {
                return Err("incomplete weight bank".into());
            }
            m.banks.push(Bank { buffer, first, end });
            first = end;
        }
        Ok(m)
    }
    /// Use a matrix that `owner` holds on the same card, without a copy.
    fn borrow(&mut self, owner: &mut Self, m: &Matrix, t: &Shape) -> Result<Matrix> {
        if (m.k as usize, m.n as usize, 1) != (t.k, t.n, t.m)
            || (self.matrix, self.ggml) != (owner.matrix, owner.ggml)
        {
            return Err("the shared matrix has another shape or kernel path".into());
        }
        let share = |b: &Bank| {
            let buffer = owner.gpu.lend(b.buffer, &mut self.gpu)?;
            Ok(Bank {
                buffer: buffer
                    .ok_or("the matrix is not on the same card, or the card cannot share it")?,
                ..*b
            })
        };
        Ok(Matrix {
            banks: m.banks.iter().map(share).collect::<Result<_>>()?,
            ..*m
        })
    }
}
/// A stage whose cards are open and have their arena, but no weights yet.
struct Opened<'a> {
    stage: &'a Stage,
    family: Family,
    limits: Limits,
    multi: bool,
    borders: Borders,
    plan: Layout,
    bytes: u64,
    half: bool,
    engines: Vec<Engine>,
    /// Free memory of the first card now, and what will still go there.
    free: Option<u64>,
    planned: u64,
    opening: std::time::Duration,
}

impl<'a> Opened<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        stage: &'a Stage,
        f: Family,
        files: &[Gguf],
        limits: Limits,
        multi: bool,
        pci: &mut BTreeSet<Pci>,
        borders: Borders,
        probe: Option<Probe>,
    ) -> Result<Self> {
        let (plan, bytes) = plan_segment(stage, f, files, limits, &borders)?;
        let bytes = bytes[0];
        let open = std::time::Instant::now();
        let mut engines = vec![Engine::open_probed(
            &stage.device,
            &plan,
            multi,
            pci,
            probe,
        )?];
        let half = halves::requested(stage, f, &borders)?;
        let scratch = layout(0..0, f, limits)?;
        for h in &stage.helpers {
            let plan = if half { &plan } else { &scratch };
            engines.push(Engine::open(&h.device, plan, true, pci)?);
        }
        if engines.iter().any(|engine| !engine.matrix) {
            if borders.active() {
                return Err("border requires an admitted native matrix path".into());
            }
            if half {
                return Err("half_width needs the matrix path on both cards".into());
            }
        }
        Engine::admit_helpers(&mut engines, &stage.helpers)?;
        // The budget can't see what the runtime takes during loading.
        let rest = bytes
            .saturating_sub(4 * u64::from(plan.words))
            .saturating_add(stage.later);
        let free = engines[0].gpu.free_bytes();
        if let (Some(free), "hip") = (free, stage.device.backend.as_str()) {
            let each = if engines[0].matrix {
                HIP_BLOCK
            } else {
                HIP_BLOCK_DOT
            };
            let runtime = each * plan.layers.len() as u64 + stage.rounds(files, &plan.layers);
            admit_load(free, rest, runtime)?;
        }
        Ok(Self {
            stage,
            family: f,
            limits,
            multi,
            borders,
            plan,
            bytes,
            half,
            engines,
            free,
            planned: rest - stage.later,
            opening: open.elapsed(),
        })
    }

    /// Layers whose experts wait in the system's memory.
    fn paged(&self) -> usize {
        if self.half || self.stage.expert_slots.is_none() {
            return 0;
        }
        let paged = |l: &&Layer| l.block.ffn == Ffn::Routed && l.split.is_none();
        self.plan.layers.iter().filter(paged).count()
    }

    /// Put the weights on the cards. `go_on` is asked between tensors.
    fn load(
        self,
        files: &Mutex<&mut [Gguf]>,
        host: &expert_store::Host,
        go_on: &dyn Fn() -> Result<()>,
    ) -> Result<Segment> {
        let paged = self.paged();
        let Self {
            stage,
            family: f,
            limits,
            multi,
            borders,
            mut plan,
            bytes,
            half,
            mut engines,
            free,
            planned,
            opening,
        } = self;
        let d = f.config();
        let files = || {
            files
                .lock()
                .map_err(|_| "a stage failed while it read the files")
        };
        let ready = std::time::Instant::now();
        let twin = if half {
            let layers = &mut plan.layers;
            Some(halves::Twin::load(
                &mut engines,
                layers,
                f,
                &mut files()?,
                limits,
            )?)
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        if let (Some(mib), Some(gpu)) = (stage.expert_store_mib, engines[0].gpu.cuda_mut()) {
            #[cfg(windows)]
            gpu.reserve_host(stage.pending_host);
            gpu.store_limit(mib.checked_mul(1 << 20).ok_or("expert store overflow")?);
        }
        let mut store = match stage.expert_store_mib {
            Some(mib) if stage.device.backend != "cuda" => {
                Some((expert_store::Budget::new(mib, paged, host)?, 0))
            }
            _ => None,
        };
        // For choices that go by the slots of all layers together.
        let own = |l: &Layer| stage.slots_of(l.block.id).filter(|_| l.split.is_none());
        let routed = plan.layers.iter().filter(|l| l.block.ffn == Ffn::Routed);
        let own: Vec<usize> = routed.filter_map(own).collect();
        let own_slots = own.iter().sum::<usize>() / own.len().max(1);
        let mut paged_count = 0;
        #[cfg(feature = "cuda")]
        let automatic_paging = f == Family::Flash
            && !half
            && stage.expert_slots.is_some()
            && matches!(engines[0].gpu, Gpu::Cuda(_))
            && stage.flash_defaults()?;
        #[cfg(all(feature = "cuda", windows, target_pointer_width = "64"))]
        let host_share = if !half
            && f == Family::Flash
            && stage.expert_slots.is_some()
            && matches!(engines[0].gpu, Gpu::Cuda(_))
        {
            let layers = plan
                .layers
                .iter()
                .filter(|l| l.block.ffn == Ffn::Routed && l.split.is_none())
                .count();
            if layers == 0 {
                None
            } else {
                resident::window::stage_budget(
                    layers,
                    stage.expert_store_mib.unwrap_or(0),
                    automatic_paging,
                )?
            }
        } else {
            None
        };
        for layer in plan.layers.iter_mut().filter(|_| !half) {
            if layer.block.ffn == Ffn::Routed && layer.split.is_none() {
                if let Some(slots) = stage.slots_of(layer.block.id) {
                    let mut r = resident::Resident::new(slots)?;
                    #[cfg(feature = "cuda")]
                    if f == Family::Flash && matches!(engines[0].gpu, Gpu::Cuda(_)) {
                        r.flash_policy(paged_count == 0, automatic_paging)?;
                        #[cfg(all(windows, target_pointer_width = "64"))]
                        if let Some(limit) = host_share {
                            r.window_limit(limit);
                        }
                    }
                    r.pool_owner = Some(paged_count);
                    paged_count += 1;
                    layer.resident = Some(r);
                }
            }
            let shapes = borders.shapes(&d, layer.block)?;
            let mixer: &[&str] = match layer.block.mixer {
                MixerKind::Recurrent => &RECURRENT_MIXER,
                MixerKind::Attention => &ATTENTION_MIXER,
            };
            let (id, owner) = (layer.block.id, &mut engines[0]);
            layer.joined = owner.join(id, mixer, &shapes, &mut files()?, limits)?;
            let mut joined = layer.joined.as_ref().map_or(0, |j| j.1);
            if joined > 0 && layer.block.mixer == MixerKind::Recurrent {
                let rest = &mixer[joined..];
                layer.joined_rest = owner.join_floats(id, rest, &shapes, &mut files()?, limits)?;
                if layer.joined_rest.is_some() {
                    joined = mixer.len();
                }
            }
            for t in shapes {
                lifetime::boundary()?;
                go_on()?;
                if mixer[..joined].contains(&t.name) {
                    continue;
                }
                let name = format!("blk.{}.{}", layer.block.id, t.name);
                let mut all = files()?;
                let file = all
                    .iter_mut()
                    .find(|file| file.tensor_bytes(&name).is_ok())
                    .ok_or("missing planned tensor")?;
                if t.m == 512 {
                    if let Some(pager) = &mut layer.resident {
                        pager.add(&mut engines[0], file, &name, &t)?;
                        continue;
                    }
                    if let Some(split) = &mut layer.split {
                        if split.add_paged(&mut engines[0], file, &name, &t)? {
                            continue;
                        }
                    }
                }
                let weight = file.load_large(&name, limits.max_bytes)?;
                // Other stages read while this one fills its card.
                drop(all);
                if weight.shape() != (t.k, t.n, t.m) {
                    return Err(format!("invalid shape for {name}"));
                }
                if !t.linear {
                    let values = weight.floats()?;
                    let owner = &mut engines[0];
                    owner.gpu.write(
                        owner.arena,
                        4 * layer.vectors[t.name] as usize,
                        raw(&values),
                    )?;
                    continue;
                }
                let (mut kind, mut data) = device_rows(&weight)?;
                if t.name == "ffn_gate_inp.weight" && engines[0].selects(&t) {
                    if let Some(narrow) = gate::narrow(kind, &data, t.k) {
                        layer.gate = true;
                        (kind, data) = (30, Cow::Owned(narrow));
                    }
                }
                let data = &data[..];
                if t.m == 512 {
                    if let Some(split) = &mut layer.split {
                        split.upload(&mut engines, &t, kind, data)?;
                        continue;
                    }
                }
                if let Some(p) = &mut layer.parallel {
                    if let Some(local) = p.upload(&mut engines, &t, kind, data)? {
                        layer.matrices.insert(t.name, local);
                        continue;
                    }
                }
                layer
                    .matrices
                    .insert(t.name, engines[0].upload(&t, kind, data, None)?);
            }
            if let (Some((budget, kept)), Some(pager)) = (&mut store, &mut layer.resident) {
                let order = stage.expert_order.get(&layer.block.id);
                *kept += pager.hold(&mut engines[0], budget, order, go_on)?;
            }
        }
        if let Some((budget, kept)) = &store {
            budget.report(stage.device.index, *kept, paged_count * 512);
        }
        if stage.pass_rows.is_some() || stage.expert_pool_slots.is_some() {
            let mut paged = plan.layers.iter().filter_map(|l| l.resident.as_ref());
            let first = paged.next().ok_or("pass_rows needs a paged layer")?;
            let pool = first.pool(&mut engines[0], stage.expert_pool_slots, paged_count)?;
            if !paged.all(|r| pool.serves(r)) {
                return Err("pass_rows needs paged layers of one shape".into());
            }
            engines[0].pool = Some(pool);
        }
        let submitted = std::time::Instant::now();
        for engine in &mut engines {
            engine.gpu.finish()?;
        }
        eprintln!(
            "stage_load_ns,{},{},{}",
            opening.as_nanos(),
            (submitted - ready).as_nanos(),
            submitted.elapsed().as_nanos()
        );
        if let (Some(free), Some(left)) = (free, engines[0].gpu.free_bytes()) {
            let taken = free.saturating_sub(left);
            eprintln!("stage_memory,planned,{planned},taken,{taken}");
        }
        #[cfg(feature = "cuda")]
        for engine in &mut engines {
            if let Some(device) = engine.gpu.cuda_mut() {
                device.report_uploads();
            }
        }
        #[cfg(feature = "cuda")]
        engines[0].choose_router(&plan.layers, limits.max_rows as u32)?;
        let ctx = engines.remove(0);
        let rollback = limits.max_rollback as u32;
        let sender = if borders.outgoing.is_some() {
            Some(plan.layers.pop().ok_or("missing border route")?)
        } else {
            None
        };
        Ok(Segment {
            remote: Vec::new(),
            logical_first: stage.first,
            borders,
            sender,
            ctx,
            helpers: engines,
            twin,
            multi,
            incoming: stage.transfer,
            relay_bytes: 0,
            spare: Vec::new(),
            rollback,
            layers: plan.layers,
            family: f,
            state: plan.state,
            window: Window::seek(0, limits.capacity as u32, rollback),
            max_rows: limits.max_rows,
            bytes,
            pass: stage.pass_rows.unwrap_or(0),
            // Measured on HIP. CUDA keeps its own choice.
            pool_tiles: match &*stage.device.backend {
                "cuda" => 2,
                _ => pool_tiles(own_slots),
            },
        })
    }
}

pub struct Segment {
    logical_first: usize,
    pub(crate) remote: Vec<generate::remote::Session>,
    borders: Borders,
    sender: Option<Layer>,
    helpers: Vec<Engine>,
    twin: Option<halves::Twin>,
    multi: bool,
    incoming: split::Transfer,
    relay_bytes: u64,
    /// A finished result vector for the next download.
    spare: Vec<f32>,
    rollback: u32,
    ctx: Engine,
    layers: Vec<Layer>,
    family: Family,
    state: Vec<(u32, u32)>,
    window: Window,
    max_rows: usize,
    bytes: u64,
    /// Rows of a pass through one layer after the other, or 0.
    pass: usize,
    /// Tiles from which a pass uses the shared expert pool.
    pool_tiles: usize,
}
/// An empty pool loads about 320 experts of Nano in a pass. A layer's own
/// slots keep what earlier tiles and prompts used, but load the rest again
/// for every tile. This is the number of tiles at which the pool loads less.
fn pool_tiles(slots: usize) -> usize {
    match 320usize.checked_sub(slots) {
        None | Some(0) => usize::MAX,
        Some(again) => (320 / again + 1).max(2),
    }
}
impl Drop for Segment {
    fn drop(&mut self) {
        // Peer drivers order source reuse after DMA. Drain that queue even
        // on early exit, including owners with no expert helpers.
        if self.multi {
            let _ = self.ctx.gpu.finish();
            for h in &mut self.helpers {
                let _ = h.gpu.finish();
            }
        }
    }
}
/// A pass stores the residual on device and collects only the feature
/// rows still needed for DFlash2. Each tile owns its four readouts while
/// layers run, including across pool reassignment.
struct SweepTile {
    pos: usize,
    rows: usize,
    offset: u32,
    draft: DraftTile,
    taps: Option<Vec<draft::speculate::Tap>>,
}

impl Segment {
    /// Exact persistent mixer bytes for RDG3/RDG4. This excludes weights,
    /// transient buffers and the extra slot in the CPU reference layout.
    pub(crate) fn state_bytes(&self) -> u64 {
        let h = self.family.config().rnn_heads as u64;
        let s = &self.ctx.s;
        self.layers
            .iter()
            .map(|layer| match layer.block.mixer {
                MixerKind::Attention => 4 * u64::from(s.capacity) * (128 + 128 + 64),
                MixerKind::Recurrent => {
                    4 * h * (704 * u64::from(s.columns) + 64 * 128 * u64::from(s.slots))
                }
            })
            .sum()
    }

    pub fn new(
        stage: &Stage,
        f: Family,
        files: &mut [Gguf],
        limits: Limits,
        multi: bool,
        pci: &mut BTreeSet<Pci>,
    ) -> Result<Self> {
        let first = Borders::default();
        let opened = Opened::new(stage, f, files, limits, multi, pci, first, None)?;
        let host = expert_store::Host::new(opened.paged());
        opened.load(&Mutex::new(files), &host, &|| Ok(()))
    }

    #[cfg(feature = "qualification")]
    #[allow(dead_code)] // Used only by moenet-compare.
    pub(crate) fn audit_fusion(&mut self, enabled: bool) -> Result<()> {
        if !self.helpers.is_empty() || !self.remote.is_empty() || self.ctx.ggml {
            return Err("fusion sweep requires an isolated target segment".into());
        }
        self.reset()?;
        self.ctx.fusion = if enabled {
            graph::Fusion::All
        } else {
            graph::Fusion::Off
        };
        Ok(())
    }

    #[cfg(all(feature = "qualification", feature = "cuda"))]
    pub(crate) fn audit_cuda_profile(&mut self, profile: crate::cuda::Experiments) -> Result<u64> {
        if self.multi
            || self.ctx.ggml
            || !self.ctx.matrix
            || !self.remote.is_empty()
            || !self.helpers.is_empty()
            || self.borders.active()
            || self.layers.iter().any(|l| l.resident.is_some())
        {
            return Err("expected one resident CUDA matrix segment".into());
        }
        self.reset()?;
        let gpu = self
            .ctx
            .gpu
            .cuda_mut()
            .filter(|g| g.capability().0 >= 8)
            .ok_or("expected SM80+ CUDA")?;
        gpu.experiments = profile;
        Ok(self.bytes)
    }

    #[cfg(all(feature = "qualification", feature = "cuda"))]
    pub(crate) fn replay_counts(&mut self) -> Result<[u64; 5]> {
        Ok(self
            .ctx
            .gpu
            .cuda_mut()
            .ok_or("expected CUDA replay")?
            .replay_counts())
    }

    #[cfg(all(feature = "qualification", feature = "cuda"))]
    pub(crate) fn replay_products(&mut self, short: bool, large: bool, reuse: bool) -> Result<()> {
        let gpu = self.ctx.gpu.cuda_mut().ok_or("expected CUDA replay")?;
        gpu.audit_reuse(false)?;
        gpu.audit_products(short, large)?;
        gpu.audit_reuse(reuse)
    }

    pub(crate) fn dispatch_count(&self) -> u64 {
        self.ctx.dispatches
    }

    pub fn audit(&self) -> Result<()> {
        if let Some(pool) = &self.ctx.pool {
            pool.audit();
        }
        if self.relay_bytes != 0 {
            let direct = if self.incoming == split::Transfer::Peer {
                self.relay_bytes
            } else {
                0
            };
            eprintln!(
                "stage_exchange,first,{},peer_bytes,{direct},staged_bytes,{}",
                self.logical_first,
                self.relay_bytes - direct
            );
        }
        for layer in self.layers.iter().chain(&self.sender) {
            if let Some(p) = &layer.parallel {
                p.audit(layer.block.id);
            }
            if let Some(s) = &layer.split {
                s.audit(layer.block.id);
            }
            if let Some(pager) = &layer.resident {
                pager.audit(layer.block.id);
            }
        }
        if let Some(twin) = &self.twin {
            twin.audit();
        }
        if let Some([a, b, c]) = self.ctx.gpu.tile_counts() {
            eprintln!("cuda_tiles,{a},{b},{c}");
        }
        eprintln!(
            "native_rust_segment,{},{},dispatches,{},device_bytes,{}",
            self.layers[0].block.id,
            self.layers.last().unwrap().block.id,
            self.dispatch_count(),
            self.bytes
        );
        for (i, h) in self.helpers.iter().enumerate() {
            if let Some([a, b, c]) = h.gpu.tile_counts() {
                eprintln!("cuda_helper_tiles,{i},{a},{b},{c}");
            }
            eprintln!("native_rust_helper,{i},dispatches,{}", h.dispatches);
        }
        Ok(())
    }
    pub(crate) fn collect_readouts(&mut self, on: bool) {
        self.ctx.taps = on.then(Vec::new);
    }
    pub(crate) fn take_readouts(&mut self) -> Result<Vec<draft::speculate::Tap>> {
        Ok(std::mem::take(
            self.ctx.taps.as_mut().ok_or("readouts disabled")?,
        ))
    }
    #[cfg(all(feature = "cuda", feature = "qualification"))]
    pub(crate) fn set_steps(&mut self, mode: crate::cuda::step::Mode) -> Result<()> {
        self.ctx
            .gpu
            .cuda_mut()
            .ok_or("the step comparison needs a CUDA stage")?
            .set_steps(mode)
    }
    #[cfg(all(feature = "cuda", feature = "qualification"))]
    pub(crate) fn host_cost(&mut self) -> [u64; 3] {
        self.ctx.gpu.cuda_mut().map_or([0; 3], |g| g.host_cost())
    }
    #[cfg(feature = "qualification")]
    pub(crate) fn card(&self) -> String {
        self.ctx.gpu.name().to_string()
    }
    #[cfg(feature = "qualification")]
    pub(crate) fn kernels(&self) -> &'static str {
        if self.ctx.matrix {
            "matrix"
        } else {
            "direct"
        }
    }
    pub fn reset(&mut self) -> Result<()> {
        self.ctx.gpu.finish()?;
        for &(offset, n) in &self.state {
            self.ctx.gpu.write(
                self.ctx.arena,
                offset as usize * 4,
                &vec![0; n as usize * 4],
            )?;
            if self.twin.is_some() {
                let h = &mut self.helpers[0];
                h.gpu
                    .write(h.arena, offset as usize * 4, &vec![0; n as usize * 4])?;
            }
        }
        self.window = Window::seek(0, self.window.capacity, self.rollback);
        Ok(())
    }
    /// For the next connection. Nothing that the last one left is used again.
    pub(crate) fn fresh(&mut self) -> Result<()> {
        for h in &mut self.helpers {
            h.gpu.finish()?;
        }
        self.reset()?;
        for e in std::iter::once(&mut self.ctx).chain(&mut self.helpers) {
            if e.chain.is_some() {
                return Err("a batch is still open".into());
            }
            e.carry = Default::default();
            (e.fed, e.taps) = (None, None);
        }
        if self.window.end != 0 {
            return Err("a stage didn't go back to its start".into());
        }
        self.ctx.gpu.finish()
    }
    pub fn rollback(&mut self, pos: usize) -> Result<()> {
        if !self
            .window
            .rewind(u32::try_from(pos).map_err(|_| "position overflow")?)
        {
            return Err("rollback exceeds window".into());
        }
        Ok(())
    }
    // Both halves start a stage from the same residual.
    fn upload_input(&mut self, pos: usize, rows: usize, input: &[f32]) -> Result<()> {
        let offset = self.residual().1;
        let second = usize::from(self.twin.is_some());
        for e in std::iter::once(&mut self.ctx).chain(self.helpers.iter_mut().take(second)) {
            e.gpu.write(e.arena, offset, raw(input))?;
            e.fed = Some((pos as u32, rows as u32));
        }
        Ok(())
    }
    fn residual(&self) -> (u32, usize) {
        (self.ctx.arena, 4 * self.ctx.s.residual as usize)
    }

    fn peer_from(&mut self, src: &mut Self, bytes: usize) -> Result<bool> {
        let to = self.residual();
        let from = src.residual();
        self.ctx
            .gpu
            .try_peer_copy(to, &mut src.ctx.gpu, from, bytes)
    }

    fn submit_check(&mut self, rows: usize, stride: usize) -> Result<()> {
        self.ctx.op(
            "resid_check",
            rows as u32,
            &[self.ctx.s.residual, self.ctx.s.logits, stride as u32],
        )?;
        self.ctx.gpu.flush()
    }

    fn status(&mut self, rows: usize) -> Result<Vec<u8>> {
        let mut flags = vec![0xff; rows * 4];
        self.ctx
            .gpu
            .read_output(self.ctx.arena, self.ctx.s.logits as usize * 4, &mut flags)?;
        Ok(flags)
    }

    // Probe the actual directed path, including bit preservation and the
    // finite-value reduction. Only dead scratch is touched before the first
    // upload. A queue error or incorrect bytes always abort admission.
    fn probe(&mut self, src: &mut Self) -> Result<bool> {
        let marker: Vec<_> = [
            0x8000_0000u32,
            1,
            0x007f_ffff,
            0x7f7f_ffff,
            0x7f80_0000,
            0xff80_0000,
            0x7f80_0001,
            0,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
        let (a, x) = src.residual();
        let (b, y) = self.residual();
        let mut received = [0; 32];
        src.ctx.gpu.write(a, x, &marker)?;
        self.ctx.gpu.write(b, y, &received)?;
        if !self.peer_from(src, marker.len())? {
            return Ok(false);
        }
        src.submit_check(2, 4)?;
        self.ctx.gpu.read_output(b, y, &mut received)?;
        if received != marker.as_slice() || src.status(2)? != [0, 0, 0, 0, 3, 0, 0, 0] {
            return Err("peer residual probe failed".into());
        }
        Ok(true)
    }

    fn resolve(
        policy: split::Transfer,
        probe: impl FnOnce() -> Result<bool>,
    ) -> Result<split::Transfer> {
        use split::Transfer::*;
        Ok(
            if policy.direct(probe, "required stage peer transfer unavailable")? {
                Peer
            } else {
                Staged
            },
        )
    }

    pub fn connect(stages: &mut [Self]) -> Result<()> {
        let (mut src, tail) = stages.split_first_mut().ok_or("missing stage")?;
        for dst in tail {
            lifetime::boundary()?;
            if src.family != dst.family || src.max_rows != dst.max_rows {
                return Err("incompatible residual geometry".into());
            }
            if dst.twin.is_some() && dst.incoming == split::Transfer::Peer {
                return Err("half_width stages cannot receive a peer residual".into());
            }
            let policy = dst.incoming.between(&src.ctx.gpu, &dst.ctx.gpu);
            dst.incoming = Self::resolve(policy, || dst.probe(src))?;
            src = dst;
        }
        Ok(())
    }

    fn run_layers(
        &mut self,
        pos: usize,
        rows: usize,
        mut incoming: Option<&Message>,
    ) -> Result<()> {
        if let Some(twin) = &mut self.twin {
            if incoming.is_some() {
                return Err("half_width stages have no border".into());
            }
            if !self.remote.is_empty() || self.ctx.taps.is_some() {
                return Err("half_width supports neither remote peers nor DFlash2 yet".into());
            }
            let [h] = self.helpers.as_mut_slice() else {
                return Err("missing second half".into());
            };
            return twin.run(&mut self.ctx, h, &self.layers, pos as u32, rows as u32);
        }
        if !self.remote.is_empty() {
            return generate::remote::run(self, pos, rows, None);
        }
        let d = self.family.config();
        for (i, layer) in self.layers.iter().enumerate() {
            lifetime::boundary()?;
            #[cfg(feature = "qualification")]
            checkpoint::planted_failure()?;
            self.ctx.block(
                layer,
                self.layers.get(i + 1),
                &d,
                pos as u32,
                rows as u32,
                &mut self.helpers,
                incoming.take(),
            )?;
        }
        Ok(())
    }

    fn download(&mut self, words: usize) -> Result<Vec<f32>> {
        let out = std::mem::take(&mut self.spare);
        self.ctx.read_floats_into(self.ctx.s.residual, words, out)
    }

    /// Hand a result back once it is used. The next download writes into it
    /// instead of taking new pages from the system.
    pub fn recycle(&mut self, out: Vec<f32>) {
        self.spare = out;
    }
}

impl Engine {
    fn shift(&mut self, from: u32, to: u32, words: usize) -> Result<()> {
        let words = u32::try_from(words).map_err(|_| "tile too large")?;
        self.op("resid_move", words.div_ceil(4096), &[from, to, words])
    }

    fn read_floats(&mut self, base: u32, words: usize) -> Result<Vec<f32>> {
        self.read_floats_into(base, words, Vec::new())
    }

    // Reusing a large vector avoids thousands of page faults per transfer.
    // `read_output` overwrites every byte or returns an error.
    fn read_floats_into(&mut self, base: u32, words: usize, mut out: Vec<f32>) -> Result<Vec<f32>> {
        out.resize(words, f32::NAN);
        self.read_floats_to(base, &mut out)?;
        Ok(out)
    }

    fn read_floats_to(&mut self, base: u32, out: &mut [f32]) -> Result<()> {
        // SAFETY: every f32 bit pattern is valid and padding-free. The
        // transfer borrows the vector exclusively until read finishes.
        let dst =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), size_of_val(out)) };
        self.gpu.read_output(self.arena, base as usize * 4, dst)?;
        #[cfg(target_endian = "big")]
        for v in &mut *out {
            *v = f32::from_bits(v.to_bits().swap_bytes());
        }
        if !all_finite(out) {
            return Err("nonfinite GPU output".into());
        }
        Ok(())
    }
}

impl Segment {
    #[cfg(feature = "qualification")]
    #[allow(dead_code)] // one-block comparison binary
    pub fn decode(&mut self, pos: usize, input: &[f32]) -> Result<Vec<f32>> {
        Self::pipeline(std::slice::from_mut(self), pos, input)
    }

    pub fn pipeline(stages: &mut [Self], pos: usize, input: &[f32]) -> Result<Vec<f32>> {
        if stages.iter().any(|stage| stage.borders.active()) {
            return Err("border pipeline requires a framed exchange".into());
        }
        Ok(Self::border_pipeline(stages, pos, input, None)?.0)
    }

    /// Whether the connected stages can take overlapped tiles.
    pub(crate) fn admit_overlap(stages: &[Self]) -> Result<()> {
        if stages.iter().enumerate().any(|(i, s)| {
            s.family != stages[0].family
                || s.borders.active()
                || !s.remote.is_empty()
                || s.ctx.taps.is_some()
                || i > 0 && s.incoming != split::Transfer::Staged
        }) {
            return Err("overlapped prefill requires plain staged local links".into());
        }
        Ok(())
    }

    /// Keep every stage busy during a long prompt. Stage i works on tile n
    /// while stage i + 1 works on tile n - 1. One thread owns all queues. Each
    /// residual buffer is rewritten only after its complete download, so the
    /// launches, their order per device and all results equal `pipeline`.
    pub(crate) fn overlap(
        stages: &mut [Self],
        mut next: impl FnMut(Vec<f32>) -> Result<Option<(usize, Vec<f32>)>>,
        mut done: impl FnMut(&mut Self, usize, Vec<f32>) -> Result<Vec<f32>>,
    ) -> Result<()> {
        let family = stages.first().ok_or("missing stage")?.family;
        let d = family.config();
        let stride = d.width * d.streams;
        let count = stages.len();
        Self::admit_overlap(stages)?;
        let mut flight: Vec<Option<(usize, usize)>> = vec![None; count];
        // Waiting for a card, and this thread's other work, in turn per stage.
        let begin = std::time::Instant::now();
        let mut waited = vec![std::time::Duration::ZERO; count];
        let mut spare: Vec<Vec<f32>> = Vec::new();
        let mut open = true;
        while open || flight.iter().any(Option::is_some) {
            // A stage restarts as soon as its own tile is out. The host copy
            // in `carry` lets it run ahead while its successor still works.
            let mut carry = if open {
                next(spare.pop().unwrap_or_default())?
            } else {
                None
            };
            open = carry.is_some();
            for (i, stage) in stages.iter_mut().enumerate() {
                let out = match flight[i].take() {
                    Some((pos, rows)) => {
                        let wait = std::time::Instant::now();
                        stage.ctx.gpu.finish()?;
                        waited[i] += wait.elapsed();
                        let base = stage.ctx.s.residual;
                        let host = stage.ctx.read_floats_into(
                            base,
                            rows * stride,
                            spare.pop().unwrap_or_default(),
                        )?;
                        if !stage.window.append(pos as u32, rows as u32) {
                            return Err("inconsistent stage cursor".into());
                        }
                        Some((pos, host))
                    }
                    None => None,
                };
                // The last stage has to stand still here. `done` may use its
                // scratch memory for logits.
                let out = match out {
                    Some((pos, host)) if i + 1 == count => {
                        spare.push(done(stage, pos, host)?);
                        None
                    }
                    out => out,
                };
                if let Some((pos, input)) = carry {
                    stage.start(pos, &input, stride)?;
                    if i > 0 {
                        stage.relay_bytes += std::mem::size_of_val(&input[..]) as u64;
                    }
                    flight[i] = Some((pos, input.len() / stride));
                    spare.push(input);
                }
                carry = out;
            }
        }
        let waited: Vec<_> = waited.iter().map(|d| d.as_millis()).collect();
        eprintln!(
            "overlap_ms,total,{},waited_per_stage,{waited:?}",
            begin.elapsed().as_millis()
        );
        Ok(())
    }

    /// Whether long prompts pass through one layer after the other here.
    pub(crate) fn sweeps(stages: &[Self]) -> bool {
        matches!(stages, [s] if s.pass > 0 && s.remote.is_empty())
    }

    /// None defers a whole tile until the next pass. A partial row would
    /// write beyond the space charged to this tile in the residual arena.
    fn pass_tile(
        words: usize,
        stride: usize,
        tile: usize,
        pass: usize,
        used: usize,
    ) -> Result<Option<usize>> {
        if words == 0 || !words.is_multiple_of(stride) {
            return Err("invalid tile in a pass".into());
        }
        let n = words / stride;
        if n > tile || n > pass || used > pass {
            return Err("invalid tile in a pass".into());
        }
        Ok((n <= pass - used).then_some(n))
    }

    fn pooled_rows(rows: usize, tiles: usize, least: usize) -> usize {
        if tiles >= least {
            rows
        } else {
            0
        }
    }

    /// Like `overlap` on one card, but a whole pass of tiles goes through a
    /// layer before the next layer begins, so paged experts arrive once per
    /// pass. Each layer sees the same tiles in the same order, so its history
    /// and all results stay the same.
    ///
    /// After a stop the layers may stand at different rows or ahead of the
    /// retired cursor. The caller clears or restores the last saved history.
    ///
    /// Returns rows completed using the shared expert pool, counted once
    /// across all layers. Passes of few tiles use the layer's own slots.
    pub(crate) fn sweep(
        stages: &mut [Self],
        total: usize,
        window: usize,
        mut next: impl FnMut(Vec<f32>) -> Result<Option<(usize, Vec<f32>)>>,
        stopped: impl Fn() -> bool,
        mut done: impl FnMut(&mut Self, usize, Vec<f32>, DraftTile) -> Result<Vec<f32>>,
    ) -> Result<usize> {
        let [stage] = stages else {
            return Err("a pass needs one stage".into());
        };
        if stage.ctx.pool.is_none() || !stage.remote.is_empty() {
            return Err("a pass needs a local expert pool".into());
        }
        let d = stage.family.config();
        let stride = d.width * d.streams;
        let base = stage.ctx.s.residual;
        let mut pooled_rows = 0;
        let mut spare = Vec::new();
        let mut held = next(Vec::new())?;
        while held.is_some() {
            let (mut tiles, mut rows) = (vec![], 0);
            while let Some((pos, input)) = held.take() {
                if pos != stage.window.end as usize + rows {
                    return Err("invalid tile in a pass".into());
                }
                let Some(n) =
                    Self::pass_tile(input.len(), stride, stage.max_rows, stage.pass, rows)?
                else {
                    held = Some((pos, input));
                    break;
                };
                if rows + n > (stage.window.capacity - stage.window.end) as usize {
                    return Err("prompt exceeds the context".into());
                }
                let at = base + (rows * stride) as u32;
                stage
                    .ctx
                    .gpu
                    .write(stage.ctx.arena, at as usize * 4, raw(&input))?;
                let draft = draft_tile(pos, n, total, window).ok_or("invalid draft tile")?;
                tiles.push(SweepTile {
                    pos,
                    rows: n,
                    offset: at,
                    taps: draft.capture.then(Vec::new),
                    draft,
                });
                rows += n;
                held = next(input)?;
            }
            let pooled = Self::pooled_rows(rows, tiles.len(), stage.pool_tiles);
            let whole = stage.pass_layers(&mut tiles, pooled != 0, &d, &stopped);
            // Discard partial captures on failure or cancellation.
            stage.ctx.taps = None;
            stage.ctx.s.residual = base;
            if let Some(pool) = &mut stage.ctx.pool {
                pool.assign(None);
            }
            if !whole? {
                eprintln!("prompt_pass_stopped,{},{rows}", stage.window.end);
                stage.ctx.settle()?;
                return Ok(pooled_rows);
            }
            for SweepTile {
                pos,
                rows: n,
                offset: at,
                draft,
                taps,
            } in tiles
            {
                // A draft commit or readback can take long enough for a
                // stop to arrive after the last layer finished. Never
                // retire another tile or save a state inside a partial pass.
                if stopped() {
                    stage.ctx.settle()?;
                    return Ok(pooled_rows);
                }
                stage.ctx.taps = taps;
                let out = stage
                    .ctx
                    .read_floats_into(at, n * stride, std::mem::take(&mut spare))?;
                if !stage.window.append(pos as u32, n as u32) {
                    return Err("inconsistent pass cursor".into());
                }
                // `done` may read this tile's rows on the card.
                stage.ctx.s.residual = at;
                let used = done(stage, pos, out, draft);
                stage.ctx.s.residual = base;
                spare = used?;
            }
            pooled_rows += pooled;
        }
        Ok(pooled_rows)
    }

    /// Every tile through every layer, layer by layer. False if stopped.
    fn pass_layers(
        &mut self,
        tiles: &mut [SweepTile],
        pooled: bool,
        d: &Config,
        stopped: &impl Fn() -> bool,
    ) -> Result<bool> {
        let mut first = 0;
        while first < self.layers.len() {
            // Blocks without paged experts go along with the next paged one.
            let paged = self.layers[first..]
                .iter()
                .position(|l| l.resident.is_some());
            let end = paged.map_or(self.layers.len(), |n| first + n + 1);
            let group = &self.layers[first..end];
            if let (Some(_), Some(pool)) = (paged, &mut self.ctx.pool) {
                // Few tiles find more in the layer's own slots.
                pool.assign(pooled.then(|| group[group.len() - 1].block.id));
            }
            for tile in tiles.iter_mut() {
                let (pos, rows, at) = (tile.pos, tile.rows, tile.offset);
                if stopped() {
                    return Ok(false);
                }
                self.ctx.s.residual = at;
                self.ctx.taps = tile.taps.take();
                for (i, layer) in group.iter().enumerate() {
                    lifetime::boundary()?;
                    #[cfg(feature = "qualification")]
                    checkpoint::planted_failure()?;
                    self.ctx.block(
                        layer,
                        group.get(i + 1),
                        d,
                        pos as u32,
                        rows as u32,
                        &mut [],
                        None,
                    )?;
                }
                tile.taps = self.ctx.taps.take();
            }
            first = end;
        }
        Ok(true)
    }

    /// Whether every stage had room for the boxes of `overlap_ahead`.
    pub(crate) fn has_boxes(stages: &[Self]) -> bool {
        let fit = stages.iter().all(|s| s.ctx.s.boxes.is_some());
        if stages.iter().any(|s| s.twin.is_some()) {
            eprintln!("overlap_ahead,half_width has no boxes,using overlap 1");
        } else if !fit {
            eprintln!("overlap_ahead,no room for its boxes,using overlap 1");
        }
        fit
    }

    /// Like `overlap`, but a card does not stand still between two tiles.
    /// The input goes to a box on the card while the tile before it still
    /// runs, and that tile's output waits in a second box. Copies inside the
    /// queue take both to and from the residual, so launches, their order
    /// and all results stay the same. At most two tiles per stage are queued.
    ///
    /// `still`: `done` uses the last stage's card, which then has to finish
    /// every tile first.
    pub(crate) fn overlap_ahead(
        stages: &mut [Self],
        still: bool,
        mut next: impl FnMut(Vec<f32>) -> Result<Option<(usize, Vec<f32>)>>,
        mut done: impl FnMut(&mut Self, usize, Vec<f32>) -> Result<Vec<f32>>,
    ) -> Result<()> {
        let family = stages.first().ok_or("missing stage")?.family;
        let d = family.config();
        let stride = d.width * d.streams;
        let count = stages.len();
        if stages.iter().enumerate().any(|(i, s)| {
            s.family != family
                || s.borders.active()
                || !s.remote.is_empty()
                || s.ctx.taps.is_some()
                || s.twin.is_some() // its second card has no box
                || s.ctx.s.boxes.is_none()
                || !s.ctx.gpu.transfers_beside()
                || i > 0 && s.incoming != split::Transfer::Staged
        }) {
            return Err("prompts that run ahead need plain staged links between HIP cards".into());
        }
        // (position, rows, mark behind the copy to the box)
        let mut flight: Vec<Option<(usize, usize, u64)>> = vec![None; count];
        // The mark behind the last use of the input box.
        let mut taken = vec![0; count];
        let begin = std::time::Instant::now();
        let mut waited = vec![std::time::Duration::ZERO; count];
        let mut spare: Vec<Vec<f32>> = Vec::new();
        let mut open = true;
        while open || flight.iter().any(Option::is_some) {
            let mut carry = if open {
                next(spare.pop().unwrap_or_default())?
            } else {
                None
            };
            open = carry.is_some();
            for (i, stage) in stages.iter_mut().enumerate() {
                let last = i + 1 == count;
                let mut queued = None;
                if !(last && still) {
                    queued = stage.queue_ahead(carry.take(), &mut taken[i], &mut spare, i > 0)?;
                }
                let mut out = None;
                if let Some((pos, rows, mark)) = flight[i].take() {
                    let wait = std::time::Instant::now();
                    stage.ctx.gpu.reach(mark)?;
                    waited[i] += wait.elapsed();
                    out = Some((pos, stage.fetch(rows * stride, spare.pop())?));
                }
                // The output box is free again.
                if let Some((pos, rows)) = queued {
                    flight[i] = Some((pos, rows, stage.post(rows * stride)?));
                }
                if last {
                    if let Some((pos, host)) = out.take() {
                        if still {
                            stage.ctx.gpu.finish()?;
                        }
                        spare.push(done(stage, pos, host)?);
                    }
                    if still {
                        queued =
                            stage.queue_ahead(carry.take(), &mut taken[i], &mut spare, i > 0)?;
                        if let Some((pos, rows)) = queued {
                            flight[i] = Some((pos, rows, stage.post(rows * stride)?));
                        }
                    }
                }
                carry = out;
            }
        }
        for stage in stages.iter_mut() {
            stage.ctx.gpu.finish()?;
        }
        let waited: Vec<_> = waited.iter().map(|d| d.as_millis()).collect();
        eprintln!(
            "overlap_ahead_ms,total,{},waited_per_stage,{waited:?}",
            begin.elapsed().as_millis()
        );
        Ok(())
    }

    /// Put a tile behind the work already queued on this card.
    fn queue_ahead(
        &mut self,
        tile: Option<(usize, Vec<f32>)>,
        taken: &mut u64,
        spare: &mut Vec<Vec<f32>>,
        relayed: bool,
    ) -> Result<Option<(usize, usize)>> {
        let Some((pos, input)) = tile else {
            return Ok(None);
        };
        let d = self.family.config();
        let rows = self.accepts(pos, &input, d.width * d.streams)?;
        let [inbox, _] = self.ctx.s.boxes.ok_or("missing transfer box")?;
        lifetime::boundary()?;
        if *taken > 0 {
            self.ctx.gpu.reach(*taken)?;
        }
        self.ctx
            .gpu
            .write_beside(self.ctx.arena, inbox as usize * 4, raw(&input))?;
        self.ctx.shift(inbox, self.ctx.s.residual, input.len())?;
        *taken = self.ctx.gpu.mark()?;
        self.run_layers(pos, rows, None)?;
        if !self.window.append(pos as u32, rows as u32) {
            return Err("inconsistent stage cursor".into());
        }
        if relayed {
            self.relay_bytes += std::mem::size_of_val(&input[..]) as u64;
        }
        spare.push(input);
        Ok(Some((pos, rows)))
    }

    /// Queue the copy of a finished residual to the output box.
    fn post(&mut self, words: usize) -> Result<u64> {
        let [_, outbox] = self.ctx.s.boxes.ok_or("missing transfer box")?;
        self.ctx.shift(self.ctx.s.residual, outbox, words)?;
        self.ctx.gpu.mark()
    }

    /// Read the output box. Its mark must have been reached.
    fn fetch(&mut self, words: usize, spare: Option<Vec<f32>>) -> Result<Vec<f32>> {
        let [_, outbox] = self.ctx.s.boxes.ok_or("missing transfer box")?;
        let mut out = spare.unwrap_or_default();
        out.resize(words, f32::NAN);
        // SAFETY: as in `read_floats_into`.
        let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), words * 4) };
        self.ctx
            .gpu
            .read_beside(self.ctx.arena, outbox as usize * 4, dst)?;
        #[cfg(target_endian = "big")]
        for v in &mut out {
            *v = f32::from_bits(v.to_bits().swap_bytes());
        }
        if !all_finite(&out) {
            return Err("nonfinite GPU output".into());
        }
        Ok(out)
    }

    fn accepts(&self, pos: usize, input: &[f32], stride: usize) -> Result<usize> {
        let rows = input.len() / stride;
        if rows == 0
            || !input.len().is_multiple_of(stride)
            || rows > self.max_rows
            || pos != self.window.end as usize
            || rows > (self.window.capacity - self.window.end) as usize
            || !all_finite(input)
        {
            return Err("invalid device input or cursor".into());
        }
        Ok(rows)
    }

    fn start(&mut self, pos: usize, input: &[f32], stride: usize) -> Result<()> {
        let rows = self.accepts(pos, input, stride)?;
        lifetime::boundary()?;
        self.upload_input(pos, rows, input)?;
        self.run_layers(pos, rows, None)
    }

    pub(crate) fn border_pipeline(
        stages: &mut [Self],
        pos: usize,
        input: &[f32],
        incoming: Option<&Message>,
    ) -> Result<(Vec<f32>, Option<Message>)> {
        let family = stages.first().ok_or("missing stage")?.family;
        let d = family.config();
        let stride = d.width * d.streams;
        let rows = input.len() / stride;
        if !input.len().is_multiple_of(stride)
            || rows == 0
            || stages.iter().any(|s| {
                s.family != family
                    || rows > s.max_rows
                    || pos != s.window.end as usize
                    || rows > (s.window.capacity - s.window.end) as usize
            })
            || !all_finite(input)
        {
            return Err("invalid device input or cursor".into());
        }
        // Reject a missing, malformed or misplaced message before modifying
        // any persistent state. Only the first and last local cards can
        // participate in an inter-worker border exchange.
        for (i, stage) in stages.iter().enumerate() {
            stage
                .borders
                .check_position(i == 0, i + 1 == stages.len())?;
        }
        stages[0].borders.check_message(rows, incoming)?;
        let bytes = std::mem::size_of_val(input);
        let (mut src, tail) = stages.split_first_mut().ok_or("missing stage")?;
        src.upload_input(pos, rows, input)?;
        src.run_layers(pos, rows, incoming)?;
        for dst in tail {
            lifetime::boundary()?;
            match dst.incoming {
                split::Transfer::Peer => {
                    if !dst.peer_from(src, bytes)? {
                        return Err("admitted peer link disappeared".into());
                    }
                    // The source can inspect its residual while the receiver
                    // runs. Never publish or relay the result on failure.
                    src.submit_check(rows, stride)?;
                    dst.run_layers(pos, rows, None)?;
                    if src.status(rows)?.iter().any(|&b| b != 0) {
                        return Err("nonfinite intermediate residual".into());
                    }
                }
                split::Transfer::Staged => {
                    let host = src.download(input.len())?;
                    dst.upload_input(pos, rows, &host)?;
                    src.recycle(host);
                    dst.run_layers(pos, rows, None)?;
                }
                split::Transfer::Auto => return Err("stage link was not admitted".into()),
            }
            dst.relay_bytes += bytes as u64;
            src = dst;
        }
        let outgoing = match (&src.borders.outgoing, &src.sender) {
            (Some(session), Some(sender)) => {
                lifetime::boundary()?;
                Some(src.ctx.send_border(sender, &d, rows as u32, session)?)
            }
            (None, None) => None,
            _ => return Err("inconsistent sender layer".into()),
        };
        let result = src.download(input.len())?;
        for stage in stages {
            if !stage.window.append(pos as u32, rows as u32) {
                return Err("inconsistent stage cursor".into());
            }
        }
        Ok((result, outgoing))
    }
}

#[path = "graph.rs"]
mod graph;

#[cfg(test)]
mod tests {
    use super::{all_finite, layout, Family, Limits};

    #[test]
    fn explicit_expert_pool_requires_one_paged_cuda_stage() {
        let limits = Limits {
            capacity: 4096,
            max_rows: 16,
            max_rollback: 7,
            max_bytes: u64::MAX,
        };
        for f in [Family::Nano, Family::Flash] {
            let mut stage: super::Stage = serde_json::from_value(serde_json::json!({
                "first":0, "end":f.blocks(), "expert_slots":1, "expert_pool_slots":128,
                "device":{"backend":"cuda","index":0,"product":"GPU","budget_mib":512}
            }))
            .unwrap();
            let pass = |s: &super::Stage| s.pass(f, &super::Borders::default(), limits);
            assert_eq!(pass(&stage), Ok(0));
            stage.pass_rows = Some(128);
            assert_eq!(pass(&stage), Ok(128));
            for size in [0, 513] {
                stage.expert_pool_slots = Some(size);
                assert!(pass(&stage).is_err());
            }
            stage.expert_pool_slots = Some(512);
            stage.device.backend = "hip".into();
            assert!(pass(&stage).is_err());
            stage.device.backend = "cuda".into();
            stage.expert_slots = None;
            assert!(pass(&stage).is_err());
        }
    }

    #[test]
    fn pass_needs_local_routed_layers_and_room_beyond_one_tile() {
        use super::{Borders, Stage};
        let edges = Borders::default();
        let limits = Limits {
            capacity: 4096,
            max_rows: 512,
            max_rollback: 7,
            max_bytes: u64::MAX,
        };
        for f in [Family::Nano, Family::Flash] {
            let mut stage: Stage = serde_json::from_value(serde_json::json!({
                "first": 0, "end": f.blocks(), "expert_slots": 128,
                "device": {"backend": "cuda", "index": 0, "product": "GPU", "budget_mib": 512}
            }))
            .unwrap();
            let pass = |s: &Stage| s.pass(f, &edges, limits);
            assert_eq!(pass(&stage), Ok(0));
            for rows in [0, 512, 4097] {
                stage.pass_rows = Some(rows);
                assert!(pass(&stage).is_err());
            }
            stage.pass_rows = Some(4096);
            assert_eq!(pass(&stage), Ok(4096));
            stage.offloaded.push(3..8);
            assert!(pass(&stage).is_err());
            stage.offloaded.clear();
            stage.end = 3;
            assert!(pass(&stage).is_err());
            stage.end = f.blocks();
            stage.expert_slots = None;
            assert!(pass(&stage).is_err());
        }
    }

    #[test]
    fn pass_retires_a_single_draft_suffix_even_across_marks_and_restores() {
        use super::draft_tile;
        for total in [1usize, 511, 512, 2047, 2048, 2049, 2561, 4096, 4115, 131072] {
            for tile in [16, 127, 512, 1024, 4096] {
                for from in [0, total.saturating_sub(2048), total.saturating_sub(17)] {
                    for window in [0, 2048] {
                        let mut cursor = from;
                        let mut captured = 0;
                        let mut enters = 0;
                        for at in (from..total).step_by(tile) {
                            let n = tile.min(total - at);
                            let plan = draft_tile(at, n, total, window).unwrap();
                            if plan.enter {
                                enters += 1;
                                assert!(total - at >= window);
                                cursor = at;
                            }
                            if plan.capture {
                                captured += n;
                            } else if window > 0 {
                                assert!(!plan.feed);
                                assert!(total - (at + n) >= window);
                                continue;
                            }
                            assert_eq!(at, cursor);
                            assert_eq!(plan.feed, at + n < total);
                            // The final tile is fed exactly once, with the anchor in decode.
                            cursor += n;
                        }
                        assert_eq!(cursor, total);
                        assert_eq!(enters, usize::from(window > 0 && total - from >= window));
                        assert!(captured >= window.min(total - from));
                        assert!(captured < window + tile);
                    }
                }
            }
        }
        assert!(draft_tile(0, 0, 1, 0).is_none());
        assert!(draft_tile(usize::MAX - 1, 2, usize::MAX, 2048).is_none());
    }

    #[test]
    fn pass_keeps_tiles_whole_and_counts_single_tile_tails_outside_the_pool() {
        use super::Segment;
        let tile = |words, used| Segment::pass_tile(words, 3, 512, 1024, used);
        for words in [0, 1, 512 * 3 + 1, 513 * 3] {
            assert!(tile(words, 0).is_err());
        }
        assert_eq!(tile(512 * 3, 0), Ok(Some(512)));
        assert_eq!(tile(512 * 3, 512), Ok(Some(512)));
        assert_eq!(Segment::pooled_rows(1024, 2, 2), 1024);
        assert_eq!(tile(3, 1024), Ok(None));
        assert_eq!(tile(3, 0), Ok(Some(1)));
        assert_eq!(Segment::pooled_rows(1, 1, 2), 0);
        assert_eq!(tile(511 * 3, 514), Ok(None));
        assert_eq!(Segment::pooled_rows(514, 2, 2), 514);
        assert_eq!(Segment::pooled_rows(2048, 2, 3), 0);
        assert_eq!([1, 64, 172, 192].map(super::pool_tiles), [2, 2, 3, 3]);
        assert_eq!(super::pool_tiles(512), usize::MAX);
    }

    #[test]
    fn incoming_policy_only_falls_back_on_unsupported_links() {
        use super::{split::Transfer::*, Segment};
        assert_eq!(Segment::resolve(Staged, || panic!()), Ok(Staged));
        assert_eq!(Segment::resolve(Auto, || Ok(false)), Ok(Staged));
        assert!(Segment::resolve(Peer, || Ok(false)).is_err());
        for requested in [Auto, Peer] {
            assert_eq!(Segment::resolve(requested, || Ok(true)), Ok(Peer));
            assert!(Segment::resolve(requested, || Err("queue failed".into())).is_err());
        }
    }

    #[test]
    fn required_incoming_peer_needs_a_matching_predecessor() {
        use super::{split::Transfer, Stage};
        let stage = |backend, transfer| {
            serde_json::from_value::<Stage>(serde_json::json!({
                "first": 1, "end": 2, "transfer": transfer,
                "device": {"backend": backend, "index": 0, "product": "GPU", "budget_mib": 512}
            }))
        };
        for backend in ["cuda", "hip", "intel"] {
            let mut dest = stage(backend, "peer").unwrap();
            let mut src = stage(backend, "auto").unwrap();
            src.first = 0;
            src.end = 1;
            assert!(dest.validate_incoming(None).is_err());
            assert!(dest.validate_incoming(Some(&src)).is_ok());
            src.device.backend = "metal".into();
            assert!(dest.validate_incoming(Some(&src)).is_err());
            dest.transfer = Transfer::Auto;
            assert!(dest.validate_incoming(Some(&src)).is_ok());
        }
        assert!(stage("cuda", "unsupported").is_err());
    }

    // Covers all DPAS row counts, both packed weight layouts, unaligned
    // tails and tiny CUDA grids. The direct control is on the same GPU.
    #[test]
    #[ignore = "requires idle native matrix GPU"]
    fn native_projection_tails() -> super::Result<()> {
        use super::{raw, Engine, Gpu, Shape};
        let backend =
            std::env::var("MOENET_TEST_BACKEND").map_err(|_| "set MOENET_TEST_BACKEND")?;
        let index = std::env::var("MOENET_TEST_DEVICE")
            .unwrap_or_else(|_| "0".into())
            .parse()
            .map_err(|_| "invalid device")?;
        let mut gpu = Gpu::open(&backend, index)?;
        if !gpu.select_path("auto")? {
            return Err("requires native matrix path".into());
        }
        let plan = layout(
            0..0,
            Family::Nano,
            Limits {
                capacity: 4096,
                max_rows: 16,
                max_rollback: 7,
                max_bytes: u64::MAX,
            },
        )?;
        let s = plan.s;
        crate::arena_map::publish(plan.words)?;
        let arena = gpu.alloc(plan.words as usize * 4)?;
        let dummy = gpu.alloc(4)?;
        let mut e = Engine {
            gpu,
            arena,
            dummy,
            s,
            taps: None,
            ggml: false,
            dispatches: 0,
            shared_from: 0,
            fusion: super::graph::Fusion::All,
            chain: None,
            carry: Default::default(),
            fed: None,
            pool: None,
            matrix: false,
        };
        let x: Vec<_> = (0..16 * 128)
            .map(|i| ((i * 137 % 89) as f32 - 38.0) / 32.0)
            .collect();
        let guard = [0xa5; 16 * 128 * 4];
        for n in [72, 77, 80] {
            let shape = Shape {
                name: "tail",
                k: 128,
                n,
                m: 1,
                linear: true,
            };
            for (kind, block) in [(8, 34), (39, 17)] {
                let mut bytes: Vec<u8> = (0..4 * n * block)
                    .map(|i| (i * 193 + i / 31) as u8)
                    .collect();
                for (i, b) in bytes.chunks_exact_mut(block).enumerate() {
                    if kind == 8 {
                        b[..2].copy_from_slice(&(0x3000u16 + (i % 101) as u16).to_le_bytes());
                    } else {
                        b[0] = 121 + (i % 7) as u8;
                    }
                }
                e.matrix = false;
                let direct = e.upload(&shape, kind, &bytes, None)?;
                e.matrix = true;
                let matrix = e.upload(&shape, kind, &bytes, None)?;
                e.gpu.write(arena, s.latent as usize * 4, raw(&x))?;
                for rows in 1..=9 {
                    let mut reference = guard;
                    let mut actual = guard;
                    for (use_matrix, m, out) in [
                        (false, &direct, &mut reference),
                        (true, &matrix, &mut actual),
                    ] {
                        e.matrix = use_matrix;
                        e.gpu.write(arena, s.products as usize * 4, &guard)?;
                        e.project(m, s.latent, s.products, 128, rows, 0, false)?;
                        e.gpu.read(arena, s.products as usize * 4, out)?;
                    }
                    assert_eq!(
                        actual.iter().zip(reference).position(|(&a, b)| a != b),
                        None,
                        "kind={kind} n={n} rows={rows}"
                    );
                    for (i, v) in actual.chunks_exact(4).enumerate() {
                        assert_eq!(v == [0xa5; 4], i / 128 >= rows as usize || i % 128 >= n);
                    }
                }
            }
        }
        e.gpu.finish()?;
        if let Some(tiles) = e.gpu.tile_counts() {
            assert_eq!(tiles.iter().sum::<u64>(), 54);
            eprintln!("cuda_tiles,{},{},{}", tiles[0], tiles[1], tiles[2]);
        }
        // Validate the live GPU sort independently of projection values.
        // Reuse the arena without clearing across a shrinking sequence, so
        // any leaked record counts would activate jobs from an earlier run.
        let (_, scratch, records) = crate::matrix_bounds::grouped_layout(40960).unwrap();
        e.s.ids = 0;
        e.s.groups = 40960;
        e.arena = e.gpu.alloc((40960 + scratch + records) as usize * 4)?;
        for rows in [4096, 2048, 1024, 513, 512, 257, 128, 64, 33, 17] {
            let jobs = rows * 10;
            let limit = crate::matrix_bounds::grouped_limit(jobs, 512).unwrap();
            for pattern in 0..4 {
                let mut bins = vec![Vec::new(); 512];
                let mut ids = Vec::new();
                for j in 0..jobs {
                    let expert = match pattern {
                        0 => (j * 173) % 512,
                        1 => j % 10,
                        2 if j % 5 == 0 => (j * 199) % 512,
                        _ => u32::MAX,
                    };
                    ids.extend_from_slice(&expert.to_le_bytes());
                    if expert < 512 {
                        bins[expert as usize].push(j);
                    }
                }
                e.gpu.write(e.arena, 0, &ids)?;
                e.group(rows)?;
                let mut output = vec![0; limit as usize * 40];
                e.gpu.read(e.arena, e.s.groups as usize * 4, &mut output)?;
                let mut records = output.chunks_exact(40);
                for (id, bin) in bins.iter().enumerate() {
                    for expected in bin.chunks(8) {
                        let mut record = records
                            .next()
                            .unwrap()
                            .chunks_exact(4)
                            .map(|v| u32::from_le_bytes(v.try_into().unwrap()));
                        assert_eq!(record.next(), Some(id as u32));
                        assert_eq!(record.next(), Some(expected.len() as u32));
                        assert!(record.take(expected.len()).eq(expected.iter().copied()));
                    }
                }
                assert!(records.all(|v| v[4..8] == [0; 4]));
            }
        }
        e.gpu.finish()?;
        Ok(())
    }

    #[test]
    fn packed_expert_workspace_is_isolated() -> moenet_reference::Result<()> {
        for family in [Family::Nano, Family::Flash] {
            let d = family.config();
            for r in [1u32, 4, 16, 17, 128, 256, 512, 1024, 4096] {
                let plan = layout(
                    0..0,
                    family,
                    Limits {
                        capacity: 4096,
                        max_rows: r as usize,
                        max_rollback: 7,
                        max_bytes: u64::MAX,
                    },
                )?;
                let s = plan.s;
                assert_eq!(s.expert.is_some(), crate::driver::r9700::pack_requested()?);
                if let Some(a) = s.expert {
                    let latent = d.latent as u32;
                    let hidden = d.expert_width as u32;
                    assert_eq!((a.rows, a.latent), (r, latent));
                    assert!(s.partials + s.partial_words <= s.products);
                    assert!(s.products + r * 10 * latent <= a.input);
                    assert!(a.input + r * (latent / 32) * 9 <= a.codes);
                    assert!(a.codes + r * 10 * hidden / 4 <= a.scales);
                    assert!(a.scales + r * 10 * hidden / 32 <= a.mapped_ids);
                    assert!(a.mapped_ids + r * 10 <= plan.words);
                    for h in [hidden, hidden / 2] {
                        let (offset, blocks) =
                            super::graph::bounds::expert_pack(r, latent, h).unwrap();
                        assert!(a.input + offset + r * (latent / 32) <= a.codes);
                        assert!(
                            a.codes + 8 * blocks <= a.scales && a.scales + blocks <= a.mapped_ids
                        );
                        // At least one full MXFP4 panel fits even for one token.
                        assert!((a.mapped_ids - a.codes) * 4 >= (h / 32) * 272);
                    }
                }
            }
        }
        Ok(())
    }
    #[test]
    fn upload_prefix_never_covers_inactive_products_or_state() {
        for family in [Family::Nano, Family::Flash] {
            for max_rows in 1..=16 {
                let plan = layout(
                    0..1,
                    family,
                    Limits {
                        capacity: 4096,
                        max_rows,
                        max_rollback: 7,
                        max_bytes: u64::MAX,
                    },
                )
                .unwrap();
                let s = plan.s;
                assert!(s.products >= s.partials);
                let end = s.products + (max_rows * 10 * family.config().latent) as u32;
                for layer in plan.layers {
                    assert!(layer.persistent.iter().all(|&x| x == 0 || x >= end));
                    assert!(layer.vectors.values().all(|&x| x >= end));
                }
            }
        }
    }

    #[test]
    fn finite_reduction_matches_ieee_for_every_exponent_and_tail() {
        for exp in 0..=255 {
            for sign_and_fraction in [0, 1, 0x7f_ffff, 0x8000_0000, 0x8040_0001, 0x807f_ffff] {
                let mut x = [f32::MIN; 33];
                let v = f32::from_bits(exp << 23 | sign_and_fraction);
                for i in [0, 15, 31, 32] {
                    x[i] = v;
                    assert_eq!(all_finite(&x), v.is_finite());
                    x[i] = -0.;
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "grouped_tests.rs"]
mod grouped_tests;
#[cfg(test)]
#[path = "sequence_tests.rs"]
mod sequence_tests;

impl Stage {
    /// Whether the stage runs whole blocks on one card.
    pub(crate) fn plain(&self) -> bool {
        self.helpers.is_empty() && self.expert_slots.is_none()
    }
    pub(crate) fn wants_peer(&self) -> bool {
        self.transfer == split::Transfer::Peer
    }
    /// Whether the cards and their layout are like those in which
    /// `online,precise` attention passed the paired 840 questions.
    pub(crate) fn scored(&self) -> bool {
        !self.halved() && self.cards().all(|c| c.backend == "hip")
    }
    /// Whether two cards share every block of this stage.
    pub(crate) fn halved(&self) -> bool {
        self.helpers.iter().any(|h| h.half_width)
    }
}

#[test]
fn transfer_boxes_never_cost_a_stage_its_place() -> Result<()> {
    let limits = Limits {
        capacity: 4096,
        max_rows: 1024,
        max_rollback: 16,
        max_bytes: u64::MAX,
    };
    let d = Family::Nano.config();
    let words = (limits.max_rows * d.width * d.streams) as u32;
    let plain = layout(0..2, Family::Nano, limits)?;
    let used = 4 + 4 * u64::from(plain.words);
    let (first, middle) = reserve(plain.words, u64::from(words)).unwrap();
    let (second, last) = reserve(middle, u64::from(words)).unwrap();
    let full = 4 + 4 * u64::from(last);
    // The boxes alone would fit, but not together with a vocabulary head.
    let head = 816 << 20;
    for (budget, later, fits) in [
        (full, 0, true),
        (full - 1, 0, false),
        (used, 0, false),
        (full + head, head, true),
        (full + head - 1, head, false),
        (full, head, false),
        (used + head, head, false),
        (u64::MAX, u64::MAX, false),
    ] {
        let (mut plan, mut bytes) = (layout(0..2, Family::Nano, limits)?, used);
        plan.add_boxes(Family::Nano.config(), limits, &mut bytes, later, budget);
        let (boxes, end, total) = if fits {
            (Some([first, second]), last, full)
        } else {
            (None, plain.words, used)
        };
        assert_eq!((plan.s.boxes, plan.words, bytes), (boxes, end, total));
        // So a plan that fits without the boxes is never refused for them.
        assert!(bytes.saturating_add(later) <= budget || used.saturating_add(later) > budget);
    }
    Ok(())
}

/// A 16 GB card with 182 MiB beside the plan and the reserve: the stage
/// loaded, then the vocabulary head had no room.
#[test]
fn a_plan_that_only_fails_after_loading_is_refused_before() {
    let (free, mib) = (16_972_251_136u64, 1u64 << 20);
    let plan = |spare: u64, runtime| admit_load(free, free - HEADROOM - spare * mib, runtime);
    assert!(plan(382, 40 * HIP_BLOCK_DOT)
        .unwrap_err()
        .contains("18 MiB more"));
    assert!(plan(400, 40 * HIP_BLOCK_DOT).is_ok());
    assert!(admit_load(free, u64::MAX, 0).is_err());
}

/// Figures from one R9700. The first plan passed a check without the
/// runtime's share and then failed once the whole target had loaded.
#[test]
fn a_draft_beside_the_target_leaves_room_for_the_runtime() -> Result<()> {
    let card = |backend: &str, budget: u64| -> Result<Card> {
        let c =
            serde_json::json!({"backend":backend,"index":1,"product":"test","budget_mib":budget});
        serde_json::from_value(c).map_err(|e| e.to_string())
    };
    let (free, target) = (33_617_346_560u64, 26_682_685_416u64);
    let fits = |backend: &str, budget: u64| -> Result<bool> {
        let c = card(backend, budget)?;
        Ok(c.admit_beside([(&c, target)], free - HEADROOM).is_ok())
    };
    assert!(!fits("hip", 4390)?);
    assert!(fits("hip", 4150)?);
    assert!(fits("cuda", 4390)?);
    // A target on another card takes nothing here.
    let (draft, mut other) = (card("hip", 4390)?, card("hip", 1)?);
    other.index = 0;
    draft.admit_beside([(&other, u64::MAX)], free - HEADROOM)
}
