//! Local resident planning for explicit expert sets. Mirrors the typed
//! planning semantics of resident-exact.mjs through cb80372, plus the
//! prefill headroom and tie-break improvements in 93f0dea. Counts stay on the
//! coordinator. The output is a logical proposal, not a device binding.
use crate::binding::{Backend, Worker};
use crate::placement::{IPC_BYTES, MARGIN_BYTES};
use crate::pricing::{self, Card, Link, Load, Phase, Profile};
use crate::{Family, Pool, Result};
use std::collections::{BTreeMap, BTreeSet};

const N: usize = 512;
const TILE: usize = 32;
const HEADER: usize = 180;
const PREFIX: usize = 44;
const TEXT_LIMIT: usize = 30_000;
const LIMIT_US: i64 = 600_000_000;
const IPC: i64 = IPC_BYTES as i64;
const MARGIN: i64 = MARGIN_BYTES as i64;
const SAFE: u64 = (1 << 53) - 1;
type Key = (u32, u32);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fixed {
    pub site: u32,
    pub from: u32,
    pub to: u32,
    /// One-based routed ordinal, not native block number.
    pub layer: usize,
    pub ids: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct Policy {
    pub max_helpers: usize,
    pub max_experts: usize,
    /// Empty selects every sufficiently observed layer.
    pub layers: Vec<usize>,
    /// Nonempty fixes the whole assignment. No automatic extras.
    pub fixed: Vec<Fixed>,
    /// Defaults to false. Mixing implementations can change output bits.
    pub inexact: bool,
    /// Select a measured 8/16-row prefill variant when available.
    pub prefill_rows: Option<usize>,
}
impl Default for Policy {
    fn default() -> Self {
        Self {
            max_helpers: 2,
            max_experts: 480,
            layers: vec![],
            fixed: vec![],
            inexact: false,
            prefill_rows: None,
        }
    }
}

/// Logical active worker. Caller checks unique PCI bindings, native ordinals,
/// model layout and backend support before supplying this inventory.
#[derive(Debug, Clone, Copy)]
pub struct Stage<'a> {
    pub site: u32,
    pub id: u32,
    pub first_layer: usize,
    pub last_layer: usize,
    /// Before any exact moves, IPC charges or the 512 MiB reserve.
    pub spare_bytes: i64,
    pub worker: Worker<'a>,
    pub nano_split: bool,
    pub expert_ipc: bool,
}

impl Stage<'_> {
    fn key(&self) -> Key {
        (self.site, self.id)
    }
    pub fn eligible(&self, model: Family) -> bool {
        self.worker.pool_worker()
            && self.expert_ipc
            && match model {
                Family::Nano => self.nano_split,
                Family::Flash => self.worker.flash_ipc,
            }
    }
    fn mixed(&self, other: &Self) -> bool {
        let (a, b) = (self.worker, other.worker);
        a.backend != b.backend || a.arch != b.arch || a.path != b.path
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Move {
    pub site: u32,
    pub from: u32,
    pub to: u32,
    pub layer: usize,
    pub ids: Vec<u32>,
    pub bytes: u64,
    pub inexact: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub model: Family,
    pub digest: [u8; 32],
    pub moves: Vec<Move>,
    /// Arrays follow active stage order. Margins are separate from IPC bytes.
    pub deltas: Vec<i64>,
    pub ipc: Vec<u64>,
    pub cost_us: Vec<i64>,
    pub prefill_us: Vec<i64>,
    pub service_delta_us: Vec<i64>,
}

/// Partition input for one calibrated card. Contains no deployable moves.
/// Cost fields are signed adjustments to whole-layer prices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedCost {
    model: Family,
    pub site: u32,
    pub id: u32,
    /// Inclusive one-based routed ordinals that the card must own.
    pub owner_layers: Option<(usize, usize)>,
    pub delta_bytes: i64,
    pub ipc_bytes: u64,
    pub cost_us: i64,
    pub prefill_us: i64,
    pub service_delta_us: i64,
}

impl FixedCost {
    /// Required bytes for the zero-based half-open interval [start, start + count).
    /// Return None for invalid ownership, arithmetic or prior reservations.
    /// Nano may already have withheld some of the once-per-device safety margin.
    pub fn need(
        &self,
        start: usize,
        count: usize,
        whole_bytes: u64,
        withheld_margin_bytes: u64,
    ) -> Option<u64> {
        let end = start.checked_add(count)?;
        if count == 0
            || end > self.model.routed().len()
            || self
                .owner_layers
                .is_some_and(|(first, last)| start >= first || end < last)
            || withheld_margin_bytes > MARGIN_BYTES
            || self.model == Family::Flash && withheld_margin_bytes != 0
        {
            return None;
        }
        let margin = if self.ipc_bytes == 0 {
            0
        } else {
            MARGIN_BYTES - withheld_margin_bytes
        };
        whole_bytes
            .checked_add_signed(self.delta_bytes)?
            .checked_add(self.ipc_bytes)?
            .checked_add(margin)
    }
}

impl Plan {
    /// Materialize CPU lanes in move order, keyed by native block number.
    /// Explicit sets can be noncontiguous. Revalidate even a modified plan.
    pub fn pools(&self) -> Result<BTreeMap<usize, Pool>> {
        let mut layers = BTreeMap::new();
        for m in &self.moves {
            let Some(&block) = self
                .model
                .routed()
                .get(m.layer.checked_sub(1).ok_or("zero layer")?)
            else {
                return Err("invalid layer".into());
            };
            let (site, from, helpers, lists, count) = layers
                .entry(block)
                .or_insert_with(|| (m.site, m.from, BTreeSet::new(), Vec::new(), 0));
            if *site != m.site
                || *from != m.from
                || m.from == m.to
                || !helpers.insert(m.to)
                || m.ids.is_empty()
                || m.ids.len() > 480 - *count
                || m.bytes != m.ids.len() as u64 * expert_bytes(self.model) as u64
            {
                return Err("invalid explicit assignment".into());
            }
            *count += m.ids.len();
            lists.push(m.ids.clone());
        }
        layers
            .into_iter()
            .map(|(block, (_, _, _, lists, _))| Ok((block, Pool::explicit(512, &lists)?)))
            .collect()
    }
}

fn expert_bytes(model: Family) -> i64 {
    let d = model.config();
    (2 * d.latent * d.expert_width * 17 / 32) as i64
}

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Usage {
    pub(crate) jobs: f64,
    pub(crate) reads: f64,
}

impl Usage {
    pub(crate) fn add(&mut self, x: Self) {
        self.jobs += x.jobs;
        self.reads += x.reads;
    }
    fn rounded(self) -> Self {
        Self {
            jobs: (self.jobs * 1e6).round() / 1e6,
            reads: (self.reads * 1e6).round() / 1e6,
        }
    }
    pub(crate) fn cost(self, card: &Card, bytes: f64) -> f64 {
        (self.reads * bytes / (1000. * card.memory_gb_per_s))
            .max(self.jobs * bytes * (64. / 17.) / (1e6 * card.compute_tops))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Group {
    pub(crate) ids: Vec<u32>,
    pub(crate) by_shape: Vec<Usage>,
}
impl Group {
    fn empty(n: usize) -> Self {
        Self {
            ids: vec![],
            by_shape: vec![Usage::default(); n],
        }
    }
    fn append(&mut self, other: &Self) {
        self.ids.extend_from_slice(&other.ids);
        for (a, b) in self.by_shape.iter_mut().zip(&other.by_shape) {
            a.add(*b);
        }
    }
    fn text(&self) -> usize {
        self.ids
            .iter()
            .map(|&id| {
                if id < 10 {
                    2
                } else if id < 100 {
                    3
                } else {
                    4
                }
            })
            .sum()
    }
}
#[derive(Debug, Clone)]
pub(crate) struct Bank {
    pub(crate) tiles: Vec<Group>,
    pub(crate) totals: Vec<Usage>,
}

/// Weight each observed batch once. Unmarked inference is the first
/// fallback, and only then do all available phases contribute.
fn weights(loads: &[Load], phase: Phase) -> Vec<f64> {
    let prefer = [phase, Phase::Inference]
        .into_iter()
        .find(|p| loads.iter().any(|l| l.phase == *p));
    let mut weights: Vec<_> = loads
        .iter()
        .map(|l| {
            if prefer.is_none_or(|p| l.phase == p) {
                l.weight
            } else {
                0.
            }
        })
        .collect();
    let total = weights.iter().sum::<f64>();
    for w in &mut weights {
        *w /= total;
    }
    weights
}

struct Demand {
    weighted: [Usage; N],
    loads: Vec<Vec<Usage>>,
}

fn gather(profiles: &[Profile], block: usize, mix: &[Load], min: u64) -> Option<Demand> {
    let samples = profiles
        .iter()
        .flat_map(|p| &p.records)
        .filter(|r| r.block() == block)
        .filter_map(|r| {
            let k = mix
                .iter()
                .position(|s| (s.phase, s.rows) == r.batch_shape())?;
            Some((k, r.counts()))
        });
    let mut counts = vec![0u64; mix.len()];
    for (k, sample) in samples.clone() {
        counts[k] = counts[k].checked_add(sample.batches)?;
    }
    if counts.iter().any(|&n| n < min) {
        return None;
    }
    let total = mix.iter().map(|s| s.weight).sum::<f64>();
    let mut weighted = [Usage::default(); N];
    let mut loads = vec![vec![Usage::default(); N]; mix.len()];
    for (k, sample) in samples {
        let h = sample.histograms.as_ref()?;
        let n = counts[k] as f64;
        // The JS compiler accumulates rank scores per snapshot in input
        // order. Weighting the normalized loads later changes binary64 ties
        // and can select a different ID at a 32-expert boundary.
        let scale = mix[k].weight / total / n;
        for (i, (x, y)) in weighted.iter_mut().zip(&mut loads[k]).enumerate() {
            let jobs = sample.activations[i] as f64;
            let reads = h.batch_presence[i] as f64;
            x.jobs += jobs * scale;
            x.reads += reads * scale;
            y.jobs += jobs / n;
            y.reads += reads / n;
        }
    }
    Some(Demand { weighted, loads })
}

fn aggregate(ids: Vec<u32>, by_shape: &[Vec<Usage>], round: bool) -> Group {
    let by_shape = by_shape
        .iter()
        .map(|xs| {
            let mut x = Usage::default();
            for &id in &ids {
                x.add(xs[id as usize]);
            }
            if round {
                x.rounded()
            } else {
                x
            }
        })
        .collect();
    Group { ids, by_shape }
}

/// Build a bank using the same validated profile mix as the price compiler.
pub(crate) fn build_bank(
    profiles: &[Profile],
    block: usize,
    mix: &[Load],
    min: u64,
) -> Option<Bank> {
    gather(profiles, block, mix, min).as_ref().map(rank_tiles)
}

fn rank_tiles(demand: &Demand) -> Bank {
    let Demand { weighted, loads } = demand;
    let mut order: Vec<u32> = (0..N as u32).collect();
    order.sort_by(|&a, &b| {
        let (x, y) = (weighted[a as usize], weighted[b as usize]);
        x.jobs
            .total_cmp(&y.jobs)
            .then(x.reads.total_cmp(&y.reads))
            .then(a.cmp(&b))
    });
    let tiles: Vec<_> = order
        .chunks_exact(TILE)
        .map(|ids| aggregate(ids.to_vec(), loads, true))
        .collect();
    let mut totals = vec![Usage::default(); loads.len()];
    for tile in &tiles {
        for (a, b) in totals.iter_mut().zip(&tile.by_shape) {
            a.add(*b);
        }
    }
    Bank { tiles, totals }
}

/// Math.round rounds ties toward positive infinity, including negative deltas.
fn round_us(t: f64) -> i64 {
    if !t.is_finite() || t.abs() > SAFE as f64 {
        return i64::MAX;
    }
    let f = t.floor();
    f as i64 + i64::from(t - f >= 0.5)
}

fn micros(t: f64) -> Result<i64> {
    if !t.is_finite() || t < 0. || t.round() > LIMIT_US as f64 {
        return Err("invalid exact timing".into());
    }
    Ok((t.round() as i64).max(1))
}

pub struct Catalog {
    model: Family,
    digest: [u8; 32],
    policy: Policy,
    cards: Vec<Card>,
    links: Vec<Link>,
    banks: BTreeMap<usize, Bank>,
    fixed: Vec<Group>,
    verify: Vec<f64>,
    prompt: Vec<f64>,
    generation_us: Vec<Vec<i64>>,
    prompt_us: Vec<Vec<i64>>,
    handoff: BTreeMap<(usize, usize), i64>,
    reference: Vec<BTreeMap<usize, f64>>,
}

impl Catalog {
    /// Consume checked private counts. No split is inferred for a bank with
    /// a missing histogram or a missing measured phase/width.
    pub fn compile(
        model: Family,
        profiles: &[Profile],
        digest: [u8; 32],
        min: u64,
        cards: &[Card],
        links: &[Link],
        policy: &Policy,
    ) -> Result<Self> {
        let count = model.routed().len();
        let mut layers = BTreeSet::new();
        if !(1..count).contains(&policy.max_helpers)
            || !(1..=480).contains(&policy.max_experts)
            || policy
                .layers
                .iter()
                .any(|&l| !(1..=count).contains(&l) || !layers.insert(l))
            || policy.fixed.len() > count * policy.max_helpers
            || policy.prefill_rows.is_some_and(|r| !(1..=16).contains(&r))
            || !links.iter().any(|l| l.split.is_some())
        {
            return Err("invalid exact policy".into());
        }
        // Validate directed rates and profile identity with the existing
        // pricing compiler. Exact IDs never reuse suffix timing deltas.
        let mut handoffs = links.to_vec();
        for l in &mut handoffs {
            l.split = None;
        }
        pricing::price(model, profiles, digest, min, cards, &handoffs)?;
        let mut loads = pricing::workloads(model, profiles, digest, min)?;
        if let Some(width @ (8 | 16)) = policy.prefill_rows {
            if loads[0]
                .iter()
                .any(|x| x.phase == Phase::Prefill && x.rows == width)
            {
                for block in &mut loads {
                    block.retain(|x| x.phase != Phase::Prefill || x.rows == width);
                }
            }
        }
        let mix = &loads[0];
        let verify = weights(mix, Phase::Verify);
        let prompt = weights(mix, Phase::Prefill);
        let mut banks = BTreeMap::new();
        let mut fixed: Vec<Option<Group>> = vec![None; policy.fixed.len()];
        let mut partners = BTreeMap::<Key, BTreeSet<u32>>::new();
        for (k, &block) in model.routed().iter().enumerate() {
            let layer = k + 1;
            let requests: Vec<_> = policy
                .fixed
                .iter()
                .enumerate()
                .filter(|(_, m)| m.layer == layer)
                .collect();
            if (!layers.is_empty() && !layers.contains(&layer))
                || (!policy.fixed.is_empty() && requests.is_empty())
            {
                continue;
            }
            let Some(demand) = gather(profiles, block, mix, min) else {
                continue;
            };
            let mut used = BTreeSet::new();
            let mut targets = BTreeSet::new();
            let mut owner = None;
            for (i, m) in requests {
                let from = (m.site, m.from);
                let to = (m.site, m.to);
                let helpers = partners.entry(from).or_default();
                helpers.insert(m.to);
                if owner.replace(from).is_some_and(|o| o != from)
                    || !targets.insert(m.to)
                    || helpers.len() > policy.max_helpers
                    || m.ids.is_empty()
                    || m.ids.len() > policy.max_experts - used.len()
                    || m.ids.windows(2).any(|p| p[0] >= p[1])
                    || m.ids.iter().any(|&id| id >= N as u32 || !used.insert(id))
                    || !links.iter().any(|l| {
                        l.split.is_some()
                            && (cards[l.from].site, cards[l.from].id) == from
                            && (cards[l.to].site, cards[l.to].id) == to
                    })
                {
                    return Err("invalid fixed expert map or link".into());
                }
                fixed[i] = Some(aggregate(m.ids.clone(), &demand.loads, false));
            }
            banks.insert(layer, rank_tiles(&demand));
        }
        if banks.is_empty() || layers.iter().any(|l| !banks.contains_key(l)) {
            return Err("insufficient exact activation coverage".into());
        }
        let fixed = fixed
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or("unpriced fixed layer")?;
        let bytes = expert_bytes(model) as f64;
        let mut generation_us = vec![];
        let mut prompt_us = vec![];
        let mut reference = vec![];
        for card in cards {
            let whole = |x: &Load| {
                let (jobs, reads) = x.jobs_and_reads();
                Usage { jobs, reads }.cost(card, bytes)
            };
            let times = |w: &[f64]| {
                loads
                    .iter()
                    .map(|block| {
                        micros(
                            card.base_ms.unwrap_or(0.) * 1000.
                                + block.iter().zip(w).map(|(x, p)| whole(x) * p).sum::<f64>(),
                        )
                    })
                    .collect::<Result<Vec<_>>>()
            };
            generation_us.push(times(&verify)?);
            prompt_us.push(times(&prompt)?);
            let mut by_width = BTreeMap::new();
            for x in mix {
                by_width.entry(x.rows).or_insert_with(|| {
                    loads
                        .iter()
                        .map(|block| {
                            let same: Vec<_> =
                                block.iter().copied().filter(|s| s.rows == x.rows).collect();
                            same.iter()
                                .zip(weights(&same, Phase::Prefill))
                                .map(|(s, p)| whole(s) * p)
                                .sum::<f64>()
                        })
                        .sum::<f64>()
                        / count as f64
                });
            }
            reference.push(by_width);
        }
        let d = model.config();
        let mut handoff = BTreeMap::new();
        for link in links {
            let us = link.latency_us
                + mix
                    .iter()
                    .zip(&prompt)
                    .map(|(s, p)| {
                        p * (16 + 4 * s.rows * d.width * d.streams) as f64
                            / (1000. * link.bandwidth_gb_per_s)
                    })
                    .sum::<f64>();
            handoff.insert((link.from, link.to), micros(us)?);
        }
        Ok(Self {
            model,
            digest,
            policy: policy.clone(),
            cards: cards.to_vec(),
            links: links.to_vec(),
            banks,
            fixed,
            verify,
            prompt,
            generation_us,
            prompt_us,
            handoff,
            reference,
        })
    }

    /// Add the measured non-expert residual once to both phase estimates.
    /// Consume the catalog so applying a second calibration cannot double count it.
    pub fn calibrated(mut self, rows: usize, measured_ms: &[Option<f64>]) -> Result<Self> {
        if measured_ms.len() != self.cards.len() || !(1..=16).contains(&rows) {
            return Err("wrong calibration width or roster".into());
        }
        for (i, &sample) in measured_ms.iter().enumerate() {
            let Some(ms) = sample else { continue };
            if !(ms > 0. && ms <= 1e6) {
                return Err("invalid calibration sample".into());
            }
            if self.cards[i].base_ms.is_some() {
                continue;
            }
            let Some(&us) = self.reference[i].get(&rows) else {
                continue;
            };
            let base = round_us(ms * 1000. - us).max(0);
            for times in [&mut self.generation_us[i], &mut self.prompt_us[i]] {
                for t in times {
                    *t += base;
                    if *t > LIMIT_US {
                        return Err("calibration outside timing range".into());
                    }
                }
            }
            self.cards[i].base_ms = Some(base as f64 / 1000.);
        }
        Ok(self)
    }

    pub fn phase_prices(&self, card: usize) -> Option<(&[i64], &[i64])> {
        Some((self.generation_us.get(card)?, self.prompt_us.get(card)?))
    }

    /// Price fixed expert sets before choosing layer intervals. Only the
    /// identity and capabilities of each stage are inputs here. Supplied
    /// bounds and spare memory are ignored. A candidate still needs
    /// `choose` with its actual disjoint intervals and physical budgets.
    pub fn fixed_costs(
        &self,
        inventory: &[Stage<'_>],
        partial: bool,
    ) -> Result<Option<Vec<FixedCost>>> {
        if self.fixed.is_empty() {
            return Ok(None);
        }
        if inventory.len() > self.cards.len() {
            return Err("fixed inventory exceeds calibration roster".into());
        }
        let mut all = inventory.to_vec();
        for stage in &mut all {
            stage.first_layer = 1;
            stage.last_layer = self.model.routed().len();
            stage.spare_bytes = 1 << 40;
        }
        let Some(plan) = self.solve(&all, partial, true, None)? else {
            return Ok(None);
        };
        Ok(Some(
            inventory
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let owner_layers = plan
                        .moves
                        .iter()
                        .filter(|m| (m.site, m.from) == s.key())
                        .map(|m| (m.layer, m.layer))
                        .reduce(|(lo, hi), (layer, _)| (lo.min(layer), hi.max(layer)));
                    FixedCost {
                        model: self.model,
                        site: s.site,
                        id: s.id,
                        owner_layers,
                        delta_bytes: plan.deltas[i],
                        ipc_bytes: plan.ipc[i],
                        cost_us: plan.cost_us[i],
                        prefill_us: plan.prefill_us[i],
                        service_delta_us: plan.service_delta_us[i],
                    }
                })
                .collect(),
        ))
    }

    /// Rebind by site and logical ID, including when pricing a subset.
    /// Partial trials may omit whole sites, never one fixed endpoint.
    pub fn choose(&self, stages: &[Stage<'_>], partial: bool) -> Result<Option<Plan>> {
        self.solve(stages, partial, false, None)
    }

    /// Optional marginal observations. A blocked saving is one feasible
    /// proposal on the final layout, never a sum of conflicting moves.
    pub fn choose_diagnosed(
        &self,
        stages: &[Stage<'_>],
        partial: bool,
    ) -> Result<Option<(Plan, HipDiagnostics)>> {
        let mut diagnostics = HipDiagnostics::default();
        let plan = self.solve(stages, partial, false, Some(&mut diagnostics))?;
        Ok(plan.map(|p| (p, diagnostics)))
    }

    fn solve(
        &self,
        stages: &[Stage<'_>],
        partial: bool,
        prepass: bool,
        report: Option<&mut HipDiagnostics>,
    ) -> Result<Option<Plan>> {
        if stages.is_empty()
            || prepass && self.fixed.is_empty()
            || !prepass && stages.len() > self.model.routed().len()
        {
            return Err("invalid active roster".into());
        }
        let mut active = BTreeSet::new();
        let mut idx = vec![];
        let mut last = 0;
        for s in stages {
            if !active.insert(s.key())
                || s.first_layer == 0
                || !prepass && s.first_layer <= last
                || s.first_layer > s.last_layer
                || s.last_layer > self.model.routed().len()
                || s.spare_bytes.unsigned_abs() > SAFE
            {
                return Err("invalid or duplicate active stage".into());
            }
            last = s.last_layer;
            let Some(i) = self.cards.iter().position(|c| (c.site, c.id) == s.key()) else {
                return Ok(None);
            };
            idx.push(i);
        }
        let mut edges = vec![vec![]; stages.len()];
        for l in &self.links {
            if l.split.is_none() {
                continue;
            }
            let (Some(i), Some(j)) = (
                idx.iter().position(|&k| k == l.from),
                idx.iter().position(|&k| k == l.to),
            ) else {
                continue;
            };
            let (a, b) = (&stages[i], &stages[j]);
            if a.eligible(self.model)
                && b.eligible(self.model)
                && (!a.mixed(b) || self.policy.inexact)
            {
                edges[i].push((j, *l));
            }
        }
        let n = stages.len();
        let service: Vec<i64> = stages
            .iter()
            .zip(&idx)
            .map(|(s, &i)| {
                self.prompt_us[i][s.first_layer - 1..s.last_layer]
                    .iter()
                    .sum()
            })
            .collect();
        let mut elapsed = service.clone();
        for (i, ab) in idx.windows(2).enumerate() {
            if let Some(&extra) = self.handoff.get(&(ab[0], ab[1])) {
                elapsed[i + 1] += extra;
            }
        }
        let mut trial = Solver {
            cat: self,
            stages,
            idx,
            edges,
            service,
            elapsed,
            bytes: expert_bytes(self.model),
            shared: false,
            diagnostics: report.as_ref().map(|_| HipDiagnostics::default()),
            blocked: BTreeSet::new(),
            used: vec![BTreeSet::new(); n],
            text: vec![HEADER; n],
            owners: vec![BTreeMap::new(); n],
            memory: vec![0; n],
            ipc: vec![0; n],
            cost: vec![0; n],
            prefill: vec![0; n],
            busy: vec![0.; n],
        };
        if !self.fixed.is_empty() {
            for (m, p) in self.policy.fixed.iter().zip(&self.fixed) {
                if partial && !stages.iter().any(|s| s.site == m.site) {
                    continue;
                }
                let find = |id| stages.iter().position(|s| s.key() == (m.site, id));
                let (Some(i), Some(j)) = (find(m.from), find(m.to)) else {
                    return Ok(None);
                };
                if stages[i].worker.pool_worker()
                    && stages[j].worker.pool_worker()
                    && stages[i].mixed(&stages[j])
                    && !self.policy.inexact
                {
                    return Err(
                        "fixed mixed expert kernels require explicit inexact permission".into(),
                    );
                }
                if !trial.edges[i].iter().any(|e| e.0 == j)
                    || !(stages[i].first_layer..=stages[i].last_layer).contains(&m.layer)
                    || !trial.apply(i, j, m.layer, p)
                {
                    return Ok(None);
                }
            }
        } else {
            // Never charge fictitious contention time. Avoid shared HIP
            // helpers first, then retry only if memory relief stalled.
            let mut strict = trial.clone();
            if strict.search(HipPolicy::Avoid) {
                trial = strict;
            } else if strict.shared {
                // Greedy preference for an unused helper can strand a later
                // owner. Preserve the original unrestricted capacity retry.
                let mut preferred = trial.clone();
                if preferred.search(HipPolicy::PreferUnused) {
                    trial = preferred;
                } else if !trial.search(HipPolicy::Capacity) {
                    return Ok(None);
                }
            } else {
                return Ok(None);
            }
        }
        if (0..n).any(|i| trial.room(i) < 0) {
            return Ok(None);
        }
        let mut moves = vec![];
        for (i, layers) in trial.owners.iter().enumerate() {
            for (&layer, groups) in layers {
                for (j, p) in groups {
                    let mut ids = p.ids.clone();
                    ids.sort_unstable();
                    moves.push(Move {
                        site: stages[i].site,
                        from: stages[i].id,
                        to: stages[*j].id,
                        layer,
                        bytes: ids.len() as u64 * trial.bytes as u64,
                        ids,
                        inexact: stages[i].mixed(&stages[*j]),
                    });
                }
            }
        }
        let bound = LIMIT_US * self.banks.len() as i64;
        if trial
            .busy
            .iter()
            .any(|&t| !t.is_finite() || t.abs() > bound as f64)
            || trial
                .cost
                .iter()
                .chain(&trial.prefill)
                .any(|&t| t.abs() > bound)
        {
            return Ok(None);
        }
        if let Some(out) = report {
            *out = trial.diagnostics.unwrap_or_default();
        }
        Ok(Some(Plan {
            model: self.model,
            digest: self.digest,
            moves,
            deltas: trial.memory,
            ipc: trial.ipc.into_iter().map(|x| x as u64).collect(),
            cost_us: trial.cost,
            prefill_us: trial.prefill,
            service_delta_us: trial.busy.into_iter().map(round_us).collect(),
        }))
    }
}

type Groups = Vec<(usize, Group)>;

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct HipDiagnostics {
    pub blocked_owners: usize,
    pub best_single_saving_us: i64,
}

#[derive(Clone)]
struct Solver<'a> {
    cat: &'a Catalog,
    stages: &'a [Stage<'a>],
    idx: Vec<usize>,
    edges: Vec<Vec<(usize, Link)>>,
    service: Vec<i64>,
    elapsed: Vec<i64>,
    bytes: i64,
    shared: bool,
    diagnostics: Option<HipDiagnostics>,
    blocked: BTreeSet<usize>,
    used: Vec<BTreeSet<usize>>,
    text: Vec<usize>,
    owners: Vec<BTreeMap<usize, Groups>>,
    memory: Vec<i64>,
    ipc: Vec<i64>,
    cost: Vec<i64>,
    prefill: Vec<i64>,
    busy: Vec<f64>,
}

#[derive(Default)]
struct Price {
    serial: i64,
    prefill: i64,
    retained: f64,
    incoming: f64,
}

struct Choice {
    extra_owners: u8,
    helper_us: i64,
    j: usize,
    layer: usize,
    score: f64,
    relief: i64,
    group: Group,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum HipPolicy {
    #[default]
    Avoid,
    PreferUnused,
    Capacity,
}

#[derive(Clone, Copy, Default)]
struct Search {
    optional: bool,
    audit: bool,
    via: Option<usize>,
    credit: i64,
    minimum: i64,
    hip: HipPolicy,
}

fn extend(groups: &mut Groups, j: usize, extra: &Group) {
    if let Some((_, group)) = groups.iter_mut().find(|g| g.0 == j) {
        group.append(extra);
    } else {
        groups.push((j, extra.clone()));
    }
}

impl Solver<'_> {
    fn room(&self, i: usize) -> i64 {
        self.stages[i].spare_bytes
            - self.memory[i]
            - self.ipc[i]
            - if self.ipc[i] > 0 { MARGIN } else { 0 }
    }
    fn peak(&self) -> i64 {
        (0..self.stages.len())
            .map(|i| {
                (self.elapsed[i] + self.prefill[i]).max(self.service[i] + round_us(self.busy[i]))
            })
            .max()
            .unwrap_or(0)
    }

    // Average the per-shape critical path, rather than taking a maximum
    // of averages. Staging uses the slowest link only for the common copy.
    fn price(&self, i: usize, j: usize, layer: usize, groups: &Groups) -> Price {
        if groups.is_empty() {
            return Price::default();
        }
        let owner = self.idx[i];
        let bank = &self.cat.banks[&layer];
        let latent = self.cat.model.config().latent as f64;
        let work = |k: usize, x: Usage| x.cost(&self.cat.cards[self.idx[k]], self.bytes as f64);
        let (mut serial, mut prefill, mut retained, mut incoming) = (0., 0., 0., 0.);
        for (k, &total) in bank.totals.iter().enumerate() {
            let mut local = total;
            let mut helper = 0_f64;
            let mut slowest = f64::INFINITY;
            let mut transfer = 0.;
            for (h, g) in groups {
                let link = self.edges[i]
                    .iter()
                    .find(|e| e.0 == *h)
                    .expect("checked helper")
                    .1;
                let x = g.by_shape[k];
                local.jobs -= x.jobs;
                local.reads -= x.reads;
                let service = work(*h, x);
                if *h == j {
                    incoming += self.cat.prompt[k] * service;
                }
                helper = helper.max(service);
                transfer += x.reads.min(1.) * link.latency_us
                    + 4. * x.jobs * (3. * latent + 2.) / (1000. * link.bandwidth_gb_per_s);
                slowest = slowest.min(link.bandwidth_gb_per_s);
            }
            transfer += 4. * (total.jobs / 10.) * (latent + 10.) / (1000. * slowest);
            local.jobs = local.jobs.max(0.);
            local.reads = local.reads.max(0.);
            let (own, before) = (work(i, local), work(i, total));
            let delta = own.max(helper) + transfer - before;
            serial += self.cat.verify[k] * delta;
            prefill += self.cat.prompt[k] * delta;
            retained += self.cat.prompt[k] * (own - before);
        }
        let initial = self.cat.prompt_us[owner][layer - 1];
        Price {
            serial: round_us(serial).max(1 - self.cat.generation_us[owner][layer - 1]),
            prefill: round_us(prefill).max(1 - initial),
            retained: retained.max(-(initial as f64)),
            incoming,
        }
    }
    fn apply(&mut self, i: usize, j: usize, layer: usize, p: &Group) -> bool {
        let mut groups = self.owners[i].get(&layer).cloned().unwrap_or_default();
        let charge = p.text()
            + if groups.iter().any(|g| g.0 == j) {
                0
            } else {
                PREFIX
            };
        if self.text[i] + charge > TEXT_LIMIT {
            return false;
        }
        if self.used[i].insert(j) {
            if self.used[i].len() > self.cat.policy.max_helpers {
                return false;
            }
            self.ipc[i] += IPC;
            self.ipc[j] += IPC;
        }
        let before = self.price(i, j, layer, &groups);
        extend(&mut groups, j, p);
        let after = self.price(i, j, layer, &groups);
        if after.serial.unsigned_abs() > LIMIT_US as u64
            || after.prefill.unsigned_abs() > LIMIT_US as u64
        {
            return false;
        }
        self.owners[i].insert(layer, groups);
        self.text[i] += charge;
        self.cost[i] += after.serial - before.serial;
        self.prefill[i] += after.prefill - before.prefill;
        self.busy[i] += after.retained - before.retained;
        self.busy[j] += after.incoming - before.incoming;
        self.memory[i] -= p.ids.len() as i64 * self.bytes;
        self.memory[j] += p.ids.len() as i64 * self.bytes;
        true
    }

    fn choice(&mut self, i: usize, s: Search) -> Option<Choice> {
        let required = !s.optional;
        // A previous cut may have lowered the prefill bottleneck. Do not
        // spend the same headroom twice on later generation improvements.
        let ceiling = self.peak();
        let stage = &self.stages[i];
        let mut best: Option<Choice> = None;
        let mut blocked_saving = 0;
        for (&layer, b) in self.cat.banks.range(stage.first_layer..=stage.last_layer) {
            let groups = self.owners[i].get(&layer).cloned().unwrap_or_default();
            let start = groups.iter().map(|g| g.1.ids.len() / TILE).sum::<usize>();
            if (start + 1) * TILE > self.cat.policy.max_experts {
                continue;
            }
            for &(j, _) in &self.edges[i] {
                if s.via.is_some_and(|v| v != j) {
                    continue;
                }
                let fresh = !self.used[i].contains(&j);
                if fresh && self.used[i].len() >= self.cat.policy.max_helpers {
                    continue;
                }
                let shared = fresh
                    && self.stages[j].worker.backend == Backend::Hip
                    && self.used.iter().any(|targets| targets.contains(&j));
                let priority = crate::admission::hip_priority(
                    shared,
                    required,
                    s.hip != HipPolicy::Avoid,
                    s.hip == HipPolicy::PreferUnused,
                );
                if s.audit && !shared {
                    continue;
                }
                if priority.is_none() && !s.audit {
                    if required {
                        self.shared = true;
                    } else if self.diagnostics.is_some() {
                        self.blocked.insert(i);
                    }
                    continue;
                }
                let extra = if fresh { IPC } else { 0 };
                let free =
                    self.room(j) + s.credit - extra - if self.ipc[j] == 0 { MARGIN } else { 0 };
                let limit = (self.cat.policy.max_experts / TILE - start)
                    .min((free.max(0) / (TILE as i64 * self.bytes)) as usize);
                if limit == 0 {
                    continue;
                }
                let prior = self.price(i, j, layer, &groups);
                let mut text = self.text[i]
                    + if groups.iter().any(|g| g.0 == j) {
                        0
                    } else {
                        PREFIX
                    };
                let mut trial = groups.clone();
                let mut add = Group::empty(self.cat.prompt.len());
                for t in &b.tiles[start..start + limit] {
                    text += t.text();
                    if text > TEXT_LIMIT {
                        break;
                    }
                    add.append(t);
                    extend(&mut trial, j, t);
                    let after = self.price(i, j, layer, &trial);
                    if after.serial > LIMIT_US
                        || after.prefill > LIMIT_US
                        || !after.incoming.is_finite()
                    {
                        continue;
                    }
                    let us = after.serial - prior.serial;
                    if !required && us >= 0 {
                        continue;
                    }
                    let waiting = self.busy[j] + (after.incoming - prior.incoming);
                    if waiting.abs() > LIMIT_US as f64 * self.cat.banks.len() as f64 {
                        continue;
                    }
                    let helper_us = self.service[j] + round_us(waiting);
                    let projected = (self.elapsed[i] + self.prefill[i] + after.prefill
                        - prior.prefill)
                        .max(helper_us);
                    if !required && projected > ceiling {
                        continue;
                    }
                    let relief = add.ids.len() as i64 * self.bytes - extra;
                    let need = if s.minimum != 0 {
                        s.minimum
                    } else {
                        -self.room(i) + if self.ipc[i] == 0 { MARGIN } else { 0 }
                    };
                    if relief < s.minimum || !required && relief < need {
                        continue;
                    }
                    let Some(extra_owners) = priority else {
                        blocked_saving = blocked_saving.max(-us);
                        continue;
                    };
                    let penalty = us + (projected - ceiling).max(0);
                    let score = if required && penalty >= 0 {
                        penalty as f64 / need.min(relief) as f64
                    } else {
                        penalty as f64
                    };
                    if best.as_ref().is_none_or(|prev| {
                        extra_owners < prev.extra_owners
                            || extra_owners == prev.extra_owners
                                && (score < prev.score
                                    || score == prev.score
                                        && (add.ids.len(), helper_us)
                                            < (prev.group.ids.len(), prev.helper_us))
                    }) {
                        best = Some(Choice {
                            extra_owners,
                            helper_us,
                            j,
                            layer,
                            score,
                            relief,
                            group: add.clone(),
                        });
                    }
                }
            }
        }
        if best.is_none() && blocked_saving > 0 {
            if let Some(stats) = &mut self.diagnostics {
                stats.blocked_owners += 1;
                stats.best_single_saving_us = stats.best_single_saving_us.max(blocked_saving);
            }
        }
        best
    }
    fn accept(&mut self, i: usize, c: Choice) -> bool {
        self.apply(i, c.j, c.layer, &c.group)
    }
    // Inspect one extra hop before committing a direct share. Each
    // successful candidate consumes at least one previously unused tile.
    fn make_room(&mut self, i: usize, s: Search) -> Option<(Choice, Choice)> {
        let mut best: Option<(Choice, Choice)> = None;
        for k in 0..self.edges[i].len() {
            let j = self.edges[i][k].0;
            let fresh = !self.used[i].contains(&j);
            if fresh && self.used[i].len() >= self.cat.policy.max_helpers {
                continue;
            }
            let minimum = TILE as i64 * self.bytes
                + if fresh { IPC } else { 0 }
                + if self.ipc[j] == 0 { MARGIN } else { 0 }
                - self.room(j);
            if minimum <= 0 {
                continue;
            }
            let Some(move_out) = self.choice(j, Search { minimum, ..s }) else {
                continue;
            };
            let Some(move_in) = self.choice(
                i,
                Search {
                    via: Some(j),
                    credit: move_out.relief,
                    ..s
                },
            ) else {
                continue;
            };
            let rank =
                |a: &Choice, b: &Choice| (a.extra_owners + b.extra_owners, a.score + b.score);
            if best
                .as_ref()
                .is_none_or(|(a, b)| rank(&move_out, &move_in) < rank(a, b))
            {
                best = Some((move_out, move_in));
            }
        }
        best
    }
    fn search(&mut self, hip: HipPolicy) -> bool {
        let mut order: Vec<_> = (0..self.stages.len()).collect();
        order.sort_by_key(|&i| self.room(i));
        let forced = Search {
            hip,
            ..Search::default()
        };
        for &i in &order {
            while self.room(i) < 0 {
                let direct = self.choice(i, forced);
                let via = if direct.as_ref().is_none_or(|m| m.extra_owners > 0) {
                    self.make_room(i, forced)
                } else {
                    None
                };
                let fits = match via {
                    Some((a, b))
                        if direct
                            .as_ref()
                            .is_none_or(|m| a.extra_owners + b.extra_owners < m.extra_owners) =>
                    {
                        self.accept(b.j, a) && self.accept(i, b)
                    }
                    _ => direct.is_some_and(|m| self.accept(i, m)),
                };
                if !fits {
                    return false;
                }
            }
        }
        let optional = Search {
            optional: true,
            ..forced
        };
        for i in order {
            while let Some(m) = self.choice(i, optional) {
                if !self.accept(i, m) {
                    return false;
                }
            }
        }
        // A subsequent cut may have consumed the memory or service room
        // of a previously skipped sharing proposal. Never apply audit moves.
        for i in std::mem::take(&mut self.blocked) {
            self.choice(
                i,
                Search {
                    audit: true,
                    ..optional
                },
            );
        }
        true
    }
}
/// Offline placement from actual private rows. These calculations never
/// dispatch a remote expert. Only approved local moves can become a Fixed.
pub mod offline {
    use super::{BTreeMap, BTreeSet, Fixed, Phase, Result, N};
    use crate::Family;

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
    pub enum Level {
        Box,
        Lan,
        Internet,
    }

    #[derive(Clone, Copy)]
    pub struct Batch<'a> {
        pub block: usize,
        pub phase: Phase,
        pub rows: &'a [Vec<u32>],
    }

    #[derive(Clone, Copy)]
    pub struct Cost<'a> {
        pub rows: usize,
        pub most: usize,
        /// Experts moved, ms without a trip, ms with one.
        pub points: &'a [(usize, f64, f64)],
    }
    impl Cost<'_> {
        /// Single-block Flash lab curves in tools/expert-place.mjs. A
        /// measured reduction is conservatively counted as zero overhead.
        pub fn measured(name: &str) -> Option<Cost<'static>> {
            let (most, points): (usize, &'static [(usize, f64, f64)]) = match name {
                "R9700" => (256, &[(64, 0.008, 0.008), (256, 0., 0.), (448, 0., 0.)]),
                "Arc Pro B70" => (
                    256,
                    &[(64, 0.014, 0.014), (256, 0., 0.), (448, 0.122, 0.122)],
                ),
                "Arc Pro B60" => (
                    128,
                    &[(64, 0.038, 0.038), (256, 0.058, 0.058), (448, 0.391, 0.391)],
                ),
                "Arc Pro B50" => (
                    128,
                    &[(64, 0.063, 0.063), (256, 0.134, 0.134), (448, 0.748, 0.748)],
                ),
                _ => return None,
            };
            Some(Cost {
                rows: 4,
                most,
                points,
            })
        }
        fn extra(self, n: usize, share: f64) -> Option<f64> {
            let i = self.points.iter().position(|p| p.0 >= n)?;
            let (count, mut idle, mut trip) = self.points[i];
            if i > 0 && count != n {
                let (prev, a, b) = self.points[i - 1];
                let f = (n - prev) as f64 / (count - prev) as f64;
                idle = a + f * (idle - a);
                trip = b + f * (trip - b);
            }
            Some((1. - share) * idle + share * trip)
        }
    }

    #[derive(Clone, Copy)]
    pub struct Helper<'a> {
        pub id: u32,
        pub level: Level,
        pub free_bytes: u64,
        pub speed: f64,
        pub exchange_ms: f64,
        pub cost: Option<Cost<'a>>,
    }

    #[derive(Clone, Copy)]
    pub struct Inventory<'a> {
        pub owner_free: u64,
        pub owner_speed: f64,
        pub bytes_per_expert: u64,
        pub helpers: &'a [Helper<'a>],
    }
    #[derive(Clone, Copy)]
    pub enum Goal<'a> {
        /// Input tuples are native block, logical helper ID, number moved.
        Exactly(&'a [(usize, u32, usize)]),
        Cheap {
            step: usize,
            work: usize,
            split_anyway: bool,
        },
        Near {
            rare: f64,
            lift: f64,
            frequent: f64,
            together: u64,
        },
        Balance,
    }
    #[derive(Default, Debug)]
    pub struct Assignment {
        /// Each index is a logical expert. None means the owner.
        pub lanes: BTreeMap<usize, Vec<Option<u32>>>,
        pub exempt: usize,
        pub whole_blocks_first: usize,
        pub estimated_ms: Option<f64>,
        pub step: Option<usize>,
    }

    impl Assignment {
        pub fn approved_sets(
            &self,
            model: Family,
            site: u32,
            from: u32,
            inventory: Inventory<'_>,
            approved: &[(usize, u32, usize)],
        ) -> Result<Vec<Fixed>> {
            let mut allowed = BTreeMap::new();
            for &(block, to, count) in approved {
                if count == 0
                    || count > 480
                    || from == to
                    || allowed.insert((block, to), count).is_some()
                    || !inventory
                        .helpers
                        .iter()
                        .any(|c| c.id == to && c.level == Level::Box)
                {
                    return Err("invalid or remote approved expert move".into());
                }
            }
            let mut out = vec![];
            for (&block, lanes) in &self.lanes {
                if lanes.len() != N || !lanes.iter().any(Option::is_none) {
                    return Err("missing expert owner".into());
                }
                let layer = model
                    .routed()
                    .iter()
                    .position(|&b| b == block)
                    .ok_or("unknown native block")?
                    + 1;
                let mut moved = BTreeMap::<u32, Vec<u32>>::new();
                for (id, helper) in lanes.iter().enumerate() {
                    if let Some(to) = helper {
                        moved.entry(*to).or_default().push(id as u32);
                    }
                }
                for (to, ids) in moved {
                    if allowed.remove(&(block, to)) != Some(ids.len()) {
                        return Err("expert count disagrees with route".into());
                    }
                    out.push(Fixed {
                        site,
                        from,
                        to,
                        layer,
                        ids,
                    });
                }
            }
            if !allowed.is_empty() || out.is_empty() {
                return Err("missing approved expert move".into());
            }
            Ok(out)
        }
    }

    struct Stats {
        count: Vec<u64>,
        pairs: Vec<u64>,
        rows: u64,
        ordered: Vec<usize>,
    }

    fn check(cards: Inventory<'_>) -> Result<()> {
        let mut ids = BTreeSet::new();
        let speed = |s: f64| s > 0. && s.is_finite();
        if cards.bytes_per_expert == 0
            || !speed(cards.owner_speed)
            || cards.helpers.is_empty()
            || cards.helpers.iter().any(|h| {
                !ids.insert(h.id)
                    || !speed(h.speed)
                    || h.exchange_ms < 0.
                    || !h.exchange_ms.is_finite()
            })
        {
            return Err("invalid expert card inventory".into());
        }
        Ok(())
    }

    fn usage(batches: &[Batch<'_>], n: usize, pairs: bool) -> Result<BTreeMap<usize, Stats>> {
        if !(1..=N).contains(&n) || batches.is_empty() {
            return Err("empty or invalid sample".into());
        }
        let mut all = BTreeMap::new();
        for b in batches {
            if b.block >= 64 || !(1..=16).contains(&b.rows.len()) || b.phase == Phase::Warmup {
                return Err("invalid observed batch".into());
            }
            let stats = all.entry(b.block).or_insert_with(|| Stats {
                count: vec![0; n],
                pairs: if pairs { vec![0; n * n] } else { vec![] },
                rows: 0,
                ordered: (0..n).collect(),
            });
            for row in b.rows {
                if !(1..=10).contains(&row.len())
                    || row.len() != b.rows[0].len()
                    || row
                        .iter()
                        .enumerate()
                        .any(|(i, &x)| x as usize >= n || row[..i].contains(&x))
                {
                    return Err("invalid expert row".into());
                }
                stats.rows += 1;
                for &a in row {
                    stats.count[a as usize] += 1;
                    if pairs {
                        for &other in row {
                            if other != a {
                                stats.pairs[a as usize * n + other as usize] += 1;
                            }
                        }
                    }
                }
            }
        }
        // The offline tool has a different tie rule than resident tiles.
        for u in all.values_mut() {
            u.ordered
                .sort_by_key(|&id| (u.count[id], std::cmp::Reverse(id)));
        }
        Ok(all)
    }

    pub fn place(
        batches: &[Batch<'_>],
        n: usize,
        cards: Inventory<'_>,
        goal: Goal<'_>,
    ) -> Result<Assignment> {
        check(cards)?;
        let all = usage(
            batches,
            n,
            matches!(goal, Goal::Near { .. } | Goal::Balance),
        )?;
        let mut plan = Assignment {
            lanes: all.keys().map(|&b| (b, vec![None; n])).collect(),
            ..Assignment::default()
        };
        let capacity =
            |bytes: u64| (bytes / cards.bytes_per_expert).min((all.len() * n) as u64) as usize;
        let mut owner = capacity(cards.owner_free);
        let mut room: Vec<_> = cards
            .helpers
            .iter()
            .map(|h| capacity(h.free_bytes))
            .collect();
        let mut jobs = Vec::new();
        if matches!(goal, Goal::Near { .. } | Goal::Balance) {
            for (&block, u) in &all {
                for (e, &count) in u.count.iter().enumerate() {
                    jobs.push((block, e, count as f64 / u.rows as f64));
                }
            }
        }
        match goal {
            Goal::Exactly(moves) => {
                let mut seen = BTreeSet::new();
                let mut sorted = vec![];
                for &(block, id, count) in moves {
                    let k = cards
                        .helpers
                        .iter()
                        .position(|h| h.level == Level::Box && h.id == id)
                        .ok_or("missing local helper")?;
                    if !all.contains_key(&block)
                        || count == 0
                        || !seen.insert((block, id))
                        || count > room[k]
                    {
                        return Err("invalid approved move or insufficient helper room".into());
                    }
                    sorted.push((block, k, count));
                    room[k] -= count;
                }
                sorted.sort_by(|a, b| {
                    cards.helpers[a.1]
                        .speed
                        .total_cmp(&cards.helpers[b.1].speed)
                });
                for (&block, u) in &all {
                    let mut at = 0;
                    for &(_, k, count) in sorted.iter().filter(|m| m.0 == block) {
                        if at + count >= n {
                            return Err("at least one expert must stay".into());
                        }
                        for &id in &u.ordered[at..at + count] {
                            plan.lanes.get_mut(&block).unwrap()[id] = Some(cards.helpers[k].id);
                        }
                        at += count;
                    }
                }
            }
            Goal::Cheap {
                step,
                work,
                split_anyway,
            } => {
                let lack = all.len() * n - owner;
                plan.whole_blocks_first = (lack / n).min(
                    cards
                        .helpers
                        .iter()
                        .zip(&room)
                        .filter(|(h, _)| h.level == Level::Box)
                        .map(|(_, r)| *r / n)
                        .sum(),
                );
                if plan.whole_blocks_first > 0 && !split_anyway {
                    return Ok(plan);
                }
                cheapest(&mut plan, &all, batches, cards, &room, lack, (step, work))?;
            }
            Goal::Balance => {
                jobs.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
                let mut assigned = BTreeSet::new();
                for (b, e, _) in jobs {
                    let u = &all[&b];
                    let at = plan.lanes.get_mut(&b).unwrap();
                    let score = |id, speed| {
                        let mut together = 0.;
                        let mut load = 0.;
                        for (other, &dest) in at.iter().enumerate() {
                            if assigned.contains(&(b, other)) && dest == id {
                                together += u.pairs[e * n + other] as f64;
                                load += u.count[other] as f64;
                            }
                        }
                        (together + load / n as f64) / speed
                    };
                    let mut best = (owner > 0).then(|| (score(None, cards.owner_speed), None));
                    for (k, h) in cards.helpers.iter().enumerate() {
                        if h.level == Level::Box && room[k] > 0 {
                            let ms = score(Some(h.id), h.speed);
                            if best.is_none_or(|(value, _)| ms < value) {
                                best = Some((ms, Some(k)));
                            }
                        }
                    }
                    if let Some(k) = best.ok_or("insufficient local memory")?.1 {
                        room[k] -= 1;
                        at[e] = Some(cards.helpers[k].id);
                    } else {
                        owner -= 1;
                    }
                    assigned.insert((b, e));
                }
            }
            Goal::Near {
                rare,
                lift,
                frequent,
                together,
            } => {
                if !(0.0..=1.0).contains(&rare)
                    || !(0.0..=1.0).contains(&frequent)
                    || !lift.is_finite()
                    || lift < 0.
                {
                    return Err("invalid affinity policy".into());
                }
                jobs.sort_by(|a, b| a.2.total_cmp(&b.2).then(b.1.cmp(&a.1)).then(a.0.cmp(&b.0)));
                let mut order: Vec<_> = (0..cards.helpers.len()).collect();
                let speed = |k: usize| cards.helpers[k].speed;
                let mut slow: Vec<_> = order
                    .iter()
                    .copied()
                    .filter(|&i| speed(i) < cards.owner_speed)
                    .collect();
                slow.sort_by(|&a, &b| speed(a).total_cmp(&speed(b)));
                let allowed = rare * jobs.iter().map(|j| j.2).sum::<f64>();
                let mut moved = 0.;
                for &(b, e, fraction) in &jobs {
                    let Some(&k) = slow.iter().find(|&&i| room[i] > 0) else {
                        break;
                    };
                    if moved + fraction > allowed {
                        break;
                    }
                    let u = &all[&b];
                    if u.count[e] > 0
                        && u.ordered
                            .iter()
                            .rev()
                            .take((n as f64 * frequent).round() as usize)
                            .any(|&f| {
                                let both = u.pairs[e * n + f];
                                f != e
                                    && both >= together
                                    && (both as f64 * u.rows as f64)
                                        / (u.count[e] as f64 * u.count[f] as f64)
                                        >= lift
                            })
                    {
                        plan.exempt += 1;
                        continue;
                    }
                    plan.lanes.get_mut(&b).unwrap()[e] = Some(cards.helpers[k].id);
                    room[k] -= 1;
                    moved += fraction;
                }
                order.sort_by(|&a, &b| {
                    cards.helpers[a]
                        .level
                        .cmp(&cards.helpers[b].level)
                        .then(speed(b).total_cmp(&speed(a)))
                });
                for (b, e, _) in jobs.into_iter().rev() {
                    let at = &mut plan.lanes.get_mut(&b).unwrap()[e];
                    if at.is_some() {
                        continue;
                    }
                    if owner > 0 {
                        owner -= 1;
                        continue;
                    }
                    let &k = order
                        .iter()
                        .find(|&&k| room[k] > 0)
                        .ok_or("insufficient memory")?;
                    *at = Some(cards.helpers[k].id);
                    room[k] -= 1;
                }
            }
        }
        Ok(plan)
    }

    #[derive(Clone)]
    struct State {
        ms: f64,
        trips: f64,
        used: Vec<usize>,
        picks: Vec<(usize, usize, usize)>,
    }
    impl State {
        fn beats(&self, other: &Self) -> bool {
            self.ms < other.ms - 1e-9 || self.ms < other.ms + 1e-9 && self.trips < other.trips
        }
    }

    /// Dynamic program indexed by occupied seats per helper. Search one
    /// helper per block, preserve insertion order for exact price ties.
    fn cheapest(
        plan: &mut Assignment,
        all: &BTreeMap<usize, Stats>,
        batches: &[Batch<'_>],
        cards: Inventory<'_>,
        room: &[usize],
        lack: usize,
        limits: (usize, usize),
    ) -> Result<()> {
        let (mut step, work) = limits;
        if step == 0 || step > 128 || work == 0 {
            return Err("invalid search budget".into());
        }
        if lack == 0 {
            plan.estimated_ms = Some(0.);
            plan.step = Some(step);
            return Ok(());
        }
        let n = all.values().next().unwrap().count.len();
        let mut helpers = vec![];
        let mut width = None;
        for (k, h) in cards.helpers.iter().enumerate() {
            let Some(cost) = h.cost.filter(|_| h.level == Level::Box) else {
                continue;
            };
            if !(1..=16).contains(&cost.rows)
                || cost.most == 0
                || cost.points.is_empty()
                || width.replace(cost.rows).is_some_and(|w| w != cost.rows)
                || cost
                    .points
                    .iter()
                    .any(|p| p.0 == 0 || !p.1.is_finite() || !p.2.is_finite())
                || cost.points.windows(2).any(|p| p[0].0 >= p[1].0)
            {
                return Err("invalid measured helper costs".into());
            }
            helpers.push((
                k,
                cost,
                n.min(room[k])
                    .min(cost.most)
                    .min(cost.points.last().unwrap().0),
            ));
        }
        let width = width.ok_or("no measured local helper")?;
        let effort = |step| {
            let mut states = 1usize;
            let mut options = 0usize;
            for &(k, _, cap) in &helpers {
                states =
                    states.saturating_mul(2 * (room[k].min(lack).min(cap * all.len()) / step + 1));
                options = options.saturating_add(2 * (cap / step + 1));
            }
            states.saturating_mul(options).saturating_mul(all.len())
        };
        while effort(step) > work && step < 128 {
            step *= 2;
        }
        if effort(step) > work {
            return Err("too many helpers for search budget".into());
        }
        let mut best = vec![State {
            ms: 0.,
            trips: 0.,
            used: vec![0; helpers.len()],
            picks: vec![],
        }];
        let mut seen = BTreeSet::new();
        for b in batches.iter().map(|b| b.block).filter(|&b| seen.insert(b)) {
            let u = &all[&b];
            let mut rank = vec![0; n];
            for (i, &id) in u.ordered.iter().enumerate() {
                rank[id] = i;
            }
            let mut trips = vec![0.; n + 1];
            let mut count = 0.;
            for batch in batches
                .iter()
                .filter(|x| x.block == b && x.phase != Phase::Prefill && x.rows.len() == width)
            {
                let first = batch
                    .rows
                    .iter()
                    .flatten()
                    .map(|&e| rank[e as usize])
                    .min()
                    .unwrap();
                trips[first + 1] += 1.;
                count += 1.;
            }
            if count == 0. {
                return Err("missing measured batch width".into());
            }
            for m in 1..=n {
                trips[m] = trips[m - 1] + trips[m] / count;
            }
            let mut index = best
                .iter()
                .enumerate()
                .map(|(i, s)| (s.used.clone(), i))
                .collect::<BTreeMap<_, _>>();
            let mut next = best.clone();
            for state in &best {
                let left = lack - state.used.iter().sum::<usize>();
                let r = left % step;
                for m in (step..=left.min(n))
                    .step_by(step)
                    .chain((r..=left.min(n)).step_by(step).filter(|_| r != 0))
                {
                    for (j, &(k, cost, cap)) in helpers.iter().enumerate() {
                        if m > cap || state.used[j] + m > room[k] {
                            continue;
                        }
                        let share = trips[m];
                        let mut candidate = state.clone();
                        candidate.used[j] += m;
                        candidate.ms += cost.extra(m, share).ok_or("outside measured range")?;
                        candidate.trips += share;
                        candidate.picks.push((b, k, m));
                        if let Some(&i) = index.get(&candidate.used) {
                            if candidate.beats(&next[i]) {
                                next[i] = candidate;
                            }
                        } else {
                            index.insert(candidate.used.clone(), next.len());
                            next.push(candidate);
                        }
                    }
                }
            }
            best = next;
        }
        let choose = best
            .into_iter()
            .filter(|s| s.used.iter().sum::<usize>() == lack)
            .reduce(|a, b| if b.beats(&a) { b } else { a })
            .ok_or("insufficient measured capacity")?;
        for (b, k, m) in choose.picks {
            for &id in &all[&b].ordered[..m] {
                plan.lanes.get_mut(&b).unwrap()[id] = Some(cards.helpers[k].id);
            }
        }
        plan.estimated_ms = Some(choose.ms);
        plan.step = Some(step);
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        fn card(id: u32, speed: f64) -> Helper<'static> {
            Helper {
                id,
                level: Level::Box,
                free_bytes: 512,
                speed,
                exchange_ms: 0.1,
                cost: Cost::measured("R9700"),
            }
        }
        #[test]
        fn offline_rare_first_obeys_route_and_breaks_ties_by_descending_id() {
            let block = Family::Flash.routed()[0];
            let rows = vec![vec![0, 1, 2, 3]];
            let batches = [Batch {
                block,
                phase: Phase::Verify,
                rows: &rows,
            }];
            let cards = Inventory {
                owner_free: 512,
                owner_speed: 500.,
                bytes_per_expert: 1,
                helpers: &[card(1, 500.), card(2, 175.)],
            };
            let moves = [(block, 1, 3), (block, 2, 2)];
            let plan = place(&batches, 512, cards, Goal::Exactly(&moves)).unwrap();
            let fixed = plan
                .approved_sets(Family::Flash, 1, 0, cards, &moves)
                .unwrap();
            assert_eq!(fixed[0].ids, [507, 508, 509]);
            assert_eq!(fixed[1].ids, [510, 511]);
            assert!(plan
                .approved_sets(Family::Flash, 1, 0, cards, &moves[..1])
                .is_err());
            let near = place(
                &batches,
                512,
                cards,
                Goal::Near {
                    rare: 0.05,
                    lift: 4.,
                    frequent: 0.25,
                    together: 5,
                },
            )
            .unwrap();
            assert_eq!(near.lanes[&block][0], None);
            assert_eq!(near.lanes[&block][511], Some(2));
        }
        #[test]
        fn coactivation_balances_and_cost_curves_do_not_extrapolate() {
            let rows = vec![vec![0, 1], vec![2, 3], vec![0, 1], vec![2, 3]];
            let batches = [Batch {
                block: 3,
                phase: Phase::Verify,
                rows: &rows,
            }];
            let cards = Inventory {
                owner_free: 4,
                owner_speed: 500.,
                bytes_per_expert: 1,
                helpers: &[card(1, 500.)],
            };
            let balanced = place(&batches, 4, cards, Goal::Balance).unwrap();
            let lanes = &balanced.lanes[&3];
            assert_ne!(lanes[0], lanes[1]);
            assert_ne!(lanes[2], lanes[3]);
            let goal = Goal::Cheap {
                step: 8,
                work: 20_000_000,
                split_anyway: true,
            };
            let cheap = place(&batches, 16, cards, goal).unwrap();
            assert_eq!(cheap.estimated_ms, Some(0.008));
            assert_eq!(cheap.lanes[&3].iter().filter(|id| id.is_some()).count(), 12);
            assert!(place(&batches, 512, cards, goal).is_err());
            assert!(place(
                &[Batch {
                    phase: Phase::Prefill,
                    ..batches[0]
                }],
                16,
                cards,
                goal
            )
            .is_err());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::placement::Kernel;
    use crate::pricing::{Execution, Record};

    const MODELS: [Family; 2] = [Family::Nano, Family::Flash];

    fn sample(
        model: Family,
        phase: Phase,
        rows: usize,
        n: usize,
        hits: usize,
        rotate: bool,
    ) -> Vec<Record> {
        sample_layers(model, phase, rows, n, hits, rotate, 2)
    }

    fn sample_layers(
        model: Family,
        phase: Phase,
        rows: usize,
        n: usize,
        hits: usize,
        rotate: bool,
        layers: usize,
    ) -> Vec<Record> {
        model.routed()[..layers]
            .iter()
            .map(|&block| {
                let mut r = Record::new(block, phase, rows).unwrap();
                for at in 0..n {
                    let mut ids: Vec<u32> = (0..10)
                        .map(|k| {
                            if rotate {
                                (at + k) % 512
                            } else if k < hits {
                                k
                            } else {
                                k + 10
                            }
                        })
                        .map(|id| id as u32)
                        .collect();
                    ids.sort_unstable();
                    r.observe(&ids.repeat(rows)).unwrap();
                }
                r
            })
            .collect()
    }
    fn compile(
        model: Family,
        records: Vec<Record>,
        bases: &[f64],
        links: &[(usize, usize, f64)],
        policy: Policy,
    ) -> Result<Catalog> {
        let cards = bases
            .iter()
            .enumerate()
            .map(|(i, &base)| Card {
                site: 1,
                id: i as u32,
                memory_gb_per_s: expert_bytes(model) as f64 / 20000.,
                compute_tops: 50.,
                base_ms: (base > 0.).then_some(base),
            })
            .collect::<Vec<_>>();
        let edges = links
            .iter()
            .map(|&(from, to, latency_us)| Link {
                from,
                to,
                latency_us,
                split: Some(Execution::Overlap),
                bandwidth_gb_per_s: if latency_us == 0. {
                    1e6
                } else {
                    4. * 8. * (3 * model.config().latent + 2) as f64 / 1000.
                },
            })
            .collect::<Vec<_>>();
        let p = Profile {
            model,
            digest: [1; 32],
            run_id: [2; 16],
            complete: true,
            dropped_batches: 0,
            records,
        };
        Catalog::compile(model, &[p], [1; 32], 20, &cards, &edges, &policy)
    }
    fn stages(n: usize, backend: Backend) -> Vec<Stage<'static>> {
        (0..n)
            .map(|i| Stage {
                site: 1,
                id: i as u32,
                first_layer: i + 1,
                last_layer: i + 1,
                spare_bytes: 8 << 30,
                nano_split: true,
                expert_ipc: true,
                worker: Worker {
                    backend,
                    arch: "test",
                    path: Kernel::Matrix,
                    int8: true,
                    expert_pool_v1: true,
                    nano_split_v1: true,
                    flash_ipc: true,
                },
            })
            .collect()
    }
    fn fixed(from: u32, to: u32, n: u32, hits: u32) -> Fixed {
        Fixed {
            site: 1,
            from,
            to,
            layer: from as usize + 1,
            ids: (0..n)
                .map(|k| if k < hits { k } else { 10 + k - hits })
                .collect(),
        }
    }

    #[test]
    fn snapshot_ranking_keeps_the_javascript_tie_at_the_tile_boundary() {
        for model in MODELS {
            let block = model.routed()[0];
            let profiles = [0u8, 1].map(|run| {
                let mut r = Record::new(block, Phase::Verify, 16).unwrap();
                for batch in 0..10 {
                    let mut ids = Vec::new();
                    for row in 0..16 {
                        let mut picks = std::array::from_fn::<u32, 10, _>(|i| {
                            33 + ((batch * 160 + row * 10 + i) % 479) as u32
                        });
                        if row == 0 {
                            if batch <= usize::from(run) {
                                picks[0] = 31;
                            }
                            if run == 0 && batch < 3 {
                                picks[1] = 32;
                            }
                        }
                        picks.sort_unstable();
                        ids.extend(picks);
                    }
                    r.observe(&ids).unwrap();
                }
                Profile {
                    model,
                    digest: [1; 32],
                    run_id: [run; 16],
                    complete: true,
                    dropped_batches: 0,
                    records: vec![r],
                }
            });
            // IDs 0..30 never occur. ID 31 has 1+2 jobs, ID 32 has 3+0.
            // 1/20 + 2/20 > 3/20 but (1 + 2) * 0.05 == 0.05 + 2 * 0.05.
            let loads = pricing::workloads(model, &profiles, [1; 32], 20).unwrap();
            let bank = build_bank(&profiles, block, &loads[0], 20).unwrap();
            assert_eq!(bank.tiles[0].ids, (0..32).collect::<Vec<_>>());
            assert_eq!(bank.tiles[1].ids[0], 32);
            assert_eq!(bank.tiles[0].by_shape[0].jobs, 0.15);
        }
    }

    // Same rates and snapshots as test/resident-contention.test.mjs at
    // 571579a. The expected values come from the JS planner.
    #[test]
    fn shared_hip_only_for_capacity_and_cuda_optional_sharing() {
        for model in MODELS {
            let cat = compile(
                model,
                sample(model, Phase::Prefill, 8, 512, 10, true),
                &[0.5, 0.5, 0.],
                &[(0, 2, 1.), (1, 2, 1.)],
                Policy {
                    max_helpers: 1,
                    max_experts: 256,
                    ..Policy::default()
                },
            )
            .unwrap();
            let mut hip = stages(3, Backend::Hip);
            let a = cat.choose(&hip, false).unwrap().unwrap();
            assert_eq!(a.moves.len(), 1);
            assert_eq!(a.moves[0].to, 2);
            let cuda = cat
                .choose(&stages(3, Backend::Cuda), false)
                .unwrap()
                .unwrap();
            assert_eq!(cuda.moves.len(), 2);
            let (observed, diagnostics) = cat.choose_diagnosed(&hip, false).unwrap().unwrap();
            assert_eq!(observed, a);
            assert_eq!(diagnostics.blocked_owners, 1);
            assert_eq!(diagnostics.best_single_saving_us, -cuda.cost_us[1]);
            for s in &mut hip[..2] {
                s.spare_bytes = MARGIN + IPC - 256 * expert_bytes(model);
            }
            let required = cat.choose(&hip, false).unwrap().unwrap();
            assert_eq!(
                required
                    .moves
                    .iter()
                    .map(|m| (m.from, m.to, m.ids.len()))
                    .collect::<Vec<_>>(),
                [(0, 2, 256), (1, 2, 256)]
            );
            assert_eq!(required.service_delta_us, [-100, -100, 200]);
            assert_eq!(required.ipc, [IPC_BYTES, IPC_BYTES, 2 * IPC_BYTES]);
            assert_eq!(required.pools().unwrap().len(), 2);
            hip[2].expert_ipc = false;
            assert!(cat.choose(&hip, false).unwrap().is_none());
        }
    }

    #[test]
    fn prefer_fewer_hip_owners_with_indirect_and_unrestricted_capacity_retries() {
        // Same memory budgets, links and expected assignments as the three
        // mandatory retry fixtures in test/resident-contention.test.mjs.
        for model in MODELS {
            let run = |links: &[(usize, usize, f64)], bases: &[f64], spare: &[(usize, i64)]| {
                let layers = 1 + links.iter().map(|e| e.0).max().unwrap();
                let catalog = compile(
                    model,
                    sample_layers(model, Phase::Prefill, 8, 512, 10, true, layers),
                    bases,
                    links,
                    Policy {
                        max_helpers: 1,
                        max_experts: 256,
                        ..Policy::default()
                    },
                )
                .unwrap();
                let mut cards = stages(bases.len(), Backend::Hip);
                for card in &mut cards[..3] {
                    card.spare_bytes = MARGIN + IPC - 256 * expert_bytes(model);
                }
                for &(i, n) in spare {
                    cards[i].spare_bytes = n;
                }
                let plan = catalog.choose(&cards, false).unwrap().unwrap();
                assert_eq!(plan.deltas.iter().sum::<i64>(), 0);
                assert_eq!(
                    plan,
                    catalog.choose_diagnosed(&cards, false).unwrap().unwrap().0
                );
                plan.moves
                    .into_iter()
                    .map(|m| (m.from, m.to))
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                run(
                    &[(0, 3, 1.), (1, 3, 1.), (1, 4, 25.), (2, 3, 1.)],
                    &[0.5, 0.5, 0.5, 0., 0.],
                    &[(3, 16 << 30)]
                ),
                [(0, 3), (1, 4), (2, 3)]
            );
            assert_eq!(
                run(
                    &[
                        (0, 4, 1.),
                        (1, 4, 1.),
                        (2, 4, 1.),
                        (2, 3, 5.),
                        (3, 4, 1.),
                        (3, 5, 10.)
                    ],
                    &[0.5, 0.5, 0.5, 0.5, 0., 0.],
                    &[(3, 544 << 20), (4, 16 << 30)]
                ),
                [(0, 4), (1, 4), (2, 3), (3, 5)]
            );
            assert_eq!(
                run(
                    &[(0, 3, 1.), (1, 3, 1.), (1, 4, 25.), (2, 4, 1.)],
                    &[0.5, 0.5, 0.5, 0., 0.],
                    &[(4, MARGIN + IPC + 256 * expert_bytes(model))]
                ),
                [(0, 3), (1, 3), (2, 4)]
            );
        }
    }

    #[test]
    fn later_owners_preserve_prefill_gains_and_diagnostics_reprice_at_the_end() {
        for model in MODELS {
            let run = |backend, links: &[(usize, usize, f64)], bases: &[f64]| {
                let layers = 1 + links.iter().map(|e| e.0).max().unwrap();
                let cat = compile(
                    model,
                    sample_layers(model, Phase::Prefill, 8, 512, 10, true, layers),
                    bases,
                    links,
                    Policy {
                        max_helpers: 1,
                        max_experts: 256,
                        ..Policy::default()
                    },
                )
                .unwrap();
                let cards = stages(bases.len(), backend);
                let result = cat.choose_diagnosed(&cards, false).unwrap().unwrap();
                assert_eq!(cat.choose(&cards, false).unwrap().unwrap(), result.0);
                result
            };
            let (plan, _) = run(
                Backend::Cuda,
                &[(0, 2, 1.), (1, 2, 1.), (1, 3, 2.)],
                &[0.2, 0.1, 0., 0.],
            );
            assert_eq!(plan.service_delta_us, [-100, -100, 100, 100]);
            assert_eq!(plan.cost_us, [-94, -93, 0, 0]);
            for (first, second) in [(2, 3), (3, 2)] {
                let (plan, _) = run(
                    Backend::Cuda,
                    &[(0, 2, 1.), (1, first, 1.), (1, second, 1.)],
                    &[0.1, 0.1, 0., 0., 0.3],
                );
                assert_eq!(plan.moves.iter().map(|m| m.to).collect::<Vec<_>>(), [2, 3]);
            }
            let (plan, stats) = run(
                Backend::Hip,
                &[(0, 2, 1.), (1, 2, 1.), (3, 4, 1.)],
                &[0.1, 0.1, 0., 0.2, 0.],
            );
            assert_eq!(
                plan.moves
                    .iter()
                    .map(|m| (m.from, m.to))
                    .collect::<Vec<_>>(),
                [(0, 2), (3, 4)]
            );
            assert_eq!(stats, HipDiagnostics::default());
        }
    }

    #[test]
    fn shared_queue_charges_both_owners_only_once() {
        for model in MODELS {
            for helper in [1, 2] {
                let p = Policy {
                    fixed: vec![fixed(0, helper, 128, 4), fixed(1, 2, 256, 6)],
                    ..Policy::default()
                };
                let cat = compile(
                    model,
                    sample(model, Phase::Prefill, 8, 512, 10, false),
                    &[0.; 3],
                    &[(0, helper as usize, 1.), (1, 2, 1.)],
                    p,
                )
                .unwrap();
                let r = cat
                    .choose(&stages(3, Backend::Hip), false)
                    .unwrap()
                    .unwrap();
                assert_eq!(r.cost_us, [-75, -73, 0]);
                assert_eq!(r.prefill_us, [-75, -73, 0]);
                assert_eq!(
                    r.service_delta_us,
                    if helper == 1 {
                        [-80, -40, 120]
                    } else {
                        [-80, -120, 200]
                    }
                );
                assert_eq!(r.deltas.iter().sum::<i64>(), 0);
            }
        }
    }

    #[test]
    fn contention_selects_an_alternate_helper() {
        for model in MODELS {
            let cat = compile(
                model,
                sample(model, Phase::Prefill, 8, 512, 10, true),
                &[0.1, 0.1, 0., 0.],
                &[(0, 2, 1.), (1, 2, 1.), (1, 3, 2.)],
                Policy {
                    max_helpers: 1,
                    max_experts: 256,
                    ..Policy::default()
                },
            )
            .unwrap();
            for backend in [Backend::Hip, Backend::Cuda] {
                let r = cat.choose(&stages(4, backend), false).unwrap().unwrap();
                assert_eq!(r.moves.iter().map(|m| m.to).collect::<Vec<_>>(), [2, 3]);
                assert_eq!(r.service_delta_us, [-100, -100, 100, 100]);
            }
        }
    }

    #[test]
    fn actual_width_critical_path_before_phase_average() {
        for model in MODELS {
            let records = [
                (Phase::Verify, 1, 20, 10),
                (Phase::Verify, 2, 20, 0),
                (Phase::Prefill, 8, 60, 5),
                (Phase::Prefill, 16, 20, 8),
            ]
            .into_iter()
            .flat_map(|(phase, rows, n, hits)| sample(model, phase, rows, n, hits, false))
            .collect::<Vec<_>>();
            for (width, delta, busy) in [(4, -85, 115), (8, -100, 100), (16, -40, 160)] {
                let policy = Policy {
                    fixed: vec![fixed(0, 1, 10, 10)],
                    prefill_rows: Some(width),
                    ..Policy::default()
                };
                let cat = compile(model, records.clone(), &[0.; 2], &[(0, 1, 0.)], policy).unwrap();
                let r = cat
                    .choose(&stages(2, Backend::Hip), false)
                    .unwrap()
                    .unwrap();
                assert_eq!(r.cost_us, [0, 0]);
                assert_eq!(r.prefill_us, [delta, 0]);
                assert_eq!(r.service_delta_us, [-busy, busy]);
                let c = cat.calibrated(width, &[Some(0.6); 2]).unwrap();
                assert_eq!(
                    c.phase_prices(0).unwrap().0[0],
                    if width == 4 { 200 } else { 600 }
                );
                assert_eq!(
                    c.calibrated(width, &[Some(0.9); 2])
                        .unwrap()
                        .phase_prices(0)
                        .unwrap()
                        .0[0],
                    if width == 4 { 200 } else { 600 }
                );
            }
        }
    }

    #[test]
    fn two_hops_can_fit_and_mixed_kernels_require_permission() {
        for model in MODELS {
            let records = sample(model, Phase::Verify, 1, 512, 10, false);
            let mut s = stages(3, Backend::Hip);
            let bytes = 224 * expert_bytes(model);
            s[0].spare_bytes = IPC + MARGIN - bytes;
            s[1].spare_bytes = 600 << 20;
            s[2].spare_bytes = IPC + MARGIN + bytes;
            let links = [(0, 1, 5.), (1, 2, 5.)];
            let build = |links: &[_], inexact| {
                compile(
                    model,
                    records.clone(),
                    &[0.; 3],
                    links,
                    Policy {
                        max_experts: 224,
                        max_helpers: 1,
                        inexact,
                        ..Policy::default()
                    },
                )
                .unwrap()
            };
            assert!(build(&links[..1], false)
                .choose(&s, false)
                .unwrap()
                .is_none());
            let cat = build(&links, false);
            let r = cat.choose(&s, false).unwrap().unwrap();
            assert_eq!(
                r.moves
                    .iter()
                    .map(|m| (m.from, m.to, m.ids.len()))
                    .collect::<Vec<_>>(),
                [(0, 1, 224), (1, 2, 224)]
            );
            s[2].worker.backend = Backend::Sycl;
            assert!(cat.choose(&s, false).unwrap().is_none());
            let r = build(&links, true).choose(&s, false).unwrap().unwrap();
            assert!(!r.moves[0].inexact && r.moves[1].inexact);
        }
    }

    #[test]
    fn fixed_costs_constrain_ownership_and_keep_real_admission_separate() {
        for model in MODELS {
            let cat = compile(
                model,
                sample(model, Phase::Verify, 1, 20, 10, false),
                &[0.; 3],
                &[(0, 1, 1.)],
                Policy {
                    fixed: vec![
                        fixed(0, 1, 64, 5),
                        Fixed {
                            layer: 2,
                            ..fixed(0, 1, 32, 2)
                        },
                    ],
                    ..Policy::default()
                },
            )
            .unwrap();
            let mut roster = stages(3, Backend::Hip);
            assert!(cat.choose(&roster, false).unwrap().is_none());
            assert!(cat.fixed_costs(&roster[1..], true).unwrap().is_none());
            roster[0].last_layer = 2;
            assert!(cat.choose(&roster, false).is_err());
            roster[1].spare_bytes = 0;
            let c = cat.fixed_costs(&roster, false).unwrap().unwrap();
            let whole = 24u64 << 30;
            let moved = 96 * expert_bytes(model) as u64;
            assert_eq!(c[0].owner_layers, Some((1, 2)));
            assert_eq!(c[1].owner_layers, None);
            assert_eq!(c[0].need(0, 1, whole, 0), None);
            assert_eq!(c[0].need(1, 2, whole, 0), None);
            assert_eq!(
                c[0].need(0, 2, whole, 0),
                Some(whole - moved + IPC_BYTES + MARGIN_BYTES)
            );
            assert_eq!(
                c[1].need(2, 1, whole, 0),
                Some(whole + moved + IPC_BYTES + MARGIN_BYTES)
            );
            assert_eq!(
                c[1].need(2, 1, whole, MARGIN_BYTES),
                (model == Family::Nano).then_some(whole + moved + IPC_BYTES)
            );
            assert_eq!(c[2].need(3, 1, whole, 0), Some(whole));
            assert_eq!(c[1].need(2, 1, u64::MAX, 0), None);
            assert_eq!(c[0].need(0, 2, 0, 0), None);
            roster[1].first_layer = 3;
            roster[1].last_layer = 3;
            roster[2].first_layer = 4;
            roster[2].last_layer = model.routed().len();
            assert!(cat.choose(&roster, false).unwrap().is_none());
            roster[1].spare_bytes = (moved + IPC_BYTES + MARGIN_BYTES) as i64;
            let p = cat.choose(&roster, false).unwrap().unwrap();
            for (i, cost) in c.iter().enumerate() {
                assert_eq!(cost.cost_us, p.cost_us[i]);
                assert_eq!(cost.prefill_us, p.prefill_us[i]);
                assert_eq!(cost.service_delta_us, p.service_delta_us[i]);
            }
        }
    }

    #[test]
    fn overlapping_fixed_sets_and_stale_assignments_fail_closed() {
        let model = Family::Nano;
        let records = sample(model, Phase::Verify, 1, 20, 10, false);
        let build = |fixed| {
            compile(
                model,
                records.clone(),
                &[0.; 3],
                &[(0, 1, 1.), (0, 2, 1.)],
                Policy {
                    fixed,
                    ..Policy::default()
                },
            )
        };
        assert!(build(vec![fixed(0, 1, 10, 10), fixed(0, 2, 4, 4)]).is_err());
        let cat = build(vec![fixed(0, 1, 10, 10)]).unwrap();
        let mut s = stages(3, Backend::Hip);
        assert!(cat.choose(&s[1..], true).unwrap().is_none());
        let mut r = cat.choose(&s, false).unwrap().unwrap();
        r.moves[0].ids[1] = 0;
        assert!(r.pools().is_err());
        s[1].worker.arch = "other";
        assert!(cat.choose(&s, false).is_err());
        assert_eq!(round_us(-0.5), 0);
        assert_eq!(round_us(-1.5), -1);
    }
}
