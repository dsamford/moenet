//! Offline placement policies from the Moenet hierarchical-placement tree
//! (2130a36, f449929). See runtime/wan/{hierarchical-placement,site-cost,
//! placement-topology,run-report}.mjs and tools/gpu-chain-plan.mjs.
//! No network activity. Shortlists need model/device preflight. A measured
//! link is a price for the next admission, never an authorization to use it.
use crate::{Family, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

pub mod introductions;

pub const MAX_WORKER_SLOTS: usize = 35;
pub const HISTORY_MS: u64 = 900_000;

/// A peer not sharing reports cannot constrain the negotiated width.
/// An unknown or missing advertised width falls back to the legacy table.
pub fn nano_report_slots(peers: &[(bool, Option<usize>)]) -> usize {
    if peers
        .iter()
        .all(|&(sharing, slots)| !sharing || slots == Some(MAX_WORKER_SLOTS))
    {
        MAX_WORKER_SLOTS
    } else {
        8
    }
}

/// Map the sparse idle, queue, service and GPU columns to global worker
/// indices. Never shift a later worker to fill an absent sample.
pub fn timing_table(
    workers: &[u32],
    slots: usize,
    columns: &[(usize, [Option<f64>; 4])],
) -> Result<BTreeMap<u32, [Option<f64>; 4]>> {
    let mut ids = workers.to_vec();
    ids.sort_unstable();
    if ![8, MAX_WORKER_SLOTS].contains(&slots)
        || ids.len() > MAX_WORKER_SLOTS
        || ids.windows(2).any(|p| p[0] == p[1])
    {
        return Err("invalid timing table shape".into());
    }
    let mut data = BTreeMap::new();
    for &(slot, values) in columns {
        if slot >= slots
            || slot >= ids.len()
            || values.iter().flatten().any(|v| !v.is_finite() || *v < 0.)
            || data.insert(ids[slot], values).is_some()
        {
            return Err("invalid worker timing column".into());
        }
    }
    for id in ids {
        data.entry(id).or_insert([None; 4]);
    }
    Ok(data)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Float32,
    Bf16,
    Int8,
}

impl Format {
    pub fn wire_bytes(self, family: Family, rows: usize, head: bool) -> Result<usize> {
        if !(1..=1024).contains(&rows) {
            return Err("bad frame rows".into());
        }
        let width = if family == Family::Nano { 3072 } else { 5632 };
        let n = rows * width * if head { 1 } else { 3 };
        // One header for each frame of up to 16 rows.
        Ok(16 * rows.div_ceil(16)
            + match self {
                Self::Float32 => n * 4,
                Self::Bf16 => n * 2,
                Self::Int8 => n + n / 8,
            })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Formats {
    pub prefill: Format,
    pub decode: Format,
}

impl Formats {
    fn select(self, prompt: bool) -> Format {
        if prompt {
            self.prefill
        } else {
            self.decode
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Endpoint {
    pub id: u32,
    pub local: bool,
    pub rtt_ms: f64,
    pub up_mbps: f64,
    pub down_mbps: f64,
    pub formats: Formats,
}

/// Remote-to-remote observation. Both IDs refer to sites, never GPU ordinals.
#[derive(Clone, Copy, Debug)]
pub struct Peer {
    pub from: u32,
    pub to: u32,
    pub directed: bool,
    pub rtt_ms: f64,
    pub mbps: Option<f64>,
    pub formats: Formats,
}

fn rate(x: f64) -> bool {
    (0.001..=1e6).contains(&x)
}
impl Peer {
    fn valid(self) -> bool {
        self.from != self.to && (0.0..=60000.).contains(&self.rtt_ms) && self.mbps.is_none_or(rate)
    }
}

/// Replace observations as a group. Entries refer to enrolled worker IDs
/// until the next roster binds them to canonical site IDs.
#[derive(Default)]
pub struct History {
    at: u64,
    samples: Vec<Peer>,
}
impl History {
    pub fn record(&mut self, now_ms: u64, samples: &[Peer]) {
        self.at = now_ms;
        self.samples = samples.iter().copied().filter(|p| p.valid()).collect();
    }
    pub fn samples(&self, now_ms: u64, members: &BTreeMap<u32, u32>) -> Vec<Peer> {
        if now_ms
            .checked_sub(self.at)
            .is_none_or(|age| age >= HISTORY_MS)
        {
            return vec![];
        }
        self.samples
            .iter()
            .filter_map(|p| {
                let from = *members.get(&p.from)?;
                let to = *members.get(&p.to)?;
                (from != to).then_some(Peer { from, to, ..*p })
            })
            .collect()
    }
}

pub struct Topology {
    links: BTreeMap<u32, Endpoint>,
    peers: BTreeMap<(u32, u32), Peer>,
}
#[derive(Clone, Copy, Debug)]
pub struct Pipeline {
    pub rows: usize,
    pub tile: usize,
    pub depth: usize,
    pub head: bool,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Cost {
    pub decode_ms: f64,
    pub prefill_ms: f64,
    /// Includes device work for all other owners sharing this helper.
    pub service_ms: f64,
}
#[derive(Clone, Debug)]
pub struct Estimate {
    pub round_ms: f64,
    pub batch_ms: f64,
    pub link_ms: f64,
    /// One flag per edge between consecutive *remote* sites.
    pub direct: Vec<bool>,
}

impl Topology {
    pub(crate) fn endpoint_count(&self) -> usize {
        self.links.len()
    }

    /// Supply coordinator-to-site rates for every eligible site. Unknown
    /// rates can be represented by the fork's 100 Mbps, 50 ms fallback.
    pub fn new(endpoints: &[Endpoint], samples: &[Peer]) -> Result<Self> {
        let mut links = BTreeMap::new();
        if endpoints.is_empty() || endpoints.len() > 128 {
            return Err("invalid site inventory".into());
        }
        for &e in endpoints {
            if !rate(e.up_mbps)
                || !rate(e.down_mbps)
                || !(0.0..=60000.).contains(&e.rtt_ms)
                || links.insert(e.id, e).is_some()
            {
                return Err("invalid coordinator link".into());
            }
        }
        let mut peers = BTreeMap::new();
        for &p in samples {
            if !p.valid()
                || !links.contains_key(&p.from)
                || !links.contains_key(&p.to)
                || peers.insert((p.from, p.to), p).is_some()
                || (!p.directed && peers.insert((p.to, p.from), p).is_some())
            {
                return Err("invalid or duplicate peer cost".into());
            }
        }
        Ok(Self { links, peers })
    }

    /// The round selects the cheaper hop in each direction once. Prefill
    /// keeps that path with its own negotiated format and batch size.
    pub fn estimate(
        &self,
        family: Family,
        route: &[u32],
        shape: Pipeline,
        costs: &[Cost],
    ) -> Result<Estimate> {
        self.estimate_frames(family, route, shape, costs, 0)
    }

    fn estimate_frames(
        &self,
        family: Family,
        route: &[u32],
        shape: Pipeline,
        costs: &[Cost],
        reply_extra: usize,
    ) -> Result<Estimate> {
        if route.is_empty()
            || route.len() >= family.routed().len()
            || route.iter().collect::<BTreeSet<_>>().len() != route.len()
            || !(1..=16).contains(&shape.depth)
            || costs.iter().any(|c| {
                [c.decode_ms, c.prefill_ms, c.service_ms]
                    .iter()
                    .any(|v| !v.is_finite() || *v < 0.)
            })
        {
            return Err("invalid pipeline".into());
        }
        let chain = route
            .iter()
            .map(|id| self.links.get(id).ok_or("unknown endpoint"))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut direct = vec![false; chain.len() - 1];
        let mut trip = |prompt: bool| -> Result<(f64, f64)> {
            let rows = if prompt { shape.rows } else { shape.tile };
            let tx = |f: Formats, head: bool, rate: f64| -> Result<f64> {
                Ok(f.select(prompt).wire_bytes(family, rows, head)? as f64 * 8. / 1000. / rate)
            };
            let mut latency = 0.;
            let mut peak = 0f64;
            let mut internet = [0.; 2];
            for (i, site) in chain.iter().enumerate() {
                let up = tx(site.formats, false, site.up_mbps)?;
                if i > 0 {
                    let prev = chain[i - 1];
                    if let Some(edge) = self.peers.get(&(prev.id, site.id)) {
                        let send = tx(edge.formats, false, edge.mbps.unwrap_or(100.))?;
                        let flight = send + edge.rtt_ms / 2.;
                        if !prompt {
                            let relay = tx(prev.formats, false, prev.down_mbps)?
                                + prev.rtt_ms / 2.
                                + site.rtt_ms / 2.
                                + up;
                            direct[i - 1] = flight < relay;
                        }
                        if direct[i - 1] {
                            latency += flight;
                            peak = peak.max(send);
                            continue;
                        }
                    }
                }
                latency += up + site.rtt_ms / 2.;
                if site.local {
                    peak = peak.max(up)
                } else {
                    internet[0] += up
                }
            }
            for (i, site) in chain.iter().enumerate() {
                if i < direct.len() && direct[i] {
                    continue;
                }
                let down = tx(
                    site.formats,
                    shape.head && i == direct.len(),
                    site.down_mbps,
                )?;
                let down =
                    down + (reply_extra * rows.div_ceil(16)) as f64 * 8. / 1000. / site.down_mbps;
                latency += down + site.rtt_ms / 2.;
                if site.local {
                    peak = peak.max(down)
                } else {
                    internet[1] += down
                }
            }
            Ok((latency, peak.max(internet[0]).max(internet[1])))
        };
        let (link_ms, _) = trip(false)?;
        let (prefill, network) = trip(true)?;
        let (fixed, card) = if family == Family::Nano {
            (10., 2.5)
        } else {
            (0., 0.)
        };
        let stage = costs
            .iter()
            .map(|c| (c.prefill_ms + card).max(c.service_ms))
            .fold(network, f64::max);
        let round_ms = fixed
            + costs.iter().map(|c| c.decode_ms).sum::<f64>()
            + costs.len() as f64 * card
            + link_ms;
        let loop_ms =
            costs.iter().map(|c| c.prefill_ms).sum::<f64>() + costs.len() as f64 * card + prefill;
        if !round_ms.is_finite() || !loop_ms.is_finite() {
            return Err("nonfinite service estimate".into());
        }
        Ok(Estimate {
            round_ms,
            link_ms,
            direct,
            batch_ms: stage.max(loop_ms / shape.depth as f64),
        })
    }

    /// The coordinator is implicit. Pin the selected worker tail. Through
    /// six total sites all intermediate permutations survive. Only a
    /// strictly cheaper, preflighted order can displace the original.
    pub fn order_flash(
        &self,
        route: &[u32],
        rows: usize,
        depth: usize,
        allow_reorder: bool,
        mut feasible: impl FnMut(&[u32]) -> bool,
    ) -> Result<Vec<u32>> {
        let score = |path: &[u32]| -> Result<f64> {
            let t = self.estimate(
                Family::Flash,
                path,
                Pipeline {
                    rows,
                    tile: 4,
                    depth,
                    head: true,
                },
                &[],
            )?;
            Ok(t.round_ms.ln() + t.batch_ms.ln())
        };
        let base = score(route)?;
        if allow_reorder && route.len() >= 3 && !self.peers.is_empty() {
            let (tail, rest) = route.split_last().unwrap();
            let mut frontier = vec![(0., vec![])];
            for k in 1..=rest.len() {
                let mut next = Vec::new();
                for (_, prev) in frontier {
                    for &id in rest {
                        if prev.contains(&id) {
                            continue;
                        }
                        let mut path = prev.clone();
                        path.push(id);
                        if k == rest.len() {
                            path.push(*tail)
                        }
                        next.push((score(&path)?, path));
                    }
                }
                next.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                next.truncate(24);
                frontier = next;
            }
            let (best, path) = frontier.remove(0);
            if best < base - 1e-9 && feasible(&path) {
                return Ok(path);
            }
        }
        if feasible(route) {
            Ok(route.to_vec())
        } else {
            Err("Flash route failed preflight".into())
        }
    }
}

/// Local suffix candidates for pools too large for the exact subset table.
/// Edges must already have passed the architecture, path and VRAM gates.
#[derive(Clone, Copy, Debug)]
pub struct PoolEdge {
    pub source: usize,
    pub target: usize,
    pub delta_us: i64,
    pub kept: bool,
    pub units: u32,
}

/// Return indices into edges. Move an earlier assignment along an
/// augmenting path if needed to cover every mandatory owner.
pub fn large_pool_pairs(
    mandatory: &[bool],
    edges: &[PoolEdge],
    retain: bool,
) -> Result<Option<Vec<usize>>> {
    let n = mandatory.len();
    if n > 36 {
        return Err("invalid helper pool size".into());
    }
    let mut choices = vec![Vec::new(); n];
    let mut optional = vec![];
    for (i, e) in edges.iter().enumerate() {
        if e.source >= n || e.target >= n || e.source == e.target || e.units == 0 {
            return Err("invalid local suffix edge".into());
        }
        if mandatory[e.target] {
            continue;
        }
        choices[e.source].push(i);
        if !mandatory[e.source] && (retain || e.delta_us < 0 || e.delta_us == 0 && e.kept) {
            optional.push(i)
        }
    }
    let key = |&i: &usize| {
        let e = &edges[i];
        (e.delta_us, !e.kept, e.units)
    };
    for c in &mut choices {
        c.sort_by_key(key);
    }
    optional.sort_by_key(key);
    let mut owners: Vec<_> = (0..n).filter(|&i| mandatory[i]).collect();
    owners.sort_by_key(|&i| choices[i].len());
    let mut assigned = vec![None; n];
    fn augment(
        source: usize,
        choices: &[Vec<usize>],
        edges: &[PoolEdge],
        assigned: &mut [Option<usize>],
        seen: &mut [bool],
    ) -> bool {
        for &i in &choices[source] {
            let target = edges[i].target;
            if std::mem::replace(&mut seen[target], true) {
                continue;
            }
            if let Some(prior) = assigned[target] {
                if !augment(edges[prior].source, choices, edges, assigned, seen) {
                    continue;
                }
            }
            assigned[target] = Some(i);
            return true;
        }
        false
    }
    for source in owners {
        if !augment(source, &choices, edges, &mut assigned, &mut vec![false; n]) {
            return Ok(None);
        }
    }
    let mut used = mandatory.to_vec();
    let mut pairs = Vec::new();
    for i in assigned.into_iter().flatten() {
        used[edges[i].target] = true;
        pairs.push(i);
    }
    for i in optional {
        let e = &edges[i];
        if !used[e.source] && !used[e.target] {
            used[e.source] = true;
            used[e.target] = true;
            pairs.push(i)
        }
    }
    Ok(Some(pairs))
}

#[derive(Clone, Debug)]
pub struct Gpu {
    pub site: u32,
    pub id: u32,
    /// Minimum of available bytes and the active VRAM policy limit.
    pub capacity: u64,
    /// Mean prompt cost from a calibrated per-layer table when available.
    pub layer_ms: f64,
    pub transit_ms: f64,
    /// Include both endpoints of every fixed expert relationship.
    pub fixed: bool,
}
#[derive(Default, Clone)]
struct Portfolio {
    ids: Vec<usize>,
    capacity: f64,
    speed: f64,
    transit: f64,
}
impl Portfolio {
    fn scores(&self) -> [f64; 4] {
        [
            self.capacity,
            self.speed,
            self.speed / (1. + self.transit),
            self.capacity / (1. + self.transit),
        ]
    }
}

fn retain_bucket(bucket: &mut [Option<Portfolio>; 4], item: Portfolio) {
    for (i, (slot, score)) in bucket.iter_mut().zip(item.scores()).enumerate() {
        if slot.as_ref().is_none_or(|old| {
            let prior = old.scores()[i];
            score > prior
                || score == prior
                    && (item.transit < old.transit
                        || item.transit == old.transit
                            && item.capacity + item.speed > old.capacity + old.speed)
        }) {
            *slot = Some(item.clone());
        }
    }
}

/// The inventory starts with the coordinator. Nano models an elastic
/// two-site roster here. Use choose_nano for multi-machine Nano chains.
/// Results are indices, not ordinal masks. Every candidate still needs an
/// interval solver and the model's normal admission checks.
pub fn gpu_rosters(
    model: Family,
    inventory: &[Gpu],
    required: &BTreeSet<u32>,
    previous: &[(u32, u32)],
) -> Result<Vec<Vec<usize>>> {
    let slots = model.routed().len() - 1;
    let limit = if model == Family::Flash { 128 } else { 28 };
    if inventory.len() < 2 || inventory.len() > limit + 1 {
        return Err("bad GPU inventory size".into());
    }
    let mut ids = BTreeMap::new();
    let mut groups: Vec<Vec<usize>> = vec![];
    for (i, d) in inventory.iter().enumerate() {
        if !d.layer_ms.is_finite()
            || d.layer_ms <= 0.
            || !(1. / d.layer_ms).is_finite()
            || !d.transit_ms.is_finite()
            || d.transit_ms < 0.
            || ids.insert((d.site, d.id), i).is_some()
        {
            return Err("bad GPU identity or price".into());
        }
        if i == 0 {
            continue;
        }
        if d.site == inventory[0].site {
            return Err("remote site aliases coordinator".into());
        }
        if let Some(g) = groups.iter_mut().find(|g| inventory[g[0]].site == d.site) {
            g.push(i)
        } else {
            groups.push(vec![i]);
        }
    }
    if groups.len() > if model == Family::Flash { 35 } else { 1 }
        || groups
            .iter()
            .any(|g| g.len() > model.routed().len() - 1 + usize::from(model == Family::Nano))
        || !required
            .iter()
            .all(|id| groups.iter().any(|g| inventory[g[0]].site == *id))
    {
        return Err("bad site inventory or required site".into());
    }
    let all: Vec<_> = (1..inventory.len()).collect();
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let mut offer = |mut indices: Vec<usize>| {
        indices.sort_unstable();
        if indices.is_empty()
            || indices.len() > slots
            || indices.windows(2).any(|p| p[0] == p[1])
            || indices[0] == 0
            || !required
                .iter()
                .all(|site| indices.iter().any(|&i| inventory[i].site == *site))
            || all
                .iter()
                .any(|&i| inventory[i].fixed && !indices.contains(&i))
            || !seen.insert(indices.clone())
        {
            return;
        }
        indices.insert(0, 0);
        out.push(indices)
    };
    // A Flash worker independently replays assignment order. Keep the
    // descending subset order through the legacy twelve-card inventory.
    let exhaustive = if model == Family::Flash { 12 } else { 8 };
    if all.len() <= exhaustive {
        for bits in (1..1usize << all.len()).rev() {
            offer(
                all.iter()
                    .copied()
                    .filter(|&i| bits & (1 << (i - 1)) != 0)
                    .collect(),
            );
        }
        return Ok(out);
    }
    offer(all.clone());
    if let Some(prev) = previous
        .iter()
        .map(|k| ids.get(k).copied())
        .collect::<Option<Vec<_>>>()
    {
        offer(prev);
    }
    let mut frontier = vec![vec![]; slots + 1];
    frontier[0].push(Portfolio::default());
    let capacity = |i: usize| inventory[i].capacity as f64 / 1073741824.;
    let speed = |i: usize| {
        if inventory[i].capacity == 0 {
            0.
        } else {
            1. / inventory[i].layer_ms
        }
    };
    for group in &groups {
        let first = &inventory[group[0]];
        let (fixed, mut rest): (Vec<_>, Vec<_>) =
            group.iter().copied().partition(|&i| inventory[i].fixed);
        let mut alternatives = vec![];
        let mut unique = BTreeSet::new();
        for metric in 0..3 {
            let rank = |i| match metric {
                0 => speed(i),
                1 => capacity(i),
                _ => (speed(i) * capacity(i)).sqrt(),
            };
            rest.sort_by(|&a, &b| rank(b).total_cmp(&rank(a)).then(a.cmp(&b)));
            for n in 0..=rest.len() {
                let mut ids = fixed.clone();
                ids.extend_from_slice(&rest[..n]);
                if ids.len() > slots || ids.is_empty() && required.contains(&first.site) {
                    continue;
                }
                ids.sort_unstable();
                if unique.insert(ids.clone()) {
                    alternatives.push(Portfolio {
                        capacity: ids.iter().copied().map(capacity).sum(),
                        speed: ids.iter().copied().map(speed).sum(),
                        transit: if ids.is_empty() { 0. } else { first.transit_ms },
                        ids,
                    })
                }
            }
        }
        let mut next = vec![[None, None, None, None]; slots + 1];
        for prefix in frontier.iter().flatten() {
            for option in &alternatives {
                let n = prefix.ids.len() + option.ids.len();
                if n > slots {
                    continue;
                }
                let mut ids = prefix.ids.clone();
                ids.extend(&option.ids);
                retain_bucket(
                    &mut next[n],
                    Portfolio {
                        ids,
                        capacity: prefix.capacity + option.capacity,
                        speed: prefix.speed + option.speed,
                        transit: prefix.transit + option.transit,
                    },
                )
            }
        }
        frontier = next
            .into_iter()
            .map(|bucket| {
                let mut used = BTreeSet::new();
                bucket
                    .into_iter()
                    .flatten()
                    .filter(|v| used.insert(v.ids.clone()))
                    .collect()
            })
            .collect();
    }
    for option in frontier.into_iter().rev().flatten() {
        offer(option.ids)
    }
    if all.len() - 1 <= slots {
        for &omit in &all {
            offer(all.iter().copied().filter(|&i| i != omit).collect())
        }
    }
    for group in groups {
        offer(group)
    }
    Ok(out)
}

/// Per-GPU result from the model's memory and local expert solver. All
/// indices are in the candidate roster order, starting at the coordinator.
#[derive(Debug, Clone, Copy)]
pub struct Allocation {
    pub groups: usize,
    pub estimated: u64,
    /// Free before admission, before the policy cap.
    pub free: u64,
    pub cost: Cost,
}

#[derive(Clone, Debug)]
pub struct RankedRoster {
    pub indices: Vec<usize>,
    pub allocations: Vec<Allocation>,
    pub network: Option<Estimate>,
    pub safe: bool,
    pub retained_cut: bool,
    pub score: f64,
    pub spare: u64,
    pub work: f64,
}

impl RankedRoster {
    fn beats(&self, b: &Self) -> bool {
        if self.safe != b.safe {
            return self.safe;
        }
        self.score
            .total_cmp(&b.score)
            .then(self.work.total_cmp(&b.work))
            .then(self.indices.len().cmp(&b.indices.len()))
            .then(b.spare.cmp(&self.spare))
            .then(self.indices.cmp(&b.indices))
            .is_lt()
    }
}

/// Rank admitted plans with the elastic-placement.mjs safety-first
/// objective. The solver returns None for infeasible cuts. When the second
/// parameter is true it must reprice the actual incumbent counts and
/// helper assignments on the fresh probe. Never reuse stale timings.
/// The optional network model adds the same measured directed paths to
/// each candidate. Direct topologies and fixed layouts can decline a
/// candidate in the solver before it participates in ranking.
pub fn rank_gpu_subsets(
    family: Family,
    inventory: &[Gpu],
    required: &BTreeSet<u32>,
    previous: &[(u32, u32)],
    network: Option<(&Topology, Pipeline)>,
    mut place: impl FnMut(&[usize], bool) -> Result<Option<Vec<Allocation>>>,
) -> Result<RankedRoster> {
    let mut best: Option<RankedRoster> = None;
    let mut keep = Vec::new();
    for indices in gpu_rosters(family, inventory, required, previous)? {
        let same = indices[1..]
            .iter()
            .map(|&i| (inventory[i].site, inventory[i].id))
            .eq(previous.iter().copied());
        let mut path = Vec::new();
        for &index in &indices[1..] {
            let site = inventory[index].site;
            if path.last() != Some(&site) {
                if path.contains(&site) {
                    return Err("noncontiguous site order".into());
                }
                path.push(site);
            }
        }
        let mut evaluate = |retained_cut| -> Result<Option<RankedRoster>> {
            let Some(allocations) = place(&indices, retained_cut)? else {
                return Ok(None);
            };
            if allocations.len() != indices.len() {
                return Err("missing allocation".into());
            }
            let mut groups = 0usize;
            let mut safe = true;
            let mut spare = u64::MAX;
            let mut peak = 0f64;
            let mut work = 0.;
            let mut costs = Vec::new();
            for (&i, a) in indices.iter().zip(&allocations) {
                let c = a.cost;
                if a.groups == 0
                    || a.groups > family.routed().len()
                    || [c.prefill_ms, c.decode_ms, c.service_ms]
                        .iter()
                        .any(|v| !v.is_finite() || *v < 0.)
                {
                    return Err("invalid allocation cost or cut".into());
                }
                groups += a.groups;
                let Some(left) = inventory[i].capacity.min(a.free).checked_sub(a.estimated) else {
                    return Ok(None);
                };
                spare = spare.min(left);
                safe &= a.free - a.estimated >= 512 << 20;
                peak = peak.max(c.prefill_ms).max(c.service_ms);
                work += c.decode_ms;
                costs.push(c);
            }
            if groups != family.routed().len() || peak <= 0. || work <= 0. || !work.is_finite() {
                return Err("incomplete or invalid layout".into());
            }
            let timing = network
                .map(|(mesh, shape)| mesh.estimate(family, &path, shape, &costs))
                .transpose()?;
            let score = timing
                .as_ref()
                .map_or(peak.ln() + work.ln(), |t| t.batch_ms.ln() + t.round_ms.ln());
            Ok(Some(RankedRoster {
                indices: indices.clone(),
                allocations,
                network: timing,
                safe,
                retained_cut,
                score,
                spare,
                work,
            }))
        };
        let Some(proposal) = evaluate(false)? else {
            continue;
        };
        if same {
            if let Some(old) = evaluate(true)? {
                keep.push(old)
            }
            keep.push(proposal.clone());
        }
        if best.as_ref().is_none_or(|b| proposal.beats(b)) {
            best = Some(proposal)
        }
    }
    let best = best.ok_or("no admitted GPU roster in placement search")?;
    Ok(keep
        .into_iter()
        .find(|c| c.safe == best.safe && c.score <= best.score + 1.03f64.ln())
        .unwrap_or(best))
}

/// One site contributes all its GPUs in the order held by the caller.
#[derive(Clone, Copy, Debug)]
pub struct Machine {
    pub id: u32,
    pub cards: usize,
    pub tail: bool,
}

pub struct NanoRequest<'a> {
    pub coordinator: Machine,
    pub machines: &'a [Machine],
    pub required: &'a [u32],
    pub fixed: Option<&'a [u32]>,
    pub incumbent: Option<&'a [u32]>,
    pub most: usize,
    pub pipeline: Pipeline,
}

/// Prices for one legal half-open interval of routed layers. Include all
/// model state, withheld margin, IPC and any fixed expert adjustments.
#[derive(Clone, Copy, Debug)]
pub struct Quote {
    pub need: u64,
    pub budget: u64,
    pub fetch: usize,
    pub cost: Cost,
}

#[derive(Clone, Debug)]
pub struct Chain {
    pub route: Vec<u32>,
    /// One count per GPU, starting with every coordinator GPU.
    pub counts: Vec<usize>,
    pub fetch: usize,
    pub timing: Estimate,
    /// The busiest GPU's time for a prompt batch.
    pub peak_ms: f64,
    pub bounded: bool,
}

#[derive(Clone, Default)]
struct Cut {
    counts: Vec<usize>,
    costs: Vec<Cost>,
    serial: f64,
    peak: f64,
    fetch: usize,
}
fn keys(a: f64, b: f64, balance: bool) -> [f64; 2] {
    if balance {
        [b, a]
    } else {
        [a, b]
    }
}

fn intervals(
    machine: Machine,
    start: usize,
    n: usize,
    balance: bool,
    allow_empty: bool,
    quote: &impl Fn(u32, usize, Range<usize>) -> Option<Quote>,
) -> Result<Vec<Option<Cut>>> {
    let mut states = vec![None; n + 1];
    states[start] = Some(Cut::default());
    for card in 0..machine.cards {
        let mut next: Vec<Option<Cut>> = vec![None; n + 1];
        for (lo, state) in states.iter().enumerate().take(n) {
            let Some(prev) = state else { continue };
            for (end, target) in next
                .iter_mut()
                .enumerate()
                .skip(lo + usize::from(!allow_empty))
            {
                let Some(q) = quote(machine.id, card, lo..end) else {
                    continue;
                };
                if q.need > q.budget {
                    continue;
                }
                let c = q.cost;
                if q.fetch > end - lo
                    || [c.decode_ms, c.prefill_ms, c.service_ms]
                        .iter()
                        .any(|v| !v.is_finite() || *v < 0.)
                {
                    return Err("invalid routed interval price".into());
                }
                let serial = prev.serial + c.decode_ms;
                let peak = prev.peak.max(c.prefill_ms).max(c.service_ms);
                let fetch = prev.fetch + q.fetch;
                if target.as_ref().is_some_and(|old| {
                    (keys(old.serial, old.peak, balance), old.fetch)
                        <= (keys(serial, peak, balance), fetch)
                }) {
                    continue;
                }
                let mut counts = prev.counts.clone();
                counts.push(end - lo);
                let mut costs = prev.costs.clone();
                costs.push(c);
                *target = Some(Cut {
                    counts,
                    costs,
                    serial,
                    peak,
                    fetch,
                });
            }
        }
        states = next;
    }
    Ok(states)
}

#[derive(Clone, Default)]
struct Prefix {
    order: Vec<u32>,
    cut: Cut,
    /// Number of mandatory machines not yet in the route.
    pending: usize,
    reserved: usize,
    rank: [f64; 2],
}
impl Prefix {
    fn better(&self, old: &Self) -> bool {
        (self.rank, self.cut.fetch) < (old.rank, old.cut.fetch)
    }
}

fn retain_prefix(list: &mut Vec<Prefix>, item: &Prefix, progress: bool) {
    let width = if progress { 4 } else { 12 };
    let better = |p: &Prefix| {
        if progress && p.pending != item.pending {
            item.pending < p.pending
        } else {
            item.better(p)
        }
    };
    if list.len() == width && !better(&list[width - 1]) {
        return;
    }
    if let Some(at) = list.iter().position(|p| p.order == item.order) {
        if !better(&list[at]) {
            return;
        }
        list.remove(at);
    }
    let at = list.iter().position(better).unwrap_or(list.len());
    list.insert(at, item.clone());
    list.truncate(width);
}

/// A chain with more machines needs at most this share of the time of the
/// shorter one, for a round or for a prompt batch.
const FASTER: f64 = 0.9;

/// The fastest prompts among the chains with about the shortest round. Of
/// about equal ones, the chain that loads least, and then the one that
/// divides the work most evenly: behind a slow link, the times don't show it.
fn fastest<'a>(found: &[&'a Chain]) -> Option<&'a Chain> {
    let rounds = found.iter().map(|p| p.timing.round_ms);
    let best = rounds.min_by(f64::total_cmp)?;
    let near = || {
        let all = found.iter().copied();
        all.filter(|p| p.timing.round_ms <= 1.1 * best)
    };
    let chosen = near().reduce(|a, b| {
        let speed = a.timing.batch_ms / b.timing.batch_ms;
        if speed > 1.001 || (speed - 1.).abs() <= 0.001 && b.timing.round_ms < a.timing.round_ms {
            b
        } else {
            a
        }
    })?;
    let equal = near().filter(|p| {
        p.timing.round_ms <= chosen.timing.round_ms * 1.02
            && p.timing.batch_ms * 0.98 <= chosen.timing.batch_ms
    });
    Some(equal.fold(chosen, |a, b| {
        let less = b.fetch < a.fetch || b.fetch == a.fetch && b.peak_ms < a.peak_ms;
        if less {
            b
        } else {
            a
        }
    }))
}

impl Topology {
    /// Search decoder and balanced prompt objectives separately. At most
    /// eight unmeasured sites use exact subset state. With measurements
    /// from six candidates, or above eight candidates, keep two bounded
    /// frontiers per cut. The callback supplies cache and VRAM feasibility
    /// per GPU. The final callback rechecks whole-chain restrictions.
    pub fn choose_nano(
        &self,
        r: &NanoRequest<'_>,
        quote: impl Fn(u32, usize, Range<usize>) -> Option<Quote>,
        feasible: impl Fn(&Chain) -> bool,
    ) -> Result<Chain> {
        self.choose_family(Family::Nano, r, quote, feasible)
    }

    /// Use the same path and interval search for either routed stack.
    /// Both the quoted cuts and all traffic estimates use the chosen family.
    pub fn choose_family(
        &self,
        family: Family,
        r: &NanoRequest<'_>,
        quote: impl Fn(u32, usize, Range<usize>) -> Option<Quote>,
        feasible: impl Fn(&Chain) -> bool,
    ) -> Result<Chain> {
        // DFR2 includes a 32-byte state header in every residual reply,
        // even without taps. Leave the original fork estimator unchanged.
        let reply_extra = if family == Family::Flash { 32 } else { 0 };
        let card_ms = if family == Family::Nano { 2.5 } else { 0. };
        let n = family.routed().len();
        let local = r.coordinator;
        if r.machines.is_empty()
            || r.machines.len() > 128
            || local.cards == 0
            || local.cards >= n
            || r.most == 0
        {
            return Err("invalid routed roster".into());
        }
        let mut by_id = BTreeMap::new();
        for m in r.machines {
            if m.id == local.id
                || m.cards == 0
                || m.cards > n
                || !self.links.contains_key(&m.id)
                || by_id.insert(m.id, m).is_some()
            {
                return Err("invalid machine".into());
            }
        }
        let required: BTreeSet<_> = r.required.iter().copied().collect();
        // A Flash coordinator may have room only for the dense ends, head
        // and draft. A 0..0 quote still has to admit that local state.
        let borders_only = family == Family::Flash && local.cards == 1;
        let minimum = if borders_only { 0 } else { local.cards };
        let most = r.most.min(n - minimum).min(n - 1);
        if required.len() > most || required.iter().any(|id| !by_id.contains_key(id)) {
            return Err("invalid required machines".into());
        }
        let reserve: usize = required.iter().map(|id| by_id[id].cards).sum();
        if reserve + minimum > n {
            return Err("too many required GPUs".into());
        }
        let valid_order = |ids: &[u32]| {
            !ids.is_empty()
                && ids.len() <= most
                && ids.iter().all(|id| by_id.contains_key(id))
                && ids.iter().collect::<BTreeSet<_>>().len() == ids.len()
                && required.iter().all(|id| ids.contains(id))
                && (!r.pipeline.head || by_id[ids.last().unwrap()].tail)
        };
        if r.fixed.is_some_and(|ids| !valid_order(ids)) {
            return Err("invalid fixed order".into());
        }
        let bounded = r.fixed.is_none()
            && (r.machines.len() > 8 || r.machines.len() >= 6 && !self.peers.is_empty());
        let mut found = Vec::new();
        let mut passes = vec![r.fixed];
        if bounded {
            if let Some(keep) = r.incumbent.filter(|ids| valid_order(ids)) {
                passes.push(Some(keep))
            }
        }
        for fixed in passes {
            for balance in [false, true] {
                let mut rows = vec![Vec::<Prefix>::new(); n + 1];
                let mut progress = rows.clone();
                // Keep an index into the per-cut vectors. Repeatedly
                // scanning all subset/endpoint states for each proposal
                // makes the exact eight-site case needlessly expensive.
                let mut states = vec![BTreeMap::<Vec<u32>, usize>::new(); n + 1];
                for (end, cut) in intervals(local, 0, n, balance, borders_only, &quote)?
                    .into_iter()
                    .enumerate()
                {
                    if let Some(cut) = cut.filter(|_| end < n && end + reserve <= n) {
                        rows[end].push(Prefix {
                            cut,
                            pending: required.len(),
                            reserved: reserve,
                            ..Prefix::default()
                        })
                    }
                }
                for start in minimum..n {
                    let mut incoming = std::mem::take(&mut rows[start]);
                    for p in std::mem::take(&mut progress[start]) {
                        if !incoming.iter().any(|i| i.order == p.order) {
                            incoming.push(p)
                        }
                    }
                    if incoming.is_empty() {
                        continue;
                    }
                    for m in r.machines {
                        if start + m.cards > n {
                            continue;
                        }
                        let needed = required.contains(&m.id);
                        let mut cuts = None;
                        for prev in &incoming {
                            let count = prev.order.len() + 1;
                            if prev.order.contains(&m.id)
                                || fixed.is_some_and(|ids| ids.get(count - 1) != Some(&m.id))
                            {
                                continue;
                            }
                            let pending = prev.pending - usize::from(needed);
                            let reserved = prev.reserved - if needed { m.cards } else { 0 };
                            if count + pending > most || start + m.cards + reserved > n {
                                continue;
                            }
                            let more = count < most
                                && fixed.is_none_or(|ids| count < ids.len())
                                && r.machines.iter().any(|other| {
                                    other.id != m.id
                                        && (!r.pipeline.head || other.tail)
                                        && !prev.order.contains(&other.id)
                                });
                            let final_ok = pending == 0
                                && (!r.pipeline.head || m.tail)
                                && fixed.is_none_or(|ids| ids.len() == count);
                            if !more && !final_ok {
                                continue;
                            }
                            if cuts.is_none() {
                                cuts = Some(intervals(*m, start, n, balance, false, &quote)?)
                            }
                            let mut order = prev.order.clone();
                            order.push(m.id);
                            let mut key = order.clone();
                            if !bounded && fixed.is_none() && r.machines.len() >= 6 {
                                // With unmeasured links and the same tail,
                                // all orders of a subset have the same relay
                                // cost for any subsequent continuation.
                                key[..count - 1].sort_unstable();
                            }
                            let net = self.estimate_frames(
                                family,
                                &order,
                                Pipeline {
                                    head: false,
                                    ..r.pipeline
                                },
                                &[],
                                reply_extra,
                            )?;
                            for (end, addition) in cuts
                                .as_ref()
                                .unwrap()
                                .iter()
                                .enumerate()
                                .take(n + 1 - reserved)
                            {
                                let Some(q) = addition else { continue };
                                if (end == n && !final_ok) || (end < n && !more) {
                                    continue;
                                }
                                let mut cut = prev.cut.clone();
                                cut.counts.extend(&q.counts);
                                cut.costs.extend(&q.costs);
                                cut.serial += q.serial;
                                cut.peak = cut.peak.max(q.peak);
                                cut.fetch += q.fetch;
                                if end == n {
                                    let timing = self.estimate_frames(
                                        family,
                                        &order,
                                        r.pipeline,
                                        &cut.costs,
                                        reply_extra,
                                    )?;
                                    let plan = Chain {
                                        route: order.clone(),
                                        counts: cut.counts,
                                        fetch: cut.fetch,
                                        timing,
                                        peak_ms: cut.peak,
                                        bounded,
                                    };
                                    if feasible(&plan) {
                                        found.push(plan)
                                    }
                                    continue;
                                }
                                let rank = keys(
                                    cut.serial + cut.counts.len() as f64 * card_ms + net.link_ms,
                                    (cut.peak + card_ms).max(net.batch_ms),
                                    balance,
                                );
                                let item = Prefix {
                                    order: order.clone(),
                                    cut,
                                    rank,
                                    pending,
                                    reserved,
                                };
                                if bounded && fixed.is_none() {
                                    retain_prefix(&mut rows[end], &item, false);
                                    if pending < required.len() {
                                        retain_prefix(&mut progress[end], &item, true)
                                    }
                                } else if let Some(&index) = states[end].get(&key) {
                                    let old = &mut rows[end][index];
                                    if item.better(old) {
                                        *old = item
                                    }
                                } else {
                                    states[end].insert(key.clone(), rows[end].len());
                                    rows[end].push(item)
                                }
                            }
                        }
                    }
                }
            }
        }
        // Each further machine can fail too, so a longer chain has to be worth it.
        let longest = found.iter().map(|p| p.route.len()).max();
        let mut chosen: Option<&Chain> = None;
        for machines in 1..=longest.unwrap_or(0) {
            let worth = |p: &&Chain| {
                chosen.is_none_or(|c| {
                    p.timing.round_ms <= FASTER * c.timing.round_ms
                        || p.timing.batch_ms <= FASTER * c.timing.batch_ms
                })
            };
            let same = found.iter().filter(|p| p.route.len() == machines);
            chosen = fastest(
                &chosen
                    .into_iter()
                    .chain(same.filter(worth))
                    .collect::<Vec<_>>(),
            );
        }
        let mut chosen = chosen.ok_or("no admitted chain in search")?;
        if let Some(keep) = r.incumbent {
            if let Some(loaded) = found
                .iter()
                .filter(|p| p.route == keep)
                .min_by(|a, b| a.timing.round_ms.total_cmp(&b.timing.round_ms))
            {
                if chosen.timing.round_ms * 1.1 > loaded.timing.round_ms {
                    chosen = loaded
                }
            }
        }
        Ok(chosen.clone())
    }
}

/// A negotiated limit for an already authenticated Flash offer. The
/// transport is responsible for validating the operation, length prefix,
/// deadline and typed snapshot before handing it to the planner.
#[derive(Default, Debug)]
pub struct AssignmentLimit {
    wide: bool,
}
impl AssignmentLimit {
    pub const EXTENDED: usize = 1 << 20;
    pub fn negotiated(offer: Option<usize>, ack: Option<usize>) -> Self {
        Self {
            wide: offer == Some(Self::EXTENDED) && ack == offer,
        }
    }
    pub fn check(&mut self, assignment: bool, bytes: usize) -> Result<()> {
        let wide = assignment && std::mem::take(&mut self.wide);
        if bytes < 2 || bytes > if wide { Self::EXTENDED } else { 65536 } {
            return Err("invalid control frame length".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Padding {
    None,
    Bucket16,
    Full,
}

/// Offline MBL1 increment per physical leg, excluding activation and TLS.
#[derive(Clone, Copy, Debug)]
pub struct Border {
    pub model: Family,
    pub rows: usize,
    pub relay: bool,
    pub split: bool,
    pub padding: Padding,
}
impl Border {
    pub fn bytes(self, jobs: usize) -> Result<u64> {
        if !(1..=16).contains(&self.rows)
            || jobs > 10 * self.rows
            || self.relay && self.padding == Padding::None
        {
            return Err("invalid border shape or padding".into());
        }
        let max = 10 * self.rows;
        let slots = match self.padding {
            Padding::None => jobs,
            Padding::Bucket16 => max.min(16 * jobs.div_ceil(16).max(1)),
            Padding::Full => max,
        };
        let header = if self.relay { 64 } else { 48 };
        let latent = if self.model == Family::Nano {
            3072
        } else {
            6144
        };
        Ok((header * (1 + usize::from(self.split))
            + 60 * self.rows
            + 4 * slots.div_ceil(2)
            + slots * latent) as u64)
    }
    /// Round after padding each observed batch, including zero jobs.
    pub fn mean(self, counts: &[u64]) -> Result<u64> {
        self.bytes(0)?;
        let peak = self.bytes(10 * self.rows)?;
        if counts.len() != 10 * self.rows + 1 {
            return Err("invalid histogram".into());
        }
        let mut n = 0u64;
        let mut sum = 0;
        for (jobs, &v) in counts.iter().enumerate() {
            n = n.checked_add(v).ok_or("border count overflow")?;
            if n > ((1u64 << 53) - 1) / peak {
                return Err("unsafe border count".into());
            }
            sum += self.bytes(jobs)? * v;
        }
        if n == 0 {
            return Err("no border samples".into());
        }
        Ok(sum.div_ceil(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn endpoint(id: u32) -> Endpoint {
        Endpoint {
            id,
            local: id == 1,
            rtt_ms: 40.,
            up_mbps: 200.,
            down_mbps: 150.,
            formats: Formats {
                prefill: Format::Bf16,
                decode: Format::Float32,
            },
        }
    }
    fn peer(from: u32, to: u32) -> Peer {
        Peer {
            from,
            to,
            directed: true,
            rtt_ms: 2.,
            mbps: Some(2000.),
            formats: Formats {
                prefill: Format::Float32,
                decode: Format::Int8,
            },
        }
    }

    #[test]
    fn wire_cost_matches_js_phase_and_service_fixture() {
        let slow = Peer {
            rtt_ms: 300.,
            mbps: Some(20.),
            ..peer(2, 3)
        };
        let mesh = Topology::new(
            &[endpoint(1), endpoint(2), endpoint(3)],
            &[peer(1, 2), slow],
        )
        .unwrap();
        let mut costs = std::array::from_fn::<_, 4, _>(|i| Cost {
            decode_ms: [3., 5., 7., 9.][i],
            prefill_ms: [4., 6., 7., 8.][i],
            service_ms: [9., 4., 8., 10.][i],
        });
        let calc = |costs: &[Cost]| {
            mesh.estimate(
                Family::Flash,
                &[1, 2, 3],
                Pipeline {
                    rows: 16,
                    tile: 4,
                    depth: 5,
                    head: true,
                },
                costs,
            )
            .unwrap()
        };
        let p = calc(&costs);
        assert_eq!(p.direct, [true, false]);
        // runtime/wan/site-cost.mjs with the Flash wireSize at 2130a36.
        assert!((p.round_ms - 146.157952).abs() < 1e-10);
        assert!((p.link_ms - 122.157952).abs() < 1e-10);
        assert!((p.batch_ms - 38.449493333333336).abs() < 1e-10);
        costs[3].service_ms = 70.;
        assert_eq!(calc(&costs).batch_ms, 70.);
        assert_eq!(calc(&costs).round_ms, p.round_ms);
    }

    #[test]
    fn flash_tail_and_preflight_are_binding() {
        let route = [1, 2, 3, 4, 5];
        let endpoints = route.map(endpoint);
        let edges = [peer(1, 4), peer(4, 2), peer(2, 3), peer(3, 5)];
        let mesh = Topology::new(&endpoints, &edges).unwrap();
        assert_eq!(
            mesh.order_flash(&route, 8, 12, true, |_| true).unwrap(),
            [1, 4, 2, 3, 5]
        );
        assert_eq!(
            mesh.order_flash(&route, 8, 12, false, |_| true).unwrap(),
            route
        );
        assert_eq!(
            mesh.order_flash(&route, 8, 12, true, |r| r == route)
                .unwrap(),
            route
        );
        assert!(mesh.order_flash(&route, 8, 12, true, |_| false).is_err());
        assert!(Topology::new(&endpoints, &[peer(1, 2), peer(1, 2)]).is_err());
        assert!(Topology::new(&endpoints, &[peer(1, 6)]).is_err());
        assert!(Topology::new(
            &endpoints,
            &[Peer {
                mbps: Some(f64::NAN),
                ..peer(1, 2)
            }]
        )
        .is_err());
    }

    #[test]
    fn history_remaps_only_current_members_and_expires() {
        let mut h = History::default();
        h.record(100, &[peer(1, 4), peer(2, 2)]);
        let m = BTreeMap::from([(1, 7), (4, 13)]);
        let valid = h.samples(99 + HISTORY_MS, &m);
        assert_eq!(valid.len(), 1);
        assert_eq!((valid[0].from, valid[0].to), (7, 13));
        assert!(h.samples(100 + HISTORY_MS, &m).is_empty());
        assert!(h.samples(100, &BTreeMap::from([(1, 7)])).is_empty());
        assert!(h.samples(0, &m).is_empty());
    }

    fn quote(n: usize) -> Quote {
        Quote {
            budget: 28,
            need: n as u64,
            fetch: 0,
            cost: Cost {
                decode_ms: n as f64,
                prefill_ms: n as f64,
                service_ms: 0.,
            },
        }
    }
    fn machine(id: u32) -> Machine {
        Machine {
            id,
            cards: 1,
            tail: true,
        }
    }
    fn request(machines: &[Machine]) -> NanoRequest<'_> {
        NanoRequest {
            coordinator: machine(0),
            machines,
            required: &[],
            fixed: None,
            incumbent: None,
            most: 27,
            pipeline: Pipeline {
                rows: 16,
                tile: 4,
                depth: 12,
                head: true,
            },
        }
    }
    #[test]
    fn nano_large_order_respects_cache_only_intervals_and_each_gpu() {
        let mut machines: Vec<_> = (1..=13).rev().map(machine).collect();
        for m in &mut machines {
            m.cards = if m.id % 2 == 0 { 2 } else { 1 };
            m.tail = m.id == 13;
        }
        let mesh = Topology::new(&(1..=13).map(endpoint).collect::<Vec<_>>(), &[]).unwrap();
        let r = request(&machines);
        let plan = |limit: u64| {
            mesh.choose_nano(
                &r,
                |site, _, span| {
                    let lo = site as usize * 2;
                    (span.start >= lo && span.end <= lo + 2).then(|| Quote {
                        budget: if site == 13 { limit } else { 2 },
                        ..quote(span.len())
                    })
                },
                |_| true,
            )
        };
        let p = plan(2).unwrap();
        assert_eq!(p.route, (1..=13).collect::<Vec<u32>>());
        assert_eq!(p.counts.iter().sum::<usize>(), 28);
        assert_eq!(p.counts.len(), 20);
        assert_eq!(p.fetch, 0);
        assert!(p.bounded);
        assert!(plan(1).is_err());
    }
    #[test]
    fn nano_prefers_peer_hops_and_falls_back_when_they_degrade() {
        let ids = [4, 3, 1, 2, 5];
        let mut machines = [1, 2, 3, 4, 5].map(machine);
        for m in &mut machines {
            m.tail = m.id == 5;
        }
        let mut r = request(&machines);
        r.required = &ids;
        let mut edges: Vec<_> = ids.windows(2).map(|p| peer(p[0], p[1])).collect();
        let choose = |r: &NanoRequest<'_>, edges: &[Peer]| {
            let mesh = Topology::new(&[1, 2, 3, 4, 5].map(endpoint), edges).unwrap();
            mesh.choose_nano(r, |_, _, span| Some(quote(span.len())), |_| true)
                .unwrap()
        };
        let p = choose(&r, &edges);
        assert_eq!(p.route, ids);
        assert_eq!(p.timing.direct, vec![true; 4]);
        edges[2].rtt_ms = 2000.;
        r.fixed = Some(&ids);
        let q = choose(&r, &edges);
        assert_eq!(q.timing.direct, [true, true, false, true]);
        assert_eq!(q.route, ids);
    }

    #[test]
    fn nano_measured_twelve_site_route_pins_the_only_tail() {
        let ids = [11, 6, 5, 3, 10, 8, 9, 2, 1, 7, 4, 12];
        let machines: Vec<_> = (1..=12)
            .map(|id| Machine {
                tail: id == 12,
                ..machine(id)
            })
            .collect();
        let endpoints: Vec<_> = (1..=12).map(endpoint).collect();
        let peers: Vec<_> = ids.windows(2).map(|p| peer(p[0], p[1])).collect();
        let mesh = Topology::new(&endpoints, &peers).unwrap();
        let mut r = request(&machines);
        r.required = &ids;
        let plan = mesh
            .choose_nano(&r, |_, _, span| Some(quote(span.len())), |_| true)
            .unwrap();
        assert_eq!(plan.route, ids);
        assert_eq!(plan.timing.direct, vec![true; 11]);
    }

    #[test]
    fn nano_prior_and_required_machine_beyond_mask_width() {
        let machines: Vec<_> = (1..=128).map(machine).collect();
        let mut ends: Vec<_> = (1..=128).map(endpoint).collect();
        ends[127].rtt_ms = 1.;
        ends[126].rtt_ms = 2.;
        let mesh = Topology::new(&ends, &[]).unwrap();
        let mut r = request(&machines);
        r.most = 1;
        let choose = |r: &NanoRequest<'_>| {
            mesh.choose_nano(r, |_, _, span| Some(quote(span.len())), |_| true)
        };
        assert_eq!(choose(&r).unwrap().route, [128]);
        r.incumbent = Some(&[127]);
        assert_eq!(choose(&r).unwrap().route, [127]);
        r.required = &[65];
        assert_eq!(choose(&r).unwrap().route, [65]);
        r.required = &[65, 99];
        assert!(choose(&r).is_err());
    }

    #[test]
    fn another_machine_joins_only_if_it_saves_a_tenth() {
        let machines = [1, 2, 3].map(machine);
        let of = |case: usize, id: u32, values: [f64; 3]| values[case / 3usize.pow(id) % 3];
        let (mut kept, mut joined, mut needed) = (0, 0, 0);
        // Three speeds for each of four machines, two links, two depths and
        // two sizes of memory.
        for case in 0..81 * 8 {
            let [near, single, roomy] = [1, 2, 4].map(|bit| case / 81 & bit == 0);
            let links = [1, 2, 3].map(|id| Endpoint {
                rtt_ms: if near { 0.2 } else { 15. * f64::from(id) },
                up_mbps: if near { 9000. } else { 200. },
                down_mbps: if near { 9000. } else { 200. },
                ..endpoint(id)
            });
            let mesh = Topology::new(&links, &[]).unwrap();
            let choose = |most| {
                let mut r = request(&machines);
                r.most = most;
                r.pipeline.depth = if single { 1 } else { 12 };
                let quote = |id: u32, _, span: Range<usize>| {
                    let ms = span.len() as f64 * of(case, id, [0.4, 0.8, 2.4]);
                    Some(Quote {
                        budget: if roomy { 28 } else { 11 },
                        cost: Cost {
                            decode_ms: ms,
                            prefill_ms: ms,
                            service_ms: ms,
                        },
                        ..quote(span.len())
                    })
                };
                mesh.choose_nano(&r, quote, |_| true).ok()
            };
            let mut before = choose(1);
            for most in 2..=3 {
                let now = choose(most);
                match (&before, &now) {
                    (Some(b), Some(n)) if n.route.len() == most => {
                        let (b, n) = (&b.timing, &n.timing);
                        assert!(
                            n.round_ms <= 0.9 * b.round_ms || n.batch_ms <= 0.9 * b.batch_ms,
                            "case {case}, {most} machines"
                        );
                        joined += 1;
                    }
                    (Some(b), Some(n)) => {
                        assert_eq!((&b.route, &b.counts), (&n.route, &n.counts));
                        kept += 1;
                    }
                    (None, n) => needed += usize::from(n.is_some()),
                    (Some(_), None) => panic!("case {case}: the shorter chain is gone"),
                }
                before = now;
            }
        }
        assert!(
            kept > 50 && joined > 50 && needed > 50,
            "{kept} {joined} {needed}"
        );
    }

    #[test]
    fn flash_replays_all_twelve_remote_cards_in_descending_mask_order() {
        let cards: Vec<_> = (0..=12)
            .map(|id| Gpu {
                site: u32::from(id != 0),
                id,
                capacity: 32 << 30,
                layer_ms: 1.,
                transit_ms: 0.,
                fixed: false,
            })
            .collect();
        let flash = gpu_rosters(Family::Flash, &cards, &BTreeSet::new(), &[]).unwrap();
        assert_eq!(flash.len(), 4095);
        for (i, roster) in flash.iter().enumerate() {
            assert_eq!(roster[0], 0);
            let mask = roster[1..]
                .iter()
                .fold(0usize, |mask, &idx| mask | (1 << (idx - 1)));
            assert_eq!(mask, 4095 - i);
        }
        let nano = gpu_rosters(Family::Nano, &cards, &BTreeSet::new(), &[]).unwrap();
        assert!(nano.len() < flash.len());
        assert_eq!(
            gpu_rosters(Family::Nano, &cards[..9], &BTreeSet::new(), &[])
                .unwrap()
                .len(),
            255
        );
    }

    #[test]
    fn large_rosters_pin_fixed_endpoints_and_incumbent() {
        let gpu = |i: u32| Gpu {
            site: i.div_ceil(8),
            id: i,
            capacity: 32 << 30,
            layer_ms: if i == 128 { 300. } else { 1. },
            fixed: i == 128,
            transit_ms: 0.,
        };
        let all: Vec<_> = (0..=128).map(gpu).collect();
        let plans = gpu_rosters(
            Family::Flash,
            &all,
            &BTreeSet::from([2, 15]),
            &[(2, 14), (15, 113), (16, 128)],
        )
        .unwrap();
        assert_eq!(plans[0], [0, 14, 113, 128]);
        assert!(plans.len() <= 141);
        for p in plans {
            assert!(p.len() <= 36 && p.contains(&128));
            assert!(p.iter().any(|&i| all[i].site == 2));
            assert!(p.iter().any(|&i| all[i].site == 15));
            assert!(p.windows(2).all(|x| x[0] < x[1]));
        }
        assert_eq!(
            gpu_rosters(Family::Nano, &all[..5], &BTreeSet::new(), &[])
                .unwrap()
                .len(),
            15
        );
    }

    #[test]
    fn elastic_rank_reprices_and_does_not_stack_stability_tolerances() {
        let cards = [0, 1, 2].map(|id| Gpu {
            site: id,
            id,
            capacity: 4 << 30,
            layer_ms: 1.,
            transit_ms: 0.,
            fixed: false,
        });
        let choose = |old_cost: f64, old_free: u64| {
            rank_gpu_subsets(
                Family::Flash,
                &cards,
                &BTreeSet::new(),
                &[(1, 1)],
                None,
                |indices, prior| {
                    if indices.len() != 2 {
                        return Ok(None);
                    }
                    let cost = if prior {
                        old_cost
                    } else if indices[1] == 1 {
                        1.02
                    } else {
                        1.
                    };
                    let free = if prior { old_free } else { 4 << 30 };
                    Ok(Some(vec![
                        Allocation {
                            groups: 18,
                            estimated: 1 << 30,
                            free,
                            cost: Cost {
                                decode_ms: cost,
                                prefill_ms: 1.,
                                service_ms: 0.
                            }
                        };
                        2
                    ]))
                },
            )
            .unwrap()
        };
        assert!(choose(1.025, 4 << 30).retained_cut);
        let p = choose(1.04, 4 << 30);
        assert_eq!(p.indices, [0, 1]);
        assert!(!p.retained_cut);
        assert!(!choose(0.5, (1 << 30) + 1).retained_cut);
        assert!(!choose(0.5, (1 << 30) - 1).retained_cut);
    }

    #[test]
    fn helper_matching_reassigns_without_reusing_a_device() {
        let edge = |source, target, delta_us| PoolEdge {
            source,
            target,
            delta_us,
            kept: false,
            units: 1,
        };
        let mut required = [false; 35];
        required[..3].fill(true);
        let edges = [
            edge(0, 31, 0),
            edge(0, 32, 1),
            edge(1, 33, 1),
            edge(1, 32, 2),
            edge(2, 31, 0),
            edge(2, 33, 2),
            edge(5, 34, -2),
            edge(4, 34, -1),
        ];
        let pick = large_pool_pairs(&required, &edges, false).unwrap().unwrap();
        assert!(pick.contains(&6));
        let slots: BTreeSet<_> = pick
            .iter()
            .flat_map(|&i| [edges[i].source, edges[i].target])
            .collect();
        assert_eq!(pick.len(), 4);
        assert_eq!(slots.len(), 8);
        assert!(large_pool_pairs(&required, &edges[..4], false)
            .unwrap()
            .is_none());
        assert!(large_pool_pairs(&required, &[edge(0, 35, 0)], false).is_err());
    }
    #[test]
    fn negotiated_control_and_sparse_legacy_timings() {
        assert_eq!(nano_report_slots(&[(true, Some(35)), (true, None)]), 8);
        assert_eq!(nano_report_slots(&[(true, Some(35)), (true, Some(36))]), 8);
        assert_eq!(nano_report_slots(&[(true, Some(35)), (false, None)]), 35);
        let table =
            timing_table(&(1..=10).collect::<Vec<_>>(), 35, &[(9, [Some(10.25); 4])]).unwrap();
        assert_eq!(table[&9], [None; 4]);
        assert_eq!(table[&10], [Some(10.25); 4]);
        assert!(timing_table(&[1, 1], 8, &[]).is_err());
        let mut limit = AssignmentLimit::negotiated(Some(1 << 20), Some(1 << 20));
        assert!(limit.check(false, 65537).is_err());
        assert!(limit.check(true, 1 << 20).is_ok());
        assert!(limit.check(true, 65537).is_err());
    }
    #[test]
    fn border_padding_precedes_aggregation() {
        let mut b = Border {
            model: Family::Flash,
            rows: 4,
            relay: true,
            split: false,
            padding: Padding::Bucket16,
        };
        assert_eq!(b.bytes(10).unwrap(), 98640);
        let mut h = vec![0; 41];
        h[15] = 1;
        h[17] = 1;
        assert_eq!(b.mean(&h).unwrap(), (98640 + b.bytes(32).unwrap()) / 2);
        b.split = true;
        assert_eq!(b.bytes(0).unwrap(), 98704);
        b.padding = Padding::None;
        assert!(b.bytes(0).is_err());
    }
}
