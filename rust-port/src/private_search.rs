//! Coordinator-side Flash search. Mirrors runtime/wan/private-search.mjs
//! at e655737 and the private-prices-59 changes for connection caching,
//! measured peer links, hierarchical seeds and HIP helper sharing.
//! No IDs leave the owner. Sites must still admit the returned route.
use crate::{
    binding::{Pci, Worker},
    hierarchy::{rank_gpu_subsets, Allocation, Cost, Estimate, Gpu, Pipeline, Topology},
    placement::{IPC_BYTES, MARGIN_BYTES},
    private::{device, digest, Route},
    private_quotes::{Cache, Probe, QuoteBudget, Skipped, LIMIT},
    Family, Result,
};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};
const N: usize = 36;
pub const NO_FIT: &str = "PRIVATE_FLASH_NO_FIT";
pub const QUOTE_LIMIT: &str = "PRIVATE_FLASH_QUOTE_LIMIT";

/// Keep the legacy inventory bounds unless the host has adopted the
/// wider flash-model.mjs limits from f449929.
#[derive(Clone, Copy)]
pub struct Policy {
    pub hierarchical: bool,
    pub mtp: bool,
    pub return_head: bool,
}
impl Default for Policy {
    fn default() -> Self {
        Self {
            hierarchical: false,
            mtp: true,
            return_head: true,
        }
    }
}
const COUNTS: [usize; 4] = [64, 128, 256, 384];

/// Flash MXFP4 stage budget from flash-private-plan.mjs, flash-model.mjs
/// and gpu-cards.mjs at e655737. Applies to the pinned three shards and
/// optional MTP file. This is a device estimate, not a CPU paging budget.
pub struct Budget {
    pub context: u64,
    pub rollback: u64,
    pub mtp: bool,
    pub return_head: bool,
    pub scratch_bytes: u64,
}
impl Default for Budget {
    fn default() -> Self {
        Self {
            context: 32768,
            rollback: 7,
            mtp: true,
            return_head: true,
            scratch_bytes: 1 << 30,
        }
    }
}
impl Budget {
    /// fetch contains the cached one-based routed layer numbers and
    /// maximum additional groups this worker can download.
    pub fn stage(
        &self,
        worker: Worker<'_>,
        span: Range<usize>,
        coordinator: bool,
        fetch: Option<(&[usize], usize)>,
    ) -> Option<u64> {
        if span.is_empty()
            || span.end > N
            || !(1..=1_048_576).contains(&self.context)
            || self.rollback > 7
            || self.scratch_bytes > 1 << 40
        {
            return None;
        }
        if let Some((cached, groups)) = fetch {
            if span.start == 0
                || span.end == N
                || span.clone().filter(|l| !cached.contains(&(l + 1))).count() > groups
            {
                return None;
            }
        }
        let tail = if self.return_head {
            span.end == N
        } else {
            coordinator
        };
        let mut weights = if coordinator {
            4_278_380_960u64
                + if self.mtp {
                    9_437_354_304 - 19_184_960
                } else {
                    0
                }
        } else {
            0
        };
        let mut attention = u64::from(coordinator && self.mtp);
        let mut recurrent = 3 * u64::from(coordinator);
        if tail {
            weights += 940_475_424;
            recurrent += 2;
        }
        let model = Family::Flash;
        let routed = model.routed();
        for id in routed[span.start]..routed.get(span.end).copied().unwrap_or(50) {
            let b = model.block(id).ok()?;
            if b.mixer == crate::MixerKind::Attention {
                attention += 1;
                weights += 6_213_381_344;
            } else {
                recurrent += 1;
                weights += if b.ffn == crate::Ffn::None {
                    200_588_704
                } else {
                    6_305_812_000
                };
            }
        }
        let state = attention * self.context * 1280
            + recurrent
                * 4
                * ((self.rollback + 2) * 40 * 128 * 64 + (self.rollback + 16 + 4) * 28160);
        let reserve: u64 = if worker.backend != crate::binding::Backend::Vulkan
            && matches!(worker.arch, "intel_gpu_bmg_g21" | "intel_gpu_bmg_g31")
        {
            512
        } else {
            768
        };
        Some(weights + state + self.scratch_bytes + (reserve << 20))
    }
}

#[derive(Clone, Copy)]
pub struct Card<'a> {
    pub name: &'a str,
    pub worker: Worker<'a>,
    pub pci: Pci,
    pub expert_ipc: bool,
    /// Available bytes after the site's free-memory and configured limits.
    pub capacity: u64,
    pub measured_ms: Option<f64>,
}
pub struct Site<'a> {
    pub name: &'a str,
    pub network_id: u32,
    pub priced: bool,
    pub required: bool,
    pub cards: &'a [Card<'a>],
}
pub struct Search<'a> {
    pub sites: &'a [Site<'a>],
    pub topology: &'a Topology,
    pub model_sha256: &'a str,
    pub rows: usize,
    pub depth: usize,
    pub handoff_ms: f64,
    pub inexact: bool,
}
pub struct Plan {
    pub quote_budget: Option<QuoteBudget>,
    pub route: Value,
    pub estimate: Estimate,
    pub costs: Vec<Cost>,
    pub whole_round_ms: Option<f64>,
    pub kept: bool,
    pub trips: BTreeMap<String, usize>,
    pub questions: BTreeMap<String, usize>,
}
#[derive(Clone, Copy, PartialOrd, Ord, PartialEq, Eq)]
struct Key {
    from: usize,
    to: usize,
    layer: usize,
    count: usize,
}
#[derive(Clone)]
struct Offer {
    key: Key,
    set: String,
    us: [f64; 4],
}
struct State {
    counts: Vec<usize>,
    span: Vec<Range<usize>>,
    base: Vec<i128>,
    moves: BTreeMap<usize, Offer>,
}
struct Timing {
    score: f64,
    costs: Vec<Cost>,
    estimate: Estimate,
}
struct Best {
    state: State,
    time: Timing,
}
type CutCache = std::cell::RefCell<BTreeMap<(usize, usize), Option<u64>>>;

struct Planner<'a, 'b> {
    cache: &'b mut Cache,
    policy: Policy,
    cuts: Vec<CutCache>,
    transit: Vec<f64>,
    search: &'b Search<'a>,
    cards: Vec<Card<'a>>,
    host: Vec<usize>,
    ids: Vec<String>,
    budget: &'b dyn Fn(usize, Range<usize>) -> Option<u64>,
    ask: &'b mut dyn FnMut(&str, &Value) -> Result<Value>,
    whole: Vec<Vec<[f64; 2]>>,
    offers: BTreeMap<Key, Option<Offer>>,
    questions: Vec<usize>,
    skipped: Skipped,
    trips: BTreeMap<String, usize>,
}
impl Search<'_> {
    /// The budget callback returns whole-stage bytes for a flattened card
    /// index and zero-based, half-open routed interval, or None if unavailable.
    /// The first site is the coordinator. Pass observed links for every worker.
    pub fn choose(
        &self,
        budget: impl Fn(usize, Range<usize>) -> Option<u64>,
        ask: impl FnMut(&str, &Value) -> Result<Value>,
        previous: Option<&Value>,
    ) -> Result<Plan> {
        self.choose_cached(
            &mut Cache::default(),
            Policy::default(),
            budget,
            ask,
            previous,
        )
    }

    /// Pass the same cache only during the same set of connections. Supply
    /// current budget and fallback timings for this new admission. Topology
    /// entries are bound to site IDs and traversed in offered site order.
    pub fn choose_cached(
        &self,
        cache: &mut Cache,
        policy: Policy,
        budget: impl Fn(usize, Range<usize>) -> Option<u64>,
        mut ask: impl FnMut(&str, &Value) -> Result<Value>,
        previous: Option<&Value>,
    ) -> Result<Plan> {
        let n = self.sites.len();
        let (per_site, offers) = if policy.hierarchical {
            (N - 1, 128)
        } else {
            (12, 12)
        };
        if !(2..=per_site + 1).contains(&n)
            || self.topology.endpoint_count() != n - 1
            || self.sites.iter().any(|s| s.cards.len() > per_site)
            || self.sites.iter().map(|s| s.cards.len()).sum::<usize>() > offers + 1
            || !digest(self.model_sha256)
            || !self.handoff_ms.is_finite()
            || self.handoff_ms < 0.
            || !(1..=16).contains(&self.rows)
            || !(1..=16).contains(&self.depth)
        {
            return Err("invalid Flash search settings".into());
        }
        let mut p = Planner {
            search: self,
            cache,
            policy,
            cuts: vec![],
            transit: vec![],
            budget: &budget,
            ask: &mut ask,
            cards: vec![],
            host: vec![],
            ids: vec![],
            whole: vec![],
            offers: BTreeMap::new(),
            trips: BTreeMap::new(),
            questions: vec![0; n],
            skipped: Skipped::default(),
        };
        let mut names = BTreeSet::new();
        let mut links = BTreeSet::new();
        for (h, s) in self.sites.iter().enumerate() {
            if !(1..=96).contains(&s.name.len())
                || !s
                    .name
                    .bytes()
                    .all(|x| x.is_ascii_alphanumeric() || b"_.:-".contains(&x))
                || !names.insert(s.name)
                || (h > 0 && !links.insert(s.network_id))
                || !(1..=if h == 0 { 1 } else { per_site }).contains(&s.cards.len())
            {
                return Err("invalid Flash site".into());
            }
            p.trips.insert(s.name.to_owned(), 0);
            p.questions[h] = p.cache.count(s.name);
            let transit = if h == 0 {
                0.
            } else {
                self.topology
                    .estimate(Family::Flash, &[s.network_id], p.pipeline(), &[])?
                    .round_ms
            };
            p.transit.push(transit);
            let mut buses = BTreeSet::new();
            let mut dev = BTreeSet::new();
            for &c in s.cards {
                if !device(c.name) || !buses.insert(c.pci) || !dev.insert(c.name) {
                    return Err("invalid Flash card".into());
                }
                let us = if s.priced {
                    0.
                } else {
                    c.measured_ms
                        .filter(|x| *x > 0. && *x <= 600_000.)
                        .ok_or("missing measured layer time")?
                        * 1000.
                };
                p.cards.push(c);
                p.cuts.push(Default::default());
                p.host.push(h);
                p.ids.push(format!("{}/{}", s.name, c.name));
                p.whole.push(vec![[us; 2]; N]);
            }
        }
        for (h, s) in self.sites.iter().enumerate().filter(|(_, s)| s.priced) {
            let start = p.host.iter().position(|&x| x == h).unwrap();
            p.query(h, start..start + s.cards.len(), &[])?;
        }
        p.solve(previous)
    }
}
impl Planner<'_, '_> {
    fn pipeline(&self) -> Pipeline {
        Pipeline {
            rows: self.search.rows,
            tile: if self.policy.mtp { 4 } else { 1 },
            depth: self.search.depth,
            head: self.policy.return_head,
        }
    }
    fn split_query(&self, k: &Key) -> Value {
        json!({"layer":k.layer,"from":self.cards[k.from].name,"helpers":[[self.cards[k.to].name,k.count]]})
    }
    fn query(&mut self, h: usize, range: Range<usize>, keys: &[Key]) -> Result<()> {
        let s = &self.search.sites[h];
        let probe = s
            .cards
            .iter()
            .map(|c| Probe {
                name: c.name,
                worker: c.worker,
                pci: c.pci,
            })
            .collect::<Vec<_>>();
        let cards = range
            .clone()
            .map(|i| self.cards[i].name)
            .collect::<Vec<_>>();
        let splits = keys.iter().map(|k| self.split_query(k)).collect::<Vec<_>>();
        let model = self.search.model_sha256;
        let q = json!({"version":1,"modelSha256":model,"cards":cards,"splits":splits});
        let before = self.cache.trips(s.name);
        let quotes = self.cache.quotes(
            Family::Flash,
            model,
            s.name,
            &probe,
            &q,
            self.search.rows,
            self.ask,
        )?;
        *self.trips.entry(s.name.to_string()).or_default() += self.cache.trips(s.name) - before;
        // A whole-only peer can quote just the prompt width. Match both
        // phases to that width when comparing it with private prices.
        let common_width = self.search.sites.iter().any(|s| !s.priced);
        for i in range {
            let slot = i - self.host.iter().position(|&id| id == h).unwrap();
            for l in 1..=N {
                self.whole[i][l - 1] = [
                    quotes.whole(slot, l, common_width)?,
                    quotes.whole(slot, l, true)?,
                ];
            }
        }
        for (slot, &key) in keys.iter().enumerate() {
            if let Some((_, _, _, _, set)) = quotes.single_helper(slot) {
                let mut us = quotes.split_phase(slot)?;
                if common_width {
                    us[0] = us[1];
                }
                self.offers.insert(
                    key,
                    Some(Offer {
                        key,
                        set: set.to_owned(),
                        us,
                    }),
                );
            }
        }
        Ok(())
    }
    fn can(&self, a: usize, b: usize) -> bool {
        let (x, y) = (self.cards[a], self.cards[b]);
        a != b
            && self.host[a] == self.host[b]
            && self.search.sites[self.host[a]].priced
            && [x, y]
                .iter()
                .all(|c| c.expert_ipc && c.worker.flash_ipc && c.worker.pool_worker())
            && (self.search.inexact || !x.worker.mixed_kernel(y.worker))
    }
    fn keys(&self, s: &State, need: bool) -> Vec<Key> {
        let mut keys = vec![];
        for (from, span) in s.span.iter().enumerate() {
            if need && s.base[from] >= 0 {
                continue;
            }
            for layer in span.clone() {
                if s.moves.contains_key(&layer) {
                    continue;
                }
                for to in 0..self.cards.len() {
                    if s.counts[to] > 0 && self.can(from, to) {
                        for count in COUNTS {
                            keys.push(Key {
                                from,
                                to,
                                layer,
                                count,
                            });
                        }
                    }
                }
            }
        }
        keys
    }
    fn queue(&mut self, all: &mut BTreeMap<usize, Vec<Key>>, keys: Vec<Key>) {
        for k in keys {
            let h = self.host[k.from];
            if !self.offers.contains_key(&k) {
                let site = self.search.sites[h].name;
                if !self.cache.contains(site, &self.split_query(&k)) {
                    if self.questions[h] >= LIMIT {
                        self.skipped.skip(h);
                        continue;
                    }
                    self.questions[h] += 1;
                }
                self.offers.insert(k, None);
                all.entry(h).or_default().push(k);
            }
        }
    }
    fn load(&mut self, all: BTreeMap<usize, Vec<Key>>) -> Result<()> {
        for (h, ks) in all {
            self.query(h, 0..0, &ks)?;
        }
        Ok(())
    }
    fn cut(&self, i: usize, span: Range<usize>) -> Option<u64> {
        if span.is_empty() || span.end > N {
            return None;
        }
        *self.cuts[i]
            .borrow_mut()
            .entry((span.start, span.end))
            .or_insert_with(|| (self.budget)(i, span))
    }
    fn build(&self, counts: Vec<usize>) -> Option<State> {
        if counts[0] == 0
            || counts[0] == N
            || self.search.sites.iter().enumerate().any(|(h, s)| {
                s.required && !(0..counts.len()).any(|i| counts[i] > 0 && self.host[i] == h)
            })
        {
            return None;
        }
        let mut end = 0;
        let mut base = vec![];
        let mut span = vec![];
        for (i, &n) in counts.iter().enumerate() {
            let start = end;
            end += n;
            let left = if n == 0 {
                0
            } else {
                self.cards[i].capacity as i128 - self.cut(i, start..end)? as i128
            };
            base.push(left);
            span.push(start + 1..end + 1);
        }
        (end == N).then_some(State {
            counts,
            base,
            span,
            moves: BTreeMap::new(),
        })
    }
    fn spare(s: &State) -> Vec<i128> {
        let g = Family::Flash.config();
        let bytes = 2 * g.latent as i128 * g.expert_width as i128 * 17 / 32;
        let mut v = s.base.clone();
        let mut pairs = BTreeSet::new();
        let mut touched = BTreeSet::new();
        for o in s.moves.values() {
            let Key {
                from, to, count, ..
            } = o.key;
            let size = bytes * count as i128;
            v[from] += size;
            v[to] -= size;
            if pairs.insert((from, to)) {
                for i in [from, to] {
                    v[i] -= IPC_BYTES as i128;
                    if touched.insert(i) {
                        v[i] -= MARGIN_BYTES as i128;
                    }
                }
            }
        }
        v
    }
    fn score(&self, s: &State) -> Result<Timing> {
        let mut cost = vec![Cost::default(); self.cards.len()];
        let mut route = vec![];
        for (i, span) in s.span.iter().enumerate() {
            if i > 0 && !span.is_empty() {
                let h = self.search.sites[self.host[i]].network_id;
                if route.last() != Some(&h) {
                    route.push(h)
                }
            }
            for layer in span.clone() {
                let [g, p, owner] = if let Some(o) = s.moves.get(&layer) {
                    let [g, p, owner, helper] = o.us;
                    cost[o.key.to].service_ms += helper;
                    [g, p, owner]
                } else {
                    let [g, p] = self.whole[i][layer - 1];
                    [g, p, p]
                };
                cost[i].decode_ms += g;
                cost[i].prefill_ms += p;
                cost[i].service_ms += owner;
            }
        }
        let costs = cost
            .into_iter()
            .zip(&s.counts)
            .filter_map(|(mut c, &n)| {
                c.decode_ms /= 1000.;
                c.prefill_ms /= 1000.;
                c.service_ms /= 1000.;
                (n != 0).then_some(c)
            })
            .collect::<Vec<_>>();
        let mut with_links = costs.clone();
        for c in &mut with_links {
            c.decode_ms += self.search.handoff_ms;
            c.prefill_ms += self.search.handoff_ms;
        }
        let estimate =
            self.search
                .topology
                .estimate(Family::Flash, &route, self.pipeline(), &with_links)?;
        Ok(Timing {
            score: estimate.round_ms.ln() + estimate.batch_ms.ln(),
            costs,
            estimate,
        })
    }
    fn shared_hip(&self, s: &State, k: Key) -> bool {
        self.cards[k.to].worker.backend == crate::binding::Backend::Hip
            && s.moves
                .values()
                .any(|o| o.key.to == k.to && o.key.from != k.from)
    }

    /// Try a single large move first. Only if none suffices, take the
    /// largest relief and recompute all pair and headroom charges.
    fn fit(&self, mut s: State, share: bool) -> Result<Option<Best>> {
        loop {
            let left = Self::spare(&s);
            let Some((i, &deficit)) = left
                .iter()
                .enumerate()
                .filter(|(_, v)| **v < 0)
                .min_by_key(|(_, v)| **v)
            else {
                return Ok(Some(Best {
                    time: self.score(&s)?,
                    state: s,
                }));
            };
            let mut best: Option<(&Offer, i128, f64)> = None;
            for k in self.keys(&s, true).into_iter().filter(|k| k.from == i) {
                let Some(Some(o)) = self.offers.get(&k) else {
                    continue;
                };
                if !share && self.shared_hip(&s, k) {
                    continue;
                }
                s.moves.insert(k.layer, o.clone());
                let after = Self::spare(&s);
                if after[k.to] >= 0 && after[i] > deficit {
                    let score = self.score(&s)?.score;
                    if best.is_none_or(|(_, v, prev)| {
                        if after[i] >= 0 && v >= 0 {
                            score < prev
                        } else {
                            after[i] > v
                        }
                    }) {
                        best = Some((o, after[i], score));
                    }
                }
                s.moves.remove(&k.layer);
            }
            let Some((o, _, _)) = best else {
                // Reconsider all preceding assignments before allowing a
                // HIP helper to host queues from a second process.
                if !share {
                    s.moves.clear();
                    return self.fit(s, true);
                }
                return Ok(None);
            };
            s.moves.insert(o.key.layer, o.clone());
        }
    }
    fn faster(&mut self, mut best: Best) -> Result<Best> {
        let mut all = BTreeMap::new();
        self.queue(&mut all, self.keys(&best.state, false));
        self.load(all)?;
        loop {
            let mut improve: Option<(&Offer, Timing)> = None;
            for k in self.keys(&best.state, false) {
                let Some(Some(o)) = self.offers.get(&k) else {
                    continue;
                };
                if self.shared_hip(&best.state, k) {
                    continue;
                }
                best.state.moves.insert(k.layer, o.clone());
                if Self::spare(&best.state).iter().all(|&v| v >= 0) {
                    let time = self.score(&best.state)?;
                    if time.score
                        < improve.as_ref().map_or(best.time.score, |(_, t)| t.score) - 1e-3
                    {
                        improve = Some((o, time))
                    }
                }
                best.state.moves.remove(&k.layer);
            }
            let Some((o, time)) = improve else {
                return Ok(best);
            };
            best.state.moves.insert(o.key.layer, o.clone());
            best.time = time;
        }
    }
    /// Match chooseLayers in tools/gpu-plan.mjs via staged suffix DPs.
    /// First minimize shortage, then peak. Under that peak, minimize
    /// total work and maximize the smallest stage. Finally maximize
    /// spare bytes without changing those optima. Ascending cuts win ties.
    fn intervals(&self, indices: &[usize], rates: &[Gpu]) -> Option<(u128, Vec<usize>)> {
        let mut pick = vec![[0usize; N]; indices.len()];
        let mut peak = u64::MAX;
        let mut least = 0;
        let mut room = 0;
        let mut shortage = 0;
        for pass in 0..4 {
            let mut suffix = [None::<(u128, u64)>; N + 1];
            suffix[N] = Some((0, 0));
            for (stage, &i) in indices.iter().enumerate().rev() {
                let mut next = [None; N + 1];
                let unit = (rates[i].layer_ms * 1e6).round() as u64;
                for first in stage..=N - (indices.len() - stage) {
                    for (end, &tail) in suffix.iter().enumerate().skip(first + 1) {
                        let Some((sum, other)) = tail else { continue };
                        let cost = unit * (end - first) as u64;
                        if cost > peak || cost < least {
                            continue;
                        }
                        let Some(bytes) = self.cut(i, first..end) else {
                            continue;
                        };
                        let capacity = self.cards[i].capacity;
                        let missing = bytes.saturating_sub(capacity);
                        let spare = capacity.saturating_sub(bytes);
                        if pass > 0 && (missing > 0 || spare < room) {
                            continue;
                        }
                        let pair = match pass {
                            0 => (sum + missing as u128, other.max(cost)),
                            1 => (sum + cost as u128, other.max(u64::MAX - cost)),
                            2 => (sum + cost as u128, other.max(u64::MAX - spare)),
                            _ => (sum + cost as u128, 0),
                        };
                        if next[first].is_none_or(|old| pair < old) {
                            next[first] = Some(pair);
                            pick[stage][first] = end - first;
                        }
                    }
                }
                suffix = next;
            }
            let (sum, bound) = suffix[0]?;
            match pass {
                0 => {
                    shortage = sum;
                    if sum > 0 {
                        break;
                    }
                    peak = bound;
                }
                1 => least = u64::MAX - bound,
                2 => room = u64::MAX - bound,
                _ => (),
            }
        }
        let mut start = 0;
        let mut counts = vec![0; self.cards.len()];
        for (&i, table) in indices.iter().zip(pick) {
            counts[i] = table[start];
            start += counts[i];
        }
        Some((shortage, counts))
    }

    /// Seed from the ordinary hierarchical solver, retaining the closest
    /// complete cut when whole layers alone would exceed memory.
    fn seed(&self) -> Result<Option<Vec<usize>>> {
        let inventory = self
            .cards
            .iter()
            .enumerate()
            .map(|(i, c)| Gpu {
                site: self.host[i] as u32,
                id: i as u32,
                capacity: c.capacity,
                layer_ms: self.whole[i].iter().map(|a| a[1]).sum::<f64>() / N as f64 / 1000.,
                transit_ms: self.transit[self.host[i]],
                fixed: false,
            })
            .collect::<Vec<_>>();
        // The hierarchy uses network IDs. The coordinator's internal ID
        // must remain distinct even when an endpoint is numbered zero.
        let used = self
            .search
            .sites
            .iter()
            .skip(1)
            .map(|s| s.network_id)
            .collect::<BTreeSet<_>>();
        let local = (0..=used.len() as u32).find(|n| !used.contains(n)).unwrap();
        let mut inventory = inventory;
        let required = self
            .search
            .sites
            .iter()
            .skip(1)
            .filter(|s| s.required)
            .map(|s| s.network_id)
            .collect();
        for gpu in &mut inventory {
            gpu.site = if gpu.site == 0 {
                local
            } else {
                self.search.sites[gpu.site as usize].network_id
            };
        }
        let mut closest: Option<(u128, Vec<usize>)> = None;
        let result = rank_gpu_subsets(
            Family::Flash,
            &inventory,
            &required,
            &[],
            Some((self.search.topology, self.pipeline())),
            |indices, _| {
                let Some((missing, counts)) = self.intervals(indices, &inventory) else {
                    return Ok(None);
                };
                if missing > 0 {
                    if closest.as_ref().is_none_or(|(prev, _)| missing < *prev) {
                        closest = Some((missing, counts))
                    }
                    return Ok(None);
                }
                let mut first = 0;
                let mut stages = vec![];
                for &i in indices {
                    let groups = counts[i];
                    let ms = inventory[i].layer_ms * groups as f64;
                    let estimated = self
                        .cut(i, first..first + groups)
                        .ok_or("missing admitted interval")?;
                    stages.push(Allocation {
                        groups,
                        estimated,
                        free: inventory[i].capacity,
                        cost: Cost {
                            decode_ms: ms,
                            prefill_ms: ms,
                            service_ms: ms,
                        },
                    });
                    first += groups;
                }
                Ok(Some(stages))
            },
        );
        match result {
            Ok(plan) => {
                let mut counts = vec![0; inventory.len()];
                for (i, a) in plan.indices.into_iter().zip(plan.allocations) {
                    counts[i] = a.groups;
                }
                Ok(Some(counts))
            }
            Err(s) if s == "no admitted GPU roster in placement search" => {
                Ok(closest.map(|(_, v)| v))
            }
            Err(e) => Err(e),
        }
    }
    fn start(&self, split: bool) -> Option<Vec<usize>> {
        let mut counts = vec![0; self.cards.len()];
        counts[0] = 1;
        let avg = self
            .whole
            .iter()
            .map(|w| w.iter().map(|a| a[1]).sum::<f64>() / N as f64)
            .collect::<Vec<_>>();
        let mut pending = self
            .search
            .sites
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, s)| s.required)
            .map(|(h, _)| h)
            .collect::<BTreeSet<_>>();
        for round in 1..N {
            let (_, _, pick) = counts
                .iter()
                .enumerate()
                .filter_map(|(i, &n)| {
                    if N - round <= pending.len() && !pending.contains(&self.host[i]) {
                        return None;
                    }
                    let a = usize::from(i != 0);
                    let lack = self
                        .cut(i, a..a + n + 1)?
                        .saturating_sub(self.cards[i].capacity);
                    (lack == 0 || split).then_some((lack, avg[i] * (n + 1) as f64, i))
                })
                .min_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)))?;
            counts[pick] += 1;
            pending.remove(&self.host[pick]);
        }
        Some(counts)
    }
    fn round(
        &mut self,
        list: &[Vec<usize>],
        seen: &mut BTreeSet<Vec<usize>>,
        split: bool,
        best: Option<&Best>,
    ) -> Result<Option<Best>> {
        let mut states = vec![];
        let mut all = BTreeMap::new();
        for counts in list {
            if !seen.insert(counts.clone()) {
                continue;
            }
            let Some(s) = self.build(counts.clone()) else {
                continue;
            };
            if s.base.iter().any(|&v| v < 0) {
                if !split {
                    continue;
                }
                if let Some(b) = best {
                    if self.score(&s)?.score > b.time.score + 1.03f64.ln() {
                        continue;
                    }
                }
                self.queue(&mut all, self.keys(&s, true));
            }
            states.push(s);
        }
        self.load(all)?;
        let mut found: Option<Best> = None;
        for s in states {
            if let Some(b) = self.fit(s, false)? {
                if found
                    .as_ref()
                    .is_none_or(|prev| b.time.score < prev.time.score - 1e-6)
                {
                    found = Some(b)
                }
            }
        }
        Ok(found)
    }
    fn climb(&mut self, split: bool, baseline: &Option<Vec<usize>>) -> Result<Option<Best>> {
        let mut ring = baseline
            .iter()
            .cloned()
            .chain(self.start(split))
            .collect::<Vec<_>>();
        if ring.is_empty() {
            return Ok(None);
        }
        let mut seen = BTreeSet::new();
        let mut best = self.round(&ring, &mut seen, split, None)?;
        for _ in 0..2 {
            if best.is_some() {
                break;
            }
            ring = ring.iter().flat_map(|c| step(c)).take(4000).collect();
            best = self.round(&ring, &mut seen, split, None)?;
        }
        while let Some(ref b) = best {
            let next = self.round(
                &step(&b.state.counts).take(4000).collect::<Vec<_>>(),
                &mut seen,
                split,
                Some(b),
            )?;
            if next
                .as_ref()
                .is_none_or(|x| x.time.score >= b.time.score - 1e-6)
            {
                break;
            }
            best = next;
        }
        Ok(best)
    }
    fn again(&mut self, r: &Value) -> Result<Option<Best>> {
        if Route::parse(
            Family::Flash,
            self.search.model_sha256,
            r.to_string().as_bytes(),
        )
        .is_err()
        {
            return Ok(None);
        }
        if r["inexact"].as_bool().unwrap_or(false) != self.search.inexact {
            return Ok(None);
        }
        let mut counts = vec![0; self.cards.len()];
        let mut next = 0;
        for a in r["layers"].as_array().unwrap() {
            let Some(i) = self.ids.iter().position(|id| a[0] == id.as_str()) else {
                return Ok(None);
            };
            if i < next {
                return Ok(None);
            }
            next = i + 1;
            counts[i] = a[1].as_u64().unwrap() as usize;
        }
        let Some(mut s) = self.build(counts) else {
            return Ok(None);
        };
        for m in r["moves"].as_array().unwrap() {
            let index = |key: &str| {
                self.ids
                    .iter()
                    .position(|id| {
                        *id == format!(
                            "{}/{}",
                            m["site"].as_str().unwrap(),
                            m[key].as_str().unwrap()
                        )
                    })
                    .unwrap()
            };
            let (from, to) = (index("from"), index("to"));
            let layer = m["layer"].as_u64().unwrap() as usize;
            if !self.can(from, to) || s.moves.contains_key(&layer) {
                return Ok(None);
            }
            let keys = COUNTS.map(|count| Key {
                from,
                to,
                layer,
                count,
            });
            let mut all = BTreeMap::new();
            self.queue(&mut all, keys.to_vec());
            self.load(all)?;
            let Some(o) = keys
                .iter()
                .filter_map(|k| self.offers.get(k)?.as_ref())
                .find(|o| m["set"] == o.set.as_str() && m["experts"] == o.key.count)
            else {
                return Ok(None);
            };
            s.moves.insert(layer, o.clone());
        }
        if Self::spare(&s).iter().any(|&v| v < 0) {
            return Ok(None);
        }
        Ok(Some(Best {
            time: self.score(&s)?,
            state: s,
        }))
    }
    fn solve(mut self, previous: Option<&Value>) -> Result<Plan> {
        let seed = self.seed()?;
        let plain = self.climb(false, &seed)?;
        let whole_round_ms = plain.as_ref().map(|b| b.time.estimate.round_ms);
        let mut chosen = plain;
        let split = if (0..self.cards.len()).any(|i| (0..self.cards.len()).any(|j| self.can(i, j)))
        {
            self.climb(true, &seed)?
        } else {
            None
        };
        if let Some(s) = split {
            let improved = self.faster(s)?;
            if chosen
                .as_ref()
                .is_none_or(|b| improved.time.score < b.time.score - 1.03f64.ln())
            {
                chosen = Some(improved)
            }
        }
        let mut kept = false;
        if let Some(r) = previous {
            if let Some(old) = self.again(r)? {
                if chosen
                    .as_ref()
                    .is_none_or(|b| old.time.score <= b.time.score + 1.03f64.ln())
                {
                    chosen = Some(old);
                    kept = true;
                }
            }
        }
        let quote_budget = self.skipped.summary();
        let best = chosen.ok_or(if quote_budget.is_some() {
            QUOTE_LIMIT
        } else {
            NO_FIT
        })?;
        let layers = self
            .ids
            .iter()
            .zip(best.state.counts)
            .filter(|(_, n)| *n > 0)
            .collect::<Vec<_>>();
        let moves=best.state.moves.values().map(|o|{
 let Key{from,to,layer,count}=o.key;
 json!({"site":self.search.sites[self.host[from]].name,"from":self.cards[from].name,"to":self.cards[to].name,"layer":layer,"experts":count,"set":o.set})
 }).collect::<Vec<_>>();
        let mut route = json!({"version":1,"modelSha256":self.search.model_sha256,"layers":layers,"moves":moves});
        if self.search.inexact {
            route["inexact"] = json!(true)
        }
        Route::parse(
            Family::Flash,
            self.search.model_sha256,
            route.to_string().as_bytes(),
        )?;
        let questions = self
            .search
            .sites
            .iter()
            .zip(self.questions)
            .map(|(s, n)| (s.name.to_string(), n))
            .collect();
        Ok(Plan {
            quote_budget,
            route,
            kept,
            whole_round_ms,
            estimate: best.time.estimate,
            costs: best.time.costs,
            trips: self.trips,
            questions,
        })
    }
}
fn step(counts: &[usize]) -> impl Iterator<Item = Vec<usize>> + '_ {
    counts
        .iter()
        .enumerate()
        .filter(|&(i, &n)| n > usize::from(i == 0))
        .flat_map(move |(i, _)| {
            (0..counts.len()).filter(move |&j| j != i).map(move |j| {
                let mut v = counts.to_vec();
                v[i] -= 1;
                v[j] += 1;
                v
            })
        })
        .take(4000)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        binding::Backend,
        hierarchy::{Endpoint, Format, Formats},
        placement::Kernel,
    };
    const G: u64 = 1 << 30;
    fn card(name: &'static str, pci: &str) -> Card<'static> {
        Card {
            name,
            worker: Worker {
                backend: Backend::Cuda,
                arch: "sm_90",
                path: Kernel::Matrix,
                int8: true,
                expert_pool_v1: true,
                nano_split_v1: false,
                flash_ipc: true,
            },
            pci: Pci::parse(pci).unwrap(),
            expert_ipc: true,
            capacity: 96 * G,
            measured_ms: Some(1.),
        }
    }
    fn topology() -> Topology {
        Topology::new(
            &[Endpoint {
                id: 1,
                local: true,
                rtt_ms: 0.1,
                up_mbps: 10000.,
                down_mbps: 10000.,
                formats: Formats {
                    decode: Format::Float32,
                    prefill: Format::Float32,
                },
            }],
            &[],
        )
        .unwrap()
    }
    fn answer(q: &Value, set: Option<&str>) -> Value {
        let whole = q["cards"]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| json!({"card":name,"us":vec![[1000,2000];N]}))
            .collect::<Vec<_>>();
        let splits = q["splits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                if let Some(set) = set {
                    if s["layer"] == 13
                        && s["from"] == "Vulkan0"
                        && s["helpers"] == json!([["Vulkan1", 128]])
                    {
                        return json!({"sets":[set],"us":[[1000,700,200],[1400,1100,150]]});
                    }
                }
                Value::Null
            })
            .collect::<Vec<_>>();
        json!({"version":1,"modelSha256":q["modelSha256"],"shapes":[{"phase":"verify","rows":4,"share":1},{"phase":"prefill","rows":8,"share":1}],"whole":whole,"splits":splits})
    }
    fn budget(_: usize, span: Range<usize>) -> Option<u64> {
        (span.len() <= 12).then_some(span.len() as u64 * 8 * G)
    }
    fn run(
        short: bool,
        mixed: bool,
        inexact: bool,
        set: Option<&str>,
        old: Option<&Value>,
    ) -> Result<Plan> {
        let c = card("Vulkan0", "0000:01:00.0");
        let mut a = c;
        let mut b = card("Vulkan1", "0000:02:00.0");
        if short {
            a.capacity -= 1;
        }
        b.capacity += 4 * G;
        if mixed {
            b.worker.arch = "sm_120"
        }
        let sites = [
            Site {
                name: "coord",
                network_id: 0,
                priced: false,
                required: true,
                cards: &[c],
            },
            Site {
                name: "remote",
                network_id: 1,
                priced: true,
                required: true,
                cards: &[a, b],
            },
        ];
        let search = Search {
            sites: &sites,
            topology: &topology(),
            model_sha256: &"f".repeat(64),
            rows: 8,
            depth: 5,
            handoff_ms: 1.,
            inexact,
        };
        let mut keys = BTreeSet::new();
        search.choose(
            budget,
            |host, q| {
                assert_eq!(host, "remote");
                assert!(q["cards"].as_array().unwrap().len() <= 8);
                for item in q["splits"].as_array().unwrap() {
                    assert!(keys.insert(item.to_string()));
                }
                Ok(answer(q, set))
            },
            old,
        )
    }
    #[test]
    fn cached_vectors_reprice_prompt_width_and_peer_path() {
        use crate::hierarchy::Peer;
        let formats = Formats {
            decode: Format::Float32,
            prefill: Format::Float32,
        };
        let endpoints = [11, 12].map(|id| Endpoint {
            id,
            local: false,
            rtt_ms: 50.,
            up_mbps: 100.,
            down_mbps: 100.,
            formats,
        });
        let relay = Topology::new(&endpoints, &[]).unwrap();
        let direct = Topology::new(
            &endpoints,
            &[Peer {
                from: 11,
                to: 12,
                directed: true,
                rtt_ms: 1.,
                mbps: Some(8000.),
                formats,
            }],
        )
        .unwrap();
        let card = card("Vulkan0", "0000:01:00.0");
        let cards = [card];
        let sites = [("home", 10), ("west", 11), ("east", 12)].map(|(name, network_id)| Site {
            name,
            network_id,
            cards: &cards,
            required: true,
            priced: true,
        });
        let mut search = Search {
            sites: &sites,
            topology: &relay,
            model_sha256: &"a".repeat(64),
            rows: 8,
            depth: 5,
            handoff_ms: 1.,
            inexact: false,
        };
        let mut cache = Cache::default();
        let seen = std::cell::RefCell::new(BTreeSet::new());
        let a=search.choose_cached(&mut cache,Policy::default(),|i,r|{
            assert!(seen.borrow_mut().insert((i,r.start,r.end)));budget(i,r)
        }, |_,q|{
            Ok(json!({"version":1,"modelSha256":q["modelSha256"],
             "shapes":[{"phase":"verify","rows":4,"share":1},{"phase":"prefill","rows":8,"share":0.5},{"phase":"prefill","rows":16,"share":0.5}],
             "whole":[{"card":"Vulkan0","us":vec![[500,1000,4000];N]}],"splits":[]}))
        },None).unwrap();
        search.rows = 16;
        search.topology = &direct;
        let b = search
            .choose_cached(
                &mut cache,
                Policy {
                    mtp: false,
                    return_head: false,
                    ..Policy::default()
                },
                budget,
                |_, _| panic!("unexpected new quote"),
                Some(&a.route),
            )
            .unwrap();
        assert_eq!(a.estimate.direct, [false]);
        assert_eq!(b.estimate.direct, [true]);
        assert!(b.estimate.round_ms < a.estimate.round_ms);
        assert_eq!(a.trips.values().sum::<usize>(), 3);
        assert_eq!(b.trips.values().sum::<usize>(), 0);
        assert!(b.kept);
        assert_eq!(a.costs[0].prefill_ms, 12.);
        assert_eq!(b.costs[0].prefill_ms, 48.);
        assert_eq!(a.costs[0].decode_ms, 6.);
        assert_eq!(b.costs[0].decode_ms, 6.);
        search.inexact = true;
        let c = search
            .choose_cached(
                &mut cache,
                Policy::default(),
                budget,
                |_, _| panic!(),
                Some(&a.route),
            )
            .unwrap();
        assert!(!c.kept);
        let invalid = topology();
        search.topology = &invalid;
        assert!(search.choose(budget, |_, _| panic!(), None).is_err());
    }

    #[test]
    fn hip_shares_only_when_required_to_fit() {
        for short in [false, true] {
            let c = card("Vulkan0", "0000:01:00.0");
            let mut cards = [
                c,
                card("Vulkan1", "0000:02:00.0"),
                card("Vulkan2", "0000:03:00.0"),
            ];
            for (i, c) in cards.iter_mut().enumerate() {
                c.worker.backend = Backend::Hip;
                c.worker.arch = "gfx1201";
                if short && i < 2 {
                    c.capacity = 72 * G - 1;
                }
            }
            let sites = [
                Site {
                    name: "c",
                    network_id: 0,
                    priced: false,
                    required: true,
                    cards: &[c],
                },
                Site {
                    name: "r",
                    network_id: 1,
                    priced: true,
                    required: true,
                    cards: &cards,
                },
            ];
            let search = Search {
                sites: &sites,
                topology: &topology(),
                model_sha256: &"b".repeat(64),
                rows: 8,
                depth: 5,
                handoff_ms: 1.,
                inexact: false,
            };
            let mut cache = Cache::default();
            let bound = |i, r: Range<usize>| if r.len() <= 9 { budget(i, r) } else { None };
            let p = search
                .choose_cached(
                    &mut cache,
                    Policy::default(),
                    bound,
                    |_, q| {
                        let mut a = answer(q, None);
                        for (i, s) in q["splits"].as_array().unwrap().iter().enumerate() {
                            if s["helpers"] == json!([["Vulkan2", 64]]) {
                                let set = format!("{:064x}", s["layer"].as_u64().unwrap());
                                a["splits"][i] =
                                    json!({"sets":[set],"us":[[100,75,25],[100,75,25]]});
                            }
                        }
                        Ok(a)
                    },
                    None,
                )
                .unwrap();
            let moves = p.route["moves"].as_array().unwrap();
            assert!(moves.len() >= 2);
            let owners = moves
                .iter()
                .map(|m| m["from"].as_str().unwrap())
                .collect::<BTreeSet<_>>();
            assert_eq!(owners.len(), if short { 2 } else { 1 });
            let b = search
                .choose_cached(
                    &mut cache,
                    Policy::default(),
                    bound,
                    |_, _| panic!("expected cached null and priced offers"),
                    Some(&p.route),
                )
                .unwrap();
            assert!(b.kept);
            assert_eq!(b.trips["r"], 0);
            assert_eq!(b.questions, p.questions);
        }
    }

    #[test]
    fn large_eligible_inventory_pins_required_sites_and_bounds_neighbours() {
        let names = (0..32).map(|n| format!("Vulkan{n}")).collect::<Vec<_>>();
        let c = card("Vulkan0", "0000:01:00.0");
        let cards = names
            .iter()
            .enumerate()
            .map(|(i, name)| Card {
                name: name.as_str(),
                pci: Pci::parse(&format!("0000:{:02x}:00.0", i + 1)).unwrap(),
                ..c
            })
            .collect::<Vec<_>>();
        let root = [c];
        let mut sites = vec![Site {
            name: "coord",
            network_id: 0,
            priced: false,
            required: true,
            cards: &root,
        }];
        let mut ends = vec![];
        for (i, name) in ["a", "b", "c", "d"].into_iter().enumerate() {
            let id = i as u32 + 1;
            sites.push(Site {
                name,
                network_id: id,
                cards: &cards,
                required: true,
                priced: false,
            });
            ends.push(Endpoint {
                id,
                local: true,
                rtt_ms: 1.,
                up_mbps: 1000.,
                down_mbps: 1000.,
                formats: Formats {
                    decode: Format::Int8,
                    prefill: Format::Int8,
                },
            });
        }
        let search = Search {
            sites: &sites,
            topology: &Topology::new(&ends, &[]).unwrap(),
            model_sha256: &"a".repeat(64),
            rows: 8,
            depth: 5,
            handoff_ms: 1.,
            inexact: false,
        };
        assert!(search.choose(budget, |_, _| panic!(), None).is_err());
        let policy = Policy {
            hierarchical: true,
            ..Policy::default()
        };
        let p = search
            .choose_cached(
                &mut Cache::default(),
                policy,
                |_, r| (r.len() == 1).then_some(8 * G),
                |_, _| panic!(),
                None,
            )
            .unwrap();
        let layers = p.route["layers"].as_array().unwrap();
        assert_eq!(layers.len(), 36);
        for host in ["a/", "b/", "c/", "d/"] {
            assert!(layers
                .iter()
                .any(|l| l[0].as_str().unwrap().starts_with(host)));
        }
        let counts = [vec![1; 36], vec![0; 93]].concat();
        assert_eq!(step(&counts).count(), 4000);
    }

    #[test]
    fn whole_seed_retains_a_worker_and_reports_no_fit_separately() {
        let mut root = card("Vulkan0", "0000:01:00.0");
        let mut remote = root;
        root.capacity = 450 * G;
        remote.measured_ms = Some(400.);
        let sites = [
            Site {
                name: "root",
                network_id: 0,
                priced: false,
                required: true,
                cards: &[root],
            },
            Site {
                name: "remote",
                network_id: 1,
                priced: false,
                required: false,
                cards: &[remote],
            },
        ];
        let model = "a".repeat(64);
        let mesh = topology();
        let search = Search {
            sites: &sites,
            topology: &mesh,
            model_sha256: &model,
            rows: 8,
            depth: 5,
            handoff_ms: 1.,
            inexact: false,
        };
        let plan = search
            .choose(|_, r| Some(8 * G * r.len() as u64), |_, _| panic!(), None)
            .unwrap();
        assert_eq!(
            plan.route["layers"],
            json!([["root/Vulkan0", 35], ["remote/Vulkan0", 1]])
        );
        let err = search
            .choose(|_, _| None, |_, _| panic!(), None)
            .err()
            .unwrap();
        assert_eq!(err, NO_FIT);
    }
    #[test]
    fn pinned_weights_state_and_download_boundaries() {
        let budget = Budget::default();
        let w = card("Vulkan0", "0000:01:00.0").worker;
        assert_eq!(budget.stage(w, 0..36, true, None), Some(245761383712));
        let fetch = Some((&[2usize][..], 1usize));
        assert!(budget.stage(w, 1..3, false, fetch).is_some());
        for span in [0..1, 1..4, 35..36] {
            assert!(budget.stage(w, span, false, fetch).is_none());
        }
    }
    #[test]
    fn deficit_requires_fresh_opaque_set_and_charges_service_once() {
        let set = "a".repeat(64);
        let first = run(true, false, false, Some(&set), None).unwrap();
        assert_eq!(
            first.route["layers"],
            json!([
                ["coord/Vulkan0", 12],
                ["remote/Vulkan0", 12],
                ["remote/Vulkan1", 12]
            ])
        );
        assert_eq!(
            first.route["moves"],
            json!([{"site":"remote","from":"Vulkan0","to":"Vulkan1","layer":13,"experts":128,"set":set}])
        );
        assert!(first.whole_round_ms.is_none());
        assert_eq!(first.trips["remote"], 3);
        assert_eq!(first.questions["remote"], 12 * 2 * 4);
        assert_eq!(first.costs[1].service_ms, 23.1);
        assert_eq!(first.costs[1].prefill_ms, 23.4);
        assert_eq!(first.costs[2].service_ms, 24.15);
        assert_eq!(first.quote_budget, None);
        assert!(first.costs.iter().all(|c| c.decode_ms == c.prefill_ms));
        assert!((first.estimate.round_ms - first.estimate.link_ms - 62.4).abs() < 1e-10);
        let same = run(true, false, false, Some(&set), Some(&first.route)).unwrap();
        assert!(same.kept);
        let new = run(
            true,
            false,
            false,
            Some(&"b".repeat(64)),
            Some(&first.route),
        )
        .unwrap();
        assert!(!new.kept);
        assert!(run(true, false, false, None, Some(&first.route)).is_err());
    }
    #[test]
    fn whole_wins_when_split_misses_hysteresis() {
        let p = run(false, false, false, Some(&"a".repeat(64)), None).unwrap();
        assert_eq!(p.route["moves"], json!([]));
        assert_eq!(p.whole_round_ms, Some(p.estimate.round_ms));
        assert_eq!(p.trips["remote"], 2);
    }
    #[test]
    fn mixed_requires_grant_and_does_not_affect_whole_routes() {
        let set = "a".repeat(64);
        assert!(run(true, true, false, Some(&set), None).is_err());
        assert_eq!(
            run(true, true, true, Some(&set), None).unwrap().route["inexact"],
            true
        );
        assert_eq!(
            run(false, true, false, None, None).unwrap().questions["remote"],
            0
        );
    }
    #[test]
    fn headroom_once_per_device_and_ipc_once_per_direction() {
        let mut s = State {
            counts: vec![],
            span: vec![],
            base: vec![0; 2],
            moves: BTreeMap::new(),
        };
        for (layer, from, to) in [(1, 0, 1), (2, 0, 1), (3, 1, 0)] {
            s.moves.insert(
                layer,
                Offer {
                    key: Key {
                        from,
                        to,
                        layer,
                        count: 64,
                    },
                    set: String::new(),
                    us: [0.; 4],
                },
            );
        }
        let v = Planner::spare(&s);
        assert_eq!(
            v.iter().sum::<i128>(),
            -2 * ((MARGIN_BYTES + 2 * IPC_BYTES) as i128)
        );
    }
}
