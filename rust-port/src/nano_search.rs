//! Coordinator-only private Nano placement. The caller supplies a selected,
//! ordered MXFP4 chain and a whole-stage estimator that enforces local file,
//! context and download limits. No peer sees a quote for another site.
use crate::{
    binding::Backend,
    hierarchy::{Cost, Estimate, Pipeline, Topology},
    placement::{IPC_BYTES, MARGIN_BYTES},
    private::{device, digest, Route},
    private_quotes::{Cache, Probe, QuoteBudget, Skipped, LIMIT},
    Family, Result,
};
use serde_json::{json, Value};
use std::{collections::BTreeSet, ops::Range};

const N: usize = 28;
const BYTES: i128 = 2 * 768 * 4096 * 17 / 32;
const HOLD: i128 = MARGIN_BYTES as i128;
const IPC: i128 = IPC_BYTES as i128;

pub struct Card<'a> {
    pub probe: Probe<'a>,
    pub capacity: u64,
    /// Already checked for overlap and admission v2 by the local site.
    pub nano_split: bool,
    pub measured_ms: Option<f64>,
}
pub struct Site<'a> {
    pub name: &'a str,
    pub network_id: u32,
    /// Only explicitly opted-in sites may be asked for private prices.
    pub priced: bool,
    pub cards: &'a [Card<'a>],
}
pub struct Search<'a> {
    pub sites: &'a [Site<'a>],
    pub topology: &'a Topology,
    pub pipeline: Pipeline,
    pub model_sha256: &'a str,
    pub inexact: bool,
    pub spare: bool,
}
pub struct Plan {
    pub quote_budget: Option<QuoteBudget>,
    pub route: Value,
    pub estimate: Estimate,
    pub costs: Vec<Cost>,
    pub whole_round_ms: Option<f64>,
    pub kept: bool,
    pub fetch: usize,
    pub ipc: Vec<u64>,
    pub spare: Vec<u64>,
}
#[derive(Clone, Default)]
struct Cut {
    start: usize,
    end: usize,
    room: i128,
    gen: f64,
    prompt: f64,
    fetch: usize,
}
#[derive(Clone, Default)]
struct Layout {
    cuts: Vec<Cut>,
    room: i128,
    short: i128,
    peak: f64,
    gen: f64,
    fetch: usize,
}
#[derive(Clone)]
struct Offer {
    owner: usize,
    layer: usize,
    gen: f64,
    prompt: f64,
    own: f64,
    helpers: Vec<(usize, usize, String, f64)>,
}
struct State<'a> {
    layout: &'a Layout,
    parts: Vec<&'a Offer>,
    costs: Vec<Cost>,
    timing: Estimate,
    score: f64,
    left: Vec<i128>,
    spare: Vec<i128>,
    ipc: Vec<u64>,
    shared: bool,
}
struct Context<'a> {
    skipped: Skipped,
    common_width: bool,
    search: &'a Search<'a>,
    cards: Vec<&'a Card<'a>>,
    hosts: Vec<usize>,
    ids: Vec<String>,
    links: Vec<u32>,
    whole: Vec<Vec<[f64; 2]>>,
    can: Vec<Vec<usize>>,
    offers: Vec<Vec<Vec<Offer>>>,
}
fn probes<'a>(s: &Site<'a>) -> Vec<Probe<'a>> {
    s.cards
        .iter()
        .map(|d| Probe {
            name: d.probe.name,
            pci: d.probe.pci,
            worker: d.probe.worker,
        })
        .collect()
}
type Ask<'b> = dyn FnMut(&str, &Value) -> Result<Value> + 'b;

impl Search<'_> {
    /// The budget callback is indexed in roster order, with zero-based
    /// half-open intervals. Return (whole bytes, new downloads) or None.
    pub fn choose(
        &self,
        cache: &mut Cache,
        budget: impl Fn(usize, Range<usize>) -> Option<(u64, usize)>,
        mut ask: impl FnMut(&str, &Value) -> Result<Value>,
        previous: Option<&Value>,
    ) -> Result<Plan> {
        let mut c = self.prepare(cache, &mut ask)?;
        let mut at = vec![vec![]; N + 1];
        at[0].push(Layout::default());
        let mut old = previous
            .filter(|p| {
                p["modelSha256"] == self.model_sha256
                    && p["inexact"].as_bool().unwrap_or(false) == self.inexact
                    && p["layers"].as_array().is_some_and(|v| {
                        v.len() == c.ids.len()
                            && v.iter().zip(&c.ids).all(|(l, n)| l[0] == n.as_str())
                    })
            })
            .map(|_| Layout::default());
        if let (Some(p), Some(_)) = (previous, &old) {
            Route::parse(
                Family::Nano,
                self.model_sha256,
                &serde_json::to_vec(p).map_err(|_| "invalid incumbent")?,
            )?;
        }
        for (i, card) in c.cards.iter().enumerate() {
            let last = c.hosts.get(i + 1) != Some(&c.hosts[i]);
            let mut next = vec![vec![]; N + 1];
            let mut old_cut = None;
            let max = N - (c.cards.len() - i - 1);
            for (start, prefixes) in at.iter().enumerate().take(max) {
                let incumbent = old
                    .as_ref()
                    .is_some_and(|l| l.cuts.last().map_or(0, |v| v.end) == start);
                if prefixes.is_empty() && !incumbent {
                    continue;
                }
                let (mut gen, mut prompt) = (0., 0.);
                for (end, group) in next.iter_mut().enumerate().take(max + 1).skip(start + 1) {
                    gen += c.whole[i][end - 1][0];
                    prompt += c.whole[i][end - 1][1];
                    let Some((bytes, fetch)) = budget(i, start..end) else {
                        continue;
                    };
                    if fetch > end - start
                        || i128::from(bytes) < BYTES * 512 * (end - start) as i128
                    {
                        return Err("invalid Nano whole-stage quote".into());
                    }
                    let room = card.capacity as i128 - bytes as i128;
                    if room < 0
                        && (c.can[i].is_empty()
                            || room + 448 * (end - start) as i128 * BYTES < HOLD + IPC)
                    {
                        continue;
                    }
                    let cut = Cut {
                        start,
                        end,
                        room,
                        gen,
                        prompt,
                        fetch,
                    };
                    if incumbent && previous.is_some_and(|p| p["layers"][i][1] == end - start) {
                        old_cut = Some(cut.clone());
                    }
                    for pre in prefixes {
                        let room = pre.room + cut.room;
                        if last && room < 0 {
                            continue;
                        }
                        let mut cuts = pre.cuts.clone();
                        cuts.push(cut.clone());
                        group.push(Layout {
                            cuts,
                            room: if last { 0 } else { room },
                            short: pre.short + (-cut.room).max(0),
                            peak: pre.peak.max(prompt),
                            gen: pre.gen + gen,
                            fetch: pre.fetch + fetch,
                        });
                    }
                }
            }
            old = old.zip(old_cut).map(|(mut l, cut)| {
                l.fetch += cut.fetch;
                l.cuts.push(cut);
                l
            });
            for group in &mut next {
                group.sort_by(|a, b| {
                    a.peak
                        .total_cmp(&b.peak)
                        .then(a.gen.total_cmp(&b.gen))
                        .then(a.short.cmp(&b.short))
                        .then(a.fetch.cmp(&b.fetch))
                });
                let plain = group
                    .iter()
                    .position(|v| v.short == 0)
                    .filter(|i| *i >= 32)
                    .map(|i| group.remove(i));
                group.truncate(32);
                group.extend(plain);
            }
            at = next;
        }
        let options = &at[N];
        c.price(cache, &mut ask, old.iter().chain(options).collect())?;
        for cushion in [true, false].into_iter().skip(usize::from(!self.spare)) {
            if let Some(p) = c.select(options, old.as_ref().zip(previous), cushion)? {
                return Ok(p);
            }
        }
        Err(if c.skipped.summary().is_some() {
            "private Nano split quote limit reached without a feasible layout"
        } else {
            "no private Nano layout fits"
        }
        .into())
    }

    fn prepare(&self, cache: &mut Cache, ask: &mut Ask<'_>) -> Result<Context<'_>> {
        let sha = self.model_sha256;
        let mut c = Context {
            skipped: Skipped::default(),
            // An unpriced site has only a prompt measurement. Compare
            // whole and split quotes at that width across the chain.
            common_width: self.sites.iter().any(|s| !s.priced),
            search: self,
            cards: vec![],
            hosts: vec![],
            ids: vec![],
            links: vec![],
            whole: vec![],
            can: vec![],
            offers: vec![],
        };
        if !(2..=9).contains(&self.sites.len())
            || self.sites[0].name != "coordinator"
            || !digest(sha)
            || self.pipeline.head && self.pipeline.depth == 1
            || self.sites.iter().map(|s| s.cards.len()).sum::<usize>() > N
        {
            return Err("invalid Nano chain".into());
        }
        let mut names = BTreeSet::new();
        for (h, s) in self.sites.iter().enumerate() {
            if !(1..=8).contains(&s.cards.len())
                || !crate::private::site(s.name)
                || !names.insert(s.name)
            {
                return Err("invalid Nano site".into());
            }
            if h > 0 {
                c.links.push(s.network_id)
            }
            let mut buses = BTreeSet::new();
            let mut seen = BTreeSet::new();
            for d in s.cards {
                if !device(d.probe.name)
                    || !buses.insert(d.probe.pci)
                    || !seen.insert(d.probe.name)
                    || !s.priced && !d.measured_ms.is_some_and(|ms| ms > 0. && ms <= 600000.)
                {
                    return Err("invalid Nano inventory or unmeasured card".into());
                }
                c.cards.push(d);
                c.hosts.push(h);
                c.ids.push(format!("{}/{}", s.name, d.probe.name));
            }
        }
        self.topology
            .estimate(Family::Nano, &c.links, self.pipeline, &[])?;
        for s in self.sites {
            let probe = probes(s);
            let whole = if s.priced {
                let q = json!({"version":1,"modelSha256":sha,"cards":probe.iter().map(|p|p.name).collect::<Vec<_>>(),"splits":[]});
                Some(cache.quotes(
                    Family::Nano,
                    sha,
                    s.name,
                    &probe,
                    &q,
                    self.pipeline.rows,
                    ask,
                )?)
            } else {
                None
            };
            for (slot, d) in s.cards.iter().enumerate() {
                let mut times = vec![];
                for layer in 1..=N {
                    times.push(if let Some(v) = &whole {
                        [
                            v.whole(slot, layer, c.common_width)? / 1000.,
                            v.whole(slot, layer, true)? / 1000.,
                        ]
                    } else {
                        [d.measured_ms.ok_or("missing measured card")?; 2]
                    });
                }
                c.whole.push(times);
            }
        }
        for (i, a) in c.cards.iter().enumerate() {
            let mut helpers = vec![];
            for (j, b) in c.cards.iter().enumerate() {
                let (x, y) = (a.probe.worker, b.probe.worker);
                if i != j
                    && c.hosts[i] == c.hosts[j]
                    && self.sites[c.hosts[i]].priced
                    && a.nano_split
                    && b.nano_split
                    && x.pool_worker()
                    && y.pool_worker()
                    && (self.inexact || !x.mixed_kernel(y))
                {
                    helpers.push(j)
                }
            }
            c.can.push(helpers);
            c.offers.push(vec![vec![]; N + 1]);
        }
        Ok(c)
    }
}

impl Context<'_> {
    fn price(&mut self, cache: &mut Cache, ask: &mut Ask<'_>, layouts: Vec<&Layout>) -> Result<()> {
        let mut seen = BTreeSet::new();
        let mut todo = vec![vec![]; self.search.sites.len()];
        let mut left = self
            .search
            .sites
            .iter()
            .map(|s| LIMIT.saturating_sub(cache.count(s.name)))
            .collect::<Vec<_>>();
        for short in [true, false] {
            for l in &layouts {
                for (i, cut) in l.cuts.iter().enumerate() {
                    if (cut.room < 0) != short || self.can[i].is_empty() {
                        continue;
                    }
                    let h = self.hosts[i];
                    let name = self.search.sites[h].name;
                    for layer in cut.start + 1..=cut.end {
                        if !seen.insert((i, layer)) {
                            continue;
                        }
                        let mut add = |helpers: Vec<(usize, usize)>| {
                            let ids = helpers
                                .iter()
                                .map(|&(j, k)| (self.cards[j].probe.name, k))
                                .collect::<Vec<_>>();
                            let q = json!({"from":self.cards[i].probe.name,"layer":layer,"helpers":ids});
                            if !cache.contains(name, &q) {
                                if left[h] == 0 {
                                    self.skipped.skip(h);
                                    return;
                                }
                                left[h] -= 1;
                            }
                            todo[h].push((i, layer, helpers, q));
                        };
                        for &j in &self.can[i] {
                            for n in [64, 128, 256, 384] {
                                add(vec![(j, n)])
                            }
                        }
                        if short && self.can[i].len() > 1 {
                            let mut by_room = self.can[i].clone();
                            by_room.sort_by_key(|&j| std::cmp::Reverse(l.cuts[j].room));
                            for &j in &by_room {
                                let other = by_room[usize::from(by_room[0] == j)];
                                for (a, b) in [(64, 64), (128, 128), (256, 128), (384, 64)] {
                                    add(vec![(j, a), (other, b)])
                                }
                            }
                        }
                    }
                }
            }
        }
        for (h, list) in todo.into_iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let site = &self.search.sites[h];
            let sha = self.search.model_sha256;
            let q = json!({"version":1,"modelSha256":sha,"cards":[],"splits":list.iter().map(|x|&x.3).collect::<Vec<_>>()});
            let v = cache.quotes(
                Family::Nano,
                sha,
                site.name,
                &probes(site),
                &q,
                self.search.pipeline.rows,
                ask,
            )?;
            for (slot, (i, layer, peers, _)) in list.into_iter().enumerate() {
                let Some(sets) = v.split_sets(slot) else {
                    continue;
                };
                let ms = |col, pre| v.split_us(slot, col, pre).map(|u| u / 1000.);
                let mut helpers = vec![];
                for (k, (j, n)) in peers.into_iter().enumerate() {
                    helpers.push((j, n, sets[k].1.clone(), ms(k + 2, true)?));
                }
                self.offers[i][layer].push(Offer {
                    owner: i,
                    layer,
                    gen: ms(0, self.common_width)?,
                    prompt: ms(0, true)?,
                    own: ms(1, true)?,
                    helpers,
                });
            }
        }
        Ok(())
    }

    fn moves(&self, parts: &[&Offer]) -> Vec<Value> {
        let mut sorted = parts.to_vec();
        sorted.sort_by_key(|p| p.layer);
        let mut moves = vec![];
        for p in sorted {
            for (j, n, set, _) in &p.helpers {
                moves.push(json!({"site":self.search.sites[self.hosts[p.owner]].name,
                    "from":self.cards[p.owner].probe.name,"to":self.cards[*j].probe.name,
                    "layer":p.layer,"experts":n,"set":set}));
            }
        }
        moves
    }

    fn evaluate<'a>(
        &self,
        layout: &'a Layout,
        parts: Vec<&'a Offer>,
        cushion: bool,
    ) -> Result<State<'a>> {
        let mut spare: Vec<_> = layout.cuts.iter().map(|c| c.room).collect();
        let mut ipc = vec![0; spare.len()];
        let mut served = vec![BTreeSet::new(); spare.len()];
        let mut costs: Vec<_> = layout
            .cuts
            .iter()
            .map(|c| Cost {
                decode_ms: c.gen,
                prefill_ms: c.prompt,
                service_ms: c.prompt,
            })
            .collect();
        let mut shared = false;
        for p in &parts {
            let i = p.owner;
            let [gen, prompt] = self.whole[i][p.layer - 1];
            costs[i].decode_ms += p.gen - gen;
            costs[i].prefill_ms += p.prompt - prompt;
            costs[i].service_ms += p.own - prompt;
            for &(j, n, _, help) in &p.helpers {
                costs[j].service_ms += help;
                if served[j].insert(i) {
                    ipc[i] += IPC_BYTES;
                    ipc[j] += IPC_BYTES;
                    shared |=
                        self.cards[j].probe.worker.backend == Backend::Hip && served[j].len() > 1;
                }
                spare[i] += n as i128 * BYTES;
                spare[j] -= n as i128 * BYTES;
            }
        }
        let left = spare
            .iter_mut()
            .zip(&ipc)
            .map(|(v, &n)| {
                *v -= n as i128;
                *v - if cushion || n != 0 { HOLD } else { 0 }
            })
            .collect();
        let timing = self.search.topology.estimate(
            Family::Nano,
            &self.links,
            self.search.pipeline,
            &costs,
        )?;
        let score = timing.round_ms.ln() + timing.batch_ms.ln();
        Ok(State {
            layout,
            parts,
            costs,
            timing,
            score,
            left,
            spare,
            ipc,
            shared,
        })
    }

    fn fit<'a>(
        &'a self,
        mut state: State<'a>,
        shared: bool,
        speed: bool,
        cushion: bool,
    ) -> Result<Option<State<'a>>> {
        loop {
            let i = (0..state.left.len())
                .min_by_key(|&j| state.left[j])
                .unwrap();
            if !speed && state.left[i] >= 0 {
                return Ok(Some(state));
            }
            let mut next: Option<State<'a>> = None;
            for (j, cut) in state.layout.cuts.iter().enumerate() {
                if !speed && j != i {
                    continue;
                }
                for p in self.offers[j][cut.start + 1..=cut.end].iter().flatten() {
                    if state.parts.iter().any(|x| x.layer == p.layer) {
                        continue;
                    }
                    let mut trial = state.parts.clone();
                    trial.push(p);
                    let t = self.evaluate(state.layout, trial, cushion)?;
                    if t.shared && !shared {
                        continue;
                    }
                    let better = if speed {
                        t.left.iter().all(|&x| x >= 0)
                            && t.score < next.as_ref().unwrap_or(&state).score - 1e-6
                    } else {
                        t.left[i] > state.left[i]
                            && p.helpers.iter().all(|h| t.left[h.0] >= 0)
                            && next.as_ref().is_none_or(|v| {
                                t.left[i].min(0) > v.left[i].min(0)
                                    || t.left[i].min(0) == v.left[i].min(0) && t.score < v.score
                            })
                    };
                    if better {
                        next = Some(t)
                    }
                }
            }
            if let Some(n) = next {
                state = n
            } else {
                return Ok(speed.then_some(state));
            }
        }
    }

    fn select(
        &self,
        candidates: &[Layout],
        old: Option<(&Layout, &Value)>,
        cushion: bool,
    ) -> Result<Option<Plan>> {
        let mut prior = None;
        if let Some((l, r)) = old {
            let mut parts = vec![];
            let mut valid = true;
            for layer in 1..=N {
                let group = r["moves"]
                    .as_array()
                    .ok_or("invalid prior moves")?
                    .iter()
                    .filter(|m| m["layer"] == layer)
                    .cloned()
                    .collect::<Vec<_>>();
                if group.is_empty() {
                    continue;
                }
                let i = l
                    .cuts
                    .iter()
                    .position(|c| c.start < layer && c.end >= layer)
                    .ok_or("missing owner")?;
                if let Some(p) = self.offers[i][layer]
                    .iter()
                    .find(|p| self.moves(&[p]) == group)
                {
                    parts.push(p)
                } else {
                    valid = false;
                    break;
                }
            }
            if valid {
                let t = self.evaluate(l, parts, cushion)?;
                if t.left.iter().all(|&x| x >= 0) {
                    prior = Some(t)
                }
            }
        }
        let mut fits = vec![];
        for share in [false, true] {
            for l in candidates {
                if let Some(t) =
                    self.fit(self.evaluate(l, vec![], cushion)?, share, false, cushion)?
                {
                    fits.push(t)
                }
            }
            if !fits.is_empty() || prior.is_some() {
                break;
            }
        }
        let base = fits
            .iter()
            .filter(|s| s.parts.is_empty())
            .min_by(|a, b| a.score.total_cmp(&b.score));
        let whole_round_ms = base.map(|b| b.timing.round_ms);
        let mut winner = None;
        let keep = 1.03f64.ln();
        if let Some(start) = fits.iter().min_by(|a, b| a.score.total_cmp(&b.score)) {
            let better = self
                .fit(
                    self.evaluate(start.layout, start.parts.clone(), cushion)?,
                    false,
                    true,
                    cushion,
                )?
                .ok_or("invalid speed candidate")?;
            winner = Some(
                if let Some(b) = base.filter(|b| b.score <= better.score + keep) {
                    self.evaluate(b.layout, vec![], cushion)?
                } else {
                    better
                },
            );
        }
        let kept = prior
            .as_ref()
            .is_some_and(|p| winner.as_ref().is_none_or(|w| p.score <= w.score + keep));
        let Some(s) = (if kept { prior } else { winner }) else {
            return Ok(None);
        };
        let layers = self
            .ids
            .iter()
            .zip(&s.layout.cuts)
            .map(|(name, c)| (name, c.end - c.start))
            .collect::<Vec<_>>();
        let mut route = json!({"version":1,"modelSha256":self.search.model_sha256,"layers":layers,"moves":self.moves(&s.parts)});
        if self.search.inexact {
            route["inexact"] = json!(true)
        }
        Route::parse(
            Family::Nano,
            self.search.model_sha256,
            route.to_string().as_bytes(),
        )?;
        Ok(Some(Plan {
            quote_budget: self.skipped.summary(),
            route,
            kept,
            costs: s.costs,
            estimate: s.timing,
            ipc: s.ipc,
            fetch: s.layout.fetch,
            whole_round_ms,
            spare: s
                .spare
                .into_iter()
                .map(|v| u64::try_from(v).map_err(|_| "invalid Nano spare".into()))
                .collect::<Result<_>>()?,
        }))
    }
}
