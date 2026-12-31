//! Offline resident-expert pricing for the two MXFP4 profiles.
//!
//! Inputs are complete, private snapshots. Outputs depend on the supplied
//! ordered card roster and never confer permission to use a device. The
//! caller must verify physical identities, memory, topology and wire limits.
//! Suffix histograms do not describe arbitrary explicit expert sets.
use crate::{Family, Result};
use std::collections::{BTreeMap, BTreeSet};

const EXPERTS: usize = 512;
const K: usize = 10;
const TILE: usize = 32;
pub const CUTS: usize = EXPERTS / TILE - 1;
pub const DEFAULT_MIN_BATCHES: u64 = 20;
const SAFE: u64 = (1 << 53) - 1; // integer range shared with the JS planner
const LIMIT_US: i32 = 600_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Phase {
    Inference,
    Prefill,
    Verify,
    Warmup,
}

type Shape = (Phase, usize);

#[derive(Clone)]
pub struct Histograms {
    pub row_max: [u64; EXPERTS],
    pub batch_max: [u64; EXPERTS],
    pub batch_min: [u64; EXPERTS],
    pub batch_presence: [u64; EXPERTS],
}

#[derive(Clone, Copy)]
pub struct ObservedSplit {
    pub first_expert: usize,
    pub selections: u64,
    pub batches: u64,
    pub rows: u64,
}

#[derive(Clone)]
pub struct Counts {
    pub batches: u64,
    pub selections: u64,
    pub distinct_expert_sum: u64,
    pub activations: [u64; EXPERTS],
    /// None for a legacy snapshot. Such data cannot price a split.
    pub histograms: Option<Box<Histograms>>,
    pub helper: Option<ObservedSplit>,
}

#[derive(Clone)]
pub struct Record {
    block: usize,
    shape: Shape,
    counts: Counts,
}

fn check(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err("invalid resident expert demand or pricing input".into())
    }
}

impl Record {
    /// The block number is the native GGUF block, not a routed-group ordinal.
    pub fn new(block: usize, phase: Phase, rows: usize) -> Result<Self> {
        check((1..=16).contains(&rows))?;
        Ok(Self {
            block,
            shape: (phase, rows),
            counts: Counts {
                batches: 0,
                selections: 0,
                distinct_expert_sum: 0,
                activations: [0; EXPERTS],
                histograms: Some(Box::new(Histograms {
                    row_max: [0; EXPERTS],
                    batch_max: [0; EXPERTS],
                    batch_min: [0; EXPERTS],
                    batch_presence: [0; EXPERTS],
                })),
                helper: None,
            },
        })
    }

    pub fn from_counts(block: usize, phase: Phase, rows: usize, counts: Counts) -> Result<Self> {
        check((1..=16).contains(&rows))?;
        let r = Self {
            block,
            shape: (phase, rows),
            counts,
        };
        r.totals()?;
        Ok(r)
    }

    pub fn counts(&self) -> &Counts {
        &self.counts
    }

    pub fn block(&self) -> usize {
        self.block
    }

    pub fn batch_shape(&self) -> (Phase, usize) {
        self.shape
    }

    /// One completed batch in native ascending-ID order. Count all evaluated
    /// rows, including rejected drafts, on the owner exactly once.
    pub fn observe(&mut self, ids: &[u32]) -> Result<()> {
        check(
            ids.len() == self.shape.1 * K
                && ids
                    .chunks_exact(K)
                    .all(|row| row[K - 1] < EXPERTS as u32 && row.windows(2).all(|p| p[0] < p[1])),
        )?;
        let c = &mut self.counts;
        check(c.selections <= SAFE - ids.len() as u64 && c.helper.is_none())?;
        let h = c
            .histograms
            .as_mut()
            .ok_or("cannot append to legacy counts")?;
        let mut seen = [false; EXPERTS];
        let (mut lo, mut hi) = (EXPERTS, 0);
        for row in ids.chunks_exact(K) {
            lo = lo.min(row[0] as usize);
            hi = hi.max(row[K - 1] as usize);
            h.row_max[row[K - 1] as usize] += 1;
            for &id in row {
                let i = id as usize;
                c.activations[i] += 1;
                if !seen[i] {
                    seen[i] = true;
                    h.batch_presence[i] += 1;
                    c.distinct_expert_sum += 1;
                }
            }
        }
        h.batch_min[lo] += 1;
        h.batch_max[hi] += 1;
        c.batches += 1;
        c.selections += ids.len() as u64;
        Ok(())
    }

    fn totals(&self) -> Result<Totals> {
        let c = &self.counts;
        let width = self.shape.1 as u64;
        let batches = c.batches;
        check(batches > 0 && batches <= SAFE / (width * K as u64))?;
        let rows = width * batches;
        let jobs = rows * K as u64;
        check(
            c.selections == jobs && (batches * K as u64..=jobs).contains(&c.distinct_expert_sum),
        )?;
        // Bound every bin before summing untrusted counts. Even 512 copies
        // of the largest possible count now fit in u64.
        let valid_sum = |xs: &[u64], max: u64, total: u64| {
            xs.iter().all(|&x| x <= max) && xs.iter().sum::<u64>() == total
        };
        check(valid_sum(&c.activations, rows, jobs))?;
        if let Some(s) = c.helper {
            check((1..EXPERTS).contains(&s.first_expert) && s.first_expert % TILE == 0)?;
            let suffix = &c.activations[s.first_expert..];
            check(
                s.selections == suffix.iter().sum::<u64>()
                    && s.batches <= batches
                    && (s.batches..=s.batches * width).contains(&s.rows)
                    && (s.rows..=s.rows * K as u64).contains(&s.selections)
                    && suffix.iter().all(|&n| n <= s.rows),
            )?;
        }
        let mut totals = Totals {
            batches,
            jobs,
            distinct: c.distinct_expert_sum,
            cuts: None,
        };
        let Some(h) = &c.histograms else {
            return Ok(totals);
        };
        check(
            valid_sum(&h.row_max, rows, rows)
                && valid_sum(&h.batch_max, batches, batches)
                && valid_sum(&h.batch_min, batches, batches)
                && valid_sum(&h.batch_presence, batches, c.distinct_expert_sum),
        )?;
        let mut cuts = [Suffix::default(); CUTS];
        let mut s = Suffix::default();
        let mut only = 0;
        // A batch touches a suffix exactly when its maximum ID does.
        for i in (0..EXPERTS).rev() {
            let (p, a) = (h.batch_presence[i], c.activations[i]);
            check(
                p <= a
                    && a <= p * width
                    && h.batch_max[i] <= p
                    && h.batch_min[i] <= p
                    && h.row_max[i] <= a
                    && (i >= K - 1 || h.row_max[i] == 0)
                    && (i <= EXPERTS - K || h.batch_min[i] == 0),
            )?;
            s.jobs += a;
            s.distinct += p;
            s.touch += h.batch_max[i];
            s.rows += h.row_max[i];
            only += h.batch_min[i];
            check(
                only <= s.touch
                    && s.touch <= s.rows
                    && s.rows <= s.touch * width
                    && s.rows <= s.jobs
                    && s.jobs <= s.rows * K.min(EXPERTS - i) as u64
                    && a <= s.rows
                    && p <= s.touch
                    && s.touch <= s.distinct
                    && only * width <= s.rows
                    && only * width * K as u64 <= s.jobs
                    && batches - only <= jobs - s.jobs,
            )?;
            if let Some(obs) = c.helper {
                if i == obs.first_expert {
                    check(obs.rows == s.rows && obs.batches == s.touch)?;
                }
            }
            if i != 0 && i % TILE == 0 {
                cuts[(EXPERTS - i) / TILE - 1] = s;
            }
        }
        totals.cuts = Some(cuts);
        Ok(totals)
    }
}

#[derive(Clone)]
pub struct Profile {
    pub model: Family,
    pub digest: [u8; 32],
    pub run_id: [u8; 16],
    pub complete: bool,
    pub dropped_batches: u64,
    pub records: Vec<Record>,
}

#[derive(Clone, Copy, Default)]
struct Suffix {
    jobs: u64,
    distinct: u64,
    touch: u64,
    rows: u64,
}

#[derive(Clone, Copy, Default)]
struct Totals {
    batches: u64,
    jobs: u64,
    distinct: u64,
    cuts: Option<[Suffix; CUTS]>,
}

impl Totals {
    fn add(&mut self, other: Self) -> Result<()> {
        check(self.jobs <= SAFE - other.jobs)?;
        if self.batches == 0 {
            *self = other;
            return Ok(());
        }
        self.batches += other.batches;
        self.jobs += other.jobs;
        self.distinct += other.distinct;
        if let (Some(a), Some(b)) = (&mut self.cuts, other.cuts) {
            for (x, y) in a.iter_mut().zip(b) {
                x.jobs += y.jobs;
                x.distinct += y.distinct;
                x.touch += y.touch;
                x.rows += y.rows;
            }
        } else {
            self.cuts = None;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Load {
    pub(crate) phase: Phase,
    pub(crate) rows: usize,
    pub(crate) weight: f64,
    totals: Totals,
}

impl Load {
    pub(crate) fn jobs_and_reads(&self) -> (f64, f64) {
        let n = self.totals.batches as f64;
        (self.totals.jobs as f64 / n, self.totals.distinct as f64 / n)
    }
}

pub(crate) fn workloads(
    model: Family,
    profiles: &[Profile],
    digest: [u8; 32],
    min: u64,
) -> Result<Vec<Vec<Load>>> {
    check((1..=SAFE).contains(&min))?;
    let mut runs = BTreeSet::new();
    let mut buckets = BTreeMap::<(usize, Shape), Totals>::new();
    for p in profiles {
        check(
            p.model == model
                && p.digest == digest
                && p.complete
                && p.dropped_batches == 0
                && runs.insert(p.run_id),
        )?;
        let mut seen = BTreeSet::new();
        let mut widths = BTreeMap::new();
        for r in &p.records {
            let key = (r.block, r.shape);
            check(model.routed().contains(&r.block) && seen.insert(key))?;
            let t = r.totals()?;
            check(*widths.entry(r.shape).or_insert(t.batches) == t.batches)?;
            if r.shape.0 != Phase::Warmup {
                buckets.entry(key).or_default().add(t)?;
            }
        }
    }
    buckets.retain(|_, t| t.batches >= min);
    check(!buckets.is_empty())?;
    let mut mix = BTreeMap::<Shape, Totals>::new();
    for (&(_, shape), &t) in &buckets {
        mix.entry(shape)
            .or_default()
            .add(Totals { cuts: None, ..t })?;
    }
    // Every block receives the same phase/width mix. A missing observation
    // borrows that shape's mean job and reuse counts, never split statistics.
    Ok(model
        .routed()
        .iter()
        .map(|&block| {
            mix.iter()
                .map(|(&shape, base)| Load {
                    phase: shape.0,
                    rows: shape.1,
                    weight: base.batches as f64,
                    totals: *buckets.get(&(block, shape)).unwrap_or(base),
                })
                .collect()
        })
        .collect())
}

#[derive(Clone, Copy, Debug)]
pub struct Card {
    pub site: u32,
    pub id: u32,
    /// Effective decimal GB/s and trillions of operations/s, not peak specs.
    pub memory_gb_per_s: f64,
    pub compute_tops: f64,
    pub base_ms: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub enum Execution {
    /// Sum the two estimated branches for the blocking worker.
    Serial,
    /// Match the concurrent planner's max of branch estimates. Aggregate
    /// histograms cannot recover the mean of per-batch maxima or contention.
    Overlap,
}

#[derive(Clone, Copy, Debug)]
pub struct Link {
    /// Indices into the supplied card slice, always on the same site.
    pub from: usize,
    pub to: usize,
    pub bandwidth_gb_per_s: f64,
    pub latency_us: f64,
    /// None prices only an ordinary stage handoff.
    pub split: Option<Execution>,
}

#[derive(Debug, PartialEq)]
pub struct CardPrice {
    pub us: Vec<u32>,
    /// Before any base cost. Subtract from measured whole-layer milliseconds
    /// at a matching width when calibrating an unspecified base externally.
    pub reference_ms: BTreeMap<usize, f64>,
}

#[derive(Debug, PartialEq)]
pub struct LinkPrice {
    pub from: usize,
    pub to: usize,
    pub handoff_us: u32,
    /// Indexed by routed-group ordinal, then tiles moved minus one. Missing
    /// coverage yields None and must not be interpreted as zero cost.
    pub delta_us: Vec<Option<[i32; CUTS]>>,
}

#[derive(Debug, PartialEq)]
pub struct Prices {
    pub cards: Vec<CardPrice>,
    pub links: Vec<LinkPrice>,
}

fn mean(xs: &[Load], width: Option<usize>, f: impl Fn(&Load) -> f64) -> f64 {
    let (mut value, mut weight) = (0., 0.);
    for x in xs {
        if width.is_none() || width == Some(x.rows) {
            value += x.weight * f(x);
            weight += x.weight;
        }
    }
    value / weight
}

fn micros(ms: f64) -> Result<u32> {
    check(ms.is_finite() && ms >= 0.)?;
    let us = (ms * 1000.).round().max(1.);
    check(us <= f64::from(LIMIT_US))?;
    Ok(us as u32)
}

/// Price the elected MXFP4 worker implementation. An estimate includes all
/// evaluated jobs and assumes one read per distinct expert in each batch.
/// Direct HIP transfers reserve every slot regardless of observed hits.
pub fn price(
    model: Family,
    profiles: &[Profile],
    expected_digest: [u8; 32],
    min_batches: u64,
    cards: &[Card],
    links: &[Link],
) -> Result<Prices> {
    compile(
        model,
        profiles,
        expected_digest,
        min_batches,
        cards,
        links,
        false,
    )
}

/// Native pool v1 sends all row latents and choices, but only helper jobs
/// incur the remaining staging charge. Average jobs can be fractional.
pub(crate) fn pool_prices(
    model: Family,
    profiles: &[Profile],
    expected_digest: [u8; 32],
    min_batches: u64,
    cards: &[Card],
    links: &[Link],
) -> Result<Prices> {
    compile(
        model,
        profiles,
        expected_digest,
        min_batches,
        cards,
        links,
        true,
    )
}

fn compile(
    model: Family,
    profiles: &[Profile],
    expected_digest: [u8; 32],
    min_batches: u64,
    cards: &[Card],
    links: &[Link],
    pool: bool,
) -> Result<Prices> {
    let max_cards = match model {
        Family::Nano => 129 * 28,
        Family::Flash => 129,
    };
    check((2..=max_cards).contains(&cards.len()) && links.len() <= 512)?;
    let d = model.config();
    check(d.experts == EXPERTS && d.experts_used == K)?;
    let matrix = (d.latent * d.expert_width) as f64;
    let (bytes, ops) = (2. * matrix * 17. / 32., 4. * matrix);
    let execution = |c: &Card, distinct: f64, jobs: f64| {
        (bytes * distinct / (c.memory_gb_per_s * 1e6)).max(ops * jobs / (c.compute_tops * 1e9))
    };
    let whole = |c: &Card, x: &Load| {
        let t = &x.totals;
        execution(
            c,
            t.distinct as f64 / t.batches as f64,
            t.jobs as f64 / t.batches as f64,
        )
    };
    let positive = |v: f64| v > 0. && v <= 1e6;
    let loads = workloads(model, profiles, expected_digest, min_batches)?;
    let mut out = Prices {
        cards: vec![],
        links: vec![],
    };
    let mut ids = BTreeSet::new();
    for c in cards {
        let base = c.base_ms.unwrap_or(0.);
        check(
            ids.insert((c.site, c.id))
                && positive(c.memory_gb_per_s)
                && positive(c.compute_tops)
                && (base == 0. || positive(base)),
        )?;
        let us = loads
            .iter()
            .map(|xs| micros(base + mean(xs, None, |x| whole(c, x))))
            .collect::<Result<_>>()?;
        let mut reference_ms = BTreeMap::new();
        for x in &loads[0] {
            reference_ms.entry(x.rows).or_insert_with(|| {
                loads
                    .iter()
                    .map(|xs| mean(xs, Some(x.rows), |y| whole(c, y)))
                    .sum::<f64>()
                    / loads.len() as f64
            });
        }
        out.cards.push(CardPrice { us, reference_ms });
    }
    let mut pairs = BTreeSet::new();
    for l in links {
        check(
            l.from < cards.len()
                && l.to < cards.len()
                && l.from != l.to
                && cards[l.from].site == cards[l.to].site
                && pairs.insert((l.from, l.to))
                && positive(l.bandwidth_gb_per_s)
                && (l.latency_us == 0. || positive(l.latency_us)),
        )?;
        let copy = |n: usize| n as f64 / (l.bandwidth_gb_per_s * 1e6);
        let handoff_us = micros(
            l.latency_us / 1000.
                + mean(&loads[0], None, |x| {
                    copy(16 + 4 * x.rows * d.width * d.streams)
                }),
        )?;
        let mut delta_us = vec![None; loads.len()];
        if let Some(mode) = l.split {
            let (a, b) = (&cards[l.from], &cards[l.to]);
            for (group, xs) in loads.iter().enumerate() {
                if xs.iter().any(|x| x.totals.cuts.is_none()) {
                    continue;
                }
                let before = micros(mean(xs, None, |x| whole(a, x)))? as i32;
                let mut deltas = [0; CUTS];
                for (i, delta) in deltas.iter_mut().enumerate() {
                    let combined = mean(xs, None, |x| {
                        let t = &x.totals;
                        let n = t.batches as f64;
                        let cut = &t.cuts.as_ref().expect("all widths checked above")[i];
                        let (distinct, jobs) = (cut.distinct as f64 / n, cut.jobs as f64 / n);
                        let local = execution(
                            a,
                            t.distinct as f64 / n - distinct,
                            t.jobs as f64 / n - jobs,
                        );
                        let remote = execution(b, distinct, jobs);
                        // Pool v1 always submits both queues. The serial
                        // fence applies only to the legacy worker path.
                        let compute = match mode {
                            Execution::Serial if !pool => local + remote,
                            _ => local.max(remote),
                        };
                        let staging = if pool {
                            4. * ((x.rows * (d.latent + K)) as f64
                                + jobs * (2 + 3 * d.latent) as f64)
                        } else {
                            (4 * x.rows * (d.latent + K * (2 + 3 * d.latent))) as f64
                        };
                        compute
                            + staging / (l.bandwidth_gb_per_s * 1e6)
                            + (cut.touch as f64 / n) * l.latency_us / 1000.
                    });
                    *delta = micros(combined)? as i32 - before;
                    check((1..=LIMIT_US).contains(&(out.cards[l.from].us[group] as i32 + *delta)))?;
                }
                delta_us[group] = Some(deltas);
            }
        }
        out.links.push(LinkPrice {
            from: l.from,
            to: l.to,
            handoff_us,
            delta_us,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(model: Family) -> Profile {
        let mut rec = Record::new(3, Phase::Verify, 4).unwrap();
        let ids = [0, 1, 2, 3, 4, 256, 257, 258, 259, 260].repeat(4);
        for _ in 0..40 {
            rec.observe(&ids).unwrap();
        }
        Profile {
            model,
            digest: [0xaa; 32],
            run_id: [0xbb; 16],
            complete: true,
            dropped_batches: 0,
            records: vec![rec],
        }
    }

    const CARD: Card = Card {
        site: 1,
        id: 0,
        memory_gb_per_s: 500.,
        compute_tops: 50.,
        base_ms: None,
    };
    const CARDS: [Card; 2] = [CARD, Card { id: 1, ..CARD }];
    const LINK: Link = Link {
        from: 0,
        to: 1,
        bandwidth_gb_per_s: 32.,
        latency_us: 20.,
        split: Some(Execution::Overlap),
    };

    #[test]
    fn matches_js_compiler_for_both_geometries_all_cuts_and_staging_misses() {
        // Synthetic four-row fixture from test/resident-planner.test.mjs.
        // Goldens produced independently with compileResidentPlan.
        for (model, base, handoff, miss, hit, bytes) in [
            (Family::Nano, 67, 25, 12, -2, 95312),
            (Family::Flash, 234, 28, 24, -73, 190544),
        ] {
            let p = sample(model);
            let links = [
                LINK,
                Link {
                    from: 1,
                    to: 0,
                    latency_us: 0.,
                    bandwidth_gb_per_s: 0.004,
                    ..LINK
                },
            ];
            let result =
                price(model, &[p], [0xaa; 32], DEFAULT_MIN_BATCHES, &CARDS, &links).unwrap();
            assert_eq!(result.cards[0].us, vec![base; model.routed().len()]);
            assert_eq!(result.links[0].handoff_us, handoff);
            let expected = std::array::from_fn(|i| if i < 7 { miss } else { hit });
            assert_eq!(result.links[0].delta_us[0], Some(expected));
            assert_eq!(result.links[1].delta_us[0].unwrap()[0], bytes);
            assert!(result.links[0].delta_us[1..].iter().all(Option::is_none));
        }
    }

    #[test]
    fn pool_staging_tracks_helper_hits_while_hip_reserves_full_rows() {
        for model in [Family::Nano, Family::Flash] {
            let profiles = [sample(model)];
            let latent = model.config().latent as i32;
            let links = [Link {
                bandwidth_gb_per_s: 0.004,
                latency_us: 0.,
                ..LINK
            }];
            let direct = price(model, &profiles, profiles[0].digest, 1, &CARDS, &links).unwrap();
            let mixed =
                pool_prices(model, &profiles, profiles[0].digest, 1, &CARDS, &links).unwrap();
            let a = direct.links[0].delta_us[0].unwrap();
            let b = mixed.links[0].delta_us[0].unwrap();
            // Four rows, 1 us per 4 bytes. Cut 32 misses, cut 256 hits 5 jobs per row.
            assert_eq!(b[0], 4 * (latent + 10));
            assert_eq!(a[7] - b[7], 4 * (5 * (2 + 3 * latent) - 10));
        }
    }

    #[test]
    fn flash_pool_overlaps_even_when_legacy_execution_is_serial() {
        let profiles = [sample(Family::Flash)];
        let serial = [Link {
            split: Some(Execution::Serial),
            ..LINK
        }];
        let quote = |links: &[Link]| {
            pool_prices(
                Family::Flash,
                &profiles,
                profiles[0].digest,
                1,
                &CARDS,
                links,
            )
            .unwrap()
        };
        let pool = quote(&serial);
        assert_eq!(pool, quote(&[LINK]));
        let legacy = price(
            Family::Flash,
            &profiles,
            profiles[0].digest,
            1,
            &CARDS,
            &serial,
        )
        .unwrap();
        // The 256-expert cut sends five jobs per row to a matching card.
        let delta = pool.links[0].delta_us[0].unwrap()[7];
        assert!(delta < 0);
        assert!(legacy.links[0].delta_us[0].unwrap()[7] > 0);
    }

    #[test]
    fn sequential_execution_sums_branches_and_charges_directed_latency_only_on_hits() {
        let p = sample(Family::Flash);
        let quote = |split, latency_us| {
            price(
                p.model,
                std::slice::from_ref(&p),
                p.digest,
                1,
                &CARDS,
                &[Link {
                    split,
                    latency_us,
                    ..LINK
                }],
            )
            .unwrap()
            .links[0]
                .delta_us[0]
        };
        let serial = quote(Some(Execution::Serial), 20.).unwrap();
        let concurrent = quote(Some(Execution::Overlap), 20.).unwrap();
        assert_eq!(serial[0], concurrent[0]);
        assert!(serial[7] > 0 && concurrent[7] < 0);
        assert_eq!(
            quote(Some(Execution::Serial), 1000.).unwrap()[7] - serial[7],
            980
        );
        assert_eq!(quote(None, 20.), None);
    }

    #[test]
    fn retain_width_and_phase_across_runs_and_withhold_partial_histograms() {
        let mut a = sample(Family::Nano);
        let mut b = a.clone();
        b.run_id[0] = 3;
        let row: Vec<u32> = (0..10).collect();
        for (phase, rows) in [(Phase::Warmup, 8), (Phase::Prefill, 2), (Phase::Verify, 1)] {
            let mut rec = Record::new(3, phase, rows).unwrap();
            rec.observe(&row.repeat(rows)).unwrap();
            a.records.push(rec);
        }
        b.records[0].counts.histograms = None;
        let run = |profiles: &[Profile], min| {
            price(Family::Nano, profiles, [0xaa; 32], min, &CARDS, &[LINK]).unwrap()
        };
        let all = run(&[a.clone(), b.clone()], 1);
        assert_eq!(
            all.cards[0]
                .reference_ms
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            [1, 2, 4]
        );
        assert!(all.links[0].delta_us[0].is_none());
        assert_eq!(all, run(&[b.clone(), a.clone()], 1));
        let merged = run(&[a, b], 80);
        assert_eq!(
            merged.cards[0]
                .reference_ms
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            [4]
        );
    }

    #[test]
    fn reject_stale_inconsistent_and_ambiguous_inputs() {
        let p = sample(Family::Flash);
        let run = |profiles: &[Profile], cards: &[Card], links: &[Link]| {
            price(Family::Flash, profiles, [0xaa; 32], 1, cards, links)
        };
        let one = std::slice::from_ref(&p);
        assert!(run(&[p.clone(), p.clone()], &CARDS, &[LINK]).is_err());
        assert!(run(one, &[CARD, CARD], &[LINK]).is_err());
        assert!(run(one, &[CARD, Card { site: 2, ..CARD }], &[LINK]).is_err());
        assert!(run(one, &CARDS, &[LINK, LINK]).is_err());
        assert!(run(
            one,
            &CARDS,
            &[Link {
                latency_us: f64::NAN,
                ..LINK
            }]
        )
        .is_err());
        for mutate in [
            (|s: &mut Profile| s.digest[0] = 0) as fn(&mut Profile),
            |s| s.complete = false,
            |s| s.model = Family::Nano,
            |s| s.dropped_batches = 1,
            |s| s.records[0].block = 10,
            |s| s.records[0].counts.activations[0] = u64::MAX,
            |s| s.records[0].counts.histograms.as_mut().unwrap().batch_min[0] -= 1,
            |s| {
                s.records[0].counts.helper = Some(ObservedSplit {
                    first_expert: 256,
                    selections: 800,
                    batches: 40,
                    rows: 159,
                })
            },
        ] {
            let mut wrong = p.clone();
            mutate(&mut wrong);
            assert!(run(&[wrong], &CARDS, &[LINK]).is_err());
        }
    }

    #[test]
    fn atomic_batch_ingest_and_observed_helper_validation() {
        let mut r = Record::new(49, Phase::Verify, 1).unwrap();
        assert!(r.observe(&[1; 10]).is_err());
        assert!(r.observe(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 512]).is_err());
        assert_eq!(r.counts().batches, 0);
        r.observe(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 511]).unwrap();
        let mut c = r.counts().clone();
        c.helper = Some(ObservedSplit {
            first_expert: 480,
            selections: 1,
            batches: 1,
            rows: 1,
        });
        assert!(Record::from_counts(49, Phase::Verify, 1, c).is_ok());
    }
}
