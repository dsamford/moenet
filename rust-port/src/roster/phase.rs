//! Coordinator-local phase history from 93f0dea. Consume median service
//! measurements from complete, aligned requests. The caller validates the
//! report and supplies the larger of worker and GPU time for shared handoffs.
//! No raw activation, expert or network measurements enter this estimator.
use super::{CardId, Pci};
use crate::{admission, binding::Worker, hierarchy::Cost, Family};
use std::collections::{BTreeMap, BTreeSet};

pub(super) const MAX_US: u32 = 600_000_000;

/// A resident Nano worker can switch draft policies without reloading.
/// Keep separate histories even for policies using equal verification widths.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Draft<'a> {
    mode: &'a str,
    policy: &'a str,
    context_log2: u32,
}

impl<'a> Draft<'a> {
    pub fn new(mode: &'a str, policy: Option<&'a str>, tokens: usize) -> Self {
        Self {
            mode,
            policy: policy.unwrap_or(mode),
            context_log2: usize::BITS - tokens.saturating_sub(1).leading_zeros(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Scope<'a> {
    pub model: Family,
    pub digest: [u8; 32],
    pub profile: &'a str,
    pub rows: u8,
    /// Zero denotes a variable-width verification workload.
    pub verify_rows: u8,
    pub draft: Option<Draft<'a>>,
}

/// Remote cards never need to send physical addresses. When stable marks
/// are unavailable use a fresh per-connection mark for each ordinal.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Binding {
    Local(Pci),
    Remote([u8; 32]),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Device<'a> {
    pub id: CardId,
    pub binding: Binding,
    pub worker: Worker<'a>,
    pub binary_digest: [u8; 32],
    pub driver: &'a str,
}

#[derive(Clone, Copy)]
pub struct Point {
    pub rows: u8,
    pub batches: u32,
    pub service_us: u32,
}

pub struct Sample<'a> {
    pub device: Device<'a>,
    pub layers: u8,
    /// Both a split owner and its helpers are exposed to other work.
    pub exposed: bool,
    pub prompt: Option<Point>,
    pub generation: &'a [Point],
}

#[derive(Clone, Copy, Default)]
struct Rate {
    layer: u32,
    tail: u32,
}

#[derive(Clone, Copy)]
struct Confirmed {
    layer: u32,
    // Distinguish full-return reports from measured zero-cost head work.
    tail: Option<u32>,
}

#[derive(Clone, Copy, Default)]
struct History {
    prior: Option<(bool, Rate)>,
    confirmed: Option<Confirmed>,
    plain: Option<u32>,
}

impl History {
    fn update(&mut self, layers: u8, tail: bool, next: Rate) {
        if let Some((prev_tail, prev)) = self.prior {
            if tail == prev_tail
                && admission::phase_agrees(prev.layer, next.layer, prev.tail, next.tail, layers)
            {
                let layer = (prev.layer + next.layer).div_ceil(2);
                if !tail {
                    self.plain = Some(layer);
                }
                self.confirmed = Some(Confirmed {
                    layer,
                    tail: admission::confirm_terminal(
                        self.confirmed.and_then(|p| p.tail),
                        tail,
                        prev.tail,
                        next.tail,
                    ),
                });
            }
        }
        self.prior = Some((tail, next));
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Phase {
    Prompt,
    Generation(u8),
}

/// One fixed connection roster. At most 18 entries per card, including
/// a separate aggregate for adaptive verification. Discard on reconnect.
pub struct PhaseHistory<'a> {
    scope: Scope<'a>,
    devices: Vec<Device<'a>>,
    recent: BTreeMap<(usize, Phase), History>,
    last: Option<u64>,
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    (values[values.len() / 2] + values[(values.len() - 1) / 2]) / 2.
}

fn peers(a: Device<'_>, b: Device<'_>) -> bool {
    a.id.0 == b.id.0
        && a.worker.backend == b.worker.backend
        && a.worker.arch == b.worker.arch
        && a.worker.path == b.worker.path
        && !a.worker.arch.is_empty()
}

impl<'a> PhaseHistory<'a> {
    pub fn new(scope: Scope<'a>, devices: &[Device<'a>]) -> Option<Self> {
        let mut ids = BTreeSet::new();
        let mut physical = BTreeSet::new();
        if devices.is_empty()
            || devices.len() > scope.model.routed().len()
            || !matches!(scope.rows, 8 | 16)
            || scope.verify_rows > 16
            || scope.draft.is_some() != (scope.model == Family::Nano)
            || !matches!(
                (scope.model, scope.profile),
                (Family::Flash, "flash-mxfp4") | (Family::Nano, "mxfp4" | "mxfp4-q8" | "iq2")
            )
            || devices
                .iter()
                .any(|d| !ids.insert(d.id) || !physical.insert((d.id.0, d.binding)))
        {
            return None;
        }
        Some(Self {
            scope,
            devices: devices.to_vec(),
            recent: BTreeMap::new(),
            last: None,
        })
    }

    /// The report's sequence must advance. Reject mismatched or malformed
    /// requests atomically so no card can confirm itself from a repeated row.
    pub fn record(
        &mut self,
        scope: Scope<'_>,
        sequence: u64,
        head: bool,
        samples: &[Sample<'_>],
    ) -> bool {
        if scope != self.scope
            || self.last.is_some_and(|last| sequence <= last)
            || samples.len() != self.devices.len()
            || samples.iter().map(|s| usize::from(s.layers)).sum::<usize>()
                != scope.model.routed().len()
        {
            return false;
        }
        let mut points = BTreeMap::new();
        for (i, s) in samples.iter().enumerate() {
            if s.device != self.devices[i]
                || s.layers == 0
                || s.prompt.is_some_and(|p| p.rows != scope.rows)
            {
                return false;
            }
            if s.exposed {
                continue;
            }
            for (phase, p) in s
                .prompt
                .map(|p| (Phase::Prompt, p))
                .into_iter()
                .chain(s.generation.iter().map(|&p| (Phase::Generation(p.rows), p)))
            {
                if !(1..=16).contains(&p.rows)
                    || !(1..=MAX_US).contains(&p.service_us)
                    || p.batches == 0
                    || points.insert((i, phase), p).is_some()
                {
                    return false;
                }
            }
        }
        let mut updates = vec![];
        for (i, s) in samples.iter().enumerate() {
            let tail = head && i + 1 == samples.len();
            let mut weighted = [0u128; 3];
            for (&(_, phase), p) in points.range((i, Phase::Prompt)..=(i, Phase::Generation(16))) {
                let raw = p.service_us as f64 / f64::from(s.layers);
                // Isolate fixed terminal work using the same card without a
                // tail or two comparable non-coordinator, unsplit controls.
                let layer = if tail {
                    let plain = self.recent.get(&(i, phase)).and_then(|h| h.plain);
                    let baseline = if let Some(v) = plain {
                        f64::from(v)
                    } else {
                        let controls = samples
                            .iter()
                            .enumerate()
                            .take(i)
                            .skip(1)
                            .filter(|(_, other)| peers(s.device, other.device))
                            .filter_map(|(k, other)| {
                                points
                                    .get(&(k, phase))
                                    .map(|c| f64::from(c.service_us) / f64::from(other.layers))
                            })
                            .collect::<Vec<_>>();
                        if controls.len() < 2 {
                            continue;
                        }
                        median(controls)
                    };
                    raw.min(baseline)
                } else {
                    raw
                };
                let rate = Rate {
                    layer: layer.round() as u32,
                    tail: (f64::from(p.service_us) - layer * f64::from(s.layers)).round() as u32,
                };
                if rate.layer == 0 || rate.layer + rate.tail > MAX_US {
                    continue;
                }
                if scope.verify_rows == 0 && matches!(phase, Phase::Generation(_)) {
                    let n = u128::from(p.batches);
                    weighted[0] += n;
                    weighted[1] += n * u128::from(rate.layer);
                    weighted[2] += n * u128::from(rate.tail);
                }
                if p.batches >= 8 {
                    updates.push((i, phase, tail, rate));
                }
            }
            let [n, l, t] = weighted;
            if n >= 8 {
                let avg = |x: u128| ((x + n / 2) / n) as u32;
                updates.push((
                    i,
                    Phase::Generation(0),
                    tail,
                    Rate {
                        layer: avg(l),
                        tail: avg(t),
                    },
                ));
            }
        }
        for (i, phase, tail, rate) in updates {
            self.recent
                .entry((i, phase))
                .or_default()
                .update(samples[i].layers, tail, rate);
        }
        self.last = Some(sequence);
        true
    }

    pub(super) fn matches(&self, scope: Scope<'_>, devices: &[Device<'_>]) -> bool {
        self.scope == scope && self.devices == devices
    }

    /// Return costs in roster order for the normal topology estimator.
    /// With zero-width entries the terminal card can change. Transfer a
    /// measured fixed charge to that card, preferring same-site peers.
    pub fn costs(
        &self,
        scope: Scope<'_>,
        devices: &[Device<'_>],
        layers: &[u8],
        head: bool,
    ) -> Option<Vec<Cost>> {
        self.costs_with_prompt(scope, devices, layers, head, None)
    }

    // Negotiated workers may execute different groups for the same prompt.
    // Replace only their prompt prices. Verification history is independent.
    pub(super) fn costs_with_prompt(
        &self,
        scope: Scope<'_>,
        devices: &[Device<'_>],
        layers: &[u8],
        head: bool,
        prompt_ms: Option<&[f64]>,
    ) -> Option<Vec<Cost>> {
        if !self.matches(scope, devices)
            || layers.len() != devices.len()
            || layers.iter().map(|&x| usize::from(x)).sum::<usize>() != scope.model.routed().len()
        {
            return None;
        }
        let last = layers.iter().rposition(|&n| n != 0)?;
        let cost = |i: usize, phase| {
            let rate = self.recent.get(&(i, phase))?.confirmed?;
            let tail = if !head || i != last {
                0
            } else if let Some(measured) = rate.tail {
                measured
            } else {
                let mut local = vec![];
                let mut ratios = vec![];
                for (k, &d) in devices.iter().enumerate() {
                    let r = self.recent.get(&(k, phase))?.confirmed?;
                    if let Some(measured) = r.tail {
                        if peers(devices[i], d) {
                            local.push(f64::from(measured));
                        }
                        ratios.push(f64::from(measured) / f64::from(r.layer));
                    }
                }
                if !local.is_empty() {
                    median(local).round() as u32
                } else if ratios.is_empty() {
                    // Both phases must have observed terminal work (#65).
                    return None;
                } else {
                    (f64::from(rate.layer) * median(ratios)).round() as u32
                }
            };
            if rate.layer.checked_add(tail)? > MAX_US {
                return None;
            }
            Some((f64::from(rate.layer) * f64::from(layers[i]) + f64::from(tail)) / 1000.)
        };
        (0..devices.len())
            .map(|i| {
                let prefill_ms = match prompt_ms {
                    Some(prices) => *prices.get(i)?,
                    None => cost(i, Phase::Prompt)?,
                };
                Some(Cost {
                    decode_ms: cost(i, Phase::Generation(scope.verify_rows))?,
                    prefill_ms,
                    service_ms: prefill_ms,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{binding::Backend, placement::Kernel};

    fn devices(n: usize) -> Vec<Device<'static>> {
        (0..n)
            .map(|i| Device {
                id: (u32::from(i > 0), i as u32),
                binding: if i == 0 {
                    Binding::Local(Pci::parse("0000:00:00.0").unwrap())
                } else {
                    Binding::Remote([i as u8; 32])
                },
                binary_digest: [1; 32],
                driver: "fixture",
                worker: Worker {
                    backend: if i == 0 { Backend::Cuda } else { Backend::Hip },
                    arch: "fixture",
                    path: Kernel::Matrix,
                    int8: true,
                    expert_pool_v1: true,
                    nano_split_v1: true,
                    flash_ipc: true,
                },
            })
            .collect()
    }
    fn nano() -> Scope<'static> {
        Scope {
            model: Family::Nano,
            digest: [9; 32],
            profile: "mxfp4",
            rows: 16,
            verify_rows: 5,
            draft: Some(Draft::new("adaptive", Some("fixed-4"), 16384)),
        }
    }

    #[test]
    fn nano_two_confirmations_predict_three_held_out_stage_costs() {
        // Integer microseconds from 93f0dea test/fixtures/nano-phase-replay.json.
        let trials = [
            (
                [5, 5, 6, 6, 6],
                [4941, 8139, 8503, 8557, 9566],
                [3372, 5017, 5766, 5521, 6691],
            ),
            (
                [5, 5, 6, 6, 6],
                [4776, 7633, 8485, 8601, 8925],
                [3557, 4894, 5951, 5760, 6660],
            ),
            (
                [5, 5, 6, 6, 6],
                [5513, 7543, 8479, 8696, 9413],
                [3522, 5072, 5785, 5634, 6617],
            ),
            (
                [7, 5, 6, 5, 5],
                [7255, 7745, 8851, 8575, 8139],
                [4369, 4922, 5346, 5185, 5681],
            ),
            (
                [7, 5, 6, 5, 5],
                [7564, 7389, 8465, 8494, 7976],
                [4728, 4947, 5458, 5265, 5735],
            ),
        ];
        let d = devices(5);
        let scope = nano();
        let mut h = PhaseHistory::new(scope, &d).unwrap();
        for (seq, (cut, p, g)) in trials.iter().take(2).enumerate() {
            let generation = g.map(|v| {
                [Point {
                    rows: 5,
                    batches: 80,
                    service_us: v,
                }]
            });
            let report = d
                .iter()
                .enumerate()
                .map(|(i, &device)| Sample {
                    device,
                    layers: cut[i],
                    exposed: false,
                    prompt: Some(Point {
                        rows: 16,
                        batches: 1024,
                        service_us: p[i],
                    }),
                    generation: &generation[i],
                })
                .collect::<Vec<_>>();
            assert!(h.record(scope, seq as u64, true, &report));
            assert!(!h.record(scope, seq as u64, true, &report));
            assert_eq!(h.costs(scope, &d, cut, true).is_some(), seq == 1);
        }
        let (mut prompt, mut generation, mut single, mut tail, mut no_tail) = (0., 0., 0., 0., 0.);
        for (cut, p, g) in &trials[2..] {
            let costs = h.costs(scope, &d, cut, true).unwrap();
            for (i, c) in costs.iter().enumerate() {
                prompt += (c.prefill_ms - p[i] as f64 / 1000.).abs();
                generation += (c.decode_ms - g[i] as f64 / 1000.).abs();
                single += (c.prefill_ms - g[i] as f64 / 1000.).abs();
            }
            let end = g[4] as f64 / 1000.;
            tail += (costs[4].decode_ms - end).abs();
            no_tail += (h.costs(scope, &d, cut, false).unwrap()[4].decode_ms - end).abs();
        }
        println!("Nano replay mean absolute stage error in ms, prefill {:.4}, generation {:.4}, single-rate {:.4}, terminal {:.4}, without tail {:.4}",prompt/15.,generation/15.,single/15.,tail/3.,no_tail/3.);
        assert!(
            generation / 15. < 0.4 && prompt / 15. < 0.6 && generation < single && tail < no_tail
        );
        let mut replacement = d.clone();
        replacement[3].binary_digest = [2; 32];
        assert!(h.costs(scope, &replacement, &trials[0].0, true).is_none());
        replacement = d.clone();
        replacement[1].driver = "different";
        assert!(h.costs(scope, &replacement, &trials[0].0, true).is_none());
        replacement = d.clone();
        replacement[1].binding = d[2].binding;
        replacement[2].binding = d[1].binding;
        assert!(h.costs(scope, &replacement, &trials[0].0, true).is_none());
        for (policy, tokens) in [("fixed-4", 16385), ("cost", 16384)] {
            let changed = Scope {
                draft: Some(Draft::new("adaptive", Some(policy), tokens)),
                ..scope
            };
            assert!(h.costs(changed, &d, &trials[0].0, true).is_none());
        }
        assert!(h
            .costs(
                Scope {
                    verify_rows: 4,
                    ..scope
                },
                &d,
                &trials[0].0,
                true
            )
            .is_none());
    }

    #[test]
    fn flash_replay_separates_terminal_work_and_rejects_partial_rosters() {
        // First device is a synthetic prefix. Six archived helper-free
        // stage medians are from 93f0dea test/fixtures/automatic-lab.json.
        let scope = Scope {
            model: Family::Flash,
            digest: [2; 32],
            rows: 8,
            verify_rows: 4,
            profile: "flash-mxfp4",
            draft: None,
        };
        let cut = [12, 4, 4, 4, 4, 4, 4];
        let d = devices(7);
        let p = [1000, 11619, 12240, 12184, 12556, 11583, 13046];
        let generation = [1000, 8121, 8771, 8544, 9057, 8578, 10212].map(|v| {
            [Point {
                rows: 4,
                batches: 8,
                service_us: v,
            }]
        });
        let mut report = d
            .iter()
            .enumerate()
            .map(|(i, &device)| Sample {
                device,
                layers: cut[i],
                exposed: false,
                prompt: Some(Point {
                    rows: 8,
                    batches: 8,
                    service_us: p[i],
                }),
                generation: &generation[i],
            })
            .collect::<Vec<_>>();
        let mut h = PhaseHistory::new(scope, &d).unwrap();
        report[1].exposed = true;
        assert!(h.record(scope, 1, true, &report));
        assert!(h.record(scope, 2, true, &report));
        assert!(h.costs(scope, &d, &cut, true).is_none());
        report[1].exposed = false;
        let mut h = PhaseHistory::new(scope, &d).unwrap();
        assert!(h.record(scope, 1, true, &report));
        assert!(h.record(scope, 2, true, &report));
        let a = h.costs(scope, &d, &cut, true).unwrap();
        let b = h.costs(scope, &d, &cut, false).unwrap();
        assert!((a[6].prefill_ms - b[6].prefill_ms - 0.862).abs() < 1e-10);
        assert!((a[6].decode_ms - b[6].decode_ms - 1.634).abs() < 1e-10);
        let shifted = [12, 4, 4, 4, 4, 8, 0];
        let alt = h.costs(scope, &d, &shifted, true).unwrap();
        assert!((alt[5].decode_ms - 2. * b[5].decode_ms - 1.634).abs() < 1e-10);
    }

    #[test]
    fn head_needs_observations_in_both_phases_including_measured_zero() {
        for mode in ["adaptive", "fixed", "ahead"] {
            assert!(Draft::new(mode, None, 8192) == Draft::new(mode, Some(mode), 8192));
        }
        let scope = nano();
        let d = devices(1);
        let mut h = PhaseHistory::new(scope, &d).unwrap();
        let full = Point {
            rows: 5,
            batches: 8,
            service_us: 28000,
        };
        let head = Point {
            service_us: 29000,
            ..full
        };
        let report = |batches, generation| Sample {
            device: d[0],
            layers: 28,
            exposed: false,
            prompt: Some(Point {
                rows: 16,
                batches,
                service_us: 56000,
            }),
            generation,
        };
        let plain = [full];
        let with_head = [head];
        for seq in 1..=2 {
            assert!(h.record(scope, seq, false, &[report(32, &plain)]));
        }
        assert!(h.costs(scope, &d, &[28], false).is_some());
        assert!(h.costs(scope, &d, &[28], true).is_none());
        for seq in 3..=4 {
            assert!(h.record(scope, seq, true, &[report(2, &with_head)]));
        }
        assert!(h.costs(scope, &d, &[28], true).is_none());
        for seq in 5..=6 {
            assert!(h.record(scope, seq, true, &[report(32, &with_head)]));
        }
        for seq in 7..=8 {
            assert!(h.record(scope, seq, false, &[report(32, &plain)]));
        }
        let result = h.costs(scope, &d, &[28], true).unwrap();
        assert_eq!(result[0].decode_ms, 29.);
        assert_eq!(result[0].prefill_ms, 56.);
        assert_eq!(
            admission::confirm_terminal(None, true, u32::MAX, u32::MAX),
            Some(u32::MAX)
        );
    }

    #[test]
    fn adaptive_verification_uses_batch_weights_and_rejects_duplicate_widths() {
        let scope = Scope {
            verify_rows: 0,
            ..nano()
        };
        let d = devices(1);
        let mut h = PhaseHistory::new(scope, &d).unwrap();
        let a = Point {
            rows: 1,
            batches: 3,
            service_us: 28000,
        };
        let b = Point {
            rows: 4,
            batches: 9,
            service_us: 56000,
        };
        let mut s = Sample {
            device: d[0],
            layers: 28,
            exposed: false,
            prompt: Some(Point {
                rows: 16,
                batches: 32,
                service_us: 84000,
            }),
            generation: &[a, a],
        };
        assert!(!h.record(scope, 1, false, std::slice::from_ref(&s)));
        let widths = [a, b];
        s.generation = &widths;
        for seq in 1..=2 {
            assert!(h.record(scope, seq, false, std::slice::from_ref(&s)));
        }
        let costs = h.costs(scope, &d, &[28], false).unwrap();
        assert_eq!(costs[0].decode_ms, 49.);
        assert_eq!(costs[0].prefill_ms, 84.);
        assert!(admission::phase_agrees(90, 100, 0, 0, 36));
        assert!(!admission::phase_agrees(89, 100, 0, 0, 36));
        assert!(!admission::phase_agrees(100, 100, 0, 1000, 36));
        assert!(!admission::phase_agrees(u32::MAX, 100, 0, 0, 36));
    }
}
