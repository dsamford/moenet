//! Resident MXFP4 suffix selection for an ordered, fixed whole-layer layout.
//! Match local HIP pairs or opt into mixed-vendor pools. Stage assignment, initial VRAM
//! estimates, WAN costs, and confirmation of actual device allocations belong
//! to the caller. A proposed plan never authorizes a launch.
use crate::pricing::{self, Card, Execution, Link, Prices, Profile};
use crate::{
    binding::{self, Path},
    Family, Pool, Result,
};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

pub const IPC_BYTES: u64 = 16 << 20;
pub const MARGIN_BYTES: u64 = 512 << 20;
const TILE: u32 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Matrix,
    Dot,
    DotWave,
    Baseline,
}

/// Evidence supplied by the local host for the active HIP INT8 path.
/// Nano requires the v1 capability and operator-enabled concurrent path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HipInt8 {
    pub ordinal: u16,
    pub architecture: String,
    pub kernel: Kernel,
    pub nano_overlap_v1: bool,
    pub flash_ipc: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub site: u32,
    pub id: u32,
    /// Canonical PCI domain:bus:device.function packed into 32 bits.
    pub pci: Option<u32>,
    /// Other backends, unknown capabilities and other math paths stay whole.
    pub hip: Option<HipInt8>,
}

#[derive(Clone, Debug)]
pub struct Stage {
    pub device: Device,
    /// Number of contiguous routed groups on this device, in pipeline order.
    pub groups: usize,
    pub budget_bytes: u64,
    /// Full pre-split usage including both expert projections and scratch.
    pub whole_bytes: u64,
    /// Nano reloads may already have deducted this margin from budget_bytes.
    pub withheld_margin_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Allocation {
    pub device: Device,
    pub groups: usize,
    pub estimated_bytes: u64,
    pub ipc_bytes: u64,
    /// Includes the incoming priced local stage handoff, if present.
    pub service_us: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Suffix {
    /// Indices into the active ordered stages, not the pricing inventory.
    pub owner: usize,
    pub helper: usize,
    /// One-based routed layer and its zero-based native block ID.
    pub layer: usize,
    pub block: usize,
    pub first_expert: u32,
    pub bytes: u64,
    pub delta_us: i32,
}

#[derive(Debug)]
pub struct Plan {
    model: Family,
    digest: [u8; 32],
    allocations: Vec<Allocation>,
    suffixes: Vec<Suffix>,
    paths: BTreeMap<usize, Path>,
    evidence: BTreeMap<usize, (binding::Backend, Kernel, String, u16)>,
}

impl Plan {
    /// Selected execution path keyed by native block, absent for an unsplit bank.
    pub fn path(&self, block: usize) -> Option<Path> {
        self.paths.get(&block).copied()
    }

    pub fn allocations(&self) -> &[Allocation] {
        &self.allocations
    }

    pub fn suffixes(&self) -> &[Suffix] {
        &self.suffixes
    }

    /// Materialize only the split CPU pools, keyed by native block.
    pub fn pools(&self) -> Result<BTreeMap<usize, Pool>> {
        self.suffixes
            .iter()
            .map(|s| Ok((s.block, Pool::suffix(512 - s.first_expert)?)))
            .collect()
    }
}

#[derive(Clone, Copy)]
pub enum Prior<'a> {
    Fresh,
    /// Prefer a matching incumbent on exact cost ties.
    Prefer(&'a Plan),
    /// Revalidate every existing split and forbid new splits.
    Retain(&'a Plan),
}

/// Prices bound to a model and ordered inventory. Compile once, then
/// compare subsets without re-reading or re-aggregating demand snapshots.
pub struct Catalog {
    model: Family,
    digest: [u8; 32],
    index: BTreeMap<(u32, u32), usize>,
    prices: Prices,
    pool_prices: Option<Prices>,
    bindings: Option<Vec<Device>>,
}

#[derive(Default)]
struct Seen {
    ids: BTreeSet<(u32, u32)>,
    buses: BTreeSet<(u32, u32)>,
    ordinals: BTreeSet<(u32, u16)>,
}

impl Seen {
    fn insert(&mut self, d: &Device) -> Result<()> {
        if !self.ids.insert((d.site, d.id))
            || d.pci.is_some_and(|p| !self.buses.insert((d.site, p)))
            || d.hip
                .as_ref()
                .is_some_and(|h| !self.ordinals.insert((d.site, h.ordinal)))
        {
            return Err("duplicate logical or physical stage device".into());
        }
        Ok(())
    }
}

impl Catalog {
    pub fn new(
        model: Family,
        profiles: &[Profile],
        expected_digest: [u8; 32],
        min_batches: u64,
        cards: &[Card],
        links: &[Link],
    ) -> Result<Self> {
        let mut prices =
            pricing::price(model, profiles, expected_digest, min_batches, cards, links)?;
        // Serial Nano price comparisons remain diagnostic only.
        if model == Family::Nano {
            for (cost, link) in prices.links.iter_mut().zip(links) {
                if !matches!(link.split, Some(Execution::Overlap)) {
                    cost.delta_us.fill(None);
                }
            }
        }
        let index = cards
            .iter()
            .enumerate()
            .map(|(i, c)| ((c.site, c.id), i))
            .collect();
        Ok(Self {
            model,
            digest: expected_digest,
            index,
            prices,
            pool_prices: None,
            bindings: None,
        })
    }

    /// Compile both staging models. Pool links charge expanded transfers
    /// only for helper jobs. Legacy HIP still stages all jobs on a miss.
    pub fn new_mixed(
        model: Family,
        profiles: &[Profile],
        expected_digest: [u8; 32],
        min_batches: u64,
        cards: &[Card],
        links: &[Link],
    ) -> Result<Self> {
        // An enabled mixed link can use either the pool or the legacy worker.
        // Legacy Flash waits for both branches in series. Nano requires
        // overlap capabilities at both endpoints before it can be selected.
        let mut legacy = links.to_vec();
        for link in &mut legacy {
            link.split = link.split.map(|_| match model {
                Family::Nano => Execution::Overlap,
                Family::Flash => Execution::Serial,
            });
        }
        let mut catalog = Self::new(
            model,
            profiles,
            expected_digest,
            min_batches,
            cards,
            &legacy,
        )?;
        catalog.pool_prices = Some(pricing::pool_prices(
            model,
            profiles,
            expected_digest,
            min_batches,
            cards,
            links,
        )?);
        Ok(catalog)
    }

    /// Pin local calibration evidence in the original pricing order. Without
    /// this step, rates are keyed only by logical (site, device) identity.
    pub fn bind(mut self, devices: &[Device]) -> Result<Self> {
        if self.bindings.is_some() || devices.len() != self.index.len() {
            return Err("expected one complete calibration roster".into());
        }
        let mut seen = Seen::default();
        for (i, d) in devices.iter().enumerate() {
            seen.insert(d)?;
            if self.index.get(&(d.site, d.id)) != Some(&i) || d.pci.is_none() {
                return Err("mismatched or incomplete calibration binding".into());
            }
        }
        self.bindings = Some(devices.to_vec());
        Ok(self)
    }

    /// None means no admissible priced candidate. The caller can try another
    /// cut or evaluate the whole comparison using its unpriced policy.
    pub fn choose(&self, stages: &[Stage], prior: Prior<'_>) -> Result<Option<Plan>> {
        self.solve(stages, prior, None)
    }

    /// Require site-local capability and physical identity evidence for both
    /// endpoints of every split. Missing observations leave a card unsplit.
    pub fn choose_mixed(
        &self,
        stages: &[Stage],
        prior: Prior<'_>,
        sites: &[binding::Site<'_>],
    ) -> Result<Option<Plan>> {
        if self.pool_prices.is_none() {
            return Err("mixed placement requires both staging price tables".into());
        }
        let mut seen = BTreeSet::new();
        for site in sites {
            if !seen.insert(site.site) || site.family != self.model || site.digest != self.digest {
                return Err("stale or duplicate mixed placement site".into());
            }
        }
        self.solve(stages, prior, Some(sites))
    }

    fn solve(
        &self,
        stages: &[Stage],
        prior: Prior<'_>,
        mixed: Option<&[binding::Site<'_>]>,
    ) -> Result<Option<Plan>> {
        let routed = self.model.routed();
        let config = self.model.config();
        let expert_bytes = 2 * config.latent as u64 * config.expert_width as u64 * 17 / 32;
        let mut sites = BTreeMap::<u32, Vec<usize>>::new();
        let mut seen = Seen::default();
        let mut plan = Plan {
            model: self.model,
            digest: self.digest,
            allocations: vec![],
            suffixes: vec![],
            paths: BTreeMap::new(),
            evidence: BTreeMap::new(),
        };
        let mut endpoints = BTreeMap::new();
        let mut end = 0;
        let mut ends = Vec::new();
        let mut roster = Vec::new();
        let link = |from, to| {
            self.prices
                .links
                .iter()
                .find(|x| x.from == from && x.to == to)
        };
        for (i, s) in stages.iter().enumerate() {
            let d = &s.device;
            let key = (d.site, d.id);
            seen.insert(d)?;
            let site = sites.entry(d.site).or_default();
            if site.len() >= routed.len() {
                return Err("too many devices at a site".into());
            }
            site.push(i);
            if s.groups == 0
                || s.groups > routed.len() - end
                || s.whole_bytes < s.groups as u64 * 512 * expert_bytes
                || s.withheld_margin_bytes > MARGIN_BYTES
                || self.model == Family::Flash && s.withheld_margin_bytes != 0
            {
                return Err("invalid routed stage range or pre-split budget".into());
            }
            let Some(&card) = self.index.get(&key) else {
                return Ok(None);
            };
            if self.bindings.as_ref().is_some_and(|b| b[card] != *d) {
                return Ok(None);
            }
            let start = end;
            end += s.groups;
            ends.push(end);
            if let Some(site) = mixed.and_then(|xs| xs.iter().find(|x| x.site == d.site)) {
                if let Some((stage, ordinal)) = endpoint(site, d, end) {
                    let w = stage.expected;
                    plan.evidence
                        .insert(i, (w.backend, w.path, w.arch.into(), ordinal));
                    endpoints.insert(i, (site, stage));
                }
            }
            let handoff = roster
                .last()
                .and_then(|&prev| link(prev, card))
                .map_or(0, |x| u64::from(x.handoff_us));
            roster.push(card);
            let service_us = self.prices.cards[card].us[start..end]
                .iter()
                .fold(handoff, |t, &us| t + u64::from(us));
            plan.allocations.push(Allocation {
                device: d.clone(),
                groups: s.groups,
                estimated_bytes: s.whole_bytes,
                ipc_bytes: 0,
                service_us,
            });
        }
        if end != routed.len() {
            return Err("incomplete routed partition".into());
        }
        let retain = matches!(prior, Prior::Retain(_));
        let old = match prior {
            Prior::Fresh => None,
            Prior::Prefer(p) | Prior::Retain(p) => Some(p),
        }
        .filter(|p| {
            p.model == self.model
                && p.digest == self.digest
                && p.evidence == plan.evidence
                && p.allocations.len() == stages.len()
                && p.allocations
                    .iter()
                    .zip(stages)
                    .all(|(a, s)| a.device == s.device && a.groups == s.groups)
        });
        if retain && old.is_none() {
            return Ok(None);
        }
        let previous = old;
        let old = old.map_or(&[][..], Plan::suffixes);
        let mut paths = BTreeMap::new();
        let exact_limit = if self.model == Family::Nano { 8 } else { 12 };
        for group in sites.values() {
            let mut mandatory = vec![false; group.len()];
            let mut edges = Vec::new();
            for (i, &owner) in group.iter().enumerate() {
                let a = &stages[owner];
                if a.whole_bytes > a.budget_bytes
                    || retain && old.iter().any(|m| m.owner == owner || m.helper == owner)
                {
                    mandatory[i] = true;
                }
                let layer = ends[owner];
                for (j, &helper) in group.iter().enumerate() {
                    let b = &stages[helper];
                    let direct = compatible(self.model, owner, helper, &a.device, &b.device);
                    if owner == helper
                        || (mixed.is_none() && !direct)
                        || self.model == Family::Flash && (owner == 0 || helper == 0)
                    {
                        continue;
                    }
                    let Some(delta) = link(roster[owner], roster[helper])
                        .and_then(|l| l.delta_us[layer - 1].as_ref())
                    else {
                        continue;
                    };
                    // The best cut for a given pair dominates its other cuts:
                    // neither device can participate in another move.
                    let mut best = None;
                    for (k, &delta_us) in delta.iter().enumerate() {
                        let moved = (k as u32 + 1) * TILE;
                        let bytes = u64::from(moved) * expert_bytes;
                        if !crate::experts::fits_pair(
                            a.whole_bytes,
                            b.whole_bytes,
                            limit(a),
                            limit(b),
                            512 * expert_bytes,
                            bytes,
                            IPC_BYTES,
                            0,
                        ) {
                            continue;
                        }
                        let first_expert = 512 - moved;
                        let (path, delta_us) = if mixed.is_some() {
                            let (Some(&(site, x)), Some(&(_, y))) =
                                (endpoints.get(&owner), endpoints.get(&helper))
                            else {
                                continue;
                            };
                            if x.weight_bytes < bytes {
                                continue;
                            }
                            let mut candidate = binding::Move {
                                owner: x.id,
                                helper: y.id,
                                layer,
                                first_expert,
                                flash_path: (self.model == Family::Flash)
                                    .then_some(Path::DirectHip),
                            };
                            let selected = site.path(&candidate, x, y).or_else(|_| {
                                if self.model == Family::Flash {
                                    candidate.flash_path = Some(Path::PoolV1);
                                }
                                site.path(&candidate, x, y)
                            });
                            match selected {
                                Ok(Path::DirectHip) if direct => (Path::DirectHip, delta_us),
                                Ok(Path::PoolV1) => {
                                    let Some(pool) = self
                                        .pool_prices
                                        .as_ref()
                                        .and_then(|p| {
                                            p.links.iter().find(|l| {
                                                l.from == roster[owner] && l.to == roster[helper]
                                            })
                                        })
                                        .and_then(|l| l.delta_us[layer - 1].as_ref())
                                    else {
                                        continue;
                                    };
                                    (Path::PoolV1, pool[k])
                                }
                                _ => continue,
                            }
                        } else {
                            (Path::DirectHip, delta_us)
                        };
                        paths.insert((owner, helper), path);
                        let kept = old.iter().any(|s| {
                            s.owner == owner
                                && s.helper == helper
                                && s.first_expert == first_expert
                                && previous.and_then(|p| p.path(s.block)) == Some(path)
                        });
                        if retain && !kept {
                            continue;
                        }
                        let score = Score(i64::from(delta_us), Reverse(u32::from(kept)), moved);
                        if best.as_ref().is_none_or(|e: &Edge| score < e.score) {
                            let suffix = Suffix {
                                owner,
                                helper,
                                layer,
                                block: routed[layer - 1],
                                first_expert,
                                bytes,
                                delta_us,
                            };
                            best = Some(Edge {
                                mask: if group.len() <= exact_limit {
                                    (1 << i) | (1 << j)
                                } else {
                                    0
                                },
                                score,
                                suffix,
                            });
                        }
                    }
                    edges.extend(best);
                }
            }
            // The upstream exact search admits 8 Nano or 12 Flash slots.
            let picked = if group.len() <= exact_limit {
                let mask = mandatory
                    .iter()
                    .enumerate()
                    .fold(0u16, |m, (i, &on)| m | (u16::from(on) << i));
                matching(group.len(), mask, &edges)
            } else {
                let local = |id: usize| group.binary_search(&id).map_err(|_| "invalid local edge");
                let candidates: Result<Vec<_>> = edges
                    .iter()
                    .map(|e| {
                        Ok(crate::hierarchy::PoolEdge {
                            source: local(e.suffix.owner)?,
                            target: local(e.suffix.helper)?,
                            delta_us: e.score.0,
                            kept: e.score.1 .0 != 0,
                            units: e.score.2,
                        })
                    })
                    .collect();
                // In retain mode only the original directed edges survived
                // the price loop. Helpers are not also mandatory sources.
                let short: Vec<_> = group
                    .iter()
                    .map(|&i| stages[i].whole_bytes > stages[i].budget_bytes)
                    .collect();
                crate::hierarchy::large_pool_pairs(&short, &candidates?, retain)?.and_then(|idx| {
                    let selected: Vec<_> = idx.iter().map(|&i| edges[i].suffix).collect();
                    mandatory
                        .iter()
                        .enumerate()
                        .all(|(i, &required)| {
                            !required
                                || selected
                                    .iter()
                                    .any(|s| s.owner == group[i] || s.helper == group[i])
                        })
                        .then_some(selected)
                })
            };
            let Some(chosen) = picked else {
                return Ok(None);
            };
            for s in chosen {
                plan.paths.insert(s.block, paths[&(s.owner, s.helper)]);
                let a = &mut plan.allocations[s.owner];
                a.estimated_bytes = a.estimated_bytes - s.bytes + IPC_BYTES;
                a.ipc_bytes = IPC_BYTES;
                a.service_us = a
                    .service_us
                    .checked_add_signed(i64::from(s.delta_us))
                    .ok_or("invalid adjusted stage price")?;
                let b = &mut plan.allocations[s.helper];
                b.estimated_bytes += s.bytes + IPC_BYTES;
                b.ipc_bytes = IPC_BYTES;
                plan.suffixes.push(s);
            }
        }
        plan.suffixes.sort_by_key(|s| match self.model {
            Family::Nano => s.owner.min(s.helper),
            Family::Flash => s.owner,
        });
        Ok(Some(plan))
    }
}

fn endpoint<'a>(
    site: &binding::Site<'a>,
    d: &Device,
    end: usize,
) -> Option<(binding::Stage<'a>, u16)> {
    if !site.eligible_layout || site.family == Family::Flash && site.coordinator {
        return None;
    }
    let stage = site.resolve(d.id.try_into().ok()?).ok()?;
    if stage.pci.packed()? != d.pci? || stage.last_layer != end {
        return None;
    }
    let ordinal = site.inventory.iter().find(|n| n.pci == stage.pci)?.ordinal;
    if let Some(hip) = &d.hip {
        if stage.expected.backend != binding::Backend::Hip
            || stage.expected.path != hip.kernel
            || stage.expected.arch != hip.architecture
            || hip.ordinal != ordinal
        {
            return None;
        }
    }
    Some((stage, ordinal))
}

// Stages can have different portions of the safety margin already held.
// A saturated zero cannot pass the verified pair check because IPC is nonzero.
fn limit(stage: &Stage) -> u64 {
    stage
        .budget_bytes
        .saturating_sub(MARGIN_BYTES - stage.withheld_margin_bytes)
}

fn compatible(model: Family, owner: usize, helper: usize, a: &Device, b: &Device) -> bool {
    let (Some(x), Some(y)) = (&a.hip, &b.hip) else {
        return false;
    };
    if a.pci.is_none()
        || b.pci.is_none()
        || x.architecture.trim().is_empty()
        || x.architecture != y.architecture
        || x.kernel != y.kernel
    {
        return false;
    }
    match model {
        Family::Nano => x.nano_overlap_v1 && y.nano_overlap_v1,
        Family::Flash => {
            owner != 0 && helper != 0 && x.flash_ipc && y.flash_ipc && x.kernel != Kernel::DotWave
        }
    }
}

// Integer microseconds first, then retain the most incumbent pairs, then
// minimize moved experts. Stable traversal resolves otherwise identical ties.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Score(i64, Reverse<u32>, u32);

struct Edge {
    mask: u16,
    score: Score,
    suffix: Suffix,
}

/// Exact disjoint matching. Each subproblem removes the lowest remaining
/// device, alone if allowed, or together with one peer in either direction.
fn matching(count: usize, mandatory: u16, edges: &[Edge]) -> Option<Vec<Suffix>> {
    if edges.is_empty() {
        return (mandatory == 0).then(Vec::new);
    }
    let full = (1u16 << count) - 1;
    let mut best = vec![None; usize::from(full) + 1];
    best[0] = Some((Score::default(), None));
    for mask in 1..=full {
        let first = mask & mask.wrapping_neg();
        let mut choice = if mandatory & first == 0 {
            best[usize::from(mask ^ first)].map(|(s, _)| (s, None))
        } else {
            None
        };
        for (k, e) in edges.iter().enumerate() {
            if e.mask & first == 0 || e.mask & mask != e.mask {
                continue;
            }
            let Some((rest, _)) = best[usize::from(mask ^ e.mask)] else {
                continue;
            };
            let Score(us, Reverse(kept), moved) = e.score;
            let Score(r, Reverse(n), m) = rest;
            let score = Score(us + r, Reverse(kept + n), moved + m);
            if choice.is_none_or(|(s, _)| score < s) {
                choice = Some((score, Some(k)))
            }
        }
        best[usize::from(mask)] = choice;
    }
    let mut result = vec![];
    let mut mask = full;
    while mask != 0 {
        if let Some(k) = best[usize::from(mask)]?.1 {
            result.push(edges[k].suffix);
            mask ^= edges[k].mask;
        } else {
            mask &= mask - 1
        }
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pricing::{CardPrice, LinkPrice, Phase, Record, CUTS};

    const WHOLE: u64 = 256 << 30;
    const RESERVE: u64 = IPC_BYTES + MARGIN_BYTES;
    fn stages(counts: &[usize]) -> Vec<Stage> {
        counts
            .iter()
            .enumerate()
            .map(|(i, &groups)| Stage {
                groups,
                whole_bytes: WHOLE,
                budget_bytes: WHOLE + (8 << 30),
                withheld_margin_bytes: 0,
                device: Device {
                    site: 0,
                    id: i as u32,
                    pci: Some(i as u32),
                    hip: Some(HipInt8 {
                        ordinal: i as u16,
                        architecture: "gfx1201".into(),
                        kernel: Kernel::Matrix,
                        nano_overlap_v1: true,
                        flash_ipc: true,
                    }),
                },
            })
            .collect()
    }

    fn table(model: Family, stages: &[Stage], choices: &[(usize, usize, u32, i32)]) -> Catalog {
        let n = model.routed().len();
        let cards = stages
            .iter()
            .map(|_| CardPrice {
                us: vec![1000; n],
                reference_ms: BTreeMap::new(),
            })
            .collect();
        let links = choices
            .iter()
            .map(|&(from, to, moved, us)| {
                let mut delta_us = vec![None; n];
                let end = stages[..=from].iter().map(|s| s.groups).sum::<usize>();
                let mut delta = [500; CUTS];
                delta[(moved / TILE) as usize - 1] = us;
                delta_us[end - 1] = Some(delta);
                LinkPrice {
                    from,
                    to,
                    handoff_us: 12,
                    delta_us,
                }
            })
            .collect();
        let index = stages
            .iter()
            .enumerate()
            .map(|(i, s)| ((s.device.site, s.device.id), i))
            .collect();
        Catalog {
            model,
            index,
            bindings: None,
            digest: [1; 32],
            pool_prices: None,
            prices: Prices { cards, links },
        }
    }

    #[test]
    fn nano_reprices_the_last_routed_group_and_checks_each_byte() {
        let mut cards = stages(&[10, 9, 9]);
        cards[0].device.site = 1;
        let moved = 192 * 3_342_336;
        cards[1].budget_bytes = WHOLE + RESERVE - moved;
        cards[2].budget_bytes = WHOLE + RESERVE + moved;
        let costs = table(Family::Nano, &cards, &[(1, 2, 192, 100)]);
        let p = costs.choose(&cards, Prior::Fresh).unwrap().unwrap();
        assert_eq!(
            p.suffixes(),
            &[Suffix {
                owner: 1,
                helper: 2,
                layer: 19,
                block: 25,
                first_expert: 320,
                bytes: moved,
                delta_us: 100
            }]
        );
        assert_eq!(p.allocations()[1].service_us, 9100);
        assert_eq!(p.allocations()[2].service_us, 9012);
        let pools = p.pools().unwrap();
        assert_eq!(pools[&25].location(319), Some((0, 319)));
        assert_eq!(pools[&25].location(320), Some((1, 0)));
        for i in [1, 2] {
            cards[i].budget_bytes -= 1;
            assert!(costs.choose(&cards, Prior::Fresh).unwrap().is_none());
            cards[i].withheld_margin_bytes = 1;
            assert!(costs.choose(&cards, Prior::Retain(&p)).unwrap().is_some());
        }
    }

    #[test]
    fn large_nano_pool_reassigns_a_contested_helper_across_high_indices() {
        let mut stages = stages(&[1; 28]);
        stages[25].budget_bytes = WHOLE - 1;
        stages[26].budget_bytes = WHOLE - 1;
        let catalog = table(
            Family::Nano,
            &stages,
            &[(25, 27, 256, -90), (25, 18, 256, -60), (26, 27, 256, -40)],
        );
        let plan = catalog.choose(&stages, Prior::Fresh).unwrap().unwrap();
        assert_eq!(
            plan.suffixes()
                .iter()
                .map(|s| (s.owner, s.helper))
                .collect::<Vec<_>>(),
            [(25, 18), (26, 27)]
        );
        assert!(catalog
            .choose(&stages, Prior::Retain(&plan))
            .unwrap()
            .is_some());
        stages[18].budget_bytes = WHOLE;
        assert!(catalog.choose(&stages, Prior::Fresh).unwrap().is_none());
    }

    #[test]
    fn flash_matching_beats_the_greedy_pair_and_retains_exact_incumbents() {
        let cards = stages(&[8, 7, 7, 7, 7]);
        let mut t = table(
            Family::Flash,
            &cards,
            &[
                (0, 1, 32, -900),
                (1, 2, 128, -700),
                (1, 3, 256, -500),
                (2, 4, 32, -400),
                (4, 3, 64, 1),
            ],
        );
        let p = t.choose(&cards, Prior::Fresh).unwrap().unwrap();
        let pairs = p
            .suffixes()
            .iter()
            .map(|s| (s.owner, s.helper, s.first_expert))
            .collect::<Vec<_>>();
        assert_eq!(pairs, [(1, 3, 256), (2, 4, 480)]);
        assert_eq!(p.suffixes()[0].bytes, 256 * 11_698_176);
        assert_eq!(
            p.allocations()
                .iter()
                .map(|a| a.estimated_bytes)
                .sum::<u64>(),
            5 * WHOLE + 4 * IPC_BYTES
        );
        t.prices.links[2].delta_us[14].as_mut().unwrap()[0] = -500;
        assert_eq!(
            t.choose(&cards, Prior::Fresh).unwrap().unwrap().suffixes()[0].first_expert,
            480
        );
        assert_eq!(
            t.choose(&cards, Prior::Prefer(&p))
                .unwrap()
                .unwrap()
                .suffixes(),
            p.suffixes()
        );
        t.digest = [2; 32];
        assert!(t.choose(&cards, Prior::Retain(&p)).unwrap().is_none());
    }

    #[test]
    fn only_feasible_helper_is_reserved_for_the_over_budget_owner() {
        let mut cards = stages(&[7, 7, 7, 7]);
        cards[0].budget_bytes = WHOLE - 1;
        let t = table(
            Family::Nano,
            &cards,
            &[(0, 1, 192, 150), (2, 1, 32, -800), (2, 3, 32, -100)],
        );
        let p = t.choose(&cards, Prior::Fresh).unwrap().unwrap();
        assert_eq!(
            p.suffixes()
                .iter()
                .map(|s| (s.owner, s.helper))
                .collect::<Vec<_>>(),
            [(0, 1), (2, 3)]
        );
        let mut changed = cards.clone();
        changed[1].device.pci = Some(45);
        assert!(t.choose(&changed, Prior::Retain(&p)).unwrap().is_none());
        for i in 0..6 {
            let mut trial = cards.clone();
            let b = &mut trial[1].device;
            match i {
                0 => b.hip = None,
                1 => b.hip.as_mut().unwrap().nano_overlap_v1 = false,
                2 => b.hip.as_mut().unwrap().kernel = Kernel::Dot,
                3 => b.hip.as_mut().unwrap().architecture = "gfx906".into(),
                4 => b.pci = None,
                _ => b.site = 1,
            }
            assert!(t.choose(&trial, Prior::Fresh).unwrap().is_none());
        }
        cards[1].device.pci = Some(0);
        assert!(t.choose(&cards, Prior::Fresh).is_err());
    }

    #[test]
    fn compare_every_four_card_deficit_pattern_with_exhaustive_directed_subsets() {
        let mut cards = stages(&[7, 7, 7, 7]);
        let mut arcs = Vec::new();
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    arcs.push((i, j, 192, ((i * 151 + j * 287) % 700) as i32 - 350));
                }
            }
        }
        let catalog = table(Family::Nano, &cards, &arcs);
        for required in 0..16 {
            for (i, c) in cards.iter_mut().enumerate() {
                c.budget_bytes = if required & (1 << i) != 0 {
                    WHOLE - 1
                } else {
                    WHOLE + (8 << 30)
                };
            }
            let mut best = None;
            'trial: for subset in 0..(1 << arcs.len()) {
                let (mut used, mut cost) = (0, 0);
                for (k, &(a, b, _, us)) in arcs.iter().enumerate() {
                    if subset & (1 << k) == 0 {
                        continue;
                    }
                    let pair = (1 << a) | (1 << b);
                    if pair & used != 0 || required & (1 << b) != 0 {
                        continue 'trial;
                    }
                    used |= pair;
                    cost += us;
                }
                if used & required == required && best.is_none_or(|n| cost < n) {
                    best = Some(cost)
                }
            }
            let actual = catalog
                .choose(&cards, Prior::Fresh)
                .unwrap()
                .map(|p| p.suffixes().iter().map(|s| s.delta_us).sum::<i32>());
            assert_eq!(actual, best, "required mask {required}");
        }
    }

    #[test]
    fn calibration_binding_never_transfers_prices_to_a_reordered_gpu() {
        let mut s = stages(&[14, 14]);
        let devices = s.iter().map(|c| c.device.clone()).collect::<Vec<_>>();
        let t = table(Family::Nano, &s, &[(0, 1, 128, -70)])
            .bind(&devices)
            .unwrap();
        assert!(t.choose(&s, Prior::Fresh).unwrap().is_some());
        s[0].device.pci = Some(2);
        assert!(t.choose(&s, Prior::Fresh).unwrap().is_none());
        assert!(t.bind(&devices).is_err());
    }

    #[test]
    fn public_catalog_rebinds_ordered_subsets_and_filters_serial_nano() {
        let mut s = stages(&[1, 27]);
        s[0].device.id = 2;
        let mut r = Record::new(3, Phase::Verify, 4).unwrap();
        r.observe(&[0, 1, 2, 3, 4, 256, 257, 258, 259, 260].repeat(4))
            .unwrap();
        let p = Profile {
            model: Family::Nano,
            digest: [1; 32],
            run_id: [2; 16],
            complete: true,
            dropped_batches: 0,
            records: vec![r],
        };
        let cards = [0, 1, 2].map(|id| Card {
            site: 0,
            id,
            memory_gb_per_s: 500.,
            compute_tops: 50.,
            base_ms: None,
        });
        for (mode, count) in [(Execution::Serial, 0), (Execution::Overlap, 1)] {
            let link = Link {
                from: 2,
                to: 1,
                bandwidth_gb_per_s: 32.,
                latency_us: 20.,
                split: Some(mode),
            };
            let t = Catalog::new(
                Family::Nano,
                std::slice::from_ref(&p),
                p.digest,
                1,
                &cards,
                &[link],
            )
            .unwrap();
            let plan = t.choose(&s, Prior::Fresh).unwrap().unwrap();
            assert_eq!(plan.suffixes().len(), count);
            assert_eq!(plan.allocations()[1].service_us, 27 * 67 + 25);
        }
    }
}
