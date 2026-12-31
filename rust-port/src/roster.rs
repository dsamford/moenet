//! Host policy from resident-memory and hip-view at 69345d1. Callers supply
//! native inventories. No process environment writes or implicit launch.
use crate::{
    binding::{Backend, Native, Pci},
    Result,
};
use std::collections::{BTreeMap, BTreeSet};

pub mod calibration;
pub mod joined;
pub mod phase;

/// Linux native child-process defaults from #40. Apply them together to
/// both worker and inventory commands. Any operator value for either key,
/// including an empty string, leaves the pair unchanged. Never disable SDMA.
pub fn queue_defaults(
    linux: bool,
    environment_keys: &[&str],
) -> &'static [(&'static str, &'static str)] {
    const QUEUES: [(&str, &str); 2] = [("HSA_USE_SVM", "0"), ("HSA_USERPTR_FOR_PAGED_MEM", "0")];
    if linux && !QUEUES.iter().any(|(k, _)| environment_keys.contains(k)) {
        &QUEUES
    } else {
        &[]
    }
}

/// Native ordinals are scoped to a backend on this host.
pub type Ordinal = (Backend, u16);

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Visibility {
    /// When present, use these indices in order in HIP_VISIBLE_DEVICES.
    /// None preserves the operator's environment and ordinal numbering.
    pub visible: Option<Vec<u16>>,
    /// Replace only the selected worker's MNB_DEVICE slot.
    pub owner: u16,
    /// Local direct or pool-v1 suffix helper, in the corresponding ordinal space.
    pub helper: Option<u16>,
}

fn operator_filter(keys: &[&str]) -> bool {
    keys.iter().any(|k| {
        matches!(
            *k,
            "HIP_VISIBLE_DEVICES" | "CUDA_VISIBLE_DEVICES" | "GPU_DEVICE_ORDINAL"
        )
    })
}

/// Legacy ordinal-only estimate for offline comparisons. This cannot prove
/// what a HIP worker sees. Use `confirmed_cards` for worker admission.
pub fn own_cards(
    linux: bool,
    environment_keys: &[&str],
    owner: Ordinal,
    suffix: Option<Ordinal>,
    listed: &[Ordinal],
) -> Result<Visibility> {
    let mut cards = BTreeSet::new();
    for (backend, index) in std::iter::once(owner)
        .chain(suffix)
        .chain(listed.iter().copied())
    {
        if index == u16::MAX {
            return Err("unbound native device".into());
        }
        if backend == Backend::Hip {
            cards.insert(index);
        }
    }
    let filtered = operator_filter(environment_keys);
    if !linux || filtered || cards.is_empty() {
        return Ok(Visibility {
            visible: None,
            owner: owner.1,
            helper: suffix.map(|h| h.1),
        });
    }
    let visible: Vec<_> = cards.into_iter().collect();
    let local = |(backend, index): Ordinal| -> Result<u16> {
        if backend != Backend::Hip {
            return Ok(index);
        }
        visible
            .binary_search(&index)
            .ok()
            .and_then(|i| u16::try_from(i).ok())
            .ok_or_else(|| "HIP visibility mismatch".into())
    };
    Ok(Visibility {
        owner: local(owner)?,
        helper: suffix.map(local).transpose()?,
        visible: Some(visible),
    })
}

/// Private to a local worker. The visibility string can contain physical
/// identifiers and must never be put in the route or shared telemetry.
pub struct ConfirmedCards {
    pub visible: Option<String>,
    pub owner: u16,
    pub helper: Option<u16>,
    index: BTreeMap<Pci, u16>,
}

impl ConfirmedCards {
    pub fn hip_index(&self, pci: Pci) -> Option<u16> {
        self.index.get(&pci).copied()
    }
}

/// Probe each candidate through the *same native binary* as the worker.
/// The callback must return exactly one successful HIP device list, or an
/// error. None preserves operator filters. ROCR already scopes all probes.
/// Keep the owner last so a missing helper cannot shift another card into
/// the owner's slot. UID zero means unavailable.
pub fn confirmed_cards(
    linux: bool,
    environment_keys: &[&str],
    owner: Native<'_>,
    suffix: Option<Native<'_>>,
    listed: &[Native<'_>],
    mut unique_id: impl FnMut(Pci) -> Option<u64>,
    mut inventory: impl FnMut(Option<&str>) -> Result<Vec<(Pci, u16)>>,
) -> Result<ConfirmedCards> {
    let mut cards = vec![];
    for d in suffix
        .into_iter()
        .chain(listed.iter().copied())
        .chain([owner])
    {
        if d.ordinal == u16::MAX {
            return Err("unbound native device".into());
        }
        if linux && d.worker.backend == Backend::Hip {
            cards.retain(|&(pci, _)| pci != d.pci);
            cards.push((d.pci, d.ordinal));
        }
    }
    if cards.is_empty() {
        return Ok(ConfirmedCards {
            visible: None,
            owner: owner.ordinal,
            helper: suffix.map(|d| d.ordinal),
            index: BTreeMap::new(),
        });
    }
    let filtered = operator_filter(environment_keys);
    let mut choices = vec![];
    if filtered {
        choices.push(None);
    } else {
        let ids = cards
            .iter()
            .map(|&(pci, _)| {
                unique_id(pci)
                    .filter(|id| *id != 0)
                    .map(|id| format!("GPU-{id:016x}"))
            })
            .collect::<Option<Vec<_>>>();
        if let Some(ids) = ids {
            choices.push(Some(ids.join(",")));
        }
        choices.push(Some(
            cards
                .iter()
                .map(|d| d.1.to_string())
                .collect::<Vec<_>>()
                .join(","),
        ));
    }
    for visible in choices {
        let Ok(found) = inventory(visible.as_deref()) else {
            continue;
        };
        let mut index = BTreeMap::new();
        for (expected, &(pci, _)) in cards.iter().enumerate() {
            let mut matches = found.iter().filter(|d| d.0 == pci);
            let Some(&(_, n)) = matches.next() else { break };
            if !crate::admission::confirmed_ordinal(
                n,
                found.len(),
                1 + matches.count(),
                found.iter().filter(|d| d.1 == n).count(),
                filtered,
                expected,
                cards.len(),
            ) {
                break;
            }
            index.insert(pci, n);
        }
        if index.len() == cards.len() {
            let local = |d: Native<'_>| {
                if d.worker.backend == Backend::Hip {
                    index[&d.pci]
                } else {
                    d.ordinal
                }
            };
            return Ok(ConfirmedCards {
                visible,
                owner: local(owner),
                helper: suffix.map(local),
                index,
            });
        }
    }
    Err("HIP worker inventory did not confirm the requested cards".into())
}

/// Site-qualified logical worker. Equal card numbers on distinct hosts are independent.
pub type CardId = (u32, u32);

#[derive(Clone, Copy, Eq, PartialEq)]
pub struct Sample {
    pub card: CardId,
    pub free: u64,
    pub total: Option<u64>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub struct Loaded {
    pub card: CardId,
    pub before: Option<u64>,
    pub estimate: u64,
}

/// One tracker per session. M is a complete comparable move record,
/// including helper, layer and exact IDs or suffix. Keep it local.
pub struct ResidentMemory<M> {
    last: Option<Review<M>>,
}

struct Review<M> {
    generation: u64,
    groups: Vec<u32>,
    moves: Vec<M>,
    loaded: Vec<(Loaded, Option<Pci>)>,
    observed: Vec<Option<u64>>,
    previous: Vec<Option<u64>>,
}

impl<M> Default for ResidentMemory<M> {
    fn default() -> Self {
        Self { last: None }
    }
}

impl<M: Eq + Clone> ResidentMemory<M> {
    /// Compatibility entry for logical-only samples in placement order.
    /// Use `unloaded_bound` when a native inventory is available.
    pub fn unloaded(
        &mut self,
        generation: u64,
        groups: &[u32],
        moves: &[M],
        cards: &[Sample],
        loaded: &[Option<Loaded>],
    ) -> Result<Vec<u64>> {
        if cards.len() != loaded.len()
            || cards
                .iter()
                .zip(loaded)
                .any(|(c, d)| d.is_some_and(|d| c.card != d.card))
        {
            return Err("invalid resident memory roster".into());
        }
        self.review(
            generation,
            groups,
            moves,
            &cards.iter().map(|c| (*c, None)).collect::<Vec<_>>(),
            loaded.iter().flatten().map(|d| (*d, None)).collect(),
        )
    }

    /// Supply a monotonically increasing generation per successful load.
    /// The placement is fixed until reload, while the sampled cards can
    /// reorder, disappear or return. The PCI snapshot stays local. These
    /// are hypothetical post-unload values. Re-probe before admission.
    pub fn unloaded_bound(
        &mut self,
        generation: u64,
        groups: &[u32],
        moves: &[M],
        cards: &[(Sample, Pci)],
        placed: &[(Loaded, Pci)],
    ) -> Result<Vec<u64>> {
        self.review(
            generation,
            groups,
            moves,
            &cards.iter().map(|&(c, p)| (c, Some(p))).collect::<Vec<_>>(),
            placed.iter().map(|&(d, p)| (d, Some(p))).collect(),
        )
    }

    fn review(
        &mut self,
        generation: u64,
        groups: &[u32],
        moves: &[M],
        cards: &[(Sample, Option<Pci>)],
        loaded: Vec<(Loaded, Option<Pci>)>,
    ) -> Result<Vec<u64>> {
        let mut physical = BTreeSet::new();
        let mut slots = BTreeMap::new();
        for (i, &(d, p)) in loaded.iter().enumerate() {
            if slots.insert(d.card, i).is_some()
                || p.is_some_and(|pci| !physical.insert((d.card.0, pci)))
            {
                return Err("ambiguous resident placement".into());
            }
        }
        physical.clear();
        let mut logical = BTreeSet::new();
        let mut matches = vec![];
        for &(c, p) in cards {
            let slot = slots.get(&c.card).copied().filter(|&i| loaded[i].1 == p);
            if !logical.insert(c.card)
                || p.is_some_and(|pci| !physical.insert((c.card.0, pci)))
                || c.total.is_some_and(|n| c.free > n)
                || slot.is_some_and(|i| loaded[i].0.before.zip(c.total).is_some_and(|(b, t)| b > t))
            {
                return Err("invalid resident memory roster".into());
            }
            matches.push(slot);
        }
        let old = self.last.as_ref();
        let same = old.filter(|r| {
            r.groups == groups
                && r.moves == moves
                && r.loaded
                    .iter()
                    .map(|(d, p)| (d.card, p))
                    .eq(loaded.iter().map(|(d, p)| (d.card, p)))
        });
        if let Some(r) = old {
            if generation < r.generation
                || (generation == r.generation && (same.is_none() || r.loaded != loaded))
            {
                return Err("stale or changed resident load".into());
            }
        }
        if old.is_none_or(|r| generation != r.generation) {
            let previous = same.map_or_else(Vec::new, |r| r.observed.clone());
            self.last = Some(Review {
                generation,
                groups: groups.to_vec(),
                moves: moves.to_vec(),
                observed: vec![None; loaded.len()],
                loaded,
                previous,
            });
        }
        let review = self.last.as_mut().ok_or("missing resident review")?;
        Ok(cards
            .iter()
            .zip(matches)
            .map(|((c, _), slot)| {
                let Some(i) = slot else {
                    return c.free;
                };
                let d = review.loaded[i].0;
                let drop = *review.observed[i].get_or_insert_with(|| {
                    d.before.map_or(d.estimate, |b| b.saturating_sub(c.free))
                });
                let previous = review.previous.get(i).copied().flatten().unwrap_or(0);
                let held = crate::admission::retained(drop, d.estimate, previous);
                crate::admission::after_unload(c.free, held, c.total.unwrap_or(u64::MAX))
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Backend::{Cuda, Hip, Sycl};

    #[test]
    fn linux_queue_defaults_are_atomic_and_do_not_disable_sdma() {
        let both = [("HSA_USE_SVM", "0"), ("HSA_USERPTR_FOR_PAGED_MEM", "0")];
        assert_eq!(queue_defaults(true, &[]), both);
        assert_eq!(queue_defaults(true, &["HSA_ENABLE_SDMA"]), both);
        for (k, _) in both {
            assert!(queue_defaults(true, &[k]).is_empty());
        }
        assert!(queue_defaults(false, &[]).is_empty());
    }

    fn native(bus: u8, ordinal: u16, backend: Backend) -> Native<'static> {
        Native {
            pci: Pci::parse(&format!("0000:{bus:02x}:00.0")).unwrap(),
            ordinal,
            worker: crate::binding::Worker {
                backend,
                arch: "synthetic",
                path: crate::placement::Kernel::Matrix,
                int8: true,
                expert_pool_v1: true,
                nano_split_v1: true,
                flash_ipc: true,
            },
        }
    }

    #[test]
    fn hip_checks_owner_last_and_reprobes_the_ordinal_fallback() {
        let (a, b, c) = (native(1, 4, Hip), native(2, 2, Hip), native(3, 7, Hip));
        let mut calls = vec![];
        let view = confirmed_cards(
            true,
            &["ROCR_VISIBLE_DEVICES"],
            a,
            Some(b),
            &[a, c, b],
            |p| {
                Some(if p == a.pci {
                    1
                } else if p == b.pci {
                    2
                } else {
                    3
                })
            },
            |filter| {
                calls.push(filter.unwrap().to_owned());
                if calls.len() == 1 {
                    Ok(vec![(c.pci, 0), (a.pci, 1), (b.pci, 2)])
                } else {
                    Ok(vec![(c.pci, 0), (b.pci, 1), (a.pci, 2)])
                }
            },
        )
        .unwrap();
        assert_eq!(
            calls,
            [
                "GPU-0000000000000003,GPU-0000000000000002,GPU-0000000000000001",
                "7,2,4"
            ]
        );
        assert_eq!(view.visible.as_deref(), Some("7,2,4"));
        assert_eq!(
            (view.owner, view.helper, view.hip_index(c.pci)),
            (2, Some(1), Some(0))
        );
        assert!(confirmed_cards(
            true,
            &[],
            a,
            None,
            &[],
            |_| Some(0),
            |_| Ok(vec![(a.pci, 0), (b.pci, 1)])
        )
        .is_err());
        assert!(
            confirmed_cards(true, &[], a, None, &[], |_| None, |_| Ok(vec![(b.pci, 0)])).is_err()
        );
    }

    #[test]
    fn filtered_hip_rejects_aliased_ordinals_even_from_unselected_cards() {
        let (a, b, c) = (native(1, 4, Hip), native(2, 2, Hip), native(3, 7, Cuda));
        for key in [
            "HIP_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
            "GPU_DEVICE_ORDINAL",
        ] {
            let probe = |found: Vec<_>| {
                confirmed_cards(
                    true,
                    &[key],
                    c,
                    Some(a),
                    &[],
                    |_| panic!(),
                    |choice| {
                        assert!(choice.is_none());
                        Ok(found.clone())
                    },
                )
            };
            let v = probe(vec![(b.pci, 0), (a.pci, 1)]).unwrap();
            assert_eq!((v.owner, v.helper, v.visible), (7, Some(1), None));
            for wrong in [
                vec![(a.pci, 0), (b.pci, 0)],
                vec![(a.pci, 0), (a.pci, 1)],
                vec![(a.pci, 1)],
                vec![(a.pci, u16::MAX)],
            ] {
                assert!(probe(wrong).is_err());
            }
        }
        assert!(
            confirmed_cards(false, &[], a, None, &[], |_| panic!(), |_| panic!())
                .unwrap()
                .visible
                .is_none()
        );
    }

    #[test]
    fn memory_follows_physical_slots_across_order_membership_and_replacement() {
        let mut m = ResidentMemory::<u8>::default();
        let p = native(1, 0, Hip).pci;
        let other = native(2, 0, Hip).pci;
        let sample = |site, free| Sample {
            card: (site, 0),
            free,
            total: Some(100),
        };
        let load = |site, before| Loaded {
            card: (site, 0),
            before: Some(before),
            estimate: 20,
        };
        let mut placed = [(load(0, 100), p), (load(1, 85), p)];
        let mut review = |generation, roster: &[_], plan: &[_]| {
            m.unloaded_bound(generation, &[10, 18], &[], roster, plan)
        };
        assert_eq!(review(1, &[(sample(0, 10), p)], &placed).unwrap(), [30]);
        let reordered = [(sample(1, 75), p), (sample(0, 20), p)];
        assert_eq!(review(1, &reordered, &placed).unwrap(), [85, 40]);
        assert_eq!(
            review(1, &[(sample(1, 25), p), (sample(0, 10), other)], &placed).unwrap(),
            [35, 10]
        );
        assert_eq!(review(2, &reordered, &placed).unwrap(), [85, 100]);
        placed[0].1 = other;
        let replacement = [(sample(0, 20), other), (sample(1, 75), p)];
        assert!(review(2, &replacement, &placed).is_err());
        assert_eq!(review(3, &replacement, &placed).unwrap(), [40, 85]);
        assert!(review(3, &[replacement[0], replacement[0]], &placed).is_err());
        let alias = (
            Sample {
                card: (0, 2),
                ..sample(0, 20)
            },
            other,
        );
        assert!(review(3, &[replacement[0], alias], &placed).is_err());
    }

    #[test]
    fn linux_hip_visibility_keeps_only_this_owners_helpers() {
        let v = own_cards(true, &[], (Hip, 4), Some((Hip, 1)), &[]).unwrap();
        assert_eq!(
            v,
            Visibility {
                visible: Some(vec![1, 4]),
                owner: 1,
                helper: Some(0)
            }
        );
        let helpers = [(Hip, 8), (Sycl, 1), (Hip, 2), (Hip, 8)];
        let v = own_cards(true, &[], (Cuda, 3), None, &helpers).unwrap();
        assert_eq!(
            v,
            Visibility {
                visible: Some(vec![2, 8]),
                owner: 3,
                helper: None
            }
        );
        let v = own_cards(true, &[], (Sycl, 4), Some((Hip, 2)), &[]).unwrap();
        assert_eq!(
            v,
            Visibility {
                visible: Some(vec![2]),
                owner: 4,
                helper: Some(0)
            }
        );
        let v = own_cards(
            true,
            &["ROCR_VISIBLE_DEVICES"],
            (Hip, 5),
            Some((Cuda, 7)),
            &[],
        )
        .unwrap();
        assert_eq!(
            v,
            Visibility {
                visible: Some(vec![5]),
                owner: 0,
                helper: Some(7)
            }
        );
        assert!(own_cards(true, &[], (Hip, u16::MAX), None, &[]).is_err());
    }

    #[test]
    fn respect_launch_filters_and_other_platforms() {
        for name in [
            "HIP_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
            "GPU_DEVICE_ORDINAL",
        ] {
            let v = own_cards(true, &[name], (Hip, 4), Some((Hip, 2)), &[]).unwrap();
            assert_eq!(
                v,
                Visibility {
                    visible: None,
                    owner: 4,
                    helper: Some(2)
                }
            );
        }
        assert!(own_cards(false, &[], (Hip, 3), None, &[])
            .unwrap()
            .visible
            .is_none());
        assert!(own_cards(true, &[], (Cuda, 3), None, &[])
            .unwrap()
            .visible
            .is_none());
    }

    #[test]
    fn freeze_one_measurement_and_require_two_identical_layouts_for_excess() {
        let mut m = ResidentMemory::default();
        let d = Some(Loaded {
            card: (0, 0),
            before: Some(100),
            estimate: 60,
        });
        let mut review = |generation, groups, changes: &[u32], free| {
            m.unloaded(
                generation,
                &[groups],
                changes,
                &[Sample {
                    card: (0, 0),
                    free,
                    total: Some(110),
                }],
                &[d],
            )
        };
        assert_eq!(review(1, 4, &[], 50).unwrap(), [100]);
        assert_eq!(review(1, 4, &[], 55).unwrap(), [105]);
        assert_eq!(review(1, 4, &[], 80).unwrap(), [110]);
        assert_eq!(review(2, 5, &[], 10).unwrap(), [70]);
        assert_eq!(review(3, 5, &[], 10).unwrap(), [100]);
        assert_eq!(review(4, 4, &[], 10).unwrap(), [70]);
        assert_eq!(review(5, 4, &[256], 10).unwrap(), [70]);
        assert_eq!(review(6, 4, &[256], 10).unwrap(), [100]);
        assert!(review(5, 4, &[256], 10).is_err());
        assert!(review(6, 4, &[128], 10).is_err());
        assert_eq!(review(7, 4, &[128], 105).unwrap(), [105]);
    }

    #[test]
    fn reject_bad_rosters_and_keep_unused_cards_unchanged() {
        let mut m = ResidentMemory::<u8>::default();
        let a = Sample {
            card: (0, 0),
            free: 10,
            total: None,
        };
        let b = Sample {
            card: (1, 0),
            free: 7,
            total: Some(90),
        };
        let d = Some(Loaded {
            card: a.card,
            before: None,
            estimate: u64::MAX,
        });
        assert!(m.unloaded(0, &[], &[], &[a, a], &[d, None]).is_err());
        assert!(m.unloaded(0, &[], &[], &[b], &[d]).is_err());
        assert!(m.unloaded(0, &[], &[], &[a], &[]).is_err());
        assert_eq!(
            m.unloaded(1, &[1], &[], &[a, b], &[d, None]).unwrap(),
            [u64::MAX, 7]
        );
    }
}
