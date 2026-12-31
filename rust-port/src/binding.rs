//! Opt-in CPU interpretation of the mixed-vendor suffix experiment.
//! Updated inexact grants and pool-first policy follow 571579a.
//! Earlier single-suffix semantics were based on
//! commit 50d270ec45b25e01216de6d4a13b82fd837dc066 and its runtime/wan blobs
//! - expert-pool.mjs d8f7574a8bc464e7f7609cecf75a02962d9ebb8e
//! - nano-split.mjs bd0e722c4d66d4217566f4620ebcf65f04a14d42
//! - flash-experts.mjs 55b616fda859072e3e0df21e2605af1f35e24534
//! - gpu-native.mjs 90cae4bfffa965e24f2858ed5128f8d341e4a09f
//! - transport.mjs 957302e2faaac3fd1fa9d94f4d0289148621e675
//! - flash-runtime.mjs 279e2ab75eec59388ae4693bad48a058b4187d86
//! - flash-placement.mjs b2cb5418259cc38d9fbaa400aad91f4eed1ee58f
//!
//! Inputs are typed local observations. The caller checks actual hardware,
//! model files, directed prices, VRAM and launch readiness. This module
//! performs no discovery, IPC, environment changes or device execution.
use crate::{placement::Kernel, Family, Pool, Result};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Hip,
    Cuda,
    Sycl,
    Metal,
    Vulkan,
}

/// Preserve the operator's setting on unrelated workers. During an active
/// mixed split, independent SYCL queues do not use the CUDA/HIP mixer flag.
pub fn mixer_overlap(backend: Backend, active: bool, requested: bool) -> bool {
    requested && !(active && matches!(backend, Backend::Sycl | Backend::Metal))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Worker<'a> {
    pub backend: Backend,
    pub arch: &'a str,
    pub path: Kernel,
    pub int8: bool,
    pub expert_pool_v1: bool,
    pub nano_split_v1: bool,
    pub flash_ipc: bool,
}

impl Worker<'_> {
    pub fn pool_worker(self) -> bool {
        self.expert_pool_v1
            && self.int8
            && !self.arch.trim().is_empty()
            && match self.backend {
                Backend::Hip => true,
                Backend::Cuda => self.path != Kernel::DotWave,
                Backend::Sycl => matches!(self.path, Kernel::Matrix | Kernel::Baseline),
                Backend::Metal | Backend::Vulkan => false,
            }
    }

    pub fn mixed_kernel(self, other: Self) -> bool {
        self.backend != other.backend || self.arch != other.arch || self.path != other.path
    }
    fn direct_hip(self) -> bool {
        self.backend == Backend::Hip && self.int8 && !self.arch.trim().is_empty()
    }

    pub fn offers_nano(self, overlap: bool) -> bool {
        overlap && ((self.nano_split_v1 && self.direct_hip()) || self.pool_worker())
    }
}

/// Canonical local identity after host-side normalization. Never included
/// in a logical assignment, error message or CPU binding result.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Pci([u8; 12]);

impl Pci {
    pub fn parse(s: &str) -> Result<Self> {
        let bytes: [u8; 12] = s
            .as_bytes()
            .try_into()
            .map_err(|_| "invalid PCI identity")?;
        if !bytes.iter().enumerate().all(|(i, &b)| match i {
            4 | 7 => b == b':',
            10 => b == b'.',
            11 => (b'0'..=b'7').contains(&b),
            _ => b.is_ascii_digit() || (b'a'..=b'f').contains(&b),
        }) {
            return Err("noncanonical PCI identity".into());
        }
        let parsed = Self(bytes);
        parsed.packed().ok_or("invalid PCI device number")?;
        Ok(parsed)
    }

    /// Convert to the packed PCI identity used by placement::Device.
    pub fn packed(self) -> Option<u32> {
        let hex = |range| u32::from_str_radix(std::str::from_utf8(&self.0[range]).ok()?, 16).ok();
        let (domain, bus, device, function) = (hex(0..4)?, hex(5..7)?, hex(8..10)?, hex(11..12)?);
        (device < 32).then_some(domain << 16 | bus << 8 | device << 3 | function)
    }
}

/// Site-local inventory. Ordinals are unique within a backend. The logical
/// Vulkan ordinal and the native ordinal need not be equal.
#[derive(Clone, Copy)]
pub struct Native<'a> {
    pub pci: Pci,
    pub ordinal: u16,
    pub worker: Worker<'a>,
}

/// A locally approved stage and its pinned logical-to-physical mapping.
/// Require explicit INT8 and kernel evidence even for legacy Flash entries.
#[derive(Clone, Copy)]
pub struct Stage<'a> {
    pub id: u16,
    pub pci: Pci,
    pub expected: Worker<'a>,
    pub last_layer: usize,
    pub weight_bytes: u64,
    pub flash_ipc: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    DirectHip,
    PoolV1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move {
    pub owner: u16,
    pub helper: u16,
    /// One-based routed group ordinal.
    pub layer: usize,
    pub first_expert: u32,
    /// Nano chooses locally. Flash must match its declared route.
    pub flash_path: Option<Path>,
}

pub struct Assignment<'a> {
    pub site: u32,
    pub family: Family,
    pub digest: [u8; 32],
    pub moves: &'a [Move],
}

pub struct Site<'a> {
    pub site: u32,
    pub family: Family,
    pub digest: [u8; 32],
    /// Nano requires one MXFP4 file per layer. Flash requires the MXFP4
    /// layout. The caller establishes this independently of the assignment.
    pub eligible_layout: bool,
    pub coordinator: bool,
    pub overlap: bool,
    pub stages: &'a [Stage<'a>],
    pub inventory: &'a [Native<'a>],
    /// Local approval of exact directed Flash pool cuts with cost evidence.
    pub priced_flash_moves: &'a [Move],
    /// Explicit local permissions for a directed move on dissimilar kernels.
    /// Rechecked at binding. An empty slice requires the same arithmetic.
    pub inexact_moves: &'a [Move],
}

#[derive(Debug)]
pub struct Binding {
    pub family: Family,
    pub owner: u16,
    pub helper: u16,
    pub block: usize,
    pub first_expert: u32,
    pub bytes: u64,
    pub path: Path,
    pub pool: Pool,
}

impl Binding {
    /// Check one reported helper allocation. Overall VRAM fit, report order
    /// and uniqueness are separate host-level checks.
    pub fn check_allocation(
        &self,
        block: usize,
        first_expert: u32,
        weights: u64,
        scratch: u64,
    ) -> Result<()> {
        let bounded = self.family == Family::Nano || self.path == Path::PoolV1;
        if block != self.block
            || first_expert != self.first_expert
            || weights != self.bytes
            || bounded && !(1..=crate::placement::IPC_BYTES).contains(&scratch)
        {
            return Err("incorrect expert allocation report".into());
        }
        Ok(())
    }
}

impl<'a> Site<'a> {
    pub fn worker_overlap(&self, backend: Backend, active: bool) -> bool {
        let mixed = active
            || self.family == Family::Flash
                && self.inventory.iter().any(|w| {
                    w.worker.pool_worker()
                        && matches!(w.worker.backend, Backend::Hip | Backend::Cuda)
                });
        mixer_overlap(backend, mixed, self.overlap)
    }

    pub(crate) fn resolve(&self, id: u16) -> Result<Stage<'a>> {
        let mut listed = self.stages.iter().filter(|d| d.id == id);
        let d = *listed.next().ok_or("unknown logical worker")?;
        let mut native = self.inventory.iter().filter(|n| n.pci == d.pci);
        let w = native.next().ok_or("missing local native worker")?;
        if id == u16::MAX
            || listed.next().is_some()
            || native.next().is_some()
            || self.stages.iter().any(|s| s.id != id && s.pci == d.pci)
            || w.ordinal == u16::MAX
            || w.worker != d.expected
            || self.inventory.iter().any(|n| {
                n.pci != w.pci && n.worker.backend == w.worker.backend && n.ordinal == w.ordinal
            })
            || !(1..=self.family.routed().len()).contains(&d.last_layer)
        {
            return Err("ambiguous or stale local worker binding".into());
        }
        Ok(d)
    }

    pub(crate) fn path(&self, m: &Move, a: Stage<'_>, b: Stage<'_>) -> Result<Path> {
        let (x, y) = (a.expected, b.expected);
        let hip = x.direct_hip() && y.direct_hip() && x.arch == y.arch && x.path == y.path;
        let pool = x.pool_worker() && y.pool_worker();
        if x.mixed_kernel(y) != self.inexact_moves.contains(m) {
            return Err("missing or spurious mixed-kernel grant".into());
        }
        match self.family {
            Family::Nano => {
                if m.flash_path.is_some()
                    || !x.offers_nano(self.overlap)
                    || !y.offers_nano(self.overlap)
                {
                    return Err("Nano split is disabled or unsupported".into());
                }
                if pool {
                    return Ok(Path::PoolV1);
                }
                if hip && x.nano_split_v1 && y.nano_split_v1 {
                    return Ok(Path::DirectHip);
                }
            }
            Family::Flash => {
                if !a.flash_ipc || !b.flash_ipc || !x.flash_ipc || !y.flash_ipc {
                    return Err("Flash expert IPC disabled".into());
                }
                if !pool && hip && x.path != Kernel::DotWave {
                    if m.flash_path == Some(Path::DirectHip) {
                        return Ok(Path::DirectHip);
                    }
                } else if pool
                    && m.flash_path == Some(Path::PoolV1)
                    && self.priced_flash_moves.contains(m)
                {
                    return Ok(Path::PoolV1);
                }
            }
        }
        Err("unsupported expert pair or unapproved direction".into())
    }

    /// Disabled by default. The complete assignment succeeds or no CPU
    /// binding escapes. Never downgrade a rejected move into an unsplit run.
    pub fn bind(&self, assignment: Option<&Assignment<'_>>) -> Result<Vec<Binding>> {
        let Some(request) = assignment else {
            return Ok(vec![]);
        };
        if !self.eligible_layout
            || self.family == Family::Flash && self.coordinator
            || self.site != request.site
            || self.family != request.family
            || self.digest != request.digest
            || request.moves.is_empty()
            || request.moves.len() > self.stages.len() / 2
            || self
                .inexact_moves
                .iter()
                .enumerate()
                .any(|(i, m)| !request.moves.contains(m) || self.inexact_moves[..i].contains(m))
        {
            return Err("invalid or stale site assignment".into());
        }
        let config = self.family.config();
        let expert_bytes = 2 * config.latent as u64 * config.expert_width as u64 * 17 / 32;
        let mut used = BTreeSet::new();
        let mut blocks = BTreeSet::new();
        let mut bindings = Vec::new();
        for m in request.moves {
            if !used.insert(m.owner) || !used.insert(m.helper) || !blocks.insert(m.layer) {
                return Err("worker or layer participates in multiple moves".into());
            }
            let a = self.resolve(m.owner)?;
            let b = self.resolve(m.helper)?;
            let path = self.path(m, a, b)?;
            let moved = 512u32
                .checked_sub(m.first_expert)
                .ok_or("invalid expert suffix")?;
            let pool = Pool::suffix(moved)?;
            let bytes = u64::from(moved) * expert_bytes;
            if m.layer != a.last_layer || a.weight_bytes < bytes {
                return Err("suffix outside owner layer or weight allowance".into());
            }
            bindings.push(Binding {
                family: self.family,
                owner: m.owner,
                helper: m.helper,
                block: self.family.routed()[m.layer - 1],
                first_expert: m.first_expert,
                bytes,
                path,
                pool,
            });
        }
        Ok(bindings)
    }
}

/// Locally authenticated admission evidence for one active worker.
/// Supply new observations for every plan, including retained plans.
#[derive(Clone, Copy)]
pub struct Active {
    pub id: u16,
    pub first_layer: usize,
    pub v2: bool,
    pub base_bytes: u64,
    pub capacity: u64,
}

pub struct ExactBinding {
    pub pools: std::collections::BTreeMap<usize, Pool>,
    pub usage: std::collections::BTreeMap<u16, u64>,
    // Keys are local only. Never put these in a global plan or telemetry.
    reports: std::collections::BTreeMap<u16, Expected>,
}

#[derive(Default)]
struct Expected {
    placements: BTreeSet<(usize, String, String, usize)>,
    payloads: std::collections::BTreeMap<(String, String), u64>,
}

impl ExactBinding {
    /// Check the worker's complete allocation response, including repeated
    /// use of a helper across blocks. Reject missing, duplicated and extra
    /// records. Only the local host knows the physical addresses.
    pub fn check_report(&self, owner: u16, lines: &[&str]) -> Result<()> {
        let e = self.reports.get(&owner).ok_or("unknown exact owner")?;
        let mut pending = e.placements.clone();
        let mut payloads = e.payloads.clone();
        let parse = |s: &str| {
            s.parse::<u64>()
                .ok()
                .filter(|n| *n <= ((1u64 << 53) - 1) && n.to_string() == s)
                .ok_or("invalid allocation counter")
        };
        for line in lines {
            let words: Vec<_> = line.split(' ').collect();
            match words.as_slice() {
                ["MOENET_EXPERT_PLACED", "BLOCK", block, "TO", backend, pci, "EXPERTS", n] => {
                    let slot = (
                        usize::try_from(parse(block)?).map_err(|_| "invalid block")?,
                        (*backend).to_owned(),
                        (*pci).to_owned(),
                        usize::try_from(parse(n)?).map_err(|_| "invalid count")?,
                    );
                    if !pending.remove(&slot) {
                        return Err("unexpected helper placement".into());
                    }
                }
                ["MOENET_EXPERT_HELPER_MEMORY", backend, pci, "PAYLOAD", payload, "WEIGHTS", weights, "SCRATCH", scratch, "HOST", host] =>
                {
                    let bytes = payloads
                        .remove(&((*backend).to_owned(), (*pci).to_owned()))
                        .ok_or("unexpected helper allocation")?;
                    parse(host)?;
                    let (w, s) = (parse(weights)?, parse(scratch)?);
                    if parse(payload)? != bytes
                        || w + s >= (1u64 << 53)
                        || !crate::admission::allocation(bytes, w, s, crate::placement::IPC_BYTES)
                    {
                        return Err("wrong exact helper allocation".into());
                    }
                }
                _ => return Err("invalid exact helper response".into()),
            }
        }
        if !pending.is_empty() || !payloads.is_empty() {
            return Err("incomplete exact helper response".into());
        }
        Ok(())
    }
}

impl Site<'_> {
    /// Rebind one site's exact plan after local approval. The local approval
    /// includes direction, actual IDs, kernel permission, layer and bytes.
    /// Never reuse an approved price for another edge.
    pub fn bind_exact(
        &self,
        plan: &crate::exact::Plan,
        active: &[Active],
        approved: &[crate::exact::Move],
    ) -> Result<ExactBinding> {
        use std::collections::BTreeMap;
        if self.digest != plan.digest
            || self.family != plan.model
            || !self.eligible_layout
            || (self.family == Family::Flash && self.coordinator)
            || (self.family == Family::Nano && !self.overlap)
            || active.len() != self.stages.len()
            || active.is_empty()
            || approved.is_empty()
            || !plan
                .moves
                .iter()
                .filter(|m| m.site == self.site)
                .eq(approved)
        {
            return Err("missing or stale exact approval".into());
        }
        let all = plan.pools()?;
        let mut local = BTreeMap::new();
        let mut pools = BTreeMap::new();
        let mut reports = BTreeMap::<u16, Expected>::new();
        let mut pairs = BTreeSet::new();
        let mut spans = BTreeSet::new();
        for &c in active {
            let stage = self.resolve(c.id)?;
            if c.base_bytes < stage.weight_bytes
                || c.first_layer == 0
                || c.first_layer > stage.last_layer
                || (c.first_layer..=stage.last_layer).any(|i| !spans.insert(i))
                || local
                    .insert(u32::from(c.id), (stage, c, 0u64, 0u64, 0u64))
                    .is_some()
            {
                return Err("invalid exact owner intervals".into());
            }
        }
        for m in approved {
            let &(a, ac, _, _, _) = local.get(&m.from).ok_or("missing exact owner")?;
            let &(b, bc, _, _, _) = local.get(&m.to).ok_or("missing exact helper")?;
            if !ac.v2
                || !bc.v2
                || !a.expected.pool_worker()
                || !b.expected.pool_worker()
                || m.layer < ac.first_layer
                || m.layer > a.last_layer
                || a.expected.mixed_kernel(b.expected) != m.inexact
                || (self.family == Family::Flash
                    && !(a.flash_ipc
                        && b.flash_ipc
                        && a.expected.flash_ipc
                        && b.expected.flash_ipc))
            {
                return Err("invalid exact pool binding".into());
            }
            let block = self.family.routed()[m.layer - 1];
            pools.entry(block).or_insert_with(|| all[&block].clone());
            let pair = pairs.insert((m.from, m.to));
            let ipc = if pair { crate::placement::IPC_BYTES } else { 0 };
            let owner = local.get_mut(&m.from).ok_or("unknown owner")?;
            owner.2 += m.bytes;
            owner.4 += ipc;
            let helper = local.get_mut(&m.to).ok_or("unknown helper")?;
            helper.3 += m.bytes;
            helper.4 += ipc;
            let backend = match b.expected.backend {
                Backend::Hip => "hip",
                Backend::Cuda => "cuda",
                Backend::Sycl => "sycl",
                _ => return Err("unsupported helper".into()),
            }
            .to_string();
            let pci = std::str::from_utf8(&b.pci.0)
                .map_err(|_| "invalid PCI")?
                .to_string();
            let r = reports.entry(a.id).or_default();
            r.placements
                .insert((block, backend.clone(), pci.clone(), m.ids.len()));
            *r.payloads.entry((backend, pci)).or_default() += m.bytes;
        }
        let mut usage = BTreeMap::new();
        for (stage, c, out, incoming, ipc) in local.into_values() {
            if out > stage.weight_bytes {
                return Err("exact payload exceeds weights".into());
            }
            let reserve = if ipc != 0 {
                crate::placement::MARGIN_BYTES
            } else {
                0
            };
            usage.insert(
                c.id,
                crate::admission::usage(c.base_bytes, out, incoming, ipc, reserve, c.capacity)
                    .ok_or("exact budget exceeded")?,
            );
        }
        Ok(ExactBinding {
            pools,
            usage,
            reports,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn worker(backend: Backend) -> Worker<'static> {
        Worker {
            backend,
            arch: match backend {
                Backend::Hip => "synthetic-amd",
                Backend::Cuda => "synthetic-nv",
                _ => "synthetic-other",
            },
            path: Kernel::Matrix,
            int8: true,
            expert_pool_v1: true,
            nano_split_v1: true,
            flash_ipc: true,
        }
    }

    struct Fixture {
        cards: [Stage<'static>; 2],
        native: Vec<Native<'static>>,
        moves: Vec<Move>,
        prices: Vec<Move>,
        model: Family,
        overlap: bool,
    }

    impl Fixture {
        fn new(model: Family, owner: Backend, helper: Backend) -> Self {
            let cards = [owner, helper].map(worker);
            let cards = std::array::from_fn(|i| Stage {
                id: 7 + i as u16,
                // Synthetic identities in a fabricated domain, no discovery.
                pci: Pci::parse(&format!("ffff:fe:{i:02x}.7")).unwrap(),
                last_layer: 4 + i,
                weight_bytes: 8u64 << 30,
                flash_ipc: true,
                expected: cards[i],
            });
            let native = cards
                .iter()
                .enumerate()
                .map(|(i, d)| Native {
                    worker: d.expected,
                    pci: d.pci,
                    ordinal: if owner == helper { i as u16 } else { 0 },
                })
                .collect();
            let m = Move {
                owner: 7,
                helper: 8,
                layer: 4,
                first_expert: 256,
                flash_path: (model == Family::Flash).then_some(Path::PoolV1),
            };
            Self {
                cards,
                native,
                moves: vec![m],
                prices: vec![m],
                model,
                overlap: true,
            }
        }

        fn site(&self) -> Site<'_> {
            Site {
                site: 1,
                family: self.model,
                digest: [4; 32],
                eligible_layout: true,
                coordinator: false,
                overlap: self.overlap,
                stages: &self.cards,
                inventory: &self.native,
                priced_flash_moves: &self.prices,
                inexact_moves: if self.cards[0].expected.mixed_kernel(self.cards[1].expected) {
                    &self.moves
                } else {
                    &[]
                },
            }
        }

        fn request(&self) -> Assignment<'_> {
            Assignment {
                site: 1,
                family: self.model,
                digest: [4; 32],
                moves: &self.moves,
            }
        }

        fn bind(&self) -> Result<Binding> {
            let mut result = self.site().bind(Some(&self.request()))?;
            assert_eq!(result.len(), 1);
            Ok(result.pop().unwrap())
        }
    }

    #[test]
    fn mixed_matching_uses_exact_pool_prices_and_revalidates_incumbents() {
        use crate::{placement, pricing};
        for model in [Family::Nano, Family::Flash] {
            let mut f = Fixture::new(model, Backend::Cuda, Backend::Sycl);
            f.cards[1].last_layer = model.routed().len();
            let mut stages = vec![];
            let coordinator = usize::from(model == Family::Flash);
            if coordinator != 0 {
                stages.push(placement::Stage {
                    device: placement::Device {
                        site: 0,
                        id: 0,
                        pci: None,
                        hip: None,
                    },
                    groups: 1,
                    budget_bytes: 16 << 30,
                    whole_bytes: 10 << 30,
                    withheld_margin_bytes: 0,
                });
            }
            for (i, d) in f.cards.iter().enumerate() {
                stages.push(placement::Stage {
                    device: placement::Device {
                        site: 1,
                        id: d.id.into(),
                        pci: d.pci.packed(),
                        hip: None,
                    },
                    groups: if i == 0 {
                        4 - coordinator
                    } else {
                        model.routed().len() - 4
                    },
                    budget_bytes: 256 << 30,
                    whole_bytes: 224 << 30,
                    withheld_margin_bytes: 0,
                });
            }
            let mut rec = pricing::Record::new(7, pricing::Phase::Verify, 4).unwrap();
            rec.observe(&[0, 1, 2, 3, 4, 256, 257, 258, 259, 260].repeat(4))
                .unwrap();
            let p = pricing::Profile {
                model,
                digest: [4; 32],
                run_id: [1; 16],
                complete: true,
                dropped_batches: 0,
                records: vec![rec],
            };
            let cards = stages
                .iter()
                .map(|s| pricing::Card {
                    site: s.device.site,
                    id: s.device.id,
                    memory_gb_per_s: 500.,
                    compute_tops: 50.,
                    base_ms: None,
                })
                .collect::<Vec<_>>();
            let link = pricing::Link {
                from: coordinator,
                to: coordinator + 1,
                bandwidth_gb_per_s: 32.,
                latency_us: 20.,
                split: Some(pricing::Execution::Overlap),
            };
            let c =
                placement::Catalog::new_mixed(model, &[p], [4; 32], 1, &cards, &[link]).unwrap();
            let fresh = placement::Prior::Fresh;
            assert!(c
                .choose(&stages, fresh)
                .unwrap()
                .unwrap()
                .suffixes()
                .is_empty());
            let plan = c
                .choose_mixed(&stages, fresh, &[f.site()])
                .unwrap()
                .unwrap();
            assert_eq!(plan.path(7), Some(Path::PoolV1));
            assert_eq!(plan.suffixes()[0].first_expert, 256);
            assert!(plan.suffixes()[0].delta_us < if model == Family::Nano { -2 } else { -73 });
            f.native[1].ordinal = 3;
            assert!(c
                .choose_mixed(&stages, placement::Prior::Retain(&plan), &[f.site()])
                .unwrap()
                .is_none());
            f.native[1].worker.expert_pool_v1 = false;
            assert!(c
                .choose_mixed(&stages, fresh, &[f.site()])
                .unwrap()
                .unwrap()
                .suffixes()
                .is_empty());
        }
    }

    #[test]
    fn mixed_vendors_reuse_ordinal_zero_and_preserve_logical_expert_order() {
        for model in [Family::Nano, Family::Flash] {
            for a in [Backend::Hip, Backend::Cuda, Backend::Sycl] {
                for b in [Backend::Hip, Backend::Cuda, Backend::Sycl] {
                    if a == b {
                        continue;
                    }
                    let f = Fixture::new(model, a, b);
                    let binding = f.bind().unwrap();
                    assert_eq!(binding.path, Path::PoolV1);
                    assert_eq!(binding.block, 7);
                    assert_eq!(
                        binding.bytes,
                        256 * if model == Family::Nano {
                            3_342_336
                        } else {
                            11_698_176
                        }
                    );
                    assert_eq!(binding.pool.location(255), Some((0, 255)));
                    assert_eq!(binding.pool.location(256), Some((1, 0)));
                }
            }
        }
    }

    #[test]
    fn exact_report_aggregates_across_layers_and_revalidates_each_move() {
        use crate::exact::{Move, Plan};
        let f = Fixture::new(Family::Flash, Backend::Hip, Backend::Cuda);
        let mut active = [
            Active {
                id: 7,
                first_layer: 1,
                v2: true,
                base_bytes: 10 << 30,
                capacity: 16 << 30,
            },
            Active {
                id: 8,
                first_layer: 5,
                v2: true,
                base_bytes: 10 << 30,
                capacity: 16 << 30,
            },
        ];
        let moves: Vec<_> = [3, 4]
            .into_iter()
            .map(|layer| Move {
                site: 1,
                from: 7,
                to: 8,
                layer,
                ids: vec![0, 7],
                bytes: 2 * 11_698_176,
                inexact: true,
            })
            .collect();
        let plan = Plan {
            model: Family::Flash,
            digest: [4; 32],
            moves: moves.clone(),
            deltas: vec![],
            ipc: vec![],
            cost_us: vec![],
            prefill_us: vec![],
            service_delta_us: vec![],
        };
        let a = f.site().bind_exact(&plan, &active, &moves).unwrap();
        let payload = 4 * 11_698_176;
        assert_eq!(
            a.usage[&8],
            (10 << 30) + payload + crate::placement::IPC_BYTES
        );
        let mut lines: Vec<_> = a
            .pools
            .keys()
            .map(|k| format!("MOENET_EXPERT_PLACED BLOCK {k} TO cuda ffff:fe:01.7 EXPERTS 2"))
            .collect();
        let check = |ls: &Vec<String>| {
            a.check_report(7, &ls.iter().map(String::as_str).collect::<Vec<_>>())
        };
        assert!(check(&lines).is_err());
        lines.push(format!("MOENET_EXPERT_HELPER_MEMORY cuda ffff:fe:01.7 PAYLOAD {payload} WEIGHTS {} SCRATCH {} HOST 0",payload+1,crate::placement::IPC_BYTES-1));
        check(&lines).unwrap();
        lines.push(lines[0].clone());
        assert!(check(&lines).is_err());
        active[1].v2 = false;
        assert!(f.site().bind_exact(&plan, &active, &moves).is_err());
        active[1].v2 = true;
        let mut stale = moves.clone();
        stale[0].ids[0] = 2;
        assert!(f.site().bind_exact(&plan, &active, &stale).is_err());
    }

    #[test]
    fn mixed_grant_is_required_and_bound_to_one_cut() {
        let f = Fixture::new(Family::Nano, Backend::Hip, Backend::Cuda);
        let mut site = f.site();
        let request = f.request();
        site.inexact_moves = &[];
        assert!(site.bind(Some(&request)).is_err());
        let mut stale = f.moves.clone();
        stale[0].first_expert = 224;
        site.inexact_moves = &stale;
        assert!(site.bind(Some(&request)).is_err());
        let same = Fixture::new(Family::Nano, Backend::Hip, Backend::Hip);
        let mut site = same.site();
        site.inexact_moves = &same.moves;
        assert!(site.bind(Some(&same.request())).is_err());
        assert!(Pci::parse("0000:01:20.0").is_err());
    }

    #[test]
    fn pool_precedes_legacy_hip_and_mixed_support_depends_on_model() {
        let mut f = Fixture::new(Family::Nano, Backend::Hip, Backend::Hip);
        assert_eq!(f.bind().unwrap().path, Path::PoolV1);
        f.native[0].worker.expert_pool_v1 = false;
        f.cards[0].expected = f.native[0].worker;
        assert_eq!(f.bind().unwrap().path, Path::DirectHip);
        f.native[0].worker.expert_pool_v1 = true;
        f.cards[0].expected = f.native[0].worker;
        f.cards[1].expected.path = Kernel::DotWave;
        f.native[1].worker = f.cards[1].expected;
        assert_eq!(f.bind().unwrap().path, Path::PoolV1);
        f.native[0].worker.expert_pool_v1 = false;
        f.cards[0].expected = f.native[0].worker;
        assert!(f.bind().is_err());
        let mut f = Fixture::new(Family::Flash, Backend::Hip, Backend::Hip);
        assert_eq!(f.bind().unwrap().path, Path::PoolV1);
        f.moves[0].flash_path = Some(Path::DirectHip);
        assert!(f.bind().is_err());
        f.native[1].worker.expert_pool_v1 = false;
        f.cards[1].expected = f.native[1].worker;
        assert_eq!(f.bind().unwrap().path, Path::DirectHip);
        f.cards[1].flash_ipc = false;
        assert!(f.bind().is_err());
    }

    #[test]
    fn path_capabilities_are_explicit_and_overlap_is_scoped() {
        use Backend::*;
        for backend in [Hip, Cuda, Sycl, Metal, Vulkan] {
            let mut w = worker(backend);
            for path in [
                Kernel::Matrix,
                Kernel::Dot,
                Kernel::DotWave,
                Kernel::Baseline,
            ] {
                w.path = path;
                let ok = match path {
                    Kernel::Matrix | Kernel::Baseline => matches!(backend, Hip | Cuda | Sycl),
                    Kernel::Dot => matches!(backend, Hip | Cuda),
                    Kernel::DotWave => backend == Hip,
                };
                assert_eq!(w.pool_worker(), ok);
            }
            assert!(mixer_overlap(backend, false, true));
            assert!(!mixer_overlap(backend, true, false));
            assert_eq!(
                mixer_overlap(backend, true, true),
                !matches!(backend, Sycl | Metal)
            );
        }
        let mut f = Fixture::new(Family::Nano, Hip, Cuda);
        f.overlap = false;
        assert!(f.bind().is_err());
        assert!(f.site().bind(None).unwrap().is_empty());
        f.overlap = true;
        f.native[1].worker.int8 = false;
        f.cards[1].expected = f.native[1].worker;
        assert!(f.bind().is_err());
    }

    #[test]
    fn reject_aliased_or_stale_inventory_even_for_inactive_aliases() {
        for i in 0..7 {
            let mut f = Fixture::new(Family::Nano, Backend::Hip, Backend::Sycl);
            match i {
                0 => f.native[1].pci = f.native[0].pci,
                1 => f.native[0].ordinal = u16::MAX,
                2 => f.native[1].worker.arch = "changed",
                3 => f.native[1].worker.path = Kernel::Baseline,
                4 => f.native.push(Native {
                    pci: Pci::parse("ffff:fe:03.7").unwrap(),
                    ..f.native[0]
                }),
                5 => f.cards[0].weight_bytes = 1,
                _ => f.moves[0].first_expert = 35,
            }
            assert!(f.bind().is_err());
        }
        for invalid in ["metal:0", "ffff:fe:01.8", "FFFF:FE:01.7", "ffff:fe:01"] {
            assert!(Pci::parse(invalid).is_err());
        }
    }

    #[test]
    fn flash_excludes_coordinator_and_bounds_pool_scratch() {
        let f = Fixture::new(Family::Flash, Backend::Cuda, Backend::Sycl);
        let mut site = f.site();
        assert!(!site.worker_overlap(Backend::Sycl, false));
        let binding = f.bind().unwrap();
        let check = |scratch| binding.check_allocation(7, 256, binding.bytes, scratch);
        assert!(check(0).is_err());
        assert!(check(16 << 20).is_ok());
        assert!(check((16 << 20) + 1).is_err());
        site.coordinator = true;
        assert!(site.bind(Some(&f.request())).is_err());
    }

    #[test]
    fn flash_requires_local_price_approval_for_exact_direction_and_cut() {
        let mut f = Fixture::new(Family::Flash, Backend::Cuda, Backend::Sycl);
        f.overlap = false;
        assert!(f.bind().is_ok());
        f.prices[0].owner = 8;
        f.prices[0].helper = 7;
        assert!(f.bind().is_err());
        f.prices[0] = f.moves[0];
        f.moves[0].first_expert = 224;
        assert!(f.bind().is_err());
        f.moves[0] = f.prices[0];
        let mut r = f.request();
        r.digest = [7; 32];
        assert!(f.site().bind(Some(&r)).is_err());
        r.digest = [4; 32];
        r.site = 2;
        assert!(f.site().bind(Some(&r)).is_err());
    }
}
