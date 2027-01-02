//! Shard whole experts. Keep routing and combination on the owner. Transfer
//! raw bytes only, without re-quantizing intermediate values on the CPU.
use super::*;
#[path = "tensor.rs"]
mod tensor;
pub(super) use tensor::Parallel;

const ABSENT: u32 = u32::MAX;
const REMOTE: usize = usize::MAX;
const UP: &str = "ffn_up_exps.weight";
const DOWN: &str = "ffn_down_exps.weight";
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Transfer {
    #[default]
    Auto,
    Peer,
    Staged,
}

impl Transfer {
    // Decide before probing. Even a small marker copy can block a second
    // card on the same fabric. Only an explicit peer request opts HIP in.
    fn policy(self, a_hip: bool, b_hip: bool) -> Self {
        match self {
            Self::Auto if a_hip || b_hip => Self::Staged,
            other => other,
        }
    }

    pub(super) fn between(self, a: &Gpu, b: &Gpu) -> Self {
        self.policy(a.is_hip(), b.is_hip())
    }

    // Only a clean unsupported result can fall back to staging. An error
    // may indicate a partially submitted copy, and must abort the request.
    pub(super) fn direct(
        self,
        attempt: impl FnOnce() -> Result<bool>,
        unavailable: &'static str,
    ) -> Result<bool> {
        match self {
            Self::Staged => Ok(false),
            _ if attempt()? => Ok(true),
            Self::Peer => Err(unavailable.into()),
            Self::Auto => Ok(false),
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Traffic {
    direct: u64,
    staged: u64,
    saved: u64,
    tiles: u64,
}
struct Part {
    transfer: Transfer,
    traffic: std::cell::Cell<Traffic>,
    device: usize,
    ids: Vec<usize>,
    matrices: BTreeMap<&'static str, Matrix>,
}

pub(super) struct Split {
    parts: Vec<Part>,
    slots: [(usize, u32); 512],
    // Only the owner can page. Helpers keep their explicitly assigned banks.
    pager: Option<resident::Resident>,
}
impl Split {
    fn new() -> Self {
        Self {
            parts: vec![Part {
                device: 0,
                transfer: Transfer::Auto,
                traffic: Default::default(),
                ids: vec![],
                matrices: BTreeMap::new(),
            }],
            slots: [(0, ABSENT); 512],
            pager: None,
        }
    }
    fn assign(&mut self, device: usize, ids: &[usize]) -> Result<()> {
        if ids.is_empty() || ids.len() > 512 {
            return Err("invalid helper expert count".into());
        }
        for (slot, &id) in ids.iter().enumerate() {
            let dst = self.slots.get_mut(id).ok_or("invalid helper expert id")?;
            if dst.1 != ABSENT {
                return Err("overlapping expert assignment".into());
            }
            *dst = (device, slot as u32);
        }
        self.parts.push(Part {
            device,
            transfer: Transfer::Auto,
            traffic: Default::default(),
            ids: ids.to_vec(),
            matrices: BTreeMap::new(),
        });
        Ok(())
    }
    fn complete(&mut self) {
        let owner = &mut self.parts[0];
        for (id, slot) in self.slots.iter_mut().enumerate() {
            if slot.1 == ABSENT {
                *slot = (0, owner.ids.len() as u32);
                owner.ids.push(id);
            }
        }
    }
    pub(super) fn prepare(
        stage: &Stage,
        f: Family,
        edges: &Borders,
    ) -> Result<BTreeMap<usize, Self>> {
        let mut splits = Self::place(&stage.helpers, |b| {
            (stage.first..stage.end).contains(&b)
                && f.routed().contains(&b)
                && !stage.offloaded.iter().any(|r| r.contains(&b))
        })?;
        for (edge, sender) in [(&edges.incoming, false), (&edges.outgoing, true)] {
            if let Some(session) = edge {
                let split = splits.entry(session.block()).or_insert_with(Self::new);
                split.restrict(session.held(), sender, stage.slots_of(session.block()))?;
            }
        }
        Ok(splits)
    }
    fn restrict(&mut self, held: &[u32], sender: bool, limit: Option<usize>) -> Result<()> {
        let owner = &mut self.parts[0].ids;
        owner.clear();
        for (id, slot) in self.slots.iter_mut().enumerate() {
            let first = held.binary_search(&(id as u32)).is_ok();
            if first != sender {
                if slot.0 != 0 {
                    return Err("border expert also assigned to local helper".into());
                }
                *slot = (REMOTE, ABSENT);
            } else if slot.0 == 0 {
                *slot = (0, owner.len() as u32);
                owner.push(id);
            }
        }
        if owner.is_empty() {
            return Err("border owner retains no experts".into());
        }
        if let Some(n) = limit.filter(|&n| n < owner.len()) {
            self.pager = Some(resident::Resident::new(n)?);
            // The paging source addresses the original GGUF, even when the
            // static layout would have used densely renumbered expert slots.
            for &id in owner.iter() {
                self.slots[id].1 = id as u32;
            }
        }
        Ok(())
    }
    pub(super) fn draft(helpers: &[Helper], block: usize) -> Result<Option<Self>> {
        Ok(Self::place(helpers, |b| b == block)?.remove(&block))
    }
    fn place(helpers: &[Helper], allowed: impl Fn(usize) -> bool) -> Result<BTreeMap<usize, Self>> {
        let mut splits = BTreeMap::new();
        for (i, h) in helpers.iter().enumerate() {
            if h.half_width {
                return Err("half_width is not available here".into());
            }
            if h.blocks.is_empty() && !h.tensor_parallel {
                return Err("empty helper plan".into());
            }
            for (&b, ids) in &h.blocks {
                if !allowed(b) {
                    return Err("helper assigned outside routed stage".into());
                }
                let split = splits.entry(b).or_insert_with(Self::new);
                split.assign(i + 1, ids)?;
                split.parts.last_mut().unwrap().transfer = h.transfer;
            }
        }
        for s in splits.values_mut() {
            s.complete();
        }
        Ok(splits)
    }
    pub(super) fn shares(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.parts.iter().map(|p| {
            let count = if p.device == 0 {
                self.pager
                    .as_ref()
                    .map_or(p.ids.len(), |cache| cache.slots())
            } else {
                p.ids.len()
            };
            (p.device, count)
        })
    }
    /// True if this source does not need any static upload.
    pub(super) fn add_paged(
        &mut self,
        owner: &mut Engine,
        file: &Gguf,
        name: &str,
        t: &Shape,
    ) -> Result<bool> {
        if let Some(pager) = &mut self.pager {
            pager.add(owner, file, name, t)?;
            return Ok(self.parts.len() == 1);
        }
        Ok(false)
    }
    pub(super) fn upload(
        &mut self,
        engines: &mut [Engine],
        shape: &Shape,
        kind: u32,
        data: &[u8],
    ) -> Result<()> {
        for part in &mut self.parts {
            if !part.ids.is_empty() && !(part.device == 0 && self.pager.is_some()) {
                let m = engines[part.device].upload(shape, kind, data, Some(&part.ids))?;
                part.matrices.insert(shape.name, m);
            }
        }
        Ok(())
    }
    fn locations(&self, ids: &[u8]) -> Result<Vec<(usize, u32)>> {
        ids.chunks_exact(4)
            .map(|b| {
                let id = u32::from_le_bytes(b.try_into().unwrap());
                self.slots
                    .get(id as usize)
                    .copied()
                    .ok_or("invalid GPU route".into())
            })
            .collect()
    }

    pub(super) fn audit(&self, id: usize) {
        if let Some(pager) = &self.pager {
            pager.audit(id);
        }
        for part in &self.parts[1..] {
            let t = part.traffic.get();
            eprintln!("expert_exchange,block,{id},helper,{},tiles,{},peer_bytes,{},staged_bytes,{},product_bytes_saved,{}",part.device-1,t.tiles,t.direct,t.staged,t.saved);
        }
    }
    // Only ids cross to the scheduler. Issue every independent expert shard
    // before the owner runs the mixer. Remapping changes no probability or rank.
    pub(super) fn submit(
        &self,
        owner: &mut Engine,
        helpers: &mut [Engine],
        rows: u32,
        width: u32,
    ) -> Result<Pending> {
        let jobs = rows.checked_mul(10).ok_or("job overflow")?;
        exchange_bounds::packet_span(jobs, 1, width).ok_or("invalid exchange shape")?;
        let mut raw_ids = vec![0; jobs as usize * 4];
        owner
            .gpu
            .read(owner.arena, owner.s.ids as usize * 4, &mut raw_ids)?;
        self.submit_ids(owner, helpers, rows, width, raw_ids)
    }

    // A border already has the route on the host. Do not round-trip the
    // original IDs through the owner, or run its gate a second time.
    pub(super) fn submit_ids(
        &self,
        owner: &mut Engine,
        helpers: &mut [Engine],
        rows: u32,
        width: u32,
        mut raw_ids: Vec<u8>,
    ) -> Result<Pending> {
        let jobs = rows.checked_mul(10).ok_or("job overflow")?;
        exchange_bounds::packet_span(jobs, 1, width).ok_or("invalid exchange shape")?;
        if raw_ids.len() != jobs as usize * 4 {
            return Err("incomplete expert route".into());
        }
        let locations = self.locations(&raw_ids)?;
        let mut pending = Pending {
            local: false,
            paged: None,
            rows,
            width,
            packets: vec![],
        };
        let mut cache = Vec::new();
        for (idx, part) in self.parts.iter().enumerate().rev() {
            let mut slots = Vec::new();
            for (j, (dst, &(lane, slot))) in raw_ids.chunks_exact_mut(4).zip(&locations).enumerate()
            {
                let code = if lane == part.device {
                    slots.extend_from_slice(&(j as u32).to_le_bytes());
                    slot
                } else {
                    ABSENT
                };
                dst.copy_from_slice(&code.to_le_bytes());
            }
            if slots.is_empty() {
                continue;
            }
            if idx == 0 {
                pending.local = true;
                if self.pager.is_some() {
                    pending.paged = Some(raw_ids);
                    break;
                }
                owner
                    .gpu
                    .write(owner.arena, owner.s.ids as usize * 4, &raw_ids)?;
                continue;
            }
            let (full, bytes) = exchange_bounds::packet_span(jobs, (slots.len() / 4) as u32, width)
                .ok_or("invalid helper packet")?;
            let h = &mut helpers[part.device - 1];
            h.gpu.write(h.arena, h.s.ids as usize * 4, &raw_ids)?;
            h.gpu.write(h.arena, h.s.logits as usize * 4, &slots)?;
            part.copy(h, h.s.latent, owner, owner.s.latent, full / 10, &mut cache)?;
            h.experts(&part.matrices[UP], &part.matrices[DOWN], rows)?;
            h.packet("peer_pack", width, bytes)?;
            h.gpu.flush()?;
            let mut traffic = part.traffic.get();
            traffic.tiles += 1;
            traffic.saved += (full - bytes) as u64;
            part.traffic.set(traffic);
            pending.packets.push((idx, slots, bytes));
        }
        Ok(pending)
    }
    pub(super) fn collect(
        &self,
        owner: &mut Engine,
        helpers: &mut [Engine],
        pending: Pending,
    ) -> Result<()> {
        if pending.local {
            if let Some(pager) = &self.pager {
                pager.run_masked(
                    owner,
                    pending.rows,
                    pending
                        .paged
                        .as_deref()
                        .ok_or("missing border page route")?,
                )?;
            } else {
                let m = &self.parts[0].matrices;
                owner.experts(&m[UP], &m[DOWN], pending.rows)?;
            }
        }
        owner.gpu.flush()?;
        for (idx, slots, bytes) in pending.packets {
            let part = &self.parts[idx];
            let h = &mut helpers[part.device - 1];
            // Router logits and the up-projection workspace are dead here.
            owner
                .gpu
                .write(owner.arena, owner.s.logits as usize * 4, &slots)?;
            part.copy(owner, owner.s.hidden, h, h.s.hidden, bytes, &mut vec![])?;
            owner.packet("peer_scatter", pending.width, bytes)?;
        }
        Ok(())
    }
}

pub(super) struct Pending {
    local: bool,
    paged: Option<Vec<u8>>,
    rows: u32,
    width: u32,
    packets: Vec<(usize, Vec<u8>, usize)>,
}
impl Engine {
    // Exercise both directions before admitting a strict plan, including
    // cold experts. Never silently retry a failed or corrupt transfer.
    pub(super) fn admit_helpers(engines: &mut [Self], helpers: &[Helper]) -> Result<()> {
        let (owner, rest) = engines.split_first_mut().ok_or("missing expert owner")?;
        if rest.len() != helpers.len() {
            return Err("wrong helper count".into());
        }
        for (h, plan) in rest.iter_mut().zip(helpers) {
            let policy = plan.transfer.between(&owner.gpu, &h.gpu);
            if policy == Transfer::Staged {
                continue;
            }
            for forward in [true, false] {
                let (dst, src) = if forward {
                    (&mut *h, &mut *owner)
                } else {
                    (&mut *owner, &mut *h)
                };
                let mark: Vec<_> = [0x80000000u32, 1, 0x7f800001, 0xff800000]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                src.gpu.write(src.arena, 0, &mark)?;
                let mut got = [0; 16];
                dst.gpu.write(dst.arena, 0, &got)?;
                if !policy.direct(
                    || {
                        dst.gpu
                            .try_peer_copy((dst.arena, 0), &mut src.gpu, (src.arena, 0), 16)
                    },
                    "required expert peer link unavailable",
                )? {
                    continue;
                }
                dst.gpu.read(dst.arena, 0, &mut got)?;
                if got != mark.as_slice() {
                    return Err("expert peer probe failed".into());
                }
            }
        }
        Ok(())
    }

    pub(super) fn packet(&mut self, name: &str, width: u32, bytes: usize) -> Result<()> {
        let words = (bytes / 4) as u32;
        self.op(
            name,
            words.div_ceil(256),
            &[self.s.logits, self.s.products, width, words, self.s.hidden],
        )
    }
}
impl Part {
    fn copy(
        &self,
        dst: &mut Engine,
        to: u32,
        src: &mut Engine,
        from: u32,
        bytes: usize,
        host: &mut Vec<u8>,
    ) -> Result<()> {
        let mut traffic = self.traffic.get();
        let out = (dst.arena, to as usize * 4);
        let input = (src.arena, from as usize * 4);
        if self.transfer.between(&dst.gpu, &src.gpu).direct(
            || dst.gpu.try_peer_copy(out, &mut src.gpu, input, bytes),
            "required GPU peer transfer unavailable",
        )? {
            traffic.direct += bytes as u64;
        } else {
            // Fan-out reads the immutable source only once per tile. Each
            // helper return has a distinct host buffer. Never retry errors.
            if host.is_empty() {
                host.resize(bytes, 0);
                src.gpu.read(input.0, input.1, host)?;
            }
            dst.gpu.write(out.0, out.1, host)?;
            traffic.staged += bytes as u64;
        }
        self.traffic.set(traffic);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hip_auto_skips_the_probe_and_dma_in_either_direction() -> Result<()> {
        for transfer in [None, Some("auto"), Some("staged"), Some("peer")] {
            let mut stage = serde_json::json!({
                "first": 3, "end": 4,
                "device":{"backend":"hip","index":0,"product":"gpu","budget_mib":4000},
                "helpers":[{"tensor_parallel":true,"blocks":{"3":[1,2]},
                    "device":{"backend":"hip","index":1,"product":"gpu","budget_mib":4000}}]
            });
            if let Some(t) = transfer {
                stage["transfer"] = t.into();
                stage["helpers"][0]["transfer"] = t.into();
            }
            let stage: Stage = serde_json::from_value(stage).unwrap();
            let split = Split::prepare(&stage, Family::Nano, &Borders::default())?;
            let draft = Split::draft(&stage.helpers, 3)?.unwrap();
            for requested in [
                stage.transfer,
                stage.helpers[0].transfer,
                split[&3].parts[1].transfer,
                draft.parts[1].transfer,
            ] {
                for (a, b) in [(true, true), (true, false), (false, true)] {
                    let link = requested.policy(a, b);
                    if transfer == Some("peer") {
                        assert_eq!(link, Transfer::Peer);
                        assert!(link.direct(|| Ok(true), "missing")?);
                        assert!(link.direct(|| Ok(false), "missing").is_err());
                    } else {
                        assert_eq!(link, Transfer::Staged);
                        assert!(!link.direct(|| panic!("unexpected HIP peer access"), "missing")?);
                        assert_eq!(Segment::resolve(link, || panic!())?, Transfer::Staged);
                    }
                }
                assert_eq!(requested.policy(false, false), requested);
            }
        }
        Ok(())
    }

    #[test]
    fn peer_failure_is_never_retried_through_staging() {
        for policy in [Transfer::Auto, Transfer::Peer] {
            assert_eq!(
                policy.direct(|| Err("DMA failed".into()), "missing"),
                Err("DMA failed".into())
            );
        }
        assert_eq!(Transfer::Auto.direct(|| Ok(false), "missing"), Ok(false));
        assert_eq!(Transfer::Auto.direct(|| Ok(true), "missing"), Ok(true));
    }

    #[test]
    fn border_slots_cover_each_expert_on_exactly_one_card() -> Result<()> {
        let held = (0..512).filter(|i| i % 3 == 1).collect::<Vec<_>>();
        let helper = [509, 3, 0];
        for limit in [None, Some(1), Some(200), Some(512)] {
            let mut first = Split::new();
            first.restrict(&held, true, limit)?;
            let mut second = Split::new();
            second.assign(1, &helper)?;
            second.complete();
            second.restrict(&held, false, limit)?;
            for id in 0..512 {
                let (a, b) = (first.slots[id], second.slots[id]);
                let on_first = held.contains(&(id as u32));
                let (active, inactive, map) = if on_first {
                    (a, b, &first)
                } else {
                    (b, a, &second)
                };
                assert_eq!(inactive, (REMOTE, ABSENT));
                let (dev, slot) = active;
                if let Some(index) = helper.iter().position(|&v| v == id) {
                    assert_eq!(active, (1, index as u32));
                } else {
                    assert_eq!(dev, 0);
                    if map.pager.is_some() {
                        assert_eq!(slot as usize, id);
                    } else {
                        assert_eq!(map.parts[0].ids[slot as usize], id);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn splits_preserve_helper_order_and_cover_every_slot() {
        let mut s = Split::new();
        s.assign(1, &[511, 0, 27]).unwrap();
        s.assign(3, &[100, 44]).unwrap();
        s.complete();
        for (logical, &(lane, slot)) in s.slots.iter().enumerate() {
            let part = s.parts.iter().find(|p| p.device == lane).unwrap();
            assert_eq!(part.ids[slot as usize], logical);
        }
        let jobs: Vec<_> = [0u32, 24, 511, 44, 511]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        assert_eq!(
            s.locations(&jobs).unwrap(),
            [(1, 1), (0, 23), (1, 0), (3, 1), (1, 0)]
        );
        assert!(s.locations(&512u32.to_le_bytes()).is_err());
    }
    #[test]
    fn full_delegation_and_bad_maps() {
        let mut s = Split::new();
        assert!(s.assign(1, &[]).is_err());
        assert!(s.assign(1, &[512]).is_err());
        assert!(Split::new().assign(1, &[23, 23]).is_err());
        s.assign(1, &(0..512).rev().collect::<Vec<_>>()).unwrap();
        assert!(s.assign(2, &[7]).is_err());
        s.complete();
        assert!(s.parts[0].ids.is_empty());
        assert_eq!(s.slots[0], (1, 511));
    }

    // This ignored test deliberately uses two contexts on ONE physical GPU.
    // It tests the transfer path independently of production PCI admission.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires idle CUDA GPU with two contexts"]
    fn cuda_helper_roundtrip() -> Result<()> {
        let index = std::env::var("MOENET_CUDA_DEVICE")
            .unwrap_or_else(|_| "0".into())
            .parse()
            .map_err(|_| "invalid ordinal")?;
        let rows = 16;
        let plan = layout(
            0..0,
            Family::Nano,
            Limits {
                capacity: 4096,
                max_rows: rows,
                max_rollback: 7,
                max_bytes: u64::MAX,
            },
        )?;
        let open = || -> Result<Engine> {
            let mut gpu = Gpu::open("cuda", index)?;
            if gpu.free_bytes().unwrap_or(0) < 3 << 30 {
                return Err("insufficient headroom".into());
            }
            crate::arena_map::publish(plan.words)?;
            let arena = gpu.alloc(plan.words as usize * 4)?;
            let dummy = gpu.alloc(4)?;
            Ok(Engine {
                gpu,
                arena,
                dummy,
                s: plan.s,
                taps: None,
                ggml: false,
                dispatches: 0,
                shared_from: 0,
                fusion: Default::default(),
                chain: None,
                carry: Default::default(),
                fed: None,
                pool: None,
                matrix: false,
            })
        };
        let mut engines = [open()?, open()?];
        // Route repeated, interleaved jobs plus contiguous helper runs.
        let ids: Vec<_> = (0..rows * 10)
            .flat_map(|i| (((i * 7) % 19) as u32).to_le_bytes())
            .collect();
        let latent: Vec<_> = (0..rows * 32)
            .map(|i| ((i * 17 % 73) as f32 - 31.0) * 0.025)
            .collect();
        let weights: Vec<_> = (0..512 * 32 * 32)
            .map(|i| ((i * 13 % 31) as f32 - 15.0) * 0.0125)
            .collect();
        let shape = Shape {
            name: UP,
            k: 32,
            n: 32,
            m: 512,
            linear: true,
        };
        let full = engines[0].upload(&shape, 0, raw(&weights), None)?;
        let mut split = Split::new();
        split.assign(1, &[18, 4, 7, 3, 14, 0, 11, 17, 5])?;
        split.complete();
        split.upload(&mut engines, &shape, 0, raw(&weights))?;
        split.upload(
            &mut engines,
            &Shape {
                name: DOWN,
                ..shape
            },
            0,
            raw(&weights),
        )?;
        let (owner, helpers) = engines.split_first_mut().unwrap();
        let s = plan.s;
        owner
            .gpu
            .write(owner.arena, s.latent as usize * 4, raw(&latent))?;
        owner.gpu.write(owner.arena, s.ids as usize * 4, &ids)?;
        owner.experts(&full, &full, rows as u32)?;
        let mut expected = vec![0; rows * 10 * 32 * 4];
        owner
            .gpu
            .read(owner.arena, s.products as usize * 4, &mut expected)?;
        assert!(expected.iter().any(|&v| v != 0));
        for matrix in [false, true] {
            if matrix && owner.gpu.matrix_info().is_none() {
                continue;
            }
            owner.matrix = matrix;
            helpers[0].matrix = matrix;
            let mut output = vec![0xff; expected.len()];
            owner.gpu.write(owner.arena, s.ids as usize * 4, &ids)?;
            owner
                .gpu
                .write(owner.arena, s.products as usize * 4, &output)?;
            let tile = split.submit(owner, helpers, rows as u32, 32)?;
            split.collect(owner, helpers, tile)?;
            let t = split.parts[1].traffic.get();
            assert!(t.saved > 0 && t.staged > 0 && t.direct == 0);
            owner
                .gpu
                .read(owner.arena, s.products as usize * 4, &mut output)?;
            assert_eq!(output.iter().zip(&expected).position(|(x, y)| x != y), None);
        }
        owner.gpu.write(owner.arena, s.ids as usize * 4, &ids)?;
        split.parts[1].transfer = Transfer::Peer;
        assert!(
            matches!(split.submit(owner,helpers,rows as u32,32),Err(e) if e.contains("required GPU peer"))
        );
        Ok(())
    }
}
