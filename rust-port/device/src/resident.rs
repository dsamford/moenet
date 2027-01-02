//! Optional per-layer expert paging. Compute and probability reduction stay
//! on the original GPU path. Only route IDs and missing encoded matrices
//! cross the host link. Helper-sharded layers retain static placement.
use super::*;
use moenet_reference::gguf::DeviceBank;
use std::{
    cell::{Cell, RefCell},
    time::Instant,
};

const UP: &str = "ffn_up_exps.weight";
const DOWN: &str = "ffn_down_exps.weight";
const ABSENT: u32 = u32::MAX;

#[cfg(feature = "cuda")]
fn staging_enabled() -> Result<bool> {
    static SETTING: std::sync::OnceLock<Result<bool>> = std::sync::OnceLock::new();
    SETTING
        .get_or_init(|| {
            match crate::driver::selection::explicit("MOENET_CUDA_STAGING")?.as_deref() {
                None | Some("0") => Ok(false),
                Some("1") => Ok(true),
                _ => Err("MOENET_CUDA_STAGING must be auto, 0 or 1".into()),
            }
        })
        .clone()
}

#[cfg(test)]
#[path = "resident_tests.rs"]
mod tests;

/// Both the eager loader and the runtime pager use this exact packer.
/// Source and destination are byte offsets except for the GPU arena base.
pub(super) struct Upload {
    group: usize,
    available: usize,
    pack: Option<[u32; 32]>,
    tile_bytes: usize,
}

impl Upload {
    pub(super) fn new(
        engine: &Engine,
        t: &Shape,
        kind: u32,
        size: usize,
        paging: bool,
    ) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let packed = engine.matrix
            && matches!(&engine.gpu, Gpu::Cuda(_))
            && (is_int8(kind) || kind == 39)
            && t.n.is_multiple_of(8);
        #[cfg(not(feature = "cuda"))]
        let packed = false;
        // Dense and vocabulary Q8_0 share the exact checked CUDA upload
        // extents. Only the byte permutation and group width differ.
        let profile = if t.name == "output.weight" {
            crate::driver::r9700::VOCAB
        } else {
            crate::driver::r9700::DENSE
        };
        let amd_q8 = engine.matrix
            && engine.gpu.gfx1201(profile)
            && is_int8(kind)
            && !paging
            && t.m == 1
            && t.k > 0
            // The latent rows of 768 come with the wide kernels.
            && t.k.is_multiple_of(if engine.gpu.gfx1201(crate::driver::r9700::WIDE) {
                256
            } else {
                512
            })
            && t.n > 0
            && t.n.is_multiple_of(if t.k.is_multiple_of(512) { 16 } else { 32 });
        let amd_mx = engine.matrix
            && engine.gpu.gfx1201(crate::driver::r9700::EXPERTS)
            && matches!(t.name, UP | DOWN)
            && kind == 39
            && t.k > 0
            && t.k.is_multiple_of(256)
            && t.n > 0
            && t.n.is_multiple_of(16);
        let amd = amd_q8 || amd_mx;
        let intel_q8 = engine.matrix
            && engine.gpu.intel(crate::driver::intel::DENSE)
            && is_int8(kind)
            && !paging
            && t.m == 1
            && t.k > 0
            && t.k.is_multiple_of(64)
            && t.n > 0
            && t.n.is_multiple_of(64);
        let intel_mx = engine.matrix
            && engine.gpu.intel(crate::driver::intel::EXPERTS)
            && matches!(t.name, UP | DOWN)
            && kind == 39
            && t.k > 0
            && t.k.is_multiple_of(64)
            && t.n > 0
            && t.n.is_multiple_of(32);
        let intel = intel_q8 || intel_mx;
        // `rough_exact` reads the output matrix in the file's layout.
        let apple = engine.matrix
            && t.name != "output.weight"
            && (kind != 39 || matches!(t.name, UP | DOWN))
            && (kind == 39 || t.m == 1)
            && crate::driver::metal::packs(engine.gpu.apple(), kind, t.k, t.n, paging);
        if !packed && !amd && !intel && !apple {
            return Ok(Self {
                group: 1,
                available: 32 << 20,
                pack: None,
                tile_bytes: 0,
            });
        }
        let s = engine.s;
        // The loader can borrow the arena prefix before the first input.
        // Packed expert paging borrows its own down codes and scales before
        // grouping each wave. Neither attention nor prior products are touched.
        let private = s.expert.filter(|_| paging && amd_mx);
        let (base, available) = if let Some(a) = private {
            (
                a.codes,
                upload_bounds::paging_room(a.codes, a.mapped_ids - a.codes, a.mapped_ids)
                    .ok_or("invalid private expert repack region")?,
            )
        } else if paging {
            (
                s.partials,
                upload_bounds::paging_room(s.partials, s.partial_words, s.products)
                    .ok_or("invalid expert repack region")?,
            )
        } else {
            (0, (s.partials as usize * 4).min(32 << 20))
        };
        let tile_rows = if t.n.is_multiple_of(16) { 16 } else { 8 };
        let tile_bytes = tile_rows * if kind == 39 { 17 } else { 34 };
        let group = (t.k / 32) * tile_bytes;
        if group == 0
            || group > available
            || !t.k.is_multiple_of(32)
            || group.checked_mul(t.n / tile_rows) != Some(size)
        {
            return Err("invalid matrix upload geometry".into());
        }
        // One group of amd_pack_q8 takes sixteen tiles. Rows of 768 give 24
        // per panel, so a chunk must hold an even number of panels.
        let group = if apple {
            group * 4
        } else if amd_q8 && !t.k.is_multiple_of(512) {
            group * 2
        } else {
            group
        };
        if group > available {
            return Err("matrix upload chunk exceeds the arena".into());
        }
        let mut p = [0; 32];
        p[1] = (t.k / 32) as u32;
        p[3] = kind;
        p[4] = tile_rows as u32;
        p[5] = base;
        p[6] = if apple {
            3
        } else if intel {
            2
        } else {
            u32::from(amd)
        };
        Ok(Self {
            group,
            available,
            pack: Some(p),
            tile_bytes,
        })
    }

    pub(super) fn amd_packed(&self) -> bool {
        self.pack.as_ref().is_some_and(|p| p[6] == 1)
    }

    pub(super) fn intel_packed(&self) -> bool {
        self.pack.as_ref().is_some_and(|p| p[6] == 2)
    }

    pub(super) fn apple_packed(&self) -> bool {
        self.pack.as_ref().is_some_and(|p| p[6] == 3)
    }

    pub(super) fn write(
        &self,
        engine: &mut Engine,
        buffer: u32,
        bytes: usize,
        offset: usize,
        source: &[u8],
    ) -> Result<usize> {
        let end = upload_bounds::bank_advance(bytes, offset, offset, source.len())
            .ok_or("invalid weight upload interval")?;
        let mut pos = 0;
        while pos < source.len() {
            lifetime::boundary()?;
            let len = upload_bounds::pack_chunk(self.group, self.available, source.len(), pos)
                .ok_or("invalid weight bank chunk")?;
            let chunk = &source[pos..pos + len];
            if let Some(mut p) = self.pack {
                let (base, tiles) =
                    upload_bounds::pack_tiles(self.tile_bytes, offset + pos, len, bytes)
                        .ok_or("invalid packed weight bank range")?;
                p[0] = tiles;
                p[2] = base;
                engine.gpu.write(engine.arena, p[5] as usize * 4, chunk)?;
                let mut threads = 256;
                let (name, groups) = if self.apple_packed() {
                    // Four tiles of 16 outputs are one of 64.
                    if !tiles.is_multiple_of(4) || !base.is_multiple_of(4) {
                        return Err("misaligned packed Apple upload".into());
                    }
                    (p[0], p[2]) = (tiles / 4, base / 4);
                    threads = crate::driver::metal::THREADS;
                    (crate::driver::metal::packer(p[3]), p[0])
                } else if self.intel_packed() {
                    if !tiles.is_multiple_of(2) {
                        return Err("misaligned packed Intel upload".into());
                    }
                    threads = crate::driver::intel::THREADS;
                    let name = if p[3] == 39 {
                        "intel_pack_mx"
                    } else {
                        "intel_pack_q8"
                    };
                    (name, tiles / 2)
                } else if self.amd_packed() && p[3] == 39 {
                    if !tiles.is_multiple_of(8) || !base.is_multiple_of(8) {
                        return Err("misaligned packed MXFP4 upload".into());
                    }
                    let g = if engine.gpu.gfx1201(crate::driver::r9700::PACK) {
                        graph::bounds::expert_grid(tiles / 8, 256)
                    } else {
                        tiles / 8
                    };
                    ("amd_pack_mx", g)
                } else if self.amd_packed() {
                    if !tiles.is_multiple_of(16) || !base.is_multiple_of(16) || p[5] != 0 {
                        return Err("misaligned packed Q8 upload".into());
                    }
                    ("amd_pack_q8", tiles / 16)
                } else {
                    ("matrix_pack", tiles.div_ceil(8))
                };
                engine
                    .gpu
                    .launch(name, groups, threads, buffer, engine.arena, &p)?;
            } else {
                engine.gpu.write(buffer, offset + pos, chunk)?;
            }
            pos += len;
        }
        Ok(end)
    }
}

struct Source {
    file: DeviceBank,
    size: usize,
    matrix: Matrix,
    upload: Upload,
    /// Host block with the first experts in the card's layout, and how many.
    kept: Option<(u32, usize)>,
    /// Each expert in the store of the other backends.
    held: Vec<Option<expert_store::Place>>,
    /// Uploads and nanoseconds, from page-locked memory, from another card
    /// and from the file.
    came: Cell<[[u64; 2]; 3]>,
}

/// Wait around every upload, so that the reported times are those of the
/// copies. Without it they only cover the host's part. Slower.
fn timed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MOENET_STORE_TIMES").is_some_and(|v| v == "1"))
}

impl Source {
    #[cfg(feature = "cuda")]
    fn fill(&self, engine: &mut Engine, id: usize, slot: u32, scratch: &mut Vec<u8>) -> Result<()> {
        self.fill_into(&self.matrix, engine, id, slot, scratch, None)
    }

    fn fill_into(
        &self,
        matrix: &Matrix,
        engine: &mut Engine,
        id: usize,
        slot: u32,
        scratch: &mut Vec<u8>,
        _staged: Option<(usize, u32)>,
    ) -> Result<()> {
        let bank = matrix.bank(slot)?;
        let offset = (slot - bank.first) as usize * self.size;
        if timed() {
            engine.gpu.finish()?;
        }
        let began = Instant::now();
        let held = self.held.get(id).copied().flatten();
        #[cfg(feature = "cuda")]
        let stored = held.is_some() || self.kept.is_some_and(|(_, n)| id < n);
        #[cfg(not(feature = "cuda"))]
        let stored = held.is_some();
        let result = if let Some(from) = held {
            engine
                .gpu
                .store_load((bank.buffer, offset), (from.block, from.at), self.size)
        } else {
            self.fill_bank(bank, engine, id, offset, scratch, _staged)
        };
        result?;
        if timed() {
            engine.gpu.finish()?;
        }
        let mut came = self.came.get();
        let c = &mut came[match held {
            Some(place) if place.beside => 1,
            _ if stored => 0,
            _ => 2,
        }];
        *c = [c[0] + 1, c[1] + began.elapsed().as_nanos() as u64];
        self.came.set(came);
        Ok(())
    }

    fn fill_bank(
        &self,
        bank: &Bank,
        engine: &mut Engine,
        id: usize,
        offset: usize,
        scratch: &mut Vec<u8>,
        _staged: Option<(usize, u32)>,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let (Some((block, kept)), Some(gpu)) = (self.kept, engine.gpu.cuda_mut()) {
            if id < kept {
                return gpu.store_load((bank.buffer, offset), (block, id * self.size), self.size);
            }
        }
        let data = self.file.encoded(id, scratch)?;
        if data.len() != self.size {
            return Err("wrong encoded expert extent".into());
        }
        let bytes = (bank.end - bank.first) as usize * self.size;
        #[cfg(feature = "cuda")]
        if let Some((lane, start)) = _staged {
            lifetime::boundary()?;
            let mut p = self.upload.pack.ok_or("missing CUDA repack descriptor")?;
            let (base, tiles) =
                upload_bounds::pack_tiles(self.upload.tile_bytes, offset, self.size, bytes)
                    .ok_or("invalid staged expert extent")?;
            p[0] = tiles;
            p[2] = base;
            p[5] = start;
            let gpu = engine.gpu.cuda_mut().ok_or("missing CUDA pager")?;
            gpu.stage_upload(engine.arena, start as usize * 4, data, lane)?;
            engine.gpu.launch(
                "matrix_pack",
                tiles.div_ceil(8),
                256,
                bank.buffer,
                engine.arena,
                &p,
            )?;
            return engine
                .gpu
                .cuda_mut()
                .ok_or("missing CUDA pager")?
                .stage_packed(lane);
        }
        self.upload
            .write(engine, bank.buffer, bytes, offset, data)?;
        Ok(())
    }

    fn hold(
        &mut self,
        engine: &mut Engine,
        ids: &[usize],
        place: expert_store::Place,
        scratch: &mut Vec<u8>,
    ) -> Result<()> {
        self.held.resize(512, None);
        let slots = self.matrix.banks.last().ok_or("missing expert slots")?.end as usize;
        for (turn, ids) in ids.chunks(slots).enumerate() {
            lifetime::boundary()?;
            for (slot, &id) in ids.iter().enumerate() {
                self.fill_into(&self.matrix, engine, id, slot as u32, scratch, None)?;
            }
            for bank in &self.matrix.banks {
                let (a, b) = (bank.first as usize, (bank.end as usize).min(ids.len()));
                if a < b {
                    let at = place.at + (turn * slots + a) * self.size;
                    let len = (b - a) * self.size;
                    engine
                        .gpu
                        .store_save((bank.buffer, 0), (place.block, at), len)?;
                }
            }
            for (slot, &id) in ids.iter().enumerate() {
                self.held[id] = Some(expert_store::Place {
                    at: place.at + (turn * slots + slot) * self.size,
                    ..place
                });
            }
        }
        Ok(())
    }

    /// Pass the experts through the slots once and keep what the card made
    /// of them. The slots stay untagged.
    #[cfg(feature = "cuda")]
    fn keep(&mut self, engine: &mut Engine) -> Result<()> {
        let Some(gpu) = engine.gpu.cuda_mut() else {
            return Ok(());
        };
        let Some((block, count)) = gpu.store(512, self.size)? else {
            return Ok(());
        };
        let slots = self.matrix.banks.last().ok_or("missing expert slots")?.end as usize;
        let mut scratch = Vec::new();
        for first in (0..count).step_by(slots) {
            lifetime::boundary()?;
            let n = slots.min(count - first);
            for slot in 0..n {
                self.fill(engine, first + slot, slot as u32, &mut scratch)?;
            }
            let gpu = engine.gpu.cuda_mut().ok_or("missing CUDA device")?;
            for bank in &self.matrix.banks {
                let (a, b) = (bank.first as usize, (bank.end as usize).min(n));
                if a < b {
                    let at = (first + a) * self.size;
                    gpu.store_save((bank.buffer, 0), (block, at), (b - a) * self.size)?;
                }
            }
        }
        self.kept = Some((block, count));
        Ok(())
    }
}

struct Cache {
    /// Only this owner's interval and the transient tail are addressable.
    window: Option<(usize, usize, usize)>,
    tags: Vec<u32>,
    last: Vec<u64>,
    clock: u64,
    waves: u64,
    hits: u64,
    misses: u64,
    /// Nanoseconds until the routes arrived, for uploads and for launches.
    spent: [u64; 3],
}

#[derive(Default)]
struct Jobs {
    ids: Vec<u32>,
    indices: Vec<usize>,
}

// Route every occurrence of the same expert to the same bank, including
// duplicates in later rows. Keep active hits, then the most reused misses.
// This only changes placement. The combine still reads original job order.
fn partition(ids: &[u32], tags: &[u32], retained: &[u32]) -> Result<Option<[Jobs; 2]>> {
    if ids.len() <= tags.len() && retained.is_empty() {
        return Ok(None);
    }
    let mut counts = [0usize; 512];
    let mut unique = vec![];
    for &id in ids {
        let n = counts.get_mut(id as usize).ok_or("invalid spill route")?;
        if *n == 0 {
            unique.push(id as usize);
        }
        *n += 1;
    }
    if unique.len() <= tags.len() && retained.is_empty() {
        return Ok(None);
    }
    let mut keep = [false; 512];
    for &id in tags {
        if id != ABSENT {
            *keep.get_mut(id as usize).ok_or("invalid spill tag")? = true;
        }
    }
    // Pool hits already have a physical location. Do not fill a second
    // copy just to use every dedicated slot.
    for &id in retained {
        if id != ABSENT {
            *counts.get_mut(id as usize).ok_or("invalid retained tag")? = 0;
        }
    }
    unique.retain(|&id| counts[id] != 0 || keep[id]);
    unique.sort_unstable_by_key(|&id| (!keep[id], std::cmp::Reverse(counts[id]), id));
    for &id in unique.iter().take(tags.len()) {
        keep[id] = true;
    }
    let mut queues: [Jobs; 2] = Default::default();
    for (j, &id) in ids.iter().enumerate() {
        let q = upload_bounds::route_queue(id, &keep).ok_or("invalid spill queue")?;
        queues[q].ids.push(id);
        queues[q].indices.push(j);
    }
    Ok((!queues[1].ids.is_empty()).then_some(queues))
}

impl Cache {
    fn new(slots: usize) -> Result<Self> {
        if !(1..=512).contains(&slots) {
            return Err("invalid expert cache slot count".into());
        }
        Ok(Self {
            tags: vec![ABSENT; slots],
            window: None,
            last: vec![0; slots],
            clock: 0,
            waves: 0,
            hits: 0,
            misses: 0,
            spent: [0; 3],
        })
    }

    fn activate(&mut self, layers: usize, owner: usize) -> Result<()> {
        let bounds = upload_bounds::spill_window(self.tags.len(), layers, owner)
            .ok_or("invalid spill owner")?;
        self.tags[bounds.2..].fill(ABSENT);
        self.last[bounds.2..].fill(0);
        self.window = Some(bounds);
        Ok(())
    }

    /// First consume all active hits, even if a late job references them.
    /// Then process misses in order of last use. Only a slot not required
    /// by the current wave can be replaced. A failed callback may have
    /// partially overwritten a pair, so invalidate all tags on error.
    fn submit(
        &mut self,
        ids: &[u32],
        mut launch: impl FnMut(&[(usize, u32)], &[u8]) -> Result<()>,
    ) -> Result<()> {
        let mut touched = [0usize; 512];
        let mut unique = Vec::new();
        for (j, &id) in ids.iter().enumerate() {
            let entry = touched.get_mut(id as usize).ok_or("invalid GPU route")?;
            if *entry == 0 {
                unique.push(id as usize);
            }
            *entry = j + 1;
        }
        if unique.is_empty() {
            return Err("empty expert route".into());
        }
        let (first, end, tail) = self.window.unwrap_or((0, self.tags.len(), self.tags.len()));
        let visible = |s| (first..end).contains(&s) || s >= tail;
        let capacity = end - first + (self.tags.len() - tail);
        let mut physical = [ABSENT; 512];
        for (slot, &id) in self.tags.iter().enumerate() {
            if visible(slot) && id != ABSENT {
                physical[id as usize] = slot as u32;
            }
        }
        unique.sort_unstable_by_key(|&id| (physical[id] == ABSENT, touched[id]));
        let prev = self.clock;
        self.clock = prev
            .checked_add(ids.len() as u64)
            .ok_or("expert cache clock overflow")?;
        let mut mapped = Vec::with_capacity(ids.len() * 4);
        for wave in unique.chunks(capacity) {
            let mut route = [ABSENT; 512];
            for &id in wave {
                let slot = physical[id];
                if slot != ABSENT {
                    route[id] = slot;
                    self.last[slot as usize] = prev + touched[id] as u64;
                }
            }
            let mut fills = Vec::new();
            if wave.iter().any(|&id| route[id] == ABSENT) {
                let mut available: Vec<_> = (0..self.tags.len())
                    .filter(|&s| {
                        let id = self.tags[s];
                        visible(s) && (id == ABSENT || route[id as usize] == ABSENT)
                    })
                    .collect();
                available.sort_unstable_by_key(|&s| (s >= tail, self.last[s], s));
                let mut free = available.into_iter();
                for &id in wave {
                    if route[id] == ABSENT {
                        let slot = free.next().ok_or("insufficient unpinned slots")?;
                        self.tags[slot] = id as u32;
                        self.last[slot] = prev + touched[id] as u64;
                        route[id] = slot as u32;
                        fills.push((id, slot as u32));
                    }
                }
            }
            mapped.clear();
            let result = (|| {
                for &id in ids {
                    let slot = upload_bounds::wave_slot(id, route[id as usize], &self.tags)
                        .ok_or("stale physical expert mapping")?;
                    mapped.extend_from_slice(&slot.to_le_bytes());
                }
                launch(&fills, &mapped)
            })();
            if let Err(e) = result {
                self.tags.fill(ABSENT);
                self.last.fill(0);
                return Err(e);
            }
            self.waves += 1;
            self.hits += (wave.len() - fills.len()) as u64;
            self.misses += fills.len() as u64;
        }
        Ok(())
    }
}

/// One layer at a time. An explicit pool is also available for jobs
/// that overflow a layer's persistent slots outside a prompt pass.
pub(super) struct Pool {
    matrices: [Matrix; 2],
    cache: RefCell<Cache>,
    layer: Option<usize>,
    spill: bool,
    owners: usize,
    /// Experts to load beside the layer before this one, the next one last.
    todo: Vec<u16>,
    /// Slots filled that way, and over all layers those filled and used.
    filled: usize,
    ahead: [u64; 2],
}
/// Loads beside launches that may be under way. A wrong guess costs the
/// next layer at most this much bandwidth.
const AHEAD_BYTES: usize = 400 << 20;

impl Pool {
    pub(super) fn layer(&self) -> Option<usize> {
        self.layer
    }
    /// Whether the pool's slots have the shape of this layer's experts.
    pub(super) fn serves(&self, r: &Resident) -> bool {
        let same = |(a, b): (&Matrix, &Source)| {
            (
                a.k,
                a.n,
                a.kind,
                a.amd_packed,
                a.intel_packed,
                a.apple_packed,
            ) == (
                b.matrix.k,
                b.matrix.n,
                b.matrix.kind,
                b.matrix.amd_packed,
                b.matrix.intel_packed,
                b.matrix.apple_packed,
            )
        };
        r.pair()
            .is_ok_and(|pair| self.matrices.iter().zip(pair).all(same))
    }

    /// Give the pool to a layer, or back. What it held belongs to another.
    pub(super) fn assign(&mut self, layer: Option<usize>) {
        self.todo.clear();
        let cache = self.cache.get_mut();
        let used = cache.last[..self.filled].iter().filter(|&&t| t > 0);
        self.ahead[0] += self.filled as u64;
        self.ahead[1] += used.count() as u64;
        self.filled = 0;
        cache.window = None;
        cache.tags.fill(ABSENT);
        cache.last.fill(0);
        self.layer = layer;
    }

    pub(super) fn audit(&self) {
        let x = self.cache.borrow();
        let [_, uploads, launches] = x.spent;
        eprintln!(
            "expert_pool,tiles,{},hits,{},misses,{},uploads_us,{},launches_us,{}",
            x.waves,
            x.hits,
            x.misses,
            uploads / 1000,
            launches / 1000
        );
        if self.ahead[0] > 0 {
            let [filled, used] = self.ahead;
            eprintln!("expert_pool_ahead,loaded,{filled},used,{used}");
        }
    }
}

/// Mutable banks must accept out-of-order writes, including on backends that
/// enforce full contiguous static weight uploads.
fn banks(engine: &mut Engine, size: usize, slots: u32) -> Result<Vec<Bank>> {
    let mut banks = vec![];
    let mut first = 0;
    while first < slots {
        let room = engine.gpu.max_allocation() as u64;
        let (count, bytes) = bank_chunk(size as u64, slots - first, room)
            .ok_or("unsupported expert slot allocation")?;
        let end = first + count;
        let buffer = engine.gpu.alloc(bytes as usize)?;
        banks.push(Bank { buffer, first, end });
        first = end;
    }
    Ok(banks)
}

pub(super) struct Resident {
    pub(super) pool_owner: Option<usize>,
    sources: BTreeMap<&'static str, Source>,
    cache: RefCell<Cache>,
    /// Experts found on the card, in the own slots or the shared pool.
    found: Cell<u64>,
    /// Rows that used each expert. Older prompts count half as much each.
    /// Empty unless the card loads ahead.
    seen: RefCell<Vec<u32>>,
    /// Experts by use as far as the plan knows, the most used first.
    order: Vec<u16>,
}

impl Resident {
    pub(super) fn slots(&self) -> usize {
        self.cache.borrow().tags.len()
    }

    pub(super) fn new(slots: usize) -> Result<Self> {
        Ok(Self {
            sources: BTreeMap::new(),
            pool_owner: None,
            cache: RefCell::new(Cache::new(slots)?),
            found: Cell::new(0),
            seen: RefCell::default(),
            order: vec![],
        })
    }

    pub(super) fn add(
        &mut self,
        engine: &mut Engine,
        file: &Gguf,
        name: &str,
        t: &Shape,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if matches!(engine.gpu, Gpu::Cuda(_)) {
            staging_enabled()?;
        }
        let (kind, k, n, m) = file.tensor_shape(name)?;
        let bytes = file.tensor_bytes(name)?;
        if !matches!(t.name, UP | DOWN)
            || (k, n, m) != (t.k, t.n, 512)
            || !bytes.is_multiple_of(512)
        {
            return Err("invalid paged expert shape".into());
        }
        let size = usize::try_from(bytes / 512).map_err(|_| "oversized expert")?;
        let kind = dtype(kind)?;
        // The pager copies file bytes. Converted rows never pass through it.
        if kind >= GROUPED {
            return Err("unsupported paged expert encoding".into());
        }
        let upload = Upload::new(engine, t, kind, size, true)?;
        let mut matrix = Matrix {
            k: k as u32,
            n: n as u32,
            amd_packed: upload.amd_packed(),
            intel_packed: upload.intel_packed(),
            apple_packed: upload.apple_packed(),
            kind,
            banks: vec![],
        };
        let slots = self.cache.get_mut().tags.len() as u32;
        matrix.banks = banks(engine, size, slots)?;
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        let mut source = Source {
            file: file.device_bank(name)?,
            size,
            matrix,
            upload,
            kept: None,
            held: vec![],
            came: Cell::default(),
        };
        #[cfg(feature = "cuda")]
        source.keep(engine)?;
        self.sources.insert(t.name, source);
        Ok(())
    }

    /// Pass experts through the slots once and keep what the card made of
    /// them in page-locked memory. The slots stay untagged. Returns how many
    /// experts are kept.
    pub(super) fn hold(
        &mut self,
        engine: &mut Engine,
        budget: &mut expert_store::Budget,
        order: Option<&Vec<u16>>,
    ) -> Result<usize> {
        let size = self.pair()?.iter().map(|s| s.size).sum::<usize>();
        let ids = expert_store::choose(order, budget.share(size as u64))?;
        self.order = order.cloned().unwrap_or_default();
        let mut scratch = Vec::new();
        let mut done = 0;
        while done < ids.len() {
            let Some((place, n)) = budget.block(&mut engine.gpu, ids.len() - done, size as u64)?
            else {
                break;
            };
            // Each block has the up matrices first, then the down matrices.
            let mut base = 0;
            for name in [UP, DOWN] {
                let source = self.sources.get_mut(name).ok_or("missing paged expert")?;
                source.hold(
                    engine,
                    &ids[done..done + n],
                    expert_store::Place { at: base, ..place },
                    &mut scratch,
                )?;
                base += n * source.size;
            }
            done += n;
        }
        for s in self.sources.values() {
            s.came.take();
        }
        Ok(done)
    }

    pub(super) fn run(&self, engine: &mut Engine, rows: u32) -> Result<()> {
        let offset = engine.s.ids as usize * 4;
        let mut input = vec![0; rows as usize * 10 * 4];
        let began = Instant::now();
        engine.gpu.read_output(engine.arena, offset, &mut input)?;
        self.cache.borrow_mut().spent[0] += began.elapsed().as_nanos() as u64;
        let ids: Vec<_> = input
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        self.run_ids(engine, rows, &ids, None)
    }

    // Compact ONLY the cache lookup. Restore each original job index before
    // dispatch so the device reads the right row and never overwrites a
    // product supplied by a border peer or another local card.
    pub(super) fn run_masked(&self, engine: &mut Engine, rows: u32, input: &[u8]) -> Result<()> {
        if input.len() != rows as usize * 10 * 4 {
            return Err("invalid paged border route length".into());
        }
        let mut ids = Vec::new();
        let mut jobs = Vec::new();
        for (j, bytes) in input.chunks_exact(4).enumerate() {
            let id = u32::from_le_bytes(bytes.try_into().unwrap());
            if id != ABSENT {
                ids.push(id);
                jobs.push(j);
            }
        }
        self.run_ids(engine, rows, &ids, Some(&jobs))
    }

    fn pair(&self) -> Result<[&Source; 2]> {
        let up = self.sources.get(UP).ok_or("missing paged expert up")?;
        let down = self.sources.get(DOWN).ok_or("missing paged expert down")?;
        Ok([up, down])
    }

    pub(super) fn pool(
        &self,
        engine: &mut Engine,
        requested: Option<usize>,
        owners: usize,
    ) -> Result<Pool> {
        let slots = requested.unwrap_or(512);
        let cache = Cache::new(slots)?;
        let mut matrices = vec![];
        for s in self.pair()? {
            matrices.push(Matrix {
                banks: banks(engine, s.size, slots as u32)?,
                ..s.matrix
            });
        }
        Ok(Pool {
            matrices: matrices.try_into().map_err(|_| "incomplete expert pool")?,
            cache: RefCell::new(cache),
            layer: None,
            spill: requested.is_some(),
            owners,
            todo: vec![],
            filled: 0,
            ahead: [0; 2],
        })
    }

    fn run_ids(
        &self,
        engine: &mut Engine,
        rows: u32,
        ids: &[u32],
        jobs: Option<&[usize]>,
    ) -> Result<()> {
        // A route read has drained all prior users of the attention scratch.
        // Masked border work has no such guarantee.
        #[cfg(feature = "cuda")]
        let staged = if jobs.is_none()
            && engine.matrix
            && matches!(engine.gpu, Gpu::Cuda(_))
            && staging_enabled()?
        {
            let s = engine.s;
            let [a, b] = self.pair()?;
            let address = |source: &Source, lane| {
                source.upload.pack?;
                upload_bounds::dma_lane(s.partials, s.partial_words, s.products, source.size, lane)
            };
            address(a, 0).zip(address(b, 1)).map(|(a, b)| [a, b])
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let staged = None;
        let own = self.pair()?.map(|s| &s.matrix);
        let Some(mut p) = engine
            .pool
            .take_if(|p| p.layer.is_some() || (p.spill && jobs.is_none()))
        else {
            return self.run_in(engine, rows, ids, jobs, own, &self.cache, staged);
        };
        let result = (|| {
            if p.layer.is_some() {
                engine.gpu.ahead_join()?;
                if engine.gpu.loads_ahead() {
                    let mut seen = self.seen.borrow_mut();
                    seen.resize(512, 0);
                    for &id in ids {
                        *seen.get_mut(id as usize).ok_or("invalid GPU route")? += 1;
                    }
                }
                return self.run_in(
                    engine,
                    rows,
                    ids,
                    jobs,
                    p.matrices.each_ref(),
                    &p.cache,
                    staged,
                );
            }
            let cache = p.cache.get_mut();
            cache.activate(p.owners, self.pool_owner.ok_or("missing pool owner")?)?;
            let (first, end, _) = cache.window.ok_or("missing pool window")?;
            let queues = partition(ids, &self.cache.borrow().tags, &cache.tags[first..end])?;
            if let Some([hot, rest]) = queues {
                if !hot.ids.is_empty() {
                    self.run_in(
                        engine,
                        rows,
                        &hot.ids,
                        Some(&hot.indices),
                        own,
                        &self.cache,
                        staged,
                    )?;
                }
                self.run_in(
                    engine,
                    rows,
                    &rest.ids,
                    Some(&rest.indices),
                    p.matrices.each_ref(),
                    &p.cache,
                    staged,
                )
            } else {
                self.run_in(engine, rows, ids, jobs, own, &self.cache, staged)
            }
        })();
        engine.pool = Some(p);
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn run_in(
        &self,
        engine: &mut Engine,
        rows: u32,
        ids: &[u32],
        jobs: Option<&[usize]>,
        [up, down]: [&Matrix; 2],
        cache: &RefCell<Cache>,
        staged: Option<[u32; 2]>,
    ) -> Result<()> {
        let sources = self.pair()?;
        let mapped_ids = if engine.expert_pack_layout(up, down, rows).is_some() {
            engine
                .s
                .expert
                .ok_or("missing paged expert scratch")?
                .mapped_ids
        } else {
            engine.s.ids
        };
        let offset = mapped_ids as usize * 4;
        let mut scratch = Vec::new();
        let mut masked = Vec::new();
        let mut ordered = Vec::new();
        let (mut filling, mut launching) = (0, 0);
        let hits = cache.borrow().hits;
        cache.borrow_mut().submit(ids, |fills, mapped| {
            let began = Instant::now();
            if let Some(addresses) = staged {
                // Visit each bank in file order. Slot assignment, map and
                // reduction order are independent of the transfer order.
                let schedule = if fills.len() > 1 {
                    ordered.clear();
                    ordered.extend_from_slice(fills);
                    ordered.sort_unstable_by_key(|&(id, _)| id);
                    ordered.as_slice()
                } else {
                    fills
                };
                // Both addresses denote equal-size scratch lanes. Alternate
                // per copy, including across an odd-length bank boundary.
                let mut lane = 0;
                for (source, matrix) in sources.into_iter().zip([up, down]) {
                    for &(id, slot) in schedule {
                        source.fill_into(
                            matrix,
                            engine,
                            id,
                            slot,
                            &mut scratch,
                            Some((lane, addresses[lane])),
                        )?;
                        lane ^= 1;
                    }
                }
            } else {
                for (source, matrix) in sources.into_iter().zip([up, down]) {
                    for &(id, slot) in fills {
                        source.fill_into(matrix, engine, id, slot, &mut scratch, None)?;
                    }
                }
            }
            filling += began.elapsed().as_nanos() as u64;
            let began = Instant::now();
            // Keep the original job ordinal. Every wave writes only its
            // selected products, followed by a single ordered combine.
            let route = if let Some(indices) = jobs {
                masked.resize(rows as usize * 10 * 4, 0xff);
                for (&j, slot) in indices.iter().zip(mapped.chunks_exact(4)) {
                    masked[4 * j..4 * j + 4].copy_from_slice(slot);
                }
                masked.as_slice()
            } else {
                mapped
            };
            #[cfg(feature = "cuda")]
            if staged.is_some() {
                engine
                    .gpu
                    .cuda_mut()
                    .ok_or("missing CUDA pager")?
                    .stage_map(engine.arena, offset, route)?;
            } else {
                engine.gpu.write(engine.arena, offset, route)?;
            }
            #[cfg(not(feature = "cuda"))]
            engine.gpu.write(engine.arena, offset, route)?;
            let result = engine.experts_with_ids(up, down, rows, mapped_ids);
            launching += began.elapsed().as_nanos() as u64;
            result
        })?;
        let mut cache = cache.borrow_mut();
        self.found.set(self.found.get() + cache.hits - hits);
        let spent = &mut cache.spent;
        spent[1] += filling;
        spent[2] += launching;
        Ok(())
    }

    /// Give the free pool to this layer while another one still runs, and
    /// plan what to load into it: what earlier prompts used most, then the
    /// order from the plan.
    pub(super) fn plan_ahead(&self, pool: &mut Pool, block: usize) {
        pool.assign(Some(block));
        let seen = self.seen.borrow();
        let mut rank = [512; 512];
        for (at, &id) in self.order.iter().enumerate() {
            rank[id as usize] = at;
        }
        pool.todo = (0..512).collect();
        pool.todo.sort_unstable_by_key(|&id| {
            let id = id as usize;
            let used = seen.get(id).copied().unwrap_or(0);
            (used, std::cmp::Reverse((rank[id], id)))
        });
    }

    /// Top up the loads beside the running layer.
    pub(super) fn load_ahead(&self, engine: &mut Engine, pool: &mut Pool) -> Result<()> {
        if pool.todo.is_empty() {
            return Ok(());
        }
        let pair = self.pair()?;
        let bytes = pair.iter().map(|s| s.size).sum::<usize>();
        let most = (AHEAD_BYTES / bytes).max(1);
        let mut left = engine.gpu.ahead_left()?.div_ceil(2);
        while left < most {
            let Some(id) = pool.todo.pop() else { break };
            let places = pair.map(|s| s.held.get(id as usize).copied().flatten());
            let [Some(a), Some(b)] = places else { continue };
            if a.beside || b.beside {
                continue;
            }
            let slot = pool.filled;
            for ((source, matrix), from) in pair.iter().zip(&pool.matrices).zip([a, b]) {
                let to = matrix.slot(slot as u32, source.size)?;
                let from = (from.block, from.at);
                engine.gpu.store_ahead(to, from, source.size)?;
            }
            pool.cache.get_mut().tags[slot] = u32::from(id);
            pool.filled += 1;
            left += 1;
        }
        Ok(())
    }

    /// After a prompt, put the experts it used most into the layer's own
    /// slots, so that decode finds them there.
    pub(super) fn warm(&self, engine: &mut Engine, pool: &mut Pool) -> Result<()> {
        let mut seen = self.seen.borrow_mut();
        let mut cache = self.cache.borrow_mut();
        let full = pool.cache.get_mut();
        let mut from = [ABSENT; 512];
        for (slot, (&id, &used)) in full.tags.iter().zip(&full.last).enumerate() {
            if id != ABSENT && used > 0 {
                from[id as usize] = slot as u32;
            }
        }
        let mut want: Vec<_> = (0..seen.len()).filter(|&id| from[id] != ABSENT).collect();
        want.sort_unstable_by_key(|&id| (std::cmp::Reverse(seen[id]), id));
        want.truncate(cache.tags.len());
        let mut rank = [None; 512];
        for (at, &id) in want.iter().enumerate() {
            rank[id] = Some(at);
        }
        let rank_of = |id: u32| rank.get(id as usize).copied().flatten();
        // A slot with a wanted expert keeps it. The others take the rest.
        let mut free: Vec<_> = (0..cache.tags.len())
            .filter(|&s| rank_of(cache.tags[s]).is_none())
            .collect();
        let pair = self.pair()?;
        for &id in &want {
            if cache.tags.contains(&(id as u32)) {
                continue;
            }
            let slot = free.pop().ok_or("no slot for a warm expert")?;
            cache.tags[slot] = ABSENT;
            for (source, matrix) in pair.iter().zip(&pool.matrices) {
                engine.gpu.copy_within(
                    matrix.slot(from[id], source.size)?,
                    source.matrix.slot(slot as u32, source.size)?,
                    source.size,
                )?;
            }
            cache.tags[slot] = id as u32;
        }
        // The most used one is the last to go.
        let before = cache.clock;
        cache.clock = before
            .checked_add(want.len() as u64)
            .ok_or("expert cache clock overflow")?;
        for slot in 0..cache.tags.len() {
            if let Some(at) = rank_of(cache.tags[slot]) {
                cache.last[slot] = before + (want.len() - at) as u64;
            }
        }
        seen.iter_mut().for_each(|n| *n /= 2);
        Ok(())
    }

    pub(super) fn audit_draft(&self, block: usize) {
        let x = self.cache.borrow();
        let bytes: u64 = self.sources.values().map(|s| s.size as u64).sum();
        eprintln!("draft_expert_residency,block,{block},slots,{},waves,{},hits,{},misses,{},upload_bytes,{}",
            x.tags.len(), x.waves, x.hits, x.misses, x.misses.saturating_mul(bytes));
    }

    pub(super) fn audit(&self, block: usize) {
        let x = self.cache.borrow();
        let bytes: u64 = self.sources.values().map(|s| s.size as u64).sum();
        eprintln!(
            "expert_residency,block,{block},slots,{},waves,{},hits,{},misses,{},upload_bytes,{}",
            x.tags.len(),
            x.waves,
            x.hits,
            x.misses,
            x.misses.saturating_mul(bytes)
        );
        // A pair of matrices is one expert. The times cover both.
        let [store, beside, file] = [0, 1, 2].map(|i| {
            let all = self.sources.values().map(|s| s.came.get()[i]);
            let pairs = self.sources.get(UP).map_or(0, |s| s.came.get()[i][0]);
            (pairs, all.map(|c| c[1]).sum::<u64>() / 1000)
        });
        let held = self.sources.get(UP).map_or(0, |s| {
            s.kept.map_or(0, |k| k.1) + s.held.iter().flatten().count()
        });
        eprintln!("expert_source,block,{block},on_card,{},store,{},other_card,{},file,{},store_us,{},other_card_us,{},file_us,{},measured,{},in_store,{held}",
            self.found.get(), store.0, beside.0, file.0, store.1, beside.1, file.1, if timed() { "copies" } else { "host" });
        let [routes, uploads, launches] = x.spent;
        let kept: Vec<_> = self
            .sources
            .values()
            .map(|s| s.kept.map_or(0, |k| k.1))
            .collect();
        eprintln!(
            "expert_paging_us,block,{block},kept,{kept:?},routes,{},uploads,{},launches,{}",
            routes / 1000,
            uploads / 1000,
            launches / 1000
        );
    }
}
