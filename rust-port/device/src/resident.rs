//! Optional per-layer expert paging. Compute and probability reduction stay
//! on the original GPU path. Only route IDs and missing encoded matrices
//! cross the host link. Helper-sharded layers retain static placement.
use super::*;
use crate::driver::dot;
use moenet_reference::gguf::DeviceBank;
use std::{
    cell::{Cell, RefCell},
    time::Instant,
};

const UP: &str = "ffn_up_exps.weight";
const DOWN: &str = "ffn_down_exps.weight";
const ABSENT: u32 = u32::MAX;

#[cfg(feature = "cuda")]
fn staging_enabled(automatic: bool) -> Result<bool> {
    static SETTING: std::sync::OnceLock<Result<Option<bool>>> = std::sync::OnceLock::new();
    SETTING
        .get_or_init(|| {
            match crate::driver::selection::explicit("MOENET_CUDA_STAGING")?.as_deref() {
                None => Ok(None),
                Some("0") => Ok(Some(false)),
                Some("1") => Ok(Some(true)),
                _ => Err("MOENET_CUDA_STAGING must be auto, 0 or 1".into()),
            }
        })
        .clone()
        .map(|choice| choice.unwrap_or(automatic))
}

#[cfg(test)]
#[path = "resident_tests.rs"]
mod tests;

#[cfg(feature = "cuda")]
#[path = "expert_ahead.rs"]
mod ahead;

#[cfg(all(feature = "cuda", windows, target_pointer_width = "64"))]
#[path = "expert_window.rs"]
pub(super) mod window;

// One history per routed layer. Never share counts by numeric expert ID
// between layers. These are replacement hints, not model state.
type Scores = [u16; 512];

/// Keep experts by how often they were used, on every card. For comparisons.
fn ranking() -> Result<Option<Decay>> {
    static SETTING: std::sync::OnceLock<Result<Option<Decay>>> = std::sync::OnceLock::new();
    SETTING
        .get_or_init(|| match std::env::var("MOENET_EXPERT_KEEP").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("last") => Ok(None),
            Ok("often") => Ok(Some(Decay::Fast)),
            Ok("often-slow") => Ok(Some(Decay::Slow)),
            _ => Err("MOENET_EXPERT_KEEP must be last, often or often-slow".into()),
        })
        .clone()
}

#[derive(Clone, Copy, PartialEq)]
enum Decay {
    /// 7/8 per batch, as for Flash on CUDA.
    Fast,
    /// 31/32 per batch.
    Slow,
}

fn observe(scores: &mut Scores, ids: &[u32], decay: Decay) -> Result<()> {
    let mut counts = [0u8; 512];
    for &id in ids {
        let v = counts.get_mut(id as usize).ok_or("invalid GPU route")?;
        *v = v.saturating_add(1);
    }
    for (score, n) in scores.iter_mut().zip(counts) {
        *score = match decay {
            Decay::Fast => upload_bounds::expert_heat(*score, n),
            // At most 32 * 255 * 8 = 65,280.
            Decay::Slow => (u32::from(*score) * 31 / 32 + u32::from(n) * 8) as u16,
        };
    }
    Ok(())
}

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
        // The path without matrix units. Experts are paged in this layout too.
        let wanted = if kind == 39 && matches!(t.name, UP | DOWN) {
            dot::EXPERTS
        } else if is_int8(kind) && !paging && t.m == 1 {
            dot::DENSE
        } else {
            0
        };
        let dots = wanted != 0
            && !engine.matrix
            && !engine.ggml
            && engine.gpu.dots(wanted)
            && dot::fits(t.k, t.n);
        if !packed && !amd && !intel && !apple && !dots {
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
        let end = crate::arena_map::meets(s.partials + s.partial_words, s.products);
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
                upload_bounds::paging_room(s.partials, s.partial_words, end)
                    .ok_or("invalid expert repack region")?,
            )
        } else if dots {
            // With one row per batch, a tile of a wide matrix needs the
            // attention's scratch, too. The zeros behind it have to stay.
            (0, (s.products as usize * 4).min(32 << 20))
        } else {
            (0, (s.partials as usize * 4).min(32 << 20))
        };
        let tile_rows = match t.n {
            _ if dots => 64,
            n if n.is_multiple_of(16) => 16,
            _ => 8,
        };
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
        p[6] = if dots {
            4
        } else if apple {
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

    pub(super) fn dot_packed(&self) -> bool {
        self.pack.as_ref().is_some_and(|p| p[6] == 4)
    }

    /// Whether a kernel writes the final allocation.
    pub(super) fn packs(&self) -> bool {
        self.pack.as_ref().is_some_and(|p| p[6] != 0)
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
                let (name, groups) = if self.dot_packed() {
                    // Each K32 block of 64 columns is a group of its own.
                    ("dot_pack", tiles)
                } else if self.apple_packed() {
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

/// Experts that are read together, and two groups of buffers for them: one on
/// its way to the card, one being read. About 100 MB for Flash.
const GROUP: usize = 8;
#[derive(Default)]
struct Ahead {
    groups: [[Vec<u8>; GROUP]; 2],
    /// Nanoseconds in which the card waited for the file.
    reading: u64,
}

struct Source {
    file: DeviceBank,
    size: usize,
    matrix: Matrix,
    upload: Upload,
    /// Host block with the first experts in the card's layout, and how many.
    kept: Option<(u32, usize)>,
    /// Block and offset of each expert in the store of the other backends.
    held: Vec<Option<(u32, usize)>>,
    /// Uploads and nanoseconds, from the store and from the file.
    came: Cell<[[u64; 2]; 2]>,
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
        self.fill_into(&self.file, &self.matrix, engine, id, slot, scratch, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_into(
        &self,
        file: &DeviceBank,
        matrix: &Matrix,
        engine: &mut Engine,
        id: usize,
        slot: u32,
        scratch: &mut Vec<u8>,
        _staged: Option<(usize, u32)>,
    ) -> Result<()> {
        let bank = matrix
            .banks
            .iter()
            .find(|b| b.first <= slot && slot < b.end)
            .ok_or("missing physical expert slot")?;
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
                .store_load((bank.buffer, offset), from, self.size)
        } else {
            self.fill_bank(file, bank, engine, id, offset, scratch, _staged)
        };
        result?;
        if timed() {
            engine.gpu.finish()?;
        }
        let mut came = self.came.get();
        let c = &mut came[usize::from(!stored)];
        *c = [c[0] + 1, c[1] + began.elapsed().as_nanos() as u64];
        self.came.set(came);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_bank(
        &self,
        file: &DeviceBank,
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
        let data = file.encoded(id, scratch)?;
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

    /// Put experts into the slots from 0 on. While one group goes to the card,
    /// other threads read the next one.
    fn fill_ahead(&self, engine: &mut Engine, ids: &[usize], scratch: &mut Ahead) -> Result<()> {
        let began = Instant::now();
        let mut reading = 0;
        let [now, next] = &mut scratch.groups;
        let groups: Vec<_> = ids.chunks(GROUP).collect();
        for (g, ids) in groups.iter().enumerate() {
            if g == 0 {
                let began = Instant::now();
                if !self.file.encoded_many(ids, now)? {
                    for (slot, &id) in groups.concat().iter().enumerate() {
                        let (file, matrix) = (&self.file, &self.matrix);
                        self.fill_into(file, matrix, engine, id, slot as u32, &mut now[0], None)?;
                    }
                    return Ok(());
                }
                reading += began.elapsed().as_nanos() as u64;
            }
            let after = groups.get(g + 1);
            std::thread::scope(|s| {
                let file = &self.file;
                let read = after.map(|ids| s.spawn(|| file.encoded_many(ids, next)));
                let placed = ids
                    .iter()
                    .enumerate()
                    .try_for_each(|(i, _)| self.place(engine, g * GROUP + i, &now[i]));
                let waited = Instant::now();
                let read = read.map_or(Ok(Ok(true)), |r| r.join());
                reading += waited.elapsed().as_nanos() as u64;
                placed?;
                match read.map_err(|_| "a file reader panicked")?? {
                    true => Ok(()),
                    false => Err("the expert bank changed its source"),
                }
                .map_err(String::from)
            })?;
            std::mem::swap(now, next);
        }
        scratch.reading += reading;
        let mut came = self.came.get();
        came[1][0] += ids.len() as u64;
        came[1][1] += began.elapsed().as_nanos() as u64;
        self.came.set(came);
        Ok(())
    }

    /// One encoded expert into a slot.
    fn place(&self, engine: &mut Engine, slot: usize, data: &[u8]) -> Result<()> {
        if data.len() != self.size {
            return Err("wrong encoded expert extent".into());
        }
        let bank = self
            .matrix
            .banks
            .iter()
            .find(|b| (b.first as usize..b.end as usize).contains(&slot))
            .ok_or("missing physical expert slot")?;
        let bytes = (bank.end - bank.first) as usize * self.size;
        let offset = (slot - bank.first as usize) * self.size;
        self.upload
            .write(engine, bank.buffer, bytes, offset, data)?;
        Ok(())
    }

    fn hold(
        &mut self,
        engine: &mut Engine,
        ids: &[usize],
        (block, base): (u32, usize),
        scratch: &mut Ahead,
    ) -> Result<u64> {
        let mut saving = 0;
        self.held.resize(512, None);
        let slots = self.matrix.banks.last().ok_or("missing expert slots")?.end as usize;
        for (turn, ids) in ids.chunks(slots).enumerate() {
            lifetime::boundary()?;
            self.fill_ahead(engine, ids, scratch)?;
            for bank in &self.matrix.banks {
                let (a, b) = (bank.first as usize, (bank.end as usize).min(ids.len()));
                if a < b {
                    let at = base + (turn * slots + a) * self.size;
                    let len = (b - a) * self.size;
                    let began = Instant::now();
                    engine.gpu.store_save((bank.buffer, 0), (block, at), len)?;
                    saving += began.elapsed().as_nanos() as u64;
                }
            }
            for (slot, &id) in ids.iter().enumerate() {
                self.held[id] = Some((block, base + (turn * slots + slot) * self.size));
            }
        }
        Ok(saving)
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
fn partition(
    ids: &[u32],
    tags: &[u32],
    retained: &[u32],
    heat: Option<&Scores>,
) -> Result<Option<[Jobs; 2]>> {
    if ids.len() <= tags.len() && retained.is_empty() && heat.is_none() {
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
    if unique.len() <= tags.len() && retained.is_empty() && heat.is_none() {
        return Ok(None);
    }
    let mut keep = [false; 512];
    for &id in tags {
        if id != ABSENT {
            *keep.get_mut(id as usize).ok_or("invalid spill tag")? = true;
            if heat.is_some() && counts[id as usize] == 0 {
                unique.push(id as usize);
            }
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
    // A dedicated hit must run there. An inactive hot entry competes
    // with new misses without forcing a load just to preserve it.
    unique.sort_unstable_by_key(|&id| {
        (
            !(keep[id] && counts[id] != 0),
            std::cmp::Reverse(heat.map_or(0, |h| h[id])),
            std::cmp::Reverse(counts[id]),
            id,
        )
    });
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
        // A previous whole-layer sweep may have used any physical slot.
        // No owner can inherit those tags, even for the same numeric ID.
        // On subsequent decode calls only the transient tail is shared.
        let clear = if self.window.is_none() { 0 } else { bounds.2 };
        self.tags[clear..].fill(ABSENT);
        self.last[clear..].fill(0);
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
        heat: Option<&Scores>,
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
        // Hits must be consumed before any later wave overwrites them.
        // In a shared window admit hot misses first. In a cycling private
        // bank, leave them for the last wave so they survive the sweep.
        let shared = self.window.is_some();
        unique.sort_unstable_by_key(|&id| {
            let score = heat.map_or(0, |h| h[id]);
            (
                physical[id] == ABSENT,
                if shared { !score } else { score },
                touched[id],
            )
        });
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
                let rank = |tag: u32| heat.and_then(|h| h.get(tag as usize)).copied().unwrap_or(0);
                available
                    .sort_unstable_by_key(|&s| (s >= tail, rank(self.tags[s]), self.last[s], s));
                let mut free = available.into_iter();
                for &id in wave {
                    if route[id] == ABSENT {
                        let slot = if shared && heat.is_some() {
                            let a = free.as_slice();
                            let front = *a.first().ok_or("insufficient unpinned slots")?;
                            let back = *a.last().ok_or("insufficient unpinned slots")?;
                            let colder = rank(id as u32) < rank(self.tags[front]);
                            let selected = upload_bounds::spill_choice(
                                first,
                                end,
                                tail,
                                self.tags.len(),
                                front,
                                back,
                                colder,
                            )
                            .ok_or("invalid shared expert candidate")?;
                            if selected == front {
                                free.next()
                            } else {
                                free.next_back()
                            }
                        } else {
                            free.next()
                        }
                        .ok_or("insufficient unpinned slots")?;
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
}

impl Pool {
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
                a.dot_packed,
            ) == (
                b.matrix.k,
                b.matrix.n,
                b.matrix.kind,
                b.matrix.amd_packed,
                b.matrix.intel_packed,
                b.matrix.apple_packed,
                b.matrix.dot_packed,
            )
        };
        r.pair()
            .is_ok_and(|pair| self.matrices.iter().zip(pair).all(same))
    }

    /// Give the pool to a layer, or back. What it held belongs to another.
    pub(super) fn assign(&mut self, layer: Option<usize>) {
        let cache = self.cache.get_mut();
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
    #[cfg(all(feature = "cuda", windows, target_pointer_width = "64"))]
    windows: Option<Box<RefCell<window::Windows>>>,
    scores: Option<Box<RefCell<Scores>>>,
    #[cfg(feature = "cuda")]
    ahead: bool,
    #[cfg(feature = "cuda")]
    auto_stage: bool,
    sources: BTreeMap<&'static str, Source>,
    cache: RefCell<Cache>,
    /// Experts found on the card, in the own slots or the shared pool.
    found: Cell<u64>,
}

impl Resident {
    #[cfg(all(feature = "cuda", windows, target_pointer_width = "64"))]
    pub(super) fn window_limit(&mut self, config: window::Config) {
        self.windows = Some(Box::new(RefCell::new(window::Windows::new(config))));
    }

    pub(super) fn slots(&self) -> usize {
        self.cache.borrow().tags.len()
    }

    pub(super) fn new(slots: usize) -> Result<Self> {
        Ok(Self {
            sources: BTreeMap::new(),
            pool_owner: None,
            #[cfg(all(feature = "cuda", windows, target_pointer_width = "64"))]
            windows: None,
            scores: ranking()?.map(|_| Box::new(RefCell::new([0; 512]))),
            #[cfg(feature = "cuda")]
            ahead: false,
            #[cfg(feature = "cuda")]
            auto_stage: false,
            cache: RefCell::new(Cache::new(slots)?),
            found: Cell::new(0),
        })
    }

    #[cfg(feature = "cuda")]
    pub(super) fn flash_policy(&mut self, first: bool, automatic: bool) -> Result<()> {
        let setting = crate::driver::selection::explicit("MOENET_CUDA_PAGING")?;
        self.auto_stage = automatic;
        let (hot, ahead) = match setting.as_deref() {
            None if automatic => (true, false),
            None | Some("0") => return Ok(()),
            Some("hot") => (true, false),
            Some("ahead") => (false, true),
            Some("all") => (true, true),
            _ => return Err("MOENET_CUDA_PAGING must be auto, 0, hot, ahead or all".into()),
        };
        if ahead && !staging_enabled(self.auto_stage)? {
            return Err("CUDA read-ahead needs MOENET_CUDA_STAGING=1".into());
        }
        self.scores = hot.then(|| Box::new(RefCell::new([0; 512])));
        self.ahead = ahead;
        if first {
            eprintln!("flash_paging,hot,{hot},ahead,{ahead}");
        }
        Ok(())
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
            staging_enabled(self.auto_stage)?;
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
            dot_packed: upload.dot_packed(),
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
        go_on: &dyn Fn() -> Result<()>,
    ) -> Result<usize> {
        let size = self.pair()?.iter().map(|s| s.size).sum::<usize>();
        let ids = expert_store::choose(order, budget.share(size as u64))?;
        let mut scratch = Ahead::default();
        let mut done = 0;
        while done < ids.len() {
            go_on()?;
            let Some((block, n)) = budget.block(&mut engine.gpu, ids.len() - done, size as u64)?
            else {
                break;
            };
            // Each block has the up matrices first, then the down matrices.
            let mut base = 0;
            for name in [UP, DOWN] {
                let source = self.sources.get_mut(name).ok_or("missing paged expert")?;
                let saved = source.hold(engine, &ids[done..done + n], (block, base), &mut scratch);
                budget.saving += saved?;
                base += n * source.size;
            }
            done += n;
        }
        for s in self.sources.values() {
            let came = s.came.take();
            budget.filling += came.iter().map(|c| c[1]).sum::<u64>();
        }
        budget.reading += scratch.reading;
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
            && staging_enabled(self.auto_stage)?
        {
            let s = engine.s;
            let end = crate::arena_map::meets(s.partials + s.partial_words, s.products);
            let [a, b] = self.pair()?;
            let address = |source: &Source, lane| {
                source.upload.pack?;
                upload_bounds::dma_lane(s.partials, s.partial_words, end, source.size, lane)
            };
            address(a, 0).zip(address(b, 1)).map(|(a, b)| [a, b])
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let staged = None;
        if let Some(heat) = &self.scores {
            observe(
                &mut heat.borrow_mut(),
                ids,
                ranking()?.unwrap_or(Decay::Fast),
            )?;
        }
        let own = self.pair()?.map(|s| &s.matrix);
        let Some(mut p) = engine
            .pool
            .take_if(|p| p.layer.is_some() || (p.spill && jobs.is_none()))
        else {
            return self.run_in(engine, rows, ids, jobs, own, &self.cache, staged, false);
        };
        let result = (|| {
            // During a sweep the shared bank will be reassigned on the
            // next layer. Preserve hot pairs in the layer's own bank.
            let sweep = p.layer.is_some();
            if sweep && self.scores.is_none() {
                return self.run_in(
                    engine,
                    rows,
                    ids,
                    jobs,
                    p.matrices.each_ref(),
                    &p.cache,
                    staged,
                    sweep,
                );
            }
            let cache = p.cache.get_mut();
            let retained = if p.layer.is_some() {
                &cache.tags[..]
            } else {
                cache.activate(p.owners, self.pool_owner.ok_or("missing pool owner")?)?;
                let (first, end, _) = cache.window.ok_or("missing pool window")?;
                &cache.tags[first..end]
            };
            let heat = self.scores.as_ref().map(|h| h.borrow());
            let queues = partition(ids, &self.cache.borrow().tags, retained, heat.as_deref())?;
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
                        sweep,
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
                    sweep,
                )
            } else {
                self.run_in(engine, rows, ids, jobs, own, &self.cache, staged, sweep)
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
        _sweep: bool,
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
        let heat = self.scores.as_ref().map(|h| h.borrow());
        let hits = cache.borrow().hits;
        cache
            .borrow_mut()
            .submit(ids, heat.as_deref(), |fills, mapped| {
                let began = Instant::now();
                let schedule = if staged.is_some() && fills.len() > 1 {
                    ordered.clear();
                    ordered.extend_from_slice(fills);
                    ordered.sort_unstable_by_key(|&(id, _)| id);
                    ordered.as_slice()
                } else {
                    fills
                };
                #[cfg(all(feature = "cuda", windows, target_pointer_width = "64"))]
                let mut windows = self
                    .windows
                    .as_ref()
                    .filter(|_| !fills.is_empty())
                    .map(|w| w.borrow_mut());
                #[cfg(all(feature = "cuda", windows, target_pointer_width = "64"))]
                if let Some(host) = &mut windows {
                    host.prepare(sources, schedule, _sweep, heat.as_deref())?;
                }
                // Alternate copies across lanes even at an odd bank or view
                // boundary. Neither the physical slot nor job number changes.
                let mut lane = 0;
                // Only the file views of Windows CUDA need the side.
                #[allow(clippy::unused_enumerate_index)]
                for (_side, (source, matrix)) in sources.into_iter().zip([up, down]).enumerate() {
                    let mut visit = |file: &DeviceBank, jobs: &[(usize, u32)]| -> Result<()> {
                        let mut transfer = |id, slot| -> Result<()> {
                            source.fill_into(
                                file,
                                matrix,
                                engine,
                                id,
                                slot,
                                &mut scratch,
                                staged.map(|addresses| (lane, addresses[lane])),
                            )?;
                            lane ^= 1;
                            Ok(())
                        };
                        #[cfg(feature = "cuda")]
                        if staged.is_some() && self.ahead {
                            return ahead::run(
                                file,
                                source.kept.map_or(0, |(_, count)| count),
                                jobs,
                                transfer,
                            );
                        }
                        jobs.iter().try_for_each(|&(id, slot)| transfer(id, slot))
                    };
                    #[cfg(all(feature = "cuda", windows, target_pointer_width = "64"))]
                    if let Some(ref host) = windows {
                        host.visit(_side, &source.file, staged.is_some(), visit)?;
                        continue;
                    }
                    visit(&source.file, schedule)?;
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

    pub(super) fn audit_draft(&self, block: usize) {
        let x = self.cache.borrow();
        let bytes: u64 = self.sources.values().map(|s| s.size as u64).sum();
        eprintln!("draft_expert_residency,block,{block},slots,{},waves,{},hits,{},misses,{},upload_bytes,{}",
            x.tags.len(), x.waves, x.hits, x.misses, x.misses.saturating_mul(bytes));
    }

    pub(super) fn audit(&self, block: usize) {
        #[cfg(all(feature = "cuda", windows, target_pointer_width = "64"))]
        if let Some(windows) = &self.windows {
            windows.borrow().audit(block);
        }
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
        let [store, file] = [0, 1].map(|i| {
            let all = self.sources.values().map(|s| s.came.get()[i]);
            let pairs = self.sources.get(UP).map_or(0, |s| s.came.get()[i][0]);
            (pairs, all.map(|c| c[1]).sum::<u64>() / 1000)
        });
        let held = self.sources.get(UP).map_or(0, |s| {
            s.kept.map_or(0, |k| k.1) + s.held.iter().flatten().count()
        });
        eprintln!("expert_source,block,{block},on_card,{},store,{},file,{},store_us,{},file_us,{},measured,{},in_store,{held}",
            self.found.get(), store.0, file.0, store.1, file.1, if timed() { "copies" } else { "host" });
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
