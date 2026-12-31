//! Synchronous CUDA execution for the embedded expert kernels.
//!
//! All device resources belong to a private driver context. A call may run
//! on any worker thread. It borrows that thread's context stack and restores
//! it before returning. This crate assumes a trusted installed driver and
//! an audited mx_project PTX image with the fixed ABI below.
mod grouped;
mod image;
mod sys;
pub use grouped::Group;
use image::Image;

use std::{
    ffi::c_void,
    mem::size_of_val,
    ops::Range,
    ptr::null_mut,
    sync::{Arc, Mutex},
};
use sys::{Driver, Handle};

type Result<T> = std::result::Result<T, String>;

/// Encoded weight layout for an entire pair in the native CUDA profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Format {
    MxFp4 = 2,
    Q8 = 3,
    F16 = 4,
}

const JOBS: usize = 160;
const MAX_WIDTH: usize = 7168;
// Upload each job as a matrix address and a checked source row.
const RECORD: usize = 16;
const GROUP_RECORD: usize = 80;
const CODES: usize = JOBS * GROUP_RECORD;
struct PairPlan {
    format: Format,
    jobs: usize,
    k: usize,
    n: usize,
    groups: usize,
    grouped: bool,
}
const STEPS: usize = CODES + JOBS * MAX_WIDTH;
const OUTPUT: usize = STEPS + JOBS * MAX_WIDTH / 32 * 4;

// cuCtxDestroy owns all remaining allocations and modules in this private
// context, including on partial construction failures.
struct Owner {
    api: &'static Driver,
    raw: Handle,
}
impl Drop for Owner {
    fn drop(&mut self) {
        // SAFETY: sole owner of the successfully created context. No operation
        // can still be borrowing it and no other context is affected.
        unsafe {
            (self.api.destroy)(self.raw);
        }
    }
}

// On normal return, propagate restoration failures. On early returns or
// unwinding still pop the current entry. Never pop a second entry on error.
struct Current<'a>(Option<&'a Owner>);
impl Current<'_> {
    fn restore(mut self) -> Result<()> {
        let owner = self.0.take().expect("current context");
        let mut old = null_mut();
        // SAFETY: matched successful create/push on this thread.
        owner
            .api
            .check("pop context", unsafe { (owner.api.pop)(&mut old) })?;
        if old != owner.raw {
            return Err("CUDA context stack changed".into());
        }
        Ok(())
    }
}
impl Drop for Current<'_> {
    fn drop(&mut self) {
        if let Some(owner) = self.0 {
            let mut old = null_mut();
            // SAFETY: matched successful create/push on this thread.
            unsafe {
                (owner.api.pop)(&mut old);
            }
        }
    }
}

struct GroupedKernels {
    retile: Handle,
    mma: Handle,
    ggml: Handle,
    half: Handle,
}

struct Context {
    owner: Owner,
    project: Handle,
    grouped: Option<GroupedKernels>,
    q8: Handle,
    half: Handle,
    activate: Handle,
    pack: Handle,
    scratch: u64,
    gate: Mutex<()>,
}

// SAFETY: CUDA driver contexts can migrate between threads. These opaque
// handles are never dereferenced by Rust. All use after construction is
// bracketed by push/pop and serialized, including scratch and buffer frees.
// The last Arc releases the context only after every associated buffer dies.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    fn grouped(&self) -> Result<&GroupedKernels> {
        self.grouped
            .as_ref()
            .ok_or_else(|| "grouped CUDA kernels require SM80+".into())
    }

    fn run<T>(&self, f: impl FnOnce(&Driver) -> Result<T>) -> Result<T> {
        let _guard = self.gate.lock().map_err(|_| "CUDA operation panicked")?;
        let api = self.owner.api;
        // SAFETY: the borrowed private context remains live throughout f.
        api.check("push context", unsafe { (api.push)(self.owner.raw) })?;
        let current = Current(Some(&self.owner));
        let result = f(api);
        current.restore()?;
        result
    }
}

pub struct Device {
    ctx: Arc<Context>,
    name: String,
    capability: (i32, i32),
}

pub struct Buffer {
    ctx: Arc<Context>,
    ptr: u64,
    bytes: usize,
    initialized: Uploads,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let _ = self.ctx.run(|api| {
            // SAFETY: unique owned cuMemAlloc address in this context.
            api.check("free", unsafe { (api.free)(self.ptr) })
        });
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    Raw,
    Tiled(Format, usize, usize),
}

// Sorted, disjoint spans. Raw uploads can be assembled from chunks. A tile
// is a whole matrix whose interpretation depends on both dimensions.
#[derive(Default)]
struct Uploads(Vec<(Range<usize>, Layout)>);

impl Uploads {
    fn contains(&self, span: Range<usize>, layout: Layout) -> bool {
        let slot = self.0.partition_point(|(r, _)| r.end <= span.start);
        self.0.get(slot).is_some_and(|(r, kind)| {
            *kind == layout
                && match layout {
                    Layout::Raw => r.start <= span.start && span.end <= r.end,
                    Layout::Tiled(..) => *r == span,
                }
        })
    }

    fn complete(
        &mut self,
        result: Result<()>,
        mut span: Range<usize>,
        layout: Layout,
    ) -> Result<()> {
        if let Err(error) = result {
            // A failed driver operation may have partially overwritten a slot.
            self.0.clear();
            return Err(error);
        }
        let raw = Layout::Raw;
        let low = self.0.partition_point(|(r, kind)| {
            r.end < span.start || (r.end == span.start && !(layout == raw && *kind == raw))
        });
        // Replacing a resident expert usually leaves its layout unchanged.
        if self
            .0
            .get(low)
            .is_some_and(|(r, kind)| *kind == layout && *r == span)
        {
            return Ok(());
        }
        let high = self.0.partition_point(|(r, kind)| {
            r.start < span.end || (r.start == span.end && layout == raw && *kind == raw)
        });
        let old = &self.0[low..high];
        // Preserve raw bytes on either side. Any overlap invalidates an
        // old tiled matrix in its entirety, including its scales.
        let left = old
            .first()
            .filter(|(r, kind)| *kind == raw && r.start < span.start)
            .map(|(r, _)| r.start..span.start);
        let right = old
            .last()
            .filter(|(r, kind)| *kind == raw && r.end > span.end)
            .map(|(r, _)| span.end..r.end);
        if layout == raw {
            if let Some(r) = left {
                span.start = r.start;
            }
            if let Some(r) = right {
                span.end = r.end;
            }
            self.0.splice(low..high, [(span, raw)]);
        } else {
            self.0.splice(
                low..high,
                left.into_iter()
                    .map(|r| (r, raw))
                    .chain([(span, layout)])
                    .chain(right.map(|r| (r, raw))),
            );
        }
        Ok(())
    }
}

impl Buffer {
    pub fn write(&mut self, offset: usize, bytes: &[u8]) -> Result<()> {
        let end = offset
            .checked_add(bytes.len())
            .filter(|&n| n <= self.bytes)
            .ok_or("CUDA upload out of range")?;
        if bytes.is_empty() {
            return Ok(());
        }
        let result = self.ctx.run(|api| {
            // SAFETY: the checked interval is inside this live allocation.
            // The synchronous API consumes the source before returning.
            api.check("upload weights", unsafe {
                (api.upload)(self.ptr + offset as u64, bytes.as_ptr().cast(), bytes.len())
            })
        });
        self.initialized.complete(result, offset..end, Layout::Raw)
    }

    fn address(&self, ctx: &Arc<Context>, offset: usize, len: usize) -> Result<u64> {
        self.address_for(ctx, offset, len, Layout::Raw)
    }

    fn address_for(
        &self,
        ctx: &Arc<Context>,
        offset: usize,
        len: usize,
        layout: Layout,
    ) -> Result<u64> {
        if !Arc::ptr_eq(ctx, &self.ctx) {
            return Err("CUDA matrix belongs to another context".into());
        }
        let end = offset
            .checked_add(len)
            .ok_or("CUDA matrix offset overflow")?;
        if !self.initialized.contains(offset..end, layout) {
            return Err("missing CUDA matrix or incompatible weight layout".into());
        }
        Ok(self.ptr + offset as u64)
    }
}

fn sources(jobs: usize, k: usize, len: usize) -> Result<usize> {
    let rows = len.checked_div(k).ok_or("invalid CUDA width")?;
    if !(1..=JOBS).contains(&jobs) || !(1..=JOBS).contains(&rows) {
        return Err("invalid CUDA job or input count".into());
    }
    Ok(rows)
}

fn extent(jobs: usize, k: usize, n: usize, codes: usize, steps: usize) -> Result<usize> {
    if !(1..=JOBS).contains(&jobs)
        || !matches!(
            (k, n),
            (768, 4096) | (4096, 768) | (1536, 7168) | (7168, 1536)
        )
        || codes != jobs * k
        || steps != jobs * k / 32
    {
        return Err("invalid CUDA MXFP4 projection shape".into());
    }
    Ok(k / 32 * 17 * n)
}

impl Device {
    /// One reusable allocation, independent of the expert residency budget.
    // Reuse the batch allocation to stage the largest Q8 matrix.
    pub const SCRATCH_BYTES: usize = 1536 * 7168 / 32 * 34;

    pub fn open(ordinal: u32) -> Result<Self> {
        let ordinal = i32::try_from(ordinal).map_err(|_| "invalid CUDA device ordinal")?;
        let api = Driver::get()?;
        let mut dev = 0;
        let mut label = [0u8; 256];
        let (mut major, mut minor) = (0, 0);
        let mut raw = null_mut();
        // SAFETY: output pointers are writable and correctly typed. Device
        // attribute 75/76 is the major/minor compute capability in cuda.h.
        unsafe {
            api.check("init", (api.init)(0))?;
            api.check("device", (api.device)(&mut dev, ordinal))?;
            api.check(
                "name",
                (api.name)(label.as_mut_ptr().cast(), label.len() as i32, dev),
            )?;
            api.check("major", (api.attribute)(&mut major, 75, dev))?;
            api.check("minor", (api.attribute)(&mut minor, 76, dev))?;
        }
        let image = Image::select((major, minor))?;
        let ptx = image.experts()?;
        // SAFETY: dev is the queried device. Success creates a current
        // context owned by Owner and restored by Current below.
        unsafe {
            api.check("create context", (api.create)(&mut raw, 0, dev))?;
        }
        let owner = Owner { api, raw };
        let current = Current(Some(&owner));
        let mut module = null_mut();
        let mut project = null_mut();
        let grouped;
        let mut q8 = null_mut();
        let mut half = null_mut();
        let mut activate = null_mut();
        let mut pack = null_mut();
        let mut scratch = 0;
        // SAFETY: the NUL-terminated embedded PTX lives through module load.
        // All symbol names are static C strings. Only resolve entries present
        // in the selected module in our freshly created context.
        unsafe {
            api.check(
                "load expert PTX",
                (api.load_module)(&mut module, ptx.as_ptr().cast()),
            )?;
            api.check(
                "resolve mx_project",
                (api.function)(&mut project, module, c"mx_project".as_ptr()),
            )?;
            api.check(
                "resolve q8_project",
                (api.function)(&mut q8, module, c"q8_project".as_ptr()),
            )?;
            api.check(
                "resolve half_project",
                (api.function)(&mut half, module, c"half_project".as_ptr()),
            )?;
            api.check(
                "resolve mx_activate",
                (api.function)(&mut activate, module, c"mx_activate".as_ptr()),
            )?;
            grouped = if image == Image::Grouped {
                let (mut retile, mut mma, mut ggml, mut half) =
                    (null_mut(), null_mut(), null_mut(), null_mut());
                api.check(
                    "resolve retile",
                    (api.function)(&mut retile, module, c"retile".as_ptr()),
                )?;
                api.check(
                    "resolve group_mma",
                    (api.function)(&mut mma, module, c"group_mma".as_ptr()),
                )?;
                api.check(
                    "resolve group_ggml",
                    (api.function)(&mut ggml, module, c"group_ggml".as_ptr()),
                )?;
                api.check(
                    "resolve group_half",
                    (api.function)(&mut half, module, c"group_half".as_ptr()),
                )?;
                Some(GroupedKernels {
                    retile,
                    mma,
                    ggml,
                    half,
                })
            } else {
                None
            };
            api.check(
                "resolve mx_pack",
                (api.function)(&mut pack, module, c"mx_pack".as_ptr()),
            )?;
            api.check(
                "allocate expert scratch",
                (api.alloc)(&mut scratch, Self::SCRATCH_BYTES),
            )?;
        }
        current.restore()?;
        let end = label.iter().position(|x| *x == 0).unwrap_or(label.len());
        Ok(Self {
            ctx: Arc::new(Context {
                owner,
                project,
                grouped,
                q8,
                half,
                activate,
                pack,
                scratch,
                gate: Mutex::new(()),
            }),
            name: String::from_utf8_lossy(&label[..end]).into_owned(),
            capability: (major, minor),
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn capability(&self) -> (i32, i32) {
        self.capability
    }
    pub fn supports_grouped(&self) -> bool {
        self.ctx.grouped.is_some()
    }
    pub fn free_bytes(&self) -> Result<u64> {
        self.ctx.run(|api| {
            let (mut free, mut total) = (0, 0);
            // SAFETY: both outputs are live size_t values.
            api.check("free memory", unsafe { (api.info)(&mut free, &mut total) })?;
            Ok(free as u64)
        })
    }
    pub fn alloc(&self, bytes: usize) -> Result<Buffer> {
        if bytes == 0 || bytes > isize::MAX as usize {
            return Err("invalid CUDA allocation size".into());
        }
        let ptr = self.ctx.run(|api| {
            let mut ptr = 0;
            // SAFETY: allocation is in the current private context. The
            // returned pointer is owned by Buffer and inaccessible to callers.
            api.check("allocate weights", unsafe { (api.alloc)(&mut ptr, bytes) })?;
            Ok(ptr)
        })?;
        Ok(Buffer {
            ctx: self.ctx.clone(),
            ptr,
            bytes,
            initialized: Uploads::default(),
        })
    }

    /// Each (buffer, matrix offset, source row) selects a projection.
    /// Multiple jobs may read the same row of codes and scales.
    /// Mode 0 follows the native CPU profile, 1 follows GGML, and 2
    /// follows the CUDA worker, including its *up-projection activation*.
    /// The returned vectors follow input order, including repeated experts.
    pub fn project(
        &self,
        weights: &[(&Buffer, usize, usize)],
        k: usize,
        n: usize,
        codes: &[i8],
        steps: &[f32],
        mode: u32,
    ) -> Result<Vec<f32>> {
        let jobs = weights.len();
        let rows = sources(jobs, k, codes.len())?;
        let len = extent(rows, k, n, codes.len(), steps.len())?;
        if mode > 2 || !steps.iter().all(|x| x.is_finite()) {
            return Err("invalid CUDA projection mode or nonfinite scale".into());
        }
        let mut pointers = [0u64; JOBS * 2];
        let pointers = &mut pointers[..jobs * 2];
        for (dst, &(buffer, offset, row)) in pointers.chunks_exact_mut(2).zip(weights) {
            if row >= rows {
                return Err("invalid CUDA source row".into());
            }
            dst[0] = buffer.address(&self.ctx, offset, len)?;
            dst[1] = row as u64;
        }
        self.launch_projection([k, n, jobs, jobs], pointers, codes, steps, mode)
    }

    fn launch_projection(
        &self,
        [k, n, jobs, groups]: [usize; 4],
        pointers: &[u64],
        codes: &[i8],
        steps: &[f32],
        mode: u32,
    ) -> Result<Vec<f32>> {
        let mut out = vec![0f32; jobs * n];
        self.ctx.run(|api| {
            let tile = Tile::new(self.ctx.scratch);
            // SAFETY: extent() bounds every partition. The gate exclusively
            // holds scratch and upload consumes each source synchronously.
            unsafe {
                api.check(
                    "upload pointers",
                    (api.upload)(
                        tile.matrices,
                        pointers.as_ptr().cast(),
                        size_of_val(pointers),
                    ),
                )?;
                api.check(
                    "upload codes",
                    (api.upload)(tile.codes, codes.as_ptr().cast(), codes.len()),
                )?;
                api.check(
                    "upload scales",
                    (api.upload)(tile.scales, steps.as_ptr().cast(), size_of_val(steps)),
                )?;
                self.ctx.projection(tile, k, n, jobs, groups, mode)?;
                self.ctx.readback(tile.output, &mut out)?;
            }
            Ok(())
        })?;
        finite(out)
    }

    /// CUDA worker arithmetic only. A job holds the up and down offsets
    /// and a source row. Pack each full latent once for all jobs in the wave.
    pub fn pair(
        &self,
        format: Format,
        weights: &[(&Buffer, usize, usize, usize)],
        k: usize,
        n: usize,
        latent: &[f32],
    ) -> Result<Vec<f32>> {
        let jobs = weights.len();
        let rows = sources(jobs, k, latent.len())?;
        let mx = extent(rows, k, n, latent.len(), latent.len() / 32)?;
        let size = match format {
            Format::MxFp4 => mx,
            Format::Q8 => 2 * mx,
            Format::F16 => 2 * k * n,
        };
        if k >= n || !latent.iter().all(|x| x.is_finite()) {
            return Err("invalid CUDA expert pair input".into());
        }
        // During the up launch, the short latent code row leaves enough
        // room for two tables. Packing hidden rows reclaims the up table.
        let mut ptrs = [[0u64; 2]; 2 * JOBS];
        for (j, &(buffer, up, down, row)) in weights.iter().enumerate() {
            if row >= rows || (format != Format::MxFp4 && (up | down) & 1 != 0) {
                return Err("invalid CUDA latent row or weight alignment".into());
            }
            ptrs[j] = [buffer.address(&self.ctx, down, size)?, j as u64];
            ptrs[jobs + j] = [buffer.address(&self.ctx, up, size)?, row as u64];
        }
        self.launch_pair(
            PairPlan {
                format,
                jobs,
                k,
                n,
                groups: jobs,
                grouped: false,
            },
            ptrs[..2 * jobs].as_flattened(),
            latent,
        )
    }

    // Both callers validate all addresses and source/destination indices.
    fn launch_pair(&self, plan: PairPlan, ptrs: &[u64], latent: &[f32]) -> Result<Vec<f32>> {
        let PairPlan {
            format,
            jobs,
            k,
            n,
            groups,
            grouped,
        } = plan;
        let mode = format as u32 + if grouped { 4 } else { 0 };
        let rows = latent.len() / k;
        let table_bytes = groups * if grouped { GROUP_RECORD } else { RECORD };
        if table_bytes > CODES || size_of_val(ptrs) != 2 * table_bytes {
            return Err("invalid CUDA tables".into());
        }
        let mut out = vec![0f32; jobs * k];
        self.ctx.run(|api| {
            let down = Tile::new(self.ctx.scratch);
            let up = Tile {
                matrices: down.matrices + table_bytes as u64,
                codes: down.codes + CODES as u64,
                ..down
            };
            // SAFETY: jobs<=160, k<=1536 and n<=7168. The two tables
            // occupy at most 2*CODES. Latent codes fit before STEPS.
            // Both k and n are multiples of 128. The gate and default
            // stream keep each scratch reuse ordered after the last read.
            unsafe {
                api.check(
                    "upload pointer tables",
                    (api.upload)(down.matrices, ptrs.as_ptr().cast(), size_of_val(ptrs)),
                )?;
                let float = format == Format::F16;
                // 2*CODES + 160*1536*4 <= STEPS. FP16 weights consume
                // binary32 rows in the otherwise unused codes partition.
                // Finish reading those rows before writing the result there.
                let input = if float { up.codes } else { up.output };
                api.check(
                    "upload latent",
                    (api.upload)(input, latent.as_ptr().cast(), size_of_val(latent)),
                )?;
                if !float {
                    self.ctx.pack(up, rows * k)?;
                }
                self.ctx.projection(up, k, n, jobs, groups, mode)?;
                let down = if float {
                    Tile {
                        codes: up.output,
                        output: up.codes,
                        ..down
                    }
                } else {
                    self.ctx.pack(down, jobs * n)?;
                    down
                };
                self.ctx.projection(down, n, k, jobs, groups, mode)?;
                self.ctx.readback(down.output, &mut out)?;
            }
            Ok(())
        })?;
        finite(out)
    }
}

fn finite(out: Vec<f32>) -> Result<Vec<f32>> {
    // A branchless reduction lets LLVM check whole vectors at a time.
    if !out.iter().fold(true, |valid, v| valid & v.is_finite()) {
        return Err("nonfinite CUDA projection result".into());
    }
    Ok(out)
}

#[derive(Clone, Copy)]
struct Tile {
    matrices: u64,
    codes: u64,
    scales: u64,
    output: u64,
}
impl Tile {
    fn new(base: u64) -> Self {
        Self {
            matrices: base,
            codes: base + CODES as u64,
            scales: base + STEPS as u64,
            output: base + OUTPUT as u64,
        }
    }
}

impl Context {
    // SAFETY contract for the private launch helpers: caller holds the
    // context gate, sizes have passed extent(), device addresses refer
    // to this context's live buffers and arguments match the trusted PTX.
    unsafe fn pack(&self, mut tile: Tile, elems: usize) -> Result<()> {
        let api = self.owner.api;
        let mut count = elems as u32;
        let mut args = [
            param(&mut tile.output),
            param(&mut tile.codes),
            param(&mut tile.scales),
            param(&mut count),
        ];
        // SAFETY: count is a multiple of the 128-thread block size.
        api.check("mx_pack", unsafe {
            (api.launch)(
                self.pack,
                count / 128,
                1,
                1,
                128,
                1,
                1,
                0,
                null_mut(),
                args.as_mut_ptr(),
                null_mut(),
            )
        })
    }
    unsafe fn projection(
        &self,
        mut tile: Tile,
        k: usize,
        n: usize,
        jobs: usize,
        groups: usize,
        mode: u32,
    ) -> Result<()> {
        let api = self.owner.api;
        let mut input = k as u32;
        let mut rows = n as u32;
        let mut profile = mode;
        let mut args = [
            param(&mut tile.matrices),
            param(&mut tile.codes),
            param(&mut tile.scales),
            param(&mut tile.output),
            param(&mut input),
            param(&mut rows),
            param(&mut profile),
        ];
        let (function, height) = match mode {
            0..=2 => (self.project, 16),
            3 => (self.q8, 16),
            4 => (self.half, 4),
            6 | 7 => (self.grouped()?.mma, 64),
            8 => (self.grouped()?.half, 4),
            9 => (self.grouped()?.ggml, 64),
            _ => return Err("unknown CUDA kernel".into()),
        };
        // SAFETY: all supported row counts are multiples of the kernel height.
        api.check("expert projection", unsafe {
            (api.launch)(
                function,
                rows / height,
                groups as u32,
                1,
                128,
                1,
                1,
                0,
                null_mut(),
                args.as_mut_ptr(),
                null_mut(),
            )
        })?;
        if matches!(mode,2..=4|6..=8) && k < n {
            let mut count = (jobs * n) as u32;
            let mut act = [param(&mut tile.output), param(&mut count)];
            // SAFETY: output holds exactly count results in this stream.
            api.check("mx_activate", unsafe {
                (api.launch)(
                    self.activate,
                    count.div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    null_mut(),
                    act.as_mut_ptr(),
                    null_mut(),
                )
            })?;
        }
        Ok(())
    }
    unsafe fn readback(&self, source: u64, out: &mut [f32]) -> Result<()> {
        let api = self.owner.api;
        // SAFETY: the matching launch fills out.len() floats. Download is
        // synchronous and the destination remains exclusively borrowed.
        unsafe {
            api.check("synchronize", (api.sync)())?;
            api.check(
                "download result",
                (api.download)(out.as_mut_ptr().cast(), source, size_of_val(out)),
            )
        }
    }
}

fn param<T>(v: &mut T) -> *mut c_void {
    std::ptr::from_mut(v).cast()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_to_move_device_and_share_read_only_weights() {
        fn required<T: Send + Sync>() {}
        required::<Device>();
        required::<Buffer>();
    }

    #[test]
    fn sparse_uploads_preserve_holes_and_coalesce_touching_ranges() {
        let mut spans = Uploads::default();
        let raw = Layout::Raw;
        for span in [128..256, 32..128, 0..16, 40..70, 300..308] {
            spans.complete(Ok(()), span, raw).unwrap();
        }
        assert_eq!(spans.0, [(0..16, raw), (32..256, raw), (300..308, raw)]);
        spans.complete(Ok(()), 16..300, raw).unwrap();
        assert_eq!(spans.0, [(0..308, raw)]);
    }

    #[test]
    fn tiled_lookups_require_the_exact_slot_format_and_direction() {
        for (k, n) in [(768, 4096), (1536, 7168)] {
            for format in [Format::MxFp4, Format::Q8] {
                let size = k * n / 32 * if format == Format::Q8 { 34 } else { 17 };
                let up = Layout::Tiled(format, k, n);
                let down = Layout::Tiled(format, n, k);
                let mut spans = Uploads::default();
                spans.complete(Ok(()), size..2 * size, down).unwrap();
                spans.complete(Ok(()), 0..size, up).unwrap();
                spans.complete(Ok(()), 0..size, up).unwrap();
                assert!(spans.contains(0..size, up));
                assert!(spans.contains(size..2 * size, down));
                assert!(!spans.contains(0..size, down));
                assert!(!spans.contains(0..size, Layout::Raw));
                assert!(!spans.contains(16..size + 16, up));
                assert!(!spans.contains(0..size - 16, up));
                assert_eq!(
                    spans.contains(0..size, Layout::Tiled(Format::Q8, k, n)),
                    format == Format::Q8
                );
            }
        }
    }

    #[test]
    fn partial_rewrites_invalidate_whole_tiles_and_preserve_unaffected_raw_bytes() {
        let mut spans = Uploads::default();
        let raw = Layout::Raw;
        let tiled = Layout::Tiled(Format::Q8, 768, 4096);
        spans.complete(Ok(()), 0..128, raw).unwrap();
        assert!(!spans.contains(32..96, tiled));
        spans.complete(Ok(()), 32..96, tiled).unwrap();
        assert!(spans.contains(0..32, raw));
        assert!(spans.contains(32..96, tiled));
        assert!(spans.contains(96..128, raw));
        assert!(!spans.contains(0..128, raw));
        spans.complete(Ok(()), 48..64, raw).unwrap();
        assert!(!spans.contains(32..96, tiled));
        assert!(!spans.contains(32..96, raw));
        assert!(spans.contains(48..64, raw));
        spans.complete(Ok(()), 32..96, raw).unwrap();
        assert!(spans.contains(0..128, raw));
        assert!(spans.complete(Err("failed".into()), 32..96, tiled).is_err());
        assert!(!spans.contains(32..96, tiled));
        assert!(!spans.contains(32..96, raw));
    }

    #[test]
    fn expected_extents_fit_the_four_scratch_partitions() {
        for (k, n, size) in [(768, 4096, 1_671_168), (1536, 7168, 5_849_088)] {
            for (k, n) in [(k, n), (n, k)] {
                for jobs in [1, 10, 160] {
                    assert_eq!(extent(jobs, k, n, jobs * k, jobs * k / 32), Ok(size));
                    assert!(jobs * RECORD <= CODES);
                    assert!(CODES + jobs * k <= STEPS);
                    if k < n {
                        assert!(2 * CODES + jobs * k * 4 <= STEPS);
                        assert!((jobs * k).is_multiple_of(128) && (jobs * n).is_multiple_of(128));
                    }
                    assert!(STEPS + jobs * k / 32 * 4 <= OUTPUT);
                    assert!(OUTPUT + jobs * n * 4 <= Device::SCRATCH_BYTES);
                }
            }
        }
        assert!(extent(0, 768, 4096, 0, 0).is_err());
        assert!(extent(161, 768, 4096, 161 * 768, 161 * 24).is_err());
        assert!(extent(1, 768, 4096, 767, 24).is_err());
        assert!(extent(1, 768, 4096, 768, 23).is_err());
        assert!(extent(1, usize::MAX, 4096, 768, 24).is_err());
    }
}

#[cfg(test)]
mod precision_tests;
