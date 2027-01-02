//! All attention, convolution, state, routing and reductions stay on device.
use super::*;
use crate::driver::{dot, r9700};

#[path = "../../fusion_bounds.rs"]
pub(super) mod bounds;

// Keep the ordinary launches available for A/B testing and for paths
// whose ISA, reduction profile or scratch ownership differs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Fusion {
    #[default]
    Off,
    Decode,
    Residual,
    All,
}
impl Fusion {
    fn parse(value: &str, qualified: bool) -> Result<Self> {
        match value {
            "auto" => Ok(if qualified { Self::Decode } else { Self::Off }),
            "off" => Ok(Self::Off),
            "residual" => Ok(Self::Residual),
            "all" => Ok(Self::All),
            _ => Err("MOENET_FUSION must be auto, off, residual or all".into()),
        }
    }
    // Only enable the measured one-row scheduling change by default.
    // The qualification sweep explicitly selects All for wider tiles.
    pub(super) fn for_rows(self, rows: u32) -> Self {
        match self {
            Self::Decode if rows == 1 => Self::All,
            Self::Decode => Self::Off,
            explicit => explicit,
        }
    }
    fn qualified(matrix: bool, arch: Option<&str>, product: &str) -> bool {
        matrix && arch == Some("sm_120") && product == "NVIDIA GeForce RTX 5090"
    }
    pub(super) fn select(gpu: &Gpu, matrix: bool) -> Result<Self> {
        let value = std::env::var_os("MOENET_FUSION").unwrap_or_else(|| "auto".into());
        if matrix && value == "auto" && gpu.tuned_gfx1201() {
            return Ok(Self::All);
        }
        Self::parse(
            value.to_str().ok_or("invalid MOENET_FUSION")?,
            Self::qualified(matrix, gpu.architecture().as_deref(), gpu.name()),
        )
    }
}

// One immutable input over consecutive projections on the same queue.
// pack_codes depends only on the contiguous 32-value blocks, not on the
// weight format. Float projections neither read nor change codes/scales.
// Keep this local to a batch: the next tile can overwrite the same offsets.
// The codes of a rotated matrix share the buffers and differ in `form`.
/// What one pass over the residual already did for a later launch.
#[derive(Default)]
pub(super) struct Carry {
    /// The mixer's write, still to be committed: mix, write and its input.
    write: Option<[u32; 3]>,
    /// The block whose inputs are ready.
    fed: Option<usize>,
    /// The codes of the mixer's input.
    pub(super) x: bool,
    /// The codes of the routed branch's input.
    pub(super) q: bool,
}

struct ProjectionInput {
    base: u32,
    rows: u32,
    packed: Option<(u32, u32, u32)>,
    // Private expert input and output packs never alias mixer scratch.
    expert_pack: Option<(u32, u32, u32)>,
}

impl ProjectionInput {
    fn new(base: u32, rows: u32) -> Self {
        Self {
            base,
            rows,
            packed: None,
            expert_pack: None,
        }
    }

    fn needs_pack(&mut self, rows: u32, k: u32, form: u32) -> bool {
        self.packed.replace((rows, k, form)) != Some((rows, k, form))
    }
}

impl Engine {
    // Optional qualification-only observer. The computation never consumes a
    // captured tensor. Output is private to a new, caller-provided directory.
    #[cfg(feature = "qualification")]
    fn capture(&mut self, name: &str, groups: u32, p: &[u32; 32]) -> Result<()> {
        let Some(path) = std::env::var_os("MOENET_DRAFT_TRACE") else {
            return Ok(());
        };
        let mut dump = |tag: &str, off: u32, n: u32| -> Result<()> {
            let mut buf = vec![0u8; n as usize * 4];
            self.gpu.read(self.arena, off as usize * 4, &mut buf)?;
            let file =
                std::path::Path::new(&path).join(format!("{:05}-{tag}.bin", self.dispatches));
            std::fs::File::create_new(file)
                .and_then(|mut f| std::io::Write::write_all(&mut f, &buf))
                .map_err(|e| e.to_string())
        };
        match name {
            "draft_pair" => dump("pair", p[4], groups * p[5]),
            "draft_norm" => dump("norm", p[4], groups * p[5]),
            "ggml_project" | "ggml_gate" | "ggml_mx120_project" => dump("proj", p[1], p[5] * p[13]),
            "layernorm" => dump("idx", p[3], groups * p[4]),
            "ggml_attention" if p[21] == 1 => dump("value", p[13], p[14] * p[17] * 256),
            "attn_softmax" => dump("prob", p[11], groups * p[19]),
            "route" => {
                dump("ids", p[2], groups * 10)?;
                dump("weights", p[3], groups * 10)
            }
            "combine" => dump("combine", p[3], groups * p[4]),
            _ => Ok(()),
        }
    }
    pub(super) fn launch(&mut self, name: &str, g: u32, t: u32, w: u32, p: &[u32]) -> Result<()> {
        let mut args = [0; 32];
        args[..p.len()].copy_from_slice(p);
        if self.ggml {
            args[31] = 1;
            #[cfg(feature = "cuda")]
            if name == "ggml_project" {
                args[16] = self
                    .gpu
                    .cuda_mut()
                    .ok_or("GGML CUDA device required")?
                    .multiprocessors();
            }
        }
        if let Some(chain) = &mut self.chain {
            chain.push(beside::Call {
                name: name.into(),
                groups: g,
                threads: t,
                arena: self.arena,
                weights: w,
                params: args,
            });
            return Ok(());
        }
        self.gpu.launch(name, g, t, self.arena, w, &args)?;
        self.dispatches += 1;
        #[cfg(feature = "qualification")]
        if self.ggml {
            self.capture(name, g, &args)?;
        }
        Ok(())
    }
    pub(super) fn op(&mut self, name: &str, g: u32, p: &[u32]) -> Result<()> {
        // These kernels walk exactly 1024 logical threads in the read
        // reduction, or independent columns on write. CUDA can launch all
        // 32 logical warps at once, preserving each sum and its order.
        #[cfg(feature = "cuda")]
        if matches!(
            name,
            "resid_read" | "resid_write" | "resid_pair" | "resid_ffn" | "resid_ffn_pack"
        ) && matches!(&self.gpu, Gpu::Cuda(_))
        {
            return self.launch(name, g, 1024, self.dummy, p);
        }
        let g = if matches!(name, "pack_codes" | "pack_rotated") && self.gpu.gfx1201(r9700::WIDE) {
            r9700::unfilled(g)
        } else {
            g
        };
        self.launch(name, g, 256, self.dummy, p)
    }
    // Short batches load eight K32 blocks before they use the first.
    fn reads_ahead(&self) -> bool {
        self.gpu.gfx1201(r9700::AHEAD | r9700::WIDE)
    }
    // Whether this CUDA engine uses the wider of two equal kernels.
    #[cfg(feature = "cuda")]
    fn wide(&self, bit: u8, rows: u32) -> bool {
        matches!(&self.gpu, Gpu::Cuda(d)
            if crate::cuda::kernels::selected(bit, rows, d.capability()))
    }
    /// Whether CUDA scores the index in FP16 first, see attention_near.rs.
    /// Shorter searches were slower that way on an RTX 4090.
    fn near(&self, rows: u32, end: u32, heads: u32, keys: u32) -> bool {
        #[cfg(feature = "cuda")]
        return (end >= 65_536 || rows >= 32 && end * rows >= 1 << 19)
            && matches!(heads, 4 | 8)
            && keys.is_multiple_of(4)
            && self.gpu.matrix_info().is_some()
            && self.wide(crate::cuda::kernels::INDEX, rows);
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (rows, end, heads, keys);
            false
        }
    }
    fn pack_name(&self, rows: u32) -> &'static str {
        #[cfg(feature = "cuda")]
        if self.wide(crate::cuda::kernels::PACK, rows) {
            return "pack_codes_wide";
        }
        let _ = rows;
        "pack_codes"
    }
    #[cfg(any(test, feature = "qualification"))]
    pub(super) fn group(&mut self, rows: u32) -> Result<()> {
        self.group_ids(rows, self.s.ids)
    }
    /// Kernel, groups and threads of a product on an Apple device.
    fn apple(&self, m: &Matrix, p: &[u32], rows: u32) -> Option<(&'static str, u32, u32)> {
        use crate::driver::metal;
        let bits = self.gpu.apple();
        if bits == 0 || !self.matrix || self.ggml {
            return None;
        }
        let tensor = bits & metal::TENSOR != 0;
        let form = metal::choose(rows, p[8] != 0, tensor, tensor, None);
        if p[8] != 0 {
            return m.apple_packed.then(|| metal::expert(p, form)).flatten();
        }
        // Absent rows of a tensor tile are read from the regions that follow
        // the codes. `partials` is behind all of them.
        metal::dense(p, bits, m.apple_packed, form, u64::from(self.s.partials))
    }
    fn many(&self, rows: u32) -> bool {
        rows >= r9700::MANY_ROWS && self.gpu.gfx1201(r9700::MANY)
    }
    fn group_ids(&mut self, rows: u32, ids: u32) -> Result<()> {
        if self.matrix || (!self.ggml && self.gpu.dots(dot::EXPERTS)) {
            let mut p = [0; 19];
            p[9] = ids;
            p[13] = rows * 10;
            p[14] = self.s.groups;
            if rows <= 16 {
                self.op("matrix_group", 1, &p)?;
            } else {
                let (hist, _, records) = crate::matrix_bounds::grouped_layout(p[13])
                    .ok_or("invalid histogram geometry")?;
                p[16] = p[14] + records;
                p[17] = p[16] + hist;
                p[18] = records / 10;
                let groups = if self.gpu.gfx1201(r9700::PACK) {
                    bounds::expert_grid(hist / 256, 256)
                } else {
                    hist / 256
                };
                self.op("group_histogram", groups, &p)?;
                self.op("group_prefix", 1, &p)?;
                self.op("group_scatter", p[13].div_ceil(256), &p)?;
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project(
        &mut self,
        m: &Matrix,
        input: u32,
        output: u32,
        ld: u32,
        rows: u32,
        mode: u32,
        activate: bool,
    ) -> Result<()> {
        self.project_input(
            m,
            &mut ProjectionInput::new(input, rows),
            output,
            ld,
            mode,
            activate,
        )
    }

    // A fused producer has populated the single codes/scales pair for
    // exactly this projection. Never cache it across an intervening op.
    pub(super) fn project_packed(
        &mut self,
        m: &Matrix,
        rows: u32,
        output: u32,
        mode: u32,
        act: bool,
    ) -> Result<()> {
        if self.ggml
            || !matches!(m.kind, 8 | 39)
            || mode > 1
            || bounds::packed_blocks(rows, m.k).is_none()
        {
            return Err("invalid packed projection handoff".into());
        }
        let mut src = ProjectionInput {
            base: 0,
            rows,
            packed: Some((rows, m.k, 0)),
            expert_pack: None,
        };
        self.project_input(m, &mut src, output, m.n, mode, act)
    }

    // A helper must still receive floats, and GGML has a different
    // activation pack. In both cases leave the existing path untouched.
    fn pack_for(&self, l: &Layer, name: &str, rows: u32, k: u32) -> Option<u32> {
        let m = &l.matrices[name];
        if self.fusion.for_rows(rows) != Fusion::All
            || self.ggml
            || l.parallel.is_some()
            || m.k != k
            || !matches!(m.kind, 8 | 39)
        {
            return None;
        }
        bounds::packed_blocks(rows, k)
    }
    fn project_input(
        &mut self,
        m: &Matrix,
        src: &mut ProjectionInput,
        output: u32,
        ld: u32,
        mode: u32,
        activate: bool,
    ) -> Result<()> {
        let s = self.s;
        let input = src.base;
        let rows = src.rows;
        let int8 = is_int8(m.kind);
        let coded = int8 || m.kind == 39;
        let rotated = m.kind >= GROUPED;
        if rotated && (self.ggml || !m.k.is_multiple_of(128)) {
            return Err("invalid product with 128-wide groups".into());
        }
        let jobs = if mode == 0 { rows } else { rows * 10 };
        let input_rows = if mode == 2 { jobs } else { rows };
        let (codes, scales) = match src.expert_pack {
            Some((codes, scales, _))
                if mode == 1
                    && activate
                    && ld == m.n
                    && m.amd_packed
                    && m.kind == 39
                    && self.matrix
                    && !self.ggml =>
            {
                (codes, scales)
            }
            Some(_) if mode == 2 && !activate && src.packed == Some((jobs, m.k, 0)) => {
                let arena = s.expert.ok_or("missing expert arena")?;
                (arena.codes, arena.scales)
            }
            Some(_) => return Err("invalid fused expert projection".into()),
            None => (s.codes, s.scales),
        };
        let wide_expert = self.ggml && m.kind == 39 && jobs > 80;
        let mx120 = wide_expert && mode == 1 && m.k == 768;
        if mx120 && self.gpu.architecture().as_deref() != Some("sm_120") {
            return Err("This wide GGML MXFP4 profile requires SM120".into());
        }
        let mmq = (wide_expert && !mx120)
            || (self.ggml
                && mode == 0
                && m.kind == 8
                && (rows > 8 || (rows >= 5 && m.k >= 2048 && m.k.is_multiple_of(512))));
        let form = if rotated { m.kind } else { u32::from(mmq) };
        let pack = coded && src.needs_pack(input_rows, m.k, form);
        if pack && rotated {
            self.pack_input(m, input, input_rows)?;
        } else if pack {
            let blocks = input_rows * (m.k / 32);
            // Its launch takes longer and only pays off for larger inputs.
            if self.matrix
                && !self.ggml
                && blocks >= 2048
                && self.gpu.intel(crate::driver::intel::DENSE)
            {
                let threads = crate::driver::intel::THREADS;
                let p = [input, s.codes, s.scales, blocks];
                self.launch(
                    "intel_pack_codes",
                    blocks.div_ceil(32),
                    threads,
                    self.dummy,
                    &p,
                )?;
            } else {
                self.op(
                    if mx120 {
                        "ggml_mx120_pack"
                    } else if self.ggml {
                        "ggml_pack"
                    } else {
                        self.pack_name(input_rows)
                    },
                    if src.expert_pack.is_some() {
                        bounds::expert_grid(blocks.div_ceil(8), 256)
                    } else {
                        blocks.div_ceil(8)
                    },
                    &[input, codes, scales, blocks, u32::from(mmq)],
                )?;
            }
        }
        let (name, g) = if self.ggml && (coded || m.kind == 0) {
            ("ggml_project", m.n)
        } else if coded {
            ("quant_project", m.n.div_ceil(64))
        } else {
            ("float_project", m.n.div_ceil(8))
        };
        for bank in &m.banks {
            let mut p = [
                input,
                output,
                codes,
                scales,
                m.k,
                m.n,
                ld,
                m.kind,
                mode,
                s.ids,
                bank.first,
                bank.end,
                u32::from(activate),
                jobs,
                s.groups,
                0,
            ];
            if let Some((name, groups, threads)) = self.apple(m, &p, rows) {
                self.launch(name, groups, threads, bank.buffer, &p)?;
                continue;
            }
            if m.apple_packed {
                return Err("invalid packed Apple projection".into());
            }
            if m.dot_packed {
                if self.matrix || self.ggml || src.expert_pack.is_some() {
                    return Err("invalid packed dot projection".into());
                }
                let grid = if mode == 0 {
                    dot::dense_grid(m.k, m.n, rows)
                } else {
                    dot::expert_grid(m.k, m.n, jobs).map(|groups| (groups, 0))
                };
                let (groups, batches) = grid.ok_or("invalid packed dot extent")?;
                let mut params = [0; 17];
                params[..16].copy_from_slice(&p);
                params[16] = batches;
                let name = if mode == 0 { "dot_dense" } else { "dot_expert" };
                self.launch(name, groups, dot::THREADS, bank.buffer, &params)?;
                continue;
            }
            if m.kind == 0
                && mode == 0
                && !self.ggml
                && (bank.first, bank.end) == (0, 1)
                && rows >= self.gpu.shares_from(self.shared_from)
                && self.gpu.dots(dot::FLOAT)
            {
                if let Some((groups, batches)) =
                    dot::float_grid(m.k, m.n, rows).filter(|_| !activate)
                {
                    let mut params = [0; 17];
                    params[..16].copy_from_slice(&p);
                    params[16] = batches;
                    self.launch("dot_float", groups, 256, bank.buffer, &params)?;
                    continue;
                }
            }
            if m.intel_packed && int8 {
                if !self.matrix || self.ggml || mode != 0 || (bank.first, bank.end) != (0, 1) {
                    return Err("invalid packed Intel projection".into());
                }
                if let Some(groups) = crate::driver::intel::few_grid(m.k, m.n, rows) {
                    let threads = crate::driver::intel::FEW_THREADS;
                    self.launch("intel_dense_few", groups, threads, bank.buffer, &p)?;
                    continue;
                }
                let groups = crate::driver::intel::dense_grid(m.n, rows)
                    .ok_or("invalid packed Intel extent")?;
                let threads = crate::driver::intel::THREADS;
                self.launch("intel_dense", groups, threads, bank.buffer, &p)?;
                continue;
            }
            if self.matrix
                && int8
                && mode == 0
                && !self.ggml
                && !m.amd_packed
                && (bank.first, bank.end) == (0, 1)
                && self.gpu.intel(crate::driver::intel::DENSE)
            {
                if let Some(groups) = crate::driver::intel::few_grid(m.k, m.n, rows) {
                    let threads = crate::driver::intel::FEW_THREADS;
                    self.launch("intel_narrow_few", groups, threads, bank.buffer, &p)?;
                    continue;
                }
                if let Some(groups) = crate::driver::intel::narrow_grid(m.k, m.n, rows) {
                    let threads = crate::driver::intel::THREADS;
                    self.launch("intel_narrow", groups, threads, bank.buffer, &p)?;
                    continue;
                }
            }
            if m.intel_packed && m.kind == 39 {
                if !self.matrix || self.ggml || mode == 0 {
                    return Err("invalid packed Intel expert projection".into());
                }
                let mut params = [0; 20];
                params[..16].copy_from_slice(&p);
                let records = if rows > 16 {
                    let (hist, _, records) = crate::matrix_bounds::grouped_layout(jobs)
                        .ok_or("invalid Intel expert records")?;
                    params[17] = s.groups + records + hist;
                    records / 10
                } else {
                    jobs
                };
                let groups = crate::driver::intel::expert_grid(m.n, records)
                    .ok_or("invalid packed Intel expert extent")?;
                let threads = crate::driver::intel::THREADS;
                self.launch("intel_expert", groups, threads, bank.buffer, &params)?;
                continue;
            }
            if self.matrix
                && !coded
                && mode == 0
                && !self.ggml
                && (bank.first, bank.end) == (0, 1)
                && self.gpu.intel(crate::driver::intel::FLOAT)
            {
                if let Some(groups) = crate::driver::intel::float_grid(m.k, m.n, rows) {
                    let threads = crate::driver::intel::THREADS;
                    self.launch("intel_float", groups, threads, bank.buffer, &p)?;
                    continue;
                }
            }
            if m.amd_packed && int8 {
                if !self.matrix || self.ggml || mode != 0 || bank.first != 0 || bank.end != 1 {
                    return Err("invalid packed Q8 projection".into());
                }
                if self.gpu.gfx1201(r9700::SHORT) {
                    if let Some((groups, threads)) = r9700::vocab_bounds::grid(&p) {
                        self.launch("amd_vocab_short", groups, threads, bank.buffer, &p)?;
                        continue;
                    }
                }
                if rows > r9700::WIDE_ROWS && self.gpu.gfx1201(r9700::WIDE) {
                    let groups = crate::matrix_bounds::wide_grid(m.n, rows)
                        .ok_or("invalid packed Q8 extent")?;
                    self.launch(
                        "amd_dense_wide",
                        r9700::unfilled(groups),
                        256,
                        bank.buffer,
                        &p,
                    )?;
                    continue;
                }
                let reuse = rows > 16 && self.gpu.gfx1201(r9700::REUSE);
                let groups = crate::matrix_bounds::packed_grid(m.n, rows, reuse)
                    .ok_or("invalid packed Q8 extent")?;
                let mut params = [0; 20];
                params[..16].copy_from_slice(&p);
                params[19] = if reuse { 32 } else { 16 };
                let name = if rows <= 16 && self.reads_ahead() {
                    "amd_dense_ahead"
                } else {
                    "amd_dense"
                };
                self.launch(name, groups, 128, bank.buffer, &params)?;
                continue;
            }
            if mx120 {
                self.launch("ggml_mx120_project", jobs * (m.n / 16), 32, bank.buffer, &p)?;
                continue;
            }
            #[cfg(feature = "cuda")]
            if self.ggml
                && m.kind == 0
                && m.n == 512
                && jobs > 3
                && (jobs > 8
                    || jobs * 512 * 256
                        > self
                            .gpu
                            .cuda_mut()
                            .ok_or("CUDA gate required")?
                            .multiprocessors()
                            * m.k)
            {
                self.launch(
                    "ggml_gate",
                    m.n / 16 * jobs.div_ceil(8),
                    256,
                    bank.buffer,
                    &p,
                )?;
                continue;
            }
            if !self.ggml
                && m.kind == 0
                && mode == 0
                && !activate
                && jobs >= 4
                && m.n == 512
                && ld == 512
                && matches!(m.k, 3072 | 5632)
                && bank.first == 0
                && bank.end == 1
            {
                if jobs > r9700::WIDE_ROUTER_ROWS
                    && self.gpu.gfx1201(r9700::ROUTER)
                    && self.gpu.gfx1201(r9700::WIDE)
                {
                    self.launch(
                        "amd_router_wide",
                        r9700::unfilled(jobs.div_ceil(32) * 32),
                        256,
                        bank.buffer,
                        &p,
                    )?;
                    continue;
                }
                if self.gpu.gfx1201(r9700::ROUTER) {
                    self.launch(
                        "amd_router_project",
                        jobs.div_ceil(4) * 128,
                        128,
                        bank.buffer,
                        &p,
                    )?;
                    continue;
                }
                #[cfg(feature = "cuda")]
                if matches!(&self.gpu, Gpu::Cuda(_)) {
                    let (name, tile) =
                        if jobs >= 32 && self.wide(crate::cuda::kernels::ROUTER, rows) {
                            ("router_project_eight", 8)
                        } else {
                            ("router_project", 4)
                        };
                    self.launch(name, jobs.div_ceil(tile) * 128, 128, bank.buffer, &p)?;
                    continue;
                }
            }
            if m.kind == 30 && mode == 0 && !activate && (bank.first, bank.end) == (0, 1) {
                if let Some((name, groups, threads)) = self.float_tile(m, rows) {
                    self.launch(name, groups, threads, bank.buffer, &p)?;
                    continue;
                }
            }
            if self.matrix && coded {
                #[cfg(feature = "cuda")]
                if rows == 16 && mode == 0 && m.n == 262144 && matches!(&self.gpu, Gpu::Cuda(_)) {
                    if let Some((groups, threads)) = crate::cuda::vocab_bounds::grid(&p) {
                        self.launch("matrix_vocab16", groups, threads, bank.buffer, &p)?;
                        continue;
                    }
                }
                #[cfg(feature = "cuda")]
                if mode == 0
                    && m.kind == 8
                    && m.n.is_multiple_of(8)
                    && bank.first == 0
                    && bank.end == 1
                    && self.wide(crate::cuda::kernels::DENSE, rows)
                {
                    if let Some(groups) = crate::cuda::kernels::sixteen(m.n.div_ceil(64), rows) {
                        crate::matrix_bounds::wmma16_grid(m.n, rows)
                            .ok_or("invalid dense dispatch")?;
                        self.launch("matrix_project_sixteen", groups, 128, bank.buffer, &p)?;
                        continue;
                    }
                }
                let compact = mode != 0 && rows > 16;
                let batches = if compact {
                    crate::matrix_bounds::grouped_limit(jobs, 512)
                        .ok_or("invalid expert job count")?
                } else {
                    jobs
                };
                let (columns, threads) = self
                    .gpu
                    .project_tile(m.n, batches, mode)
                    .ok_or("native matrix path unavailable")?;
                let paired =
                    self.gpu.gfx1201(r9700::MATRIX) && (compact || (mode == 0 && rows > 8));
                if paired || m.amd_packed {
                    let mut wide = [0; 20];
                    wide[..16].copy_from_slice(&p);
                    wide[16] = u32::from(m.amd_packed);
                    wide[19] = if paired { 16 } else { 0 };
                    let grid = if compact {
                        let (hist, _, records) = crate::matrix_bounds::grouped_layout(jobs)
                            .ok_or("invalid WMMA histogram geometry")?;
                        wide[17] = s.groups + records + hist;
                        crate::matrix_bounds::grouped_grid(m.n, jobs, 512, columns, threads)
                    } else if mode == 0 {
                        crate::matrix_bounds::wmma16_grid(m.n, jobs)
                    } else {
                        crate::matrix_bounds::matrix_grid(m.n, jobs, mode, columns, threads)
                    }
                    .ok_or("invalid WMMA dispatch")?;
                    if src.expert_pack.is_some() && mode != 0 && self.many(rows) {
                        let (tiles, groups) =
                            bounds::expert_many(rows, m.n).ok_or("invalid expert tiles")?;
                        let mut params = [0; 23];
                        params[..18].copy_from_slice(&wide[..18]);
                        params[16] = params[17] - jobs.div_ceil(128) * 512;
                        params[18] = tiles;
                        if let Some((_, _, blocks)) = src.expert_pack.filter(|_| mode == 1) {
                            let arena = s.expert.ok_or("missing expert output pack")?;
                            params[20..].copy_from_slice(&[arena.codes, arena.scales, blocks]);
                        }
                        self.launch("amd_expert_many", groups, 256, bank.buffer, &params)?;
                        continue;
                    }
                    if let Some((_, _, output_blocks)) = src.expert_pack.filter(|_| mode == 1) {
                        if (columns, threads) != (64, 128) {
                            return Err("expert packing needs four wave32 groups".into());
                        }
                        let mut params = [0; 23];
                        params[..20].copy_from_slice(&wide);
                        let arena = s.expert.ok_or("missing expert output pack")?;
                        params[20..].copy_from_slice(&[arena.codes, arena.scales, output_blocks]);
                        self.launch("amd_expert_pack", grid, threads, bank.buffer, &params)?;
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| eprintln!("rust_gfx1201_kernel,amd_expert_pack"));
                        continue;
                    }
                    let ahead = m.kind == 39
                        && m.amd_packed
                        && mode != 0
                        && !compact
                        && (columns, threads) == (64, 128)
                        && self.gpu.gfx1201(r9700::AHEAD);
                    let name = if ahead {
                        "amd_expert_ahead"
                    } else {
                        "matrix_project"
                    };
                    self.launch(name, grid, threads, bank.buffer, &wide)?;
                    continue;
                }
                let groups = if compact {
                    crate::matrix_bounds::grouped_grid(m.n, jobs, 512, columns, threads)
                } else {
                    crate::matrix_bounds::matrix_grid(m.n, jobs, mode, columns, threads)
                }
                .ok_or("invalid native matrix dispatch")?;
                self.launch("matrix_project", groups, threads, bank.buffer, &p)?;
            } else {
                // Keep even large FP16 expert grids within a 32-bit global ID.
                let per_launch = (u32::MAX / 256) / g;
                while p[15] < jobs {
                    let chunk = (jobs - p[15]).min(per_launch);
                    self.launch(name, g * chunk, 256, bank.buffer, &p)?;
                    p[15] += chunk;
                }
            }
        }
        Ok(())
    }
    pub(super) fn linear(
        &mut self,
        l: &Layer,
        name: &str,
        input: u32,
        output: u32,
        rows: u32,
    ) -> Result<()> {
        let m = &l.matrices[name];
        self.project(m, input, output, m.n, rows, 0, false)
    }
    fn mixer(&mut self, pieces: &[(&Matrix, u32)], rows: u32, stride: u32) -> Result<()> {
        #[cfg(feature = "cuda")]
        if self.matrix && matches!(self.gpu, Gpu::Cuda(_)) && (1..=6).contains(&pieces.len()) {
            let s = self.s;
            // Products with other weights, such as BF16, follow separately.
            let (k, kind) = (pieces[0].0.k, pieces[0].0.kind);
            let same = pieces.iter().take_while(|(m, _)| m.kind == kind).count();
            let (bundle, rest) = pieces.split_at(same);
            if k > 0
                && k.is_multiple_of(32)
                && is_int8(kind)
                && bundle.iter().all(|(m, _)| {
                    m.k == k
                        && m.n.is_multiple_of(8)
                        && m.banks.len() == 1
                        && m.banks[0].first == 0
                        && m.banks[0].end == 1
                })
            {
                let mut p = [0u32; 32];
                let mut handles = [0; 6];
                p[1..6].copy_from_slice(&[stride, s.codes, s.scales, k, rows]);
                p[7] = kind;
                let mut groups = 0;
                for (i, &(m, dst)) in bundle.iter().enumerate() {
                    groups += crate::matrix_bounds::matrix_grid(m.n, rows, 0, 64, 128)
                        .ok_or("invalid dense projection bundle")?;
                    p[0] += m.n.div_ceil(64);
                    p[8 + i * 4] = m.n;
                    p[9 + i * 4] = dst;
                    handles[i] = m.banks[0].buffer;
                }
                self.pack_input(pieces[0].0, s.x, rows)?;
                self.gpu.cuda_mut().ok_or("mixer device changed")?.mixer(
                    self.arena,
                    &handles[..same],
                    groups,
                    p,
                )?;
                self.dispatches += 1;
                return self.pieces(rest, rows, stride);
            }
        }
        self.pieces(pieces, rows, stride)
    }
    fn pieces(&mut self, pieces: &[(&Matrix, u32)], rows: u32, stride: u32) -> Result<()> {
        self.products(self.s.x, pieces, rows, stride)
    }
    /// Products of one input. It's packed once for all of them.
    pub(super) fn products(
        &mut self,
        input: u32,
        pieces: &[(&Matrix, u32)],
        rows: u32,
        stride: u32,
    ) -> Result<()> {
        let mut x = ProjectionInput::new(input, rows);
        if self.carry.x && input == self.s.x {
            x.packed = Some((rows, pieces[0].0.k, 0));
        }
        for &(m, dst) in pieces {
            self.project_input(
                m,
                &mut x,
                dst,
                if stride == 0 { m.n } else { stride },
                0,
                false,
            )?;
        }
        Ok(())
    }
    /// The input codes of an int8 matrix, in the buffers and the layout that
    /// every product reads.
    pub(super) fn pack_input(&mut self, m: &Matrix, input: u32, rows: u32) -> Result<()> {
        let s = self.s;
        let (name, units) = if m.kind >= GROUPED {
            ("pack_rotated", rows * (m.k / 128))
        } else {
            (self.pack_name(rows), rows * (m.k / 32))
        };
        let rotate = u32::from(m.kind == ROTATED);
        self.op(
            name,
            units.div_ceil(8),
            &[input, s.codes, s.scales, units, rotate],
        )
    }
    /// Up to four products of s.x as one matrix. Each output is dense at its own
    /// place, with the column ends given in the order of the matrix.
    fn project_joined(
        &mut self,
        m: &Matrix,
        rows: u32,
        ends: [u32; 4],
        dst: [u32; 4],
    ) -> Result<()> {
        let s = self.s;
        if ends[3] != m.n || ends.iter().any(|n| !n.is_multiple_of(16)) || !ends.is_sorted() {
            return Err("joined projection layout mismatch".into());
        }
        let reuse = rows > 16 && self.gpu.gfx1201(r9700::REUSE);
        let groups = crate::matrix_bounds::packed_grid(m.n, rows, reuse)
            .ok_or("invalid packed Q8 extent")?;
        if !self.carry.x {
            self.pack_input(m, s.x, rows)?;
        }
        let mut p = [0; 28];
        p[..8].copy_from_slice(&[s.x, 0, s.codes, s.scales, m.k, m.n, 0, m.kind]);
        p[13] = rows;
        p[19] = if reuse { 32 } else { 16 };
        p[20..24].copy_from_slice(&ends);
        p[24..].copy_from_slice(&dst);
        if rows > r9700::WIDE_ROWS && self.gpu.gfx1201(r9700::WIDE) {
            let groups =
                crate::matrix_bounds::wide_grid(m.n, rows).ok_or("invalid packed Q8 extent")?;
            return self.launch(
                "amd_joined_wide",
                r9700::unfilled(groups),
                256,
                m.banks[0].buffer,
                &p,
            );
        }
        let name = if rows <= 16 && self.reads_ahead() {
            "amd_joined_ahead"
        } else {
            "amd_dense_joined"
        };
        self.launch(name, groups, 128, m.banks[0].buffer, &p)
    }
    pub(super) fn recurrent(
        &mut self,
        l: &Layer,
        d: &Config,
        pos: u32,
        rows: u32,
        helpers: &mut [Engine],
    ) -> Result<()> {
        let s = self.s;
        let v = &l.vectors;
        let h = d.rnn_heads as u32;
        let stride = h * 772;
        // The six outputs of a row are adjacent. One matrix with the first
        // columns writes the same words with the same arithmetic.
        let (mut off, mut joined) = (0, 0);
        if let Some((m, count)) = &l.joined {
            (off, joined) = (m.n, *count);
        }
        let rest = l.joined_rest.as_ref().map(|m| (m, s.mix + off));
        if let Some((m, _)) = rest {
            (off, joined) = (off + m.n, RECURRENT_MIXER.len());
        }
        let pieces: Vec<_> = RECURRENT_MIXER[joined..]
            .iter()
            .map(|name| {
                let m = &l.matrices[name];
                let dst = s.mix + off;
                off += m.n;
                (m, dst)
            })
            .collect();
        if off != stride {
            return Err("recurrent projection layout mismatch".into());
        }
        if let Some((m, _)) = &l.joined {
            let mut x = ProjectionInput::new(s.x, rows);
            if self.carry.x {
                x.packed = Some((rows, m.k, 0));
            }
            self.project_input(m, &mut x, s.mix, stride, 0, false)?;
        }
        if let Some((m, output)) = rest {
            self.project(m, s.x, output, stride, rows, 0, false)?;
        }
        if !pieces.is_empty() {
            self.mixer(&pieces, rows, stride)?;
        }
        let p = [
            s.mix,
            l.persistent[0],
            l.persistent[1],
            s.mid,
            s.out,
            s.norm,
            v["ssm_conv1d.weight"],
            v["ssm_a.weight"],
            v["ssm_dt.bias"],
            v["ssm_norm.weight"],
            h,
            rows,
            pos,
            s.columns,
            s.slots,
            stride,
            0,
        ];
        let paired = self.gpu.gfx1201(r9700::RECURRENT);
        let scan = paired && rows >= r9700::SCAN_ROWS && self.gpu.gfx1201(r9700::SCAN);
        #[cfg(feature = "cuda")]
        let cuda_scan = self.matrix
            && !self.ggml
            && matches!(h, 24 | 40)
            && matches!(&self.gpu, Gpu::Cuda(g) if g.capability().0 >= 8 && g.experiments.recurrence);
        #[cfg(not(feature = "cuda"))]
        let cuda_scan = false;
        // Both scan paths own convolution and Q/K preparation.
        if !scan && !cuda_scan {
            self.op("rnn_conv", (rows * h * 704).div_ceil(256), &p)?;
        }
        #[cfg(feature = "cuda")]
        let eight = self.wide(crate::cuda::kernels::RECURRENT, rows);
        #[cfg(not(feature = "cuda"))]
        let eight = false;
        if !scan && !cuda_scan && (paired || eight || rows > 16) {
            self.op("rnn_prepare", rows * h / 2, &p)?;
        }
        if scan {
            // One group a head, which also does the convolution.
            self.op("amd_rnn_scan", h, &p)?;
        } else if cuda_scan {
            #[cfg(feature = "cuda")]
            {
                use crate::cuda::recurrence_bounds::{prepare_grid, recurrence_grid};
                let prep = prepare_grid(rows, h).ok_or("invalid CUDA convolution grid")?;
                let update = recurrence_grid(rows, h).ok_or("invalid CUDA scan grid")?;
                self.launch("cuda_rnn_conv", prep, 128, self.dummy, &p)?;
                self.launch("cuda_rnn_update", update, 64, self.dummy, &p)?;
            }
        } else if paired {
            self.op("amd_rnn_update", h * 4, &p)?;
        } else if eight {
            // Two warps a group, so that even 24 heads spread over the card.
            self.launch("rnn_update_eight", h * 4, 64, self.dummy, &p)?;
        } else if self.matrix && self.gpu.intel(crate::driver::intel::RECURRENT) {
            let threads = crate::driver::intel::THREADS;
            self.launch("intel_rnn_update", h * 8, threads, self.dummy, &p)?;
        } else {
            self.op("rnn_update", h * 8, &p)?;
        }
        // One warp per row and head. Half of the Nano heads leave a group of
        // four for odd row counts, which the fused kernel does not have.
        let warps = rows * h;
        if !warps.is_multiple_of(4) {
            return Err("invalid recurrent normalization grid".into());
        }
        let whole = warps.is_multiple_of(8);
        let pack = self.pack_for(l, "attn_output.weight", rows, h * 64);
        if let Some(blocks) = pack.filter(|_| whole) {
            let mut packed = [0; 20];
            packed[..17].copy_from_slice(&p);
            packed[17..].copy_from_slice(&[s.codes, s.scales, blocks]);
            self.op("rnn_norm_pack", warps / 8, &packed)?;
            return self.project_packed(&l.matrices["attn_output.weight"], rows, s.out, 0, false);
        }
        let threads = if whole { 256 } else { 128 };
        self.launch("rnn_norm", warps * 32 / threads, threads, self.dummy, &p)?;
        self.distribute(l, "attn_output.weight", s.norm, s.out, rows, false, helpers)
    }
    pub(super) fn attention(
        &mut self,
        l: &Layer,
        d: &Config,
        pos: u32,
        rows: u32,
        helpers: &mut [Engine],
    ) -> Result<()> {
        self.attention_impl(l, d, pos, rows, false)?;
        self.distribute(
            l,
            "attn_output.weight",
            self.s.mid,
            self.s.out,
            rows,
            false,
            helpers,
        )
    }

    // A confirmed MTP row consumes a target carry. No next row ever reads
    // its draft output. Only K, V and the index cache survive the commit.
    pub(super) fn commit_attention(
        &mut self,
        l: &Layer,
        d: &Config,
        pos: u32,
        rows: u32,
    ) -> Result<()> {
        // GGML uses different K/V dot reductions for a short final frame.
        // Preserve that frame's arithmetic without splitting complete tiles.
        let full = exchange_bounds::commit_cut(rows);
        if !self.ggml || full == 0 || full == rows {
            return self.attention_impl(l, d, pos, rows, true);
        }
        self.attention_impl(l, d, pos, full, true)?;
        let base = self.s.x;
        self.s.x = base + full * d.width as u32;
        let result = self.attention_impl(l, d, pos + full, rows - full, true);
        self.s.x = base;
        result
    }

    fn attention_impl(
        &mut self,
        l: &Layer,
        d: &Config,
        pos: u32,
        rows: u32,
        commit_only: bool,
    ) -> Result<()> {
        let s = self.s;
        let v = &l.vectors;
        let h = d.heads as u32;
        let g = d.index_heads as u32;
        let e = d.width as u32;
        let [q, k, value, ik, iq, iw] = s.attn;
        let [kc, vc, ic] = l.persistent;
        let mut skip = usize::from(commit_only);
        if let Some((m, count)) = &l.joined {
            let ends = [h * 256, h * 256 + 256, h * 256 + 512, h * 256 + 640];
            if ends[count - 1] != m.n {
                return Err("joined projection layout mismatch".into());
            }
            // The end of a product that isn't part of it repeats the last.
            self.project_joined(m, rows, ends.map(|n| n.min(m.n)), [q, k, value, ik])?;
            skip = *count;
        }
        let pieces: Vec<_> = ATTENTION_MIXER
            .iter()
            .zip(s.attn)
            .skip(skip)
            .map(|(name, dst)| (&l.matrices[name], dst))
            .collect();
        if !pieces.is_empty() {
            self.mixer(&pieces, rows, 0)?;
        }
        let held = pos + rows;
        let top = 2048;
        let chunks = held.min(top).div_ceil(64);
        let p = [
            q, k, value, ik, iq, iw, kc, vc, ic, s.found, s.picks, s.scores, s.partials, s.mid, h,
            g, pos, rows, s.capacity, top, chunks,
        ];
        self.launch(
            "layernorm",
            rows,
            128,
            self.dummy,
            &[
                ik,
                v["indexer.k_norm.weight"],
                v["indexer.k_norm.bias"],
                ik,
                128,
                128,
            ],
        )?;
        self.op("attn_cache", rows, &p)?;
        if commit_only {
            return Ok(());
        }
        if held > top {
            self.op(
                "layernorm",
                rows,
                &[
                    s.x,
                    v["indexer.q_norm.weight"],
                    v["indexer.q_norm.bias"],
                    s.norm,
                    e,
                    e,
                ],
            )?;
            self.linear(l, "indexer.attn_q_b.weight", s.norm, iq, rows)?;
            self.linear(l, "indexer.proj.weight", s.x, iw, rows)?;
        }
        // Cache the whole prompt once. Only the live query window needs
        // score, pick and value scratch. Absolute causal limits stay intact.
        for start in (0..rows).step_by(256) {
            let (count, end, parts) = attention_bounds::attention_window(pos, rows, start, h)
                .ok_or("invalid attention window")?;
            let mut tile = p;
            tile[0] += start * h * 256;
            tile[4] += start * g * 128;
            tile[5] += start * g;
            tile[13] += start * h * 256;
            tile[16] += start;
            tile[17] = count;
            tile[20] = parts;
            // Use the live window, including a possible short tail. Its
            // absolute end determines which rows require sparse selection.
            #[cfg(feature = "cuda")]
            let reuse = count >= 16
                && self.matrix
                && !self.ggml
                && matches!(h, 16 | 32)
                && matches!(&self.gpu, Gpu::Cuda(g) if g.capability().0 >= 8 && g.experiments.attention);
            #[cfg(not(feature = "cuda"))]
            let reuse = false;
            if end > top && self.gpu.gfx1201(r9700::NEAR) && matches!(g, 4 | 8) {
                let mut p = [0u32; 23];
                p[..21].copy_from_slice(&tile);
                p[21] = v["indexer.k_norm.weight"];
                p[22] = v["indexer.k_norm.bias"];
                self.op(
                    "amd_idx_near",
                    r9700::unfilled(count.div_ceil(128 / g) * end.div_ceil(512)),
                    &p,
                )?;
                self.op("amd_idx_take", count, &p)?;
            } else if end > top && self.near(count, end, g, tile[8]) {
                // Warps of a group share keys once the rows fill them.
                let warps = count.div_ceil(32 / g).next_power_of_two().min(8);
                let mut p = [0u32; 25];
                p[..21].copy_from_slice(&tile);
                p[21] = v["indexer.k_norm.weight"];
                p[22] = v["indexer.k_norm.bias"];
                p[24] = warps;
                let groups = count.div_ceil(warps * 32 / g) * end.div_ceil(4096 / warps);
                self.op("attn_near", groups, &p)?;
                self.op("attn_take", count, &p)?;
            } else if end > top {
                #[cfg(feature = "cuda")]
                let wide = matches!(&self.gpu, Gpu::Cuda(_))
                    && self.gpu.matrix_info().is_some()
                    && (end >= 4096 || reuse);
                #[cfg(not(feature = "cuda"))]
                let wide = false;
                // Before sm_80 eight rows share the keys too. Only the
                // selection of the best needs instructions of newer cards.
                #[cfg(feature = "cuda")]
                let old = !self.ggml
                    && matches!(&self.gpu, Gpu::Cuda(g) if g.capability().0 < 8)
                    && self.wide(crate::cuda::kernels::INDEX, count);
                #[cfg(not(feature = "cuda"))]
                let old = false;
                let amd = self.gpu.gfx1201(r9700::INDEX);
                let arc = self.matrix && self.gpu.intel(crate::driver::intel::ATTENTION);
                if (wide || old || amd) && count >= 8 {
                    self.op(
                        if amd {
                            "amd_attn_find"
                        } else if reuse {
                            "attn_find_reuse"
                        } else {
                            "attn_find_eight"
                        },
                        count.div_ceil(8) * end.div_ceil(8),
                        &tile,
                    )?;
                } else if arc && matches!(g, 4 | 8) {
                    let groups = count.div_ceil(8) * end.div_ceil(64);
                    self.launch("intel_find", groups, 128, self.dummy, &tile)?;
                } else {
                    self.op("attn_find", count * end.div_ceil(8), &tile)?;
                }
                if arc {
                    self.launch("intel_pick", count, 256, self.dummy, &tile)?;
                } else {
                    self.op(
                        if amd {
                            "amd_attn_pick"
                        } else if wide {
                            "attn_pick_radix"
                        } else {
                            "attn_pick"
                        },
                        count,
                        &tile,
                    )?;
                }
            }
            if self.ggml {
                if end > top {
                    return Err("GGML qualification does not cover sparse draft attention".into());
                }
                let mut a = [0u32; 22];
                a[..21].copy_from_slice(&tile);
                let groups = |n: u32| {
                    if rows == 1 {
                        h * n
                    } else {
                        h * rows.div_ceil(8) * n.div_ceil(16)
                    }
                };
                self.launch("ggml_attention", groups(end), 128, self.dummy, &a)?;
                self.op("attn_softmax", count * h, &tile)?;
                a[21] = 1;
                let padded = end.div_ceil(256);
                let units = if rows == 1 { padded * 4 } else { padded * 2 };
                let threads = (32 * units.div_ceil(units.div_ceil(8))).clamp(128, 256);
                self.launch("ggml_attention", groups(256), threads, self.dummy, &a)?;
                continue;
            }
            if self.gpu.gfx1201(r9700::ONLINE) && h.is_multiple_of(16) {
                let mut p = [0u32; 22];
                p[..21].copy_from_slice(&tile);
                p[21] = u32::from(self.gpu.gfx1201(r9700::PRECISE));
                // A launch that just fills the card (256 groups of 256
                // threads) starts about 20 us late. One idle group avoids it.
                let groups = count * h / 16;
                self.op(
                    "amd_attn_online",
                    groups + u32::from((253..=256).contains(&groups)),
                    &p,
                )?;
                continue;
            }
            // One card of a half-width pair: 8 heads, one group per row. Its
            // accesses have been checked in batches of up to 1,024 rows.
            if h == 8 && rows <= 1024 && self.gpu.gfx1201(r9700::PRECISE) {
                let groups = count + u32::from((253..=256).contains(&count));
                self.op("amd_attn_half", groups, &tile)?;
                continue;
            }
            #[cfg(feature = "cuda")]
            if reuse {
                let (score, value) = crate::cuda::attention_reuse_bounds::attention_reuse_grid(
                    count,
                    h,
                    end.min(top),
                )
                .ok_or("invalid CUDA attention tile")?;
                self.launch("attn_score_reuse", score, 128, self.dummy, &tile)?;
                self.op("attn_softmax", count * h, &tile)?;
                self.launch("attn_value_reuse", value, 128, self.dummy, &tile)?;
                continue;
            }
            if self.gpu.gfx1201(r9700::ATTENTION) && count >= 8 {
                // 8 heads reuse each key. Four heads share the 64-key
                // value chains. The final ordered gather stays in registers.
                self.op(
                    "amd_attn_score",
                    count * h / 8 * end.min(top).div_ceil(8),
                    &tile,
                )?;
                self.op("attn_softmax", count * h, &tile)?;
                self.op("amd_attn_value", count * h / 4, &tile)?;
                continue;
            }
            #[cfg(feature = "cuda")]
            if self.wide(crate::cuda::kernels::ATTENTION, rows) {
                let (score, value) =
                    attention_bounds::wide_grid(count, h, end).ok_or("invalid attention grid")?;
                self.op("attn_score_eight", score, &tile)?;
                self.op("attn_softmax", count * h, &tile)?;
                self.op("attn_value_sixteen", value, &tile)?;
                if parts > 1 {
                    self.op("attn_gather_eight", count * h, &tile)?;
                }
                continue;
            }
            if self.matrix
                && self.gpu.intel(crate::driver::intel::ATTENTION)
                && h.is_multiple_of(16)
            {
                // 16 heads share each key.
                let sets = count * h / 16;
                let spans = end.min(top).div_ceil(256);
                self.launch("intel_score", sets * spans, 128, self.dummy, &tile)?;
                self.op("attn_softmax", count * h, &tile)?;
                if count >= 16 {
                    // The ordered sum over the chains of 64 keys stays in
                    // registers. Fewer rows leave most of the GPU idle there.
                    self.op("intel_value", sets, &tile)?;
                } else {
                    self.op("attn_value", count * h * parts, &tile)?;
                    if parts > 1 {
                        self.op("attn_gather", count * h, &tile)?;
                    }
                }
                continue;
            }
            let (score, value, units) = if rows > 16 {
                ("attn_score_four", "attn_value_four", count * h / 4)
            } else {
                ("attn_score", "attn_value", count * h)
            };
            self.op(score, units * end.min(top).div_ceil(8), &tile)?;
            self.op("attn_softmax", count * h, &tile)?;
            self.op(value, units * parts, &tile)?;
            if parts > 1 {
                self.op("attn_gather", count * h, &tile)?;
            }
        }
        Ok(())
    }
    pub(super) fn group_pack_blocks(&self, up: &Matrix, rows: u32) -> Option<u32> {
        bounds::packed_blocks(rows, up.k).filter(|_| {
            self.fusion.for_rows(rows) == Fusion::All
                && !self.ggml
                && self.matrix
                && rows <= 16
                && matches!(up.kind, 8 | 39)
        })
    }

    pub(super) fn expert_pack_layout(
        &self,
        up: &Matrix,
        down: &Matrix,
        rows: u32,
    ) -> Option<(u32, u32, u32)> {
        if !(self.gpu.gfx1201(r9700::PACK) || self.many(rows))
            || !self.matrix
            || self.ggml
            || !up.amd_packed
            || !down.amd_packed
            || up.kind != 39
            || down.kind != 39
            || up.n != down.k
            || up.k != down.n
            || up.banks.is_empty()
            || down.banks.is_empty()
        {
            return None;
        }
        let (scale_offset, output_blocks) = bounds::expert_pack(rows, up.k, up.n)?;
        let a = self.s.expert?;
        if rows > a.rows || up.k != a.latent {
            return None;
        }
        let base = a.input;
        Some((base, base.checked_add(scale_offset)?, output_blocks))
    }

    pub(super) fn experts(&mut self, up: &Matrix, down: &Matrix, rows: u32) -> Result<()> {
        self.experts_with_ids(up, down, rows, self.s.ids)
    }
    pub(super) fn experts_with_ids(
        &mut self,
        up: &Matrix,
        down: &Matrix,
        rows: u32,
        ids: u32,
    ) -> Result<()> {
        self.project_experts(up, down, rows, ids, false)
    }
    fn project_experts(
        &mut self,
        up: &Matrix,
        down: &Matrix,
        rows: u32,
        ids: u32,
        grouped: bool,
    ) -> Result<()> {
        if self.fold_experts(up, down, rows, ids)? {
            return Ok(());
        }
        let s = self.s;
        let mut input = ProjectionInput::new(s.latent, rows);
        input.expert_pack = self.expert_pack_layout(up, down, rows);
        if let Some(blocks) = self.group_pack_blocks(up, rows) {
            let (codes, scales, _) = input.expert_pack.unwrap_or((s.codes, s.scales, 0));
            let mut p = [0; 15];
            p[..4].copy_from_slice(&[s.latent, codes, scales, blocks]);
            p[9] = ids;
            p[13] = rows * 10;
            p[14] = s.groups;
            self.op("group_pack", blocks / 8 + 1, &p)?;
            input.packed = Some((rows, up.k, 0));
        } else if !grouped {
            self.group_ids(rows, ids)?;
        }
        if input.expert_pack.is_some() && self.many(rows) {
            let (hist, _, records) = crate::matrix_bounds::grouped_layout(rows * 10)
                .ok_or("invalid histogram geometry")?;
            let (tiles, _) = bounds::expert_many(rows, up.n).ok_or("invalid expert tiles")?;
            let mut p = [0; 19];
            p[16] = s.groups + records;
            p[17] = p[16] + hist;
            p[18] = tiles;
            self.op("amd_expert_list", 1, &p)?;
        }
        self.project_input(up, &mut input, s.hidden, up.n, 1, true)?;
        let mut hidden = ProjectionInput::new(s.hidden, rows);
        if input.expert_pack.is_some() {
            // All up banks have issued on this queue. Each selected job
            // owns a complete row of down codes and scales.
            hidden.packed = Some((rows * 10, down.k, 0));
            hidden.expert_pack = input.expert_pack;
        }
        self.project_input(down, &mut hidden, s.products, down.n, 2, false)
    }
    // Channel-sharded layout only. Both cards own every expert and see
    // the unmodified global IDs. Whole-expert subsets must finish their
    // exchange before reduction. Do not normalize before adding the halves.
    #[allow(dead_code)]
    pub(super) fn experts_sum(&mut self, up: &Matrix, down: &Matrix, rows: u32) -> Result<u32> {
        if self.expert_pack_layout(up, down, rows).is_none()
            || [up, down].iter().any(|m| {
                let mut next = 0;
                for b in &m.banks {
                    if b.first != next || b.end <= b.first {
                        return true;
                    }
                    next = b.end;
                }
                next != 512
            })
        {
            return Err("ordered expert sum needs complete packed expert banks".into());
        }
        self.experts(up, down, rows)?;
        let s = self.s;
        self.launch(
            "expert_sum",
            bounds::expert_grid(rows, 128),
            128,
            self.dummy,
            &[s.products, s.probs, s.combined, up.k, rows],
        )?;
        Ok(s.combined)
    }
    /// Measures the router's product once, before the first batch.
    #[cfg(feature = "cuda")]
    pub(super) fn choose_router(&mut self, layers: &[Layer], rows: u32) -> Result<()> {
        let routers = layers
            .iter()
            .filter_map(|l| l.matrices.get("ffn_gate_inp.weight"));
        let Some((m, bank)) = routers
            .filter(|m| m.kind == 0)
            .find_map(|m| Some((m, m.banks.first()?)))
        else {
            return Ok(());
        };
        let (s, buffers) = (self.s, (self.arena, bank.buffer));
        self.shared_from = self
            .gpu
            .shared_from(buffers, (s.q, s.logits), (m.k, m.n), rows)?;
        Ok(())
    }
    pub(super) fn route_experts(&mut self, l: &Layer, d: &Config, rows: u32) -> Result<()> {
        let q = self.pick_experts(l, d, rows)?;
        self.project_latent(l, q)
    }
    fn pick_experts(&mut self, l: &Layer, d: &Config, rows: u32) -> Result<ProjectionInput> {
        let s = self.s;
        let v = &l.vectors;
        let mut q = ProjectionInput::new(s.q, rows);
        let gate = &l.matrices["ffn_gate_inp.weight"];
        if std::mem::take(&mut self.carry.q) {
            q.packed = Some((rows, d.width as u32, 0));
        }
        if let (true, [bank]) = (l.gate && rows >= r9700::GATE_ROWS, &gate.banks[..]) {
            let mut p = [0; 16];
            p[..3].copy_from_slice(&[s.q, s.logits, s.ids]);
            (p[4], p[13]) = (gate.k, rows);
            let groups = r9700::unfilled(rows.div_ceil(64) * 8);
            self.launch("amd_gate_near", groups, 256, bank.buffer, &p)?;
            let bias = v["exp_probs_b.bias"];
            let flash = u32::from(d.decay_min < 0.);
            let p = [s.q, s.logits, s.ids, s.probs, gate.k, bias, flash];
            self.launch("amd_gate_pick", rows, 128, bank.buffer, &p)?;
        } else {
            self.project_input(gate, &mut q, s.logits, gate.n, 0, false)?;
            self.route(l, d, rows)?;
        }
        // Routing writes only ids/probs and does not invalidate q or its pack.
        Ok(q)
    }
    fn project_latent(&mut self, l: &Layer, mut q: ProjectionInput) -> Result<()> {
        let latent = &l.matrices["ffn_latent_down.weight"];
        self.project_input(latent, &mut q, self.s.latent, latent.n, 0, false)
    }
    /// The ten best experts of every row from all 512 sums.
    fn route(&mut self, l: &Layer, d: &Config, rows: u32) -> Result<()> {
        let s = self.s;
        let fast = self.gpu.gfx1201(r9700::ROUTER);
        self.launch(
            if fast { "amd_route" } else { "route" },
            rows,
            if fast { 32 } else { 256 },
            self.dummy,
            &[
                s.logits,
                l.vectors["exp_probs_b.bias"],
                s.ids,
                s.probs,
                u32::from(d.decay_min < 0.),
            ],
        )
    }
    /// Kernel and grid for a product with BF16 weights on an R9700.
    fn float_tile(&self, m: &Matrix, rows: u32) -> Option<(&'static str, u32, u32)> {
        if !self.matrix || self.ggml || !self.gpu.gfx1201(r9700::GATE) {
            return None;
        }
        if rows == 0 || m.k == 0 || !m.k.is_multiple_of(128) {
            return None;
        }
        if rows > r9700::WIDE_ROUTER_ROWS && rows * m.n > 96 * 128 && m.n.is_multiple_of(16) {
            let groups = rows.div_ceil(32).checked_mul(m.n / 16)?;
            return Some(("amd_float_wide", r9700::unfilled(groups), 256));
        }
        let groups = rows.div_ceil(4).checked_mul(m.n / 4)?;
        m.n.is_multiple_of(4)
            .then_some(("amd_float_rows", groups, 128))
    }
    /// Whether a router runs as amd_gate_near and amd_gate_pick.
    pub(super) fn selects(&self, t: &Shape) -> bool {
        self.matrix
            && !self.ggml
            && self.gpu.gfx1201(r9700::GATE)
            && (t.n, t.m) == (512, 1)
            && t.k.is_multiple_of(128)
    }
    pub(super) fn moe_read(&mut self, l: &Layer, width: u32, rows: u32) -> Result<()> {
        self.op(
            "resid_read",
            rows,
            &[
                self.s.residual,
                l.vectors["hc_moe_read.weight"],
                l.vectors["ffn_pre_exp_norm.weight"],
                self.s.q,
                width,
            ],
        )
    }
    pub(super) fn feed_forward(
        &mut self,
        l: &Layer,
        d: &Config,
        rows: u32,
        helpers: &mut [Engine],
        pending: Option<split::Pending>,
        packed_ffn: bool,
    ) -> Result<()> {
        self.dense_part(l, rows, helpers, packed_ffn)?;
        if l.block.ffn == Ffn::Routed {
            self.routed_part(l, d, rows, helpers, pending)?;
        }
        Ok(())
    }
    // Reads s.f and writes s.y.
    fn dense_part(
        &mut self,
        l: &Layer,
        rows: u32,
        helpers: &mut [Engine],
        packed_ffn: bool,
    ) -> Result<()> {
        let s = self.s;
        let (up, down) = if l.block.ffn == Ffn::Routed {
            ("ffn_up_shexp.weight", "ffn_down_shexp.weight")
        } else {
            ("ffn_up.weight", "ffn_down.weight")
        };
        let whole = helpers.is_empty() && l.parallel.is_none();
        if packed_ffn && whole && self.fold_dense(&l.matrices[up], &l.matrices[down], rows)? {
            return Ok(());
        }
        if packed_ffn {
            self.project_packed(&l.matrices[up], rows, s.hidden, 0, true)?;
        } else {
            self.distribute(l, up, s.f, s.hidden, rows, true, helpers)?;
        }
        self.distribute(l, down, s.hidden, s.y, rows, false, helpers)
    }
    // Reads s.q and writes s.more.
    fn routed_part(
        &mut self,
        l: &Layer,
        d: &Config,
        rows: u32,
        helpers: &mut [Engine],
        pending: Option<split::Pending>,
    ) -> Result<()> {
        if let Some(split) = &l.split {
            split.collect(self, helpers, pending.ok_or("missing split submission")?)?;
        } else {
            self.route_experts(l, d, rows)?;
            if let Some(pager) = &l.resident {
                pager.run(self, rows)?;
            } else {
                self.experts(
                    &l.matrices["ffn_up_exps.weight"],
                    &l.matrices["ffn_down_exps.weight"],
                    rows,
                )?;
            }
        }
        self.combine_experts(l, d, rows, helpers)
    }
    fn combine_experts(
        &mut self,
        l: &Layer,
        d: &Config,
        rows: u32,
        helpers: &mut [Engine],
    ) -> Result<()> {
        let s = self.s;
        let v = &l.vectors;
        if let Some(blocks) = self.pack_for(l, "ffn_latent_up.weight", rows, d.latent as u32) {
            self.op(
                "combine_pack",
                rows,
                &[
                    s.products,
                    s.probs,
                    v["ffn_routed_norm.weight"],
                    s.combined,
                    d.latent as u32,
                    s.codes,
                    s.scales,
                    blocks,
                ],
            )?;
            return self.project_packed(
                &l.matrices["ffn_latent_up.weight"],
                rows,
                s.more,
                0,
                false,
            );
        }
        self.op(
            "combine",
            rows,
            &[
                s.products,
                s.probs,
                v["ffn_routed_norm.weight"],
                s.combined,
                d.latent as u32,
            ],
        )?;
        self.distribute(
            l,
            "ffn_latent_up.weight",
            s.combined,
            s.more,
            rows,
            false,
            helpers,
        )?;
        Ok(())
    }
    #[cfg(feature = "cuda")]
    fn cuda_cursor(&mut self) -> Result<crate::cuda::step::Cursor> {
        self.gpu
            .cuda_mut()
            .and_then(|g| g.branch_cursor())
            .ok_or_else(|| "missing CUDA graph tape".into())
    }

    /// Only for the resident CUDA graph. Both branches read the same q.
    /// The FP32 gate writes logits, then route writes IDs and probabilities.
    /// Only the dense latent projection uses codes/scales, and it never reads
    /// the groups. A fused group_pack reads latent too and stays after the
    /// join. Otherwise group the IDs immediately, beside the projection.
    #[cfg(feature = "cuda")]
    fn cuda_route_branches(
        &mut self,
        l: &Layer,
        d: &Config,
        rows: u32,
    ) -> Result<[crate::cuda::step::Cursor; 2]> {
        let up = &l.matrices["ffn_up_exps.weight"];
        let down = &l.matrices["ffn_down_exps.weight"];
        let q = self.pick_experts(l, d, rows)?;
        let grouped = self.group_pack_blocks(up, rows).is_none();
        if grouped {
            self.group_ids(rows, self.s.ids)?;
        }
        let latent = self.cuda_cursor()?;
        self.project_latent(l, q)?;
        let products = self.cuda_cursor()?;
        self.project_experts(up, down, rows, self.s.ids, grouped)?;
        self.combine_experts(l, d, rows, &mut [])?;
        Ok([latent, products])
    }

    // The mixer's input and, when fused, the routed branch's too. Returns
    // whether it has read both. `apart`: both chains of this block will run
    // on this card, each with its own codes.
    pub(super) fn read_mixer(&mut self, l: &Layer, e: u32, rows: u32, apart: bool) -> Result<bool> {
        let s = self.s;
        let v = &l.vectors;
        let paired =
            l.block.ffn == Ffn::Routed && self.fusion.for_rows(rows) != Fusion::Off && !self.ggml;
        (self.carry.x, self.carry.q) = (false, false);
        if paired && apart && self.fold_pair(l, e, rows)? {
            return Ok(true);
        }
        if paired {
            let groups = bounds::dual_read_groups(rows, e).ok_or("invalid dual read shape")?;
            self.op(
                "resid_pair",
                groups,
                &[
                    s.residual,
                    v["hc_attn_read.weight"],
                    v["attn_norm.weight"],
                    s.x,
                    e,
                    rows,
                    v["hc_moe_read.weight"],
                    v["ffn_pre_exp_norm.weight"],
                    s.q,
                ],
            )?;
        } else {
            self.op(
                "resid_read",
                rows,
                &[
                    s.residual,
                    v["hc_attn_read.weight"],
                    v["attn_norm.weight"],
                    s.x,
                    e,
                ],
            )?;
        }
        Ok(paired)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn block(
        &mut self,
        l: &Layer,
        next: Option<&Layer>,
        d: &Config,
        pos: u32,
        rows: u32,
        helpers: &mut [Engine],
        incoming: Option<&Message>,
    ) -> Result<()> {
        let s = self.s;
        let e = d.width as u32;
        let v = &l.vectors;
        let routed = l.block.ffn == Ffn::Routed;
        let alone = incoming.is_none() && helpers.is_empty() && self.alone(l);
        let paired = if self.carry.fed.take() == Some(l.block.id) {
            true
        } else {
            self.carry = Carry::default();
            self.read_mixer(l, e, rows, alone)?
        };
        if self.taps.is_some() && draft::speculate::BLOCKS.contains(&l.block.id) {
            let x = self.read_floats(s.x, (rows * e) as usize)?;
            if let Some(taps) = &mut self.taps {
                taps.push((l.block.id, pos as usize, x));
            }
        }
        if routed && !paired {
            self.moe_read(l, e, rows)?;
        }
        let pending = if let Some(message) = incoming {
            Some(self.receive_border(l, d, rows, helpers, message)?)
        } else if let Some(split) = &l.split {
            self.route_experts(l, d, rows)?;
            Some(split.submit(self, helpers, rows, d.latent as u32)?)
        } else {
            None
        };
        if l.block.ffn == Ffn::None {
            self.mix(l, d, pos, rows, helpers)?;
            #[cfg(feature = "qualification")]
            self.trace_mixer(l, pos, rows, e)?;
            let write = [
                s.residual,
                v["hc_attn_mix.weight"],
                v["hc_attn_write.weight"],
                s.out,
                0,
                e,
                0,
            ];
            return self.end_block(next, rows, write, helpers.is_empty());
        }
        #[cfg(feature = "cuda")]
        let cuda = if routed
            && self.matrix
            && helpers.is_empty()
            && incoming.is_none()
            && l.split.is_none()
            && l.parallel.is_none()
            && !self.ggml
            && s.beside.is_some()
        {
            let qualified = matches!(&self.gpu, Gpu::Cuda(g)
                if g.capability() == (12, 0) && g.name() == "NVIDIA GeForce RTX 5090");
            let profile = crate::cuda::step::active_overlap(qualified, rows)?;
            #[cfg(feature = "qualification")]
            let tracing = super::halves::traced();
            #[cfg(not(feature = "qualification"))]
            let tracing = false;
            self.gpu
                .cuda_mut()
                .and_then(|g| g.branch_cursor())
                .filter(|_| !tracing && profile != 0)
                .map(|start| (start, profile))
        } else {
            None
        };
        match self.beside() {
            #[cfg(feature = "cuda")]
            _ if cuda.is_some() => {
                let (start, profile) = cuda.ok_or("missing CUDA fork")?;
                let route = if profile == 2
                    && l.resident.is_none()
                    && l.matrices["ffn_gate_inp.weight"].kind == 0
                    && l.matrices["ffn_latent_down.weight"].kind == 8
                {
                    Some(self.cuda_route_branches(l, d, rows)?)
                } else {
                    // A paged route read and each mapped-ID write flush the
                    // tape. Only the final wave and combine can overlap.
                    // Repacking has stopped using the attention partials.
                    self.routed_part(l, d, rows, &mut [], None)?;
                    None
                };
                let mixer = self.cuda_cursor()?;
                let [hidden, codes, scales] = s.beside.ok_or("missing CUDA mixer scratch")?;
                self.s = Scratch {
                    hidden,
                    codes,
                    scales,
                    ..s
                };
                let result = self
                    .mix_and_read(l, d, pos, rows, &mut [])
                    .and_then(|packed| self.dense_part(l, rows, &mut [], packed));
                self.s = s;
                result?;
                // The next node reads s.y and s.more. It must follow both
                // tails, including when this block ends a graph or a tile.
                self.gpu
                    .cuda_mut()
                    .ok_or("missing CUDA mixer tape")?
                    .join_branches(start, route, mixer)?;
            }
            Some(own) if routed && alone => {
                self.both_chains(
                    own,
                    |x| x.routed_part(l, d, rows, &mut [], None),
                    |x| {
                        let packed = x.mix_and_read(l, d, pos, rows, &mut [])?;
                        x.dense_part(l, rows, &mut [], packed)
                    },
                )?;
            }
            _ => {
                let packed = self.mix_and_read(l, d, pos, rows, helpers)?;
                self.feed_forward(l, d, rows, helpers, pending, packed)?;
            }
        }
        #[cfg(feature = "qualification")]
        self.trace_forward(l, d, pos, rows)?;
        let write = [
            s.residual,
            v["hc_ffn_mix.weight"],
            v["hc_ffn_write.weight"],
            s.y,
            s.more,
            e,
            u32::from(routed),
        ];
        self.end_block(next, rows, write, helpers.is_empty())
    }

    // Whether this block needs nothing from another card or from the host.
    fn alone(&self, l: &Layer) -> bool {
        l.split.is_none() && l.parallel.is_none() && l.resident.is_none() && !self.ggml
    }

    // Whether a pass over the residual may serve two neighboring launches.
    fn turns(&self, rows: u32) -> bool {
        #[cfg(feature = "qualification")]
        if super::halves::traced() {
            return false;
        }
        !self.ggml && self.fusion.for_rows(rows) == Fusion::All && self.gpu.gfx1201(r9700::TURN)
    }

    // The last write of a block and, in the same pass, a mixer write that is
    // still open and the first reads of the next block.
    fn end_block(
        &mut self,
        next: Option<&Layer>,
        rows: u32,
        write: [u32; 7],
        local: bool,
    ) -> Result<()> {
        self.carry.x = false;
        let open = self.carry.write.take();
        if !self.turns(rows) || (open.is_none() && next.is_none()) {
            if open.is_some() {
                return Err("open residual write".into());
            }
            return self.op("resid_write", rows, &write);
        }
        let (s, e) = (self.s, write[5]);
        let mut p = [0; 23];
        p[..7].copy_from_slice(&write);
        if let Some(l) = next {
            let v = &l.vectors;
            let routed = l.block.ffn == Ffn::Routed;
            p[7..10].copy_from_slice(&[v["hc_attn_read.weight"], v["attn_norm.weight"], s.x]);
            if routed {
                let (read, norm) = (v["hc_moe_read.weight"], v["ffn_pre_exp_norm.weight"]);
                p[10..13].copy_from_slice(&[read, norm, s.q]);
            }
            p[13] = 1 + u32::from(routed);
            // The two chains of a block keep their codes in two places.
            let own = self.beside().filter(|_| routed && local && self.alone(l));
            let codes = own.map_or([s.codes, s.scales], |[_, codes, scales]| [codes, scales]);
            let first = match (&l.joined, l.block.mixer) {
                (Some((m, _)), _) => m,
                (None, MixerKind::Recurrent) => &l.matrices[RECURRENT_MIXER[0]],
                (None, MixerKind::Attention) => &l.matrices[ATTENTION_MIXER[0]],
            };
            let fits = |m: &Matrix| matches!(m.kind, 8 | 39) && m.k == e;
            // Without chains, the routed branch runs after the mixer or on
            // another card, and would find the mixer's codes.
            self.carry.x = fits(first) && (!routed || own.is_some());
            self.carry.q = own.is_some() && fits(&l.matrices["ffn_latent_down.weight"]);
            p[18] = u32::from(self.carry.x) | u32::from(self.carry.q) << 1;
            p[19..21].copy_from_slice(&codes);
            p[21..].copy_from_slice(&[s.codes, s.scales]);
            self.carry.fed = Some(l.block.id);
        }
        if let Some(open) = open {
            p[14] = 1;
            p[15..18].copy_from_slice(&open);
        }
        self.op("resid_turn", rows, &p)
    }

    /// The mixer's own scratch, if both chains may run at the same time.
    pub(super) fn beside(&self) -> Option<[u32; 3]> {
        #[cfg(feature = "qualification")]
        if super::halves::traced() {
            return None;
        }
        self.s.beside.filter(|_| self.gpu.gfx1201(r9700::BESIDE))
    }

    // The experts read s.q, which no mixer step writes, and the residual is
    // not read again before both chains have ended. Everything else that
    // both would write has a second place for the mixer's chain.
    pub(super) fn both_chains(
        &mut self,
        [hidden, codes, scales]: [u32; 3],
        experts: impl FnOnce(&mut Self) -> Result<()>,
        mixer: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let s = self.s;
        self.chain = Some(vec![]);
        let experts = experts(self);
        let experts = experts.map(|()| self.chain.replace(vec![]).unwrap_or_default());
        self.s = Scratch {
            hidden,
            codes,
            scales,
            ..s
        };
        let mixer = mixer(self);
        self.s = s;
        let chain = self.chain.take().unwrap_or_default();
        mixer?;
        let (a, b) = (chain, experts?);
        let wide = self.gpu.gfx1201(r9700::TIMES);
        // The measured share goes with `fold` until both are qualified.
        let share = if self.gpu.gfx1201(r9700::FOLD) { 3 } else { 1 };
        let (ours, theirs) = (beside::costs(&a, wide), beside::costs(&b, wide));
        for (i, j) in beside::plan(&ours, &theirs, share) {
            let calls = [i.map(|i| &a[i]), j.map(|j| &b[j])];
            for (n, c) in calls.into_iter().flatten().enumerate() {
                let (name, arena) = (&c.name, c.arena);
                if n == 0 {
                    self.gpu
                        .launch(name, c.groups, c.threads, arena, c.weights, &c.params)?;
                } else {
                    self.gpu
                        .launch_beside(name, c.groups, c.threads, arena, c.weights, &c.params)?;
                }
                self.dispatches += 1;
            }
        }
        Ok(())
    }

    fn mix(
        &mut self,
        l: &Layer,
        d: &Config,
        pos: u32,
        rows: u32,
        helpers: &mut [Engine],
    ) -> Result<()> {
        match l.block.mixer {
            MixerKind::Recurrent => self.recurrent(l, d, pos, rows, helpers),
            MixerKind::Attention => self.attention(l, d, pos, rows, helpers),
        }
    }

    // The mixer, its residual write and the read of the dense part. Returns
    // whether the codes of that read are ready.
    fn mix_and_read(
        &mut self,
        l: &Layer,
        d: &Config,
        pos: u32,
        rows: u32,
        helpers: &mut [Engine],
    ) -> Result<bool> {
        let s = self.s;
        let e = d.width as u32;
        let v = &l.vectors;
        let routed = l.block.ffn == Ffn::Routed;
        let fused = self.fusion.for_rows(rows) != Fusion::Off && !self.ggml;
        self.mix(l, d, pos, rows, helpers)?;
        #[cfg(feature = "qualification")]
        self.trace_mixer(l, pos, rows, e)?;
        let write = [
            s.residual,
            v["hc_attn_mix.weight"],
            v["hc_attn_write.weight"],
            s.out,
            0,
            e,
            0,
        ];
        let read = [v["hc_ffn_read.weight"], v["ffn_norm.weight"], s.f];
        Ok(if fused {
            let up = if routed {
                "ffn_up_shexp.weight"
            } else {
                "ffn_up.weight"
            };
            let pack = self.pack_for(l, up, rows, e).is_some();
            if self.turns(rows) {
                let p = [
                    s.residual,
                    write[1],
                    write[2],
                    s.out,
                    0,
                    e,
                    u32::from(pack),
                    read[0],
                    read[1],
                    s.f,
                    s.codes,
                    s.scales,
                ];
                self.op("resid_peek", rows, &p)?;
                self.carry.write = Some([write[1], write[2], s.out]);
                return Ok(pack);
            }
            let mut p = [0; 12];
            p[..7].copy_from_slice(&write);
            p[7..10].copy_from_slice(&read);
            p[10..].copy_from_slice(&[s.codes, s.scales]);
            self.op(if pack { "resid_ffn_pack" } else { "resid_ffn" }, rows, &p)?;
            pack
        } else {
            self.op("resid_write", rows, &write)?;
            self.op("resid_read", rows, &[s.residual, read[0], read[1], s.f, e])?;
            false
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Fusion, ProjectionInput};

    #[test]
    fn fusion_options_fail_closed_and_follow_device_qualification() {
        for rows in [1, 2, 3, 4, 8, 16, 32, 128, 1024] {
            assert_eq!(
                Fusion::Decode.for_rows(rows),
                if rows == 1 { Fusion::All } else { Fusion::Off }
            );
            for f in [Fusion::Residual, Fusion::Off, Fusion::All] {
                assert_eq!(f.for_rows(rows), f);
            }
        }
        let product = "NVIDIA GeForce RTX 5090";
        assert!(Fusion::qualified(true, Some("sm_120"), product));
        assert!(!Fusion::qualified(false, Some("sm_120"), product));
        assert!(!Fusion::qualified(
            true,
            Some("sm_120"),
            "NVIDIA GeForce RTX 5080"
        ));
        assert!(!Fusion::qualified(true, Some("gfx1201"), product));
        for qualified in [false, true] {
            assert_eq!(Fusion::parse("off", qualified).unwrap(), Fusion::Off);
            assert_eq!(
                Fusion::parse("residual", qualified).unwrap(),
                Fusion::Residual
            );
            assert_eq!(Fusion::parse("all", qualified).unwrap(), Fusion::All);
            assert_eq!(
                Fusion::parse("auto", qualified).unwrap(),
                if qualified {
                    Fusion::Decode
                } else {
                    Fusion::Off
                }
            );
            for bad in ["", "all,off", "on", "1", "AUTO", "all "] {
                assert!(Fusion::parse(bad, qualified).is_err());
            }
        }
    }

    #[test]
    fn packed_activation_is_reused_only_for_its_immediate_projection() {
        for rows in [1, 4, 8, 16] {
            for k in [768, 1536, 2560, 3072, 5632] {
                let mut x = ProjectionInput {
                    base: 0,
                    rows,
                    packed: Some((rows, k, 0)),
                    expert_pack: None,
                };
                assert!(!x.needs_pack(rows, k, 0));
                assert!(x.needs_pack(rows, k, 1));
                assert!(x.needs_pack(rows, k, 0));
                assert!(x.needs_pack(rows * 10, k, 0));
            }
        }
    }

    #[test]
    fn packed_input_is_local_to_one_shape_and_tile() {
        for rows in [1, 7, 11, 16] {
            for width in [3072, 5632] {
                let mut x = ProjectionInput::new(64, rows);
                assert!(x.needs_pack(rows, width, 0));
                for _ in 1..6 {
                    assert!(!x.needs_pack(rows, width, 0));
                }
                assert!(x.needs_pack(rows * 10, width, 0));
                assert!(x.needs_pack(rows, width, 0));
                assert!(x.needs_pack(rows, width / 2, 0));
                assert!(x.needs_pack(rows, width, 0));
                let mut next = ProjectionInput::new(64, rows);
                assert!(next.needs_pack(rows, width, 0));
            }
        }
    }
}

#[cfg(test)]
#[path = "fusion_tests.rs"]
mod fusion_tests;
