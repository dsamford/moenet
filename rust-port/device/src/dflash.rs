//! Nano tlwu DFlash2, revision 9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6.
//! The signed/quantized target matrices stay in their original encoding.
//! Draft-only weights are BF16, or calibrated INT8 rows from the target's own
//! published file. No GGML libraries or model code are loaded.
use super::*;
use crate::{open_shards, Artifact};
use moenet_reference::{rad::Drafter, weights::row_bytes};

pub(super) const FEATURES: usize = 5 * 3072;
/// The words of the norms and biases, the last part of the arena.
const VECTORS: u32 = 2 * 3072 + 5 * (2 * (3072 + 4 * 3072) + 2 * 128);
const PIN: &str = "928390b772c95b052c76b27d497ac7e5ba568f4556c11dc439517a38f58bcf53";
const SIZE: usize = 1_119_685_744;
const HEADER: usize = 8_808;
const WIDTH: u32 = 3072;
const CACHE: u32 = 2064 * 256;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Model {
    /// Empty for the drafter inside the target's file.
    #[serde(default)]
    pub(super) checkpoint: PathBuf,
    pub(super) target: Vec<Artifact>,
}

#[derive(Deserialize)]
struct Tensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}
struct Weights {
    file: Vec<u8>,
    tensors: BTreeMap<String, Tensor>,
}
impl Weights {
    fn open(path: &Path) -> Result<Self> {
        if !path.is_absolute() {
            return Err("absolute DFlash2 checkpoint required".into());
        }
        let mut file = File::open(path).map_err(|_| "cannot open DFlash2 checkpoint")?;
        if file
            .metadata()
            .map_err(|_| "cannot stat DFlash2 checkpoint")?
            .len()
            != SIZE as u64
        {
            return Err("wrong DFlash2 size".into());
        }
        let mut data = Vec::new();
        data.try_reserve_exact(SIZE)
            .map_err(|_| "cannot allocate DFlash2 checkpoint")?;
        let mut hash = Sha256::new();
        while data.len() < SIZE {
            lifetime::boundary()?;
            let start = data.len();
            data.resize((start + (4 << 20)).min(SIZE), 0);
            file.read_exact(&mut data[start..])
                .map_err(|_| "short DFlash2 file")?;
            hash.update(&data[start..]);
        }
        if file.read(&mut [0u8]).map_err(|_| "DFlash2 EOF")? != 0
            || format!("{:x}", hash.finalize()) != PIN
            || data[..8] != (HEADER as u64).to_le_bytes()
        {
            return Err("untrusted Nano DFlash2 weights".into());
        }
        let mut header: BTreeMap<String, Value> =
            serde_json::from_slice(&data[8..8 + HEADER]).map_err(|_| "invalid DFlash2 header")?;
        header.remove("__metadata__");
        if header.len() != 81 {
            return Err("unexpected DFlash2 tensor count".into());
        }
        let tensors = header
            .into_iter()
            .map(|(k, v)| {
                serde_json::from_value(v)
                    .map(|t| (k, t))
                    .map_err(|e| e.to_string())
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            file: data,
            tensors,
        })
    }
    fn take(&mut self, name: &str, shape: &[usize]) -> Result<&[u8]> {
        let t = self
            .tensors
            .remove(name)
            .ok_or_else(|| format!("missing DFlash2 tensor {name}"))?;
        let [a, b] = t.data_offsets;
        if t.dtype != "BF16"
            || t.shape != shape
            || b.checked_sub(a) != Some(shape.iter().product::<usize>() * 2)
        {
            return Err(format!("wrong DFlash2 shape {name}"));
        }
        self.file[8 + HEADER..]
            .get(a..b)
            .ok_or_else(|| "out-of-bounds DFlash2 tensor".into())
    }
}

/// The published file's name of an original tensor.
fn published(name: &str) -> Option<String> {
    if let Some((i, part)) = name
        .strip_prefix("layers.")
        .and_then(|rest| rest.split_once('.'))
    {
        let part = match part {
            "attention_conv.base_kernel" => "attn_conv_base",
            "attention_conv.kernel_projection.weight" => "attn_conv_proj.weight",
            "input_layernorm.weight" => "attn_norm.weight",
            "mlp.down_proj.weight" => "ffn_down.weight",
            // Gate rows, then up rows, see `gate_up`.
            "mlp.gate_proj.weight" | "mlp.up_proj.weight" => "ffn_gate_up.weight",
            "mlp_conv.base_kernel" => "ffn_conv_base",
            "mlp_conv.kernel_projection.weight" => "ffn_conv_proj.weight",
            "post_attention_layernorm.weight" => "ffn_norm.weight",
            "self_attn.k_norm.weight" => "attn_k_norm.weight",
            "self_attn.k_proj.weight" => "attn_k.weight",
            "self_attn.o_proj.weight" => "attn_output.weight",
            "self_attn.q_norm.weight" => "attn_q_norm.weight",
            "self_attn.q_proj.weight" => "attn_q.weight",
            "self_attn.v_proj.weight" => "attn_v.weight",
            _ => return None,
        };
        return Some(format!("blk.{i}.{part}"));
    }
    let name = match name {
        "candidate_selector.hidden_projection.weight" => "sel_proj.weight",
        "candidate_selector.predecessor_codebook" => "sel_pred",
        "candidate_selector.successor_codebook" => "sel_succ",
        "fc.weight" | "hidden_norm.weight" | "norm.weight" => name,
        _ => return None,
    };
    Some(name.into())
}

/// Where the drafter's tensors come from. Names are those of the original.
enum Source<'a> {
    Original(Weights),
    Published {
        file: &'a mut Gguf,
        left: Drafter,
        /// The up rows of the last joined matrix.
        up: Option<(String, Weight)>,
    },
}
impl Source<'_> {
    fn take(&mut self, name: &str, shape: &[usize]) -> Result<Weight> {
        let (k, rows) = shape.split_last().ok_or("empty DFlash2 shape")?;
        let (k, n) = (*k, rows.iter().product());
        let (file, left, up) = match self {
            Self::Original(w) => {
                return Weight::new(DType::BF16, k, n, 1, w.take(name, shape)?.to_vec())
            }
            Self::Published { file, left, up } => (file, left, up),
        };
        let stored = published(name).ok_or_else(|| format!("unknown DFlash2 tensor {name}"))?;
        if name.ends_with("mlp.up_proj.weight") {
            return match up.take() {
                Some((held, w)) if held == stored && w.shape() == (k, n, 1) => Ok(w),
                _ => Err("DFlash2 up rows without their gate rows".into()),
            };
        }
        let joined = name.ends_with("mlp.gate_proj.weight");
        let mut expected = shape.to_vec();
        if joined {
            expected[0] *= 2;
        }
        if left.remove(&stored).map(|(_, shape)| shape) != Some(expected) {
            return Err(format!("missing or wrong DFlash2 tensor {stored}"));
        }
        let w = file.dflash(&stored)?;
        if !joined {
            return Ok(w);
        }
        let (gate, rest) = w.encoded().split_at(w.encoded().len() / 2);
        *up = Some((stored, Weight::new(w.kind(), k, n, 1, rest.to_vec())?));
        Weight::new(w.kind(), k, n, 1, gate.to_vec())
    }
    fn finished(&self) -> bool {
        match self {
            Self::Original(w) => w.tensors.is_empty(),
            Self::Published { left, up, .. } => left.is_empty() && up.is_none(),
        }
    }
}

enum Dense {
    Float { weight: u32, k: u32, n: u32 },
    Coded(Matrix),
}
impl Dense {
    /// Several products of the same input. Coded rows share its codes.
    fn run_all(ctx: &mut Engine, input: u32, rows: u32, all: &[(&Self, u32)]) -> Result<()> {
        let mut coded = Vec::with_capacity(all.len());
        for &(d, output) in all {
            match d {
                Self::Float { .. } => d.run(ctx, input, output, rows)?,
                Self::Coded(m) => coded.push((m, output)),
            }
        }
        ctx.products(input, &coded, rows, 0)
    }
    fn run(&self, ctx: &mut Engine, input: u32, output: u32, rows: u32) -> Result<()> {
        let (weight, k, n) = match self {
            Self::Float { weight, k, n } => (*weight, *k, *n),
            Self::Coded(m) => return ctx.project(m, input, output, m.n, rows, 0, false),
        };
        let p = [input, output, k, n, rows];
        if ctx.matrix && rows >= 2 {
            ctx.launch("df_project", rows.div_ceil(4) * (n / 8), 256, weight, &p)
        } else {
            ctx.launch(
                "float_project",
                rows * (n / 8),
                256,
                weight,
                &[input, output, 0, 0, k, n, n, 30, 0, 0, 0, 1, 0, rows, 0, 0],
            )
        }
    }
}
struct Conv {
    norm: u32,
    base: u32,
    delta: Dense,
}
struct BlockWeights {
    attention: Conv,
    mlp: Conv,
    qnorm: u32,
    knorm: u32,
    q: Dense,
    k: Dense,
    v: Dense,
    o: Dense,
    gate: Dense,
    up: Dense,
    down: Dense,
    key: u32,
    value: u32,
}

struct Loader<'a> {
    ctx: &'a mut Engine,
    weights: Source<'a>,
    next: u32,
    end: u32,
}
impl Loader<'_> {
    fn dense(&mut self, name: &str, k: u32, n: u32) -> Result<Dense> {
        let (rows, columns) = (n as usize, k as usize);
        let w = self
            .weights
            .take(&format!("{name}.weight"), &[rows, columns])?;
        if w.kind() == DType::BF16 {
            let weight = upload(self.ctx, w.encoded())?;
            return Ok(Dense::Float { weight, k, n });
        }
        if w.kind() != DType::Int8Rotated {
            return Err(format!("unsupported DFlash2 encoding of {name}"));
        }
        let shape = Shape {
            name: "draft",
            k: columns,
            n: rows,
            m: 1,
            linear: true,
        };
        let (kind, data) = device_rows(&w)?;
        Ok(Dense::Coded(self.ctx.upload(&shape, kind, &data, None)?))
    }
    fn vector(&mut self, name: &str, shape: &[usize]) -> Result<u32> {
        let w = self.weights.take(name, shape)?;
        if w.kind() != DType::BF16 {
            return Err(format!("unsupported DFlash2 encoding of {name}"));
        }
        let v = w.floats()?;
        let start = self.next;
        self.next += v.len() as u32;
        if self.next > self.end {
            return Err("DFlash2 vector overflow".into());
        }
        self.ctx
            .gpu
            .write(self.ctx.arena, start as usize * 4, raw(&v))?;
        Ok(start)
    }
    fn conv(&mut self, name: &str, norm: &str) -> Result<Conv> {
        Ok(Conv {
            norm: self.vector(norm, &[3072])?,
            base: self.vector(&format!("{name}.base_kernel"), &[2, 2, 3072])?,
            delta: self.dense(&format!("{name}.kernel_projection"), 3072, 768)?,
        })
    }
    fn block(&mut self, i: u32, ring: u32) -> Result<BlockWeights> {
        let a = format!("layers.{i}");
        let p = format!("{a}.self_attn");
        let key = ring + i * 2 * CACHE;
        Ok(BlockWeights {
            attention: self.conv(
                &format!("{a}.attention_conv"),
                &format!("{a}.input_layernorm.weight"),
            )?,
            mlp: self.conv(
                &format!("{a}.mlp_conv"),
                &format!("{a}.post_attention_layernorm.weight"),
            )?,
            qnorm: self.vector(&format!("{p}.q_norm.weight"), &[128])?,
            knorm: self.vector(&format!("{p}.k_norm.weight"), &[128])?,
            q: self.dense(&format!("{p}.q_proj"), 3072, 2048)?,
            k: self.dense(&format!("{p}.k_proj"), 3072, 256)?,
            v: self.dense(&format!("{p}.v_proj"), 3072, 256)?,
            o: self.dense(&format!("{p}.o_proj"), 2048, 3072)?,
            gate: self.dense(&format!("{a}.mlp.gate_proj"), 3072, 6144)?,
            up: self.dense(&format!("{a}.mlp.up_proj"), 3072, 6144)?,
            down: self.dense(&format!("{a}.mlp.down_proj"), 6144, 3072)?,
            key,
            value: key + CACHE,
        })
    }
}
fn upload(ctx: &mut Engine, data: &[u8]) -> Result<u32> {
    let buffer = ctx.gpu.alloc_weight(data.len())?;
    for (i, chunk) in data.chunks(16 << 20).enumerate() {
        ctx.gpu.write(buffer, i * (16 << 20), chunk)?;
    }
    Ok(buffer)
}

pub(super) struct Session {
    ctx: Engine,
    embedding: u32,
    bf16: bool,
    head: Matrix,
    fc: Dense,
    norm: u32,
    hidden_norm: u32,
    rank: Dense,
    layers: Vec<BlockWeights>,
    books: u32,
    freq: u32,
    angles: u32,
    logits: u32,
    features: u32,
    scratch: u32,
    pub(super) device_bytes: u64,
    pub(super) pos: u32,
    pub(super) limit: u32,
    prompt_rows: u32,
    capacity: u32,
    pub(super) proposal: Option<Proposal>,
    digest: bool,
}

/// One 16-row frame of scratch for every prompt width and context, then the
/// draft's own tensors. `bytes` includes all weights.
struct Memory {
    arena: Layout,
    ring: u32,
    freq: u32,
    angles: u32,
    scratch: u32,
    features: u32,
    logits: u32,
    vectors: u32,
    bytes: u64,
}
impl Memory {
    /// `matrices` are the bytes of the two target matrices the draft copies,
    /// `own` those of the drafter's tensors.
    fn plan(matrices: u64, own: u64) -> Result<Self> {
        let mut arena = layout(
            0..0,
            Family::Nano,
            Limits {
                capacity: 4096,
                max_rows: 16,
                max_rollback: 7,
                max_bytes: u64::MAX,
            },
        )?;
        let mut alloc = |words: u32| -> Result<u32> {
            let (base, next) =
                reserve(arena.words, words as u64).ok_or("DFlash2 arena overflow")?;
            arena.words = crate::arena_map::after(arena.words, base, next);
            Ok(base)
        };
        let ring = alloc(10 * CACHE)?;
        let freq = alloc(64)?;
        let angles = alloc(16 * 128)?;
        let scratch = alloc(16 * 16 * 16 * 130)?;
        let features = alloc(16 * FEATURES as u32)?;
        let logits = alloc(16 * VOCAB)?;
        let vectors = alloc(VECTORS)?;
        let bytes = (4 + arena.words as u64 * 4)
            .checked_add(matrices)
            .and_then(|n| n.checked_add(own))
            .ok_or("DFlash2 size overflow")?;
        Ok(Self {
            arena,
            ring,
            freq,
            angles,
            scratch,
            features,
            logits,
            vectors,
            bytes,
        })
    }
    fn admit(self, card: &Card) -> Result<Self> {
        if self.bytes > card.budget()? {
            return Err(format!(
                "DFlash2 requires {} device bytes including target matrices",
                self.bytes
            ));
        }
        Ok(self)
    }
}

/// Check the budget for this target. Opens neither the draft file nor a device.
pub(super) fn price(card: &Card, files: &[Gguf], inside: bool) -> Result<()> {
    let own = own_bytes(files, inside)?;
    Memory::plan(matrices(files)?, own)?.admit(card).map(|_| ())
}
fn own_bytes(files: &[Gguf], inside: bool) -> Result<u64> {
    if !inside {
        return Ok(SIZE as u64);
    }
    let [file] = files else {
        return Err("DFlash2 requires one Nano target".into());
    };
    let mut bytes = 0;
    for (kind, shape) in file.dflash_listing()?.values() {
        let (k, rows) = shape.split_last().ok_or("empty DFlash2 shape")?;
        let size = row_bytes(*kind, *k)? * rows.iter().product::<usize>();
        bytes += device_bytes(*kind, size as u64);
    }
    Ok(bytes)
}
fn matrices(files: &[Gguf]) -> Result<u64> {
    let size = |name| load::global_bytes(files, name, [3072, VOCAB as usize, 1]);
    let head = load::global_kind(files, "output.weight")?;
    device_bytes(head, size("output.weight")?)
        .checked_add(size("token_embd.weight")?)
        .ok_or("DFlash2 size overflow".into())
}

impl Session {
    pub(super) fn open(p: &Plan, model: &Model) -> Result<Self> {
        if model.target.len() != 1 {
            return Err("DFlash2 needs the Nano target GGUF".into());
        }
        let mut files = open_shards(&model.target)?;
        let path = &*model.checkpoint;
        let path = (!path.as_os_str().is_empty()).then_some(path);
        Self::load(p, path, &mut files)
    }
    pub(super) fn load(p: &Plan, path: Option<&Path>, files: &mut [Gguf]) -> Result<Self> {
        if files.len() != 1 {
            return Err("DFlash2 requires one Nano target".into());
        }
        let original = path.map(Weights::open).transpose()?;
        let f = &files[0];
        // A RAD file's model is checked on opening.
        let known = f.has_drafters() || f.text("general.architecture")? == "nemochonk";
        if !known || !f.blocks().eq(0..40) {
            return Err("invalid Nano DFlash2 target".into());
        }
        let shape = Shape {
            name: "output.weight",
            k: 3072,
            n: VOCAB as usize,
            m: 1,
            linear: true,
        };
        let matrices = matrices(files)?;
        let head_kind = f.tensor_shape("output.weight")?.0;
        let target_kind = f.tensor_shape("token_embd.weight")?.0;
        if !matches!(target_kind, DType::Q8_0 | DType::BF16)
            || !matches!(head_kind, DType::Q8_0 | DType::BF16 | DType::Int8Group)
        {
            return Err("unsupported target encoding for Nano DFlash2".into());
        }

        // Bound the scratch by a single frame even for 512-wide commits
        // and million-position histories. Reuse transient MTP buffers.
        let Memory {
            arena,
            ring,
            freq,
            angles,
            scratch,
            features,
            logits,
            vectors,
            bytes,
        } = Memory::plan(matrices, own_bytes(files, original.is_none())?)?.admit(&p.device)?;
        let mut ctx = Engine::open(&p.device, &arena, false, &mut BTreeSet::new())?;
        let embedding = upload(
            &mut ctx,
            load::global(files, "token_embd.weight", 2 << 30)?.encoded(),
        )?;
        let head = load::global(files, "output.weight", 2 << 30)?;
        let (kind, rows) = device_rows(&head)?;
        let head = ctx.upload(&shape, kind, &rows, None)?;
        let inv: Vec<_> = (0..64)
            .map(|i| 10000f64.powf(-f64::from(i) / 64.) as f32)
            .collect();
        ctx.gpu.write(ctx.arena, 4 * freq as usize, raw(&inv))?;
        let weights = match original {
            Some(w) => Source::Original(w),
            None => Source::Published {
                left: files[0].dflash_listing()?,
                file: &mut files[0],
                up: None,
            },
        };
        let mut loader = Loader {
            ctx: &mut ctx,
            weights,
            next: vectors,
            end: vectors + VECTORS,
        };
        let fc = loader.dense("fc", 15360, 3072)?;
        let rank = loader.dense("candidate_selector.hidden_projection", 3072, 256)?;
        let hidden_norm = loader.vector("hidden_norm.weight", &[3072])?;
        let norm = loader.vector("norm.weight", &[3072])?;
        let layers = (0..5)
            .map(|i| loader.block(i, ring))
            .collect::<Result<Vec<_>>>()?;
        let books = loader.ctx.gpu.alloc_weight(2 * 262144 * 256 * 2)?;
        for (i, name) in ["predecessor", "successor"].iter().enumerate() {
            let book = loader.weights.take(
                &format!("candidate_selector.{name}_codebook"),
                &[262144, 256],
            )?;
            if book.kind() != DType::BF16 {
                return Err("unsupported DFlash2 codebook".into());
            }
            let chunk = book.encoded();
            for (j, part) in chunk.chunks(16 << 20).enumerate() {
                loader
                    .ctx
                    .gpu
                    .write(books, i * chunk.len() + j * (16 << 20), part)?;
            }
        }
        if !loader.weights.finished() || loader.next != loader.end {
            return Err("DFlash2 weight accounting".into());
        }
        ctx.gpu.finish()?;
        eprintln!("native_draft,dflash2,device_bytes_upper_bound,{bytes},confirmed_window,2048");
        Ok(Self {
            ctx,
            embedding,
            bf16: target_kind == DType::BF16,
            head,
            fc,
            norm,
            hidden_norm,
            rank,
            layers,
            books,
            angles,
            freq,
            scratch,
            features,
            logits,
            pos: 0,
            limit: p.prompt_rows,
            prompt_rows: p.prompt_rows,
            capacity: p.capacity,
            proposal: None,
            device_bytes: bytes,
            digest: p.state_digest,
        })
    }

    /// Ten arrays of 2,048 confirmed rows, each written at its position
    /// modulo 2,048. The first `pos` rows are all that exist early on.
    fn rings(&self, pos: u32) -> Vec<(usize, usize)> {
        let bytes = pos.min(2048) as usize * 256 * 4;
        let arrays = self.layers.iter().flat_map(|l| [l.key, l.value]);
        arrays.map(|at| (at as usize * 4, bytes)).collect()
    }
    pub(super) fn save(&mut self) -> Result<Vec<u8>> {
        self.ctx.gpu.finish()?;
        let rings = self.rings(self.pos);
        let mut data = vec![0u8; rings.iter().map(|r| r.1).sum()];
        let mut rest = &mut data[..];
        for (at, bytes) in rings {
            let (part, next) = rest.split_at_mut(bytes);
            self.ctx.gpu.read(self.ctx.arena, at, part)?;
            rest = next;
        }
        Ok(data)
    }
    /// Continue at `pos`. Empty data leaves the confirmed rows undefined, so
    /// the caller must then commit a full window before the next proposal.
    pub(super) fn restore(&mut self, pos: u32, data: &[u8]) -> Result<()> {
        self.ctx.settle()?;
        if !data.is_empty() {
            let rings = self.rings(pos);
            if data.len() != rings.iter().map(|r| r.1).sum::<usize>() {
                return Err("saved DFlash2 state of another plan".into());
            }
            let mut rest = data;
            for (at, bytes) in rings {
                let (part, next) = rest.split_at(bytes);
                self.ctx.gpu.write(self.ctx.arena, at, part)?;
                rest = next;
            }
        }
        (self.pos, self.limit, self.proposal) = (pos, self.prompt_rows, None);
        Ok(())
    }

    fn commit(&mut self, states: &[f32]) -> Result<()> {
        let ctx = &mut self.ctx;
        let s = ctx.s;
        let mut pos = self.pos;
        for chunk in states.chunks(ROWS as usize * FEATURES) {
            lifetime::boundary()?;
            let rows = (chunk.len() / FEATURES) as u32;
            ctx.gpu
                .write(ctx.arena, self.features as usize * 4, raw(chunk))?;
            self.fc.run(ctx, self.features, s.x, rows)?;
            ctx.op("df_norm", rows, &[s.x, self.hidden_norm, s.f])?;
            ctx.op("df_angles", rows, &[self.freq, self.angles, pos])?;
            for l in &self.layers {
                l.kv(ctx, s.f, self.angles, pos, rows, false)?;
            }
            pos += rows;
        }
        Ok(())
    }

    fn predict(&mut self, pos: u32, anchor: u32, n: u32) -> Result<()> {
        let ctx = &mut self.ctx;
        let s = ctx.s;
        let rows = n + 1;
        ctx.launch(
            "df_embed",
            rows * 12,
            256,
            self.embedding,
            &[s.residual, anchor, u32::from(self.bf16)],
        )?;
        ctx.op("df_angles", rows, &[self.freq, self.angles, pos])?;
        for l in &self.layers {
            lifetime::boundary()?;
            l.attention.start(ctx, rows)?;
            l.kv(ctx, s.f, self.angles, pos, rows, true)?;
            let a = [s.q, l.key, l.value, s.more, self.scratch, pos, rows];
            ctx.op(
                "df_attn",
                rows * 4 * (pos + rows).min(2048).div_ceil(128),
                &a,
            )?;
            ctx.op("df_reduce", rows * 16, &a)?;
            l.o.run(ctx, s.more, s.out, rows)?;
            l.attention.end(ctx, rows)?;
            l.mlp.start(ctx, rows)?;
            let up = s.hidden + rows * 6144;
            Dense::run_all(ctx, s.f, rows, &[(&l.gate, s.hidden), (&l.up, up)])?;
            ctx.op("df_swiglu", rows * 24, &[s.hidden, up])?;
            l.down.run(ctx, s.hidden, s.out, rows)?;
            l.mlp.end(ctx, rows)?;
        }
        // The anchor conditions the selector but does not propose a token.
        ctx.op("df_norm", n, &[s.residual + WIDTH, self.norm, s.x])?;
        self.rank.run(ctx, s.x, s.attn[1], n)?;
        ctx.project(&self.head, s.x, self.logits, VOCAB, n, 0, false)?;
        ctx.op("df_top32", n * 256, &[self.logits, s.hidden])?;
        ctx.op("df_candidates", n, &[s.hidden, s.f])?;
        ctx.launch(
            "df_select",
            1,
            256,
            self.books,
            &[s.f, s.attn[1], anchor, n, s.out],
        )
    }

    /// Final states of the last `depth` guesses.
    #[cfg(all(test, feature = "qualification"))]
    pub(super) fn states(&mut self, depth: u32) -> Result<Vec<f32>> {
        if depth == 0 {
            return Ok(vec![]);
        }
        self.ctx.read_floats(self.ctx.s.x, (depth * WIDTH) as usize)
    }

    pub(super) fn round(&mut self, r: &Round) -> Result<Value> {
        let (pos, limit) = r.advance(self.pos, FEATURES, self.capacity, self.limit)?;
        let start = Instant::now();
        self.commit(&r.states)?;
        if r.depth > 0 {
            self.predict(pos, r.pending, r.depth)?;
        }
        let s = self.ctx.s;
        let mut choices = vec![0u8; 12 * r.depth as usize];
        if choices.is_empty() {
            self.ctx.gpu.finish()?;
        } else {
            self.ctx
                .gpu
                .read_output(self.ctx.arena, s.out as usize * 4, &mut choices)?;
        }
        let elapsed = start.elapsed().as_nanos();
        let (tokens, gaps): (Vec<_>, Vec<_>) = choices
            .chunks_exact(12)
            .map(choice)
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        let mut hash = Sha256::new();
        hash.update(&choices);
        let mut result = json!({"drafter":"dflash2","tokens":tokens,"gaps":gaps,"position":pos,"timing_ns":elapsed});
        if self.digest {
            let states = if r.depth == 0 {
                vec![]
            } else {
                self.ctx.read_floats(s.x, (r.depth * WIDTH) as usize)?
            };
            result["stateSha256"] = json!(format!("{:x}", Sha256::digest(raw(&states))));
            hash.update(raw(&states));
        }
        result["sha256"] = json!(format!("{:x}", hash.finalize()));
        self.proposal = Some(Proposal {
            pending: r.pending,
            tokens,
        });
        self.pos = pos;
        self.limit = limit;
        Ok(result)
    }
}

impl Conv {
    fn start(&self, ctx: &mut Engine, rows: u32) -> Result<()> {
        let s = ctx.s;
        ctx.op("df_norm", rows, &[s.residual, self.norm, s.x])?;
        self.delta.run(ctx, s.x, s.mid, rows)?;
        ctx.op("df_conv", rows * 12, &[s.x, s.mid, self.base, s.f, 0])
    }
    fn end(&self, ctx: &mut Engine, rows: u32) -> Result<()> {
        let s = ctx.s;
        ctx.op("df_conv", rows * 12, &[s.out, s.mid, self.base, s.y, 1])?;
        ctx.op("df_add", rows * 12, &[s.residual, s.y])
    }
}
impl BlockWeights {
    fn kv(
        &self,
        ctx: &mut Engine,
        src: u32,
        angles: u32,
        pos: u32,
        rows: u32,
        speculative: bool,
    ) -> Result<()> {
        let s = ctx.s;
        let all = [(&self.q, s.q), (&self.k, s.attn[1]), (&self.v, s.attn[2])];
        // Confirmed rows only fill the keys and values.
        Dense::run_all(ctx, src, rows, &all[usize::from(!speculative)..])?;
        ctx.op(
            "df_rope",
            rows * if speculative { 9 } else { 1 },
            &[
                s.q,
                s.attn[1],
                s.attn[2],
                self.qnorm,
                self.knorm,
                self.key,
                self.value,
                angles,
                pos,
                u32::from(speculative),
            ],
        )
    }
}

#[test]
fn a_budget_below_the_real_size_is_refused_before_loading() -> Result<()> {
    let card = |mib: u64| -> Card {
        serde_json::from_value(json!({"backend":"hip","index":0,"product":"x","budget_mib":mib}))
            .unwrap()
    };
    // Q8_0 embedding and head of the target.
    let matrices = 2 * 262_144 * 3072 / 32 * 34;
    let plan = |matrices| Memory::plan(matrices, SIZE as u64);
    let bytes = plan(matrices)?.bytes;
    assert!(bytes > matrices + SIZE as u64);
    assert!(plan(matrices)?.admit(&card(1024)).is_err());
    assert!(plan(matrices)?.admit(&card(bytes >> 20)).is_err());
    assert!(plan(matrices)?.admit(&card((bytes >> 20) + 1)).is_ok());
    assert!(plan(u64::MAX).is_err());
    Ok(())
}
