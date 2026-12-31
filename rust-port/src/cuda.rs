//! Native expert execution. Each worker owns one immutable checkpoint,
//! one CUDA context and a bounded device cache. No cross-model slot reuse.
use crate::{
    execution::Executor,
    expert_wire::{Job, Profile, Session},
    gguf::Gguf,
    gpu_bounds,
    weights::{DType, Weight},
    Result, Weights,
};
use moenet_cuda_driver::{Buffer, Device, Format, Group};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Mutex,
};

const HEADROOM: u64 = 2 << 30;
type Key = (usize, u32);

/// Arithmetic is determined separately by the session profile. A worker
/// never reuses a raw slot as a tiled matrix, even across cache evictions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Kernel {
    /// Select a native implementation once per worker. Explicit requests
    /// never silently change path after selection or a driver error.
    Auto,
    Direct,
    Grouped,
}

impl Kernel {
    fn select(self, profile: Profile, grouped: bool) -> Result<Self> {
        match self {
            Self::Direct => Ok(Self::Direct),
            Self::Auto if !grouped || profile == Profile::Cpu => Ok(Self::Direct),
            Self::Grouped if profile == Profile::Cpu => {
                Err("native CPU profile requires direct projections".into())
            }
            Self::Grouped if !grouped => Err("grouped CUDA kernels require SM80+".into()),
            _ => Ok(Self::Grouped),
        }
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub slots: usize,
    pub bytes: u64,
    pub batches: u64,
    pub jobs: u64,
    pub waves: u64,
    pub groups: u64,
    pub mma_jobs: u64,
    pub grouped_f16_jobs: u64,
    pub hits: u64,
    pub uploads: u64,
    pub evictions: u64,
    pub weight_bytes: u64,
}
struct Bank {
    weights: Weights,
    allowed: Vec<u32>,
}
pub struct Cuda {
    session: Session,
    state: Mutex<State>,
}
struct State {
    kernel: Kernel,
    shape: (usize, usize),
    format: Format,
    size: u32,
    gpu: Device,
    memory: Buffer,
    banks: BTreeMap<usize, Bank>,
    // Each entry carries (slot,last use). One immutable bank per block.
    index: BTreeMap<Key, (u32, u64)>,
    age: BTreeSet<(u64, Key)>,
    tick: u64,
    stats: Stats,
    failed: bool,
}

fn geometry(s: Session, dtype: DType) -> Result<(Format, usize)> {
    let native = s.profile == Profile::Cuda;
    let format = match dtype {
        DType::MxFp4 => Format::MxFp4,
        DType::Q8_0 if native => Format::Q8,
        DType::F16 if native => Format::F16,
        _ => return Err("unsupported CUDA bank or arithmetic profile".into()),
    };
    let c = s.family.config();
    Ok((
        format,
        crate::weights::row_bytes(dtype, c.latent)? * c.expert_width,
    ))
}

impl Cuda {
    /// Files must have been authenticated by the caller against session.digest.
    /// Only bank metadata and open source handles are retained. The worker
    /// does not need the coordinator's mixer, head, KV or rollback state.
    pub fn checkpoint(
        session: Session,
        files: Vec<Gguf>,
        ordinal: u32,
        budget_bytes: u64,
        grants: BTreeMap<usize, Vec<u32>>,
    ) -> Result<Self> {
        Self::checkpoint_with_kernel(
            session,
            files,
            ordinal,
            budget_bytes,
            grants,
            Kernel::Direct,
        )
    }

    pub fn checkpoint_with_kernel(
        session: Session,
        files: Vec<Gguf>,
        ordinal: u32,
        budget_bytes: u64,
        grants: BTreeMap<usize, Vec<u32>>,
        kernel: Kernel,
    ) -> Result<Self> {
        let c = session.family.config();
        let (k, n) = (c.latent, c.expert_width);
        let handles = files.iter().map(Gguf::share).collect::<Result<Vec<_>>>()?;
        let mut banks = BTreeMap::new();
        for (block, allowed) in grants {
            if !session.family.routed().contains(&block)
                || allowed.is_empty()
                || allowed.last().is_some_and(|v| *v >= 512)
                || allowed.windows(2).any(|w| w[0] >= w[1])
            {
                return Err("invalid CUDA expert ownership".into());
            }
            let mut weights = Weights::new();
            for (short, cols, rows) in
                [("ffn_up_exps.weight", k, n), ("ffn_down_exps.weight", n, k)]
            {
                let name = format!("blk.{block}.{short}");
                let mut matches = files
                    .iter()
                    .enumerate()
                    .filter(|(_, g)| g.tensor_shape(&name).is_ok());
                let (i, g) = matches.next().ok_or("missing CUDA expert bank")?;
                if matches.next().is_some()
                    || g.tensor_shape(&name)? != (DType::MxFp4, cols, rows, 512)
                {
                    return Err("expected unique MXFP4 CUDA bank with model geometry".into());
                }
                weights
                    .banks
                    .insert(short.into(), g.bank(&name, &handles[i])?);
            }
            banks.insert(block, Bank { weights, allowed });
        }
        Self::open(session, ordinal, banks, budget_bytes, DType::MxFp4, kernel)
    }

    fn open(
        session: Session,
        ordinal: u32,
        banks: BTreeMap<usize, Bank>,
        budget: u64,
        dtype: DType,
        kernel: Kernel,
    ) -> Result<Self> {
        if kernel == Kernel::Grouped && session.profile == Profile::Cpu {
            return Err("native CPU profile requires direct projections".into());
        }
        let c = session.family.config();
        let count = banks.values().map(|b| b.allowed.len()).sum::<usize>();
        let (format, size) = geometry(session, dtype)?;
        let pair = size * 2;
        if count == 0 || budget < (pair + Device::SCRATCH_BYTES) as u64 {
            return Err("CUDA budget cannot hold a pair and scratch".into());
        }
        let gpu = Device::open(ordinal)?;
        let kernel = kernel
            .select(session.profile, gpu.supports_grouped())
            .map_err(|error| {
                let (major, minor) = gpu.capability();
                format!("CUDA SM{major}{minor}: {error}")
            })?;
        let payload = gpu_bounds::payload(
            budget,
            Device::SCRATCH_BYTES as u64,
            gpu.free_bytes()?,
            HEADROOM,
        );
        let slots = (payload / (pair as u64)).min(count as u64) as usize;
        if slots == 0 {
            return Err("insufficient CUDA memory after headroom".into());
        }
        let memory = gpu.alloc(slots * pair)?;
        let stats = Stats {
            slots,
            bytes: (slots * pair) as u64,
            ..Stats::default()
        };
        Ok(Self {
            session,
            state: Mutex::new(State {
                kernel,
                shape: (c.latent, c.expert_width),
                format,
                size: size as u32,
                gpu,
                memory,
                banks,
                index: BTreeMap::new(),
                age: BTreeSet::new(),
                tick: 0,
                stats,
                failed: false,
            }),
        })
    }

    /// Test / benchmark constructor. Load each raw, paired expert once.
    pub fn fixture(
        session: Session,
        ordinal: u32,
        block: usize,
        pairs: Vec<(Vec<u8>, Vec<u8>)>,
    ) -> Result<Self> {
        Self::fixture_typed(session, ordinal, block, pairs, DType::MxFp4)
    }

    /// Q8_0 and F16 exercise the native operator independently of mapped decode.
    pub fn fixture_typed(
        session: Session,
        ordinal: u32,
        block: usize,
        pairs: Vec<(Vec<u8>, Vec<u8>)>,
        dtype: DType,
    ) -> Result<Self> {
        Self::fixture_with_kernel(session, ordinal, block, pairs, dtype, Kernel::Direct)
    }

    pub fn fixture_with_kernel(
        session: Session,
        ordinal: u32,
        block: usize,
        pairs: Vec<(Vec<u8>, Vec<u8>)>,
        dtype: DType,
        kernel: Kernel,
    ) -> Result<Self> {
        let count = pairs.len();
        let (_, size) = geometry(session, dtype)?;
        let c = session.family.config();
        let (k, n) = (c.latent, c.expert_width);
        if !(1..=512).contains(&count)
            || !session.family.routed().contains(&block)
            || pairs
                .iter()
                .any(|(u, d)| u.len() != size || d.len() != size)
        {
            return Err("invalid CUDA fixture".into());
        }
        let mut weights = Weights::new();
        let mut up = Vec::with_capacity(size * count);
        let mut down = Vec::with_capacity(size * count);
        for (u, d) in pairs {
            up.extend(u);
            down.extend(d)
        }
        weights.insert("ffn_up_exps.weight", Weight::new(dtype, k, n, count, up)?)?;
        weights.insert(
            "ffn_down_exps.weight",
            Weight::new(dtype, n, k, count, down)?,
        )?;
        let banks = BTreeMap::from([(
            block,
            Bank {
                weights,
                allowed: (0..count as u32).collect(),
            },
        )]);
        let mut worker = Self::open(
            session,
            ordinal,
            banks,
            (2 * size * count + Device::SCRATCH_BYTES) as u64,
            dtype,
            kernel,
        )?;
        let state = worker.state.get_mut().map_err(|_| "failed CUDA worker")?;
        if state.stats.slots < count {
            return Err("insufficient memory to preload fixture".into());
        }
        for id in 0..count as u32 {
            state.touch((block, id))?;
        }
        Ok(worker)
    }
    pub fn stats(&self) -> Result<Stats> {
        Ok(self.state.lock().map_err(|_| "failed CUDA worker")?.stats)
    }
    pub fn capability(&self) -> Result<(i32, i32)> {
        Ok(self
            .state
            .lock()
            .map_err(|_| "failed CUDA worker")?
            .gpu
            .capability())
    }
    /// The resolved kernel, always Direct or Grouped.
    pub fn kernel(&self) -> Result<Kernel> {
        Ok(self.state.lock().map_err(|_| "failed CUDA worker")?.kernel)
    }
    pub fn device_name(&self) -> Result<String> {
        Ok(self
            .state
            .lock()
            .map_err(|_| "failed CUDA worker")?
            .gpu
            .name()
            .to_owned())
    }
}
impl State {
    fn touch(&mut self, key: Key) -> Result<(usize, usize)> {
        self.tick = self.tick.checked_add(1).ok_or("CUDA age overflow")?;
        if let Some((slot, age)) = self.index.get_mut(&key) {
            self.age.remove(&(*age, key));
            *age = self.tick;
            self.age.insert((self.tick, key));
            self.stats.hits += 1;
            return offsets(self.size, *slot, self.stats.bytes);
        }
        let slot = if self.index.len() < self.stats.slots {
            self.index.len() as u32
        } else {
            let (_, evicted) = self.age.pop_first().ok_or("empty CUDA cache")?;
            self.stats.evictions += 1;
            self.index
                .remove(&evicted)
                .ok_or("inconsistent CUDA cache")?
                .0
        };
        let (u, v) = offsets(self.size, slot, self.stats.bytes)?;
        let ((up, i), (down, j)) =
            self.banks[&key.0]
                .weights
                .expert_pair(key.0, key.1 as usize, Default::default())?;
        if self.kernel == Kernel::Grouped && self.format != Format::F16 {
            let (k, n) = self.shape;
            self.memory
                .retile(u, up.matrix_bytes(i)?, self.format, k, n)?;
            self.memory
                .retile(v, down.matrix_bytes(j)?, self.format, n, k)?;
        } else {
            self.memory.write(u, up.matrix_bytes(i)?)?;
            self.memory.write(v, down.matrix_bytes(j)?)?;
        }
        self.index.insert(key, (slot, self.tick));
        self.age.insert((self.tick, key));
        self.stats.uploads += 1;
        self.stats.weight_bytes += 2 * (v - u) as u64;
        Ok((u, v))
    }

    fn batch(
        &mut self,
        s: Session,
        block: usize,
        jobs: &[Job],
        latent: &[f32],
    ) -> Result<Vec<f32>> {
        let c = s.family.config();
        let (k, n) = (c.latent, c.expert_width);
        // Transfer each input row once per wave regardless of fan-out.
        let encoded = if s.profile == Profile::Cuda {
            None
        } else {
            Some(encode(latent, s.profile)?)
        };
        let mut products = Vec::new();
        let mut tail = jobs;
        while !tail.is_empty() {
            // Distinct resident slots, not job count, bound a wave. Multiple
            // rows may reuse the same experts. All earlier touches remain
            // newer than every slot outside this wave until both launches.
            let width = wave_size(tail, self.stats.slots)?;
            let (wave, rest) = tail.split_at(width);
            tail = rest;
            let mut pointers = Vec::with_capacity(wave.len());
            for j in wave {
                pointers.push(self.touch((block, j.id))?);
            }
            let out = if let Some((q, d)) = &encoded {
                if self.kernel == Kernel::Grouped {
                    let order = group_order(wave);
                    let groups = group_jobs(&self.memory, &pointers, &order, 2)?;
                    let mut h = self.gpu.grouped_ggml(&groups, k, n, q, d)?;
                    crate::math::ggml_act(&mut h, 16.)?;
                    let (a, b) = encode(&h, s.profile)?;
                    let out = self.gpu.grouped_ggml(&groups, n, k, &a, &b)?;
                    self.stats.groups += groups.len() as u64;
                    self.stats.mma_jobs += wave.len() as u64;
                    out
                } else {
                    let mut ms: Vec<_> = pointers
                        .iter()
                        .zip(wave)
                        .map(|(p, j)| (&self.memory, p.0, j.row))
                        .collect();
                    let mode = s.profile as u32;
                    let mut h = self.gpu.project(&ms, k, n, q, d, mode)?;
                    if s.profile == Profile::Cpu {
                        crate::math::act(&mut h, 16.)?
                    } else {
                        crate::math::ggml_act(&mut h, 16.)?
                    }
                    let (a, b) = encode(&h, s.profile)?;
                    for (index, (m, p)) in ms.iter_mut().zip(&pointers).enumerate() {
                        m.1 = p.1;
                        m.2 = index;
                    }
                    self.gpu.project(&ms, n, k, &a, &b, mode)?
                }
            } else if self.kernel == Kernel::Grouped
                && (self.format != Format::F16 || has_reuse(wave))
            {
                // Sorting changes matrix access order only. Each descriptor
                // names its original output slot, including after an 8-way cut.
                let order = group_order(wave);
                let groups = group_jobs(&self.memory, &pointers, &order, 8)?;
                let out = self.gpu.grouped_pair(self.format, &groups, k, n, latent)?;
                self.stats.groups += groups.len() as u64;
                if self.format == Format::F16 {
                    self.stats.grouped_f16_jobs += wave.len() as u64;
                } else {
                    self.stats.mma_jobs += wave.len() as u64;
                }
                out
            } else {
                let ms: Vec<_> = pointers
                    .iter()
                    .zip(wave)
                    .map(|(p, j)| (&self.memory, p.0, p.1, j.row))
                    .collect();
                self.gpu.pair(self.format, &ms, k, n, latent)?
            };
            // The driver rejects nonfinite results on every projection.
            // Hand the readback allocation directly to a single-wave caller.
            if products.is_empty() && rest.is_empty() {
                products = out;
            } else {
                if products.is_empty() {
                    products.reserve_exact(jobs.len() * k);
                }
                products.extend(out);
            }
            self.stats.waves += 1;
        }
        self.stats.batches += 1;
        self.stats.jobs += jobs.len() as u64;
        Ok(products)
    }
}
fn has_reuse(jobs: &[Job]) -> bool {
    let mut mask = [0u64; 8];
    jobs.iter().any(|j| {
        let bit = 1u64 << (j.id % 64);
        let word = &mut mask[j.id as usize / 64];
        let seen = *word & bit != 0;
        *word |= bit;
        seen
    })
}

#[test]
fn automatic_kernel_keeps_legacy_devices_native_and_explicit_requests_strict() {
    use Kernel::*;
    for profile in [Profile::Cpu, Profile::Ggml, Profile::Cuda] {
        assert_eq!(Auto.select(profile, false), Ok(Direct));
        assert!(Grouped.select(profile, false).is_err());
        assert_eq!(Direct.select(profile, false), Ok(Direct));
        assert_eq!(Direct.select(profile, true), Ok(Direct));
        if profile == Profile::Cpu {
            assert_eq!(Auto.select(profile, true), Ok(Direct));
            assert!(Grouped.select(profile, true).is_err());
        } else {
            assert_eq!(Auto.select(profile, true), Ok(Grouped));
            assert_eq!(Grouped.select(profile, true), Ok(Grouped));
        }
    }
}

fn group_order(jobs: &[Job]) -> Vec<(usize, usize)> {
    let mut order: Vec<_> = jobs.iter().enumerate().map(|(i, j)| (j.row, i)).collect();
    order.sort_unstable_by_key(|&(_, i)| (jobs[i].id, i));
    order
}

fn group_jobs<'a>(
    memory: &'a Buffer,
    pointers: &[(usize, usize)],
    order: &'a [(usize, usize)],
    width: usize,
) -> Result<Vec<Group<'a>>> {
    let mut groups = Vec::with_capacity(order.len());
    let mut start = 0;
    while start < order.len() {
        let key = pointers[order[start].1];
        let mut end = start + 1;
        while end < order.len() && pointers[order[end].1] == key {
            end += 1;
        }
        while start < end {
            let len = gpu_bounds::group_span(start, (end - start).min(width), order.len())
                .ok_or("invalid group span")?;
            groups.push(Group {
                buffer: memory,
                up: key.0,
                down: key.1,
                jobs: &order[start..start + len],
            });
            start += len;
        }
    }
    Ok(groups)
}

fn wave_size(jobs: &[Job], capacity: usize) -> Result<usize> {
    if capacity == 0 {
        return Err("no CUDA slots".into());
    }
    if jobs.len() <= capacity {
        return Ok(jobs.len());
    }
    let mut mask = [0u64; 8];
    let mut count = 0;
    for (i, j) in jobs.iter().enumerate() {
        let (index, shift) = gpu_bounds::expert_bit(j.id).ok_or("invalid wave expert")?;
        let bits = &mut mask[index as usize];
        let bit = 1u64 << shift;
        let Some(next) = gpu_bounds::wave_admit(count, capacity, *bits & bit != 0) else {
            return Ok(i);
        };
        *bits |= bit;
        count = next;
    }
    Ok(jobs.len())
}

#[cfg(test)]
#[path = "cuda_tests.rs"]
mod cuda_tests;

fn offsets(size: u32, slot: u32, limit: u64) -> Result<(usize, usize)> {
    let (lo, hi) = gpu_bounds::slot(slot, size, limit).ok_or("invalid CUDA slot")?;
    Ok((lo as usize, hi as usize))
}

fn encode(values: &[f32], p: Profile) -> Result<(Vec<i8>, Vec<f32>)> {
    if p == Profile::Ggml {
        return crate::ggml_dot::Input::new(values).map(|v| v.into_codes());
    }
    crate::weights::quantize(values)
}
impl Executor for Cuda {
    fn session(&self) -> Session {
        self.session
    }
    fn execute(&self, block: usize, jobs: &[Job], latent: &[f32]) -> Result<Vec<f32>> {
        let mut state = self.state.lock().map_err(|_| "failed CUDA worker")?;
        if state.failed {
            return Err("CUDA worker unavailable".into());
        }
        expert_validate(self.session, &state.banks, block, jobs, latent)?;
        let out = state.batch(self.session, block, jobs, latent);
        if out.is_err() {
            state.failed = true
        }
        out
    }
}
fn expert_validate(
    s: Session,
    banks: &BTreeMap<usize, Bank>,
    block: usize,
    jobs: &[Job],
    latent: &[f32],
) -> Result<()> {
    let bank = banks.get(&block).ok_or("unassigned CUDA block")?;
    crate::expert_wire::Shape::request(s, block, jobs, latent)?;
    if latent.iter().any(|x| !x.is_finite())
        || jobs
            .iter()
            .any(|j| bank.allowed.binary_search(&j.id).is_err())
    {
        return Err("invalid or unassigned CUDA job".into());
    }
    Ok(())
}
