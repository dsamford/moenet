//! Private dispatch surface. Never accept a library or shader path in a plan.
use moenet_reference::Result;
#[path = "dot.rs"]
#[cfg_attr(not(feature = "hip"), allow(dead_code))]
pub(crate) mod dot;
#[path = "intel.rs"]
#[cfg_attr(not(feature = "intel"), allow(dead_code))]
pub(crate) mod intel;
#[path = "../../isa_bounds.rs"]
mod isa_bounds;
#[path = "metal.rs"]
#[cfg_attr(not(feature = "metal"), allow(dead_code))]
pub(crate) mod metal;
#[path = "r9700.rs"]
pub(crate) mod r9700;
#[path = "selection.rs"]
pub(crate) mod selection;
#[path = "times.rs"]
pub(crate) mod times;
#[cfg(not(any(
    feature = "cuda",
    feature = "hip",
    feature = "intel",
    feature = "metal"
)))]
compile_error!("Enable at least one native GPU target: cuda, hip, intel, metal");

/// How copies from one GPU to another travel, see `Gpu::route`: "shared"
/// or "processor", and why.
#[derive(Clone, Debug, PartialEq)]
pub struct CopyRoute {
    pub way: &'static str,
    pub why: String,
}
#[cfg(feature = "cuda")]
const COPY_PIECE: usize = 4 << 20;

pub enum Gpu {
    #[cfg(feature = "cuda")]
    Cuda(crate::cuda::Device),
    #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
    Other(moenet_accelerator::Device),
}
macro_rules! call {
    ($self:ident,$func:ident($($args:expr),*))=>{
        match $self {
            #[cfg(feature="cuda")]
            Self::Cuda(g)=>g.$func($($args),*),
            #[cfg(any(feature="hip",feature="intel",feature="metal"))]
            Self::Other(g)=>g.$func($($args),*),
        }
    }
}
impl Gpu {
    pub(crate) fn is_hip(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => false,
            #[cfg(feature = "hip")]
            Self::Other(g) => g.is_hip(),
            #[cfg(all(not(feature = "hip"), any(feature = "intel", feature = "metal")))]
            Self::Other(_) => false,
        }
    }
    pub fn flush(&mut self) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => Ok(()),
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(g) => g.flush(),
        }
    }
    /// Whether transfers can run beside launches, see `moenet_accelerator`.
    pub(crate) fn transfers_beside(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => false,
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(g) => g.transfers_beside(),
        }
    }
    pub(crate) fn mark(&mut self) -> Result<u64> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => Err("no marks on this device".into()),
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(g) => g.mark(),
        }
    }
    pub(crate) fn reach(&mut self, _mark: u64) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => Err("no marks on this device".into()),
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(g) => g.reach(_mark),
        }
    }
    pub(crate) fn write_beside(&mut self, _b: u32, _at: usize, _bytes: &[u8]) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => Err("no independent transfers on this device".into()),
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(g) => g.write_beside(_b, _at, _bytes),
        }
    }
    pub(crate) fn read_beside(&mut self, _b: u32, _at: usize, _bytes: &mut [u8]) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => Err("no independent transfers on this device".into()),
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(g) => g.read_beside(_b, _at, _bytes),
        }
    }
    pub fn try_peer_copy(
        &mut self,
        dst: (u32, usize),
        src: &mut Self,
        from: (u32, usize),
        len: usize,
    ) -> Result<bool> {
        match (self, src) {
            #[cfg(feature = "cuda")]
            (Self::Cuda(a), Self::Cuda(b)) => a.try_peer_copy(dst.0, dst.1, b, from.0, from.1, len),
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            (Self::Other(a), Self::Other(b)) => {
                a.try_peer_copy(dst.0, dst.1, b, from.0, from.1, len)
            }
            #[cfg(all(
                feature = "cuda",
                any(feature = "hip", feature = "intel", feature = "metal")
            ))]
            _ => Ok(false),
        }
    }
    /// Copy between any two GPUs, in order with the launches on both, see
    /// `moenet_accelerator::Device::copy_to`. With CUDA on either side it
    /// goes through system memory and waits.
    pub fn copy_to(
        &mut self,
        from: (u32, usize),
        to: &mut Self,
        at: (u32, usize),
        len: usize,
    ) -> Result<()> {
        match (self, to) {
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            (Self::Other(a), Self::Other(b)) => a.copy_to(from, b, at, len),
            #[cfg(feature = "cuda")]
            (a, b) => {
                let mut bytes = vec![0; len.min(COPY_PIECE)];
                for done in (0..len).step_by(COPY_PIECE) {
                    let piece = &mut bytes[..COPY_PIECE.min(len - done)];
                    a.read(from.0, from.1 + done, piece)?;
                    b.write(at.0, at.1 + done, piece)?;
                }
                Ok(())
            }
        }
    }
    /// How copies from here to `to` travel, decided once.
    pub fn route(&mut self, to: &mut Self) -> Result<CopyRoute> {
        match (self, to) {
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            (Self::Other(a), Self::Other(b)) => {
                let route = a.route(b)?;
                Ok(CopyRoute {
                    way: route.way,
                    why: route.why,
                })
            }
            #[cfg(feature = "cuda")]
            _ => {
                Ok(CopyRoute {
                    way: "processor",
                    why: "no shared buffer with a CUDA GPU yet".into(),
                })
            }
        }
    }
    /// A page-locked block for finished weights. None without a store or
    /// when the system locks no more. CUDA has its own.
    pub(crate) fn store(&mut self, _bytes: usize) -> Result<Option<u32>> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => Ok(None),
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(g) => g.store(_bytes),
        }
    }
    pub(crate) fn store_save(
        &mut self,
        _from: (u32, usize),
        _to: (u32, usize),
        _len: usize,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => Err("CUDA keeps its own store".into()),
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(g) => g.store_save(_from, _to, _len),
        }
    }
    pub(crate) fn store_load(
        &mut self,
        _to: (u32, usize),
        _from: (u32, usize),
        _len: usize,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => Err("CUDA keeps its own store".into()),
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(g) => g.store_load(_to, _from, _len),
        }
    }
    /// One host buffer that kernels use in place. None when this backend
    /// has none.
    pub fn host_buffer(&mut self, bytes: usize) -> Result<Option<u32>> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(g) => g.host_buffer(bytes),
            #[cfg(feature = "hip")]
            Self::Other(g) => g.host_buffer(bytes),
            #[allow(unreachable_patterns)]
            _ => {
                let _ = bytes;
                Ok(None)
            }
        }
    }
    /// The id of a finished weight buffer on another queue of this card.
    /// None when the two cannot share it. See `Device::lend`.
    pub fn lend(&mut self, buf: u32, other: &mut Self) -> Result<Option<u32>> {
        match (self, other) {
            #[cfg(feature = "hip")]
            (Self::Other(a), Self::Other(b)) => a.lend(buf, b),
            #[cfg(feature = "cuda")]
            (Self::Cuda(a), Self::Cuda(b)) => a.lend(buf, b),
            #[allow(unreachable_patterns)]
            _ => {
                let _ = buf;
                Ok(None)
            }
        }
    }
    /// One host buffer that kernels on both devices use in place, with its
    /// id here and there. None when this pair cannot share memory.
    pub fn shared_host(&mut self, other: &mut Self, bytes: usize) -> Result<Option<(u32, u32)>> {
        match (self, other) {
            #[cfg(feature = "hip")]
            (Self::Other(a), Self::Other(b)) => a.shared_host(b, bytes),
            #[allow(unreachable_patterns)]
            _ => {
                let _ = bytes;
                Ok(None)
            }
        }
    }
    /// Order earlier work on both devices before later work on both,
    /// without a CPU wait. See `Device::exchange_fence` for slot reuse.
    pub fn exchange_fence(&mut self, other: &mut Self) -> Result<bool> {
        match (self, other) {
            #[cfg(feature = "hip")]
            (Self::Other(a), Self::Other(b)) => a.exchange_fence(b),
            #[allow(unreachable_patterns)]
            _ => Ok(false),
        }
    }
    pub fn open(backend: &str, ordinal: usize) -> Result<Self> {
        #[cfg(feature = "hip")]
        if backend == "hip" {
            r9700::initialize()?;
            dot::initialize()?;
        }
        #[cfg(feature = "intel")]
        if backend == "intel" {
            intel::initialize()?;
        }
        #[cfg(feature = "metal")]
        if backend == "metal" {
            metal::initialize()?;
        }
        match backend {
            #[cfg(feature = "cuda")]
            "cuda" => Ok(Self::Cuda(crate::cuda::Device::open(
                ordinal,
                include_bytes!(concat!(env!("OUT_DIR"), "/segment.ptx")),
                include_bytes!(concat!(env!("OUT_DIR"), "/matrix.ptx")),
            )?)),
            #[cfg(feature = "hip")]
            "hip" => Ok(Self::Other(moenet_accelerator::Device::open_hip(
                ordinal,
                include!(concat!(env!("OUT_DIR"), "/hip_images.rs")),
            )?)),
            #[cfg(feature = "intel")]
            "intel" => Ok(Self::Other(moenet_accelerator::Device::open(
                backend,
                ordinal,
                include_bytes!(concat!(env!("OUT_DIR"), "/intel.cl")),
            )?)),
            #[cfg(feature = "metal")]
            "metal" => Ok(Self::Other(moenet_accelerator::Device::open(
                backend,
                ordinal,
                include_bytes!(concat!(env!("OUT_DIR"), "/segment.metal")),
            )?)),
            _ => Err(format!("backend {backend} was not built")),
        }
    }
    #[cfg(feature = "cuda")]
    pub fn cuda_mut(&mut self) -> Option<&mut crate::cuda::Device> {
        match self {
            Self::Cuda(g) => Some(g),
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(_) => None,
        }
    }
    pub fn select_path(&mut self, path: &str) -> Result<bool> {
        let has_matrix = self.matrix_info().is_some();
        match path {
            "direct" => Ok(false),
            "matrix" if has_matrix => Ok(true),
            "auto" => {
                #[cfg(feature = "cuda")]
                if let Some(g) = self.cuda_mut() {
                    g.tune()?;
                }
                eprintln!(
                    "native_policy,auto,{},{}",
                    self.architecture().as_deref().unwrap_or("unspecified"),
                    if has_matrix { "matrix" } else { "direct" }
                );
                Ok(has_matrix)
            }
            _ => Err("unsupported projection path".into()),
        }
    }
    pub fn project_tile(&self, _n: u32, _jobs: u32, _mode: u32) -> Option<(u32, u32)> {
        let (_label, _cols, _threads) = self.matrix_info()?;
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(g) => {
                let c = g.matrix_columns(_n, _jobs, _mode);
                valid_tile(_label, c, c * 2).then_some((c, c * 2))
            }
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(_) => Some((_cols, _threads)),
        }
    }
    pub fn tile_counts(&self) -> Option<[u64; 3]> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(g) => g.tile_counts(),
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(_) => None,
        }
    }
    pub fn matrix_info(&self) -> Option<(&'static str, u32, u32)> {
        let info = match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(g) => (g.capability().0 >= 8).then_some(("cuda-imma-s8", 64, 128)),
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(g) => g.matrix_info(),
        };
        info.filter(|&(label, columns, threads)| valid_tile(label, columns, threads))
    }
    pub fn architecture(&self) -> Option<String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(g) => {
                let (major, minor) = g.capability();
                Some(format!("sm_{major}{minor}"))
            }
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(g) => g.architecture().map(str::to_owned),
        }
    }
    pub fn name(&self) -> &str {
        call!(self, name())
    }
    pub fn pci(&self) -> Option<String> {
        call!(self, pci())
    }
    pub fn free_bytes(&self) -> Option<u64> {
        call!(self, free_bytes())
    }
    /// Bytes that this queue may still allocate, where the driver counts them.
    pub fn unallocated(&self) -> Option<usize> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => None,
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(g) => g.unallocated(),
        }
    }
    pub fn max_allocation(&self) -> usize {
        call!(self, max_allocation())
    }
    pub fn alloc(&mut self, n: usize) -> Result<u32> {
        call!(self, alloc(n))
    }
    pub fn alloc_weight(&mut self, n: usize) -> Result<u32> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(g) => g.alloc_weight(n),
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(g) => g.alloc_weight(n),
        }
    }
    pub fn write(&mut self, b: u32, off: usize, bytes: &[u8]) -> Result<()> {
        call!(self, write(b, off, bytes))
    }
    pub fn read(&mut self, b: u32, off: usize, bytes: &mut [u8]) -> Result<()> {
        times::card(|| call!(self, read(b, off, bytes)))
    }
    pub fn read_output(&mut self, b: u32, off: usize, bytes: &mut [u8]) -> Result<()> {
        times::card(|| match self {
            // Synchronous cuMemcpyDtoH_v2 completes the prior work on
            // this context's default stream before returning.
            #[cfg(feature = "cuda")]
            Self::Cuda(g) => g.read(b, off, bytes),
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(g) => {
                g.read(b, off, bytes)?;
                g.finish()
            }
        })
    }
    pub fn launch(&mut self, k: &str, g: u32, t: u32, a: u32, w: u32, p: &[u32]) -> Result<()> {
        call!(self, launch(k, [g, 1, 1], t, &[a, w], p))
    }
    /// Independent of the launch before it. Runs in order where the device
    /// has no such launch.
    pub fn launch_beside(
        &mut self,
        k: &str,
        g: u32,
        t: u32,
        a: u32,
        w: u32,
        p: &[u32],
    ) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => d.launch(k, [g, 1, 1], t, &[a, w], p),
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(d) => d.launch_beside(k, [g, 1, 1], t, &[a, w], p),
        }
    }
    pub fn finish(&mut self) -> Result<()> {
        times::card(|| call!(self, finish()))
    }
    /// Poll a submitted hop so other cards and network frames can progress.
    /// Backends with independent peer streams may still need a full drain.
    pub(crate) fn idle(&mut self) -> Result<bool> {
        call!(self, idle())
    }
}

fn valid_tile(label: &str, columns: u32, threads: u32) -> bool {
    use isa_bounds::*;
    let kind = match label {
        "cuda-imma-s8" => CUDA_IMMA,
        "amd-wmma-s8" => AMD_WMMA,
        "amd-mfma-s8" => AMD_MFMA,
        "xmx-dpas" => INTEL_DPAS,
        "simdgroup-f32" => APPLE_SIMD,
        "tensor-int8" => APPLE_TENSOR,
        _ => return false,
    };
    native_tile(kind, columns, threads)
}

#[cfg(all(feature = "hip", feature = "qualification"))]
#[path = "dot_check.rs"]
pub(crate) mod dot_check;
#[cfg(all(test, feature = "intel"))]
#[path = "intel_index_tests.rs"]
mod intel_index_tests;
#[cfg(all(test, feature = "hip"))]
#[path = "r9700_dense_tests.rs"]
mod r9700_dense_tests;
#[cfg(all(test, feature = "hip"))]
#[path = "r9700_mixer_tests.rs"]
mod r9700_mixer_tests;

// The standalone peer target includes cuda.rs without this dispatch module.
#[cfg(all(test, feature = "cuda", not(feature = "bounds")))]
#[test]
#[ignore = "requires an available CUDA GPU"]
fn cuda_poll_then_read_hop() -> Result<()> {
    use std::time::{Duration, Instant};
    let ordinal = std::env::var("MOENET_TEST_GPU_0")
        .map_or(Ok(0), |s| s.parse())
        .map_err(|_| "invalid ordinal")?;
    let mut gpu = Gpu::Cuda(crate::cuda::Device::open(
        ordinal,
        include_bytes!(concat!(env!("OUT_DIR"), "/segment.ptx")),
        include_bytes!(concat!(env!("OUT_DIR"), "/matrix.ptx")),
    )?);
    let arena = gpu.alloc(8)?;
    let weights = gpu.alloc(4)?;
    for value in [0x1234_5678u32, 0x9abc_def0] {
        gpu.write(arena, 0, &value.to_le_bytes())?;
        gpu.launch("resid_move", 1, 256, arena, weights, &[0, 1, 1])?;
        let start = Instant::now();
        while !gpu.idle()? {
            if start.elapsed() > Duration::from_secs(10) {
                return Err("CUDA hop poll timeout".into());
            }
            std::thread::yield_now();
        }
        let mut observed = [0; 4];
        gpu.read_output(arena, 4, &mut observed)?;
        assert_eq!(observed, value.to_le_bytes());
    }
    Ok(())
}
