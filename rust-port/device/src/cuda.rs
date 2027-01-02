//! Direct CUDA driver host for the trusted segment cubin and PTX images.
//! One context per device. A method borrows the calling thread's context
//! stack only for the duration of its driver calls, even on errors.

#[path = "../../attention_reuse_bounds.rs"]
pub(crate) mod attention_reuse_bounds;
// The Verus proof uses explicit Option branches for the range check.
#[allow(clippy::question_mark, clippy::manual_is_multiple_of)]
#[path = "../../dma_bounds.rs"]
mod dma_bounds;
#[path = "cuda/host.rs"]
mod host;
#[allow(clippy::manual_is_multiple_of, clippy::manual_range_contains)]
#[path = "../../large_product_bounds.rs"]
mod large_product_bounds;
#[allow(clippy::manual_is_multiple_of)]
#[path = "../../cuda_overlap.rs"]
pub(crate) mod overlap;
#[path = "cuda/peer.rs"]
mod peer;
#[path = "pinned.rs"]
mod pinned;
#[path = "../../recurrence_bounds.rs"]
pub(crate) mod recurrence_bounds;
#[path = "cuda/staging.rs"]
mod staging;
#[path = "cuda/step.rs"]
pub(crate) mod step;
#[path = "cuda/store.rs"]
mod store;
#[path = "../../cuda-driver/src/sys.rs"]
mod sys;
#[cfg(feature = "bounds")]
pub(crate) use sys::guard;
// The executable guards are written in the prover's subset.
#[allow(clippy::manual_is_multiple_of, clippy::manual_range_contains)]
#[path = "../../vocab_bounds.rs"]
pub(crate) mod vocab_bounds;

use libloading::Library;
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    ffi::CString,
    ptr::null_mut,
    rc::{Rc, Weak},
};
use sys::{Driver, Handle};

type Result<T> = std::result::Result<T, String>;
type Clear = unsafe extern "system" fn(u64, u8, usize) -> i32;
type Query = unsafe extern "system" fn(Handle) -> i32;
type Location = unsafe extern "system" fn(*mut std::ffi::c_char, i32, i32) -> i32;

/// Teardown has no caller to return an error to. Avoid a second failure
/// during unwinding if the supervisor has already closed stderr.
fn cleanup(result: Result<()>) {
    if let Err(error) = result {
        use std::io::Write;
        let _ = writeln!(std::io::stderr().lock(), "cuda_cleanup_error,{error}");
    }
}

fn canonical_bus_id(label: &str) -> Option<String> {
    let (domain, rest) = label.split_once(':')?;
    let (bus, rest) = rest.split_once(':')?;
    let (dev, function) = rest.split_once('.')?;
    if !matches!(domain.len(), 4 | 8)
        || bus.len() != 2
        || dev.len() != 2
        || function.len() != 1
        || ![domain, bus, dev, function]
            .iter()
            .all(|x| x.bytes().all(|c| c.is_ascii_hexdigit()))
    {
        return None;
    }
    let domain = u16::from_str_radix(domain, 16).ok()?;
    let bus = u8::from_str_radix(bus, 16).ok()?;
    let dev = u8::from_str_radix(dev, 16).ok()?;
    let function = u8::from_str_radix(function, 16).ok()?;
    if dev >= 32 || function >= 8 {
        return None;
    }
    Some(format!("{domain:04x}:{bus:02x}:{dev:02x}.{function:x}"))
}

fn location(library: &Library, gpu: i32) -> Option<String> {
    let mut buf = [0u8; 32];
    // SAFETY: cuDeviceGetPCIBusId(char *, int, CUdevice) is invoked
    // while the system driver is held and with the actual buffer length.
    unsafe {
        let query = library.get::<Location>(b"cuDeviceGetPCIBusId\0").ok()?;
        if query(buf.as_mut_ptr().cast(), buf.len() as i32, gpu) != 0 {
            return None;
        }
    }
    let label = std::ffi::CStr::from_bytes_until_nul(&buf)
        .ok()?
        .to_str()
        .ok()?;
    canonical_bus_id(label)
}

// The shared expert driver needs neither a memset nor a query. Resolve them
// here: one zeroes large resident allocations without host staging, the other
// asks for completion without waiting.
fn extra_api() -> Result<(Library, Clear, Query)> {
    #[cfg(windows)]
    let library: Library = {
        use libloading::os::windows::{Library as WinLibrary, LOAD_LIBRARY_SEARCH_SYSTEM32};
        // SAFETY: use the system CUDA driver, never the current directory.
        unsafe { WinLibrary::load_with_flags("nvcuda.dll", LOAD_LIBRARY_SEARCH_SYSTEM32) }
            .map_err(|e| e.to_string())?
            .into()
    };
    #[cfg(not(windows))]
    // SAFETY: the system loader and the driver's library path are trusted.
    let library = unsafe { Library::new("libcuda.so.1") }.map_err(|e| e.to_string())?;
    // SAFETY: the signature matches cuMemsetD8_v2(CUdeviceptr, u8, size_t).
    // The Device holds the library for every use of the copied symbol.
    let clear = unsafe {
        *library
            .get::<Clear>(b"cuMemsetD8_v2\0")
            .map_err(|e| e.to_string())?
    };
    // SAFETY: the signature matches cuStreamQuery(CUstream), held as above.
    let query = unsafe {
        *library
            .get::<Query>(b"cuStreamQuery\0")
            .map_err(|e| e.to_string())?
    };
    Ok((library, clear, query))
}

/// All devices that one thread opens on one card share a context, and so its
/// default stream and its memory. The last one destroys it.
struct Context {
    api: &'static Driver,
    raw: Handle,
    gpu: i32,
    /// No further submissions or releases if an outstanding DMA could
    /// still reference this context. Shared by target and draft devices.
    quarantined: Cell<bool>,
    /// The kernels, loaded once per pair of PTX images.
    modules: RefCell<Vec<([usize; 2], Handle)>>,
}

thread_local! {
    static CONTEXTS: RefCell<Vec<Weak<Context>>> = const { RefCell::new(vec![]) };
}

impl Context {
    fn of(api: &'static Driver, gpu: i32) -> Result<Rc<Self>> {
        CONTEXTS.with_borrow_mut(|all| {
            all.retain(|c| c.strong_count() != 0);
            if let Some(ctx) = all.iter().filter_map(Weak::upgrade).find(|c| c.gpu == gpu) {
                ctx.check_live()?;
                return Ok(ctx);
            }
            let mut raw = null_mut();
            // SAFETY: a writable handle and a device of this driver. The new
            // context is current until it is popped below.
            api.check("create context", unsafe { (api.create)(&mut raw, 0, gpu) })?;
            let ctx = Rc::new(Self {
                api,
                raw,
                gpu,
                quarantined: Cell::new(false),
                modules: RefCell::default(),
            });
            Current(Some(&ctx)).pop()?;
            all.push(Rc::downgrade(&ctx));
            Ok(ctx)
        })
    }

    fn module(&self, arch: (i32, i32), direct: &[u8], grouped: &[u8]) -> Result<Handle> {
        let key = [direct.as_ptr() as usize, grouped.as_ptr() as usize];
        let mut modules = self.modules.borrow_mut();
        if let Some(&(_, module)) = modules.iter().find(|m| m.0 == key) {
            return Ok(module);
        }
        let module = self.run(|api| load_image(api, arch, direct, grouped))?;
        modules.push((key, module));
        Ok(module)
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        if self.quarantined.get() {
            // Retain the raw context until process exit. Destroying it
            // would also free potentially outstanding peer DMA sources.
            return;
        }
        // SAFETY: every device holds the context for as long as it uses it.
        // Destruction releases the modules and whatever is left.
        cleanup(
            self.api
                .check("destroy context", unsafe { (self.api.destroy)(self.raw) }),
        );
    }
}

struct Current<'a>(Option<&'a Context>);

impl Current<'_> {
    fn pop(mut self) -> Result<()> {
        let ctx = self.0.take().expect("unbalanced CUDA stack");
        let mut old = null_mut();
        // SAFETY: paired with successful creation or push on this thread.
        ctx.api
            .check("pop context", unsafe { (ctx.api.pop)(&mut old) })?;
        if ctx.raw != old {
            return Err("CUDA context stack changed".into());
        }
        Ok(())
    }
}

impl Drop for Current<'_> {
    fn drop(&mut self) {
        if let Some(ctx) = self.0 {
            let mut old = null_mut();
            // SAFETY: a normal pop clears the guard, even if it fails.
            cleanup(
                ctx.api
                    .check("unwind context", unsafe { (ctx.api.pop)(&mut old) }),
            );
        }
    }
}

impl Context {
    fn check_live(&self) -> Result<()> {
        if self.quarantined.get() {
            return Err(format!(
                "CUDA context {} quarantined after failed drain",
                self.gpu
            ));
        }
        Ok(())
    }

    fn run<T>(&self, op: impl FnOnce(&Driver) -> Result<T>) -> Result<T> {
        self.check_live()?;
        // SAFETY: the borrowed context remains alive for this scope.
        self.api
            .check("push context", unsafe { (self.api.push)(self.raw) })?;
        let guard = Current(Some(self));
        let result = op(self.api);
        guard.pop()?;
        result
    }
}

fn memory(api: &Driver) -> Result<(usize, usize)> {
    let (mut free, mut total) = (0, 0);
    // SAFETY: two writable size_t slots in the current context.
    api.check("memory query", unsafe { (api.info)(&mut free, &mut total) })?;
    if free > total || total == 0 {
        return Err("invalid CUDA memory report".into());
    }
    Ok((free, total))
}

struct Buffer {
    ptr: u64,
    bytes: usize,
    /// The CPU's address when the buffer is page-locked system memory.
    host: Option<host::Memory>,
    /// Set for weights that another device of this context uses too. The
    /// last one frees them.
    lent: Option<Rc<()>>,
}

impl Buffer {
    fn writable(&self) -> Result<()> {
        if self.lent.is_some() {
            return Err("lent weights cannot change".into());
        }
        Ok(())
    }

    fn at(&self, offset: usize, count: usize) -> Result<u64> {
        dma_bounds::dma_range(self.ptr, self.bytes, offset, count)
            .ok_or_else(|| "CUDA transfer exceeds allocation or address range".into())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Experiments {
    pub attention: bool,
    pub recurrence: bool,
}

impl Experiments {
    fn flag(name: &str, value: Option<&std::ffi::OsStr>, baseline: bool) -> Result<bool> {
        if baseline && value.is_some() {
            return Err(format!("MOENET_KERNELS=baseline excludes {name}"));
        }
        match value.map(std::ffi::OsStr::to_str) {
            None | Some(Some("0")) => Ok(false),
            Some(Some("1")) => Ok(true),
            _ => Err(format!("{name} must be 0 or 1")),
        }
    }
    fn from_env() -> Result<(Self, bool)> {
        let baseline = kernels::selection::baseline()?;
        let read = |key| Self::flag(key, std::env::var_os(key).as_deref(), baseline);
        let profile = Self {
            attention: read("MOENET_CUDA_ATTENTION")?,
            recurrence: read("MOENET_CUDA_RECURRENCE")?,
        };
        Ok((profile, read("MOENET_CUDA_MIXER16")?))
    }
}

pub struct Device {
    ctx: Rc<Context>,
    name: String,
    pci: Option<String>,
    capability: (i32, i32),
    total: usize,
    module: Handle,
    kernels: BTreeMap<String, Handle>,
    buffers: Vec<Buffer>,
    clear: Clear,
    query: Query,
    library: Library,
    uploads: pinned::Uploads,
    staging: staging::Staging,
    store: store::Store,
    multiprocessors: i32,
    tuning: Option<Box<Occupancy>>,
    mixer16: bool,
    large_products: bool,
    reuse_products: bool,
    short_products: bool,
    pub(crate) experiments: Experiments,
    peer: Box<peer::Endpoint>,
    steps: Option<Box<step::Steps>>,
}

fn arguments(groups: [u32; 3], threads: u32, params: &[u32]) -> Result<[u32; 32]> {
    if groups.contains(&0)
        || groups[0] > i32::MAX as u32
        || groups[1] > 65535
        || groups[2] > 65535
        || !(1..=1024).contains(&threads)
        || params.len() > 32
    {
        return Err("invalid CUDA launch dimensions or parameter count".into());
    }
    let mut packed = [0; 32];
    packed[..params.len()].copy_from_slice(params);
    Ok(packed)
}

type Cubin = ((i32, i32), &'static [u8]);
/// Kernels whose warps stay together at every shuffle and barrier, if these
/// bits of their parameter words are zero.
type Together = (&'static str, &'static [(usize, u32)]);
const SM61: &[Together] = include!(concat!(env!("OUT_DIR"), "/sm61.rs"));

/// GPUs before Volta (sm_7x) need that, newer ones don't.
fn together(major: i32, name: &str, threads: u32, p: &[u32; 32]) -> Result<()> {
    if major >= 7 {
        return Ok(());
    }
    let entry = SM61.iter().find(|(proven, _)| *proven == name);
    let proven =
        entry.is_some_and(|(_, facts)| facts.iter().all(|&(word, bits)| p[word] & bits == 0));
    if proven && threads.is_multiple_of(32) {
        return Ok(());
    }
    Err(format!("{name} isn't proven for NVIDIA GPUs before Volta"))
}

const IMAGES: &[Cubin] = include!(concat!(env!("OUT_DIR"), "/cuda_images.rs"));

fn cubin(arch: (i32, i32)) -> Option<&'static [u8]> {
    IMAGES
        .iter()
        .find(|(sm, _)| *sm == arch)
        .map(|&(_, image)| image)
}

fn load_image(api: &Driver, arch: (i32, i32), direct: &[u8], grouped: &[u8]) -> Result<Handle> {
    let (major, minor) = arch;
    if let Some(image) = cubin(arch) {
        let mut module = null_mut();
        // SAFETY: the SDK produced this complete binary image from the same
        // PTX as below. The image has static lifetime and may contain NULs.
        let status = unsafe { (api.load_module)(&mut module, image.as_ptr().cast()) };
        if status == 0 {
            eprintln!("cuda_image,sm_{major}{minor},cubin");
            return Ok(module);
        }
        // Only retry image incompatibility (INVALID_IMAGE, NO_BINARY_FOR_GPU).
        // Propagate resource, context and other driver errors unchanged.
        if !matches!(status, 200 | 209) {
            api.check("load segment cubin", status)?;
        }
        eprintln!("cuda_cubin_rejected,sm_{major}{minor},{status}");
    }
    // Only exact SM120 devices accept this architecture-specific variant.
    // Keep the forward-compatible SM80 image for every other matrix target.
    let source = if arch == (12, 0) {
        include_bytes!(concat!(env!("OUT_DIR"), "/matrix120a.ptx")).as_slice()
    } else if major >= 8 {
        grouped
    } else {
        direct
    };
    let source = CString::new(source.strip_suffix(&[0]).unwrap_or(source))
        .map_err(|_| "embedded NUL in CUDA PTX")?;
    let mut module = null_mut();
    // SAFETY: the NUL-terminated PTX image outlives the load.
    api.check("load segment PTX", unsafe {
        (api.load_module)(&mut module, source.as_ptr().cast())
    })?;
    eprintln!("cuda_image,sm_{major}{minor},ptx");
    Ok(module)
}

impl Device {
    pub fn open(ordinal: usize, direct: &[u8], grouped: &[u8]) -> Result<Self> {
        kernels::initialize()?;
        let (experiments, mixer16) = Experiments::from_env()?;
        let baseline = kernels::selection::baseline()?;
        let flag = |key| Experiments::flag(key, std::env::var_os(key).as_deref(), baseline);
        let large_products = flag("MOENET_CUDA_LARGE")?;
        let reuse_products = flag("MOENET_CUDA_REUSE")?;
        let short_products = flag("MOENET_CUDA_SHORT")?;
        if reuse_products && !large_products {
            return Err("MOENET_CUDA_REUSE requires MOENET_CUDA_LARGE=1".into());
        }
        let ordinal = i32::try_from(ordinal).map_err(|_| "invalid CUDA ordinal")?;

        let api = Driver::get()?;
        let (library, clear, query) = extra_api()?;
        let steps = step::Steps::from_env(&library)?.map(Box::new);
        let mut gpu = 0;
        let (mut major, mut minor) = (0, 0);
        let mut sms = 0;
        let mut label = [0u8; 256];
        // SAFETY: the driver writes to sized local variables. Attributes
        // 75 and 76 are CUDA's compute capability major and minor fields.
        unsafe {
            api.check("init", (api.init)(0))?;
            api.check("device", (api.device)(&mut gpu, ordinal))?;
            api.check(
                "name",
                (api.name)(label.as_mut_ptr().cast(), label.len() as i32, gpu),
            )?;
            api.check("major", (api.attribute)(&mut major, 75, gpu))?;
            api.check("minor", (api.attribute)(&mut minor, 76, gpu))?;
            api.check("SM count", (api.attribute)(&mut sms, 16, gpu))?;
            if sms <= 0 {
                return Err("invalid CUDA multiprocessor count".into());
            }
            // A newer card can run the sm_61 image, for tests without an old one.
            #[cfg(feature = "qualification")]
            if std::env::var("MOENET_CUDA_AS").as_deref() == Ok("61") {
                (major, minor) = (6, 1);
            }
            if (major, minor) < (6, 1) {
                return Err("CUDA segment kernels need SM61 or newer".into());
            }
        }
        let ctx = Context::of(api, gpu)?;
        let module = ctx.module((major, minor), direct, grouped)?;
        let (_, total) = ctx.run(memory)?;
        let end = label.iter().position(|&v| v == 0).unwrap_or(label.len());
        let name = String::from_utf8_lossy(&label[..end]).into_owned();
        eprintln!("cuda_device,{ordinal},sm_{major}{minor},{name}");
        Ok(Self {
            ctx,
            name,
            pci: location(&library, gpu),
            capability: (major, minor),
            total,
            module,
            kernels: BTreeMap::new(),
            buffers: vec![],
            clear,
            query,
            library,
            uploads: pinned::Uploads::New,
            staging: staging::Staging::default(),
            store: store::Store::default(),
            multiprocessors: sms,
            tuning: None,
            mixer16: mixer16 && major >= 8,
            large_products: large_products && (major, minor) == (12, 0),
            reuse_products: reuse_products && (major, minor) == (12, 0),
            short_products: short_products && major >= 8,
            experiments: if major >= 8 {
                experiments
            } else {
                Experiments::default()
            },
            peer: Box::new(peer::Endpoint::new(gpu)),
            steps,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn pci(&self) -> Option<String> {
        self.pci.clone()
    }
    pub fn multiprocessors(&self) -> u32 {
        self.multiprocessors as u32
    }
    pub fn capability(&self) -> (i32, i32) {
        self.capability
    }

    #[cfg(feature = "qualification")]
    pub(crate) fn audit_products(&mut self, short: bool, large: bool) -> Result<()> {
        if (short && self.capability.0 < 8) || (large && self.capability != (12, 0)) {
            return Err("unsupported CUDA product replay on this architecture".into());
        }
        self.finish()?;
        self.short_products = short;
        self.large_products = large;
        self.reuse_products = false;
        Ok(())
    }

    #[cfg(feature = "qualification")]
    pub(crate) fn audit_reuse(&mut self, enabled: bool) -> Result<()> {
        if enabled && !self.large_products {
            return Err("CUDA reuse replay requires large products".into());
        }
        if enabled != self.reuse_products {
            self.finish()?;
            self.reuse_products = enabled;
        }
        Ok(())
    }

    pub fn tune(&mut self) -> Result<()> {
        if self.tuning.is_some() || self.capability.0 < 8 {
            return Ok(());
        }
        type Query = unsafe extern "system" fn(*mut i32, Handle, i32, usize) -> i32;
        let mut kernel = null_mut();
        let mut capacity = [0; 3];
        self.ctx.run(|api| {
            // SAFETY: cuda.h driver ABI. Query the actual loaded matrix
            // entry, with the same zero dynamic shared bytes as its launch.
            unsafe {
                let query = self
                    .library
                    .get::<Query>(b"cuOccupancyMaxActiveBlocksPerMultiprocessor\0")
                    .map_err(|e| e.to_string())?;
                api.check(
                    "matrix entry",
                    (api.function)(&mut kernel, self.module, c"matrix_project".as_ptr()),
                )?;
                for (i, slot) in capacity.iter_mut().enumerate() {
                    let mut blocks = 0;
                    api.check("CUDA occupancy", query(&mut blocks, kernel, 64 << i, 0))?;
                    if !(1..=32).contains(&blocks) {
                        return Err("unsupported CUDA resident block count".into());
                    }
                    *slot = (blocks as u32) * (2 << i);
                }
            }
            Ok(())
        })?;
        self.kernels.insert("matrix_project".into(), kernel);
        eprintln!(
            "cuda_occupancy,{},{},{},{}",
            self.multiprocessors, capacity[0], capacity[1], capacity[2]
        );
        self.tuning = Some(Box::new(Occupancy {
            sms: self.multiprocessors as u32,
            warps: capacity,
            launches: [0; 3],
        }));
        Ok(())
    }

    pub fn matrix_columns(&self, n: u32, jobs: u32, mode: u32) -> u32 {
        self.tuning
            .as_ref()
            .map_or(64, |t| t.columns(n, jobs, mode))
    }

    pub fn tile_counts(&self) -> Option<[u64; 3]> {
        self.tuning.as_ref().map(|t| t.launches)
    }
    pub fn free_bytes(&self) -> Option<u64> {
        self.ctx.run(memory).ok().map(|(free, _)| free as u64)
    }
    pub fn max_allocation(&self) -> usize {
        self.total
    }

    pub fn alloc(&mut self, bytes: usize) -> Result<u32> {
        self.allocate(bytes, true)
    }

    /// Only for a full-bank upload. Caller must initialize every byte
    /// before publishing the bank to the graph. Never use for scratch.
    pub fn alloc_weight(&mut self, bytes: usize) -> Result<u32> {
        self.allocate(bytes, false)
    }

    fn allocate(&mut self, bytes: usize, clear: bool) -> Result<u32> {
        if bytes == 0 || bytes > self.total {
            return Err("invalid CUDA allocation size".into());
        }
        let index = u32::try_from(self.buffers.len()).map_err(|_| "too many CUDA buffers")?;
        self.submit()?;
        let ptr = self.ctx.run(|api| {
            let mut ptr = 0;
            // SAFETY: the driver supplies the device address. Zero arenas
            // on the same stream used for subsequent work. Weight banks
            // are overwritten by copies or the tile packer on that stream.
            unsafe {
                api.check("alloc", (api.alloc)(&mut ptr, bytes))?;
                if clear {
                    if let Err(err) = api.check("zero", (self.clear)(ptr, 0, bytes)) {
                        (api.free)(ptr);
                        return Err(err);
                    }
                }
            }
            Ok(ptr)
        })?;
        self.buffers.push(Buffer {
            ptr,
            bytes,
            host: None,
            lent: None,
        });
        Ok(index)
    }

    /// Page-locked system memory that kernels read in place, for tables with
    /// a few reads per launch. None when the system can't lock that much.
    pub fn host_buffer(&mut self, bytes: usize) -> Result<Option<u32>> {
        if bytes == 0 {
            return Err("invalid host allocation size".into());
        }
        let index = u32::try_from(self.buffers.len()).map_err(|_| "too many CUDA buffers")?;
        let library = &self.library;
        let Some((memory, ptr)) = self
            .ctx
            .run(|api| host::Memory::allocate(api, library, bytes))?
        else {
            return Ok(None);
        };
        self.buffers.push(Buffer {
            ptr,
            bytes,
            host: Some(memory),
            lent: None,
        });
        Ok(Some(index))
    }

    /// Let `other`, a second device of the same context, read finished weights.
    /// Returns their id there. Neither side can write them from now on.
    /// None when the two don't share a context.
    pub fn lend(&mut self, buf: u32, other: &mut Self) -> Result<Option<u32>> {
        if self.buffer(buf)?.host.is_some() || !Rc::ptr_eq(&self.ctx, &other.ctx) {
            return Ok(None);
        }
        let index = u32::try_from(other.buffers.len()).map_err(|_| "too many CUDA buffers")?;
        // Both use the default stream, so uploads and unpacking come first.
        self.submit()?;
        let b = &mut self.buffers[buf as usize];
        other.buffers.push(Buffer {
            ptr: b.ptr,
            bytes: b.bytes,
            host: None,
            lent: Some(Rc::clone(b.lent.get_or_insert_default())),
        });
        Ok(Some(index))
    }

    fn buffer(&self, buf: u32) -> Result<&Buffer> {
        self.buffers
            .get(buf as usize)
            .ok_or_else(|| "unknown CUDA buffer".into())
    }

    pub fn write(&mut self, buf: u32, offset: usize, data: &[u8]) -> Result<()> {
        let ptr = self.buffer(buf)?.at(offset, data.len())?;
        if data.is_empty() {
            return Ok(());
        }
        self.buffer(buf)?.writable()?;
        if self.buffer(buf)?.host.is_some() {
            // Launches may still read the old contents.
            self.finish()?;
            let memory = self.buffers[buf as usize].host.as_mut();
            return memory.ok_or("lost host buffer")?.write(offset, data);
        }
        self.submit()?;
        self.ctx.run(|api| {
            self.uploads.write(
                api,
                &self.library,
                ptr,
                data,
                self.peer.active(),
                null_mut(),
            )
        })
    }

    pub fn read(&mut self, buf: u32, offset: usize, data: &mut [u8]) -> Result<()> {
        let ptr = self.buffer(buf)?.at(offset, data.len())?;
        if data.is_empty() {
            return Ok(());
        }
        self.submit()?;
        self.ctx.run(|api| {
            // SAFETY: checked device range and synchronous host download.
            api.check("read", unsafe {
                (api.download)(data.as_mut_ptr().cast(), ptr, data.len())
            })
        })
    }

    // Patch only the device addresses, using this context's live buffers.
    // These are kernel parameters, never integers accepted from a caller's plan.
    pub fn mixer(
        &mut self,
        arena: u32,
        buffers: &[u32],
        groups: u32,
        mut p: [u32; 32],
    ) -> Result<()> {
        if buffers.is_empty() || buffers.len() > 6 {
            return Err("invalid mixer bundle length".into());
        }
        for (i, &b) in buffers.iter().enumerate() {
            let base = 8 + i * 4;
            let bytes = p[base] as u64 * (p[4] / 32) as u64 * 34;
            let buffer = self.buffer(b)?;
            if bytes != buffer.bytes as u64 {
                return Err("mixer weight size mismatch".into());
            }
            p[base + 2] = buffer.ptr as u32;
            p[base + 3] = (buffer.ptr >> 32) as u32;
        }
        // The graph has already checked every Q8_0 descriptor and computed
        // an independent eight-row grid per piece. Odd tails keep that grid.
        let paired = self
            .mixer16
            .then(|| vocab_bounds::mixer16(p[5], p[4], groups))
            .flatten();
        // Two kernels take 16 rows per tile. `paired` is the opt-in one.
        // Both only know the 34-byte Q8_0 block.
        let plain = p[7] == 8;
        let paired = paired.filter(|_| plain);
        let wide = plain && kernels::selected(kernels::DENSE, p[5], self.capability);
        let sixteen = wide.then(|| kernels::sixteen(p[0], p[5])).flatten();
        let (name, grid) = match (paired, sixteen) {
            (Some(n), _) => ("matrix_bundle16", n),
            (None, Some(n)) => ("matrix_bundle_sixteen", n),
            (None, None) => ("matrix_bundle", groups),
        };
        self.launch(name, [grid, 1, 1], 128, &[arena, buffers[0]], &p)
    }

    pub fn launch(
        &mut self,
        name: &str,
        groups: [u32; 3],
        threads: u32,
        buffers: &[u32],
        params: &[u32],
    ) -> Result<()> {
        let [a, b] = buffers else {
            return Err("expected CUDA arena and weights".into());
        };
        let arena = self.buffer(*a)?.ptr;
        let weights = self.buffer(*b)?.ptr;
        let packed = arguments(groups, threads, params)?;
        // Only the existing Q8_0 wide dispatch knows that all the descriptors
        // are dense, packed, local and account for the entire bank. Leave
        // routed experts, small batches and the vocabulary path unchanged.
        let (name, groups, threads) = if self.large_products {
            kernels::large(name, groups, threads, &packed).unwrap_or((name, groups, threads))
        } else {
            (name, groups, threads)
        };
        let name = if self.reuse_products {
            kernels::reuse(name, &packed).unwrap_or(name)
        } else {
            name
        };
        if matches!(name, "matrix_project" | "matrix_vocab16") {
            let index = match threads {
                64 => 0,
                128 => 1,
                256 => 2,
                _ => return Err("unsupported CUDA projection width".into()),
            };
            if let Some(t) = &mut self.tuning {
                t.launches[index] += 1;
            }
        }
        // The same dispatch for weights with BF16 scales has its own entry.
        let name = match name {
            "matrix_project" if packed[7] >= 40 => "matrix_project_bf16",
            "matrix_project" if self.short_products => {
                kernels::short(name, groups, threads, &packed).unwrap_or(name)
            }
            "matrix_bundle" if packed[7] >= 40 => "matrix_bundle_bf16",
            "matrix_vocab16" if packed[7] >= 40 => "matrix_vocab16_bf16",
            _ => name,
        };
        together(self.capability.0, name, threads, &packed)?;
        let kernels = &mut self.kernels;
        let module = self.module;
        let kernel = if let Some(&k) = kernels.get(name) {
            k
        } else {
            self.ctx.run(|api| {
                let mut k = null_mut();
                let symbol = CString::new(name).map_err(|_| "invalid CUDA symbol")?;
                // SAFETY: live module and NUL-terminated kernel name.
                api.check(name, unsafe {
                    (api.function)(&mut k, module, symbol.as_ptr())
                })?;
                kernels.insert(name.into(), k);
                if matches!(
                    name,
                    "attn_score_reuse"
                        | "attn_find_reuse"
                        | "attn_value_reuse"
                        | "cuda_rnn_conv"
                        | "cuda_rnn_update"
                        | "matrix_project_large"
                        | "matrix_bundle_large"
                        | "matrix_project_reuse"
                        | "matrix_bundle_reuse"
                        | "matrix_short_q8"
                        | "matrix_short_mx"
                ) {
                    eprintln!(
                        "cuda_experiment,{name},groups,{},threads,{threads}",
                        groups[0]
                    );
                } else if matches!(name, "matrix_vocab16" | "matrix_vocab16_bf16") {
                    eprintln!(
                        "cuda_vocab16,blocks,{},groups,{},threads,{threads}",
                        packed[4] / 32,
                        groups[0]
                    );
                } else if name == "matrix_bundle16" {
                    eprintln!(
                        "cuda_mixer16,rows,{},blocks,{},groups,{},threads,{threads}",
                        packed[5],
                        packed[4] / 32,
                        groups[0]
                    );
                }
                Ok(k)
            })?
        };
        let shared = if matches!(
            name,
            "attn_score_reuse"
                | "attn_find_reuse"
                | "attn_value_reuse"
                | "cuda_rnn_conv"
                | "cuda_rnn_update"
                | "matrix_project"
                | "matrix_project_bf16"
                | "matrix_project_sixteen"
                | "matrix_project_large"
                | "matrix_project_reuse"
                | "matrix_short_q8"
                | "matrix_short_mx"
                | "matrix_pack"
                | "matrix_bundle"
                | "matrix_bundle_bf16"
                | "matrix_bundle16"
                | "matrix_bundle_sixteen"
                | "matrix_bundle_large"
                | "matrix_bundle_reuse"
                | "matrix_vocab16"
                | "matrix_vocab16_bf16"
        ) {
            0
        } else if name == "attn_take" {
            20_868
        } else {
            4096
        };
        let call = step::Call {
            kernel,
            grid: groups,
            threads,
            shared,
            arena,
            weights,
            packed,
        };
        if let Some(steps) = &mut self.steps {
            if steps.mode != step::Mode::Single {
                self.ctx.check_live()?;
                steps.push(call);
                return Ok(());
            }
        }
        self.ctx.run(|api| call.start(api, name))
    }

    pub fn report_uploads(&self) {
        self.uploads.report();
    }

    /// Start the collected step before the host touches this device.
    fn submit(&mut self) -> Result<()> {
        match &mut self.steps {
            Some(steps) if steps.pending() => self.ctx.run(|api| steps.submit(api)),
            _ => Ok(()),
        }
    }

    /// Switch between single starts and one graph per step, see `step`.
    #[cfg(feature = "qualification")]
    pub(crate) fn set_steps(&mut self, mode: step::Mode) -> Result<()> {
        self.submit()?;
        match &mut self.steps {
            Some(steps) => steps.mode = mode,
            None => self.steps = Some(Box::new(step::Steps::new(&self.library, mode)?)),
        }
        Ok(())
    }
    #[cfg(feature = "qualification")]
    pub(crate) fn host_cost(&mut self) -> [u64; 3] {
        self.steps.as_mut().map_or([0; 3], |s| s.take_host_cost())
    }

    pub fn finish(&mut self) -> Result<()> {
        self.submit()?;
        self.ctx.run(|api| {
            // SAFETY: waits for this context, so for every device in it.
            api.check("finish", unsafe { (api.sync)() })
        })
    }

    /// Flush the recorded graph before polling the hop. Every staged weight
    /// copy has a matching wait on this stream before its pack and products.
    pub fn idle(&mut self) -> Result<bool> {
        const NOT_READY: i32 = 600;
        self.submit()?;
        if self.peer.active() {
            // Copies between cards use a stream of their own.
            return self.finish().map(|()| true);
        }
        self.ctx.run(|api| {
            // SAFETY: queries the default stream of the current context.
            match unsafe { (self.query)(null_mut()) } {
                NOT_READY => Ok(false),
                status => api.check("query", status).map(|()| true),
            }
        })
    }
}

// A warp owns an independent sixteen-column output. Spread a small
// projection across SMs, then trade block count for fewer groups only
// where there is enough parallel work and no resident-warp loss. Routed
// jobs are an upper bound because non-leaders leave immediately.
struct Occupancy {
    sms: u32,
    warps: [u32; 3],
    launches: [u64; 3],
}
impl Occupancy {
    fn columns(&self, n: u32, jobs: u32, mode: u32) -> u32 {
        let batches = if mode == 0 { jobs.div_ceil(8) } else { jobs };
        let groups = u64::from(n.div_ceil(64)) * u64::from(batches);
        let sms = u64::from(self.sms);
        if groups < sms && self.warps[0] >= self.warps[1] {
            32
        } else if n.is_multiple_of(128) && groups >= 8 * sms && self.warps[2] >= self.warps[1] {
            128
        } else {
            64
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if let Some(steps) = &self.steps {
            steps.report();
        }
        // The context may live on in another device, so nothing is left to its
        // end, except after a failed wait.
        let result = self.ctx.run(|api| {
            // SAFETY: nothing on the card may use what goes away below. That
            // includes other cards, whose copies this default stream awaits.
            api.check("finish device", unsafe { (api.sync)() })?;
            self.staging.close(api);
            self.store.shutdown(api)?;
            self.uploads.shutdown(api)?;
            self.peer.close(api);
            if let Some(steps) = &mut self.steps {
                steps.close();
            }
            for b in self.buffers.drain(..) {
                let mine = b.lent.is_none_or(|l| Rc::into_inner(l).is_some());
                match b.host {
                    Some(memory) => memory.free(api),
                    // SAFETY: allocated in this context, and the last user.
                    None if mine => {
                        cleanup(api.check("free device buffer", unsafe { (api.free)(b.ptr) }))
                    }
                    None => {}
                }
            }
            Ok(())
        });
        if result.is_err() {
            self.ctx.quarantined.set(true);
            cleanup(result);
        }
    }
}

#[cfg(test)]
#[path = "cuda/index_tests.rs"]
mod index_tests;
#[path = "cuda/kernels.rs"]
pub(crate) mod kernels;
#[cfg(test)]
#[path = "cuda/mixer_tests.rs"]
mod mixer_tests;
#[cfg(test)]
#[path = "cuda/near_tests.rs"]
mod near_tests;

#[cfg(test)]
#[path = "cuda/ar_tests.rs"]
mod ar_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loaned_buffers_stay_read_only_even_after_the_borrower_leaves() {
        let mut buffer = Buffer {
            ptr: 0x1000,
            bytes: 64,
            host: None,
            lent: None,
        };
        assert!(buffer.writable().is_ok());
        let borrower = Rc::clone(buffer.lent.get_or_insert_default());
        assert!(buffer.writable().is_err());
        drop(borrower);
        assert!(buffer.writable().is_err());
        assert_eq!(buffer.at(0, 64), Ok(0x1000));
    }

    #[cfg(not(feature = "bounds"))]
    #[test]
    #[ignore = "requires an available CUDA GPU and graph-capable driver"]
    fn cuda_idle_submits_and_replays_graph() -> Result<()> {
        use std::time::{Duration, Instant};

        let ordinal = std::env::var("MOENET_TEST_GPU_0")
            .map_or(Ok(0), |s| s.parse())
            .map_err(|_| "invalid ordinal")?;
        let mut gpu = Device::open(
            ordinal,
            include_bytes!(concat!(env!("OUT_DIR"), "/segment.ptx")),
            include_bytes!(concat!(env!("OUT_DIR"), "/matrix.ptx")),
        )?;
        gpu.steps = Some(Box::new(step::Steps::new(&gpu.library, step::Mode::Graph)?));
        let buffers = [gpu.alloc(16)?, gpu.alloc(4)?];
        for (src, value) in [(0, 0x1234_5678u32), (1, 0x9abc_def0)] {
            let bytes = value.to_le_bytes();
            gpu.write(buffers[0], src as usize * 4, &bytes)?;
            // Two ordered, non-overlapping word moves. Replay changes the
            // first node's source, while the second node stays identical.
            for params in [[src, 2, 1], [2, 3, 1]] {
                gpu.launch("resid_move", [1, 1, 1], 256, &buffers, &params)?;
            }
            assert!(gpu.steps.as_ref().unwrap().pending());
            let start = Instant::now();
            while !gpu.idle()? {
                if start.elapsed() > Duration::from_secs(10) {
                    return Err("CUDA graph idle timeout".into());
                }
                std::thread::yield_now();
            }
            // A read submits too. Check before it can mask a missed flush.
            assert!(!gpu.steps.as_ref().unwrap().pending());
            let mut observed = [0; 4];
            gpu.read(buffers[0], 12, &mut observed)?;
            assert_eq!(observed, bytes);
        }
        Ok(())
    }

    #[test]
    fn adaptive_grid_uses_physical_sms_and_measured_occupancy() {
        let mut t = Occupancy {
            sms: 82,
            warps: [32; 3],
            launches: [0; 3],
        };
        assert_eq!(t.columns(5632, 8, 0), 64);
        for sms in [128, 170] {
            t.sms = sms;
            assert_eq!(t.columns(5632, 8, 0), 32);
            assert_eq!(t.columns(7168, 160, 1), 128);
            assert_eq!(t.columns(7200, 160, 1), 64);
        }
        t.warps = [30, 32, 24];
        assert_eq!(t.columns(5632, 8, 0), 64);
        assert_eq!(t.columns(7168, 160, 1), 64);
    }

    #[test]
    fn cubins_are_exact_target_only() {
        for arch in [(6, 0), (7, 0), (8, 7), (12, 1), (13, 0)] {
            assert!(cubin(arch).is_none());
        }
        let enabled = cubin((12, 0)).is_some();
        // Only with an older ptxas, see build.rs.
        let pascal = usize::from(cubin((6, 1)).is_some());
        assert_eq!(IMAGES.len(), pascal + if enabled { 6 } else { 0 });
        let old = [(6, 1)].into_iter().filter(|_| pascal == 1);
        for arch in old.chain([(7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (12, 0)]) {
            if !enabled {
                assert!(cubin(arch).is_none());
            } else {
                let image = cubin(arch).unwrap();
                assert!(image.starts_with(b"\x7fELF"));
                let has_matrix = image.windows(14).any(|w| w == b"matrix_project");
                assert_eq!(has_matrix, arch.0 >= 8);
            }
        }
    }

    #[test]
    fn canonical_cuda_location() {
        assert_eq!(
            canonical_bus_id("0000:0A:1F.7").as_deref(),
            Some("0000:0a:1f.7")
        );
        assert_eq!(
            canonical_bus_id("00000003:02:00.1").as_deref(),
            Some("0003:02:00.1")
        );
        for bad in [
            "0:0a:00.0",
            "0000:00:20.0",
            "0000:00:00.8",
            "FFFF0001:00:00.0",
            "0000:0+:00.0",
        ] {
            assert!(canonical_bus_id(bad).is_none());
        }
    }

    #[test]
    fn byte_ranges_cannot_wrap_or_cross_buffers() {
        let buf = Buffer {
            ptr: 123,
            bytes: 64,
            host: None,
            lent: None,
        };
        assert_eq!(buf.at(32, 32).unwrap(), 155);
        assert_eq!(buf.at(64, 0).unwrap(), 187);
        assert!(buf.at(65, 0).is_err());
        assert!(buf.at(0, usize::MAX).is_err());
        assert!(buf.at(32, 33).is_err());
        let invalid = Buffer {
            ptr: u64::MAX,
            bytes: 128,
            host: None,
            lent: None,
        };
        assert!(invalid.at(2, 1).is_err());
        assert!(invalid.at(0, 2).is_err());
        assert_eq!(invalid.at(0, 1).unwrap(), u64::MAX);
    }

    #[test]
    fn pascal_runs_only_proven_kernels() {
        let (usual, mut ggml) = ([0; 32], [0; 32]);
        ggml[31] = 1;
        for name in [
            "quant_project",
            "route",
            "attn_pick",
            "rnn_update",
            "combine",
        ] {
            assert!(together(6, name, 256, &usual).is_ok(), "{name}");
            assert!(together(6, name, 16, &usual).is_err());
            assert!(together(6, name, 256, &ggml).is_err());
        }
        let mut latent = usual;
        latent[4] = 768;
        assert!(together(6, "combine_pack", 256, &latent).is_ok());
        latent[4] = 776;
        assert!(together(6, "combine_pack", 256, &latent).is_err());
        assert!(together(6, "ggml_project", 256, &usual).is_err());
        assert!(together(7, "ggml_project", 256, &ggml).is_ok());
    }

    #[test]
    fn packed_arguments_reject_overflow_and_zero_tail() {
        let mut expected = [0; 32];
        expected[..2].copy_from_slice(&[7, 11]);
        assert_eq!(arguments([1, 2, 3], 256, &[7, 11]).unwrap(), expected);
        assert!(arguments([0, 1, 1], 256, &[]).is_err());
        assert!(arguments([1, 1, 65536], 256, &[]).is_err());
        assert!(arguments([1, 1, 1], 1025, &[]).is_err());
        assert!(arguments([1, 1, 1], 256, &[1; 33]).is_err());
    }
}
