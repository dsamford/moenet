//! AMDGPU code-object loader with a private stream and by-value arguments.
//! The HIP library outlives every submitted kernel and allocation.
mod bounce;
#[cfg(test)]
mod faults;
mod fence;
#[path = "../../amd_targets.rs"]
mod targets;
mod verify;
pub(crate) mod watch;
use super::{Driver, Launch, PeerCopy, Result, RESERVE, WORDS};
use fence::Queue;
use libloading::Library;
use std::rc::Rc;
use std::{
    cell::Cell,
    collections::{BTreeMap, VecDeque},
    ffi::{c_char, c_void, CStr, CString},
    ops::Range,
    ptr::{from_mut, null_mut},
};
use targets::{Isa, Target, TARGETS};
use watch::Watch;

type Ptr = *mut c_void;

// HSA v5 kernargs. The build validates offsets, sizes, argument kinds and
// total payload against each kernel in every embedded code object.
#[repr(C)]
struct Arguments {
    arena: Ptr,
    weights: Ptr,
    params: [u32; WORDS],
}
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<Arguments>() == 144);
    assert!(std::mem::offset_of!(Arguments, params) == 16);
};

// hipDeviceProp_tR0600, the versioned ABI used by HIP 6 and 7. On x86-64
// sizeof = 1472, alignof = 8, offsetof(gcnArchName) = 1160. Keep every
// other field opaque. Never resolve an unversioned symbol into this buffer.
#[repr(C, align(8))]
struct Properties {
    before: [u8; 1160],
    arch: [u8; 256],
    after: [u8; 56],
}
const _: () = assert!(size_of::<Properties>() == 1472);

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn library() -> Result<Library> {
    // SAFETY: rely on the operator's trusted ROCm installation. The older
    // Linux stack is useful for legacy Instinct cards such as MI50.
    unsafe { Library::new("libamdhip64.so.7").or_else(|_| Library::new("libamdhip64.so.6")) }
        .map_err(|e| format!("HIP 7/6 unavailable: {e}"))
}
#[cfg(all(target_arch = "x86_64", windows))]
fn library() -> Result<Library> {
    use libloading::os::windows::{Library as WinLibrary, LOAD_LIBRARY_SEARCH_SYSTEM32};
    // SAFETY: restrict the HIP DLL search to the system directory.
    unsafe { WinLibrary::load_with_flags("amdhip64_7.dll", LOAD_LIBRARY_SEARCH_SYSTEM32) }
        .map(Into::into)
        .map_err(|e| format!("HIP 7 unavailable: {e}"))
}
#[cfg(not(all(target_arch = "x86_64", any(target_os = "linux", windows))))]
fn library() -> Result<Library> {
    Err("HIP operator needs x86-64 Linux or Windows".into())
}

macro_rules! hip_api {
    ($($name:ident:$symbol:ident($($ty:ty),*) -> $out:ty),* $(,)?)=>{
        struct Api{
            $($name:unsafe extern "C" fn($($ty),*)->$out,)*
            _module:Option<Library>,
        }
        impl Api {
            // Host fault injection uses the exact function signatures, with
            // no installed HIP runtime or driver calls.
            #[cfg(test)]
            fn stub() -> Self {
                $(unsafe extern "C" fn $name($(_: $ty),*) -> $out { Default::default() })*
                Self { $($name,)* _module: None }
            }
            fn new()->Result<Self>{
                let lib=library()?;
                // SAFETY: signatures from hip_runtime_api.h. Keep the library
                // alive until all the handles in Runtime have been released.
                unsafe {Ok(Self{
                    $($name:*lib.get::<unsafe extern "C" fn($($ty),*)->$out>(stringify!($symbol).as_bytes())
                        .map_err(|_|concat!("missing HIP symbol ",stringify!($symbol)))?,)*
                    _module:Some(lib),
                })}
            }
        }
    };
}
hip_api! {
    init:hipInit(u32)->i32,
    set:hipSetDevice(i32)->i32,
    name:hipDeviceGetName(*mut c_char,i32,i32)->i32,
    properties:hipGetDevicePropertiesR0600(*mut Properties,i32)->i32,
    version:hipRuntimeGetVersion(*mut i32)->i32,
    error:hipGetErrorName(i32)->*const c_char,
    memory:hipMemGetInfo(*mut usize,*mut usize)->i32,
    load:hipModuleLoadData(*mut Ptr,*const c_void)->i32,
    function:hipModuleGetFunction(*mut Ptr,Ptr,*const c_char)->i32,
    unload:hipModuleUnload(Ptr)->i32,
    alloc:hipMalloc(*mut Ptr,usize)->i32,
    free:hipFree(Ptr)->i32,
    copy:hipMemcpy(Ptr,*const c_void,usize,i32)->i32,
    copy_on:hipMemcpyWithStream(Ptr,*const c_void,usize,i32,Ptr)->i32,
    copy_async:hipMemcpyAsync(Ptr,*const c_void,usize,i32,Ptr)->i32,
    query_event:hipEventQuery(Ptr)->i32,
    can_peer:hipDeviceCanAccessPeer(*mut i32,i32,i32)->i32,
    enable_peer:hipDeviceEnablePeerAccess(i32,u32)->i32,
    host_alloc:hipHostMalloc(*mut Ptr,usize,u32)->i32,
    host_free:hipHostFree(Ptr)->i32,
    copy_peer:hipMemcpyPeerAsync(Ptr,i32,*const c_void,i32,usize,Ptr)->i32,
    create_event:hipEventCreateWithFlags(*mut Ptr,u32)->i32,
    record_event:hipEventRecord(Ptr,Ptr)->i32,
    wait_event:hipStreamWaitEvent(Ptr,Ptr,u32)->i32,
    destroy_event:hipEventDestroy(Ptr)->i32,
    launch:hipModuleLaunchKernel(Ptr,u32,u32,u32,u32,u32,u32,u32,Ptr,*mut Ptr,*mut Ptr)->i32,
    launch_beside:hipExtModuleLaunchKernel(Ptr,u32,u32,u32,u32,u32,u32,usize,Ptr,*mut Ptr,*mut Ptr,Ptr,Ptr,u32)->i32,
    create:hipStreamCreateWithFlags(*mut Ptr,u32)->i32,
    query:hipStreamQuery(Ptr)->i32,
    destroy:hipStreamDestroy(Ptr)->i32,
    attribute:hipDeviceGetAttribute(*mut i32,i32,i32)->i32,
    location:hipDeviceGetPCIBusId(*mut c_char,i32,i32)->i32,
    clear:hipMemsetAsync(Ptr,i32,usize,Ptr)->i32,
}

impl Api {
    fn check(&self, what: &str, status: i32) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        // SAFETY: HIP error names have static lifetime when non-null.
        let name = unsafe {
            let p = (self.error)(status);
            if p.is_null() {
                "unknown"
            } else {
                CStr::from_ptr(p).to_str().unwrap_or("unknown")
            }
        };
        Err(format!("HIP {what}: {name} ({status})"))
    }
}

fn target(image: &[u8]) -> Result<Target> {
    // A linked little-endian ELF64 EM_AMDGPU HSA code object v5. The subset
    // check rejects a truncated header, bundles or an unsupported target.
    if image.len() < 64
        || &image[..9] != b"\x7fELF\x02\x01\x01\x40\x03"
        || image[16..20] != [3, 0, 0xe0, 0]
    {
        return Err("expected linked AMDGPU HSA code object".into());
    }
    for (start, width) in [(32, 54), (40, 58)] {
        let at = u64::from_le_bytes(image[start..start + 8].try_into().unwrap());
        let size = u16::from_le_bytes(image[width..width + 2].try_into().unwrap()) as u64;
        let count = u16::from_le_bytes(image[width + 2..width + 4].try_into().unwrap()) as u64;
        if size == 0 || count == 0 || at.saturating_add(size * count) > image.len() as u64 {
            return Err("truncated AMDGPU code object".into());
        }
    }
    TARGETS
        .iter()
        .copied()
        .find(|t| t.machine == image[48])
        .ok_or_else(|| "unsupported AMDGPU machine".into())
}

fn find_image<'a>(images: &[&'a [u8]], property: &[u8]) -> Result<(Target, &'a [u8])> {
    let text = CStr::from_bytes_until_nul(property)
        .map_err(|_| "unterminated HIP architecture")?
        .to_str()
        .map_err(|_| "invalid HIP architecture")?;
    let mut fields = text.split(':');
    let name = fields.next().unwrap_or_default();
    // ROCm can qualify an ISA name, e.g. gfx90a:sramecc+:xnack-.
    // We build feature-neutral images. HIP checks their feature flags.
    let mut seen = 0;
    for feature in fields {
        let bit = match feature {
            "sramecc+" | "sramecc-" => 1,
            "xnack+" | "xnack-" => 2,
            _ => return Err("unknown HIP architecture feature".into()),
        };
        if seen & bit != 0 {
            return Err("duplicate HIP architecture feature".into());
        }
        seen |= bit;
    }
    let mut found = None;
    for &image in images {
        let arch = target(image)?;
        if arch.name == name && found.replace((arch, image)).is_some() {
            return Err(format!("duplicate HIP code object for {name}"));
        }
    }
    found.ok_or_else(|| format!("no matching HIP code object for {name}"))
}

// Four physical waves per CTA. The matrix ISA and launch width are
// determined by the loaded code object, not the marketing name.
fn matrix_geometry(arch: Target) -> Option<(&'static str, u32, u32)> {
    match arch.isa {
        Isa::Dot32 | Isa::Dot64 => None,
        Isa::Wmma3 | Isa::Wmma4 => Some(("amd-wmma-s8", 64, 128)),
        Isa::Mfma16 | Isa::Mfma32 => Some(("amd-mfma-s8", 64, 256)),
    }
}

pub(super) struct Host {
    api: Api,
    ordinal: i32,
    arch: Target,
    name: String,
    module: Ptr,
    queue: Rc<Queue>,
    /// For copies beside launches, opened at its first use.
    side: Ptr,
    /// Recorded events not yet waited for, the newest is number `marked`.
    marks: VecDeque<Ptr>,
    marked: u64,
    /// Ends of the loads on the side stream that are perhaps not complete.
    ahead: VecDeque<Ptr>,
    /// Loads before the last turn that no launch waits for yet.
    turned: Option<Ptr>,
    /// Loads that the launches' stream does not wait for yet.
    apart: Cell<bool>,
    watch: Watch,
    threads: u32,
    groups: u32,
    limit: usize,
    kernels: BTreeMap<String, Ptr>,
    allocations: Vec<Ptr>,
    peer_access: BTreeMap<i32, bool>,
    verifier: verify::Verifier,
    shared: Vec<Shared>,
    bounce: bounce::Bounce,
    /// Kept weights, only used by copies on this device's stream.
    blocks: Vec<Block>,
    // Keep an aligned backing image alive for lazy module initialization.
    image: Vec<u64>,
}

// Page-locked host memory, or memory of another card, whose queue is here.
// This device owns and frees both.
struct Block {
    at: Ptr,
    beside: Option<Rc<Queue>>,
}

// hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent. HIP
// does not promise that coarse-grained host memory is visible after an event:
// https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management/coherence_control.html
const SHARED: u32 = 0x4000_0003;

// Host memory in the buffer lists of one or two devices, or weights on the
// card that a second Host of the same device uses too. Each Host lets go
// after its own streams are idle. The last one frees it. `peer` is the other
// device's queue, or the own one if there is no other device.
struct Shared {
    id: usize,
    memory: Rc<Ptr>,
    peer: Rc<Queue>,
    /// Weights on the card, used by two queues of this device.
    lent: bool,
}

fn enable_access(access: i32, enable: impl FnOnce() -> i32) -> Result<bool> {
    match access {
        0 => Ok(false),
        1 => match enable() {
            0 | 704 => Ok(true), // hipSuccess / hipErrorPeerAccessAlreadyEnabled
            217 => Ok(false),    // hipErrorPeerAccessUnsupported
            code => Err(format!("HIP peer enable failed ({code})")),
        },
        _ => Err("invalid HIP peer capability".into()),
    }
}

#[test]
fn peer_enable_is_conditional_and_rejects_driver_errors() {
    assert!(!enable_access(0, || unreachable!()).unwrap());
    assert!(enable_access(2, || unreachable!()).is_err());
    assert!(enable_access(1, || 0).unwrap());
    assert!(enable_access(1, || 704).unwrap());
    assert!(!enable_access(1, || 217).unwrap());
    assert!(enable_access(1, || 1).is_err());
}

impl Drop for Host {
    fn drop(&mut self) {
        let _guard = self.watch.arm();
        // No other host thread can enqueue while this graph is checked.
        // Even a partially submitted DMA or a missing reverse fence means
        // *both* streams must be idle before either allocation is released.
        if let Err(error) = self.release() {
            // Quarantine until process exit. Keep the code and backing ELF
            // resident too. In particular, do not call hipFree on a timeout.
            std::mem::forget(self.api._module.take());
            std::mem::forget(std::mem::take(&mut self.image));
            // The other device must never see itself as the last user.
            std::mem::forget(std::mem::take(&mut self.shared));
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr().lock(),
                "HIP device {} cleanup quarantined: {error}",
                self.ordinal
            );
        }
    }
}

impl Host {
    pub(super) fn open(index: usize, source: &[u8]) -> Result<Self> {
        Self::open_images(index, &[source])
    }
    pub(super) fn open_images(index: usize, images: &[&[u8]]) -> Result<Self> {
        let ordinal = i32::try_from(index).map_err(|_| "invalid HIP device index")?;
        if std::env::vars_os().any(|(key, _)| {
            let key = key.to_string_lossy();
            key == "HSA_OVERRIDE_GFX_VERSION" || key.starts_with("HSA_OVERRIDE_GFX_VERSION_")
        }) {
            return Err("HIP architecture overrides are incompatible with native execution".into());
        }
        let watch = Watch::new()?;
        let _guard = watch.arm();
        if watch::cancelled() {
            return Err("HIP open cancelled".into());
        }
        let api = Api::new()?;
        let mut props = Properties {
            before: [0; 1160],
            arch: [0; 256],
            after: [0; 56],
        };
        // SAFETY: R0600 has a fixed-size, aligned, versioned output buffer.
        unsafe {
            api.check("initialize", (api.init)(0))?;
            api.check("select", (api.set)(ordinal))?;
            api.check("device properties", (api.properties)(&mut props, ordinal))?;
        }
        let (target, source) = find_image(images, &props.arch)?;
        let (arch, wave) = (target.name, i32::from(target.wave()));
        let major = match target.isa {
            Isa::Wmma3 => 11,
            Isa::Wmma4 => 12,
            Isa::Dot32 => 10,
            Isa::Dot64 | Isa::Mfma16 | Isa::Mfma32 => 9,
        };
        let (mut total, mut free, mut version) = (0, 0, 0);
        let mut product = [0u8; 256];
        let mut host = Self {
            api,
            ordinal,
            arch: target,
            name: String::new(),
            module: null_mut(),
            queue: Queue::new(ordinal, null_mut()),
            side: null_mut(),
            marks: VecDeque::new(),
            marked: 0,
            ahead: VecDeque::new(),
            turned: None,
            apart: Cell::new(false),
            watch,
            threads: 0,
            groups: 0,
            limit: 0,
            allocations: vec![],
            peer_access: BTreeMap::new(),
            verifier: verify::Verifier::default(),
            shared: Vec::new(),
            bounce: bounce::Bounce::new()?,
            blocks: Vec::new(),
            kernels: BTreeMap::new(),
            image: vec![0u64; source.len().div_ceil(8)],
        };
        let a = &host.api;
        // SAFETY: all ABI signatures correspond to HIP 7.1. The source is
        // trusted generated code. Its aligned copy outlives the module.
        unsafe {
            a.check(
                "device",
                (a.name)(product.as_mut_ptr().cast(), 256, ordinal),
            )?;
            a.check("runtime", (a.version)(&mut version))?;
            a.check("memory", (a.memory)(&mut free, &mut total))?;
            if free <= RESERVE {
                return Err("insufficient HIP free memory".into());
            }
            host.limit = total.saturating_sub(RESERVE);
            let query = |which: i32| -> Result<i32> {
                let mut val = 0;
                a.check("device attribute", (a.attribute)(&mut val, which, ordinal))?;
                Ok(val)
            };
            // hipDeviceAttributeComputeCapabilityMajor, WarpSize,
            // MaxBlockDimX, MaxThreadsPerBlock and MaxGridDimX.
            if query(23)? != major || query(87)? != wave {
                return Err(format!("HIP device does not match {arch} wave{wave}"));
            }
            // OpenCL code objects are built for flat workgroups up to 256.
            host.threads = query(26)?.min(query(56)?).clamp(0, 256) as u32;
            host.groups = query(29)?.max(0) as u32;
            host.name = CStr::from_bytes_until_nul(&product)
                .map_err(|_| "invalid HIP GPU name")?
                .to_string_lossy()
                .into_owned();
            source
                .as_ptr()
                .copy_to_nonoverlapping(host.image.as_mut_ptr().cast(), source.len());
            a.check(
                "load code object",
                (a.load)(&mut host.module, host.image.as_ptr().cast()),
            )?;
            let mut stream = null_mut();
            a.check("open nonblocking stream", (a.create)(&mut stream, 1))?;
            if stream.is_null() {
                return Err("HIP returned the default stream".into());
            }
            host.queue = Queue::new(ordinal, stream);
        }
        // Fail before weight allocation for stale images, even if HIP
        // deferred symbol resolution until the first function lookup.
        host.entry("quant_project")?;
        if target.has_matrix() {
            host.entry("matrix_group")?;
            host.entry("matrix_project")?;
        }
        eprintln!(
            "HIP {version} device={ordinal} {} target={arch} wave={wave} available_bytes={free}",
            host.name
        );
        Ok(host)
    }
    fn drain(&self) -> Result<()> {
        self.join_side()?;
        let api = &self.api;
        let mut current = None;
        self.queue.drain(
            self.watch.timeout,
            |q| {
                // SAFETY: all handles belong to live HIP hosts on this thread.
                // The poll is nonblocking. Only hipErrorNotReady is retryable.
                unsafe {
                    if current != Some(q.ordinal) {
                        api.check("select for drain", (api.set)(q.ordinal))?;
                        current = Some(q.ordinal);
                    }
                    fence::query_status(q.ordinal, (api.query)(q.stream))
                }
            },
            watch::cancelled,
        )?;
        // Synchronous host copies and frees require this owner's device.
        if current != Some(self.ordinal) {
            api.check("restore after peer drain", unsafe {
                (api.set)(self.ordinal)
            })?;
        }
        Ok(())
    }

    fn release(&mut self) -> Result<()> {
        if self.queue.stream.is_null() {
            self.api
                .check("cleanup select", unsafe { (self.api.set)(self.ordinal) })?;
        } else {
            self.drain()?;
        }
        // SAFETY: all outstanding stream uses of these allocations are
        // confirmed complete. Errors stop cleanup, never trigger a retry.
        unsafe {
            for (id, ptr) in self.allocations.drain(..).enumerate() {
                if !self.shared.iter().any(|s| s.id == id) {
                    self.api.check("free", (self.api.free)(ptr))?;
                }
            }
            while let Some(shared) = self.shared.pop() {
                if let Some(ptr) = Rc::into_inner(shared.memory) {
                    if shared.lent {
                        self.api.check("free lent weights", (self.api.free)(ptr))?;
                    } else {
                        self.api
                            .check("free shared host memory", (self.api.host_free)(ptr))?;
                    }
                }
            }
            for Block { at, beside } in self.blocks.drain(..) {
                let Some(card) = beside else {
                    self.api
                        .check("free weight store", (self.api.host_free)(at))?;
                    continue;
                };
                if card.broken() {
                    return Err(format!("weights stay on failed device {}", card.ordinal));
                }
                self.api.check("select", (self.api.set)(card.ordinal))?;
                self.api
                    .check("free weights on a card", (self.api.free)(at))?;
                self.api.check("select", (self.api.set)(self.ordinal))?;
            }
            if !self.bounce.memory.is_null() {
                self.api.check(
                    "free locked host memory",
                    (self.api.host_free)(self.bounce.memory),
                )?;
            }
            if !self.verifier.status.is_null() {
                self.api
                    .check("free peer status", (self.api.free)(self.verifier.status))?;
            }
            if !self.module.is_null() {
                self.api.check("unload", (self.api.unload)(self.module))?;
            }
            // The drain above covers loads on the side stream. Other copies
            // there block the host. So it is idle.
            for event in self
                .marks
                .drain(..)
                .chain(self.ahead.drain(..))
                .chain(self.turned.take())
            {
                self.api
                    .check("destroy mark", (self.api.destroy_event)(event))?;
            }
            if !self.side.is_null() {
                self.api
                    .check("destroy side stream", (self.api.destroy)(self.side))?;
            }
            if !self.queue.stream.is_null() {
                self.queue.close();
                self.api
                    .check("destroy stream", (self.api.destroy)(self.queue.stream))?;
            }
        }
        Ok(())
    }

    fn select(&self) -> Result<()> {
        self.queue.ready()?;
        // SAFETY: HIP device selection is per thread. The caller may have
        // issued commands to another owner since the previous submission.
        self.api
            .check("select", unsafe { (self.api.set)(self.ordinal) })
    }
    // Access is directional. The copy runs on this device's stream, so
    // this device must be able to read the producer's hipMalloc memory.
    fn allow_peer(&mut self, source: i32) -> Result<bool> {
        if self.ordinal == source {
            return Ok(false);
        }
        if let Some(&enabled) = self.peer_access.get(&source) {
            return Ok(enabled);
        }
        self.select()?;
        let mut access = 0;
        let api = &self.api;
        // SAFETY: both ordinals identify open devices from this HIP runtime.
        api.check("peer query", unsafe {
            (api.can_peer)(&mut access, self.ordinal, source)
        })?;
        // SAFETY: this thread selected the accessing device above. HIP
        // enables access for the entire primary context. Never revoke an
        // existing mapping owned by another queue.
        let enabled = enable_access(access, || unsafe { (api.enable_peer)(source, 0) })?;
        self.peer_access.insert(source, enabled);
        Ok(enabled)
    }
    /// Queue a copy between this card and a block on another one. From here
    /// until the next drain the two fail together, and neither frees memory
    /// while the other may still copy.
    fn copy_cards(
        &mut self,
        card: &Rc<Queue>,
        (dst, to): (Ptr, i32),
        (src, from): (Ptr, i32),
        len: usize,
    ) -> Result<()> {
        if card.broken() {
            self.queue.reject();
            return Err(format!("device {} with kept weights failed", card.ordinal));
        }
        self.select()?;
        self.queue.link(card);
        // SAFETY: both ranges are checked. This stream orders the copy with
        // this device's launches. The other device never uses the block, and
        // it lives until `release` has drained both.
        let status = unsafe { (self.api.copy_peer)(dst, to, src, from, len, self.queue.stream) };
        self.api
            .check("copy weights between cards", status)
            .inspect_err(|_| self.queue.reject())
    }
    /// Zeroed, page-locked pages without an owner yet.
    fn host_memory(&self, bytes: usize) -> Result<Ptr> {
        self.select()?;
        let mut memory = null_mut();
        // SAFETY: valid output pointer. The new pages have no other user, so
        // the CPU can clear them before any device learns the address.
        unsafe {
            self.api.check(
                "allocate shared host memory",
                (self.api.host_alloc)(&mut memory, bytes, SHARED),
            )?;
            if memory.is_null() {
                return Err("HIP returned no shared host memory".into());
            }
            memory.cast::<u8>().write_bytes(0, bytes);
        }
        Ok(memory)
    }
    fn is_shared(&self, id: usize) -> bool {
        self.shared.iter().any(|s| s.id == id)
    }
    // Address of a shared buffer after every stream that can use it is idle.
    fn shared_at(&mut self, id: usize) -> Result<Option<Ptr>> {
        let Some(shared) = self.shared.iter().find(|s| s.id == id && !s.lent) else {
            return Ok(None);
        };
        // A drain forgets its links, and the peer can have launched since.
        // After the peer let go, its stream no longer exists.
        if Rc::strong_count(&shared.memory) > 1 && !Rc::ptr_eq(&shared.peer, &self.queue) {
            self.queue.link(&shared.peer);
        }
        let memory = *shared.memory;
        self.finish()?;
        Ok(Some(memory))
    }
    fn wait_for(&self, producer: &Self) -> Result<()> {
        producer.signal(|event| self.await_event(event))
    }
    fn await_event(&self, event: Ptr) -> Result<()> {
        self.select()?;
        // SAFETY: the caller recorded this live event on another stream.
        self.api.check("wait peer event", unsafe {
            (self.api.wait_event)(self.queue.stream, event, 0)
        })
    }
    // Record everything submitted so far, then let `consume` queue waits.
    fn signal(&self, consume: impl FnOnce(Ptr) -> Result<()>) -> Result<()> {
        // hipEventReleaseToSystem | hipEventDisableTiming. A device-only
        // fence is insufficient for visibility on the other GPU.
        const FLAGS: u32 = 0x8000_0002;
        self.select()?;
        let api = &self.api;
        let mut event = null_mut();
        // SAFETY: a new event per dependency avoids re-recording a pending
        // event. HIP defers destruction of in-flight events. Once enqueued,
        // the stream wait retains its dependency independently of the handle.
        unsafe {
            api.check("create peer event", (api.create_event)(&mut event, FLAGS))?;
            let queued = (|| {
                api.check(
                    "record peer event",
                    (api.record_event)(event, self.queue.stream),
                )?;
                consume(event)
            })();
            self.select()?;
            let released = api.check("destroy peer event", (api.destroy_event)(event));
            queued.and(released)
        }
    }
    fn entry(&mut self, name: &str) -> Result<Ptr> {
        if let Some(&f) = self.kernels.get(name) {
            return Ok(f);
        }
        let symbol = CString::new(name).map_err(|_| "invalid HIP entry")?;
        let mut ptr = null_mut();
        // SAFETY: live loaded module and NUL-terminated symbol.
        self.api.check("resolve", unsafe {
            (self.api.function)(&mut ptr, self.module, symbol.as_ptr())
        })?;
        if ptr.is_null() {
            return Err("missing HIP kernel".into());
        }
        self.kernels.insert(name.to_string(), ptr);
        Ok(ptr)
    }
}

impl Driver for Host {
    fn peer_copy(&mut self, src: &mut dyn Driver, copy: PeerCopy) -> Result<bool> {
        let Some(src) = (src as &mut dyn std::any::Any).downcast_mut::<Self>() else {
            return Ok(false);
        };
        let _guard = self.watch.arm();
        self.queue.ready()?;
        src.queue.ready()?;
        if self.is_shared(copy.dst) || src.is_shared(copy.src) || !self.allow_peer(src.ordinal)? {
            return Ok(false);
        }
        let check = self.prepare_check(copy.src_at.len())?;
        self.queue.link(&src.queue);
        let submitted = (|| {
            self.wait_for(src)?;
            // SAFETY: the source fence selected this device. The checked
            // regions are retained by the group through both completions.
            self.api.check("peer copy", unsafe {
                (self.api.copy_peer)(
                    self.allocations[copy.dst].wrapping_byte_add(copy.dst_at.start),
                    self.ordinal,
                    src.allocations[copy.src].wrapping_byte_add(copy.src_at.start),
                    src.ordinal,
                    copy.src_at.len(),
                    self.queue.stream,
                )
            })?;
            self.compare_peer(src, &copy, &check)?;
            src.wait_for(self)
        })();
        if let Err(error) = submitted {
            self.queue.reject();
            return match self.drain() {
                Ok(()) => Err(error),
                Err(cleanup) => Err(format!("{error}; peer drain failed: {cleanup}")),
            };
        }
        // Neither endpoint can consume or overwrite the copied range
        // until verification has completed. An error poisons both devices.
        self.finish()?;
        self.read_check(check)?;
        Ok(true)
    }
    fn host_buffer(&mut self, bytes: usize) -> Result<bool> {
        let _guard = self.watch.arm();
        self.queue.ready()?;
        let memory = Rc::new(self.host_memory(bytes)?);
        self.shared.push(Shared {
            id: self.allocations.len(),
            memory: Rc::clone(&memory),
            peer: Rc::clone(&self.queue),
            lent: false,
        });
        self.allocations.push(*memory);
        Ok(true)
    }
    fn lend(&mut self, id: usize, other: &mut dyn Driver) -> Result<bool> {
        let Some(other) = (other as &mut dyn std::any::Any).downcast_mut::<Self>() else {
            return Ok(false);
        };
        if self.ordinal != other.ordinal || Rc::ptr_eq(&self.queue, &other.queue) {
            return Ok(false);
        }
        let _guard = self.watch.arm();
        other.queue.ready()?;
        // The upload may still unpack on this queue. Nobody writes later.
        self.finish()?;
        let memory = match self.shared.iter().find(|s| s.id == id) {
            Some(s) if s.lent => Rc::clone(&s.memory),
            Some(_) => return Ok(false),
            None => {
                let memory = Rc::new(self.allocations[id]);
                self.shared.push(Shared {
                    id,
                    memory: Rc::clone(&memory),
                    peer: Rc::clone(&other.queue),
                    lent: true,
                });
                memory
            }
        };
        other.shared.push(Shared {
            id: other.allocations.len(),
            memory: Rc::clone(&memory),
            peer: Rc::clone(&self.queue),
            lent: true,
        });
        other.allocations.push(*memory);
        Ok(true)
    }
    fn shared_host(&mut self, other: &mut dyn Driver, bytes: usize) -> Result<bool> {
        let Some(other) = (other as &mut dyn std::any::Any).downcast_mut::<Self>() else {
            return Ok(false);
        };
        if self.ordinal == other.ordinal {
            return Ok(false);
        }
        let _guard = self.watch.arm();
        other.queue.ready()?;
        let memory = Rc::new(self.host_memory(bytes)?);
        let queues = [Rc::clone(&other.queue), Rc::clone(&self.queue)];
        for (host, peer) in [self, other].into_iter().zip(queues) {
            host.shared.push(Shared {
                id: host.allocations.len(),
                memory: Rc::clone(&memory),
                peer,
                lent: false,
            });
            host.allocations.push(*memory);
        }
        Ok(true)
    }
    fn exchange_fence(&mut self, other: &mut dyn Driver) -> Result<bool> {
        let Some(other) = (other as &mut dyn std::any::Any).downcast_mut::<Self>() else {
            return Ok(false);
        };
        if self.ordinal == other.ordinal {
            return Ok(false);
        }
        let _guard = self.watch.arm();
        self.queue.ready()?;
        other.queue.ready()?;
        self.queue.link(&other.queue);
        // Record on both streams before either waits. In the other order one
        // stream would also wait for the other's wait.
        let submitted = self.signal(|here| {
            other.signal(|there| {
                self.await_event(there)?;
                other.await_event(here)
            })
        });
        if let Err(error) = submitted {
            self.queue.reject();
            return match self.drain() {
                Ok(()) => Err(error),
                Err(cleanup) => Err(format!("{error}; fence drain failed: {cleanup}")),
            };
        }
        Ok(true)
    }
    fn architecture(&self) -> Option<&'static str> {
        Some(self.arch.name)
    }
    fn matrix_info(&self) -> Option<(&'static str, u32, u32)> {
        matrix_geometry(self.arch).filter(|&(_, _, threads)| threads <= self.threads)
    }
    fn name(&self) -> &str {
        &self.name
    }
    fn pci(&self) -> Option<String> {
        let _guard = self.watch.arm();
        self.queue.ready().ok()?;
        let mut name = [0u8; 32];
        // SAFETY: the output buffer has room for a terminated PCI domain,
        // bus, device and function. The ordinal is the selected HIP GPU.
        self.api
            .check("PCI location", unsafe {
                (self.api.location)(name.as_mut_ptr().cast(), name.len() as i32, self.ordinal)
            })
            .ok()?;
        let value = CStr::from_bytes_until_nul(&name).ok()?.to_str().ok()?;
        (!value.is_empty()).then(|| value.to_ascii_lowercase())
    }
    fn max_allocation(&self) -> usize {
        self.limit
    }
    fn free_bytes(&self) -> Option<u64> {
        let _guard = self.watch.arm();
        self.select().ok()?;
        let (mut free, mut total) = (0, 0);
        // SAFETY: both output pointers address size_t values.
        self.api
            .check("memory", unsafe {
                (self.api.memory)(&mut free, &mut total)
            })
            .ok()?;
        Some(free as u64)
    }
    fn allocate(&mut self, bytes: usize, clear: bool) -> Result<()> {
        let _guard = self.watch.arm();
        self.select()?;
        let free = self.free_bytes().ok_or("no HIP memory report")?;
        if bytes.saturating_add(RESERVE) > free as usize || bytes > self.limit {
            return Err("HIP allocation exceeds free memory with reserve".into());
        }
        let mut ptr = null_mut();
        // SAFETY: track each successful allocation before enqueueing
        // initialization on the same stream used by subsequent kernels.
        unsafe {
            self.api
                .check("allocate", (self.api.alloc)(&mut ptr, bytes))?;
            self.allocations.push(ptr);
            if !clear {
                return Ok(());
            }
            self.api
                .check("clear", (self.api.clear)(ptr, 0, bytes, self.queue.stream))
        }
    }
    fn write(&mut self, id: usize, region: Range<usize>, data: &[u8]) -> Result<()> {
        let _guard = self.watch.arm();
        if self.shared.iter().any(|s| s.id == id && s.lent) {
            return Err("lent weights cannot change".into());
        }
        if let Some(memory) = self.shared_at(id)? {
            // SAFETY: checked region of live host memory, all users idle.
            unsafe {
                let at = memory.cast::<u8>().add(region.start);
                at.copy_from_nonoverlapping(data.as_ptr(), data.len());
            }
            return Ok(());
        }
        self.finish()?;
        self.upload(self.allocations[id].wrapping_byte_add(region.start), data)
    }
    fn read(&mut self, id: usize, region: Range<usize>, dst: &mut [u8]) -> Result<()> {
        let _guard = self.watch.arm();
        if let Some(memory) = self.shared_at(id)? {
            // SAFETY: checked region of live host memory, all users idle.
            unsafe {
                let at = memory.cast::<u8>().add(region.start);
                at.copy_to_nonoverlapping(dst.as_mut_ptr(), dst.len());
            }
            return Ok(());
        }
        self.finish()?;
        self.readback(self.allocations[id].wrapping_byte_add(region.start), dst)
    }
    fn enqueue(&mut self, call: Launch<'_>) -> Result<()> {
        self.start(call, false)
    }
    fn enqueue_beside(&mut self, call: Launch<'_>) -> Result<()> {
        self.start(call, true)
    }
    fn store(&mut self, bytes: usize) -> Result<bool> {
        let _guard = self.watch.arm();
        self.select()?;
        let mut memory = null_mut();
        // SAFETY: a valid output pointer. Only copies use the memory, so it
        // needs no particular coherence.
        let status = unsafe { (self.api.host_alloc)(&mut memory, bytes, 0) };
        // hipErrorOutOfMemory and hipErrorOperatingSystem.
        if matches!(status, 2 | 304) || status == 0 && memory.is_null() {
            return Ok(false);
        }
        self.api.check("allocate weight store", status)?;
        self.blocks.push(Block {
            at: memory,
            beside: None,
        });
        Ok(true)
    }
    fn store_beside(&mut self, other: &mut dyn Driver, bytes: usize) -> Result<bool> {
        let Some(other) = (other as &mut dyn std::any::Any).downcast_mut::<Self>() else {
            return Ok(false);
        };
        let _guard = self.watch.arm();
        self.queue.ready()?;
        other.select()?;
        let free = other.free_bytes().ok_or("no HIP memory report")?;
        if bytes.saturating_add(RESERVE) > free as usize
            || bytes > other.limit
            || !self.allow_peer(other.ordinal)?
        {
            return Ok(false);
        }
        other.select()?;
        let mut memory = null_mut();
        // SAFETY: a valid output pointer. `other` is the selected device.
        let status = unsafe { (self.api.alloc)(&mut memory, bytes) };
        if status == 2 || status == 0 && memory.is_null() {
            return Ok(false);
        }
        self.api.check("allocate weights on a card", status)?;
        self.blocks.push(Block {
            at: memory,
            beside: Some(Rc::clone(&other.queue)),
        });
        Ok(true)
    }
    fn store_save(
        &mut self,
        id: usize,
        region: Range<usize>,
        block: usize,
        at: usize,
    ) -> Result<()> {
        let _guard = self.watch.arm();
        if self.is_shared(id) {
            return Err("shared memory cannot enter the weight store".into());
        }
        self.finish()?;
        let from = self.allocations[id].wrapping_byte_add(region.start);
        let Block { at: to, beside } = &self.blocks[block];
        let to = to.wrapping_byte_add(at);
        if let Some(card) = beside.clone() {
            self.copy_cards(
                &card,
                (to, card.ordinal),
                (from, self.ordinal),
                region.len(),
            )?;
            return self.finish();
        }
        // SAFETY: both ranges are checked and idle. The copy blocks.
        self.api.check("keep weights", unsafe {
            (self.api.copy)(to, from, region.len(), 2)
        })
    }
    fn store_load(
        &mut self,
        id: usize,
        region: Range<usize>,
        block: usize,
        at: usize,
    ) -> Result<()> {
        let _guard = self.watch.arm();
        if self.is_shared(id) {
            return Err("lent weights cannot change".into());
        }
        let to = self.allocations[id].wrapping_byte_add(region.start);
        let Block { at: from, beside } = &self.blocks[block];
        let from = from.wrapping_byte_add(at);
        if let Some(card) = beside.clone() {
            return self.copy_cards(
                &card,
                (to, self.ordinal),
                (from, card.ordinal),
                region.len(),
            );
        }
        self.select()?;
        // SAFETY: both ranges are checked. The stream orders the copy with
        // this device's launches. Blocks only change in `store_save`, after
        // the stream is idle, and live until `release` has drained it.
        self.api.check("load kept weights", unsafe {
            (self.api.copy_async)(to, from, region.len(), 1, self.queue.stream)
        })
    }
    fn loads_ahead(&self) -> bool {
        true
    }
    fn store_ahead(
        &mut self,
        id: usize,
        region: Range<usize>,
        block: usize,
        at: usize,
    ) -> Result<()> {
        let _guard = self.watch.arm();
        let Block { at: from, beside } = &self.blocks[block];
        if beside.is_some() || self.is_shared(id) {
            return Err("only system memory loads ahead into own weights".into());
        }
        let from = from.wrapping_byte_add(at);
        let to = self.allocations[id].wrapping_byte_add(region.start);
        self.queue.ready()?;
        self.select()?;
        self.open_side()?;
        self.apart.set(true);
        // SAFETY: both ranges are checked and live until `release`, which
        // waits for this stream too. The caller keeps launches off the
        // region, and blocks only change after a drain.
        self.api.check("load weights ahead", unsafe {
            (self.api.copy_async)(to, from, region.len(), 1, self.side)
        })?;
        let event = self.record(self.side)?;
        self.ahead.push_back(event);
        Ok(())
    }
    fn ahead_turn(&mut self) -> Result<()> {
        let _guard = self.watch.arm();
        self.queue.ready()?;
        self.select()?;
        self.open_side()?;
        let loads = self.record(self.side)?;
        // A turn without a join before it covers the loads of both.
        if let Some(event) = self.turned.replace(loads) {
            self.forget(event)?;
        }
        let launches = self.record(self.queue.stream)?;
        self.follow(self.side, launches)
    }
    fn ahead_join(&mut self) -> Result<()> {
        let Some(loads) = self.turned.take() else {
            return Ok(());
        };
        let _guard = self.watch.arm();
        self.queue.ready()?;
        self.select()?;
        self.follow(self.queue.stream, loads)
    }
    fn ahead_left(&mut self) -> Result<usize> {
        let _guard = self.watch.arm();
        self.queue.ready()?;
        self.select()?;
        while let Some(&event) = self.ahead.front() {
            // SAFETY: a live, recorded event. The query never waits.
            let status = unsafe { (self.api.query_event)(event) };
            if !fence::query_status(self.ordinal, status)
                .inspect_err(|_| self.queue.quarantine())?
            {
                break;
            }
            self.ahead.pop_front();
            self.forget(event)?;
        }
        Ok(self.ahead.len())
    }
    fn copy_within(
        &mut self,
        (from, source): (usize, Range<usize>),
        (to, target): (usize, Range<usize>),
    ) -> Result<()> {
        let _guard = self.watch.arm();
        if self.is_shared(to) {
            return Err("lent weights cannot change".into());
        }
        self.queue.ready()?;
        self.select()?;
        // SAFETY: both ranges are checked and do not overlap. The stream
        // orders the copy with this device's launches.
        self.api.check("copy weights", unsafe {
            (self.api.copy_async)(
                self.allocations[to].wrapping_byte_add(target.start),
                self.allocations[from].wrapping_byte_add(source.start),
                source.len(),
                3,
                self.queue.stream,
            )
        })
    }
    fn transfers_beside(&self) -> bool {
        true
    }
    fn mark(&mut self) -> Result<u64> {
        let _guard = self.watch.arm();
        self.select()?;
        let event = self.record(self.queue.stream)?;
        self.marks.push_back(event);
        self.marked += 1;
        Ok(self.marked)
    }
    fn reach(&mut self, mark: u64) -> Result<()> {
        if mark > self.marked {
            return Err("unknown HIP mark".into());
        }
        if !self.queue.alone() {
            // A peer may still read this device's buffers.
            return self.finish();
        }
        let _guard = self.watch.arm();
        // Marks complete in order, so drop every one up to this.
        while self.marked - (self.marks.len() as u64) < mark {
            self.select()?;
            let event = self.marks[0];
            self.queue.drain(
                self.watch.timeout,
                |q| {
                    // SAFETY: a live event, recorded on this device's stream.
                    fence::query_status(q.ordinal, unsafe { (self.api.query_event)(event) })
                },
                watch::cancelled,
            )?;
            self.marks.pop_front();
            // SAFETY: a completed event with no other user.
            self.api
                .check("destroy mark", unsafe { (self.api.destroy_event)(event) })?;
        }
        self.queue.ready()
    }
    fn write_beside(&mut self, id: usize, region: Range<usize>, data: &[u8]) -> Result<()> {
        let _guard = self.watch.arm();
        self.select()?;
        self.copy_beside(
            self.allocations[id].wrapping_byte_add(region.start),
            data.as_ptr().cast(),
            data.len(),
            1,
        )?;
        // The copy is complete. The wait makes later launches drop what
        // the card's caches may still hold of the region.
        let event = self.record(self.side)?;
        // SAFETY: both streams belong to this device. HIP keeps an event
        // that is still in use after its handle is destroyed.
        unsafe {
            let waits = self.api.check(
                "wait for upload",
                (self.api.wait_event)(self.queue.stream, event, 0),
            );
            waits.and(
                self.api
                    .check("destroy upload event", (self.api.destroy_event)(event)),
            )
        }
    }
    fn read_beside(&mut self, id: usize, region: Range<usize>, dst: &mut [u8]) -> Result<()> {
        let _guard = self.watch.arm();
        self.select()?;
        self.copy_beside(
            dst.as_mut_ptr().cast(),
            self.allocations[id].wrapping_byte_add(region.start),
            dst.len(),
            2,
        )
    }
    fn flush(&mut self) -> Result<()> {
        self.queue.ready()
    }

    fn finish(&mut self) -> Result<()> {
        let _guard = self.watch.arm();
        self.drain()?;
        self.queue.ready()
    }
    fn idle(&mut self) -> Result<bool> {
        if !self.queue.alone() {
            // A peer may still read this device's buffers.
            return self.finish().map(|()| true);
        }
        self.queue.ready()?;
        let _guard = self.watch.arm();
        self.join_side()?;
        self.select()?;
        // SAFETY: a live stream of the selected device. The query never waits.
        let status = unsafe { (self.api.query)(self.queue.stream) };
        fence::query_status(self.ordinal, status).inspect_err(|_| self.queue.quarantine())
    }
}

impl Host {
    /// hipEventReleaseToSystem | hipEventDisableTiming, as in `wait_for`:
    /// the other engine reads memory, not the shader caches.
    fn record(&self, stream: Ptr) -> Result<Ptr> {
        let mut event = null_mut();
        // SAFETY: a new event per use, and a live stream of this device.
        unsafe {
            self.api.check(
                "create event",
                (self.api.create_event)(&mut event, 0x8000_0002),
            )?;
            let recorded = self
                .api
                .check("record event", (self.api.record_event)(event, stream));
            if let Err(error) = recorded {
                let _ = (self.api.destroy_event)(event);
                return Err(error);
            }
        }
        Ok(event)
    }

    fn open_side(&mut self) -> Result<()> {
        if self.side.is_null() {
            // SAFETY: a new stream of the selected device.
            self.api.check("open side stream", unsafe {
                (self.api.create)(&mut self.side, 1)
            })?;
        }
        Ok(())
    }
    fn forget(&self, event: Ptr) -> Result<()> {
        // SAFETY: an event of this device that only the caller knew. HIP
        // keeps one that is still in use after its handle is destroyed.
        self.api
            .check("destroy event", unsafe { (self.api.destroy_event)(event) })
    }
    /// Later work of `stream` waits for the event, which is used up.
    fn follow(&self, stream: Ptr, event: Ptr) -> Result<()> {
        // SAFETY: a live stream and a recorded event of this device.
        let waits = self.api.check("wait between streams", unsafe {
            (self.api.wait_event)(stream, event, 0)
        });
        waits.and(self.forget(event))
    }
    /// The launches' stream is complete only after all loads beside it.
    fn join_side(&self) -> Result<()> {
        if self.apart.get() {
            self.select()?;
            self.follow(self.queue.stream, self.record(self.side)?)?;
            self.apart.set(false);
        }
        Ok(())
    }

    /// A copy on a second stream that returns when it is complete.
    fn copy_beside(
        &mut self,
        dst: Ptr,
        src: *const c_void,
        bytes: usize,
        direction: i32,
    ) -> Result<()> {
        // SAFETY: the caller checked the device region and holds the host
        // slice. Nobody else uses the side stream, and it has no work left
        // when the call returns.
        self.open_side()?;
        unsafe {
            self.api.check(
                "copy beside launches",
                (self.api.copy_on)(dst, src, bytes, direction, self.side),
            )
        }
    }

    fn start(&mut self, call: Launch<'_>, beside: bool) -> Result<()> {
        let _guard = self.watch.arm();
        self.select()?;
        if call.name == verify::ENTRY {
            return Err("private HIP peer verification entry".into());
        }
        if (call.name == "matrix_project" && self.matrix_info().is_none_or(|m| call.threads != m.2))
            || (call.name == "matrix_group" && self.matrix_info().is_none())
        {
            return Err("wrong native AMD matrix geometry".into());
        }
        if call.threads > self.threads || call.groups > self.groups {
            return Err("HIP launch exceeds native geometry".into());
        }
        if call.params[WORDS - 1] != 0 {
            return Err("AMD parameter word 31 is reserved for launch width".into());
        }
        let f = self.entry(call.name)?;
        let mut args = Arguments {
            arena: self.allocations[call.arena],
            weights: self.allocations[call.weights],
            params: *call.params,
        };
        args.params[WORDS - 1] = call.threads;
        self.launch_native(f, args, call.groups, call.threads, beside)
    }

    fn launch_native(
        &self,
        f: Ptr,
        mut args: Arguments,
        groups: u32,
        threads: u32,
        beside: bool,
    ) -> Result<()> {
        let mut bytes = size_of_val(&args);
        let mut extra = [
            1usize as Ptr,
            from_mut(&mut args).cast(),
            2usize as Ptr,
            from_mut(&mut bytes).cast(),
            3usize as Ptr,
        ];
        // SAFETY: HIP snapshots the repr(C) argument buffer before returning.
        // Its two device pointers remain allocated through stream completion.
        // 1, 2, 3 are HIP's documented
        // BUFFER_POINTER, BUFFER_SIZE, END sentinels.
        if beside {
            // hipExtAnyOrderLaunch: this packet has no barrier bit, so it may
            // start before earlier ones finish. Every other packet has one
            // and waits for all. The extent is in threads, and the driver
            // has checked that it fits 32 bits.
            const ANY_ORDER: u32 = 1;
            // SAFETY: as for the ordinary launch below. Both events are absent.
            return unsafe {
                self.api.check(
                    "independent launch",
                    (self.api.launch_beside)(
                        f,
                        groups * threads,
                        1,
                        1,
                        threads,
                        1,
                        1,
                        0,
                        self.queue.stream,
                        null_mut(),
                        extra.as_mut_ptr(),
                        null_mut(),
                        null_mut(),
                        ANY_ORDER,
                    ),
                )
            };
        }
        // SAFETY: see above.
        unsafe {
            self.api.check(
                "launch",
                (self.api.launch)(
                    f,
                    groups,
                    1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    self.queue.stream,
                    null_mut(),
                    extra.as_mut_ptr(),
                ),
            )
        }
    }
}

#[cfg(test)]
fn test_image(machine: u8) -> [u8; 128] {
    let mut image = [0u8; 128];
    image[..9].copy_from_slice(b"\x7fELF\x02\x01\x01\x40\x03");
    image[16..20].copy_from_slice(&[3, 0, 0xe0, 0]);
    image[32] = 64;
    image[40] = 64;
    image[54..62].copy_from_slice(&[56, 0, 1, 0, 64, 0, 1, 0]);
    image[48] = machine;
    image
}

#[test]
fn exact_images_and_four_wave_matrix_geometry() {
    let images = TARGETS
        .iter()
        .map(|t| test_image(t.machine))
        .collect::<Vec<_>>();
    let images = images.iter().map(|i| i.as_slice()).collect::<Vec<_>>();
    for &t in TARGETS {
        let property = format!("{}:sramecc+:xnack-\0", t.name);
        let (arch, image) = find_image(&images, property.as_bytes()).unwrap();
        assert_eq!(arch, t);
        assert_eq!(image[48], t.machine);
        if t.name == "gfx906" || t.name.starts_with("gfx10") {
            assert_eq!(matrix_geometry(t), None);
            assert_eq!(t.wave(), if t.name == "gfx906" { 64 } else { 32 });
        } else {
            let (isa, columns, threads) = matrix_geometry(t).unwrap();
            assert_eq!(columns, 64);
            assert_eq!(threads, 4 * u32::from(t.wave()));
            assert_eq!(
                isa,
                if t.name.starts_with("gfx9") {
                    "amd-mfma-s8"
                } else {
                    "amd-wmma-s8"
                }
            );
        }
    }
}

#[test]
fn image_selection_rejects_ambiguous_or_incompatible_targets() {
    let rdna = test_image(0x4e);
    let cdna = test_image(0x4f);
    assert_eq!(find_image(&[&cdna, &rdna], b"gfx1201\0").unwrap().1, rdna);
    assert!(find_image(&[&rdna, &rdna], b"gfx1201\0").is_err());
    for input in [
        "gfx1201",
        "gfx1200\0",
        "gfx1201:xnack\0",
        "gfx1201:xnack+:xnack-\0",
        "gfx942\0",
        "gfx9500\0",
        "gfx950 \0",
    ] {
        assert!(find_image(&[&rdna, &cdna], input.as_bytes()).is_err());
    }
}

#[test]
fn target_image_rejects_truncation_or_another_machine() {
    let mut image = test_image(0);
    assert!(target(&image).is_err());
    image[48] = 0x4e;
    assert_eq!(target(&image).unwrap().name, "gfx1201");
    image[48] = 0x4f;
    assert_eq!(target(&image).unwrap().name, "gfx950");
    assert!(target(&image[..127]).is_err());
    image[8] = 2;
    assert!(target(&image).is_err());
    image[8] = 3;
    image[32..40].fill(0xff);
    assert!(target(&image).is_err());
}
