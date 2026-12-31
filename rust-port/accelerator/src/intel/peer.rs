//! The two Intel owners have independent OpenCL contexts. Use a pair of
//! dedicated Level Zero device allocations as bounded transfer buffers.
//! Import each only on its own GPU. The cross-card command is an explicit
//! Level Zero peer copy, never an OpenCL migration or host-buffer copy.
use super::{has, status, Api, Device, Driver, Host, Object, Result, H};
use crate::PeerCopy;
use libloading::Library;
use std::{
    ffi::{c_char, c_void},
    ptr::{from_mut, null, null_mut},
    sync::OnceLock,
};

// Reserved once per directed link. Chunk large prefill transfers without
// duplicating arenas, coalescing unrelated allocations or rounding bytes.
const CAPACITY: usize = 4 << 20;
#[cfg(target_os = "linux")]
const HANDLE: (u32, u32, u32, &str) = (2, 0x1a, 0x2067, "cl_khr_external_memory_dma_buf");
#[cfg(windows)]
const HANDLE: (u32, u32, u32, &str) = (4, 0x23, 0x2061, "cl_khr_external_memory_win32");

// ze_api.h chained structures. Fields after the leading stype, pNext are
// the exact C payload for the requested descriptor.
#[repr(C)]
#[derive(Clone, Copy)]
struct Desc<T> {
    stype: u32,
    next: H,
    value: T,
}
fn desc<T>(stype: u32, value: T) -> Desc<T> {
    Desc {
        stype,
        next: null_mut(),
        value,
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Group {
    flags: u32,
    max_fill: usize,
    queues: u32,
}
#[repr(C)]
struct Allocation {
    kind: u32,
    id: u64,
    page_size: u64,
}
#[repr(C)]
struct Export {
    flags: u32,
    #[cfg(target_os = "linux")]
    fd: i32,
    #[cfg(windows)]
    handle: H,
}
const _: () = {
    assert!(size_of::<Desc<[u32; 8]>>() == 48); // ze_pci_ext_properties_t
    assert!(size_of::<Desc<Group>>() == 40);
    assert!(size_of::<Desc<[u32; 5]>>() == 40); // ze_command_queue_desc_t
    assert!(size_of::<Desc<Allocation>>() == 40);
    #[cfg(target_os = "linux")]
    assert!(size_of::<Desc<Export>>() == 24);
    #[cfg(windows)]
    assert!(size_of::<Desc<Export>>() == 32);
};

#[cfg(target_os = "linux")]
fn loader() -> Option<Library> {
    // SAFETY: same trusted system library paths as the OpenCL loader.
    unsafe { Library::new("libze_loader.so.1").ok() }
}
#[cfg(windows)]
fn loader() -> Option<Library> {
    use libloading::os::windows::{Library as WinLibrary, LOAD_LIBRARY_SEARCH_SYSTEM32};
    // SAFETY: restrict lookup to the system directory.
    unsafe { WinLibrary::load_with_flags("ze_loader.dll", LOAD_LIBRARY_SEARCH_SYSTEM32) }
        .ok()
        .map(Into::into)
}

type External = unsafe extern "system" fn(H, u32, *const H, u32, *const H, *mut H) -> i32;
macro_rules! interop {
    ($ze:ident, $cl:ident; $($library:ident => $name:ident($($ty:ty),*) -> $out:ty;)+) => {
        #[allow(non_snake_case)]
        struct Interop {
            $($name: unsafe extern "system" fn($($ty),*) -> $out,)+
            _module: Library,
        }
        impl Interop {
            fn load(api: &'static Api) -> Option<Self> {
                let $ze = loader()?;
                let $cl = &api._module;
                // SAFETY: Level Zero ze_api.h and OpenCL cl.h exports.
                // Both libraries stay loaded for the life of the process.
                unsafe {
                    let api = Self {
                        $($name: *$library.get(stringify!($name).as_bytes()).ok()?,)+
                        _module: $ze,
                    };
                    ((api.zeInit)(1) == 0).then_some(api) // GPU drivers only
                }
            }
        }
    };
}

interop! {
    ze, cl;
    ze => zeInit(u32) -> i32;
    ze => zeDriverGet(*mut u32,*mut H) -> i32;
    ze => zeDeviceGet(H,*mut u32,*mut H) -> i32;
    ze => zeDevicePciGetPropertiesExt(H,*mut Desc<[u32;8]>) -> i32;
    ze => zeDeviceCanAccessPeer(H,H,*mut u8) -> i32;
    ze => zeDeviceGetP2PProperties(H,H,*mut Desc<u32>) -> i32;
    ze => zeDeviceGetCommandQueueGroupProperties(H,*mut u32,*mut Desc<Group>) -> i32;
    ze => zeContextCreate(H,*const Desc<u32>,*mut H) -> i32;
    ze => zeContextDestroy(H) -> i32;
    ze => zeCommandListCreateImmediate(H,H,*const Desc<[u32;5]>,*mut H) -> i32;
    ze => zeCommandListDestroy(H) -> i32;
    ze => zeCommandListAppendMemoryCopy(H,H,*const c_void,usize,H,u32,*mut H) -> i32;
    ze => zeMemAllocDevice(H,*const Desc<[u32;2]>,usize,usize,H,*mut H) -> i32;
    ze => zeMemGetAllocProperties(H,*const c_void,*mut Desc<Allocation>,*mut H) -> i32;
    ze => zeMemFree(H,H) -> i32;
    cl => clGetExtensionFunctionAddressForPlatform(H,*const c_char) -> H;
    cl => clCreateBufferWithProperties(H,*const u64,u64,usize,H,*mut i32) -> H;
    cl => clEnqueueCopyBuffer(H,H,H,usize,usize,usize,u32,*const H,*mut H) -> i32;
    cl => clWaitForEvents(u32,*const H) -> i32;
    cl => clReleaseEvent(H) -> i32;
}

fn enumerate<T: Copy>(blank: T, get: impl Fn(*mut u32, *mut T) -> i32) -> Option<Vec<T>> {
    let mut count = 0;
    if get(&mut count, null_mut()) != 0 || !(1..=4096).contains(&count) {
        return None;
    }
    let mut handles = vec![blank; count as usize];
    (get(&mut count, handles.as_mut_ptr()) == 0 && count as usize == handles.len())
        .then_some(handles)
}

impl Interop {
    fn pair(&self, dst: &str, src: &str) -> Option<(H, H, H)> {
        if dst == src {
            return None;
        }
        // SAFETY: bounded arrays of opaque handles. Match exact PCI addresses
        // in one driver, never OpenCL and Level Zero enumeration indices.
        unsafe {
            let mut found = None;
            for driver in enumerate(null_mut(), |n, p| (self.zeDriverGet)(n, p))? {
                let (mut a, mut b) = (None, None);
                for d in enumerate(null_mut(), |n, p| (self.zeDeviceGet)(driver, n, p))? {
                    let mut pci = desc(0x10008, [u32::MAX; 8]);
                    if (self.zeDevicePciGetPropertiesExt)(d, &mut pci) != 0 {
                        continue;
                    }
                    let [domain, bus, dev, func, ..] = pci.value;
                    let address = format!("{domain:04x}:{bus:02x}:{dev:02x}.{func:x}");
                    if (address == dst && a.replace(d).is_some())
                        || (address == src && b.replace(d).is_some())
                    {
                        return None;
                    }
                }
                if let (Some(a), Some(b)) = (a, b) {
                    if found.replace((driver, a, b)).is_some() {
                        return None;
                    }
                }
            }
            let (_, a, b) = found?;
            let mut access = 0;
            let mut props = desc(0xb, 0);
            if (self.zeDeviceGetP2PProperties)(a, b, &mut props) != 0
                || props.value & 1 == 0
                || (self.zeDeviceCanAccessPeer)(a, b, &mut access) != 0
                || access != 1
            {
                return None;
            }
            found
        }
    }
    fn command(&self, context: H, device: H) -> Option<Object> {
        // SAFETY: groups are initialized with their structure tag. Select
        // an available copy engine, preferring dedicated to shared compute.
        unsafe {
            let groups = enumerate(desc(6, Group::default()), |n, p| {
                (self.zeDeviceGetCommandQueueGroupProperties)(device, n, p)
            })?;
            let (ordinal, _) = groups
                .iter()
                .enumerate()
                .filter(|(_, g)| g.value.queues != 0 && g.value.flags & 2 != 0)
                .min_by_key(|(_, g)| g.value.flags & 1)?;
            // ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS on this immediate list
            // only. The destination CL queue can run as soon as we return.
            let descriptor = desc(0xe, [ordinal as u32, 0, 0, 1, 0]);
            let mut list = null_mut();
            let rc = (self.zeCommandListCreateImmediate)(context, device, &descriptor, &mut list);
            Object::new(list, self.zeCommandListDestroy, rc, "Level Zero copy queue").ok()
        }
    }
}

struct ExternalOps {
    acquire: External,
    release: External,
}
impl ExternalOps {
    fn for_host(api: &Interop, host: &Host) -> Option<Self> {
        let d = Device(host.api, host.device);
        let ext = d.text(0x1030).ok()?;
        // CL_DEVICE_HOST_UNIFIED_MEMORY, CL_DEVICE_EXTERNAL_MEMORY_IMPORT_HANDLE_TYPES_KHR
        if d.u32(0x1035).ok()? != 0
            || !has(&ext, "cl_khr_external_memory")
            || !has(&ext, HANDLE.3)
            || !d
                .get(0x204f)
                .ok()?
                .chunks_exact(4)
                .any(|w| w == HANDLE.2.to_ne_bytes())
        {
            return None;
        }
        let platform = usize::from_ne_bytes(d.get(0x1031).ok()?.try_into().ok()?) as H;
        if platform.is_null() {
            return None;
        }
        // SAFETY: resolve the two advertised cl_khr_external_memory calls
        // using this device's platform and the exact Khronos ABI.
        unsafe {
            let resolve = |name| {
                let ptr = (api.clGetExtensionFunctionAddressForPlatform)(platform, name);
                (!ptr.is_null()).then(|| std::mem::transmute::<H, External>(ptr))
            };
            Some(Self {
                acquire: resolve(c"clEnqueueAcquireExternalMemObjectsKHR".as_ptr())?,
                release: resolve(c"clEnqueueReleaseExternalMemObjectsKHR".as_ptr())?,
            })
        }
    }
}

struct Memory {
    api: &'static Interop,
    context: H,
    ptr: H,
}
impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: Link drops imports before backing memory, then context.
        unsafe {
            (self.api.zeMemFree)(self.context, self.ptr);
        }
    }
}
struct Slot {
    ops: ExternalOps,
    import: Object,
    mem: Memory,
}
impl Slot {
    fn new(
        api: &'static Interop,
        context: H,
        device: H,
        host: &Host,
        ops: ExternalOps,
    ) -> Option<Self> {
        let mut export = desc(0x18, HANDLE.0);
        let mut alloc = desc(0x15, [0, 0]);
        alloc.next = from_mut(&mut export).cast();
        let mut ptr = null_mut();
        // SAFETY: both descriptor chains and all return slots live through
        // each call. No pointer into an existing arena or suballocation is
        // exported. The memory is owned until the import is released.
        unsafe {
            if (api.zeMemAllocDevice)(context, &alloc, CAPACITY, 0, device, &mut ptr) != 0
                || ptr.is_null()
            {
                return None;
            }
            let mem = Memory { api, context, ptr };
            let mut handle = desc(
                HANDLE.1,
                Export {
                    flags: HANDLE.0,
                    #[cfg(target_os = "linux")]
                    fd: -1,
                    #[cfg(windows)]
                    handle: null_mut(),
                },
            );
            let mut properties = desc(
                0x17,
                Allocation {
                    kind: 0,
                    id: 0,
                    page_size: 0,
                },
            );
            properties.next = from_mut(&mut handle).cast();
            let mut owner = null_mut();
            if (api.zeMemGetAllocProperties)(context, ptr, &mut properties, &mut owner) != 0 {
                return None;
            }
            if owner != device || properties.value.kind != 2 {
                return None;
            }
            let raw = handle.value.duplicate()?;
            let props = [u64::from(HANDLE.2), raw.value(), 0];
            let mut code = 0;
            let imported = (api.clCreateBufferWithProperties)(
                host.ctx.0,
                props.as_ptr(),
                1,
                CAPACITY,
                null_mut(),
                &mut code,
            );
            let import =
                Object::new(imported, host.api.clReleaseMemObject, code, "peer import").ok()?;
            // Khronos transfers FD ownership on success. Opaque NT handles
            // remain application owned and are closed after import.
            #[cfg(target_os = "linux")]
            std::mem::forget(raw);
            Some(Self { ops, import, mem })
        }
    }
    fn copy(&self, queue: H, local: H, at: usize, len: usize, upload: bool) -> Result<Object> {
        let external = self.import.0;
        let (from, to, read, write) = if upload {
            (local, external, at, 0)
        } else {
            (external, local, 0, at)
        };
        // SAFETY: the command queue and both buffers share one context.
        // The queue is in-order. Always attempt to release the acquired
        // object even if the local device-to-device copy failed to submit.
        unsafe {
            status(
                (self.ops.acquire)(queue, 1, &external, 0, null(), null_mut()),
                "acquire peer",
            )?;
            let code = (self.mem.api.clEnqueueCopyBuffer)(
                queue,
                from,
                to,
                read,
                write,
                len,
                0,
                null(),
                null_mut(),
            );
            let mut event = null_mut();
            let rc = (self.ops.release)(queue, 1, &external, 0, null(), &mut event);
            let release = Object::new(event, self.mem.api.clReleaseEvent, rc, "release peer")?;
            status(code, "copy peer slot")?;
            Ok(release)
        }
    }
}

#[cfg(target_os = "linux")]
type Owned = std::os::fd::OwnedFd;
#[cfg(windows)]
type Owned = std::os::windows::io::OwnedHandle;
struct OsHandle(Owned);
impl Export {
    unsafe fn duplicate(self) -> Option<OsHandle> {
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::BorrowedFd;
            if self.fd < 0 {
                return None;
            }
            // SAFETY: Level Zero owns this descriptor until the allocation
            // is freed. OpenCL consumes only a separately owned duplicate.
            let fd = unsafe { BorrowedFd::borrow_raw(self.fd) };
            fd.try_clone_to_owned().ok().map(OsHandle)
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::BorrowedHandle;
            if self.handle.is_null() || self.handle as isize == -1 {
                return None;
            }
            // SAFETY: opaque NT handle attached to the live ZE allocation.
            let handle = unsafe { BorrowedHandle::borrow_raw(self.handle) };
            handle.try_clone_to_owned().ok().map(OsHandle)
        }
    }
}
impl OsHandle {
    fn value(&self) -> u64 {
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            self.0.as_raw_fd() as u64
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            self.0.as_raw_handle() as u64
        }
    }
}

pub(super) struct Link {
    pub(super) source_ctx: H,
    pending: Option<Object>,
    sender: Slot,
    receiver: Slot,
    list: Object,
    _context: Object,
}
impl Link {
    pub(super) fn open(dst: &Host, src: &Host) -> Option<Self> {
        static API: OnceLock<Option<Interop>> = OnceLock::new();
        let api = API.get_or_init(|| Interop::load(dst.api)).as_ref()?;
        let receive = ExternalOps::for_host(api, dst)?;
        let send = ExternalOps::for_host(api, src)?;
        let (driver, a, b) = api.pair(&dst.pci()?, &src.pci()?)?;
        let mut ctx = null_mut();
        // SAFETY: both devices are in the same enumerated Level Zero driver.
        let rc = unsafe { (api.zeContextCreate)(driver, &desc(0xd, 0), &mut ctx) };
        let context = Object::new(ctx, api.zeContextDestroy, rc, "Level Zero context").ok()?;
        let list = api.command(ctx, a)?;
        let sender = Slot::new(api, ctx, b, src, send)?;
        let receiver = Slot::new(api, ctx, a, dst, receive)?;
        Some(Self {
            source_ctx: src.ctx.0,
            pending: None,
            sender,
            receiver,
            list,
            _context: context,
        })
    }
    pub(super) fn wait(&mut self) -> Result<()> {
        if let Some(event) = &self.pending {
            // SAFETY: this is the release event for the preceding import.
            status(
                unsafe { (self.receiver.mem.api.clWaitForEvents)(1, &event.0) },
                "peer completion",
            )?;
            self.pending = None;
        }
        Ok(())
    }
    pub(super) fn submit(
        &mut self,
        queue: H,
        dst: H,
        src: &mut Host,
        copy: PeerCopy,
    ) -> Result<()> {
        let api = self.receiver.mem.api;
        let input = src.allocations[copy.src].0;
        for (src_at, dst_at, len) in chunks(copy) {
            let result = self.sender.copy(src.queue.0, input, src_at, len, true);
            // Drain only this producer before Level Zero reads its slot.
            // Also drain a partially submitted acquire/copy/release on error.
            src.finish()?;
            result?;
            self.wait()?;
            // SAFETY: the destination device can directly read the producer.
            // Both allocations belong to one ZE context, are at least len
            // bytes long, and are currently released by OpenCL. Synchronous
            // immediate execution makes the result ready for the CL acquire.
            let code = unsafe {
                (api.zeCommandListAppendMemoryCopy)(
                    self.list.0,
                    self.receiver.mem.ptr,
                    self.sender.mem.ptr,
                    len,
                    null_mut(),
                    0,
                    null_mut(),
                )
            };
            if code != 0 {
                return Err(format!("Level Zero peer copy returned {code:#x}"));
            }
            self.pending = Some(self.receiver.copy(queue, dst, dst_at, len, false)?);
        }
        Ok(())
    }
}

fn chunks(copy: PeerCopy) -> impl Iterator<Item = (usize, usize, usize)> {
    (0..copy.src_at.len()).step_by(CAPACITY).map(move |offset| {
        (
            copy.src_at.start + offset,
            copy.dst_at.start + offset,
            (copy.src_at.len() - offset).min(CAPACITY),
        )
    })
}

#[test]
fn chunks_cover_original_source_and_destination_without_padding() {
    for bytes in [1, CAPACITY - 1, CAPACITY, CAPACITY + 1, CAPACITY * 5 + 17] {
        let start = (1usize << 32) + 13;
        let mut seen = 0;
        let copy = PeerCopy {
            dst: 1,
            dst_at: 3..3 + bytes,
            src: 0,
            src_at: start..start + bytes,
        };
        for (from, to, n) in chunks(copy) {
            assert_eq!((from, to), (start + seen, 3 + seen));
            assert!((1..=CAPACITY).contains(&n));
            seen += n;
        }
        assert_eq!(seen, bytes);
    }
}

#[test]
fn unstable_or_oversized_level_zero_enumeration_is_rejected() {
    for count in [0, 4097, u32::MAX] {
        assert!(enumerate(null_mut::<c_void>(), |n, p| {
            assert!(p.is_null());
            unsafe { *n = count };
            0
        })
        .is_none());
    }
    assert!(enumerate(null_mut::<c_void>(), |n, p| {
        unsafe { *n = if p.is_null() { 2 } else { 1 } };
        0
    })
    .is_none());
}

#[test]
fn importing_a_duplicate_never_closes_the_driver_handle() {
    let file = std::fs::File::open(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")).unwrap();
    let export = Export {
        flags: HANDLE.0,
        #[cfg(target_os = "linux")]
        fd: std::os::fd::AsRawFd::as_raw_fd(&file),
        #[cfg(windows)]
        handle: std::os::windows::io::AsRawHandle::as_raw_handle(&file),
    };
    // SAFETY: this file owns a live OS handle through the end of the test.
    let cloned = unsafe { export.duplicate() }.unwrap();
    drop(cloned);
    assert!(file.metadata().unwrap().is_file());
}
