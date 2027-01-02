//! Apple Silicon GPU command encoding. The system Objective-C runtime and
//! Metal framework are the only native interfaces. All Objective-C return
//! types here are for 64-bit Darwin. No CPU or discrete GPU substitution.
use super::apple_awake::{mode, Awake, Mode, System, TIMES};
use super::apple_memory;
use super::apple_passes::{full, passes};
use super::apple_queue::{Command, Line};
use super::{Driver, Launch, BYTES, WORDS};
use std::{
    collections::BTreeMap,
    ffi::{c_char, c_int, c_void, CStr, CString},
    ops::Range,
    ptr::null_mut,
    sync::{
        mpsc::{channel, Receiver, Sender},
        Arc, Mutex, MutexGuard, Weak,
    },
};

type Id = *mut c_void;
type Result<T> = std::result::Result<T, String>;
#[cfg(target_arch = "aarch64")]
type ObjcBool = bool;
#[cfg(not(target_arch = "aarch64"))]
type ObjcBool = i8;

#[cfg_attr(target_os = "macos", link(name = "CoreFoundation", kind = "framework"))]
extern "C" {
    fn CFRelease(object: Id);
}
#[cfg_attr(target_os = "macos", link(name = "IOKit", kind = "framework"))]
extern "C" {
    fn IOPSCopyPowerSourcesInfo() -> Id;
    // A CFString that the caller does not own, or null.
    fn IOPSGetProvidingPowerSourceType(info: Id) -> Id;
}
#[cfg_attr(target_os = "macos", link(name = "Metal", kind = "framework"))]
extern "C" {
    fn MTLCopyAllDevices() -> Id;
}
#[cfg(target_os = "macos")]
#[link(name = "Foundation", kind = "framework")]
extern "C" {}
#[cfg_attr(target_os = "macos", link(name = "objc"))]
#[cfg_attr(apple_emulated, link(name = "apple_emulated"))] // tests/apple
extern "C" {
    fn objc_getClass(s: *const c_char) -> Id;
    fn sel_registerName(s: *const c_char) -> Id;
    /// Its address is the class of a block on the stack.
    static _NSConcreteStackBlock: [*mut c_void; 32];
    fn objc_msgSend();
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Size(usize, usize, usize); // MTLSize

#[repr(C)]
struct Version(isize, isize, isize); // NSOperatingSystemVersion

const MATRIX_PROJECT: &str = "matrix_project";
type Matrix = (&'static str, u32, u32);

// objc_msgSend must be called with the *exact* fixed method signature,
// especially for the two MTLSize structs on arm64. All selectors are
// static. Each invocation below requires an unsafe block at the call site.
macro_rules! msg {
    ($object:expr, $selector:literal $(, $arg:expr => $ty:ty)* ; $ret:ty) => {{
        let method:unsafe extern "C" fn(Id,Id $(,$ty)*)->$ret=
            std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        method($object, sel_registerName(concat!($selector,"\0").as_ptr().cast()), $($arg,)*)
    }}
}

fn require(id: Id, what: &str) -> Result<Id> {
    if id.is_null() {
        Err(format!("Metal returned no {what}"))
    } else {
        Ok(id)
    }
}

struct Pool(Id);
impl Pool {
    fn new() -> Result<Self> {
        // SAFETY: Foundation is linked. This pool is drained on its creator thread.
        let obj = unsafe { msg!(objc_getClass(c"NSAutoreleasePool".as_ptr()),"new";Id) };
        Ok(Self(require(obj, "autorelease pool")?))
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        // SAFETY: matching new. Draining also releases the pool.
        unsafe { msg!(self.0,"drain";()) }
    }
}

// Only copy/new method results enter this type. Other references (command
// buffer, encoder, NSString) remain local to the active autorelease pool.
struct Owned(Id);
impl Owned {
    fn take(id: Id, name: &str) -> Result<Self> {
        Ok(Self(require(id, name)?))
    }
}
impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: the object is still owned and is released exactly once.
        unsafe { msg!(self.0,"release";()) }
    }
}

fn string(value: &str) -> Result<Id> {
    let bytes = CString::new(value).map_err(|_| "embedded NUL")?;
    // SAFETY: NSString copies the UTF-8 bytes before returning.
    let s = unsafe {
        msg!(objc_getClass(c"NSString".as_ptr()),"stringWithUTF8String:",bytes.as_ptr()=>*const c_char;Id)
    };
    require(s, "NSString")
}

unsafe fn text(s: Id) -> String {
    // SAFETY: caller supplies an NSString (possibly nil) in a live pool.
    let bytes = unsafe { msg!(s,"UTF8String";*const c_char) };
    if bytes.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(bytes) }
            .to_string_lossy()
            .into_owned()
    }
}

unsafe fn failure(error: Id, what: &str) -> String {
    // SAFETY: the out parameter or command error is an NSError or nil.
    let (detail, code) = unsafe {
        (
            text(msg!(error,"localizedDescription";Id)),
            msg!(error,"code";isize),
        )
    };
    let detail = super::apple_text::brief(&detail);
    format!("{what} failed (code {code}). {detail}")
}

/// Whether macOS is at least this version.
fn at_least(major: isize, minor: isize) -> bool {
    // SAFETY: the process information object lives as long as the process.
    unsafe {
        let info = msg!(objc_getClass(c"NSProcessInfo".as_ptr()),"processInfo";Id);
        msg!(info,"isOperatingSystemAtLeastVersion:",Version(major,minor,0)=>Version;ObjcBool)
            != ObjcBool::default()
    }
}

/// The buffers of one queue, which Metal keeps ready for the GPU. Without
/// it, every command buffer names its buffers and macOS may take the memory
/// back in pauses. It changes no result.
struct Residency {
    set: Owned,
    queue: Owned,
    /// Added since the last commit.
    changed: bool,
}
// SAFETY: Objective-C objects may be used and released by any thread. The
// methods of a set are not safe to call at the same time, so a set is only
// reached through its mutex.
unsafe impl Send for Residency {}
impl Residency {
    /// None before macOS 15 or Apple6, or if Metal refuses.
    fn new(raw: Id, queue: &Owned) -> Option<Self> {
        if !at_least(15, 0) {
            return None;
        }
        // SAFETY: the class and the methods exist since macOS 15.
        unsafe {
            if msg!(raw,"supportsFamily:",1006=>usize;ObjcBool) == ObjcBool::default() {
                return None;
            }
            let class = objc_getClass(c"MTLResidencySetDescriptor".as_ptr());
            let descriptor = Owned::take(msg!(class,"new";Id), "residency").ok()?;
            let mut error = null_mut();
            let set = msg!(raw,"newResidencySetWithDescriptor:error:",descriptor.0=>Id,&mut error=>*mut Id;Id);
            if set.is_null() {
                eprintln!("{}", failure(error, "Metal residency set"));
                return None;
            }
            let set = Owned(set);
            msg!(queue.0,"addResidencySet:",set.0=>Id;());
            Some(Self {
                set,
                queue: Owned(msg!(queue.0,"retain";Id)),
                changed: false,
            })
        }
    }
    fn add(&mut self, buffer: &Buffer) {
        // SAFETY: both are live objects of one device.
        unsafe { msg!(self.set.0,"addAllocation:",buffer.raw.0=>Id;()) }
        self.changed = true;
    }
    /// Before a command buffer is sent: make new buffers resident now.
    fn update(&mut self) {
        if self.changed {
            self.request();
        }
    }
    /// Also for the keep-awake thread, which may come between a new buffer
    /// and the next command buffer.
    fn request(&mut self) {
        // SAFETY: a live set. Changes count from commit on.
        unsafe {
            if std::mem::take(&mut self.changed) {
                msg!(self.set.0,"commit";());
            }
            msg!(self.set.0,"requestResidency";())
        }
    }
}
impl Drop for Residency {
    fn drop(&mut self) {
        // SAFETY: both objects are still alive.
        unsafe {
            msg!(self.set.0,"endResidency";());
            msg!(self.queue.0,"removeResidencySet:",self.set.0=>Id;());
        }
    }
}

/// The oldest GPU family that `open` takes. The kernels need Apple9. The
/// driver's own tests also run on the virtual GPUs of build servers.
const FAMILY: usize = if cfg!(feature = "driver-tests") {
    1005
} else {
    1009
};

type Set = Arc<Mutex<Residency>>;
fn lock<T>(value: &Mutex<T>) -> MutexGuard<'_, T> {
    value.lock().unwrap_or_else(|e| e.into_inner())
}

const COUNT: &str = "#include <metal_stdlib>
using namespace metal;
kernel void moenet_count(device uint *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    uint x = t + out[0];
    for (uint i = 0; i < 300000u; ++i) x = x * 1664525u + 1013904223u;
    out[t] = x;
}
";

/// What the keep-awake thread uses: its own queue and buffer, and the
/// residency sets of all open queues.
struct Pulse {
    /// Pipeline, queue and buffer of the counting kernel.
    count: Option<[Owned; 3]>,
    sets: Arc<Mutex<Vec<Weak<Mutex<Residency>>>>>,
}
// SAFETY: these objects are only used by the thread that gets them, and
// Objective-C objects may be released by any thread.
unsafe impl Send for Pulse {}
impl Pulse {
    fn count(device: &Device) -> Result<[Owned; 3]> {
        // SAFETY: the device is alive. Storage mode 0 is shared, and the
        // buffer has room for the 32 words.
        unsafe {
            let library = Device::compile(device.raw, COUNT, false)?.wait()?;
            let pipeline = device.pipeline(&library, "moenet_count")?.0;
            let queue = Owned::take(msg!(device.raw,"newCommandQueue";Id), "second queue")?;
            let word = Owned::take(
                msg!(device.raw,"newBufferWithLength:options:",128=>usize,0=>usize;Id),
                "keep-awake buffer",
            )?;
            let bytes = require(msg!(word.0,"contents";Id), "buffer contents")?;
            bytes.cast::<u8>().write_bytes(0, 128);
            Ok([pipeline, queue, word])
        }
    }
}
/// A value of NSProcessInfo.
macro_rules! info {
    ($name:literal; $ret:ty) => {{
        let _pool = Pool::new();
        // SAFETY: the object lives as long as the process, and both methods
        // exist on every macOS with a GPU that the driver accepts.
        unsafe {
            let info = msg!(objc_getClass(c"NSProcessInfo".as_ptr()),"processInfo";Id);
            msg!(info,$name;$ret)
        }
    }};
}
impl System for Pulse {
    type Job = Sent;
    fn residency(&mut self) {
        let _pool = Pool::new();
        let sets: Vec<_> = lock(&self.sets).iter().filter_map(Weak::upgrade).collect();
        for set in sets {
            lock(&set).request();
        }
    }
    /// A Mac without a battery never reports this source.
    fn battery(&mut self) -> bool {
        let _pool = Pool::new();
        // SAFETY: the copy is released after its last use. A CFString is an
        // NSString too.
        unsafe {
            let info = IOPSCopyPowerSourcesInfo();
            if info.is_null() {
                return false;
            }
            let source = IOPSGetProvidingPowerSourceType(info);
            let battery = !source.is_null() && text(source) == "Battery Power";
            CFRelease(info);
            battery
        }
    }
    fn low_power(&mut self) -> bool {
        info!("isLowPowerModeEnabled"; ObjcBool) != ObjcBool::default()
    }
    fn hot(&mut self) -> bool {
        // NSProcessInfoThermalStateSerious is 2, Critical 3.
        info!("thermalState"; isize) >= 2
    }
    fn start(&mut self) -> Option<Sent> {
        let [pipeline, queue, word] = self.count.as_ref()?;
        let _pool = Pool::new().ok()?;
        // SAFETY: live objects of one device, one group of 32 threads that
        // each write one word. The command buffer retains what it uses.
        unsafe {
            let cmd = require(msg!(queue.0,"commandBuffer";Id), "command buffer").ok()?;
            let enc = require(msg!(cmd,"computeCommandEncoder";Id), "encoder").ok()?;
            msg!(enc,"setComputePipelineState:",pipeline.0=>Id;());
            msg!(enc,"setBuffer:offset:atIndex:",word.0=>Id,0=>usize,0=>usize;());
            msg!(enc,"dispatchThreadgroups:threadsPerThreadgroup:",Size(1,1,1)=>Size,Size(32,1,1)=>Size;());
            msg!(enc,"endEncoding";());
            let sent = Sent(Owned(msg!(cmd,"retain";Id)));
            msg!(cmd,"commit";());
            Some(sent)
        }
    }
    fn wait(&mut self, job: Sent) -> bool {
        let _pool = Pool::new();
        job.wait();
        matches!(job.outcome(), Some(Ok(())))
    }
    fn say(&mut self, state: &str) {
        eprintln!("MOENET_GPU_KEEP_AWAKE {state}");
    }
}

/// One thread for all queues of a GPU: a second queue's batch is no pause.
struct Keeper {
    awake: Awake,
    sets: Arc<Mutex<Vec<Weak<Mutex<Residency>>>>>,
}
static KEEPERS: Mutex<BTreeMap<usize, Weak<Keeper>>> = Mutex::new(BTreeMap::new());
impl Keeper {
    fn of(device: &Device, mode: Mode, set: Option<&Set>) -> Result<Arc<Self>> {
        let mut all = lock(&KEEPERS);
        let keeper = match all.get(&device.index).and_then(Weak::upgrade) {
            Some(keeper) => keeper,
            None => {
                let count = match mode {
                    Mode::Never => None,
                    _ => Pulse::count(device)
                        .inspect_err(|e| eprintln!("MOENET_GPU_KEEP_AWAKE off, {e}"))
                        .ok(),
                };
                let mode = if count.is_some() { mode } else { Mode::Never };
                let sets = Arc::new(Mutex::new(Vec::new()));
                let pulse = Pulse {
                    count,
                    sets: Arc::clone(&sets),
                };
                let awake = Awake::start(pulse, mode, TIMES)?;
                let keeper = Arc::new(Self { awake, sets });
                all.insert(device.index, Arc::downgrade(&keeper));
                keeper
            }
        };
        if let Some(set) = set {
            let mut sets = lock(&keeper.sets);
            sets.retain(|s| s.strong_count() > 0);
            sets.push(Arc::downgrade(set));
        }
        Ok(keeper)
    }
}

/// An Objective-C block on the stack, as the runtime lays it out
/// (clang.llvm.org/docs/Block-ABI-Apple.html). Metal gives its compilers to
/// several requests at once only through a completion handler.
#[repr(C)]
struct Block {
    class: Id,
    flags: c_int,
    reserved: c_int,
    call: unsafe extern "C" fn(*const Block, Id, Id),
    size: *const [usize; 2],
    done: *mut Sender<Built>,
}
/// Reserved, and the bytes of a block. Without the flag for more entries.
static BLOCK: [usize; 2] = [0, size_of::<Block>()];
struct Built(Result<Owned>);
// SAFETY: a library may be used and released by any thread, and it has one
// owner at a time.
unsafe impl Send for Built {}

/// Metal calls this once, on a thread of its own.
unsafe extern "C" fn compiled(block: *const Block, library: Id, error: Id) {
    let _pool = Pool::new();
    // SAFETY: the block is alive during the call and holds the only pointer
    // to the sender. Metal passes a library, and an NSError if there is none.
    unsafe {
        let done = Box::from_raw((*block).done);
        let result = if library.is_null() {
            Err(failure(error, "MSL compilation"))
        } else {
            Ok(Owned(msg!(library,"retain";Id)))
        };
        // Nobody waits any more if opening the device has failed.
        let _ = done.send(Built(result));
    }
}
/// Keeps the options, which the request may still use.
struct Compiling {
    library: Receiver<Built>,
    _options: Owned,
}
impl Compiling {
    fn wait(self) -> Result<Owned> {
        let built = self.library.recv();
        built.map_err(|_| "Metal dropped a compilation")?.0
    }
}

/// The native matrix path: its pipeline and the library that it is from.
type Native = (Matrix, (Owned, usize), Owned);
/// Variants of the program that may not compile on this Mac.
struct Variants {
    matrix: Result<Owned>,
    /// Only before Apple10. There the matrix path itself uses tensors.
    tensors: Option<Result<Owned>>,
}

struct Device {
    _devices: Owned,
    raw: Id,
    index: usize,
    queue: Owned,
    library: Owned,
    apple10: bool,
    name: String,
    limit: usize,
}

impl Device {
    fn open(index: usize, source: &str) -> Result<(Self, Variants)> {
        // SAFETY: Metal returns a retained NSArray. It keeps the device alive
        // for the lifetime of this object. Device index 0 is the first unified
        // Apple9+ device in enumeration order, following the native fork.
        unsafe {
            let devices = Owned::take(MTLCopyAllDevices(), "device list")?;
            let mut found = null_mut();
            let mut ordinal = 0;
            for i in 0..msg!(devices.0,"count";usize) {
                let d = msg!(devices.0,"objectAtIndex:",i=>usize;Id);
                if msg!(d,"hasUnifiedMemory";ObjcBool) != ObjcBool::default()
                    && msg!(d,"supportsFamily:",FAMILY=>usize;ObjcBool) != ObjcBool::default()
                {
                    if ordinal != index {
                        ordinal += 1;
                        continue;
                    }
                    found = d;
                    break;
                }
            }
            let raw = require(found, "requested Apple GPU that the kernels support")?;
            let name = text(msg!(raw,"name";Id));
            let apple10 = msg!(raw,"supportsFamily:",1010=>usize;ObjcBool) != ObjcBool::default();
            eprintln!("GPU {name}, Apple10+={apple10}, SIMD-group width 32 required");
            let queue = Owned::take(msg!(raw,"newCommandQueue";Id), "command queue")?;
            // At the same time. Every variant is optional, to keep the direct
            // kernels if a host lacks MPP headers or rejects a tile.
            let library = Self::compile(raw, source, false);
            let matrix = Self::variant(raw, source, if apple10 { 10 } else { 9 }, 8);
            // Apple documents tensors for Metal 4 from Apple7 on (Metal Feature
            // Set Tables), and tensor operations inside a kernel for Metal 4
            // on these families (Metal Shading Language Specification, 7).
            // Only Apple10 has units for them (developer.apple.com/documentation/
            // metal/running-inline-ml-operations-in-a-shader-with-metal-4).
            let tensors = (!apple10).then(|| Self::variant(raw, source, 10, 8));
            // All of them end before the device can be released.
            let variants = Variants {
                matrix: matrix.and_then(Compiling::wait),
                tensors: tensors.map(|t| t.and_then(Compiling::wait)),
            };
            let library = library.and_then(Compiling::wait)?;
            let device = Self {
                _devices: devices,
                raw,
                index,
                queue,
                library,
                apple10,
                name,
                limit: msg!(raw,"maxBufferLength";usize).saturating_sub(2 * FENCE),
            };
            Ok((device, variants))
        }
    }

    /// # Safety
    /// The caller holds the device in a live pool until the library is there.
    unsafe fn compile(raw: Id, source: &str, metal4: bool) -> Result<Compiling> {
        // SAFETY: as above. Metal copies the block before the method returns
        // and calls it once, so the sender is freed exactly once.
        // macOS 26 introduced MTLLanguageVersion4_0. INT8 TensorOps support
        // arrived in 26.4 (developer.apple.com/videos/play/tech-talks/111432).
        unsafe {
            if metal4 && !at_least(26, 4) {
                return Err("INT8 tensor operations require macOS 26.4".into());
            }
            let options = Owned::take(
                msg!(objc_getClass(c"MTLCompileOptions".as_ptr()),"new";Id),
                "compile options",
            )?;
            // Compatibility API also selects safe math and precise library
            // functions on systems with the newer mathMode properties.
            msg!(options.0,"setFastMathEnabled:",ObjcBool::default()=>ObjcBool;());
            if metal4 {
                msg!(options.0,"setLanguageVersion:",4usize<<16=>usize;());
            }
            let src = string(source)?;
            let (sender, library) = channel();
            let block = Block {
                class: (&raw const _NSConcreteStackBlock).cast_mut().cast(),
                flags: 0,
                reserved: 0,
                call: compiled,
                size: &BLOCK,
                done: Box::into_raw(Box::new(sender)),
            };
            msg!(raw,"newLibraryWithSource:options:completionHandler:",src=>Id,options.0=>Id,&block=>*const Block;());
            Ok(Compiling {
                library,
                _options: options,
            })
        }
    }

    /// The program with the optional kernels for tensor operations (10) or
    /// SIMD-group matrices (9).
    ///
    /// # Safety
    /// As for `compile`.
    unsafe fn variant(raw: Id, source: &str, family: u32, rows: u32) -> Result<Compiling> {
        let source = format!(
            "#define MOENET_APPLE_MATRIX {family}\n#define MOENET_MPP_ROWS {rows}\n{source}"
        );
        // SAFETY: the same conditions.
        unsafe { Self::compile(raw, &source, family == 10) }
    }

    fn pipeline(&self, library: &Owned, name: &str) -> Result<(Owned, usize)> {
        // SAFETY: source is the embedded library, compiled for this device.
        unsafe {
            let function = Owned::take(
                msg!(library.0,"newFunctionWithName:",string(name)?=>Id;Id),
                name,
            )?;
            let mut error = null_mut();
            let ptr = msg!(self.raw,"newComputePipelineStateWithFunction:error:",function.0=>Id,&mut error=>*mut Id;Id);
            if ptr.is_null() {
                return Err(failure(error, name));
            }
            let p = Owned(ptr);
            if msg!(ptr,"threadExecutionWidth";usize) != 32
                || msg!(ptr,"maxTotalThreadsPerThreadgroup";usize) < 32
            {
                return Err(format!("unsupported SIMD-group geometry for {name}"));
            }
            Ok((p, msg!(ptr,"maxTotalThreadsPerThreadgroup";usize)))
        }
    }

    fn matrix_pipeline(&self, source: &str, first: Result<Owned>) -> Result<Native> {
        if !self.apple10 {
            return self.native(first?, ("simdgroup-f32", 64, 128));
        }
        self.tensor_pipeline(source, first)
    }

    /// Preserve the fork's second native tile when MPP rejects height 8. A
    /// failed tensor request never silently runs the direct kernels.
    fn tensor_pipeline(&self, source: &str, first: Result<Owned>) -> Result<Native> {
        let info = ("tensor-int8", 64, 32);
        let (rows, native) = match first.and_then(|library| self.native(library, info)) {
            Err(reason) if at_least(26, 4) => {
                eprintln!("Metal MPP 8-row pipeline unavailable: {reason}");
                // SAFETY: the retained raw device is valid in Host::open's pool.
                let library = unsafe { Self::variant(self.raw, source, 10, 16)? }.wait()?;
                (16, self.native(library, info)?)
            }
            result => (8, result?),
        };
        eprintln!("Metal MPP tile={rows}x64x32 active_rows=8");
        Ok(native)
    }

    fn native(&self, library: Owned, info: Matrix) -> Result<Native> {
        let pipeline = self.pipeline(&library, MATRIX_PROJECT)?;
        if pipeline.1 < info.2 as usize {
            return Err(format!("Metal {} needs {} threads", info.0, info.2));
        }
        Ok((info, pipeline, library))
    }

    /// Bytes that this process has allocated on the GPU, and Metal's limit.
    fn taken(&self) -> (usize, usize) {
        // SAFETY: NSUInteger and uint64_t use the same ABI on Apple Silicon.
        unsafe {
            (
                msg!(self.raw,"currentAllocatedSize";usize),
                msg!(self.raw,"recommendedMaxWorkingSetSize";usize),
            )
        }
    }

    fn admit(&self, bytes: usize) -> Result<()> {
        let (used, cap) = self.taken();
        if bytes > self.limit || bytes.saturating_add(2 * FENCE) > cap.saturating_sub(used) {
            return Err(
                "Metal allocation exceeds the buffer limit or recommended working set".into(),
            );
        }
        Ok(())
    }
}
const FENCE: usize = 256;
const CANARY: u8 = 0xa5;
struct Buffer {
    raw: Owned,
    bytes: usize,
    ptr: *mut u8,
    /// Another queue reads it too, so nobody may change it.
    lent: bool,
}
impl Buffer {
    fn new(d: &Device, bytes: usize) -> Result<Self> {
        let len = bytes + 2 * FENCE;
        // SAFETY: all shapes are bounded at input. Storage mode 0 is shared
        // and tracked. Initialize host-readable bytes before creating slices.
        unsafe {
            let raw = Owned::take(
                msg!(d.raw,"newBufferWithLength:options:",len=>usize,0=>usize;Id),
                "shared buffer",
            )?;
            let ptr = require(msg!(raw.0,"contents";Id), "buffer contents")?.cast::<u8>();
            ptr.write_bytes(CANARY, FENCE);
            ptr.add(FENCE).write_bytes(0, bytes);
            ptr.add(bytes + FENCE).write_bytes(CANARY, FENCE);
            Ok(Self {
                raw,
                bytes,
                ptr,
                lent: false,
            })
        }
    }
    /// The same memory for a second queue. The last owner frees it.
    fn lend(&mut self) -> Self {
        self.lent = true;
        // SAFETY: retaining a live buffer returns it with one more owner.
        let raw = Owned(unsafe { msg!(self.raw.0,"retain";Id) });
        Self { raw, ..*self }
    }
    /// `Device` has checked that the region lies inside the allocation.
    fn at(&self, region: Range<usize>) -> *mut u8 {
        assert!(region.start <= region.end && region.end <= self.bytes);
        // SAFETY: the sum stays inside the allocation.
        unsafe { self.ptr.add(FENCE + region.start) }
    }
    fn put(&mut self, region: Range<usize>, data: &[u8]) -> Result<()> {
        if self.lent {
            return Err("lent weights cannot change".into());
        }
        let to = self.at(region);
        // SAFETY: the checked region is as long as the data, and the caller
        // makes sure that the GPU does not use it. Other parts of the buffer
        // may be in use, so there is no reference to the region.
        unsafe { to.copy_from_nonoverlapping(data.as_ptr(), data.len()) };
        Ok(())
    }
    fn get(&self, region: Range<usize>, dst: &mut [u8]) {
        // SAFETY: as above. Buffer::new has initialized every byte.
        unsafe {
            self.at(region)
                .copy_to_nonoverlapping(dst.as_mut_ptr(), dst.len())
        }
    }
    fn check(&self) -> Result<()> {
        for at in [0, FENCE + self.bytes] {
            // SAFETY: both initialized guards are inside the allocation.
            let guard = unsafe { std::slice::from_raw_parts(self.ptr.add(at), FENCE) };
            if !guard.iter().all(|&b| b == CANARY) {
                return Err("Metal buffer guard changed".into());
            }
        }
        Ok(())
    }
}

/// A committed command buffer. The queue retains what it uses until it ends.
struct Sent(Owned);
impl Command for Sent {
    fn outcome(&self) -> Option<Result<()>> {
        // SAFETY: a live command buffer. Every caller holds a pool for the
        // error text. 4 is Completed, 5 is Error.
        unsafe {
            let error = match msg!(self.0 .0,"status";usize) {
                4 | 5 => msg!(self.0 .0,"error";Id),
                _ => return None,
            };
            let good = msg!(self.0 .0,"status";usize) == 4 && error.is_null();
            Some(if good {
                Ok(())
            } else {
                Err(failure(error, "Metal command"))
            })
        }
    }
    fn wait(&self) {
        // SAFETY: the buffer was committed, so this returns when it has
        // completed or failed. The system ends buffers that run too long.
        unsafe { msg!(self.0 .0,"waitUntilCompleted";()) }
    }
}

struct Dispatch {
    entry: usize,
    arena: usize,
    weights: usize,
    groups: usize,
    threads: usize,
    params: [u32; WORDS],
    beside: bool,
}

pub(super) struct Host {
    residency: Option<Set>,
    /// From the first launch on.
    keeper: Option<Arc<Keeper>>,
    mode: Mode,
    /// Whether the keeper knows that this queue has work.
    busy: bool,
    device: Device,
    matrix: Option<Matrix>,
    /// The library with the kernels that use tensor operations.
    tensors: Option<Owned>,
    index: BTreeMap<String, usize>,
    entries: Vec<(Owned, usize)>,
    buffers: Vec<Buffer>,
    /// Launches that are not sent yet, and the buffers that are.
    pending: Vec<Dispatch>,
    line: Line<Sent>,
}

impl Drop for Host {
    fn drop(&mut self) {
        // The GPU may still write to the shared memory of our buffers.
        let _pool = Pool::new();
        self.pending.clear();
        self.line.drain();
        self.rest();
    }
}

impl Host {
    pub(super) fn open(index: usize, source: &[u8]) -> Result<Self> {
        let _pool = Pool::new()?;
        let source = std::str::from_utf8(source).map_err(|_| "invalid MSL text")?;
        let mode = mode(std::env::var_os("MOENET_GPU_KEEP_AWAKE").as_deref())?;
        let (device, variants) = Device::open(index, source)?;
        let mut host = Self {
            residency: Residency::new(device.raw, &device.queue).map(|r| Arc::new(Mutex::new(r))),
            keeper: None,
            mode,
            busy: false,
            device,
            matrix: None,
            tensors: None,
            index: BTreeMap::new(),
            entries: vec![],
            buffers: vec![],
            pending: Vec::new(),
            line: Line::new(),
        };
        match host.device.matrix_pipeline(source, variants.matrix) {
            Ok((info, pipeline, library)) => {
                host.matrix = Some(info);
                host.tensors = host.device.apple10.then_some(library);
                host.index.insert(MATRIX_PROJECT.into(), 0);
                host.entries.push(pipeline);
                eprintln!(
                    "Metal matrix available: {} columns={} threads={}",
                    info.0, info.1, info.2
                );
            }
            Err(reason) => eprintln!("Metal matrix unavailable: {reason}"),
        }
        if let Some(first) = variants.tensors {
            // The matrix path stays as it is.
            match host.device.tensor_pipeline(source, first) {
                Ok((_, _, library)) => host.tensors = Some(library),
                Err(reason) => eprintln!("Metal tensors unavailable: {reason}"),
            }
        }
        Ok(host)
    }

    fn entry(&mut self, name: &str) -> Result<usize> {
        if let Some(&i) = self.index.get(name) {
            return Ok(i);
        }
        let _pool = Pool::new()?;
        // Kernels with tensor operations are in the library of the matrix path.
        let library = if name.ends_with("_tensor") {
            self.tensors.as_ref().ok_or("Metal tensors unavailable")?
        } else {
            &self.device.library
        };
        let i = self.entries.len();
        self.entries.push(self.device.pipeline(library, name)?);
        self.index.insert(name.to_string(), i);
        Ok(i)
    }

    fn add(&mut self, buffer: Buffer) {
        if let Some(residency) = &self.residency {
            lock(residency).add(&buffer);
        }
        self.buffers.push(buffer);
    }

    fn record(&mut self, call: Launch<'_>, beside: bool) -> Result<()> {
        if call.name == MATRIX_PROJECT {
            let (_, columns, threads) = self.matrix.ok_or("Metal matrix unavailable")?;
            if call.threads != threads
                || !super::apple_grid::valid(call.params, columns, call.groups)
            {
                return Err("invalid native Metal matrix geometry".into());
            }
        }
        let i = self.entry(call.name)?;
        let threads = call.threads as usize;
        let limit = self.entries[i].1;
        if limit < threads {
            return Err(format!(
                "Metal {} needs {threads} threads, compiled limit {limit}",
                call.name
            ));
        }
        if full(self.pending.len(), beside) {
            self.submit()?;
        }
        self.work()?;
        self.pending.push(Dispatch {
            entry: i,
            arena: call.arena,
            weights: call.weights,
            threads,
            groups: call.groups as usize,
            params: *call.params,
            beside,
        });
        Ok(())
    }

    /// The pause is over.
    fn work(&mut self) -> Result<()> {
        if !self.busy {
            if self.keeper.is_none() {
                let _pool = Pool::new()?;
                let set = self.residency.as_ref();
                self.keeper = Some(Keeper::of(&self.device, self.mode, set)?);
            }
            if let Some(keeper) = &self.keeper {
                keeper.awake.begin();
            }
            self.busy = true;
        }
        Ok(())
    }
    /// After a wait: a pause begins if nothing is left to do.
    fn rest(&mut self) {
        if self.busy && self.line.empty() && self.pending.is_empty() {
            if let Some(keeper) = &self.keeper {
                keeper.awake.end();
            }
            self.busy = false;
        }
    }

    /// Send the recorded launches without waiting for them.
    fn submit(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let _pool = Pool::new()?;
        self.line.room()?;
        if let Some(residency) = &self.residency {
            lock(residency).update();
        }
        // SAFETY: the host keeps all referenced buffers and pipeline states
        // until `line` has seen this command buffer end. A serial encoder runs
        // its launches in order, and a concurrent one only holds launches
        // that do not depend on each other. Between encoders, also of
        // different command buffers of one queue, Metal keeps the order of
        // accesses to these tracked buffers, which are all bound directly.
        unsafe {
            let cmd = require(
                msg!(self.device.queue.0,"commandBuffer";Id),
                "command buffer",
            )?;
            let beside: Vec<_> = self.pending.iter().map(|d| d.beside).collect();
            for pass in passes(&beside) {
                // 0 is Serial, 1 is Concurrent.
                let kind = usize::from(pass.concurrent);
                let enc = require(
                    msg!(cmd,"computeCommandEncoderWithDispatchType:",kind=>usize;Id),
                    "compute encoder",
                )?;
                self.encode(enc, &self.pending[pass.launches]);
                msg!(enc,"endEncoding";());
            }
            // The pool would release the buffer, and the line outlives it.
            let sent = Sent(Owned(msg!(cmd,"retain";Id)));
            msg!(cmd,"commit";());
            self.line.push(sent);
        }
        self.pending.clear();
        Ok(())
    }

    /// # Safety
    /// `enc` is an open compute encoder of this queue in a live pool.
    unsafe fn encode(&self, enc: Id, launches: &[Dispatch]) {
        let mut previous = None;
        for item in launches {
            // SAFETY: the objects belong to this device, and setBytes copies
            // the 128-byte record.
            unsafe {
                if previous != Some(item.entry) {
                    let pipeline = self.entries[item.entry].0 .0;
                    msg!(enc,"setComputePipelineState:",pipeline=>Id;());
                    previous = Some(item.entry);
                }
                for (i, id) in [item.arena, item.weights].into_iter().enumerate() {
                    let buf = self.buffers[id].raw.0;
                    msg!(enc,"setBuffer:offset:atIndex:",buf=>Id,FENCE=>usize,i=>usize;());
                }
                msg!(enc,"setBytes:length:atIndex:",item.params.as_ptr()=>*const u32,BYTES=>usize,2=>usize;());
                msg!(enc,"dispatchThreadgroups:threadsPerThreadgroup:",Size(item.groups,1,1)=>Size,Size(item.threads,1,1)=>Size;());
            }
        }
    }

    /// Only while the GPU has nothing to do.
    fn guards(&self) -> Result<()> {
        self.buffers.iter().try_for_each(Buffer::check)
    }
}

impl Driver for Host {
    fn name(&self) -> &str {
        &self.device.name
    }
    fn matrix_info(&self) -> Option<Matrix> {
        self.matrix
    }
    fn tensors(&self) -> bool {
        self.tensors.is_some()
    }
    /// Apple GPUs have no PCI address. A Mac with Apple Silicon has one GPU,
    /// so a fixed name binds a plan to it, also after a restart. registryID
    /// is only promised to be the same for all processes.
    fn pci(&self) -> Option<String> {
        (self.device.index == 0).then(|| "metal:0".into())
    }
    fn free_bytes(&self) -> Option<u64> {
        let (available, total) = apple_memory::system()?;
        let (allocated, recommended) = self.device.taken();
        // The driver's own tests and single products need little memory. A
        // build server's 7 GiB would otherwise be one large reserve.
        if cfg!(feature = "driver-tests") {
            let free = recommended.saturating_sub(allocated) as u64;
            return Some(apple_memory::small_test(free, available));
        }
        Some(apple_memory::budget(
            recommended as u64,
            allocated as u64,
            available,
            total,
        ))
    }
    fn max_allocation(&self) -> usize {
        self.device.limit
    }
    fn allocate(&mut self, bytes: usize, _clear: bool) -> Result<()> {
        let _pool = Pool::new()?;
        self.device.admit(bytes)?;
        let buffer = Buffer::new(&self.device, bytes)?;
        self.add(buffer);
        Ok(())
    }
    fn write(&mut self, id: usize, region: Range<usize>, data: &[u8]) -> Result<()> {
        self.finish()?;
        self.buffers[id].put(region, data)
    }
    fn read(&mut self, id: usize, region: Range<usize>, dst: &mut [u8]) -> Result<()> {
        self.finish()?;
        self.buffers[id].get(region, dst);
        Ok(())
    }
    /// All memory is shared here, so this is a buffer like any other.
    fn host_buffer(&mut self, bytes: usize) -> Result<bool> {
        self.allocate(bytes, true).map(|()| true)
    }
    fn lend(&mut self, id: usize, other: &mut dyn Driver) -> Result<bool> {
        let Some(other) = (other as &mut dyn std::any::Any).downcast_mut::<Self>() else {
            return Ok(false);
        };
        // A queue only accepts resources of the device object that made it.
        if self.device.raw != other.device.raw {
            return Ok(false);
        }
        self.finish()?;
        other.add(self.buffers[id].lend());
        Ok(true)
    }
    fn transfers_beside(&self) -> bool {
        true
    }
    fn mark(&mut self) -> Result<u64> {
        // The GPU's writes are only promised to be visible to the processor
        // when their command buffer has completed.
        self.submit()?;
        self.line.mark()
    }
    fn reach(&mut self, mark: u64) -> Result<()> {
        let _pool = Pool::new()?;
        let reached = self.line.reach(mark);
        self.rest();
        reached
    }
    /// Both sides use the same memory. The caller has reached a mark behind
    /// the region's last use, and launches from here on are sent later.
    fn write_beside(&mut self, id: usize, region: Range<usize>, data: &[u8]) -> Result<()> {
        self.buffers[id].put(region, data)
    }
    fn read_beside(&mut self, id: usize, region: Range<usize>, dst: &mut [u8]) -> Result<()> {
        self.buffers[id].get(region, dst);
        Ok(())
    }
    fn enqueue(&mut self, call: Launch<'_>) -> Result<()> {
        self.record(call, false)
    }
    fn enqueue_beside(&mut self, call: Launch<'_>) -> Result<()> {
        self.record(call, true)
    }
    fn flush(&mut self) -> Result<()> {
        self.submit()
    }
    fn finish(&mut self) -> Result<()> {
        self.submit()?;
        let _pool = Pool::new()?;
        let finished = self.line.finish();
        self.rest();
        finished?;
        self.guards()
    }
    fn idle(&mut self) -> Result<bool> {
        self.submit()?;
        let _pool = Pool::new()?;
        let idle = self.line.idle();
        self.rest();
        let idle = idle?;
        if idle {
            self.guards()?;
        }
        Ok(idle)
    }
}
