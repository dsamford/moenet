//! Private, synchronous 64-bit macOS ABI. No link to the C++ worker.
//! Strong references live until all submitted work has completed. A shared
//! buffer is never borrowed by the host while a command is running.
use crate::fixture::{Case, Dtype, JobMap};
use std::{
    ffi::{c_char, c_void, CStr, CString},
    fs::File,
    io::Read,
    ptr::null_mut,
};

type Id = *mut c_void;
type Result<T> = std::result::Result<T, String>;
#[cfg(target_arch = "aarch64")]
type ObjcBool = bool;
#[cfg(not(target_arch = "aarch64"))]
type ObjcBool = i8;

#[link(name = "Metal", kind = "framework")]
extern "C" {
    fn MTLCopyAllDevices() -> Id;
}
#[link(name = "Foundation", kind = "framework")]
extern "C" {}
#[link(name = "objc")]
extern "C" {
    fn objc_getClass(s: *const c_char) -> Id;
    fn sel_registerName(s: *const c_char) -> Id;
    fn objc_msgSend();
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Size(usize, usize, usize); // MTLSize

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
    let detail = unsafe { text(msg!(error,"localizedDescription";Id)) };
    format!("{what} failed. {detail}")
}

struct Device {
    _devices: Owned,
    raw: Id,
    queue: Owned,
    library: Owned,
}

impl Device {
    fn open() -> Result<Self> {
        // SAFETY: Metal returns a retained NSArray. It keeps the device alive
        // for the lifetime of this object. Device index 0 is the first unified
        // Apple7+ device in enumeration order, following the native fork.
        unsafe {
            let devices = Owned::take(MTLCopyAllDevices(), "device list")?;
            let mut found = null_mut();
            for i in 0..msg!(devices.0,"count";usize) {
                let d = msg!(devices.0,"objectAtIndex:",i=>usize;Id);
                if msg!(d,"hasUnifiedMemory";ObjcBool) != ObjcBool::default()
                    && msg!(d,"supportsFamily:",1007=>usize;ObjcBool) != ObjcBool::default()
                {
                    found = d;
                    break;
                }
            }
            let raw = require(found, "unified Apple7+ device")?;
            let name = text(msg!(raw,"name";Id));
            let apple10 = msg!(raw,"supportsFamily:",1010=>usize;ObjcBool) != ObjcBool::default();
            eprintln!("GPU {name}, Apple10+={apple10}, SIMD-group path");
            let queue = Owned::take(msg!(raw,"newCommandQueue";Id), "command queue")?;
            let options = Owned::take(
                msg!(objc_getClass(c"MTLCompileOptions".as_ptr()),"new";Id),
                "compile options",
            )?;
            // Compatibility API also selects safe math and precise library
            // functions on systems with the newer mathMode properties.
            msg!(options.0,"setFastMathEnabled:",ObjcBool::default()=>ObjcBool;());
            let src = string(include_str!("expert.metal"))?;
            let mut error = null_mut();
            let lib = msg!(raw,"newLibraryWithSource:options:error:",src=>Id,options.0=>Id,&mut error=>*mut Id;Id);
            if lib.is_null() {
                return Err(failure(error, "MSL compilation"));
            }
            Ok(Self {
                _devices: devices,
                raw,
                queue,
                library: Owned(lib),
            })
        }
    }

    fn pipeline(&self, name: &str) -> Result<Owned> {
        // SAFETY: source is the embedded library, compiled for this device.
        unsafe {
            let function = Owned::take(
                msg!(self.library.0,"newFunctionWithName:",string(name)?=>Id;Id),
                name,
            )?;
            let mut error = null_mut();
            let ptr = msg!(self.raw,"newComputePipelineStateWithFunction:error:",function.0=>Id,&mut error=>*mut Id;Id);
            if ptr.is_null() {
                return Err(failure(error, name));
            }
            let p = Owned(ptr);
            if msg!(ptr,"threadExecutionWidth";usize) != 32
                || msg!(ptr,"maxTotalThreadsPerThreadgroup";usize) < 128
            {
                return Err(format!("unsupported SIMD-group geometry for {name}"));
            }
            Ok(p)
        }
    }

    fn admit(&self, sizes: &[usize]) -> Result<()> {
        // SAFETY: these properties are NSUInteger or uint64_t on 64-bit macOS.
        let (limit, used, recommended) = unsafe {
            (
                msg!(self.raw,"maxBufferLength";usize),
                msg!(self.raw,"currentAllocatedSize";usize),
                msg!(self.raw,"recommendedMaxWorkingSetSize";usize),
            )
        };
        let sum = sizes.iter().map(|&n| n + 2 * FENCE).sum::<usize>();
        if sizes.iter().any(|&n| n + 2 * FENCE > limit) || sum > recommended.saturating_sub(used) {
            return Err(
                "expert buffers exceed device allocation or recommended working set".into(),
            );
        }
        eprintln!(
            "requested_buffer_bytes={sum} allocated_bytes={used} recommended_bytes={recommended}"
        );
        Ok(())
    }
}

const FENCE: usize = 256;
const CANARY: u8 = 0xa5;
struct Buffer {
    raw: Owned,
    bytes: usize,
    ptr: *mut u8,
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
            Ok(Self { raw, bytes, ptr })
        }
    }
    fn data(&mut self) -> &mut [u8] {
        // SAFETY: Buffer::new initializes the allocation. This borrow
        // cannot outlive it, and CPU access happens only between commands.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(FENCE), self.bytes) }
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

// A serial compute encoder orders pack, up, pack, down. Only the first
// command allocates device resources. No CPU round trip between stages.
pub struct Engine {
    device: Device,
    project: Owned,
    pack: Option<Owned>,
    bank: Buffer,
    groups: Buffer,
    latent: Buffer,
    hidden: Buffer,
    output: Buffer,
    codes: Buffer,
    steps: Buffer,
    bad: Buffer,
    k: usize,
    n: usize,
    fan: usize,
}

impl Engine {
    pub fn load(case: &Case, map: &JobMap, file: &mut File) -> Result<Self> {
        let _pool = Pool::new()?;
        let device = Device::open()?;
        let name = match case.dtype {
            Dtype::MxFp4 => "mx",
            Dtype::Q8 => "q8",
            Dtype::F16 => "half",
        };
        let project = device.pipeline(&format!("{name}_{}", map.width))?;
        let pack = if case.dtype == Dtype::F16 {
            None
        } else {
            Some(device.pipeline("pack_rows")?)
        };
        let records = map.bytes();
        let hidden = case.n * case.jobs();
        let codes = if pack.is_some() { hidden } else { 32 };
        let sizes = [
            case.bank_bytes(),
            records.len(),
            case.k * case.rows * 4,
            hidden * 4,
            case.k * case.jobs() * 4,
            codes,
            codes / 8,
            4,
        ];
        device.admit(&sizes)?;
        let mut bank = Buffer::new(&device, sizes[0])?;
        file.read_exact(bank.data())
            .map_err(|_| "short expert bank")?;
        let mut groups = Buffer::new(&device, sizes[1])?;
        groups.data().copy_from_slice(&records);
        Ok(Self {
            project,
            pack,
            bank,
            groups,
            latent: Buffer::new(&device, sizes[2])?,
            hidden: Buffer::new(&device, sizes[3])?,
            output: Buffer::new(&device, sizes[4])?,
            codes: Buffer::new(&device, sizes[5])?,
            steps: Buffer::new(&device, sizes[6])?,
            bad: Buffer::new(&device, sizes[7])?,
            k: case.k,
            n: case.n,
            fan: case.used,
            device,
        })
    }

    unsafe fn encode(&self, encoder: Id, up: bool) {
        let (k, n, input, target) = if up {
            (self.k, self.n, &self.latent, &self.hidden)
        } else {
            (self.n, self.k, &self.hidden, &self.output)
        };
        let dims = [k as u32, n as u32, self.fan as u32, u32::from(up)];
        let bind = |index: usize, b: &Buffer| {
            // SAFETY: caller owns the open compute encoder and buffer. Each
            // offset is aligned and the grid only covers admitted shapes.
            unsafe {
                msg!(encoder,"setBuffer:offset:atIndex:",b.raw.0=>Id,FENCE=>usize,index=>usize;())
            }
        };
        let dispatch = |x: usize, y: usize| {
            // SAFETY: the dimensions have 128-thread multiples. Pipeline
            // creation has already checked the execution width and group cap.
            unsafe {
                msg!(encoder,"dispatchThreads:threadsPerThreadgroup:",Size(x,y,1)=>Size,Size(128,1,1)=>Size;())
            }
        };
        // SAFETY: the encoder is active for this device. The input, scratch
        // and output are distinct tracked buffers. Metal copies setBytes.
        unsafe {
            if let Some(pack) = &self.pack {
                msg!(encoder,"setComputePipelineState:",pack.0=>Id;());
                bind(0, input);
                bind(1, &self.codes);
                bind(2, &self.steps);
                dispatch(input.bytes / 4, 1);
            }
            msg!(encoder,"setComputePipelineState:",self.project.0=>Id;());
            msg!(encoder,"setBytes:length:atIndex:",dims.as_ptr()=>*const u32,16=>usize,0=>usize;());
            bind(1, &self.bank);
            bind(2, &self.groups);
            if self.pack.is_some() {
                bind(3, &self.codes);
                bind(4, &self.steps)
            } else {
                bind(3, input)
            }
            bind(5, target);
            bind(6, &self.bad);
            dispatch(
                if self.pack.is_some() { n } else { 32 * n },
                self.groups.bytes / 24,
            );
        }
    }

    pub fn execute(&mut self, latent: &[u8]) -> Result<Vec<u8>> {
        let _pool = Pool::new()?;
        if latent.len() != self.latent.bytes {
            return Err("invalid latent width".into());
        }
        self.latent.data().copy_from_slice(latent);
        self.bad.data().fill(0);
        // Detect unwritten outputs, including partial final job groups.
        self.output.data().fill(0xff);
        // SAFETY: the command and encoder remain in the current pool, the
        // device and buffers outlive waitUntilCompleted. No CPU buffer access
        // or early return during GPU execution.
        unsafe {
            let cmd = require(
                msg!(self.device.queue.0,"commandBuffer";Id),
                "command buffer",
            )?;
            let encoder = require(msg!(cmd,"computeCommandEncoder";Id), "compute encoder")?;
            self.encode(encoder, true);
            self.encode(encoder, false);
            msg!(encoder,"endEncoding";());
            msg!(cmd,"commit";());
            msg!(cmd,"waitUntilCompleted";());
            let error = msg!(cmd,"error";Id);
            if msg!(cmd,"status";usize) != 4 || !error.is_null() {
                return Err(failure(error, "Metal command"));
            }
        }
        for buf in [
            &self.bank,
            &self.groups,
            &self.latent,
            &self.hidden,
            &self.output,
            &self.codes,
            &self.steps,
            &self.bad,
        ] {
            buf.check()?
        }
        match self.bad.data()[0] {
            0 => {}
            2 => return Err("MXFP4 binary32 subnormal scale needs dedicated qualification".into()),
            _ => return Err("nonfinite device arithmetic".into()),
        }
        let bytes = self.output.data();
        if bytes
            .chunks_exact(4)
            .any(|b| !f32::from_le_bytes(b.try_into().unwrap()).is_finite())
        {
            return Err("nonfinite or unwritten expert product".into());
        }
        Ok(bytes.to_vec())
    }
}
