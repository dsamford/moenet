//! Narrow synchronous OpenCL ABI for a trusted system ICD on x86-64.
//! Objects live on the creating thread. Kernel and buffer handles never
//! escape this crate. Host pointers appear only in blocking commands.
use super::Result;
use libloading::Library;
use std::{
    ffi::{c_char, c_void, CStr, CString},
    ptr::{null, null_mut},
    sync::OnceLock,
};

type H = *mut c_void;
type Release = unsafe extern "system" fn(H) -> i32;
type ContextCallback = unsafe extern "system" fn(*const c_char, *const c_void, usize, H);
type BuildCallback = unsafe extern "system" fn(H, H);

#[cfg(all(windows, target_arch = "x86_64"))]
fn library() -> Result<Library> {
    use libloading::os::windows::{Library as WinLibrary, LOAD_LIBRARY_SEARCH_SYSTEM32};
    // SAFETY: trust only the system OpenCL loader on Windows.
    unsafe { WinLibrary::load_with_flags("OpenCL.dll", LOAD_LIBRARY_SEARCH_SYSTEM32) }
        .map(Into::into)
        .map_err(|_| "system OpenCL loader unavailable".into())
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn library() -> Result<Library> {
    // SAFETY: caller must have a trusted system library and ICD search path.
    unsafe { Library::new("libOpenCL.so.1") }.map_err(|_| "system OpenCL loader unavailable".into())
}
#[cfg(not(all(any(windows, target_os = "linux"), target_arch = "x86_64")))]
fn library() -> Result<Library> {
    Err("requires x86-64 Linux or Windows".into())
}

macro_rules! api{
    ($($sym:ident($($arg:ty),*)->$ret:ty;)+)=>{
        #[allow(non_snake_case)]
        struct Api{
            $($sym:unsafe extern "system" fn($($arg),*)->$ret,)+
            _module:Library,
        }
        impl Api{
            fn load()->Result<Self>{
                let module=library()?;
                // SAFETY: exact Khronos CL/cl.h ABI. OnceLock keeps all exports alive.
                unsafe{Ok(Self{
                    $($sym:*module.get::<unsafe extern "system" fn($($arg),*)->$ret>(stringify!($sym).as_bytes())
                        .map_err(|_|concat!("missing OpenCL symbol ",stringify!($sym)))?,)+
                    _module:module,
                })}
            }
        }
    };
}
api! {
    clGetPlatformIDs(u32,*mut H,*mut u32)->i32;
    clGetDeviceIDs(H,u64,u32,*mut H,*mut u32)->i32;
    clGetDeviceInfo(H,u32,usize,H,*mut usize)->i32;
    clCreateContext(*const isize,u32,*const H,Option<ContextCallback>,H,*mut i32)->H;
    clCreateCommandQueue(H,H,u64,*mut i32)->H;
    clCreateProgramWithSource(H,u32,*const *const c_char,*const usize,*mut i32)->H;
    clBuildProgram(H,u32,*const H,*const c_char,Option<BuildCallback>,H)->i32;
    clGetProgramBuildInfo(H,H,u32,usize,H,*mut usize)->i32;
    clCreateKernel(H,*const c_char,*mut i32)->H;
    clGetKernelSubGroupInfo(H,H,u32,usize,*const c_void,usize,H,*mut usize)->i32;
    clCreateBuffer(H,u64,usize,H,*mut i32)->H;
    clSetKernelArg(H,u32,usize,*const c_void)->i32;
    clEnqueueNDRangeKernel(H,H,u32,*const usize,*const usize,*const usize,u32,*const H,*mut H)->i32;
    clEnqueueWriteBuffer(H,H,u32,usize,usize,*const c_void,u32,*const H,*mut H)->i32;
    clEnqueueReadBuffer(H,H,u32,usize,usize,H,u32,*const H,*mut H)->i32;
    clEnqueueFillBuffer(H,H,*const c_void,usize,usize,usize,u32,*const H,*mut H)->i32;
    clFinish(H)->i32;
    clReleaseMemObject(H)->i32;
    clReleaseKernel(H)->i32;
    clReleaseProgram(H)->i32;
    clReleaseCommandQueue(H)->i32;
    clReleaseContext(H)->i32;
}

fn status(code: i32, what: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("OpenCL {what} returned {code}"))
    }
}

struct Object(H, Release);
impl Object {
    fn new(handle: H, release: Release, code: i32, what: &str) -> Result<Self> {
        status(code, what)?;
        if handle.is_null() {
            return Err(format!("OpenCL returned no {what}"));
        }
        Ok(Self(handle, release))
    }
}
impl Drop for Object {
    fn drop(&mut self) {
        // SAFETY: exactly one matching release for each successful create.
        unsafe {
            (self.1)(self.0);
        }
    }
}

fn collect(call: impl Fn(u32, *mut H, *mut u32) -> i32) -> Result<Vec<H>> {
    let mut count = 0;
    let rc = call(0, null_mut(), &mut count);
    if rc == -1 {
        return Ok(vec![]);
    } // CL_DEVICE_NOT_FOUND
    status(rc, "enumerate")?;
    if count == 0 || count > 4096 {
        return Err("unexpected device or platform count".into());
    }
    let mut out = vec![null_mut(); count as usize];
    status(
        call(count, out.as_mut_ptr(), null_mut()),
        "enumerate handles",
    )?;
    if out.iter().any(|h| h.is_null()) {
        return Err("missing device or platform".into());
    }
    Ok(out)
}

fn info(call: impl Fn(usize, H, *mut usize) -> i32) -> Result<Vec<u8>> {
    let mut bytes = 0;
    status(call(0, null_mut(), &mut bytes), "query size")?;
    if bytes == 0 || bytes > 1048576 {
        return Err("unexpected OpenCL info length".into());
    }
    let mut out = vec![0; bytes];
    status(
        call(bytes, out.as_mut_ptr().cast(), null_mut()),
        "query value",
    )?;
    Ok(out)
}
struct Device(&'static Api, H);
impl Device {
    fn get(&self, tag: u32) -> Result<Vec<u8>> {
        // SAFETY: live enumerated device, info supplies valid output storage.
        info(|n, p, len| unsafe { (self.0.clGetDeviceInfo)(self.1, tag, n, p, len) })
    }
    fn u32(&self, tag: u32) -> Result<u32> {
        Ok(u32::from_ne_bytes(
            self.get(tag)?.try_into().map_err(|_| "bad u32 info")?,
        ))
    }
    fn u64(&self, tag: u32) -> Result<u64> {
        Ok(u64::from_ne_bytes(
            self.get(tag)?.try_into().map_err(|_| "bad u64 info")?,
        ))
    }
    fn text(&self, tag: u32) -> Result<String> {
        Ok(CStr::from_bytes_until_nul(&self.get(tag)?)
            .map_err(|_| "bad OpenCL text")?
            .to_string_lossy()
            .into_owned())
    }
    fn select(index: usize, f16: bool) -> Result<Self> {
        static API: OnceLock<Result<Api>> = OnceLock::new();
        let a = API.get_or_init(Api::load).as_ref().map_err(Clone::clone)?;
        let mut ordinal = 0;
        // SAFETY: collect allocates exact output lengths. Only GPU devices.
        let platforms = collect(|n, p, len| unsafe { (a.clGetPlatformIDs)(n, p, len) })?;
        for platform in platforms {
            let devices =
                collect(|n, p, len| unsafe { (a.clGetDeviceIDs)(platform, 4, n, p, len) })?;
            for raw in devices {
                let d = Device(a, raw);
                if d.u32(0x1001)? != 0x8086 {
                    continue;
                }
                let ext = d.text(0x1030)?;
                if !has(&ext, "cl_intel_device_attribute_query") {
                    continue;
                }
                let id = d.u32(0x4251)?;
                if !matches!(id, 0xe211 | 0xe212 | 0xe223) {
                    continue;
                }
                if ordinal != index {
                    ordinal += 1;
                    continue;
                }
                eprintln!(
                    "Intel GPU {ordinal} PCI=8086:{id:04x} name={} driver={} version={}",
                    d.text(0x102b)?,
                    d.text(0x102d)?,
                    d.text(0x102f)?
                );
                if d.u32(0x1026)? == 0
                    || d.u32(0x1027)? == 0
                    || d.u32(0x1028)? == 0
                    || d.u32(0x100d)? != 64
                {
                    return Err(
                        "requires available little-endian 64-bit OpenCL GPU with compiler".into(),
                    );
                }
                for name in [
                    "cl_intel_required_subgroup_size",
                    if f16 {
                        "cl_intel_subgroups"
                    } else {
                        "cl_intel_subgroup_matrix_multiply_accumulate"
                    },
                    "cl_khr_subgroups",
                ] {
                    if !has(&ext, name) {
                        return Err(format!("missing {name}"));
                    }
                }
                let sizes = d.get(0x4108)?;
                let dpas = if f16 { None } else { Some(d.u64(0x4256)?) };
                check_caps(dpas, d.u64(0x101b)?, &sizes)?;
                return Ok(d);
            }
        }
        Err(
            "requested Arc Pro B50/B60/B70 was not found with cl_intel_device_attribute_query"
                .into(),
        )
    }
}

fn has(ext: &str, name: &str) -> bool {
    ext.split_ascii_whitespace().any(|v| v == name)
}
fn check_caps(dpas: Option<u64>, fp: u64, sizes: &[u8]) -> Result<()> {
    // DPAS, not merely DP4A. Require normal IEEE rounding, denormals,
    // Inf/NaN, FMA and correctly rounded binary32 division.
    if dpas.is_some_and(|features| features & 2 == 0) {
        return Err("device lacks Intel DPAS flag".into());
    }
    const REQUIRED: u64 = 1 | 2 | 4 | 32 | 128;
    if fp & REQUIRED != REQUIRED || fp & 64 != 0 {
        return Err(format!("incompatible native FP32 flags {fp:x}"));
    }
    let words = sizes.chunks_exact(size_of::<usize>());
    if !words.remainder().is_empty() {
        return Err("invalid subgroup list".into());
    }
    let widths = words.map(|v| usize::from_ne_bytes(v.try_into().unwrap()));
    if !widths.clone().any(|v| v == 16) {
        return Err("Intel SIMD16 unavailable".into());
    }
    if dpas.is_some() && widths.min() != Some(16) {
        return Err("Intel short operand requires minimum subgroup size 16".into());
    }
    Ok(())
}

#[test]
fn dpas_requires_correct_fp32_and_minimum_simd16() {
    let flags = 1 | 2 | 4 | 32 | 128;
    let good = [32usize, 16]
        .into_iter()
        .flat_map(usize::to_ne_bytes)
        .collect::<Vec<_>>();
    assert!(check_caps(Some(2), flags, &good).is_ok());
    assert!(check_caps(Some(1), flags, &good).is_err());
    assert!(check_caps(Some(2), flags | 64, &good).is_err());
    for bit in [1, 2, 4, 32, 128] {
        assert!(check_caps(Some(2), flags ^ bit, &good).is_err());
        assert!(check_caps(None, flags ^ bit, &good).is_err());
    }
    let wrong = [8usize, 16]
        .into_iter()
        .flat_map(usize::to_ne_bytes)
        .collect::<Vec<_>>();
    for bad in [&wrong[..], &good[..1], &good[..8], &good[..0]] {
        assert!(check_caps(Some(2), flags, bad).is_err())
    }
    assert!(check_caps(None, flags, &wrong).is_ok());
    assert!(check_caps(None, flags, &good[..8]).is_err());
    assert!(!has(
        "cl_intel_subgroup_matrix_multiply_accumulate_tf32",
        "cl_intel_subgroup_matrix_multiply_accumulate"
    ));
}

pub struct Buffer(Object, usize);
pub struct Kernel(Object);
pub struct Program {
    pub quantize: Option<[Kernel; 2]>,
    pub project: Kernel,
}
pub enum Arg<'a> {
    Buf(&'a Buffer),
    U32(u32),
}
pub struct Context {
    api: &'static Api,
    device: H,
    queue: Object,
    ctx: Object,
    pub limit: usize,
    pub total: usize,
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: on early error drain the private queue before releasing it.
        unsafe {
            (self.api.clFinish)(self.queue.0);
        }
    }
}
impl Context {
    pub fn open(ordinal: usize, f16: bool) -> Result<Self> {
        let d = Device::select(ordinal, f16)?;
        let (api, device) = (d.0, d.1);
        let mut rc = 0;
        // SAFETY: one selected live root device. Default in-order host queue.
        unsafe {
            let ctx = Object::new(
                (api.clCreateContext)(null(), 1, &device, None, null_mut(), &mut rc),
                api.clReleaseContext,
                rc,
                "context",
            )?;
            let queue = Object::new(
                (api.clCreateCommandQueue)(ctx.0, device, 0, &mut rc),
                api.clReleaseCommandQueue,
                rc,
                "queue",
            )?;
            Ok(Self {
                api,
                device,
                ctx,
                queue,
                limit: d.u64(0x1010)? as usize,
                total: d.u64(0x101f)? as usize,
            })
        }
    }
    pub fn compile(&self, block: usize, width: usize) -> Result<Program> {
        let src = include_str!("expert.cl");
        let options = CString::new(format!(
            "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DBYTES={block} -DM={width}"
        ))
        .unwrap();
        let a = self.api;
        let mut rc = 0;
        // SAFETY: source, options and device are live through synchronous build.
        unsafe {
            let p = Object::new(
                (a.clCreateProgramWithSource)(
                    self.ctx.0,
                    1,
                    &src.as_ptr().cast(),
                    &src.len(),
                    &mut rc,
                ),
                a.clReleaseProgram,
                rc,
                "program",
            )?;
            let rc = (a.clBuildProgram)(p.0, 1, &self.device, options.as_ptr(), None, null_mut());
            if rc != 0 {
                let log = info(|n, ptr, len| {
                    (a.clGetProgramBuildInfo)(p.0, self.device, 0x1183, n, ptr, len)
                })?;
                return Err(format!(
                    "Intel OpenCL build failed ({rc}) {}",
                    String::from_utf8_lossy(&log).trim_end_matches('\0')
                ));
            }
            let kernel = |name: &CStr| -> Result<Kernel> {
                let mut rc = 0;
                let k = Object::new(
                    (a.clCreateKernel)(p.0, name.as_ptr(), &mut rc),
                    a.clReleaseKernel,
                    rc,
                    "kernel",
                )?;
                let mut size = 0usize;
                status(
                    (a.clGetKernelSubGroupInfo)(
                        k.0,
                        self.device,
                        0x410a,
                        0,
                        null(),
                        size_of::<usize>(),
                        (&mut size as *mut usize).cast(),
                        null_mut(),
                    ),
                    "compiled subgroup",
                )?;
                if size != 16 {
                    return Err(format!("invalid compiler subgroup size {size}"));
                }
                Ok(Kernel(k))
            };
            if block == 64 {
                Ok(Program {
                    quantize: None,
                    project: kernel(c"project_f16")?,
                })
            } else {
                Ok(Program {
                    quantize: Some([kernel(c"tile")?, kernel(c"pack")?]),
                    project: kernel(c"project")?,
                })
            }
        }
    }
    pub fn alloc(&self, n: usize) -> Result<Buffer> {
        if n == 0 || n > self.limit {
            return Err("buffer exceeds maximum allocation".into());
        }
        let mut rc = 0;
        // SAFETY: CL_MEM_READ_WRITE without a borrowed host pointer.
        let h = unsafe { (self.api.clCreateBuffer)(self.ctx.0, 1, n, null_mut(), &mut rc) };
        Ok(Buffer(
            Object::new(h, self.api.clReleaseMemObject, rc, "buffer")?,
            n,
        ))
    }
    pub fn write(&self, b: &Buffer, x: &[u8]) -> Result<()> {
        if b.1 != x.len() {
            return Err("upload size mismatch".into());
        }
        self.write_region(b, 0, x)
    }
    pub fn write_region(&self, b: &Buffer, offset: usize, x: &[u8]) -> Result<()> {
        if x.is_empty() || offset.checked_add(x.len()).is_none_or(|end| end > b.1) {
            return Err("upload outside bank".into());
        }
        // SAFETY: blocking operation ends before the source borrow expires.
        status(
            unsafe {
                (self.api.clEnqueueWriteBuffer)(
                    self.queue.0,
                    b.0 .0,
                    1,
                    offset,
                    x.len(),
                    x.as_ptr().cast(),
                    0,
                    null(),
                    null_mut(),
                )
            },
            "upload",
        )
    }
    pub fn read(&self, b: &Buffer) -> Result<Vec<u8>> {
        let mut out = vec![0; b.1];
        // SAFETY: blocking full-buffer read with exclusive output storage.
        status(
            unsafe {
                (self.api.clEnqueueReadBuffer)(
                    self.queue.0,
                    b.0 .0,
                    1,
                    0,
                    b.1,
                    out.as_mut_ptr().cast(),
                    0,
                    null(),
                    null_mut(),
                )
            },
            "read",
        )?;
        Ok(out)
    }
    pub fn fill(&self, b: &Buffer, value: u8) -> Result<()> {
        // SAFETY: OpenCL copies the 1-byte pattern on enqueue.
        status(
            unsafe {
                (self.api.clEnqueueFillBuffer)(
                    self.queue.0,
                    b.0 .0,
                    (&value as *const u8).cast(),
                    1,
                    0,
                    b.1,
                    0,
                    null(),
                    null_mut(),
                )
            },
            "fill",
        )
    }
    pub fn launch(&self, k: &Kernel, x: usize, y: usize, args: &[Arg<'_>]) -> Result<()> {
        let global = [x, y];
        let local = [16usize, 1];
        // SAFETY: exact embedded ABI. Arguments are copied by clSetKernelArg.
        // All referenced buffers remain alive through enqueue. OpenCL retains
        // their resources while the enqueued work is outstanding.
        unsafe {
            for (index, arg) in args.iter().enumerate() {
                let (n, p) = match arg {
                    Arg::Buf(b) => (size_of::<H>(), (&b.0 .0 as *const H).cast()),
                    Arg::U32(v) => (4, (v as *const u32).cast()),
                };
                status(
                    (self.api.clSetKernelArg)(k.0 .0, index as u32, n, p),
                    "set argument",
                )?;
            }
            status(
                (self.api.clEnqueueNDRangeKernel)(
                    self.queue.0,
                    k.0 .0,
                    2,
                    null(),
                    global.as_ptr(),
                    local.as_ptr(),
                    0,
                    null(),
                    null_mut(),
                ),
                "dispatch",
            )
        }
    }
    pub fn finish(&self) -> Result<()> {
        // SAFETY: private queue remains live for this call.
        status(unsafe { (self.api.clFinish)(self.queue.0) }, "finish")
    }
}
