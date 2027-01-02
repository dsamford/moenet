//! Intel Xe-HPG, Xe-HPC and Xe2. Use the Khronos ABI and a private
//! in-order queue for complete decoder kernels.
use super::{Driver, Launch, Piece, Result, BYTES, QUEUE, RESERVE};
use crate::copies::Fence;
use libloading::Library;
mod awake;
mod copies;
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
mod peer;
mod store;
use std::{collections::BTreeMap, ops::Range, rc::Rc};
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
    clGetKernelWorkGroupInfo(H,H,u32,usize,H,*mut usize)->i32;
    clSetKernelArg(H,u32,usize,*const c_void)->i32;
    clEnqueueNDRangeKernel(H,H,u32,*const usize,*const usize,*const usize,u32,*const H,*mut H)->i32;
    clEnqueueWriteBuffer(H,H,u32,usize,usize,*const c_void,u32,*const H,*mut H)->i32;
    clEnqueueReadBuffer(H,H,u32,usize,usize,H,u32,*const H,*mut H)->i32;
    clEnqueueFillBuffer(H,H,*const c_void,usize,usize,usize,u32,*const H,*mut H)->i32;
    clEnqueueCopyBuffer(H,H,H,usize,usize,usize,u32,*const H,*mut H)->i32;
    clFlush(H)->i32;
    clFinish(H)->i32;
    clGetEventInfo(H,u32,usize,H,*mut usize)->i32;
    clReleaseEvent(H)->i32;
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Architecture {
    Dg2,
    Pvc,
    Bmg,
    Lnl,
}

impl Architecture {
    fn for_id(id: u32) -> Option<Self> {
        match id {
            0x56a0..=0x56a6 => Some(Self::Dg2),
            0x0bd4..=0x0bdb => Some(Self::Pvc),
            0xe20b | 0xe20c | 0xe211 | 0xe212 | 0xe222 | 0xe223 => Some(Self::Bmg),
            0x64a0 | 0x6420 => Some(Self::Lnl),
            _ => None,
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Dg2 => "xe-hpg-dg2",
            Self::Pvc => "xe-hpc-pvc",
            Self::Bmg => "xe2-bmg",
            Self::Lnl => "xe2-lnl",
        }
    }
    fn dpas_width(self) -> usize {
        match self {
            Self::Dg2 => 8,
            Self::Pvc | Self::Bmg | Self::Lnl => 16,
        }
    }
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
    fn select(index: usize) -> Result<(Self, Architecture, bool)> {
        static API: OnceLock<Result<Api>> = OnceLock::new();
        let a = API.get_or_init(Api::load).as_ref().map_err(Clone::clone)?;
        let mut candidates = Vec::new();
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
                if let Some(arch) = Architecture::for_id(id) {
                    candidates.push((id, arch, d, ext));
                }
            }
        }
        // Keep existing Arc Pro worker ordinals stable on mixed systems.
        candidates.sort_by_key(|&(id, ..)| !matches!(id, 0xe211 | 0xe212 | 0xe223));
        let (id, arch, d, ext) = candidates.into_iter().nth(index)
            .ok_or("requested Intel DG2, PVC, BMG or LNL GPU with cl_intel_device_attribute_query was not found")?;
        eprintln!(
            "Intel GPU {index} PCI=8086:{id:04x} name={} driver={} version={}",
            d.text(0x102b)?,
            d.text(0x102d)?,
            d.text(0x102f)?
        );
        if d.u32(0x1026)? == 0 || d.u32(0x1027)? == 0 || d.u32(0x1028)? == 0 || d.u32(0x100d)? != 64
        {
            return Err("requires available little-endian 64-bit OpenCL GPU with compiler".into());
        }
        for name in [
            "cl_intel_required_subgroup_size",
            "cl_intel_subgroups",
            "cl_khr_subgroups",
            "cl_khr_fp16",
            "cl_khr_integer_dot_product",
        ] {
            if !has(&ext, name) {
                return Err(format!("missing {name}"));
            }
        }
        native_dot(d.u64(0x1073)?, &d.get(0x1075)?)?;
        let sizes = d.get(0x4108)?;
        let fp = d.u64(0x101b)?;
        check_caps(arch, None, fp, &sizes)?;
        // The minimum subgroup width determines the overload, even
        // when the device supports other widths for direct kernels.
        let dpas = has(&ext, "cl_intel_subgroup_matrix_multiply_accumulate")
            && d.u64(0x4256)
                .is_ok_and(|features| check_caps(arch, Some(features), fp, &sizes).is_ok());
        Ok((d, arch, dpas))
    }
}

fn native_dot(bits: u64, properties: &[u8]) -> Result<()> {
    // cl_khr_integer_dot_product. The packed input bit alone does not
    // guarantee hardware acceleration. The first of six cl_bool fields is
    // signed_accelerated in the 4x8BIT_PACKED property, not 8BIT.
    if bits & 1 == 0 || properties.len() != 24 || properties[..4] != 1u32.to_ne_bytes() {
        return Err("Intel native signed packed 4x8 dot unavailable".into());
    }
    Ok(())
}

#[test]
fn packed_signed_dot_requires_actual_acceleration() {
    let mut props = [0; 24];
    props[4] = 1;
    assert!(native_dot(1, &props).is_err());
    props[0] = 1;
    assert!(native_dot(2, &props).is_err());
    assert!(native_dot(3, &props[..4]).is_err());
    assert!(native_dot(1, &props).is_ok());
}

fn has(ext: &str, name: &str) -> bool {
    ext.split_ascii_whitespace().any(|v| v == name)
}
fn check_caps(arch: Architecture, dpas: Option<u64>, fp: u64, sizes: &[u8]) -> Result<()> {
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
    if dpas.is_some() && widths.min() != Some(arch.dpas_width()) {
        return Err("Intel DPAS operand does not match minimum subgroup size".into());
    }
    Ok(())
}

#[test]
fn dpas_requires_correct_fp32_and_architecture_specific_minimum_width() {
    let check_caps =
        |features, fp, sizes: &[u8]| check_caps(Architecture::Bmg, features, fp, sizes);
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

#[test]
fn dpas_signatures_are_bound_to_the_selected_gpu() {
    let widths = |minimum: usize| {
        [16usize, minimum, 32]
            .into_iter()
            .flat_map(usize::to_ne_bytes)
            .collect::<Vec<_>>()
    };
    let fp = 1 | 2 | 4 | 32 | 128;
    for (id, width, arch) in [
        (0x56a0, 8, Architecture::Dg2),
        (0x56a6, 8, Architecture::Dg2),
        (0x0bd5, 16, Architecture::Pvc),
        (0xe20b, 16, Architecture::Bmg),
        (0xe211, 16, Architecture::Bmg),
        (0xe212, 16, Architecture::Bmg),
        (0xe222, 16, Architecture::Bmg),
        (0xe223, 16, Architecture::Bmg),
        (0x64a0, 16, Architecture::Lnl),
        (0x6420, 16, Architecture::Lnl),
    ] {
        assert_eq!(Architecture::for_id(id), Some(arch));
        assert_eq!(arch.dpas_width(), width);
        assert!(check_caps(arch, Some(2), fp, &widths(width)).is_ok());
        assert!(check_caps(arch, Some(2), fp, &widths(24 - width)).is_err());
        assert!(check_caps(arch, None, fp, &widths(24 - width)).is_ok());
        assert!(check_caps(arch, Some(2), fp, &8usize.to_ne_bytes()).is_err());
    }
    for id in [0, 0x56a7, 0x0bd3, 0xe224, 0x100e211] {
        assert_eq!(Architecture::for_id(id), None);
    }
}

struct Entry {
    kernel: Object,
    limit: usize,
}
const XMX_TILE: (&str, u32, u32) = ("xmx-dpas", 64, 64);
const DIRECT: &CStr = c"-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt";
const XMX: &CStr = c"-DMN_INTEL_XMX=1 -cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt";
const XMX8: &CStr =
    c"-DMN_INTEL_XMX=1 -DMN_INTEL_DPAS8=1 -cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt";

fn xmx_source(capable: bool, source: &str) -> bool {
    capable
        && source
            .lines()
            .any(|line| line.trim() == "#ifdef MN_INTEL_XMX")
}

#[test]
fn xmx_geometry_matches_the_guarded_kernel() {
    let source = include_str!("../../device/intel_matrix.cl");
    assert!(xmx_source(true, source));
    assert!(!xmx_source(false, source));
    assert!(!xmx_source(true, "#ifdef MN_INTEL_XMX_OTHER"));
    let (_, columns, threads) = XMX_TILE;
    assert_eq!(columns, threads);
    assert_eq!(threads / 16, 4);
    assert_eq!(threads / 8, 8);
    assert!(source.contains(&format!("reqd_work_group_size({threads},1,1)")));
    assert!(source.contains("intel_sub_group_i8_i8_matrix_mad_k32("));
    assert!(XMX.to_bytes().ends_with(DIRECT.to_bytes()));
    assert!(XMX8.to_bytes().ends_with(DIRECT.to_bytes()));
    assert_eq!(BYTES, 128);
    assert!(source.contains("mn_parameters params)"));
    assert!(source.contains("intel_reqd_sub_group_size(MN_XMX_SIMD)"));
    assert_eq!(
        source
            .matches("intel_sub_group_i8_i8_matrix_mad_k32(")
            .count(),
        4
    );
}

pub(super) struct Host {
    awake: awake::Policy,
    api: &'static Api,
    name: String,
    device: H,
    queue: Object,
    ctx: Object,
    program: Object,
    architecture: Architecture,
    xmx: bool,
    kernels: BTreeMap<String, Entry>,
    allocations: Vec<Object>,
    store: store::Store,
    stage: copies::Stage,
    limit: usize,
    remaining: usize,
    queued: usize,
    #[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
    links: BTreeMap<H, Option<peer::Link>>,
}
impl Drop for Host {
    fn drop(&mut self) {
        // Stop the independent timer before draining the decoder queue.
        self.awake = awake::Policy::Off;
        // SAFETY: drain every submitted command before releasing its storage.
        let drained = unsafe { (self.api.clFinish)(self.queue.0) } == 0;
        self.store.close(self.ctx.0, drained);
        self.stage.close(self.ctx.0, drained);
    }
}

impl Host {
    pub(super) fn open(ordinal: usize, source: &[u8]) -> Result<Self> {
        let src = std::str::from_utf8(source).map_err(|_| "invalid OpenCL source")?;
        if src.contains('\0') {
            return Err("invalid OpenCL string".into());
        }
        let (d, architecture, capable) = Device::select(ordinal)?;
        let awake = awake::Policy::from_env(&d, architecture)?;
        let mut xmx = xmx_source(capable, src);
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

            let a = api;
            let p = Object::new(
                (a.clCreateProgramWithSource)(ctx.0, 1, &src.as_ptr().cast(), &src.len(), &mut rc),
                a.clReleaseProgram,
                rc,
                "program",
            )?;
            let options = match (xmx, architecture) {
                (false, _) => DIRECT,
                (true, Architecture::Dg2) => XMX8,
                (true, _) => XMX,
            };
            rc = (a.clBuildProgram)(p.0, 1, &device, options.as_ptr(), None, null_mut());
            if rc != 0 && xmx {
                // Some older compilers reject the selected overload. Preserve
                // direct execution but reject all explicit matrix requests.
                let log = info(|n, ptr, len| {
                    (a.clGetProgramBuildInfo)(p.0, device, 0x1183, n, ptr, len)
                })?;
                eprintln!(
                    "Intel XMX kernel compilation failed ({rc}), disabling matrix: {}",
                    String::from_utf8_lossy(&log).trim_end_matches('\0')
                );
                xmx = false;
                rc = (a.clBuildProgram)(p.0, 1, &device, DIRECT.as_ptr(), None, null_mut());
            }
            if rc != 0 {
                let log = info(|n, ptr, len| {
                    (a.clGetProgramBuildInfo)(p.0, device, 0x1183, n, ptr, len)
                })?;
                return Err(format!(
                    "Intel OpenCL build failed ({rc}) {}",
                    String::from_utf8_lossy(&log).trim_end_matches('\0')
                ));
            }

            let mut host = Self {
                awake,
                api,
                device,
                ctx,
                queue,
                program: p,
                xmx,
                architecture,
                name: d.text(0x102b)?,
                allocations: vec![],
                store: store::Store::default(),
                stage: copies::Stage::default(),
                kernels: BTreeMap::new(),
                limit: d.u64(0x1010)? as usize,
                remaining: (d.u64(0x101f)? as usize).saturating_sub(RESERVE),
                queued: 0,
                #[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
                links: BTreeMap::new(),
            };
            if xmx {
                // The runtime must also honor the required SIMD and local
                // sizes in the actual kernel, beyond advertising features.
                match host.entry("matrix_project") {
                    Ok(entry) if entry.limit >= XMX_TILE.2 as usize => {}
                    Ok(_) => {
                        host.xmx = false;
                        eprintln!("Intel XMX workgroup limit too small, disabling matrix");
                    }
                    Err(e) => {
                        host.xmx = false;
                        eprintln!("Intel XMX kernel unavailable, disabling matrix: {e}");
                    }
                }
            }
            eprintln!(
                "Intel arch={} direct=SIMD16-dp4a fp16=storage fp32=strict xmx={} dpas_sg={} params=by-value-{BYTES}",
                architecture.label(),
                if host.xmx { "s8-k32-m1/2/4/8" } else { "off" },
                if host.xmx { architecture.dpas_width() } else { 0 }
            );
            Ok(host)
        }
    }

    fn entry(&mut self, name: &str) -> Result<&Entry> {
        if !self.kernels.contains_key(name) {
            let symbol = CString::new(name).map_err(|_| "bad kernel name")?;
            let a = self.api;
            // SAFETY: program, device and compiler ABI match. All output
            // pointers address objects of size_t with the required alignment.
            unsafe {
                let mut rc = 0;
                let k = Object::new(
                    (a.clCreateKernel)(self.program.0, symbol.as_ptr(), &mut rc),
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
                let expected = if name == "matrix_project" {
                    self.architecture.dpas_width()
                } else {
                    16
                };
                if size != expected {
                    return Err(format!(
                        "invalid compiler subgroup size {size}, expected {expected}"
                    ));
                }

                let mut limit = 0usize;
                status(
                    (a.clGetKernelWorkGroupInfo)(
                        k.0,
                        self.device,
                        0x11b0,
                        size_of::<usize>(),
                        (&mut limit as *mut usize).cast(),
                        null_mut(),
                    ),
                    "kernel workgroup",
                )?;
                self.kernels
                    .insert(name.to_string(), Entry { kernel: k, limit });
            }
        }
        Ok(&self.kernels[name])
    }
}

impl Driver for Host {
    fn unallocated(&self) -> Option<usize> {
        Some(self.remaining)
    }
    fn flush(&mut self) -> Result<()> {
        // SAFETY: the private queue outlives all submitted operations.
        status(unsafe { (self.api.clFlush)(self.queue.0) }, "flush")
    }
    #[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
    fn peer_copy(&mut self, src: &mut dyn Driver, copy: super::PeerCopy) -> Result<bool> {
        let Some(src) = (src as &mut dyn std::any::Any).downcast_mut::<Self>() else {
            return Ok(false);
        };
        if self.device == src.device {
            return Ok(false);
        }
        self.awake.pause();
        src.awake.pause();
        // Root device handles are stable. A reopened source can use the
        // same handle with a new context. Never address an old import on it.
        if !self.links.contains_key(&src.device)
            || self.links[&src.device]
                .as_ref()
                .is_some_and(|link| link.source_ctx != src.ctx.0)
        {
            if let Some(Some(link)) = self.links.get_mut(&src.device) {
                link.wait()?;
            }
            let link = peer::Link::open(self, src);
            self.links.insert(src.device, link);
        }
        let Some(Some(link)) = self.links.get_mut(&src.device) else {
            return Ok(false);
        };
        link.submit(self.queue.0, self.allocations[copy.dst].0, src, copy)?;
        Ok(true)
    }
    fn copy_out(&mut self, id: usize, region: Range<usize>) -> Result<Option<Rc<Piece>>> {
        self.send_piece(id, region)
    }
    fn copy_in(&mut self, id: usize, region: Range<usize>, data: &[u8]) -> Result<()> {
        self.receive_piece(id, region, data)
    }
    fn join_host(&mut self, block: &Rc<super::shared::HostBlock>) -> Result<Option<usize>> {
        self.join_block(block)
    }
    fn copy_own(
        &mut self,
        from: super::window::Place,
        to: super::window::Place,
        bytes: usize,
    ) -> Result<Box<dyn Fence>> {
        self.within(from, to, bytes)
    }
    fn name(&self) -> &str {
        &self.name
    }
    fn architecture(&self) -> Option<&'static str> {
        Some(self.architecture.label())
    }
    fn matrix_info(&self) -> Option<(&'static str, u32, u32)> {
        self.xmx.then_some(XMX_TILE)
    }
    fn pci(&self) -> Option<String> {
        let d = Device(self.api, self.device);
        if !has(&d.text(0x1030).ok()?, "cl_khr_pci_bus_info") {
            return None;
        }
        // CL_DEVICE_PCI_BUS_INFO_KHR is four native cl_uint fields.
        let words: [u8; 16] = d.get(0x410f).ok()?.try_into().ok()?;
        let [domain, bus, device, function] = std::array::from_fn(|i| {
            u32::from_ne_bytes(words[4 * i..4 * i + 4].try_into().unwrap())
        });
        (domain <= 0xffff && bus <= 0xff && device < 32 && function < 8)
            .then(|| format!("{domain:04x}:{bus:02x}:{device:02x}.{function:x}"))
    }
    fn max_allocation(&self) -> usize {
        self.limit
    }
    fn allocate(&mut self, bytes: usize, clear: bool) -> Result<()> {
        self.awake.pause();
        if bytes > self.limit || bytes > self.remaining {
            return Err(format!(
                "Intel GPU buffer too large, allocation limit {} remaining {}",
                self.limit, self.remaining
            ));
        }
        let mut rc = 0;
        let a = self.api;
        // SAFETY: private, device-owned read/write allocation. OpenCL
        // takes a copy of the one-byte fill pattern before returning.
        unsafe {
            let buf = Object::new(
                (a.clCreateBuffer)(self.ctx.0, 1, bytes, null_mut(), &mut rc),
                a.clReleaseMemObject,
                rc,
                "device allocation",
            )?;
            if clear {
                status(
                    (a.clEnqueueFillBuffer)(
                        self.queue.0,
                        buf.0,
                        (&0u8 as *const u8).cast(),
                        1,
                        0,
                        bytes,
                        0,
                        null(),
                        null_mut(),
                    ),
                    "initial clear",
                )?;
            }
            self.allocations.push(buf);
        }
        self.remaining -= bytes;
        Ok(())
    }
    fn write(&mut self, id: usize, region: Range<usize>, data: &[u8]) -> Result<()> {
        self.awake.pause();
        // SAFETY: checked host and GPU byte extents. CL_TRUE completes the
        // transfer and all earlier work before the source borrow expires.
        status(
            unsafe {
                (self.api.clEnqueueWriteBuffer)(
                    self.queue.0,
                    self.allocations[id].0,
                    1,
                    region.start,
                    data.len(),
                    data.as_ptr().cast(),
                    0,
                    null(),
                    null_mut(),
                )
            },
            "upload",
        )?;
        self.queued = 0;
        Ok(())
    }
    fn read(&mut self, id: usize, region: Range<usize>, dst: &mut [u8]) -> Result<()> {
        // SAFETY: the wrapper has checked that the region has dst's length.
        unsafe { self.read_to(id, region, dst.as_mut_ptr()) }
    }
    fn store(&mut self, bytes: usize) -> Result<bool> {
        self.awake.pause();
        self.store.add(self.api, self.ctx.0, self.device, bytes)
    }
    fn store_save(
        &mut self,
        id: usize,
        region: Range<usize>,
        block: usize,
        at: usize,
    ) -> Result<()> {
        // SAFETY: both ranges are checked. The blocking read comes after
        // every earlier copy from this block in the in-order queue.
        unsafe { self.read_to(id, region, self.store.at(block, at).cast()) }
    }
    fn store_load(
        &mut self,
        id: usize,
        region: Range<usize>,
        block: usize,
        at: usize,
    ) -> Result<()> {
        self.admit()?;
        // SAFETY: both ranges are checked. The in-order queue runs the copy
        // between earlier and later launches. Blocks only change in
        // `store_save`, which waits for it, and live until the queue drains.
        status(
            unsafe {
                (self.api.clEnqueueWriteBuffer)(
                    self.queue.0,
                    self.allocations[id].0,
                    0,
                    region.start,
                    region.len(),
                    self.store.at(block, at),
                    0,
                    null(),
                    null_mut(),
                )
            },
            "load kept weights",
        )?;
        self.queued += 1;
        Ok(())
    }
    fn enqueue(&mut self, call: Launch<'_>) -> Result<()> {
        if call.name == "matrix_project" && (!self.xmx || call.threads != XMX_TILE.2) {
            return Err("Intel XMX unavailable or incorrect workgroup size".into());
        }
        self.admit()?;
        let entry = self.entry(call.name)?;
        let local = call.threads as usize;
        if local > entry.limit {
            return Err(format!(
                "{} requires {local} threads, compiled limit {}",
                call.name, entry.limit
            ));
        }
        let kernel = entry.kernel.0;
        let buffers = [
            self.allocations[call.arena].0,
            self.allocations[call.weights].0,
        ];
        let global = local * call.groups as usize;
        let a = self.api;
        // SAFETY: clSetKernelArg copies the two handles and 32-u32 struct.
        // The in-order queue snapshots all argument values on enqueue.
        // The host retains the referenced buffers until the queue drains.
        unsafe {
            for (i, b) in buffers.iter().enumerate() {
                status(
                    (a.clSetKernelArg)(kernel, i as u32, size_of::<H>(), (b as *const H).cast()),
                    "bind buffer",
                )?;
            }
            status(
                (a.clSetKernelArg)(kernel, 2, BYTES, call.params.as_ptr().cast()),
                "bind parameters",
            )?;
            status(
                (a.clEnqueueNDRangeKernel)(
                    self.queue.0,
                    kernel,
                    1,
                    null(),
                    &global,
                    &local,
                    0,
                    null(),
                    null_mut(),
                ),
                "dispatch",
            )?;
            self.queued += 1;
            Ok(())
        }
    }
    fn finish(&mut self) -> Result<()> {
        let had_work = self.queued != 0;
        self.drain()?;
        if had_work {
            self.awake.idle();
        }
        Ok(())
    }
}

impl Host {
    /// Make room for one more queued command.
    fn admit(&mut self) -> Result<()> {
        if self.queued >= QUEUE {
            // Internal backpressure is not a completed batch.
            self.drain()?;
        }
        if self.queued == 0 {
            self.awake.begin(self.api, self.ctx.0, self.device);
        }
        Ok(())
    }
    /// # Safety
    /// `dst` has room for the whole region and nothing else uses it.
    unsafe fn read_to(&mut self, id: usize, region: Range<usize>, dst: *mut u8) -> Result<()> {
        let previous_batch = self.awake.pause_for_read();
        // SAFETY: CL_TRUE read of a checked region into exclusive host memory.
        status(
            unsafe {
                (self.api.clEnqueueReadBuffer)(
                    self.queue.0,
                    self.allocations[id].0,
                    1,
                    region.start,
                    region.len(),
                    dst.cast(),
                    0,
                    null(),
                    null_mut(),
                )
            },
            "readback",
        )?;
        if self.queued != 0 {
            self.awake.idle();
        } else if let Some(batch) = previous_batch {
            // Further transfers must not renew the 900 ms window.
            self.awake.resume(batch);
        }
        self.queued = 0;
        Ok(())
    }
    fn drain(&mut self) -> Result<()> {
        // SAFETY: the queue and referenced buffers remain live.
        status(unsafe { (self.api.clFinish)(self.queue.0) }, "finish")?;
        self.queued = 0;
        Ok(())
    }
}
