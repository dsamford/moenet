//! HIP 7.1 module API for a single, synchronous worker. All pointers and
//! launch records are private. The CLI owns this context for its lifetime.
use super::{io, Batch, Format, Group, Result, Shape};
use libloading::Library;
use std::{
    ffi::{c_char, c_void, CStr},
    fs::File,
    io::Read,
    ptr::{from_mut, null_mut},
};

const ARCH: &str = env!("MOENET_HIP_ARCH");
const OBJECT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/experts.hsaco"));
type Ptr = *mut c_void;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn library() -> Result<Library> {
    // SAFETY: rely on the operator's trusted ROCm 7 installation.
    unsafe { Library::new("libamdhip64.so.7") }.map_err(|e| format!("HIP 7 unavailable: {e}"))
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
            _module:Library,
        }
        impl Api {
            fn new()->Result<Self>{
                let lib=library()?;
                // SAFETY: signatures from hip_runtime_api.h. Keep the library
                // alive until all the handles in Runtime have been released.
                unsafe {Ok(Self{
                    $($name:*lib.get::<unsafe extern "C" fn($($ty),*)->$out>(stringify!($symbol).as_bytes())
                        .map_err(|_|concat!("missing HIP symbol ",stringify!($symbol)))?,)*
                    _module:lib,
                })}
            }
        }
    };
}
hip_api! {
    init:hipInit(u32)->i32,
    set:hipSetDevice(i32)->i32,
    name:hipDeviceGetName(*mut c_char,i32,i32)->i32,
    version:hipRuntimeGetVersion(*mut i32)->i32,
    error:hipGetErrorName(i32)->*const c_char,
    memory:hipMemGetInfo(*mut usize,*mut usize)->i32,
    load:hipModuleLoadData(*mut Ptr,*const c_void)->i32,
    function:hipModuleGetFunction(*mut Ptr,Ptr,*const c_char)->i32,
    unload:hipModuleUnload(Ptr)->i32,
    alloc:hipMalloc(*mut Ptr,usize)->i32,
    free:hipFree(Ptr)->i32,
    copy:hipMemcpy(Ptr,*const c_void,usize,i32)->i32,
    launch:hipModuleLaunchKernel(Ptr,u32,u32,u32,u32,u32,u32,u32,Ptr,*mut Ptr,*mut Ptr)->i32,
    sync:hipDeviceSynchronize()->i32,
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

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Plan {
    weights: Ptr,
    input: Ptr,
    codes: Ptr,
    scales: Ptr,
    output: Ptr,
    groups: Ptr,
    k: u32,
    n: u32,
    used: u32,
    format: u32,
    down: u32,
    count: u32,
}
const _: () = assert!(size_of::<Plan>() == 72 && std::mem::offset_of!(Plan, k) == 48);

#[derive(Clone, Copy)]
struct Allocation {
    addr: Ptr,
    bytes: usize,
}
struct Runtime {
    api: Api,
    module: Ptr,
    allocations: Vec<Allocation>,
}
impl Drop for Runtime {
    fn drop(&mut self) {
        // SAFETY: synchronize any in-flight work after an early error. Each
        // successful allocation belongs to this runtime exactly once.
        unsafe {
            (self.api.sync)();
            for allocation in self.allocations.drain(..) {
                (self.api.free)(allocation.addr);
            }
            if !self.module.is_null() {
                (self.api.unload)(self.module);
            }
        }
    }
}

fn projection(s: Shape, arch: &str) -> Result<(&'static CStr, &'static str)> {
    match arch {
        "gfx950" if s.matrix => return Err("gfx950 requires dot, no emulated matrix path".into()),
        "gfx950" | "gfx1201" => {}
        _ => return Err("rebuild with MOENET_HIP_TARGET=gfx950 or gfx1201".into()),
    }
    Ok(match (s.format, s.matrix) {
        (Format::F16, _) => (c"floating", "fp16-fma"),
        (Format::Mx, true) => (c"matrix_mx", "wmma"),
        (Format::Q8, true) => (c"matrix_q8", "wmma"),
        (Format::Mx, false) => (c"dot_mx", "dot"),
        (Format::Q8, false) => (c"dot_q8", "dot"),
    })
}

impl Runtime {
    fn open(ordinal: i32, needed: usize) -> Result<Self> {
        if std::env::var_os("HSA_OVERRIDE_GFX_VERSION").is_some() {
            return Err("native qualification excludes architecture overrides".into());
        }
        let api = Api::new()?;
        let mut module = null_mut();
        let mut name = [0u8; 256];
        let (mut version, mut free, mut total) = (0, 0, 0);
        // SAFETY: all output buffers are valid. Only the code object built
        // from the included HIP source is passed to the module loader.
        unsafe {
            api.check("initialize", (api.init)(0))?;
            api.check("select device", (api.set)(ordinal))?;
            api.check(
                "device name",
                (api.name)(name.as_mut_ptr().cast(), name.len() as i32, ordinal),
            )?;
            api.check("runtime version", (api.version)(&mut version))?;
            api.check("memory", (api.memory)(&mut free, &mut total))?;
            if needed.saturating_add(2 << 30) > free {
                return Err("insufficient free HIP memory with 2 GiB reserve".into());
            }
            api.check(
                "load native image",
                (api.load)(&mut module, OBJECT.as_ptr().cast()),
            )?;
        }
        let end = name.iter().position(|&b| b == 0).unwrap_or(name.len());
        eprintln!(
            "HIP {version} device={ordinal} {} target={ARCH} free={free}",
            String::from_utf8_lossy(&name[..end])
        );
        Ok(Self {
            api,
            module,
            allocations: Vec::new(),
        })
    }
    fn function(&self, symbol: &CStr) -> Result<Ptr> {
        let mut handle = null_mut();
        // SAFETY: module is live and the symbol name is terminated.
        self.api.check("resolve kernel", unsafe {
            (self.api.function)(&mut handle, self.module, symbol.as_ptr())
        })?;
        Ok(handle)
    }
    fn alloc(&mut self, bytes: usize) -> Result<Allocation> {
        let mut addr = null_mut();
        // SAFETY: HIP writes a fresh allocation to the provided output.
        self.api
            .check("allocate", unsafe { (self.api.alloc)(&mut addr, bytes) })?;
        let block = Allocation { addr, bytes };
        self.allocations.push(block);
        Ok(block)
    }
    fn upload(&self, dst: Allocation, offset: usize, bytes: &[u8]) -> Result<()> {
        if offset > dst.bytes || bytes.len() > dst.bytes - offset {
            return Err("invalid HIP upload range".into());
        }
        // SAFETY: checked device range and a synchronous read of bytes.
        self.api.check("upload", unsafe {
            (self.api.copy)(
                dst.addr.wrapping_byte_add(offset),
                bytes.as_ptr().cast(),
                bytes.len(),
                1,
            )
        })
    }
    fn read(&self, src: Allocation, bytes: usize) -> Result<Vec<u8>> {
        if bytes > src.bytes {
            return Err("invalid HIP read range".into());
        }
        let mut out = vec![0u8; bytes];
        // SAFETY: synchronize before copying into the exact host extent.
        unsafe {
            self.api.check("synchronize", (self.api.sync)())?;
            self.api.check(
                "readback",
                (self.api.copy)(out.as_mut_ptr().cast(), src.addr, bytes, 2),
            )?;
        }
        Ok(out)
    }
    fn launch(&self, func: Ptr, mut plan: Plan, x: usize, y: usize) -> Result<()> {
        let mut params = [from_mut(&mut plan).cast()];
        // SAFETY: all resolved entries take one by-value Plan with the
        // checked C layout. The runtime copies its arguments at launch.
        // This private queue stays alive until synchronization and readback.
        self.api.check("launch", unsafe {
            (self.api.launch)(
                func,
                x as u32,
                y as u32,
                1,
                256,
                1,
                1,
                0,
                null_mut(),
                params.as_mut_ptr(),
                null_mut(),
            )
        })
    }
}

pub(super) struct Operator {
    rt: Runtime,
    shape: Shape,
    bank: Allocation,
    input: Allocation,
    hidden: Allocation,
    output: Allocation,
    codes: Allocation,
    scales: Allocation,
    groups: Allocation,
    project: Ptr,
    prepare: Ptr,
}
impl Operator {
    pub(super) fn load(shape: Shape, ordinal: i32, file: &mut File) -> Result<Self> {
        let (entry, path) = projection(shape, ARCH)?;
        let s = shape;
        let jobs = s.jobs();
        let hidden_bytes = 4 * jobs * s.n;
        let output_bytes = 4 * jobs * s.k;
        let input_bytes = 4 * s.rows * s.k;
        let groups_bytes = jobs * size_of::<Group>();
        // Scratch serves first as a raw matrix, then as activation codes.
        let coded = s.format != Format::F16;
        let code_bytes = if coded { s.bytes().max(jobs * s.n) } else { 4 };
        let scale_bytes = if coded { jobs * s.n / 32 * 4 } else { 4 };
        let needed = s.bank()
            + hidden_bytes
            + output_bytes
            + input_bytes
            + groups_bytes
            + code_bytes
            + scale_bytes;
        let mut rt = Runtime::open(ordinal, needed)?;
        let output = rt.alloc(output_bytes)?;
        let probe = rt.function(c"identify")?;
        rt.launch(
            probe,
            Plan {
                output: output.addr,
                ..Plan::default()
            },
            1,
            1,
        )?;
        let identity = rt.read(output, 8)?;
        let target = u32::from_le_bytes(identity[..4].try_into().unwrap());
        let wave = u32::from_le_bytes(identity[4..].try_into().unwrap());
        if !matches!(
            (ARCH, target, wave),
            ("gfx1201", 1201, 32) | ("gfx950", 950, 64)
        ) {
            return Err("unexpected native HIP target or wave size".into());
        }
        eprintln!("{shape:?} wave={wave} path={path}");
        let project = rt.function(entry)?;
        let prepare = rt.function(if coded { c"pack" } else { c"activation" })?;
        let bank = rt.alloc(s.bank())?;
        let input = rt.alloc(input_bytes)?;
        let hidden = rt.alloc(hidden_bytes)?;
        let codes = rt.alloc(code_bytes)?;
        let scales = rt.alloc(scale_bytes)?;
        let groups = rt.alloc(groups_bytes)?;
        let retile = rt.function(c"retile")?;
        let mut raw = vec![0; s.bytes()];
        for i in 0..2 * s.experts {
            io(file.read_exact(&mut raw))?;
            s.validate_matrix(&raw)?;
            if coded {
                rt.upload(codes, 0, &raw)?;
                let (k, n) = if i % 2 == 0 { (s.k, s.n) } else { (s.n, s.k) };
                rt.launch(
                    retile,
                    Plan {
                        weights: codes.addr,
                        output: bank.addr,
                        format: s.format as u32,
                        k: k as u32,
                        n: n as u32,
                        count: i as u32,
                        ..Plan::default()
                    },
                    (k * n / 32).div_ceil(256),
                    1,
                )?;
            } else {
                rt.upload(bank, i * s.bytes(), &raw)?;
            }
        }
        // SAFETY: finish staging before the first timed request uses scratch.
        rt.api
            .check("retile completion", unsafe { (rt.api.sync)() })?;
        Ok(Self {
            rt,
            shape,
            bank,
            input,
            hidden,
            output,
            codes,
            scales,
            groups,
            project,
            prepare,
        })
    }

    pub(super) fn run(&self, b: &Batch) -> Result<Vec<u8>> {
        let s = self.shape;
        let rt = &self.rt;
        rt.upload(self.input, 0, &b.latent)?;
        // SAFETY: Group contains only initialized u32 fields, no padding.
        let records = unsafe {
            std::slice::from_raw_parts(
                b.groups.as_ptr().cast::<u8>(),
                std::mem::size_of_val(b.groups.as_slice()),
            )
        };
        rt.upload(self.groups, 0, records)?;
        let mut plan = Plan {
            weights: self.bank.addr,
            input: self.input.addr,
            codes: self.codes.addr,
            scales: self.scales.addr,
            output: self.hidden.addr,
            groups: self.groups.addr,
            k: s.k as u32,
            n: s.n as u32,
            used: s.used as u32,
            format: s.format as u32,
            down: 0,
            count: s.rows as u32,
        };
        for down in [false, true] {
            if down {
                plan.down = 1;
                plan.count = s.jobs() as u32;
                plan.input = self.hidden.addr;
                plan.output = self.output.addr;
                std::mem::swap(&mut plan.k, &mut plan.n);
            }
            if s.format != Format::F16 {
                rt.launch(
                    self.prepare,
                    plan,
                    (plan.k as usize * plan.count as usize / 32).div_ceil(256),
                    1,
                )?;
            } else if down {
                let act = Plan {
                    output: self.hidden.addr,
                    ..plan
                };
                rt.launch(self.prepare, act, (s.jobs() * s.n).div_ceil(256), 1)?;
            }
            rt.launch(self.project, plan, plan.n as usize / 16, b.groups.len())?;
        }
        rt.read(self.output, self.output.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dispatch_never_emulates_missing_instructions() {
        let mut s = Shape {
            k: 768,
            n: 4096,
            rows: 1,
            used: 1,
            experts: 1,
            format: Format::Mx,
            matrix: true,
        };
        for fmt in [Format::Mx, Format::Q8, Format::F16] {
            s.format = fmt;
            assert!(projection(s, "gfx950").is_err());
            assert!(projection(s, "gfx1100").is_err());
            assert_eq!(
                projection(s, "gfx1201").unwrap().1,
                if fmt == Format::F16 {
                    "fp16-fma"
                } else {
                    "wmma"
                }
            );
            s.matrix = false;
            assert!(projection(s, "gfx950").is_ok());
            s.matrix = true;
        }
    }
}
