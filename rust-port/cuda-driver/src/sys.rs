//! Driver ABI from the CUDA 13.2 cuda.h. No toolkit needed at build time.
use libloading::Library;
use std::ffi::{c_char, c_void, CStr};
use std::sync::OnceLock;

#[cfg(feature = "bounds")]
#[path = "bounds.rs"]
mod bounds;
#[cfg(all(test, feature = "bounds"))]
#[path = "bounds_tests.rs"]
mod bounds_tests;
#[cfg(feature = "bounds")]
#[path = "guard.rs"]
pub mod guard;

pub type Handle = *mut c_void;
type Status = i32;

#[cfg(all(windows, target_arch = "x86_64"))]
fn library() -> Result<Library, String> {
    use libloading::os::windows::{Library as WinLibrary, LOAD_LIBRARY_SEARCH_SYSTEM32};
    // SAFETY: bind the installed NVIDIA driver in System32 only.
    unsafe { WinLibrary::load_with_flags("nvcuda.dll", LOAD_LIBRARY_SEARCH_SYSTEM32) }
        .map(Into::into)
        .map_err(|e| format!("CUDA driver unavailable: {e}"))
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn library() -> Result<Library, String> {
    // SAFETY: the process must use a trusted system driver search path.
    unsafe { Library::new("libcuda.so.1") }.map_err(|e| format!("CUDA driver unavailable: {e}"))
}

#[cfg(not(all(any(windows, target_os = "linux"), target_arch = "x86_64")))]
fn library() -> Result<Library, String> {
    Err("CUDA backend requires x86-64 Windows or Linux".into())
}

macro_rules! driver {
    ($($name:ident : $symbol:ident($($param:ty),*)),* $(,)?)=>{
        pub struct Driver{
            $(pub $name:unsafe extern "system" fn($($param),*)->Status,)*
            _module:Library,
        }
        impl Driver {
            fn load()->Result<Self,String>{
                let lib=library()?;
                // SAFETY: the listed signatures use the exact exported names and
                // calling convention. The library guard outlives all calls.
                let driver = unsafe {
                    Self{
                        $($name:*lib.get::<unsafe extern "system" fn($($param),*)->Status>(
                            stringify!($symbol).as_bytes()
                        ).map_err(|_|concat!("missing CUDA driver symbol ",stringify!($symbol)))?,)*
                        _module:lib,
                    }
                };
                #[cfg(feature = "bounds")]
                let driver = if guard::armed() {
                    let (mut driver, lib) = (driver, library()?);
                    guard::wrap(&mut driver, &lib)?;
                    driver
                } else {
                    driver
                };
                Ok(driver)
            }
        }
    };
}

driver! {
    init: cuInit(u32),
    error_name: cuGetErrorName(Status,*mut *const c_char),
    device: cuDeviceGet(*mut i32,i32),
    name: cuDeviceGetName(*mut c_char,i32,i32),
    attribute: cuDeviceGetAttribute(*mut i32,i32,i32),
    create: cuCtxCreate_v2(*mut Handle,u32,i32),
    destroy: cuCtxDestroy_v2(Handle),
    push: cuCtxPushCurrent_v2(Handle),
    pop: cuCtxPopCurrent_v2(*mut Handle),
    sync: cuCtxSynchronize(),
    load_module: cuModuleLoadData(*mut Handle,*const c_void),
    function: cuModuleGetFunction(*mut Handle,Handle,*const c_char),
    info: cuMemGetInfo_v2(*mut usize,*mut usize),
    alloc: cuMemAlloc_v2(*mut u64,usize),
    free: cuMemFree_v2(u64),
    upload: cuMemcpyHtoD_v2(u64,*const c_void,usize),
    download: cuMemcpyDtoH_v2(*mut c_void,u64,usize),
    launch: cuLaunchKernel(Handle,u32,u32,u32,u32,u32,u32,u32,Handle,*mut *mut c_void,*mut *mut c_void),
}

impl Driver {
    pub fn get() -> Result<&'static Self, String> {
        static API: OnceLock<Result<Driver, String>> = OnceLock::new();
        API.get_or_init(Self::load).as_ref().map_err(Clone::clone)
    }

    pub fn check(&self, op: &str, code: Status) -> Result<(), String> {
        if code == 0 {
            return Ok(());
        }
        let mut name = std::ptr::null();
        // SAFETY: the driver returns a static nul-terminated name on success.
        let label = unsafe {
            if (self.error_name)(code, &mut name) == 0 && !name.is_null() {
                CStr::from_ptr(name).to_str().unwrap_or("unknown")
            } else {
                "unknown"
            }
        };
        Err(format!("CUDA {op}: {label} ({code})"))
    }
}
