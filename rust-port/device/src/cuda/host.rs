//! Page-locked system memory that kernels read through its device address.
use super::{Driver, Handle, Result};
use libloading::Library;
use std::ptr::null_mut;

type Allocate = unsafe extern "system" fn(*mut Handle, usize, u32) -> i32;
type Address = unsafe extern "system" fn(*mut u64, Handle, u32) -> i32;
type Release = unsafe extern "system" fn(Handle) -> i32;
/// CU_MEMHOSTALLOC_DEVICEMAP
const MAPPED: u32 = 2;

pub(super) struct Memory {
    at: Handle,
    bytes: usize,
    #[cfg(feature = "bounds")]
    ptr: u64,
    release: Release,
}

impl Memory {
    /// Called with the context current. The memory and its device address,
    /// or None when the system can't lock that much.
    pub(super) fn allocate(
        api: &Driver,
        lib: &Library,
        bytes: usize,
    ) -> Result<Option<(Self, u64)>> {
        #[cfg(windows)]
        let admission = super::store::Admission::start(u64::MAX)
            .filter(|a| a.room >= bytes as u64)
            .ok_or("insufficient host memory or unavailable telemetry for MTP embeddings")?;
        // SAFETY: signatures follow cuda.h. The device keeps `lib` loaded for
        // as long as it owns this memory.
        unsafe {
            macro_rules! symbol {
                ($name:literal, $ty:ty) => {
                    *lib.get::<$ty>(concat!($name, "\0").as_bytes())
                        .map_err(|e| e.to_string())?
                };
            }
            let allocate = symbol!("cuMemHostAlloc", Allocate);
            let address = symbol!("cuMemHostGetDevicePointer_v2", Address);
            let release = symbol!("cuMemFreeHost", Release);
            let (mut at, mut ptr) = (null_mut(), 0);
            let status = allocate(&mut at, bytes, MAPPED);
            if status == 2 {
                return Ok(None);
            }
            api.check("allocate host buffer", status)?;
            #[cfg(windows)]
            {
                if !admission.safe() {
                    api.check("release unused host buffer", release(at))?;
                    return Err("host memory reserve reached while pinning MTP embeddings".into());
                }
                drop(admission);
            }
            if let Err(e) = api.check("map host buffer", address(&mut ptr, at, 0)) {
                super::cleanup(api.check("release unmapped host buffer", release(at)));
                return Err(e);
            }
            std::ptr::write_bytes(at.cast::<u8>(), 0, bytes);
            #[cfg(feature = "bounds")]
            super::guard::mapped(ptr, bytes);
            let memory = Self {
                at,
                bytes,
                #[cfg(feature = "bounds")]
                ptr,
                release,
            };
            Ok(Some((memory, ptr)))
        }
    }

    /// The caller has waited for every launch that reads this memory.
    pub(super) fn write(&mut self, offset: usize, data: &[u8]) -> Result<()> {
        if offset
            .checked_add(data.len())
            .is_none_or(|end| end > self.bytes)
        {
            return Err("host write exceeds its buffer".into());
        }
        // SAFETY: inside the allocation, which nobody else accesses now.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.at.cast::<u8>().add(offset),
                data.len(),
            );
        }
        Ok(())
    }

    /// Called with the context current, after its last launch has ended.
    pub(super) fn free(self, api: &Driver) {
        #[cfg(feature = "bounds")]
        super::guard::unmapped(self.ptr);
        // SAFETY: allocated by this driver and released once.
        super::cleanup(api.check("release host buffer", unsafe { (self.release)(self.at) }));
    }
}
