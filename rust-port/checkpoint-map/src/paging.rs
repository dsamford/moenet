//! Minimal Windows x64/ARM64 ABI for advisory reads. The caller owns all
//! borrowed slices until the call returns. No persistent raw pointers.
use std::{ffi::c_void, sync::OnceLock};

#[repr(C)]
#[derive(Default)]
struct SystemInfo {
    arch: u32,
    page: u32,
    min: usize,
    max: usize,
    mask: usize,
    processors: u32,
    kind: u32,
    granularity: u32,
    level: u16,
    revision: u16,
}

#[repr(C)]
#[derive(Default)]
struct Status {
    length: u32,
    load: u32,
    physical: u64,
    available: u64,
    commit_limit: u64,
    available_commit: u64,
    other: [u64; 3],
}

#[repr(C)]
struct Range {
    address: *const u8,
    size: usize,
}

const _: () =
    assert!(size_of::<Status>() == 64 && size_of::<SystemInfo>() == 48 && size_of::<Range>() == 16);

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn GetSystemInfo(info: *mut SystemInfo);
    fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
    fn CreateMutexW(attrs: *const c_void, owned: i32, name: *const u16) -> *mut c_void;
    fn WaitForSingleObject(object: *mut c_void, millis: u32) -> u32;
    fn ReleaseMutex(mutex: *mut c_void) -> i32;
    fn CloseHandle(handle: *mut c_void) -> i32;
    fn PrefetchVirtualMemory(
        process: *mut c_void,
        count: usize,
        spans: *const Range,
        flags: u32,
    ) -> i32;
}

fn snapshot() -> Option<(u64, Status)> {
    static PAGE: OnceLock<u64> = OnceLock::new();
    let page = *PAGE.get_or_init(|| {
        let mut info = SystemInfo::default();
        // SAFETY: initialized, writable, correctly sized SYSTEM_INFO.
        unsafe { GetSystemInfo(&mut info) };
        u64::from(info.page)
    });
    let mut status = Status {
        length: size_of::<Status>() as u32,
        ..Status::default()
    };
    // SAFETY: the initialized MEMORYSTATUSEX includes its required length.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    (ok != 0 && page.is_power_of_two() && status.available <= status.physical)
        .then_some((page, status))
}

/// Page size, physical memory and currently available physical bytes.
pub fn memory() -> Option<(u64, u64, u64)> {
    let (page, status) = snapshot()?;
    Some((page, status.physical, status.available))
}

/// Serialize large host pins across cooperating workers in this Windows
/// session. The raw handle keeps the guard on the thread which acquired it.
pub struct PinGuard(*mut c_void);

impl PinGuard {
    pub fn acquire() -> Option<Self> {
        Self::wait(1000)
    }

    /// Optional storage can try again on the next tensor without adding
    /// a full timeout for every remaining layer.
    pub fn try_acquire() -> Option<Self> {
        Self::wait(0)
    }

    fn wait(milliseconds: u32) -> Option<Self> {
        let name: Vec<_> = "Local\\Moenet.CudaHostPin.1\0".encode_utf16().collect();
        // SAFETY: local NUL-terminated UTF-16 name and default handle security.
        let handle = unsafe { CreateMutexW(std::ptr::null(), 0, name.as_ptr()) };
        if handle.is_null() {
            return None;
        }
        // SAFETY: this handle stays open for the wait. An abandoned mutex
        // grants ownership too. There is no persistent shared state to repair.
        if matches!(
            unsafe { WaitForSingleObject(handle, milliseconds) },
            0 | 0x80
        ) {
            Some(Self(handle))
        } else {
            // SAFETY: acquisition failed. We still own the handle.
            unsafe { CloseHandle(handle) };
            None
        }
    }

    /// Page size, available physical bytes and remaining process commit.
    /// Both limits can change while the driver performs an allocation.
    pub fn headroom(&self) -> Option<(u64, u64, u64)> {
        let (page, s) = snapshot()?;
        (s.available_commit <= s.commit_limit).then_some((page, s.available, s.available_commit))
    }
}

impl Drop for PinGuard {
    fn drop(&mut self) {
        // SAFETY: acquired by this thread and released exactly once.
        unsafe {
            ReleaseMutex(self.0);
            CloseHandle(self.0);
        }
    }
}

/// A failed hint must never prevent demand access or change inference.
pub fn prefetch(slices: &[&[u8]]) -> bool {
    let spans: Vec<_> = slices
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| Range {
            address: s.as_ptr(),
            size: s.len(),
        })
        .collect();
    // SAFETY: the nonempty list and all its borrowed readable ranges live
    // through this call. The API takes an input list, with flags reserved
    // as zero. The current process pseudo-handle is never closed.
    spans.is_empty()
        || unsafe {
            PrefetchVirtualMemory(GetCurrentProcess(), spans.len(), spans.as_ptr(), 0) != 0
        }
}
