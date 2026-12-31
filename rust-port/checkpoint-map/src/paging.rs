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
    // Total/available page file, total/available virtual, extended virtual.
    other: [u64; 5],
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
    fn PrefetchVirtualMemory(
        process: *mut c_void,
        count: usize,
        spans: *const Range,
        flags: u32,
    ) -> i32;
}

/// Page size, physical memory and currently available physical bytes.
pub fn memory() -> Option<(u64, u64, u64)> {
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
    (ok != 0 && page.is_power_of_two() && status.available <= status.physical).then_some((
        page,
        status.physical,
        status.available,
    ))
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
