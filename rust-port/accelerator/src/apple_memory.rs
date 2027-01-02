//! Memory that a GPU on Apple Silicon may still take. It shares the memory
//! with macOS and every program, so Metal's own figures are not enough.

/// What every caller of `free_bytes` leaves free by itself: HEADROOM in the
/// device crate and the same in the controller's offer. If that changes,
/// this has to change too, or the reserve below is no longer the whole.
const LEFT_BY_CALLERS: u64 = 2 << 30;

/// The start of `vm_statistics64`, up to what the kernel calls revision 1.
#[repr(C)]
#[derive(Default)]
struct Pages {
    free: u32,
    _active_inactive_wired: [u32; 3],
    _counters: [u64; 9],
    purgeable: u32,
    speculative: u32,
    _compressor: [u64; 4],
    _compressed_throttled: [u32; 2],
    external: u32,
    _internal: u32,
    _uncompressed: u64,
}
const WORDS: usize = size_of::<Pages>() / size_of::<u32>();

/// Bytes that macOS can hand out without swapping: unused pages, cached
/// files, and memory that programs marked as discardable. Pages read ahead
/// count as free and as file pages in the kernel, but only once here.
fn available(pages: &Pages, page: u64, total: u64) -> u64 {
    let count = u64::from(pages.free.saturating_sub(pages.speculative))
        + u64::from(pages.external)
        + u64::from(pages.purgeable);
    count.saturating_mul(page).min(total)
}

/// Left for macOS and other programs: 1/16 of the memory, at least 4 GiB.
fn reserve(total: u64) -> u64 {
    (total / 16).max(4 << 30)
}

/// What one GPU process may plan with. `recommended` is Metal's limit for
/// the GPU and `allocated` what this process already took from it.
pub(super) fn budget(recommended: u64, allocated: u64, available: u64, total: u64) -> u64 {
    let more = reserve(total) - LEFT_BY_CALLERS;
    recommended
        .saturating_sub(allocated)
        .min(available.saturating_sub(more))
}

/// The same for builds with `driver-tests`: 512 MiB stay free, and callers
/// get back what they leave free by themselves. Never for a model.
#[cfg(any(target_os = "macos", apple_emulated))]
pub(super) fn small_test(free: u64, available: u64) -> u64 {
    free.min(available).saturating_sub(512 << 20) + LEFT_BY_CALLERS
}

/// Bytes that macOS can give to programs now, without any reserve. None if
/// the system does not say.
#[cfg(any(target_os = "macos", apple_emulated))]
pub fn system_available() -> Option<u64> {
    Some(system()?.0)
}

/// What a program should leave of it for macOS and the others. None if the
/// system does not say how much memory the machine has.
#[cfg(any(target_os = "macos", apple_emulated))]
pub fn system_reserve() -> Option<u64> {
    Some(reserve(system()?.1))
}

/// Available bytes, and the memory of the whole machine.
#[cfg(any(target_os = "macos", apple_emulated))]
pub(super) fn system() -> Option<(u64, u64)> {
    use std::{
        ffi::{c_char, c_int, c_void},
        sync::OnceLock,
    };
    extern "C" {
        fn mach_host_self() -> u32;
        fn host_page_size(host: u32, size: *mut usize) -> c_int;
        fn host_statistics64(host: u32, kind: c_int, out: *mut Pages, words: *mut u32) -> c_int;
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> c_int;
    }
    const HOST_VM_INFO64: c_int = 4;
    // Each call would add a reference to the same port.
    static HOST: OnceLock<u32> = OnceLock::new();
    let mut page = 0;
    let mut pages = Pages::default();
    let mut words = WORDS as u32;
    let mut total = 0u64;
    let mut len = size_of::<u64>();
    // SAFETY: all outputs are live, and the kernel writes at most the given
    // number of words or bytes. It reports how many it wrote.
    let good = unsafe {
        let host = *HOST.get_or_init(|| mach_host_self());
        host_page_size(host, &mut page) == 0
            && host_statistics64(host, HOST_VM_INFO64, &mut pages, &mut words) == 0
            && sysctlbyname(
                c"hw.memsize".as_ptr(),
                (&raw mut total).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            ) == 0
    };
    let complete = words as usize == WORDS && len == size_of::<u64>() && page != 0 && total != 0;
    (good && complete).then(|| (available(&pages, page as u64, total), total))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;
    const GIB: u64 = 1 << 30;

    #[test]
    fn the_record_has_the_layout_of_the_kernel() {
        // HOST_VM_INFO64_REV1_COUNT: everything before swapped_count.
        assert_eq!(WORDS, 38);
        assert_eq!(offset_of!(Pages, purgeable), 88);
        assert_eq!(offset_of!(Pages, speculative), 92);
        assert_eq!(offset_of!(Pages, external), 136);
    }

    #[test]
    fn pages_read_ahead_count_once() {
        let mut pages = Pages {
            free: 1000,
            speculative: 400,
            external: 3000,
            purgeable: 50,
            ..Pages::default()
        };
        assert_eq!(available(&pages, 16384, 64 * GIB), 3650 * 16384);
        assert_eq!(available(&pages, 16384, 1 << 20), 1 << 20);
        pages.speculative = 2000;
        assert_eq!(available(&pages, 16384, 64 * GIB), 3050 * 16384);
        let all = Pages {
            free: u32::MAX,
            external: u32::MAX,
            purgeable: u32::MAX,
            ..Pages::default()
        };
        assert_eq!(available(&all, u64::MAX, 64 * GIB), 64 * GIB);
    }

    #[test]
    fn callers_and_driver_together_leave_the_reserve() {
        // What is left of the system's figure after a caller's own 2 GiB.
        let plan = |rec, used, free, total| {
            budget(rec * GIB, used * GIB, free * GIB, total * GIB).saturating_sub(LEFT_BY_CALLERS)
                / GIB
        };
        assert_eq!(plan(1000, 0, 12, 16), 8);
        assert_eq!(plan(1000, 0, 100, 128), 92);
        // Metal's recommendation less what this process has.
        assert_eq!(plan(96, 20, 100, 128), 74);
        // Nothing left is zero, never a wrap.
        assert_eq!(budget(10, 20, 100 * GIB, 128 * GIB), 0);
        assert_eq!(budget(96 * GIB, 0, GIB, 16 * GIB), 0);
    }
}
