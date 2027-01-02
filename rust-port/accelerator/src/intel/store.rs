//! Finished weights in page-locked host memory. The memory is host unified
//! shared memory (cl_intel_unified_shared_memory), which the GPU reads
//! directly, without the driver's staging copies. Without the extension
//! there is no store.
use super::{has, status, Api, Device, Result, H};
use std::ptr::null;

type Lookup = unsafe extern "system" fn(H, *const std::ffi::c_char) -> H;
type Allocate = unsafe extern "system" fn(H, *const u64, usize, u32, *mut i32) -> H;
type Free = unsafe extern "system" fn(H, H) -> i32;

#[derive(Default)]
pub(super) struct Store {
    /// None before the first use. Inner None without the extension.
    calls: Option<Option<(Allocate, Free)>>,
    blocks: Vec<H>,
}

fn calls(api: &'static Api, device: H) -> Result<Option<(Allocate, Free)>> {
    let d = Device(api, device);
    // CL_DEVICE_HOST_MEM_CAPABILITIES_INTEL, bit 0: the device may access it.
    if !has(&d.text(0x1030)?, "cl_intel_unified_shared_memory") || d.u64(0x4190)? & 1 == 0 {
        return Ok(None);
    }
    let platform = d.u64(0x1031)? as usize as H;
    // SAFETY: CL/cl.h and CL/cl_ext.h signatures. The library stays loaded
    // for the life of the process.
    unsafe {
        let Ok(find) = api
            ._module
            .get::<Lookup>(b"clGetExtensionFunctionAddressForPlatform")
        else {
            return Ok(None);
        };
        let allocate = find(platform, c"clHostMemAllocINTEL".as_ptr());
        let free = find(platform, c"clMemBlockingFreeINTEL".as_ptr());
        if allocate.is_null() || free.is_null() {
            return Ok(None);
        }
        Ok(Some((
            std::mem::transmute::<H, Allocate>(allocate),
            std::mem::transmute::<H, Free>(free),
        )))
    }
}

impl Store {
    /// Add one block. False without the extension or without memory.
    pub(super) fn add(
        &mut self,
        api: &'static Api,
        ctx: H,
        device: H,
        bytes: usize,
    ) -> Result<bool> {
        if self.calls.is_none() {
            self.calls = Some(calls(api, device)?);
        }
        let Some(Some((allocate, _))) = self.calls else {
            return Ok(false);
        };
        let mut rc = 0;
        // SAFETY: live context, no properties, whole pages.
        let at = unsafe { allocate(ctx, null(), bytes, 4096, &mut rc) };
        // CL_MEM_OBJECT_ALLOCATION_FAILURE, CL_OUT_OF_RESOURCES,
        // CL_OUT_OF_HOST_MEMORY and CL_INVALID_BUFFER_SIZE.
        if matches!(rc, -4 | -5 | -6 | -61) || rc == 0 && at.is_null() {
            return Ok(false);
        }
        status(rc, "weight store")?;
        self.blocks.push(at);
        Ok(true)
    }

    /// Byte `at` of a block. The caller has checked the range.
    pub(super) fn at(&self, block: usize, at: usize) -> H {
        self.blocks[block].wrapping_byte_add(at)
    }

    /// Free all blocks once the queue is drained. After a failed queue a
    /// copy may still read them, so they stay with the process.
    pub(super) fn close(&mut self, ctx: H, drained: bool) {
        let blocks = std::mem::take(&mut self.blocks);
        if let (true, Some(Some((_, free)))) = (drained, self.calls) {
            for block in blocks {
                // SAFETY: allocated in this live context and freed once.
                unsafe { free(ctx, block) };
            }
        }
    }
}

/// A page-locked block keeps weights byte for byte, beside untouched memory.
#[test]
#[ignore = "needs an Intel GPU"]
fn kept_weights_come_back_unchanged() {
    use super::{Driver, Host};
    const N: usize = 1 << 20;
    let mut host = Host::open(0, b"__kernel void none(__global uint *x) { x[0] = 0; }").unwrap();
    for _ in 0..2 {
        host.allocate(4 * N, true).unwrap();
    }
    if !host.store(2 * N).unwrap() {
        panic!("no weight store on this device");
    }
    let weights: Vec<u8> = (0..N).map(|i| (i * 7 + (i >> 8)) as u8).collect();
    host.write(0, N..2 * N, &weights).unwrap();
    // To an odd multiple of four bytes, as packed slots may have.
    host.store_save(0, N..2 * N, 0, 12).unwrap();
    host.write(0, N..2 * N, &vec![9; N]).unwrap();
    for slot in 0..3 {
        let at = slot * N + 4;
        host.store_load(1, at..at + N, 0, 12).unwrap();
    }
    let mut all = vec![1; 4 * N];
    host.read(1, 0..4 * N, &mut all).unwrap();
    assert!(all[..4].iter().all(|x| *x == 0));
    for slot in 0..3 {
        assert!(all[slot * N + 4..][..N] == weights[..]);
    }
    assert!(all[3 * N + 4..].iter().all(|x| *x == 0));
}
