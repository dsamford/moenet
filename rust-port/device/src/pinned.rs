//! Bounded, context-local CUDA staging. The checkpoint can be unmapped
//! immediately after write returns. DMA only ever borrows our pinned slots.
use super::dma_bounds::{COUNT, HOST_BYTES, SLOT};
use super::{cleanup, Driver, Handle, Library, Result};
use rayon::{prelude::*, ThreadPool, ThreadPoolBuilder};
use std::{mem::MaybeUninit, ptr::null_mut, sync::OnceLock, time::Instant};

// A single bounded pool per process, shared by local helpers. Do not run
// CUDA calls on its threads. The driver context stays on the owner thread.
fn readers() -> Option<&'static ThreadPool> {
    static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = (std::thread::available_parallelism().ok()?.get() / 2).min(16);
        if n < 4 {
            return None;
        }
        ThreadPoolBuilder::new().num_threads(n).build().ok()
    })
    .as_ref()
}

fn fill(dst: &mut [MaybeUninit<u8>], src: &[u8], pool: Option<&ThreadPool>) {
    fn copy(dst: &mut [MaybeUninit<u8>], src: &[u8]) {
        assert_eq!(dst.len(), src.len());
        // SAFETY: the exclusive pinned slot and the source cannot alias.
        // No uninitialized byte is read or exposed as an initialized u8.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast(), src.len());
        }
    }
    assert_eq!(dst.len(), src.len());
    if let Some(pool) = pool {
        let part = src
            .len()
            .div_ceil(pool.current_num_threads())
            .max(256 << 10);
        pool.install(|| {
            dst.par_chunks_mut(part)
                .zip_eq(src.par_chunks(part))
                .for_each(|(d, s)| copy(d, s));
        });
    } else {
        copy(dst, src);
    }
}

type Allocate = unsafe extern "system" fn(*mut Handle, usize, u32) -> i32;
type Create = unsafe extern "system" fn(*mut Handle, u32) -> i32;
type CopyAsync = unsafe extern "system" fn(u64, *const std::ffi::c_void, usize, Handle) -> i32;
type Record = unsafe extern "system" fn(Handle, Handle) -> i32;
type Unary = unsafe extern "system" fn(Handle) -> i32;

pub(super) enum Uploads {
    New,
    Pageable,
    Active(Box<Ring>),
}

pub(super) struct Ring {
    host: Handle,
    ready: [Handle; COUNT],
    next: usize,
    failed: bool,
    send: CopyAsync,
    record: Record,
    wait: Unary,
    destroy: Unary,
    free: Unary,
    stats: [u64; 5],
}

impl Uploads {
    pub(super) fn open(api: &Driver, lib: &Library) -> Result<Self> {
        // SAFETY: signatures follow cuda.h. Device owns lib and explicitly
        // shuts the ring down in the same context before unloading it.
        unsafe {
            macro_rules! symbol {
                ($name:literal, $ty:ty) => {
                    *lib.get::<$ty>(concat!($name, "\0").as_bytes())
                        .map_err(|e| e.to_string())?
                };
            }
            let alloc = symbol!("cuMemHostAlloc", Allocate);
            let create = symbol!("cuEventCreate", Create);
            let mut ring = Ring {
                host: null_mut(),
                ready: [null_mut(); COUNT],
                next: 0,
                failed: false,
                send: symbol!("cuMemcpyHtoDAsync_v2", CopyAsync),
                record: symbol!("cuEventRecord", Record),
                wait: symbol!("cuEventSynchronize", Unary),
                destroy: symbol!("cuEventDestroy_v2", Unary),
                free: symbol!("cuMemFreeHost", Unary),
                stats: [0; 5],
            };
            let status = alloc(&mut ring.host, HOST_BYTES, 0);
            if status == 2 {
                // CUDA_ERROR_OUT_OF_MEMORY: retain the regular native
                // upload when the OS cannot pin another 16 MiB.
                eprintln!("cuda_upload,pageable");
                return Ok(Self::Pageable);
            }
            api.check("allocate pinned upload", status)?;
            for i in 0..COUNT {
                // CU_EVENT_DISABLE_TIMING. Before first record a CUDA event
                // represents an empty stream prefix and is safe to wait on.
                if let Err(e) = api.check("create upload event", create(&mut ring.ready[i], 2)) {
                    // No DMA has been submitted during ring construction.
                    for &event in &ring.ready[..i] {
                        cleanup(api.check("destroy upload event", (ring.destroy)(event)));
                    }
                    cleanup(api.check("free upload ring", (ring.free)(ring.host)));
                    return Err(e);
                }
            }
            eprintln!("cuda_upload,pinned,{COUNT},{SLOT}");
            Ok(Self::Active(Box::new(ring)))
        }
    }

    pub(super) fn write(
        &mut self,
        api: &Driver,
        lib: &Library,
        ptr: u64,
        data: &[u8],
        peer_active: bool,
        stream: Handle,
    ) -> Result<()> {
        if matches!(self, Self::New) && data.len() >= 128 << 10 {
            *self = Self::open(api, lib)?;
        }
        // The caller checked the full device range. In a peer pipeline,
        // even short route maps should be enqueued behind DMA without a
        // pageable upload blocking the host. Reuse the existing ring.
        if let Self::Active(ring) = self {
            if ring.failed {
                return Err("CUDA staging disabled after a failed transfer".into());
            }
            if peer_active || !stream.is_null() || data.len() >= 32 << 10 {
                ring.failed = true;
                let first = ring.next;
                for (i, chunk) in data.chunks(SLOT).enumerate() {
                    let (dst, offset, count) =
                        super::dma_bounds::dma_chunk(ptr, data.len(), first, i)
                            .ok_or("upload overflow")?;
                    if (offset, count) != (ring.next * SLOT, chunk.len()) {
                        return Err("upload slot schedule mismatch".into());
                    }
                    let event = ring.ready[ring.next];
                    // SAFETY: waiting on this slot's previous event excludes
                    // concurrent DMA. Only this method accesses the two disjoint
                    // regions, and chunk.len() <= SLOT. The host allocation is
                    // owned until the context is synchronized at shutdown.
                    unsafe {
                        let before = Instant::now();
                        api.check("wait for pinned slot", (ring.wait)(event))?;
                        let start = Instant::now();
                        let src = ring.host.cast::<u8>().add(offset);
                        let pool = if count >= 4 << 20 { readers() } else { None };
                        let slot = std::slice::from_raw_parts_mut(src.cast(), count);
                        fill(slot, chunk, pool);
                        let staged = Instant::now();
                        api.check(
                            "copy pinned upload",
                            (ring.send)(dst, src.cast(), chunk.len(), stream),
                        )?;
                        api.check("record pinned slot", (ring.record)(event, stream))?;
                        ring.stats[0] += count as u64;
                        ring.stats[1] += u64::from(pool.is_some()) * count as u64;
                        ring.stats[2] += (start - before).as_nanos() as u64;
                        ring.stats[3] += (staged - start).as_nanos() as u64;
                        ring.stats[4] += staged.elapsed().as_nanos() as u64;
                    }
                    ring.next = (ring.next + 1) % COUNT;
                }
                ring.failed = false;
                return Ok(());
            }
        }
        // An explicit stream must never fall through to an unordered
        // default-stream upload. The pager checks availability up front.
        if !stream.is_null() {
            return Err("missing CUDA staging ring".into());
        }
        // SAFETY: the driver copies the caller's bytes before returning.
        api.check("write", unsafe {
            (api.upload)(ptr, data.as_ptr().cast(), data.len())
        })
    }

    pub(super) fn report(&self) {
        if let Self::Active(ring) = self {
            let [bytes, parallel, wait, stage, submit] = ring.stats;
            eprintln!("cuda_stage,{bytes},{parallel},{wait},{stage},{submit}");
        }
    }

    pub(super) fn shutdown(&mut self, api: &Driver) -> Result<()> {
        if let Self::Active(ring) = self {
            // SAFETY: synchronize even on the error path where recording an
            // event might have failed. Never free memory still owned by DMA.
            unsafe {
                api.check("finish pinned transfers", (api.sync)())?;
                // Unlike the loader checkpoint, this also includes every
                // demand fill during prefill and all resident requests.
                let [bytes, parallel, wait, stage, submit] = ring.stats;
                eprintln!("cuda_stage_total,{bytes},{parallel},{wait},{stage},{submit}");
                for &event in &ring.ready {
                    cleanup(api.check("destroy upload event", (ring.destroy)(event)));
                }
                cleanup(api.check("free upload ring", (ring.free)(ring.host)));
            }
            *self = Self::New;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parallel_fill_covers_odd_tails_without_touching_guards() {
        let pool = ThreadPoolBuilder::new().num_threads(5).build().unwrap();
        for n in [0, 1, 262145, SLOT - 19, SLOT] {
            let src = (0..n).map(|i| (i ^ (i >> 12)) as u8).collect::<Vec<_>>();
            for readers in [None, Some(&pool)] {
                let mut dst = vec![MaybeUninit::new(123); n + 2];
                fill(&mut dst[1..n + 1], &src, readers);
                // SAFETY: initialized canaries, then byte copies from src.
                let actual =
                    unsafe { std::slice::from_raw_parts(dst.as_ptr().cast::<u8>(), n + 2) };
                assert_eq!((actual[0], actual[n + 1]), (123, 123));
                assert_eq!(&actual[1..n + 1], src.as_slice());
            }
        }
    }
}
