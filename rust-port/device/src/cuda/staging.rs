//! Two CUDA scratch lanes for paging. The caller begins after a synchronous
//! route read and reserves disjoint regions of the expired attention partials.
//! Only unmodified checkpoint bytes go to the nonblocking stream. The packer,
//! physical expert banks, job map and products stay on the compute stream.
use super::dma_bounds::{map_offset, MAPS, MAP_BYTES};
use super::{cleanup, pinned::Uploads, Device, Driver, Handle, Library, Result};
use std::{io::Write, ptr::null_mut, time::Instant};

const LANES: usize = 2;

type Allocate = unsafe extern "system" fn(*mut Handle, usize, u32) -> i32;
type Create = unsafe extern "system" fn(*mut Handle, u32) -> i32;
type Record = unsafe extern "system" fn(Handle, Handle) -> i32;
type Wait = unsafe extern "system" fn(Handle, Handle, u32) -> i32;
type Copy = unsafe extern "system" fn(u64, *const std::ffi::c_void, usize, Handle) -> i32;
type Unary = unsafe extern "system" fn(Handle) -> i32;

#[derive(Default)]
pub(super) struct Staging {
    pipe: Option<Box<Pipe>>,
    fallback: bool,
    failed: bool,
    pending: Option<usize>,
}

struct Pipe {
    stream: Handle,
    // The producer records ready once per upload. The default stream
    // captures that record before the next call can reuse the event.
    ready: Handle,
    reusable: [Handle; LANES],
    maps: Handle,
    consumed: [Handle; MAPS],
    next: usize,
    record: Record,
    wait: Wait,
    sync: Unary,
    send: Copy,
    free: Unary,
    drop_event: Unary,
    drop_stream: Unary,
    stats: [u64; 5],
}

impl Pipe {
    fn open(api: &Driver, lib: &Library) -> Result<Option<Box<Self>>> {
        // SAFETY: signatures follow cuda.h. Device owns the CUDA library
        // through close. Resolve all symbols before acquiring any resource.
        unsafe {
            macro_rules! get {
                ($name:literal, $ty:ty) => {
                    *lib.get::<$ty>(concat!($name, "\0").as_bytes())
                        .map_err(|e| e.to_string())?
                };
            }
            let alloc = get!("cuMemHostAlloc", Allocate);
            let create_stream = get!("cuStreamCreate", Create);
            let create_event = get!("cuEventCreate", Create);
            let mut p = Box::new(Self {
                stream: null_mut(),
                ready: null_mut(),
                reusable: [null_mut(); LANES],
                maps: null_mut(),
                consumed: [null_mut(); MAPS],
                next: 0,
                record: get!("cuEventRecord", Record),
                wait: get!("cuStreamWaitEvent", Wait),
                sync: get!("cuEventSynchronize", Unary),
                send: get!("cuMemcpyHtoDAsync_v2", Copy),
                free: get!("cuMemFreeHost", Unary),
                drop_event: get!("cuEventDestroy_v2", Unary),
                drop_stream: get!("cuStreamDestroy_v2", Unary),
                stats: [0; 5],
            });
            let mut maps = null_mut();
            match alloc(&mut maps, MAPS * MAP_BYTES, 0) {
                2 | 304 => return Ok(None), // unavailable host pin budget
                status => api.check("pin expert maps", status)?,
            }
            p.maps = maps;
            let result = (|| -> Result<()> {
                let mut stream = null_mut();
                api.check("create expert stream", create_stream(&mut stream, 1))?;
                p.stream = stream; // CU_STREAM_NON_BLOCKING
                for dst in std::iter::once(&mut p.ready)
                    .chain(&mut p.reusable)
                    .chain(&mut p.consumed)
                {
                    let mut ev = null_mut();
                    api.check("create expert event", create_event(&mut ev, 2))?;
                    *dst = ev; // CU_EVENT_DISABLE_TIMING
                }
                Ok(())
            })();
            if let Err(e) = result {
                p.close(api); // no work can have been submitted yet
                return Err(e);
            }
            Ok(Some(p))
        }
    }

    /// Only at construction failure or after successful context drain.
    #[allow(clippy::boxed_local)]
    fn close(self: Box<Self>, api: &Driver) {
        // SAFETY: every non-null handle was acquired on this context and
        // ownership is consumed here, including on partial construction.
        unsafe {
            for ev in std::iter::once(self.ready)
                .chain(self.reusable)
                .chain(self.consumed)
                .filter(|ev| !ev.is_null())
            {
                cleanup(api.check("destroy expert event", (self.drop_event)(ev)));
            }
            if !self.stream.is_null() {
                cleanup(api.check("destroy expert stream", (self.drop_stream)(self.stream)));
            }
            cleanup(api.check("free expert maps", (self.free)(self.maps)));
        }
    }

    fn map(&mut self, api: &Driver, dst: u64, src: &[u8]) -> Result<()> {
        let offset = map_offset(self.next, src.len()).ok_or("invalid expert map extent")?;
        let used = self.consumed[self.next];
        let begin = Instant::now();
        // SAFETY: the event is empty initially. Each reuse waits for the last
        // read of this slot. It cannot alias the caller's ordinary byte slice.
        // On failure the ring is poisoned and retained until context drain.
        unsafe {
            api.check("wait for expert map slot", (self.sync)(used))?;
            self.stats[4] += begin.elapsed().as_nanos() as u64;
            let at = self.maps.cast::<u8>().add(offset);
            std::ptr::copy_nonoverlapping(src.as_ptr(), at, src.len());
            api.check(
                "upload expert map",
                (self.send)(dst, at.cast(), src.len(), null_mut()),
            )?;
            api.check("record expert map", (self.record)(used, null_mut()))?;
        }
        self.next = (self.next + 1) % MAPS;
        self.stats[2] += 1;
        self.stats[3] += src.len() as u64;
        Ok(())
    }
}

impl Staging {
    pub(super) fn close(&mut self, api: &Driver) {
        if let Some(p) = self.pipe.take() {
            let [copies, bytes, maps, map_bytes, wait] = p.stats;
            let _ = writeln!(std::io::stderr().lock(),
                "cuda_expert_dma,copies,{copies},bytes,{bytes},maps,{maps},map_bytes,{map_bytes},wait_ns,{wait}");
            p.close(api);
        }
    }
}

impl Device {
    fn stage_ptr(&mut self, buffer: u32, offset: usize, src: &[u8]) -> Result<u64> {
        if self.staging.failed || self.staging.pending.is_some() {
            return Err("unfinished or failed CUDA expert transfer".into());
        }
        let buf = self.buffer(buffer)?;
        buf.writable()?;
        if buf.host.is_some() || src.is_empty() {
            return Err("invalid CUDA expert stage".into());
        }
        let dst = buf.at(offset, src.len())?;
        // Submit the previous wave before inserting any wait for this one.
        self.submit()?;
        if self.staging.pipe.is_none() && !self.staging.fallback {
            self.ctx.run(|api| {
                if matches!(self.uploads, Uploads::New) {
                    self.uploads = Uploads::open(api, &self.library)?;
                }
                if matches!(self.uploads, Uploads::Active(_)) {
                    self.staging.pipe = Pipe::open(api, &self.library)?;
                }
                Ok(())
            })?;
            if self.staging.pipe.is_none() {
                eprintln!("cuda_expert_dma,ordered,host_memory");
                self.staging.fallback = true;
            }
        }
        Ok(dst)
    }

    // A ready-event failure can leave a copy with no compute-stream wait.
    // Do not allow a subsequent request to reuse that device memory early.
    fn stage_result(&mut self, result: Result<()>) -> Result<()> {
        if result.is_err() {
            // SAFETY: this context owns every stream and both host rings.
            if self
                .ctx
                .run(|api| api.check("drain expert DMA", unsafe { (api.sync)() }))
                .is_err()
            {
                self.ctx.quarantined.set(true);
            }
        } else {
            self.staging.failed = false;
        }
        result
    }

    /// Queue a raw upload only in the lane reserved for this matrix.
    /// A matching stage_packed must follow the pack launch for each chunk.
    pub(crate) fn stage_upload(
        &mut self,
        buffer: u32,
        offset: usize,
        source: &[u8],
        lane: usize,
    ) -> Result<()> {
        if lane >= LANES {
            return Err("invalid CUDA staging lane".into());
        }
        let dst = self.stage_ptr(buffer, offset, source)?;
        self.staging.failed = true;
        let result = if let Some(p) = &mut self.staging.pipe {
            self.ctx.run(|api| {
                // SAFETY: wait for the previous pack reading this lane, or
                // the empty prefix before its first use. The ring records
                // its own host completion event on this same stream.
                unsafe {
                    api.check(
                        "wait for expert lane",
                        (p.wait)(p.stream, p.reusable[lane], 0),
                    )?;
                }
                self.uploads
                    .write(api, &self.library, dst, source, false, p.stream)?;
                // SAFETY: both streams belong to this context. CUDA's wait
                // captures the most recent record, even if ready is reused.
                unsafe {
                    api.check("record expert upload", (p.record)(p.ready, p.stream))?;
                    api.check("wait for expert upload", (p.wait)(null_mut(), p.ready, 0))?;
                }
                p.stats[0] += 1;
                p.stats[1] += source.len() as u64;
                Ok(())
            })
        } else {
            self.write(buffer, offset, source)
        };
        self.stage_result(result)?;
        self.staging.pending = Some(lane);
        Ok(())
    }

    /// The pack reads the raw lane on the default stream. Record its end
    /// before subsequent expert products so the next copy can overlap them.
    pub(crate) fn stage_packed(&mut self, lane: usize) -> Result<()> {
        if self.staging.failed || self.staging.pending != Some(lane) {
            return Err("unmatched CUDA expert pack".into());
        }
        self.staging.failed = true;
        self.submit()?;
        if let Some(p) = &self.staging.pipe {
            // SAFETY: the pending lane was checked in stage_upload and the
            // submitted graph is ordered before this default-stream event.
            self.ctx.run(|api| {
                api.check("record reusable expert lane", unsafe {
                    (p.record)(p.reusable[lane], null_mut())
                })
            })?;
        }
        self.staging.pending = None;
        self.staging.failed = false;
        Ok(())
    }

    /// Keep the physical-ID write ordered ahead of its matching products,
    /// without using an entire expert DMA slot for a few hundred bytes.
    pub(crate) fn stage_map(&mut self, buffer: u32, offset: usize, source: &[u8]) -> Result<()> {
        map_offset(0, source.len()).ok_or("invalid CUDA expert map")?;
        let dst = self.stage_ptr(buffer, offset, source)?;
        self.staging.failed = true;
        let result = if let Some(p) = &mut self.staging.pipe {
            self.ctx.run(|api| p.map(api, dst, source))
        } else {
            self.write(buffer, offset, source)
        };
        self.stage_result(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_slots_are_disjoint_and_fit_full_width() {
        for slot in 0..MAPS {
            for rows in [1, 4, 16, 128, 256, 512, 4096] {
                let len = rows * 10 * 4;
                let at = map_offset(slot, len).unwrap();
                assert_eq!(at, slot * MAP_BYTES);
                assert!(at + len <= (slot + 1) * MAP_BYTES);
            }
        }
        for (slot, bytes) in [
            (0, 0),
            (MAPS, 40),
            (usize::MAX, 4),
            (0, 3),
            (0, MAP_BYTES + 4),
        ] {
            assert!(map_offset(slot, bytes).is_none());
        }
    }
}
