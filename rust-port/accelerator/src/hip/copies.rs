//! The two halves of a copy through host memory. Everything runs on the
//! device's own stream, in order with its launches.
use super::*;
use crate::{
    copies::{poll, Fence, Pool},
    shared::{HostBlock, BLOCK},
    window::{Place, PIECE},
};

/// One registration holds for all HIP devices.
const HIP: &str = "HIP";

#[derive(Default)]
pub(super) struct Stage {
    pub(super) out: Pool,
    pub(super) inward: Pool,
    /// Host memory of this device and another, known to HIP.
    pub(super) blocks: Vec<Rc<HostBlock>>,
}
impl Stage {
    pub(super) fn abandon(&mut self) {
        self.out.abandon();
        self.inward.abandon();
        // The card may still use them, so nobody frees them.
        self.blocks.drain(..).for_each(std::mem::forget);
    }
}

/// The library stays loaded while a fence exists: `release` closes the pools
/// before the host gives it up.
struct Event {
    ordinal: i32,
    event: Ptr,
    query: unsafe extern "C" fn(Ptr) -> i32,
    destroy: unsafe extern "C" fn(Ptr) -> i32,
}
impl Fence for Event {
    fn done(&self) -> Result<bool> {
        // SAFETY: a live event, recorded once.
        fence::query_status(self.ordinal, unsafe { (self.query)(self.event) })
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: the only handle. HIP keeps an event that is still in use.
        unsafe { (self.destroy)(self.event) };
    }
}

/// A new slot. None if the system locks no more memory.
fn slot(api: &Api) -> Result<Option<*mut u8>> {
    let mut memory = null_mut();
    // SAFETY: a valid output pointer. `release` frees the memory. The
    // processor reads it while the stream goes on, so it is coherent.
    let status = unsafe { (api.host_alloc)(&mut memory, PIECE, SHARED) };
    // hipErrorOutOfMemory and hipErrorOperatingSystem.
    if matches!(status, 2 | 304) || status == 0 && memory.is_null() {
        return Ok(None);
    }
    api.check("allocate staging memory", status)?;
    Ok(Some(memory.cast()))
}

impl Host {
    /// Page-locked memory that all HIP devices of the process can use.
    pub(super) fn lend_block(&mut self) -> Result<Option<Rc<HostBlock>>> {
        let _guard = self.watch.arm();
        self.select()?;
        // The block may live longer than this device.
        let Ok(library) = library() else {
            return Ok(None);
        };
        let mut memory = null_mut();
        // SAFETY: a valid output pointer. HIP owns the pages.
        let status = unsafe { (self.api.host_alloc)(&mut memory, BLOCK, SHARED) };
        // hipErrorOutOfMemory and hipErrorOperatingSystem.
        if matches!(status, 2 | 304) || status == 0 && memory.is_null() {
            return Ok(None);
        }
        self.api.check("allocate shared memory", status)?;
        let free = self.api.host_free;
        let free = move || {
            let _loaded = &library;
            // SAFETY: every queue that used the block has drained. Nobody can
            // act on an error here, and the memory then stays with HIP.
            unsafe { free(memory) };
        };
        let block = HostBlock::new(memory.cast(), Box::new(free));
        block.pin(HIP, Box::new(|| true));
        Ok(Some(block))
    }
    pub(super) fn join_block(&mut self, block: &Rc<HostBlock>) -> Result<Option<usize>> {
        let _guard = self.watch.arm();
        self.select()?;
        if !block.pinned(HIP) {
            let Ok(library) = library() else {
                return Ok(None);
            };
            let pages: Ptr = block.at.cast();
            // For all HIP devices of the process: hipHostRegisterPortable and
            // Mapped.
            // SAFETY: whole live pages. The block forgets them before it frees
            // them, after every stream that used them has drained.
            let status = unsafe { (self.api.register)(pages, BLOCK, 3) };
            if status != 0 {
                return Ok(None);
            }
            let unregister = self.api.unregister;
            let undo = move || {
                let _loaded = &library;
                // SAFETY: registered once, above.
                unsafe { unregister(pages) == 0 }
            };
            block.pin(HIP, Box::new(undo));
        }
        self.stage.blocks.push(Rc::clone(block));
        Ok(Some(self.stage.blocks.len() - 1))
    }

    /// Ordered by an event on both streams. The processor does not wait.
    pub(super) fn chained(
        &mut self,
        src: &mut dyn Driver,
        first: (Place, Place),
        second: (Place, Place),
        bytes: usize,
    ) -> Result<Option<Box<dyn Fence>>> {
        let Some(src) = (src as &mut dyn std::any::Any).downcast_mut::<Self>() else {
            return Ok(None);
        };
        self.queue.ready()?;
        src.queue.ready()?;
        self.queue.link(&src.queue);
        let fence = src
            .within(first.0, first.1, bytes)
            .and_then(|()| {
                let _guard = self.watch.arm();
                self.wait_for(src)
            })
            .and_then(|()| self.within(second.0, second.1, bytes))
            .and_then(|()| self.landed());
        if fence.is_err() {
            self.queue.reject();
        }
        fence.map(Some)
    }

    pub(super) fn within(&mut self, from: Place, to: Place, bytes: usize) -> Result<()> {
        let find = |place| match place {
            Place::Buffer(id, at) => Ok((
                self.allocations[id].wrapping_byte_add(at),
                self.is_shared(id),
            )),
            Place::Host(id, at) if at <= BLOCK && bytes <= BLOCK - at => {
                let block = self.stage.blocks.get(id).ok_or("unknown host memory")?;
                Ok((block.at.wrapping_add(at).cast::<c_void>(), true))
            }
            Place::Host(..) => Err("copy leaves its host memory"),
        };
        let ((from, from_host), (to, to_host)) = (find(from)?, find(to)?);
        // A host buffer needs the other direction of copy.
        let kind = match (from_host, to_host) {
            (false, false) => 3,
            (true, false) => 1,
            (false, true) => 2,
            _ => return Err("copy between two host buffers".into()),
        };
        let _guard = self.watch.arm();
        self.select()?;
        // SAFETY: `Device` has checked buffer regions, and the host region is
        // checked above. All of them live until `release` has drained the
        // stream.
        self.api.check("copy within the card", unsafe {
            (self.api.copy_async)(to, from, bytes, kind, self.queue.stream)
        })
    }

    pub(super) fn landed(&self) -> Result<Box<dyn Fence>> {
        Ok(Box::new(Event {
            ordinal: self.ordinal,
            event: self.record(self.queue.stream)?,
            query: self.api.query_event,
            destroy: self.api.destroy_event,
        }))
    }

    pub(super) fn send_piece(
        &mut self,
        id: usize,
        region: Range<usize>,
    ) -> Result<Option<Rc<Piece>>> {
        if self.is_shared(id) {
            let mut bytes = vec![0; region.len()];
            self.read(id, region, &mut bytes)?;
            return Ok(Some(Piece::here(bytes)));
        }
        let _guard = self.watch.arm();
        self.select()?;
        let Some(slot) = self.stage.out.take(|| slot(&self.api))? else {
            return Ok(None);
        };
        // SAFETY: the region is checked and the slot is free. Both live
        // until `release` has drained the stream.
        self.api.check("copy to staging memory", unsafe {
            (self.api.copy_async)(
                self.stage.out.at(slot).cast(),
                self.allocations[id].wrapping_byte_add(region.start),
                region.len(),
                2,
                self.queue.stream,
            )
        })?;
        let fence = self.landed()?;
        Ok(Some(self.stage.out.queued(slot, region.len(), fence)))
    }

    pub(super) fn receive_piece(
        &mut self,
        id: usize,
        region: Range<usize>,
        data: &[u8],
    ) -> Result<()> {
        if self.is_shared(id) || data.len() > PIECE {
            return self.write(id, region, data);
        }
        let _guard = self.watch.arm();
        self.select()?;
        let mut slot_now = None;
        let mut locks = true;
        let got = poll(self.watch.timeout, || {
            slot_now = self.stage.inward.take(|| {
                let new = slot(&self.api)?;
                locks = new.is_some();
                Ok(new)
            })?;
            Ok(slot_now.is_some() || !locks)
        })?;
        let Some(slot) = slot_now else {
            if got {
                return self.write(id, region, data);
            }
            return Err(format!(
                "HIP device {} did not finish a copy from staging memory in time",
                self.ordinal
            ));
        };
        let from = self.stage.inward.at(slot);
        // SAFETY: the slot is free and has room for the piece. Region and
        // slot live until `release` has drained the stream.
        let status = unsafe {
            from.copy_from_nonoverlapping(data.as_ptr(), data.len());
            (self.api.copy_async)(
                self.allocations[id].wrapping_byte_add(region.start),
                from.cast(),
                data.len(),
                1,
                self.queue.stream,
            )
        };
        self.api.check("copy from staging memory", status)?;
        let fence = self.landed()?;
        self.stage.inward.queued(slot, data.len(), fence);
        Ok(())
    }
}
