//! The two halves of a copy through host memory, on the device's in-order
//! queue.
use super::*;
use crate::{
    copies::{poll, Fence, Pool},
    shared::{HostBlock, BLOCK},
    window::{Place, PIECE},
};
use std::{
    alloc::{alloc, dealloc, Layout},
    time::Duration,
};

const LIMIT: Duration = Duration::from_secs(30);
const PAGES: Layout = match Layout::from_size_align(PIECE, 4096) {
    Ok(layout) => layout,
    Err(_) => panic!(),
};

#[derive(Default)]
pub(super) struct Stage {
    out: Pool,
    inward: Pool,
    /// Page-locked slots. Without them the driver copies once more.
    locked: store::Store,
    count: usize,
    plain: Vec<*mut u8>,
    /// Host memory of this device and another, as a buffer on its pages.
    blocks: Vec<(Object, Rc<HostBlock>)>,
}
impl Stage {
    /// After a failed queue a transfer may still use the memory, so it
    /// stays with the process.
    pub(super) fn close(&mut self, ctx: H, drained: bool) {
        for pool in [&mut self.out, &mut self.inward] {
            if drained {
                pool.close();
            } else {
                pool.abandon();
            }
        }
        self.locked.close(ctx, drained);
        for (buffer, block) in self.blocks.drain(..) {
            if drained {
                drop(buffer);
            } else {
                std::mem::forget((buffer, block));
            }
        }
        for at in self.plain.drain(..).filter(|_| drained) {
            // SAFETY: allocated in `slot` and no longer used.
            unsafe { dealloc(at, PAGES) };
        }
    }
    /// A new slot. None if there is no memory.
    fn slot(
        locked: &mut store::Store,
        count: &mut usize,
        plain: &mut Vec<*mut u8>,
        (api, ctx, device): (&'static Api, H, H),
    ) -> Result<Option<*mut u8>> {
        if locked.add(api, ctx, device, PIECE)? {
            *count += 1;
            return Ok(Some(locked.at(*count - 1, 0).cast()));
        }
        // SAFETY: the layout is not empty.
        let at = unsafe { alloc(PAGES) };
        if at.is_null() {
            return Ok(None);
        }
        plain.push(at);
        Ok(Some(at))
    }
    fn take(&mut self, out: bool, on: (&'static Api, H, H)) -> Result<(Option<usize>, bool)> {
        let Self {
            locked,
            count,
            plain,
            ..
        } = self;
        let mut memory = true;
        let pool = if out { &mut self.out } else { &mut self.inward };
        let found = pool.take(|| {
            let new = Self::slot(locked, count, plain, on)?;
            memory = new.is_some();
            Ok(new)
        })?;
        Ok((found, memory))
    }
}

struct Event {
    api: &'static Api,
    event: Object,
}
impl Fence for Event {
    fn done(&self) -> Result<bool> {
        let mut state = 0i32;
        // SAFETY: CL_EVENT_COMMAND_EXECUTION_STATUS of a live event.
        status(
            unsafe {
                (self.api.clGetEventInfo)(
                    self.event.0,
                    0x11d3,
                    size_of::<i32>(),
                    (&mut state as *mut i32).cast(),
                    null_mut(),
                )
            },
            "query transfer",
        )?;
        // Zero is complete, a negative value is the error of the command.
        status(state.min(0), "transfer")?;
        Ok(state == 0)
    }
}

impl Host {
    fn landed(&self, event: H, rc: i32) -> Result<Box<dyn Fence>> {
        let event = Object::new(event, self.api.clReleaseEvent, rc, "transfer")?;
        Ok(Box::new(Event {
            api: self.api,
            event,
        }))
    }

    pub(super) fn send_piece(
        &mut self,
        id: usize,
        region: Range<usize>,
    ) -> Result<Option<Rc<Piece>>> {
        let on = (self.api, self.ctx.0, self.device);
        let (Some(slot), _) = self.stage.take(true, on)? else {
            return Ok(None);
        };
        self.admit()?;
        let mut event = null_mut();
        // SAFETY: the region is checked and the slot is free. Both live
        // until the queue has drained.
        let rc = unsafe {
            (self.api.clEnqueueReadBuffer)(
                self.queue.0,
                self.allocations[id].0,
                0,
                region.start,
                region.len(),
                self.stage.out.at(slot).cast(),
                0,
                null(),
                &mut event,
            )
        };
        let fence = self.landed(event, rc)?;
        self.queued += 1;
        Ok(Some(self.stage.out.queued(slot, region.len(), fence)))
    }

    pub(super) fn receive_piece(
        &mut self,
        id: usize,
        region: Range<usize>,
        data: &[u8],
    ) -> Result<()> {
        if data.len() > PIECE {
            return self.write(id, region, data);
        }
        let on = (self.api, self.ctx.0, self.device);
        let mut found = None;
        let (mut memory, mut flushed) = (true, false);
        let got = poll(LIMIT, || {
            (found, memory) = self.stage.take(false, on)?;
            if found.is_none() && !std::mem::replace(&mut flushed, true) {
                // SAFETY: a live queue. Nothing completes unsubmitted.
                status(unsafe { (self.api.clFlush)(self.queue.0) }, "flush")?;
            }
            Ok(found.is_some() || !memory)
        })?;
        let Some(slot) = found else {
            if got {
                return self.write(id, region, data);
            }
            return Err(format!(
                "{} did not finish a copy from staging memory in time",
                self.name
            ));
        };
        self.admit()?;
        let from = self.stage.inward.at(slot);
        let mut event = null_mut();
        // SAFETY: the slot is free and has room for the piece. Region and
        // slot live until the queue has drained.
        let rc = unsafe {
            from.copy_from_nonoverlapping(data.as_ptr(), data.len());
            (self.api.clEnqueueWriteBuffer)(
                self.queue.0,
                self.allocations[id].0,
                0,
                region.start,
                data.len(),
                from.cast(),
                0,
                null(),
                &mut event,
            )
        };
        let fence = self.landed(event, rc)?;
        self.queued += 1;
        self.stage.inward.queued(slot, data.len(), fence);
        Ok(())
    }

    pub(super) fn join_block(&mut self, block: &Rc<HostBlock>) -> Result<Option<usize>> {
        // Without this extension the buffer would be a copy on the card.
        let ext = Device(self.api, self.device).text(0x1030)?;
        if !has(&ext, "cl_intel_mem_force_host_memory") {
            return Ok(None);
        }
        self.awake.pause();
        // READ_WRITE, USE_HOST_PTR and FORCE_HOST_MEMORY_INTEL
        let flags = 1 | 8 | 1 << 20;
        let (at, mut code) = (block.at.cast(), 0);
        // SAFETY: whole live pages. The buffer goes before the block.
        let memory = unsafe { (self.api.clCreateBuffer)(self.ctx.0, flags, BLOCK, at, &mut code) };
        let release = self.api.clReleaseMemObject;
        let Ok(memory) = Object::new(memory, release, code, "shared memory") else {
            return Ok(None);
        };
        self.stage.blocks.push((memory, Rc::clone(block)));
        Ok(Some(self.stage.blocks.len() - 1))
    }

    pub(super) fn within(
        &mut self,
        from: Place,
        to: Place,
        bytes: usize,
    ) -> Result<Box<dyn Fence>> {
        self.admit()?;
        let event = match (from, to) {
            (Place::Buffer(id, at), Place::Host(block, start)) => {
                self.with_host(id, at, block, start, bytes, false)?
            }
            (Place::Host(block, start), Place::Buffer(id, at)) => {
                self.with_host(id, at, block, start, bytes, true)?
            }
            _ => return Err("expected a buffer and a host block".into()),
        };
        self.queued += 1;
        self.landed(event, 0)
    }
    fn with_host(
        &self,
        id: usize,
        at: usize,
        block: usize,
        start: usize,
        bytes: usize,
        inward: bool,
    ) -> Result<H> {
        let blocks = &self.stage.blocks;
        let (pages, _) = blocks.get(block).ok_or("unknown host memory")?;
        if start > BLOCK || bytes > BLOCK - start {
            return Err("copy leaves its host memory".into());
        }
        let (mut from, mut to) = ((self.allocations[id].0, at), (pages.0, start));
        if inward {
            std::mem::swap(&mut from, &mut to);
        }
        let mut event = null_mut();
        // SAFETY: a checked region of a buffer, and of a buffer on host
        // memory. Both live until the queue has drained.
        let rc = unsafe {
            (self.api.clEnqueueCopyBuffer)(
                self.queue.0,
                from.0,
                to.0,
                from.1,
                to.1,
                bytes,
                0,
                null(),
                &mut event,
            )
        };
        status(rc, "copy with host memory")?;
        Ok(event)
    }
}
