//! Copies with a GPU whose driver lives in another crate. That crate gives a
//! few calls, and the GPU then takes part like any other device.
use super::{
    copies::Fence,
    shared::{HostBlock, Moves, Unregister, BLOCK},
    window::Place,
    Device, Driver, Launch, Result,
};
use std::{ops::Range, rc::Rc};

/// Whether a queued copy is complete. Never waits. Dropping it releases what
/// belongs to it.
pub type Done = Box<dyn Fn() -> Result<bool>>;

/// A buffer is its number in `Device::outside_buffers`. Every copy runs in
/// order with the launches of this GPU.
pub trait Outside {
    fn name(&self) -> &str;
    fn pci(&self) -> Option<String>;
    /// Pin memory, so that the kernel never moves it, for every GPU of this
    /// driver. None if it refuses.
    fn register(&mut self, pages: *mut u8, bytes: usize) -> Result<Option<Unregister>>;
    /// Queue a copy between a buffer and registered memory. `inward` is
    /// towards the GPU. The caller has checked both ranges.
    fn queue(
        &mut self,
        buffer: usize,
        at: usize,
        host: *mut u8,
        bytes: usize,
        inward: bool,
    ) -> Result<Done>;
    fn read(&mut self, buffer: usize, at: usize, to: &mut [u8]) -> Result<()>;
    fn write(&mut self, buffer: usize, at: usize, from: &[u8]) -> Result<()>;
    fn finish(&mut self) -> Result<()>;
}

impl Fence for Done {
    fn done(&self) -> Result<bool> {
        self()
    }
}

struct Guest {
    /// One registration holds for all devices of this driver.
    kind: &'static str,
    gpu: Box<dyn Outside>,
    blocks: Vec<Rc<HostBlock>>,
}
impl Drop for Guest {
    fn drop(&mut self) {
        if self.gpu.finish().is_err() {
            // The card may still use them, so nobody frees them.
            self.blocks.drain(..).for_each(std::mem::forget);
        }
    }
}
impl Driver for Guest {
    fn when_pages_move(&self) -> Moves {
        Moves::Pins
    }
    fn name(&self) -> &str {
        self.gpu.name()
    }
    fn pci(&self) -> Option<String> {
        self.gpu.pci()
    }
    fn max_allocation(&self) -> usize {
        0
    }
    fn allocate(&mut self, _: usize, _: bool) -> Result<()> {
        Err("this device is for copies only".into())
    }
    fn enqueue(&mut self, _: Launch<'_>) -> Result<()> {
        Err("this device is for copies only".into())
    }
    fn write(&mut self, id: usize, region: Range<usize>, data: &[u8]) -> Result<()> {
        self.gpu.write(id, region.start, data)
    }
    fn read(&mut self, id: usize, region: Range<usize>, dst: &mut [u8]) -> Result<()> {
        self.gpu.read(id, region.start, dst)
    }
    fn finish(&mut self) -> Result<()> {
        self.gpu.finish()
    }
    fn join_host(&mut self, block: &Rc<HostBlock>) -> Result<Option<usize>> {
        // Another GPU of this driver may have done it for both.
        if !block.pinned(self.kind) {
            match self.gpu.register(block.at, BLOCK)? {
                Some(undo) => {
                    block.pin(self.kind, undo);
                    block.hold_still();
                }
                None => return Ok(None),
            }
        }
        self.blocks.push(Rc::clone(block));
        Ok(Some(self.blocks.len() - 1))
    }
    fn copy_own(&mut self, from: Place, to: Place, bytes: usize) -> Result<Box<dyn Fence>> {
        let (buffer, at, block, start, inward) = match (from, to) {
            (Place::Buffer(id, at), Place::Host(block, start)) => (id, at, block, start, false),
            (Place::Host(block, start), Place::Buffer(id, at)) => (id, at, block, start, true),
            _ => return Err("expected one host block".into()),
        };
        let block = self.blocks.get(block).ok_or("unknown host memory")?;
        if start > BLOCK || bytes > BLOCK - start {
            return Err("copy leaves its host memory".into());
        }
        let host = block.at.wrapping_add(start);
        Ok(Box::new(self.gpu.queue(buffer, at, host, bytes, inward)?))
    }
}

impl Device {
    /// A device that only takes part in `copy_to` and `route`. Close it while
    /// its GPU still works, before its buffers go.
    pub fn outside(kind: &'static str, gpu: Box<dyn Outside>) -> Self {
        let blocks = vec![];
        Self {
            driver: Box::new(Guest { kind, gpu, blocks }),
            sizes: vec![],
            blocks: vec![],
            pending: None,
            failed: false,
            copies: Default::default(),
        }
    }
    /// The sizes of all its buffers, in order. Known ones stay.
    pub fn outside_buffers(&mut self, sizes: impl Iterator<Item = usize>) {
        let known = self.sizes.len();
        self.sizes.extend(sizes.skip(known));
    }
    /// Whether copies to this device still wait for their second half.
    pub fn expects(&self) -> bool {
        !self.copies.inbox.is_empty()
    }
    /// Queue the second half of every copy to this device. Waits until the
    /// bytes have arrived in host memory.
    pub fn arrive(&mut self) -> Result<()> {
        self.execute(|_| Ok(()))
    }
}
