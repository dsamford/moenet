//! Single-threaded native GPU queue for the Moenet Rust kernel ABI.
//!
//! Device code is part of this worker's trusted implementation. Supply only
//! the compiled port image or the corresponding generated shader source.
//! This module checks host ranges and dispatch geometry. The caller plans
//! the device offsets and kernel-specific aliasing and lifetime contracts.
use std::ops::Range;

#[macro_use]
#[path = "../../log_line.rs"]
mod log_line;
#[cfg(any(target_os = "macos", apple_emulated, test))]
mod apple_awake;
#[cfg(any(target_os = "macos", apple_emulated, test))]
mod apple_grid;
#[cfg(any(target_os = "macos", apple_emulated, test))]
mod apple_memory;
#[cfg(any(target_os = "macos", apple_emulated, test))]
mod apple_passes;
#[cfg(any(target_os = "macos", apple_emulated, test))]
mod apple_queue;
#[cfg(any(target_os = "macos", apple_emulated, test))]
mod apple_text;
mod hip;
pub use hip::watch::{enable_hip_worker_watchdog, set_hip_cancel_check};
mod intel;
#[cfg(any(target_os = "macos", apple_emulated))]
mod metal;
#[cfg(any(target_os = "macos", apple_emulated))]
pub use apple_memory::{system_available, system_reserve};

type Result<T> = std::result::Result<T, String>;
const WORDS: usize = 32;
const BYTES: usize = WORDS * size_of::<u32>();
const QUEUE: usize = 1024;
const RESERVE: usize = 2 << 30;

/// Device-local buffer handles are opaque zero-based indices. Buffers
/// persist until the queue is closed. Host transfers use byte offsets.
pub struct Device {
    driver: Box<dyn Driver>,
    sizes: Vec<usize>,
    /// Bytes of each block behind `store` and `store_beside`.
    blocks: Vec<usize>,
    // A partially initialized weight bank has no entry in sizes and
    // therefore cannot pass validation for a read or kernel launch.
    pending: Option<(usize, usize)>,
    failed: bool,
}

struct Launch<'a> {
    name: &'a str,
    groups: u32,
    threads: u32,
    arena: usize,
    weights: usize,
    params: &'a [u32; WORDS],
}

#[derive(Debug, PartialEq)]
struct PeerCopy {
    dst: usize,
    dst_at: Range<usize>,
    src: usize,
    src_at: Range<usize>,
}

trait Driver: std::any::Any {
    fn architecture(&self) -> Option<&'static str> {
        None
    }
    // Native instruction family, output columns per group and work items.
    fn matrix_info(&self) -> Option<(&'static str, u32, u32)> {
        None
    }
    /// Whether kernels with Metal's tensor operations can run.
    fn tensors(&self) -> bool {
        false
    }
    fn name(&self) -> &str;
    fn pci(&self) -> Option<String> {
        None
    }
    fn free_bytes(&self) -> Option<u64> {
        None
    }
    fn max_allocation(&self) -> usize;
    fn allocate(&mut self, bytes: usize, clear: bool) -> Result<()>;
    fn write(&mut self, id: usize, region: Range<usize>, data: &[u8]) -> Result<()>;
    fn read(&mut self, id: usize, region: Range<usize>, dst: &mut [u8]) -> Result<()>;
    fn enqueue(&mut self, call: Launch<'_>) -> Result<()>;
    /// May start before earlier launches have finished. Running in order is always allowed.
    fn enqueue_beside(&mut self, call: Launch<'_>) -> Result<()> {
        self.enqueue(call)
    }
    fn peer_copy(&mut self, _src: &mut dyn Driver, _copy: PeerCopy) -> Result<bool> {
        Ok(false)
    }
    /// Add one zeroed, page-locked host allocation to the buffer list.
    fn host_buffer(&mut self, _bytes: usize) -> Result<bool> {
        Ok(false)
    }
    /// Add a finished weight buffer to the list of another queue of this
    /// device.
    fn lend(&mut self, _id: usize, _other: &mut dyn Driver) -> Result<bool> {
        Ok(false)
    }
    /// Add one zeroed host allocation to both devices' buffer lists.
    fn shared_host(&mut self, _other: &mut dyn Driver, _bytes: usize) -> Result<bool> {
        Ok(false)
    }
    fn exchange_fence(&mut self, _other: &mut dyn Driver) -> Result<bool> {
        Ok(false)
    }
    /// Add one page-locked host block for finished weights to the block list.
    /// The driver owns it and frees it only after all its work is complete.
    /// False if the backend has no store or the system locks no more memory.
    /// That is no device error.
    fn store(&mut self, _bytes: usize) -> Result<bool> {
        Ok(false)
    }
    /// Like `store`, but in the memory of `other`. This driver owns it.
    /// False if the pair cannot copy directly or `other` has no room.
    fn store_beside(&mut self, _other: &mut dyn Driver, _bytes: usize) -> Result<bool> {
        Ok(false)
    }
    /// Copy finished weights from the card to block bytes `at..`. Waits for
    /// earlier work and until the copy is complete.
    fn store_save(
        &mut self,
        _id: usize,
        _region: Range<usize>,
        _block: usize,
        _at: usize,
    ) -> Result<()> {
        Err("no weight store on this device".into())
    }
    /// Queue a copy of block bytes `at..` to the card. It runs after every
    /// earlier launch that uses the region and before every later one. May
    /// return before the copy is complete.
    fn store_load(
        &mut self,
        _id: usize,
        _region: Range<usize>,
        _block: usize,
        _at: usize,
    ) -> Result<()> {
        Err("no weight store on this device".into())
    }
    /// Whether the next five calls work.
    fn loads_ahead(&self) -> bool {
        false
    }
    /// Like `store_load` from system memory, but beside the launches. Runs
    /// after the last `ahead_turn`. No launch since then may use the region,
    /// and the first one that does needs a turn and a join before it.
    fn store_ahead(
        &mut self,
        _id: usize,
        _region: Range<usize>,
        _block: usize,
        _at: usize,
    ) -> Result<()> {
        Err("no loads beside launches on this device".into())
    }
    /// Later loads wait for all launches so far. The next join covers all
    /// loads so far.
    fn ahead_turn(&mut self) -> Result<()> {
        Ok(())
    }
    /// Later launches wait for the loads before the last turn.
    fn ahead_join(&mut self) -> Result<()> {
        Ok(())
    }
    /// Loads that are not complete. Never waits.
    fn ahead_left(&mut self) -> Result<usize> {
        Ok(0)
    }
    /// Copy finished weights between two buffers, in order with launches.
    fn copy_within(
        &mut self,
        _from: (usize, Range<usize>),
        _to: (usize, Range<usize>),
    ) -> Result<()> {
        Err("no copies on this device".into())
    }
    /// Whether the next four calls work. They let transfers run beside launches.
    fn transfers_beside(&self) -> bool {
        false
    }
    /// A point in the queue, numbered from 1, for `reach`.
    fn mark(&mut self) -> Result<u64> {
        Err("no marks on this device".into())
    }
    fn reach(&mut self, _mark: u64) -> Result<()> {
        Err("no marks on this device".into())
    }
    fn write_beside(&mut self, _id: usize, _region: Range<usize>, _data: &[u8]) -> Result<()> {
        Err("no independent transfers on this device".into())
    }
    fn read_beside(&mut self, _id: usize, _region: Range<usize>, _dst: &mut [u8]) -> Result<()> {
        Err("no independent transfers on this device".into())
    }
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
    fn finish(&mut self) -> Result<()>;
    /// Whether everything queued is complete. A device without a cheap query
    /// waits for it.
    fn idle(&mut self) -> Result<bool> {
        self.finish()?;
        Ok(true)
    }
}

fn region(sizes: &[usize], id: u32, offset: usize, len: usize) -> Result<Range<usize>> {
    let bytes = *sizes.get(id as usize).ok_or("unknown device buffer")?;
    if len == 0 || offset > bytes || len > bytes - offset {
        return Err("device transfer outside allocation".into());
    }
    Ok(offset..offset + len)
}

fn validate<'a>(
    count: usize,
    name: &'a str,
    groups: [u32; 3],
    threads: u32,
    buffers: &[u32],
    params: &'a [u32],
) -> Result<Launch<'a>> {
    if !(1..=128).contains(&name.len())
        || !name.bytes().all(|v| v.is_ascii_alphanumeric() || v == b'_')
        || groups[0] == 0
        || groups[1..] != [1, 1]
        || !(32..=1024).contains(&threads)
        || !threads.is_multiple_of(32)
        || groups[0].checked_mul(threads).is_none()
    {
        return Err("invalid GPU dispatch geometry or entry".into());
    }
    let [arena, weights] = *buffers else {
        return Err("expected arena and weight buffers".into());
    };
    if arena as usize >= count || weights as usize >= count {
        return Err("GPU dispatch refers to an unallocated buffer".into());
    }
    Ok(Launch {
        name,
        groups: groups[0],
        threads,
        arena: arena as usize,
        weights: weights as usize,
        params: params
            .try_into()
            .map_err(|_| "expected 32 parameter words")?,
    })
}

impl Device {
    /// Pick by the actual HIP target. Images are embedded by the trusted
    /// builder, never provided through a remote plan or a driver override.
    pub fn open_hip(ordinal: usize, images: &[&[u8]]) -> Result<Self> {
        if images.is_empty()
            || images
                .iter()
                .any(|img| img.is_empty() || img.len() > 64 << 20)
        {
            return Err("missing or oversized HIP code object".into());
        }
        Ok(Self {
            driver: Box::new(hip::Host::open_images(ordinal, images)?),
            sizes: Vec::new(),
            blocks: Vec::new(),
            pending: None,
            failed: false,
        })
    }

    /// Backend identity for peer admission, independent of product names.
    pub fn is_hip(&self) -> bool {
        (self.driver.as_ref() as &dyn std::any::Any).is::<hip::Host>()
    }
    pub fn architecture(&self) -> Option<&'static str> {
        self.driver.architecture()
    }

    /// Compile trusted UTF-8 device source for Metal or OpenCL, or load
    /// the selected target's embedded AMDGPU code object. No fallback.
    pub fn open(backend: &str, ordinal: usize, source: &[u8]) -> Result<Self> {
        if source.is_empty() || source.len() > 64 << 20 {
            return Err("missing or oversized native GPU program".into());
        }
        let driver: Box<dyn Driver> = match backend {
            "hip" => Box::new(hip::Host::open(ordinal, source)?),
            "intel" => Box::new(intel::Host::open(ordinal, source)?),
            #[cfg(any(target_os = "macos", apple_emulated))]
            "metal" => Box::new(metal::Host::open(ordinal, source)?),
            #[cfg(not(any(target_os = "macos", apple_emulated)))]
            "metal" => return Err("requires a real Apple GPU on macOS".into()),
            _ => return Err("expected hip, intel or metal".into()),
        };
        Ok(Self {
            driver,
            sizes: vec![],
            blocks: vec![],
            pending: None,
            failed: false,
        })
    }
    pub fn matrix_info(&self) -> Option<(&'static str, u32, u32)> {
        self.driver.matrix_info()
    }
    /// Whether kernels named `*_tensor` can run. Metal only.
    pub fn tensors(&self) -> bool {
        self.driver.tensors()
    }
    pub fn name(&self) -> &str {
        self.driver.name()
    }
    /// None means the runtime has no reliable current physical free count.
    pub fn free_bytes(&self) -> Option<u64> {
        self.driver.free_bytes()
    }
    /// Native domain:bus:device.function identity. None means the platform
    /// did not expose the location and cannot accept a pinned PCI request.
    pub fn pci(&self) -> Option<String> {
        self.driver.pci()
    }
    pub fn max_allocation(&self) -> usize {
        self.driver.max_allocation()
    }
    fn execute<T>(&mut self, action: impl FnOnce(&mut dyn Driver) -> Result<T>) -> Result<T> {
        if self.failed {
            return Err("GPU queue failed, recreate device".into());
        }
        let result = action(self.driver.as_mut());
        self.failed = result.is_err();
        result
    }
    pub fn alloc(&mut self, bytes: usize) -> Result<u32> {
        self.reserve(bytes, true)
    }
    /// Write the whole bank in order before allocating another buffer.
    /// The driver may skip its initial zero fill for this upload.
    pub fn alloc_weight(&mut self, bytes: usize) -> Result<u32> {
        self.reserve(bytes, false)
    }
    fn reserve(&mut self, bytes: usize, clear: bool) -> Result<u32> {
        if self.pending.is_some() {
            return Err("incomplete device weight bank".into());
        }
        if bytes == 0 || bytes > isize::MAX as usize {
            return Err("invalid allocation size".into());
        }
        let id = u32::try_from(self.sizes.len()).map_err(|_| "too many GPU allocations")?;
        self.execute(|d| d.allocate(bytes, clear))?;
        if clear {
            self.sizes.push(bytes);
        } else {
            self.pending = Some((bytes, 0));
        }
        Ok(id)
    }
    pub fn write(&mut self, buf: u32, offset: usize, data: &[u8]) -> Result<()> {
        if let Some((bytes, written)) = self.pending {
            if buf as usize != self.sizes.len() || offset != written {
                return Err("out-of-order weight upload".into());
            }
            let at = region(&[bytes], 0, offset, data.len())?;
            let end = at.end;
            self.execute(|d| d.write(buf as usize, at, data))?;
            if end == bytes {
                self.sizes.push(bytes);
                self.pending = None;
            } else {
                self.pending = Some((bytes, end));
            }
            return Ok(());
        }
        let at = region(&self.sizes, buf, offset, data.len())?;
        self.execute(|d| d.write(buf as usize, at, data))
    }
    pub fn read(&mut self, buf: u32, offset: usize, data: &mut [u8]) -> Result<()> {
        let at = region(&self.sizes, buf, offset, data.len())?;
        self.execute(|d| d.read(buf as usize, at, data))
    }
    /// Whether `mark`, `reach`, `write_beside` and `read_beside` work.
    pub fn transfers_beside(&self) -> bool {
        self.driver.transfers_beside()
    }
    /// Mark this point of the queue. Marks are reached in order.
    pub fn mark(&mut self) -> Result<u64> {
        self.execute(|d| d.mark())
    }
    /// Wait until everything before the mark is complete and readable.
    pub fn reach(&mut self, mark: u64) -> Result<()> {
        self.execute(|d| d.reach(mark))
    }
    /// Write without waiting for earlier launches. Later launches see the
    /// data. No launch before this point may still use the region: reach a
    /// mark behind its last use first.
    pub fn write_beside(&mut self, buf: u32, offset: usize, data: &[u8]) -> Result<()> {
        if self.pending.is_some() {
            return Err("incomplete device weight bank".into());
        }
        let at = region(&self.sizes, buf, offset, data.len())?;
        self.execute(|d| d.write_beside(buf as usize, at, data))
    }
    /// Read without waiting for the queue. The region's last write must lie
    /// before a mark that has been reached, and no later launch may write it.
    pub fn read_beside(&mut self, buf: u32, offset: usize, data: &mut [u8]) -> Result<()> {
        let at = region(&self.sizes, buf, offset, data.len())?;
        self.execute(|d| d.read_beside(buf as usize, at, data))
    }
    /// Try to copy exact bytes from a peer without a host staging buffer.
    /// Success orders prior source writes before the copy, and the copy
    /// before later uses on either queue. False leaves both buffers alone.
    /// A submission error can affect both queues and must not be retried.
    pub fn try_peer_copy(
        &mut self,
        dst: u32,
        dst_offset: usize,
        src: &mut Self,
        src_buf: u32,
        src_offset: usize,
        len: usize,
    ) -> Result<bool> {
        let copy = PeerCopy {
            dst: dst as usize,
            dst_at: region(&self.sizes, dst, dst_offset, len)?,
            src: src_buf as usize,
            src_at: region(&src.sizes, src_buf, src_offset, len)?,
        };
        self.both(src, |a, b| a.peer_copy(b, copy))
    }
    /// One zeroed, page-locked host buffer that kernels read and write in
    /// place, for data that is rarely used. It takes no device memory. Either
    /// launch argument accepts it. Copies between devices do not.
    /// None, before any allocation, when this backend has no such buffer.
    pub fn host_buffer(&mut self, bytes: usize) -> Result<Option<u32>> {
        if self.pending.is_some() {
            return Err("incomplete device weight bank".into());
        }
        if bytes == 0 || bytes > isize::MAX as usize {
            return Err("invalid allocation size".into());
        }
        let id = u32::try_from(self.sizes.len()).map_err(|_| "too many GPU allocations")?;
        if !self.execute(|d| d.host_buffer(bytes))? {
            return Ok(None);
        }
        self.sizes.push(bytes);
        Ok(Some(id))
    }
    /// One page-locked host block that only the two calls below use, or None
    /// if this backend has none or the system locks no more.
    pub fn store(&mut self, bytes: usize) -> Result<Option<u32>> {
        if self.pending.is_some() {
            return Err("incomplete device weight bank".into());
        }
        if bytes == 0 || bytes > isize::MAX as usize {
            return Err("invalid allocation size".into());
        }
        let id = u32::try_from(self.blocks.len()).map_err(|_| "too many host blocks")?;
        if !self.execute(|d| d.store(bytes))? {
            return Ok(None);
        }
        self.blocks.push(bytes);
        Ok(Some(id))
    }
    /// A block for the same two calls in the free memory of another card,
    /// whose own work never uses it. Copies then run from card to card. None
    /// if this pair has no direct way or the other card has no room. A
    /// failure of either device during a copy ends both.
    pub fn store_beside(&mut self, other: &mut Self, bytes: usize) -> Result<Option<u32>> {
        if self.pending.is_some() || other.pending.is_some() {
            return Err("incomplete device weight bank".into());
        }
        if bytes == 0 || bytes > isize::MAX as usize {
            return Err("invalid allocation size".into());
        }
        let id = u32::try_from(self.blocks.len()).map_err(|_| "too many weight blocks")?;
        if !self.both(other, |a, b| a.store_beside(b, bytes))? {
            return Ok(None);
        }
        self.blocks.push(bytes);
        Ok(Some(id))
    }
    /// Keep finished weights of a buffer in a block. Waits for earlier work.
    pub fn store_save(
        &mut self,
        (buf, offset): (u32, usize),
        (block, at): (u32, usize),
        len: usize,
    ) -> Result<()> {
        let from = region(&self.sizes, buf, offset, len)?;
        let to = region(&self.blocks, block, at, len)?;
        self.execute(|d| d.store_save(buf as usize, from, block as usize, to.start))
    }
    /// Copy kept weights to the card, in order with launches and writes.
    pub fn store_load(
        &mut self,
        (buf, offset): (u32, usize),
        (block, at): (u32, usize),
        len: usize,
    ) -> Result<()> {
        let to = region(&self.sizes, buf, offset, len)?;
        let from = region(&self.blocks, block, at, len)?;
        self.execute(|d| d.store_load(buf as usize, to, block as usize, from.start))
    }
    /// Whether the next five calls work.
    pub fn loads_ahead(&self) -> bool {
        self.driver.loads_ahead()
    }
    /// Like `store_load` from a block in system memory, but beside launches.
    /// Runs after the launches before the last `ahead_turn`. Later launches
    /// may use the region only after another turn and a join.
    pub fn store_ahead(
        &mut self,
        (buf, offset): (u32, usize),
        (block, at): (u32, usize),
        len: usize,
    ) -> Result<()> {
        let to = region(&self.sizes, buf, offset, len)?;
        let from = region(&self.blocks, block, at, len)?;
        self.execute(|d| d.store_ahead(buf as usize, to, block as usize, from.start))
    }
    /// Later loads wait for all launches so far, and the next join covers
    /// all loads so far. Queues only.
    pub fn ahead_turn(&mut self) -> Result<()> {
        self.execute(|d| d.ahead_turn())
    }
    /// Later launches wait for the loads before the last turn. Queues only.
    pub fn ahead_join(&mut self) -> Result<()> {
        self.execute(|d| d.ahead_join())
    }
    /// How many loads are not complete. Never waits.
    pub fn ahead_left(&mut self) -> Result<usize> {
        self.execute(|d| d.ahead_left())
    }
    /// Copy finished weights between two buffers of this device, in order
    /// with launches and writes.
    pub fn copy_within(
        &mut self,
        (from, offset): (u32, usize),
        (to, at): (u32, usize),
        len: usize,
    ) -> Result<()> {
        let source = region(&self.sizes, from, offset, len)?;
        let target = region(&self.sizes, to, at, len)?;
        if from == to && source.start < target.end && target.start < source.end {
            return Err("copy onto itself".into());
        }
        self.execute(|d| d.copy_within((from as usize, source), (to as usize, target)))
    }
    /// Let `other`, a second queue of the same physical device, read a
    /// finished weight buffer. Returns its id there. Neither side can write
    /// it from now on. The one that closes last frees it.
    /// None if the two are not on one device that supports this.
    pub fn lend(&mut self, buf: u32, other: &mut Self) -> Result<Option<u32>> {
        if self.pending.is_some() || other.pending.is_some() {
            return Err("incomplete device weight bank".into());
        }
        let bytes = *self
            .sizes
            .get(buf as usize)
            .ok_or("unknown device buffer")?;
        let id = u32::try_from(other.sizes.len()).map_err(|_| "too many GPU allocations")?;
        if !self.both(other, |a, b| a.lend(buf as usize, b))? {
            return Ok(None);
        }
        other.sizes.push(bytes);
        Ok(Some(id))
    }
    /// One zeroed, page-locked host buffer that kernels on both devices
    /// read and write in place. Returns its id here and on `other`. Either
    /// launch argument accepts it. Copies between devices do not.
    /// None, before any allocation, when this pair cannot share memory.
    pub fn shared_host(&mut self, other: &mut Self, bytes: usize) -> Result<Option<(u32, u32)>> {
        if self.pending.is_some() || other.pending.is_some() {
            return Err("incomplete device weight bank".into());
        }
        if bytes == 0 || bytes > isize::MAX as usize {
            return Err("invalid allocation size".into());
        }
        let id = |d: &Self| u32::try_from(d.sizes.len()).map_err(|_| "too many GPU allocations");
        let ids = (id(self)?, id(other)?);
        if !self.both(other, |a, b| a.shared_host(b, bytes))? {
            return Ok(None);
        }
        self.sizes.push(bytes);
        other.sizes.push(bytes);
        Ok(Some(ids))
    }
    /// Queued order between two devices, without a CPU wait: everything
    /// launched on either device before this call completes, and its shared
    /// writes are visible, before anything launched later on either device.
    ///
    /// Two generations per shared slot suffice when each device writes
    /// generation k%2 of its own region between fences k-1 and k, and reads
    /// the other region of that generation only between fences k and k+1.
    pub fn exchange_fence(&mut self, other: &mut Self) -> Result<bool> {
        self.both(other, |a, b| a.exchange_fence(b))
    }
    // An error can affect both queues. Neither may be used again.
    fn both(
        &mut self,
        other: &mut Self,
        submit: impl FnOnce(&mut dyn Driver, &mut dyn Driver) -> Result<bool>,
    ) -> Result<bool> {
        if self.failed || other.failed {
            return Err("GPU queue failed, recreate device".into());
        }
        let result = submit(self.driver.as_mut(), other.driver.as_mut());
        if result.is_err() {
            self.failed = true;
            other.failed = true;
        }
        result
    }
    /// Enqueue a one-dimensional work grid. Each launch snapshots its
    /// parameters. The arena and weights may be the same allocation when
    /// the entry does not access one of those arguments.
    pub fn launch(
        &mut self,
        name: &str,
        groups: [u32; 3],
        threads: u32,
        buffers: &[u32],
        params: &[u32],
    ) -> Result<()> {
        let call = validate(self.sizes.len(), name, groups, threads, buffers, params)?;
        self.execute(|d| d.enqueue(call))
    }
    /// Like `launch`, but independent of the launch before it: the two may
    /// run at the same time. The next ordinary launch waits for both.
    pub fn launch_beside(
        &mut self,
        name: &str,
        groups: [u32; 3],
        threads: u32,
        buffers: &[u32],
        params: &[u32],
    ) -> Result<()> {
        let call = validate(self.sizes.len(), name, groups, threads, buffers, params)?;
        self.execute(|d| d.enqueue_beside(call))
    }
    /// Submit queued work to this device without waiting for completion.
    pub fn flush(&mut self) -> Result<()> {
        self.execute(|d| d.flush())
    }
    pub fn finish(&mut self) -> Result<()> {
        self.execute(|d| d.finish())
    }
    /// Whether everything queued is complete, without waiting for it if the
    /// device can tell. Only `finish` has a time limit.
    pub fn idle(&mut self) -> Result<bool> {
        self.execute(|d| d.idle())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Recorder(Option<fn(PeerCopy) -> Result<bool>>);
    impl Driver for Recorder {
        fn name(&self) -> &str {
            "test"
        }
        fn max_allocation(&self) -> usize {
            16
        }
        fn allocate(&mut self, _: usize, clear: bool) -> Result<()> {
            assert!(!clear);
            Ok(())
        }
        fn write(&mut self, id: usize, at: Range<usize>, data: &[u8]) -> Result<()> {
            assert_eq!(id, 0);
            assert_eq!(at.len(), data.len());
            if data[0] == 255 {
                return Err("interrupted transfer".into());
            }
            Ok(())
        }
        fn read(&mut self, _: usize, _: Range<usize>, _: &mut [u8]) -> Result<()> {
            Ok(())
        }
        fn enqueue(&mut self, _: Launch<'_>) -> Result<()> {
            Ok(())
        }
        fn peer_copy(&mut self, _: &mut dyn Driver, copy: PeerCopy) -> Result<bool> {
            self.0.map_or(Ok(false), |call| call(copy))
        }
        fn finish(&mut self) -> Result<()> {
            Ok(())
        }
    }
    fn recorder(call: Option<fn(PeerCopy) -> Result<bool>>) -> Device {
        Device {
            driver: Box::new(Recorder(call)),
            sizes: vec![],
            blocks: vec![],
            pending: None,
            failed: false,
        }
    }
    #[test]
    fn peer_copy_requires_both_published_byte_ranges() {
        let mut dst = recorder(Some(|copy| {
            assert_eq!(
                copy,
                PeerCopy {
                    dst: 0,
                    dst_at: 3..10,
                    src: 1,
                    src_at: 5..12
                }
            );
            Ok(true)
        }));
        dst.sizes.push(10);
        let mut src = recorder(None);
        src.sizes.extend([1, 12]);
        let weight = src.alloc_weight(16).unwrap();
        assert!(dst.try_peer_copy(0, 3, &mut src, weight, 0, 7).is_err());
        assert!(src.try_peer_copy(weight, 0, &mut dst, 0, 3, 7).is_err());
        for (at, from, len) in [
            (4, 5, 7),
            (3, 6, 7),
            (3, 5, 0),
            (0, 0, usize::MAX),
            (usize::MAX, 5, 7),
        ] {
            assert!(dst.try_peer_copy(0, at, &mut src, 1, from, len).is_err());
        }
        assert!(dst.try_peer_copy(0, 3, &mut src, 1, 5, 7).unwrap());
        assert!(!src.try_peer_copy(1, 5, &mut dst, 0, 3, 7).unwrap());
        dst.flush().unwrap();
        src.finish().unwrap();
    }
    #[test]
    fn peer_submission_failure_poisoning_is_bidirectional() {
        let mut dst = recorder(Some(|_| Err("copy submitted but wait failed".into())));
        let mut src = recorder(None);
        dst.sizes.push(8);
        src.sizes.push(8);
        assert!(dst.try_peer_copy(0, 1, &mut src, 0, 2, 6).is_err());
        assert!(dst.finish().is_err());
        assert!(src.flush().is_err());
        let mut other = recorder(None);
        other.sizes.push(8);
        assert!(other.try_peer_copy(0, 0, &mut src, 0, 0, 8).is_err());
        other.finish().unwrap();
    }
    #[test]
    fn a_device_without_a_store_declines_and_ranges_are_checked_first() {
        let mut d = recorder(None);
        d.sizes.push(8);
        assert_eq!(d.store(16), Ok(None));
        assert!(d.store(0).is_err());
        assert!(d.store_load((0, 0), (0, 0), 8).is_err());
        assert!(d.store_ahead((0, 0), (0, 0), 8).is_err());
        assert!(!d.loads_ahead());
        for (from, to, len) in [
            ((0, 0), (0, 4), 8),
            ((0, 0), (0, 2), 4),
            ((0, 0), (1, 0), 4),
        ] {
            assert!(d.copy_within(from, to, len).is_err());
        }
        // Neither refusal is a device error.
        d.finish().unwrap();
        d.blocks.push(16);
        for (buf, at, len) in [(0, 0, 9), (0, 9, 8), (1, 0, 8), (0, 0, 0)] {
            assert!(d.store_save((buf, 0), (0, at), len).is_err());
        }
        d.finish().unwrap();
        // In range, the driver without a store reports it.
        assert!(d.store_load((0, 0), (0, 8), 8).is_err());
        assert!(d.finish().is_err());
    }
    #[test]
    fn publish_only_after_complete_sequential_upload() {
        for last in [0, 255] {
            let mut d = recorder(None);
            let id = d.alloc_weight(4).unwrap();
            assert!(d.alloc(4).is_err());
            assert!(d.write(id, 1, &[1]).is_err());
            d.write(id, 0, &[1, 2, 3]).unwrap();
            assert!(d.write(id, 2, &[1]).is_err());
            assert!(d.write(id, 3, &[1, 2]).is_err());
            assert!(d.read(id, 0, &mut [0]).is_err());
            let launch =
                |dev: &mut Device| dev.launch("test", [1, 1, 1], 64, &[id, id], &[0; WORDS]);
            assert!(launch(&mut d).is_err());
            assert_eq!(d.write(id, 3, &[last]).is_ok(), last == 0);
            assert_eq!(d.read(id, 0, &mut [0]).is_ok(), last == 0);
            assert_eq!(launch(&mut d).is_ok(), last == 0);
            assert_eq!(d.sizes.len(), usize::from(last == 0));
        }
    }
    #[test]
    fn no_accidental_software_or_empty_program() {
        for backend in ["cpu", "vulkan", "", "metal", "hip", "intel"] {
            assert!(Device::open(backend, 0, &[]).is_err());
        }
        assert!(Device::open("cpu", 0, b"ignored").is_err());
    }
    #[test]
    fn ranges_do_not_wrap_or_cross_buffers() {
        let sizes = [4, 6 << 30];
        assert_eq!(region(&sizes, 0, 0, 4).unwrap(), 0..4);
        assert!(region(&sizes, 0, 1, 4).is_err());
        assert!(region(&sizes, 1, (6 << 30) - 1, 1).is_ok());
        assert!(region(&sizes, 0, usize::MAX, 2).is_err());
        assert!(region(&sizes, 1, 1, usize::MAX).is_err());
        assert!(region(&sizes, 2, 0, 1).is_err());
        assert!(region(&sizes, 0, 0, 0).is_err());
    }
    #[test]
    fn dispatch_requires_a_valid_native_geometry_and_abi() {
        let ready = |name, grid, threads, b, p| validate(2, name, grid, threads, b, p).is_ok();
        let params = [0; WORDS];
        for t in [32, 64, 128, 256, 512, 1024] {
            assert!(ready("step_1", [41, 1, 1], t, &[0, 1], &params));
        }
        assert!(!ready("step", [1, 1, 1], 16, &[0, 1], &params));
        assert!(!ready("step", [u32::MAX, 1, 1], 32, &[0, 1], &params));
        assert!(!ready("step", [1, 1, 1], 32, &[0, 1], &params[..31]));
        assert!(!ready("step", [1, 1, 1], 32, &[0, 2], &params));
        assert!(!ready("step", [1, 1, 1], 32, &[0], &params));
        assert!(!ready("step\0", [1, 1, 1], 32, &[0, 1], &params));
        assert!(!ready("step", [1, 2, 1], 32, &[0, 1], &params));
        assert!(!ready("step", [1, 1, 1], 1056, &[0, 1], &params));
    }
}
