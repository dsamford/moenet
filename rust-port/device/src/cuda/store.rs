//! Weights in page-locked system memory, in the layout the card uses. A
//! loader packs them once on the card and reads them back, so a later upload
//! is one copy without staging or repacking.
use super::{Device, Driver, Handle, Library, Result};
use std::ptr::null_mut;

type Allocate = unsafe extern "system" fn(*mut Handle, usize, u32) -> i32;
type Send = unsafe extern "system" fn(u64, *const std::ffi::c_void, usize, Handle) -> i32;
type Release = unsafe extern "system" fn(Handle) -> i32;

/// System memory that stays available beside the store.
const SPARE: u64 = 8 << 30;

struct Block {
    at: Handle,
    bytes: usize,
}

#[derive(Default)]
pub(super) struct Store {
    blocks: Vec<Block>,
    /// Bytes the plan still allows.
    left: u64,
    #[cfg(windows)]
    pending_host: u64,
    #[cfg(windows)]
    timed_out: bool,
    copy: Option<(Send, Release)>,
    pub(super) sent: u64,
}

#[cfg(not(windows))]
fn available() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    line.split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

/// Hold the admission lock only while sampling and allocating. Neither the
/// weight pack nor any subsequent GPU transfer needs the lock.
#[cfg(windows)]
pub(super) struct Admission {
    guard: moenet_reference::PinGuard,
    before: (u64, u64),
    pending: u64,
    page: u64,
    pub(super) room: u64,
}

#[cfg(windows)]
impl Admission {
    pub(super) fn start(limit: u64) -> Option<Self> {
        let guard = moenet_reference::PinGuard::acquire()?;
        Self::sample(guard, limit, 0).filter(|a| a.room > 0)
    }

    fn sample(guard: moenet_reference::PinGuard, limit: u64, draft: u64) -> Option<Self> {
        let (page, physical, commit) = guard.headroom()?;
        let pending = draft.checked_next_multiple_of(page)?;
        let room =
            crate::device_bounds::optional_pin_budget(physical, commit, limit, page, pending);
        Some(Self {
            guard,
            before: (physical, commit),
            pending,
            page,
            room,
        })
    }

    fn optional(store: &mut Store) -> Option<Self> {
        // After a timeout, later tensors can still claim an idle mutex
        // without waiting a second for every remaining layer.
        let lock = if store.timed_out {
            moenet_reference::PinGuard::try_acquire()
        } else {
            moenet_reference::PinGuard::acquire()
        };
        let Some(guard) = lock else {
            store.timed_out = true;
            return None;
        };
        Self::sample(guard, store.left, store.pending_host)
    }

    fn report(self, bytes: usize, after: Option<(u64, u64, u64)>) {
        let (physical, commit) = self.before;
        let (pending, room) = (self.pending, self.room);
        drop(self);
        if std::env::var_os("MOENET_CUDA_PIN_TRACE").is_some() {
            let (_, end_phys, end_commit) = after.unwrap_or_default();
            eprintln!("cuda_pin,physical,{physical},commit,{commit},draft,{pending},room,{room},attempt,{bytes},after_physical,{end_phys},after_commit,{end_commit}");
        }
    }

    pub(super) fn safe(&self) -> bool {
        headroom_kept(self.guard.headroom(), self.pending)
    }
}

#[cfg(windows)]
fn headroom_kept(sample: Option<(u64, u64, u64)>, pending: u64) -> bool {
    sample
        .is_some_and(|(_, physical, commit)| physical.min(commit).saturating_sub(pending) >= SPARE)
}

fn retry_store<T>(
    mut count: usize,
    mut attempt: impl FnMut(&mut usize) -> Result<Option<T>>,
) -> Result<Option<T>> {
    // Retry at half the actual size, even when memory already limited it.
    // Zero means that we could not safely attempt an allocation.
    let attempts = if cfg!(windows) { 3 } else { 1 };
    for _ in 0..attempts {
        if count == 0 {
            break;
        }
        if let Some(block) = attempt(&mut count)? {
            return Ok(Some(block));
        }
        count /= 2;
    }
    Ok(None)
}

#[cfg(all(windows, test))]
#[test]
fn host_budget_checks_commit_pages_and_telemetry() {
    use crate::device_bounds::pin_budget;
    let guard = moenet_reference::PinGuard::acquire().expect("pin admission mutex");
    let (page, physical, commit) = guard.headroom().expect("Windows memory status");
    assert!(page.is_power_of_two());
    assert_eq!(pin_budget(physical, commit, page - 1, page), 0);
    assert_eq!(pin_budget(SPARE, u64::MAX, u64::MAX, page), 0);
    assert_eq!(pin_budget(u64::MAX, SPARE + page - 1, u64::MAX, page), 0);
    assert_eq!(pin_budget(u64::MAX, SPARE + page, u64::MAX, page), page);
    drop(guard);
    assert!(Admission::start(0).is_none());
}

#[cfg(all(windows, test))]
#[test]
fn optional_store_preserves_draft_on_both_limits() {
    use crate::device_bounds::optional_pin_budget;
    let page = 4096;
    for draft in [0, 816 << 20, 1496 << 20, 1536 << 20] {
        let floor = SPARE + draft;
        for (p, c) in [(floor, u64::MAX), (u64::MAX, floor)] {
            assert_eq!(optional_pin_budget(p, c, u64::MAX, page, draft), 0);
            assert!(headroom_kept(Some((page, p, c)), draft));
            assert!(!headroom_kept(Some((page, p - 1, c - 1)), draft));
        }
        assert_eq!(
            optional_pin_budget(floor + 8191, floor + 9000, u64::MAX, page, draft),
            page
        );
        assert_eq!(
            optional_pin_budget(u64::MAX, u64::MAX, page, page, draft),
            page
        );
    }
    assert!(!headroom_kept(None, 0));
    let guard = moenet_reference::PinGuard::acquire().unwrap();
    let a = Admission::sample(guard, 0, 4097).unwrap();
    assert_eq!(a.pending, 4097u64.next_multiple_of(a.page));
    assert_eq!(a.room, 0);
}

#[cfg(all(windows, test))]
#[test]
fn optional_pins_retry_real_counts_and_propagate_driver_errors() {
    let mut counts = vec![];
    let got = retry_store(512, |n| {
        *n = (*n).min(101);
        counts.push(*n);
        Ok((*n <= 25).then_some(*n))
    })
    .unwrap();
    assert_eq!((counts, got), (vec![101, 50, 25], Some(25)));
    let mut calls = 0;
    assert_eq!(
        retry_store::<()>(512, |_| {
            calls += 1;
            Ok(None)
        }),
        Ok(None)
    );
    assert_eq!(calls, 3);
    assert!(retry_store::<()>(512, |_| {
        calls += 1;
        Err("device error".into())
    })
    .is_err());
    assert_eq!(calls, 4);
    assert_eq!(
        retry_store::<()>(512, |n| {
            calls += 1;
            *n = 0;
            Ok(None)
        }),
        Ok(None)
    );
    assert_eq!(calls, 5);
}

#[cfg(all(windows, test))]
#[test]
fn a_timed_out_store_can_admit_later_tensors_without_another_wait() {
    // Keep other parallel tests off the named mutex. The owning thread
    // can re-enter it so the nonblocking case is deterministic.
    let _held = moenet_reference::PinGuard::acquire().unwrap();
    // A different thread must fall back immediately without discarding
    // its budget. Only the owning thread can re-enter the mutex.
    std::thread::spawn(|| {
        let mut contended = Store {
            left: 16 << 20,
            timed_out: true,
            ..Store::default()
        };
        assert!(Admission::optional(&mut contended).is_none());
        assert_eq!(contended.left, 16 << 20);
    })
    .join()
    .unwrap();
    let mut store = Store {
        left: 16 << 20,
        timed_out: true,
        pending_host: u64::MAX,
        ..Store::default()
    };
    // Cannot round this reservation up to a whole page. No budget is lost.
    assert!(Admission::optional(&mut store).is_none());
    store.pending_host = 816 << 20;
    let a = Admission::optional(&mut store).unwrap();
    assert_eq!(a.pending, 816 << 20);
    assert_eq!(store.left, 16 << 20);
    assert!(a.room <= store.left);
}

impl Store {
    fn allocate(&mut self, api: &Driver, lib: &Library, bytes: usize) -> Result<Option<u32>> {
        let id = u32::try_from(self.blocks.len()).map_err(|_| "too many host blocks")?;
        // SAFETY: signatures follow cuda.h. The device keeps `lib` loaded for
        // as long as it owns these blocks.
        unsafe {
            macro_rules! symbol {
                ($name:literal, $ty:ty) => {
                    *lib.get::<$ty>(concat!($name, "\0").as_bytes())
                        .map_err(|e| e.to_string())?
                };
            }
            let allocate = symbol!("cuMemHostAlloc", Allocate);
            if self.copy.is_none() {
                self.copy = Some((
                    symbol!("cuMemcpyHtoDAsync_v2", Send),
                    symbol!("cuMemFreeHost", Release),
                ));
            }
            let mut at = null_mut();
            match allocate(&mut at, bytes, 0) {
                0 => {}
                // OUT_OF_MEMORY and OPERATING_SYSTEM: the system locks no more.
                2 | 304 => return Ok(None),
                status => api.check("allocate expert store", status)?,
            }
            self.blocks.push(Block { at, bytes });
        }
        Ok(Some(id))
    }

    fn at(&self, block: u32, offset: usize, len: usize) -> Result<*mut u8> {
        let b = self
            .blocks
            .get(block as usize)
            .ok_or("unknown host block")?;
        if len == 0 || offset.checked_add(len).is_none_or(|end| end > b.bytes) {
            return Err("transfer exceeds its host block".into());
        }
        // SAFETY: inside the allocation.
        Ok(unsafe { b.at.cast::<u8>().add(offset) })
    }

    /// Called with the context current.
    pub(super) fn shutdown(&mut self, api: &Driver) -> Result<()> {
        if let Some((_, release)) = self.copy.filter(|_| !self.blocks.is_empty()) {
            eprintln!("cuda_store,{},{}", self.blocks.len(), self.sent);
            // SAFETY: no copy owns a block once the context is idle.
            api.check("finish expert copies", unsafe { (api.sync)() })?;
            for b in self.blocks.drain(..) {
                // SAFETY: allocated by this driver and released once.
                super::cleanup(api.check("release expert store", unsafe { release(b.at) }));
            }
        }
        Ok(())
    }
}

impl Device {
    #[cfg(windows)]
    pub(crate) fn check_host(bytes: u64) -> Result<()> {
        if bytes > 0 && Admission::start(u64::MAX).is_none_or(|a| a.room < bytes) {
            return Err(
                "MTP embeddings exceed available host memory or telemetry is unavailable".into(),
            );
        }
        Ok(())
    }

    #[cfg(windows)]
    pub fn reserve_host(&mut self, bytes: u64) {
        self.store.pending_host = bytes;
    }

    /// Allow at most `bytes` of page-locked weights.
    pub fn store_limit(&mut self, bytes: u64) {
        self.store.left = bytes;
    }

    /// Host memory for up to `want` items of `size` bytes: the block and how
    /// many fit. None when the plan or the system allows no more.
    pub fn store(&mut self, want: usize, size: usize) -> Result<Option<(u32, usize)>> {
        if want == 0 || size == 0 || self.store.left < size as u64 {
            return Ok(None);
        }
        retry_store(want, |count| self.store_once(count, size))
    }

    fn store_once(&mut self, want: &mut usize, size: usize) -> Result<Option<(u32, usize)>> {
        #[cfg(windows)]
        let Some(admission) = Admission::optional(&mut self.store) else {
            *want = 0;
            eprintln!("expert_store,skipped,host memory guard unavailable");
            return Ok(None);
        };
        #[cfg(windows)]
        let room = admission.room;
        #[cfg(not(windows))]
        let room = available().map_or(u64::MAX, |v| v.saturating_sub(SPARE));
        let n = (self.store.left.min(room) / size as u64).min(*want as u64) as usize;
        *want = n;
        if n == 0 {
            #[cfg(windows)]
            admission.report(0, None);
            return Ok(None);
        }
        let bytes = n.checked_mul(size).ok_or("host block overflow")?;
        #[cfg(windows)]
        let charge = (bytes as u64)
            .checked_next_multiple_of(admission.page)
            .ok_or("expert store page overflow")?;
        #[cfg(not(windows))]
        let charge = bytes as u64;
        #[cfg(windows)]
        let mut after = None;
        let (store, library) = (&mut self.store, &self.library);
        let block = self.ctx.run(|api| {
            let allocated = store.allocate(api, library, bytes)?;
            #[cfg(windows)]
            {
                after = admission.guard.headroom();
            }
            #[cfg(windows)]
            if allocated.is_some() && !headroom_kept(after, admission.pending) {
                let (_, release) = store.copy.ok_or("missing expert store driver")?;
                let unused = store
                    .blocks
                    .pop()
                    .ok_or("missing expert store allocation")?;
                // SAFETY: this block has never been published or submitted for DMA.
                api.check("return unused expert store", unsafe { release(unused.at) })?;
                return Ok(None);
            }
            Ok(allocated)
        })?;
        #[cfg(windows)]
        admission.report(bytes, after);
        match block {
            Some(b) => {
                self.store.left = self
                    .store
                    .left
                    .checked_sub(charge)
                    .ok_or("expert store exceeded its cap")?;
                eprintln!(
                    "expert_store,block,{b},pinned_bytes,{bytes},left,{}",
                    self.store.left
                );
            }
            None => {
                eprintln!("expert_store,refused,{bytes}");
                #[cfg(not(windows))]
                {
                    self.store.left = 0;
                }
            }
        }
        Ok(block.map(|b| (b, n)))
    }

    /// Read finished weights back from the card. Waits for earlier work.
    pub fn store_save(
        &mut self,
        (buf, offset): (u32, usize),
        (block, at): (u32, usize),
        len: usize,
    ) -> Result<()> {
        let src = self.buffer(buf)?.at(offset, len)?;
        let dst = self.store.at(block, at, len)?;
        self.submit()?;
        // SAFETY: both ranges are checked, and the copy ends before return.
        self.ctx.run(|api| {
            api.check("keep weights", unsafe {
                (api.download)(dst.cast(), src, len)
            })
        })
    }

    /// Copy stored weights to the card, in order with launches and writes.
    pub fn store_load(
        &mut self,
        (buf, offset): (u32, usize),
        (block, at): (u32, usize),
        len: usize,
    ) -> Result<()> {
        let buffer = self.buffer(buf)?;
        buffer.writable()?;
        let dst = buffer.at(offset, len)?;
        let src = self.store.at(block, at, len)?;
        let (send, _) = self.store.copy.ok_or("no expert store")?;
        self.submit()?;
        // SAFETY: both ranges are checked. Blocks are only written by
        // `store_save` during loading and live until the context is idle.
        self.ctx.run(|api| {
            api.check("load stored weights", unsafe {
                send(dst, src.cast(), len, null_mut())
            })
        })?;
        self.store.sent += len as u64;
        Ok(())
    }
}
