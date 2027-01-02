//! One page-locked host buffer for two devices: the sending card writes it,
//! the receiving card reads it, and the processor copies nothing. The buffer
//! is ordinary memory that no driver has allocated, and every driver registers
//! it: the usual way between any two cards, on every system. Drivers don't
//! always accept each other's allocations, and one of them crashes on those of
//! its own other contexts.
use super::{
    region,
    window::{Place, Window, BYTES, PIECE},
    Device, Result,
};
use std::{
    alloc::{alloc, dealloc, Layout},
    cell::{Cell, RefCell},
    rc::Rc,
    time::Instant,
};

/// The kernel moves small pages when it makes room for large ones, and a card
/// with registered pages pauses for that. It leaves pages in place that a
/// driver has pinned. CUDA pins, HIP and Intel's drivers don't. Without that
/// the block has large pages, which compaction skips, and a memory lock, which
/// stops swapping and keeps the kernel from splitting pages full of zeros.
/// An administrator who takes memory offline can still move them.
pub(crate) const PAGE: usize = 2 << 20;
pub(crate) const BLOCK: usize = BYTES.next_multiple_of(PAGE);

/// What a driver does when the kernel wants to move registered pages.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Moves {
    /// It keeps them in place.
    Pins,
    /// It waits for the copies that use them.
    Waits,
    /// It stops everything on its card until they are back.
    Stops,
}

/// Undoes a registration. False if the driver may still use the pages.
pub type Unregister = Box<dyn Fn() -> bool>;

/// `BLOCK` bytes. Every driver that uses it holds it, and lets go only after
/// its queue has drained. After a failed queue it is never freed.
pub(crate) struct HostBlock {
    pub(crate) at: *mut u8,
    free: Box<dyn Fn()>,
    /// Drivers that know the pages for all their devices, and how each
    /// forgets them again.
    pins: RefCell<Vec<(&'static str, Unregister)>>,
    /// The kernel never moves the pages while the first driver knows them.
    still: Cell<bool>,
}
impl HostBlock {
    /// `free` runs once, after the last driver has let go.
    pub(crate) fn new(at: *mut u8, free: Box<dyn Fn()>) -> Rc<Self> {
        Rc::new(Self {
            at,
            free,
            pins: Default::default(),
            still: Cell::new(false),
        })
    }
    /// Memory of the process, in large pages if the kernel has them.
    fn plain() -> Option<Rc<Self>> {
        let layout = Layout::from_size_align(BLOCK, PAGE).ok()?;
        // SAFETY: a size above zero.
        let at = unsafe { alloc(layout) };
        if at.is_null() {
            return None;
        }
        let free = move || {
            unlock(at);
            advise(at, FORK);
            // SAFETY: allocated above with this layout.
            unsafe { dealloc(at, layout) };
        };
        let block = Self::new(at, Box::new(free));
        // The first touch brings the pages.
        advise(at, HUGE);
        // A fork would make the kernel protect the pages again.
        advise(at, NO_FORK);
        // SAFETY: the whole new block.
        unsafe { at.write_bytes(0, BLOCK) };
        Some(block)
    }
    pub(crate) fn pin(&self, driver: &'static str, undo: Unregister) {
        self.pins.borrow_mut().push((driver, undo));
    }
    pub(crate) fn hold_still(&self) {
        self.still.set(true);
    }
    pub(crate) fn pinned(&self, driver: &str) -> bool {
        self.pins.borrow().iter().any(|(d, _)| *d == driver)
    }
}
impl Drop for HostBlock {
    fn drop(&mut self) {
        // All of them, even after a failure. Then the pages stay. The one that
        // keeps them still came first and goes last.
        let pins = self.pins.borrow();
        if pins.iter().rev().filter(|(_, undo)| !undo()).count() == 0 {
            (self.free)();
        }
    }
}

/// MADV_HUGEPAGE, MADV_DONTFORK, MADV_DOFORK and MADV_COLLAPSE.
const HUGE: i32 = 14;
const NO_FORK: i32 = 10;
const FORK: i32 = 11;
#[cfg(target_os = "linux")]
const COLLAPSE: i32 = 25;
#[cfg(not(target_os = "linux"))]
fn advise(_: *mut u8, _: i32) {}
#[cfg(target_os = "linux")]
fn advise(block: *mut u8, advice: i32) {
    extern "C" {
        fn madvise(at: *mut std::ffi::c_void, bytes: usize, advice: i32) -> i32;
    }
    if block.align_offset(PAGE) == 0 {
        // SAFETY: whole pages of a live block. No advice here changes a byte,
        // and a refusal leaves everything as it was.
        unsafe { madvise(block.cast(), BLOCK, advice) };
    }
}

#[cfg(target_os = "linux")]
extern "C" {
    fn mlock(at: *const std::ffi::c_void, bytes: usize) -> i32;
    fn munlock(at: *const std::ffi::c_void, bytes: usize) -> i32;
}
/// Keep the block out of swap. False if the limit for locked memory is too
/// small (`ulimit -l`, or `--ulimit memlock=-1` for a container).
#[cfg(target_os = "linux")]
fn lock(block: *mut u8) -> bool {
    // SAFETY: a live block. Locking changes no byte.
    unsafe { mlock(block.cast(), BLOCK) == 0 }
}
#[cfg(target_os = "linux")]
fn unlock(block: *mut u8) {
    // SAFETY: as above. It does nothing to memory that isn't locked.
    unsafe { munlock(block.cast(), BLOCK) };
}
#[cfg(not(target_os = "linux"))]
fn lock(_: *mut u8) -> bool {
    false
}
#[cfg(not(target_os = "linux"))]
fn unlock(_: *mut u8) {}

/// With several memory nodes the kernel may take pages away for a moment, to
/// see who uses them. A card with registered pages pauses for that too.
fn watches_pages() -> bool {
    let set = std::fs::read_to_string("/proc/sys/kernel/numa_balancing");
    set.is_ok_and(|s| s.trim() != "0")
}

/// Ask again for large pages. Whether the kernel gave them for the whole
/// block, or None if it does not say.
#[cfg(target_os = "linux")]
pub(crate) fn large_pages(block: &HostBlock) -> Option<bool> {
    advise(block.at, HUGE);
    advise(block.at, COLLAPSE);
    let text = std::fs::read_to_string("/proc/self/smaps").ok()?;
    large_bytes(&text, block.at as usize, BLOCK).map(|n| n >= BLOCK)
}
#[cfg(not(target_os = "linux"))]
pub(crate) fn large_pages(_: &HostBlock) -> Option<bool> {
    None
}

/// Large pages in the mappings that touch a range.
#[cfg(any(target_os = "linux", test))]
fn large_bytes(smaps: &str, at: usize, bytes: usize) -> Option<usize> {
    let range = |line: &str| {
        let (from, to) = line.split_once(' ')?.0.split_once('-')?;
        let number = |s| usize::from_str_radix(s, 16).ok();
        Some((number(from)?, number(to)?))
    };
    let (mut inside, mut found, mut sum) = (false, false, 0);
    for line in smaps.lines() {
        if let Some((from, to)) = range(line) {
            inside = from < at + bytes && at < to;
            found |= inside;
        } else if let (true, Some(rest)) = (inside, line.strip_prefix("AnonHugePages:")) {
            let kib: usize = rest.split_whitespace().next()?.parse().ok()?;
            sum += kib << 10;
        }
    }
    found.then_some(sum)
}

impl Device {
    /// A window in host memory for copies from here to `to`, and a word about
    /// its pages. Or why there is none. A driver that stops its card when
    /// registered pages move takes part only with `trial`, and only if nothing
    /// should move them.
    pub(crate) fn open_shared(&mut self, to: &mut Self, trial: bool) -> Result<Shared> {
        if self.pending.is_some() || to.pending.is_some() {
            return Err("incomplete device weight bank".into());
        }
        let mut why = "no driver takes host memory of the other";
        // Two devices of one driver take its own memory first: it needs no
        // registration, and the kernel never moves it. For others it is the
        // second try.
        let same = self.driver.lends_host() && to.driver.lends_host();
        for own in [same, !same] {
            if own && !same && !trial {
                break;
            }
            let block = match own {
                false => HostBlock::plain(),
                true => match self.execute(|d| d.lend_host())? {
                    None => to.execute(|d| d.lend_host())?,
                    block => block,
                },
            };
            let Some(block) = block else {
                continue;
            };
            // Before a card registers the pages, so that they don't move later.
            let pages = match (own, large_pages(&block)) {
                (true, _) => "pages of the driver",
                (false, Some(true)) => LARGE_PAGES,
                (false, Some(false)) => "small pages",
                (false, None) => "pages unknown",
            };
            // The one that minds moving pages least comes first and goes last.
            let here = self.driver.when_pages_move() <= to.driver.when_pages_move();
            let mut ends = [None; 2];
            for sender in [here, !here] {
                let device = if sender { &mut *self } else { &mut *to };
                if !own && device.driver.when_pages_move() == Moves::Stops {
                    if let Some(reason) = may_move(&block, pages, trial) {
                        why = reason;
                        break;
                    }
                }
                let end = device.execute(|d| d.join_host(&block))?;
                if end.is_none() {
                    break;
                }
                ends[usize::from(sender)] = end.map(|id| Place::Host(id, 0));
            }
            if let [Some(at), Some(from)] = ends {
                return Ok(Ok((Window::new(self, from, to, at), pages)));
            }
        }
        Ok(Err(why))
    }

    /// Seconds for copies between a buffer and the shared buffer alone: a
    /// median for each (bytes, copies under way together, repeats), first to
    /// the host, then back. None if this driver takes no such buffer.
    pub fn host_times(
        &mut self,
        buf: u32,
        runs: &[(usize, usize, usize)],
    ) -> Result<Option<Vec<[f64; 2]>>> {
        for &(bytes, ..) in runs {
            region(&self.sizes, buf, 0, bytes)?;
            if bytes > PIECE {
                return Err("larger than one piece".into());
            }
        }
        let block = match self.driver.lends_host() {
            true => self.execute(|d| d.lend_host())?,
            false => HostBlock::plain(),
        };
        let Some(block) = block else { return Ok(None) };
        let Some(id) = self.execute(|d| d.join_host(&block))? else {
            return Ok(None);
        };
        let limit = self.copies.limit;
        let mut all = vec![];
        for &(bytes, count, repeats) in runs {
            let mut medians = [0.0; 2];
            for (inward, median) in medians.iter_mut().enumerate() {
                let mut times = vec![];
                for _ in 0..repeats.max(1) {
                    times.push(self.execute(|d| {
                        d.finish()?;
                        let start = Instant::now();
                        let mut last = None;
                        for i in 0..count {
                            let card = Place::Buffer(buf as usize, 0);
                            let host = Place::Host(id, i * bytes % (BYTES - bytes + 1) / 64 * 64);
                            last = Some(match inward {
                                0 => d.copy_own(card, host, bytes)?,
                                _ => d.copy_own(host, card, bytes)?,
                            });
                        }
                        // Some drivers start nothing before this.
                        d.flush()?;
                        while let Some(fence) = &last {
                            if fence.done()? {
                                break;
                            } else if start.elapsed() > limit {
                                return Err("host copies did not finish".into());
                            }
                            std::hint::spin_loop();
                        }
                        Ok(start.elapsed().as_secs_f64())
                    })?);
                }
                times.sort_by(f64::total_cmp);
                *median = times[times.len() / 2];
            }
            all.push(medians);
        }
        Ok(Some(all))
    }
}
const LARGE_PAGES: &str = "2 MiB pages";

/// Why registered pages could move under a running card, if they could.
fn may_move(block: &HostBlock, pages: &str, trial: bool) -> Option<&'static str> {
    if !trial {
        Some("the kernel may move pages under a running card")
    } else if block.still.get() {
        None
    } else if pages != LARGE_PAGES {
        Some("the kernel gave small pages, which it may move")
    } else if watches_pages() {
        Some("automatic NUMA balancing may move pages")
    } else if !lock(block.at) {
        Some("the memlock limit is too small for the shared buffer")
    } else {
        None
    }
}
type Shared = std::result::Result<(Rc<Window>, &'static str), &'static str>;

#[test]
fn large_pages_are_counted_in_the_right_mappings_only() {
    let text = "7f0000000000-7f0000400000 rw-p 00000000 00:00 0 \n\
        Size:  4096 kB\nAnonHugePages:      2048 kB\nVmFlags: rd wr\n\
        7f0000400000-7f0000600000 rw-p 00000000 00:00 0\nAnonHugePages:  2048 kB\n\
        7f0000800000-7f0000a00000 rw-p 00000000 00:00 0\nAnonHugePages:  2048 kB\n";
    let count = |at, bytes| large_bytes(text, at, bytes);
    assert_eq!(count(0x7f0000000000, 4 << 20), Some(2 << 20));
    assert_eq!(count(0x7f0000200000, 4 << 20), Some(4 << 20));
    assert_eq!(count(0x7f0000600000, 2 << 20), None);
}
