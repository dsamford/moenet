//! Copies between any two devices of this process, behind one call.
//!
//! A copy has a source half and a destination half, each in order with the
//! launches of its device. Drivers of different makers share no events, so
//! somebody has to see that a piece has arrived before the second half can
//! start. `Device` does so before its next use, and until then the caller is
//! free to do other work.
//!
//! Two ways do the same. Both halves use one host buffer (`shared`). Or, if a
//! driver refuses that buffer, each half has its own host memory and the
//! processor copies between them, here. `Device::route` chooses, for each
//! direction.
use super::{
    region,
    window::{self, End, Place, Window, PIECE},
    Device, Driver, Result,
};
use std::{
    cell::RefCell,
    ops::Range,
    rc::{Rc, Weak},
    time::{Duration, Instant},
};

/// Pieces of one driver that can be under way, per direction. One pool for
/// both would let two devices that copy to each other wait forever.
pub(crate) const SLOTS: usize = 8;
const LIMIT: Duration = Duration::from_secs(30);

/// The end of a queued transfer. Dropping it releases the driver's event.
pub(crate) trait Fence {
    /// Never waits.
    fn done(&self) -> Result<bool>;
}

enum State {
    /// In a slot of the driver that sent it, complete after the fence.
    Slot(*const u8, Box<dyn Fence>),
    /// Brought by a blocking read, or saved when the sender closed.
    Here(Vec<u8>),
    /// The sender failed before the piece was complete.
    Lost,
}
/// One piece on its way through host memory.
pub(crate) struct Piece {
    state: RefCell<State>,
    bytes: usize,
}
impl Piece {
    pub(crate) fn here(bytes: Vec<u8>) -> Rc<Self> {
        Rc::new(Self {
            bytes: bytes.len(),
            state: RefCell::new(State::Here(bytes)),
        })
    }
    fn ready(&self) -> Result<bool> {
        match &*self.state.borrow() {
            State::Slot(_, fence) => fence.done(),
            State::Here(_) => Ok(true),
            State::Lost => Err("the sending GPU closed after a failure".into()),
        }
    }
    /// The bytes, only after `ready`.
    fn give(&self, take: impl FnOnce(&[u8]) -> Result<()>) -> Result<()> {
        match &*self.state.borrow() {
            // SAFETY: the transfer is complete. The slot has this many bytes
            // and is not used again while somebody else holds the piece.
            State::Slot(at, _) => take(unsafe { std::slice::from_raw_parts(*at, self.bytes) }),
            State::Here(bytes) => take(bytes),
            State::Lost => Err("lost piece".into()),
        }
    }
}

/// Host memory of one driver for one direction.
#[derive(Default)]
pub(crate) struct Pool {
    /// Each with its last piece.
    slots: Vec<(*mut u8, Option<Rc<Piece>>)>,
}
impl Pool {
    /// A slot of `PIECE` bytes that nobody uses. `more` allocates one, or
    /// returns None if it cannot.
    pub(crate) fn take(
        &mut self,
        more: impl FnOnce() -> Result<Option<*mut u8>>,
    ) -> Result<Option<usize>> {
        for (i, (_, last)) in self.slots.iter_mut().enumerate() {
            let free = match last {
                None => true,
                Some(piece) => Rc::strong_count(piece) == 1 && piece.ready()?,
            };
            if free {
                *last = None;
                return Ok(Some(i));
            }
        }
        if self.slots.len() == SLOTS {
            return Ok(None);
        }
        Ok(more()?.map(|at| {
            self.slots.push((at, None));
            self.slots.len() - 1
        }))
    }
    pub(crate) fn at(&self, slot: usize) -> *mut u8 {
        self.slots[slot].0
    }
    /// A transfer between the slot and the device is queued.
    pub(crate) fn queued(&mut self, slot: usize, bytes: usize, fence: Box<dyn Fence>) -> Rc<Piece> {
        let (at, last) = &mut self.slots[slot];
        let piece = Rc::new(Piece {
            state: RefCell::new(State::Slot(*at, fence)),
            bytes,
        });
        *last = Some(Rc::clone(&piece));
        piece
    }
    /// The queue is idle: return the slots, for freeing. Pieces that somebody
    /// still waits for keep their bytes.
    pub(crate) fn close(&mut self) -> Vec<*mut u8> {
        let free = |(at, last): (*mut u8, Option<Rc<Piece>>)| {
            if let Some(piece) = last {
                let wanted = Rc::strong_count(&piece) > 1;
                let mut saved = Vec::new();
                let good = !wanted
                    || piece.ready() == Ok(true)
                        && piece.give(|b| {
                            saved = b.to_vec();
                            Ok(())
                        }) == Ok(());
                piece.state.replace(match good {
                    true => State::Here(saved),
                    false => State::Lost,
                });
            }
            at
        };
        self.slots.drain(..).map(free).collect()
    }
    /// Nobody knows what the device still uses. Nothing is freed or called
    /// again.
    pub(crate) fn abandon(&mut self) {
        for (_, last) in self.slots.drain(..) {
            if let Some(piece) = last {
                std::mem::forget(piece.state.replace(State::Lost));
            }
        }
    }
}

/// Ask until `done`. False after the time limit.
pub(crate) fn poll(limit: Duration, mut done: impl FnMut() -> Result<bool>) -> Result<bool> {
    let start = Instant::now();
    let mut polls = 0u32;
    while !done()? {
        if start.elapsed() >= limit {
            return Ok(false);
        }
        polls = polls.saturating_add(1);
        match polls {
            1..=256 => std::hint::spin_loop(),
            257..=4096 => std::thread::yield_now(),
            _ if crate::hip::watch::cancelled() => return Err("GPU work cancelled".into()),
            _ => std::thread::sleep(Duration::from_micros(50)),
        }
    }
    Ok(true)
}

enum Load {
    Host(Rc<Piece>),
    Window(Rc<Window>, usize),
}
impl Load {
    fn ready(&self) -> Result<bool> {
        match self {
            Self::Host(piece) => piece.ready(),
            Self::Window(window, turn) => window.landed(*turn),
        }
    }
}
pub(crate) struct Arrival {
    from: Rc<str>,
    load: Load,
    buffer: usize,
    at: Range<usize>,
}

/// How copies from one device to another travel. For reports and tests: the
/// calls are the same for every way.
#[derive(Clone, Debug, PartialEq)]
pub struct Route {
    /// "shared": one host buffer of both cards. "processor": a host buffer for
    /// each card and a copy between them.
    pub way: &'static str,
    pub why: String,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Wish {
    /// The shared buffer, or else the processor.
    Auto,
    /// The shared buffer also where a card may have to stop for the kernel.
    Shared,
    /// For comparisons.
    Processor,
}
pub(crate) fn wish(value: Option<&str>) -> Result<Wish> {
    match value {
        None | Some("auto" | "system") => Ok(Wish::Auto),
        Some("shared") => Ok(Wish::Shared),
        Some("processor") => Ok(Wish::Processor),
        _ => Err("expected MOENET_CARD_COPY=auto, shared, system or processor".into()),
    }
}

#[derive(Clone)]
pub(crate) enum Way {
    Window(Rc<Window>),
    /// Two host buffers and a processor copy.
    Processor,
}
/// The choice for copies from the device with this token.
type Known = (Weak<()>, Route, Way);

/// State of a device for copies with others.
pub(crate) struct Copies {
    /// Lives as long as the device, so others can recognize it.
    token: Rc<()>,
    label: Option<Rc<str>>,
    /// Pieces for this device, oldest first.
    pub(crate) inbox: std::collections::VecDeque<Arrival>,
    /// From the device with this token to here.
    routes: Vec<Known>,
    windows: Vec<End>,
    pub(crate) limit: Duration,
}
impl Copies {
    pub(crate) fn join(&mut self, end: End) {
        self.windows.push(end);
    }
    pub(crate) fn windows(&mut self) -> Vec<End> {
        std::mem::take(&mut self.windows)
    }
}
impl Default for Copies {
    fn default() -> Self {
        Self {
            token: Rc::new(()),
            label: None,
            inbox: Default::default(),
            routes: Vec::new(),
            windows: Vec::new(),
            limit: LIMIT,
        }
    }
}

/// Start the destination half of every piece that has arrived, in order.
/// With `wait`, of all of them. False if some are still under way.
pub(crate) fn settle(copies: &mut Copies, driver: &mut dyn Driver, wait: bool) -> Result<bool> {
    while let Some(next) = copies.inbox.front() {
        let limit = if wait { copies.limit } else { Duration::ZERO };
        if !poll(limit, || next.load.ready())? {
            if !wait {
                return Ok(false);
            }
            let missing: usize = copies.inbox.iter().map(|a| a.at.len()).sum();
            return Err(format!(
                "copy from {} to {} {}: {missing} bytes did not arrive within {} ms",
                next.from,
                label(driver),
                match next.load {
                    Load::Host(_) => "through system memory",
                    Load::Window(..) => "through a window",
                },
                copies.limit.as_millis()
            ));
        }
        let (buffer, at) = (next.buffer, next.at.clone());
        match &next.load {
            Load::Host(piece) => piece.give(|bytes| driver.copy_in(buffer, at, bytes))?,
            Load::Window(window, turn) => {
                let fence = driver.copy_own(
                    window.outlet(*turn),
                    Place::Buffer(buffer, at.start),
                    at.len(),
                )?;
                window.leave(*turn, fence);
            }
        }
        copies.inbox.pop_front();
    }
    Ok(true)
}

fn label(driver: &dyn Driver) -> String {
    match driver.pci() {
        Some(pci) => format!("{} at {pci}", driver.name()),
        None => driver.name().to_string(),
    }
}

impl Device {
    fn label(&mut self) -> Rc<str> {
        let driver = &self.driver;
        Rc::clone(
            self.copies
                .label
                .get_or_insert_with(|| label(driver.as_ref()).into()),
        )
    }

    /// Queue a copy to a buffer of another device, of any size. It reads what
    /// earlier launches here have written, and later launches here may
    /// overwrite the source. Later launches on `to` see the new bytes.
    ///
    /// Returns before the copy is complete, except that a copy with more
    /// bytes than the host memory waits for free pieces. Takes the way that
    /// `route` has chosen, or host memory if nobody has asked it. An error
    /// ends both devices.
    pub fn copy_to(
        &mut self,
        (buf, offset): (u32, usize),
        to: &mut Self,
        (to_buf, to_offset): (u32, usize),
        len: usize,
    ) -> Result<()> {
        let src_at = region(&self.sizes, buf, offset, len)?;
        let dst_at = region(&to.sizes, to_buf, to_offset, len)?;
        if to.pending.is_some() {
            return Err("incomplete device weight bank".into());
        }
        if to.known(self).is_none() {
            self.route(to)?;
        }
        let (.., way) = to.known(self).ok_or("no way between these devices")?;
        let way = way.clone();
        self.copy_by(way, (buf as usize, src_at), to, (to_buf as usize, dst_at))
    }

    pub(crate) fn copy_by(
        &mut self,
        way: Way,
        (src, src_at): (usize, Range<usize>),
        to: &mut Self,
        (dst, dst_at): (usize, Range<usize>),
    ) -> Result<()> {
        if self.failed || to.failed {
            return Err("GPU queue failed, recreate device".into());
        }
        let sent = match way {
            Way::Window(window) => self.pass(&window, (src, src_at), to, (dst, dst_at.start)),
            _ => self.send(src, src_at, to, dst, dst_at.start),
        };
        if sent.is_err() {
            self.failed = true;
            to.failed = true;
        }
        sent
    }

    fn send(
        &mut self,
        src: usize,
        src_at: Range<usize>,
        to: &mut Self,
        dst: usize,
        dst_at: usize,
    ) -> Result<()> {
        let from = self.label();
        // The source itself may still be on its way to this device.
        settle(&mut self.copies, self.driver.as_mut(), true)?;
        for done in (0..src_at.len()).step_by(PIECE) {
            let len = PIECE.min(src_at.len() - done);
            let at = src_at.start + done..src_at.start + done + len;
            let mut piece = self.driver.copy_out(src, at.clone())?;
            if piece.is_none() {
                // All slots are under way, probably to the same device.
                settle(&mut to.copies, to.driver.as_mut(), true)?;
                piece = self.driver.copy_out(src, at.clone())?;
            }
            let piece = match piece {
                Some(piece) => piece,
                None => {
                    let mut bytes = vec![0; len];
                    self.driver.read(src, at, &mut bytes)?;
                    Piece::here(bytes)
                }
            };
            to.copies.inbox.push_back(Arrival {
                from: Rc::clone(&from),
                load: Load::Host(piece),
                buffer: dst,
                at: dst_at + done..dst_at + done + len,
            });
            // Somebody may wait for the piece before this queue is used again.
            self.driver.flush()?;
            settle(&mut to.copies, to.driver.as_mut(), false)?;
        }
        Ok(())
    }

    /// Both halves through a window.
    fn pass(
        &mut self,
        window: &Rc<Window>,
        (src, src_at): (usize, Range<usize>),
        to: &mut Self,
        (dst, dst_at): (usize, usize),
    ) -> Result<()> {
        let from = self.label();
        settle(&mut self.copies, self.driver.as_mut(), true)?;
        let piece = window::cut(src_at.len());
        for done in (0..src_at.len()).step_by(piece) {
            let len = piece.min(src_at.len() - done);
            let mut turn = window.free(len)?;
            if turn.is_none() {
                settle(&mut to.copies, to.driver.as_mut(), true)?;
                to.driver.flush()?;
                poll(self.copies.limit, || {
                    turn = window.free(len)?;
                    Ok(turn.is_some())
                })?;
            }
            let Some(turn) = turn else {
                return Err(format!(
                    "copy from {from} to {} through the window: the receiver took no piece within {} ms",
                    to.label(),
                    self.copies.limit.as_millis()
                ));
            };
            let source = (Place::Buffer(src, src_at.start + done), window.inlet(turn));
            if to.copies.inbox.is_empty() {
                let end = (window.outlet(turn), Place::Buffer(dst, dst_at + done));
                let driver = to.driver.as_mut();
                if let Some(fence) = driver.copy_chained(self.driver.as_mut(), source, end, len)? {
                    window.leave(turn, fence);
                    continue;
                }
            }
            let fence = self.driver.copy_own(source.0, source.1, len)?;
            window.come(turn, fence);
            to.copies.inbox.push_back(Arrival {
                from: Rc::clone(&from),
                load: Load::Window(Rc::clone(window), turn),
                buffer: dst,
                at: dst_at + done..dst_at + done + len,
            });
            self.driver.flush()?;
            settle(&mut to.copies, to.driver.as_mut(), false)?;
        }
        Ok(())
    }

    fn known(&mut self, from: &Self) -> Option<&Known> {
        self.copies.routes.retain(|(t, ..)| t.strong_count() != 0);
        let token = Rc::as_ptr(&from.copies.token);
        let mut all = self.copies.routes.iter();
        all.find(|(t, ..)| t.as_ptr() == token)
    }

    /// How copies from here to `to` travel, decided at the first call or copy
    /// and kept. The other direction has its own choice.
    /// MOENET_CARD_COPY=processor or shared overrides it, for comparisons.
    pub fn route(&mut self, to: &mut Self) -> Result<Route> {
        if let Some((_, route, _)) = to.known(self) {
            return Ok(route.clone());
        }
        let text = std::env::var("MOENET_CARD_COPY").ok();
        let (route, way) = self.choose(to, wish(text.as_deref())?)?;
        let (from, at) = (self.label(), to.label());
        eprintln!("card_copy,{from},{at},{},{}", route.way, route.why);
        let token = Rc::downgrade(&self.copies.token);
        to.copies.routes.push((token, route.clone(), way));
        Ok(route)
    }
    /// The only place that knows all ways.
    fn choose(&mut self, to: &mut Self, wish: Wish) -> Result<(Route, Way)> {
        let (way, name, why) = match wish {
            Wish::Processor => (Way::Processor, "processor", "chosen by the user".into()),
            Wish::Auto | Wish::Shared => match self.open_shared(to, wish == Wish::Shared)? {
                Ok((window, pages)) => (Way::Window(window), "shared", pages.into()),
                Err(why) => (Way::Processor, "processor", why.to_string()),
            },
        };
        Ok((Route { way: name, why }, way))
    }
}

#[cfg(test)]
#[path = "copies_tests.rs"]
mod tests;
