//! A few places between two devices that share no queue. The sender copies a
//! piece into a place, the receiver copies it out. The memory is a host buffer
//! of both, see `shared`.
use super::{copies::Fence, Device, Result};
use std::{cell::RefCell, mem, rc::Rc};

/// One expert of a large model fits in one piece.
pub(crate) const PIECE: usize = 4 << 20;
/// A few rows.
pub(crate) const SMALL: usize = 64 << 10;
/// Places for pieces, and for small copies. So small copies never wait for
/// large ones to leave.
const LARGE: usize = 4;
const TURNS: usize = LARGE + 8;
pub(crate) const BYTES: usize = LARGE * PIECE + (TURNS - LARGE) * SMALL;

/// Where a driver finds bytes of a window: in its buffer list, or in its list
/// of host blocks. Number and offset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Place {
    Buffer(usize, usize),
    Host(usize, usize),
}
impl Place {
    fn after(self, bytes: usize) -> Self {
        match self {
            Self::Buffer(id, at) => Self::Buffer(id, at + bytes),
            Self::Host(id, at) => Self::Host(id, at + bytes),
        }
    }
}

enum Turn {
    Free,
    /// The sender fills it.
    Coming(Box<dyn Fence>),
    Landed,
    /// The sender failed before the piece was complete.
    Lost,
    /// The receiver empties it.
    Leaving(Box<dyn Fence>),
}

/// For copies in one direction. Each end is where that device finds it.
pub(crate) struct Window {
    from: Place,
    to: Place,
    turns: RefCell<[Turn; TURNS]>,
}
impl Window {
    pub(crate) fn new(sender: &mut Device, from: Place, to: &mut Device, at: Place) -> Rc<Self> {
        let window = Rc::new(Self {
            from,
            to: at,
            turns: RefCell::new([const { Turn::Free }; TURNS]),
        });
        sender.copies.join((Rc::clone(&window), true));
        to.copies.join((Rc::clone(&window), false));
        window
    }
    /// An empty place for this many bytes, if there is one.
    pub(crate) fn free(&self, bytes: usize) -> Result<Option<usize>> {
        let mut turns = self.turns.borrow_mut();
        let small = if bytes <= SMALL { LARGE..TURNS } else { 0..0 };
        for i in small.chain(0..LARGE) {
            let free = match &turns[i] {
                Turn::Free => true,
                Turn::Leaving(fence) => fence.done()?,
                _ => false,
            };
            if free {
                turns[i] = Turn::Free;
                return Ok(Some(i));
            }
        }
        Ok(None)
    }
    fn start(turn: usize) -> usize {
        turn.min(LARGE) * PIECE + turn.saturating_sub(LARGE) * SMALL
    }
    /// A place as the sender and the receiver see it.
    pub(crate) fn inlet(&self, turn: usize) -> Place {
        self.from.after(Self::start(turn))
    }
    pub(crate) fn outlet(&self, turn: usize) -> Place {
        self.to.after(Self::start(turn))
    }
    pub(crate) fn come(&self, turn: usize, fence: Box<dyn Fence>) {
        self.turns.borrow_mut()[turn] = Turn::Coming(fence);
    }
    pub(crate) fn leave(&self, turn: usize, fence: Box<dyn Fence>) {
        self.turns.borrow_mut()[turn] = Turn::Leaving(fence);
    }
    pub(crate) fn landed(&self, turn: usize) -> Result<bool> {
        match &self.turns.borrow()[turn] {
            Turn::Coming(fence) => fence.done(),
            Turn::Landed => Ok(true),
            _ => Err("the sending GPU closed after a failure".into()),
        }
    }
    /// One end closes. Its fences end here. If its queue is not known to be
    /// empty, they are never touched again.
    fn part(&self, sender: bool, drained: bool) {
        for turn in self.turns.borrow_mut().iter_mut() {
            let (good, bad) = match turn {
                Turn::Coming(_) if sender => (Turn::Landed, Turn::Lost),
                Turn::Leaving(_) if !sender => (Turn::Free, Turn::Lost),
                _ => continue,
            };
            let old = mem::replace(turn, if drained { good } else { bad });
            if !drained {
                mem::forget(old);
            }
        }
    }
}

/// A window of a device, and whether it is the sending end.
pub(crate) type End = (Rc<Window>, bool);

impl Drop for Device {
    fn drop(&mut self) {
        let windows = self.copies.windows();
        if !windows.is_empty() {
            let drained = !self.failed && self.driver.finish().is_ok();
            for (window, sender) in windows {
                window.part(sender, drained);
            }
        }
    }
}

/// The bytes of one piece. Large copies are cut so that the receiver starts
/// while the sender still writes.
pub(crate) fn cut(len: usize) -> usize {
    len.div_ceil(4)
        .next_multiple_of(4096)
        .clamp(PIECE / 4, PIECE)
}

#[test]
fn places_do_not_overlap_and_fill_the_window() {
    let size = |t| if t < LARGE { PIECE } else { SMALL };
    for t in 0..TURNS {
        let end = Window::start(t) + size(t);
        let next = if t + 1 < TURNS {
            Window::start(t + 1)
        } else {
            BYTES
        };
        assert_eq!(end, next);
    }
    for n in [1, PIECE, 3_342_336, 4 * PIECE, 4 * PIECE + 1, 100 * PIECE] {
        assert!((PIECE / 4..=PIECE).contains(&cut(n)) && cut(n).is_multiple_of(4096));
    }
    assert_eq!(cut(3_342_336), 1 << 20);
}
