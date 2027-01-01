//! Session version 2: what a worker offers in its first message, and the
//! messages with which the coordinator shapes tiles and keeps states there.
//! They travel between the frames, in the same order, and have no reply. A
//! worker that refuses one ends the session.
use super::{words, Result};

const SES2: u32 = u32::from_le_bytes(*b"SES2");
const CTL1: u32 = u32::from_le_bytes(*b"CTL1");

/// Rows that one tile can have on any worker.
pub(crate) const MAX_TILE: u32 = 1024;
/// States that one worker can hold.
pub(crate) const MAX_SLOTS: u32 = 64;
/// Waiting chats, and chunks of their rows, that one worker can hold.
pub(crate) const MAX_CHATS: u32 = 64;
pub(crate) const MAX_CHUNKS: u32 = 1 << 16;
/// In the same word as the chunks. Programs that don't know the bit refuse it.
const PRECISE: u32 = 1 << 31;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Offer {
    /// Most rows that the worker computes at once.
    pub tile: u32,
    /// States that the worker keeps for the coordinator.
    pub slots: u32,
    /// Chunks of attention rows that it keeps for waiting chats.
    pub chunks: u32,
    /// The worker runs the precise attention kernels. This is its own word: it
    /// finds mistakes, not a worker that lies.
    pub precise: bool,
}
impl Offer {
    pub const BYTES: usize = 16;
    pub fn bytes(self) -> Vec<u8> {
        let chunks = self.chunks | if self.precise { PRECISE } else { 0 };
        words([SES2, self.tile, self.slots, chunks])
    }
    pub fn parse(h: [u32; 4]) -> Result<Self> {
        let [tag, tile, slots, last] = h;
        let (chunks, precise) = (last & !PRECISE, last & PRECISE != 0);
        if tag != SES2
            || !(16..=MAX_TILE).contains(&tile)
            || !tile.is_multiple_of(16)
            || slots > MAX_SLOTS
            || chunks > MAX_CHUNKS
        {
            return Err("invalid offer of a remote worker".into());
        }
        Ok(Self {
            tile,
            slots,
            chunks,
            precise,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Control {
    /// The next frames are one tile of this many rows. A plain one returns no
    /// features for DFlash2, which needs them only near the end of a prompt.
    Tile { rows: u32, plain: bool },
    /// Keep the state after the last finished row, in place of the slot's old one.
    Save { slot: u32, pos: u32 },
    /// Go back to the state in the slot. The next frame starts there.
    Restore { slot: u32, pos: u32 },
    /// Clear the slot.
    Drop { slot: u32 },
    /// Keep the first rows of the chat on the card, in place of the older copy.
    /// One message adds one chunk at most.
    Keep { chat: u32, rows: u32 },
    /// Bring the first rows of a waiting chat to the card. A state that belongs
    /// to them must follow.
    Load { chat: u32, rows: u32 },
    /// Clear a waiting chat.
    Forget { chat: u32 },
}
impl Control {
    pub fn bytes(self, seq: u32) -> Vec<u8> {
        let (op, slot, value) = match self {
            Self::Tile { rows, plain } => (1, u32::from(plain), rows),
            Self::Save { slot, pos } => (2, slot, pos),
            Self::Restore { slot, pos } => (3, slot, pos),
            Self::Drop { slot } => (4, slot, 0),
            Self::Keep { chat, rows } => (5, chat, rows),
            Self::Load { chat, rows } => (6, chat, rows),
            Self::Forget { chat } => (7, chat, 0),
        };
        words([CTL1, seq, op | slot << 8, value])
    }
    /// The sequence number and the message, or None for another tag.
    pub fn parse(h: [u32; 4]) -> Option<Result<(u32, Self)>> {
        let [tag, seq, op, value] = h;
        if tag != CTL1 {
            return None;
        }
        let slot = op >> 8;
        Some(match (op & 255, slot, value) {
            (1, 0 | 1, rows) => {
                let plain = slot == 1;
                Ok((seq, Self::Tile { rows, plain }))
            }
            (2, slot, pos) => Ok((seq, Self::Save { slot, pos })),
            (3, slot, pos) => Ok((seq, Self::Restore { slot, pos })),
            (4, slot, 0) => Ok((seq, Self::Drop { slot })),
            (5, chat, rows) => Ok((seq, Self::Keep { chat, rows })),
            (6, chat, rows) => Ok((seq, Self::Load { chat, rows })),
            (7, chat, 0) => Ok((seq, Self::Forget { chat })),
            _ => Err("unknown control message".into()),
        })
    }
}

/// What a worker accepts between its frames. The coordinator may belong to
/// somebody else, so nothing here trusts it: the offer alone sets how many
/// rows and states there can be.
pub(crate) struct Guard {
    offer: Offer,
    states: Vec<Option<u32>>,
    chats: Vec<Option<u32>>,
    /// Rows of a waiting chat that came back, until a frame follows.
    loaded: Option<u32>,
    /// Rows of the open tile that are still to come.
    left: u32,
    /// Its first frame is here, so the others must follow without a gap.
    begun: bool,
    plain: bool,
    copies: u32,
    /// Attention rows copied since the last frame, and their limit.
    copied: u64,
    most: u64,
}
impl Guard {
    /// Copies of a state between two frames. An honest coordinator needs two.
    const COPIES: u32 = 4;
    /// Rows of a full chunk, the most that one `Keep` copies.
    const CHUNK: u64 = 1024;
    /// `capacity`: rows of a whole context. Between two frames an honest
    /// coordinator stores one chat and loads one, each at most that long.
    pub fn new(offer: Offer, capacity: u32) -> Self {
        Self {
            copied: 0,
            most: 2 * u64::from(capacity) + 8 * Self::CHUNK,
            offer,
            states: vec![None; offer.slots as usize],
            chats: vec![None; MAX_CHATS as usize],
            loaded: None,
            left: 0,
            begun: false,
            plain: false,
            copies: 0,
        }
    }
    /// Check one message against the end of the finished rows, None before the
    /// first frame. Whoever carries out `Keep` counts the chunks.
    pub fn control(&mut self, c: Control, end: Option<u32>) -> Result<()> {
        let bad = || Err("refused control message".into());
        if self.left != 0 {
            return bad();
        }
        if matches!(c, Control::Save { .. } | Control::Restore { .. }) {
            self.copies += 1;
            if self.copies > Self::COPIES {
                return bad();
            }
        }
        self.copied += match c {
            Control::Keep { .. } => Self::CHUNK,
            Control::Load { rows, .. } => rows.into(),
            _ => 0,
        };
        if self.copied > self.most {
            return bad();
        }
        match c {
            Control::Tile { rows, plain } => {
                if rows == 0 || rows > self.offer.tile {
                    return bad();
                }
                (self.left, self.plain) = (rows, plain);
                self.begun = false;
            }
            Control::Save { slot, pos } => match self.states.get_mut(slot as usize) {
                Some(s) if end == Some(pos) && self.loaded.is_none() => *s = Some(pos),
                _ => return bad(),
            },
            Control::Restore { slot, pos } => {
                if self.states.get(slot as usize) != Some(&Some(pos))
                    || self.loaded.is_some_and(|rows| pos > rows)
                {
                    return bad();
                }
                self.loaded = None;
            }
            Control::Drop { slot } => match self.states.get_mut(slot as usize) {
                Some(s @ Some(_)) => *s = None,
                _ => return bad(),
            },
            Control::Keep { chat, rows } => match self.chats.get_mut(chat as usize) {
                Some(c) if rows != 0 && self.loaded.or(end).is_some_and(|e| rows <= e) => {
                    *c = Some(rows);
                }
                _ => return bad(),
            },
            Control::Load { chat, rows } => match self.chats.get(chat as usize) {
                Some(Some(kept)) if rows != 0 && rows <= *kept => self.loaded = Some(rows),
                _ => return bad(),
            },
            Control::Forget { chat } => match self.chats.get_mut(chat as usize) {
                Some(c @ Some(_)) => *c = None,
                _ => return bad(),
            },
        }
        Ok(())
    }
    /// One frame arrived. Inside a tile: the rows that still miss after it, and
    /// whether the tile is plain.
    pub fn frame(&mut self, rows: u32, first: bool, follows: bool) -> Result<Option<(u32, bool)>> {
        (self.copies, self.copied) = (0, 0);
        if self.loaded.take().is_some() && !first {
            return Err("frame without the state of its chat".into());
        }
        if self.left == 0 {
            return Ok(None);
        }
        if rows != self.left.min(16) || self.begun && !follows {
            return Err("frame does not fit its tile".into());
        }
        self.begun = true;
        self.left -= rows;
        Ok(Some((self.left, self.plain)))
    }
    pub fn open(&self) -> bool {
        self.left != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const OFFER: Offer = Offer {
        tile: 64,
        slots: 2,
        chunks: 3,
        precise: false,
    };
    fn tile(rows: u32) -> Control {
        Control::Tile { rows, plain: false }
    }

    #[test]
    fn messages_and_offers_keep_their_bytes() {
        let read = |b: &[u8]| -> [u32; 4] {
            std::array::from_fn(|i| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()))
        };
        for (i, c) in [
            Control::Tile {
                rows: 512,
                plain: true,
            },
            Control::Save { slot: 63, pos: 9 },
            Control::Restore { slot: 0, pos: 9 },
            Control::Drop { slot: 7 },
            Control::Keep { chat: 63, rows: 9 },
            Control::Load { chat: 1, rows: 8 },
            Control::Forget { chat: 2 },
        ]
        .into_iter()
        .enumerate()
        {
            let got = Control::parse(read(&c.bytes(i as u32 + 3)));
            assert_eq!(got, Some(Ok((i as u32 + 3, c))));
        }
        assert!(Control::parse([0x3147534d, 1, 1, 16]).is_none());
        for bad in [[1, 0], [1 | 2 << 8, 32], [4, 5], [7, 1], [8, 0], [0, 0]] {
            let c = Control::parse([CTL1, 1, bad[0], bad[1]]);
            assert!(bad == [1, 0] || c.unwrap().is_err());
        }
        assert_eq!(Offer::parse(read(&OFFER.bytes())), Ok(OFFER));
        assert_eq!(read(&OFFER.bytes()), [SES2, 64, 2, 3]);
        let precise = Offer {
            precise: true,
            ..OFFER
        };
        assert_eq!(read(&precise.bytes()), [SES2, 64, 2, 1 << 31 | 3]);
        assert_eq!(Offer::parse(read(&precise.bytes())), Ok(precise));
        for bad in [
            [0, 64, 2, 0],
            [SES2, 0, 2, 0],
            [SES2, 2048, 2, 0],
            [SES2, 40, 2, 0],
            [SES2, 64, 65, 0],
            [SES2, 64, 2, MAX_CHUNKS + 1],
            [SES2, 64, 2, 1 << 30],
            [SES2, 64, 2, PRECISE | (MAX_CHUNKS + 1)],
        ] {
            assert!(Offer::parse(bad).is_err());
        }
    }

    #[test]
    fn a_hostile_coordinator_stays_inside_the_offer() {
        let ok = |list: &[Control], end| {
            let mut g = Guard::new(OFFER, 4096);
            list.iter().try_for_each(|&c| g.control(c, end)).is_ok()
        };
        let save = |slot, pos| Control::Save { slot, pos };
        let back = |slot, pos| Control::Restore { slot, pos };
        let drop = |slot| Control::Drop { slot };
        assert!(ok(&[tile(16)], None));
        assert!(ok(
            &[save(0, 32), save(1, 32), back(0, 32), drop(1)],
            Some(32)
        ));
        assert!(ok(&[tile(64)], None));
        for list in [
            &[tile(65)][..],
            &[tile(u32::MAX)],
            &[tile(0)],
            &[tile(32), tile(32)],
            &[tile(32), save(0, 32)],
            &[save(2, 32)],
            &[save(u32::MAX >> 8, 32)],
            &[save(0, 31)],
            &[back(0, 32)],
            &[back(9, 32)],
            &[save(0, 32), back(0, 16)],
            &[save(0, 32), drop(0), back(0, 32)],
            &[drop(0)],
            &[drop(5)],
            &[save(0, 32); 5],
        ] {
            assert!(!ok(list, Some(32)), "{list:?}");
        }
        let keep = |chat, rows| Control::Keep { chat, rows };
        let load = |chat, rows| Control::Load { chat, rows };
        let forget = |chat| Control::Forget { chat };
        let chats = [keep(0, 32), keep(63, 20), load(63, 9), forget(0)];
        assert!(ok(&chats, Some(32)));
        // The state of a chat follows its rows, and the chat can be kept again.
        let next = [
            keep(0, 32),
            save(1, 32),
            load(0, 32),
            keep(1, 32),
            back(1, 32),
        ];
        assert!(ok(&next, Some(32)));
        for list in [
            &[keep(64, 32)][..],
            &[keep(0, 33)],
            &[keep(0, 0)],
            &[load(0, 1)],
            &[keep(0, 20), load(0, 21)],
            &[keep(0, 20), forget(0), load(0, 20)],
            &[forget(0)],
            &[forget(u32::MAX >> 8)],
            &[tile(32), keep(0, 32)],
            &[keep(0, 20), load(0, 20), keep(1, 21)],
            &[keep(0, 20), load(0, 20), save(0, 32)],
            &[keep(0, 20), save(0, 32), load(0, 20), back(0, 32)],
        ] {
            assert!(!ok(list, Some(32)), "{list:?}");
        }
        assert!(!ok(&[keep(0, 1)], None));
        // Nothing to save before the first frame.
        assert!(!ok(&[save(0, 0)], None));
    }

    #[test]
    fn rows_are_copied_for_one_switch_between_two_frames() {
        let mut g = Guard::new(OFFER, 4096);
        let (keep, load) = (
            Control::Keep { chat: 0, rows: 9 },
            Control::Load { chat: 0, rows: 9 },
        );
        for _ in 0..3 {
            for _ in 0..8 + 7 {
                g.control(keep, Some(9)).unwrap();
            }
            for _ in 0..1024 / 9 {
                g.control(load, Some(9)).unwrap();
            }
            assert!(g.control(keep, Some(9)).is_err() && g.control(load, Some(9)).is_err());
            g.frame(1, true, false).unwrap();
        }
    }

    #[test]
    fn frames_fill_a_tile_exactly() {
        let mut g = Guard::new(OFFER, 4096);
        assert_eq!(g.frame(16, false, true), Ok(None));
        g.control(tile(37), Some(16)).unwrap();
        assert_eq!(g.frame(16, false, false), Ok(Some((21, false))));
        assert!(g.open());
        assert!(g.frame(5, false, true).is_err() && g.frame(16, false, false).is_err());
        assert_eq!(g.frame(16, false, true), Ok(Some((5, false))));
        assert!(g.frame(16, false, true).is_err());
        assert_eq!(g.frame(5, false, true), Ok(Some((0, false))));
        assert!(!g.open());
        assert_eq!(g.frame(3, false, false), Ok(None));
        // Rows of another chat without their state.
        for (first, good) in [(true, true), (false, false)] {
            g.control(Control::Keep { chat: 0, rows: 9 }, Some(9))
                .unwrap();
            g.control(Control::Load { chat: 0, rows: 9 }, Some(9))
                .unwrap();
            assert_eq!(g.frame(3, first, true).is_ok(), good);
        }
    }
}
