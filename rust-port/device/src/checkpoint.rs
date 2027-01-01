//! Host copies of the state that a later token overwrites. Attention rows
//! stay on the device: their place follows from the absolute position, so they
//! remain valid until another sequence writes the same positions. A recurrent
//! block keeps only its newest snapshots and convolution inputs, so a stage can
//! return to an earlier position only with a copy of both.
use super::*;

/// Inputs before the position that the four-tap convolution still reads.
const TAPS: u32 = 3;

/// Everything a stage needs to continue at `pos`, for its owner and, with
/// half-width blocks, for the second card.
pub(crate) struct Saved {
    pos: u32,
    cards: Vec<Vec<u8>>,
}
impl Saved {
    pub(crate) fn bytes(&self) -> usize {
        self.cards.iter().map(Vec::len).sum()
    }
}

/// Word ranges of one recurrent block at `pos`: its snapshot, then the last
/// convolution inputs, oldest first. Two columns are adjacent unless the ring
/// wraps between them.
fn ranges(ring: u32, slot: u32, heads: u32, pos: u32, s: (u32, u32)) -> Vec<(u32, u32)> {
    let (slots, columns) = s;
    let snapshot = heads * 64 * 128;
    let width = heads * 704;
    let mut out = vec![(slot + pos % slots * snapshot, snapshot)];
    for at in pos.saturating_sub(TAPS)..pos {
        out.push((ring + at % columns * width, width));
    }
    out
}

impl Segment {
    fn recurrent(&self, pos: u32) -> Vec<(u32, u32)> {
        let d = if self.twin.is_some() {
            halves::config(self.family)
        } else {
            self.family.config()
        };
        let s = (self.ctx.s.slots, self.ctx.s.columns);
        self.layers
            .iter()
            .filter(|l| l.block.mixer == MixerKind::Recurrent)
            .flat_map(|l| {
                let [ring, slot, _] = l.persistent;
                ranges(ring, slot, d.rnn_heads as u32, pos, s)
            })
            .collect()
    }
    fn whole(&self) -> Result<()> {
        if !self.remote.is_empty() || self.borders.active() {
            return Err("only stages with all of their state here can be saved".into());
        }
        Ok(())
    }
    /// The cards that hold mixer state.
    fn owners(&mut self) -> impl Iterator<Item = &mut Engine> {
        let second = usize::from(self.twin.is_some());
        std::iter::once(&mut self.ctx).chain(self.helpers.iter_mut().take(second))
    }

    /// Copy the state after the last finished row. Call it only between tiles.
    pub(crate) fn save(&mut self) -> Result<Saved> {
        self.whole()?;
        let pos = self.window.end;
        let ranges = self.recurrent(pos);
        let size = ranges.iter().map(|r| r.1 as usize * 4).sum();
        let mut cards = vec![];
        for e in self.owners() {
            e.gpu.finish()?;
            let mut data = vec![0u8; size];
            let mut rest = &mut data[..];
            for &(at, words) in &ranges {
                let (part, next) = rest.split_at_mut(words as usize * 4);
                e.gpu.read(e.arena, at as usize * 4, part)?;
                rest = next;
            }
            cards.push(data);
        }
        Ok(Saved { pos, cards })
    }

    /// Go back to a saved position. The caller makes sure that the attention
    /// rows before it still belong to the same tokens.
    pub(crate) fn restore(&mut self, saved: &Saved) -> Result<()> {
        self.whole()?;
        let ranges = self.recurrent(saved.pos);
        let size: usize = ranges.iter().map(|r| r.1 as usize * 4).sum();
        let cards = 1 + usize::from(self.twin.is_some());
        if saved.pos > self.window.capacity
            || saved.cards.len() != cards
            || saved.cards.iter().any(|d| d.len() != size)
        {
            return Err("saved state of another plan".into());
        }
        self.ctx.settle()?;
        for h in &mut self.helpers {
            h.settle()?;
        }
        for (e, data) in self.owners().zip(&saved.cards) {
            let mut rest = &data[..];
            for &(at, words) in &ranges {
                let (part, next) = rest.split_at(words as usize * 4);
                e.gpu.write(e.arena, at as usize * 4, part)?;
                rest = next;
            }
        }
        self.window = Window::seek(saved.pos, self.window.capacity, self.rollback);
        Ok(())
    }

    /// Back to an empty history, also after a tile that ended early.
    pub(crate) fn clear(&mut self) -> Result<()> {
        self.ctx.settle()?;
        for h in &mut self.helpers {
            h.settle()?;
        }
        self.reset()
    }
}

impl Engine {
    /// Wait for all work and forget what a tile left open between two blocks.
    pub(super) fn settle(&mut self) -> Result<()> {
        self.chain = None;
        self.carry = Default::default();
        if let Some(taps) = &mut self.taps {
            taps.clear();
        }
        self.gpu.finish()
    }
}

/// For tests of a failure in the middle of a tile: with
/// MOENET_TEST_FAIL_BLOCK=N the Nth block of this process is refused, once.
#[cfg(feature = "qualification")]
pub(super) fn planted_failure() -> Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static BLOCKS: AtomicU64 = AtomicU64::new(0);
    let n = BLOCKS.fetch_add(1, Ordering::Relaxed) + 1;
    if std::env::var("MOENET_TEST_FAIL_BLOCK").is_ok_and(|v| v == n.to_string()) {
        return Err("planted failure in the middle of a tile".into());
    }
    Ok(())
}

#[test]
fn ranges_hold_the_snapshot_and_the_last_three_inputs() {
    let (slots, columns, heads) = (8, 27, 2);
    let (snapshot, width) = (heads * 8192, heads * 704);
    let at = |pos| ranges(1_000_000, 5000, heads, pos, (slots, columns));
    assert_eq!(at(0), [(5000, snapshot)]);
    assert_eq!(
        at(2),
        [
            (5000 + 2 * snapshot, snapshot),
            (1_000_000, width),
            (1_000_000 + width, width)
        ]
    );
    // Position 29: snapshot 5, inputs 26, 27 and 28, the last two after a wrap.
    assert_eq!(
        at(29),
        [
            (5000 + 5 * snapshot, snapshot),
            (1_000_000 + 26 * width, width),
            (1_000_000, width),
            (1_000_000 + width, width)
        ]
    );
}
