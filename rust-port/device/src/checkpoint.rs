//! Host copies of the state that a later token overwrites. Attention rows
//! stay on the device: their place follows from the absolute position, so they
//! remain valid until another sequence writes the same positions. A recurrent
//! block keeps only its newest snapshots and convolution inputs, so a stage can
//! return to an earlier position only with a copy of both.
use super::*;
use crate::private::Private;
use std::ops::Range;

/// Inputs before the position that the four-tap convolution still reads.
const TAPS: u32 = 3;

/// Everything a stage needs to continue at `pos`, for its owner and, with
/// half-width blocks, for the second card.
pub(crate) struct Saved {
    pos: u32,
    cards: Vec<Private<u8>>,
    /// The same state of each remote interval, which stays with its worker.
    remote: Vec<std::sync::Arc<generate::remote::Slot>>,
}
impl Saved {
    pub(crate) fn pos(&self) -> u32 {
        self.pos
    }
    /// From the parts of one stage in the order of its layers.
    pub(super) fn join(
        pos: u32,
        mut parts: Vec<Vec<Private<u8>>>,
        remote: Vec<std::sync::Arc<generate::remote::Slot>>,
    ) -> Self {
        // Only a stage without remote ranges has a second half, and that stage
        // is a single part.
        let cards = if parts.len() == 1 {
            parts.remove(0)
        } else {
            let mut all = Private::zeros(parts.iter().flatten().map(|c| c.len()).sum());
            let mut rest = &mut all[..];
            for c in parts.iter().flatten() {
                let (to, next) = rest.split_at_mut(c.len());
                to.copy_from_slice(c);
                rest = next;
            }
            vec![all]
        };
        Self { pos, cards, remote }
    }
    pub(crate) fn bytes(&self) -> usize {
        self.cards.iter().map(|c| c.len()).sum()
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
        self.recurrent_in(0..self.layers.len(), pos)
    }
    fn recurrent_in(&self, layers: Range<usize>, pos: u32) -> Vec<(u32, u32)> {
        let d = if self.twin.is_some() {
            halves::config(self.family)
        } else {
            self.family.config()
        };
        let s = (self.ctx.s.slots, self.ctx.s.columns);
        self.layers[layers]
            .iter()
            .filter(|l| l.block.mixer == MixerKind::Recurrent)
            .flat_map(|l| {
                let [ring, slot, _] = l.persistent;
                ranges(ring, slot, d.rnn_heads as u32, pos, s)
            })
            .collect()
    }
    /// Whether attention here really runs the precise kernels. A half-width
    /// stage has too few heads per card for them.
    pub(crate) fn precise(&self) -> Result<bool> {
        Ok(self.ctx.gpu.precise()? && self.twin.is_none())
    }
    /// Host bytes of one saved state, on all of its cards.
    pub(crate) fn saved_bytes(&self) -> u64 {
        let words: u32 = self.recurrent(0).iter().map(|r| r.1).sum();
        let columns: u32 = self.recurrent(TAPS).iter().map(|r| r.1).sum();
        4 * u64::from(words.max(columns)) * (1 + u64::from(self.twin.is_some()))
    }
    fn whole(&self) -> Result<()> {
        if self.borders.active() {
            return Err("a stage with a border cannot be saved".into());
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
        let cards = self.copy(0..self.layers.len(), pos)?;
        let remote = self.remote.iter_mut().map(|r| r.save(pos as usize));
        let remote = remote.collect::<Result<_>>()?;
        Ok(Saved { pos, cards, remote })
    }
    /// The state of some layers at `pos`, the end of their last finished row.
    pub(super) fn copy(&mut self, layers: Range<usize>, pos: u32) -> Result<Vec<Private<u8>>> {
        let ranges = self.recurrent_in(layers, pos);
        let size = ranges.iter().map(|r| r.1 as usize * 4).sum();
        let mut cards = vec![];
        for e in self.owners() {
            e.gpu.finish()?;
            let mut data = Private::zeros(size);
            let mut rest = &mut data[..];
            for &(at, words) in &ranges {
                let (part, next) = rest.split_at_mut(words as usize * 4);
                e.gpu.read(e.arena, at as usize * 4, part)?;
                rest = next;
            }
            cards.push(data);
        }
        Ok(cards)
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
            || saved.remote.len() != self.remote.len()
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
        for (r, slot) in self.remote.iter_mut().zip(&saved.remote) {
            r.restore(slot)?;
        }
        self.window = Window::seek(saved.pos, self.window.capacity, self.rollback);
        Ok(())
    }

    /// Word ranges of the attention rows `at..at + rows`. Each row is written
    /// once, at a place that follows from its position.
    fn attention(&self, at: usize, rows: usize) -> Result<Vec<(usize, usize)>> {
        if at + rows > self.window.capacity as usize {
            return Err("attention rows outside the context".into());
        }
        let layers = self.layers.iter();
        let layers = layers.filter(|l| l.block.mixer == MixerKind::Attention);
        Ok(layers
            .flat_map(|l| cached(l.persistent, at, rows))
            .collect())
    }
    /// Host bytes of one attention row.
    pub(crate) fn row_bytes(&self) -> usize {
        let blocks = self.layers.iter();
        ROW_BYTES
            * blocks
                .filter(|l| l.block.mixer == MixerKind::Attention)
                .count()
    }
    /// Two cards with half-width blocks hold the same keys and values, so one
    /// copy is enough. Call it only between tiles, like `write_rows`.
    pub(crate) fn read_rows(&mut self, at: usize, rows: usize) -> Result<Private<u8>> {
        let ranges = self.attention(at, rows)?;
        self.ctx.settle()?;
        self.ctx.read_ranges(&ranges)
    }
    pub(crate) fn write_rows(&mut self, at: usize, rows: usize, data: &[u8]) -> Result<()> {
        let ranges = self.attention(at, rows)?;
        for e in self.owners() {
            e.settle()?;
            e.write_ranges(&ranges, data)?;
        }
        Ok(())
    }

    /// Back to an empty history, also after a tile that ended early.
    pub(crate) fn clear(&mut self) -> Result<()> {
        self.ctx.settle()?;
        for h in &mut self.helpers {
            h.settle()?;
        }
        self.remote.iter_mut().for_each(|r| r.clear());
        self.reset()
    }
}

/// Bytes of one position in one attention block: key, value and index key.
pub(super) const ROW_BYTES: usize = (128 + 128 + 64) * 4;
/// Word ranges of `rows` positions in one attention block.
pub(super) fn cached([key, value, index]: [u32; 3], at: usize, rows: usize) -> [(usize, usize); 3] {
    [(key, 128), (value, 128), (index, 64)].map(|(p, n)| (p as usize + at * n, rows * n))
}

impl Engine {
    pub(super) fn read_ranges(&mut self, ranges: &[(usize, usize)]) -> Result<Private<u8>> {
        let mut data = Private::zeros(ranges.iter().map(|r| r.1 * 4).sum());
        let mut rest = &mut data[..];
        for &(at, words) in ranges {
            let (part, next) = rest.split_at_mut(words * 4);
            self.gpu.read(self.arena, at * 4, part)?;
            rest = next;
        }
        Ok(data)
    }
    pub(super) fn write_ranges(&mut self, ranges: &[(usize, usize)], data: &[u8]) -> Result<()> {
        if data.len() != ranges.iter().map(|r| r.1 * 4).sum::<usize>() {
            return Err("saved rows of another plan".into());
        }
        let mut rest = data;
        for &(at, words) in ranges {
            let (part, next) = rest.split_at(words * 4);
            self.gpu.write(self.arena, at * 4, part)?;
            rest = next;
        }
        Ok(())
    }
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
