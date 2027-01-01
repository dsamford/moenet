//! Keep every card and every link busy during a long prompt. The layers form
//! a line of hops, and each tile visits them in order. A card computes whole
//! tiles. A remote machine gets frames of up to 16 rows as soon as they
//! exist, and can hold several tiles at a time. One thread runs the line and
//! never waits for a single hop.
//!
//! Every hop sees each position once and in order, and tiles keep their cuts.
//! So the results equal those of one tile after the other.
use moenet_reference::{prefill::Credits, Result};
use std::collections::VecDeque;

pub(crate) const FRAME: usize = 16;

/// Where a hop runs. Two hops can share a card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    Card(usize),
    /// The most frames on the way to and from this machine.
    Remote(u32),
}

/// The cards and links behind the hops. Nothing here blocks for long, apart
/// from `wait`.
pub(crate) trait Line {
    /// Upload a whole tile and queue its work.
    fn start(&mut self, hop: usize, pos: usize, data: &[f32]) -> Result<()>;
    /// Whether the work of `start` is complete.
    fn finished(&mut self, hop: usize) -> Result<bool>;
    /// Read the result. The card then stands still.
    fn take(&mut self, hop: usize, pos: usize, out: &mut [f32]) -> Result<()>;
    /// Name the next tile to a machine, before its frames.
    fn announce(&mut self, hop: usize, pos: usize, rows: usize) -> Result<()>;
    fn send(&mut self, hop: usize, pos: usize, frame: &[f32]) -> Result<()>;
    /// The oldest outstanding reply. False: it isn't here yet.
    fn receive(&mut self, hop: usize, pos: usize, out: &mut [f32]) -> Result<bool>;
    /// Keep the state of this hop behind the row before `pos`.
    fn keep(&mut self, hop: usize, pos: usize) -> Result<()>;
    /// Nothing can be done now. Return after a short time or an arrival.
    fn wait(&mut self, computing: bool) -> Result<()>;
}

/// A tile in front of a hop, or in its work.
struct Tile {
    pos: usize,
    data: Vec<f32>,
    /// Floats that have arrived here, and those already sent on. In the work
    /// of a machine: `here` counts its replies.
    here: usize,
    sent: usize,
}

struct Hop {
    place: Place,
    inbox: VecDeque<Tile>,
    /// On a card: the tile in work. On a machine: sent tiles that still miss
    /// replies.
    away: VecDeque<Tile>,
    credits: Option<Credits>,
    /// End of the rows that it has taken.
    cursor: usize,
}

#[derive(Debug)]
pub(crate) struct Stats {
    pub tiles: usize,
    /// Most frames that were on the way to each machine at once, 0 for cards.
    pub peak: Vec<u32>,
}

/// Send all tiles of `next` through the line. `next` gets a used buffer and
/// returns None after the last tile. `done` gets the results in order, while
/// the last hop's card stands still. `marks`, in ascending order, are ends of
/// tiles at which every hop keeps its state. `done` for such a tile comes
/// after the last of them.
pub(crate) fn run<L: Line>(
    line: &mut L,
    places: &[Place],
    stride: usize,
    start: usize,
    marks: &[usize],
    mut next: impl FnMut(Vec<f32>) -> Result<Option<(usize, Vec<f32>)>>,
    mut done: impl FnMut(&mut L, usize, Vec<f32>) -> Result<Vec<f32>>,
) -> Result<Stats> {
    if !matches!(places.last(), Some(Place::Card(_))) || stride == 0 {
        return Err("a line of hops must end on a card".into());
    }
    let mut hops = vec![];
    let mut cards = 0;
    for &place in places {
        let credits = match place {
            Place::Card(c) => {
                cards = cards.max(c + 1);
                None
            }
            Place::Remote(depth) if (1..=128).contains(&depth) => Some(Credits::open(depth, true)),
            Place::Remote(_) => return Err("invalid number of frames on the way".into()),
        };
        hops.push(Hop {
            place,
            inbox: VecDeque::new(),
            away: VecDeque::new(),
            credits,
            cursor: start,
        });
    }
    let mut flow = Flow {
        stats: Stats {
            tiles: 0,
            peak: vec![0; hops.len()],
        },
        hops,
        stride,
        marks,
        spare: vec![],
    };
    // The hop that each card works on.
    let mut busy: Vec<Option<usize>> = vec![None; cards];
    let mut open = true;
    let mut fed = start;
    loop {
        let mut moved = false;
        // From the end to the start: what leaves the line makes room first.
        for i in (0..flow.hops.len()).rev() {
            match flow.hops[i].place {
                Place::Card(c) => {
                    if busy[c] != Some(i) || !line.finished(i)? {
                        continue;
                    }
                    busy[c] = None;
                    moved = true;
                    if let Some((pos, rows)) = flow.fetch(line, i)? {
                        flow.stats.tiles += 1;
                        let used = done(line, pos, rows)?;
                        flow.spare.push(used);
                    }
                }
                Place::Remote(_) => {
                    moved |= flow.replies(line, i)?;
                    moved |= flow.frames(line, i)?;
                }
            }
        }
        if open && flow.hops[0].inbox.is_empty() {
            moved = true;
            match next(flow.spare.pop().unwrap_or_default())? {
                Some((pos, data)) => {
                    if pos != fed || data.is_empty() || !data.len().is_multiple_of(stride) {
                        return Err("tiles of a prompt must follow each other".into());
                    }
                    fed += data.len() / stride;
                    flow.hops[0].inbox.push_back(Tile {
                        pos,
                        here: data.len(),
                        data,
                        sent: 0,
                    });
                }
                None => open = false,
            }
        }
        for (card, slot) in busy.iter_mut().enumerate() {
            if slot.is_none() {
                *slot = flow.launch(line, card)?;
                moved |= slot.is_some();
            }
        }
        if !open && flow.empty() {
            break;
        }
        if !moved {
            line.wait(busy.iter().any(Option::is_some))?;
        }
    }
    if flow.hops.iter().any(|h| h.cursor != fed) {
        return Err("the line ended at different positions".into());
    }
    Ok(flow.stats)
}

struct Flow<'a> {
    hops: Vec<Hop>,
    stride: usize,
    marks: &'a [usize],
    spare: Vec<Vec<f32>>,
    stats: Stats,
}

impl Flow<'_> {
    fn empty(&self) -> bool {
        let none = |h: &Hop| h.inbox.is_empty() && h.away.is_empty();
        self.hops.iter().all(none)
    }
    /// At most two tiles wait in front of a hop before the one behind it stops
    /// taking new ones. Otherwise a slow hop would collect the whole prompt in
    /// host memory. What a machine already holds comes on top.
    fn room(&self, i: usize) -> bool {
        self.hops.get(i + 1).is_none_or(|h| h.inbox.len() < 2)
    }
    /// A hop takes its next tile.
    fn enter(&mut self, i: usize, pos: usize, rows: usize) -> Result<()> {
        let h = &mut self.hops[i];
        if pos != h.cursor {
            return Err("a tile left its order".into());
        }
        h.cursor += rows;
        Ok(())
    }
    fn marked(&self, end: usize) -> bool {
        self.marks.binary_search(&end).is_ok()
    }
    /// Start the oldest tile that waits for this card.
    fn launch(&mut self, line: &mut impl Line, card: usize) -> Result<Option<usize>> {
        let ready = (0..self.hops.len()).filter(|&i| {
            let h = &self.hops[i];
            let whole = h.inbox.front().is_some_and(|t| t.here == t.data.len());
            h.place == Place::Card(card) && whole && self.room(i)
        });
        let Some(i) = ready.min_by_key(|&i| self.hops[i].inbox[0].pos) else {
            return Ok(None);
        };
        let tile = self.hops[i].inbox.pop_front().unwrap();
        self.enter(i, tile.pos, tile.data.len() / self.stride)?;
        line.start(i, tile.pos, &tile.data)?;
        self.hops[i].away.push_back(tile);
        Ok(Some(i))
    }
    /// Read a finished tile and hand it on. Some: it has left the line.
    fn fetch(&mut self, line: &mut impl Line, i: usize) -> Result<Option<(usize, Vec<f32>)>> {
        let mut tile = self.hops[i].away.pop_front().ok_or("no tile in work")?;
        line.take(i, tile.pos, &mut tile.data)?;
        let end = tile.pos + tile.data.len() / self.stride;
        if self.marked(end) {
            line.keep(i, end)?;
        }
        Ok(match self.hops.get_mut(i + 1) {
            Some(after) => {
                after.inbox.push_back(tile);
                None
            }
            None => Some((tile.pos, tile.data)),
        })
    }
    /// Send the rows that are here, as far as the window allows.
    fn frames(&mut self, line: &mut impl Line, i: usize) -> Result<bool> {
        let mut moved = false;
        loop {
            let Some(tile) = self.hops[i].inbox.front() else {
                return Ok(moved);
            };
            let (pos, at, here, size) = (tile.pos, tile.sent, tile.here, tile.data.len());
            let n = (FRAME * self.stride).min(size - at);
            if here - at < n || at == 0 && !self.room(i) {
                return Ok(moved);
            }
            let credits = self.hops[i].credits.as_mut().ok_or("no window")?;
            // The machine starts only once it has the whole tile.
            if size.div_ceil(FRAME * self.stride) > credits.limit as usize {
                return Err("a tile exceeds the window of its machine".into());
            }
            // Its end is named, so a short last frame needs no empty window.
            if !credits.submit(true) {
                return Ok(moved);
            }
            let away = credits.sent - credits.retired;
            self.stats.peak[i] = self.stats.peak[i].max(away);
            if at == 0 {
                self.enter(i, pos, size / self.stride)?;
                line.announce(i, pos, size / self.stride)?;
            }
            let h = &mut self.hops[i];
            let tile = &mut h.inbox[0];
            line.send(i, pos + at / self.stride, &tile.data[at..at + n])?;
            tile.sent += n;
            moved = true;
            if tile.sent == size {
                let mut tile = h.inbox.pop_front().unwrap();
                tile.here = 0;
                h.away.push_back(tile);
                let end = self.hops[i].cursor;
                if self.marked(end) {
                    line.keep(i, end)?;
                }
            }
        }
    }
    /// Hand arrived rows on at once.
    fn replies(&mut self, line: &mut impl Line, i: usize) -> Result<bool> {
        let mut moved = false;
        while let Some(tile) = self.hops[i].away.front() {
            let (pos, at, size) = (tile.pos, tile.here, tile.data.len());
            let n = (FRAME * self.stride).min(size - at);
            let first = pos + at / self.stride;
            if at == 0 {
                let mut data = self.spare.pop().unwrap_or_default();
                data.resize(size, 0.);
                if !line.receive(i, first, &mut data[..n])? {
                    self.spare.push(data);
                    return Ok(moved);
                }
                self.hops[i + 1].inbox.push_back(Tile {
                    pos,
                    data,
                    here: n,
                    sent: 0,
                });
            } else {
                // A hop takes a tile out of its inbox only when it is whole.
                let to = self.hops[i + 1].inbox.back_mut();
                let to = to.filter(|t| t.pos == pos && t.here == at);
                let to = to.ok_or("an unfinished tile was taken")?;
                if !line.receive(i, first, &mut to.data[at..at + n])? {
                    return Ok(moved);
                }
                to.here += n;
            }
            let h = &mut self.hops[i];
            let credits = h.credits.as_mut().ok_or("no window")?;
            if !credits.collect(credits.retired) {
                return Err("a reply without a request".into());
            }
            h.away[0].here += n;
            if h.away[0].here == size {
                let used = h.away.pop_front().unwrap();
                self.spare.push(used.data);
            }
            moved = true;
        }
        Ok(moved)
    }
}

#[cfg(test)]
#[path = "flow_tests.rs"]
mod tests;
