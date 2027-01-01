//! Conversations that wait in host memory while another one is on the cards.
//! Each has its tokens, a few states and a copy of its attention rows in
//! chunks. Finished rows never change, so a chunk is copied once, and chats
//! with the same beginning share it.
use super::line::Line;
use crate::private::Private;
use moenet_reference::Result;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

/// Rows of a full chunk.
pub(crate) const ROWS: usize = 1024;
/// Chats at a time, also on a worker.
pub(crate) const CHATS: usize = 64;
/// States that the chat on the cards needs at least.
const STATES: usize = 8;

/// The attention rows of `rows` positions, one part for each owner.
pub(crate) struct Chunk {
    rows: usize,
    parts: Vec<Private<u8>>,
}
impl Chunk {
    fn bytes(&self) -> usize {
        self.parts.iter().map(|p| p.len()).sum()
    }
}

/// Where the rows come from and go to.
pub(crate) trait Cards {
    /// Bytes of one row in all parts.
    fn row_bytes(&self) -> usize;
    fn read(&mut self, at: usize, rows: usize) -> Result<Vec<Private<u8>>>;
    fn write(&mut self, at: usize, rows: usize, parts: &[Private<u8>]) -> Result<()>;
    /// Most chunks, and states of all chats, that every worker can hold.
    fn chunks(&self) -> usize {
        usize::MAX
    }
    fn states(&self) -> usize {
        usize::MAX
    }
    /// The same three steps for the rows on workers.
    fn keep(&mut self, _chat: usize, _rows: usize) -> Result<()> {
        Ok(())
    }
    fn load(&mut self, _chat: usize, _rows: usize) -> Result<()> {
        Ok(())
    }
    fn forget(&mut self, _chat: usize) -> Result<()> {
        Ok(())
    }
}

/// Copies of rows, from the first one on.
#[derive(Clone, Default)]
pub(crate) struct Rows(Vec<Arc<Chunk>>);
impl Rows {
    /// Rows from `pos` on are about to be overwritten.
    pub(crate) fn cut(&mut self, pos: usize) {
        self.0.truncate(pos / ROWS);
    }
    fn next(&self, end: usize) -> usize {
        end.min((self.0.len() + 1) * ROWS)
    }
    /// For the copies of the rows on the cards: copy the next chunk, up to
    /// `end`. The result also has a last chunk that isn't full, which the rows
    /// on the cards will soon outgrow.
    pub(crate) fn copy(&mut self, end: usize, cards: &mut dyn Cards) -> Result<Self> {
        let at = self.0.len() * ROWS;
        let mut all = self.clone();
        if end <= at {
            all.0.truncate(end.div_ceil(ROWS));
            return Ok(all);
        }
        let rows = (end - at).min(ROWS);
        let parts = cards.read(at, rows)?;
        all.0.push(Arc::new(Chunk { rows, parts }));
        if rows == ROWS {
            *self = all.clone();
        }
        Ok(all)
    }
    /// Bring the first `end` rows of `from` to the cards, except what is there.
    pub(crate) fn load(&mut self, from: &Self, end: usize, cards: &mut dyn Cards) -> Result<()> {
        if end > from.rows() {
            return Err("these rows were not kept".into());
        }
        let same = self.0.iter().zip(&from.0);
        let same = same.take_while(|(a, b)| Arc::ptr_eq(a, b)).count();
        self.0.truncate(same);
        for (i, chunk) in from.0.iter().enumerate().skip(same) {
            if i * ROWS >= end {
                break;
            }
            cards.write(i * ROWS, chunk.rows, &chunk.parts)?;
            self.0.push(chunk.clone());
        }
        self.cut(end);
        Ok(())
    }
    pub(crate) fn rows(&self) -> usize {
        self.0.iter().map(|c| c.rows).sum()
    }
}

/// Chunks and bytes of several copies, each shared chunk once.
pub(crate) fn total<'a>(all: impl Iterator<Item = &'a Rows>) -> (usize, usize) {
    let chunks = all.flat_map(|r| &r.0);
    let once: BTreeMap<_, _> = chunks.map(|c| (Arc::as_ptr(c), c.bytes())).collect();
    (once.len(), once.values().sum())
}

/// The rows of waiting chats on this worker. It repeats the steps of the
/// coordinator, so both count the same chunks.
#[derive(Default)]
pub(crate) struct Parked {
    pub(crate) active: Rows,
    chats: BTreeMap<u32, Rows>,
    pub(crate) chunks: usize,
}
impl Parked {
    pub(crate) fn keep(&mut self, chat: u32, rows: usize, cards: &mut dyn Cards) -> Result<()> {
        let (held, _) = total(self.chats.values().chain([&self.active]));
        let new = usize::from(rows > self.active.rows());
        if held + new > self.chunks || rows > self.active.rows() + ROWS {
            return Err("more rows of waiting chats than offered".into());
        }
        let copy = self.active.copy(rows, cards)?;
        self.chats.insert(chat, copy);
        Ok(())
    }
    pub(crate) fn load(&mut self, chat: u32, rows: usize, cards: &mut dyn Cards) -> Result<()> {
        let from = self.chats.get(&chat).ok_or("no such chat")?;
        self.active.load(from, rows, cards)
    }
    pub(crate) fn forget(&mut self, chat: u32) {
        self.chats.remove(&chat);
    }
}

/// Bytes of host memory that are free now, also inside a container.
fn free() -> Option<u64> {
    if let Some((_, _, free)) = moenet_reference::memory() {
        return Some(free);
    }
    let field = |file: &str, name: &str| -> Option<u64> {
        let text = std::fs::read_to_string(file).ok()?;
        let line = text.lines().find(|l| l.starts_with(name))?;
        line.split_whitespace().nth(1)?.parse().ok()
    };
    let free = field("/proc/meminfo", "MemAvailable:")? << 10;
    let group = || {
        let most = std::fs::read_to_string("/sys/fs/cgroup/memory.max").ok()?;
        let used = field("/sys/fs/cgroup/memory.stat", "anon ")?;
        Some(most.trim().parse::<u64>().ok()?.saturating_sub(used))
    };
    Some(group().map_or(free, |g| g.min(free)))
}
/// On a Mac, the GPU's buffers, the chats and the system share one memory. What
/// is left of it now, without the system's reserve. None: the cards have their
/// own memory.
#[cfg(all(any(target_os = "macos", apple_emulated), feature = "metal"))]
fn shared() -> Option<u64> {
    let room = || {
        let free = moenet_accelerator::system_available()?;
        Some(free.saturating_sub(moenet_accelerator::system_reserve()?))
    };
    // Without a reading nothing may be promised.
    Some(room().unwrap_or(0))
}
#[cfg(not(all(any(target_os = "macos", apple_emulated), feature = "metal")))]
fn shared() -> Option<u64> {
    None
}

/// The limit for waiting chats in MiB: as set, or a quarter of the free
/// memory, at most `gib`. Neither may take more than is left of a shared one.
fn mib(
    set: Option<usize>,
    gib: usize,
    shared: Option<u64>,
    free: impl FnOnce() -> Option<u64>,
) -> (usize, &'static str) {
    let most = shared.map_or(usize::MAX, |n| (n >> 20) as usize);
    match (set, shared.or_else(free)) {
        (Some(set), _) if set > most => (most, "set higher, but no more memory is left"),
        (Some(set), _) => (set, "set"),
        (None, Some(free)) => (((free >> 22) as usize).min(gib << 10), "automatic"),
        (None, None) => (0, "off, set chats_mib to use them"),
    }
}
pub(crate) fn budget(set: Option<usize>, gib: usize) -> Result<usize> {
    let (mib, how) = mib(set, gib, shared(), free);
    eprintln!("chats_mib,{mib},{how}");
    mib.checked_mul(1 << 20)
        .ok_or("memory limit overflow".into())
}
/// A limit from before the layers were loaded, which took their part since.
fn after_loading(limit: usize, shared: Option<u64>) -> usize {
    match shared {
        Some(left) if left < limit as u64 => {
            eprintln!("chats_mib,{},less than before loading", left >> 20);
            left as usize
        }
        _ => limit,
    }
}

/// The waiting chats, each in a fixed place, and their limit.
pub(super) struct Chats {
    places: Vec<Option<Line>>,
    limit: usize,
    clock: u64,
}
impl Chats {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            places: std::iter::repeat_with(|| None).take(CHATS).collect(),
            limit: after_loading(limit, shared()),
            clock: 0,
        }
    }
    pub(super) fn clear(&mut self) {
        self.places.fill_with(|| None);
    }
    /// The places in use, which every worker knows too.
    pub(super) fn waiting(&self) -> Vec<u32> {
        let all = self.places.iter().enumerate();
        all.filter_map(|(i, l)| l.as_ref().map(|_| i as u32))
            .collect()
    }
    /// Waiting chats, and the host bytes of all copies.
    pub(super) fn held(&self, active: &Line) -> (usize, usize) {
        (self.places.iter().flatten().count(), self.size(active).1)
    }
    fn size(&self, active: &Line) -> (usize, usize) {
        let lines = self.places.iter().flatten();
        let rows = lines.clone().map(|l| &l.copies).chain([&active.copies]);
        let (chunks, bytes) = total(rows);
        let points: BTreeMap<_, _> = lines
            .flat_map(|l| l.states())
            .map(|p| (Arc::as_ptr(p), p.bytes()))
            .collect();
        (chunks, bytes + points.values().sum::<usize>())
    }
    /// The chat that was used least recently leaves. False: there is none.
    fn evict(&mut self, active: &Line, cards: &mut dyn Cards) -> Result<bool> {
        let all = self.places.iter().enumerate();
        let old = all
            .filter(|(i, _)| active.home != Some(*i))
            .filter_map(|(i, l)| Some((l.as_ref()?.used, i)))
            .min();
        let Some((_, i)) = old else {
            return Ok(false);
        };
        self.places[i] = None;
        cards.forget(i)?;
        Ok(true)
    }
    /// Make room: an older chat leaves, or at last the own copy of this one.
    fn leave(&mut self, active: &mut Line, cards: &mut dyn Cards) -> Result<bool> {
        if self.evict(active, cards)? {
            return Ok(true);
        }
        let Some(i) = active.home.take() else {
            return Ok(false);
        };
        active.stored = 0;
        self.places[i] = None;
        cards.forget(i)?;
        Ok(true)
    }
    /// States that the chat on the cards may have, next to those of the waiting
    /// ones. A state in both counts twice, so that no worker ever gets more than
    /// it offers.
    pub(super) fn states(&mut self, active: &mut Line, cards: &mut dyn Cards) -> Result<usize> {
        let most = cards.states();
        loop {
            let lines = self.places.iter().flatten();
            let held: BTreeSet<_> = lines.flat_map(|l| l.states()).map(Arc::as_ptr).collect();
            let left = most.saturating_sub(held.len());
            if left >= most.min(STATES) || !self.leave(active, cards)? {
                return Ok(left);
            }
        }
    }
    /// Copy the next part of the chat on the cards, up to its last state.
    /// False: nothing is left, or it doesn't fit.
    pub(super) fn store(&mut self, active: &mut Line, cards: &mut dyn Cards) -> Result<bool> {
        let (bytes, chunks) = (cards.row_bytes(), cards.chunks());
        // Rows behind the last state can't be used again.
        let end = active.last(|p| {
            p.div_ceil(ROWS) <= chunks && p.saturating_mul(bytes) + active.extra(p) <= self.limit
        });
        if end == 0 || active.stored >= end {
            return Ok(false);
        }
        let next = active.copies.next(end);
        let new = next.saturating_sub(active.copies.0.len() * ROWS);
        let more = new * bytes + active.extra(next);
        loop {
            let (held, size) = self.size(active);
            if held + usize::from(new > 0) <= chunks && size + more <= self.limit {
                let free = || self.places.iter().position(Option::is_none);
                active.home = active.home.or_else(free);
                if active.home.is_some() {
                    break;
                }
            }
            if !self.leave(active, cards)? {
                return Ok(false);
            }
        }
        let copies = active.copies.copy(next, cards)?;
        let place = active.home.ok_or("no place for a chat")?;
        cards.keep(place, next)?;
        active.stored = next;
        self.clock += 1;
        self.places[place] = Some(active.kept(next, copies, self.clock));
        Ok(next < end)
    }
    /// The chat to continue for this prompt: the one on the cards, or a waiting
    /// one, whose rows then replace those on the cards.
    pub(super) fn turn(
        &mut self,
        mut active: Line,
        prompt: &[u32],
        key: Option<[u8; 32]>,
        cards: &mut dyn Cards,
    ) -> Result<Line> {
        let here = active.reach(prompt, key);
        let all = self.places.iter().enumerate();
        let best = all
            .filter_map(|(i, l)| Some((l.as_ref()?.reach(prompt, key), i)))
            .max()
            .filter(|b| b.0 > here);
        if let Some((_, i)) = best {
            // It must not leave to make room for the one on the cards.
            self.clock += 1;
            self.places[i].as_mut().unwrap().used = self.clock;
        }
        // A prompt behind the last state goes on with a chat. Any other one
        // would overwrite states, so the chat on the cards has to wait.
        let goes_on = here > 0 && here == active.last(|_| true);
        if !goes_on {
            while self.store(&mut active, cards)? {}
            (active.home, active.stored) = (None, 0);
        }
        let best = best.and_then(|(pos, i)| Some((pos, i, self.places[i].as_ref()?)));
        if let Some((pos, i, line)) = best {
            active.copies.load(&line.copies, pos, cards)?;
            cards.load(i, pos)?;
            let home = (pos == line.last(|_| true)).then_some(i);
            return Ok(active.other(line, pos, home));
        }
        // Nothing of another chat may stay under this key.
        Ok(if here == 0 { active.empty(key) } else { active })
    }
}

#[cfg(test)]
mod tests {
    use super::super::line::Point;
    use super::*;
    use crate::stage::remote_wire::control::{Control, Guard, Offer};

    #[test]
    fn chats_take_only_what_a_shared_memory_has_left() {
        let gib = |n: u64| n << 30;
        let mac = |set, left| mib(set, 16, Some(left), || panic!("asked for another reading")).0;
        // A quarter, and never more than the usual limit.
        assert_eq!(mac(None, gib(8)), 2048);
        assert_eq!(mac(None, gib(100)), 16 << 10);
        assert_eq!(mac(None, 0), 0);
        // A larger wish than what is left.
        assert_eq!(mac(Some(4096), gib(8)), 4096);
        assert_eq!(mac(Some(4096), gib(1)), 1024);
        assert_eq!(mac(Some(4096), 0), 0);
        // The layers came after the first reading.
        assert_eq!(after_loading(4 << 30, Some(gib(1))), 1 << 30);
        assert_eq!(after_loading(4 << 30, Some(gib(9))), 4 << 30);
        assert_eq!(after_loading(4 << 30, Some(0)), 0);
    }
    #[test]
    fn cards_with_their_own_memory_keep_the_old_limits() {
        let other = |set, free: Option<u64>| mib(set, 16, None, || free);
        assert_eq!(other(None, Some(40 << 30)), (10 << 10, "automatic"));
        assert_eq!(other(Some(90_000), Some(1 << 30)), (90_000, "set"));
        assert_eq!(other(None, None).0, 0);
        assert_eq!(after_loading(usize::MAX, None), usize::MAX);
    }

    /// Cards whose rows are numbers, so that every copy can be checked.
    struct Fake {
        rows: Vec<u8>,
        reads: usize,
        writes: usize,
        log: Vec<(char, usize, usize)>,
        most: usize,
        slots: usize,
    }
    impl Cards for Fake {
        fn row_bytes(&self) -> usize {
            1
        }
        fn read(&mut self, at: usize, rows: usize) -> Result<Vec<Private<u8>>> {
            self.reads += rows;
            Ok(vec![self.rows[at..at + rows].to_vec().into()])
        }
        fn write(&mut self, at: usize, rows: usize, parts: &[Private<u8>]) -> Result<()> {
            self.writes += rows;
            self.rows[at..at + rows].copy_from_slice(&parts[0]);
            Ok(())
        }
        fn chunks(&self) -> usize {
            self.most
        }
        fn states(&self) -> usize {
            self.slots
        }
        fn keep(&mut self, chat: usize, rows: usize) -> Result<()> {
            self.log.push(('k', chat, rows));
            Ok(())
        }
        fn load(&mut self, chat: usize, rows: usize) -> Result<()> {
            self.log.push(('l', chat, rows));
            Ok(())
        }
        fn forget(&mut self, chat: usize) -> Result<()> {
            self.log.push(('f', chat, 0));
            Ok(())
        }
    }
    fn fake(most: usize) -> Fake {
        Fake {
            rows: vec![0; 20_000],
            reads: 0,
            writes: 0,
            log: vec![],
            most,
            slots: usize::MAX,
        }
    }
    struct Service {
        chats: Chats,
        line: Line,
        cards: Fake,
    }
    impl Service {
        fn new(limit: usize) -> Self {
            Self {
                chats: Chats::new(limit),
                line: Line::new(1000),
                cards: fake(usize::MAX),
            }
        }
        /// Answer a prompt like the real loop, with states where its newest
        /// message begins and at its end. Returns the reused rows.
        fn ask(&mut self, prompt: &[u32], newest: usize, key: Option<[u8; 32]>) -> usize {
            let line = std::mem::replace(&mut self.line, Line::new(1000));
            let line = self.chats.turn(line, prompt, key, &mut self.cards);
            self.line = line.unwrap();
            let pos = self.line.find(prompt).map_or(0, |p| p.pos);
            for (i, &id) in prompt[..pos].iter().enumerate() {
                assert_eq!(self.cards.rows[i], id as u8, "row {i} on the cards");
            }
            self.line.cut(pos);
            for end in [newest, prompt.len()] {
                if end > self.line.rows.len() {
                    let from = self.line.rows.len();
                    self.line.rows.extend_from_slice(&prompt[from..end]);
                    for (row, &id) in self.cards.rows[from..end]
                        .iter_mut()
                        .zip(&prompt[from..end])
                    {
                        *row = id as u8;
                    }
                    let point = Point {
                        pos: end,
                        stages: vec![],
                        draft: None,
                    };
                    self.line.add(point).unwrap();
                }
            }
            pos
        }
    }
    fn text(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| (i * 7 + seed * 13) % 251).collect()
    }

    #[test]
    fn two_chats_take_turns_without_reading_again() {
        let mut s = Service::new(1 << 20);
        let (mut a, mut b) = (text(1, 3000), text(2, 1500));
        assert_eq!(s.ask(&a, 10, None), 0);
        assert_eq!(s.ask(&b, 10, None), 0);
        assert_eq!((s.cards.reads, s.cards.writes), (3000, 0));
        a.extend(text(3, 500));
        assert_eq!(s.ask(&a, 3000, None), 3000);
        assert_eq!((s.cards.reads, s.cards.writes), (4500, 3000));
        b.extend(text(4, 100));
        assert_eq!(s.ask(&b, 1500, None), 1500);
        // Only what the first chat has new, from its last full chunk on.
        assert_eq!(s.cards.reads, 4500 + 3500 - 2048);
        assert_eq!(s.chats.held(&s.line).0, 2);
        // Going on with the chat on the cards copies nothing.
        let before = s.cards.reads;
        b.push(5);
        assert_eq!(s.ask(&b, 1500, None), 1600);
        assert_eq!(s.cards.reads, before);
    }

    #[test]
    fn a_shared_beginning_is_kept_once() {
        let mut s = Service::new(1 << 20);
        let start = text(1, 2500);
        let with = |seed| [start.clone(), text(seed, 600)].concat();
        for seed in 2..6 {
            let reused = s.ask(&with(seed), 2500, None);
            assert_eq!(reused, if seed == 2 { 0 } else { 2500 });
        }
        while s.chats.store(&mut s.line, &mut s.cards).unwrap() {}
        assert_eq!(s.chats.held(&s.line), (4, 2048 + 4 * (3100 - 2048)));
        // Another key shares nothing.
        assert_eq!(s.ask(&with(2), 2500, Some([1; 32])), 0);
        assert_eq!(s.ask(&with(3), 2500, Some([1; 32])), 2500);
        assert_eq!(s.ask(&with(3), 2500, Some([2; 32])), 0);
    }

    #[test]
    fn the_oldest_chat_leaves_whole_and_the_limit_holds() {
        let mut s = Service::new(5000);
        for seed in 1..5 {
            s.ask(&text(seed, 2000), 10, None);
            let (_, bytes) = s.chats.held(&s.line);
            assert!(bytes <= 5000, "{bytes}");
        }
        assert_eq!(s.chats.held(&s.line).0, 2);
        let again =
            |s: &mut Service, seed| s.ask(&[text(seed, 2000), vec![9]].concat(), 2000, None);
        assert_eq!(again(&mut s, 3), 2000);
        assert_eq!(again(&mut s, 1), 0);
        // Larger than the limit: kept up to the last state that fits.
        s.ask(&text(7, 9000), 3000, None);
        s.ask(&text(8, 100), 10, None);
        assert!(s.chats.held(&s.line).1 <= 5000);
        assert_eq!(s.ask(&text(7, 9000), 3000, None), 3000);
        let mut off = Service::new(0);
        off.ask(&text(1, 2000), 10, None);
        off.ask(&text(2, 2000), 10, None);
        assert_eq!((again(&mut off, 1), off.cards.reads), (0, 0));
    }

    #[test]
    fn a_worker_that_repeats_the_steps_holds_as_many_chunks() {
        let mut s = Service::new(1 << 20);
        s.cards.most = 10;
        let mut worker = Parked {
            chunks: 10,
            ..Parked::default()
        };
        let mut guard = Guard::new(
            Offer {
                tile: 1024,
                slots: 4,
                chunks: 10,
                precise: false,
            },
            4096,
        );
        let (mut other, mut loads, mut end) = (fake(0), 0, None);
        for round in 0..200u32 {
            let size = 700 + (round as usize * 977) % 3000;
            let prompt = text(round * 5 % 4, size);
            let pos = s.ask(&prompt, size / 2, None);
            for (op, chat, rows) in std::mem::take(&mut s.cards.log) {
                let (chat, count) = (chat as u32, rows as u32);
                let c = match op {
                    'k' => Control::Keep { chat, rows: count },
                    'l' => Control::Load { chat, rows: count },
                    _ => Control::Forget { chat },
                };
                guard.control(c, end).unwrap();
                match op {
                    'k' => worker.keep(chat, rows, &mut other).unwrap(),
                    'l' => {
                        loads += 1;
                        worker.load(chat, rows, &mut other).unwrap();
                    }
                    _ => worker.forget(chat),
                }
            }
            worker.active.cut(pos);
            // A frame at 0 stands for the state that would follow.
            guard.frame(1, true, false).unwrap();
            end = Some(size as u32);
        }
        assert!(loads > 10, "{loads}");
    }

    #[test]
    fn a_worker_that_stayed_forgets_what_the_coordinator_forgot() {
        let mut s = Service::new(1 << 20);
        s.cards.most = 10;
        let worker = || Parked {
            chunks: 10,
            ..Parked::default()
        };
        let (mut stays, mut other, mut cards) = (worker(), worker(), fake(0));
        for round in 0..60u32 {
            // One of them comes back new: after an answer, or while the newest
            // chat was only partly copied.
            if round % 20 >= 18 {
                for chat in s.chats.waiting() {
                    stays.forget(chat);
                }
                assert!(stays.chats.is_empty());
                s.line = Line::new(1000);
                s.chats.clear();
                other = worker();
            }
            let size = 700 + (round as usize * 977) % 3000;
            let pos = s.ask(&text(round * 5 % 4, size), size / 2, None);
            for copies in [false, true] {
                if copies {
                    s.chats.store(&mut s.line, &mut s.cards).unwrap();
                }
                for (op, chat, rows) in std::mem::take(&mut s.cards.log) {
                    for w in [&mut stays, &mut other] {
                        match op {
                            'k' => w.keep(chat as u32, rows, &mut cards).unwrap(),
                            'l' => w.load(chat as u32, rows, &mut cards).unwrap(),
                            _ => w.forget(chat as u32),
                        }
                    }
                }
                if !copies {
                    // The frames of the answer.
                    stays.active.cut(pos);
                    other.active.cut(pos);
                }
            }
        }
    }

    #[test]
    fn a_worker_refuses_more_chunks_than_it_offered() {
        let mut cards = fake(0);
        let mut w = Parked {
            chunks: 3,
            ..Parked::default()
        };
        // More than one new chunk in one step, then one at a time.
        assert!(w.keep(0, ROWS + 1, &mut cards).is_err());
        for (chat, rows) in [(0, ROWS), (0, 2 * ROWS), (1, 2 * ROWS + 9)] {
            w.keep(chat, rows, &mut cards).unwrap();
        }
        assert!(w.keep(2, 2 * ROWS + 9, &mut cards).is_err());
        // Nothing new is fine, and so is a chunk after another one left.
        w.keep(2, 2 * ROWS, &mut cards).unwrap();
        w.forget(1);
        w.keep(3, 2 * ROWS + 5, &mut cards).unwrap();
        assert!(w.load(1, 1, &mut cards).is_err() && w.load(3, 2 * ROWS + 6, &mut cards).is_err());
    }

    #[test]
    fn waiting_chats_leave_states_for_the_one_on_the_cards() {
        let mut s = Service::new(1 << 20);
        for i in 0..4 {
            s.ask(&text(i, 900), 300, None);
        }
        let waiting = |s: &Service| s.chats.places.iter().flatten().count();
        assert_eq!(waiting(&s), 3);
        for (most, want) in [(15, 3), (11, 1), (3, 0), (0, 0)] {
            s.cards.slots = most;
            let left = s.chats.states(&mut s.line, &mut s.cards).unwrap();
            assert!(left >= most.min(STATES) && waiting(&s) <= want, "{most}");
            let held: usize = s
                .chats
                .places
                .iter()
                .flatten()
                .map(|l| l.states().count())
                .sum();
            assert!(held + left <= most);
        }
    }
}
