//! A sequence of tokens and the saved states along it. One is on the cards.
//! A second one overwrites it from the row where they differ, so states behind
//! that row are dropped. `chats` keeps other sequences in host memory.
use super::super::{checkpoint, draft::speculate};
use super::chats::Rows;
use crate::private::Private;
use moenet_reference::Result;
use std::sync::Arc;

/// Everything besides the attention rows to continue at `pos`.
pub(super) struct Point {
    pub(super) pos: usize,
    pub(super) stages: Vec<checkpoint::Saved>,
    pub(super) draft: Option<speculate::Saved>,
}
impl Point {
    pub(super) fn bytes(&self) -> usize {
        let stages: usize = self.stages.iter().map(|s| s.bytes()).sum();
        stages + self.draft.as_ref().map_or(0, |d| d.bytes())
    }
    fn covers(&self, total: usize) -> bool {
        self.draft.as_ref().is_none_or(|d| d.covers(total))
    }
}

struct Kept<P> {
    used: u64,
    bytes: usize,
    pos: usize,
    point: P,
}
/// States in the order of their position, with a limit for their bytes.
struct Points<P> {
    kept: Vec<Kept<P>>,
    limit: usize,
    /// Most states at a time, for workers with fewer places.
    most: usize,
    clock: u64,
}
impl<P> Points<P> {
    fn new(limit: usize) -> Self {
        Self {
            kept: vec![],
            limit,
            most: usize::MAX,
            clock: 0,
        }
    }
    /// The last one at or before `most` that `fits`.
    fn find(&mut self, most: usize, fits: impl Fn(&P) -> bool) -> Option<&P> {
        self.clock += 1;
        let used = self.clock;
        let mut kept = self.kept.iter_mut().rev();
        let k = kept.find(|k| k.pos <= most && fits(&k.point))?;
        k.used = used;
        Some(&k.point)
    }
    fn add(&mut self, pos: usize, bytes: usize, point: P) {
        if bytes > self.limit || self.most == 0 || self.kept.last().is_some_and(|k| k.pos >= pos) {
            return;
        }
        while self.kept.len() >= self.most
            || self.kept.iter().map(|k| k.bytes).sum::<usize>() > self.limit - bytes
        {
            let oldest = (0..self.kept.len()).min_by_key(|&i| self.kept[i].used);
            self.kept.remove(oldest.unwrap());
        }
        self.clock += 1;
        self.kept.push(Kept {
            used: self.clock,
            bytes,
            pos,
            point,
        });
    }
}

/// States that a waiting chat keeps: the first one, which other chats may
/// share, and the last ones.
const LAST: usize = 3;

pub(super) struct Line {
    /// Tokens of the finished rows, and of no others.
    pub(super) rows: Private<u32>,
    points: Points<Arc<Point>>,
    /// Only chats with the same key share a beginning.
    key: Option<[u8; 32]>,
    /// Copies of the rows in host memory, the place among the waiting chats and
    /// how many rows are there.
    pub(super) copies: Rows,
    pub(super) home: Option<usize>,
    pub(super) stored: usize,
    /// When it was last used, for a waiting chat.
    pub(super) used: u64,
    /// Where the last cancelled prompt ended, if a state was kept there.
    stopped: Option<usize>,
}
impl Line {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            rows: Private::default(),
            points: Points::new(limit),
            key: None,
            copies: Rows::default(),
            home: None,
            stored: 0,
            used: 0,
            stopped: None,
        }
    }
    pub(super) fn empty(&self, key: Option<[u8; 32]>) -> Self {
        let mut line = Self::new(self.points.limit);
        line.key = key;
        line
    }
    /// The last state that `fits`, 0 for none.
    pub(super) fn last(&self, fits: impl Fn(usize) -> bool) -> usize {
        let mut all = self.points.kept.iter().rev();
        all.find(|k| fits(k.pos)).map_or(0, |k| k.pos)
    }
    pub(super) fn states(&self) -> impl Iterator<Item = &Arc<Point>> {
        self.points.kept.iter().map(|k| &k.point)
    }
    fn chosen(&self, end: usize) -> Vec<&Arc<Point>> {
        let all: Vec<_> = self.states().filter(|p| p.pos <= end).collect();
        let tail = all.len().saturating_sub(LAST);
        let first = all.first().filter(|_| tail > 0);
        first.into_iter().chain(&all[tail..]).copied().collect()
    }
    /// Most bytes of states that a waiting copy of `end` rows adds.
    pub(super) fn extra(&self, end: usize) -> usize {
        self.chosen(end).iter().map(|p| p.bytes()).sum()
    }
    /// A waiting copy of the first `end` rows.
    pub(super) fn kept(&self, end: usize, copies: Rows, used: u64) -> Self {
        let mut line = Self::new(usize::MAX);
        line.rows = self.rows[..end].to_vec().into();
        (line.key, line.copies, line.used) = (self.key, copies, used);
        for p in self.chosen(end) {
            line.points.add(p.pos, p.bytes(), p.clone());
        }
        line
    }
    /// The line on the cards after the rows of a waiting chat came back.
    pub(super) fn other(self, from: &Self, pos: usize, home: Option<usize>) -> Self {
        let mut line = self.empty(from.key);
        line.points.most = self.points.most;
        line.rows = from.rows[..pos].to_vec().into();
        (line.copies, line.home) = (self.copies, home);
        line.stored = home.map_or(0, |_| pos);
        for p in from.states().filter(|p| p.pos <= pos) {
            line.points.add(p.pos, p.bytes(), p.clone());
        }
        line
    }
    /// How much of a prompt this chat saves, for requests with this key.
    pub(super) fn reach(&self, prompt: &[u32], key: Option<[u8; 32]>) -> usize {
        if self.key != key || prompt.is_empty() {
            return 0;
        }
        let most = shared(&self.rows, prompt).min(prompt.len() - 1);
        let mut all = self.points.kept.iter().rev();
        all.find(|k| k.pos <= most && k.point.covers(prompt.len()))
            .map_or(0, |k| k.pos)
    }
    /// Leaves an empty line, so that a failure leaves nothing to reuse.
    pub(super) fn take(&mut self) -> Self {
        let empty = Self::new(self.points.limit);
        std::mem::replace(self, empty)
    }
    /// A disabled checkpoint budget must not split the prefill pass.
    pub(super) fn checkpoint_turn(&self, newest: Option<usize>) -> Option<usize> {
        newest.filter(|_| self.points.limit != 0 && self.points.most != 0)
    }
    /// Keep at most this many states from now on.
    pub(super) fn limit(&mut self, most: usize) {
        self.points.most = most;
    }
    /// The best state to read `prompt` from. At least one row is left.
    pub(super) fn find(&mut self, prompt: &[u32]) -> Option<&Arc<Point>> {
        let most = shared(&self.rows, prompt).min(prompt.len() - 1);
        self.points.find(most, |p| p.covers(prompt.len()))
    }
    /// Rows from `pos` on are about to be overwritten.
    pub(super) fn cut(&mut self, pos: usize) {
        self.rows.truncate(pos);
        self.copies.cut(pos);
        self.stored = self.stored.min(pos);
        self.points.kept.retain(|k| k.pos <= pos);
        self.stopped = self.stopped.filter(|&at| at <= pos);
    }
    pub(super) fn holds(&self, pos: usize) -> bool {
        self.points.kept.iter().any(|k| k.pos == pos)
    }
    pub(super) fn add(&mut self, point: Point) -> Result<()> {
        if point.pos != self.rows.len() {
            return Err("saved state is not at the end of the finished rows".into());
        }
        self.points.add(point.pos, point.bytes(), Arc::new(point));
        Ok(())
    }
    /// The state at the end of a cancelled prompt. It replaces that of an
    /// earlier cancel, so cancelling again and again keeps one.
    pub(super) fn add_stopped(&mut self, point: Point) -> Result<()> {
        if let Some(old) = self.stopped.take() {
            self.points.kept.retain(|k| k.pos != old);
        }
        let pos = point.pos;
        self.add(point)?;
        self.stopped = self.holds(pos).then_some(pos);
        Ok(())
    }
}

fn shared(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_requests_follow_the_state_budget_across_turns() {
        let mut disabled = Line::new(0);
        assert_eq!(disabled.checkpoint_turn(Some(4096)), None);
        assert_eq!(disabled.take().checkpoint_turn(Some(4096)), None);
        assert_eq!(disabled.checkpoint_turn(Some(3584)), None);
        let mut enabled = Line::new(1 << 20);
        assert_eq!(enabled.take().checkpoint_turn(Some(3584)), Some(3584));
        assert_eq!(enabled.checkpoint_turn(Some(0)), Some(0));
        assert_eq!(enabled.checkpoint_turn(None), None);
        enabled.limit(0);
        assert_eq!(enabled.checkpoint_turn(Some(4096)), None);
        enabled.limit(1);
        assert_eq!(enabled.checkpoint_turn(Some(4096)), Some(4096));
    }

    #[test]
    fn a_prompt_continues_from_the_last_state_in_the_common_part() {
        let mut p = Points::new(100);
        for pos in [16, 32, 64] {
            p.add(pos, 10, pos);
        }
        assert_eq!(shared(&[1, 2, 3], &[1, 2, 4, 5]), 2);
        assert_eq!(p.find(63, |_| true), Some(&32));
        assert_eq!(p.find(64, |_| true), Some(&64));
        assert_eq!(p.find(64, |&p| p < 20), Some(&16));
        assert_eq!(p.find(15, |_| true), None);
    }

    #[test]
    fn the_least_recently_used_state_leaves_first() {
        let mut p = Points::new(30);
        let all = |p: &Points<usize>| p.kept.iter().map(|k| k.pos).collect::<Vec<_>>();
        for pos in [16, 32, 64] {
            p.add(pos, 10, pos);
        }
        p.find(16, |_| true);
        p.add(80, 10, 80);
        assert_eq!(all(&p), [16, 64, 80]);
        // Larger than everything, and behind a state that is already there.
        p.add(96, 31, 96);
        p.add(70, 10, 70);
        assert_eq!(all(&p), [16, 64, 80]);
        p.add(96, 25, 96);
        assert_eq!(all(&p), [96]);
        p = Points::new(100);
        p.most = 2;
        for pos in [16, 32, 64] {
            p.add(pos, 10, pos);
        }
        assert_eq!(all(&p), [32, 64]);
        let mut none = Points::new(0);
        none.add(16, 1, 16);
        assert!(all(&none).is_empty());
    }

    #[test]
    fn cancelled_prompts_keep_one_state_together() {
        let state = |pos| Point {
            pos,
            stages: vec![],
            draft: None,
        };
        let all = |l: &Line| l.states().map(|p| p.pos).collect::<Vec<_>>();
        let prompt: Vec<u32> = (0..100).collect();
        let mut line = Line::new(1000);
        line.rows = prompt[..16].to_vec().into();
        line.add(state(16)).unwrap();
        for pos in [32, 48, 64] {
            line.rows = prompt[..pos].to_vec().into();
            line.add_stopped(state(pos)).unwrap();
            assert_eq!(all(&line), [16, pos]);
        }
        // The same prompt again goes on there. Another end continues from the
        // last state in the common part, another beginning from none.
        assert_eq!(line.find(&prompt).unwrap().pos, 64);
        let mut other = prompt.clone();
        other[40] = 999;
        assert_eq!(line.find(&other).unwrap().pos, 16);
        assert_eq!(line.reach(&other, None), 16);
        other[0] = 999;
        assert!(line.find(&other).is_none());
        assert_eq!(line.reach(&other, None), 0);
        // A state behind the new prompt's first different row is gone. The next
        // cancel must not remove an ordinary state in its place.
        line.cut(16);
        line.rows = prompt[..24].to_vec().into();
        line.add_stopped(state(24)).unwrap();
        assert_eq!(all(&line), [16, 24]);
        assert!(line.add_stopped(state(30)).is_err());
        let mut off = Line::new(0);
        off.points.most = 0;
        off.rows = prompt[..16].to_vec().into();
        off.add_stopped(state(16)).unwrap();
        assert!(all(&off).is_empty());
    }

    #[test]
    fn a_taken_line_leaves_nothing() {
        let mut line = Line::new(50);
        line.rows = vec![1, 2, 3].into();
        let mut old = line.take();
        assert!(line.rows.is_empty() && line.points.limit == 50);
        old.cut(2);
        assert_eq!(*old.rows, [1, 2]);
        assert!(old.find(&[1, 2, 9]).is_none());
    }
}
