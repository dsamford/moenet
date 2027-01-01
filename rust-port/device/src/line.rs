//! The one sequence of tokens whose attention rows are on the cards, and the
//! saved states along it. A second sequence overwrites the first from the
//! row where they differ, so states behind that row are dropped. Several
//! sequences at a time would need one `Line` and one range of rows each.
use super::super::{checkpoint, draft::speculate};
use moenet_reference::Result;

/// Everything besides the attention rows to continue at `pos`.
pub(super) struct Point {
    pub(super) pos: usize,
    pub(super) stages: Vec<checkpoint::Saved>,
    pub(super) draft: Option<speculate::Saved>,
}
impl Point {
    fn bytes(&self) -> usize {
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
    clock: u64,
}
impl<P> Points<P> {
    fn new(limit: usize) -> Self {
        Self {
            kept: vec![],
            limit,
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
        if bytes > self.limit || self.kept.last().is_some_and(|k| k.pos >= pos) {
            return;
        }
        while self.kept.iter().map(|k| k.bytes).sum::<usize>() > self.limit - bytes {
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

pub(super) struct Line {
    /// Tokens of the finished rows, and of no others.
    pub(super) rows: Vec<u32>,
    points: Points<Point>,
}
impl Line {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            rows: vec![],
            points: Points::new(limit),
        }
    }
    /// Leaves an empty line, so that a failure leaves nothing to reuse.
    pub(super) fn take(&mut self) -> Self {
        let empty = Self::new(self.points.limit);
        std::mem::replace(self, empty)
    }
    /// The best state to read `prompt` from. At least one row is left.
    pub(super) fn find(&mut self, prompt: &[u32]) -> Option<&Point> {
        let most = shared(&self.rows, prompt).min(prompt.len() - 1);
        self.points.find(most, |p| p.covers(prompt.len()))
    }
    /// Rows from `pos` on are about to be overwritten.
    pub(super) fn cut(&mut self, pos: usize) {
        self.rows.truncate(pos);
        self.points.kept.retain(|k| k.pos <= pos);
    }
    pub(super) fn holds(&self, pos: usize) -> bool {
        self.points.kept.iter().any(|k| k.pos == pos)
    }
    pub(super) fn add(&mut self, point: Point) -> Result<()> {
        if point.pos != self.rows.len() {
            return Err("saved state is not at the end of the finished rows".into());
        }
        self.points.add(point.pos, point.bytes(), point);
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
        let mut none = Points::new(0);
        none.add(16, 1, 16);
        assert!(all(&none).is_empty());
    }

    #[test]
    fn a_taken_line_leaves_nothing() {
        let mut line = Line::new(50);
        line.rows = vec![1, 2, 3];
        let mut old = line.take();
        assert!(line.rows.is_empty() && line.points.limit == 50);
        old.cut(2);
        assert_eq!(old.rows, [1, 2]);
        assert!(old.find(&[1, 2, 9]).is_none());
    }
}
