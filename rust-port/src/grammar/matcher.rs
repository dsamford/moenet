//! Runs a program over bytes. A state is a node and a numbered stack frame.
//! Frames and sets of states are only ever added, so a guess is undone by
//! going back to an older number. llguidance and XGrammar keep their states
//! in similar ways. This is our own code.
use super::program::{Keys, Node, Program, ACCEPT, UNLIMITED};
use super::Error;
use std::collections::HashMap;
use std::sync::Arc;

pub(super) const MAX_LIVE: usize = 1024;
/// Steps for one position and for a whole answer. About 10 ns each. An answer
/// gets more with each token, so its length alone never uses them up.
pub(super) const POSITION_WORK: u64 = 2_000_000;
pub(super) const ANSWER_WORK: u64 = 200_000_000;
pub(super) const TOKEN_WORK: u64 = 2_000;
/// Start again with the live states once this many sets or frames exist.
const KEEP: usize = 1 << 18;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Frame {
    /// The node to go on with: a Loop, a Member or an ordinary one.
    back: u32,
    parent: u32,
    /// Rounds of a Loop, the number of a set of keys, or CALL.
    record: u32,
}
type Live = Box<[(u32, u32)]>;
const CALL: u32 = u32::MAX;
const ROOT: u32 = 0;
/// The set without any state.
pub(super) const DEAD: u32 = 0;

#[derive(Clone)]
pub(super) struct Matcher {
    program: Arc<Program>,
    frames: Vec<Frame>,
    frame_ids: HashMap<Frame, u32>,
    seen: Vec<Box<[u64]>>,
    seen_ids: HashMap<Box<[u64]>, u32>,
    sets: Vec<Live>,
    set_ids: HashMap<Live, u32>,
    steps: HashMap<(u32, u8), u32>,
    tokens: HashMap<(u32, u32), u32>,
    /// Steps left for this position.
    pub left: u64,
}

impl Matcher {
    pub(super) fn new(program: Arc<Program>) -> Result<(Self, u32), Error> {
        let mut m = Self {
            program,
            frames: vec![],
            frame_ids: HashMap::new(),
            seen: vec![],
            seen_ids: HashMap::new(),
            sets: vec![],
            set_ids: HashMap::new(),
            steps: HashMap::new(),
            tokens: HashMap::new(),
            left: POSITION_WORK,
        };
        m.clear();
        let start = m.program.start;
        let set = m.close(vec![(start, ROOT, 0)])?;
        Ok((m, set))
    }
    fn clear(&mut self) {
        self.frames.clear();
        self.frame_ids.clear();
        self.sets.clear();
        self.set_ids.clear();
        self.steps.clear();
        self.tokens.clear();
        self.frame(Frame {
            back: ACCEPT,
            parent: 0,
            record: 0,
        });
        self.set(Box::new([]));
    }
    fn frame(&mut self, f: Frame) -> u32 {
        *self.frame_ids.entry(f).or_insert_with(|| {
            self.frames.push(f);
            self.frames.len() as u32 - 1
        })
    }
    fn set(&mut self, live: Live) -> u32 {
        if let Some(&id) = self.set_ids.get(&live) {
            return id;
        }
        self.sets.push(live.clone());
        let id = self.sets.len() as u32 - 1;
        self.set_ids.insert(live, id);
        id
    }
    fn keys(&mut self, seen: Box<[u64]>) -> u32 {
        if let Some(&id) = self.seen_ids.get(&seen) {
            return id;
        }
        self.seen.push(seen.clone());
        let id = self.seen.len() as u32 - 1;
        self.seen_ids.insert(seen, id);
        id
    }
    /// Forget everything except this set. Its number changes, so no guess may
    /// be open.
    pub(super) fn tidy(&mut self, set: u32) -> u32 {
        if self.sets.len() < KEEP && self.frames.len() < KEEP && self.steps.len() < 4 * KEEP {
            return set;
        }
        self.compact(set)
    }
    pub(super) fn compact(&mut self, set: u32) -> u32 {
        let live = self.sets[set as usize].clone();
        let old = std::mem::take(&mut self.frames);
        self.clear();
        let mut moved = HashMap::from([(ROOT, ROOT)]);
        let mut fresh = Vec::with_capacity(live.len());
        for &(node, frame) in live.iter() {
            let mut path = vec![];
            let mut at = frame;
            while !moved.contains_key(&at) {
                path.push(at);
                at = old[at as usize].parent;
            }
            for at in path.into_iter().rev() {
                let f = old[at as usize];
                let id = self.frame(Frame {
                    parent: moved[&f.parent],
                    ..f
                });
                moved.insert(at, id);
            }
            fresh.push((node, moved[&frame]));
        }
        fresh.sort_unstable();
        self.set(fresh.into())
    }
    fn spend(&mut self, n: u64) -> Result<(), Error> {
        self.left = self.left.checked_sub(n).ok_or(Error::Limit(super::WORK))?;
        Ok(())
    }

    /// Follow everything that reads no byte. The third number counts the
    /// frames on top of the stack that are newer than the last byte. Leaving
    /// a loop round that has read nothing leads nowhere new.
    fn close(&mut self, mut todo: Vec<(u32, u32, u32)>) -> Result<u32, Error> {
        let program = self.program.clone();
        let mut done = std::collections::HashSet::new();
        let mut live = vec![];
        while let Some(item @ (node, frame, new)) = todo.pop() {
            self.spend(1)?;
            if !done.insert(item) {
                continue;
            }
            if done.len() > 64 * MAX_LIVE {
                return Err(Error::Limit(super::AMBIGUOUS));
            }
            match &program.nodes[node as usize] {
                Node::Accept | Node::Bytes(_) | Node::Token { .. } => live.push((node, frame)),
                Node::Split(to) => todo.extend(to.iter().rev().map(|&t| (t, frame, new))),
                &Node::Call { start, next } => {
                    let f = self.frame(Frame {
                        back: next,
                        parent: frame,
                        record: CALL,
                    });
                    todo.push((start, f, new + 1));
                }
                &Node::Loop {
                    body, min, next, ..
                } => {
                    // Entered from outside. Later rounds come from Return.
                    let f = self.frame(Frame {
                        back: node,
                        parent: frame,
                        record: 0,
                    });
                    if min == 0 {
                        todo.push((next, frame, new));
                    }
                    todo.push((body, f, new + 1));
                }
                Node::Return => {
                    let f = self.frames[frame as usize];
                    if frame == ROOT {
                        todo.push((ACCEPT, ROOT, 0));
                        continue;
                    }
                    match program.nodes[f.back as usize] {
                        _ if f.record == CALL => {
                            todo.push((f.back, f.parent, new.saturating_sub(1)))
                        }
                        Node::Loop {
                            body,
                            min,
                            max,
                            next,
                        } => {
                            if new > 0 {
                                continue;
                            }
                            // Without an upper limit only the lower one counts.
                            let n = f.record + 1;
                            let n = if max == UNLIMITED { n.min(min) } else { n };
                            if n >= min {
                                todo.push((next, f.parent, 0));
                            }
                            if n < max {
                                let again = self.frame(Frame { record: n, ..f });
                                todo.push((body, again, 1));
                            }
                        }
                        Node::Member(_) => todo.push((f.back, frame, new)),
                        _ => unreachable!(),
                    }
                }
                &Node::Keys(o) | &Node::Next(o) => {
                    let object = &program.objects[o as usize];
                    let first = matches!(program.nodes[node as usize], Node::Keys(_));
                    let (seen, parent, new) = if first {
                        (vec![0; object.starts.len().div_ceil(64)].into(), frame, new)
                    } else {
                        let top = self.frames[frame as usize];
                        (
                            self.seen[top.record as usize].clone(),
                            top.parent,
                            new.saturating_sub(1),
                        )
                    };
                    self.spend(1 + object.starts.len() as u64 / 8)?;
                    if first && object.count.0 == 0 && !object.required.contains(&true) {
                        todo.push((object.next, frame, new));
                    }
                    if object.count.1 == 0 {
                        continue;
                    }
                    let mut starts = vec![];
                    for i in allowed(object, &seen) {
                        let mut with = seen.clone();
                        with[i / 64] |= 1 << (i % 64);
                        starts.push((object.starts[i], self.keys(with)));
                    }
                    if let Some(other) = object.other {
                        starts.push((other, self.keys(seen)));
                    }
                    for (start, record) in starts {
                        let f = self.frame(Frame {
                            back: object.after,
                            parent,
                            record,
                        });
                        todo.push((start, f, new + 1));
                    }
                }
                &Node::Member(o) => {
                    let object = &program.objects[o as usize];
                    let f = self.frames[frame as usize];
                    let seen = self.seen[f.record as usize].clone();
                    let n = seen.iter().map(|w| w.count_ones()).sum::<u32>();
                    if n >= object.count.0
                        && object
                            .required
                            .iter()
                            .enumerate()
                            .all(|(i, r)| !r || has(&seen, i))
                    {
                        todo.push((object.next, f.parent, new.saturating_sub(1)));
                    }
                    if n < object.count.1
                        && (object.other.is_some() || allowed(object, &seen).next().is_some())
                    {
                        todo.push((object.comma, frame, new));
                    }
                }
            }
        }
        live.sort_unstable();
        live.dedup();
        if live.len() > MAX_LIVE {
            return Err(Error::Limit(super::AMBIGUOUS));
        }
        Ok(self.set(live.into()))
    }
    pub(super) fn step(&mut self, set: u32, byte: u8) -> Result<u32, Error> {
        if set == DEAD {
            return Ok(DEAD);
        }
        if let Some(&to) = self.steps.get(&(set, byte)) {
            self.spend(1)?;
            return Ok(to);
        }
        let program = self.program.clone();
        let mut todo = vec![];
        for &(node, frame) in &self.sets[set as usize] {
            if let Node::Bytes(edges) = &program.nodes[node as usize] {
                let at = edges.partition_point(|e| e.1 < byte);
                if let Some(e) = edges.get(at).filter(|e| e.0 <= byte) {
                    todo.push((e.2, frame, 0));
                }
            }
        }
        self.spend(1 + self.sets[set as usize].len() as u64)?;
        let to = self.close(todo)?;
        self.steps.insert((set, byte), to);
        Ok(to)
    }
    /// The states after a token the grammar names. "Any token but these" does
    /// not name a control token.
    fn named(&mut self, set: u32, token: u32, control: bool) -> Result<u32, Error> {
        let program = self.program.clone();
        let mut todo = vec![];
        for &(node, frame) in &self.sets[set as usize] {
            if let Node::Token { ids, not, next } = &program.nodes[node as usize] {
                let inside = ids.iter().any(|r| r.0 <= token && token <= r.1);
                if inside != *not && !(*not && control) {
                    todo.push((*next, frame, 0));
                }
            }
        }
        if todo.is_empty() {
            return Ok(DEAD);
        }
        self.close(todo)
    }
    /// The states after one token, DEAD if it does not fit. `text` is None for
    /// a control token.
    pub(super) fn token(
        &mut self,
        set: u32,
        token: u32,
        text: Option<&[u8]>,
    ) -> Result<u32, Error> {
        if let Some(&to) = self.tokens.get(&(set, token)) {
            self.spend(1)?;
            return Ok(to);
        }
        let named = self.named(set, token, text.is_none())?;
        let mut spelled = DEAD;
        if let Some(text) = text.filter(|t| !t.is_empty()) {
            spelled = set;
            for &b in text {
                spelled = self.step(spelled, b)?;
                if spelled == DEAD {
                    break;
                }
            }
        }
        let to = match (named, spelled) {
            (to, DEAD) | (DEAD, to) => to,
            (a, b) => {
                let mut live = [&*self.sets[a as usize], &*self.sets[b as usize]].concat();
                live.sort_unstable();
                live.dedup();
                self.set(live.into())
            }
        };
        self.tokens.insert((set, token), to);
        Ok(to)
    }
    /// The bytes that fit, None if the text may end here or a token named by
    /// the grammar may come.
    pub(super) fn next(&self, set: u32) -> Option<[bool; 256]> {
        let mut out = [false; 256];
        for &(node, _) in &self.sets[set as usize] {
            let Node::Bytes(edges) = &self.program.nodes[node as usize] else {
                return None;
            };
            for e in edges {
                out[e.0 as usize..=e.1 as usize].fill(true);
            }
        }
        Some(out)
    }
    /// The token that the grammar names here, if nothing else fits.
    pub(super) fn control(&self, set: u32) -> Option<u32> {
        let mut all = self.sets[set as usize].iter().map(|s| s.0);
        let node = all.next().filter(|&n| all.all(|o| o == n))?;
        match &self.program.nodes[node as usize] {
            Node::Token {
                ids, not: false, ..
            } => match ids[..] {
                [(a, b)] if a == b => Some(a),
                _ => None,
            },
            _ => None,
        }
    }
    /// Inside the name of a key: the byte of the one that comes next in the
    /// order of the schema, after the keys that the object already has.
    pub(super) fn key(&self, set: u32) -> Option<u8> {
        let mut all = vec![];
        for &(node, mut frame) in &self.sets[set as usize] {
            let seen = loop {
                let f = self.frames[frame as usize];
                if frame == ROOT {
                    return None;
                }
                let back = &self.program.nodes[f.back as usize];
                if f.record != CALL && matches!(back, Node::Member(_)) {
                    break &self.seen[f.record as usize];
                }
                frame = f.parent;
            };
            all.push((node, seen));
        }
        let (_, one) = all.first()?;
        let same = all.iter().all(|a| a.1.len() == one.len());
        let before: Vec<u64> = (0..one.len())
            .map(|i| {
                all.iter()
                    .fold(u64::MAX, |x, a| x & a.1.get(i).unwrap_or(&0))
            })
            .collect();
        let bits = |w: &[u64]| {
            let w = w.to_vec();
            (0..w.len() * 64).filter(move |&i| has(&w, i))
        };
        let last = bits(&before).next_back();
        let rank = |seen: &[u64]| {
            let new = bits(seen).find(|&i| !has(&before, i))?;
            Some((last.is_some_and(|l| new < l), new))
        };
        let best = all.iter().filter_map(|a| Some((rank(a.1)?, a.0))).min()?;
        match &self.program.nodes[best.1 as usize] {
            Node::Bytes(edges) if same => match edges[..] {
                [(a, b, _)] if a == b => Some(a),
                _ => None,
            },
            _ => None,
        }
    }
    pub(super) fn ends(&self, set: u32) -> bool {
        self.sets[set as usize].first() == Some(&(ACCEPT, ROOT))
    }
    /// Nothing but the end can follow.
    pub(super) fn only_ends(&self, set: u32) -> bool {
        *self.sets[set as usize] == [(ACCEPT, ROOT)]
    }
    pub(super) fn live(&self, set: u32) -> usize {
        self.sets[set as usize].len()
    }
}

fn has(seen: &[u64], i: usize) -> bool {
    seen[i / 64] >> (i % 64) & 1 == 1
}
/// Keys that may come next without making the rest impossible.
fn allowed<'a>(object: &'a Keys, seen: &[u64]) -> impl Iterator<Item = usize> + 'a {
    let seen: Box<[u64]> = seen.into();
    let n = object.starts.len();
    let taken = seen.iter().map(|w| w.count_ones()).sum::<u32>();
    let missing = (0..n)
        .filter(|&i| object.required[i] && !has(&seen, i))
        .count() as u32;
    let full = object.count.1.saturating_sub(taken) <= missing;
    // In a fixed order: after the last one, up to the next required one.
    let (mut from, mut to) = (0, n);
    if object.ordered {
        from = (0..n).rev().find(|&i| has(&seen, i)).map_or(0, |i| i + 1);
        to = (from..n).find(|&i| object.required[i]).map_or(n, |i| i + 1);
        let need = object.count.0.saturating_sub(taken) as usize;
        to = to.min((n + 1).saturating_sub(need).min(n));
    }
    (from..to).filter(move |&i| !has(&seen, i) && (!full || object.required[i]))
}
