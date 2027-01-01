//! Texts that fit some patterns and not others. All patterns run side by side
//! in one deterministic automaton over characters.
use super::program::{complement, normal, Class, Expr, UNLIMITED};
use super::{pattern, Error};
use std::collections::HashMap;

const NODES: usize = 1 << 15;
const STATES: usize = 1 << 12;
/// For all automata of a schema, in steps of some nanoseconds.
pub(super) const WORK: usize = 1 << 22;

enum Node {
    Split(Vec<u32>),
    Chars(Class, u32),
    /// The end of the expression with this number.
    End(u32),
}
pub(super) struct Language {
    /// Where the characters of each state lead. Together they are all.
    pub next: Vec<Vec<(Class, u32)>>,
    /// Bit n: the text so far fits expression n.
    pub fits: Vec<u32>,
}
fn large<T>() -> Result<T, Error> {
    Err(Error::Limit(
        "the patterns of the schema are too large together",
    ))
}
/// Any number of characters within these limits.
pub(super) fn any(min: u32, max: u32) -> Expr {
    Expr::Repeat(Box::new(Expr::Chars(complement(vec![]))), min, max)
}
/// What a pattern of a schema fits, as an expression over characters.
pub(super) fn of(text: &str) -> Result<Expr, Error> {
    let chars = |c: &Class| Expr::Chars(c.clone());
    pattern::parse(text, (0, UNLIMITED), &chars, &any(0, UNLIMITED))
}

fn add(nodes: &mut Vec<Node>, n: Node) -> Result<u32, Error> {
    if nodes.len() >= NODES {
        return large();
    }
    nodes.push(n);
    Ok(nodes.len() as u32 - 1)
}
fn build(nodes: &mut Vec<Node>, e: &Expr, next: u32) -> Result<u32, Error> {
    match e {
        Expr::Empty => Ok(next),
        Expr::Chars(c) => add(nodes, Node::Chars(normal(c.clone()), next)),
        Expr::Text(t) => t.chars().rev().try_fold(next, |at, c| {
            add(nodes, Node::Chars(vec![(c as u32, c as u32)], at))
        }),
        Expr::Seq(all) => all.iter().rev().try_fold(next, |at, e| build(nodes, e, at)),
        Expr::Alt(all) => {
            let to = all.iter().map(|e| build(nodes, e, next));
            let to = to.collect::<Result<_, _>>()?;
            add(nodes, Node::Split(to))
        }
        Expr::Repeat(e, min, max) => {
            let mut at = next;
            if *max == UNLIMITED {
                at = add(nodes, Node::Split(vec![next]))?;
                let body = build(nodes, e, at)?;
                nodes[at as usize] = Node::Split(vec![next, body]);
            } else {
                for _ in *min..*max {
                    let body = build(nodes, e, at)?;
                    at = add(nodes, Node::Split(vec![next, body]))?;
                }
            }
            for _ in 0..*min {
                // Also counts rounds that add no node.
                add(nodes, Node::Split(vec![]))?;
                at = build(nodes, e, at)?;
            }
            Ok(at)
        }
        Expr::Token { .. } | Expr::Rule(_) | Expr::Members(_) => {
            Err(Error::Grammar("pattern: unsupported here".into()))
        }
    }
}

impl Language {
    pub(super) fn new(all: &[Expr], left: &mut usize) -> Result<Self, Error> {
        if all.len() > 32 {
            return large();
        }
        let (mut nodes, mut starts) = (vec![], vec![]);
        for (i, e) in all.iter().enumerate() {
            let end = add(&mut nodes, Node::End(i as u32))?;
            starts.push(build(&mut nodes, e, end)?);
        }
        let mut work = *left;
        // The reading nodes that these lead to.
        let close = |mut open: Vec<u32>, work: &mut usize| {
            let mut seen = vec![false; nodes.len()];
            let mut out = vec![];
            while let Some(n) = open.pop() {
                if std::mem::replace(&mut seen[n as usize], true) {
                    continue;
                }
                match &nodes[n as usize] {
                    Node::Split(to) => open.extend(to),
                    _ => out.push(n),
                }
            }
            *work = work.saturating_sub(out.len() + nodes.len() / 8 + 1);
            out.sort_unstable();
            out
        };
        let mut me = Self {
            next: vec![],
            fits: vec![],
        };
        let start = close(starts, &mut work);
        let mut known = HashMap::from([(start.clone(), 0u32)]);
        let mut sets = vec![start];
        while me.next.len() < sets.len() {
            let set = sets[me.next.len()].clone();
            let (mut fits, mut cuts, mut reads) = (0, vec![0, 0x11_0000], vec![]);
            for n in set {
                match &nodes[n as usize] {
                    Node::End(i) => fits |= 1 << i,
                    Node::Chars(c, to) => {
                        cuts.extend(c.iter().flat_map(|r| [r.0, r.1 + 1]));
                        reads.push((c, *to));
                    }
                    Node::Split(_) => {}
                }
            }
            cuts.sort_unstable();
            cuts.dedup();
            let mut next: Vec<(Class, u32)> = vec![];
            for part in cuts.windows(2) {
                work = work.saturating_sub(reads.len());
                let holds = |c: &Class| {
                    let i = c.partition_point(|r| r.1 < part[0]);
                    c.get(i).is_some_and(|r| r.0 <= part[0])
                };
                let to = reads.iter().filter(|r| holds(r.0)).map(|r| r.1).collect();
                let to = close(to, &mut work);
                if work == 0 || sets.len() > STATES {
                    return large();
                }
                let new = sets.len() as u32;
                let id = *known.entry(to).or_insert_with_key(|k| {
                    sets.push(k.clone());
                    new
                });
                let range = (part[0], part[1] - 1);
                match next.iter_mut().find(|n| n.1 == id) {
                    Some(n) => n.0.push(range),
                    None => next.push((vec![range], id)),
                }
            }
            for n in &mut next {
                n.0 = normal(std::mem::take(&mut n.0));
            }
            me.next.push(next);
            me.fits.push(fits);
        }
        *left = work;
        Ok(me)
    }
    /// What a whole text fits.
    pub(super) fn read(&self, text: &str) -> u32 {
        let mut at = 0;
        for c in text.chars().map(|c| c as u32) {
            let holds = |n: &&(Class, u32)| n.0.iter().any(|r| r.0 <= c && c <= r.1);
            at = self.next[at]
                .iter()
                .find(holds)
                .map_or(at, |n| n.1 as usize);
        }
        self.fits[at]
    }
    /// The states from which a wanted text can still be reached.
    pub(super) fn useful(&self, wanted: &dyn Fn(u32) -> bool) -> Vec<bool> {
        let mut back = vec![vec![]; self.next.len()];
        for (i, next) in self.next.iter().enumerate() {
            for n in next {
                back[n.1 as usize].push(i);
            }
        }
        let mut out = vec![false; self.next.len()];
        let all = 0..self.next.len();
        let mut open: Vec<usize> = all.filter(|&i| wanted(self.fits[i])).collect();
        while let Some(i) = open.pop() {
            if !std::mem::replace(&mut out[i], true) {
                open.extend(&back[i]);
            }
        }
        out
    }
}
