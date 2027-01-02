//! Texts that fit some patterns and not others. All patterns run side by side
//! in one deterministic automaton over characters.
use super::program::{complement, normal, Class, Expr, UNLIMITED};
use super::{pattern, Error};
use std::collections::HashMap;

const NODES: usize = 1 << 15;
const STATES: usize = 1 << 13;
/// For all automata of a schema, in steps of some nanoseconds.
pub(super) const WORK: usize = 1 << 22;

enum Node {
    Split(Vec<u32>),
    Chars(Class, u32),
    /// Goes on only at the beginning or at the end of the text.
    Edge(bool, u32),
    /// The end of the condition with this number.
    End(u32),
}
pub(super) struct Language {
    /// Where the characters of each state lead. Together they are all.
    pub next: Vec<Vec<(Class, u32)>>,
    /// Bit n: the text so far meets all conditions of pattern n. With limits
    /// for the length, the bit behind the patterns tells that it is within.
    pub fits: Vec<u32>,
}
fn large<T>() -> Result<T, Error> {
    Err(Error::Limit(
        "the patterns of the schema are too large together. Use one pattern or smaller lengths",
    ))
}
/// Any number of characters within these limits.
pub(super) fn any(min: u32, max: u32) -> Expr {
    Expr::Repeat(Box::new(Expr::Chars(complement(vec![]))), min, max)
}
/// Expressions that a text must fit, or must not, all together.
pub(super) type Conditions = Vec<(Expr, bool)>;
/// What a pattern of a schema fits. ^ and $ may stand everywhere in it.
pub(super) fn of(text: &str) -> Result<Conditions, Error> {
    pattern::conditions(text, &any(0, UNLIMITED))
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
        Expr::Edge(end) => add(nodes, Node::Edge(*end, next)),
        Expr::Token { .. } | Expr::Rule(_) | Expr::Members(_) => {
            Err(Error::Grammar("pattern: unsupported here".into()))
        }
    }
}

impl Language {
    pub(super) fn new(
        all: &[Conditions],
        length: (u32, u32),
        left: &mut usize,
    ) -> Result<Self, Error> {
        if all.len() > 31 {
            return large();
        }
        let (mut nodes, mut starts) = (vec![], vec![]);
        // For each pattern its conditions, and how they must turn out.
        let (mut parts, mut count) = (vec![], 0);
        for all in all {
            let (mut mask, mut wanted) = (0u64, 0u64);
            for (e, must) in all {
                if count == 64 {
                    return large();
                }
                let end = add(&mut nodes, Node::End(count))?;
                starts.push(build(&mut nodes, e, end)?);
                mask |= 1 << count;
                wanted |= (*must as u64) << count;
                count += 1;
            }
            parts.push((mask, wanted));
        }
        let begins = nodes.iter().any(|n| matches!(n, Node::Edge(false, _)));
        let mut work = *left;
        // What these lead to without a character. An end of the text that the
        // pattern wants stays there.
        let close = |mut open: Vec<u32>, first: bool, work: &mut usize| {
            let mut seen = vec![false; nodes.len()];
            let mut out = vec![];
            while let Some(n) = open.pop() {
                if std::mem::replace(&mut seen[n as usize], true) {
                    continue;
                }
                match &nodes[n as usize] {
                    Node::Split(to) => open.extend(to),
                    Node::Edge(false, to) if first => open.push(*to),
                    Node::Edge(false, _) => {}
                    _ => out.push(n),
                }
            }
            *work = work.saturating_sub(out.len() + nodes.len() / 8 + 1);
            out.sort_unstable();
            out
        };
        // The patterns that a text fits if it ends here.
        let ends = |mut open: Vec<u32>, first: bool| {
            let (mut seen, mut met) = (vec![], 0u64);
            while let Some(n) = open.pop() {
                match &nodes[n as usize] {
                    Node::End(i) => met |= 1 << i,
                    Node::Chars(..) => {}
                    Node::Edge(false, _) if !first => {}
                    _ if seen.contains(&n) => {}
                    Node::Split(to) => {
                        seen.push(n);
                        open.extend(to);
                    }
                    Node::Edge(_, to) => {
                        seen.push(n);
                        open.push(*to);
                    }
                }
            }
            let all = parts.iter().enumerate();
            all.fold(0, |out, (i, p)| out | ((met & p.0 == p.1) as u32) << i)
        };
        let mut me = Self {
            next: vec![],
            fits: vec![],
        };
        let start = close(starts, true, &mut work);
        // Characters so far, as far as they matter.
        let (min, max) = length;
        let most = if max == UNLIMITED { min } else { max + 1 };
        let mut known = HashMap::new();
        // With a ^ inside, nothing returns to the beginning.
        if !begins {
            known.insert((start.clone(), 0), 0u32);
        }
        let mut sets = vec![(start, 0)];
        while me.next.len() < sets.len() {
            let (set, count) = sets[me.next.len()].clone();
            let within = length != (0, UNLIMITED) && min <= count && count <= max;
            let count = most.min(count + 1);
            let (mut cuts, mut reads) = (vec![0, 0x11_0000], vec![]);
            for &n in &set {
                if let Node::Chars(c, to) = &nodes[n as usize] {
                    cuts.extend(c.iter().flat_map(|r| [r.0, r.1 + 1]));
                    reads.push((c, *to));
                }
            }
            let fits = ends(set, me.next.is_empty()) | (within as u32) << all.len();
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
                let to = match count <= max {
                    true => close(to, false, &mut work),
                    false => vec![],
                };
                if work == 0 || sets.len() > STATES {
                    return large();
                }
                let new = sets.len() as u32;
                let id = *known.entry((to, count)).or_insert_with_key(|k| {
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
