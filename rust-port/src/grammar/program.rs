//! Grammar expressions and the byte program they compile to. GBNF, patterns
//! and JSON schemas share both.
use super::Error;
use std::collections::HashMap;

pub(super) const MAX_NODES: usize = 262_144;
pub(super) const UNLIMITED: u32 = u32::MAX;
/// The end of the whole grammar.
pub(super) const ACCEPT: u32 = 0;

/// Inclusive ranges of code points, sorted, without overlaps.
pub(super) type Class = Vec<(u32, u32)>;

#[derive(Clone, Debug)]
pub(super) enum Expr {
    Empty,
    Chars(Class),
    Text(String),
    /// Ranges of token IDs.
    Token {
        ids: Class,
        not: bool,
    },
    Seq(Vec<Expr>),
    Alt(Vec<Expr>),
    /// At least, at most.
    Repeat(Box<Expr>, u32, u32),
    Rule(usize),
    /// The members of a JSON object, without its braces.
    Members(usize),
    /// The beginning or the end of the text. Only for `language`.
    Edge(bool),
}

/// Members of a JSON object. Every key at most once, in any order.
#[derive(Clone, Debug, Default)]
pub(super) struct Object {
    /// Key with its colon and value, and whether it must appear.
    pub members: Vec<(Expr, bool)>,
    /// Any other key with its value.
    pub other: Option<Expr>,
    /// What may stand around a comma.
    pub space: Option<Expr>,
    /// Keys only in the order of `members`.
    pub ordered: bool,
    /// Least and most of `members`.
    pub count: Option<(u32, u32)>,
}

#[derive(Debug, PartialEq, Eq, Hash, Clone)]
pub(super) enum Node {
    Accept,
    /// Byte ranges, sorted, each with the node after it.
    Bytes(Vec<(u8, u8, u32)>),
    Token {
        ids: Class,
        not: bool,
        next: u32,
    },
    Split(Vec<u32>),
    Call {
        start: u32,
        next: u32,
    },
    Return,
    Loop {
        body: u32,
        min: u32,
        max: u32,
        next: u32,
    },
    /// Choose the first key.
    Keys(u32),
    /// Choose another one. The object's frame is on top.
    Next(u32),
    /// A member has ended.
    Member(u32),
}

pub(super) struct Keys {
    pub starts: Vec<u32>,
    pub required: Vec<bool>,
    pub other: Option<u32>,
    /// Comma with its spacing, leads to `Next`.
    pub comma: u32,
    pub next: u32,
    /// The node that members return to.
    pub after: u32,
    pub ordered: bool,
    pub count: (u32, u32),
}

pub(super) struct Program {
    pub nodes: Vec<Node>,
    pub objects: Vec<Keys>,
    pub start: u32,
}

pub(super) fn normal(mut class: Class) -> Class {
    class.retain(|r| r.0 <= r.1);
    class.sort_unstable();
    let mut out: Class = vec![];
    for (a, b) in class {
        match out.last_mut() {
            Some(last) if a <= last.1.saturating_add(1) => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}
pub(super) fn complement(class: Class) -> Class {
    let mut out = vec![];
    let mut from = 0;
    for (a, b) in normal(class) {
        if a > from {
            out.push((from, a - 1));
        }
        from = b + 1;
    }
    if from <= 0x10ffff {
        out.push((from, 0x10ffff));
    }
    out
}
pub(super) fn intersect(a: &Class, b: &Class) -> Class {
    let mut out = vec![];
    for &(x, y) in a {
        for &(v, w) in b {
            if x.max(v) <= y.min(w) {
                out.push((x.max(v), y.min(w)));
            }
        }
    }
    normal(out)
}

/// Rules and objects, named by their index.
#[derive(Default)]
pub(super) struct Source {
    pub rules: Vec<Expr>,
    pub objects: Vec<Object>,
}

struct Compiler<'a> {
    source: &'a Source,
    nodes: Vec<Node>,
    same: HashMap<Node, u32>,
    objects: Vec<Option<Keys>>,
    rules: Vec<u32>,
    empty: Vec<bool>,
    ends: Vec<bool>,
}

impl Compiler<'_> {
    fn place(&mut self, node: Node) -> Result<u32, Error> {
        if self.nodes.len() >= MAX_NODES {
            return Err(Error::Limit("the grammar is too large"));
        }
        self.nodes.push(node);
        Ok(self.nodes.len() as u32 - 1)
    }
    fn add(&mut self, node: Node) -> Result<u32, Error> {
        if let Some(&at) = self.same.get(&node) {
            return Ok(at);
        }
        let at = self.place(node.clone())?;
        self.same.insert(node, at);
        Ok(at)
    }
    /// UTF-8 for a class. `more` continuation bytes follow, and `base` holds
    /// the bits read so far.
    fn tail(&mut self, class: &Class, base: u32, more: u32, next: u32) -> Result<u32, Error> {
        if more == 0 {
            return Ok(next);
        }
        let size = 1 << (6 * (more - 1));
        let (first, last) = (base, base + 64 * size - 1);
        let inside: Class = intersect(class, &vec![(first, last)]);
        if inside == [(first, last)] && base != 0 {
            // A whole block looks the same everywhere.
            let deeper = self.tail(&vec![(0, u32::MAX)], 1 << 30, more - 1, next)?;
            return self.add(Node::Bytes(vec![(0x80, 0xbf, deeper)]));
        }
        let mut edges = vec![];
        for i in 0..64 {
            let (a, b) = (base + i * size, base + (i + 1) * size - 1);
            if inside.iter().any(|r| r.0 <= b && r.1 >= a) {
                let to = self.tail(&inside, a, more - 1, next)?;
                push(&mut edges, 0x80 + i as u8, to);
            }
        }
        self.add(Node::Bytes(edges))
    }
    fn chars(&mut self, class: &Class, next: u32) -> Result<u32, Error> {
        // No zero byte and no halves of a UTF-16 pair.
        let class = intersect(
            &normal(class.clone()),
            &vec![(1, 0xd7ff), (0xe000, 0x10ffff)],
        );
        let mut edges = vec![];
        for b in 1..0x80u8 {
            if class.iter().any(|r| r.0 <= b as u32 && r.1 >= b as u32) {
                push(&mut edges, b, next);
            }
        }
        for (more, first, last, low) in [
            (1, 0xc2u8, 0xdfu8, 0x80u32),
            (2, 0xe0, 0xef, 0x800),
            (3, 0xf0, 0xf4, 0x10000),
        ] {
            let size = 1u32 << (6 * more);
            let lead: Class = intersect(&class, &vec![(low, 0x10ffff)]);
            for b in first..=last {
                let base = (b as u32 & (0x3f >> more)) * size;
                let here = intersect(&lead, &vec![(base, base + size - 1)]);
                if !here.is_empty() {
                    let to = self.tail(&here, base, more, next)?;
                    push(&mut edges, b, to);
                }
            }
        }
        self.add(Node::Bytes(edges))
    }
    fn expr(&mut self, e: &Expr, next: u32) -> Result<u32, Error> {
        Ok(match e {
            Expr::Empty => next,
            Expr::Chars(c) => self.chars(c, next)?,
            Expr::Text(t) => {
                let mut at = next;
                for &b in t.as_bytes().iter().rev() {
                    at = self.add(Node::Bytes(vec![(b, b, at)]))?;
                }
                at
            }
            Expr::Token { ids, not } => {
                let ids = ids.clone();
                self.add(Node::Token {
                    ids,
                    not: *not,
                    next,
                })?
            }
            Expr::Seq(all) => {
                let mut at = next;
                for e in all.iter().rev() {
                    at = self.expr(e, at)?;
                }
                at
            }
            Expr::Alt(all) => {
                let mut to = vec![];
                for e in all {
                    // Never start what can't be finished.
                    if !finite(e, self.source, &self.ends) {
                        continue;
                    }
                    let at = self.expr(e, next)?;
                    if !to.contains(&at) {
                        to.push(at);
                    }
                }
                match to[..] {
                    [one] => one,
                    _ => self.add(Node::Split(to))?,
                }
            }
            Expr::Repeat(_, _, 0) => next,
            Expr::Repeat(e, 0, _) if !finite(e, self.source, &self.ends) => next,
            Expr::Repeat(e, 0, 1) => {
                let at = self.expr(e, next)?;
                self.add(Node::Split(vec![at, next]))?
            }
            Expr::Repeat(e, 1, 1) => self.expr(e, next)?,
            Expr::Repeat(e, min, max) => {
                let end = self.add(Node::Return)?;
                let body = self.expr(e, end)?;
                // A round that reads nothing changes nothing.
                let min = if nullable(e, self.source, &self.empty) {
                    0
                } else {
                    *min
                };
                self.add(Node::Loop {
                    body,
                    min,
                    max: *max,
                    next,
                })?
            }
            Expr::Edge(_) => return Err(Error::Grammar("pattern: unsupported here".into())),
            &Expr::Rule(r) => {
                let start = self.rules[r];
                if self.nodes[next as usize] == Node::Return {
                    start
                } else {
                    self.add(Node::Call { start, next })?
                }
            }
            &Expr::Members(o) => {
                let object = &self.source.objects[o];
                let index = self.objects.len() as u32;
                self.objects.push(None);
                let after = self.place(Node::Member(index))?;
                let keys = self.place(Node::Keys(index))?;
                let another = self.place(Node::Next(index))?;
                let end = self.add(Node::Return)?;
                let mut starts = vec![];
                let mut required = vec![];
                for (e, must) in &object.members {
                    if finite(e, self.source, &self.ends) {
                        starts.push(self.expr(e, end)?);
                        required.push(*must);
                    }
                }
                let other = object
                    .other
                    .as_ref()
                    .filter(|e| finite(e, self.source, &self.ends));
                let other = other.map(|e| self.expr(e, end)).transpose()?;
                let space = object.space.clone().unwrap_or(Expr::Empty);
                let comma = Expr::Seq(vec![space.clone(), Expr::Text(",".into()), space]);
                let comma = self.expr(&comma, another)?;
                self.objects[index as usize] = Some(Keys {
                    starts,
                    required,
                    other,
                    comma,
                    next,
                    after,
                    ordered: object.ordered,
                    count: object.count.unwrap_or((0, UNLIMITED)),
                });
                keys
            }
        })
    }
}
fn push(edges: &mut Vec<(u8, u8, u32)>, b: u8, to: u32) {
    match edges.last_mut() {
        Some(e) if e.1 + 1 == b && e.2 == to => e.1 = b,
        _ => edges.push((b, b, to)),
    }
}

fn nullable(e: &Expr, source: &Source, empty: &[bool]) -> bool {
    match e {
        Expr::Empty => true,
        Expr::Text(t) => t.is_empty(),
        Expr::Chars(_) | Expr::Token { .. } | Expr::Edge(_) => false,
        Expr::Seq(all) => all.iter().all(|e| nullable(e, source, empty)),
        Expr::Alt(all) => all.iter().any(|e| nullable(e, source, empty)),
        Expr::Repeat(e, min, max) => *min == 0 || *max == 0 || nullable(e, source, empty),
        Expr::Rule(r) => empty[*r],
        Expr::Members(o) => {
            source.objects[*o].count.is_none_or(|c| c.0 == 0)
                && source.objects[*o].members.iter().all(|m| !m.1)
        }
    }
}
/// Whether some text completes this.
fn finite(e: &Expr, source: &Source, ends: &[bool]) -> bool {
    match e {
        Expr::Chars(c) => !c.is_empty(),
        Expr::Seq(all) => all.iter().all(|e| finite(e, source, ends)),
        Expr::Alt(all) => all.iter().any(|e| finite(e, source, ends)),
        Expr::Repeat(e, min, _) => *min == 0 || finite(e, source, ends),
        Expr::Rule(r) => ends[*r],
        Expr::Members(o) => {
            let o = &source.objects[*o];
            let (min, max) = o.count.unwrap_or((0, UNLIMITED));
            let can = o
                .members
                .iter()
                .filter(|m| finite(&m.0, source, ends))
                .count() as u64;
            let must = o.members.iter().filter(|m| m.1).count() as u64;
            can >= min as u64
                && must <= max as u64
                && o.members.iter().all(|m| !m.1 || finite(&m.0, source, ends))
        }
        _ => true,
    }
}
/// Mark the rules for which `test` holds, until nothing changes.
fn settle(source: &Source, test: impl Fn(&Expr, &[bool]) -> bool) -> Vec<bool> {
    let mut marks = vec![false; source.rules.len()];
    loop {
        let before = marks.clone();
        // Backwards, because rules usually refer to later ones.
        for (i, e) in source.rules.iter().enumerate().rev() {
            marks[i] = marks[i] || test(e, &marks);
        }
        if marks == before {
            return marks;
        }
    }
}
/// Rules that can come first, before any byte.
fn first(e: &Expr, source: &Source, empty: &[bool], out: &mut Vec<usize>) {
    match e {
        Expr::Seq(all) => {
            for e in all {
                first(e, source, empty, out);
                if !nullable(e, source, empty) {
                    break;
                }
            }
        }
        Expr::Alt(all) => all.iter().for_each(|e| first(e, source, empty, out)),
        Expr::Repeat(_, _, 0) => {}
        Expr::Repeat(e, ..) => first(e, source, empty, out),
        Expr::Rule(r) => out.push(*r),
        // A key starts with its quote.
        _ => {}
    }
}

/// Everything that an expression refers to.
fn refers(e: &Expr, source: &Source, out: &mut Vec<usize>) {
    match e {
        Expr::Seq(all) | Expr::Alt(all) => all.iter().for_each(|e| refers(e, source, out)),
        Expr::Repeat(e, ..) => refers(e, source, out),
        Expr::Rule(r) => out.push(*r),
        Expr::Members(o) => {
            let o = &source.objects[*o];
            let all = o
                .members
                .iter()
                .map(|m| &m.0)
                .chain(&o.other)
                .chain(&o.space);
            all.for_each(|e| refers(e, source, out));
        }
        _ => {}
    }
}
/// Whether some rule has no complete text.
#[cfg(test)]
pub(super) fn hopeless(source: &Source) -> bool {
    settle(source, |e, marks| finite(e, source, marks)).contains(&false)
}

pub(super) fn compile(source: &Source, root: usize) -> Result<Program, Error> {
    let n = source.rules.len();
    let empty = settle(source, |e, marks| nullable(e, source, marks));
    let ends = settle(source, |e, marks| finite(e, source, marks));
    if !ends[root] {
        return Err(Error::Grammar("nothing can satisfy the grammar".into()));
    }
    let mut used = vec![false; n];
    let mut open = vec![root];
    while let Some(i) = open.pop() {
        if !std::mem::replace(&mut used[i], true) {
            refers(&source.rules[i], source, &mut open);
        }
    }
    // A rule that reaches itself without reading would never end.
    let edges: Vec<Vec<usize>> = source
        .rules
        .iter()
        .map(|e| {
            let mut out = vec![];
            first(e, source, &empty, &mut out);
            out.sort_unstable();
            out.dedup();
            out
        })
        .collect();
    let mut state = vec![0u8; n];
    for i in 0..n {
        if state[i] != 0 || !used[i] {
            continue;
        }
        state[i] = 1;
        let mut path = vec![(i, 0)];
        while let Some((r, at)) = path.last_mut() {
            if let Some(&to) = edges[*r].get(*at) {
                *at += 1;
                match state[to] {
                    0 => {
                        state[to] = 1;
                        path.push((to, 0));
                    }
                    1 => return Err(Error::Grammar("left recursion is not supported".into())),
                    _ => {}
                }
            } else {
                state[*r] = 2;
                path.pop();
            }
        }
    }
    let mut c = Compiler {
        source,
        nodes: vec![Node::Accept],
        same: HashMap::new(),
        objects: vec![],
        rules: vec![],
        empty,
        ends,
    };
    // Reserve the start of every rule first, so that rules can refer to each other.
    for _ in 0..n {
        let at = c.place(Node::Split(vec![]))?;
        c.rules.push(at);
    }
    let end = c.add(Node::Return)?;
    for (i, e) in source.rules.iter().enumerate() {
        let at = c.expr(e, end)?;
        c.nodes[c.rules[i] as usize] = Node::Split(vec![at]);
    }
    let start = c.rules[root];
    Ok(Program {
        nodes: c.nodes,
        objects: c.objects.into_iter().flatten().collect(),
        start,
    })
}
