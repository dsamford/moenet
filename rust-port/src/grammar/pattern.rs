//! Regular expressions as JSON Schema uses them, as a grammar. They read each
//! byte once. `conditions` is for the automaton of `language`, which can also
//! do ^ and $ inside a pattern, and a lookahead at its beginning.
use super::program::{complement, normal, Class, Expr, UNLIMITED};
use super::Error;

const DEPTH: usize = 64;
const ROUNDS: u32 = 1 << 20;

enum Part {
    Chars(Class),
    Group(Vec<Vec<Part>>),
    Repeat(Box<Part>, u32, u32),
    Start,
    End,
    /// What must follow here, or must not.
    Ahead(bool, Vec<Vec<Part>>),
}

struct Parser<'a> {
    text: std::iter::Peekable<std::str::Chars<'a>>,
}
fn fail<T>(what: &str) -> Result<T, Error> {
    Err(Error::Grammar(format!("pattern: {what}")))
}
fn class(set: &[(char, char)]) -> Class {
    normal(set.iter().map(|r| (r.0 as u32, r.1 as u32)).collect())
}
fn shorthand(c: char) -> Option<Class> {
    let found = match c.to_ascii_lowercase() {
        'd' => class(&[('0', '9')]),
        'w' => class(&[('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')]),
        's' => class(&[
            ('\t', '\r'),
            (' ', ' '),
            ('\u{a0}', '\u{a0}'),
            ('\u{1680}', '\u{1680}'),
            ('\u{2000}', '\u{200a}'),
            ('\u{2028}', '\u{2029}'),
            ('\u{202f}', '\u{202f}'),
            ('\u{205f}', '\u{205f}'),
            ('\u{3000}', '\u{3000}'),
            ('\u{feff}', '\u{feff}'),
        ]),
        _ => return None,
    };
    Some(if c.is_ascii_uppercase() {
        complement(found)
    } else {
        found
    })
}

impl Parser<'_> {
    fn eat(&mut self, c: char) -> bool {
        self.text.next_if_eq(&c).is_some()
    }
    fn alternatives(&mut self, depth: usize) -> Result<Vec<Vec<Part>>, Error> {
        if depth > DEPTH {
            return fail("too many nested groups");
        }
        let mut all = vec![self.sequence(depth)?];
        while self.eat('|') {
            all.push(self.sequence(depth)?);
        }
        Ok(all)
    }
    fn sequence(&mut self, depth: usize) -> Result<Vec<Part>, Error> {
        let mut out = vec![];
        while let Some(&c) = self.text.peek() {
            if matches!(c, '|' | ')') {
                break;
            }
            self.text.next();
            let part = match c {
                '^' => {
                    out.push(Part::Start);
                    continue;
                }
                '$' => {
                    out.push(Part::End);
                    continue;
                }
                '.' => Part::Chars(complement(class(&[
                    ('\n', '\n'),
                    ('\r', '\r'),
                    ('\u{2028}', '\u{2029}'),
                ]))),
                '(' => {
                    if self.eat('?') {
                        match self.text.next() {
                            Some(':') => {}
                            Some(c @ ('=' | '!')) => {
                                let all = self.alternatives(depth + 1)?;
                                if !self.eat(')') {
                                    return fail("missing )");
                                }
                                out.push(Part::Ahead(c == '=', all));
                                continue;
                            }
                            Some('<')
                                if self
                                    .text
                                    .peek()
                                    .is_some_and(|c| c.is_alphabetic() || *c == '_') =>
                            {
                                while self.text.next().is_some_and(|c| c != '>') {}
                            }
                            _ => return fail("lookbehind and flags are not supported"),
                        }
                    }
                    let all = self.alternatives(depth + 1)?;
                    if !self.eat(')') {
                        return fail("missing )");
                    }
                    Part::Group(all)
                }
                '[' => Part::Chars(self.class()?),
                '\\' => Part::Chars(self.escape(false)?),
                '*' | '+' | '?' => return fail("nothing to repeat"),
                c => Part::Chars(class(&[(c, c)])),
            };
            let (min, max) = match self.text.peek() {
                Some('*') => (0, UNLIMITED),
                Some('+') => (1, UNLIMITED),
                Some('?') => (0, 1),
                Some('{') => match self.rounds()? {
                    Some(r) => r,
                    None => {
                        out.push(part);
                        continue;
                    }
                },
                _ => {
                    out.push(part);
                    continue;
                }
            };
            self.text.next();
            // Lazy or not, the same texts fit.
            self.eat('?');
            if matches!(self.text.peek(), Some('*' | '+')) {
                return fail("nothing to repeat");
            }
            out.push(Part::Repeat(Box::new(part), min, max));
        }
        Ok(out)
    }
    /// {m}, {m,} or {m,n}, up to the closing bracket. Anything else is text.
    fn rounds(&mut self) -> Result<Option<(u32, u32)>, Error> {
        let mut ahead = self.text.clone();
        ahead.next();
        let inside: String = ahead.by_ref().take_while(|&c| c != '}').collect();
        let (a, b) = inside.split_once(',').unwrap_or((&inside, &inside));
        let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        if !digits(a) || !(b.is_empty() || digits(b)) {
            return Ok(None);
        }
        let min = a.parse().unwrap_or(UNLIMITED);
        let max = if b.is_empty() {
            UNLIMITED
        } else {
            b.parse().unwrap_or(UNLIMITED - 1)
        };
        if min > max || min > ROUNDS || (max > ROUNDS && max != UNLIMITED) {
            return fail("invalid number of repetitions");
        }
        for _ in 0..inside.chars().count() + 1 {
            self.text.next();
        }
        Ok(Some((min, max)))
    }
    fn hex(&mut self, n: usize) -> Result<u32, Error> {
        let mut v = 0;
        for _ in 0..n {
            match self.text.next().and_then(|c| c.to_digit(16)) {
                Some(d) => v = v * 16 + d,
                None => return fail("invalid escape"),
            }
        }
        Ok(v)
    }
    fn escape(&mut self, inside: bool) -> Result<Class, Error> {
        let Some(c) = self.text.next() else {
            return fail("invalid escape");
        };
        if let Some(found) = shorthand(c) {
            return Ok(found);
        }
        let v = match c {
            't' => 9,
            'n' => 10,
            'v' => 11,
            'f' => 12,
            'r' => 13,
            'b' if inside => 8,
            'x' => self.hex(2)?,
            'u' => {
                let v = self.hex(4)?;
                if (0xd800..0xe000).contains(&v) {
                    return fail("halves of a UTF-16 pair are not supported");
                }
                v
            }
            c if c.is_alphanumeric() => return fail("unsupported escape"),
            c => c as u32,
        };
        Ok(vec![(v, v)])
    }
    fn class(&mut self) -> Result<Class, Error> {
        let not = self.eat('^');
        let mut out = vec![];
        loop {
            let Some(c) = self.text.next() else {
                return fail("missing ]");
            };
            let first = match c {
                ']' => break,
                '\\' => self.escape(true)?,
                c => class(&[(c, c)]),
            };
            let mut ahead = self.text.clone();
            if ahead.next() == Some('-') && ahead.next().is_some_and(|c| c != ']') {
                self.text.next();
                let last = match self.text.next() {
                    Some('\\') => self.escape(true)?,
                    Some(c) => class(&[(c, c)]),
                    None => return fail("missing ]"),
                };
                match (&first[..], &last[..]) {
                    (&[(a, b)], &[(c, d)]) if a == b && c == d && a <= c => out.push((a, c)),
                    _ => return fail("invalid range"),
                }
            } else {
                out.extend(first);
            }
        }
        Ok(if not { complement(out) } else { normal(out) })
    }
}

/// Shortest and longest text in characters.
fn size(p: &Part) -> (u64, u64) {
    const MANY: u64 = UNLIMITED as u64;
    match p {
        Part::Chars(_) => (1, 1),
        Part::Group(all) => all
            .iter()
            .map(|s| length(s))
            .fold((MANY, 0), |a, b| (a.0.min(b.0), a.1.max(b.1))),
        Part::Repeat(p, min, max) => {
            let (a, b) = size(p);
            ((a * *min as u64).min(MANY), (b * *max as u64).min(MANY))
        }
        Part::Start | Part::End | Part::Ahead(..) => (0, 0),
    }
}
fn length(seq: &[Part]) -> (u64, u64) {
    let sum = seq
        .iter()
        .map(size)
        .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    (sum.0.min(UNLIMITED as u64), sum.1.min(UNLIMITED as u64))
}
/// Keep only texts of `min` to `max` characters. Possible if one part at most
/// has a varying length, and its rounds all have the same.
fn limit(all: &mut Vec<Vec<Part>>, min: u64, max: u64) -> Result<(), Error> {
    const MANY: u64 = UNLIMITED as u64;
    let mut out = vec![];
    for mut seq in std::mem::take(all) {
        if let [Part::Group(inner)] = &mut seq[..] {
            limit(inner, min, max)?;
            out.push(seq);
            continue;
        }
        let closed =
            matches!(seq.first(), Some(Part::Start)) && matches!(seq.last(), Some(Part::End));
        let (low, high) = if closed {
            length(&seq)
        } else {
            (length(&seq).0, MANY)
        };
        if high < min || low > max {
            continue;
        }
        if low < min || high > max {
            let mut vary = seq.iter_mut().filter(|p| size(p).0 != size(p).1);
            let (one, more) = (vary.next(), vary.next());
            let (Some(Part::Repeat(p, from, to)), None, true) = (one, more, closed) else {
                return fail("this pattern can't be combined with a length limit");
            };
            let (a, b) = size(p);
            if a != b || a == 0 {
                return fail("this pattern can't be combined with a length limit");
            }
            let fixed = low - a * *from as u64;
            let least = min.saturating_sub(fixed).div_ceil(a);
            let most = if max >= MANY { MANY } else { (max - fixed) / a };
            *from = (*from as u64).max(least) as u32;
            *to = (*to as u64).min(most) as u32;
            if from > to {
                continue;
            }
        }
        out.push(seq);
    }
    *all = out;
    Ok(())
}

/// `chars` turns a class of characters into a grammar, `any` is what may
/// stand around a pattern without ^ or $, `count` the allowed length.
pub(super) fn parse(
    text: &str,
    count: (u32, u32),
    chars: &dyn Fn(&Class) -> Expr,
    any: &Expr,
) -> Result<Expr, Error> {
    let mut p = Parser {
        text: text.chars().peekable(),
    };
    let mut all = p.alternatives(0)?;
    if p.text.next().is_some() {
        return fail("unexpected )");
    }
    if count != (0, UNLIMITED) {
        limit(&mut all, count.0 as u64, count.1 as u64)?;
    }
    whole(&all, chars, any)
}
/// Something to look for inside a text, without ^ and $ and with a limited
/// length, so that the search reads every byte a limited number of times.
pub(super) fn search(text: &str) -> Result<Expr, Error> {
    let mut p = Parser {
        text: text.chars().peekable(),
    };
    let all = p.alternatives(0)?;
    if p.text.next().is_some() {
        return fail("unexpected )");
    }
    let group = Part::Group(all);
    let (least, most) = size(&group);
    if least == 0 || most > 256 {
        return fail("a trigger matches 1 to 256 characters");
    }
    inside(&[group], &|c| Expr::Chars(c.clone()))
}
const AHEAD: &str = "lookahead is supported only after a ^ at the beginning";

/// Expressions that a text must fit, or must not, to match the pattern.
pub(super) fn conditions(text: &str, any: &Expr) -> Result<Vec<(Expr, bool)>, Error> {
    let mut p = Parser {
        text: text.chars().peekable(),
    };
    let mut all = p.alternatives(0)?;
    if p.text.next().is_some() {
        return fail("unexpected )");
    }
    let mut out = vec![];
    if let [seq] = &mut all[..] {
        let front = |p: &&Part| matches!(p, Part::Start | Part::Ahead(..));
        let n = seq.iter().take_while(front).count();
        if seq[..n].iter().any(|p| matches!(p, Part::Start)) {
            for p in seq.splice(..n, [Part::Start]) {
                if let Part::Ahead(must, all) = p {
                    let found = Expr::Seq(vec![edged(&[Part::Group(all)])?, any.clone()]);
                    out.push((found, must));
                }
            }
        }
    }
    let ways = all.iter().map(|seq| {
        let mut parts = vec![];
        if !matches!(seq.first(), Some(Part::Start)) {
            parts.push(any.clone());
        }
        parts.push(edged(seq)?);
        if !matches!(seq.last(), Some(Part::End)) {
            parts.push(any.clone());
        }
        Ok(Expr::Seq(parts))
    });
    out.push((Expr::Alt(ways.collect::<Result<_, Error>>()?), true));
    Ok(out)
}
/// As an expression with ^ and $ as they stand.
fn edged(seq: &[Part]) -> Result<Expr, Error> {
    let one = |p: &Part| -> Result<Expr, Error> {
        Ok(match p {
            Part::Chars(c) => Expr::Chars(c.clone()),
            Part::Group(all) => {
                let all = all.iter().map(|s| edged(s));
                Expr::Alt(all.collect::<Result<_, _>>()?)
            }
            Part::Repeat(p, min, max) => {
                Expr::Repeat(Box::new(edged(std::slice::from_ref(p))?), *min, *max)
            }
            Part::Start => Expr::Edge(false),
            Part::End => Expr::Edge(true),
            Part::Ahead(..) => return fail(AHEAD),
        })
    };
    let all = seq.iter().map(one);
    Ok(Expr::Seq(all.collect::<Result<_, _>>()?))
}
fn whole(all: &[Vec<Part>], chars: &dyn Fn(&Class) -> Expr, any: &Expr) -> Result<Expr, Error> {
    let mut out = vec![];
    for mut seq in all.iter().map(|s| &s[..]) {
        if let [Part::Group(inner)] = seq {
            out.push(whole(inner, chars, any)?);
            continue;
        }
        let mut parts = vec![any.clone()];
        while let [Part::Start, rest @ ..] = seq {
            parts.clear();
            seq = rest;
        }
        let mut end = Some(any.clone());
        while let [rest @ .., Part::End] = seq {
            end = None;
            seq = rest;
        }
        parts.push(inside(seq, chars)?);
        parts.extend(end);
        out.push(Expr::Seq(parts));
    }
    Ok(Expr::Alt(out))
}
fn inside(seq: &[Part], chars: &dyn Fn(&Class) -> Expr) -> Result<Expr, Error> {
    let one = |p: &Part| -> Result<Expr, Error> {
        Ok(match p {
            Part::Chars(c) => chars(c),
            Part::Group(all) => Expr::Alt(
                all.iter()
                    .map(|s| inside(s, chars))
                    .collect::<Result<_, _>>()?,
            ),
            Part::Repeat(p, min, max) => {
                let e = inside(std::slice::from_ref(p), chars)?;
                Expr::Repeat(Box::new(e), *min, *max)
            }
            Part::Start | Part::End => {
                return fail("^ and $ are supported only around the whole pattern")
            }
            Part::Ahead(..) => return fail(AHEAD),
        })
    };
    Ok(Expr::Seq(seq.iter().map(one).collect::<Result<_, _>>()?))
}
