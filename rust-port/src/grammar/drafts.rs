//! Guesses for the text that a grammar makes all but certain: the rest of a
//! key, its colon, the brackets and quotes up to the next free value. The
//! model still checks each of them, so a wrong one costs a row and changes
//! nothing. Spaces and the order of keys follow what the answer did so far.
use super::matcher::{Matcher, DEAD};
use super::Vocabulary;

/// Longest text to look ahead.
const BYTES: usize = 192;
/// Steps for one look ahead, apart from those of the answer itself.
const WORK: u64 = 50_000;

#[derive(Clone, Debug, PartialEq)]
enum Gap {
    /// A new line with the indentation of its depth.
    Lines,
    Same(Vec<u8>),
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Object,
    /// A list of objects or lists.
    Nested,
    List,
}
#[derive(Clone, Debug)]
struct Open {
    kind: Kind,
    first: Option<Gap>,
    comma: Option<Gap>,
}

/// How the JSON text so far is laid out.
#[derive(Clone, Debug, Default)]
pub(super) struct Layout {
    string: bool,
    escape: bool,
    /// The open string is a key.
    key: bool,
    /// The last byte outside of strings that is no space, and the spaces
    /// after it.
    last: u8,
    gap: Vec<u8>,
    open: Vec<Open>,
    unit: Vec<u8>,
    colon: Option<Gap>,
    /// The latest of every kind, after the bracket and after a comma.
    first: [Option<Gap>; 3],
    comma: [Option<Gap>; 3],
}

fn blank(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

impl Layout {
    /// What chat templates write, so calls of tools too.
    pub(super) fn spaced() -> Self {
        let same = |s: &str| Some(Gap::Same(s.into()));
        Self {
            colon: same(" "),
            first: [same(""), same(""), same("")],
            comma: [same(" "), same(" "), same(" ")],
            ..Self::default()
        }
    }
    fn learn(&mut self, gap: Vec<u8>) -> Gap {
        let Some(at) = gap.iter().rposition(|&b| b == b'\n') else {
            return Gap::Same(gap);
        };
        let indent = &gap[at + 1..];
        let depth = self.open.len().max(1);
        if at > 0 || !indent.len().is_multiple_of(depth) {
            return Gap::Same(gap);
        }
        self.unit = indent[..indent.len() / depth].to_vec();
        Gap::Lines
    }
    pub(super) fn read(&mut self, text: &[u8]) {
        for &b in text {
            self.byte(b);
        }
    }
    fn byte(&mut self, b: u8) {
        if self.string {
            match b {
                _ if self.escape => self.escape = false,
                b'\\' => self.escape = true,
                b'"' => self.string = false,
                _ => {}
            }
            return;
        }
        if blank(b) {
            self.gap.push(b);
            return;
        }
        let gap = std::mem::take(&mut self.gap);
        let close = matches!(b, b'}' | b']');
        let (last, nested) = (self.last, matches!(b, b'{' | b'['));
        if last == b':' {
            self.colon = Some(Gap::Same(gap));
        } else if matches!(last, b'{' | b'[' | b',') && !close && !self.open.is_empty() {
            let gap = self.learn(gap);
            let top = self.open.last_mut().unwrap();
            if last == b'[' && nested {
                top.kind = Kind::Nested;
            }
            let kind = top.kind as usize;
            if last == b',' {
                top.comma = Some(gap.clone());
                self.comma[kind] = Some(gap);
            } else {
                top.first = Some(gap.clone());
                self.first[kind] = Some(gap);
            }
        }
        match b {
            b'{' | b'[' => self.open.push(Open {
                kind: if b == b'{' { Kind::Object } else { Kind::List },
                first: None,
                comma: None,
            }),
            b'}' | b']' => drop(self.open.pop()),
            b'"' => {
                self.string = true;
                self.key = matches!(last, b'{' | b',')
                    && self.open.last().is_some_and(|o| o.kind == Kind::Object);
            }
            _ => {}
        }
        self.last = b;
    }
    fn render(&self, gap: &Gap, depth: usize) -> Vec<u8> {
        match gap {
            Gap::Same(s) => s.clone(),
            Gap::Lines => [b"\n", &self.unit.repeat(depth)[..]].concat(),
        }
    }
    /// The spaces to expect between the last byte and this one.
    fn between(&self, next: u8) -> Vec<u8> {
        let depth = self.open.len();
        let Some(top) = self.open.last() else {
            return vec![];
        };
        let loose = self.first.iter().flatten().any(|g| *g != Gap::Same(vec![]));
        let plain = Gap::Same(if loose { b" ".to_vec() } else { vec![] });
        let kind = match (top.kind, next) {
            (Kind::List, b'{' | b'[') => Kind::Nested,
            (kind, _) => kind,
        };
        let pick = |from: &[Option<Gap>; 3]| -> Option<Gap> {
            // A list without an example looks like the next larger thing.
            let order: &[usize] = match kind {
                Kind::Object => &[0],
                Kind::Nested => &[1, 0],
                Kind::List => &[2, 1, 0],
            };
            order.iter().find_map(|&k| from[k].clone())
        };
        let close = matches!(next, b'}' | b']');
        match self.last {
            b':' => self.render(self.colon.as_ref().unwrap_or(&plain), depth),
            b'{' | b'[' if close => vec![],
            b'{' | b'[' => match pick(&self.first) {
                Some(g) => self.render(&g, depth),
                None => vec![],
            },
            b',' => {
                let lines = top.first.clone().filter(|g| *g == Gap::Lines);
                let gap = top.comma.clone().or(lines).or_else(|| pick(&self.comma));
                self.render(&gap.unwrap_or(plain), depth)
            }
            _ if close => match &top.first {
                Some(g) => self.render(g, depth - 1),
                None => vec![],
            },
            _ => vec![],
        }
    }
}

/// Text that will probably follow in this state, and the state after it.
fn ahead(m: &mut Matcher, mut at: u32, mut layout: Option<Layout>, most: usize) -> (Vec<u8>, u32) {
    let mut out = vec![];
    while out.len() < most {
        let Some(next) = m.next(at) else { break };
        let only = |set: &dyn Fn(u8) -> bool| {
            let mut all = (0..=255u8).filter(|&b| next[b as usize] && set(b));
            all.next().filter(|_| all.next().is_none())
        };
        let text = match &layout {
            Some(l) if !l.string => {
                let inside = l.open.last().is_some_and(|o| o.kind == Kind::Object);
                let key = inside && matches!(l.last, b'{' | b',') && next[b'"' as usize];
                // Few lists are empty.
                let begun = l.last == b'[';
                let some = || only(&|b| !blank(b) && b != b']').filter(|_| begun);
                let only = only(&|b| !blank(b));
                let Some(b) = only.or(key.then_some(b'"')).or_else(some) else {
                    break;
                };
                // The first space decides the style of the whole answer.
                if l.first.iter().all(Option::is_none) && !l.open.is_empty() {
                    break;
                }
                let mut gap = l.between(b);
                if !gap.starts_with(&l.gap) {
                    break;
                }
                gap.drain(..l.gap.len());
                gap.push(b);
                gap
            }
            // Quotes and controls can be written in two ways.
            Some(l) => match only(&|b| b != b'\\').or_else(|| m.key(at).filter(|_| l.key)) {
                Some(b) => vec![b],
                None => break,
            },
            None => match only(&|_| true) {
                Some(b) => vec![b],
                None => break,
            },
        };
        for b in text {
            match m.step(at, b) {
                Ok(to) if to != DEAD => at = to,
                _ => return (out, at),
            }
            if let Some(l) = &mut layout {
                l.byte(b);
            }
            out.push(b);
        }
    }
    (out, at)
}

/// The same as tokens, at least `most` if there are so many. `fresh` is the
/// layout after a control token.
pub(super) fn guesses(
    m: &mut Matcher,
    mut at: u32,
    mut layout: Option<Layout>,
    fresh: &Option<Layout>,
    v: &dyn Vocabulary,
    most: usize,
) -> Vec<u32> {
    let left = std::mem::replace(&mut m.left, WORK);
    let mut out = vec![];
    while out.len() < most {
        let (text, end) = ahead(m, at, layout.take(), BYTES);
        let text = match std::str::from_utf8(&text) {
            Ok(s) => s,
            Err(e) => std::str::from_utf8(&text[..e.valid_up_to()]).unwrap_or(""),
        };
        let mut ids = if text.is_empty() {
            vec![]
        } else {
            v.split(text)
        };
        // The only thing that can follow is a control token.
        let control = m.control(end).filter(|&t| v.text(t).is_none());
        let next = control.and_then(|t| Some((t, m.token(end, t, None).ok()?)));
        if let Some((t, to)) = next.filter(|n| n.1 != DEAD) {
            out.extend(ids);
            out.push(t);
            (at, layout) = (to, fresh.clone());
            continue;
        }
        // What follows may still change the last ones, so only those that
        // stay the same with any continuation count.
        for more in ["a", "1", "\"", " ", "-", "["] {
            if ids.is_empty() {
                break;
            }
            let other = v.split(&format!("{text}{more}"));
            let same = ids.iter().zip(&other).take_while(|(a, b)| a == b).count();
            ids.truncate(same);
        }
        out.extend(ids);
        break;
    }
    m.left = left;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rest(text: &str, next: u8) -> String {
        let mut l = Layout::default();
        l.read(text.as_bytes());
        String::from_utf8(l.between(next)).unwrap()
    }
    #[test]
    fn spaces_follow_the_answer() {
        assert_eq!(rest(r#"{"a":"#, b'1'), "");
        assert_eq!(rest("{\n  \"a\":", b'1'), " ");
        assert_eq!(rest("{\n  \"a\": {", b'"'), "\n    ");
        assert_eq!(rest("{\n  \"a\": {\n    \"b\": 1", b'}'), "\n  ");
        assert_eq!(rest("{\n  \"a\": [\n    1,\n    2", b']'), "\n  ");
        assert_eq!(rest("{\n  \"a\": [1, 2],", b'"'), "\n  ");
        assert_eq!(rest("{\n  \"a\": [1, 2], \"b\": [3,", b'4'), " ");
        assert_eq!(rest(r#"{ "a": "x, {\" ["#, b'"'), "");
        assert_eq!(rest(r#"{ "a": "x""#, b'}'), " ");
        assert_eq!(rest("{}", b'}'), "");
    }
}
