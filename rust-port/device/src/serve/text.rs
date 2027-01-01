//! Tokens of an answer as text for a stream. A token can end inside a
//! character, and a stop text can span tokens, so both are held back until
//! they are decided.

/// Cuts a growing text before the first stop text.
#[derive(Default)]
struct Cut {
    stops: Vec<String>,
    held: String,
    stopped: bool,
}
impl Cut {
    fn push(&mut self, text: &str) -> String {
        if self.stopped {
            return String::new();
        }
        self.held.push_str(text);
        let found = self.stops.iter().filter_map(|s| self.held.find(s)).min();
        if let Some(at) = found {
            self.stopped = true;
            self.held.truncate(at);
            return std::mem::take(&mut self.held);
        }
        // Keep the longest end that could still become a stop text.
        let bytes = self.held.as_bytes();
        let open = |n: usize| {
            let end = &bytes[bytes.len() - n..];
            let mut stops = self.stops.iter();
            stops.any(|s| s.len() > n && s.as_bytes().starts_with(end))
        };
        let longest = self.stops.iter().map(|s| s.len() - 1).max().unwrap_or(0);
        let keep = (1..=longest.min(bytes.len())).rev().find(|&n| open(n));
        let at = self.held.len() - keep.unwrap_or(0);
        let rest = self.held.split_off(at);
        std::mem::replace(&mut self.held, rest)
    }
}

/// Complete characters of a byte stream.
#[derive(Default)]
struct Characters(Vec<u8>);
impl Characters {
    fn push(&mut self, bytes: &[u8]) -> String {
        self.0.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.0) {
                Ok(text) => {
                    out.push_str(text);
                    self.0.clear();
                    return out;
                }
                Err(e) => {
                    let (good, rest) = self.0.split_at(e.valid_up_to());
                    out.push_str(std::str::from_utf8(good).unwrap_or_default());
                    let Some(bad) = e.error_len() else {
                        self.0 = rest.to_vec();
                        return out;
                    };
                    out.push(char::REPLACEMENT_CHARACTER);
                    self.0 = rest[bad..].to_vec();
                }
            }
        }
    }
    /// A limit can end the answer inside a character.
    fn end(&mut self) -> String {
        let rest = std::mem::take(&mut self.0);
        String::from_utf8_lossy(&rest).into_owned()
    }
}

/// New text of a reply, split into its thinking and its answer.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Delta {
    pub(super) reasoning: String,
    pub(super) content: String,
    pub(super) calls: Vec<Part>,
}
/// More of the tool call with this number.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Part {
    pub(super) call: usize,
    /// Only in the first part.
    pub(super) name: Option<String>,
    pub(super) arguments: String,
}
impl Delta {
    pub(super) fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty() && self.calls.is_empty()
    }
    pub(super) fn add(&mut self, more: Delta) {
        self.reasoning += &more.reasoning;
        self.content += &more.content;
        for p in more.calls {
            match self.calls.last_mut() {
                Some(c) if c.call == p.call => c.arguments += &p.arguments,
                _ => self.calls.push(p),
            }
        }
    }
}
/// IDs of `[THINK]` and `[/THINK]`.
#[derive(Clone, Copy)]
pub(super) struct Marks {
    pub(super) open: u32,
    pub(super) close: u32,
    /// `[TOOL_CALLS]` and `[ARGS]`, if the request has tools.
    pub(super) call: Option<(u32, u32)>,
}
/// Where the next text belongs.
enum Place {
    Answer,
    Name(String),
    Arguments,
}
pub(super) struct Reply {
    /// None: everything is content.
    marks: Option<Marks>,
    thinking: bool,
    place: Place,
    calls: usize,
    characters: Characters,
    cut: Cut,
    reasoning_tokens: usize,
    visible_tokens: usize,
}
impl Reply {
    /// Stop texts apply to the answer, not to the thinking.
    /// `thinking`: the prompt ends inside an open thinking part.
    pub(super) fn new(marks: Option<Marks>, thinking: bool, stops: Vec<String>) -> Self {
        Self {
            marks,
            thinking,
            place: Place::Answer,
            calls: 0,
            characters: Characters::default(),
            cut: Cut {
                stops,
                ..Cut::default()
            },
            reasoning_tokens: 0,
            visible_tokens: 0,
        }
    }
    fn place(&mut self, text: String, out: &mut Delta) {
        match &mut self.place {
            _ if self.thinking => out.reasoning += &text,
            Place::Answer => out.content += &self.cut.push(&text),
            Place::Name(name) => *name += &text,
            Place::Arguments if text.is_empty() => {}
            Place::Arguments => out.add(Delta {
                calls: vec![Part {
                    call: self.calls - 1,
                    name: None,
                    arguments: text,
                }],
                ..Delta::default()
            }),
        }
    }
    /// A control token of a call.
    fn call(&mut self, begins: bool, out: &mut Delta) {
        let rest = self.characters.end();
        self.place(rest, out);
        if begins {
            // Nothing of the text before it can become a stop text now.
            out.content += &std::mem::take(&mut self.cut.held);
            self.place = Place::Name(String::new());
        } else if let Place::Name(name) = &mut self.place {
            out.calls.push(Part {
                call: self.calls,
                name: Some(std::mem::take(name)),
                arguments: String::new(),
            });
            self.calls += 1;
            self.place = Place::Arguments;
        }
    }
    pub(super) fn calls(&self) -> usize {
        self.calls
    }
    /// Token IDs, not pieces of UTF-8 or a retokenization of the answer.
    /// Thinking includes its delimiters. Other control tokens, including
    /// EOG, have no bytes and belong to neither text count.
    pub(super) fn counts(&self) -> (usize, usize) {
        (self.reasoning_tokens, self.visible_tokens)
    }
    /// `bytes` is the plain text of `id`, empty for a control token.
    pub(super) fn push(&mut self, id: u32, bytes: &[u8], out: &mut Delta) {
        if let Some(m) = self.marks.filter(|m| id == m.open || id == m.close) {
            self.reasoning_tokens += 1;
            let rest = self.characters.end();
            self.place(rest, out);
            self.thinking = id == m.open;
            return;
        }
        if !bytes.is_empty() {
            if self.thinking {
                self.reasoning_tokens += 1;
            } else {
                self.visible_tokens += 1;
            }
        }
        let call = self.marks.and_then(|m| m.call).filter(|_| !self.thinking);
        if let Some((begin, _)) = call.filter(|c| id == c.0 || id == c.1) {
            return self.call(id == begin, out);
        }
        let text = self.characters.push(bytes);
        self.place(text, out);
    }
    pub(super) fn stopped(&self) -> bool {
        self.cut.stopped
    }
    /// Everything that was held back. A cut text stays cut.
    pub(super) fn end(&mut self, out: &mut Delta) {
        let rest = self.characters.end();
        self.place(rest, out);
        if !self.cut.stopped {
            out.content += &std::mem::take(&mut self.cut.held);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(stops: &[&str], pieces: &[&str]) -> (Vec<String>, bool) {
        let stops = stops.iter().map(|s| s.to_string()).collect();
        let mut r = Reply::new(None, false, stops);
        let mut out = vec![];
        for p in pieces {
            let mut d = Delta::default();
            r.push(1000, p.as_bytes(), &mut d);
            out.push(d.content);
        }
        let mut d = Delta::default();
        r.end(&mut d);
        out.push(d.content);
        (out, r.stopped())
    }

    #[test]
    fn stop_texts_are_cut_across_tokens() {
        let (text, stopped) = all(&["END"], &["a E", "N", "D b"]);
        assert_eq!(
            (text, stopped),
            (["a ", "", "", ""].map(String::from).into(), true)
        );
        // Only the beginning of a stop text came.
        let (text, stopped) = all(&["END"], &["a E", "N", "d", "E"]);
        assert_eq!(
            (text, stopped),
            (["a ", "", "ENd", "", "E"].map(String::from).into(), false)
        );
        // The earliest of several wins. Nothing after it appears.
        assert_eq!(all(&["cd", "b"], &["abcd", "x"]).0.concat(), "a");
        assert_eq!(all(&["ππ"], &["aπ", "b"]).0, ["a", "πb", ""]);
        assert_eq!(all(&[], &["a", "b"]).0, ["a", "b", ""]);
    }

    #[test]
    fn characters_are_never_split() {
        let mut c = Characters::default();
        let crab = "🦀".as_bytes();
        assert_eq!(c.push(&crab[..3]), "");
        assert_eq!(c.push(&[crab[3], b'a', 0xff, b'b', 0xcf]), "🦀a\u{fffd}b");
        assert_eq!(c.end(), "\u{fffd}");
        assert_eq!(c.end(), "");
    }

    #[test]
    fn calls_are_split_into_names_and_arguments() {
        let call = Some((9, 32));
        let marks = Marks {
            open: 34,
            close: 35,
            call,
        };
        let mut r = Reply::new(Some(marks), false, vec!["{\"".into(), "up!".into()]);
        let (mut d, mut first) = (Delta::default(), None);
        let all = [
            (34, ""),
            (1000, "hm"),
            (9, ""),
            (1000, "no"),
            (35, ""),
            (1000, "I look up"),
        ];
        let calls = [
            (9, ""),
            (1000, "a_"),
            (1000, "b"),
            (32, ""),
            (1000, "{\"x\":"),
            (1000, "1}"),
        ];
        let more = [(9, ""), (1000, "c"), (32, ""), (1000, "{}")];
        for (id, text) in all.iter().chain(&calls).chain(&more) {
            let mut new = Delta::default();
            r.push(*id, text.as_bytes(), &mut new);
            first = first.or(new
                .calls
                .first()
                .map(|p| (p.name.clone(), p.arguments.clone())));
            d.add(new);
        }
        r.end(&mut d);
        assert_eq!((&*d.reasoning, &*d.content), ("hmno", "I look up"));
        assert_eq!(first, Some((Some("a_b".into()), String::new())));
        let part = |call, name: &str, arguments: &str| Part {
            call,
            name: Some(name.into()),
            arguments: arguments.into(),
        };
        assert_eq!(d.calls, [part(0, "a_b", "{\"x\":1}"), part(1, "c", "{}")]);
        assert!(!r.stopped() && r.calls() == 2);
    }

    #[test]
    fn usage_counts_ids_even_if_the_cap_interrupts_thinking_or_utf8() {
        let m = Marks {
            open: 34,
            close: 35,
            call: None,
        };
        let mut r = Reply::new(Some(m), false, vec![]);
        let mut d = Delta::default();
        r.push(34, &[], &mut d);
        r.push(1001, b"x", &mut d);
        assert_eq!(r.counts(), (2, 0));
        r.push(35, &[], &mut d);
        r.push(1002, &[0xc3], &mut d);
        assert_eq!(r.counts(), (3, 1));
        r.push(1003, &[0xa9], &mut d);
        r.push(2, &[], &mut d);
        r.end(&mut d);
        assert_eq!(r.counts(), (3, 2));
        assert_eq!(d.content, "é");
        assert_eq!(d.reasoning, "x");
    }

    #[test]
    fn thinking_is_separate_and_ignores_stop_texts() {
        let marks = Marks {
            open: 34,
            close: 35,
            call: None,
        };
        let mut r = Reply::new(Some(marks), false, vec!["x".into()]);
        let mut d = Delta::default();
        for (id, text) in [
            (34, ""),
            (1000, "x1"),
            (35, ""),
            (1001, "4"),
            (1002, "2x"),
            (1003, "y"),
        ] {
            r.push(id, text.as_bytes(), &mut d);
        }
        r.end(&mut d);
        assert_eq!((&*d.reasoning, &*d.content), ("x1", "42"));
        assert!(r.stopped());
    }
}
