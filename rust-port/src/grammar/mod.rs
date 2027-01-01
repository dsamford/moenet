//! Answers that follow a GBNF grammar or a JSON schema. The model's own token
//! stays whenever it fits, so an answer that is valid by itself never changes.
//! Nothing here touches a card or another site.
mod gbnf;
mod json;
mod matcher;
mod number;
mod pattern;
mod program;
mod schema;

use matcher::{Matcher, ANSWER_WORK, DEAD, POSITION_WORK};
use std::cmp::Ordering;
use std::sync::Arc;

pub const MAX_TEXT: usize = 256 << 10;

/// Messages never quote the grammar or the answer.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// The grammar can't be used.
    Grammar(String),
    /// It needs more work or memory than one request may take.
    Limit(&'static str),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Grammar(s) => f.write_str(s),
            Error::Limit(s) => f.write_str(s),
        }
    }
}
impl From<Error> for String {
    fn from(e: Error) -> String {
        format!("grammar: {e}")
    }
}

/// What a grammar needs to know about the model.
pub trait Vocabulary {
    fn size(&self) -> usize;
    /// The bytes of a token, None for a control token.
    fn text(&self, id: u32) -> Option<&[u8]>;
    fn ends(&self, id: u32) -> bool;
    /// A token by its text, control tokens included.
    fn named(&self, text: &str) -> Option<u32>;
}

/// A compiled grammar with everything one answer has read of it. Cloning
/// gives an independent start.
#[derive(Clone)]
pub struct Grammar {
    matcher: Matcher,
    start: u32,
}
impl Grammar {
    pub fn gbnf(text: &str, v: &dyn Vocabulary) -> Result<Self, Error> {
        if text.is_empty() || text.len() > MAX_TEXT {
            return Err(Error::Grammar("a grammar has 1 byte to 256 KiB".into()));
        }
        let (source, root) = gbnf::parse(text, &|s| v.named(s))?;
        Self::new(&source, root, v)
    }
    /// A JSON schema. Also returns the keywords that `lenient` ignored.
    pub fn schema(text: &str, options: Schema, v: &dyn Vocabulary) -> Result<(Self, Vec<&'static str>), Error> {
        if text.len() > MAX_TEXT {
            return Err(Error::Grammar("a schema has at most 256 KiB".into()));
        }
        let (source, root, ignored) = schema::parse(text, options)?;
        Ok((Self::new(&source, root, v)?, ignored))
    }
    fn new(source: &program::Source, root: usize, v: &dyn Vocabulary) -> Result<Self, Error> {
        let (matcher, start) = Matcher::new(Arc::new(program::compile(source, root)?))?;
        let mut g = Self { matcher, start };
        // Everything up to here is checked, but some grammars have no answer.
        let some = (0..v.size() as u32).any(|t| {
            g.matcher.left = POSITION_WORK;
            !v.ends(t) && g.matcher.token(start, t, v.text(t)).is_ok_and(|s| s != DEAD)
        });
        if !some {
            return Err(Error::Grammar("the grammar allows no first token".into()));
        }
        g.matcher.left = POSITION_WORK;
        Ok(g)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Schema {
    /// Ignore what can't be enforced instead of refusing the schema.
    pub lenient: bool,
    /// Keys only in the order of the schema.
    pub ordered: bool,
}

/// Counts for the report. Nothing of the grammar or the answer.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct Counts {
    /// Tokens the grammar was asked about.
    pub checked: u64,
    /// The model's own choice did not fit.
    pub replaced: u64,
    /// Guesses dropped before the target saw them.
    pub cut: u64,
    /// Most parallel states.
    pub states: usize,
    pub work: u64,
}

/// The place of one answer in its grammar. A copy is a cheap bookmark.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place(u32);

/// One answer.
pub struct Answer {
    grammar: Grammar,
    place: u32,
    pub counts: Counts,
}
impl Answer {
    pub fn new(grammar: &Grammar) -> Self {
        Self {
            place: grammar.start,
            grammar: grammar.clone(),
            counts: Counts::default(),
        }
    }
    pub fn place(&self) -> Place {
        Place(self.place)
    }
    /// The place after this token, or None if it does not fit. An end token
    /// fits where the answer may end.
    pub fn after(&mut self, at: Place, token: u32, v: &dyn Vocabulary) -> Result<Option<Place>, Error> {
        let m = &mut self.grammar.matcher;
        if v.ends(token) {
            return Ok(m.ends(at.0).then_some(Place(DEAD)));
        }
        let to = m.token(at.0, token, v.text(token))?;
        Ok((to != DEAD).then_some(Place(to)))
    }
    pub fn may_end(&self) -> bool {
        self.grammar.matcher.ends(self.place)
    }
    pub fn must_end(&self) -> bool {
        self.grammar.matcher.only_ends(self.place)
    }
    /// Take a confirmed token. Bookmarks end here.
    pub fn accept(&mut self, token: u32, v: &dyn Vocabulary) -> Result<(), Error> {
        let to = self.after(self.place(), token, v)?;
        let to = to.ok_or(Error::Grammar("the token does not fit".into()))?;
        let m = &mut self.grammar.matcher;
        self.place = m.tidy(to.0);
        self.counts.states = self.counts.states.max(m.live(self.place));
        self.counts.work += POSITION_WORK - m.left;
        m.left = POSITION_WORK;
        if self.counts.work > ANSWER_WORK {
            return Err(Error::Limit("the grammar needs too much work for this answer"));
        }
        Ok(())
    }
    /// The allowed token with the highest score, the lower ID on a tie.
    /// `scores` has one value for every token.
    pub fn best(&mut self, scores: &[f32], v: &dyn Vocabulary) -> Result<Option<u32>, Error> {
        let order = |a: &u32, b: &u32| better(scores, *a, *b);
        let mut ids: Vec<u32> = (0..scores.len() as u32).collect();
        let mut from = 0;
        let mut size = 64;
        while from < ids.len() {
            let rest = &mut ids[from..];
            let n = size.min(rest.len());
            if n < rest.len() {
                rest.select_nth_unstable_by(n, order);
            }
            rest[..n].sort_unstable_by(order);
            for &t in &rest[..n] {
                if self.after(self.place(), t, v)?.is_some() {
                    return Ok(Some(t));
                }
            }
            from += n;
            size *= 32;
        }
        Ok(None)
    }
}
fn better(scores: &[f32], a: u32, b: u32) -> Ordering {
    let (x, y) = (scores[a as usize], scores[b as usize]);
    y.total_cmp(&x).then(a.cmp(&b))
}

#[cfg(test)]
mod tests;
