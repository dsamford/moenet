//! Answers that follow a GBNF grammar or a JSON schema. The model's own token
//! stays whenever it fits, so an answer that is valid by itself never changes.
//! Nothing here touches a card or another site.
mod constraint;
mod drafts;
mod gbnf;
mod json;
mod language;
mod matcher;
mod number;
mod pattern;
mod positive;
mod program;
mod schema;
mod tools;

pub use constraint::{values, Constraint, Counts, Rules, Spec};
pub use json::Json;
use matcher::{Matcher, DEAD, POSITION_WORK};
use std::sync::Arc;
pub use tools::{Choice, Tool};

pub const MAX_TEXT: usize = 256 << 10;

/// What can end an answer that has begun. A service may show these.
pub const ENDED: [&str; 3] = [AMBIGUOUS, WORK, ANSWER_WORK];
const AMBIGUOUS: &str = "the grammar can read this answer in too many ways. \
    Make clear where each repeated part ends: word (space word){1,99}, not (word space?){2,100}";
const WORK: &str = "the grammar needs too much work for one token. Use a simpler one";
const ANSWER_WORK: &str = "the grammar needs too much work for this answer. Use a simpler one";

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
pub trait Vocabulary: Send + Sync {
    fn size(&self) -> usize;
    /// The bytes of a token, None for a control token.
    fn text(&self, id: u32) -> Option<&[u8]>;
    fn ends(&self, id: u32) -> bool;
    /// A token by its text, control tokens included.
    fn named(&self, text: &str) -> Option<u32>;
    /// Ordinary text as the model would write it. Only for guesses.
    fn split(&self, _text: &str) -> Vec<u32> {
        vec![]
    }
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
    /// A JSON schema. Also returns the keywords that it ignores:
    /// unknown ones, and with `lenient` those that can't be enforced.
    pub fn schema(
        text: &str,
        options: Schema,
        v: &dyn Vocabulary,
    ) -> Result<(Self, Vec<String>), Error> {
        if text.len() > MAX_TEXT {
            return Err(Error::Grammar("a schema has at most 256 KiB".into()));
        }
        let root = serde_json::from_str(text).map_err(|e| {
            Error::Grammar(format!(
                "schema: not valid JSON at line {}, column {}",
                e.line(),
                e.column()
            ))
        })?;
        Self::json(&root, options, v)
    }
    fn json(
        root: &json::Json,
        options: Schema,
        v: &dyn Vocabulary,
    ) -> Result<(Self, Vec<String>), Error> {
        let (source, root, ignored) = schema::parse(root, options)?;
        Ok((Self::new(&source, root, v)?, ignored))
    }
    fn new(source: &program::Source, root: usize, v: &dyn Vocabulary) -> Result<Self, Error> {
        let (matcher, start) = Matcher::new(Arc::new(program::compile(source, root)?))?;
        let mut g = Self { matcher, start };
        // Everything up to here is checked, but some grammars have no answer.
        let some = (0..v.size() as u32).any(|t| {
            g.matcher.left = POSITION_WORK;
            !v.ends(t)
                && g.matcher
                    .token(start, t, v.text(t))
                    .is_ok_and(|s| s != DEAD)
        });
        if !some {
            return Err(Error::Grammar("the grammar allows no first token".into()));
        }
        g.matcher.left = POSITION_WORK;
        Ok(g)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Schema {
    /// Ignore what can't be enforced instead of refusing the schema.
    pub lenient: bool,
    /// Keys only in the order of the schema.
    pub ordered: bool,
    /// Defaults of the JSON Schema standard: keys beside `properties` and
    /// items beside `prefixItems` may appear unless the schema forbids them.
    /// Otherwise they are as in llama.cpp, where both lists are complete.
    pub standard: bool,
    /// Most spaces, tabs and line breaks between two parts of the JSON text.
    pub spaces: u32,
}
impl Default for Schema {
    fn default() -> Self {
        Self {
            lenient: false,
            ordered: false,
            standard: false,
            spaces: 64,
        }
    }
}

#[cfg(test)]
mod tests;
