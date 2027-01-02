//! One answer and its constraint: thinking first, then maybe free text up to
//! a trigger, then the grammar. Guesses are looked at without being accepted.
use super::drafts::{guesses, Layout};
use super::json::Json;
use super::matcher::{Matcher, ANSWER_WORK, DEAD, POSITION_WORK, TOKEN_WORK};
use super::program::{compile, Expr, Source};
use super::{pattern, Error, Grammar, Schema, Vocabulary};
use serde::Deserialize;
use std::cmp::Ordering;
use std::sync::Arc;

const TRIGGERS: usize = 64;

/// The part of a request that is about constraints.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Spec {
    /// GBNF as in llama.cpp.
    pub grammar: Option<String>,
    pub json_schema: Option<Json>,
    /// As in OpenAI's interface: text, json_object or json_schema.
    pub response_format: Option<Json>,
    /// `answer` (default) leaves the thinking part free, `all` does not.
    pub constrain: Option<String>,
    /// Free text up to one of these: a text, a token ID or {"pattern": ...}.
    /// The grammar then starts with the trigger itself.
    pub grammar_triggers: Vec<Json>,
    /// Ignore what a schema asks for and can't be enforced.
    pub lenient: bool,
    /// Keys only in the order of the schema.
    pub ordered_keys: bool,
    /// Keys and items that a schema neither names nor forbids may appear.
    pub standard_defaults: bool,
    /// Most spaces, tabs and line breaks between two parts of JSON.
    pub json_spaces: Option<u32>,
}

/// A checked constraint for any number of answers.
#[derive(Clone)]
pub struct Rules {
    grammar: Grammar,
    v: Arc<dyn Vocabulary>,
    /// IDs of [THINK] and [/THINK], None if they are not free.
    think: Option<(u32, u32)>,
    pub(super) tokens: Vec<u32>,
    /// Finds texts and patterns.
    search: Option<(Matcher, u32)>,
    pub(super) lazy: bool,
    /// If the text of the grammar is JSON: the layout to expect at its start.
    pub(super) layout: Option<Layout>,
    /// Keywords of the schema without an effect. Part of the request: for
    /// its sender, not for a log.
    pub ignored: Vec<String>,
}

fn bad<T>(what: &str) -> Result<T, Error> {
    Err(Error::Grammar(what.into()))
}
fn get<'a>(o: &'a Json, key: &str) -> Option<&'a Json> {
    match o {
        Json::Object(all) => all.iter().find(|m| m.0 == key).map(|m| &m.1),
        _ => None,
    }
}

impl Spec {
    /// The schema as text for a prompt.
    pub fn shown(&self) -> Option<String> {
        let inside = || {
            get(
                get(self.response_format.as_ref()?, "json_schema")?,
                "schema",
            )
        };
        Some(self.json_schema.as_ref().or_else(inside)?.spaced())
    }
    pub fn any(&self) -> bool {
        let text = |f: &Json| get(f, "type") == Some(&Json::Text("text".into()));
        self.grammar.is_some()
            || self.json_schema.is_some()
            || self.response_format.as_ref().is_some_and(|f| !text(f))
    }
    /// None if the request has no constraint.
    pub fn rules(&self, v: Arc<dyn Vocabulary>) -> Result<Option<Rules>, Error> {
        let object = Json::Object(vec![("type".into(), Json::Text("object".into()))]);
        let format = match &self.response_format {
            None => None,
            Some(f) => match get(f, "type") {
                Some(Json::Text(t)) if t == "text" => None,
                Some(Json::Text(t)) if t == "json_object" => Some(&object),
                Some(Json::Text(t)) if t == "json_schema" => {
                    match get(f, "json_schema").and_then(|s| get(s, "schema")) {
                        Some(s) => Some(s),
                        None => return bad("response_format has no json_schema.schema"),
                    }
                }
                _ => return bad("response_format has an unknown type"),
            },
        };
        let whole = match self.constrain.as_deref() {
            None | Some("answer") => false,
            Some("all") => true,
            _ => return bad("constrain is either answer or all"),
        };
        let of_schema = self.lenient
            || self.ordered_keys
            || self.standard_defaults
            || self.json_spaces.is_some();
        if self.json_spaces.is_some_and(|n| n > 256) {
            return bad("json_spaces is at most 256");
        }
        let options = Schema {
            lenient: self.lenient,
            ordered: self.ordered_keys,
            standard: self.standard_defaults,
            spaces: self.json_spaces.unwrap_or(Schema::default().spaces),
        };
        let ((grammar, ignored), json) = match (&self.grammar, &self.json_schema, format) {
            (None, None, None) => {
                if whole || of_schema || !self.grammar_triggers.is_empty() {
                    return bad("options of a grammar without a grammar");
                }
                return Ok(None);
            }
            (Some(g), None, None) => ((Grammar::gbnf(g, &*v)?, vec![]), false),
            (None, Some(s), None) | (None, None, Some(s)) => {
                (Grammar::json(s, options, &*v)?, true)
            }
            _ => return bad("only one of grammar, json_schema and response_format is possible"),
        };
        if !json && of_schema {
            return bad(
                "lenient, ordered_keys, standard_defaults and json_spaces belong to a schema",
            );
        }
        let mut r = Rules::free(grammar, v, ignored);
        r.think = r.think.filter(|_| !whole);
        r.layout = json.then(Layout::default);
        r.lazy = !self.grammar_triggers.is_empty();
        r.triggers(&self.grammar_triggers)?;
        Ok(Some(r))
    }
}

impl Rules {
    /// For everything after the thinking part.
    pub(super) fn free(grammar: Grammar, v: Arc<dyn Vocabulary>, ignored: Vec<String>) -> Self {
        Self {
            grammar,
            think: v.named("[THINK]").zip(v.named("[/THINK]")),
            v,
            tokens: vec![],
            search: None,
            lazy: false,
            layout: None,
            ignored,
        }
    }
    fn triggers(&mut self, all: &[Json]) -> Result<(), Error> {
        if all.len() > TRIGGERS {
            return bad("more than 64 triggers");
        }
        let mut find = vec![];
        for t in all {
            let start = self.grammar.start;
            let m = &mut self.grammar.matcher;
            m.left = POSITION_WORK;
            match t {
                Json::Number(n) => match n.parse() {
                    Ok(id) if (id as usize) < self.v.size() && !self.v.ends(id) => {
                        if m.token(start, id, self.v.text(id))? == DEAD {
                            return bad("the grammar can't start with this trigger");
                        }
                        self.tokens.push(id);
                    }
                    _ => return bad("a trigger is not a token"),
                },
                Json::Text(t) if (1..=256).contains(&t.len()) => {
                    if t.bytes().try_fold(start, |at, b| m.step(at, b))? == DEAD {
                        return bad("the grammar can't start with this trigger");
                    }
                    find.push(Expr::Text(t.clone()));
                }
                t => match get(t, "pattern") {
                    Some(Json::Text(p)) => find.push(pattern::search(p)?),
                    _ => {
                        return bad(
                            "a trigger is a text of up to 256 bytes, a token ID or a pattern",
                        )
                    }
                },
            }
        }
        if !find.is_empty() {
            let source = Source {
                rules: vec![Expr::Alt(find)],
                objects: vec![],
            };
            self.search = Some(Matcher::new(Arc::new(compile(&source, 0)?))?);
        }
        Ok(())
    }
    /// Keep the layout up to date with a token that led to `now`.
    fn note(&self, layout: &mut Option<Layout>, now: &State, token: u32) {
        if let (Some(l), State::Grammar(_)) = (&mut *layout, now) {
            match self.v.text(token) {
                Some(t) => l.read(t),
                None => layout.clone_from(&self.layout),
            }
        }
    }
    /// Start an answer to this prompt.
    pub fn answer(&self, prompt: &[u32]) -> Constraint {
        let open = self.think.and_then(|(think, answer)| {
            let last = prompt.iter().rev().find(|&&t| t == think || t == answer)?;
            Some(*last == think)
        });
        let mut c = Constraint {
            rules: self.clone(),
            now: State::Over,
            ahead: None,
            counts: Counts::default(),
            read: 0,
            layout: self.layout.clone(),
        };
        c.now = match open {
            Some(true) => State::Thinking,
            // The prompt may have ended the thinking part.
            Some(false) => c.open(),
            None if self.think.is_some() => State::Begin,
            None => c.open(),
        };
        c
    }
}

/// Counts for the report. Nothing of the grammar or the answer.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct Counts {
    /// Tokens the model chose.
    pub checked: u64,
    /// Those that did not fit.
    pub replaced: u64,
    /// Guesses dropped before the model saw them.
    pub cut: u64,
    /// Guesses made from the grammar.
    pub made: u64,
    /// Most parallel states.
    pub states: usize,
    pub work: u64,
}

#[derive(Clone, Debug, PartialEq)]
enum State {
    /// Nothing written yet: thinking or the answer.
    Begin,
    Thinking,
    /// Free text before a trigger: its last bytes, and for every place where
    /// a trigger may have begun the distance from the end and the state.
    Waiting {
        tail: Vec<u8>,
        runs: Vec<(usize, u32)>,
    },
    Grammar(u32),
    Over,
}

pub struct Constraint {
    rules: Rules,
    /// After all accepted tokens.
    now: State,
    /// After the last choice, with the position of the next one.
    ahead: Option<(usize, State)>,
    pub(super) counts: Counts,
    /// Accepted tokens.
    read: u64,
    layout: Option<Layout>,
}

impl Constraint {
    fn open(&self) -> State {
        match self.rules.lazy {
            true => State::Waiting {
                tail: vec![],
                runs: vec![],
            },
            false => State::Grammar(self.rules.grammar.start),
        }
    }
    /// The state after a token, None if it does not fit.
    fn after(&mut self, from: &State, token: u32) -> Result<Option<State>, Error> {
        let ends = self.rules.v.ends(token);
        Ok(match from {
            State::Over => None,
            State::Begin => match self.rules.think {
                Some((think, _)) if token == think => Some(State::Thinking),
                _ => {
                    let open = self.open();
                    self.after(&open, token)?
                }
            },
            // The answer is still missing.
            State::Thinking if ends => None,
            State::Thinking => Some(match self.rules.think {
                Some((_, answer)) if token == answer => self.open(),
                _ => State::Thinking,
            }),
            State::Waiting { .. } if ends => Some(State::Over),
            State::Waiting { tail, runs } => return self.wait(tail.clone(), runs.clone(), token),
            &State::Grammar(at) => {
                let m = &mut self.rules.grammar.matcher;
                if ends {
                    return Ok(m.ends(at).then_some(State::Over));
                }
                let to = m.token(at, token, self.rules.v.text(token))?;
                (to != DEAD).then_some(State::Grammar(to))
            }
        })
    }
    fn wait(
        &mut self,
        mut tail: Vec<u8>,
        mut runs: Vec<(usize, u32)>,
        token: u32,
    ) -> Result<Option<State>, Error> {
        let r = &mut self.rules;
        let g = &mut r.grammar;
        let text = r.v.text(token);
        if r.tokens.contains(&token) {
            let to = g.matcher.token(g.start, token, text)?;
            return Ok((to != DEAD).then_some(State::Grammar(to)));
        }
        let (Some(text), Some((search, start))) = (text, &mut r.search) else {
            // A control token interrupts every text.
            return Ok(Some(State::Waiting {
                tail: vec![],
                runs: vec![],
            }));
        };
        for (i, &b) in text.iter().enumerate() {
            tail.push(b);
            runs.push((0, *start));
            let mut next = vec![];
            for (n, at) in runs {
                search.left = POSITION_WORK;
                let to = search.step(at, b)?;
                if search.ends(to) {
                    // The first one that ends, and of these the longest.
                    let from = tail.len() - n - 1;
                    let bytes = tail[from..].iter().chain(&text[i + 1..]);
                    let to = bytes
                        .copied()
                        .try_fold(g.start, |at, b| g.matcher.step(at, b))?;
                    return Ok((to != DEAD).then_some(State::Grammar(to)));
                }
                if to != DEAD {
                    next.push((n + 1, to));
                }
            }
            runs = next;
            let need = runs.first().map_or(0, |r| r.0);
            tail.drain(..tail.len() - need);
        }
        Ok(Some(State::Waiting { tail, runs }))
    }
    fn at(&self, position: usize) -> State {
        match &self.ahead {
            Some((p, s)) if *p == position => s.clone(),
            _ => self.now.clone(),
        }
    }

    pub fn fits(&mut self, token: u32) -> Result<bool, Error> {
        let now = self.now.clone();
        Ok(self.after(&now, token)?.is_some())
    }
    /// Full work for the next position. What the last one used counts for the
    /// answer.
    fn position(&mut self) {
        let left = &mut self.rules.grammar.matcher.left;
        self.counts.work += POSITION_WORK - std::mem::replace(left, POSITION_WORK);
    }
    /// Look at guesses with work of their own, so that they never take any
    /// from the answer.
    fn aside<T>(&mut self, look: impl FnOnce(&mut Self) -> T) -> T {
        let left = std::mem::replace(&mut self.rules.grammar.matcher.left, POSITION_WORK);
        let out = look(self);
        self.rules.grammar.matcher.left = left;
        out
    }
    /// How many of these guesses are worth checking. Those that would take
    /// too much work are not.
    pub fn keep(&mut self, guesses: &[u32]) -> Result<usize, Error> {
        self.aside(|c| c.kept(guesses))
    }
    fn kept(&mut self, guesses: &[u32]) -> Result<usize, Error> {
        let mut state = self.now.clone();
        let mut n = 0;
        for &t in guesses {
            // The row before an end already decides it, and nothing can
            // follow it: a guess would ask for a token there.
            if self.rules.v.ends(t) {
                return Ok(n);
            }
            // The model decides, so running into a limit here is no error.
            match self.after(&state, t) {
                Ok(Some(next)) => state = next,
                _ => break,
            }
            n += 1;
        }
        self.counts.cut += (guesses.len() - n) as u64;
        Ok(n)
    }
    /// Improve the guesses of a drafter, at most `most` in all: where the
    /// grammar leaves hardly any choice its text goes first, then everything
    /// that fits, then once more the text of the grammar.
    pub fn draft(&mut self, guesses: &[u32], most: usize) -> Result<Vec<u32>, Error> {
        let mut all = self.aside(|c| c.forced(&[], most));
        self.counts.made += all.len() as u64;
        if guesses.starts_with(&all) {
            self.counts.made -= all.len() as u64;
            all = guesses[..guesses.len().min(most)].to_vec();
        }
        let n = self.keep(&all)?;
        if n < all.len() {
            all.truncate(n);
            return Ok(all);
        }
        let more = self.aside(|c| c.forced(&all, most - n));
        self.counts.made += more.len() as u64;
        all.extend(more);
        Ok(all)
    }
    /// Tokens behind these, which all fit: text that the grammar leaves
    /// hardly any choice about.
    fn forced(&mut self, kept: &[u32], most: usize) -> Vec<u32> {
        if most == 0 {
            return vec![];
        }
        let (mut state, mut layout) = (self.now.clone(), self.layout.clone());
        for &t in kept {
            let Ok(Some(next)) = self.after(&state, t) else {
                return vec![];
            };
            self.rules.note(&mut layout, &next, t);
            state = next;
        }
        let State::Grammar(at) = state else {
            return vec![];
        };
        let r = &mut self.rules;
        let m = &mut r.grammar.matcher;
        let mut out = guesses(m, at, layout, &r.layout, &*r.v, most);
        out.truncate(most);
        // The text fits, so its tokens do too, unless the grammar also
        // names tokens.
        for (n, &t) in out.iter().enumerate() {
            match self.after(&state, t) {
                Ok(Some(next)) => state = next,
                _ => {
                    out.truncate(n);
                    break;
                }
            }
        }
        out
    }
    /// The model's choice if it fits, otherwise the best one that does. Ask in
    /// the order of positions. Nothing is accepted yet.
    pub fn choose<E: From<Error>>(
        &mut self,
        picked: u32,
        position: usize,
        scores: &mut dyn FnMut() -> Result<Vec<u8>, E>,
    ) -> Result<u32, E> {
        if let Some(t) = self.take(picked, position)? {
            return Ok(t);
        }
        let best = self.best(position, &values(&scores()?)?)?;
        self.replace(best, position)?;
        Ok(best)
    }
    /// The best token that fits.
    pub fn best(&mut self, position: usize, scores: &[f32]) -> Result<u32, Error> {
        match self.ranked(position, scores, 1, f32::NEG_INFINITY)?.first() {
            Some(&t) => Ok(t),
            None => bad("no token fits here"),
        }
    }
    /// The choice itself if it fits. Otherwise draw one of `ranked` and call
    /// `replace`.
    pub fn take(&mut self, picked: u32, position: usize) -> Result<Option<u32>, Error> {
        self.counts.checked += 1;
        self.position();
        let from = self.at(position);
        let to = self.after(&from, picked)?;
        let fits = to.is_some();
        if let Some(to) = to {
            self.ahead = Some((position + 1, to));
        }
        Ok(fits.then_some(picked))
    }
    pub fn replace(&mut self, token: u32, position: usize) -> Result<(), Error> {
        self.counts.replaced += 1;
        let from = self.at(position);
        let to = self.after(&from, token)?;
        self.ahead = Some((
            position + 1,
            to.ok_or(Error::Grammar("the token does not fit".into()))?,
        ));
        Ok(())
    }
    /// Up to `most` tokens that fit, best first, with at least this score.
    /// Equal scores: the lower ID first.
    pub fn ranked(
        &mut self,
        position: usize,
        scores: &[f32],
        most: usize,
        least: f32,
    ) -> Result<Vec<u32>, Error> {
        let from = self.at(position);
        let order = |a: &u32, b: &u32| better(scores, *a, *b);
        let all = 0..scores.len() as u32;
        let mut ids: Vec<u32> = all.filter(|&t| scores[t as usize] >= least).collect();
        let mut out = vec![];
        let (mut start, mut size) = (0, 64);
        while start < ids.len() {
            let rest = &mut ids[start..];
            let n = size.min(rest.len());
            if n < rest.len() {
                rest.select_nth_unstable_by(n, order);
            }
            rest[..n].sort_unstable_by(order);
            for &t in &rest[..n] {
                if out.len() == most {
                    return Ok(out);
                }
                if self.after(&from, t)?.is_some() {
                    out.push(t);
                }
            }
            start += n;
            size *= 32;
        }
        Ok(out)
    }
    /// A token became part of the answer.
    pub fn accept(&mut self, token: u32) -> Result<(), Error> {
        self.ahead = None;
        self.position();
        let now = std::mem::replace(&mut self.now, State::Over);
        let to = self.after(&now, token)?;
        let mut to = to.ok_or(Error::Grammar("the token does not fit".into()))?;
        self.rules.note(&mut self.layout, &to, token);
        let m = &mut self.rules.grammar.matcher;
        if let State::Grammar(at) = &mut to {
            *at = m.tidy(*at);
            self.counts.states = self.counts.states.max(m.live(*at));
        }
        self.now = to;
        self.position();
        self.read += 1;
        if self.counts.work > ANSWER_WORK + self.read * TOKEN_WORK {
            return Err(Error::Limit(super::ANSWER_WORK));
        }
        Ok(())
    }
    /// Only an end token can follow.
    pub fn must_end(&self) -> bool {
        matches!(self.now, State::Grammar(at) if self.rules.grammar.matcher.only_ends(at))
    }
    /// Whether the answer is a whole one. Free text without a trigger is.
    pub fn complete(&self) -> bool {
        match self.now {
            State::Begin | State::Thinking => false,
            State::Waiting { .. } | State::Over => true,
            State::Grammar(at) => self.rules.grammar.matcher.ends(at),
        }
    }
    #[cfg(test)]
    pub(super) fn now(&self) -> String {
        format!("{:?}", self.now)
    }
    pub fn counts(&self) -> Counts {
        self.counts
    }
}
fn better(scores: &[f32], a: u32, b: u32) -> Ordering {
    let (x, y) = (scores[a as usize], scores[b as usize]);
    y.total_cmp(&x).then(a.cmp(&b))
}
/// A row of scores as it comes from the card.
pub fn values(row: &[u8]) -> Result<Vec<f32>, Error> {
    let all: Vec<f32> = row
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    if all.is_empty() || !all.iter().all(|v| v.is_finite()) {
        return Err(Error::Limit("incomplete or nonfinite scores"));
    }
    Ok(all)
}
