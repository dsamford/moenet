//! Calls of a model that writes `[TOOL_CALLS]name[ARGS]{...}` with two control
//! tokens, once or several times.
use super::drafts::Layout;
use super::json::Json;
use super::program::{Expr, Source};
use super::{schema, Error, Grammar, Rules, Schema, Vocabulary};
use std::sync::Arc;

const TOOLS: usize = 128;

pub struct Tool {
    pub name: String,
    /// The schema of the arguments. None: no arguments.
    pub parameters: Option<Json>,
    /// Refuse a schema that can't be enforced in full.
    pub strict: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice<'a> {
    /// Text or calls.
    Auto,
    /// At least one call.
    Required,
    /// A call of this one.
    Named(&'a str),
}

fn bad<T>(what: &str) -> Result<T, Error> {
    Err(Error::Grammar(format!("tools: {what}")))
}
/// The same expression after `rules` and `objects` others.
fn shift(e: &mut Expr, rules: usize, objects: usize) {
    match e {
        Expr::Rule(n) => *n += rules,
        Expr::Members(n) => *n += objects,
        Expr::Seq(all) | Expr::Alt(all) => all.iter_mut().for_each(|e| shift(e, rules, objects)),
        Expr::Repeat(e, ..) => shift(e, rules, objects),
        Expr::Empty | Expr::Chars(_) | Expr::Text(_) | Expr::Token { .. } | Expr::Edge(_) => {}
    }
}
fn join(all: &mut Source, mut more: Source) {
    let (rules, objects) = (all.rules.len(), all.objects.len());
    for e in &mut more.rules {
        shift(e, rules, objects);
    }
    for o in &mut more.objects {
        let members = o.members.iter_mut().map(|m| &mut m.0);
        for e in members.chain(&mut o.other).chain(&mut o.space) {
            shift(e, rules, objects);
        }
    }
    all.rules.append(&mut more.rules);
    all.objects.append(&mut more.objects);
}
/// Arguments are always an object.
fn object(parameters: Option<&Json>) -> Result<Json, Error> {
    let kind = || ("type".to_string(), Json::Text("object".into()));
    match parameters {
        None => Ok(Json::Object(vec![
            kind(),
            ("additionalProperties".into(), Json::Bool(false)),
        ])),
        Some(Json::Object(all)) => {
            let mut all = all.clone();
            let is = |t: &Json| matches!(t, Json::Text(t) if t == "object");
            match all.iter_mut().find(|m| m.0 == "type") {
                None => all.push(kind()),
                Some((_, t)) if is(t) => {}
                Some((_, Json::List(any))) if any.iter().any(is) => {
                    all.retain(|m| m.0 != "type");
                    all.push(kind());
                }
                _ => return bad("the arguments must be an object"),
            }
            Ok(Json::Object(all))
        }
        _ => bad("parameters is not a schema"),
    }
}

impl Rules {
    /// Names and arguments follow the tools. Text and thinking stay free.
    pub fn tools(
        tools: &[Tool],
        choice: Choice,
        parallel: bool,
        v: Arc<dyn Vocabulary>,
    ) -> Result<Self, Error> {
        let marks = v.named("[TOOL_CALLS]").zip(v.named("[ARGS]"));
        let Some((call, args)) = marks else {
            return bad("this model has no tokens for calls");
        };
        if tools.is_empty() || tools.len() > TOOLS {
            return bad("use 1 to 128 tools");
        }
        let token = |t| Expr::Token {
            ids: vec![(t, t)],
            not: false,
        };
        let (mut source, mut calls, mut ignored) = (Source::default(), vec![], vec![]);
        for (i, t) in tools.iter().enumerate() {
            let plain = |c: u8| c.is_ascii_alphanumeric() || b"_-.".contains(&c);
            if t.name.is_empty() || t.name.len() > 64 || !t.name.bytes().all(plain) {
                return bad("a name has 1 to 64 letters, digits, _, - and .");
            }
            if tools[..i].iter().any(|o| o.name == t.name) {
                return bad("two have the same name");
            }
            if matches!(choice, Choice::Named(n) if n != t.name) {
                continue;
            }
            let options = Schema {
                lenient: !t.strict,
                ..Schema::default()
            };
            let (more, root, names) = schema::parse(&object(t.parameters.as_ref())?, options)?;
            let root = root + source.rules.len();
            join(&mut source, more);
            calls.push(Expr::Seq(vec![
                token(call),
                Expr::Text(t.name.clone()),
                token(args),
                Expr::Rule(root),
            ]));
            ignored.extend(names);
        }
        if calls.is_empty() {
            return bad("the chosen one is missing");
        }
        let most = if parallel { TOOLS as u32 } else { 1 };
        source
            .rules
            .push(Expr::Repeat(Box::new(Expr::Alt(calls)), 1, most));
        ignored.sort_unstable();
        ignored.dedup();
        ignored.truncate(32);
        let grammar = Grammar::new(&source, source.rules.len() - 1, &*v)?;
        let mut r = Self::free(grammar, v, ignored);
        r.layout = Some(Layout::spaced());
        if choice == Choice::Auto {
            r.lazy = true;
            r.tokens.push(call);
        }
        Ok(r)
    }
}
