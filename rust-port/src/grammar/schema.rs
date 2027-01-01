//! JSON Schema (draft 2020-12 and the older forms of it) as a grammar. What
//! can't be enforced is refused by name. Keys may come in any order.
use super::json::{quote, Json};
use super::language::{self, Conditions, Language};
use super::matcher::{Matcher, POSITION_WORK};
use super::number::{between, stricter, Bound, DIGITS};
use super::positive::{
    Rewriter, ABSENT, ALL, APART, DONE, EXTRA, HAS, OTHERS, SOME, TYPES, UNLIKE,
};
use super::program::{
    compile, complement, intersect, normal, Class, Expr, Object, Source, UNLIMITED,
};
use super::{pattern, Error, Schema};
use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

const RULES: usize = 1 << 16;
/// Ways through the anyOf, oneOf and $ref of one place.
const WAYS: usize = 1024;
/// Ignored keywords that are returned by name.
const NAMES: usize = 32;
/// Values of multipleOf that are tracked digit by digit.
const STEPS: u64 = 64;

const NULL: u8 = 1;
const BOOL: u8 = 2;
const INTEGER: u8 = 4;
/// Numbers that are not integers.
const REAL: u8 = 8;
const STRING: u8 = 16;
const ARRAY: u8 = 32;
const OBJECT: u8 = 64;
pub(super) const ANY: u8 = 127;
/// Values that the rewritten parts of a schema may have.
const ADDED: usize = 1 << 18;

/// What only describes a value.
const NOTES: &[&str] = &[
    "title",
    "description",
    "default",
    "examples",
    "example",
    "deprecated",
    "readOnly",
    "writeOnly",
    "$schema",
    "$id",
    "id",
    "$comment",
    "$defs",
    "definitions",
    "$anchor",
    "$vocabulary",
    "contentEncoding",
    "contentMediaType",
    "contentSchema",
    "discriminator",
    "strict",
];
const RULE: &[&str] = &[
    "type",
    "enum",
    "const",
    "$ref",
    "allOf",
    "anyOf",
    "oneOf",
    "not",
    "properties",
    "required",
    "additionalProperties",
    "patternProperties",
    "propertyNames",
    "minProperties",
    "maxProperties",
    "items",
    "prefixItems",
    "additionalItems",
    "minItems",
    "maxItems",
    "uniqueItems",
    "contains",
    "minLength",
    "maxLength",
    "pattern",
    "format",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
];
/// Known, but not enforced here.
const OTHER: &[&str] = &[
    "if",
    "then",
    "else",
    "minContains",
    "maxContains",
    "dependentRequired",
    "dependentSchemas",
    "dependencies",
    "unevaluatedProperties",
    "unevaluatedItems",
    "$dynamicRef",
    "$recursiveRef",
    "nullable",
];
const HOST: &str = "[A-Za-z0-9](?:[A-Za-z0-9-]{0,28}[A-Za-z0-9])?(?:\\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,28}[A-Za-z0-9])?){0,7}";
const BYTE: &str = "(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])";
const DATE: &str = "(?:[0-9]{4}-(?:(?:0[13578]|1[02])-(?:0[1-9]|[12][0-9]|3[01])|(?:0[469]|11)-(?:0[1-9]|[12][0-9]|30)|02-(?:0[1-9]|1[0-9]|2[0-8]))|(?:[0-9]{2}(?:0[48]|[2468][048]|[13579][26])|(?:[02468][048]|[13579][26])00)-02-29)";
const TIME: &str = "(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](?:\\.[0-9]{1,9})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])";

/// Whether the standard has this format. Others are notes.
pub(super) fn is_format(name: &str) -> bool {
    format(name).is_some()
}
/// Stricter than the standards in places, never looser.
fn format(name: &str) -> Option<String> {
    let six = |n: usize| format!("(?:[0-9a-fA-F]{{1,4}}:){{{n}}}");
    Some(match name {
        "date" => format!("^{DATE}$"),
        "time" => format!("^{TIME}$"),
        "date-time" => format!("^{DATE}T{TIME}$"),
        "duration" => {
            let time = "T(?:[0-9]{1,9}H(?:[0-9]{1,9}M(?:[0-9]{1,9}S)?)?|[0-9]{1,9}M(?:[0-9]{1,9}S)?|[0-9]{1,9}S)";
            let day = "[0-9]{1,9}D";
            let month = format!("[0-9]{{1,9}}M(?:{day})?");
            format!("^P(?:[0-9]{{1,9}}W|(?:{day}|{month}|[0-9]{{1,9}}Y(?:{month})?)(?:{time})?|{time})$")
        }
        "uuid" => "^[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$".into(),
        "ipv4" => format!("^{BYTE}(?:\\.{BYTE}){{3}}$"),
        "ipv6" => {
            let word = "[0-9a-fA-F]{1,4}";
            let mut all = vec![format!("{}{word}", six(7))];
            for left in 0..8 {
                // At least one group goes into the double colon.
                for right in 0..8 - left {
                    let a = if left == 0 { ":".into() } else { six(left) };
                    let b = if right == 0 {
                        String::new()
                    } else {
                        format!("{}{word}", six(right - 1))
                    };
                    all.push(format!("{a}:{b}"));
                }
            }
            format!("^(?:{})$", all.join("|"))
        }
        "hostname" => format!("^{HOST}$"),
        "idn-hostname" => {
            "^[a-z0-9](?:-?[a-z0-9]){0,29}(?:\\.[a-z0-9](?:-?[a-z0-9]){0,29}){0,7}$".into()
        }
        "email" | "idn-email" => {
            let atom = "[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]{1,15}";
            format!("^{atom}(?:\\.{atom}){{0,3}}@{HOST}$")
        }
        "uri" | "iri" | "uri-reference" | "iri-reference" => {
            let hex = "%[0-9A-Fa-f]{2}";
            let p = format!("(?:[A-Za-z0-9._~!$&'()*+,;=:@-]|{hex})");
            let q = format!("(?:[A-Za-z0-9._~!$&'()*+,;=:@/?-]|{hex})");
            let full = format!("[A-Za-z][A-Za-z0-9+.-]{{0,30}}:(?://(?:{HOST}(?::[0-9]{{1,5}})?)?(?:/{p}*)*|/?{p}+(?:/{p}*)*)");
            let path = match name {
                "uri" | "iri" => full,
                // Without a scheme, the first part of a path has no colon.
                _ => format!(
                    "(?:{full}|//{HOST}(?::[0-9]{{1,5}})?(?:/{p}*)*|(?:/?{}(?:/{p}*)*)?|/)",
                    p.replace(":@", "@") + "+"
                ),
            };
            format!("^{path}(?:\\?{q}*)?(?:#{q}*)?$")
        }
        "uri-template" => {
            let name = "(?:[A-Za-z0-9_]|%[0-9A-Fa-f]{2})+";
            let var = format!("{name}(?:\\.{name})*(?::[1-9][0-9]{{0,3}}|\\*)?");
            format!("^(?:[A-Za-z0-9._~!$&()*+,;=:@/?#-]|%[0-9A-Fa-f]{{2}}|\\{{[+#./;?&]?{var}(?:,{var})*\\}})*$")
        }
        "json-pointer" => "^(?:/(?:[^/~]|~[01])*)*$".into(),
        "relative-json-pointer" => "^(?:0|[1-9][0-9]{0,8})(?:#|(?:/(?:[^/~]|~[01])*)*)$".into(),
        // What all kinds of regular expressions have in common.
        "regex" => {
            let class = "\\[\\^?(?:a-z|A-Z|0-9|[^\\\\\\[\\]^&~|-]|\\\\[dwsDWS\\\\\\[\\].^$-])+\\]";
            let atom = format!(
                "(?:[^\\\\^$.|?*+()\\[\\]{{}}]|\\.|{class}|\\\\[dwsDWS\\\\^$.|?*+()\\[\\]{{}}/])"
            );
            let times = "(?:(?:[*+?]|\\{(?:[1-9][0-9]{0,2}(?:,)?|[01],[1-9][0-9]{0,2}|2,[2-9]|3,[3-9]|[2-9],[1-9][0-9])\\})\\??)?";
            let mut all = format!("(?:{atom}{times}|[$^]|\\\\[bB])*");
            for _ in 0..2 {
                let inner = format!("{all}(?:\\|{all})*");
                all = format!("(?:{atom}{times}|\\((?:\\?:)?{inner}\\){times}|\\(\\?[=!]{inner}\\)|[$^]|\\\\[bB])*");
            }
            format!("^{all}(?:\\|{all})*$")
        }
        _ => return None,
    })
}

fn bad<T>(what: impl Into<String>) -> Result<T, Error> {
    Err(Error::Grammar(format!("schema: {}", what.into())))
}
pub(super) fn get<'a>(s: &'a Json, key: &str) -> Option<&'a Json> {
    match s {
        Json::Object(all) => all.iter().find(|m| m.0 == key).map(|m| &m.1),
        _ => None,
    }
}
fn list<'a>(s: &'a Json, key: &'static str) -> Result<Option<&'a [Json]>, Error> {
    match get(s, key) {
        None => Ok(None),
        Some(Json::List(l)) => Ok(Some(l)),
        _ => bad(format!("{key} is not a list")),
    }
}
fn object<'a>(s: &'a Json, key: &'static str) -> Result<&'a [(String, Json)], Error> {
    match get(s, key) {
        None => Ok(&[]),
        Some(Json::Object(o)) => Ok(o),
        _ => bad(format!("{key} is not an object")),
    }
}
/// A number of items or characters.
fn count(s: &Json, key: &'static str) -> Result<Option<u32>, Error> {
    match get(s, key) {
        None => Ok(None),
        Some(Json::Number(n)) => match n.trim_end_matches(".0").parse::<u64>() {
            Ok(n) => Ok(Some(n.min(UNLIMITED as u64 - 1) as u32)),
            Err(_) => bad(format!("{key} is not a count")),
        },
        _ => bad(format!("{key} is not a count")),
    }
}
/// The strictest pair of limits in all parts.
fn counts(all: &[&Json], low: &'static str, high: &'static str) -> Result<(u32, u32), Error> {
    let (mut min, mut max) = (0, UNLIMITED);
    for s in all {
        min = min.max(count(s, low)?.unwrap_or(0));
        max = max.min(count(s, high)?.unwrap_or(UNLIMITED));
    }
    Ok((min, max))
}
fn kind(v: &Json) -> u8 {
    match v {
        Json::Null => NULL,
        Json::Bool(_) => BOOL,
        Json::Number(n) if n.trim_end_matches(".0").contains('.') => REAL,
        Json::Number(_) => INTEGER,
        Json::Text(_) => STRING,
        Json::List(_) => ARRAY,
        Json::Object(_) => OBJECT,
    }
}
fn named(t: &Json) -> Result<u8, Error> {
    let Json::Text(t) = t else {
        return bad("type is not a name");
    };
    Ok(match &t[..] {
        "null" => NULL,
        "boolean" => BOOL,
        "integer" => INTEGER,
        "number" => INTEGER | REAL,
        "string" => STRING,
        "array" => ARRAY,
        "object" => OBJECT,
        _ => return bad("unknown type"),
    })
}
pub(super) fn kinds(s: &Json) -> Result<Option<u8>, Error> {
    Ok(match get(s, "type") {
        None => None,
        Some(Json::List(l)) => {
            let mut all = 0;
            for t in l {
                all |= named(t)?;
            }
            Some(all)
        }
        Some(t) => Some(named(t)?),
    })
}
/// Equal as JSON values: 1 and 1.0 are the same, the order of keys is free.
fn equal(a: &Json, b: &Json) -> bool {
    match (a, b) {
        (Json::Number(x), Json::Number(y)) => {
            x == y || x.trim_end_matches(".0") == y.trim_end_matches(".0")
        }
        (Json::List(x), Json::List(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| equal(x, y))
        }
        (Json::Object(x), Json::Object(_)) => {
            let Json::Object(y) = b else { return false };
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| get(b, k).is_some_and(|w| equal(v, w)))
        }
        _ => a == b,
    }
}
pub(super) fn text(v: &Json) -> String {
    match v {
        Json::Null => "null".into(),
        Json::Bool(b) => b.to_string(),
        Json::Number(n) => n.trim_end_matches(".0").into(),
        Json::Text(s) => quote(s),
        Json::List(l) => format!("[{}]", l.iter().map(text).collect::<Vec<_>>().join(",")),
        Json::Object(o) => {
            let all: Vec<_> = o
                .iter()
                .map(|(k, v)| format!("{}:{}", quote(k), text(v)))
                .collect();
            format!("{{{}}}", all.join(","))
        }
    }
}
/// Without an effect on what is valid, as far as is known here.
pub(super) fn is_note(key: &str) -> bool {
    NOTES.contains(&key) || !(RULE.contains(&key) || OTHER.contains(&key))
}
pub(super) fn is_true(s: &Json) -> bool {
    match s {
        Json::Bool(b) => *b,
        Json::Object(o) => o.iter().all(|m| NOTES.contains(&&m.0[..])),
        _ => false,
    }
}

/// The part that a $ref names.
pub(super) fn resolve<'a>(root: &'a Json, name: &Json) -> Result<&'a Json, Error> {
    let Json::Text(name) = name else {
        return bad("$ref is not a name");
    };
    let Some(path) = name.strip_prefix('#') else {
        return bad("$ref can only name a part of the same schema");
    };
    let missing = || Error::Grammar("schema: $ref names nothing".into());
    let mut at = root;
    if path.is_empty() {
        return Ok(at);
    }
    for part in path.strip_prefix('/').ok_or_else(missing)?.split('/') {
        let part = percent(part)
            .ok_or_else(missing)?
            .replace("~1", "/")
            .replace("~0", "~");
        at = match at {
            Json::List(l) => part.parse().ok().and_then(|i: usize| l.get(i)),
            at => get(at, &part),
        }
        .ok_or_else(missing)?;
    }
    Ok(at)
}
/// Every schema of the list must hold.
type All<'a> = Vec<&'a Json>;

struct Builder<'a> {
    root: &'a Json,
    options: Schema,
    ignored: BTreeSet<String>,
    source: Source,
    known: HashMap<Vec<usize>, usize>,
    /// Places that have a rule but no content yet.
    todo: Vec<(All<'a>, usize)>,
    classes: HashMap<Class, usize>,
    literals: HashMap<usize, usize>,
    /// Checks of single values and of pairs of parts.
    checks: u32,
    /// The lengths of texts are checked elsewhere.
    any_length: bool,
    /// What the automata of texts may still cost.
    work: usize,
}
struct Members<'a> {
    named: Vec<(&'a str, All<'a>, bool)>,
    /// None if no other key may appear.
    other: Option<All<'a>>,
    /// What the names of other keys must follow, if no key is named.
    names: All<'a>,
    pattern: Option<&'a str>,
    /// Groups of other keys by the patterns that they fit, each a part of
    /// the schema with its pattern. Empty: `other` tells everything.
    patterns: Vec<&'a str>,
    /// What the names of all keys must also follow.
    rules: Vec<Conditions>,
}

fn seq(all: Vec<Expr>) -> Expr {
    Expr::Seq(all)
}
fn word(s: &str) -> Expr {
    Expr::Text(s.into())
}
fn some(e: Expr, min: u32, max: u32) -> Expr {
    Expr::Repeat(Box::new(e), min, max)
}
fn one(c: char) -> Expr {
    Expr::Chars(vec![(c as u32, c as u32)])
}

impl<'a> Builder<'a> {
    fn new(root: &'a Json, options: Schema) -> Self {
        Self {
            root,
            options,
            ignored: BTreeSet::new(),
            source: Source::default(),
            known: HashMap::new(),
            todo: vec![],
            classes: HashMap::new(),
            literals: HashMap::new(),
            checks: 0,
            any_length: false,
            work: language::WORK,
        }
    }
    fn rule(&mut self, e: Expr) -> Result<usize, Error> {
        if self.source.rules.len() >= RULES {
            return Err(Error::Limit("the schema is too large"));
        }
        self.source.rules.push(e);
        Ok(self.source.rules.len() - 1)
    }
    /// Refuse, or ignore if asked to.
    fn without(&mut self, key: &'static str) -> Result<(), Error> {
        if !self.options.lenient {
            return bad(format!("{key} is not supported here"));
        }
        self.ignored.insert(key.into());
        Ok(())
    }
    fn check(&mut self) -> Result<(), Error> {
        self.checks += 1;
        if self.checks > 4096 {
            return Err(Error::Limit("the schema is too large"));
        }
        Ok(())
    }

    // Text

    fn space(&mut self) -> Result<Expr, Error> {
        let most = self.options.spaces;
        self.class_rule(vec![], |_| {
            let blank = vec![(9, 10), (13, 13), (32, 32)];
            some(Expr::Chars(blank), 0, most)
        })
    }
    fn class_rule(&mut self, key: Class, make: impl Fn(&Class) -> Expr) -> Result<Expr, Error> {
        if let Some(&r) = self.classes.get(&key) {
            return Ok(Expr::Rule(r));
        }
        let e = make(&key);
        let r = self.rule(e)?;
        self.classes.insert(key, r);
        Ok(Expr::Rule(r))
    }
    /// One character of a JSON string, escaped or not.
    fn char(&mut self, class: &Class) -> Result<Expr, Error> {
        if class.is_empty() {
            return Ok(Expr::Alt(vec![]));
        }
        self.class_rule(class.clone(), |c| {
            let mut all = vec![plain(c, true)];
            let bmp = intersect(c, &vec![(0, 0xd7ff), (0xe000, 0xffff)]);
            all.extend(bmp.iter().map(|r| seq(vec![word("\\u"), hex(r.0, r.1, 4)])));
            if intersect(c, &vec![(0x10000, 0x10ffff)]) == [(0x10000, 0x10ffff)] {
                let (high, low) = (hex(0xd800, 0xdbff, 4), hex(0xdc00, 0xdfff, 4));
                all.push(seq(vec![word("\\u"), high, word("\\u"), low]));
            }
            Expr::Alt(all)
        })
    }
    fn string(&mut self, min: u32, max: u32) -> Result<Expr, Error> {
        let c = self.char(&complement(vec![]))?;
        Ok(seq(vec![one('"'), some(c, min, max), one('"')]))
    }
    fn pattern(&mut self, text: &str, count: (u32, u32)) -> Result<Expr, Error> {
        let any = self.char(&complement(vec![]))?;
        let any = some(any, 0, UNLIMITED);
        // The parser only reads, so collect its classes first.
        let wanted = std::cell::RefCell::new(vec![]);
        let note = |c: &Class| {
            wanted.borrow_mut().push(c.clone());
            Expr::Empty
        };
        pattern::parse(text, count, &note, &any)?;
        let mut made = HashMap::new();
        for c in wanted.into_inner() {
            if let Entry::Vacant(place) = made.entry(c) {
                let e = self.char(place.key())?;
                place.insert(e);
            }
        }
        let inside = pattern::parse(text, count, &|c| made[c].clone(), &any)?;
        Ok(seq(vec![one('"'), inside, one('"')]))
    }
    /// A string for which `wanted` holds.
    fn language(&mut self, l: &Language, wanted: &dyn Fn(u32) -> bool) -> Result<Expr, Error> {
        let useful = l.useful(wanted);
        if !useful[0] {
            return Ok(Expr::Alt(vec![]));
        }
        let mut rules = vec![0; useful.len()];
        for (i, rule) in rules.iter_mut().enumerate() {
            if useful[i] {
                *rule = self.rule(Expr::Empty)?;
            }
        }
        for (i, next) in l.next.iter().enumerate().filter(|n| useful[n.0]) {
            let mut all = vec![];
            if wanted(l.fits[i]) {
                all.push(one('"'));
            }
            for (class, to) in next.iter().filter(|n| useful[n.1 as usize]) {
                let c = self.char(class)?;
                all.push(seq(vec![c, Expr::Rule(rules[*to as usize])]));
            }
            self.source.rules[rules[i]] = Expr::Alt(all);
        }
        Ok(seq(vec![one('"'), Expr::Rule(rules[0])]))
    }
    /// A string that is none of these names.
    fn other_name(&mut self, names: &mut [Vec<char>], at: usize) -> Result<Expr, Error> {
        names.sort();
        let any = self.char(&complement(vec![]))?;
        let rest = seq(vec![some(any, 0, UNLIMITED), one('"')]);
        let mut all = vec![];
        let mut from = 0;
        if names.first().is_some_and(|n| n.len() == at) {
            from = 1;
        } else {
            all.push(one('"'));
        }
        let mut next = vec![];
        while from < names.len() {
            let c = names[from][at];
            let to = names.partition_point(|n| n.get(at).is_some_and(|d| *d <= c) || n.len() == at);
            let sub = self.other_name(&mut names[from..to], at + 1)?;
            next.push((c as u32, c as u32));
            all.push(seq(vec![plain(&vec![(c as u32, c as u32)], false), sub]));
            from = to;
        }
        all.push(seq(vec![plain(&complement(next), false), rest]));
        let r = self.rule(Expr::Alt(all))?;
        Ok(Expr::Rule(r))
    }
    fn literal(&mut self, v: &Json) -> Result<Expr, Error> {
        let key = v as *const Json as usize;
        if let Some(&r) = self.literals.get(&key) {
            return Ok(Expr::Rule(r));
        }
        let space = self.space()?;
        let e = match v {
            Json::List(l) => {
                let mut all = vec![one('['), space.clone()];
                for (i, v) in l.iter().enumerate() {
                    if i > 0 {
                        all.extend([one(','), space.clone()]);
                    }
                    all.extend([self.literal(v)?, space.clone()]);
                }
                all.push(one(']'));
                seq(all)
            }
            Json::Object(o) => {
                let mut members = vec![];
                for (k, v) in o {
                    members.push((self.member(word(&quote(k)), None, |b| b.literal(v))?, true));
                }
                self.braces(Object {
                    members,
                    ..Object::default()
                })?
            }
            v => word(&text(v)),
        };
        let r = self.rule(e)?;
        self.literals.insert(key, r);
        Ok(Expr::Rule(r))
    }
    fn member(
        &mut self,
        name: Expr,
        value: Option<All<'a>>,
        make: impl FnOnce(&mut Self) -> Result<Expr, Error>,
    ) -> Result<Expr, Error> {
        let space = self.space()?;
        let value = match value {
            Some(all) => self.value(all)?,
            None => make(self)?,
        };
        Ok(seq(vec![name, space.clone(), one(':'), space, value]))
    }
    fn braces(&mut self, mut o: Object) -> Result<Expr, Error> {
        let space = self.space()?;
        o.space = Some(space.clone());
        o.ordered = self.options.ordered;
        self.source.objects.push(o);
        let members = Expr::Members(self.source.objects.len() - 1);
        Ok(seq(vec![one('{'), space.clone(), members, space, one('}')]))
    }

    // Schemas

    /// A value for which all of these hold.
    fn value(&mut self, mut all: All<'a>) -> Result<Expr, Error> {
        all.retain(|s| !is_true(s));
        let mut key: Vec<usize> = all.iter().map(|s| *s as *const Json as usize).collect();
        key.sort_unstable();
        key.dedup();
        if let Some(&r) = self.known.get(&key) {
            return Ok(Expr::Rule(r));
        }
        let r = self.rule(Expr::Empty)?;
        self.known.insert(key, r);
        self.todo.push((all, r));
        Ok(Expr::Rule(r))
    }
    fn run(&mut self) -> Result<(), Error> {
        while let Some((all, r)) = self.todo.pop() {
            let mut out = vec![];
            for way in self.ways(all, true)? {
                out.push(self.way(&way, true)?);
            }
            self.source.rules[r] = Expr::Alt(out);
        }
        Ok(())
    }
    fn target(&self, name: &Json) -> Result<&'a Json, Error> {
        resolve(self.root, name)
    }
    /// Resolve $ref, allOf, anyOf and oneOf. Returns lists of which one must
    /// hold. `strict`: overlapping parts of oneOf are an error.
    fn ways(&mut self, all: All<'a>, strict: bool) -> Result<Vec<All<'a>>, Error> {
        let mut out = vec![];
        // Where a part came from: itself and the number of its parent.
        let mut paths: Vec<(&'a Json, usize)> = vec![];
        let start: Vec<_> = all.into_iter().map(|s| (s, usize::MAX)).collect();
        let mut open: Vec<(Vec<(&'a Json, usize)>, All<'a>)> = vec![(start, vec![])];
        'next: while let Some((mut todo, mut done)) = open.pop() {
            if open.len() + out.len() > WAYS {
                return Err(Error::Limit("the schema has too many combinations"));
            }
            while let Some((s, from)) = todo.pop() {
                match s {
                    Json::Bool(true) => continue,
                    Json::Bool(false) => continue 'next,
                    Json::Object(_) => {}
                    _ => return bad("a part is neither an object nor a boolean"),
                }
                let mut up = from;
                while let Some((p, next)) = paths.get(up) {
                    if std::ptr::eq(*p, s) {
                        // It holds only if it holds.
                        continue 'next;
                    }
                    up = *next;
                }
                if done.iter().any(|d| std::ptr::eq(*d, s)) {
                    continue;
                }
                paths.push((s, from));
                if paths.len() > 64 * WAYS {
                    return Err(Error::Limit("the schema has too many combinations"));
                }
                let from = paths.len() - 1;
                if strict {
                    self.keywords(s)?;
                }
                done.push(s);
                if let Some(name) = get(s, "$ref") {
                    todo.push((self.target(name)?, from));
                }
                for key in ["allOf", ALL] {
                    todo.extend(list(s, key)?.unwrap_or(&[]).iter().map(|s| (s, from)));
                }
                let (any, one) = (list(s, "anyOf")?, list(s, "oneOf")?);
                let mut apart = None;
                if let (Some(one), true) = (one, strict) {
                    if !self.exclusive(one)? {
                        apart = list(s, APART)?;
                        if apart.is_none() {
                            self.without("oneOf with parts that can both hold")?;
                        }
                    }
                }
                let mut ways: Vec<All<'a>> = vec![vec![]];
                let with = |apart: Option<&'a [Json]>, i: usize| apart.and_then(|a| a.get(i));
                for (choice, apart) in [(any, None), (one, apart)] {
                    let Some(choice) = choice else { continue };
                    if ways.len() * choice.len() > WAYS {
                        return Err(Error::Limit("the schema has too many combinations"));
                    }
                    ways = ways
                        .iter()
                        .flat_map(|w| {
                            choice.iter().enumerate().map(move |(i, c)| {
                                let mut w = w.clone();
                                w.push(c);
                                w.extend(with(apart, i));
                                w
                            })
                        })
                        .collect();
                }
                if any.is_some() || one.is_some() {
                    for way in ways.into_iter().rev() {
                        let way = way.into_iter().map(|s| (s, from));
                        open.push((todo.iter().copied().chain(way).collect(), done.clone()));
                    }
                    continue 'next;
                }
            }
            out.push(done);
        }
        Ok(out)
    }
    fn keywords(&mut self, s: &'a Json) -> Result<(), Error> {
        let Json::Object(all) = s else { return Ok(()) };
        let done = list(s, DONE)?.unwrap_or(&[]);
        let done = |key: &str| done.iter().any(|d| matches!(d, Json::Text(d) if d == key));
        for (key, value) in all {
            let key = &key[..];
            // Extensions begin with x-.
            let skip = key.starts_with("x-") || key.starts_with('\0');
            if NOTES.contains(&key) || RULE.contains(&key) || skip || done(key) {
                continue;
            }
            match OTHER.iter().find(|k| **k == key) {
                // Without an effect.
                Some(&"nullable") if *value == Json::Bool(false) => {}
                Some(&("unevaluatedProperties" | "unevaluatedItems")) if is_true(value) => {}
                Some(&("then" | "else" | "minContains" | "maxContains"))
                    if get(s, "if").or(get(s, "contains")).is_none() => {}
                Some(&"minContains") if matches!(value, Json::Number(n) if n == "0" || n == "1") => {
                }
                Some(key) => self.without(key)?,
                // To the standard, a note. The caller gets the name back,
                // since it can be a typing error.
                None => self.note(key),
            }
        }
        Ok(())
    }
    /// Something unknown, without an effect.
    fn note(&mut self, name: &str) {
        if self.ignored.len() < NAMES {
            self.ignored.insert(name.chars().take(40).collect());
        }
    }
    /// Whether no value fits two of these.
    fn exclusive(&mut self, parts: &'a [Json]) -> Result<bool, Error> {
        for (i, a) in parts.iter().enumerate() {
            for b in &parts[i + 1..] {
                self.check()?;
                if self.possible(vec![a, b], 4) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
    /// False only if certainly no value fits.
    fn possible(&mut self, all: All<'a>, depth: u32) -> bool {
        if depth == 0 || self.check().is_err() {
            return true;
        }
        let Ok(ways) = self.ways(all, false) else {
            return true;
        };
        ways.iter()
            .any(|way| self.possible_way(way, depth).unwrap_or(true))
    }
    fn possible_way(&mut self, way: &[&'a Json], depth: u32) -> Result<bool, Error> {
        let mut types = self.types(way)?;
        if let Some(values) = values(way)? {
            let others = others(way)?;
            let left = |v: &&&Json| kind(v) & types != 0 && !others.iter().any(|o| equal(o, v));
            return Ok(values.iter().any(|v| left(&v)));
        }
        if types & OBJECT != 0 {
            let m = self.members(way)?;
            for (_, all, must) in m.named {
                if must && !self.possible(all, depth - 1) {
                    types &= !OBJECT;
                }
            }
        }
        Ok(types != 0)
    }
    fn types(&mut self, way: &[&'a Json]) -> Result<u8, Error> {
        let mut all = ANY;
        let mut told = false;
        for s in way {
            if let Some(k) = kinds(s)? {
                all &= k;
                told = true;
            }
            told |= get(s, "enum").or(get(s, "const")).is_some();
            if let Some(Json::Number(left)) = get(s, TYPES) {
                all &= left.parse().unwrap_or(ANY);
            }
            let done = list(s, DONE)?.unwrap_or(&[]);
            if get(s, "not").is_some() && !done.contains(&Json::Text("not".into())) {
                self.without("not")?;
            }
        }
        if all & (INTEGER | REAL) == REAL {
            // "Not an integer" would need the other numbers only.
            self.without("not")?;
        }
        if told {
            return Ok(all);
        }
        // Without a type the other keywords say what is meant.
        let hints: &[(u8, &[&str])] = &[
            (
                OBJECT,
                &[
                    "properties",
                    "required",
                    "additionalProperties",
                    "patternProperties",
                    "propertyNames",
                    "minProperties",
                    "maxProperties",
                ],
            ),
            (
                ARRAY,
                &[
                    "items",
                    "prefixItems",
                    "minItems",
                    "maxItems",
                    "uniqueItems",
                    "contains",
                ],
            ),
            (STRING, &["minLength", "maxLength", "pattern", "format"]),
            (
                INTEGER | REAL,
                &[
                    "minimum",
                    "maximum",
                    "exclusiveMinimum",
                    "exclusiveMaximum",
                    "multipleOf",
                ],
            ),
        ];
        let mut meant = 0;
        for (k, keys) in hints {
            if way
                .iter()
                .any(|s| keys.iter().any(|key| get(s, key).is_some()))
            {
                meant |= k;
            }
        }
        Ok(if meant == 0 { all } else { all & meant })
    }
    /// One list without choices. `values`: look at enum and const.
    fn way(&mut self, way: &[&'a Json], look: bool) -> Result<Expr, Error> {
        let types = self.types(way)?;
        if let (Some(values), true) = (values(way)?, look) {
            return self.choose(way, types, values);
        }
        let others = others(way)?;
        if others
            .iter()
            .any(|v| kind(v) & types & (INTEGER | REAL | ARRAY | OBJECT) != 0)
        {
            self.without("not")?;
        }
        let mut out = vec![];
        for (t, name) in [(NULL, "null"), (BOOL, "true"), (BOOL, "false")] {
            if types & t != 0 && !others.iter().any(|v| text(v) == name) {
                out.push(word(name));
            }
        }
        if types & (INTEGER | REAL) != 0 {
            out.push(self.number(way, types & REAL == 0)?);
        }
        if types & STRING != 0 {
            out.push(self.text(way)?);
        }
        if types & ARRAY != 0 {
            out.push(self.array(way)?);
        }
        if types & OBJECT != 0 {
            out.push(self.object(way)?);
        }
        Ok(Expr::Alt(out))
    }
    fn choose(&mut self, way: &[&'a Json], types: u8, mut values: All<'a>) -> Result<Expr, Error> {
        let others = others(way)?;
        values.retain(|v| kind(v) & types != 0 && !others.iter().any(|o| equal(o, v)));
        let more = |m: &(String, Json)| {
            [UNLIKE, ABSENT, HAS].contains(&&m.0[..])
                || RULE.contains(&&m.0[..])
                    && !matches!(
                        &m.0[..],
                        "type" | "enum" | "const" | "$ref" | "allOf" | "anyOf" | "oneOf" | "not"
                    )
        };
        if !values.is_empty()
            && way
                .iter()
                .any(|s| matches!(s, Json::Object(o) if o.iter().any(more)))
        {
            // Keep the values that fit the rest.
            self.check()?;
            let (min, max) = counts(way, "minLength", "maxLength")?;
            values.retain(|v| match v {
                Json::Text(t) => (min as usize..=max as usize).contains(&t.chars().count()),
                _ => true,
            });
            let mut rest = Builder::new(self.root, self.options);
            rest.checks = self.checks + 64;
            rest.any_length = true;
            rest.work = self.work;
            let e = rest.way(way, false)?;
            let root = rest.rule(e)?;
            rest.run()?;
            self.checks = rest.checks;
            self.work = rest.work;
            self.ignored.append(&mut rest.ignored);
            let program = match compile(&rest.source, root) {
                Err(Error::Grammar(_)) => return Ok(Expr::Alt(vec![])),
                p => Arc::new(p?),
            };
            let (mut m, start) = Matcher::new(program)?;
            let mut kept = vec![];
            for v in values {
                let mut at = start;
                for b in text(v).bytes() {
                    m.left = POSITION_WORK;
                    at = m.step(at, b)?;
                }
                if m.ends(at) {
                    kept.push(v);
                }
            }
            values = kept;
        }
        let all = values
            .into_iter()
            .map(|v| self.literal(v))
            .collect::<Result<_, _>>()?;
        Ok(Expr::Alt(all))
    }
    fn number(&mut self, way: &[&'a Json], whole: bool) -> Result<Expr, Error> {
        let (mut low, mut high) = (None, None);
        let mut steps = vec![];
        for s in way {
            for (key, lower, open) in [
                ("minimum", true, false),
                ("exclusiveMinimum", true, true),
                ("maximum", false, false),
                ("exclusiveMaximum", false, true),
            ] {
                // Draft 4 has true or false here, about the other keyword.
                let old = get(
                    s,
                    if lower {
                        "exclusiveMinimum"
                    } else {
                        "exclusiveMaximum"
                    },
                ) == Some(&Json::Bool(true));
                let bound = match get(s, key) {
                    None | Some(Json::Bool(_)) => continue,
                    Some(Json::Number(n)) => Bound::new(n, open || old),
                    _ => None,
                };
                let Some(bound) = bound else {
                    return bad(format!("{key} is not a number of up to 63 digits"));
                };
                let side = if lower { &mut low } else { &mut high };
                *side = stricter(side.take(), Some(bound), lower);
            }
            if let Some(n) = get(s, "multipleOf") {
                let Json::Number(n) = n else {
                    return bad("multipleOf is not a number");
                };
                steps.push(n.trim_end_matches(".0"));
            }
        }
        let mut places = if whole { 0 } else { DIGITS };
        let mut step = 1;
        for n in steps {
            if let Some(zeros) = n.strip_prefix("0.").and_then(|p| p.strip_suffix('1')) {
                if zeros.bytes().all(|b| b == b'0') {
                    places = places.min(zeros.len() + 1);
                    continue;
                }
            }
            match n.parse::<u64>() {
                Ok(n) if n > 0 && step == 1 => {
                    places = 0;
                    step = n;
                }
                Ok(n) if n == step => {}
                _ => self.without("multipleOf with this value")?,
            }
        }
        if step == 1 {
            if low.is_none() && high.is_none() {
                return Ok(free_number(places));
            }
            return Ok(between(
                &mut self.source,
                low.as_ref(),
                high.as_ref(),
                places,
            ));
        }
        self.multiples(step, low, high)
    }
    fn multiples(
        &mut self,
        step: u64,
        low: Option<Bound>,
        high: Option<Bound>,
    ) -> Result<Expr, Error> {
        if low.is_none() && high.is_none() {
            return self.steps(step);
        }
        let from = low.as_ref().and_then(|l| l.integer(true));
        let to = high.as_ref().and_then(|h| h.integer(false));
        if let (Some(from), Some(to)) = (from, to) {
            let step = step as i128;
            let (from, to) = (
                from.div_euclid(step) + (from.rem_euclid(step) > 0) as i128,
                to.div_euclid(step),
            );
            if to - from < 4096 {
                return Ok(Expr::Alt(
                    (from..=to).map(|n| word(&(n * step).to_string())).collect(),
                ));
            }
        }
        self.without("multipleOf together with minimum or maximum")?;
        Ok(between(&mut self.source, low.as_ref(), high.as_ref(), 0))
    }
    /// Digits that leave a remainder of zero.
    fn steps(&mut self, step: u64) -> Result<Expr, Error> {
        if step > STEPS {
            self.without("multipleOf above 64")?;
            return Ok(free_number(0));
        }
        let first = self.source.rules.len();
        const LONG: usize = 18;
        // One rule for each remainder and number of digits left.
        for left in 0..LONG {
            for r in 0..step {
                let mut all = vec![];
                if r == 0 {
                    all.push(Expr::Empty);
                }
                if left > 0 {
                    for d in 0..10 {
                        let to =
                            first + (left - 1) * step as usize + ((r * 10 + d) % step) as usize;
                        all.push(seq(vec![
                            Expr::Chars(vec![(48 + d as u32, 48 + d as u32)]),
                            Expr::Rule(to),
                        ]));
                    }
                }
                self.rule(Expr::Alt(all))?;
            }
        }
        let mut all = vec![one('0')];
        for d in 1..10 {
            let to = first + (LONG - 1) * step as usize + (d % step) as usize;
            all.push(seq(vec![
                Expr::Chars(vec![(48 + d as u32, 48 + d as u32)]),
                Expr::Rule(to),
            ]));
        }
        Ok(seq(vec![some(one('-'), 0, 1), Expr::Alt(all)]))
    }
    fn text(&mut self, way: &[&'a Json]) -> Result<Expr, Error> {
        let (mut min, mut max) = counts(way, "minLength", "maxLength")?;
        if self.any_length {
            (min, max) = (0, UNLIMITED);
        }
        let mut patterns: Vec<String> = vec![];
        for s in way {
            match get(s, "pattern") {
                None => {}
                Some(Json::Text(p)) if patterns.contains(p) => {}
                Some(Json::Text(p)) => patterns.push(p.clone()),
                _ => return bad("pattern is not text"),
            }
        }
        let mut formats: Vec<&str> = vec![];
        for s in way {
            match get(s, "format") {
                None => {}
                Some(Json::Text(f)) if formats.contains(&&f[..]) => {}
                Some(Json::Text(f)) => match format(f) {
                    None => self.note(&format!("format {f}")),
                    Some(p) => {
                        formats.push(f);
                        patterns.push(p);
                    }
                },
                _ => return bad("format is not text"),
            }
        }
        if min > max {
            return Ok(Expr::Alt(vec![]));
        }
        let mut unlike = vec![];
        for s in way {
            for p in list(s, UNLIKE)?.unwrap_or(&[]) {
                if let Json::Text(p) = p {
                    unlike.push(language::of(p)?);
                }
            }
        }
        let gone = others(way)?.into_iter().filter_map(|v| match v {
            Json::Text(t) => Some(Expr::Text(t.clone())),
            _ => None,
        });
        let gone: Vec<Expr> = gone.collect();
        if !gone.is_empty() {
            unlike.push(vec![(Expr::Alt(gone), true)]);
        }
        match (&patterns[..], unlike.is_empty()) {
            ([], true) => return self.string(min, max),
            ([p], true) => match self.pattern(p, (min, max)) {
                // The automaton below can do more.
                Err(Error::Grammar(_)) => {}
                e => return e,
            },
            _ => {}
        }
        let mut all = patterns
            .iter()
            .map(|p| language::of(p))
            .collect::<Result<Vec<_>, _>>()?;
        all.extend(unlike);
        let counted = (min, max) != (0, UNLIMITED);
        let wanted = ones(patterns.len()) | (counted as u32) << all.len();
        match Language::new(&all, (min, max), &mut self.work) {
            Ok(l) => self.language(&l, &|fits| fits == wanted),
            Err(Error::Limit(_)) if self.options.lenient && counted && patterns.len() == 1 => {
                self.without("minLength and maxLength with this pattern")?;
                self.pattern(&patterns[0], (0, UNLIMITED))
            }
            Err(e) => Err(e),
        }
    }
    fn array(&mut self, way: &[&'a Json]) -> Result<Expr, Error> {
        let (mut min, mut max) = counts(way, "minItems", "maxItems")?;
        let space = self.space()?;
        let close = |e: Expr| seq(vec![one('['), space.clone(), e, space.clone(), one(']')]);
        if min > max {
            return Ok(Expr::Alt(vec![]));
        }
        let first = |s: &'a Json| -> Result<&'a [Json], Error> {
            Ok(match list(s, "prefixItems")? {
                Some(l) => l,
                // Before draft 2020-12.
                None => match get(s, "items") {
                    Some(Json::List(l)) => l,
                    _ => &[],
                },
            })
        };
        let rest = |s: &'a Json| match get(s, "items") {
            Some(Json::List(_)) => get(s, "additionalItems"),
            other => other,
        };
        let mut head = 0;
        // What at least one item must match.
        let mut some_of: All<'a> = vec![];
        for s in way {
            head = head.max(first(s)?.len());
            let least = get(s, "minContains");
            if !matches!(least, Some(Json::Number(n)) if n == "0") {
                some_of.extend(get(s, "contains"));
            }
            some_of.extend(list(s, SOME)?.unwrap_or(&[]));
        }
        if some_of.len() > 1 || !some_of.is_empty() && head > 0 {
            self.without("contains beside another contains or prefixItems")?;
            some_of.clear();
        }
        if head > 0 && !self.options.standard && !way.iter().any(|s| rest(s).is_some()) {
            // As in llama.cpp: exactly these entries.
            max = max.min(head as u32);
            if !way.iter().any(|s| get(s, "minItems").is_some()) {
                min = max;
            }
        }
        let mut items = vec![];
        for i in 0..=head {
            let mut all = vec![];
            for s in way {
                match first(s)?.get(i) {
                    Some(item) => all.push(item),
                    None => all.extend(rest(s)),
                }
            }
            items.push(all);
        }
        if way
            .iter()
            .any(|s| get(s, "uniqueItems") == Some(&Json::Bool(true)))
            && max > 1
        {
            if let (0, [all], []) = (head, &items[..], &some_of[..]) {
                let ways = self.ways(all.clone(), true)?;
                if let [way] = &ways[..] {
                    if let Some(mut values) = values(way)? {
                        let mut kept: All<'a> = vec![];
                        values.retain(|v| {
                            let new = !kept.iter().any(|k| equal(k, v));
                            if new {
                                kept.push(v);
                            }
                            new
                        });
                        let mut members = vec![];
                        for v in values {
                            members.push((self.choose(way, ANY, vec![v])?, false));
                        }
                        self.source.objects.push(Object {
                            members,
                            space: Some(space.clone()),
                            count: Some((min, max)),
                            ..Object::default()
                        });
                        return Ok(close(Expr::Members(self.source.objects.len() - 1)));
                    }
                }
            }
            self.without("uniqueItems without a list of values")?;
        }
        let comma = seq(vec![space.clone(), one(','), space.clone()]);
        if let [found] = some_of[..] {
            let all = items.remove(0);
            let item = self.value(all.clone())?;
            let found = self.value([all, vec![found]].concat())?;
            return Ok(close(self.containing(item, found, comma, min, max)?));
        }
        let mut made = vec![];
        for all in items {
            made.push(self.value(all)?);
        }
        let last = made.pop().unwrap_or(Expr::Empty);
        let len = made.len() as u32;
        if len == 0 {
            return Ok(close(listed(last, &comma, min, max)));
        }
        let more = seq(vec![comma.clone(), last]);
        let mut tail = if max > len {
            some(more, min.saturating_sub(len), max.saturating_sub(len))
        } else {
            Expr::Empty
        };
        for (i, e) in made.into_iter().enumerate().rev() {
            let i = i as u32;
            if i >= max {
                continue;
            }
            let start = if i == 0 { Expr::Empty } else { comma.clone() };
            tail = some(seq(vec![start, e, tail]), (i < min) as u32, 1);
            // Long lists must not nest.
            tail = Expr::Rule(self.rule(tail)?);
        }
        Ok(close(tail))
    }
    /// Items of which at least one is `found`.
    fn containing(
        &mut self,
        item: Expr,
        found: Expr,
        comma: Expr,
        min: u32,
        max: u32,
    ) -> Result<Expr, Error> {
        let before = seq(vec![item.clone(), comma.clone()]);
        let after = seq(vec![comma, item]);
        let (fixed, open) = match max {
            UNLIMITED => (min.saturating_sub(1), true),
            _ => (max, false),
        };
        if fixed > 64 {
            self.without("contains with this number of items")?;
        }
        let way = |k: u32, most: u32| {
            let left = min.saturating_sub(k + 1);
            let most_left = if open { max } else { max - k - 1 };
            let end = some(after.clone(), left, most_left);
            seq(vec![some(before.clone(), k, most), found.clone(), end])
        };
        let mut all: Vec<Expr> = (0..fixed.min(64)).map(|k| way(k, k)).collect();
        if open {
            all.push(way(fixed, UNLIMITED));
        }
        Ok(Expr::Alt(all))
    }
    fn members(&mut self, way: &[&'a Json]) -> Result<Members<'a>, Error> {
        let mut names: Vec<&'a str> = vec![];
        let mut seen = HashSet::new();
        let mut required = HashSet::new();
        for s in way {
            for key in ["properties", HAS] {
                let all = object(s, key)?.iter().map(|m| &m.0[..]);
                names.extend(all.filter(|n| seen.insert(*n)));
            }
            let extra = list(s, EXTRA)?.unwrap_or(&[]).iter();
            let extra = extra.filter_map(|e| list(e, "names").ok().flatten());
            for n in extra.chain(list(s, ABSENT)?).flatten() {
                if let Json::Text(n) = n {
                    names.extend(Some(&n[..]).filter(|n| seen.insert(*n)));
                }
            }
        }
        for s in way {
            // Draft 3 has true or false here, about the value itself.
            for n in list(s, "required")?.unwrap_or(&[]) {
                let Json::Text(n) = n else {
                    return bad("required is not a list of names");
                };
                required.insert(&n[..]);
                if seen.insert(n) {
                    names.push(n);
                }
            }
        }
        // propertyNames with a list of names names the members.
        let mut keys: All<'a> = way
            .iter()
            .filter_map(|s| get(s, "propertyNames"))
            .filter(|s| !is_true(s))
            .collect();
        let mut closed = false;
        if let [only] = keys[..] {
            if let Some(allowed) = values(&[only])? {
                let allowed: Vec<&'a str> = allowed
                    .iter()
                    .filter_map(|v| {
                        if let Json::Text(t) = v {
                            Some(&t[..])
                        } else {
                            None
                        }
                    })
                    .collect();
                names.retain(|n| allowed.contains(n) || required.contains(n));
                if required.iter().any(|n| !allowed.contains(n)) {
                    names.clear();
                    return Ok(Members {
                        named: vec![("", vec![&Json::Bool(false)], true)],
                        other: None,
                        names: vec![],
                        pattern: None,
                        patterns: vec![],
                        rules: vec![],
                    });
                }
                names.extend(allowed.into_iter().filter(|n| seen.insert(n)));
                closed = true;
                keys.clear();
            }
        }
        let mut pattern = None;
        let mut patterns: Vec<&'a str> = vec![];
        let mut other = vec![];
        for s in way {
            let own = object(s, "patternProperties")?;
            let more = get(s, "additionalProperties");
            other.extend(more);
            match own {
                [] => {}
                [(p, value)]
                    if names.is_empty()
                        && keys.is_empty()
                        && pattern.is_none()
                        && more == Some(&Json::Bool(false)) =>
                {
                    other.pop();
                    other.push(value);
                    pattern = Some(&p[..]);
                }
                all => patterns.extend(all.iter().map(|m| &m.0[..])),
            }
        }
        if !patterns.is_empty() {
            // One that was alone in its part of the schema, too.
            patterns.extend(pattern.take());
            patterns.sort_unstable();
            patterns.dedup();
            if patterns.len() > 16 {
                return Err(Error::Limit("an object has too many patternProperties"));
            }
        }
        let plain = names.is_empty() && pattern.is_none() && patterns.is_empty();
        let mut rules = vec![];
        if !plain {
            for s in std::mem::take(&mut keys) {
                match name_rule(s)? {
                    Some(rule) => rules.push(rule),
                    None => self.without("these propertyNames beside other keys")?,
                }
            }
        }
        let parts = patterns.iter().map(|p| language::of(p));
        let mut parts = parts.collect::<Result<Vec<_>, _>>()?;
        parts.extend(rules.iter().cloned());
        let language = Language::new(&parts, (0, UNLIMITED), &mut self.work)?;
        let mut named = vec![];
        for n in names {
            let fits = language.read(n);
            let allowed = fits >> patterns.len() == ones(rules.len());
            let fits: Vec<&str> = (0..patterns.len())
                .filter(|i| fits >> i & 1 == 1)
                .map(|i| patterns[i])
                .collect();
            let mut all = key_values(way, &fits, Some(n))?;
            if !allowed {
                all.push(&Json::Bool(false));
            }
            for s in way {
                all.extend(get(s, HAS).and_then(|h| get(h, n)));
                let gone = list(s, ABSENT)?.unwrap_or(&[]);
                if gone.iter().any(|g| matches!(g, Json::Text(g) if g == n)) {
                    all.push(&Json::Bool(false));
                }
            }
            named.push((n, all, required.contains(n)));
        }
        // As in llama.cpp: a list of properties is complete.
        let listed = way
            .iter()
            .any(|s| matches!(get(s, "properties"), Some(Json::Object(o)) if !o.is_empty()));
        let open = |s: &&Json| {
            get(s, "additionalProperties").is_some() || get(s, "patternProperties").is_some()
        };
        closed |= listed && !self.options.standard && !way.iter().any(open);
        let no = other.iter().any(|s| **s == Json::Bool(false));
        let none = closed || no && patterns.is_empty();
        Ok(Members {
            named,
            other: (!none).then_some(other),
            names: keys,
            pattern,
            patterns,
            rules,
        })
    }
    fn object(&mut self, way: &[&'a Json]) -> Result<Expr, Error> {
        let (mut min, max) = counts(way, "minProperties", "maxProperties")?;
        let mut extra = vec![];
        for s in way {
            for e in list(s, EXTRA)?.unwrap_or(&[]) {
                let names = list(e, "names")?.unwrap_or(&[]);
                let value = get(e, "value").unwrap_or(&Json::Bool(true));
                extra.push((names, value));
            }
        }
        let m = self.members(way)?;
        if m.named.is_empty() && !extra.is_empty() {
            if extra.iter().any(|e| !is_true(e.1)) {
                self.without("oneOf with parts that can both hold")?;
            }
            extra.clear();
            min = min.max(1);
        }
        if min > max {
            return Ok(Expr::Alt(vec![]));
        }
        let space = self.space()?;
        let (mut split, mut splits) = (None, None);
        if m.patterns.len() + m.rules.len() > 0 && m.other.is_some() {
            splits = Some((m.patterns.clone(), m.rules.clone()));
            let named: Vec<&str> = m.named.iter().map(|n| n.0).collect();
            split = Some(self.split(way, &m.patterns, m.rules, &named, &[])?);
        }
        if m.named.is_empty() {
            if let Some(e) = split {
                let comma = seq(vec![space.clone(), one(','), space.clone()]);
                let all = listed(e, &comma, min, max);
                return Ok(seq(vec![one('{'), space.clone(), all, space, one('}')]));
            }
            let Some(value) = m.other else {
                let e = seq(vec![one('{'), space, one('}')]);
                return Ok(if min == 0 { e } else { Expr::Alt(vec![]) });
            };
            let name = match m.pattern {
                Some(p) => match self.pattern(p, (0, UNLIMITED)) {
                    Err(Error::Grammar(_)) => {
                        let all = [language::of(p)?];
                        let l = Language::new(&all, (0, UNLIMITED), &mut self.work)?;
                        self.language(&l, &|fits| fits == 1)?
                    }
                    name => name?,
                },
                None if m.names.is_empty() => self.string(0, UNLIMITED)?,
                None => {
                    let mut out = vec![];
                    for way in self.ways(m.names, true)? {
                        out.push(match (values(&way)?, self.types(&way)? & STRING) {
                            (_, 0) => Expr::Alt(vec![]),
                            (Some(v), _) => self.choose(&way, STRING, v)?,
                            _ => self.text(&way)?,
                        });
                    }
                    Expr::Alt(out)
                }
            };
            let e = self.member(name, Some(value), |_| Ok(Expr::Empty))?;
            let comma = seq(vec![space.clone(), one(','), space.clone()]);
            let all = listed(e, &comma, min, max);
            return Ok(seq(vec![one('{'), space.clone(), all, space, one('}')]));
        }
        let mut members = vec![];
        let mut names = vec![];
        // A key that must be there anyway can be the one that is wanted.
        let may = |e: &(&[Json], &Json), name: &str| {
            !(e.0.iter()).any(|n| matches!(n, Json::Text(n) if n == name))
        };
        extra.retain(|e| !is_true(e.1) || !m.named.iter().any(|n| n.2 && may(e, n.0)));
        // Who provides each of them: a named key, or one other key for all.
        let mut picks: Vec<Vec<Option<usize>>> = vec![vec![]];
        for e in &extra {
            let can = (0..m.named.len())
                .filter(|&i| may(e, m.named[i].0))
                .map(Some);
            let can: Vec<_> = can.chain(m.other.iter().map(|_| None)).collect();
            if picks.len() * can.len() > 256 {
                self.without("oneOf with this many keys")?;
                picks = vec![vec![]];
                extra.clear();
                break;
            }
            let more = picks
                .iter()
                .flat_map(|p| can.iter().map(move |&c| [&p[..], &[c]].concat()));
            picks = more.collect();
        }
        let all_named = m.named.clone();
        for (name, all, must) in m.named {
            if name.chars().count() > 512 {
                return Err(Error::Limit("a name in the schema is too long"));
            }
            names.push(name.chars().collect());
            members.push((
                self.member(word(&quote(name)), Some(all), |_| Ok(Expr::Empty))?,
                must,
            ));
        }
        let named: Vec<&str> = all_named.iter().map(|n| n.0).collect();
        let others = m.other.clone();
        // Other keys are not counted, so an upper limit leaves them out.
        let other = match m.other {
            Some(_) if max == UNLIMITED && split.is_some() => split,
            Some(all) if max == UNLIMITED => {
                let name = seq(vec![one('"'), self.other_name(&mut names, 0)?]);
                Some(self.member(name, Some(all), |_| Ok(Expr::Empty))?)
            }
            _ => None,
        };
        let mut ways = vec![];
        for pick in picks {
            let mut members = members.clone();
            for (i, (name, all, _)) in all_named.iter().enumerate() {
                let wanted = pick.iter().zip(&extra).filter(|p| *p.0 == Some(i));
                let more: All<'a> = wanted.map(|p| p.1 .1).collect();
                if more.is_empty() {
                    continue;
                }
                members[i].1 = true;
                if more.iter().any(|s| !is_true(s)) {
                    let all = [&all[..], &more].concat();
                    let name = word(&quote(name));
                    members[i].0 = self.member(name, Some(all), |_| Ok(Expr::Empty))?;
                }
            }
            let wanted = pick.iter().zip(&extra).filter(|p| p.0.is_none());
            let more: All<'a> = wanted.map(|p| p.1 .1).collect();
            if !more.is_empty() {
                let key = match (&splits, &others) {
                    (Some((patterns, rules)), _) => {
                        self.split(way, patterns, rules.clone(), &named, &more)?
                    }
                    (None, all) => {
                        let all = [&all.clone().unwrap_or_default()[..], &more].concat();
                        let name = seq(vec![one('"'), self.other_name(&mut names, 0)?]);
                        self.member(name, Some(all), |_| Ok(Expr::Empty))?
                    }
                };
                members.push((key, true));
            }
            ways.push(self.braces(Object {
                members,
                other: other.clone(),
                count: Some((min, max)),
                ..Object::default()
            })?);
        }
        Ok(match ways.len() {
            1 => ways.remove(0),
            _ => Expr::Alt(ways),
        })
    }
    /// The keys without a name of their own, each with the values that its
    /// patterns ask for.
    fn split(
        &mut self,
        way: &[&'a Json],
        patterns: &[&'a str],
        rules: Vec<Conditions>,
        named: &[&str],
        also: &[&'a Json],
    ) -> Result<Expr, Error> {
        let mut all = patterns
            .iter()
            .map(|p| language::of(p))
            .collect::<Result<Vec<_>, _>>()?;
        let rule = ones(rules.len());
        all.extend(rules);
        let named = named.iter().map(|n| word(n)).collect();
        all.push(vec![(Expr::Alt(named), true)]);
        let l = Language::new(&all, (0, UNLIMITED), &mut self.work)?;
        let mut kinds = l.fits.clone();
        // Not a named key, and the name is allowed.
        kinds.retain(|f| f >> patterns.len() == rule);
        kinds.sort_unstable();
        kinds.dedup();
        let mut groups: Vec<(All<'a>, Vec<u32>)> = vec![];
        for k in kinds {
            let fits = (0..patterns.len()).filter(|i| k >> i & 1 == 1);
            let fits: Vec<&str> = fits.map(|i| patterns[i]).collect();
            let mut values = key_values(way, &fits, None)?;
            values.extend(also);
            if values.contains(&&Json::Bool(false)) {
                continue;
            }
            let same = |g: &&mut (All<'a>, Vec<u32>)| {
                g.0.len() == values.len()
                    && g.0.iter().zip(&values).all(|(a, b)| std::ptr::eq(*a, *b))
            };
            match groups.iter_mut().find(same) {
                Some(g) => g.1.push(k),
                None => groups.push((values, vec![k])),
            }
        }
        let mut out = vec![];
        for (values, kinds) in groups {
            let name = self.language(&l, &|fits| kinds.contains(&fits))?;
            out.push(self.member(name, Some(values), |_| Ok(Expr::Empty))?);
        }
        Ok(Expr::Alt(out))
    }
}

fn ones(n: usize) -> u32 {
    (1 << n) - 1
}
/// A simple schema for names, as conditions on the text.
fn name_rule(s: &Json) -> Result<Option<Conditions>, Error> {
    let Json::Object(all) = s else {
        return Ok(None);
    };
    let mut out = vec![];
    for (key, value) in all {
        match (&key[..], value) {
            ("pattern", Json::Text(p)) => out.extend(language::of(p)?),
            ("type", Json::Text(t)) if t == "string" => {}
            ("format", Json::Text(f)) if format(f).is_some() => {
                out.extend(language::of(&format(f).unwrap_or_default())?)
            }
            ("minLength" | "maxLength", _) => {}
            (key, _) if is_note(key) && !key.starts_with('\0') => {}
            _ => return Ok(None),
        }
    }
    let (min, max) = counts(&[s], "minLength", "maxLength")?;
    if min > max {
        return Ok(None);
    }
    out.push((language::any(min, max), true));
    Ok(Some(out))
}
/// What the value of a key must follow, if the key fits these patterns.
fn key_values<'a>(way: &[&'a Json], fits: &[&str], name: Option<&str>) -> Result<All<'a>, Error> {
    let mut all = vec![];
    for s in way {
        let before = all.len();
        let own = object(s, "properties")?.iter();
        all.extend(own.filter(|m| Some(&m.0[..]) == name).map(|m| &m.1));
        let more = object(s, "patternProperties")?.iter();
        all.extend(more.filter(|m| fits.contains(&&m.0[..])).map(|m| &m.1));
        if all.len() == before {
            all.extend(get(s, "additionalProperties"));
        }
    }
    Ok(all)
}
/// Values that `not` excludes.
fn others<'a>(way: &[&'a Json]) -> Result<All<'a>, Error> {
    let mut out = vec![];
    for s in way {
        out.extend(list(s, OTHERS)?.unwrap_or(&[]));
    }
    Ok(out)
}
/// The values that enum and const leave, if there are any of these.
fn values<'a>(way: &[&'a Json]) -> Result<Option<All<'a>>, Error> {
    let mut out: Option<All<'a>> = None;
    for s in way {
        let lists = [list(s, "enum")?, get(s, "const").map(std::slice::from_ref)];
        for l in lists.into_iter().flatten() {
            match &mut out {
                None => out = Some(l.iter().collect()),
                Some(all) => all.retain(|v| l.iter().any(|w| equal(v, w))),
            }
        }
    }
    Ok(out)
}
/// Items with commas.
fn listed(item: Expr, comma: &Expr, min: u32, max: u32) -> Expr {
    if max == 0 {
        return Expr::Empty;
    }
    let most = if max == UNLIMITED { max } else { max - 1 };
    let more = some(
        seq(vec![comma.clone(), item.clone()]),
        min.saturating_sub(1),
        most,
    );
    some(seq(vec![item, more]), (min > 0) as u32, 1)
}
fn free_number(places: usize) -> Expr {
    let digit = || Expr::Chars(vec![(48, 57)]);
    let long = DIGITS as u32;
    let whole = Expr::Alt(vec![
        one('0'),
        seq(vec![
            Expr::Chars(vec![(49, 57)]),
            some(digit(), 0, long - 1),
        ]),
    ]);
    let mut all = vec![some(one('-'), 0, 1), whole];
    if places > 0 {
        all.push(some(
            seq(vec![one('.'), some(digit(), 1, places as u32)]),
            0,
            1,
        ));
    }
    if places == DIGITS {
        let sign = Expr::Chars(vec![(43, 43), (45, 45)]);
        let e = Expr::Chars(vec![(69, 69), (101, 101)]);
        all.push(some(
            seq(vec![e, some(sign, 0, 1), some(digit(), 1, 3)]),
            0,
            1,
        ));
    }
    seq(all)
}
/// A character as itself or after a backslash, without \u. With `slash` also
/// the needless form of a slash.
fn plain(class: &Class, slash: bool) -> Expr {
    let raw = intersect(
        class,
        &vec![
            (0x20, 0x21),
            (0x23, 0x5b),
            (0x5d, 0xd7ff),
            (0xe000, 0x10ffff),
        ],
    );
    let mut short = vec![];
    for (c, e) in [
        (34, '"'),
        (92, '\\'),
        (8, 'b'),
        (12, 'f'),
        (10, 'n'),
        (13, 'r'),
        (9, 't'),
        (47, '/'),
    ] {
        if class.iter().any(|r| r.0 <= c && c <= r.1) && (c != 47 || slash) {
            short.push((e as u32, e as u32));
        }
    }
    Expr::Alt(vec![
        Expr::Chars(raw),
        seq(vec![one('\\'), Expr::Chars(normal(short))]),
    ])
}
/// The numbers from `a` to `b` in hexadecimal.
fn hex(a: u32, b: u32, digits: u32) -> Expr {
    if digits == 0 {
        return Expr::Empty;
    }
    let digit = |from: u32, to: u32| {
        let mut all = vec![];
        for d in from..=to {
            for c in [
                char::from_digit(d, 16),
                char::from_digit(d, 16).map(|c| c.to_ascii_uppercase()),
            ]
            .into_iter()
            .flatten()
            {
                all.push((c as u32, c as u32));
            }
        }
        Expr::Chars(normal(all))
    };
    let size = 1 << (4 * (digits - 1));
    let (x, y) = (a / size, b / size);
    let (low, high) = (a % size, b % size);
    if x == y {
        return seq(vec![digit(x, x), hex(low, high, digits - 1)]);
    }
    let mut all = vec![];
    let from = if low > 0 {
        all.push(seq(vec![digit(x, x), hex(low, size - 1, digits - 1)]));
        x + 1
    } else {
        x
    };
    let to = if high < size - 1 {
        all.push(seq(vec![digit(y, y), hex(0, high, digits - 1)]));
        y - 1
    } else {
        y
    };
    if from <= to {
        all.push(seq(vec![digit(from, to), hex(0, size - 1, digits - 1)]));
    }
    Expr::Alt(all)
}
fn percent(s: &str) -> Option<String> {
    let mut out = vec![];
    let mut rest = s.as_bytes();
    while let [b, tail @ ..] = rest {
        rest = tail;
        if *b != b'%' {
            out.push(*b);
            continue;
        }
        let digits = std::str::from_utf8(tail.get(..2)?).ok()?;
        out.push(u8::from_str_radix(digits, 16).ok()?);
        rest = &tail[2..];
    }
    String::from_utf8(out).ok()
}

pub(super) fn parse(root: &Json, options: Schema) -> Result<(Source, usize, Vec<String>), Error> {
    let mut r = Rewriter {
        root,
        left: ADDED,
        apart: ADDED,
    };
    let root = &r.schema(root, 0)?;
    let mut b = Builder::new(root, options);
    let space = b.space()?;
    let value = b.value(vec![root])?;
    let all = b.rule(seq(vec![space.clone(), value, space]))?;
    b.run()?;
    Ok((b.source, all, b.ignored.into_iter().collect()))
}
