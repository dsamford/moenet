//! JSON Schema (draft 2020-12 and the older forms of it) as a grammar. What
//! can't be enforced is refused by name. Keys may come in any order.
use super::json::{quote, Json};
use super::matcher::{Matcher, POSITION_WORK};
use super::number::{between, stricter, Bound, DIGITS};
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
const SPACE: u32 = 256;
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
const ANY: u8 = 127;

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
    "contains",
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
        "email" => {
            let atom = "[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]{1,15}";
            format!("^{atom}(?:\\.{atom}){{0,3}}@{HOST}$")
        }
        "uri" => {
            let hex = "%[0-9A-Fa-f]{2}";
            let p = format!("(?:[A-Za-z0-9._~!$&'()*+,;=:@-]|{hex})");
            let q = format!("(?:[A-Za-z0-9._~!$&'()*+,;=:@/?-]|{hex})");
            format!("^[A-Za-z][A-Za-z0-9+.-]{{0,30}}:(?://(?:{HOST}(?::[0-9]{{1,5}})?)?(?:/{p}*)*|/?{p}+(?:/{p}*)*)(?:\\?{q}*)?(?:#{q}*)?$")
        }
        _ => return None,
    })
}

fn bad<T>(what: impl Into<String>) -> Result<T, Error> {
    Err(Error::Grammar(format!("schema: {}", what.into())))
}
fn get<'a>(s: &'a Json, key: &str) -> Option<&'a Json> {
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
fn kinds(s: &Json) -> Result<Option<u8>, Error> {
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
fn is_true(s: &Json) -> bool {
    match s {
        Json::Bool(b) => *b,
        Json::Object(o) => o.iter().all(|m| NOTES.contains(&&m.0[..])),
        _ => false,
    }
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
}
struct Members<'a> {
    named: Vec<(&'a str, All<'a>, bool)>,
    /// None if no other key may appear.
    other: Option<All<'a>>,
    /// What the names of other keys must follow, if no key is named.
    names: All<'a>,
    pattern: Option<&'a str>,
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
        self.class_rule(vec![], |_| {
            let blank = vec![(9, 10), (13, 13), (32, 32)];
            some(Expr::Chars(blank), 0, SPACE)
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
        let Json::Text(name) = name else {
            return bad("$ref is not a name");
        };
        let Some(path) = name.strip_prefix('#') else {
            return bad("$ref can only name a part of the same schema");
        };
        let missing = || Error::Grammar("schema: $ref names nothing".into());
        let mut at = self.root;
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
                todo.extend(list(s, "allOf")?.unwrap_or(&[]).iter().map(|s| (s, from)));
                let (any, one) = (list(s, "anyOf")?, list(s, "oneOf")?);
                if let (Some(one), true) = (one, strict) {
                    if !self.exclusive(one)? {
                        self.without("oneOf with parts that can both hold")?;
                    }
                }
                let mut ways: Vec<All<'a>> = vec![vec![]];
                for choice in [any, one].into_iter().flatten() {
                    if ways.len() * choice.len() > WAYS {
                        return Err(Error::Limit("the schema has too many combinations"));
                    }
                    ways = ways
                        .iter()
                        .flat_map(|w| choice.iter().map(|c| [&w[..], &[c]].concat()))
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
        for (key, value) in all {
            let key = &key[..];
            // Extensions begin with x-.
            if NOTES.contains(&key) || RULE.contains(&key) || key.starts_with("x-") {
                continue;
            }
            match OTHER.iter().find(|k| **k == key) {
                // Without an effect.
                Some(&"nullable") if *value == Json::Bool(false) => {}
                Some(&("unevaluatedProperties" | "unevaluatedItems")) if is_true(value) => {}
                Some(&("then" | "else" | "minContains" | "maxContains"))
                    if get(s, "if").or(get(s, "contains")).is_none() => {}
                Some(key) => self.without(key)?,
                // To the standard, a note. The caller gets the name back,
                // since it can be a typing error.
                None if self.ignored.len() < NAMES => {
                    self.ignored.insert(key.chars().take(40).collect());
                }
                None => {}
            }
        }
        Ok(())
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
            return Ok(values.iter().any(|v| kind(v) & types != 0));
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
            if let Some(not) = get(s, "not") {
                if is_true(not) {
                    all = 0;
                } else if let (Json::Object(o), Some(k)) = (not, kinds(not)?) {
                    // "not an integer" would need the other numbers only.
                    if o.iter().all(|m| m.0 == "type" || NOTES.contains(&&m.0[..]))
                        && k & (INTEGER | REAL) != INTEGER
                    {
                        all &= !k;
                    } else {
                        self.without("not")?;
                    }
                } else if *not != Json::Bool(false) {
                    self.without("not")?;
                }
            }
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
        let mut out = vec![];
        for (t, name) in [(NULL, "null"), (BOOL, "true"), (BOOL, "false")] {
            if types & t != 0 {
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
        values.retain(|v| kind(v) & types != 0);
        let more = |m: &(String, Json)| {
            RULE.contains(&&m.0[..])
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
            let e = rest.way(way, false)?;
            let root = rest.rule(e)?;
            rest.run()?;
            self.checks = rest.checks;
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
                Some(Json::Text(p)) if patterns.is_empty() => patterns.push(p.clone()),
                Some(Json::Text(_)) => self.without("a second pattern for the same text")?,
                _ => return bad("pattern is not text"),
            }
        }
        let mut formats: Vec<&str> = vec![];
        for s in way {
            match get(s, "format") {
                None => {}
                Some(Json::Text(f)) if formats.contains(&&f[..]) => {}
                Some(Json::Text(f)) => match format(f) {
                    None => self.without("this format")?,
                    Some(p) if patterns.is_empty() => {
                        formats.push(f);
                        patterns.push(p);
                    }
                    Some(_) => self.without("format together with pattern")?,
                },
                _ => return bad("format is not text"),
            }
        }
        if min > max {
            return Ok(Expr::Alt(vec![]));
        }
        let Some(p) = patterns.first() else {
            return self.string(min, max);
        };
        match self.pattern(p, (min, max)) {
            Err(Error::Grammar(_)) if self.options.lenient && (min, max) != (0, UNLIMITED) => {
                self.without("minLength and maxLength with this pattern")?;
                self.pattern(p, (0, UNLIMITED))
            }
            e => e,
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
        for s in way {
            head = head.max(first(s)?.len());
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
            if let (0, [all]) = (head, &items[..]) {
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
    fn members(&mut self, way: &[&'a Json]) -> Result<Members<'a>, Error> {
        let mut names: Vec<&'a str> = vec![];
        let mut seen = HashSet::new();
        let mut required = HashSet::new();
        for s in way {
            names.extend(
                object(s, "properties")?
                    .iter()
                    .map(|m| &m.0[..])
                    .filter(|n| seen.insert(*n)),
            );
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
                    });
                }
                names.extend(allowed.into_iter().filter(|n| seen.insert(n)));
                closed = true;
                keys.clear();
            }
        }
        let mut pattern = None;
        let mut other = vec![];
        for s in way {
            let patterns = object(s, "patternProperties")?;
            let more = get(s, "additionalProperties");
            other.extend(more);
            match patterns {
                [] => {}
                [(p, value)]
                    if names.is_empty()
                        && pattern.is_none()
                        && more == Some(&Json::Bool(false)) =>
                {
                    other.pop();
                    other.push(value);
                    pattern = Some(&p[..]);
                }
                _ => self.without("patternProperties beside other keys")?,
            }
        }
        if !keys.is_empty() && (!names.is_empty() || pattern.is_some()) {
            self.without("propertyNames beside other keys")?;
            keys.clear();
        }
        let mut named = vec![];
        for n in names {
            let mut all = vec![];
            for s in way {
                let own = object(s, "properties")?
                    .iter()
                    .find(|m| m.0 == n)
                    .map(|m| &m.1);
                all.extend(own.or(get(s, "additionalProperties")));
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
        let none = closed || other.iter().any(|s| **s == Json::Bool(false));
        Ok(Members {
            named,
            other: (!none).then_some(other),
            names: keys,
            pattern,
        })
    }
    fn object(&mut self, way: &[&'a Json]) -> Result<Expr, Error> {
        let (min, max) = counts(way, "minProperties", "maxProperties")?;
        let m = self.members(way)?;
        if min > max {
            return Ok(Expr::Alt(vec![]));
        }
        let space = self.space()?;
        if m.named.is_empty() {
            let Some(value) = m.other else {
                let e = seq(vec![one('{'), space, one('}')]);
                return Ok(if min == 0 { e } else { Expr::Alt(vec![]) });
            };
            let name = match m.pattern {
                Some(p) => self.pattern(p, (0, UNLIMITED))?,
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
        // Other keys are not counted, so an upper limit leaves them out.
        let other = match m.other {
            Some(all) if max == UNLIMITED => {
                let name = seq(vec![one('"'), self.other_name(&mut names, 0)?]);
                Some(self.member(name, Some(all), |_| Ok(Expr::Empty))?)
            }
            _ => None,
        };
        self.braces(Object {
            members,
            other,
            count: Some((min, max)),
            ..Object::default()
        })
    }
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
    let mut b = Builder::new(root, options);
    let space = b.space()?;
    let value = b.value(vec![root])?;
    let all = b.rule(seq(vec![space.clone(), value, space]))?;
    b.run()?;
    Ok((b.source, all, b.ignored.into_iter().collect()))
}
