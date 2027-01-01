//! Rewrites what a schema forbids into what it allows: `not`, `if`, the
//! dependencies, and parts of `oneOf` that can both hold. The result stands
//! beside the original under keys that no request can use, so `$ref` still
//! finds every place. What can't be turned around stays as it is.
use super::json::Json;
use super::schema::{get, is_format, is_note, is_true, kinds, resolve, ANY};
use super::Error;

/// Schemas that must also hold.
pub(super) const ALL: &str = "\0all";
/// Keywords that `ALL` replaces.
pub(super) const DONE: &str = "\0done";
/// For each part of oneOf, that no other part holds.
pub(super) const APART: &str = "\0apart";
/// The types that are left, as bits.
pub(super) const TYPES: &str = "\0types";
/// Values that are not allowed.
pub(super) const OTHERS: &str = "\0others";
/// Patterns that a text must not fit.
pub(super) const UNLIKE: &str = "\0unlike";
/// Keys that an object must not have.
pub(super) const ABSENT: &str = "\0absent";
/// Like `properties`, but not a list of all keys.
pub(super) const HAS: &str = "\0has";

/// Schemas that at least one item of an array must match.
pub(super) const SOME: &str = "\0some";

/// For each entry a key that is none of `names` and whose value matches.
pub(super) const EXTRA: &str = "\0extra";

const DEPTH: usize = 128;
const PARTS: usize = 32;
/// What the parts of one oneOf may add.
const APART_EACH: usize = 1 << 14;

fn with(key: &str, value: Json) -> Json {
    Json::Object(vec![(key.into(), value)])
}
fn typed(kind: &str, key: &str, value: Json) -> Json {
    let kind = ("type".to_string(), Json::Text(kind.into()));
    Json::Object(vec![kind, (key.into(), value)])
}
fn all_of(all: Vec<Json>) -> Json {
    with("allOf", Json::List(all))
}
fn any_of(mut any: Vec<Json>) -> Json {
    match any.len() {
        0 => Json::Bool(false),
        1 => any.remove(0),
        _ => with("anyOf", Json::List(any)),
    }
}

pub(super) struct Rewriter<'a> {
    pub root: &'a Json,
    /// Values that may still be added.
    pub left: usize,
    /// The same for parts of oneOf. Without them, oneOf is only refused if
    /// its parts can both hold.
    pub apart: usize,
}
impl Rewriter<'_> {
    fn spend(&mut self, n: usize) -> Result<(), Error> {
        self.left = self
            .left
            .checked_sub(n)
            .ok_or(Error::Limit("the schema has too many combinations"))?;
        Ok(())
    }
    fn copy(&mut self, s: &Json) -> Result<Json, Error> {
        fn size(s: &Json) -> usize {
            1 + match s {
                Json::List(l) => l.iter().map(size).sum(),
                Json::Object(o) => o.iter().map(|m| size(&m.1)).sum(),
                _ => 0,
            }
        }
        self.spend(size(s))?;
        Ok(s.clone())
    }
    /// The schema with its rewritten parts.
    pub(super) fn schema(&mut self, s: &Json, depth: usize) -> Result<Json, Error> {
        let Json::Object(all) = s else {
            return self.copy(s);
        };
        if depth > DEPTH {
            return Err(Error::Limit("the schema is too deep"));
        }
        self.spend(1)?;
        let mut out = vec![];
        for (key, value) in all {
            if key.starts_with('\0') {
                return Err(Error::Grammar("schema: a keyword begins with NUL".into()));
            }
            let value = match (&key[..], value) {
                (
                    "properties" | "patternProperties" | "$defs" | "definitions",
                    Json::Object(all),
                ) => {
                    let all = all
                        .iter()
                        .map(|(k, s)| Ok((k.clone(), self.schema(s, depth + 1)?)));
                    Json::Object(all.collect::<Result<_, Error>>()?)
                }
                ("allOf" | "anyOf" | "oneOf" | "items" | "prefixItems", Json::List(all)) => {
                    let all = all.iter().map(|s| self.schema(s, depth + 1));
                    Json::List(all.collect::<Result<_, _>>()?)
                }
                (
                    "items"
                    | "additionalItems"
                    | "additionalProperties"
                    | "propertyNames"
                    | "contains",
                    s,
                ) => self.schema(s, depth + 1)?,
                (_, value) => self.copy(value)?,
            };
            out.push((key.clone(), value));
        }
        let (more, done) = self.more(s, depth)?;
        if !more.is_empty() {
            out.push((ALL.into(), Json::List(more)));
        }
        if !done.is_empty() {
            let done = done.into_iter().map(|k| Json::Text(k.into()));
            out.push((DONE.into(), Json::List(done.collect())));
        }
        if let Some(Json::List(parts)) = get(s, "oneOf") {
            // On its own account, so that it never spoils the rest.
            let most = self.apart.min(APART_EACH);
            let left = std::mem::replace(&mut self.left, most);
            let apart = self.apart(parts, depth);
            self.apart -= most - self.left;
            self.left = left;
            let apart = match apart {
                Err(Error::Limit(_)) => None,
                other => other?,
            };
            if let Some(apart) = apart {
                out.push((APART.into(), Json::List(apart)));
            }
        }
        Ok(Json::Object(out))
    }
    fn more(&mut self, s: &Json, depth: usize) -> Result<(Vec<Json>, Vec<&'static str>), Error> {
        let (mut more, mut done) = (vec![], vec![]);
        if let Some(not) = get(s, "not") {
            if let Some(n) = self.opposite(not, depth + 1)? {
                more.push(n);
                done.push("not");
            }
        }
        for key in ["dependencies", "dependentRequired", "dependentSchemas"] {
            let Some(Json::Object(all)) = get(s, key) else {
                continue;
            };
            for (name, then) in all {
                let then = match then {
                    Json::Text(_) => with("required", Json::List(vec![self.copy(then)?])),
                    Json::List(_) => with("required", self.copy(then)?),
                    s if is_true(s) => continue,
                    s => self.schema(s, depth + 1)?,
                };
                more.push(any_of(vec![absent(name), then]));
            }
            done.push(key);
        }
        if let Some(when) = get(s, "if") {
            let parts = ["then", "else"].map(|k| get(s, k).filter(|s| !is_true(s)));
            let not = match parts {
                [None, None] => Some(Json::Bool(false)),
                _ => self.opposite(when, depth + 1)?,
            };
            if let Some(not) = not {
                if parts != [None, None] {
                    let mut ways = vec![vec![self.schema(when, depth + 1)?], vec![not]];
                    for (way, part) in ways.iter_mut().zip(parts) {
                        if let Some(part) = part {
                            way.push(self.schema(part, depth + 1)?);
                        }
                    }
                    more.push(any_of(ways.into_iter().map(all_of).collect()));
                }
                done.extend(["if", "then", "else"]);
            }
        }
        Ok((more, done))
    }
    fn apart(&mut self, parts: &[Json], depth: usize) -> Result<Option<Vec<Json>>, Error> {
        if parts.len() > PARTS {
            return Ok(None);
        }
        let mut not = vec![];
        for p in parts {
            match self.opposite(p, depth + 1)? {
                Some(n) => not.push(n),
                None => return Ok(None),
            }
        }
        let mut out = vec![];
        for i in 0..not.len() {
            let mut all = vec![];
            for (j, n) in not.iter().enumerate() {
                if i != j {
                    all.push(self.copy(n)?);
                }
            }
            out.push(all_of(all));
        }
        Ok(Some(out))
    }
    /// Exactly the values for which the schema does not hold. None if there
    /// is no way to say that here.
    fn opposite(&mut self, s: &Json, depth: usize) -> Result<Option<Json>, Error> {
        let all = match s {
            Json::Bool(b) => return Ok(Some(Json::Bool(!b))),
            Json::Object(all) => all,
            _ => return Ok(None),
        };
        if depth > DEPTH {
            return Ok(None);
        }
        self.spend(1)?;
        let one = |n: &str| Json::Number(n.into());
        let mut any = vec![];
        for (key, value) in all {
            // A count one higher or lower. None: every count fits.
            let near = |up: bool| match value {
                Json::Number(n) => match n.trim_end_matches(".0").parse::<u32>() {
                    Ok(0) if !up => Some(None),
                    Ok(n) if up => n.checked_add(1).map(|n| Some(one(&n.to_string()))),
                    Ok(n) => Some(Some(one(&(n - 1).to_string()))),
                    Err(_) => None,
                },
                _ => None,
            };
            let limit = match &key[..] {
                "minLength" => Some(("string", "maxLength", false)),
                "maxLength" => Some(("string", "minLength", true)),
                "minItems" => Some(("array", "maxItems", false)),
                "maxItems" => Some(("array", "minItems", true)),
                "minProperties" => Some(("object", "maxProperties", false)),
                "maxProperties" => Some(("object", "minProperties", true)),
                _ => None,
            };
            if let Some((kind, key, up)) = limit {
                match near(up) {
                    Some(Some(n)) => any.push(typed(kind, key, n)),
                    Some(None) => {}
                    None => return Ok(None),
                }
                continue;
            }
            let bound = match (&key[..], value) {
                ("minimum", Json::Number(_)) => Some("exclusiveMaximum"),
                ("maximum", Json::Number(_)) => Some("exclusiveMinimum"),
                ("exclusiveMinimum", Json::Number(_)) => Some("maximum"),
                ("exclusiveMaximum", Json::Number(_)) => Some("minimum"),
                _ => None,
            };
            if let Some(key) = bound {
                any.push(typed("number", key, value.clone()));
                continue;
            }
            match (&key[..], value) {
                ("type", _) => {
                    let left = ANY & !kinds(s)?.unwrap_or(ANY);
                    any.push(with(TYPES, one(&left.to_string())));
                }
                ("enum", Json::List(_)) => any.push(with(OTHERS, self.copy(value)?)),
                ("const", _) => any.push(with(OTHERS, Json::List(vec![self.copy(value)?]))),
                ("required", Json::List(names)) => {
                    for n in names {
                        let Json::Text(n) = n else { return Ok(None) };
                        any.push(all_of(vec![typed("object", ABSENT, list(n))]));
                    }
                }
                ("properties", Json::Object(all)) => {
                    for (name, s) in all {
                        let Some(n) = self.opposite(s, depth + 1)? else {
                            return Ok(None);
                        };
                        if n != Json::Bool(false) {
                            let Json::Object(mut o) = typed("object", "required", list(name))
                            else {
                                return Ok(None);
                            };
                            o.push((HAS.into(), with(name, n)));
                            any.push(Json::Object(o));
                        }
                    }
                }
                ("pattern", Json::Text(p)) => any.push(typed("string", UNLIKE, list(p))),
                ("allOf", Json::List(parts)) => {
                    for p in parts {
                        match self.opposite(p, depth + 1)? {
                            Some(n) => any.push(n),
                            None => return Ok(None),
                        }
                    }
                }
                ("anyOf", Json::List(parts)) => {
                    let mut all = vec![];
                    for p in parts {
                        match self.opposite(p, depth + 1)? {
                            Some(n) => all.push(n),
                            None => return Ok(None),
                        }
                    }
                    any.push(all_of(all));
                }
                ("additionalProperties", value) if !is_true(value) => {
                    if matches!(get(s, "patternProperties"), Some(Json::Object(p)) if !p.is_empty())
                    {
                        return Ok(None);
                    }
                    let Some(n) = self.opposite(value, depth + 1)? else {
                        return Ok(None);
                    };
                    let names: &[(String, Json)] = match get(s, "properties") {
                        Some(Json::Object(all)) => all,
                        None => &[],
                        _ => return Ok(None),
                    };
                    let names = names.iter().map(|m| Json::Text(m.0.clone()));
                    let names = Json::List(names.collect());
                    let extra = Json::Object(vec![("names".into(), names), ("value".into(), n)]);
                    any.push(typed("object", EXTRA, Json::List(vec![extra])));
                }
                ("format", Json::Text(f)) => match (is_format(f), loose(f)) {
                    (false, _) => {}
                    (_, Some(p)) => any.push(typed("string", UNLIKE, list(p))),
                    _ => return Ok(None),
                },
                ("items", item)
                    if !matches!(item, Json::List(_)) && get(s, "prefixItems").is_none() =>
                {
                    match self.opposite(item, depth + 1)? {
                        Some(n) => any.push(typed("array", SOME, Json::List(vec![n]))),
                        None => return Ok(None),
                    }
                }
                ("contains", item) => match self.opposite(item, depth + 1)? {
                    Some(n) => any.push(typed("array", "items", n)),
                    None => return Ok(None),
                },
                ("not", s) => any.push(self.schema(s, depth + 1)?),
                ("$ref", name) => {
                    let target = resolve(self.root, name)?;
                    match self.opposite(target, depth + 8)? {
                        Some(n) => any.push(n),
                        None => return Ok(None),
                    }
                }
                ("items" | "additionalItems" | "additionalProperties" | "propertyNames", s)
                    if is_true(s) => {}
                (key, _) if is_note(key) => {}
                _ => return Ok(None),
            }
        }
        Ok(Some(any_of(any)))
    }
}
fn list(s: &str) -> Json {
    Json::List(vec![Json::Text(s.into())])
}
/// What every text of a format fits, and little else. The patterns that allow
/// a format are too narrow to tell what it is not.
fn loose(format: &str) -> Option<&'static str> {
    Some(match format {
        "ipv4" => "^[0-9]{1,3}(?:\\.[0-9]{1,3}){3}$",
        "ipv6" => "^[0-9a-fA-F.]*:[0-9a-fA-F.]*:",
        "hostname" => "^[A-Za-z0-9.-]*$",
        "uri" => "^[A-Za-z][A-Za-z0-9+.-]*:",
        "email" => "@",
        "uuid" => "^[0-9a-fA-F-]*$",
        "date" => "^[0-9-]*$",
        _ => return None,
    })
}
fn absent(name: &str) -> Json {
    with(ABSENT, list(name))
}
