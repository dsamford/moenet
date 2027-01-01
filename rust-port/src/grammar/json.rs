//! JSON with the keys of an object in the order of the text.
use serde::de::{Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    /// In decimal notation without an exponent.
    Number(String),
    Text(String),
    List(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Reader;
        impl<'de> Visitor<'de> for Reader {
            type Value = Json;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("JSON")
            }
            fn visit_unit<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }
            fn visit_bool<E>(self, v: bool) -> Result<Json, E> {
                Ok(Json::Bool(v))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Json, E> {
                Ok(Json::Number(v.to_string()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Json, E> {
                Ok(Json::Number(v.to_string()))
            }
            fn visit_f64<E>(self, v: f64) -> Result<Json, E> {
                Ok(Json::Number(v.to_string()))
            }
            fn visit_str<E>(self, v: &str) -> Result<Json, E> {
                Ok(Json::Text(v.into()))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Json, A::Error> {
                let mut out = vec![];
                while let Some(v) = a.next_element()? {
                    out.push(v);
                }
                Ok(Json::List(out))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Json, A::Error> {
                let mut out = vec![];
                let mut keys = std::collections::HashSet::new();
                while let Some((k, v)) = a.next_entry::<String, Json>()? {
                    if !keys.insert(k.clone()) {
                        return Err(A::Error::custom("repeated key"));
                    }
                    out.push((k, v));
                }
                Ok(Json::Object(out))
            }
        }
        d.deserialize_any(Reader)
    }
}

/// A string as JSON text, other scripts unescaped.
impl Json {
    /// As chat templates write it: a space after every comma and colon.
    pub(super) fn spaced(&self) -> String {
        match self {
            Json::Null => "null".into(),
            Json::Bool(b) => b.to_string(),
            Json::Number(n) => n.clone(),
            Json::Text(s) => quote(s),
            Json::List(all) => {
                let all: Vec<_> = all.iter().map(Json::spaced).collect();
                format!("[{}]", all.join(", "))
            }
            Json::Object(all) => {
                let all = all
                    .iter()
                    .map(|(k, v)| format!("{}: {}", quote(k), v.spaced()));
                format!("{{{}}}", all.collect::<Vec<_>>().join(", "))
            }
        }
    }
}
pub(super) fn quote(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_default()
}
