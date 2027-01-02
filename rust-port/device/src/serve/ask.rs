//! The fields of an OpenAI request that this service understands. A field
//! that would change the answer and is not supported is an error, never
//! ignored. Messages name fields, but never repeat their contents.
use super::super::generate::answer::sampling;
use super::chat::{self, Message, Offer, Settings};
use super::http::{refuse, Refusal};
use super::text::Marks;
use moenet_reference::{
    grammar::{Choice, Rules, Spec, Tool},
    tokenizer::Tokenizer,
};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::sync::Arc;
type Checked<T> = std::result::Result<T, Refusal>;

/// Mistral's recommended values for this model family.
const TEMPERATURE: f32 = 1.0;
const MIN_P: f32 = 0.005;
/// The device's shortlist ends here. It applies to top_k and top_p.
const CANDIDATES: u32 = 32;
const STOPS: usize = 16;
const STOP_BYTES: usize = 1024;

pub(super) struct Limits {
    pub(super) capacity: usize,
    /// Most tokens of one answer.
    pub(super) output: usize,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Prompt {
    Text(String),
    Ids(Vec<u32>),
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Stops {
    One(String),
    Many(Vec<String>),
}
#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}
#[derive(Deserialize)]
struct Body {
    #[serde(default)]
    model: Option<String>,
    moenet_session: Option<String>,
    messages: Option<Vec<Message>>,
    prompt: Option<Prompt>,
    reasoning_effort: Option<String>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    min_p: Option<f32>,
    seed: Option<i64>,
    stop: Option<Stops>,
    #[serde(default)]
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    /// Also return the token IDs of the answer.
    #[serde(default)]
    return_token_ids: Option<bool>,
    /// grammar, json_schema, response_format and their options.
    #[serde(flatten)]
    spec: Spec,
    /// Show the schema to the model, in the place its template has for it.
    /// Default: yes.
    schema_in_prompt: Option<bool>,
    tools: Option<Vec<Offer>>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    #[serde(flatten)]
    other: Map<String, Value>,
}

/// A request that can go to the queue.
pub(super) struct Ask {
    pub(super) prompt: Vec<u32>,
    pub(super) newest: usize,
    pub(super) cap: usize,
    /// What sets `cap`, for an answer that reaches it.
    pub(super) limit: &'static str,
    pub(super) sampling: Option<sampling::Options>,
    pub(super) rules: Option<Rules>,
    pub(super) stops: Vec<String>,
    pub(super) marks: Option<Marks>,
    /// The prompt ends inside an open thinking part.
    pub(super) thinking: bool,
    pub(super) stream: bool,
    pub(super) usage: bool,
    pub(super) ids: bool,
    /// Who may use this request's states again.
    pub(super) key: Option<[u8; 32]>,
}

/// Values that mean the same as leaving the field out.
fn harmless(name: &str, value: &Value) -> bool {
    match name {
        // About the account or the transport, not about the answer.
        "user" | "metadata" | "store" | "service_tier" | "safety_identifier"
        | "prompt_cache_key" => true,
        "n" | "best_of" => value.as_u64() == Some(1),
        "logprobs" | "echo" => value == &Value::Bool(false),
        "presence_penalty" | "frequency_penalty" | "top_logprobs" => value.as_f64() == Some(0.),
        "repetition_penalty" => value.as_f64() == Some(1.),
        "functions" => value.as_array().is_some_and(Vec::is_empty),
        "logit_bias" => value.as_object().is_some_and(Map::is_empty),
        _ => value.is_null(),
    }
}

/// The constraint of a request with tools. None: the model may not call any.
fn tools(b: &Body, tok: &Arc<Tokenizer>) -> Checked<Option<Rules>> {
    let offered = b.tools.as_deref().unwrap_or_default();
    let name;
    let choice = match &b.tool_choice {
        None | Some(Value::Null) => Choice::Auto,
        Some(Value::String(s)) if s == "auto" => Choice::Auto,
        Some(Value::String(s)) if s == "none" => return Ok(None),
        Some(Value::String(s)) if s == "required" => Choice::Required,
        Some(o) if o["type"] == "function" && o["function"]["name"].is_string() => {
            name = o["function"]["name"].clone();
            Choice::Named(name.as_str().unwrap_or_default())
        }
        _ => {
            return refuse(
                400,
                "tool_choice must be none, auto, required or a function",
            )
        }
    };
    if offered.is_empty() {
        return match choice {
            Choice::Auto => Ok(None),
            _ => refuse(400, "tool_choice without tools"),
        };
    }
    if b.spec.any() {
        return refuse(400, "tools cannot be combined with a grammar or a schema");
    }
    if offered.iter().any(|t| t.kind != "function") {
        return refuse(400, "only tools of type function are supported");
    }
    let all = offered.iter().map(|t| Tool {
        name: t.function.name.clone(),
        parameters: t.function.parameters.clone(),
        strict: t.function.strict.unwrap_or(false),
    });
    let all: Vec<_> = all.collect();
    let parallel = b.parallel_tool_calls.unwrap_or(true);
    let rules = Rules::tools(&all, choice, parallel, tok.clone());
    rules.map(Some).map_err(|e| Refusal(400, String::from(e)))
}

fn sample(b: &Body, seed: u64) -> Checked<Option<sampling::Options>> {
    let temperature = b.temperature.unwrap_or(TEMPERATURE);
    // 1 and 0 (or -1) are the usual ways to switch these off.
    let top_p = b.top_p.filter(|&p| p != 1.);
    let top_k = match b.top_k {
        None | Some(0 | -1) => None,
        Some(k) => Some(u32::try_from(k).unwrap_or(u32::MAX)),
    };
    let min_p = b.min_p.filter(|&p| p != 0.);
    if min_p.is_some() && (top_p.is_some() || top_k.is_some()) {
        return refuse(400, "use either min_p or top_p and top_k");
    }
    let bad = |_| {
        Refusal(
            400,
            "invalid temperature, top_p, top_k (1 to 32) or min_p".into(),
        )
    };
    let o = if top_p.is_some() || top_k.is_some() {
        let k = top_k.unwrap_or(CANDIDATES);
        sampling::Options::new(temperature, k, top_p.unwrap_or(1.), None, seed)
    } else {
        sampling::Options::new(temperature, 0, 1., Some(min_p.unwrap_or(MIN_P)), seed)
    };
    if temperature == 0. {
        return Ok(None);
    }
    o.map(Some).map_err(bad)
}

/// The schema for the prompt. A GBNF grammar is never shown.
fn shown(b: &Body) -> Checked<Option<String>> {
    let schema = b.spec.shown();
    match b.schema_in_prompt {
        Some(false) => Ok(None),
        Some(true) if schema.is_none() => refuse(400, "schema_in_prompt without a schema"),
        _ => Ok(schema),
    }
}

pub(super) fn parse(
    body: &[u8],
    chat: bool,
    tok: &Arc<Tokenizer>,
    model: &str,
    session: &str,
    limits: &Limits,
    random: u64,
) -> Checked<Ask> {
    let mut b = fields(body, model, session)?;
    let tools = tools(&b, tok)?;
    if tools.is_some() && !chat {
        return refuse(400, "tools need messages");
    }
    let call = tok.control("[TOOL_CALLS]").zip(tok.control("[ARGS]"));
    let call = call.filter(|_| tools.is_some());
    let marks = match (tok.control("[THINK]"), tok.control("[/THINK]")) {
        (Some(open), Some(close)) if chat => Some(Marks { open, close, call }),
        _ => None,
    };
    let (prompt, newest) = match (chat, b.messages.take(), b.prompt.take()) {
        (true, Some(messages), None) => {
            let effort = b.reasoning_effort.as_deref().unwrap_or("high");
            let schema = shown(&b)?;
            let offered = b.tools.as_deref().filter(|_| tools.is_some());
            let with = Settings {
                effort,
                schema: schema.as_deref(),
                tools: offered.unwrap_or_default(),
            };
            chat::prompt(tok, &messages, &with)?
        }
        (false, None, Some(prompt)) => {
            if b.reasoning_effort.is_some() || b.schema_in_prompt == Some(true) {
                return refuse(400, "reasoning_effort and schema_in_prompt need messages");
            }
            let ids = match prompt {
                Prompt::Ids(ids) => ids,
                Prompt::Text(text) => {
                    let ids = tok.prompt(&text);
                    ids.map_err(|_| Refusal(400, "the prompt cannot be encoded".into()))?
                }
            };
            let end = ids.len();
            (ids, end)
        }
        (true, ..) => return refuse(400, "chat completions need messages and no prompt"),
        (false, ..) => return refuse(400, "completions need a prompt and no messages"),
    };
    let (cap, limit) = room(&b, prompt.len(), limits)?;
    if prompt.iter().any(|&id| id as usize >= crate::VOCAB) {
        return refuse(400, "a prompt ID is outside the vocabulary");
    }
    let stops = match b.stop.take() {
        None => vec![],
        Some(Stops::One(s)) => vec![s],
        Some(Stops::Many(s)) => s,
    };
    if stops.len() > STOPS || stops.iter().any(|s| s.is_empty() || s.len() > STOP_BYTES) {
        return refuse(400, "use up to 16 stop texts of 1 to 1024 bytes");
    }
    let sampling = sample(&b, b.seed.map_or(random, |s| s as u64))?;
    // The messages name keywords and places, never the contents.
    let rules = b.spec.rules(tok.clone());
    let rules = rules.map_err(|e| Refusal(400, String::from(e)))?.or(tools);
    let last = prompt.iter().rev();
    let mut last = last.filter(|&&id| marks.is_some_and(|m| id == m.open || id == m.close));
    let thinking = last
        .next()
        .is_some_and(|&id| Some(id) == marks.map(|m| m.open));
    Ok(Ask {
        newest,
        cap,
        limit,
        sampling,
        rules,
        stops,
        marks,
        thinking,
        stream: b.stream.unwrap_or(false),
        usage: b.stream_options.is_some_and(|o| o.include_usage),
        ids: b.return_token_ids.unwrap_or(false),
        key: None,
        prompt,
    })
}

/// Lists and objects inside each other in one request. Checked before the
/// parser runs, so that its use of the stack does not depend on the client.
const DEPTH: usize = 64;

fn too_deep(body: &[u8]) -> bool {
    let (mut depth, mut inside, mut escaped) = (0_usize, false, false);
    for &c in body {
        if inside {
            inside = escaped || c != b'"';
            escaped = !escaped && c == b'\\';
            continue;
        }
        match c {
            b'"' => inside = true,
            b'[' | b'{' => depth += 1,
            b']' | b'}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if depth > DEPTH {
            return true;
        }
    }
    false
}

fn fields(body: &[u8], model: &str, session: &str) -> Checked<Body> {
    if too_deep(body) {
        return refuse(400, "too many lists or objects inside each other");
    }
    let b: Body = serde_json::from_slice(body).map_err(|e| {
        // The parser's own message can repeat a part of the request.
        let place = match e.line() {
            0 => String::new(),
            line => format!(" near line {line}, column {}", e.column()),
        };
        Refusal(400, format!("invalid JSON or an unsupported value{place}"))
    })?;
    if let Some((name, _)) = b.other.iter().find(|(k, v)| !harmless(k, v)) {
        let plain =
            name.len() <= 40 && name.bytes().all(|c| c == b'_' || c.is_ascii_alphanumeric());
        let name = if plain { name } else { "an unknown one" };
        return refuse(400, &format!("unsupported field: {name}"));
    }
    if b.model.as_deref().is_some_and(|m| m != model) {
        return refuse(404, "this service has another model, see /v1/models");
    }
    if b.moenet_session.as_deref().is_some_and(|s| s != session) {
        return refuse(400, "the service session changed, see /v1/models");
    }
    Ok(b)
}

/// Tokens that the answer may have and the name of that limit. Without
/// `max_tokens` the answer may fill the context.
fn room(b: &Body, prompt: usize, limits: &Limits) -> Checked<(usize, &'static str)> {
    let left = limits.capacity.saturating_sub(prompt);
    if prompt == 0 || left == 0 {
        return refuse(400, "the prompt is empty or fills the whole context");
    }
    match b.max_completion_tokens.or(b.max_tokens) {
        None if limits.output < left => Ok((limits.output, "max_output")),
        None => Ok((left, "context")),
        Some(0) => refuse(400, "max_tokens must be at least 1"),
        Some(n) if n > limits.output => refuse(400, "max_tokens is above this service's limit"),
        Some(n) if n > left => refuse(400, "prompt and max_tokens together exceed the context"),
        Some(n) => Ok((n, "max_tokens")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn body(v: Value) -> Checked<Body> {
        fields(v.to_string().as_bytes(), "nano", "current")
    }
    fn sampled(v: Value) -> Checked<Value> {
        Ok(json!(sample(&body(v)?, 7)?))
    }

    #[test]
    fn sampling_fields_keep_their_usual_meaning() {
        let near = |v: &Value, x: f64| (v.as_f64().unwrap() - x).abs() < 1e-6;
        let d = sampled(json!({})).unwrap();
        assert!(near(&d["temperature"], 1.) && near(&d["min_p"], 0.005) && d["seed"] == 7);
        assert_eq!(sampled(json!({"temperature":0})).unwrap(), Value::Null);
        // A client that always sends its neutral defaults.
        let same = json!({"top_p":1,"top_k":-1,"min_p":0,"temperature":1});
        assert_eq!(sampled(same).unwrap(), d);
        let p = sampled(json!({"top_p":0.9})).unwrap();
        assert!(near(&p["top_p"], 0.9) && p["top_k"] == 32 && p.get("min_p").is_none());
        assert_eq!(sampled(json!({"top_k":5})).unwrap()["top_k"], 5);
        for bad in [
            json!({"temperature":-1}),
            json!({"temperature":1000}),
            json!({"top_k":33}),
            json!({"top_k":-5}),
            json!({"top_p":0}),
            json!({"min_p":1}),
            json!({"min_p":0.1,"top_p":0.5}),
            // Also wrong if greedy output ignores the other value.
        ] {
            assert_eq!(sampled(bad.clone()).unwrap_err().0, 400, "{bad}");
        }
    }

    #[test]
    fn a_schema_is_shown_unless_switched_off() {
        let see = |mut v: Value, on: Option<bool>| {
            v["schema_in_prompt"] = json!(on);
            shown(&body(v)?)
        };
        let s = json!({"type": "null"});
        let text = Some(r#"{"type": "null"}"#.to_string());
        for v in [
            json!({"json_schema":s}),
            json!({"response_format":{"type":"json_schema","json_schema":{"name":"n","schema":s}}}),
        ] {
            assert_eq!(see(v.clone(), None).unwrap(), text);
            assert_eq!(see(v.clone(), Some(true)).unwrap(), text);
            assert_eq!(see(v, Some(false)).unwrap(), None);
        }
        for v in [
            json!({"grammar":"root ::= \"a\""}),
            json!({"response_format":{"type":"json_object"}}),
            json!({"response_format":{"type":"text"}}),
            json!({}),
        ] {
            assert_eq!(see(v.clone(), None).unwrap(), None);
            assert_eq!(see(v, Some(true)).unwrap_err().0, 400);
        }
    }

    #[test]
    fn unsupported_fields_are_refused_without_their_contents() {
        assert!(body(
            json!({"n":1,"user":"u","tools":[],"logprobs":false,"model":"nano",
            "response_format":{"type":"text"},"presence_penalty":0,"logit_bias":{}})
        )
        .is_ok());
        for bad in [
            json!({"n":2}),
            json!({"tools":[{"secret":1}]}),
            json!({"functions":[{"secret":1}]}),
            json!({"response_formats":{"type":"json_object"}}),
            json!({"frequency_penalty":0.5}),
            json!({"secret text":1}),
            json!({"temperature":"secret"}),
            json!({"messages":[{"role":"secret"}]}),
        ] {
            let e = body(bad.clone()).err().unwrap();
            assert_eq!(e.0, 400);
            assert!(!e.1.contains("secret"), "{}", e.1);
        }
        assert_eq!(body(json!({"model":"other"})).err().unwrap().0, 404);
        assert_eq!(fields(b"[1", "nano", "current").err().unwrap().0, 400);
    }

    #[test]
    fn answers_stay_inside_the_context() {
        let l = Limits {
            capacity: 100,
            output: 50,
        };
        let limit = |v, prompt| super::room(&body(v).ok().unwrap(), prompt, &l).ok();
        let room = |v, prompt| limit(v, prompt).map(|r| r.0);
        // No default: null is the same as no field.
        let none = || json!({"max_tokens":null,"max_completion_tokens":null});
        assert_eq!(limit(none(), 10), Some((50, "max_output")));
        assert_eq!(limit(none(), 50), Some((50, "context")));
        assert_eq!(limit(json!({}), 99), Some((1, "context")));
        assert_eq!(
            limit(json!({"max_tokens":50}), 50),
            Some((50, "max_tokens"))
        );
        assert_eq!(room(json!({}), 10), Some(50));
        assert_eq!(room(json!({}), 90), Some(10));
        assert_eq!(room(json!({"max_tokens":10}), 90), Some(10));
        assert_eq!(room(json!({"max_tokens":11}), 90), None);
        assert_eq!(room(json!({"max_tokens":51}), 1), None);
        assert_eq!(room(json!({"max_tokens":0}), 1), None);
        assert_eq!(
            room(json!({"max_tokens":9,"max_completion_tokens":3}), 1),
            Some(3)
        );
        assert_eq!((room(json!({}), 100), room(json!({}), 0)), (None, None));
    }

    #[test]
    fn the_session_pin_catches_a_restart_before_admission() {
        assert!(body(json!({"moenet_session":"current"})).is_ok());
        let stale = body(json!({"moenet_session":"old-session"})).err().unwrap();
        assert_eq!(stale.0, 400);
        assert!(!stale.1.contains("old-session"));
    }

    #[test]
    fn long_prompts_and_long_answers_reserve_the_whole_window() {
        let mut l = Limits {
            capacity: 1_048_576,
            output: 256_000,
        };
        let admit = |l: &Limits, prompt, cap| {
            let b = body(json!({"max_tokens":cap})).unwrap();
            room(&b, prompt, l).ok().map(|r| r.0)
        };
        for (prompt, cap) in [
            (990_932, 2_048),
            (247_904, 256_000),
            (792_576, 256_000),
            (1_048_575, 1),
        ] {
            assert_eq!(admit(&l, prompt, cap), Some(cap));
        }
        assert_eq!(admit(&l, 792_577, 256_000), None);
        assert_eq!(admit(&l, 1, 256_001), None);
        l.output = 4_096;
        assert_eq!(admit(&l, 100, 4097), None);
    }

    #[test]
    fn deep_nesting_is_refused_before_it_is_parsed() {
        let refused = |text: String| {
            fields(text.as_bytes(), "nano", "current")
                .err()
                .map(|e| e.0)
        };
        let nested = |n: usize, open: &str, close: &str| {
            // `user` is a field that the service ignores, whatever it holds.
            let (open, close) = (open.repeat(n), close.repeat(n));
            format!("{{\"prompt\":\"a\",\"user\":{open}1{close}}}")
        };
        assert!(!too_deep(nested(DEPTH - 1, "[", "]").as_bytes()));
        assert!(too_deep(nested(DEPTH, "[", "]").as_bytes()));
        // The smallest thread that the service could have must survive these.
        let small = std::thread::Builder::new().stack_size(256 << 10);
        small
            .spawn(move || {
                for n in [DEPTH, 10_000, 2_000_000] {
                    assert_eq!(refused(nested(n, "[", "]")), Some(400));
                    assert_eq!(refused(nested(n, "{\"a\":", "}")), Some(400));
                    assert_eq!(refused("[".repeat(n)), Some(400));
                    let parts = format!("{{\"messages\":{}", "[{\"content\":".repeat(n));
                    assert_eq!(refused(parts), Some(400));
                }
            })
            .unwrap()
            .join()
            .unwrap();
        // Brackets inside a text are text, also after escaped quotes.
        let text = format!("\\\\\\\"{}", "[".repeat(5000));
        assert!(!too_deep(format!("{{\"prompt\":\"{text}\"}}").as_bytes()));
    }
}
