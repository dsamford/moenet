//! Other engines through their OpenAI-style service, under the same conditions
//! as the native one: the same prompt tokens, greedy decoding, low effort, the
//! whole rest of the context, no reuse or prompt lookup unless the condition declares it.
//! What an engine does not report stays null. Nothing is estimated or clipped.
use super::http::{self, exchange, TIMEOUT};
use super::template::{render, split, Vocabulary};
use super::{
    count, elapsed, lacks, ms, nonce, positive, soon, timeout, turns, BRIEF, FILLED, NO_ROOM,
};
use moenet_reference::tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    env,
    net::SocketAddr,
    path::Path,
    sync::OnceLock,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

type Checked<T> = Result<T, String>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Radiance,
    Basalt,
    /// A server with the routes of llama.cpp.
    Llama,
    /// Only the two standard routes. The condition declares the rest.
    OpenAi,
}
/// How the engine shows the prompt it builds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Audit {
    /// POST /tokenize with messages returns `tokens`.
    Tokens,
    /// POST /apply-template returns `prompt`.
    Text,
    /// Only the count in the reply.
    Count,
}
fn kind(condition: &Value) -> Option<Kind> {
    Some(match condition["engine"]["kind"].as_str()? {
        "radiance" => Kind::Radiance,
        "basalt" => Kind::Basalt,
        "llama" => Kind::Llama,
        "openai" => Kind::OpenAi,
        _ => return None,
    })
}
fn audit(condition: &Value, kind: Kind) -> Option<Audit> {
    Some(match kind {
        Kind::Radiance => Audit::Tokens,
        Kind::Basalt | Kind::Llama => Audit::Text,
        Kind::OpenAi => match condition["engine"]["audit"].as_str()? {
            "tokens" => Audit::Tokens,
            "text" => Audit::Text,
            "count" => Audit::Count,
            _ => return None,
        },
    })
}
/// Whether a condition needs this client instead of the native one.
pub fn external(condition: &Value) -> bool {
    condition["engine"]["kind"]
        .as_str()
        .is_some_and(|k| k != "moenet")
}

fn hex(v: &Value, n: usize) -> bool {
    v.as_str()
        .is_some_and(|s| s.len() == n && s.bytes().all(|b| b.is_ascii_hexdigit()))
}
fn some_text(v: &Value) -> bool {
    v.as_str().is_some_and(|s| !s.trim().is_empty())
}

pub const SETTINGS: [&str; 7] = [
    "quantization",
    "context",
    "kv",
    "attention",
    "cards",
    "cardCount",
    "powerLimitW",
];

/// Checks the declaration. A condition without one is a plain native run.
pub fn declared(condition: &Value) -> Checked<()> {
    let e = &condition["engine"];
    for (name, price) in condition["prices"].as_object().into_iter().flatten() {
        let usd = price["usdPerHour"].as_f64();
        if !matches!(name.as_str(), "own" | "rental")
            || !usd.is_some_and(|v| v.is_finite() && v > 0.)
            || !some_text(&price["source"])
            || !some_text(&price["date"])
        {
            return Err(
                "Declare prices.own and prices.rental with usdPerHour, source, date".into(),
            );
        }
    }
    if e.is_null() {
        return Ok(());
    }
    let weights = e["weights"].as_array().is_some_and(|all| {
        !all.is_empty()
            && all.iter().all(|w| {
                some_text(&w["file"])
                    && !w["file"].as_str().unwrap().contains(['/', '\\'])
                    && hex(&w["sha256"], 64)
                    && w["bytes"].as_u64().is_some_and(|n| n > 0)
            })
    });
    let settings = SETTINGS.iter().all(|k| e["settings"].get(*k).is_some());
    if !weights || !some_text(&e["base"]) || !settings {
        return Err(format!(
            "Declare engine.base, engine.weights (file name, bytes, sha256) and engine.settings with {} (null if unknown)",
            SETTINGS.join(", ")
        ));
    }
    if !external(condition) {
        return if e["kind"] == "moenet" {
            Ok(())
        } else {
            Err("Set engine.kind".into())
        };
    }
    let kind = kind(condition)
        .ok_or("Unknown engine.kind. Use moenet, radiance, basalt, llama or openai")?;
    if !some_text(&e["version"])
        || !some_text(&e["drafter"])
        || !matches!(e["reuse"].as_str(), Some("none" | "turns" | "any"))
        || !e["lookup"].is_boolean()
        || condition["remoteCount"] != 0
        || !(e["request"].is_null() || e["request"].is_object())
    {
        return Err("Declare engine.version, drafter (or none), reuse (none, turns, any) and lookup (true, false), with remoteCount 0".into());
    }
    if matches!(kind, Kind::Llama | Kind::OpenAi) && !some_text(&e["started"]) {
        return Err("This engine does not show a restart. Declare its start time in engine.started and use a new directory after a restart".into());
    }
    if audit(condition, kind).is_none() || kind == Kind::OpenAi && positive(&e["window"]).is_err() {
        return Err(
            "Declare engine.window and engine.audit (tokens, text, count) for an openai service"
                .into(),
        );
    }
    Ok(())
}

/// Identifies what answered. Copied into every result.
pub fn describe(condition: &Value) -> Value {
    let e = &condition["engine"];
    let native = e.is_null() || e["kind"] == "moenet";
    let mut out = json!({"kind":if native {json!("moenet")} else {e["kind"].clone()},
        "revision":condition["sourceRevision"],"patchDigest":condition["patchDigest"]});
    for k in [
        "started",
        "version",
        "base",
        "weights",
        "settings",
        "request",
        "drafter",
        "reuse",
        "reuseNote",
        "lookup",
        "pair",
    ] {
        out[k] = e[k].clone();
    }
    out
}

pub fn vocabulary() -> Checked<&'static Tokenizer> {
    static VOCAB: OnceLock<Checked<Tokenizer>> = OnceLock::new();
    VOCAB
        .get_or_init(|| {
            let path = env::var_os("MOENET_PILOT_VOCAB")
                .ok_or("Set MOENET_PILOT_VOCAB to a local file with the full Nano vocabulary")?;
            Tokenizer::open(Path::new(&path))
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// The status and, for a refusal, the engine's own words.
fn ask(
    addr: SocketAddr,
    path: &str,
    data: Option<&Value>,
    end: impl Into<Option<Instant>>,
) -> Checked<(u16, Vec<u8>)> {
    exchange(addr, path, data.map(Value::to_string).as_deref(), end).map_err(|e| {
        if e == TIMEOUT {
            e
        } else {
            format!(
                "{path}: {}",
                e.replace("Native ", "").replace("native ", "")
            )
        }
    })
}
fn parsed(path: &str, (status, bytes): (u16, Vec<u8>)) -> Checked<Value> {
    if status != 200 {
        return Err(format!("{path}: refused with status {status}"));
    }
    serde_json::from_slice(&bytes).map_err(|_| format!("{path}: invalid JSON"))
}
fn call(addr: SocketAddr, path: &str, data: Option<&Value>, end: Instant) -> Checked<Value> {
    parsed(path, ask(addr, path, data, end)?)
}

/// The name of the loaded file, which the condition must declare. The path
/// itself is private.
fn loaded<'a>(e: &Value, path: &'a Value) -> Checked<&'a str> {
    let file = path
        .as_str()
        .and_then(|p| p.rsplit(['/', '\\']).next())
        .ok_or("The engine does not name its weights")?;
    let mut all = e["weights"].as_array().into_iter().flatten();
    if all.any(|w| w["file"] == file) {
        Ok(file)
    } else {
        Err("The loaded weights are not declared in this condition".into())
    }
}

/// Sum of Radiance's counters for drafts copied from a sequence's own text.
fn lookups(addr: SocketAddr, end: Instant) -> Checked<f64> {
    let (_, body) = ask(addr, "/metrics", None, end)?;
    let body = String::from_utf8(body).map_err(|_| "Invalid metrics")?;
    let value = |name: &str| {
        let mut rows = body
            .lines()
            .filter(|l| {
                l.strip_prefix(name)
                    .is_some_and(|r| r.starts_with(['{', ' ']))
            })
            .peekable();
        rows.peek()?;
        rows.map(|l| l.rsplit(' ').next()?.parse::<f64>().ok())
            .sum::<Option<f64>>()
    };
    // The hybrid's counter only appears once it acted. The others always do.
    let always = value("radiance:lookup_proposals_total")
        .zip(value("radiance:suffix_steps_total"))
        .ok_or("Radiance does not report its prompt lookup counters")?;
    Ok(always.0 + always.1 + value("radiance:draft_hybrid_lookup_total").unwrap_or(0.))
}

/// The served model, and a mark that changes when the engine restarts.
fn model(addr: SocketAddr, kind: Kind, condition: &Value, end: Instant) -> Checked<(Value, Value)> {
    let list = call(addr, "/v1/models", None, end)?;
    let mut rows = list["data"].as_array().into_iter().flatten();
    let row = rows
        .find(|m| m["id"] == condition["model"])
        .ok_or("The engine does not serve the model of this condition")?
        .clone();
    // Elsewhere this field may be the time of the request, and only the
    // declared start tells two processes apart.
    let marked = matches!(kind, Kind::Radiance | Kind::Basalt);
    let started = if marked {
        positive(&row["created"])?.into()
    } else {
        condition["engine"]["started"].clone()
    };
    let e = &condition["engine"];
    let digest = crate::digest(
        json!([e["kind"], row["id"], started])
            .to_string()
            .as_bytes(),
    );
    Ok((row, json!({"session":digest[..32],"restartVisible":marked})))
}

fn radiance(addr: SocketAddr, c: &Value, end: Instant) -> Checked<Value> {
    let e = &c["engine"];
    if call(addr, "/health", None, end)?["status"] != "ok" {
        return Err("The engine is not ready".into());
    }
    let v = call(addr, "/version", None, end)?;
    if v["engine"] != "radiance" || v["version"] != e["version"] {
        return Err("The engine or its version differs from the condition".into());
    }
    let info = call(addr, "/server_info", None, end)?;
    let (server, defaults, x) = (&info["server"], &info["request_defaults"], &info["engine"]);
    let empty = |v: &Value| v.is_null() || v.as_object().is_some_and(|m| m.is_empty());
    if !defaults["thinking_token_budget"].is_null()
        || !empty(&defaults["reasoning_effort_budgets"])
        || !empty(&defaults["reasoning_effort_map"])
        || !empty(&defaults["chat_template_kwargs"])
    {
        return Err("The engine changes effort, template or thinking length by default".into());
    }
    if x["control_vector"]["default"] == true {
        return Err("An active control vector changes the model".into());
    }
    if !server["max_tokens_cap"].is_null() || !server["default_max_tokens"].is_null() {
        return Err("The engine limits its answers. Start it without a token limit".into());
    }
    let file = loaded(e, &x["container"])?;
    let s = &x["speculation"];
    if s["enabled"].as_bool() != Some(e["drafter"] != "none") {
        return Err("The declared drafter does not match the engine".into());
    }
    if e["lookup"] == false && lookups(addr, end)? != 0. {
        return Err("The engine uses prompt lookup. Turn it off or declare it".into());
    }
    let window = positive(&server["max_model_len"])?;
    let devices: Vec<_> = x["devices"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|d| json!({"name":d["name"],"arch":d["arch"],"vramBytes":d["vram_bytes"]}))
        .collect();
    Ok(
        json!({"window":window,"lookupVerified":true,"reported":{"version":v["version"],"abi":v["abi_version"],
        "weights":file,"arch":x["arch"],"quant":x["quant"],"tensorParallel":x["tensor_parallel"],"split":x["tp_attn_split"],
        "deterministic":x["deterministic"],"prefixCache":x["prefix_cache"],"speculation":s,"devices":devices}}),
    )
}

/// Basalt and llama.cpp answer the same questions in the same place.
fn props(addr: SocketAddr, c: &Value, row: &Value, end: Instant) -> Checked<Value> {
    call(addr, "/health", None, end)?;
    let p = call(addr, "/props", None, end)?;
    let build = p["build_info"].as_str().ok_or("Missing engine version")?;
    let version = c["engine"]["version"].as_str().unwrap_or_default();
    if build != version && build.strip_prefix("basalt ") != Some(version) {
        return Err("The engine version differs from the condition".into());
    }
    if c["engine"]["kind"] == "basalt" && row["owned_by"] != "basalt" {
        return Err("A different engine answered".into());
    }
    let file = match c["engine"]["kind"] == "llama" {
        true => Some(loaded(&c["engine"], &p["model_path"])?),
        false => None,
    };
    let defaults = &p["default_generation_settings"];
    let limit = &defaults["params"]["n_predict"];
    if !limit.is_null() && *limit != -1 {
        return Err("The engine limits its answers. Start it without a token limit".into());
    }
    let window = positive(&defaults["n_ctx"])?;
    Ok(json!({"window":window,"lookupVerified":false,"reported":{"version":build,"weights":file}}))
}

pub fn service(origin: &str, c: &Value) -> Checked<Value> {
    declared(c)?;
    let kind = kind(c).ok_or("Not an external engine")?;
    let addr = http::address(origin)?;
    let end = soon(timeout(c)?, Duration::from_secs(60));
    let (row, mut out) = model(addr, kind, c, end)?;
    let more = match kind {
        Kind::Radiance => radiance(addr, c, end)?,
        Kind::Basalt | Kind::Llama => props(addr, c, &row, end)?,
        Kind::OpenAi => {
            json!({"window":c["engine"]["window"],"lookupVerified":false,"reported":{}})
        }
    };
    let all = out.as_object_mut().unwrap();
    all.insert("model".into(), row["id"].clone());
    all.insert("family".into(), c["family"].clone());
    all.extend(more.as_object().unwrap().clone());
    Ok(out)
}

/// The complete request. Neutral values override an engine's own defaults.
/// Radiance, Basalt and llama.cpp use the rest of the context when no limit
/// is given. Of another service that is not known, so it gets the number.
fn body(c: &Value, kind: Kind, messages: &[Value], room: u64, reuse: bool) -> Checked<Value> {
    let mut out = json!({"model":c["model"],"messages":messages,"temperature":0,"top_p":1,
        "min_p":0,"presence_penalty":0,"frequency_penalty":0,"reasoning_effort":"low",
        "chat_template_kwargs":{"reasoning_effort":"low"},"stream":false});
    let more = match kind {
        Kind::Radiance => {
            json!({"return_token_ids":true,"top_k":0,"typical_p":1,"repetition_penalty":1,
            "dry_multiplier":0,"xtc_probability":0})
        }
        // Zero is no budget, not an empty one.
        Kind::Basalt => json!({"reasoning_budget_tokens":0,"repetition_penalty":1}),
        Kind::Llama => {
            json!({"cache_prompt":reuse,"top_k":0,"repeat_penalty":1,"dry_multiplier":0,"xtc_probability":0})
        }
        Kind::OpenAi => json!({"max_tokens":room}),
    };
    for part in [&more, &c["engine"]["request"]] {
        for (k, v) in part.as_object().into_iter().flatten() {
            let limit = matches!(
                k.as_str(),
                "max_tokens" | "max_completion_tokens" | "max_new_tokens" | "n_predict"
            );
            let ours = std::ptr::eq(part, &more);
            if out.get(k).is_some() || limit && !ours {
                return Err(format!("engine.request may not change {k}"));
            }
            out[k] = v.clone();
        }
    }
    Ok(out)
}

fn first(vocab: &dyn Vocabulary, c: &Value, item: &Value) -> Checked<u64> {
    let messages = [json!({"role":"user","content":item["turns"][0]})];
    let n = render(&messages)?.ids(vocab)?.len() as u64;
    if c["family"] == "nano" && item["nanoInput"] != n {
        return Err("The vocabulary or template differs from this edition".into());
    }
    Ok(n)
}

pub fn check(c: &Value, s: &Value, item: &Value, vocab: &dyn Vocabulary) -> Checked<Value> {
    let (input, lacks) = (first(vocab, c, item)?, lacks(s, item)?);
    let room = positive(&s["window"])?.saturating_sub(input);
    Ok(
        json!({"id":item["id"],"input":input,"room":room,"reserve":crate::reserve(item),
        "pendingTurns":turns(item)?.len()-1,"supported":lacks.is_none(),"lacks":lacks}),
    )
}

/// The engine must build the same prompt: the same IDs, or the same text.
fn same_prompt(
    addr: SocketAddr,
    (kind, audit): (Kind, Audit),
    messages: &[Value],
    (text, ids): (&str, &[u32]),
    end: Instant,
) -> Checked<&'static str> {
    let mut ask = json!({"messages":messages,"reasoning_effort":"low","chat_template_kwargs":{"reasoning_effort":"low"}});
    if kind == Kind::Radiance {
        // Chat always puts <s> in front. Here it has to be asked for. The
        // reply's count proves that chat really did it.
        ask["add_special_tokens"] = true.into();
    }
    let (same, how) = match audit {
        Audit::Tokens => (
            call(addr, "/tokenize", Some(&ask), end)?["tokens"] == json!(ids),
            "tokens",
        ),
        Audit::Text => {
            let reply = call(addr, "/apply-template", Some(&ask), end)?;
            let theirs = reply["prompt"].as_str().ok_or("Missing prompt text")?;
            // Some add the first token when encoding. The reply's count covers it.
            let plain = |s: &str| s.strip_prefix("<s>").unwrap_or(s).to_owned();
            (plain(theirs) == plain(text), "text")
        }
        Audit::Count => (true, "count"),
    };
    if same {
        Ok(how)
    } else {
        Err("The engine builds a different prompt".into())
    }
}

/// A reported count, or null when the engine leaves it out. Some say -1.
fn maybe(v: &Value) -> Checked<Option<u64>> {
    if v.is_null() || v.as_i64().is_some_and(|n| n < 0) {
        Ok(None)
    } else {
        count(v).map(Some)
    }
}
fn time(v: &Value) -> Checked<Option<f64>> {
    if v.is_null() {
        Ok(None)
    } else {
        ms(v).map(Some)
    }
}

/// Engines keep a few tokens of the context free: Basalt 8, llama.cpp 1.
const SPARE: u64 = 16;

struct Turn<'a> {
    /// What the prompt leaves of the context.
    room: u64,
    input: u64,
    /// Whether earlier tokens may be reused here.
    reuse: bool,
    /// Why an engine without a reuse count is trusted not to reuse.
    note: bool,
    vocab: &'a dyn Vocabulary,
}

fn project(
    reply: &Value,
    s: &Value,
    kind: Kind,
    t: &Turn,
    record: &mut Value,
) -> Checked<(String, Value, Value)> {
    let u = &reply["usage"];
    let choice = &reply["choices"][0];
    let m = &choice["message"];
    let finish = &choice["finish_reason"];
    // Keep what the engine said, even if a check below refuses it.
    record["id"] = reply["id"].clone();
    record["finish"] = finish.clone();
    record["rawUsage"] = u.clone();
    let none = |v: &Value| v.is_null() || v.as_array().is_some_and(Vec::is_empty);
    let input = positive(&u["prompt_tokens"])?;
    let generated = positive(&u["completion_tokens"])?;
    if reply["choices"].as_array().map(Vec::len) != Some(1)
        || reply["model"] != s["model"]
        || m["role"] != "assistant"
        || !none(&m["tool_calls"])
        || !m["function_call"].is_null()
        || !reply["error"].is_null()
        || !some_text(&reply["id"])
        || !(m["content"].is_null() || m["content"].is_string())
        || maybe(&u["total_tokens"])?.is_some_and(|n| n != input + generated)
    {
        return Err("Invalid reply".into());
    }
    if input != t.input {
        return Err(format!(
            "The engine read {input} prompt tokens instead of {}",
            t.input
        ));
    }
    if !matches!(finish.as_str(), Some("stop" | "length"))
        || generated > t.room
        || finish == "length" && generated + SPARE < t.room
    {
        return Err("The engine ended the reply under its own limit".into());
    }
    let details = &u["completion_tokens_details"];
    if !details["reasoning_wrap_up"].is_null() {
        return Err("The engine ended the thinking itself".into());
    }
    let times = &reply["timings"];
    let cached = maybe(&u["prompt_tokens_details"]["cached_tokens"])?.or(maybe(&times["cache_n"])?);
    if cached.is_some_and(|n| n > input) {
        return Err("Invalid reply".into());
    }
    if let Some(n) = cached.filter(|n| !t.reuse && *n > 0) {
        return Err(format!("The engine reused {n} prompt tokens"));
    }
    if cached.is_none() && !t.reuse && !t.note {
        return Err("The engine does not report reused tokens. Say in engine.reuseNote how reuse is turned off".into());
    }
    let text = m["content"].as_str().unwrap_or_default();
    let ids = &choice["token_ids"];
    let (visible, reasoning, control, ended) = if kind == Kind::Radiance || !ids.is_null() {
        let ids: Vec<u32> =
            serde_json::from_value(ids.clone()).map_err(|_| "Missing answer token IDs")?;
        if ids.len() as u64 != generated {
            return Err("Answer token IDs and count differ".into());
        }
        let x = split(t.vocab, &ids)?;
        // A reply may fill the context inside a character.
        let own = String::from_utf8_lossy(&x.text);
        let plain = |s: &str| s.trim_end_matches('\u{fffd}').trim().to_owned();
        if plain(&own) != plain(text) {
            return Err("The answer differs from its own tokens".into());
        }
        (
            Some(x.visible),
            Some(x.reasoning),
            Some(x.control),
            Some(x.ended),
        )
    } else {
        (None, maybe(&details["reasoning_tokens"])?, None, None)
    };
    if reasoning.is_some_and(|n| n > generated) {
        return Err("Invalid reply".into());
    }
    let thinking = super::thinking::text(m, reasoning);
    // Encoding the returned text again is a separate measure, not the count.
    let again = |s: &str| t.vocab.encode(s).map(|v| v.len());
    let more = json!({"generated":generated,"cached":cached,"visible":visible,"reasoning":reasoning,
        "control":control,"endCounted":ended,"recountedVisible":again(text)?,
        "recountedReasoning":thinking.as_str().map(again).transpose()?,"prefillMs":time(&times["prompt_ms"])?,
        "decodeMs":time(&times["predicted_ms"])?,"firstTokenMs":time(&times["ttft_ms"])?,
        "drafted":maybe(&times["draft_n"])?,"accepted":maybe(&times["draft_n_accepted"])?});
    record
        .as_object_mut()
        .unwrap()
        .extend(more.as_object().unwrap().clone());
    super::thinking::note(record, &thinking, text);
    Ok((
        text.to_owned(),
        json!({"input":input,"visible":visible,"reasoning":reasoning,"control":control}),
        thinking,
    ))
}

/// Unix time in milliseconds, for matching with a power log.
fn utc() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

pub fn run(
    origin: &str,
    c: &Value,
    s: &Value,
    item: &Value,
    vocab: &dyn Vocabulary,
    mut save: impl FnMut(&Value) -> Checked<()>,
) -> Checked<Value> {
    let addr = http::address(origin)?;
    let kind = kind(c).ok_or("Not an external engine")?;
    let audit = audit(c, kind).ok_or("Missing engine.audit")?;
    if !nonce(&s["session"]) {
        return Err("Invalid engine session".into());
    }
    let limit = timeout(c)?;
    let hourly = c["routeUsdPerHour"]
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0.)
        .ok_or("Expected a positive whole-route hourly rate")?;
    first(vocab, c, item)?;
    if let Some(lacks) = lacks(s, item)? {
        return Ok(super::unsupported(item, s, "engine", lacks));
    }
    let reuse = c["engine"]["reuse"].as_str().unwrap_or_default();
    let clear = match kind {
        Kind::Radiance if s["reported"]["prefixCache"] != false => Some("/reset_prefix_cache"),
        Kind::Basalt => Some("/v1/cache/clear"),
        _ => None,
    };
    let (mut messages, mut responses, mut usage, mut calls) = (vec![], vec![], vec![], vec![]);
    let mut seen = HashSet::new();
    let (mut status, mut reason) = ("complete", None);
    // Only time the engine spends. Rendering and counting here are free.
    let mut spent = 0.;
    for (i, content) in turns(item)?.into_iter().enumerate() {
        messages.push(json!({"role":"user","content":content}));
        calls.push(json!({"turn":i+1}));
        let record = calls.last_mut().unwrap();
        let may = reuse == "any" || reuse == "turns" && i > 0;
        let mut stage = "preflight";
        let mut begin = Instant::now();
        let mut end = limit.map(|l| begin + l);
        let outcome = (|| {
            let prompt = render(&messages)?;
            let ids = prompt.ids(vocab)?;
            let input = ids.len() as u64;
            let room = positive(&s["window"])?.saturating_sub(input);
            if room <= SPARE {
                return Ok(None);
            }
            let data = body(c, kind, &messages, room, may)?;
            if let Some(path) = clear.filter(|_| !may) {
                // Basalt refuses without a cache. The reply's count decides.
                let done = call(addr, path, Some(&json!({})), soon(limit, BRIEF));
                if kind == Kind::Radiance {
                    done?;
                }
            }
            begin = Instant::now();
            end = limit.map(|l| begin + l);
            record["input"] = input.into();
            record["room"] = room.into();
            record["requestSha256"] = crate::digest(data.to_string().as_bytes()).into();
            record["promptCheckedBy"] = same_prompt(
                addr,
                (kind, audit),
                &messages,
                (&prompt.text(), &ids),
                soon(limit, BRIEF),
            )?
            .into();
            record["countMs"] = elapsed(begin).into();
            stage = "generation";
            let path = "/v1/chat/completions";
            record["startedUtcMs"] = utc().into();
            let sent = Instant::now();
            let answer = ask(addr, path, Some(&data), end);
            record["wallMs"] = elapsed(sent).into();
            record["endedUtcMs"] = utc().into();
            record["elapsedMs"] = elapsed(begin).into();
            let (code, bytes) = answer?;
            record["httpStatus"] = code.into();
            if code != 200 {
                let words: String = String::from_utf8_lossy(&bytes).chars().take(2000).collect();
                record["errorText"] = words.into();
            }
            let reply = parsed(path, (code, bytes))?;
            stage = "reply check";
            if !seen.insert(reply["id"].to_string()) {
                return Err("Repeated reply".into());
            }
            let t = Turn {
                room,
                input,
                reuse: may,
                note: some_text(&c["engine"]["reuseNote"]),
                vocab,
            };
            let out = project(&reply, s, kind, &t, record)?;
            let soon = Instant::now() + Duration::from_secs(60);
            if model(addr, kind, c, soon)?.1["session"] != s["session"] {
                return Err("The engine restarted".into());
            }
            let copied = kind == Kind::Radiance && c["engine"]["lookup"] == false;
            if copied && lookups(addr, soon)? != 0. {
                return Err("The engine used prompt lookup".into());
            }
            Ok::<_, String>(Some(out))
        })();
        spent += record["elapsedMs"]
            .as_f64()
            .unwrap_or_else(|| elapsed(begin));
        let (visible, used, thinking) = match outcome {
            Ok(Some(x)) => x,
            Ok(None) => {
                // Nothing was sent for this turn.
                calls.pop();
                status = "context-full";
                reason = Some(NO_ROOM.into());
                break;
            }
            Err(e) => {
                let past = end.is_some_and(|t| Instant::now() >= t);
                let late = e == TIMEOUT || stage == "generation" && past;
                status = if late { "timeout" } else { "error" };
                reason = Some(format!("Engine {stage} failed: {e}"));
                break;
            }
        };
        // The thinking text goes to the private turn file and nowhere else.
        save(&json!({"call":record,"visible":visible,"thinking":thinking}))?;
        let (full, blank) = (record["finish"] == "length", visible.trim().is_empty());
        messages.push(json!({"role":"assistant","content":visible}));
        responses.push(visible);
        usage.push(used);
        if full {
            status = "context-full";
            reason = Some(FILLED.into());
            break;
        }
        if blank {
            status = "error";
            reason = Some("empty visible answer".into());
            break;
        }
    }
    // A lost request may still run. Withhold price until reconciled.
    let bill = (!matches!(status, "error" | "timeout")).then_some(hourly * spent / 3_600_000.);
    let mut telemetry = s.clone();
    telemetry["calls"] = calls.into();
    Ok(
        json!({"id":item["id"],"status":status,"responses":responses,"usage":usage,"elapsedMs":spent,"serviceUsd":bill,
        "diagnostics":{"mode":"engine","reason":reason,"telemetry":telemetry}}),
    )
}
