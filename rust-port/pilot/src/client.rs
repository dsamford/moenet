//! Native coordinator client. Count and generate receive identical bytes.
//! An answer ends by itself or when it fills the context. No request has an
//! output limit, and a turn has a deadline only if the condition sets one.
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    net::SocketAddr,
    time::{Duration, Instant},
};

pub mod engine;
mod http;
mod remote;
pub mod replay;
mod report;
pub mod template;
#[cfg(test)]
mod tests;
mod thinking;
use http::{exchange, request};
pub use report::join;

fn count(v: &Value) -> Result<u64, String> {
    v.as_u64()
        .filter(|n| *n < 1u64 << 53)
        .ok_or_else(|| "Invalid native count".into())
}
fn positive(v: &Value) -> Result<u64, String> {
    count(v).and_then(|n| {
        if n > 0 {
            Ok(n)
        } else {
            Err("Expected a positive native count".into())
        }
    })
}
fn ms(v: &Value) -> Result<f64, String> {
    v.as_f64()
        .filter(|x| x.is_finite() && *x >= 0.)
        .ok_or_else(|| "Invalid native timing".into())
}
fn nonce(v: &Value) -> bool {
    v.as_str().is_some_and(|s| {
        s.len() == 32
            && s.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    })
}
pub fn seq(id: &Value) -> Result<u32, String> {
    sequence(id, "chatcmpl-")
}
fn sequence(id: &Value, prefix: &str) -> Result<u32, String> {
    let err = "Malformed native response ID";
    let (stamp, n) = id
        .as_str()
        .and_then(|s| s.strip_prefix(prefix))
        .and_then(|s| s.split_once('-'))
        .ok_or(err)?;
    let decimal = |s: &str| {
        !s.is_empty()
            && s.bytes().all(|b| b.is_ascii_digit())
            && (s.len() == 1 || !s.starts_with('0'))
    };
    if !decimal(stamp) || !decimal(n) || stamp.parse::<u64>().is_err() {
        return Err(err.into());
    }
    n.parse().map_err(|_| err.into())
}
/// For everything but the answer itself.
const BRIEF: Duration = Duration::from_secs(1800);
/// The longest time of one turn, or null for no limit.
fn timeout(c: &Value) -> Result<Option<Duration>, String> {
    if c.get("timeoutMs").is_some_and(Value::is_null) {
        return Ok(None);
    }
    let ms = positive(&c["timeoutMs"])?;
    if ms > i32::MAX as u64 {
        return Err("Invalid native timeout".into());
    }
    Ok(Some(Duration::from_millis(ms)))
}
fn soon(limit: Option<Duration>, most: Duration) -> Instant {
    Instant::now() + limit.map_or(most, |l| l.min(most))
}
fn elapsed(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

pub fn service(origin: &str, condition: &Value) -> Result<Value, String> {
    let addr = http::address(origin)?;
    let end = soon(timeout(condition)?, Duration::from_secs(60));
    if request(addr, "/health", None, end)?["status"] != "ok" {
        return Err("Native service is not ready".into());
    }
    let list = request(addr, "/v1/models", None, end)?;
    let data = &list["data"];
    let m = &data[0];
    if data.as_array().map(Vec::len) != Some(1)
        || m["moenet_pilot"] != 1
        || !m["id"].as_str().is_some_and(|s| !s.trim().is_empty())
        || m["id"] != condition["model"]
        || !matches!(m["family"].as_str(), Some("nano" | "flash"))
        || m["family"] != condition["family"]
        || !nonce(&m["moenet_session"])
        || positive(&m["context_length"])? > 1_048_576
        || count(&m["remote_count"])? != count(&condition["remoteCount"])?
    {
        return Err("Native model, session, protocol or remote count mismatch".into());
    }
    if positive(&m["max_output"])? < positive(&m["context_length"])? {
        return Err("The service limits its answers. Leave max_output out of its plan".into());
    }
    Ok(
        json!({"session":m["moenet_session"],"model":m["id"],"family":m["family"],
        "remoteCount":m["remote_count"],"window":m["context_length"],
        "bodyBytes":positive(&m["body_bytes"])?}),
    )
}

/// Keep the wire format stable for the offline tokenizer audit. Without a
/// limit the service uses what the prompt leaves of the context.
pub fn body(service: &Value, messages: &[Value]) -> String {
    #[derive(Serialize)]
    struct Request<'a> {
        model: &'a Value,
        messages: &'a [Value],
        temperature: u8,
        reasoning_effort: &'static str,
        stream: bool,
        moenet_session: &'a Value,
    }
    serde_json::to_string(&Request {
        model: &service["model"],
        messages,
        temperature: 0,
        reasoning_effort: "low",
        stream: false,
        moenet_session: &service["session"],
    })
    .expect("JSON values serialize")
}

/// What a case lacks before it is sent: free space after the first prompt.
/// The same rule for every engine. It admits a case and never ends an answer.
pub fn lacks(service: &Value, item: &Value) -> Result<Option<Value>, String> {
    let (input, reserve) = (positive(&item["nanoInput"])?, crate::reserve(item));
    let (need, window) = (input + reserve, positive(&service["window"])?);
    Ok((need > window).then(|| {
        json!({"limit":"context","needed":need,"available":window,"input":input,"reserve":reserve})
    }))
}

fn turns(item: &Value) -> Result<Vec<&str>, String> {
    let err = "Invalid pilot item";
    let all = item["turns"].as_array().ok_or(err)?;
    if all.is_empty() {
        return Err(err.into());
    }
    let text = |t: &'_ Value| t.as_str().is_some_and(|s| !s.trim().is_empty());
    if !all.iter().all(text) {
        return Err(err.into());
    }
    Ok(all.iter().filter_map(Value::as_str).collect())
}

/// One request and its counts. `room` is what the prompt leaves.
struct Counted {
    payload: String,
    input: u64,
    room: u64,
}
/// None when the history alone fills the context.
fn measure(
    addr: SocketAddr,
    s: &Value,
    item: &Value,
    messages: &[Value],
    end: Instant,
) -> Result<Option<Counted>, String> {
    let payload = body(s, messages);
    if payload.len() as u64 > positive(&s["bodyBytes"])? {
        return Err("Prompt exceeds native HTTP body limit".into());
    }
    let (status, bytes) = exchange(addr, "/v1/chat/count", Some(&payload), end)?;
    let x: Value = serde_json::from_slice(&bytes).map_err(|_| "Invalid native JSON")?;
    if status != 200 {
        let why = x["error"]["message"].as_str().unwrap_or_default();
        return if status == 400 && messages.len() > 1 && why.contains(FULL) {
            Ok(None)
        } else {
            Err("Native request refused".into())
        };
    }
    let input = positive(&x["prompt_tokens"])?;
    let window = positive(&s["window"])?;
    let room = window
        .checked_sub(input)
        .filter(|n| *n > 0)
        .ok_or("Invalid native count")?;
    if x["model"] != s["model"]
        || x["moenet_session"] != s["session"]
        || x["context_length"] != window
        || positive(&x["max_output"])? < window
        || x["max_tokens"] != room
        || (messages.len() == 1 && s["family"] == "nano" && item["nanoInput"] != input)
    {
        return Err("Native tokenizer, session or limits changed".into());
    }
    Ok(Some(Counted {
        payload,
        input,
        room,
    }))
}
/// How the service refuses a prompt that leaves nothing.
const FULL: &str = "fills the whole context";
/// Reasons of the status `context-full`.
const FILLED: &str = "the answer filled the context";
const NO_ROOM: &str = "the next turn no longer fits the context";

/// Only the first turn is knowable before a run. Future turns are measured
/// with the model's own visible history, right before each submission.
pub fn check(
    origin: &str,
    condition: &Value,
    service: &Value,
    item: &Value,
) -> Result<Value, String> {
    let addr = http::address(origin)?;
    let turns = turns(item)?;
    let messages = [json!({"role":"user","content":turns[0]})];
    let end = soon(timeout(condition)?, BRIEF);
    let n = measure(addr, service, item, &messages, end)?.ok_or("Invalid native count")?;
    Ok(
        json!({"id":item["id"],"input":n.input,"bodyBytes":n.payload.len(),"room":n.room,
        "reserve":crate::reserve(item),"pendingTurns":turns.len()-1}),
    )
}

fn project(reply: &Value, s: &Value, call: &mut Value) -> Result<(String, Value, Value), String> {
    let u = &reply["usage"];
    let input = positive(&u["prompt_tokens"])?;
    let generated = positive(&u["completion_tokens"])?;
    let cached = count(&u["prompt_tokens_details"]["cached_tokens"])?;
    let details = &u["completion_tokens_details"];
    let visible = count(&details["visible_tokens"])?;
    let reasoning = count(&details["reasoning_tokens"])?;
    let control = count(&details["control_tokens"])?;
    let choice = &reply["choices"][0];
    let m = &choice["message"];
    let finish = &choice["finish_reason"];
    let room = positive(&call["room"])?;
    let hidden = &m["reasoning_content"];
    if reply["model"] != s["model"]
        || reply["moenet_session"] != s["session"]
        || reply["choices"].as_array().map(Vec::len) != Some(1)
        || m["role"] != "assistant"
        || !m["tool_calls"].is_null()
        || !m["function_call"].is_null()
        || !reply["error"].is_null()
        || !matches!(finish.as_str(), Some("stop" | "length"))
        || input != positive(&call["input"])?
        || generated > room
        || (finish == "length" && generated != room)
        || input + generated != count(&u["total_tokens"])?
        || visible + reasoning + control != generated
        || cached > input
        || (!hidden.is_null() && hidden != "" && reasoning == 0)
    {
        return Err("Invalid native response or usage".into());
    }
    let text = m["content"].as_str().ok_or("Missing native answer")?;
    if visible == 0 && !text.is_empty() {
        return Err("Invalid native visible count".into());
    }
    let times = &reply["timings"];
    let policy = &reply["moenet"];
    let mut stats = json!({"id":reply["id"],"finish":finish,"generated":generated,"cached":cached,
        "visible":visible,"reasoning":reasoning,"control":control,"prefillMs":ms(&times["prompt_ms"])?,
        "decodeMs":ms(&times["predicted_ms"])?,"batchRows":positive(&policy["batch_rows"])?,
        "coordinatorRows":positive(&policy["coordinator_rows"])?,"pipeline":positive(&policy["pipeline"])?});
    if let Some(peers) = remote::check(policy, s)? {
        stats["remotePrompt"] = peers;
    }
    call.as_object_mut()
        .unwrap()
        .extend(stats.as_object().unwrap().clone());
    let thinking = thinking::text(m, Some(reasoning));
    thinking::note(call, &thinking, text);
    Ok((
        text.to_owned(),
        json!({"input":input,"visible":visible,"reasoning":reasoning,"control":control}),
        thinking,
    ))
}

/// A case that does not fit. Nothing was sent and nothing is owed.
pub fn unsupported(item: &Value, service: &Value, mode: &str, lacks: Value) -> Value {
    let mut telemetry = service.clone();
    telemetry["calls"] = json!([]);
    json!({"id":item["id"],"status":"unsupported","responses":[],"usage":[],"elapsedMs":0,"serviceUsd":0,
        "diagnostics":{"mode":mode,"reason":"does not fit this service","lacks":lacks,"telemetry":telemetry}})
}

pub fn run(
    origin: &str,
    condition: &Value,
    service: &Value,
    item: &Value,
    mut save: impl FnMut(&Value) -> Result<(), String>,
) -> Result<Value, String> {
    let addr = http::address(origin)?;
    let turns = turns(item)?;
    if !nonce(&service["session"]) {
        return Err("Invalid native session".into());
    }
    let limit = timeout(condition)?;
    let hourly = condition["routeUsdPerHour"]
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0.)
        .ok_or("Expected a positive whole-route hourly rate")?;
    let (mut messages, mut responses, mut usage, mut calls) = (vec![], vec![], vec![], vec![]);
    let mut seen = HashSet::new();
    let start = Instant::now();
    let (mut status, mut reason) = ("complete", None);
    for (i, content) in turns.into_iter().enumerate() {
        let begin = Instant::now();
        let end = limit.map(|l| begin + l);
        messages.push(json!({"role":"user","content":content}));
        calls.push(json!({"turn":i+1}));
        let call = calls.last_mut().unwrap();
        let mut stage = "preflight";
        let result = (|| {
            let until = end.unwrap_or(begin + BRIEF);
            let Some(n) = measure(addr, service, item, &messages, until)? else {
                return Ok(None);
            };
            call["input"] = n.input.into();
            call["room"] = n.room.into();
            call["requestSha256"] = crate::digest(n.payload.as_bytes()).into();
            call["countMs"] = elapsed(begin).into();
            stage = "generation";
            let reply = request(addr, "/v1/chat/completions", Some(&n.payload), end)?;
            stage = "response verification";
            if !seen.insert(seq(&reply["id"])?) {
                return Err("Repeated native response".into());
            }
            project(&reply, service, call).map(Some)
        })();
        let (visible, used, thinking) = match result {
            Ok(Some(x)) => x,
            Ok(None) => {
                // Nothing was sent for this turn.
                calls.pop();
                status = "context-full";
                reason = Some(NO_ROOM.into());
                break;
            }
            Err(e) => {
                status = if e == http::TIMEOUT || end.is_some_and(|t| Instant::now() >= t) {
                    "timeout"
                } else {
                    "error"
                };
                reason = Some(format!("Native {stage} failed"));
                break;
            }
        };
        call["elapsedMs"] = elapsed(begin).into();
        // The thinking text goes to the private turn file and nowhere else.
        save(&json!({"call":call,"visible":visible,"thinking":thinking}))?;
        responses.push(visible.clone());
        usage.push(used);
        if call["finish"] == "length" {
            status = "context-full";
            reason = Some(FILLED.into());
            break;
        }
        if visible.trim().is_empty() {
            status = "error";
            reason = Some("empty visible answer".into());
            break;
        }
        messages.push(json!({"role":"assistant","content":visible}));
    }
    let elapsed_ms = elapsed(start);
    // A lost request may still run. Withhold price until reconciled.
    let bill = (!matches!(status, "error" | "timeout")).then_some(hourly * elapsed_ms / 3_600_000.);
    let mut telemetry = service.clone();
    telemetry["calls"] = calls.into();
    Ok(
        json!({"id":item["id"],"status":status,"responses":responses,"usage":usage,
        "elapsedMs":elapsed_ms,"serviceUsd":bill,"diagnostics":{"mode":"rust","reason":reason,"telemetry":telemetry}}),
    )
}
