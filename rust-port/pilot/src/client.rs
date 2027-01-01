//! Native coordinator client. Count and generate receive identical bytes.
//! Every turn has one absolute deadline spanning both operations.
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    net::SocketAddr,
    time::{Duration, Instant},
};

mod http;
mod remote;
mod report;
#[cfg(test)]
mod tests;
use http::request;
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
    let err = "Malformed native response ID";
    let (stamp, n) = id
        .as_str()
        .and_then(|s| s.strip_prefix("chatcmpl-"))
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
fn timeout(c: &Value) -> Result<Duration, String> {
    let ms = positive(&c["timeoutMs"])?;
    if ms > i32::MAX as u64 {
        return Err("Invalid native timeout".into());
    }
    Ok(Duration::from_millis(ms))
}
fn elapsed(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

pub fn service(origin: &str, condition: &Value) -> Result<Value, String> {
    let addr = http::address(origin)?;
    let end = Instant::now() + timeout(condition)?.min(Duration::from_secs(60));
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
    Ok(
        json!({"session":m["moenet_session"],"model":m["id"],"family":m["family"],
        "remoteCount":m["remote_count"],"window":m["context_length"],"output":positive(&m["max_output"])?,
        "bodyBytes":positive(&m["body_bytes"])?}),
    )
}

/// Keep the wire format stable for the offline tokenizer audit.
pub fn body(service: &Value, messages: &[Value], cap: u64) -> String {
    #[derive(Serialize)]
    struct Request<'a> {
        model: &'a Value,
        messages: &'a [Value],
        max_tokens: u64,
        temperature: u8,
        reasoning_effort: &'static str,
        stream: bool,
        moenet_session: &'a Value,
    }
    serde_json::to_string(&Request {
        model: &service["model"],
        messages,
        max_tokens: cap,
        temperature: 0,
        reasoning_effort: "low",
        stream: false,
        moenet_session: &service["session"],
    })
    .expect("JSON values serialize")
}

fn window(s: &Value, input: u64, cap: u64) -> Result<(), String> {
    if input == 0
        || cap == 0
        || cap > positive(&s["output"])?.min(256_000)
        || input > positive(&s["window"])?.min(1_000_000).saturating_sub(cap)
    {
        return Err("Request exceeds the shared token profile or assigned capacity".into());
    }
    Ok(())
}

fn turns<'a>(s: &Value, item: &'a Value) -> Result<Vec<(&'a str, u64)>, String> {
    let err = "Invalid native pilot item";
    let messages = item["turns"].as_array().ok_or(err)?;
    let caps = item["caps"].as_array().ok_or(err)?;
    if messages.is_empty() || messages.len() != caps.len() || !nonce(&s["session"]) {
        return Err(err.into());
    }
    messages
        .iter()
        .zip(caps)
        .map(|(m, cap)| {
            let text = m.as_str().filter(|x| !x.trim().is_empty()).ok_or(err)?;
            let cap = positive(cap)?;
            window(s, 1, cap)?;
            Ok((text, cap))
        })
        .collect()
}

fn measure(
    addr: SocketAddr,
    s: &Value,
    item: &Value,
    messages: &[Value],
    cap: u64,
    end: Instant,
) -> Result<(String, u64), String> {
    let payload = body(s, messages, cap);
    if payload.len() as u64 > positive(&s["bodyBytes"])? {
        return Err("Prompt exceeds native HTTP body limit".into());
    }
    let x = request(addr, "/v1/chat/count", Some(&payload), end)?;
    let input = positive(&x["prompt_tokens"])?;
    if x["model"] != s["model"]
        || x["moenet_session"] != s["session"]
        || x["context_length"] != s["window"]
        || x["max_output"] != s["output"]
        || x["max_tokens"] != cap
        || (messages.len() == 1 && s["family"] == "nano" && item["nanoInput"] != input)
    {
        return Err("Native tokenizer, session or limits changed".into());
    }
    window(s, input, cap)?;
    Ok((payload, input))
}

/// Only the first turn is knowable before a run. Future turns are measured
/// with the model's own visible history, right before each submission.
pub fn check(
    origin: &str,
    condition: &Value,
    service: &Value,
    item: &Value,
) -> Result<Value, String> {
    let addr = http::address(origin)?;
    let turns = turns(service, item)?;
    let (first, cap) = turns[0];
    let messages = [json!({"role":"user","content":first})];
    let (payload, input) = measure(
        addr,
        service,
        item,
        &messages,
        cap,
        Instant::now() + timeout(condition)?,
    )?;
    Ok(
        json!({"id":item["id"],"input":input,"bodyBytes":payload.len(),"cap":cap,
        "finalCap":turns.last().unwrap().1,"pendingTurns":turns.len()-1}),
    )
}

fn project(reply: &Value, s: &Value, call: &mut Value) -> Result<(String, Value), String> {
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
    let cap = positive(&call["cap"])?;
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
        || generated > cap
        || (finish == "length" && generated != cap)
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
    Ok((
        text.to_owned(),
        json!({"input":input,"visible":visible,"reasoning":reasoning,"control":control}),
    ))
}

pub fn run(
    origin: &str,
    condition: &Value,
    service: &Value,
    item: &Value,
    mut save: impl FnMut(&Value) -> Result<(), String>,
) -> Result<Value, String> {
    let addr = http::address(origin)?;
    let turns = turns(service, item)?;
    let limit = timeout(condition)?;
    let hourly = condition["routeUsdPerHour"]
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0.)
        .ok_or("Expected a positive whole-route hourly rate")?;
    let (mut messages, mut responses, mut usage, mut calls) = (vec![], vec![], vec![], vec![]);
    let mut seen = HashSet::new();
    let start = Instant::now();
    let (mut status, mut reason) = ("complete", None);
    for (i, (content, cap)) in turns.into_iter().enumerate() {
        let begin = Instant::now();
        let end = begin + limit;
        messages.push(json!({"role":"user","content":content}));
        calls.push(json!({"turn":i+1,"cap":cap}));
        let call = calls.last_mut().unwrap();
        let mut stage = "preflight";
        let result = (|| {
            let (payload, input) = measure(addr, service, item, &messages, cap, end)?;
            call["input"] = input.into();
            call["requestSha256"] = crate::digest(payload.as_bytes()).into();
            call["countMs"] = elapsed(begin).into();
            stage = "generation";
            let reply = request(addr, "/v1/chat/completions", Some(&payload), end)?;
            stage = "response verification";
            if !seen.insert(seq(&reply["id"])?) {
                return Err("Repeated native response".into());
            }
            project(&reply, service, call)
        })();
        let (visible, used) = match result {
            Ok(x) => x,
            Err(e) => {
                status = if e == http::TIMEOUT || Instant::now() >= end {
                    "timeout"
                } else {
                    "error"
                };
                reason = Some(format!("Native {stage} failed"));
                break;
            }
        };
        call["elapsedMs"] = elapsed(begin).into();
        // Only verified visible text and numeric accounting enter the record.
        save(&json!({"call":call,"visible":visible}))?;
        responses.push(visible.clone());
        usage.push(used);
        if call["finish"] == "length" {
            status = "truncated";
            reason = Some("generation limit reached".into());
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
