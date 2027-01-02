//! Capped raw-token requests for performance checks, separate from scored chat.
use super::*;

pub fn shape(label: &str) -> Result<(usize, usize), String> {
    match label {
        "4k" => Ok((4096, 256)),
        "16k" => Ok((16384, 1024)),
        "128k" => Ok((131072, 1024)),
        _ => Err("Choose 4k, 16k or 128k".into()),
    }
}

pub fn valid_ids(ids: &Value, n: usize) -> bool {
    ids.as_array()
        .is_some_and(|v| v.len() == n && v.iter().all(|id| id.as_u64().is_some_and(|x| x < 262144)))
}

/// Reuse the checked session for both requests. Never mix cached and uncached runs.
pub fn invoke(
    origin: &str,
    condition: &Value,
    session: &Value,
    fixture: &Value,
) -> Result<Value, String> {
    let (n, cap) = shape(fixture["shape"].as_str().unwrap_or(""))?;
    if !valid_ids(&fixture["prompt"], n) || positive(&session["window"])? < (n + cap) as u64 {
        return Err(
            "Wrong prompt length, invalid ID or insufficient context for the full cap".into(),
        );
    }
    let payload = json!({"prompt":fixture["prompt"],"model":session["model"],
        "moenet_session":session["session"],"temperature":0,"stream":false,
        "return_token_ids":true,"max_tokens":cap})
    .to_string();
    if payload.len() as u64 > positive(&session["bodyBytes"])? {
        return Err("Increase the native service body limit for this workload".into());
    }
    let addr = http::address(origin)?;
    let limit = timeout(condition)?;
    let start = Instant::now();
    let result = request(
        addr,
        "/v1/completions",
        Some(&payload),
        limit.map(|t| start + t),
    )?;
    let wall = elapsed(start);
    let choice = &result["choices"][0];
    let u = &result["usage"];
    let generated = positive(&u["completion_tokens"])?;
    let reason = &choice["finish_reason"];
    let rows = &result["moenet"];
    if result["moenet_session"] != session["session"]
        || result["model"] != session["model"]
        || result["object"] != "text_completion"
        || result["choices"].as_array().map(Vec::len) != Some(1)
        || choice["index"] != 0
        || generated > cap as u64
        || !valid_ids(&choice["token_ids"], generated as usize)
        || u["prompt_tokens"] != n
        || u["total_tokens"] != n as u64 + generated
        || u["prompt_tokens_details"]["cached_tokens"] != 0
        || !(reason == "stop" && rows.get("limited_by").is_none()
            || reason == "length" && generated == cap as u64 && rows["limited_by"] == "max_tokens")
    {
        return Err(
            "Invalid or cached native completion, unexpected limit or session change".into(),
        );
    }
    // The scored client also accepts older Nano sessions with no link evidence.
    // For a timing comparison we need the actual negotiated settings every time.
    let peers = match remote::check(rows, session)? {
        Some(peers) => peers,
        None if count(&session["remoteCount"])? == 0 => json!([]),
        None => return Err("Missing negotiated replay settings".into()),
    };
    let prefill = ms(&result["timings"]["prompt_ms"])?;
    let decode = ms(&result["timings"]["predicted_ms"])?;
    let rate = |n: u64, t: f64| (n > 0 && t > 0.).then(|| n as f64 * 1000. / t);
    Ok(
        json!({"sequence":sequence(&result["id"],"cmpl-")?,"ids":choice["token_ids"],
       "generated":generated,"finish":reason,"fullLength":generated == cap as u64,
       "promptMs":prefill,"decodeMs":decode,"wallMs":wall,
       "promptTokensPerSecond":rate(n as u64,prefill),
       "decodeTokensPerSecond":rate(generated-1,decode),
       "batchRows":positive(&rows["batch_rows"])?,"coordinatorRows":positive(&rows["coordinator_rows"])?,
       "pipeline":positive(&rows["pipeline"])?,"remotePrompt":peers}),
    )
}
