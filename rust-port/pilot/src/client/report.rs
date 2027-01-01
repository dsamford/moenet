//! The coordinator retains only a suffix. Match session and sequence first,
//! then verify the issued measurements. Missing records stay unmatched.
use super::{count, ms, nonce, positive, seq};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

fn ended(v: &Value) -> bool {
    matches!(
        v.as_str(),
        Some("done" | "stopped" | "failed" | "changed" | "gone")
    )
}

pub fn join(study: &Value, report: &Value) -> Result<Value, String> {
    let err = "Invalid or unfinished native session report";
    let owner = &report["coordinator"];
    let workers = report["workers"].as_array().ok_or(err)?;
    let ranges = owner["ranges"].as_array().ok_or(err)?;
    let answers = owner["answers"].as_array().ok_or(err)?;
    if report["version"] != 1
        || !nonce(&report["session"])
        || !nonce(&owner["moenet_session"])
        || !(1..=8).contains(&workers.len())
        || ranges.len() != workers.len()
        || !ended(&owner["reason"])
    {
        return Err(err.into());
    }
    let mut missing = 0;
    for (worker, r) in workers.iter().zip(ranges) {
        let (first, end) = (count(&r["first"])?, positive(&r["end"])?);
        if first >= end {
            return Err("Invalid native layer range".into());
        }
        if worker == "no-answer" {
            missing += 1;
            continue;
        }
        let p = &worker["part"];
        if p["first"] != first || p["end"] != end || !ended(&p["reason"]) {
            return Err("Mismatched native worker report".into());
        }
    }
    let mut index = HashMap::new();
    for a in answers {
        if a["seq"].is_null() {
            continue;
        }
        let id = u32::try_from(count(&a["seq"])?).map_err(|_| "Invalid report sequence")?;
        if index.insert(id, a).is_some() {
            return Err("Duplicate native report sequence".into());
        }
        if !a["draft"].is_null()
            && !a["draft"]
                .as_array()
                .is_some_and(|v| v.len() == 3 && v.iter().all(|x| count(x).is_ok()))
        {
            return Err("Invalid native draft measurements".into());
        }
    }
    let mut seen = HashSet::new();
    let (mut entries, mut matched, mut unverified) = (vec![], 0, 0);
    let context = positive(&owner["context"])?;
    for row in study["rows"].as_array().ok_or("Invalid study")? {
        let x = &row["execution"]["diagnostics"];
        if x["mode"] != "rust" {
            continue;
        }
        let t = &x["telemetry"];
        if t["session"] != owner["moenet_session"]
            || t["window"] != context
            || t["remoteCount"] != workers.len()
        {
            return Err("Different native session or assignment".into());
        }
        for call in t["calls"].as_array().ok_or("Invalid native capture")? {
            if call["id"].is_null() {
                unverified += 1;
                continue;
            }
            let n = seq(&call["id"])?;
            if !seen.insert(n) {
                return Err("Repeated native response".into());
            }
            let mut entry =
                json!({"id":row["id"],"turn":positive(&call["turn"])?,"seq":n,"matched":false});
            if let Some(a) = index.get(&n) {
                let prompt = positive(&call["input"])?;
                let generated = positive(&call["generated"])?;
                let cached = count(&call["cached"])?;
                if a["prompt"] != prompt
                    || a["output"] != generated
                    || a["reused"] != cached
                    || cached > prompt
                    || prompt + generated > context
                    || a["finish"] != call["finish"]
                    || !matches!(a["finish"].as_str(), Some("stop" | "length"))
                    || count(&a["prompt_ms"])? as f64 != ms(&call["prefillMs"])?.floor()
                    || count(&a["output_ms"])? as f64 != ms(&call["decodeMs"])?.floor()
                {
                    return Err("Mismatched native answer telemetry".into());
                }
                entry["matched"] = true.into();
                entry["draft"] = a["draft"].clone();
                matched += 1;
            }
            entries.push(entry);
        }
    }
    if entries.is_empty() {
        return Err("No native answers to join".into());
    }
    Ok(
        json!({"session":report["session"],"reason":owner["reason"],"missingWorkers":missing,
        "unverified":unverified,"matched":matched,"complete":unverified==0&&missing==0&&matched==entries.len(),
        "entries":entries}),
    )
}
