//! Compare two recorded conditions. Both answered the same prompts under the
//! same output rule, or there is no comparison. Unknown values stay null.
use crate::{client::engine, score};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

type Checked<T> = Result<T, String>;

/// One recorded condition with its two verified books.
pub struct Side {
    pub condition: Value,
    pub books: [Value; 2],
}

fn rows(side: &Side) -> Checked<BTreeMap<&str, &Value>> {
    let mut out = BTreeMap::new();
    for book in &side.books {
        for r in book["rows"].as_array().ok_or("Missing rows")? {
            if !r["status"].is_null() {
                out.insert(r["id"].as_str().ok_or("Invalid row")?, r);
            }
        }
    }
    Ok(out)
}
fn calls(row: &Value) -> &[Value] {
    row["execution"]["diagnostics"]["telemetry"]["calls"]
        .as_array()
        .map_or(&[], Vec::as_slice)
}
fn carried(row: &Value) -> bool {
    !row["execution"]["carried"].is_null()
}
fn supported(row: &Value) -> bool {
    row["status"] != "unsupported"
}
/// Null as soon as one call leaves the value out.
fn sum(all: &[&Value], key: &str) -> Value {
    let total: Option<f64> = all.iter().map(|c| c[key].as_f64()).sum();
    match total {
        Some(n) if all.iter().all(|c| c[key].is_u64()) => json!(n as u64),
        Some(n) => json!(n),
        None => Value::Null,
    }
}
fn rate(tokens: Option<f64>, ms: &Value) -> Option<f64> {
    let ms = ms.as_f64().filter(|ms| *ms > 0.)?;
    Some(tokens? * 1000. / ms)
}
fn measure(rows: &[&Value]) -> Value {
    let all: Vec<&Value> = rows.iter().flat_map(|r| calls(r)).collect();
    let mut out =
        json!({"elapsedMs":rows.iter().filter_map(|r| r["elapsedMs"].as_f64()).sum::<f64>()});
    for key in [
        "input",
        "cached",
        "generated",
        "visible",
        "reasoning",
        "recountedVisible",
        "recountedReasoning",
        "prefillMs",
        "decodeMs",
        "drafted",
        "accepted",
    ] {
        out[key] = sum(&all, key);
    }
    let fresh = out["input"]
        .as_f64()
        .zip(out["cached"].as_f64())
        .map(|(i, c)| i - c);
    out["promptPerSecond"] = json!(rate(fresh, &out["prefillMs"]));
    out["outputPerSecond"] = json!(rate(out["generated"].as_f64(), &out["decodeMs"]));
    out
}

/// Whole-route money for the same work, at each declared price.
fn money(c: &Value, ms: f64) -> Value {
    let mut all = vec![("route", &c["routeUsdPerHour"], &Value::Null)];
    for name in ["own", "rental"] {
        let p = &c["prices"][name];
        if !p.is_null() {
            all.push((name, &p["usdPerHour"], p));
        }
    }
    all.into_iter()
        .filter_map(|(name, hourly, p)| {
            let usd = hourly.as_f64()? * ms / 3_600_000.;
            Some((
                name.to_owned(),
                json!({"usd":usd,"half":usd/2.,"double":usd*2.,"source":p["source"],"date":p["date"]}),
            ))
        })
        .collect::<serde_json::Map<_, _>>()
        .into()
}

pub fn compare(items: &[Value], a: &Side, b: &Side) -> Checked<Value> {
    for key in ["family", "timeoutMs"] {
        if a.condition[key] != b.condition[key] {
            return Err(format!(
                "The conditions differ in {key}. They cannot be compared"
            ));
        }
    }
    for book in 0..2 {
        if a.books[book]["edition"] != b.books[book]["edition"] {
            return Err("The editions differ. They cannot be compared".into());
        }
    }
    let (left, right) = (rows(a)?, rows(b)?);
    let mut cases = vec![];
    let (mut both, mut common) = (vec![], vec![]);
    for item in items {
        let id = item["id"].as_str().ok_or("Invalid item")?;
        let (Some(x), Some(y)) = (left.get(id), right.get(id)) else {
            continue;
        };
        let (x, y) = (*x, *y);
        // The stored hash covers the ID and every turn.
        if x["execution"]["promptSha256"] != y["execution"]["promptSha256"] {
            return Err(format!("{id}: the prompts differ"));
        }
        for (i, (p, q)) in calls(x).iter().zip(calls(y)).enumerate() {
            let input = [&p["input"], &q["input"]];
            let counted = input.iter().all(|n| !n.is_null());
            if i == 0 && counted && input[0] != input[1] {
                return Err(format!("{id}: the prompt tokens differ"));
            }
        }
        common.push((item, x, y));
        if x["status"] == "complete" && y["status"] == "complete" {
            both.push((x, y));
        }
        let side = |r: &Value| {
            let mut out = measure(&[r]);
            out["status"] = r["status"].clone();
            out["carried"] = json!(carried(r));
            out["reason"] = r["execution"]["diagnostics"]["reason"].clone();
            out["lacks"] = r["execution"]["diagnostics"]["lacks"].clone();
            out["correct"] = json!(score::direct(item, r));
            for key in ["room", "finish", "thinkingText", "ending"] {
                out[key] = calls(r).iter().map(|c| c[key].clone()).collect();
            }
            out
        };
        cases.push(
            json!({"id":id,"domain":item["domain"],"topic":item["topic"],"a":side(x),"b":side(y)}),
        );
    }
    if common.is_empty() {
        return Err("No case was recorded in both runs".into());
    }
    let solved = |supported_only: bool| {
        let all: Vec<_> = common
            .iter()
            .filter(|(_, x, y)| !supported_only || supported(x) && supported(y))
            .filter_map(|(i, x, y)| score::direct(i, x).zip(score::direct(i, y)))
            .collect();
        let n = |f: fn(&(bool, bool)) -> bool| all.iter().filter(|v| f(v)).count();
        json!({"cases":all.len(),"a":n(|v|v.0),"b":n(|v|v.1),"onlyA":n(|v|v.0&&!v.1),"onlyB":n(|v|v.1&&!v.0)})
    };
    let count = |f: fn(&Value) -> bool| json!({"a":common.iter().filter(|c|f(c.1)).count(),"b":common.iter().filter(|c|f(c.2)).count()});
    let (who_a, who_b) = (
        engine::describe(&a.condition),
        engine::describe(&b.condition),
    );
    let mut notes = vec![];
    if who_a["base"].is_null() || who_b["base"].is_null() {
        notes.push("A base model is not declared. Quality may differ because of the model.".into());
    } else if who_a["base"] != who_b["base"] {
        notes.push(format!(
            "DIFFERENT BASE MODELS: {} and {}. Quality differences are not the engine's alone.",
            who_a["base"], who_b["base"]
        ));
    }
    if who_a["weights"].is_null() || who_b["weights"].is_null() {
        notes.push("Weights are not declared for both runs.".into());
    }
    // An answer that fills the smaller context might have ended in the larger.
    let windows = |k: usize| -> BTreeSet<u64> {
        let side = common.iter().map(|c| if k == 0 { c.1 } else { c.2 });
        side.filter_map(|r| r["execution"]["diagnostics"]["telemetry"]["window"].as_u64())
            .collect()
    };
    if windows(0) != windows(1) {
        notes.push(format!(
            "The contexts differ: {:?} and {:?} tokens. An answer may use all that its prompt leaves.",
            windows(0),
            windows(1)
        ));
    }
    for key in ["reuse", "lookup", "drafter"] {
        if who_a[key] != who_b[key] {
            notes.push(format!("{key} differs: {} and {}.", who_a[key], who_b[key]));
        }
    }
    let side = |s: &Side,
                who: Value,
                rows: Vec<&Value>,
                other: &BTreeMap<&str, &Value>,
                own: &BTreeMap<&str, &Value>| {
        let m = measure(&rows);
        json!({"engine":who,"system":s.condition["system"],"policyId":s.condition["policyId"],
            "money":money(&s.condition, m["elapsedMs"].as_f64().unwrap_or(0.)),"measured":m,
            "recordedOnlyHere":own.keys().filter(|k|!other.contains_key(*k)).collect::<Vec<_>>()})
    };
    // A time from an older run next to a new one may show the day, not the engine.
    let timed: Vec<_> = both
        .iter()
        .filter(|(x, y)| carried(x) == carried(y))
        .collect();
    if timed.len() < both.len() {
        notes.push(format!(
            "Times and prices leave out {} pairs in which only one answer was carried over.",
            both.len() - timed.len()
        ));
    }
    let (xs, ys) = timed.iter().map(|&&p| p).unzip();
    Ok(
        json!({"scope":crate::SCOPE,"edition":a.books[0]["edition"],"keys":crate::KEYS,"notes":notes,"cases":common.len(),"bothComplete":both.len(),"timed":timed.len(),"carried":count(carried),
        "unsupported":count(|r|!supported(r)),"complete":count(|r|r["status"]=="complete"),"contextFull":count(|r|r["status"]=="context-full"),
        "directAnswers":{"bothSupported":solved(true),"all":solved(false)},
        "a":side(a,who_a,xs,&right,&left),"b":side(b,who_b,ys,&left,&right),"byCase":cases}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    fn side(base: &str, answer: &str, input: u64, window: u64) -> Side {
        let item = &crate::items().unwrap()[0];
        let usage = json!({"input":input,"visible":null,"reasoning":null,"control":null});
        let call = json!({"turn":1,"room":window-input,"input":input,"cached":0,"generated":10,"visible":null,"prefillMs":100.,"decodeMs":50.,"finish":"stop"});
        let row = json!({"id":item["id"],"status":"complete","responses":[answer],"usage":[usage],"elapsedMs":3_600_000.,
            "serviceUsd":1,"execution":{"promptSha256":"p","diagnostics":{"telemetry":{"window":window,"calls":[call]}}}});
        Side {
            condition: json!({"family":"nano","timeoutMs":1,"routeUsdPerHour":2,"sourceRevision":"r",
                "prices":{"own":{"usdPerHour":0.5,"source":"bill","date":"2027-01-01"}},"engine":{"kind":"openai","base":base,"weights":[]}}),
            books: [
                json!({"edition":"e","rows":[row]}),
                json!({"edition":"e","rows":[]}),
            ],
        }
    }
    #[test]
    fn only_equal_prompts_compare_and_contexts_are_named() {
        let items = crate::items().unwrap();
        let a = side("one", "x", 200, 964);
        let b = side("one", "x", 200, 964);
        let out = compare(&items, &a, &b).unwrap();
        assert_eq!(out["a"]["measured"]["promptPerSecond"], 2000.);
        assert_eq!(out["a"]["measured"]["outputPerSecond"], 200.);
        assert_eq!(out["a"]["measured"]["visible"], Value::Null);
        assert_eq!(out["a"]["money"]["route"]["usd"], 2.);
        assert_eq!(out["a"]["money"]["own"]["double"], 1.);
        assert_eq!(out["notes"], json!([]));
        // One carried answer: the quality counts, its time does not.
        let mut old = side("one", "x", 200, 964);
        old.books[0]["rows"][0]["execution"]["carried"] = json!({"runId":"r"});
        let out = compare(&items, &a, &old).unwrap();
        assert_eq!(
            (&out["bothComplete"], &out["timed"]),
            (&json!(1), &json!(0))
        );
        assert_eq!(out["a"]["measured"]["elapsedMs"], 0.);
        assert_eq!(out["byCase"][0]["b"]["carried"], true);
        assert_eq!(out["notes"].as_array().unwrap().len(), 1);
        assert_eq!(compare(&items, &old, &old).unwrap()["timed"], 1);
        assert!(compare(&items, &a, &side("one", "x", 201, 964)).is_err());
        let out = compare(&items, &a, &side("one", "x", 200, 965)).unwrap();
        let note = out["notes"][0].as_str().unwrap();
        assert!(note.contains("964") && note.contains("965"), "{note}");
        assert_eq!(out["byCase"][0]["b"]["room"], json!([765]));
        let mut c = side("one", "x", 200, 964);
        c.books[0]["edition"] = json!("pilot-v2");
        assert!(compare(&items, &a, &c).is_err());
        let mut c = side("one", "x", 200, 964);
        c.books[0]["rows"][0]["execution"]["promptSha256"] = json!("q");
        assert!(compare(&items, &a, &c).is_err());
        let mut c = side("one", "x", 200, 964);
        c.condition["timeoutMs"] = json!(2);
        assert!(compare(&items, &a, &c).is_err());
        let out = compare(&items, &a, &side("two", "x", 200, 964)).unwrap();
        assert!(out["notes"][0].as_str().unwrap().contains("DIFFERENT BASE"));
    }
    #[test]
    fn unsupported_work_counts_as_unsolved_outside_the_common_subset() {
        let items = crate::items().unwrap();
        let direct = items.iter().find(|i| i["expected"].is_string()).unwrap();
        let mut a = side("one", direct["expected"].as_str().unwrap(), 200, 964);
        a.books[0]["rows"][0]["id"] = direct["id"].clone();
        let mut b = side("one", "", 200, 964);
        let row = &mut b.books[0]["rows"][0];
        row["id"] = direct["id"].clone();
        row["status"] = "unsupported".into();
        row["responses"] = json!([]);
        row["execution"]["diagnostics"]["telemetry"]["calls"] = json!([]);
        let out = compare(&items, &a, &b).unwrap();
        assert_eq!(out["directAnswers"]["bothSupported"]["cases"], 0);
        assert_eq!(out["directAnswers"]["all"]["onlyA"], 1);
        assert_eq!(out["unsupported"], json!({"a":0,"b":1}));
        assert_eq!(out["bothComplete"], 0);
    }
}
