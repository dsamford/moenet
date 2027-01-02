//! Check one page from a model answer in a real browser: a tester writes the
//! steps for the checks of a case, this program carries them out and writes
//! down what happened. It runs in a container without a network. The page is
//! untrusted: nothing it says is an instruction or a result.
mod browser;
mod drive;
pub use drive::run;
use serde_json::{json, Value};

pub type R<T> = Result<T, String>;
/// Names the steps, the rules and the trace. Change one, change it.
pub const TOOL: &str = "page-check-v1";
pub const SHOTS: [&str; 4] = ["desktop", "mobile", "recovery", "success"];
pub const MAX_PAGE: usize = 2 << 20;
const MAX_STEPS: usize = 400;

/// The one complete document of an answer. An answer without one gives the
/// reason instead.
pub fn document(answer: &str) -> R<String> {
    let (mut found, mut open): (Vec<String>, Option<(usize, bool, String)>) = (vec![], None);
    for line in answer.lines() {
        let mark = line.trim_start();
        let ticks = mark.len() - mark.trim_start_matches('`').len();
        match &mut open {
            None if ticks >= 3 => {
                let name = mark[ticks..].trim().to_ascii_lowercase();
                open = Some((ticks, name == "html", String::new()));
            }
            Some((n, _, _)) if ticks >= *n && mark[ticks..].trim().is_empty() => {
                let (_, html, text) = open.take().unwrap();
                if html {
                    found.push(text);
                }
            }
            Some((_, _, text)) => {
                text.push_str(line);
                text.push('\n');
            }
            None => {}
        }
    }
    if open.is_some_and(|o| o.1) {
        return Err("The html block has no end.".into());
    }
    let bare = answer.trim_start().to_ascii_lowercase();
    if found.is_empty() && (bare.starts_with("<!doctype html") || bare.starts_with("<html")) {
        found.push(answer.to_owned());
    }
    match found.len() {
        1 if found[0].len() > MAX_PAGE => Err("The document is too large.".into()),
        1 if !found[0].trim().is_empty() => Ok(found.remove(0)),
        0 | 1 => Err("The answer has no html document.".into()),
        n => Err(format!("The answer has {n} html blocks instead of one.")),
    }
}

fn names(v: &Value) -> Vec<&str> {
    v.as_object()
        .map(|o| o.keys().map(String::as_str).collect())
        .unwrap_or_default()
}
fn text(v: &Value, what: &str) -> R<()> {
    match v.as_str() {
        Some(s) if !s.trim().is_empty() && s.len() <= 20_000 => Ok(()),
        _ => Err(format!("{what} needs a text")),
    }
}
/// `{"css":"#count"}` or `{"role":"button","name":"Add"}`, each with an
/// optional `nth` from 1. Without it exactly one element has to match.
fn target(v: &Value) -> R<()> {
    let keys: Vec<_> = names(v).into_iter().filter(|k| *k != "nth").collect();
    if !v["nth"].is_null() && v["nth"].as_u64().is_none_or(|n| n == 0) {
        return Err("nth counts from 1".into());
    }
    match keys.as_slice() {
        ["css"] => text(&v["css"], "css"),
        ["name", "role"] => text(&v["role"], "role").and_then(|_| text(&v["name"], "name")),
        _ => Err("a target is css, or role and name".into()),
    }
}
const STATES: [&str; 8] = [
    "enabled",
    "disabled",
    "checked",
    "unchecked",
    "invalid",
    "focused",
    "visible",
    "absent",
];
fn expectation(v: &Value, deep: bool) -> R<()> {
    let keys = names(v);
    let within = |allowed: &[&str]| keys.iter().all(|k| allowed.contains(k));
    if let Some(any) = v["any"].as_array() {
        if !deep || any.is_empty() || !within(&["any"]) {
            return Err("any needs a flat list of expectations".into());
        }
        return any.iter().try_for_each(|e| expectation(e, false));
    }
    if !v["in"].is_null() {
        text(&v["in"], "in")?;
    }
    if !v["see"].is_null() && within(&["see", "in", "case"]) {
        return text(&v["see"], "see");
    }
    if !v["not"].is_null() && within(&["not", "in", "case"]) {
        return text(&v["not"], "not");
    }
    if let Some(all) = v["order"].as_array().filter(|_| within(&["order", "in"])) {
        if all.len() < 2 {
            return Err("order needs at least two texts".into());
        }
        return all.iter().try_for_each(|t| text(t, "order"));
    }
    if v["value"].is_string() && within(&["value", "of"]) {
        return target(&v["of"]);
    }
    if within(&["has", "of"]) && !v["has"].is_null() {
        return text(&v["has"], "has").and_then(|_| target(&v["of"]));
    }
    if within(&["state", "of"]) && v["state"].as_str().is_some_and(|s| STATES.contains(&s)) {
        return target(&v["of"]);
    }
    if v["count"].is_u64() && within(&["count", "css"]) {
        return text(&v["css"], "css");
    }
    Err(format!("unknown expectation {v}"))
}
fn step(v: &Value) -> R<()> {
    let keys = names(v);
    let Some(&kind) = keys.iter().find(|k| !["text", "option"].contains(k)) else {
        return Err("empty step".into());
    };
    let want = |n: usize| (keys.len() == n).then_some(()).ok_or("unknown field");
    match kind {
        "click" => want(1).map_err(String::from).and_then(|_| target(&v[kind])),
        "fill" => {
            want(2)?;
            v["text"].as_str().ok_or("fill needs a text")?;
            target(&v[kind])
        }
        "select" => {
            want(2)?;
            text(&v["option"], "option")?;
            target(&v[kind])
        }
        "press" => {
            want(1)?;
            drive::key(v[kind].as_str().unwrap_or_default()).map(|_| ())
        }
        "wait" => {
            want(1)?;
            let ok = v[kind].as_u64().is_some_and(|n| n <= 5000);
            ok.then_some(()).ok_or("wait takes up to 5000 ms".into())
        }
        "dialog" => {
            want(1)?;
            let ok = matches!(v[kind].as_str(), Some("accept" | "dismiss"));
            ok.then_some(()).ok_or("dialog is accept or dismiss".into())
        }
        "expect" => want(1)
            .map_err(String::from)
            .and_then(|_| expectation(&v[kind], true)),
        "shot" => {
            want(1)?;
            let name = v[kind].as_str().unwrap_or_default();
            let plain = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-';
            let ok = (1..=40).contains(&name.len()) && name.bytes().all(plain);
            (ok && !name.starts_with("fail-"))
                .then_some(())
                .ok_or("a shot needs a plain name".into())
        }
        _ => Err(format!("unknown step {kind}")),
    }
}
/// `{"parts":[{"check":1,"fresh":true,"steps":[...]}]}`. A part continues on
/// the page of the one before it unless it is fresh. The first always is.
pub fn valid(steps: &Value, checks: usize) -> R<()> {
    let parts = steps["parts"].as_array().ok_or("missing parts")?;
    let (mut total, mut shots) = (0, vec![]);
    if parts.is_empty() || names(steps) != ["parts"] {
        return Err("steps are a list of parts".into());
    }
    for (i, p) in parts.iter().enumerate() {
        let here = |e: String| format!("part {}: {e}", i + 1);
        let n = p["check"].as_u64().unwrap_or(0) as usize;
        if !(1..=checks).contains(&n)
            || !names(p)
                .iter()
                .all(|k| ["check", "fresh", "steps"].contains(k))
            || !(p["fresh"].is_null() || p["fresh"].is_boolean())
        {
            return Err(here(format!("needs check from 1 to {checks} and steps")));
        }
        for (k, s) in p["steps"]
            .as_array()
            .ok_or("missing steps")?
            .iter()
            .enumerate()
        {
            step(s).map_err(|e| here(format!("step {}: {e}", k + 1)))?;
            if let Some(name) = s["shot"].as_str() {
                if shots.contains(&name) {
                    return Err(here(format!("two shots are named {name}")));
                }
                shots.push(name);
            }
            total += 1;
        }
    }
    if total > MAX_STEPS {
        return Err(format!("more than {MAX_STEPS} steps"));
    }
    Ok(())
}

/// What the trace proves for each check. `met` is false if an expectation or
/// a step failed, and null if nothing was expected. The keyboard run at 320
/// pixels counts for the check that asks for it.
pub fn summary(trace: &Value, checks: &[Value]) -> Vec<Value> {
    let entries: Vec<&Value> = trace["entries"].as_array().into_iter().flatten().collect();
    let layout: Vec<&Value> = trace["problems"].as_array().into_iter().flatten().collect();
    let open: Vec<&Value> = trace["open"].as_array().into_iter().flatten().collect();
    let ended = trace["ended"].as_str();
    checks
        .iter()
        .enumerate()
        .map(|(i, text)| {
            let keys = text.as_str().is_some_and(|t| t.contains("by keyboard"));
            let run = if keys { "keyboard" } else { "mouse" };
            let own: Vec<_> = entries
                .iter()
                .filter(|e| e["run"] == run && (keys || e["check"] == i + 1))
                .collect();
            let expected = own
                .iter()
                .filter(|e| !e["step"]["expect"].is_null())
                .count();
            let mut failed: Vec<Value> = own
                .iter()
                .filter(|e| e["ok"] == false)
                .map(|e| {
                    json!(format!(
                        "entry {}: {}",
                        e["n"],
                        e["detail"].as_str().unwrap_or("failed")
                    ))
                })
                .collect();
            if keys {
                failed.extend(layout.iter().map(|p| (*p).clone()));
            }
            let cut = |o: &&Value| o["run"] == run && (keys || o["check"] == i + 1);
            if let Some(why) = ended.filter(|_| open.iter().any(cut)) {
                failed.push(json!(format!("the run ended early: {why}")));
            }
            let met = if failed.is_empty() && expected == 0 {
                Value::Null
            } else {
                json!(failed.is_empty())
            };
            json!({"check":i+1,"met":met,"expectations":expected,"failed":failed})
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_one_document_counts() {
        let page = "<!doctype html><p>a</p>\n";
        assert_eq!(
            document(&format!("Here:\n```html\n{page}```\nDone.")).unwrap(),
            page
        );
        // A longer fence may hold a shorter one.
        let inner = "<!doctype html>\n```\n</html>\n";
        assert_eq!(document(&format!("````HTML\n{inner}````")).unwrap(), inner);
        assert_eq!(document(page).unwrap(), page);
        let css = format!("```css\na{{}}\n```\n```html\n{page}```");
        assert_eq!(document(&css).unwrap(), page);
        for bad in [
            "No page.".to_owned(),
            "```html\n<p>".to_owned(),
            "```html\n\n```".to_owned(),
            format!("```html\n{page}```\n```html\n{page}```"),
        ] {
            assert!(document(&bad).is_err(), "{bad}");
        }
    }
    fn one(step: Value) -> Value {
        json!({"parts":[{"check":1,"steps":[step]}]})
    }
    #[test]
    fn steps_are_checked_before_the_browser_starts() {
        for good in [
            json!({"click":{"css":"#a"}}),
            json!({"click":{"role":"button","name":"Add","nth":2}}),
            json!({"fill":{"css":"#a"},"text":""}),
            json!({"select":{"css":"#a"},"option":"West"}),
            json!({"press":"Shift+Tab"}),
            json!({"wait":5000}),
            json!({"dialog":"dismiss"}),
            json!({"shot":"recovery"}),
            json!({"expect":{"see":"14","in":"#total"}}),
            json!({"expect":{"order":["M1","M2"]}}),
            json!({"expect":{"any":[{"not":"x"},{"state":"disabled","of":{"css":"#a"}}]}}),
            json!({"expect":{"count":0,"css":"li"}}),
            json!({"expect":{"value":"","of":{"css":"#a"}}}),
            json!({"expect":{"has":"[\"P\",3","of":{"css":"#export"}}}),
        ] {
            valid(&one(good.clone()), 1).unwrap_or_else(|e| panic!("{good}: {e}"));
        }
        for bad in [
            json!({}),
            json!({"script":"alert(1)"}),
            json!({"click":"#a"}),
            json!({"click":{"css":"#a"},"text":"b"}),
            json!({"click":{"css":"#a","nth":0}}),
            json!({"press":"Power"}),
            json!({"wait":60000}),
            json!({"shot":"../a"}),
            json!({"shot":"fail-1"}),
            json!({"expect":{"see":"a","sea":"b"}}),
            json!({"expect":{"any":[{"any":[{"see":"a"}]}]}}),
            json!({"expect":{"state":"nice","of":{"css":"a"}}}),
        ] {
            assert!(valid(&one(bad.clone()), 1).is_err(), "{bad}");
        }
        assert!(valid(&one(json!({"wait":1})), 0).is_err());
        let twice = json!([{"shot":"a"},{"shot":"a"}]);
        assert!(valid(&json!({"parts":[{"check":1,"steps":twice}]}), 1).is_err());
    }
    #[test]
    fn a_check_is_met_only_by_what_was_seen() {
        let checks = [
            json!("Save it."),
            json!("Repeat by keyboard."),
            json!("Never tried."),
        ];
        let entry = |n: u32, run: &str, ok: bool| json!({"n":n,"run":run,"check":1,"ok":ok,"detail":"no 14","step":{"expect":{"see":"14"}}});
        let mut t = json!({"entries":[entry(1,"mouse",true),entry(2,"keyboard",true)],"problems":[],"ended":null});
        let met = |t: &Value| -> Vec<Value> {
            summary(t, &checks)
                .iter()
                .map(|c| c["met"].clone())
                .collect()
        };
        assert_eq!(met(&t), [json!(true), json!(true), Value::Null]);
        t["problems"] = json!(["wider than the window"]);
        assert_eq!(met(&t), [json!(true), json!(false), Value::Null]);
        t["entries"][0]["ok"] = json!(false);
        assert_eq!(summary(&t, &checks)[0]["failed"], json!(["entry 1: no 14"]));
        t["ended"] = json!("time");
        t["open"] = json!([{"run":"mouse","check":3},{"run":"keyboard","check":1}]);
        t["entries"][0]["ok"] = json!(true);
        assert_eq!(met(&t), [json!(true), json!(false), json!(false)]);
    }
}
