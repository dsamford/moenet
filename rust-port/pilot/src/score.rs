//! Offline calibration. A failed or capped call retains its full cost. No
//! model identity, prior verdict or price goes to the frontier reviewer.
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

mod registers;
mod report;
mod review;
pub use registers::lengths;
pub use review::judge;

type Checked<T> = Result<T, String>;
const MAX_INTEGER: u64 = (1 << 53) - 1;
fn required(v: &Value) -> Checked<&str> {
    v.as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "missing text".into())
}
fn money(v: &Value) -> Checked<f64> {
    v.as_f64()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .ok_or_else(|| "invalid or missing charge or time".into())
}
fn count(v: &Value) -> Checked<u64> {
    v.as_u64()
        .filter(|n| *n <= MAX_INTEGER)
        .ok_or_else(|| "invalid or missing count".into())
}
fn flag(v: &Value) -> Checked<bool> {
    v.as_bool().ok_or_else(|| "missing boolean decision".into())
}
fn list(v: &Value) -> Checked<&[Value]> {
    v.as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| "missing list".into())
}
fn axes(item: &Value) -> &'static [&'static str] {
    match item["domain"].as_str().unwrap_or_default() {
        "revision" => &["adaptation", "retention", "explanation", "actionability"],
        "code" => &["architecture", "maintainability", "tests", "scope"],
        "ux" => &["usability", "accessibility", "recovery", "coherence"],
        "writing" => &["structure", "audience", "evidence", "editing"],
        _ => &[],
    }
}

pub fn blank(item: &Value) -> Value {
    let mut row = json!({"id":item["id"],"status":null,"serviceUsd":null,"elapsedMs":null,"usage":[],"responses":[]});
    if !item["parent"].is_null() {
        return row;
    }
    row["handoff"] = json!({"accepted":null,"reviewSeconds":null,"repairSeconds":null,"extraUsd":null,"finalAccepted":null});
    if item["expected"].is_null() {
        let mut opinion = json!({"functional":null,"blocker":null,"uncertain":null,"ratings":{},"reasons":{},"holistic":null,"critique":""});
        for &axis in axes(item) {
            opinion["ratings"][axis] = Value::Null;
            opinion["reasons"][axis] = json!("");
        }
        for name in ["humanA", "humanB", "frontier"] {
            row[name] = opinion.clone();
        }
        row["adjudicated"] = Value::Null;
        row["observations"] = json!(vec![
            json!({"passed":null,"evidence":""});
            item["checks"].as_array().map_or(0, Vec::len)
        ]);
        row["observedBlocker"] = Value::Null;
        row["blockerEvidence"] = json!("");
    }
    row
}

#[derive(Default, Clone, Copy)]
struct Grade {
    functional: bool,
    blocker: bool,
    ready: bool,
    premium: bool,
}
struct Review<'a> {
    first: Grade,
    second: Grade,
    predicted: Grade,
    human: &'a Value,
    ai: &'a Value,
    escalate: bool,
}
struct Sample<'a> {
    item: &'a Value,
    row: &'a Value,
    status: &'a str,
    cost: f64,
    elapsed: f64,
    grade: Grade,
    review: Option<Review<'a>>,
    accepted: bool,
    repaired: bool,
    review_time: f64,
    repair_time: f64,
    extra: f64,
    final_usage: Option<&'a Value>,
}
impl Sample<'_> {
    fn tag(&self, key: &str) -> &str {
        self.item[key].as_str().unwrap_or_default()
    }
    fn predicted(&self) -> bool {
        self.review
            .as_ref()
            .map_or(self.grade.ready, |r| r.predicted.ready)
    }
    fn ledger(&self) -> Value {
        let mut out = json!({"id":self.item["id"],"status":self.status,"serviceUsd":self.cost,"elapsedMs":self.elapsed,
        "reviewSeconds":0,"repairSeconds":0});
        if self.status == "complete" {
            out["functional"] = json!(self.grade.functional);
            out["blocker"] = json!(self.grade.blocker);
            if let Some(r) = self
                .review
                .as_ref()
                .filter(|_| self.grade.functional && !self.grade.blocker)
            {
                out["ratings"] = r.human["ratings"].clone();
            }
        }
        out
    }
    fn output(&self) -> Value {
        let mut out = json!({"id":self.item["id"],"status":self.status,"serviceUsd":self.cost,"elapsedMs":self.elapsed,
            "ready":self.grade.ready,"finalVisible":self.final_usage.map(|u|&u["visible"]),
            "finalReasoning":self.final_usage.map(|u|&u["reasoning"])});
        if let Some(review) = &self.review {
            out["escalate"] = json!(review.escalate);
        }
        if self.item["records"].is_number() {
            out["register"] = registers::diagnostics(self.item, self.row);
        }
        if let Some(x) = self.row.get("execution") {
            let d = &x["diagnostics"];
            out["execution"] = json!({"runId":x["runId"],"conditionSha256":x["conditionSha256"],
                "runReportId":d["runReportId"],"firstTokenMs":d["firstTokenMs"],"telemetry":d["telemetry"]});
        }
        out
    }
}

fn exact(item: &Value, text: &str) -> Checked<bool> {
    let normalize = |s: &str| {
        if item["domain"] == "facts" {
            s.split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase()
        } else {
            s.trim().to_owned()
        }
    };
    let actual = normalize(text);
    let key = required(&item["expected"])?;
    Ok(actual == normalize(key)
        || item["alternatives"].as_array().is_some_and(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .any(|s| normalize(s) == actual)
        }))
}

// Use the pinned per-turn allowances even when a caller reports fewer tokens.
// Unknown reasoning counts stay unknown. No hidden truncation of the prompt.
fn inspect<'a>(item: &'a Value, row: &'a Value, compare_lengths: bool) -> Checked<Sample<'a>> {
    let status = required(&row["status"])?;
    if item["id"] != row["id"]
        || !matches!(
            status,
            "complete" | "timeout" | "error" | "truncated" | "unsupported"
        )
    {
        return Err("invalid ID or status".into());
    }
    let cost = money(&row["serviceUsd"])?;
    let elapsed = money(&row["elapsedMs"])?;
    let turns = list(&item["turns"])?.len();
    let usage = list(&row["usage"])?;
    let replies = list(&row["responses"])?;
    if turns == 0
        || usage.len() > turns
        || replies.len() > turns
        || status == "complete" && usage.len() != turns
    {
        return Err("incomplete usage".into());
    }
    for (i, u) in usage.iter().enumerate() {
        let cap = if i + 1 == turns {
            count(&item["cap"])?
        } else {
            512
        };
        let input = count(&u["input"])?;
        let visible = count(&u["visible"])?;
        let reasoning = match u.get("reasoning") {
            Some(Value::Null) => 0,
            Some(n) => count(n)?,
            None => return Err("missing reasoning count".into()),
        };
        let control = if u["control"].is_null() {
            0
        } else {
            count(&u["control"])?
        };
        if cap == 0
            || cap > 256000
            || input == 0
            || input + cap > 1_000_000
            || visible + reasoning + control > cap
            || status == "complete" && visible == 0
        {
            return Err("invalid per-turn token counts".into());
        }
    }
    let mut sample = Sample {
        item,
        row,
        status,
        cost,
        elapsed,
        grade: Grade::default(),
        review: None,
        accepted: false,
        repaired: false,
        review_time: 0.,
        repair_time: 0.,
        extra: 0.,
        final_usage: usage.get(turns - 1),
    };
    if !compare_lengths {
        let h = &row["handoff"];
        sample.accepted = flag(&h["accepted"])?;
        sample.repaired = flag(&h["finalAccepted"])?;
        sample.review_time = money(&h["reviewSeconds"])?;
        sample.repair_time = money(&h["repairSeconds"])?;
        sample.extra = money(&h["extraUsd"])?;
        let spent = sample.repair_time > 0. || sample.extra > 0.;
        if sample.accepted && (!sample.repaired || spent || status != "complete")
            || !sample.accepted && sample.repaired && !spent
        {
            return Err("inconsistent handoff or unpriced repair".into());
        }
    }
    if status == "unsupported"
        && (!usage.is_empty()
            || !replies.is_empty()
            || elapsed + cost + sample.review_time + sample.repair_time + sample.extra > 0.)
    {
        return Err("unsupported is a preflight exclusion only".into());
    }
    if status == "complete" {
        let text = review::responses(item, row)?;
        if item["expected"].is_string() {
            let passed = exact(item, text)?;
            sample.grade = Grade {
                functional: passed,
                blocker: false,
                ready: passed,
                premium: passed,
            };
        } else {
            let (gold, review) = review::evaluate(item, row)?;
            sample.grade = gold;
            sample.review = Some(review);
        }
    }
    Ok(sample)
}

fn index(study: &Value) -> Checked<HashMap<&str, &Value>> {
    if study["edition"] != crate::EDITION {
        return Err("wrong study edition".into());
    }
    let mut map = HashMap::new();
    for row in list(&study["rows"])? {
        let id = required(&row["id"])?;
        if map.insert(id, row).is_some() {
            return Err(format!("duplicate row {id}"));
        }
    }
    Ok(map)
}

pub fn analyze(items: &[Value], study: &Value) -> Checked<Value> {
    let rows = index(study)?;
    let wage = money(&study["hourlyUsd"])?;
    let model = required(&study["judgeModel"])?;
    let policy = required(&study["policyId"])?;
    let system = required(&study["system"])?;
    if wage == 0. || study["rubric"] != "handoff-v1" || rows.len() != 130 {
        return Err("incomplete metadata or calibration study".into());
    }
    let mut samples = vec![];
    let mut seen = HashSet::new();
    for item in items.iter().filter(|x| x["parent"].is_null()) {
        let id = required(&item["id"])?;
        let row = rows.get(id).ok_or_else(|| format!("missing row {id}"))?;
        if !seen.insert(id) {
            return Err(format!("duplicate item {id}"));
        }
        samples.push(inspect(item, row, false).map_err(|e| format!("{id}: {e}"))?);
    }
    if samples.len() != 130 {
        return Err("incomplete fixture set".into());
    }
    let high: f64 = samples
        .iter()
        .map(|r| r.cost + r.extra + (r.review_time + r.repair_time) * wage * 2. / 3600.)
        .sum();
    if !high.is_finite() || !(wage * 2.).is_finite() {
        return Err("nonfinite spending".into());
    }
    let edition = format!("{}/{}", crate::EDITION, json!([policy, model]));
    let mut meta = json!({"suite":"pilot","protocol":"moenet-outcomes-1","edition":edition,"policy":"autonomous","hourlyUsd":0});
    let all: Vec<_> = samples.iter().collect();
    let score = report::score(&all, meta.clone())?;
    let code: Vec<_> = all
        .iter()
        .copied()
        .filter(|r| r.tag("domain") == "code")
        .collect();
    meta["rows"] = samples.iter().map(Sample::ledger).collect();
    Ok(
        json!({"system":system,"judgeModel":model,"ledger":meta,"score":score,
        "economics":report::economics(&all,wage),
        "folds":report::groups(&all,|r|r.tag("fold").to_owned(),|rs|json!({"reviews":report::reviews(rs),"economics":report::economics(rs,wage)})),
        "byFinalCap":report::groups(&all,|r|r.item["cap"].to_string(),report::by_cap),
        "byCodeLanguage":report::groups(&code, |r| r.tag("language").to_owned(), report::by_cap),
        "outputs":samples.iter().map(Sample::output).collect::<Vec<_>>() }),
    )
}
#[cfg(test)]
mod tests;
