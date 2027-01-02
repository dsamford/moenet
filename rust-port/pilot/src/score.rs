//! Offline calibration. A failed or unfinished call retains its full cost. No
//! model identity, prior verdict or price goes to the frontier reviewer.
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

pub mod ai;
mod registers;
mod report;
mod review;
pub use registers::lengths;
pub use review::judge;

type Checked<T> = Result<T, String>;
/// The longest context that a service may advertise.
const WINDOW: u64 = 1 << 20;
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
        if self.item["archive"].is_object() {
            out["evidenceParts"] = json!(evidence_part(self.item, self.row));
        }
        if let Some(x) = self.row.get("execution") {
            let d = &x["diagnostics"];
            out["execution"] = json!({"runId":x["runId"],"conditionSha256":x["conditionSha256"],
                "runReportId":d["runReportId"],"firstTokenMs":d["firstTokenMs"],"engine":d["engine"],"telemetry":d["telemetry"]});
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
    Ok(actual == normalize(required(&item["expected"])?))
}

/// Whether a direct answer matches its key. None for reviewed work.
pub fn direct(item: &Value, row: &Value) -> Option<bool> {
    if row["status"].is_null() || !item["expected"].is_string() {
        return None;
    }
    let text = row["responses"].as_array()?.last().and_then(Value::as_str);
    Some(row["status"] == "complete" && exact(item, text.unwrap_or_default()).unwrap_or(false))
}

/// Whether the decision and the set of IDs are right, whatever the order.
/// This explains a score and never changes one.
fn evidence_part(item: &Value, row: &Value) -> Option<(bool, bool)> {
    if !item["archive"].is_object() {
        return None;
    }
    direct(item, row)?;
    let text = match row["status"] == "complete" {
        true => row["responses"].as_array()?.last().and_then(Value::as_str),
        false => None,
    };
    let split = |s: &str| {
        let mut words = s.split_whitespace().map(str::to_owned);
        let decision = words.next();
        let mut ids: Vec<_> = words.collect();
        ids.sort_unstable();
        (decision, ids)
    };
    let (decision, ids) = split(text.unwrap_or_default());
    let key = split(item["expected"].as_str()?);
    Some((key.0 == decision, key.1 == ids))
}
/// The parts of all evidence answers, next to the strict key.
fn evidence_parts<'a>(rows: impl Iterator<Item = (&'a Value, &'a Value)>) -> Value {
    let mut n = [0; 5];
    for (item, row) in rows {
        if let Some((decision, ids)) = evidence_part(item, row) {
            let whole = direct(item, row) == Some(true);
            for (n, yes) in n
                .iter_mut()
                .zip([true, decision, ids, decision && ids, whole])
            {
                *n += usize::from(yes);
            }
        }
    }
    json!({"cases":n[0],"decisionRight":n[1],"idSetRight":n[2],"bothRight":n[3],"wholeAnswerRight":n[4]})
}

fn handoff(status: &str, accepted: bool, repaired: bool, repair: f64, extra: f64) -> Checked<()> {
    let spent = repair > 0. || extra > 0.;
    if accepted && (!repaired || spent || status != "complete") || !accepted && repaired && !spent {
        return Err("inconsistent handoff or unpriced repair".into());
    }
    Ok(())
}

// Every turn must fit the largest context a service may have. Unknown
// reasoning counts stay unknown. No hidden truncation of the prompt.
fn inspect<'a>(item: &'a Value, row: &'a Value, compare_lengths: bool) -> Checked<Sample<'a>> {
    inspect_by(item, row, compare_lengths, review::evaluate)
}
fn inspect_by<'a>(
    item: &'a Value,
    row: &'a Value,
    compare_lengths: bool,
    reviewer: impl FnOnce(&'a Value, &'a Value) -> Checked<(Grade, Review<'a>)>,
) -> Checked<Sample<'a>> {
    let status = required(&row["status"])?;
    if item["id"] != row["id"]
        || !matches!(
            status,
            "complete" | "timeout" | "error" | "context-full" | "unsupported"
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
    for u in usage {
        let input = count(&u["input"])?;
        // An engine without token IDs leaves it null. A missing key is an error.
        let visible = match u.get("visible") {
            Some(Value::Null) => None,
            _ => Some(count(&u["visible"])?),
        };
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
        if input == 0
            || input + visible.unwrap_or(0) + reasoning + control > WINDOW
            || status == "complete" && visible == Some(0)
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
        handoff(
            status,
            sample.accepted,
            sample.repaired,
            sample.repair_time,
            sample.extra,
        )?;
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
            let (gold, review) = reviewer(item, row)?;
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
    let edition = format!("{}/{}", crate::EDITION, json!([policy, model, crate::KEYS]));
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
        json!({"system":system,"scope":crate::SCOPE,"keys":crate::KEYS,"judgeModel":model,"ledger":meta,"score":score,
        "economics":report::economics(&all,wage),
        "folds":report::groups(&all,|r|r.tag("fold").to_owned(),|rs|json!({"reviews":report::reviews(rs),"economics":report::economics(rs,wage)})),
        "byShape":report::groups(&all,|r|r.tag("shape").to_owned(),report::slice),
        "byCodeLanguage":report::groups(&code, |r| r.tag("language").to_owned(), report::slice),
        "outputs":samples.iter().map(Sample::output).collect::<Vec<_>>() }),
    )
}
#[cfg(test)]
mod tests;
