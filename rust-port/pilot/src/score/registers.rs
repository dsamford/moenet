//! Compare different amounts of requested work on exactly the same cases.
//! Missing, extra, out-of-order and repeated records are observable separately.
use super::*;

pub(super) fn diagnostics(item: &Value, row: &Value) -> Value {
    let text = row["responses"][0].as_str().unwrap_or_default().trim();
    let actual: Vec<_> = if text.is_empty() {
        vec![]
    } else {
        text.split('|').collect()
    };
    let records: HashSet<_> = actual.iter().copied().collect();
    let mut counts = HashMap::new();
    for line in &actual {
        let id = line.split(':').next().unwrap_or_default();
        *counts.entry(id).or_insert(0usize) += 1;
    }
    let key: Vec<_> = item["expected"]
        .as_str()
        .unwrap_or_default()
        .split('|')
        .collect();
    let mut allowed = HashSet::new();
    let mut quarters = [[0usize; 3]; 4];
    for (i, &line) in key.iter().enumerate() {
        let id = line.split(':').next().unwrap_or_default();
        allowed.insert(id);
        let [total, correct, position] = &mut quarters[4 * i / key.len()];
        *total += 1;
        *correct += usize::from(records.contains(line) && counts.get(id) == Some(&1));
        *position += usize::from(actual.get(i) == Some(&line));
    }
    json!({"quarters":quarters.map(|[total,correct,in_position]|json!({"total":total,"correct":correct,"inPosition":in_position})),
        "duplicateIds":counts.values().filter(|&&n|n>1).count(),"unexpectedIds":counts.keys().filter(|&&id|!allowed.contains(id)).count()})
}

pub fn lengths(items: &[Value], study: &Value, controls: &Value) -> Checked<Value> {
    let main = index(study)?;
    let extra = index(controls)?;
    if extra.len() != 12 {
        return Err("expected twelve length controls".into());
    }
    let mut pairs = vec![];
    let mut extra_cost = 0.;
    let mut matched = HashSet::new();
    for full in items
        .iter()
        .filter(|v| v["parent"].is_null() && v["records"].is_number())
    {
        let mut variants: Vec<_> = items.iter().filter(|v| v["parent"] == full["id"]).collect();
        variants.sort_by_key(|v| std::cmp::Reverse(v["step"].as_u64()));
        if variants.len() != 2 || variants[0]["step"] != 20 || variants[1]["step"] != 4 {
            return Err("missing control variant".into());
        }
        let common = variants[0];
        let mut runs = vec![];
        for item in variants.into_iter().chain([full]) {
            let id = required(&item["id"])?;
            if item["cap"] != full["cap"]
                || item["nanoInput"] != full["nanoInput"]
                || !matched.insert(id)
            {
                return Err("unmatched register conditions".into());
            }
            let control = !item["parent"].is_null();
            let rows = if control { &extra } else { &main };
            let row = rows
                .get(id)
                .ok_or_else(|| format!("missing register {id}"))?;
            let s = inspect(item, row, true).map_err(|e| format!("{id}: {e}"))?;
            if control {
                extra_cost += s.cost;
            }
            let common_correct: u64 = list(&diagnostics(common, row)["quarters"])?
                .iter()
                .map(|q| q["correct"].as_u64().unwrap())
                .sum();
            runs.push(json!({"id":id,"step":item["step"].as_u64().unwrap_or(1),"records":item["records"],
                "answerWithBos":item["answerWithBos"],"status":s.status,"serviceUsd":s.cost,"elapsedMs":s.elapsed,"usage":row["usage"],
                "ready":s.grade.ready,"register":diagnostics(item,row),"commonTotal":common["records"],"commonCorrect":common_correct}));
        }
        pairs.push(json!({"parent":full["id"],"title":full["title"],"fold":full["fold"],"cap":full["cap"],"input":full["input"],"runs":runs}));
    }
    if pairs.len() != 6 || !extra_cost.is_finite() {
        return Err("incomplete or unpriced length trial".into());
    }
    Ok(
        json!({"edition":crate::EDITION,"system":study["system"],"policyId":study["policyId"],"extraUsd":extra_cost,"pairs":pairs}),
    )
}
