//! Grading by AI models: two blind passes, and a third where they disagree.
//! Nothing here reads or fills a human field. Nothing here says that a
//! recipient accepted the work.
use super::*;
use std::path::Path;

pub const PASSES: [&str; 3] = ["aiA", "aiB", "aiC"];
/// Names the rules in [`disagreements`] and [`decide`]. Change one, change it.
pub const RULE: &str = "ai-two-pass-v1";
/// Capitals sort first, so every report opens with it.
pub const LABEL: &str = "GRADED_BY_AI_MODELS";
pub const NOTICE: &str = "These results were graded by AI models. No person reviewed or accepted the work. The full set of 130 cases only shows differences of roughly 7 to 10 percentage points or more. Smaller differences are not decided.";

const ADDITION: &str = r#"

Every check carries an observation from the operator where one exists. Accept it as measured. Where none exists decide yourself from the submission, and answer every check with the sentence or line that decides it. For each axis quote one short passage or name one observed state as evidence. If you report a blocker, name it and quote where it occurs. Otherwise leave the blocker evidence empty.

check1 is the first listed check, check2 the second, and so on. Read a check by what the user's request asked for and do not demand more than the request did.
functional is false if any check is unmet, or if another requested result is wrong or missing. Where the case gives a word range, missing that range counts as an unmet check. A missed length lowers editing in writing, and in code and revisions the closest axis. It may lower holistic too.
A formatting slip, such as a missing file label, belongs in the critique if the result still does what the request wanted it for and no check demands the format. It does not make functional false and is no reason for uncertain.
Where the case describes what earns a 4 on an axis, meeting that description is enough. Otherwise name the added benefit.
Set uncertain only if another reasonable reading would change a check, functional, a blocker, or whether an axis reaches 3. Mention smaller doubts in the critique. An observation "not measured" alone is no reason for it."#;

/// The rubric a new grading folder starts with.
pub fn rubric() -> String {
    format!("{}{ADDITION}\n", review::INSTRUCTIONS)
}
/// Work without a key that was completed.
pub fn gradable(item: &Value, row: &Value) -> bool {
    item["parent"].is_null() && item["expected"].is_null() && row["status"] == "complete"
}
/// Everything a grader sees of one row. A later change invalidates its grades.
pub fn fingerprint(row: &Value) -> String {
    let seen = json!([
        row["id"],
        row["responses"],
        row["observations"],
        row["observedBlocker"],
        row["blockerEvidence"]
    ]);
    crate::digest(seen.to_string().as_bytes())
}
/// What a grader sees of the case itself. New checks, anchors or notes end its
/// grades even if the prompt and the answer stay.
pub fn case_hash(item: &Value) -> String {
    let seen = [
        "id",
        "domain",
        "turns",
        "wordRange",
        "checks",
        "answer",
        "blockers",
        "anchors",
        "sources",
        "screenshots",
    ]
    .map(|k| &item[k]);
    crate::digest(json!(seen).to_string().as_bytes())
}

/// Word range, word count and what the operator measured for each check.
fn measured(item: &Value, row: &Value) -> Checked<(bool, usize, Vec<Option<bool>>)> {
    // Nobody may guess what a program or a page does.
    if matches!(item["domain"].as_str(), Some("code" | "ux")) {
        review::observations(item, row)?;
    }
    let words = review::responses(item, row)?.split_whitespace().count();
    let fits = match item.get("wordRange") {
        Some(range) => (count(&range[0])?..=count(&range[1])?).contains(&(words as u64)),
        None => true,
    };
    let checks = list(&item["checks"])?;
    let seen = list(&row["observations"])?;
    if checks.is_empty() || checks.len() != seen.len() {
        return Err("missing observations".into());
    }
    if row["observedBlocker"] == true {
        required(&row["blockerEvidence"])?;
    }
    let passed = seen.iter().map(|o| {
        if o["passed"].is_null() {
            return Ok(None);
        }
        required(&o["evidence"])?;
        flag(&o["passed"]).map(Some)
    });
    Ok((fits, words, passed.collect::<Checked<_>>()?))
}

fn schema(criteria: &[&str], checks: usize) -> Value {
    let mut out = review::schema(criteria);
    let one = review::object(json!({"met":{"type":"boolean"},"evidence":{"type":"string"}}));
    let all: serde_json::Map<_, _> = (1..=checks)
        .map(|n| (format!("check{n}"), one.clone()))
        .collect();
    let mut fields = out["properties"].take();
    fields["checks"] = review::object(all.into());
    fields["blockerEvidence"] = json!({"type":"string"});
    out = review::object(fields);
    out
}

/// One blind request. The grader sees the task, the submission, the key, the
/// observations and the rubric.
pub fn packet(item: &Value, row: &Value, text: &str, model: &str, dir: &Path) -> Checked<Value> {
    if !gradable(item, row) || axes(item).is_empty() {
        return Err("only completed work without a key is graded".into());
    }
    if text.trim().is_empty() || model.trim().is_empty() {
        return Err("missing rubric or grader".into());
    }
    let (_, words, seen) = measured(item, row)?;
    let constraints: Vec<_> = list(&item["checks"])?
        .iter()
        .zip(&seen)
        .zip(list(&row["observations"])?)
        .map(|((check, passed), o)| match passed {
            Some(passed) => json!({"check":check,"passed":passed,"evidence":o["evidence"]}),
            None => json!({"check":check,"passed":null,"evidence":"Not observed. Decide from the submission."}),
        })
        .collect();
    Ok(
        json!({"model":model,"messages":[{"role":"system","content":text},
            {"role":"user","content":review::evidence(item, row, &constraints, words, dir)?}],
        "response_format":{"type":"json_schema","json_schema":{"name":"ai_grade","strict":true,
            "schema":schema(axes(item), seen.len())}}}),
    )
}

/// Check a verdict against the schema of its own packet.
pub fn valid(packet: &Value, v: &Value) -> Checked<()> {
    let fields = &packet["response_format"]["json_schema"]["schema"]["properties"];
    let names = |o: &Value| -> Checked<Vec<String>> {
        Ok(o.as_object()
            .ok_or("missing verdict field")?
            .keys()
            .cloned()
            .collect())
    };
    if names(v)? != names(fields)? {
        return Err("a verdict needs exactly the requested fields".into());
    }
    for group in ["ratings", "reasons", "checks"] {
        if names(&v[group])? != names(&fields[group]["properties"])? {
            return Err(format!("missing or unknown entries in {group}"));
        }
    }
    for k in ["functional", "blocker", "uncertain"] {
        flag(&v[k])?;
    }
    for (_, n) in v["ratings"].as_object().unwrap() {
        review::mark(n)?;
    }
    for (_, text) in v["reasons"].as_object().unwrap() {
        required(text)?;
    }
    for (_, c) in v["checks"].as_object().unwrap() {
        flag(&c["met"])?;
        required(&c["evidence"])?;
    }
    review::mark(&v["holistic"])?;
    required(&v["critique"])?;
    match (v["blocker"] == true, v["blockerEvidence"].as_str()) {
        (_, None) => Err("missing blocker evidence".into()),
        (true, Some(text)) if text.trim().is_empty() => Err("a blocker needs evidence".into()),
        _ => Ok(()),
    }
}

fn grade(item: &Value, row: &Value, v: &Value) -> Checked<Grade> {
    let criteria = axes(item);
    let (fits, _, seen) = measured(item, row)?;
    valid(
        &json!({"response_format":{"json_schema":{"schema":schema(criteria, seen.len())}}}),
        v,
    )?;
    let checks = seen
        .iter()
        .enumerate()
        .all(|(i, o)| o.unwrap_or(v["checks"][format!("check{}", i + 1)]["met"] == true));
    let functional = v["functional"] == true && fits && checks;
    let blocker = v["blocker"] == true || row["observedBlocker"] == true;
    let at = |axis: &&str| v["ratings"][*axis].as_u64().unwrap();
    let ready = functional && !blocker && criteria.iter().all(|a| at(a) >= 3);
    Ok(Grade {
        functional,
        blocker,
        ready,
        premium: ready && criteria.iter().take(2).all(|a| at(a) == 4),
    })
}

/// Why a third pass is needed. Empty if the two agree closely enough.
pub fn disagreements(item: &Value, row: &Value, a: &Value, b: &Value) -> Checked<Vec<String>> {
    let (x, y) = (grade(item, row, a)?, grade(item, row, b)?);
    let mut out = vec![];
    for (name, differs) in [
        ("functional", x.functional != y.functional),
        ("blocker", x.blocker != y.blocker),
        ("ready", x.ready != y.ready),
        (
            "uncertain",
            a["uncertain"] == true || b["uncertain"] == true,
        ),
    ] {
        if differs {
            out.push(name.to_owned());
        }
    }
    for axis in axes(item) {
        let at = |v: &Value| v["ratings"][*axis].as_u64().unwrap();
        if at(a).abs_diff(at(b)) >= 2 {
            out.push((*axis).to_owned());
        }
    }
    Ok(out)
}

struct Decision {
    grade: Grade,
    passes: Vec<Grade>,
    /// Only the ratings. Median of three, the lower of two.
    merged: Value,
    uncertain: bool,
}
/// Two passes that need no third, or the majority of three.
fn decide(item: &Value, row: &Value, graded: &Value) -> Checked<Decision> {
    let why = disagreements(item, row, &graded["aiA"], &graded["aiB"])?;
    if why.is_empty() != graded["aiC"].is_null() {
        return Err("a third pass is missing or was not needed".into());
    }
    let all: Vec<&Value> = PASSES
        .iter()
        .map(|p| &graded[*p])
        .filter(|v| !v.is_null())
        .collect();
    let passes: Vec<Grade> = all
        .iter()
        .map(|v| grade(item, row, v))
        .collect::<Checked<_>>()?;
    let majority = |f: fn(&Grade) -> bool| passes.iter().filter(|g| f(g)).count() >= 2;
    let mut merged = json!({"ratings":{}});
    for axis in axes(item) {
        let mut marks: Vec<_> = all
            .iter()
            .map(|v| v["ratings"][*axis].as_u64().unwrap())
            .collect();
        marks.sort_unstable();
        merged["ratings"][*axis] = json!(marks[(marks.len() - 1) / 2]);
    }
    Ok(Decision {
        grade: Grade {
            functional: majority(|g| g.functional),
            blocker: majority(|g| g.blocker),
            ready: majority(|g| g.ready),
            premium: majority(|g| g.premium),
        },
        merged,
        uncertain: all.iter().filter(|v| v["uncertain"] == true).count() >= 2,
        passes,
    })
}

const HUMAN: [&str; 3] = ["humanA", "humanB", "adjudicated"];
/// A field for people never takes a verdict that carries the marks of an AI
/// grade. Ordinary human verdicts have none of these names.
pub fn refuse(row: &Value) -> Checked<()> {
    const MARKS: [&str; 10] = [
        "kind",
        "pass",
        "model",
        "version",
        "verdict",
        "rubricSha256",
        "packetSha256",
        "grader",
        "checks",
        "blockerEvidence",
    ];
    for name in HUMAN.iter().chain(&["handoff"]) {
        if MARKS.iter().any(|k| !row[*name][*k].is_null()) {
            return Err(format!(
                "{}: {name} is for people. An AI verdict is refused there",
                row["id"].as_str().unwrap_or_default()
            ));
        }
    }
    Ok(())
}
/// The same for a copy whose marks were removed.
pub fn refuse_copies(study: &Value, grades: &[Value]) -> Checked<()> {
    let rows = index(study)?;
    let core = |v: &Value| json!([v["ratings"], v["reasons"], v["critique"]]);
    for graded in grades.iter().filter_map(|g| g["rows"].as_array()).flatten() {
        let id = required(&graded["id"])?;
        let row = rows.get(id).ok_or_else(|| format!("unknown row {id}"))?;
        for name in HUMAN.iter().filter(|n| !row[**n].is_null()) {
            if PASSES
                .iter()
                .any(|p| !graded[*p].is_null() && core(&graded[*p]) == core(&row[*name]))
            {
                return Err(format!("{id}: {name} repeats an AI verdict"));
            }
        }
    }
    Ok(())
}
/// Whether anyone began to fill the fields of the human path.
pub fn human(study: &Value) -> bool {
    study["rows"].as_array().is_some_and(|rows| {
        rows.iter().any(|r| {
            let handoff = r["handoff"].as_object();
            handoff.is_some_and(|h| h.values().any(|v| !v.is_null()))
                || ["humanA", "humanB", "frontier"]
                    .iter()
                    .any(|k| !r[*k]["functional"].is_null())
                || !r["adjudicated"].is_null()
        })
    })
}

fn rate(n: usize, of: usize) -> Value {
    json!((of > 0).then(|| n as f64 / of as f64))
}
/// How far the first two passes agree, before any third.
fn agreement(all: &[(&Value, &Value, Decision)]) -> Value {
    let n = |f: &dyn Fn(&(&Value, &Value, Decision)) -> bool| all.iter().filter(|x| f(x)).count();
    let ready = n(&|x| x.2.passes[0].ready == x.2.passes[1].ready);
    let gap = |x: &(&Value, &Value, Decision)| {
        axes(x.0)
            .iter()
            .map(|a| {
                let at = |p: &str| x.1[p]["ratings"][*a].as_u64().unwrap();
                at("aiA").abs_diff(at("aiB"))
            })
            .max()
            .unwrap_or(0)
    };
    json!({"cases":all.len(),"sameReady":ready,"sameReadyRate":rate(ready, all.len()),
        "below85Percent":ready * 100 < all.len() * 85,
        "sameBlocker":n(&|x|x.2.passes[0].blocker == x.2.passes[1].blocker),
        "sameRatings":n(&|x|gap(x) == 0),"ratingsTwoOrMoreApart":n(&|x|gap(x) >= 2),
        "thirdPasses":n(&|x|x.2.passes.len() == 3),"stillUncertain":n(&|x|x.2.uncertain)})
}

/// Service spending per ready outcome at every declared price.
fn prices(all: &[&Sample], condition: &Value) -> Value {
    let mut out = serde_json::Map::new();
    for name in ["route", "own", "rental"] {
        let p = &condition["prices"][name];
        let hourly = if name == "route" {
            &condition["routeUsdPerHour"]
        } else {
            &p["usdPerHour"]
        };
        let Some(hourly) = hourly.as_f64() else {
            continue;
        };
        let usd = report::basket(
            all,
            |r| r.grade.ready,
            |r| {
                if name == "route" {
                    r.cost
                } else {
                    hourly * r.elapsed / 3_600_000.
                }
            },
        );
        out.insert(
            name.into(),
            json!({"basketReadyUsd":usd,"half":usd.map(|x|x/2.),"double":usd.map(|x|x*2.),
                "usdPerHour":hourly,"source":p["source"],"date":p["date"]}),
        );
    }
    out.into()
}

/// Accepted and repaired work has a price only if a person measured it.
fn recipient(all: &[&Sample], wage: &Value) -> Checked<Value> {
    let keys = [
        "accepted",
        "reviewSeconds",
        "repairSeconds",
        "extraUsd",
        "finalAccepted",
    ];
    let known = |r: &&&Sample| keys.iter().all(|k| !r.row["handoff"][*k].is_null());
    let n = all.iter().filter(known).count();
    let mut out = json!({"measured":n,"cases":all.len(),"accepted":null,"basketAcceptedUsd":null,
        "finallyAccepted":null,"basketRepairedUsd":null});
    if n == 0 || n < all.len() {
        return Ok(out);
    }
    let mut samples = vec![];
    for r in all {
        let h = &r.row["handoff"];
        let (accepted, repaired) = (flag(&h["accepted"])?, flag(&h["finalAccepted"])?);
        let (review, repair) = (money(&h["reviewSeconds"])?, money(&h["repairSeconds"])?);
        let extra = money(&h["extraUsd"])?;
        handoff(r.status, accepted, repaired, repair, extra)?;
        samples.push(Sample {
            item: r.item,
            row: r.row,
            status: r.status,
            cost: r.cost,
            elapsed: r.elapsed,
            grade: r.grade,
            review: None,
            accepted,
            repaired,
            review_time: review,
            repair_time: repair,
            extra,
            final_usage: r.final_usage,
        });
    }
    let list: Vec<_> = samples.iter().collect();
    out["accepted"] = json!(list.iter().filter(|r| r.accepted).count());
    out["finallyAccepted"] = json!(list.iter().filter(|r| r.repaired).count());
    out["basketAcceptedUsd"] = json!(report::basket(&list, |r| r.accepted, |r| r.cost));
    if let Some(wage) = wage.as_f64().filter(|w| *w > 0.) {
        let spend = |r: &Sample| r.cost + r.extra + wage * (r.review_time + r.repair_time) / 3600.;
        out["basketRepairedUsd"] = json!(report::basket(&list, |r| r.repaired, spend));
    }
    Ok(out)
}

fn scope(items: &[&Value], study: &Value, condition: &Value, grades: &[&Value]) -> Checked<Value> {
    let rows = index(study)?;
    let mut graded: HashMap<&str, &Value> = HashMap::new();
    for g in grades.iter().flat_map(|g| g["rows"].as_array()).flatten() {
        let id = required(&g["id"])?;
        if graded.insert(id, g).is_some() {
            return Err(format!("{id}: graded twice"));
        }
    }
    let (mut missing, mut recorded) = (vec![], vec![]);
    let mut decided = vec![];
    for item in items {
        let id = required(&item["id"])?;
        let row = *rows.get(id).ok_or_else(|| format!("missing row {id}"))?;
        let grade = graded.remove(id);
        if row["status"].is_null() || gradable(item, row) && grade.is_none() {
            missing.push(id);
            continue;
        }
        if let Some(g) = grade {
            if g["caseSha256"] != case_hash(item) {
                return Err(format!("{id}: the case changed after this grading"));
            }
            if !gradable(item, row) || g["answerSha256"] != fingerprint(row) {
                return Err(format!(
                    "{id}: the answer or its observations changed after grading"
                ));
            }
            let d = decide(item, row, g).map_err(|e| format!("{id}: {e}"))?;
            decided.push((*item, g, d));
        }
        recorded.push((*item, row));
    }
    if let Some(id) = graded.keys().next() {
        return Err(format!("{id}: graded, but not part of this fold"));
    }
    let found: HashMap<&str, &Decision> = decided
        .iter()
        .map(|(i, _, d)| (i["id"].as_str().unwrap(), d))
        .collect();
    let mut samples = vec![];
    for (item, row) in recorded {
        let id = item["id"].as_str().unwrap();
        let sample = inspect_by(item, row, true, |_, _| {
            let d = found.get(id).ok_or("missing grade")?;
            let at = |i: usize| d.passes[i];
            Ok((
                d.grade,
                Review {
                    first: at(0),
                    second: at(1),
                    predicted: d.grade,
                    human: &d.merged,
                    ai: &d.merged,
                    escalate: d.passes.len() == 3,
                },
            ))
        });
        samples.push(sample.map_err(|e| format!("{id}: {e}"))?);
    }
    let all: Vec<&Sample> = samples.iter().collect();
    let keyed = |f: fn(&Sample) -> bool| {
        all.iter()
            .filter(|r| r.item["expected"].is_string() && f(r))
            .count()
    };
    let n = |f: fn(&Grade) -> bool| decided.iter().filter(|x| f(&x.2.grade)).count();
    let mut domains: BTreeMap<&str, Vec<(&Value, &Value, Decision)>> = BTreeMap::new();
    let complete = missing.is_empty();
    let mut out = json!({LABEL:true,"cases":items.len(),"complete":complete,"missing":missing,
        "gradedByAi":{"cases":decided.len(),"functional":n(|g|g.functional),"blocked":n(|g|g.blocker),
            "ready":n(|g|g.ready),"premium":n(|g|g.premium)},
        "scoredByKey":{"cases":keyed(|_|true),"correct":keyed(|r|r.grade.ready)},
        "evidenceParts":evidence_parts(all.iter().map(|r| (r.item, r.row))),
        "passAgreement":{"all":agreement(&decided)},"score":null,"prices":null,
        "recipient":recipient(&all, &study["hourlyUsd"])?});
    if complete {
        out["score"] = report::score(&all, json!({LABEL:true}))?;
        out["prices"] = prices(&all, condition);
    }
    drop(samples);
    out["byCase"] = decided
        .iter()
        .map(|(item, _, d)| {
            let one = |g: &Grade| json!({"functional":g.functional,"blocker":g.blocker,"ready":g.ready,"premium":g.premium});
            let mut c = one(&d.grade);
            c["id"] = item["id"].clone();
            c["ratings"] = d.merged["ratings"].clone();
            c["uncertain"] = json!(d.uncertain);
            for (name, g) in PASSES.iter().zip(&d.passes) {
                c[*name] = one(g);
            }
            c
        })
        .collect();
    for (item, row, d) in decided {
        let domain = item["domain"].as_str().unwrap_or_default();
        domains.entry(domain).or_default().push((item, row, d));
    }
    for (domain, list) in &domains {
        out["passAgreement"][*domain] = agreement(list);
    }
    Ok(out)
}

/// The AI-graded report of one run. `grades` holds at most one file per fold.
pub fn analyze(
    items: &[Value],
    study: &Value,
    condition: &Value,
    grades: &[Value],
) -> Checked<Value> {
    refuse_copies(study, grades)?;
    let main: Vec<&Value> = items.iter().filter(|i| i["parent"].is_null()).collect();
    let mut folds = json!({});
    for g in grades {
        let fold = required(&g["fold"])?;
        if g["kind"] != "ai-grades"
            || g["edition"] != crate::EDITION
            || g["rule"] != RULE
            || g["runId"] != condition["runId"]
            || !folds[fold].is_null()
        {
            return Err("these grades belong to another run, edition or rule".into());
        }
        let part: Vec<_> = main.iter().copied().filter(|i| i["fold"] == fold).collect();
        let mut out = scope(&part, study, condition, &[g]).map_err(|e| format!("{fold}: {e}"))?;
        for k in ["round", "rubricSha256", "graders"] {
            out[k] = g[k].clone();
        }
        folds[fold] = out;
    }
    let same = |k: &str| grades.iter().all(|g| g[k] == grades[0][k]);
    let all = if grades.len() == 2 && same("rubricSha256") && same("graders") {
        scope(&main, study, condition, &grades.iter().collect::<Vec<_>>())?
    } else {
        Value::Null
    };
    Ok(
        json!({LABEL:NOTICE,"scope":crate::SCOPE,"edition":crate::EDITION,"keys":crate::KEYS,"system":condition["system"],"policyId":condition["policyId"],
            "rule":RULE,"folds":folds,"bothFolds":all}),
    )
}
