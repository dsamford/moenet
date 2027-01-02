//! The operator's side of the page check. A page folder belongs to one answer.
//! It names the case and never the model:
//!   in/page.html, in/task.json   from the answer
//!   steps.json                   from the tester
//!   try-N/{steps,trace}.json, *.png   one run in the container each
//!   result.json                  the tester's reading of one try
use super::*;
use closed::{image_id, private_dir, taken, Job};
use moenet_pilot::page;
use std::time::Duration;

const HELP: &str =
    "moenet-pilot page prepare RUN_DIR CASE FOLDER | check FOLDER IMAGE | take RUN_DIR CASE FOLDER";
/// The program inside ends itself after 210 seconds, plus the pictures.
const LIMIT: Duration = Duration::from_secs(270);
const MAX_TRACE: u64 = 8 << 20;
const MAX_PICTURE: u64 = 12_000_000;
/// Shown instead of an answer without a page, so that graders see why.
const NO_PAGE: &str = "<!doctype html><html lang=\"en\"><title>No page</title><p>The answer contains no page that could be opened.</p></html>";

fn ux<'a>(items: &'a [Value], key: &str) -> R<&'a Value> {
    let item = find(items, key)?;
    ensure(item["domain"] == "ux", "Only ux cases have a page")?;
    Ok(item)
}
pub(super) fn answer(dir: &Path, items: &[Value], key: &str) -> R<(Value, String)> {
    let c = read(dir.join("condition.json"))?;
    let (study, _) = books(dir, items, &c)?;
    let rows = study["rows"].as_array().unwrap();
    let row = rows.iter().find(|r| r["id"] == key).ok_or("Missing row")?;
    ensure(
        row["status"] == "complete",
        "This case has no complete answer",
    )?;
    let all = row["responses"].as_array().ok_or("Missing answer")?;
    let text = all.last().and_then(Value::as_str).ok_or("Missing answer")?;
    let text = text.to_owned();
    Ok((study, text))
}
/// The page of an answer, or the reason why there is none.
fn material(item: &Value, text: &str) -> (String, Value) {
    let (html, missing) = match page::document(text) {
        Ok(html) => (html, Value::Null),
        Err(why) => (NO_PAGE.to_owned(), json!(why)),
    };
    let task = json!({"tool":page::TOOL,"case":id(item),"title":item["title"],"request":item["turns"],
        "checks":item["checks"],"screenshots":item["screenshots"],"blockers":item["blockers"],
        "pageSha256":digest(html.as_bytes()),"missing":missing});
    (html, task)
}
fn prepare(run: &Path, key: &str, dir: &Path) -> R<Value> {
    let all = items()?;
    let item = ux(&all, key)?;
    let (_, text) = answer(run, &all, key)?;
    let (html, task) = material(item, &text);
    private_dir(dir)?;
    private_dir(&dir.join("in"))?;
    fs::write(dir.join("in/page.html"), html).map_err(|e| e.to_string())?;
    write_new(dir.join("in/task.json"), &task)?;
    if !task["missing"].is_null() {
        write_new(
            dir.join("steps.json"),
            &json!({"parts":[{"check":1,"steps":[]}]}),
        )?;
    }
    Ok(json!({"folder":dir,"missing":task["missing"],"next":"Write steps.json, then check"}))
}

fn check(dir: &Path, image: &str) -> R<Value> {
    let dir = fs::canonicalize(dir).map_err(|e| e.to_string())?;
    let task = read(dir.join("in/task.json"))?;
    let steps = read(dir.join("steps.json"))?;
    let checks = task["checks"].as_array().ok_or("Missing checks")?;
    ensure(task["tool"] == page::TOOL, "Prepared by another version")?;
    page::valid(&steps, checks.len())?;
    let mut n = 1;
    while dir.join(format!("try-{n}")).exists() {
        n += 1;
    }
    let out = dir.join(format!("try-{n}"));
    private_dir(&out)?;
    let input = out.join("in");
    private_dir(&input)?;
    for f in ["page.html", "task.json"] {
        fs::copy(dir.join("in").join(f), input.join(f)).map_err(|e| e.to_string())?;
    }
    write_new(input.join("steps.json"), &steps)?;
    let result = out.join("out");
    private_dir(&result)?;
    let image_id = image_id(image)?;
    let done = closed::run(Job {
        image: &image_id,
        folders: &[(&input, "/in", false), (&result, "/out", true)],
        env: &[],
        args: &["moenet-page"],
        input: vec![],
        limit: LIMIT,
        memory: "3g",
        processes: 300,
        file: 20_000_000,
        output: 1 << 20,
    })?;
    if let Some(why) = done.failure() {
        let text: String = done.text().trim().chars().take(400).collect();
        return Err(format!("The check did not run: {why}. {text}"));
    }
    let data = taken(&result.join("trace.json"), MAX_TRACE)?;
    let trace: Value = serde_json::from_slice(&data).map_err(|_| "Damaged trace")?;
    // Judged here from the entries, whatever the container wrote.
    let sums = page::summary(&trace, checks);
    write_new(
        out.join("try.json"),
        &json!({"tool":page::TOOL,"image":image_id,"pageSha256":task["pageSha256"],
        "stepsSha256":file_hash(&input.join("steps.json"))?,"traceSha256":digest(&data),
        "seconds":done.ms/1000,"checks":sums}),
    )?;
    Ok(
        json!({"try":n,"checks":sums,"problems":trace["problems"],"events":trace["events"],
        "ended":trace["ended"],"folder":out}),
    )
}
fn file_hash(path: &Path) -> R<String> {
    fs::read(path)
        .map(|b| digest(&b))
        .map_err(|e| e.to_string())
}

/// `result.json`: {"try":1,"checks":[{"passed":true,"evidence":"..."}],
/// "blocker":false,"blockerEvidence":""}. A tester can find more faults than
/// the steps did, but cannot pass a check that the trace does not show.
fn observations(task: &Value, sums: &Value, given: &Value, trace: &str) -> R<(Value, Value)> {
    let checks = task["checks"].as_array().ok_or("Missing checks")?;
    let told = |v: &Value| v.as_str().is_some_and(|s| !s.trim().is_empty());
    let all = given["checks"].as_array().ok_or("Missing checks")?;
    ensure(all.len() == checks.len(), "One result per check is needed")?;
    ensure(given["blocker"].is_boolean(), "blocker is true or false")?;
    ensure(
        given["blocker"] == false || told(&given["blockerEvidence"]),
        "Say where the blocker shows",
    )?;
    let mut out = vec![];
    for (i, v) in all.iter().enumerate() {
        let passed = v["passed"].as_bool().ok_or("passed is true or false")?;
        ensure(told(&v["evidence"]), "Every check needs its evidence")?;
        ensure(
            !passed || sums[i]["met"] == true && task["missing"].is_null(),
            &format!("The trace does not show that check {} passed", i + 1),
        )?;
        let text = v["evidence"].as_str().unwrap().trim();
        out.push(
            json!({"passed":passed,"evidence":format!("{text} [browser trace {}]", &trace[..12])}),
        );
    }
    let blocker = json!({"is":given["blocker"],"evidence":given["blockerEvidence"].as_str().unwrap_or_default()});
    Ok((json!(out), blocker))
}
fn take(run: &Path, key: &str, dir: &Path) -> R<Value> {
    let all = items()?;
    let item = ux(&all, key)?;
    let _lock = acquire(run)?;
    let (study, text) = answer(run, &all, key)?;
    let (_, task) = material(item, &text);
    ensure(
        read(dir.join("in/task.json"))? == task,
        "This folder belongs to another answer",
    )?;
    let given = if task["missing"].is_null() {
        read(dir.join("result.json"))?
    } else {
        // Nothing was there to test. That is a fact, not a judgement.
        let why = format!(
            "{} Nothing could be tested.",
            task["missing"].as_str().unwrap()
        );
        let one = json!({"passed":false,"evidence":why});
        let n = item["checks"].as_array().unwrap().len();
        json!({"try":1,"checks":vec![one;n],"blocker":true,"blockerEvidence":why})
    };
    let n = given["try"].as_u64().ok_or("result.json names no try")?;
    let from = dir.join(format!("try-{n}"));
    let record = read(from.join("try.json"))?;
    let data = taken(&from.join("out/trace.json"), MAX_TRACE)?;
    let trace: Value = serde_json::from_slice(&data).map_err(|_| "Damaged trace")?;
    let sums = json!(page::summary(&trace, item["checks"].as_array().unwrap()));
    ensure(
        record["tool"] == page::TOOL
            && record["pageSha256"] == task["pageSha256"]
            && record["traceSha256"] == digest(&data)
            && record["checks"] == sums,
        "This try does not belong to the page or was changed",
    )?;
    let sha = digest(&data);
    let (seen, blocker) = observations(&task, &sums, &given, &sha)?;
    let mut pictures = vec![];
    for name in page::SHOTS {
        let data = taken(&from.join("out").join(format!("{name}.png")), MAX_PICTURE)?;
        pictures.push((name, data));
    }
    store(run, study, key, seen, blocker, pictures)
}
/// Write what a tester observed into the run, once.
pub(super) fn store(
    run: &Path,
    mut study: Value,
    key: &str,
    seen: Value,
    blocker: Value,
    pictures: Vec<(&str, Vec<u8>)>,
) -> R<Value> {
    let rows = study["rows"].as_array_mut().unwrap();
    let row = rows.iter_mut().find(|r| r["id"] == key).unwrap();
    let open = |o: &Value| o["passed"].is_null() && o["evidence"] == "";
    ensure(
        row["observations"]
            .as_array()
            .is_some_and(|o| o.iter().all(open))
            && row["observedBlocker"].is_null(),
        "This case already has observations",
    )?;
    let to = run.join("images").join(key);
    let path = |name: &str| to.join(format!("{name}.png"));
    ensure(
        pictures.iter().all(|(n, _)| !path(n).exists()),
        "This case already has pictures",
    )?;
    for (name, data) in &pictures {
        fs::write(path(name), data).map_err(|e| e.to_string())?;
    }
    row["observations"] = seen;
    row["observedBlocker"] = blocker["is"].clone();
    row["blockerEvidence"] = blocker["evidence"].clone();
    let out = json!({"case":key,"observations":row["observations"],"blocker":blocker});
    let tmp = run.join(format!("intake-{}.tmp", unique()));
    write_new(&tmp, &study)?;
    fs::rename(tmp, run.join("study.json")).map_err(|e| e.to_string())?;
    Ok(out)
}

pub(super) fn execute(args: &[String]) -> R<Value> {
    let all: Vec<&str> = args.iter().map(String::as_str).collect();
    match all.as_slice() {
        ["prepare", run, key, dir] => prepare(Path::new(run), key, Path::new(dir)),
        ["check", dir, image] => check(Path::new(dir), image),
        ["take", run, key, dir] => take(Path::new(run), key, Path::new(dir)),
        _ => Err(HELP.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tester_cannot_pass_what_the_trace_does_not_show() {
        let task = json!({"checks":["a","b"],"missing":null});
        let sums = json!([{"met":true},{"met":false}]);
        let one = |p: bool| json!({"passed":p,"evidence":"seen"});
        let sha = "0123456789abcdef";
        let try_ = |a, b| {
            let v = json!({"checks":[one(a),one(b)],"blocker":false});
            observations(&task, &sums, &v, sha)
        };
        let (seen, _) = try_(true, false).unwrap();
        assert_eq!(seen[0]["evidence"], "seen [browser trace 0123456789ab]");
        assert!(try_(false, false).is_ok());
        assert!(try_(true, true).is_err());
        let unnamed = json!({"checks":[one(true),one(false)],"blocker":true});
        assert!(observations(&task, &sums, &unnamed, sha).is_err());
        let gone = json!({"checks":["a","b"],"missing":"No page."});
        let v = json!({"checks":[one(true),one(false)],"blocker":false});
        assert!(observations(&gone, &sums, &v, sha).is_err());
    }
    #[test]
    fn task_files_never_name_the_model() {
        let all = items().unwrap();
        for item in all.iter().filter(|i| i["domain"] == "ux") {
            let (html, task) = material(item, "no page here");
            assert!(html == NO_PAGE && !task["missing"].is_null());
            assert!(task.get("answer").is_none() && task.get("system").is_none());
            assert_eq!(task["screenshots"].as_object().unwrap().len(), 4);
        }
    }
}
