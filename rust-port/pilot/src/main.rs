//! Run a calibration against one local Rust service, one condition per directory.
use moenet_pilot::{
    client::{self, engine},
    compare::{self, Side},
    digest, items, plan, reserve, score, EDITION,
};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    env,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

type R<T> = Result<T, String>;
mod carry;
#[cfg(unix)]
mod closed;
mod grade;
mod held;
#[cfg(unix)]
mod pages;
#[cfg(test)]
#[path = "runner_tests.rs"]
mod tests;
#[cfg(unix)]
mod trial;
mod workload;
const HELP:&str="moenet-pilot inventory | plan [pilot|condensed|comprehensive] | init NEW_DIR | status DIR | check DIR [ID] | run DIR ID|development|validation [--limit N] | collect DIR ID | judge DIR ID | analyze DIR | lengths DIR | join DIR REPORT [controls] | weights FILE... | compare DIR_A DIR_B | carry OLD_DIR DIR | grade new|pack|show|enter|status|third|finish ... | page|code prepare|check|take ... | workload TEXT 4k|16k|128k NEW_FILE | replay CONDITION FIXTURE NEW_DIR [BASE_DIR]";
fn ensure(b: bool, msg: &str) -> R<()> {
    if b {
        Ok(())
    } else {
        Err(msg.to_owned())
    }
}
fn read(p: impl AsRef<Path>) -> R<Value> {
    let bytes =
        fs::read(p.as_ref()).map_err(|e| format!("Cannot read {}: {e}", p.as_ref().display()))?;
    serde_json::from_slice(bytes.strip_prefix(&[239, 187, 191]).unwrap_or(&bytes))
        .map_err(|e| e.to_string())
}
fn write_new(path: impl AsRef<Path>, value: &Value) -> R<()> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut f = options
        .open(path.as_ref())
        .map_err(|e| format!("Cannot create {}: {e}", path.as_ref().display()))?;
    let content = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
    f.write_all(&content)
        .and_then(|_| f.write_all(b"\n"))
        .and_then(|_| f.sync_all())
        .map_err(|e| e.to_string())
}
fn hash(v: &Value) -> String {
    digest(&serde_json::to_vec(v).unwrap())
}
fn unique() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("{now:x}-{:x}", std::process::id())
}
fn id(i: &Value) -> &str {
    i["id"].as_str().unwrap()
}
fn main_case(i: &Value) -> bool {
    i.get("parent").is_none()
}
fn intake(i: &Value) -> &'static str {
    if main_case(i) {
        "study.json"
    } else {
        "controls.json"
    }
}
fn prompt(i: &Value) -> Value {
    json!({"id":id(i),"turns":i["turns"]})
}
fn find<'a>(cases: &'a [Value], key: &str) -> R<&'a Value> {
    cases
        .iter()
        .find(|i| id(i) == key)
        .ok_or_else(|| "Unknown pilot ID".to_owned())
}
fn needs(i: &Value) -> u64 {
    i["nanoInput"].as_u64().unwrap() + reserve(i)
}
fn summary(i: &Value) -> Value {
    json!({"id":id(i),"fold":i["fold"],"domain":i["domain"],"topic":i["topic"],"language":i["language"],"controlOf":i["parent"],
 "turns":i["turns"].as_array().unwrap().len(),"nanoInput":i["nanoInput"],"reserve":reserve(i),"needs":needs(i),"sameAsV3":moenet_pilot::unchanged(i)})
}
fn inventory(items: &[Value]) -> Value {
    let cases: Vec<_> = items.iter().filter(|r| main_case(r)).collect();
    let calls: usize = cases
        .iter()
        .map(|r| r["turns"].as_array().unwrap().len())
        .sum();
    let topic = |key: &str| cases.iter().filter(|r| r["topic"] == key).count();
    let code_languages: Value = moenet_pilot::CODE_LANGUAGES
        .iter()
        .map(|&language| {
            (
                language.to_string(),
                json!(cases
                    .iter()
                    .filter(|r| r["domain"] == "code" && r["language"] == language)
                    .count()),
            )
        })
        .collect();
    json!({"edition":EDITION,"keys":moenet_pilot::KEYS,"episodes":cases.len(),"calls":calls,"controls":items.len()-cases.len(),
   "law":topic("law"),"science":topic("science"),"codeLanguages":code_languages,"outputLimit":null,
   "reserve":moenet_pilot::RESERVE,"maxNeeds":cases.iter().map(|r|needs(r)).max(),"maxInput":cases.iter().filter_map(|r|r["nanoInput"].as_u64()).max(),
   "scope":moenet_pilot::SCOPE,"privateCodeTests":{"cases":held::CASES,"found":held::tests().map(|t|t.is_some()).unwrap_or(false)}})
}
fn init(dir: &Path, items: &[Value]) -> R<Value> {
    if let Some(parent) = dir.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::create_dir(dir).map_err(|_| "Use a new directory for each replicate")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).map_err(|e| e.to_string())?;
    }
    for f in [
        "prompts", "controls", "keys", "images", "requests", "attempts",
    ] {
        fs::create_dir(dir.join(f)).map_err(|e| e.to_string())?;
    }
    let config = json!({"runId":unique(),"sourceRevision":"","patchDigest":"clean","system":"","policyId":"",
   "conditions":"","hardware":"","family":"nano","model":"nano","remoteCount":0,"routeUsdPerHour":null,"timeoutMs":null});
    write_new(dir.join("condition.json"), &config)?;
    let mut rows = vec![];
    let mut controls = vec![];
    for i in items {
        let key = id(i);
        let folder = if main_case(i) { "prompts" } else { "controls" };
        write_new(dir.join(folder).join(format!("{key}.json")), &prompt(i))?;
        let mut card = i.clone();
        card.as_object_mut().unwrap().remove("turns");
        write_new(dir.join("keys").join(format!("{key}.json")), &card)?;
        if i["domain"] == "ux" {
            fs::create_dir(dir.join("images").join(key)).map_err(|e| e.to_string())?;
        }
        if main_case(i) {
            rows.push(score::blank(i))
        } else {
            controls.push(score::blank(i))
        }
    }
    rows.sort_by(|a, b| id(a).cmp(id(b)));
    for fold in ["development", "validation"] {
        let mut ids: Vec<_> = items
            .iter()
            .filter(|i| main_case(i) && i["fold"] == fold)
            .map(id)
            .collect();
        ids.sort();
        write_new(dir.join(format!("{fold}.json")), &json!(ids))?;
    }
    write_new(
        dir.join("study.json"),
        &json!({"edition":EDITION,"rubric":"handoff-v1","system":"","policyId":"",
     "judgeModel":"","hourlyUsd":null,"rows":rows}),
    )?;
    write_new(
        dir.join("controls.json"),
        &json!({"edition":EDITION,"rows":controls}),
    )?;
    write_new(
        dir.join("plan.json"),
        &json!(items.iter().map(summary).collect::<Vec<_>>()),
    )?;
    write_new(dir.join("inventory.json"), &inventory(items))?;
    Ok(inventory(items))
}
struct Lock(PathBuf);
impl Drop for Lock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
fn acquire(dir: &Path) -> R<Lock> {
    let path = dir.join("dispatch.lock");
    write_new(&path, &json!({"pid":std::process::id()}))
        .map_err(|_| "Cannot acquire directory lock. Inspect the prior job before recovery.")?;
    Ok(Lock(path))
}
fn config_ok(c: &Value) -> R<()> {
    let text = |k: &str| c[k].as_str().is_some_and(|v| !v.trim().is_empty());
    let hex = |k: &str, n| {
        c[k].as_str()
            .is_some_and(|v| v.len() == n && v.bytes().all(|b| b.is_ascii_hexdigit()))
    };
    ensure(["runId","hardware","conditions","policyId","system","model"].iter().all(|k|text(k))
    && hex("sourceRevision",40)&&(c["patchDigest"]=="clean"||hex("patchDigest",64))
    && c["routeUsdPerHour"].as_f64().is_some_and(|x|x>0.0&&x.is_finite())
    && (c.get("timeoutMs").is_some_and(Value::is_null)||matches!(c["timeoutMs"].as_u64(),Some(1..=2147483647)))
    && matches!(c["remoteCount"].as_u64(),Some(0..=8))
    && matches!(c["family"].as_str(),Some("nano" | "flash")),
    "Complete condition.json, including revision, route price, family, remote count and timeout")?;
    engine::declared(c)
}
fn intent(c: &Value, i: &Value) -> Value {
    json!({"edition":EDITION,"runId":c["runId"],"conditionSha256":hash(c),"id":id(i),"promptSha256":hash(&prompt(i))})
}
fn attempt(dir: &Path, i: &Value) -> PathBuf {
    dir.join("attempts").join(id(i))
}
fn check_binding(dir: &Path, c: &Value, service: &Value, origin: &str, create: bool) -> R<()> {
    let binding = json!({"edition":EDITION,"conditionSha256":hash(c),"service":service,"targetSha256":digest(origin.as_bytes())});
    let p = dir.join("binding.json");
    if !p.exists() && create {
        write_new(&p, &binding)?;
    }
    if p.exists() {
        ensure(
            read(p)? == binding,
            "Service, target or condition changed. Start a fresh replicate.",
        )?;
    }
    Ok(())
}
// Permit cost reconciliation and review, but no changes to the captured evidence.
fn evidence(row: &Value, d: &Value) -> String {
    hash(&json!([
        row["id"],
        row["status"],
        row["responses"],
        row["usage"],
        row["elapsedMs"],
        d
    ]))
}
fn verify(dir: &Path, items: &[Value], c: &Value, book: &Value, main: bool) -> R<()> {
    verify_as(dir, items, c, book, main, EDITION)
}
fn verify_as(
    dir: &Path,
    items: &[Value],
    c: &Value,
    book: &Value,
    main: bool,
    edition: &str,
) -> R<()> {
    ensure(book["edition"] == edition, "Wrong study edition")?;
    let rows = book["rows"].as_array().ok_or("Missing rows")?;
    let mut seen = HashSet::new();
    ensure(
        rows.len() == if main { 130 } else { 12 },
        "Wrong study size",
    )?;
    for r in rows {
        let key = r["id"].as_str().ok_or("Invalid row")?;
        let i = find(items, key)?;
        ensure(
            seen.insert(key) && main_case(i) == main,
            "Mixed or repeated cases",
        )?;
        score::ai::refuse(r)?;
        if r["status"].is_null() {
            ensure(r.get("execution").is_none(), "Removed status")?;
            continue;
        }
        let x = &r["execution"];
        let d = &x["diagnostics"];
        let mut expected = intent(c, i);
        expected["edition"] = json!(edition);
        // The old text of a changed prompt is not in this program.
        if edition != EDITION && !moenet_pilot::unchanged(i) {
            expected.as_object_mut().unwrap().remove("promptSha256");
        }
        ensure(
            expected
                .as_object()
                .unwrap()
                .iter()
                .all(|(k, v)| &x[k] == v)
                && x["responseSha256"] == evidence(r, d),
            "Capture identity, prompt, condition or response changed",
        )?;
        let result = read(attempt(dir, i).join("result.json"))?;
        ensure(
            evidence(&result, &result["diagnostics"]) == x["responseSha256"],
            "Capture differs from private result",
        )?;
        carry::verify(dir, c, i, r, &result)?;
    }
    Ok(())
}
fn verify_session(study: &Value, controls: &Value) -> R<()> {
    // Carried answers come from other sessions, one per source run.
    let mut sessions = HashMap::new();
    let mut seq = HashSet::new();
    let mut ids = HashSet::new();
    for book in [study, controls] {
        for r in book["rows"].as_array().ok_or("Missing rows")? {
            if r["status"].is_null() {
                continue;
            }
            let d = &r["execution"]["diagnostics"];
            let t = &d["telemetry"];
            let s = t["session"].as_str().ok_or("Missing engine session")?;
            let run = r["execution"]["carried"]["runId"].as_str();
            ensure(
                *sessions.entry(run).or_insert(s) == s,
                "Mixed engine sessions",
            )?;
            for call in t["calls"].as_array().ok_or("Missing calls")? {
                if !call["id"].is_null() {
                    // Only the native service numbers its answers.
                    let new = if d["mode"] == "engine" {
                        ids.insert((run, call["id"].to_string()))
                    } else {
                        seq.insert((run, client::seq(&call["id"])?))
                    };
                    ensure(new, "Repeated answer sequence")?;
                }
            }
        }
    }
    Ok(())
}
fn books(dir: &Path, items: &[Value], c: &Value) -> R<(Value, Value)> {
    let s = read(dir.join("study.json"))?;
    let a = read(dir.join("controls.json"))?;
    verify(dir, items, c, &s, true)?;
    verify(dir, items, c, &a, false)?;
    verify_session(&s, &a)?;
    carry::one_service(dir, [&s, &a])?;
    if !s["system"].as_str().unwrap_or_default().is_empty() {
        ensure(
            s["system"] == c["system"] && s["policyId"] == c["policyId"],
            "System or policy changed",
        )?;
    }
    Ok((s, a))
}
fn status(dir: &Path, s: &Value, a: &Value) -> R<Value> {
    let mut pending = vec![];
    let mut summarize = |book: &Value| {
        let (mut done, mut recorded, mut missing, mut cost) = (0, 0, 0, 0.0);
        let mut carried = 0;
        let mut entries = vec![];
        for row in book["rows"].as_array().unwrap() {
            if row["status"].is_null() {
                if attempt(dir, row).exists() {
                    pending.push(id(row).to_owned());
                }
                continue;
            }
            recorded += 1;
            carried += usize::from(!row["execution"]["carried"].is_null());
            if row["status"] == "complete" {
                done += 1;
            }
            if let Some(v) = row["serviceUsd"].as_f64().filter(|v| *v >= 0.) {
                cost += v;
            } else {
                missing += 1;
            }
            entries.push(
                json!({"id":id(row),"status":row["status"],"elapsedMs":row["elapsedMs"],
            "cost":row["serviceUsd"],"usage":row["usage"]}),
            );
        }
        json!({"recorded":recorded,"carried":carried,"complete":done,"missingBills":missing,"knownUsd":cost,"entries":entries})
    };
    let main = summarize(s);
    let controls = summarize(a);
    Ok(
        json!({"main":main,"controls":controls,"pending":pending,"locked":dir.join("dispatch.lock").exists()}),
    )
}
fn collect(dir: &Path, c: &Value, item: &Value, book: &mut Value) -> R<Value> {
    let where_ = attempt(dir, item);
    let mut record = intent(c, item);
    ensure(
        read(where_.join("intent.json"))? == record,
        "Attempt identity mismatch",
    )?;
    let result = read(where_.join("result.json"))?;
    let carried = carry::stored(dir, item)?;
    if !carried.is_null() {
        record["carried"] = carried;
        let row = json!({"status":result["status"],"execution":record});
        carry::verify(dir, c, item, &row, &result)?;
    }
    ensure(
        result["id"] == id(item)
            && matches!(
                result["status"].as_str(),
                Some("complete" | "error" | "timeout" | "context-full" | "unsupported")
            )
            && result["responses"].is_array()
            && result["usage"].is_array()
            && result["elapsedMs"].is_number(),
        "Malformed saved result",
    )?;
    let path = dir.join(intake(item));
    ensure(
        read(&path)? == *book,
        "Intake changed during generation. Recover this result with collect.",
    )?;
    if main_case(item) {
        book["system"] = c["system"].clone();
        book["policyId"] = c["policyId"].clone();
    }
    let row = book["rows"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|r| r["id"] == item["id"])
        .ok_or("Missing row")?;
    ensure(
        row["status"].is_null() && row["responses"] == json!([]) && row["usage"] == json!([]),
        "This row already has a result",
    )?;
    for f in ["status", "serviceUsd", "elapsedMs", "responses", "usage"] {
        row[f] = result[f].clone();
    }
    record["diagnostics"] = result["diagnostics"].clone();
    record["responseSha256"] = json!(evidence(&result, &result["diagnostics"]));
    row["execution"] = record;
    let tmp = dir.join(format!("intake-{}.tmp", unique()));
    write_new(&tmp, book)?;
    fs::rename(tmp, path).map_err(|e| e.to_string())?;
    Ok(
        json!({"id":id(item),"status":result["status"],"serviceUsd":result["serviceUsd"],"usage":result["usage"],
   "reason":result["diagnostics"]["reason"]}),
    )
}
fn choose<'a>(dir: &Path, items: &'a [Value], name: &str) -> R<Vec<&'a Value>> {
    if !matches!(name, "development" | "validation") {
        return Ok(vec![find(items, name)?]);
    }
    let order = read(dir.join(format!("{name}.json")))?;
    let mut seen = HashSet::new();
    let mut selected = Vec::new();
    for row in order.as_array().ok_or("Invalid fold order")? {
        let i = find(items, row.as_str().ok_or("Invalid ID")?)?;
        ensure(
            main_case(i) && i["fold"] == name && seen.insert(id(i)),
            "Mixed or repeated fold ID",
        )?;
        selected.push(i);
    }
    ensure(selected.len() == 65, "Incomplete fold")?;
    Ok(selected)
}

/// What a condition declares about its files. Only the name of a path stays.
fn weights(path: &Path) -> R<Value> {
    use sha2::{Digest, Sha256};
    let mut file =
        fs::File::open(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    let mut state = Sha256::new();
    let bytes = std::io::copy(&mut file, &mut state).map_err(|e| e.to_string())?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or("Invalid file name")?;
    Ok(json!({"file":name,"bytes":bytes,"sha256":format!("{:x}", state.finalize())}))
}
fn side(dir: &Path, items: &[Value]) -> R<Side> {
    let condition = read(dir.join("condition.json"))?;
    let (study, controls) = books(dir, items, &condition)?;
    Ok(Side {
        condition,
        books: [study, controls],
    })
}

fn execute(args: &[String]) -> R<Value> {
    let op = args.first().ok_or(HELP)?.as_str();
    if matches!(op, "workload" | "replay") {
        return workload::execute(args);
    }
    if op == "weights" && args.len() > 1 {
        return args[1..].iter().map(|p| weights(Path::new(p))).collect();
    }
    if op == "plan" && args.len() == 2 && matches!(args[1].as_str(), "condensed" | "comprehensive")
    {
        let n = if args[1] == "condensed" { 1 } else { 10 };
        return Ok(json!({"suite":args[1],"slots":plan::private(n)}));
    }
    if op == "grade" {
        return grade::execute(&args[1..]);
    }
    if matches!(op, "page" | "code") {
        #[cfg(unix)]
        return if op == "page" {
            pages::execute(&args[1..])
        } else {
            trial::execute(&args[1..])
        };
        #[cfg(not(unix))]
        return Err("Pages and code are checked on Linux".into());
    }
    let all = items()?;
    if op == "inventory" && args.len() == 1 {
        return Ok(inventory(&all));
    }
    if op == "plan" && (args.len() == 1 || args.len() == 2 && args[1] == "pilot") {
        return Ok(json!(all.iter().map(summary).collect::<Vec<_>>()));
    }
    let dir = Path::new(args.get(1).ok_or(HELP)?);
    if op == "init" && args.len() == 2 {
        return init(dir, &all);
    }
    if op == "compare" && args.len() == 3 {
        return compare::compare(&all, &side(dir, &all)?, &side(Path::new(&args[2]), &all)?);
    }
    if op == "carry" && args.len() == 3 {
        return carry::carry(dir, Path::new(&args[2]), &all);
    }
    let c = read(dir.join("condition.json"))?;
    let arg = args.get(2).map(String::as_str);
    let _lock = if op == "status" {
        None
    } else {
        Some(acquire(dir)?)
    };
    let (mut study, mut controls) = books(dir, &all, &c)?;
    match op {
        "status" if args.len() == 2 => return status(dir, &study, &controls),
        "join" if args.len() == 3 || args.len() == 4 && args[3] == "controls" => {
            return client::join(
                if args.len() == 4 { &controls } else { &study },
                &read(&args[2])?,
            );
        }
        "judge" if args.len() == 3 => {
            let item = find(&all, &args[2])?;
            let key = id(item);
            let row = study["rows"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| id(r) == key)
                .ok_or("Unknown scored ID")?;
            ensure(
                row["status"] == "complete",
                "Only completed work may be reviewed",
            )?;
            let model = study["judgeModel"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or("Set a judge snapshot in study.json")?;
            let v = score::judge(item, row, model, &dir.join("images").join(key))?;
            write_new(dir.join("requests").join(format!("{key}.json")), &v)?;
            return Ok(json!({"id":key,"requestSha256":hash(&v)}));
        }
        "analyze" if args.len() == 2 && dir.join(grade::SAVED).exists() => {
            return grade::analyze(dir, &all, &study, &c);
        }
        "analyze" | "lengths" if args.len() == 2 => {
            let (name, report) = if op == "analyze" {
                ("analysis", score::analyze(&all, &study)?)
            } else {
                ("lengths", score::lengths(&all, &study, &controls)?)
            };
            let dest = format!("{name}.json");
            write_new(dir.join(&dest), &report)?;
            let carried = carry::count(if op == "analyze" { &study } else { &controls });
            return Ok(json!({"file":dest,"sha256":hash(&report),"carried":carried}));
        }
        "collect" if args.len() == 3 => {
            let i = find(&all, &args[2])?;
            return collect(
                dir,
                &c,
                i,
                if main_case(i) {
                    &mut study
                } else {
                    &mut controls
                },
            );
        }
        "check" if matches!(args.len(), 2 | 3) => {}
        "run"
            if args.len() == 3
                || args.len() == 5
                    && args[3] == "--limit"
                    && matches!(arg, Some("development" | "validation")) => {}
        _ => return Err(HELP.into()),
    }
    config_ok(&c)?;
    let mut selected = if let Some(name) = arg {
        choose(dir, &all, name)?
    } else {
        all.iter().collect()
    };
    if op == "run" {
        let progress = status(dir, &study, &controls)?;
        ensure(
            progress["pending"] == json!([]),
            "Resolve pending attempts before dispatch",
        )?;
        ensure(
            progress["main"]["missingBills"] == 0 && progress["controls"]["missingBills"] == 0,
            "Reconcile unknown costs first",
        )?;
        if matches!(arg, Some("development" | "validation")) {
            selected.retain(|item| !attempt(dir, item).exists());
        }
        if let Some(limit) = args.get(4) {
            let n = limit.parse::<usize>().map_err(|_| HELP)?;
            ensure(n > 0, HELP)?;
            selected.truncate(n);
        }
        if selected.is_empty() {
            return Ok(json!([]));
        }
        for i in &selected {
            let book = if main_case(i) { &study } else { &controls };
            ensure(
                !attempt(dir, i).exists()
                    && book["rows"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|r| id(r) == id(i) && r["status"].is_null()),
                "Existing result. Use a fresh run for a replicate.",
            )?;
        }
    }
    let other = engine::external(&c);
    let name = if other {
        "MOENET_ENGINE_URL"
    } else {
        "MOENET_RUST_URL"
    };
    let origin =
        env::var(name).map_err(|_| format!("Set {name} to the service's local HTTP listener"))?;
    let service = if other {
        engine::service(&origin, &c)?
    } else {
        client::service(&origin, &c)?
    };
    let mut out = vec![];
    for i in &selected {
        let folder = if main_case(i) { "prompts" } else { "controls" };
        ensure(
            read(dir.join(folder).join(format!("{}.json", id(i))))? == prompt(i),
            "Modified exported prompt",
        )?;
    }
    carry::same_service([&study, &controls], &service)?;
    check_binding(dir, &c, &service, &origin, op == "run")?;
    for i in selected {
        let lacks = if other {
            None
        } else {
            client::lacks(&service, i)?
        };
        if op == "check" {
            out.push(if let Some(lacks) = lacks {
                json!({"id":id(i),"supported":false,"lacks":lacks})
            } else if other {
                engine::check(&c, &service, i, engine::vocabulary()?)?
            } else {
                client::check(&origin, &c, &service, i)?
            });
            continue;
        }
        if other {
            engine::vocabulary()?;
        }
        let path = attempt(dir, i);
        fs::create_dir(&path).map_err(|_| "Existing or unavailable attempt directory")?;
        write_new(path.join("intent.json"), &intent(&c, i))?;
        let mut n = 0;
        let save = |record: &Value| {
            n += 1;
            write_new(path.join(format!("turn-{n}.json")), record)
        };
        let mut result = if let Some(lacks) = lacks {
            client::unsupported(i, &service, "rust", lacks)
        } else if other {
            engine::run(&origin, &c, &service, i, engine::vocabulary()?, save)?
        } else {
            client::run(&origin, &c, &service, i, save)?
        };
        result["diagnostics"]["engine"] = engine::describe(&c);
        result["diagnostics"]["admission"] =
            json!({"reserve":reserve(i),"needs":needs(i),"window":service["window"]});
        write_new(path.join("result.json"), &result)?;
        let book = if main_case(i) {
            &mut study
        } else {
            &mut controls
        };
        let summary = collect(dir, &c, i, book)?;
        let stop = !summary["serviceUsd"].is_number()
            || matches!(summary["status"].as_str(), Some("error" | "timeout"));
        out.push(summary);
        if stop {
            break;
        }
    }
    Ok(json!(out))
}
fn main() {
    match execute(&env::args().skip(1).collect::<Vec<_>>()) {
        Ok(value) => println!("{}", serde_json::to_string_pretty(&value).unwrap()),
        Err(e) => {
            eprintln!("moenet-pilot: {e}");
            std::process::exit(1)
        }
    }
}
