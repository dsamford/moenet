//! Run a calibration against one local Rust service, one condition per directory.
use moenet_pilot::{client, digest, items, plan, score, EDITION};
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    env,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

type R<T> = Result<T, String>;
#[cfg(test)]
#[path = "runner_tests.rs"]
mod tests;
const HELP:&str="moenet-pilot inventory | plan [pilot|condensed|comprehensive] | init NEW_DIR | status DIR | check DIR [ID] | run DIR ID|development|validation [--limit N] | collect DIR ID | judge DIR ID | analyze DIR | lengths DIR | join DIR REPORT [controls]";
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
    json!({"id":id(i),"turns":i["turns"],"caps":i["caps"]})
}
fn find<'a>(cases: &'a [Value], key: &str) -> R<&'a Value> {
    cases
        .iter()
        .find(|i| id(i) == key)
        .ok_or_else(|| "Unknown pilot ID".to_owned())
}
fn summary(i: &Value) -> Value {
    json!({"id":id(i),"fold":i["fold"],"domain":i["domain"],"topic":i["topic"],"language":i["language"],"controlOf":i["parent"],
 "turns":i["turns"].as_array().unwrap().len(),"caps":i["caps"],"cap":i["cap"],"nanoInput":i["nanoInput"],
 "firstWindow":i["nanoInput"].as_u64().unwrap()+i["caps"][0].as_u64().unwrap()})
}
fn inventory(items: &[Value]) -> Value {
    let cases: Vec<_> = items.iter().filter(|r| main_case(r)).collect();
    let caps: Vec<u64> = cases
        .iter()
        .flat_map(|r| r["caps"].as_array().unwrap())
        .map(|v| v.as_u64().unwrap())
        .collect();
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
    json!({"edition":EDITION,"episodes":cases.len(),"calls":caps.len(),"controls":items.len()-cases.len(),
   "law":topic("law"),"science":topic("science"),"codeLanguages":code_languages,"generatedCeiling":caps.iter().sum::<u64>(),
   "maxCap":caps.iter().max(),"maxInput":cases.iter().filter_map(|r|r["nanoInput"].as_u64()).max()})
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
   "conditions":"","hardware":"","family":"nano","model":"nano","remoteCount":0,"routeUsdPerHour":null,"timeoutMs":172800000});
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
    && matches!(c["timeoutMs"].as_u64(),Some(1..=2147483647))
    && matches!(c["remoteCount"].as_u64(),Some(0..=8))
    && (c["family"]=="nano"||(c["family"]=="flash"&&c["remoteCount"]==0)),
    "Complete condition.json, including revision, route price, family, remote count and timeout")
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
    ensure(book["edition"] == EDITION, "Wrong study edition")?;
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
        if r["status"].is_null() {
            ensure(r.get("execution").is_none(), "Removed status")?;
            continue;
        }
        let x = &r["execution"];
        let d = &x["diagnostics"];
        let expected = intent(c, i);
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
    }
    Ok(())
}
fn verify_session(study: &Value, controls: &Value) -> R<()> {
    let mut session = None;
    let mut seq = HashSet::new();
    for book in [study, controls] {
        for r in book["rows"].as_array().ok_or("Missing rows")? {
            if r["status"].is_null() {
                continue;
            }
            let t = &r["execution"]["diagnostics"]["telemetry"];
            let s = t["session"].as_str().ok_or("Missing engine session")?;
            ensure(*session.get_or_insert(s) == s, "Mixed engine sessions")?;
            for call in t["calls"].as_array().ok_or("Missing calls")? {
                if !call["id"].is_null() {
                    ensure(
                        seq.insert(client::seq(&call["id"])?),
                        "Repeated answer sequence",
                    )?;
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
        let mut entries = vec![];
        for row in book["rows"].as_array().unwrap() {
            if row["status"].is_null() {
                if attempt(dir, row).exists() {
                    pending.push(id(row).to_owned());
                }
                continue;
            }
            recorded += 1;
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
        json!({"recorded":recorded,"complete":done,"missingBills":missing,"knownUsd":cost,"entries":entries})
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
    ensure(
        result["id"] == id(item)
            && matches!(
                result["status"].as_str(),
                Some("complete" | "error" | "timeout" | "truncated" | "unsupported")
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

fn execute(args: &[String]) -> R<Value> {
    let op = args.first().ok_or(HELP)?.as_str();
    if op == "plan" && args.len() == 2 && matches!(args[1].as_str(), "condensed" | "comprehensive")
    {
        let n = if args[1] == "condensed" { 1 } else { 10 };
        return Ok(json!({"suite":args[1],"slots":plan::private(n)}));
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
        "analyze" | "lengths" if args.len() == 2 => {
            let (name, report) = if op == "analyze" {
                ("analysis", score::analyze(&all, &study)?)
            } else {
                ("lengths", score::lengths(&all, &study, &controls)?)
            };
            let dest = format!("{name}.json");
            write_new(dir.join(&dest), &report)?;
            return Ok(json!({"file":dest,"sha256":hash(&report)}));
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
    let origin = env::var("MOENET_RUST_URL")
        .map_err(|_| "Set MOENET_RUST_URL to the local Rust HTTP listener")?;
    let service = client::service(&origin, &c)?;
    let mut out = vec![];
    for i in &selected {
        let folder = if main_case(i) { "prompts" } else { "controls" };
        ensure(
            read(dir.join(folder).join(format!("{}.json", id(i))))? == prompt(i),
            "Modified exported prompt or cap",
        )?;
        ensure(
            i["cap"].as_u64().unwrap()
                <= service["output"]
                    .as_u64()
                    .ok_or("Missing service output limit")?,
            "The service cannot reserve a selected output allowance",
        )?;
        if c["family"] == "nano" {
            ensure(
                summary(i)["firstWindow"].as_u64().unwrap()
                    <= service["window"].as_u64().ok_or("Missing context limit")?,
                "The service cannot reserve a selected first turn",
            )?;
        }
    }
    check_binding(dir, &c, &service, &origin, op == "run")?;
    for i in selected {
        if op == "check" {
            out.push(client::check(&origin, &c, &service, i)?);
            continue;
        }
        let path = attempt(dir, i);
        fs::create_dir(&path).map_err(|_| "Existing or unavailable attempt directory")?;
        write_new(path.join("intent.json"), &intent(&c, i))?;
        let mut n = 0;
        let result = client::run(&origin, &c, &service, i, |record| {
            n += 1;
            write_new(path.join(format!("turn-{n}.json")), record)
        })?;
        write_new(path.join("result.json"), &result)?;
        let book = if main_case(i) {
            &mut study
        } else {
            &mut controls
        };
        let summary = collect(dir, &c, i, book)?;
        let stop = !summary["serviceUsd"].is_number()
            || matches!(
                summary["status"].as_str(),
                Some("error" | "timeout" | "unsupported")
            );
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
