//! Take over complete answers to unchanged prompts from an edition 3 run under
//! the same condition. The source is only read.
use super::*;

pub const SOURCE: &str =
    "pilot-v3-ff7d862652213434be4d73bd7aeca71d6271680422ebc29c8897ebbe98884351";
const SOURCE_KEYS: &str =
    "pilot-keys-v2-e3a0000edcfd8637594b68118ab43be98440955016abec0ecf2d3b955d7a4745";

/// The condition `c` as the other run had it. Only its ID and, for an engine
/// that declares it, the start of its server may differ.
pub fn as_run(c: &Value, run: &Value, started: &Value) -> String {
    let mut c = c.clone();
    c["runId"] = run.clone();
    if started.is_string() && c["engine"]["started"].is_string() {
        c["engine"]["started"] = started.clone();
    }
    hash(&c)
}
/// What must not change between two starts of a service.
fn lasting(service: &Value) -> Value {
    let mut out = service.clone();
    if let Some(all) = out.as_object_mut() {
        all.remove("session");
    }
    out
}
pub fn file(dir: &Path, i: &Value) -> PathBuf {
    attempt(dir, i).join("carried.json")
}
pub fn stored(dir: &Path, i: &Value) -> R<Value> {
    let path = file(dir, i);
    if path.exists() {
        read(path)
    } else {
        Ok(Value::Null)
    }
}

/// Checks a carried row without its source. A row and its file must agree.
pub fn verify(dir: &Path, c: &Value, i: &Value, row: &Value, result: &Value) -> R<()> {
    let from = &row["execution"]["carried"];
    ensure(
        *from == stored(dir, i)?,
        "A carried answer and its record differ",
    )?;
    if from.is_null() {
        return Ok(());
    }
    ensure(
        moenet_pilot::unchanged(i)
            && row["status"] == "complete"
            && from["edition"] == SOURCE
            && from["keys"] == SOURCE_KEYS
            && from["runId"].is_string()
            && from["runId"] != c["runId"]
            && from["conditionSha256"] == as_run(c, &from["runId"], &from["started"])
            && from["resultSha256"] == hash(result),
        "A carried answer has another prompt, condition or result",
    )
}
/// All answers of a run must come from the same kind of service.
pub fn same_service(books: [&Value; 2], service: &Value) -> R<()> {
    for row in books.iter().flat_map(|b| b["rows"].as_array().unwrap()) {
        let from = &row["execution"]["carried"];
        ensure(
            from.is_null() || from["service"] == lasting(service),
            "The service differs from the one that gave the carried answers",
        )?;
    }
    Ok(())
}
/// How many answers of a book were carried. Times and costs include them.
pub fn count(book: &Value) -> usize {
    let rows = book["rows"].as_array().into_iter().flatten();
    rows.filter(|r| !r["execution"]["carried"].is_null())
        .count()
}
/// The service of the new answers, or else that of the first carried one.
pub fn one_service(dir: &Path, books: [&Value; 2]) -> R<()> {
    let path = dir.join("binding.json");
    let service = if path.exists() {
        read(path)?["service"].clone()
    } else {
        let mut rows = books.iter().flat_map(|b| b["rows"].as_array().unwrap());
        match rows.find(|r| !r["execution"]["carried"].is_null()) {
            Some(r) => r["execution"]["carried"]["service"].clone(),
            None => return Ok(()),
        }
    };
    same_service(books, &service)
}

pub fn carry(source: &Path, dir: &Path, items: &[Value]) -> R<Value> {
    let c = read(dir.join("condition.json"))?;
    config_ok(&c)?;
    let _lock = acquire(dir)?;
    let mut target: [Value; 2] = books(dir, items, &c)?.into();
    ensure(
        !source.join("dispatch.lock").exists(),
        "The source is still running",
    )?;
    let old = read(source.join("condition.json"))?;
    ensure(
        old["runId"] != c["runId"]
            && hash(&old) == as_run(&c, &old["runId"], &old["engine"]["started"]),
        "The conditions differ. Copy condition.json and change only runId and engine.started",
    )?;
    let names = ["study.json", "controls.json"];
    let given = [read(source.join(names[0]))?, read(source.join(names[1]))?];
    for (k, book) in given.iter().enumerate() {
        verify_as(source, items, &old, book, k == 0, SOURCE)?;
    }
    verify_session(&given[0], &given[1])?;
    let binding = read(source.join("binding.json"))?;
    ensure(
        binding["edition"] == SOURCE && binding["conditionSha256"] == hash(&old),
        "The source belongs to another edition or condition",
    )?;
    same_service([&target[0], &target[1]], &binding["service"])?;
    let here = dir.join("binding.json");
    ensure(
        !here.exists() || lasting(&read(here)?["service"]) == lasting(&binding["service"]),
        "The service of the source differs from the one of this run",
    )?;
    let session = &binding["service"]["session"];
    // Everything is read and checked before the first write.
    let (mut plan, mut left) = (vec![], vec![]);
    for (k, rows) in given.iter().enumerate() {
        for row in rows["rows"].as_array().unwrap() {
            if row["status"].is_null() {
                continue;
            }
            let i = find(items, id(row))?;
            let here = target[k]["rows"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| id(r) == id(i) && r["status"].is_null())
                && !attempt(dir, i).exists();
            let why = if !moenet_pilot::unchanged(i) {
                "prompt changed"
            } else if row["status"] != "complete" {
                "not complete"
            } else if !here {
                "already recorded"
            } else {
                ""
            };
            if !why.is_empty() {
                left.push(json!({"id":id(i),"because":why}));
                continue;
            }
            let result = read(attempt(source, i).join("result.json"))?;
            ensure(
                result["diagnostics"]["telemetry"]["session"] == *session,
                "An answer belongs to another service",
            )?;
            let record = json!({"runId":old["runId"],"edition":SOURCE,"keys":SOURCE_KEYS,"started":old["engine"]["started"],
                "conditionSha256":hash(&old),"bindingSha256":hash(&binding),
                "service":lasting(&binding["service"]),"resultSha256":hash(&result)});
            plan.push((k, i, record, result));
        }
    }
    for (name, book) in names.iter().zip(&given) {
        ensure(
            read(source.join(name))? == *book,
            "The source changed while it was read. Nothing was carried",
        )?;
    }
    let mut taken = vec![];
    for (k, i, record, result) in plan {
        let path = attempt(dir, i);
        fs::create_dir(&path).map_err(|_| "Existing or unavailable attempt directory")?;
        write_new(path.join("intent.json"), &intent(&c, i))?;
        write_new(path.join("carried.json"), &record)?;
        write_new(path.join("result.json"), &result)?;
        collect(dir, &c, i, &mut target[k])?;
        taken.push(id(i).to_owned());
    }
    books(dir, items, &c)?;
    Ok(json!({"from":old["runId"],"carried":taken,"left":left}))
}
