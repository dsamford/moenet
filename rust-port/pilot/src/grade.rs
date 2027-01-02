//! Folders for grading by AI models. The grading folder holds the rubric and
//! blind packets and goes to the graders. The mapping stays with the operator.
use super::*;
use score::ai::{self, LABEL, NOTICE, PASSES, RULE};
use std::{
    collections::{hash_map::RandomState, BTreeMap},
    hash::{BuildHasher, Hasher},
};

const HELP: &str = "moenet-pilot grade new FOLDER | pack FOLDER MAPPING development|validation RUN_DIR... | show FOLDER aiA|aiB|aiC ID NEW_DIR | enter FOLDER aiA|aiB|aiC ID VERDICT_FILE | status FOLDER | third FOLDER MAPPING | finish FOLDER MAPPING";
/// Where a run keeps its finished AI grades, one file per fold and round.
pub(super) const SAVED: &str = "ai-grades";

/// The standard library seeds this from the operating system.
pub(super) fn random_id() -> String {
    let words: Vec<_> = (0..4)
        .map(|_| RandomState::new().build_hasher().finish().to_string())
        .collect();
    digest(format!("{words:?}{}", unique()).as_bytes())[..24].to_owned()
}
fn file_hash(path: impl AsRef<Path>) -> R<String> {
    fs::read(path.as_ref())
        .map(|b| digest(&b))
        .map_err(|e| format!("Cannot read {}: {e}", path.as_ref().display()))
}
fn rows(book: &Value) -> BTreeMap<&str, &Value> {
    let all = book["rows"].as_array().unwrap();
    all.iter().map(|r| (id(r), r)).collect()
}
fn packet_file(dir: &Path, pass: &str, name: &str) -> PathBuf {
    dir.join("packets").join(pass).join(format!("{name}.json"))
}
fn verdict_file(dir: &Path, pass: &str, name: &str) -> PathBuf {
    dir.join("verdicts").join(pass).join(format!("{name}.json"))
}
/// IDs end up in paths, so only accept what this program writes.
fn plain_id(name: &str) -> R<()> {
    ensure(
        name.len() == 24 && name.bytes().all(|b| b.is_ascii_hexdigit()),
        "Invalid grading ID",
    )
}

fn new(dir: &Path) -> R<Value> {
    if let Some(parent) = dir.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::create_dir(dir).map_err(|_| "Use a new grading folder")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).map_err(|e| e.to_string())?;
    }
    for kind in ["packets", "verdicts"] {
        for pass in PASSES {
            fs::create_dir_all(dir.join(kind).join(pass)).map_err(|e| e.to_string())?;
        }
    }
    fs::write(dir.join("rubric.txt"), ai::rubric()).map_err(|e| e.to_string())?;
    let one = json!({"model":"","version":""});
    write_new(
        dir.join("graders.json"),
        &json!({"aiA":one,"aiB":one,"aiC":one}),
    )?;
    Ok(
        json!({"rubricSha256":file_hash(dir.join("rubric.txt"))?,"next":"Complete graders.json, then pack"}),
    )
}
fn graders(dir: &Path) -> R<Value> {
    let g = read(dir.join("graders.json"))?;
    let filled = |p: &str, k: &str| g[p][k].as_str().is_some_and(|s| !s.trim().is_empty());
    ensure(
        g.as_object().is_some_and(|o| o.len() == 3)
            && PASSES
                .iter()
                .all(|p| filled(p, "model") && filled(p, "version")),
        "Name model and version of aiA, aiB and aiC in graders.json",
    )?;
    Ok(g)
}
/// What was fixed when the packets were written. Later edits are refused.
fn frozen(dir: &Path) -> R<Value> {
    let f = read(dir.join("frozen.json"))?;
    ensure(
        f["edition"] == EDITION
            && f["rule"] == RULE
            && f["rubricSha256"] == file_hash(dir.join("rubric.txt"))?
            && f["graders"] == graders(dir)?,
        "The rubric, a grader, the rule or the edition changed after packing",
    )?;
    Ok(f)
}

fn saved(run: &Path, fold: &str) -> R<u64> {
    let mut n = 0;
    while run
        .join(SAVED)
        .join(format!("{fold}-{}.json", n + 1))
        .exists()
    {
        n += 1;
    }
    ensure(
        fold != "validation" || n <= 1,
        "Validation was graded more than once",
    )?;
    Ok(n)
}
fn open(path: &Path, items: &[Value]) -> R<(Value, Value)> {
    let c = read(path.join("condition.json"))?;
    let (study, _) = books(path, items, &c)?;
    Ok((c, study))
}
fn packet(run: &Path, item: &Value, row: &Value, dir: &Path, g: &Value, pass: &str) -> R<Value> {
    let text = fs::read_to_string(dir.join("rubric.txt")).map_err(|e| e.to_string())?;
    let model = g[pass]["model"].as_str().unwrap_or_default();
    ai::packet(item, row, &text, model, &run.join("images").join(id(item)))
}

fn pack(items: &[Value], dir: &Path, mapping: &Path, fold: &str, runs: &[String]) -> R<Value> {
    ensure(
        matches!(fold, "development" | "validation") && !runs.is_empty(),
        HELP,
    )?;
    ensure(
        !dir.join("frozen.json").exists() && !mapping.exists(),
        "Already packed. Use a new grading folder and mapping",
    )?;
    let g = graders(dir)?;
    let real = |p: &Path| fs::canonicalize(p).map_err(|e| format!("{}: {e}", p.display()));
    let parent = match mapping.parent() {
        Some(p) if p != Path::new("") => p,
        _ => Path::new("."),
    };
    let root = real(dir)?;
    ensure(
        !real(parent)?.starts_with(&root),
        "Keep the mapping outside the grading folder",
    )?;
    let (mut sources, mut answers) = (vec![], vec![]);
    let (mut run_ids, mut files) = (HashSet::new(), vec![]);
    for run in runs {
        let path = real(Path::new(run))?;
        ensure(
            !path.starts_with(&root),
            "Keep run folders outside the grading folder",
        )?;
        let (c, study) = open(&path, items)?;
        ensure(
            run_ids.insert(c["runId"].to_string()),
            "The same run was given twice",
        )?;
        ensure(
            fold != "validation" || saved(&path, fold)? == 0,
            "This validation run is already graded",
        )?;
        let open = held::waiting(&study);
        ensure(
            fold != "validation" || open.is_empty(),
            &format!("{run}: {}", held::help(&open)),
        )?;
        let all = rows(&study);
        for i in items.iter().filter(|i| main_case(i) && i["fold"] == fold) {
            let row = all[id(i)];
            ensure(
                fold != "validation" || !row["status"].is_null(),
                "Finish the validation run before grading it",
            )?;
            if !ai::gradable(i, row) {
                continue;
            }
            let ids: Value = PASSES
                .iter()
                .map(|p| (p.to_string(), json!(random_id())))
                .collect::<serde_json::Map<_, _>>()
                .into();
            for pass in &PASSES[..2] {
                let p = packet(&path, i, row, dir, &g, pass)
                    .map_err(|e| format!("{run}, {}: {e}", id(i)))?;
                files.push((*pass, ids[*pass].as_str().unwrap().to_owned(), p));
            }
            answers.push(json!({"run":sources.len(),"case":id(i),"caseSha256":ai::case_hash(i),"answerSha256":ai::fingerprint(row),"ids":ids}));
        }
        sources.push(
            json!({"path":path.to_str().ok_or("Unusual characters in a run path")?,"runId":c["runId"]}),
        );
    }
    ensure(!answers.is_empty(), "No completed work without a key")?;
    // Name order is the grading order. It differs per pass and says nothing.
    files.sort_by(|a, b| a.1.cmp(&b.1));
    let mut hashes = json!({"aiA":{},"aiB":{}});
    for (pass, name, p) in &files {
        let path = packet_file(dir, pass, name);
        write_new(&path, p)?;
        hashes[*pass][name] = json!(file_hash(path)?);
    }
    let f = json!({"kind":"ai-grading","edition":EDITION,"rule":RULE,"fold":fold,
        "rubricSha256":file_hash(dir.join("rubric.txt"))?,"graders":g,"packets":hashes});
    write_new(
        mapping,
        &json!({"kind":"ai-mapping","edition":EDITION,"frozenSha256":hash(&f),"runs":sources,"answers":answers}),
    )?;
    write_new(dir.join("frozen.json"), &f)?;
    Ok(
        json!({LABEL:true,"answers":answers.len(),"packets":files.len(),"rubricSha256":f["rubricSha256"]}),
    )
}

fn packets(dir: &Path, f: &Value, pass: &str) -> R<BTreeMap<String, Value>> {
    let source = if pass == "aiC" {
        let path = dir.join("third.json");
        if !path.exists() {
            return Ok(BTreeMap::new());
        }
        let t = read(path)?;
        ensure(
            t["frozenSha256"] == hash(f),
            "third.json belongs to another grading",
        )?;
        t["packets"].clone()
    } else {
        f["packets"][pass].clone()
    };
    let all = source.as_object().ok_or("Missing packet list")?;
    Ok(all.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
}

/// One packet as plain files for a grader that reads files: the rubric, the
/// work, its pictures and the form of the verdict. Nothing else is added.
fn show(dir: &Path, pass: &str, name: &str, out: &Path) -> R<Value> {
    use base64ct::{Base64, Encoding};
    plain_id(name)?;
    ensure(PASSES.contains(&pass), HELP)?;
    let f = frozen(dir)?;
    let sha = packets(dir, &f, pass)?
        .remove(name)
        .ok_or("No such packet in this pass")?;
    let path = packet_file(dir, pass, name);
    ensure(sha == file_hash(&path)?, "The packet changed")?;
    let p = read(path)?;
    fs::create_dir(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let put = |name: &str, data: &[u8]| {
        fs::write(out.join(name), data).map_err(|e| format!("{name}: {e}"))
    };
    let rubric = p["messages"][0]["content"].as_str().ok_or("No rubric")?;
    put("rubric.txt", rubric.as_bytes())?;
    let (mut captions, mut n) = (vec![], 0);
    for part in p["messages"][1]["content"]
        .as_array()
        .ok_or("Empty packet")?
    {
        if let Some(url) = part["image_url"]["url"].as_str() {
            let data = url
                .strip_prefix("data:image/png;base64,")
                .ok_or("Unknown picture")?;
            n += 1;
            put(
                &format!("picture-{n}.png"),
                &Base64::decode_vec(data).map_err(|_| "Damaged picture")?,
            )?;
            continue;
        }
        let text = part["text"].as_str().ok_or("Unknown part")?;
        if captions.is_empty() {
            let work: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
            put("work.json", &serde_json::to_vec_pretty(&work).unwrap())?;
            captions.push("work.json holds the task, the submission and the evidence.".into());
        } else {
            captions.push(format!("picture-{}.png: {text}", n + 1));
        }
    }
    put("contents.txt", (captions.join("\n") + "\n").as_bytes())?;
    let form = &p["response_format"]["json_schema"]["schema"];
    put(
        "verdict-schema.json",
        &serde_json::to_vec_pretty(form).unwrap(),
    )?;
    Ok(json!({"pass":pass,"id":name,"pictures":n,"folder":out}))
}

/// Store one verdict, once. Model and version are what really answered.
fn enter(dir: &Path, pass: &str, name: &str, file: &Path) -> R<Value> {
    plain_id(name)?;
    ensure(PASSES.contains(&pass), HELP)?;
    let f = frozen(dir)?;
    let sha = packets(dir, &f, pass)?
        .remove(name)
        .ok_or("No such packet in this pass")?;
    let path = packet_file(dir, pass, name);
    ensure(sha == file_hash(&path)?, "The packet changed")?;
    let given = read(file)?;
    ensure(
        given["model"] == f["graders"][pass]["model"]
            && given["version"] == f["graders"][pass]["version"],
        "Another model or version answered than the frozen one",
    )?;
    ai::valid(&read(path)?, &given["verdict"])?;
    let out = json!({"kind":"ai-verdict","pass":pass,"id":name,"model":given["model"],"version":given["version"],
        "rubricSha256":f["rubricSha256"],"packetSha256":sha,"verdict":given["verdict"]});
    write_new(verdict_file(dir, pass, name), &out)
        .map_err(|e| format!("{e}. Each answer is graded once per pass"))?;
    Ok(json!({"pass":pass,"id":name,"verdictSha256":hash(&out)}))
}
fn verdict(dir: &Path, f: &Value, sha: &Value, pass: &str, name: &str) -> R<Value> {
    plain_id(name)?;
    let path = packet_file(dir, pass, name);
    let v = read(verdict_file(dir, pass, name))
        .map_err(|e| format!("{pass}: a verdict is missing. {e}"))?;
    ensure(
        v["kind"] == "ai-verdict"
            && v["pass"] == pass
            && v["id"] == name
            && v["rubricSha256"] == f["rubricSha256"]
            && v["model"] == f["graders"][pass]["model"]
            && v["version"] == f["graders"][pass]["version"]
            && v["packetSha256"] == *sha
            && *sha == file_hash(&path)?,
        "A verdict or packet does not belong to this grading",
    )?;
    ai::valid(&read(path)?, &v["verdict"])?;
    Ok(v["verdict"].clone())
}
fn progress(dir: &Path) -> R<Value> {
    let f = frozen(dir)?;
    let mut out =
        json!({LABEL:true,"fold":f["fold"],"thirdPacked":dir.join("third.json").exists()});
    for pass in PASSES {
        let all = packets(dir, &f, pass)?;
        let open: Vec<_> = all
            .keys()
            .filter(|n| !verdict_file(dir, pass, n).exists())
            .collect();
        out[pass] = json!({"packets":all.len(),"graded":all.len()-open.len(),"open":open});
    }
    Ok(out)
}

/// One answer with the verdicts of its passes, found through the mapping.
struct Graded<'a> {
    run: usize,
    item: &'a Value,
    row: Value,
    ids: Value,
    verdicts: [Value; 2],
    sha: String,
}
struct Work<'a> {
    frozen: Value,
    runs: Vec<(PathBuf, Value)>,
    answers: Vec<Graded<'a>>,
}
fn load<'a>(items: &'a [Value], dir: &Path, mapping: &Path) -> R<Work<'a>> {
    let f = frozen(dir)?;
    let m = read(mapping)?;
    ensure(
        m["kind"] == "ai-mapping" && m["frozenSha256"] == hash(&f),
        "The mapping belongs to another grading",
    )?;
    let mut runs = vec![];
    for r in m["runs"].as_array().ok_or("Missing runs")? {
        let path = PathBuf::from(r["path"].as_str().ok_or("Missing run path")?);
        let (c, study) = open(&path, items)?;
        ensure(c["runId"] == r["runId"], "Another run is in this folder")?;
        runs.push((path, c, study));
    }
    let (first, second) = (packets(dir, &f, "aiA")?, packets(dir, &f, "aiB")?);
    let mut answers = vec![];
    for a in m["answers"].as_array().ok_or("Missing answers")? {
        let run = a["run"].as_u64().ok_or("Invalid mapping")? as usize;
        let item = find(items, a["case"].as_str().ok_or("Invalid mapping")?)?;
        let study = &runs.get(run).ok_or("Invalid mapping")?.2;
        let row = (*rows(study).get(id(item)).ok_or("Missing row")?).clone();
        let sha = ai::fingerprint(&row);
        ensure(
            a["answerSha256"] == sha && a["caseSha256"] == ai::case_hash(item),
            "A case, an answer or its observations changed after packing",
        )?;
        let of = |pass: &str, all: &BTreeMap<String, Value>| {
            let name = a["ids"][pass].as_str().ok_or("Invalid mapping")?;
            verdict(dir, &f, all.get(name).ok_or("Unknown packet")?, pass, name)
        };
        let verdicts = [of("aiA", &first)?, of("aiB", &second)?];
        answers.push(Graded {
            run,
            item,
            row,
            ids: a["ids"].clone(),
            verdicts,
            sha,
        });
    }
    ensure(
        answers.len() == first.len() && first.len() == second.len(),
        "The mapping is incomplete",
    )?;
    Ok(Work {
        frozen: f,
        runs: runs.into_iter().map(|r| (r.0, r.1)).collect(),
        answers,
    })
}
fn split(a: &Graded) -> R<Vec<String>> {
    ai::disagreements(a.item, &a.row, &a.verdicts[0], &a.verdicts[1])
}

/// Write blind packets for the answers on which the two passes disagree.
fn third(items: &[Value], dir: &Path, mapping: &Path) -> R<Value> {
    ensure(
        !dir.join("third.json").exists(),
        "The third pass is already packed",
    )?;
    let work = load(items, dir, mapping)?;
    let mut files = vec![];
    for a in &work.answers {
        if split(a)?.is_empty() {
            continue;
        }
        let name = a.ids["aiC"].as_str().ok_or("Invalid mapping")?;
        plain_id(name)?;
        let run = &work.runs[a.run].0;
        let p = packet(run, a.item, &a.row, dir, &work.frozen["graders"], "aiC")?;
        files.push((name.to_owned(), p));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut hashes = json!({});
    for (name, p) in &files {
        let path = packet_file(dir, "aiC", name);
        write_new(&path, p)?;
        hashes[name] = json!(file_hash(path)?);
    }
    write_new(
        dir.join("third.json"),
        &json!({"frozenSha256":hash(&work.frozen),"packets":hashes}),
    )?;
    Ok(json!({LABEL:true,"answers":work.answers.len(),"thirdPasses":files.len()}))
}

/// Hand every run its own grades. No study field changes.
fn finish(items: &[Value], dir: &Path, mapping: &Path) -> R<Value> {
    ensure(
        dir.join("third.json").exists(),
        "Pack the third pass first, even if it is empty",
    )?;
    let work = load(items, dir, mapping)?;
    let f = &work.frozen;
    let mut books = vec![vec![]; work.runs.len()];
    let extra = packets(dir, f, "aiC")?;
    for a in &work.answers {
        let reasons = split(a)?;
        let c = if reasons.is_empty() {
            Value::Null
        } else {
            let name = a.ids["aiC"].as_str().ok_or("Invalid mapping")?;
            let sha = extra.get(name).ok_or("A third packet is missing")?;
            verdict(dir, f, sha, "aiC", name)?
        };
        books[a.run].push(
            json!({"id":id(a.item),"caseSha256":ai::case_hash(a.item),"answerSha256":a.sha,"gradingIds":a.ids,"thirdBecause":reasons,
            "aiA":a.verdicts[0],"aiB":a.verdicts[1],"aiC":c}),
        );
    }
    let fold = f["fold"].as_str().ok_or("Missing fold")?;
    let mut files = vec![];
    for ((path, c), rows) in work.runs.iter().zip(books) {
        let lock = acquire(path)?;
        let round = saved(path, fold)? + 1;
        ensure(
            fold != "validation" || round == 1,
            "This validation run is already graded",
        )?;
        for n in 1..round {
            let old = read(path.join(SAVED).join(format!("{fold}-{n}.json")))?;
            ensure(
                old["gradingSha256"] != hash(f),
                "This grading was already finished",
            )?;
        }
        let value = json!({"kind":"ai-grades","edition":EDITION,"rule":RULE,"runId":c["runId"],"fold":fold,"round":round,
            "gradingSha256":hash(f),"rubricSha256":f["rubricSha256"],"graders":f["graders"],"rows":rows});
        files.push((path, round, value, lock));
    }
    let mut out = vec![];
    for (path, round, value, _lock) in &files {
        fs::create_dir_all(path.join(SAVED)).map_err(|e| e.to_string())?;
        let name = format!("{SAVED}/{fold}-{round}.json");
        write_new(path.join(&name), value)?;
        out.push(json!({"runId":value["runId"],"file":name,"answers":value["rows"].as_array().unwrap().len()}));
    }
    Ok(json!({LABEL:true,"runs":out}))
}

/// The newest round of each fold. Once people fill their fields, the human
/// analysis is written beside it, unchanged and under its usual name.
pub(super) fn analyze(dir: &Path, items: &[Value], study: &Value, c: &Value) -> R<Value> {
    let (mut grades, mut name) = (vec![], "ai-analysis".to_owned());
    for fold in ["development", "validation"] {
        let n = saved(dir, fold)?;
        if n > 0 {
            grades.push(read(dir.join(SAVED).join(format!("{fold}-{n}.json")))?);
            name += &format!("-{}{n}", &fold[..3]);
        }
    }
    ensure(!grades.is_empty(), "No finished AI grades")?;
    let report = ai::analyze(items, study, c, &grades)?;
    let people = if ai::human(study) {
        Some(score::analyze(items, study)?)
    } else {
        None
    };
    name += ".json";
    let mut out = json!({LABEL:NOTICE,"aiFile":name,"aiSha256":hash(&report),"file":null,"sha256":null,"carried":carry::count(study)});
    if let Some(people) = people {
        let path = dir.join("analysis.json");
        // A later round of AI grades leaves an equal human analysis alone.
        if !path.exists() || read(&path)? != people {
            write_new(path, &people)?;
        }
        out["file"] = json!("analysis.json");
        out["sha256"] = json!(hash(&people));
    }
    write_new(dir.join(&name), &report)?;
    Ok(out)
}

pub(super) fn execute(args: &[String]) -> R<Value> {
    let dir = Path::new(args.get(1).ok_or(HELP)?);
    let rest: Vec<&str> = args[2..].iter().map(String::as_str).collect();
    match (args[0].as_str(), rest.as_slice()) {
        ("new", []) => new(dir),
        ("pack", [mapping, fold, _, ..]) => {
            pack(&items()?, dir, Path::new(mapping), fold, &args[4..])
        }
        ("show", [pass, name, out]) => show(dir, pass, name, Path::new(out)),
        ("enter", [pass, name, file]) => enter(dir, pass, name, Path::new(file)),
        ("status", []) => progress(dir),
        ("third", [mapping]) => third(&items()?, dir, Path::new(mapping)),
        ("finish", [mapping]) => finish(&items()?, dir, Path::new(mapping)),
        _ => Err(HELP.into()),
    }
}
