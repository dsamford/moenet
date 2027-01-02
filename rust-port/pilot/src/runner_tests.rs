use super::*;

#[test]
fn native_flash_can_use_the_same_remote_stage_limits_as_nano() {
    let mut c = json!({"runId":"run","hardware":"test","conditions":"test","policyId":"a",
        "system":"a","model":"flash","family":"flash","sourceRevision":"0".repeat(40),
        "patchDigest":"clean","routeUsdPerHour":1,"timeoutMs":null});
    for n in [0, 1, 8, 9] {
        c["remoteCount"] = json!(n);
        assert_eq!(config_ok(&c).is_ok(), n <= 8);
    }
}

#[test]
fn controls_cannot_reuse_an_answer_or_mix_sessions() {
    let book = |s: &str, id: &str| json!({"rows":[{"status":"complete","execution":{"diagnostics":{"telemetry":{"session":s,"calls":[{"id":id}]}}}}]});
    let study = book("s", "chatcmpl-4-7");
    assert!(verify_session(&study, &book("s", "chatcmpl-5-7")).is_err());
    assert!(verify_session(&study, &book("other", "chatcmpl-5-8")).is_err());
    verify_session(&study, &book("s", "chatcmpl-5-8")).unwrap();
}
struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn a_saved_turn_recovers_once_without_losing_review_or_changing_price_evidence() {
    let temp = Temp(env::temp_dir().join(format!("moenet-pilot-{}", unique())));
    let dir = &temp.0;
    let all = items().unwrap();
    assert_eq!(init(dir, &all).unwrap()["episodes"], 130);
    assert!(init(dir, &all).is_err());
    let lock = acquire(dir).unwrap();
    assert!(acquire(dir).is_err());
    drop(lock);
    let mut c = read(dir.join("condition.json")).unwrap();
    assert!(config_ok(&c).is_err());
    for k in ["hardware", "system", "policyId", "conditions"] {
        c[k] = json!("test");
    }
    c["sourceRevision"] = json!("a".repeat(40));
    c["routeUsdPerHour"] = json!(2);
    config_ok(&c).unwrap();
    let s = json!({"session":"a".repeat(32)});
    check_binding(dir, &c, &s, "test", true).unwrap();
    assert!(check_binding(dir, &c, &json!({"session":"b".repeat(32)}), "test", true).is_err());
    let row = find(&all, "570695c2a49491b9").unwrap();
    let (mut study, extra) = books(dir, &all, &c).unwrap();
    let path = attempt(dir, row);
    fs::create_dir(&path).unwrap();
    write_new(path.join("intent.json"), &intent(&c, row)).unwrap();
    assert_eq!(
        status(dir, &study, &extra).unwrap()["pending"],
        json!([id(row)])
    );
    let result = json!({"id":id(row),"responses":["750"],"status":"complete","usage":[{"input":48,"visible":1,"reasoning":0,"control":1}],
 "elapsedMs":0.3745267282350427,"serviceUsd":0.01,"diagnostics":{"mode":"rust",
 "telemetry":{"session":"a".repeat(32),"calls":[{"id":"chatcmpl-7-0","turn":1}]}}});
    write_new(path.join("result.json"), &result).unwrap();
    collect(dir, &c, row, &mut study).unwrap();
    assert!(collect(dir, &c, row, &mut study).is_err());
    let (mut saved, _) = books(dir, &all, &c).unwrap();
    let at = saved["rows"]
        .as_array()
        .unwrap()
        .iter()
        .position(|v| id(v) == id(row))
        .unwrap();
    saved["rows"][at]["serviceUsd"] = json!(0.25);
    saved["rows"][at]["handoff"]["accepted"] = json!(true);
    verify(dir, &all, &c, &saved, true).unwrap();
    assert_eq!(
        status(dir, &saved, &extra).unwrap()["main"]["knownUsd"],
        0.25
    );
    saved["rows"][at]["responses"][0] = json!("changed");
    assert!(verify(dir, &all, &c, &saved, true).is_err());
    let mut other = c.clone();
    other["routeUsdPerHour"] = json!(3);
    assert!(books(dir, &all, &other).is_err());
    let fold = choose(dir, &all, "development").unwrap();
    assert_eq!(fold.len(), 65);
    let mut ids = read(dir.join("development.json")).unwrap();
    ids[0] = read(dir.join("validation.json")).unwrap()[0].clone();
    fs::write(dir.join("development.json"), ids.to_string()).unwrap();
    assert!(choose(dir, &all, "development").is_err());
}

// Structure only, as the runner checks it. The bytes show nothing.
fn screenshot(width: u32) -> Vec<u8> {
    let mut out = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
    out.extend(width.to_be_bytes());
    out.extend(1u32.to_be_bytes());
    out.extend([0; 9]);
    out.extend(b"\0\0\0\x01IDAT\0\0\0\0\0\0\0\0\0IEND\0\0\0\0");
    out
}
/// A recorded fold of an invented engine whose every answer is right.
fn recorded(dir: &Path, all: &[Value], name: &str) {
    init(dir, all).unwrap();
    let mut c = read(dir.join("condition.json")).unwrap();
    for k in ["hardware", "system", "policyId", "conditions"] {
        c[k] = json!(name);
    }
    c["sourceRevision"] = json!("a".repeat(40));
    c["routeUsdPerHour"] = json!(2);
    fs::write(dir.join("condition.json"), c.to_string()).unwrap();
    let (mut study, _) = books(dir, all, &c).unwrap();
    for (n, i) in choose(dir, all, "development").unwrap().iter().enumerate() {
        let turns = i["turns"].as_array().unwrap().len();
        let mut text = vec![json!("continued"); turns];
        text[turns - 1] = if i["expected"].is_string() {
            i["expected"].clone()
        } else {
            json!("word ".repeat(i["wordRange"][0].as_u64().unwrap_or(1) as usize))
        };
        let usage = vec![json!({"input":100,"visible":8,"reasoning":1,"control":1}); turns];
        let calls = json!([{"id":format!("chatcmpl-{n}-{n}"),"turn":1}]);
        let result = json!({"id":id(i),"responses":text,"status":"complete","usage":usage,"elapsedMs":1000,"serviceUsd":1,
            "diagnostics":{"mode":"rust","telemetry":{"session":name.repeat(32),"calls":calls}}});
        let path = attempt(dir, i);
        fs::create_dir(&path).unwrap();
        write_new(path.join("intent.json"), &intent(&c, i)).unwrap();
        write_new(path.join("result.json"), &result).unwrap();
        collect(dir, &c, i, &mut study).unwrap();
    }
    for i in choose(dir, all, "development").unwrap() {
        if i["domain"] == "ux" {
            for (shot, width) in [
                ("desktop", 1440),
                ("mobile", 390),
                ("recovery", 9),
                ("success", 9),
            ] {
                let file = dir.join("images").join(id(i)).join(format!("{shot}.png"));
                fs::write(file, screenshot(width)).unwrap();
            }
        }
        if matches!(i["domain"].as_str(), Some("code" | "ux")) {
            let row = study["rows"].as_array_mut().unwrap();
            let row = row.iter_mut().find(|r| id(r) == id(i)).unwrap();
            for o in row["observations"].as_array_mut().unwrap() {
                *o = json!({"passed":true,"evidence":"ran in a closed container"});
            }
            row["observedBlocker"] = json!(false);
        }
    }
    fs::write(dir.join("study.json"), study.to_string()).unwrap();
}
/// A verdict in the shape that the packet asks for.
fn graded(packet: &Value, mark: u64) -> Value {
    let s = &packet["response_format"]["json_schema"]["schema"]["properties"];
    let fill = |group: &str, v: Value| -> Value {
        let names = s[group]["properties"].as_object().unwrap().keys();
        names
            .map(|k| (k.clone(), v.clone()))
            .collect::<serde_json::Map<_, _>>()
            .into()
    };
    json!({"functional":true,"blocker":false,"blockerEvidence":"","uncertain":false,"holistic":mark,"critique":"short",
        "ratings":fill("ratings", json!(mark)),"reasons":fill("reasons", json!("quote")),
        "checks":fill("checks", json!({"met":true,"evidence":"quote"}))})
}

#[test]
fn ai_grading_is_blind_complete_and_leaves_the_study_alone() {
    let temp = Temp(env::temp_dir().join(format!("moenet-grade-{}", unique())));
    let at = |p: &str| temp.0.join(p).to_str().unwrap().to_owned();
    fs::create_dir(&temp.0).unwrap();
    let all = items().unwrap();
    for name in ["x", "y"] {
        recorded(Path::new(&at(name)), &all, name);
    }
    let studies = || ["x", "y"].map(|n| fs::read(Path::new(&at(n)).join("study.json")).unwrap());
    let before = studies();
    let go = |args: &[&str]| {
        let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        execute(&args)
    };
    let (g, m, x, y) = (at("g"), at("mapping.json"), at("x"), at("y"));
    go(&["grade", "new", &g]).unwrap();
    let pack = ["grade", "pack", &g, &m, "development", &x, &y];
    assert!(go(&pack).unwrap_err().contains("aiC"));
    let who = json!({"aiA":{"model":"one","version":"1"},"aiB":{"model":"two","version":"2"},"aiC":{"model":"three","version":"3"}});
    fs::write(Path::new(&g).join("graders.json"), who.to_string()).unwrap();
    let inside = format!("{g}/mapping.json");
    assert!(go(&["grade", "pack", &g, &inside, "development", &x]).is_err());
    assert!(go(&["grade", "pack", &g, &m, "development", &x, &x]).is_err());
    assert!(go(&["grade", "pack", &g, &m, "validation", &x]).is_err());
    let made = go(&pack).unwrap();
    assert!(go(&pack).is_err());

    // Nothing a grader gets leads back to a run or a case.
    let names = |pass: &str| -> Vec<String> {
        let mut v: Vec<_> = fs::read_dir(Path::new(&g).join("packets").join(pass))
            .unwrap()
            .map(|e| {
                let p = e.unwrap().path();
                p.file_stem().unwrap().to_str().unwrap().to_owned()
            })
            .collect();
        v.sort();
        v
    };
    let (a, b) = (names("aiA"), names("aiB"));
    assert_eq!(
        (a.len() as u64, b.len()),
        (made["answers"].as_u64().unwrap(), a.len())
    );
    assert!(a.iter().all(|n| !b.contains(n)));
    let mapping = read(&m).unwrap();
    let case = |pass: &str, name: &str| {
        let list = mapping["answers"].as_array().unwrap();
        let hit = list.iter().find(|r| r["ids"][pass] == name).unwrap();
        (
            hit["run"].as_u64().unwrap(),
            hit["case"].as_str().unwrap().to_owned(),
        )
    };
    let order = |pass: &str, v: &[String]| v.iter().map(|n| case(pass, n)).collect::<Vec<_>>();
    assert_ne!(order("aiA", &a), order("aiB", &b));
    let run_ids = mapping["runs"].as_array().unwrap();
    let mut shown = fs::read_to_string(Path::new(&g).join("frozen.json")).unwrap();
    for (pass, v) in [("aiA", &a), ("aiB", &b)] {
        for n in v {
            let file = Path::new(&g).join(format!("packets/{pass}/{n}.json"));
            shown += &fs::read_to_string(file).unwrap();
        }
    }
    for r in run_ids {
        assert!(!shown.contains(r["runId"].as_str().unwrap()));
        assert!(!shown.contains(r["path"].as_str().unwrap()));
    }
    assert!(all.iter().all(|i| !shown.contains(id(i))));

    // As files, a packet shows the same and no more.
    let look = at("look");
    let page = a.iter().find(|n| {
        let i = find(&all, &case("aiA", n).1).unwrap();
        i["domain"] == "ux"
    });
    go(&["grade", "show", &g, "aiA", page.unwrap(), &look]).unwrap();
    assert!(go(&["grade", "show", &g, "aiA", page.unwrap(), &look]).is_err());
    assert!(go(&["grade", "show", &g, "aiB", page.unwrap(), &at("other")]).is_err());
    let mut files: Vec<_> = fs::read_dir(&look)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    files.sort();
    assert_eq!(files.len(), 8);
    let first = fs::read(Path::new(&look).join(&files[1])).unwrap();
    assert_eq!(
        (files[1].as_str(), first),
        ("picture-1.png", screenshot(1440))
    );
    let captions = fs::read_to_string(Path::new(&look).join("contents.txt")).unwrap();
    assert!(captions.contains("picture-2.png: mobile 390"));

    // One answer of each run splits the passes, the rest agree.
    let split = case("aiA", &a[0]).1;
    let enter = |pass: &str, n: &str, mark: u64, version: &str| {
        let p = read(Path::new(&g).join(format!("packets/{pass}/{n}.json"))).unwrap();
        let file = at("verdict.json");
        let v = json!({"model":p["model"],"version":version,"verdict":graded(&p, mark)});
        fs::write(&file, v.to_string()).unwrap();
        go(&["grade", "enter", &g, pass, n, &file])
    };
    assert!(enter("aiA", &a[0], 3, "9").unwrap_err().contains("version"));
    assert!(go(&["grade", "third", &g, &m])
        .unwrap_err()
        .contains("missing"));
    for n in &a {
        enter("aiA", n, 3, "1").unwrap();
    }
    assert!(enter("aiA", &a[0], 3, "1").unwrap_err().contains("once"));
    for n in &b {
        let mark = if case("aiB", n).1 == split { 2 } else { 3 };
        enter("aiB", n, mark, "2").unwrap();
    }
    assert!(go(&["grade", "finish", &g, &m]).is_err());
    assert_eq!(go(&["grade", "third", &g, &m]).unwrap()["thirdPasses"], 2);
    let open = go(&["grade", "status", &g]).unwrap();
    assert_eq!(open["aiC"]["open"].as_array().unwrap().len(), 2);
    assert!(go(&["grade", "finish", &g, &m]).is_err());
    for n in names("aiC") {
        enter("aiC", &n, 4, "3").unwrap();
    }
    let rubric = Path::new(&g).join("rubric.txt");
    let text = fs::read(&rubric).unwrap();
    fs::write(&rubric, "easier").unwrap();
    assert!(go(&["grade", "finish", &g, &m])
        .unwrap_err()
        .contains("rubric"));
    fs::write(&rubric, text).unwrap();
    go(&["grade", "finish", &g, &m]).unwrap();
    assert!(go(&["grade", "finish", &g, &m])
        .unwrap_err()
        .contains("already"));
    assert_eq!(studies(), before);

    let out = go(&["analyze", &x]).unwrap();
    assert!(out["GRADED_BY_AI_MODELS"]
        .as_str()
        .unwrap()
        .contains("graded by AI models"));
    assert!(out["file"].is_null() && !Path::new(&x).join("analysis.json").exists());
    let report = fs::read_to_string(Path::new(&x).join("ai-analysis-dev1.json")).unwrap();
    assert!(report
        .trim_start_matches(['{', '\n', ' '])
        .starts_with("\"GRADED_BY_AI_MODELS\""));
    let report: Value = serde_json::from_str(&report).unwrap();
    let fold = &report["folds"]["development"];
    assert_eq!(fold["complete"], true);
    assert_eq!(fold["passAgreement"]["all"]["thirdPasses"], 1);
    assert_eq!(fold["score"]["pooled"]["ready"], 65);
    assert_eq!(fold["graders"], who);

    // An AI verdict pasted into a human field stops every command.
    let path = Path::new(&x).join("study.json");
    let mut s = read(&path).unwrap();
    let row = s["rows"].as_array_mut().unwrap().iter_mut();
    let row = row.into_iter().find(|r| r.get("humanA").is_some()).unwrap();
    row["humanA"] = read(Path::new(&g).join(format!("verdicts/aiA/{}.json", a[0]))).unwrap();
    fs::write(&path, s.to_string()).unwrap();
    assert!(go(&["status", &x]).unwrap_err().contains("is for people"));
}

#[test]
fn only_unchanged_complete_answers_carry_over() {
    let temp = Temp(env::temp_dir().join(format!("moenet-carry-{}", unique())));
    fs::create_dir(&temp.0).unwrap();
    let (old, new) = (temp.0.join("old"), temp.0.join("new"));
    let all = items().unwrap();
    recorded(&old, &all, "a");
    // Make it a run of edition 3, whose changed prompts had other hashes.
    let c = read(old.join("condition.json")).unwrap();
    let service = json!({"session":"a".repeat(32),"window":9});
    let binding = json!({"edition":carry::SOURCE,"conditionSha256":hash(&c),"service":service});
    write_new(old.join("binding.json"), &binding).unwrap();
    let incomplete = all
        .iter()
        .find(|i| i["fold"] == "development" && main_case(i) && moenet_pilot::unchanged(i))
        .unwrap();
    let put = |path: PathBuf, v: &Value| fs::write(path, v.to_string()).unwrap();
    for name in ["study.json", "controls.json"] {
        let mut book = read(old.join(name)).unwrap();
        book["edition"] = json!(carry::SOURCE);
        for r in book["rows"].as_array_mut().unwrap() {
            let i = find(&all, id(r)).unwrap();
            if r["status"].is_null() {
                continue;
            }
            r["execution"]["edition"] = json!(carry::SOURCE);
            if !moenet_pilot::unchanged(i) {
                r["execution"]["promptSha256"] = json!("old");
            }
            if id(i) == id(incomplete) {
                let path = attempt(&old, i).join("result.json");
                let mut result = read(&path).unwrap();
                result["status"] = json!("context-full");
                r["status"] = json!("context-full");
                let sum = evidence(&result, &result["diagnostics"]);
                r["execution"]["responseSha256"] = json!(sum);
                put(path, &result);
            }
        }
        put(old.join(name), &book);
    }
    let start = |dir: &Path, change: &dyn Fn(&mut Value)| {
        init(dir, &all).unwrap();
        let mut d = c.clone();
        d["runId"] = read(dir.join("condition.json")).unwrap()["runId"].clone();
        change(&mut d);
        put(dir.join("condition.json"), &d);
        d
    };
    // One other word in the condition, or the same run ID, and nothing moves.
    for (n, key) in ["system", "sourceRevision", "timeoutMs"].iter().enumerate() {
        let dir = temp.0.join(format!("other-{n}"));
        start(&dir, &|d| {
            d[key] = match *key {
                "system" => json!("b"),
                "timeoutMs" => json!(5),
                _ => json!("b".repeat(40)),
            }
        });
        assert!(carry::carry(&old, &dir, &all).is_err(), "{key}");
        assert_eq!(fs::read_dir(dir.join("attempts")).unwrap().count(), 0);
    }
    let same = temp.0.join("same");
    start(&same, &|d| d["runId"] = c["runId"].clone());
    assert!(carry::carry(&old, &same, &all).is_err());

    let d = start(&new, &|_| ());
    let lock = acquire(&old).unwrap();
    assert!(carry::carry(&old, &new, &all).is_err(), "still running");
    drop(lock);
    let before = fs::read(old.join("study.json")).unwrap();
    let out = carry::carry(&old, &new, &all).unwrap();
    let taken = out["carried"].as_array().unwrap();
    let want = all
        .iter()
        .filter(|i| i["fold"] == "development" && main_case(i) && moenet_pilot::unchanged(i))
        .count();
    assert_eq!((want, taken.len()), (20, 19));
    assert!(!taken.contains(&incomplete["id"]));
    assert_eq!(fs::read(old.join("study.json")).unwrap(), before);
    assert!(!old.join("dispatch.lock").exists());
    // A second time there is nothing left to take.
    let again = carry::carry(&old, &new, &all).unwrap();
    assert_eq!(again["carried"], json!([]));
    let (mut study, controls) = books(&new, &all, &d).unwrap();
    assert_eq!(
        status(&new, &study, &controls).unwrap()["main"]["carried"],
        19
    );
    // Reviews and observations of the old run stay there.
    for r in study["rows"].as_array().unwrap() {
        let clean = score::blank(find(&all, id(r)).unwrap());
        assert_eq!(r["observations"], clean["observations"]);
    }
    // A source with another service is refused before anything is written.
    let (other, third) = (temp.0.join("second"), temp.0.join("third"));
    fs::create_dir(&other).unwrap();
    for name in ["study.json", "controls.json", "condition.json"] {
        fs::copy(old.join(name), other.join(name)).unwrap();
    }
    fs::create_dir(other.join("attempts")).unwrap();
    for r in read(old.join("study.json")).unwrap()["rows"]
        .as_array()
        .unwrap()
    {
        if !r["status"].is_null() {
            let to = attempt(&other, r);
            fs::create_dir(&to).unwrap();
            fs::copy(attempt(&old, r).join("result.json"), to.join("result.json")).unwrap();
        }
    }
    let mut wide = binding.clone();
    wide["service"]["window"] = json!(8);
    put(other.join("binding.json"), &wide);
    let no = "The service";
    assert!(carry::carry(&other, &new, &all)
        .unwrap_err()
        .starts_with(no));
    let e = start(&third, &|_| ());
    let mine = json!({"edition":EDITION,"conditionSha256":hash(&e),"service":service});
    put(third.join("binding.json"), &mine);
    assert!(carry::carry(&other, &third, &all)
        .unwrap_err()
        .starts_with(no));
    assert_eq!(fs::read_dir(third.join("attempts")).unwrap().count(), 0);
    // Every command notices a mix that got in another way.
    put(new.join("binding.json"), &wide);
    assert!(books(&new, &all, &d).unwrap_err().starts_with(no));
    fs::remove_file(new.join("binding.json")).unwrap();
    books(&new, &all, &d).unwrap();
    // Another session of the same service may go on, with its own numbers.
    let mut next = service.clone();
    next["session"] = json!("b".repeat(32));
    carry::same_service([&study, &controls], &next).unwrap();
    next["window"] = json!(8);
    assert!(carry::same_service([&study, &controls], &next).is_err());
    let path = attempt(&new, incomplete);
    fs::create_dir(&path).unwrap();
    write_new(path.join("intent.json"), &intent(&d, incomplete)).unwrap();
    let mut result = read(attempt(&old, incomplete).join("result.json")).unwrap();
    result["diagnostics"]["telemetry"]["session"] = json!("b".repeat(32));
    result["diagnostics"]["telemetry"]["calls"][0]["id"] = json!("chatcmpl-0-0");
    write_new(path.join("result.json"), &result).unwrap();
    collect(&new, &d, incomplete, &mut study).unwrap();
    books(&new, &all, &d).unwrap();

    // Any change to the record, the row or the condition is noticed.
    let one = find(&all, taken[0].as_str().unwrap()).unwrap();
    let file = carry::file(&new, one);
    let good = read(&file).unwrap();
    for key in [
        "runId",
        "edition",
        "conditionSha256",
        "resultSha256",
        "service",
        "keys",
    ] {
        let mut bad = good.clone();
        bad[key] = json!("x");
        put(file.clone(), &bad);
        assert!(books(&new, &all, &d).is_err(), "{key}");
    }
    fs::remove_file(&file).unwrap();
    assert!(books(&new, &all, &d).is_err());
    put(file, &good);
    let at = |v: &Value| {
        v["rows"]
            .as_array()
            .unwrap()
            .iter()
            .position(|r| r["id"] == one["id"])
    };
    let n = at(&study).unwrap();
    study["rows"][n]["execution"]
        .as_object_mut()
        .unwrap()
        .remove("carried");
    assert!(verify(&new, &all, &d, &study, true).is_err());
    let whole = side(&new, &all).unwrap();
    let out = compare::compare(&all, &whole, &whole).unwrap();
    assert_eq!(
        (&out["timed"], &out["carried"]["a"]),
        (&json!(19), &json!(19))
    );
}

#[test]
fn another_run_differs_only_in_its_id_and_server_start() {
    let c =
        json!({"runId":"new","model":"m","engine":{"kind":"llama","started":"late","version":"1"}});
    let mut old = c.clone();
    old["runId"] = json!("old");
    old["engine"]["started"] = json!("early");
    let same =
        |old: &Value| hash(old) == carry::as_run(&c, &old["runId"], &old["engine"]["started"]);
    assert!(same(&old));
    for (a, b) in [
        ("version", json!("2")),
        ("kind", json!("openai")),
        ("started", Value::Null),
    ] {
        let mut other = old.clone();
        other["engine"][a] = b;
        assert!(!same(&other), "{a}");
    }
    old["model"] = json!("x");
    assert!(!same(&old));
    // A start cannot be added to an engine that never declared one.
    let native = json!({"runId":"new","model":"m"});
    let claimed = json!({"runId":"old","model":"m","engine":{"started":"early"}});
    assert_ne!(
        hash(&claimed),
        carry::as_run(&native, &json!("old"), &json!("early"))
    );
}
