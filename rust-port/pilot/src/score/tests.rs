use super::*;

#[test]
fn ux_packets_include_every_required_screen_and_check_widths() {
    use base64ct::{Base64, Encoding};
    use std::fs;
    // Valid one-row test images with the two requested viewport widths.
    let wide="iVBORw0KGgoAAAANSUhEUgAABaAAAAABCAYAAAAo2AkkAAAAAXNSR0IArs4c6QAAAARnQU1BAACxjwv8YQUAAAAJcEhZcwAADsMAAA7DAcdvqGQAAAAcSURBVFhH7cExAQAAAMKg9U9tCj+gAAAAAADgYBaBAAHo6nV8AAAAAElFTkSuQmCC";
    let narrow="iVBORw0KGgoAAAANSUhEUgAAAYYAAAABCAYAAADaQgkxAAAAAXNSR0IArs4c6QAAAARnQU1BAACxjwv8YQUAAAAJcEhZcwAADsMAAA7DAcdvqGQAAAAVSURBVDhPY2AYBaNgFIyCUTAKkAAABhkAAQPBM+EAAAAASUVORK5CYII=";
    let dir = std::env::temp_dir().join(format!("pilot-screens-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let ux = item("ux");
    let r = complete(ux);
    assert!(judge(ux, &r, "frozen", &dir).is_err());
    for name in ["desktop", "mobile", "recovery", "success"] {
        fs::write(
            dir.join(format!("{name}.png")),
            Base64::decode_vec(wide).unwrap(),
        )
        .unwrap();
    }
    assert!(judge(ux, &r, "frozen", &dir).is_err());
    fs::write(dir.join("mobile.png"), Base64::decode_vec(narrow).unwrap()).unwrap();
    let packet = judge(ux, &r, "frozen", &dir).unwrap();
    assert_eq!(
        packet["messages"][1]["content"].as_array().unwrap().len(),
        9
    );
    assert_eq!(
        packet["messages"][1]["content"][4]["image_url"]["url"],
        format!("data:image/png;base64,{narrow}")
    );
    fs::write(dir.join("mobile.png"), b"bogus").unwrap();
    assert!(judge(ux, &r, "frozen", &dir).is_err());
    for name in ["desktop", "mobile", "recovery", "success"] {
        fs::remove_file(dir.join(format!("{name}.png"))).unwrap();
    }
    fs::remove_dir(dir).unwrap();
}
use std::{path::Path, sync::OnceLock};
fn bank() -> &'static [Value] {
    static FIXTURES: OnceLock<Vec<Value>> = OnceLock::new();
    FIXTURES.get_or_init(|| crate::items().unwrap())
}
fn item(domain: &str) -> &'static Value {
    bank().iter().find(|x| x["domain"] == domain).unwrap()
}
// Fictional judgments and prices only. No engine or judge is contacted.
fn complete(item: &Value) -> Value {
    let mut row = blank(item);
    row["status"] = json!("complete");
    row["serviceUsd"] = json!(1.0);
    row["elapsedMs"] = json!(100);
    let turns = item["turns"].as_array().unwrap().len();
    row["usage"] = json!(vec![
        json!({"input":item["nanoInput"].as_u64().unwrap_or(100),"visible":8,"reasoning":1,"control":1});
        turns
    ]);
    let mut text = vec![json!("continued"); turns];
    text[turns - 1] = if item["expected"].is_string() {
        item["expected"].clone()
    } else {
        json!("word ".repeat(item["wordRange"][0].as_u64().unwrap_or(1) as usize))
    };
    row["responses"] = json!(text);
    if item["parent"].is_null() {
        row["handoff"] = json!({"accepted":true,"finalAccepted":true,"reviewSeconds":20,"repairSeconds":0,"extraUsd":0});
    }
    if item["expected"].is_null() {
        row["observedBlocker"] = json!(false);
        for seen in row["observations"].as_array_mut().unwrap() {
            *seen = json!({"passed":true,"evidence":"observed in the trial"});
        }
        let mut review = json!({"functional":true,"blocker":false,"uncertain":false,"holistic":4,
            "critique":"verified under test","ratings":{},"reasons":{}});
        for &axis in axes(item) {
            review["ratings"][axis] = json!(4);
            review["reasons"][axis] = json!("verified example");
        }
        for k in ["frontier", "humanA", "humanB"] {
            row[k] = review.clone();
        }
    }
    row
}
fn study() -> Value {
    json!({"edition":crate::EDITION,"system":"example","policyId":"frozen","judgeModel":"judge-v1","hourlyUsd":36,
        "rubric":"handoff-v1","rows":bank().iter().take(130).map(complete).collect::<Vec<_>>()})
}

#[test]
fn all_130_cases_and_12_controls_are_accounted_separately() {
    let mut s = study();
    let report = analyze(bank(), &s).unwrap();
    assert_eq!(report["score"]["pooled"]["premium"], 130);
    assert_eq!(report["score"]["basketReadyUsd"], 1.0);
    assert_eq!(report["economics"]["byUser"], 1.0);
    assert_eq!(
        report["economics"]["biasBootstrap"]["ci95"],
        json!([0., 0.])
    );
    assert_eq!(report["economics"]["biasBootstrap"]["clusters"], 70);
    assert_eq!(
        report["score"]["contrasts"]["revision"]["switchAndHold"],
        10
    );
    assert!(
        (report["economics"]["assisted"][1]["totalUsd"]
            .as_f64()
            .unwrap()
            - 156.)
            .abs()
            < 1e-8
    );
    let mut controls = json!({"edition":crate::EDITION,"rows":bank().iter().skip(130).map(complete).collect::<Vec<_>>()});
    let result = lengths(bank(), &s, &controls).unwrap();
    assert_eq!(result["extraUsd"], 12.0);
    assert_eq!(result["pairs"].as_array().unwrap().len(), 6);
    for pair in result["pairs"].as_array().unwrap() {
        for run in pair["runs"].as_array().unwrap() {
            assert_eq!(run["commonTotal"], run["commonCorrect"]);
            assert_eq!(run["ready"], true);
        }
    }
    controls["rows"][1]["responses"][0] = json!("00000:x|00000:x|invalid");
    let result = lengths(bank(), &s, &controls).unwrap();
    let run = &result["pairs"][0]["runs"][1];
    assert_eq!(run["register"]["duplicateIds"], 1);
    assert_eq!(run["register"]["unexpectedIds"], 1);
    assert_eq!(run["ready"], false);
    controls["rows"][1]["serviceUsd"] = Value::Null;
    assert!(lengths(bank(), &s, &controls).is_err());
    s["rows"][0]["serviceUsd"] = Value::Null;
    assert!(analyze(bank(), &s).is_err());
}

#[test]
fn failed_calls_cost_money_and_exclusions_withhold_basket_prices() {
    let mut s = study();
    let r = &mut s["rows"][0];
    r["status"] = json!("context-full");
    r["serviceUsd"] = json!(11);
    r["handoff"] = json!({"accepted":false,"finalAccepted":false,"reviewSeconds":0,"repairSeconds":0,"extraUsd":0});
    let a = analyze(bank(), &s).unwrap();
    assert_eq!(a["score"]["pooled"]["ready"], 129);
    assert_eq!(a["score"]["pooled"]["perReadyUsd"], 140. / 129.);
    assert!((a["score"]["basketReadyUsd"].as_f64().unwrap() - (6. + 20. / 9.) / 7.).abs() < 1e-10);
    let r = &mut s["rows"][0];
    r["status"] = json!("unsupported");
    assert!(analyze(bank(), &s).is_err());
    reset_exclusion(&mut s["rows"][0]);
    let a = analyze(bank(), &s).unwrap();
    assert!(a["score"]["basketReadyUsd"].is_null());
    assert!(a["economics"]["byUser"].is_null());
    assert!(a["economics"]["biasBootstrap"].is_null());
}
fn reset_exclusion(r: &mut Value) {
    r["elapsedMs"] = json!(0);
    r["serviceUsd"] = json!(0);
    r["usage"] = json!([]);
    r["responses"] = json!([]);
}

#[test]
fn functional_code_with_poor_architecture_needs_edits() {
    let item = item("code");
    let mut r = complete(item);
    let axis = "architecture";
    r["humanA"]["ratings"][axis] = json!(2);
    assert!(inspect(item, &r, false).is_err());
    r["adjudicated"] = r["humanA"].clone();
    r["handoff"]["accepted"] = json!(false);
    assert!(inspect(item, &r, false).is_err());
    r["handoff"]["repairSeconds"] = json!(100);
    let scored = inspect(item, &r, false).unwrap();
    assert!(scored.grade.functional && !scored.grade.ready && !scored.grade.premium);
    let stats = report::reviews(&[&scored]);
    assert_eq!(stats["frontier"]["fp"], 1);
    assert_eq!(stats["repairByGrade"]["needsEdit"]["meanSeconds"], 100.);
    let e = report::economics(&[&scored], 30.);
    assert_eq!(e["byFunctional"], 1.);
    assert!(e["byPanel"].is_null() && e["byUser"].is_null());
    assert_eq!(e["biasBootstrap"]["zeroYieldDraws"], 2000);
    r["observations"][0]["passed"] = json!(false);
    assert!(!inspect(item, &r, false).unwrap().grade.functional);
    r["observedBlocker"] = json!(true);
    assert!(inspect(item, &r, false).is_err());
}

#[test]
fn facts_the_context_and_word_count() {
    assert!(exact(
        &json!({"domain":"facts","expected":"Some words"}),
        "SOME\n words "
    )
    .unwrap());
    // One key. A second accepted answer would hide an unclear question.
    let two = json!({"domain":"facts","expected":"some words","alternatives":["other words"]});
    assert!(!exact(&two, "other words").unwrap());
    // A question with a short answer may think for as long as the context lasts.
    let short = item("facts");
    let mut r = complete(short);
    r["usage"][0] = json!({"input":48,"visible":1,"reasoning":1_048_526,"control":1});
    assert!(inspect(short, &r, false).unwrap().grade.ready);
    r["usage"][0]["control"] = json!(2);
    assert!(inspect(short, &r, false).is_err());
    for (status, ok) in [("context-full", true), ("truncated", false)] {
        let mut r = complete(short);
        r["status"] = json!(status);
        r["handoff"]["accepted"] = json!(false);
        r["handoff"]["finalAccepted"] = json!(false);
        assert_eq!(inspect(short, &r, false).is_ok(), ok);
        assert_eq!(direct(short, &r), Some(false));
    }
    let essay = item("writing");
    let mut r = complete(essay);
    r["observations"][0]["passed"] = Value::Null;
    assert!(inspect(essay, &r, false).is_err());
    r["observations"][0]["passed"] = json!(true);
    r["responses"][0] = json!("word ".repeat(essay["wordRange"][1].as_u64().unwrap() as usize + 1));
    assert!(!inspect(essay, &r, false).unwrap().grade.functional);
}

#[test]
fn judge_blinds_model_and_prior_votes_and_requires_all_observations() {
    let item = item("code");
    let mut r = complete(item);
    r["humanA"]["critique"] = json!("secret panel vote");
    r["execution"] = json!({"system":"secret candidate"});
    let packet = judge(item, &r, "frozen", Path::new(".")).unwrap();
    let body = packet.to_string();
    assert!(!body.contains("secret") && !body.contains("serviceUsd"));
    let schema = &packet["response_format"]["json_schema"]["schema"];
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(
        schema["properties"]["ratings"]["properties"]["architecture"]["maximum"],
        4
    );
    r["observations"][0]["evidence"] = json!("");
    assert!(judge(item, &r, "frozen", Path::new(".")).is_err());
}

// Every branch of the human path: disagreements, adjudication, failures,
// exclusions, measured repairs and a wrong direct answer.
fn mixed(exclude: bool) -> Value {
    let mut s = study();
    let items = bank().iter().filter(|i| i["parent"].is_null());
    for (n, (item, r)) in items
        .zip(s["rows"].as_array_mut().unwrap().iter_mut())
        .enumerate()
    {
        r["serviceUsd"] = json!(0.25 + n as f64 / 7.);
        r["elapsedMs"] = json!(1000. + n as f64 * 3.3);
        let rejected = json!({"accepted":false,"finalAccepted":n%2==0,"reviewSeconds":30+n,"repairSeconds":5*n+1,"extraUsd":0.5});
        if n % 11 == 3 {
            r["status"] = json!("context-full");
            r["handoff"] = rejected.clone();
        } else if exclude && n % 29 == 5 {
            r["status"] = json!("unsupported");
            reset_exclusion(r);
            r["handoff"] = json!({"accepted":false,"finalAccepted":false,"reviewSeconds":0,"repairSeconds":0,"extraUsd":0});
        } else if item["expected"].is_string() && n % 5 == 0 {
            let last = r["responses"].as_array().unwrap().len() - 1;
            r["responses"][last] = json!("wrong");
            r["handoff"] = rejected.clone();
        } else if item["expected"].is_null() {
            let list = axes(item);
            for (k, name) in ["humanA", "humanB", "frontier"].iter().enumerate() {
                let mark = 2 + (n + k * (n % 3)) % 3;
                r[*name]["ratings"][list[n % 4]] = json!(mark);
                r[*name]["holistic"] = json!((n + k) % 5);
                r[*name]["blocker"] = json!(n % 9 == k);
            }
            r["observations"][0]["passed"] = json!(n % 8 != 1);
            r["adjudicated"] = r[if n % 2 == 0 { "humanA" } else { "humanB" }].clone();
            r["handoff"] = rejected;
        }
    }
    s
}
// Take out what the second key version added to a report, and nothing else.
fn before_keys(mut v: Value) -> Value {
    assert_eq!(v["keys"], crate::KEYS);
    assert_eq!(v["scope"], crate::SCOPE);
    for k in ["keys", "scope"] {
        v.as_object_mut().unwrap().remove(k);
    }
    for row in v["outputs"].as_array_mut().unwrap() {
        row.as_object_mut().unwrap().remove("evidenceParts");
    }
    for part in ["ledger", "score"] {
        let edition = v[part]["edition"].as_str().unwrap();
        v[part]["edition"] = edition.replace(&format!(",\"{}\"", crate::KEYS), "").into();
    }
    v
}
// Apart from the edition, `context-full` for `truncated` and `byShape` for
// `byFinalCap`, these reports equalled those of cdd5ec55. The first three digests
// changed with the cases and keys of edition 4. With the data of edition 3 this
// code still gives the old ones.
#[test]
fn the_human_path_is_unchanged() {
    let digest = |v: &Value| crate::digest(v.to_string().as_bytes());
    let item = item("code");
    for (value, before) in [
        (
            before_keys(analyze(bank(), &mixed(false)).unwrap()),
            "0dafedae2fd5a67b236fc92d11fba3909f32f952ccc3984aca7adad2a7180ef5",
        ),
        (
            before_keys(analyze(bank(), &mixed(true)).unwrap()),
            "f704e4c33ac6cd6717af2bf1733d7bf5cb70c3e42b1aa35a9dd4bb67c121329c",
        ),
        (
            before_keys(analyze(bank(), &study()).unwrap()),
            "e9a3a01243a5db5b262f0273081d78257603cf9f9ddbf6919d08249cf98c6c7c",
        ),
        (
            judge(item, &complete(item), "frozen", Path::new(".")).unwrap(),
            "af7e03256664ae27933c6bda183b3fd338abd90ffd4243d6e03f363d9fe16ed0",
        ),
    ] {
        assert_eq!(digest(&value), before);
    }
}

fn ai_verdict(item: &Value, mark: u64) -> Value {
    let checks: serde_json::Map<_, _> = (1..=item["checks"].as_array().unwrap().len())
        .map(|n| {
            (
                format!("check{n}"),
                json!({"met":true,"evidence":"a quoted line"}),
            )
        })
        .collect();
    let mut v = json!({"functional":true,"blocker":false,"blockerEvidence":"","uncertain":false,"holistic":mark,
        "critique":"graded by a model","ratings":{},"reasons":{},"checks":checks});
    for &axis in axes(item) {
        v["ratings"][axis] = json!(mark);
        v["reasons"][axis] = json!("a quoted passage");
    }
    v
}
// A run nobody reviewed: no human field, no handoff, and observations only
// where a program or page was tested.
fn unreviewed() -> Value {
    let mut s = study();
    s["hourlyUsd"] = Value::Null;
    for (item, r) in bank().iter().zip(s["rows"].as_array_mut().unwrap()) {
        let clean = blank(item);
        for k in ["humanA", "humanB", "frontier", "adjudicated", "handoff"] {
            if !clean[k].is_null() {
                r[k] = clean[k].clone();
            }
        }
        if matches!(item["domain"].as_str(), Some("revision" | "writing")) {
            r["observations"] = clean["observations"].clone();
            r["observedBlocker"] = Value::Null;
        }
    }
    s
}
fn ai_grades(s: &Value, fold: &str, change: impl Fn(&Value) -> Option<[Value; 3]>) -> Value {
    let rows: Vec<_> = bank()
        .iter()
        .zip(s["rows"].as_array().unwrap())
        .filter(|(i, r)| i["fold"] == fold && ai::gradable(i, r))
        .map(|(i, r)| {
            let [a, b, c] = change(i).unwrap_or([ai_verdict(i, 3), ai_verdict(i, 3), Value::Null]);
            json!({"id":i["id"],"caseSha256":ai::case_hash(i),"answerSha256":ai::fingerprint(r),"aiA":a,"aiB":b,"aiC":c})
        })
        .collect();
    json!({"kind":"ai-grades","edition":crate::EDITION,"rule":ai::RULE,"runId":"r","fold":fold,"round":1,
        "rubricSha256":"x","graders":{"aiA":{"model":"m","version":"1"}},"rows":rows})
}
fn route() -> Value {
    json!({"runId":"r","system":"blind","policyId":"p","routeUsdPerHour":1,
        "prices":{"own":{"usdPerHour":36,"source":"meter","date":"2027-01-01"}}})
}

#[test]
fn ai_grades_have_their_own_report_and_never_an_acceptance() {
    let s = unreviewed();
    assert!(!ai::human(&s));
    assert!(analyze(bank(), &s).is_err());
    let grades = ["development", "validation"].map(|f| ai_grades(&s, f, |_| None));
    let out = ai::analyze(bank(), &s, &route(), &grades).unwrap();
    assert!(out.to_string().starts_with(
        "{\"GRADED_BY_AI_MODELS\":\"These results were graded by AI models. No person"
    ));
    for part in [
        &out["folds"]["development"],
        &out["folds"]["validation"],
        &out["bothFolds"],
    ] {
        assert_eq!(part["complete"], true);
        assert_eq!(part["GRADED_BY_AI_MODELS"], true);
        assert_eq!(part["score"]["GRADED_BY_AI_MODELS"], true);
        for k in [
            "accepted",
            "basketAcceptedUsd",
            "finallyAccepted",
            "basketRepairedUsd",
        ] {
            assert_eq!(part["recipient"].get(k), Some(&Value::Null), "{k}");
        }
        assert_eq!(part["recipient"]["measured"], 0);
        assert_eq!(part["passAgreement"]["all"]["sameReadyRate"], 1.);
        assert_eq!(part["passAgreement"]["all"]["below85Percent"], false);
        assert_eq!(part["prices"]["route"]["basketReadyUsd"], 1.);
        assert!((part["prices"]["own"]["basketReadyUsd"].as_f64().unwrap() - 0.001).abs() < 1e-9);
        assert!(part["prices"].get("rental").is_none());
    }
    let all = &out["bothFolds"];
    assert_eq!(all["score"]["pooled"]["ready"], 130);
    assert_eq!(
        all["score"]["pooled"]["premium"],
        all["scoredByKey"]["cases"]
    );
    assert_eq!(
        all["gradedByAi"]["cases"].as_u64().unwrap()
            + all["scoredByKey"]["cases"].as_u64().unwrap(),
        130
    );
    let text = out.to_string();
    for word in ["human", "frontier", "byUser", "byPanel", "assisted"] {
        assert!(!text.contains(word), "{word}");
    }
    // Another rubric in one fold: no common figure.
    let mut other = grades.clone();
    other[1]["rubricSha256"] = json!("y");
    let out = ai::analyze(bank(), &s, &route(), &other).unwrap();
    assert!(out["bothFolds"].is_null());
    // Changed answers, grades from another run and repeated folds are refused.
    let mut changed = s.clone();
    let at = bank().iter().position(|i| i["domain"] == "code").unwrap();
    changed["rows"][at]["responses"][0] = json!("other");
    assert!(ai::analyze(bank(), &changed, &route(), &grades).is_err());
    let mut wrong = grades.clone();
    wrong[0]["runId"] = json!("q");
    assert!(ai::analyze(bank(), &s, &route(), &wrong).is_err());
    wrong[0] = grades[1].clone();
    assert!(ai::analyze(bank(), &s, &route(), &wrong).is_err());
    // A missing grade leaves the scores empty and names the case.
    let mut part = grades[0].clone();
    let gone = part["rows"].as_array_mut().unwrap().pop().unwrap();
    let out = ai::analyze(bank(), &s, &route(), &[part]).unwrap();
    let fold = &out["folds"]["development"];
    assert_eq!(fold["missing"], json!([gone["id"]]));
    assert!(fold["score"].is_null() && fold["prices"].is_null());
}

#[test]
fn measured_handoffs_are_the_only_source_of_accepted_prices() {
    let mut s = unreviewed();
    s["hourlyUsd"] = json!(36);
    for r in s["rows"].as_array_mut().unwrap() {
        r["handoff"] = json!({"accepted":true,"finalAccepted":true,"reviewSeconds":100,"repairSeconds":0,"extraUsd":0});
    }
    let g = [ai_grades(&s, "development", |_| None)];
    let out = ai::analyze(bank(), &s, &route(), &g).unwrap();
    let r = &out["folds"]["development"]["recipient"];
    assert_eq!((&r["measured"], &r["accepted"]), (&json!(65), &json!(65)));
    assert_eq!(r["basketAcceptedUsd"], 1.);
    assert!((r["basketRepairedUsd"].as_f64().unwrap() - 2.).abs() < 1e-9);
    // One unmeasured case is enough to withhold them.
    let at = bank().iter().position(|i| i["fold"] == "development");
    s["rows"][at.unwrap()]["handoff"]["reviewSeconds"] = Value::Null;
    let out = ai::analyze(bank(), &s, &route(), &g).unwrap();
    let r = &out["folds"]["development"]["recipient"];
    assert_eq!(r["measured"], 64);
    assert!(r["accepted"].is_null() && r["basketAcceptedUsd"].is_null());
}

#[test]
fn two_passes_decide_or_a_third_does() {
    let item = item("code");
    let row = complete(item);
    let (three, four) = (ai_verdict(item, 3), ai_verdict(item, 4));
    let why = |a: &Value, b: &Value| ai::disagreements(item, &row, a, b).unwrap();
    assert!(why(&three, &four).is_empty());
    let mut low = four.clone();
    low["ratings"]["tests"] = json!(2);
    assert_eq!(why(&low, &three), ["ready"]);
    assert_eq!(why(&low, &four), ["ready", "tests"]);
    let mut blocked = three.clone();
    blocked["blocker"] = json!(true);
    assert!(ai::disagreements(item, &row, &blocked, &three).is_err());
    blocked["blockerEvidence"] = json!("line 4 mutates the input");
    assert_eq!(why(&blocked, &three), ["blocker", "ready"]);
    let mut unsure = three.clone();
    unsure["uncertain"] = json!(true);
    assert_eq!(why(&three, &unsure), ["uncertain"]);

    let s = unreviewed();
    let run = |third: Value| {
        let passes = [low.clone(), four.clone(), third];
        let g = ai_grades(&s, "development", |i| {
            (i["id"] == item["id"]).then(|| passes.clone())
        });
        assert_eq!(item["fold"], "development");
        ai::analyze(bank(), &s, &route(), &[g]).map(|v| v["folds"]["development"].clone())
    };
    assert!(run(Value::Null).unwrap_err().contains("third pass"));
    for (third, ready, mark) in [(three.clone(), true, 3), (low.clone(), false, 2)] {
        let out = run(third).unwrap();
        let cases = out["byCase"].as_array().unwrap();
        let case = cases.iter().find(|c| c["id"] == item["id"]).unwrap();
        assert_eq!(case["ready"], ready);
        assert_eq!(case["ratings"]["tests"], mark);
        assert_eq!(case["aiA"]["ready"], false);
        assert_eq!(case["aiB"]["ready"], true);
        let a = &out["passAgreement"];
        assert_eq!(a["all"]["thirdPasses"], 1);
        assert_eq!(a["code"]["ratingsTwoOrMoreApart"], 1);
        assert_eq!(a["code"]["below85Percent"], true);
        assert_eq!(a["writing"]["below85Percent"], false);
    }
}

#[test]
fn the_majority_of_three_decides_ready_after_a_doubt() {
    let (item, s) = (item("revision"), unreviewed());
    let row = complete(item);
    let good = ai_verdict(item, 3);
    let mut low = good.clone();
    low["ratings"]["adaptation"] = json!(2);
    let unsure = |v: &Value| {
        let mut v = v.clone();
        v["uncertain"] = json!(true);
        v
    };
    for (a, b, c, ready) in [
        (&low, &low, &good, false),
        (&low, &low, &low, false),
        (&good, &good, &low, true),
        (&good, &good, &good, true),
    ] {
        let (b, why) = (unsure(b), ai::disagreements(item, &row, a, &unsure(b)));
        assert_eq!(why.unwrap(), ["uncertain"]);
        let g = ai_grades(&s, item["fold"].as_str().unwrap(), |i| {
            (i["id"] == item["id"]).then(|| [a.clone(), b.clone(), c.clone()])
        });
        let out = ai::analyze(bank(), &s, &route(), &[g]).unwrap();
        let cases = out["folds"][item["fold"].as_str().unwrap()]["byCase"].as_array();
        let case = cases.unwrap().iter().find(|c| c["id"] == item["id"]);
        assert_eq!(case.unwrap()["ready"], ready);
    }
}

#[test]
fn the_parts_of_an_evidence_answer_never_change_its_score() {
    let all = bank().iter().filter(|i| i["archive"].is_object());
    for item in all {
        let part = |text: &str| {
            let mut row = complete(item);
            row["responses"] = json!([text]);
            assert!(
                evidence_part(item, &row) == Some((true, true))
                    || direct(item, &row) == Some(false)
            );
            evidence_part(item, &row).unwrap()
        };
        let key = item["expected"].as_str().unwrap();
        let (word, ids) = key.split_once(' ').unwrap();
        let turned: Vec<_> = ids.split(' ').rev().collect();
        let turned = turned.join(" ");
        assert_eq!(part(key), (true, true));
        assert_eq!(part(&format!("{word} {turned}")), (true, true));
        assert_eq!(part(&format!("MAYBE {turned}")), (false, true));
        assert_eq!(part(&format!("{key} R1")), (true, false));
        let twice = ids.split(' ').next().unwrap();
        assert_eq!(part(&format!("{key} {twice}")), (true, false));
        assert_eq!(part(word), (true, false));
        assert_eq!(part(""), (false, false));
        let mut row = complete(item);
        row["status"] = json!("error");
        assert_eq!(evidence_part(item, &row), Some((false, false)));
    }
    assert!(evidence_part(item("facts"), &complete(item("facts"))).is_none());
}

#[test]
fn human_fields_refuse_ai_verdicts() {
    let s = unreviewed();
    let at = bank().iter().position(|i| i["domain"] == "code").unwrap();
    let verdict = ai_verdict(&bank()[at], 3);
    let mut row = s["rows"][at].clone();
    ai::refuse(&row).unwrap();
    ai::refuse(&complete(&bank()[at])).unwrap();
    for name in ["humanA", "humanB", "adjudicated", "handoff"] {
        for v in [
            verdict.clone(),
            json!({"kind":"ai-verdict","verdict":verdict}),
            json!({"functional":true,"model":"m"}),
        ] {
            let before = row[name].take();
            row[name] = v;
            assert!(ai::refuse(&row).unwrap_err().contains(name));
            row[name] = before;
        }
    }
    // The marks removed: still the same words and ratings.
    let g = [ai_grades(&s, bank()[at]["fold"].as_str().unwrap(), |_| {
        None
    })];
    let mut copy = s.clone();
    let mut bare = verdict.clone();
    for k in ["checks", "blockerEvidence"] {
        bare.as_object_mut().unwrap().remove(k);
    }
    copy["rows"][at]["humanB"] = bare;
    ai::refuse(&copy["rows"][at]).unwrap();
    assert!(ai::analyze(bank(), &copy, &route(), &g)
        .unwrap_err()
        .contains("repeats an AI verdict"));
}

#[test]
fn ai_packets_are_blind_and_never_guess_a_test_result() {
    let here = Path::new(".");
    let text = ai::rubric();
    let mut r = complete(item("code"));
    r["humanA"]["critique"] = json!("secret vote");
    r["execution"] = json!({"system":"secret engine"});
    r["serviceUsd"] = json!(987654);
    let p = ai::packet(item("code"), &r, &text, "m", here).unwrap();
    let body = p.to_string();
    for word in ["secret", "987654", item("code")["id"].as_str().unwrap()] {
        assert!(!body.contains(word), "{word}");
    }
    r["observations"][0]["passed"] = Value::Null;
    assert!(ai::packet(item("code"), &r, &text, "m", here).is_err());
    // Prose without observations: the grader answers each check itself.
    let essay = item("writing");
    let s = unreviewed();
    let at = bank().iter().position(|i| i["id"] == essay["id"]).unwrap();
    let row = &s["rows"][at];
    let p = ai::packet(essay, row, &text, "m", here).unwrap();
    assert!(p.to_string().contains("Decide from the submission"));
    let good = ai_verdict(essay, 3);
    ai::valid(&p, &good).unwrap();
    let mut failed = good.clone();
    failed["checks"]["check1"]["met"] = json!(false);
    let why = ai::disagreements(essay, row, &good, &failed).unwrap();
    assert_eq!(why, ["functional", "ready"]);
    for (path, v) in [
        ("/ratings/structure", json!(5)),
        ("/ratings/structure", Value::Null),
        ("/reasons/structure", json!(" ")),
        ("/checks/check1/evidence", json!("")),
        ("/critique", json!("")),
        ("/functional", json!("yes")),
    ] {
        let mut bad = good.clone();
        *bad.pointer_mut(path).unwrap() = v;
        assert!(ai::valid(&p, &bad).is_err(), "{path}");
    }
    let mut more = good.clone();
    more["price"] = json!(1);
    assert!(ai::valid(&p, &more).is_err());
}

#[test]
fn an_evidence_chain_counts_only_in_the_requested_order() {
    let cases: Vec<_> = bank().iter().filter(|i| i["archive"].is_object()).collect();
    assert_eq!(cases.len(), 40);
    let mut not_ascending = 0;
    for item in cases {
        let ok = |text: &str| {
            let mut row = complete(item);
            row["responses"] = json!([text]);
            direct(item, &row).unwrap()
        };
        // Look the chain up in the prompt itself, from its index number on.
        let prompt = item["turns"][0].as_str().unwrap();
        let rows: Vec<Vec<&str>> = prompt
            .split(" | ")
            .skip(1)
            .map(|r| r.split(' ').collect())
            .collect();
        let find = |kind: &str, n: &str| {
            let mut all = rows.iter().filter(|r| r[1] == kind && r[2] == n);
            let row = all.next().unwrap();
            assert!(all.next().is_none());
            row
        };
        let name = prompt.split("Trace index ").nth(1).unwrap();
        let index = find("index", name.split(' ').next().unwrap());
        let file = find("file", index[4]);
        let sheet = find("sheet", file[4]);
        let mut readings: Vec<&str> = [sheet[4], sheet[6]]
            .iter()
            .flat_map(|n| {
                rows.iter().filter(move |r| {
                    r[1] == "reading" && r[2] == *n && r[4] == sheet[8] && r[5] == "signed"
                })
            })
            .map(|r| r[0])
            .collect();
        readings.sort_by_key(|s| s[1..].parse::<u32>().unwrap());
        let absent = item["arm"] == "absent";
        assert_eq!(readings.len(), if absent { 1 } else { 2 });
        let key = item["expected"].as_str().unwrap();
        let word = key.split(' ').next().unwrap();
        assert_eq!(word == "UNKNOWN", absent);
        let ids = [&[index[0], file[0], sheet[0]], &readings[..]].concat();
        let text = |ids: &[&str]| format!("{word} {}", ids.join(" "));
        assert_eq!(text(&ids), key);
        // The format example can't be a row of any archive.
        assert!(prompt
            .contains("DECISION R900007 R900003 R900009 R900002 R900005. Archive follows. | R"));
        assert!(rows.iter().all(|r| r[0].len() == 7 && r[0] < "R900000"));

        assert!(ok(key) && ok(&format!(" {key}\n")));
        assert!(!ok(&key.replace(' ', ", ")));
        assert!(!ok(&key.replace('R', "")));
        assert!(!ok(&text(&ids)[word.len() + 1..]));
        for other in ["YES", "NO", "UNKNOWN", "DECISION"] {
            assert!(other == word || !ok(&key.replacen(word, other, 1)));
        }
        for i in 0..ids.len() {
            for j in i + 1..ids.len() {
                let mut turned = ids.clone();
                turned.swap(i, j);
                assert!(!ok(&text(&turned)), "order");
            }
            let mut less = ids.clone();
            less.remove(i);
            assert!(!ok(&text(&less)), "missing ID");
            let mut wrong = ids.clone();
            wrong[i] = "R999999";
            assert!(!ok(&text(&wrong)), "wrong ID");
        }
        for extra in ["R999999", index[0], index[2], readings[0]] {
            assert!(!ok(&text(&[&ids[..], &[extra]].concat())), "extra ID");
        }
        // The numbers inside the rows are no row IDs, alone or mixed in.
        for mask in 1..8 {
            let mut mixed = ids.clone();
            for (i, row) in [index, file, sheet].iter().enumerate() {
                if mask >> i & 1 == 1 {
                    mixed[i] = row[2];
                }
            }
            assert!(!ok(&text(&mixed)), "number");
        }
        let mut sorted = ids.clone();
        sorted.sort();
        not_ascending += usize::from(sorted != ids);
    }
    // The old reading, one ascending list, now fails wherever it differs.
    assert!(not_ascending > 30);
}

#[test]
fn grades_end_when_the_case_changes() {
    let s = unreviewed();
    let at = bank()
        .iter()
        .position(|i| i["domain"] == "revision")
        .unwrap();
    let fold = bank()[at]["fold"].as_str().unwrap();
    let g = [ai_grades(&s, fold, |_| None)];
    ai::analyze(bank(), &s, &route(), &g).unwrap();
    for field in [
        "checks", "anchors", "answer", "blockers", "turns", "sources",
    ] {
        let mut items = bank().to_vec();
        match &mut items[at][field] {
            Value::Array(list) => list[0] = json!("new"),
            value => *value = json!("new"),
        }
        let e = ai::analyze(&items, &s, &route(), &g).unwrap_err();
        assert!(e.contains("the case changed"), "{field}: {e}");
    }
    // What no grader sees leaves the grades alone.
    let mut item = bank()[at].clone();
    let before = ai::case_hash(&item);
    item["nanoInput"] = json!(1);
    item["title"] = json!("new");
    assert_eq!(ai::case_hash(&item), before);
}

#[test]
fn results_name_the_keys_that_scored_them() {
    let out = analyze(bank(), &study()).unwrap();
    assert_eq!(out["keys"], crate::KEYS);
    let edition = out["ledger"]["edition"].as_str().unwrap();
    assert!(edition.contains(crate::KEYS));
    let parts = list(&out["outputs"]).unwrap().iter();
    let right = parts.filter(|o| o["evidenceParts"] == json!([true, true]));
    assert_eq!(right.count(), 40);
}
