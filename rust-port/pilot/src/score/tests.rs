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
    r["status"] = json!("truncated");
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
fn facts_alternatives_hard_caps_and_word_count() {
    assert!(exact(
        &json!({"domain":"facts","expected":"some words","alternatives":["other words"]}),
        "OTHER\n words "
    )
    .unwrap());
    let longest = bank().iter().find(|v| v["cap"] == 256000).unwrap();
    let mut r = complete(longest);
    r["usage"][0] = json!({"input":744000,"visible":255998,"reasoning":1,"control":1});
    assert!(inspect(longest, &r, false).unwrap().grade.ready);
    r["usage"][0]["input"] = json!(744001);
    assert!(inspect(longest, &r, false).is_err());
    r["usage"][0]["input"] = json!(744000);
    r["usage"][0]["control"] = json!(2);
    assert!(inspect(longest, &r, false).is_err());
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
