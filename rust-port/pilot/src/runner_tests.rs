use super::*;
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
