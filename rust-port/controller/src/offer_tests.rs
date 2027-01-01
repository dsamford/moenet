use super::*;

fn owner() -> Allowed {
    let files = ["1", "2", "3"].map(|v| json!({"file": format!("local-{v}"), "sha256": v.repeat(64)}));
    serde_json::from_value(json!({
        "family":"flash","engine":files[0],"model":files,
        "device":{"index":0,"product":"test","pci":"0","backend":"cuda","budget_mib":28000},
        "capacity":131072,"available_mib":8192,"expert_slots":64
    }))
    .unwrap()
}

fn assignment(w: &Allowed) -> Value {
    json!({"version":1,"family":"flash","target_sha256":pin(w.family,&w.model).unwrap(),
        "first":3,"end":50,"capacity":131072,"network":"wan","readouts":false,"path":"auto"})
}

#[test]
fn flash_admission_binds_all_three_local_files_and_the_format() {
    let w = owner();
    let mut a = assignment(&w);
    for (network, format, effective) in
        [("wan", None, "int8"), ("lan", None, "float32"), ("wan", Some("float32"), "float32"), ("lan", Some("int8"), "int8")]
    {
        a["network"] = network.into();
        if let Some(f) = format {
            a["link_format"] = f.into();
        }
        let approved = w.accept(&a.to_string()).unwrap();
        let plan = w.start_plan(&approved, 21000, true, w.flash_rows(2048).unwrap());
        assert_eq!(plan["family"], "flash");
        assert_eq!(plan["target_sha256"], a["target_sha256"]);
        assert!(plan.get("dflash2_target_sha256").is_none());
        assert_eq!(plan["shards"], json!(w.model));
        assert_eq!(plan["link_format"], effective);
        assert_eq!(plan["network"], network);
        assert_eq!(plan["attention"], "exact");
        assert_eq!(plan["residual_only"], true);
        assert_eq!(plan["stage"]["device"]["budget_mib"], 21000);
        assert_eq!(plan["stage"]["expert_slots"], 64);
        assert_eq!(plan["rows"], 16);
        assert_eq!(plan["depth"], "auto");
        assert_eq!(plan["rollback"], 7);
        assert_eq!(plan["prefillWindowRows"], 2048);
    }
}

#[test]
fn flash_rejects_mixed_targets_and_non_routed_cuts() {
    let mut w = owner();
    let a = assignment(&w);
    for change in [
        json!({"family":"nano"}),
        json!({"readouts":true}),
        json!({"attention":"precise"}),
        json!({"first":6}),
        json!({"end":38,"first":38}),
        json!({"first":0}),
        json!({"end":52}),
        json!({"capacity":262144}),
        json!({"target_sha256":w.model[0].sha256}),
        json!({"link_format":"bf16"}),
        json!({"expert_slots":1}),
        json!({"shards":[]}),
    ] {
        let mut bad = a.clone();
        bad.as_object_mut().unwrap().extend(change.as_object().unwrap().clone());
        assert!(w.accept(&bad.to_string()).is_err(), "{bad}");
    }
    for l in 0..w.family.routed().len() {
        let mut part = a.clone();
        part["first"] = block(w.family, l).unwrap().into();
        part["end"] = block(w.family, l + 1).unwrap().into();
        assert!(w.accept(&part.to_string()).is_ok(), "{part}");
    }
    w.model.swap(1, 2);
    assert!(w.accept(&a.to_string()).is_err());
    w.model.pop();
    assert!(w.accept(&a.to_string()).is_err());
}

#[test]
fn legacy_nano_is_unchanged_and_flash_reach_needs_36_entries() {
    let w = owner();
    let mut v = json!({"engine_sha256":"a".repeat(64),"session":2,"model_sha256":"1".repeat(64),"product":"test",
        "budget_mib":16000,"capacity":4096,"paths":["auto"],"reach":[vec![28;28]]});
    let check = |v: &Value| serde_json::from_value::<Offer>(v.clone()).unwrap().check();
    let nano = check(&v).unwrap();
    assert_eq!(nano.family, Family::Nano);
    assert!(json!(nano).get("family").is_none());
    v["family"] = "flash".into();
    v["flash_remote"] = 1.into();
    assert!(check(&v).is_err());
    v["reach"] = json!([vec![36; 36]]);
    v["model_sha256"] = pin(w.family, &w.model).unwrap().into();
    let flash = check(&v).unwrap();
    for bad in [Value::Null, json!(0), json!(2)] {
        v["flash_remote"] = bad;
        assert!(check(&v).is_err());
    }
    assert_eq!(flash.ends(4096).unwrap().len(), 36);
    assert!(!json!(flash).to_string().contains("local-"));
    let single = json!({"engine":w.engine,"device":w.device,"model":w.model[0],"capacity":4096,"available_mib":8192});
    let nano: Allowed = serde_json::from_value(single).unwrap();
    let a = json!({"version":1,"family":"nano","first":17,"end":38,"target_sha256":w.model[0].sha256,
        "network":"wan","readouts":true,"path":"auto","capacity":4096});
    let approved = nano.accept(&a.to_string()).unwrap();
    assert_eq!(json!(approved), a);
    let plan = nano.start_plan(&approved, 16000, false, 512);
    assert_eq!(plan["dflash2_target_sha256"], a["target_sha256"]);
    assert!(plan.get("link_format").is_none() && plan.get("target_sha256").is_none());
    assert_eq!(plan["shards"], json!([w.model[0]]));
}

#[test]
fn flash_offer_requires_two_credits_and_prices_two_named_tiles() {
    let mut w = owner();
    w.tile_rows = 1024;
    w.available_mib = 128;
    assert!(w.flash_rows(2048).is_err());
    w.available_mib = 256;
    assert_eq!(w.flash_rows(2048).unwrap(), 16);
    w.available_mib = 8192;
    assert_eq!(w.flash_rows(2048).unwrap(), 512);
    assert_eq!(w.flash_rows(256).unwrap(), 256);
    assert!(w.flash_rows(1).is_err());
    assert!(check_version(Family::Flash, Some(1), Some(1)).is_err());
    assert!(check_version(Family::Flash, None, None).is_err());
    assert!(check_version(Family::Nano, None, None).is_ok());
}
