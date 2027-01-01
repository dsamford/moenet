use super::*;

fn owner(device: Value) -> Result<Allowed> {
    let here = std::env::current_exe().unwrap();
    let file = json!({"file": here, "sha256": "0".repeat(64)});
    let all = json!({"engine": file, "model": file, "device": device, "capacity": 8192, "available_mib": 1024});
    let path = std::env::temp_dir().join(format!("moenet-offer-{}-{:?}.json", std::process::id(), std::thread::current().id()));
    state::save(&path, &all).unwrap();
    let a = Allowed::open(&path);
    std::fs::remove_file(path).unwrap();
    a
}

fn card(n: usize) -> Value {
    json!({"backend": "hip", "index": n, "product": "Card", "pci": format!("0000:0{n}:00.0"), "budget_mib": 1000})
}

fn helped(n: usize, helpers: &[(usize, Value)]) -> Value {
    let mut c = card(n);
    c["helpers"] = helpers.iter().map(|(n, blocks)| { let mut h = card(*n); h["blocks"] = blocks.clone(); h }).collect();
    c
}

#[test]
fn only_sound_helpers_are_taken() {
    let routed = Family::Nano.routed();
    let (a, b) = (routed[0].to_string(), routed[1].to_string());
    let good = owner(helped(0, &[(1, json!({&a: [0, 511], &b: [3]})), (2, json!({&a: [1]}))])).unwrap();
    assert_eq!(good.cards().map(|d| d.index).collect::<Vec<_>>(), [0, 1, 2]);
    assert_eq!(good.subjects("matrix").iter().map(|s| s.device["path"].as_str().unwrap()).collect::<Vec<_>>(), ["matrix"; 3]);
    let all: Vec<usize> = (0..512).collect();
    for (bad, why) in [
        (helped(0, &[(1, json!({}))]), "no work"),
        (helped(0, &[(1, json!({&a: []}))]), "no experts"),
        (helped(0, &[(1, json!({&a: [512]}))]), "unknown expert"),
        (helped(0, &[(1, json!({&a: [5, 5]}))]), "twice"),
        (helped(0, &[(1, json!({&a: [5]})), (2, json!({&a: [5]}))]), "on two helpers"),
        (helped(0, &[(1, json!({&a: all}))]), "nothing left"),
        (helped(0, &[(1, json!({"0": [1]}))]), "not a routed block"),
        (helped(0, &[(0, json!({&a: [1]}))]), "helps itself"),
        (json!([helped(0, &[(1, json!({&a: [1]}))]), card(1)]), "an owner as helper"),
        ((0..5).map(|n| helped(n, &[(n + 5, json!({&a: [1]}))])).collect(), "ten cards"),
    ] {
        let e = owner(bad).err().expect(why).to_string();
        assert!(e.contains("card") && !e.contains("damaged"), "{why}: {e}");
    }
}

#[test]
fn experts_follow_their_blocks() {
    let stage = json!({"first": 0, "end": 1, "helpers": [
        {"blocks": {"3": [1], "20": [2]}}, {"blocks": {"20": [3]}}, {"tensor_parallel": true, "blocks": {"20": [3]}}]});
    let used = |first, end| { let mut s = stage.clone(); place(&mut s, first, end); s["helpers"].clone() };
    assert_eq!(used(0, 20), json!([{"blocks": {"3": [1]}}, {"tensor_parallel": true, "blocks": {}}]));
    assert_eq!(used(4, 21).as_array().unwrap().len(), 3);
    assert_eq!(used(21, 40), json!([{"tensor_parallel": true, "blocks": {}}]));
    let mut plain = json!({"first": 0, "end": 1});
    place(&mut plain, 3, 9);
    assert_eq!(plain, json!({"first": 3, "end": 9}));
}

#[test]
fn block_names_are_plain_numbers() {
    for name in ["03", "+3", "x", ""] {
        assert!(owner(helped(0, &[(1, json!({name: [1]}))])).is_err());
    }
}

/// Other members wrote these.
#[test]
fn an_offer_names_few_helpers() {
    let c = |helpers: usize| json!({"product": "Card", "budget_mib": 1, "layer_ms": null, "helpers": helpers, "reach": [vec![0; Family::Nano.routed().len()]]});
    let check = |cards: Value| {
        let sha = "0".repeat(64);
        serde_json::from_value::<Offer>(json!({"engine_sha256": sha, "session": 1, "model_sha256": sha, "capacity": 4096, "paths": ["auto"], "cards": cards})).unwrap().check()
    };
    for bad in [json!([c(8)]), json!([c(4), c(3)]), json!([c(usize::MAX), c(usize::MAX)])] {
        assert!(check(bad).is_err());
    }
}
