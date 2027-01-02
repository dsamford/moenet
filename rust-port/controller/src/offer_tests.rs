use super::*;

#[test]
fn reach_names_the_head_only_when_it_moves_away_from_the_tail() {
    for (place, expected) in [
        (Place::Worker, json!({"front":false, "tail":false})),
        (Place::Coordinator { front: true, tail: true, head: true }, json!({"front":true, "tail":true})),
        (Place::Coordinator { front: false, tail: true, head: true }, json!({"front":false, "tail":true})),
        (Place::Coordinator { front: true, tail: false, head: true }, json!({"front":true, "tail":false, "head":true})),
        (Place::Coordinator { front: false, tail: true, head: false }, json!({"front":false, "tail":true, "head":false})),
    ] {
        let mut q = json!({});
        place.write(&mut q);
        assert_eq!(q, expected);
    }
}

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
        ((0..9).map(|n| helped(n, &[(n + 9, json!({&a: [1]}))])).collect(), "eighteen cards"),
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
    let c = |helpers: usize| json!({"product": "Card", "budget_mib": 1, "layer_ms": null, "helpers": helpers, "reach": [(0..Family::Nano.routed().len()).collect::<Vec<_>>()]});
    let check = |cards: Value| {
        let sha = "0".repeat(64);
        serde_json::from_value::<Offer>(json!({"engine_sha256": sha, "session": 1, "model_sha256": sha, "capacity": 4096, "paths": ["auto"], "cards": cards})).unwrap().check()
    };
    for bad in [json!([c(16)]), json!([c(8), c(7)]), json!([c(usize::MAX), c(usize::MAX)])] {
        assert!(check(bad).is_err());
    }
    for good in [json!([c(15)]), json!([c(8), c(6)]), json!(vec![c(0); 16])] {
        assert!(check(good).is_ok());
    }
    assert!(check(json!(vec![c(0); 17])).is_err());
}

/// Every number as long as it gets, and half a message is enough.
#[test]
fn the_largest_offer_fits_into_a_message() {
    let speed = json!({"prompt": 1.0 / 3.0, "answer": 2.0 / 3.0});
    let card = json!({"product": "x".repeat(128), "budget_mib": 1 << 24, "layer_ms": speed, "reach": vec![vec![36; 36]; 9]});
    let sha = "0".repeat(64);
    let offer = json!({"family": "flash", "engine_sha256": sha, "session": 2, "flash_remote": 1, "model_sha256": sha, "capacity": 1_048_576,
        "paths": ["auto", "direct", "baseline"], "cards": vec![card; CARDS]});
    assert_eq!(serde_json::from_value::<Offer>(offer.clone()).unwrap().cards.len(), CARDS);
    assert!(offer.to_string().len() < crate::wire::MEMBER as usize / 2);
}

fn flash() -> Allowed {
    let files = ["1", "2", "3"].map(|v| json!({"file": format!("local-{v}"), "sha256": v.repeat(64)}));
    serde_json::from_value(json!({
        "family":"flash","engine":files[0],"model":files,
        "device":{"index":0,"product":"test","pci":"0","backend":"cuda","budget_mib":28000},
        "capacity":131072,"available_mib":8192,"expert_slots":64
    }))
    .unwrap()
}

/// The start plan as `admission` makes it, with one budget for all cards.
fn plan(w: &Allowed, a: &Assignment, budget: u64, attention: bool, tile: u32) -> Value {
    let bounds: Vec<usize> = [a.first].into_iter().chain(a.cuts.iter().copied()).chain([a.end]).collect();
    let stage = |(d, r): (&Device, &[usize])| {
        let mut stage = w.part(d, budget, &a.path);
        place(&mut stage, r[0], r[1]);
        stage
    };
    w.start_plan(a, w.device.iter().zip(bounds.windows(2)).map(stage).collect(), attention, tile)
}

fn assignment(w: &Allowed) -> Value {
    json!({"version":1,"family":"flash","target_sha256":pin(w.family,&w.model).unwrap(),
        "first":3,"end":50,"capacity":131072,"network":"wan","readouts":false,"path":"auto"})
}

#[test]
fn flash_admission_binds_all_three_local_files_and_the_format() {
    let w = flash();
    let mut a = assignment(&w);
    for (network, format, effective) in
        [("wan", None, "int8"), ("lan", None, "float32"), ("wan", Some("float32"), "float32"), ("lan", Some("int8"), "int8")]
    {
        a["network"] = network.into();
        if let Some(f) = format {
            a["link_format"] = f.into();
        }
        let approved = w.accept(&a.to_string()).unwrap();
        let plan = plan(&w, &approved, 21000, true, w.flash_rows(2048).unwrap());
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

/// Only the last layers, in files of their own.
#[test]
fn single_layers_are_offered_and_opened_alone() {
    let parent = "ab".repeat(32);
    let with = |layers: &[usize]| {
        let mut w = flash();
        w.model = layers.iter().map(|l| File { file: format!("layer-{l}").into(), sha256: format!("{l:064}") }).collect();
        (w.layer_files, w.target_sha256) = (true, Some(parent.clone()));
        let blocks = layers.iter().map(|&l| (block(w.family, l).unwrap()..block(w.family, l + 1).unwrap()).collect()).collect();
        w.arrange(blocks).map(|()| w)
    };
    for bad in [&[][..], &[33, 35], &[34, 34]] {
        assert!(with(bad).is_err(), "{bad:?}");
    }
    let (mut w, all) = (with(&[35, 32, 34, 33]).unwrap(), flash());
    assert_eq!(w.base, 32);
    let names = |a: &Value| a["shards"].as_array().unwrap().iter().map(|f| f["file"].as_str().unwrap().to_string()).collect::<Vec<_>>();
    let mut a = assignment(&all);
    a["target_sha256"] = parent.clone().into();
    let mut part = |first, end| { (a["first"], a["end"]) = (json!(block(w.family, first)), json!(block(w.family, end))); a.to_string() };
    for (first, end) in [(32, 36), (33, 34), (34, 36)] {
        let plan = plan(&w, &w.accept(&part(first, end)).unwrap(), 21000, true, 64);
        assert_eq!(names(&plan), (first..end).map(|l| format!("layer-{l}")).collect::<Vec<_>>());
        assert_eq!((&plan["layer_files"], &plan["target_sha256"]), (&json!(true), &json!(parent)));
    }
    for (first, end) in [(31, 36), (0, 32), (0, 36)] {
        assert!(w.accept(&part(first, end)).is_err());
    }
    let text = part(33, 35);
    assert!(with(&[33, 34]).unwrap().accept(&text).is_ok() && all.accept(&text).is_err());
    // A file with the wrong blocks, and an owner who doesn't name the model.
    assert!(w.arrange(vec![(45..46).collect(), (46..47).collect(), (48..49).collect(), (49..50).collect()]).is_err());
    assert!(w.target().is_ok());
    w.target_sha256 = None;
    assert!(w.target().is_err());
    (w.layer_files, w.target_sha256) = (false, Some(parent));
    assert!(w.target().is_err());
}

#[test]
fn flash_rejects_mixed_targets_and_non_routed_cuts() {
    let mut w = flash();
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
fn each_card_has_its_own_slots_and_the_store_stays_here() {
    let files = ["1", "2", "3"].map(|v| json!({"file": std::env::current_exe().unwrap(), "sha256": v.repeat(64)}));
    let card = |i: usize| json!({"index": i, "product": "test", "pci": i.to_string(), "backend": "hip", "budget_mib": 28000});
    let (a, mut b) = (card(0), card(1));
    b["expert_slots"] = 48.into();
    let mut v = json!({"family": "flash", "engine": files[0], "model": files, "device": [a, b],
        "capacity": 131072, "available_mib": 8192, "expert_slots": 64, "expert_store_mib": 4096});
    let open = |v: &Value| serde_json::from_value::<Allowed>(v.clone()).map_err(|e| e.into()).and_then(Allowed::check);
    let w = open(&v).unwrap();
    let parts: Vec<Value> = w.device.iter().map(|d| w.part(d, 9000, "auto")).collect();
    assert_eq!((&parts[0]["expert_slots"], &parts[1]["expert_slots"]), (&json!(64), &json!(48)));
    assert!(parts.iter().all(|p| p["expert_store_mib"] == 4096));
    assert_eq!(w.subjects("auto").iter().map(|s| s.expert_slots).collect::<Vec<_>>(), [Some(64), Some(48)]);
    v["expert_store_mib"] = "auto".into();
    assert_eq!(open(&v).unwrap().part(&w.device[0], 9000, "auto")["expert_store_mib"], "auto");
    for bad in [json!("all"), json!(-1), json!(1.5)] {
        v["expert_store_mib"] = bad;
        assert!(open(&v).is_err());
    }
    v["expert_store_mib"] = 1.into();
    v["expert_slots"] = Value::Null;
    assert!(open(&v).is_err_and(|e| e.to_string().contains("for each card")));
    v["expert_store_mib"] = Value::Null;
    v["device"][1]["expert_slots"] = 513.into();
    assert!(open(&v).is_err());
}

#[test]
fn block_slots_go_to_the_engine_and_auto_stays_within_the_even_split() {
    let files = ["1", "2", "3"].map(|v| json!({"file": std::env::current_exe().unwrap(), "sha256": v.repeat(64)}));
    let card = json!({"index": 0, "product": "test", "pci": "0", "backend": "hip", "budget_mib": 28000});
    let mut v = json!({"family": "flash", "engine": files[0], "model": files, "device": [card, card],
        "capacity": 131072, "available_mib": 8192, "expert_slots": 320, "block_slots": {"5": 512, "7": 200}});
    v["device"][1]["pci"] = "1".into();
    v["device"][1]["index"] = 1.into();
    v["device"][1]["block_slots"] = "auto".into();
    let open = |v: &Value| serde_json::from_value::<Allowed>(v.clone()).map_err(|e| e.into()).and_then(Allowed::check);
    let w = open(&v).unwrap();
    let parts: Vec<Value> = w.device.iter().map(|d| w.part(d, 9000, "auto")).collect();
    assert_eq!((&parts[0]["block_slots"], &parts[1]["block_slots"]), (&json!({"5": 512, "7": 200}), &json!("auto")));
    let given = |first: usize, end: usize, slots: usize| {
        let mut s = json!({"block_slots": "auto", "expert_slots": slots});
        place(&mut s, first, end);
        favour(&mut s, Family::Flash);
        (s["expert_slots"].as_u64().unwrap(), s["block_slots"].clone())
    };
    assert_eq!(given(0, 8, 320), (182, json!({"3": 364, "4": 364, "5": 364})));
    assert_eq!(given(5, 14, 320), (288, json!({"5": 512})));
    // Only such blocks, none of them, too few slots, and all experts.
    for (first, end, slots) in [(3, 6, 320), (7, 20, 320), (3, 20, 63), (3, 20, 512)] {
        assert_eq!(given(first, end, slots), (slots as u64, Value::Null));
    }
    for bad in [json!({"6": 64}), json!({"5": 513}), json!({"5": 0}), json!({}), json!("all"), json!(5)] {
        v["block_slots"] = bad;
        assert!(open(&v).is_err());
    }
    v["block_slots"] = "auto".into();
    v["expert_slots"] = Value::Null;
    assert!(open(&v).is_err_and(|e| e.to_string().contains("for each card")));
}

#[test]
fn legacy_nano_is_unchanged_and_flash_reach_needs_36_entries() {
    let w = flash();
    let mut v = json!({"engine_sha256":"a".repeat(64),"session":2,"model_sha256":"1".repeat(64),"capacity":4096,"paths":["auto"],
        "cards":[{"product":"test","budget_mib":16000,"layer_ms":null,"reach":[vec![28;28]]}]});
    let check = |v: &Value| serde_json::from_value::<Offer>(v.clone()).unwrap().check();
    let nano = check(&v).unwrap();
    assert_eq!(nano.family, Family::Nano);
    assert!(json!(nano).get("family").is_none());
    v["family"] = "flash".into();
    v["flash_remote"] = 1.into();
    assert!(check(&v).is_err());
    v["cards"][0]["reach"] = json!([vec![36; 36]]);
    v["model_sha256"] = pin(w.family, &w.model).unwrap().into();
    let flash = check(&v).unwrap();
    for bad in [Value::Null, json!(0), json!(2)] {
        v["flash_remote"] = bad;
        assert!(check(&v).is_err());
    }
    assert_eq!(flash.ends(4096).unwrap()[0].len(), 36);
    assert!(!json!(flash).to_string().contains("local-"));
    let single = json!({"engine":w.engine,"device":w.device[0],"model":w.model[0],"capacity":4096,"available_mib":8192});
    let nano: Allowed = serde_json::from_value(single).unwrap();
    let a = json!({"version":1,"family":"nano","first":17,"end":38,"target_sha256":w.model[0].sha256,
        "network":"wan","readouts":true,"path":"auto","capacity":4096});
    let approved = nano.accept(&a.to_string()).unwrap();
    assert_eq!(json!(approved), a);
    let plan = plan(&nano, &approved, 16000, false, 512);
    assert_eq!(plan["dflash2_target_sha256"], a["target_sha256"]);
    assert!(plan.get("link_format").is_none() && plan.get("target_sha256").is_none());
    assert_eq!(plan["shards"], json!([w.model[0]]));
}

#[test]
fn flash_offer_requires_two_credits_and_prices_two_named_tiles() {
    let mut w = flash();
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

#[test]
fn flash_gives_every_card_its_part_and_the_same_expert_limit() {
    let mut w = flash();
    let mut next = w.device[0].clone();
    (next.index, next.pci) = (1, "1".into());
    w.device.push(next);
    let mut a = assignment(&w);
    assert!(w.accept(&a.to_string()).is_err());
    a["cuts"] = json!([6]);
    assert!(w.accept(&a.to_string()).is_err());
    a["cuts"] = json!([27]);
    let plan = plan(&w, &w.accept(&a.to_string()).unwrap(), 21000, true, 256);
    for (stage, first, end) in [(&plan["stage"], 3, 27), (&plan["more"][0], 27, 50)] {
        assert_eq!((&stage["first"], &stage["end"], &stage["expert_slots"]), (&json!(first), &json!(end), &json!(64)));
    }
    assert_eq!(plan["host_cards"], 2);
    // Each further card needs host memory for its own copies.
    let two = w.flash_rows(2048).unwrap();
    w.available_mib = 256;
    assert!(w.flash_rows(2048).map_or(0, |rows| rows) < two);
}

#[test]
fn flash_helpers_may_hold_only_its_own_routed_blocks() {
    let helped = |block: usize| {
        let mut d = json!(flash().device[0]);
        d["helpers"] = json!([{"backend":"cuda","index":1,"product":"test","pci":"1","budget_mib":9000,"blocks":{block.to_string():[1]}}]);
        serde_json::from_value::<Device>(d).unwrap().check_helpers(Family::Flash)
    };
    let routed = Family::Flash.routed();
    assert!(helped(routed[0]).is_ok() && helped(routed[35]).is_ok());
    let other = (0..52).find(|b| !routed.contains(b)).unwrap();
    assert!(helped(other).is_err());
}
