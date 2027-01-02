use super::*;
use crate::state::tests::Folder;

fn fixture() -> Value {
    let path = std::env::current_exe().unwrap();
    let shards = ["1", "2", "3"].map(|v| json!({"file":path,"sha256":v.repeat(64)}));
    let device = json!({"backend":"cuda","index":0,"product":"test","pci":"0","budget_mib":20000});
    json!({"engine":shards[0],"network":"wan","layer_ms":{"prompt":3.0,"answer":1.0},"timeout_ms":15000,
        "serve":{"listen":"127.0.0.1:8600","plan":{"tokens":[],"logits":true,"family":"flash","capacity":131072,"shards":shards,
            "stages":[{"first":0,"end":52,"expert_slots":64,"device":device}]},
        "draft":{"checkpoint":path,"depth":3,"device":{"backend":"cuda","index":0,"product":"test","budget_mib":4096}}}})
}

fn open(dir: &Folder, v: &Value) -> Result<Session> {
    let path = dir.0.join("input.json");
    state::save(&path, v)?;
    Session::open(&path)
}

#[test]
fn flash_mtp_and_undrafted_widths_are_resolved_before_reach() {
    let dir = Folder::new();
    let mut v = fixture();
    let s = open(&dir, &v).unwrap();
    assert_eq!(s.serve["draft"]["strategy"], "mtp");
    assert_eq!((s.rows(), s.decode_rows().unwrap()), (256, 4));
    for tile in [16, 64, 128, 256] {
        v["serve"]["plan"]["tile"] = tile.into();
        assert_eq!(open(&dir, &v).unwrap().rows(), tile);
    }
    for (pointer, bad) in [
        ("/serve/listen", Value::Null),
        ("/serve/plan/tokens", json!([1])),
        ("/serve/plan/logits", json!(false)),
        ("/serve/draft/device/product", Value::Null),
        ("/serve/draft/device/budget_mib", json!(0)),
        ("/serve/plan/tile", json!(512)),
        ("/serve/plan/tile", json!(32)),
        ("/serve/plan/stages/0/end", json!(40)),
        ("/serve/plan/shards", json!([])),
        ("/serve/draft/depth", json!(8)),
        ("/serve/draft/checkpoint", Value::Null),
    ] {
        let mut bad_plan = v.clone();
        *bad_plan.pointer_mut(pointer).unwrap() = bad;
        assert!(open(&dir, &bad_plan).is_err(), "{pointer}");
    }
    v["serve"]["draft"]["strategy"] = "dflash2".into();
    assert!(open(&dir, &v).is_err());
    v["serve"]["draft"] = Value::Null;
    v["serve"]["plan"]["tile"] = Value::Null;
    let s = open(&dir, &v).unwrap();
    assert_eq!((s.rows(), s.decode_rows().unwrap()), (512, 1));
    v["attention"] = "precise".into();
    assert!(open(&dir, &v).is_err());
}

#[test]
fn reject_incompatible_flash_draft_residency_before_loading() {
    let dir = Folder::new();
    let mut v = fixture();
    v["serve"]["plan"]["stages"][0]["transfer"] = "peer".into();
    assert!(open(&dir, &v).is_err());
    v["serve"]["plan"]["stages"][0]["transfer"] = "staged".into();
    v["serve"]["draft"]["target_head"] = true.into();
    v["serve"]["draft"]["expert_slots"] = 64.into();
    assert!(open(&dir, &v).is_ok());
    v["serve"]["draft"]["expert_slots"] = 0.into();
    assert!(open(&dir, &v).is_err());
    v["serve"]["draft"]["expert_slots"] = 64.into();
    v["serve"]["draft"]["device"]["index"] = 1.into();
    assert!(open(&dir, &v).is_err());
    v["serve"]["draft"]["target_head"] = false.into();
    assert!(open(&dir, &v).is_ok());
    v["serve"]["draft"]["device"]["backend"] = "hip".into();
    assert!(open(&dir, &v).is_err());
    v["serve"]["draft"]["expert_slots"] = Value::Null;
    assert!(open(&dir, &v).is_ok());
    v["serve"]["draft"]["host_embeddings"] = true.into();
    v["serve"]["draft"]["device"]["backend"] = "intel".into();
    assert!(open(&dir, &v).is_err());
}

#[test]
fn flash_target_head_follows_the_named_owner_before_reach() {
    let dir = Folder::new();
    let mut v = fixture();
    let mut second = v["serve"]["plan"]["stages"][0].clone();
    second["device"]["index"] = 1.into();
    v["serve"]["plan"]["stages"].as_array_mut().unwrap().push(second);
    v["serve"]["draft"]["target_head"] = true.into();
    v["serve"]["plan"]["head"] = json!([{"stage":0}]);
    assert_eq!(open(&dir, &v).unwrap().head_stage().unwrap(), 0);
    v["serve"]["draft"]["device"]["index"] = 1.into();
    assert!(open(&dir, &v).is_err());
    for head in [json!([{"stage":1}]), json!([])] {
        v["serve"]["plan"]["head"] = head;
        assert_eq!(open(&dir, &v).unwrap().head_stage().unwrap(), 1);
    }
    v["serve"]["draft"] = Value::Null;
    for bad in [json!([{"stage":2}]), json!([{"stage":0},{"stage":1}]), json!([{"stage":0,"extra":1}])] {
        v["serve"]["plan"]["head"] = bad;
        assert!(open(&dir, &v).is_err());
    }
    v["serve"]["plan"]["head"] = json!([{"stage":0}]);
    v["serve"]["plan"]["stages"][0]["helpers"] = json!([{"blocks":{"12":[5]}}]);
    assert!(open(&dir, &v).is_err());
}

#[test]
fn target_quotes_leave_the_drafter_its_budget_on_the_same_card_only() {
    for (backend, expect) in [("cuda", 18432), ("hip", 18048)] {
        let mut card = json!({"backend":backend,"index":0,"budget_mib":20000});
        let mut draft = json!({"backend":backend,"index":1,"budget_mib":4096});
        reserve_draft(&mut card, &draft, 24576 << 20).unwrap();
        assert_eq!(card["budget_mib"], 20000);
        draft["index"] = 0.into();
        reserve_draft(&mut card, &draft, 24576 << 20).unwrap();
        assert_eq!(card["budget_mib"], expect);
        reserve_draft(&mut card, &draft, 32768 << 20).unwrap();
        assert_eq!(card["budget_mib"], expect);
        draft["budget_mib"] = 22528.into();
        assert!(reserve_draft(&mut card, &draft, 24576 << 20).is_err());
    }
}

#[tokio::test]
async fn flash_two_workers_receive_ordered_ranges_and_the_same_format_as_the_engine() {
    let dir = Folder::new();
    for (network, format, expected) in [("wan", None, "int8"), ("lan", None, "float32"), ("wan", Some("float32"), "float32")] {
        let mut v = fixture();
        v["network"] = network.into();
        v["link_format"] = json!(format);
        let s = open(&dir, &v).unwrap();
        let link = way(&dir.0, &s, "peer", &[]).await.unwrap();
        let target = s.target().unwrap();
        let remote: Offer = serde_json::from_value(json!({"family":"flash","engine_sha256":s.engine.sha256,
            "session":2,"flash_remote":1,"model_sha256":target,"capacity":131072,"paths":["auto"],
            "cards":[{"product":"test","budget_mib":20000,"layer_ms":null,"reach":vec![vec![36;36];6]}]}))
        .unwrap();
        let remote = remote.check().unwrap();
        let all = ["a", "b"].map(|id| Candidate {
            id: id.repeat(32),
            fingerprint: id.repeat(64),
            offer: remote.clone(),
            way: link,
            link: Link { rtt_ms: 42., up_mbps: 265., down_mbps: 265. },
        });
        let ranges = vec![plan::Range { worker: 0, first: 3, end: 27, cuts: vec![] }, plan::Range { worker: 1, first: 27, end: 50, cuts: vec![] }];
        let chosen = Chosen {
            local_ends: vec![(0..36).collect()],
            all: all.into(),
            plan: plan::Plan { cuts: vec![], ranges, round_ms: 0., batch_ms: 0. },
            best: s.attention().await.unwrap(),
            doubted: vec![],
        };
        let session = report::session().unwrap();
        let config: Value = state::load(&write(&dir.0, &s, &chosen, &session).unwrap()).unwrap();
        assert_eq!(config["plan"]["tile"], 256);
        assert_eq!(config["attention"], "exact");
        assert_eq!(config["remote"].as_array().unwrap().len(), 2);
        for (i, range) in chosen.plan.ranges.iter().enumerate() {
            let peer = &config["remote"][i];
            assert_eq!(peer["network"], network);
            assert_eq!(peer["link_format"], expected);
            assert_eq!(peer["residual_only"], true);
            assert_eq!(peer["endpoint"]["timeout_ms"], s.timeout_ms);
            assert_eq!(peer["endpoint"]["startup_timeout_ms"], 1_800_000);
            let pin = &peer["endpoint"]["link"];
            let file = Path::new(pin["file"].as_str().unwrap());
            assert_eq!(pin["sha256"], file_digest(file).unwrap());
            let link: Value = state::load(file).unwrap();
            assert_eq!(link["protocol"], "moenet-prefill/2");
            assert_eq!(link["timeout_ms"], s.timeout_ms);
            assert!(link.get("startup_timeout_ms").is_none());
            let assignment = link["assignment"].as_str().unwrap();
            assert_eq!(link["plan_sha256"], crypto::text(crypto::sha(assignment.as_bytes())));
            let owner = json!({"family":"flash","engine":v["engine"],"model":v["serve"]["plan"]["shards"],"available_mib":8192,
                "capacity":131072,"expert_slots":64,"device":v["serve"]["plan"]["stages"][0]["device"]});
            let path = dir.0.join("owner.json");
            state::save(&path, &owner).unwrap();
            let a = offer::Allowed::open(&path).unwrap().accept(assignment).unwrap();
            assert_eq!((a.first, a.end), (range.first, range.end));
            assert_eq!(a.target_sha256, target);
            assert_eq!(json!(a.link_format), expected);
            assert_eq!(a.network, network);
            assert_eq!(a.attention, Attention::Exact);
            assert!(!a.readouts);
        }
    }
}

#[tokio::test]
async fn a_live_replacement_keeps_its_cold_quote_until_the_engine_has_stopped() {
    let dir = Folder::new();
    let mut v = fixture();
    v["serve"]["pipeline"] = 1.into();
    let mut s = open(&dir, &v).unwrap();
    let ends = vec![(0..36).map(|i| if i == 0 { 9 } else { i }).collect::<Vec<_>>()];
    let live = Chosen {
        all: vec![],
        local_ends: ends.clone(),
        plan: plan::Plan { cuts: vec![], ranges: vec![], round_ms: 0., batch_ms: 0. },
        best: None,
        doubted: vec![],
    };
    // Even a missing probe executable cannot disturb an in-use quote.
    s.engine.file = dir.0.join("no-probe");
    assert_eq!(s.ends(Some(&live)).await.unwrap(), ends);
    assert!(s.ends(None).await.is_err());
    let mut device = s.serve["plan"]["stages"][0]["device"].clone();
    let draft = &s.serve["draft"]["device"];
    assert!(reserve_draft(&mut device, draft, 4096 << 20).is_err());
    reserve_draft(&mut device, draft, 32768 << 20).unwrap();
}

#[test]
fn helper_lists_reserve_their_real_flash_ordinal() {
    let dir = Folder::new();
    let mut v = fixture();
    v["serve"]["plan"]["stages"][0]["helpers"] = json!([{"tensor_parallel":true,"blocks":{}}]);
    assert_eq!(open(&dir, &v).unwrap().local_minimum().unwrap(), 0);
    v["serve"]["plan"]["stages"][0]["helpers"][0]["blocks"] = json!({"3":[1],"12":[5]});
    assert_eq!(open(&dir, &v).unwrap().local_minimum().unwrap(), 8);
}

#[tokio::test]
async fn explicit_format_overrides_split_defaults_for_fixed_and_negotiated_links() {
    let dir = Folder::new();
    let state_dir = state::folder(&dir.0);
    platform::private_dir(&state_dir).unwrap();
    let pair = json!({"prompt":"float32","answer":"int8"});
    state::save(&state_dir.join("links.json"), &json!({"internet_formats":pair,"local_formats":pair})).unwrap();
    let mut s = open(&dir, &fixture()).unwrap();
    for (network, class, local) in [("wan", Class::Internet, false), ("lan", Class::Local, true)] {
        s.network = Some(network.into());
        s.link_format = None;
        let reply = json!({"agreed":true,"class":class,"formats":pair});
        assert!(way(&dir.0, &s, "peer", &[]).await.is_err());
        assert!(Way::read(&reply, None).is_err());
        for format in [Format::Float32, Format::Int8] {
            s.link_format = Some(format);
            let want = Way { local, format };
            assert_eq!(way(&dir.0, &s, "peer", &[]).await.unwrap(), want);
            assert_eq!(Way::read(&reply, s.link_format).unwrap(), Some(want));
            assert_eq!(Way::read(&json!({"agreed":false}), s.link_format).unwrap(), None);
        }
    }
}

#[tokio::test]
async fn mixed_local_and_internet_workers_share_exact_attention_without_changing_link_formats() {
    let dir = Folder::new();
    for family in [Family::Nano, Family::Flash] {
        let mut v = fixture();
        v["network"] = Value::Null;
        v["timeout_ms"] = 30_000.into();
        let flash = family == Family::Flash;
        if !flash {
            v["serve"]["plan"]["family"] = "nano".into();
            v["serve"]["plan"]["shards"].as_array_mut().unwrap().truncate(1);
            v["serve"]["plan"]["stages"][0]["end"] = 40.into();
            v["serve"]["draft"]["dflash2"] = v["serve"]["draft"]["checkpoint"].clone();
        }
        let s = open(&dir, &v).unwrap();
        let n = family.routed().len();
        let remote: Offer = serde_json::from_value(json!({"family":offer::family::name(family),
            "engine_sha256":s.engine.sha256,"session":2,"flash_remote":flash.then_some(1),
            "model_sha256":s.target().unwrap(),"capacity":131072,"paths":["auto"],
            "cards":[{"product":"test","budget_mib":20000,"layer_ms":null,"reach":vec![vec![n;n];6]}],"attention":if flash {"exact"} else {"precise"}}))
        .unwrap();
        let remote = remote.check().unwrap();
        let all = [("a", Class::Local), ("b", Class::Internet)].map(|(id, class)| {
            let reply = json!({"agreed":true,"class":class,"formats":class::Rules::default().formats(class)});
            Candidate {
                id: id.repeat(32),
                fingerprint: id.repeat(64),
                offer: remote.clone(),
                way: Way::read(&reply, s.link_format).unwrap().unwrap(),
                link: Link { rtt_ms: 42., up_mbps: 265., down_mbps: 265. },
            }
        });
        let (first, cut, end) = if flash { (3, 27, 50) } else { (4, 17, 38) };
        let ranges = vec![plan::Range { worker: 0, first, end: cut, cuts: vec![] }, plan::Range { worker: 1, first: cut, end, cuts: vec![] }];
        let mut chosen = Chosen {
            all: all.into(),
            local_ends: vec![vec![n; n]],
            plan: plan::Plan { cuts: vec![], ranges, round_ms: 0., batch_ms: 0. },
            best: if flash { s.attention().await.unwrap() } else { Some(Ok(())) },
            doubted: vec![],
        };
        assert_eq!(chosen.attention().0, Attention::Exact);
        let config: Value = state::load(&write(&dir.0, &s, &chosen, &report::session().unwrap()).unwrap()).unwrap();
        assert_eq!(config["attention"], "exact");
        for (i, network, format) in [(0, "lan", Format::Float32), (1, "wan", Format::Int8)] {
            let peer = &config["remote"][i];
            assert_eq!(peer["network"], network);
            assert_eq!(peer["endpoint"]["timeout_ms"], 30_000);
            let file = Path::new(peer["endpoint"]["link"]["file"].as_str().unwrap());
            let link: Value = state::load(file).unwrap();
            let a: Assignment = serde_json::from_str(link["assignment"].as_str().unwrap()).unwrap();
            assert_eq!(a.network, network);
            assert_eq!(a.attention, Attention::Exact);
            assert_eq!(a.readouts, !flash);
            assert_eq!(a.link_format, flash.then_some(format));
            if flash {
                assert_eq!(peer["link_format"], json!(format));
                assert_eq!(peer["endpoint"]["startup_timeout_ms"], 1_800_000);
            } else {
                assert!(peer.get("link_format").is_none());
                assert!(peer["endpoint"].get("startup_timeout_ms").is_none());
            }
        }
        // A Nano chain with only 32-bit links can still select precise.
        chosen.all[1].way.format = Format::Float32;
        assert_eq!(chosen.attention().0, if flash { Attention::Exact } else { Attention::Precise });
    }
}

#[test]
fn several_local_cards_follow_the_same_flash_rules() {
    let dir = Folder::new();
    let mut v = fixture();
    let mut second = v["serve"]["plan"]["stages"][0].clone();
    second["device"]["index"] = 1.into();
    second.as_object_mut().unwrap().retain(|k, _| k != "first" && k != "end");
    v["serve"]["plan"]["stages"].as_array_mut().unwrap().push(second);
    let s = open(&dir, &v).unwrap();
    assert!(s.stages().iter().all(|s| s["first"] == 0 && s["end"] == 52));
    // The output matrix is on the last card.
    v["serve"]["draft"]["target_head"] = true.into();
    assert!(open(&dir, &v).is_err());
    v["serve"]["draft"]["device"]["index"] = 1.into();
    assert!(open(&dir, &v).is_ok());
    let helper = json!([{"blocks":{"12":[5]}}]);
    v["serve"]["plan"]["stages"][0]["helpers"] = helper.clone();
    assert_eq!(open(&dir, &v).unwrap().local_minimum().unwrap(), 8);
    v["serve"]["plan"]["stages"][1]["helpers"] = helper;
    assert!(open(&dir, &v).is_err());
    v["serve"]["plan"]["stages"][1]["helpers"] = Value::Null;
    v["serve"]["plan"]["stages"][1]["expert_slots"] = 513.into();
    assert!(open(&dir, &v).is_err());
}

/// Nano's planner doesn't count them, and `place` takes the rest off.
#[test]
fn nano_helpers_do_not_change_its_plan() {
    let dir = Folder::new();
    let mut v = fixture();
    let plan = &mut v["serve"]["plan"];
    plan["family"] = "nano".into();
    plan["shards"].as_array_mut().unwrap().truncate(1);
    plan["stages"][0]["helpers"] = json!([{"blocks":{"12":[5]}}]);
    let s = open(&dir, &v).unwrap();
    assert_eq!((s.local_minimum().unwrap(), s.decode_rows().unwrap(), s.rows()), (0, 4, 512));
}

#[test]
fn flash_needs_the_owners_speed_because_only_nano_is_measured() {
    let dir = Folder::new();
    let mut v = fixture();
    v.as_object_mut().unwrap().remove("layer_ms");
    let why = open(&dir, &v).err().unwrap().to_string();
    assert!(why.contains("layer_ms"), "{why}");
}
