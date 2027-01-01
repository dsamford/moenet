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
            "session":2,"flash_remote":1,"model_sha256":target,"product":"test","budget_mib":20000,"capacity":131072,
            "paths":["auto"],"reach":vec![vec![36;36];6]}))
        .unwrap();
        let remote = remote.check().unwrap();
        let all = ["a", "b"].map(|id| Candidate {
            id: id.repeat(32),
            fingerprint: id.repeat(64),
            offer: remote.clone(),
            way: link,
            link: Link { rtt_ms: 42., up_mbps: 265., down_mbps: 265. },
        });
        let ranges = vec![plan::Range { worker: 0, first: 3, end: 27 }, plan::Range { worker: 1, first: 27, end: 50 }];
        let chosen = Chosen {
            local_ends: (0..36).collect(),
            all: all.into(),
            plan: plan::Plan { ranges, round_ms: 0., batch_ms: 0. },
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
            let pin = &peer["endpoint"]["link"];
            let file = Path::new(pin["file"].as_str().unwrap());
            assert_eq!(pin["sha256"], file_digest(file).unwrap());
            let link: Value = state::load(file).unwrap();
            assert_eq!(link["protocol"], "moenet-prefill/2");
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
    let ends = (0..36).map(|i| if i == 0 { 9 } else { i }).collect::<Vec<_>>();
    let live = Chosen {
        all: vec![],
        local_ends: ends.clone(),
        plan: plan::Plan { ranges: vec![], round_ms: 0., batch_ms: 0. },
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
