//! Other engines against small stand-ins on loopback. No card, no model.
//! The last test drives the real binary and needs MOENET_PILOT_VOCAB:
//! cargo +1.97.1 test --locked --release --manifest-path rust-port/pilot/Cargo.toml -- --ignored
use moenet_pilot::{
    client::{
        engine,
        template::{render, Vocabulary},
    },
    items,
};
use moenet_reference::tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::{
    env, fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, Mutex},
    thread,
};

const CONTROLS: [&str; 8] = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
    "[THINK]",
];
/// One token per byte.
struct Bytes;
impl Vocabulary for Bytes {
    fn control(&self, name: &str) -> Option<u32> {
        if name == "[/THINK]" {
            return Some(8);
        }
        CONTROLS.iter().position(|c| *c == name).map(|n| n as u32)
    }
    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(text.bytes().map(|b| 1000 + b as u32).collect())
    }
    fn bytes(&self, id: u32) -> Result<Vec<u8>, String> {
        Ok(id.checked_sub(1000).map(|b| b as u8).into_iter().collect())
    }
}

type Log = Arc<Mutex<Vec<(String, Value)>>>;
type Change = Arc<dyn Fn(&str, &mut Value) -> u16 + Send + Sync>;

/// A stand-in that speaks every dialect. `change` may falsify any answer.
fn serve(vocab: Arc<dyn Vocabulary + Send + Sync>, change: Change) -> (String, Log) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let log = Log::default();
    let seen = log.clone();
    thread::spawn(move || {
        for socket in listener.incoming() {
            let mut socket = socket.unwrap();
            let mut reader = BufReader::new(&socket);
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap() == 0 {
                continue;
            }
            let path = line.split_whitespace().nth(1).unwrap().to_owned();
            let mut size = 0;
            for header in (&mut reader).lines() {
                let header = header.unwrap();
                if header.is_empty() {
                    break;
                }
                if let Some(n) = header.strip_prefix("Content-Length: ") {
                    size = n.parse().unwrap();
                }
            }
            let mut data = vec![0; size];
            reader.read_exact(&mut data).unwrap();
            let ask: Value = serde_json::from_slice(&data).unwrap_or_default();
            let n = seen.lock().unwrap().len();
            seen.lock().unwrap().push((path.clone(), ask.clone()));
            let mut reply = answer(&*vocab, &path, &ask, n);
            let code = change(&path, &mut reply);
            let text = reply.as_str().map_or(reply.to_string(), str::to_owned);
            let _ = write!(
                socket,
                "HTTP/1.1 {code} X\r\nContent-Length: {}\r\n\r\n{text}",
                text.len()
            );
        }
    });
    (origin, log)
}
fn answer(vocab: &dyn Vocabulary, path: &str, ask: &Value, n: usize) -> Value {
    let ids = || {
        render(ask["messages"].as_array().unwrap())
            .unwrap()
            .ids(vocab)
            .unwrap()
    };
    match path {
        "/health" => json!({"status":"ok"}),
        "/version" => json!({"version":"2.14.0","engine":"radiance","abi_version":1}),
        "/v1/models" => json!({"data":[{"id":"lora"},{"id":"nano","created":77,"owned_by":"basalt"}]}),
        "/server_info" => json!({"server":{"max_model_len":1_048_576,"max_tokens_cap":null,"default_max_tokens":null},
            "request_defaults":{"thinking_token_budget":null,"reasoning_effort_map":{},"reasoning_effort_budgets":{},"chat_template_kwargs":{}},
            "engine":{"container":"/private/place/nano.rad","arch":"mistral5","prefix_cache":true,"tensor_parallel":2,
                "speculation":{"enabled":false},"devices":[{"name":"card","arch":"gfx1201","vram_bytes":1}]}}),
        "/metrics" => "# HELP radiance:lookup_proposals_total x\nradiance:lookup_proposals_total{m=\"a b\"} 0\nradiance:suffix_steps_total{m=\"a b\"} 0\n".into(),
        "/props" => json!({"build_info":"basalt 1.2","model_path":"/private/nano.rad","default_generation_settings":{"n_ctx":1_048_576}}),
        "/reset_prefix_cache" | "/v1/cache/clear" => json!({"entries_dropped":1}),
        // Radiance 2.14.0 leaves <s> out for messages unless asked.
        "/tokenize" => {
            let bare = usize::from(ask["add_special_tokens"] != true);
            json!({"tokens":ids()[bare..]})
        }
        "/apply-template" => {
            json!({"prompt":render(ask["messages"].as_array().unwrap()).unwrap().text()})
        }
        "/v1/completions" => json!({"id":format!("cmpl-123-{n}")}),
        "/v1/chat/completions" => {
            let (input, text) = (ids().len(), "750");
            let mut out = vec![vocab.control("[THINK]").unwrap()];
            out.extend(vocab.encode("hm").unwrap());
            out.push(vocab.control("[/THINK]").unwrap());
            out.extend(vocab.encode(text).unwrap());
            out.push(vocab.control("</s>").unwrap());
            json!({"id":format!("r-{n}"),"model":"nano","choices":[{"finish_reason":"stop","token_ids":out,
                "message":{"role":"assistant","content":text,"reasoning_content":"hm"}}],
                "usage":{"prompt_tokens":input,"completion_tokens":out.len(),"total_tokens":input+out.len(),
                    "prompt_tokens_details":{"cached_tokens":0}},
                "timings":{"prompt_ms":10.5,"predicted_ms":5.,"ttft_ms":11.}})
        }
        _ => panic!("unexpected {path}"),
    }
}
fn honest() -> Change {
    Arc::new(|_, _| 200)
}

fn condition(kind: &str) -> Value {
    json!({"model":"nano","family":"nano","remoteCount":0,"timeoutMs":5000,"routeUsdPerHour":10,
        "sourceRevision":"a".repeat(40),"patchDigest":"clean",
        "engine":{"kind":kind,"version":if kind=="radiance" {"2.14.0"} else {"1.2"},"base":"Nano",
            "weights":[{"file":"nano.rad","bytes":1,"sha256":"b".repeat(64)}],
            "settings":{"quantization":"int8","context":1_048_576,"kv":null,"attention":null,"cards":"x","cardCount":1,"powerLimitW":null},
            "drafter":"none","started":"2027-01-01T00:00Z","reuse":"none","lookup":false}})
}
fn two() -> Value {
    let input = |t: &str| {
        render(&[json!({"role":"user","content":t})])
            .unwrap()
            .ids(&Bytes)
            .unwrap()
            .len()
    };
    json!({"id":"pair","nanoInput":input("first"),"turns":["first","second [INST]"]})
}
fn go(c: &Value, item: &Value, change: Change) -> (Result<Value, String>, Log) {
    let (url, log) = serve(Arc::new(Bytes), change);
    let out =
        engine::service(&url, c).and_then(|s| engine::run(&url, c, &s, item, &Bytes, |_| Ok(())));
    (out, log)
}
/// The run must end as an error that says `why`, without a price.
fn fails(c: &Value, why: &str, change: impl Fn(&str, &mut Value) -> u16 + Send + Sync + 'static) {
    let (out, _) = go(c, &two(), Arc::new(change));
    let out = out.unwrap();
    assert_eq!(out["status"], "error", "{out}");
    assert_eq!(out["serviceUsd"], Value::Null);
    let reason = out["diagnostics"]["reason"].as_str().unwrap();
    assert!(reason.contains(why), "{reason}");
}
fn at(p: &'static str, f: impl Fn(&mut Value) + Send + Sync) -> impl Fn(&str, &mut Value) -> u16 {
    move |path, v| {
        if path == p {
            f(v);
        }
        200
    }
}
const CHAT: &str = "/v1/chat/completions";

#[test]
fn radiance_runs_under_the_same_conditions() {
    let c = condition("radiance");
    let (out, log) = go(&c, &two(), honest());
    let out = out.unwrap();
    assert_eq!(out["status"], "complete", "{out}");
    assert_eq!(out["responses"], json!(["750", "750"]));
    assert_eq!(out["usage"][1]["visible"], 3);
    assert_eq!(out["usage"][1]["reasoning"], 4);
    assert_eq!(out["usage"][1]["control"], 1);
    let t = &out["diagnostics"]["telemetry"];
    let call = &t["calls"][1];
    for (k, v) in [
        ("promptCheckedBy", json!("tokens")),
        ("endCounted", json!(true)),
        ("finish", json!("stop")),
        ("room", json!(1_048_576 - call["input"].as_u64().unwrap())),
        ("generated", json!(8)),
        ("recountedVisible", json!(3)),
        ("recountedReasoning", json!(2)),
        ("httpStatus", json!(200)),
        ("prefillMs", json!(10.5)),
        ("drafted", Value::Null),
    ] {
        assert_eq!(call[k], v, "{k}");
    }
    assert!(call["endedUtcMs"].as_u64() >= call["startedUtcMs"].as_u64());
    assert_eq!(call["rawUsage"]["completion_tokens"], 8);
    assert_eq!(t["reported"]["weights"], "nano.rad");
    assert!(!out.to_string().contains("private"));
    let log = log.lock().unwrap();
    let asks: Vec<_> = log.iter().filter(|r| r.0 == CHAT).collect();
    assert_eq!(asks.len(), 2);
    let ask = &asks[1].1;
    // Only the visible answer enters the history.
    assert_eq!(
        ask["messages"][1],
        json!({"role":"assistant","content":"750"})
    );
    assert!(ask.get("max_tokens").is_none());
    for (k, v) in [
        ("temperature", 0),
        ("top_p", 1),
        ("min_p", 0),
        ("repetition_penalty", 1),
    ] {
        assert_eq!(ask[k], v, "{k}");
    }
    assert_eq!(ask["reasoning_effort"], "low");
    assert_eq!(
        log.iter().filter(|r| r.0 == "/reset_prefix_cache").count(),
        2
    );
}

#[test]
fn engines_without_token_ids_leave_counts_empty() {
    for (kind, by) in [("basalt", "text"), ("llama", "text"), ("openai", "count")] {
        let mut c = condition(kind);
        if kind == "llama" {
            c["engine"]["version"] = "basalt 1.2".into();
        }
        if kind == "openai" {
            assert!(engine::declared(&c).is_err());
            c["engine"]["window"] = 1_048_576.into();
            c["engine"]["audit"] = "count".into();
            c["engine"]["request"] = json!({"top_k":0});
        }
        let (out, log) = go(
            &c,
            &two(),
            Arc::new(at(CHAT, |v| {
                let choice = v["choices"][0].as_object_mut().unwrap();
                choice.remove("token_ids");
                v["timings"] = json!({"draft_n":9,"draft_n_accepted":4});
            })),
        );
        let out = out.unwrap();
        assert_eq!(out["status"], "complete", "{out}");
        assert_eq!(
            out["usage"][0],
            json!({"input":two()["nanoInput"],"visible":null,"reasoning":null,"control":null})
        );
        let call = &out["diagnostics"]["telemetry"]["calls"][0];
        assert_eq!(call["promptCheckedBy"], by);
        assert_eq!(call["recountedVisible"], 3);
        assert_eq!(call["endCounted"], Value::Null);
        assert_eq!(call["prefillMs"], Value::Null);
        assert_eq!(call["drafted"], 9);
        let log = log.lock().unwrap();
        let ask = &log.iter().find(|r| r.0 == CHAT).unwrap().1;
        assert_eq!(ask.get("max_tokens").is_some(), kind == "openai");
        match kind {
            "llama" => assert_eq!(ask["cache_prompt"], false),
            "openai" => {
                assert_eq!(ask["top_k"], 0);
                assert_eq!(ask["max_tokens"], call["room"]);
            }
            _ => assert!(log.iter().any(|r| r.0 == "/v1/cache/clear")),
        }
    }
}

#[test]
fn unequal_conditions_are_refused() {
    let c = condition("radiance");
    fails(
        &c,
        "different prompt",
        at("/tokenize", |v| v["tokens"][0] = 7.into()),
    );
    fails(
        &c,
        "different prompt",
        at("/tokenize", |v| {
            v["tokens"].as_array_mut().unwrap().remove(0);
        }),
    );
    // Chat left out the first token, although /tokenize shows it.
    fails(
        &c,
        "prompt tokens instead",
        at(CHAT, |v| {
            for key in ["prompt_tokens", "total_tokens"] {
                let n = v["usage"][key].as_u64().unwrap();
                v["usage"][key] = (n - 1).into();
            }
        }),
    );
    fails(
        &condition("basalt"),
        "different prompt",
        at("/apply-template", |v| v["prompt"] = "<s>other".into()),
    );
    fails(
        &c,
        "prompt tokens instead",
        at(CHAT, |v| {
            v["usage"] = json!({"prompt_tokens":5,"completion_tokens":8})
        }),
    );
    fails(
        &c,
        "reused 3",
        at(CHAT, |v| {
            v["usage"]["prompt_tokens_details"]["cached_tokens"] = 3.into()
        }),
    );
    fails(
        &c,
        "own limit",
        at(CHAT, |v| v["choices"][0]["finish_reason"] = "length".into()),
    );
    fails(
        &c,
        "own tokens",
        at(CHAT, |v| {
            v["choices"][0]["message"]["content"] = "751".into()
        }),
    );
    fails(
        &c,
        "count differ",
        at(CHAT, |v| v["choices"][0]["token_ids"] = json!([2])),
    );
    fails(
        &c,
        "ended the thinking",
        at(CHAT, |v| {
            v["usage"]["completion_tokens_details"] = json!({"reasoning_wrap_up":"loop"})
        }),
    );
    fails(&c, "Repeated reply", at(CHAT, |v| v["id"] = "same".into()));
    let asked = Mutex::new(0);
    fails(
        &c,
        "restarted",
        at("/v1/models", move |v| {
            *asked.lock().unwrap() += 1;
            v["data"][1]["created"] = (*asked.lock().unwrap()).into()
        }),
    );
    let asked = Mutex::new(0);
    fails(
        &c,
        "prompt lookup",
        at("/metrics", move |v| {
            *asked.lock().unwrap() += 1;
            if *asked.lock().unwrap() > 1 {
                let more = "radiance:draft_hybrid_lookup_total{m=\"a\"} 2\n";
                *v = format!("{}{more}", v.as_str().unwrap()).into()
            }
        }),
    );
}

#[test]
fn a_refusal_keeps_its_status_and_words() {
    let (out, _) = go(
        &condition("radiance"),
        &two(),
        Arc::new(|path, v| {
            if path != CHAT {
                return 200;
            }
            *v = json!({"error":{"message":"queue full"}});
            503
        }),
    );
    let out = out.unwrap();
    let call = &out["diagnostics"]["telemetry"]["calls"][0];
    assert_eq!(out["status"], "error");
    assert_eq!(call["httpStatus"], 503);
    assert!(call["errorText"].as_str().unwrap().contains("queue full"));
}

#[test]
fn a_wrong_service_is_refused_before_a_run() {
    let refused = |c: &Value, why: &str, change: Change| {
        let (url, _) = serve(Arc::new(Bytes), change);
        let e = engine::service(&url, c).unwrap_err();
        assert!(e.contains(why), "{e}");
    };
    let c = condition("radiance");
    let info = |f: fn(&mut Value)| -> Change { Arc::new(at("/server_info", f)) };
    refused(
        &c,
        "version differs",
        Arc::new(at("/version", |v| v["version"] = "2.12.0".into())),
    );
    refused(
        &c,
        "not declared",
        info(|v| v["engine"]["container"] = "/x/other.rad".into()),
    );
    refused(
        &c,
        "drafter",
        info(|v| v["engine"]["speculation"]["enabled"] = true.into()),
    );
    refused(
        &c,
        "thinking length",
        info(|v| v["request_defaults"]["thinking_token_budget"] = 64.into()),
    );
    refused(
        &c,
        "control vector",
        info(|v| v["engine"]["control_vector"] = json!({"default":true})),
    );
    for key in ["max_tokens_cap", "default_max_tokens"] {
        let limit = at("/server_info", move |v| v["server"][key] = 4096.into());
        refused(&c, "limits its answers", Arc::new(limit));
    }
    let mut c = condition("radiance");
    c["model"] = "other".into();
    refused(&c, "does not serve", honest());
    for (k, v) in [
        ("weights", json!([])),
        (
            "weights",
            json!([{"file":"/a/b","bytes":1,"sha256":"b".repeat(64)}]),
        ),
        ("base", Value::Null),
        ("settings", json!({})),
        ("lookup", Value::Null),
        ("reuse", json!("maybe")),
        ("kind", json!("unknown")),
        ("version", Value::Null),
    ] {
        let mut c = condition("radiance");
        c["engine"][k] = v;
        assert!(engine::declared(&c).is_err(), "{k}");
    }
    let mut c = condition("llama");
    c["engine"]["version"] = "basalt 1.2".into();
    let moved = at("/props", |v| v["model_path"] = "/x/other.gguf".into());
    refused(&c, "not declared", Arc::new(moved));
    let limit = at("/props", |v| {
        v["default_generation_settings"]["params"]["n_predict"] = 512.into()
    });
    refused(&c, "limits its answers", Arc::new(limit));
    c["engine"]["started"] = Value::Null;
    assert!(engine::declared(&c).is_err());
    let mut c = condition("radiance");
    for key in ["max_tokens", "max_completion_tokens", "n_predict"] {
        c["engine"]["request"] = json!({key:1});
        fails(&c, "may not change", |_, _| 200);
    }
}

#[test]
fn a_case_that_does_not_fit_is_recorded_and_never_sent() {
    let c = condition("radiance");
    let item = two();
    let need = item["nanoInput"].as_u64().unwrap() + moenet_pilot::RESERVE;
    for (window, fits) in [(need - 1, false), (need, true)] {
        let (out, log) = go(
            &c,
            &item,
            Arc::new(at("/server_info", move |v| {
                v["server"]["max_model_len"] = window.into()
            })),
        );
        let out = out.unwrap();
        if fits {
            assert_eq!(out["status"], "complete");
            continue;
        }
        assert_eq!(out["status"], "unsupported");
        assert_eq!(out["usage"], json!([]));
        assert_eq!(
            (&out["elapsedMs"], &out["serviceUsd"]),
            (&json!(0), &json!(0))
        );
        let lacks = &out["diagnostics"]["lacks"];
        assert_eq!(lacks["limit"], "context");
        assert_eq!(lacks["needed"], need);
        assert_eq!(lacks["reserve"], moenet_pilot::RESERVE);
        assert!(log.lock().unwrap().iter().all(|r| r.0 != CHAT));
    }
}

#[test]
fn reuse_and_full_contexts_are_recorded_as_declared() {
    let mut c = condition("radiance");
    c["engine"]["reuse"] = "turns".into();
    let reply = at(CHAT, |v| {
        if v["usage"]["prompt_tokens"].as_u64() > two()["nanoInput"].as_u64() {
            v["usage"]["prompt_tokens_details"]["cached_tokens"] = 4.into();
        }
    });
    let (out, log) = go(&c, &two(), Arc::new(reply));
    let out = out.unwrap();
    assert_eq!(out["status"], "complete", "{out}");
    assert_eq!(out["diagnostics"]["telemetry"]["calls"][1]["cached"], 4);
    let resets = |log: &Log| {
        let log = log.lock().unwrap();
        log.iter().filter(|r| r.0 == "/reset_prefix_cache").count()
    };
    assert_eq!(resets(&log), 1);
    // Two engines stop a few tokens early. More than that is their own limit.
    for (spare, status) in [(0, "context-full"), (9, "context-full"), (17, "error")] {
        let filled = at(CHAT, move |v| {
            let input = v["usage"]["prompt_tokens"].as_u64().unwrap();
            let n = 1_048_576 - input - spare;
            v["choices"][0]["finish_reason"] = "length".into();
            v["choices"][0].as_object_mut().unwrap().remove("token_ids");
            v["usage"]["completion_tokens"] = n.into();
            v["usage"]["total_tokens"] = (input + n).into();
        });
        let mut c = condition("llama");
        c["engine"]["version"] = "basalt 1.2".into();
        c["timeoutMs"] = Value::Null;
        let (out, log) = go(&c, &two(), Arc::new(filled));
        let out = out.unwrap();
        assert_eq!(out["status"], status, "{out}");
        assert_eq!(out["serviceUsd"].is_null(), status == "error");
        // The second turn is not sent after a full context.
        let log = log.lock().unwrap();
        assert_eq!(log.iter().filter(|r| r.0 == CHAT).count(), 1);
    }
    // The first answer leaves too little for the second prompt.
    let c = condition("radiance");
    let window = two()["nanoInput"].as_u64().unwrap() + moenet_pilot::RESERVE;
    let (out, log) = go(
        &c,
        &two(),
        Arc::new(move |path, v| {
            if path == "/server_info" {
                v["server"]["max_model_len"] = window.into();
            }
            if path == CHAT {
                let long = "y".repeat(8180);
                let mut ids = Bytes.encode(&long).unwrap();
                ids.insert(0, 8);
                ids.push(2);
                let input = v["usage"]["prompt_tokens"].as_u64().unwrap();
                let choice = &mut v["choices"][0];
                choice["token_ids"] = json!(ids);
                choice["message"] = json!({"role":"assistant","content":long});
                v["usage"]["completion_tokens"] = ids.len().into();
                v["usage"]["total_tokens"] = (input + ids.len() as u64).into();
            }
            200
        }),
    );
    let out = out.unwrap();
    assert_eq!(out["status"], "context-full", "{out}");
    assert!(out["diagnostics"]["reason"]
        .as_str()
        .unwrap()
        .contains("no longer fits"));
    assert_eq!(out["responses"].as_array().unwrap().len(), 1);
    let calls = &out["diagnostics"]["telemetry"]["calls"];
    assert_eq!(calls.as_array().unwrap().len(), 1);
    assert_eq!(
        log.lock().unwrap().iter().filter(|r| r.0 == CHAT).count(),
        1
    );
    // A count that stays unknown needs a written reason.
    let silent = || at(CHAT, |v| v["usage"]["prompt_tokens_details"] = Value::Null);
    let mut c = condition("radiance");
    fails(&c, "does not report reused", silent());
    c["engine"]["reuseNote"] = "started without a cache".into();
    let (out, _) = go(&c, &two(), Arc::new(silent()));
    assert_eq!(out.unwrap()["status"], "complete");
}

/// A native service with a small context records what it cannot hold and goes on.
#[test]
fn the_native_runner_records_unsupported_cases() {
    let session = "c".repeat(32);
    let (url, log) = serve(
        Arc::new(Bytes),
        Arc::new(move |path, v| {
            if path == "/v1/models" {
                *v = json!({"data":[{"id":"nano","family":"nano","remote_count":0,"moenet_session":session,
                    "moenet_pilot":1,"max_output":4096,"context_length":4096,"body_bytes":1<<24}]});
            }
            200
        }),
    );
    let temp = Temp(env::temp_dir().join(format!("moenet-native-{}", std::process::id())));
    let dir = temp.0.to_str().unwrap();
    let cmd = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_moenet-pilot"))
            .args(args)
            .env("MOENET_RUST_URL", &url)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    cmd(&["init", dir]);
    let file = temp.0.join("condition.json");
    let mut c: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    for k in ["hardware", "system", "policyId", "conditions"] {
        c[k] = json!("test");
    }
    c["sourceRevision"] = "a".repeat(40).into();
    c["routeUsdPerHour"] = 1.into();
    fs::write(&file, c.to_string()).unwrap();
    // No case fits beside the reserve here.
    let big: Vec<_> = items()
        .unwrap()
        .into_iter()
        .filter(|i| i["parent"].is_null())
        .collect();
    for item in &big[..2] {
        let out = cmd(&["run", dir, item["id"].as_str().unwrap()]);
        assert_eq!(out[0]["status"], "unsupported", "{out}");
        assert_eq!(out[0]["serviceUsd"], 0);
    }
    let study: Value =
        serde_json::from_slice(&fs::read(temp.0.join("study.json")).unwrap()).unwrap();
    let row = study["rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["id"] == big[0]["id"])
        .unwrap();
    let d = &row["execution"]["diagnostics"];
    let input = big[0]["nanoInput"].as_u64().unwrap();
    assert_eq!(
        d["lacks"],
        json!({"limit":"context","needed":input+8192,"available":4096,"input":input,"reserve":8192})
    );
    assert_eq!(
        d["admission"],
        json!({"reserve":8192,"needs":input+8192,"window":4096})
    );
    assert_eq!(d["engine"]["kind"], "moenet");
    assert_eq!(cmd(&["status", dir])["main"]["recorded"], 2);
    assert!(log.lock().unwrap().iter().all(|r| !r.0.contains("chat")));
}

/// Both negotiated routes are legal. A silent change must invalidate a timing
/// pair even when target tokens and the declared profile stay identical.
#[test]
fn replay_requires_the_same_flash_route_within_and_across_starts() {
    let temp = Temp(env::temp_dir().join(format!("moenet-replay-{}", std::process::id())));
    fs::create_dir(&temp.0).unwrap();
    let c = json!({"runId":"replay","hardware":"test","conditions":"test","policyId":"test",
        "system":"test","model":"flash","family":"flash","remoteCount":2,
        "sourceRevision":"a".repeat(40),"patchDigest":"clean","timeoutMs":5000,
        "routeUsdPerHour":1,"replayProfile":"flash-exact-fp32"});
    fs::write(temp.0.join("condition.json"), c.to_string()).unwrap();
    let fixture = json!({"shape":"4k","prompt":vec![1;4096]});
    fs::write(temp.0.join("fixture.json"), fixture.to_string()).unwrap();
    let run = |out: &str, first: u32, warm: u32, reference: bool| {
        let session = "a".repeat(32);
        let (url, _) = serve(
            Arc::new(Bytes),
            Arc::new(move |path, v| {
                if path == "/v1/models" {
                    *v = json!({"data":[{"id":"flash","family":"flash","remote_count":2,"moenet_session":session,
                    "moenet_pilot":1,"max_output":8192,"context_length":8192,"body_bytes":1<<24}]});
                } else if path == "/v1/completions" {
                    let start = if v["id"] == "cmpl-123-2" { first } else { warm };
                    let peer = |a: u32, b: u32| {
                        json!({"first":a,"end":b,"frame_rows":16,"worker_tile_rows":64,
                    "effective_tile_rows":64,"window_frames":8,"tile_window_frames":8,"link_format":"float32",
                    "feature_format":"float32","residual_only":true,"attention":"exact"})
                    };
                    *v = json!({"id":v["id"],"object":"text_completion","moenet_session":session,"model":"flash",
                    "choices":[{"index":0,"finish_reason":"stop","token_ids":[12,2]}],
                    "usage":{"prompt_tokens":4096,"completion_tokens":2,"total_tokens":4098,
                        "prompt_tokens_details":{"cached_tokens":0}},
                    "moenet":{"batch_rows":16,"coordinator_rows":64,"pipeline":8,
                        "remote_prompt":[peer(start,48),peer(48,50)]},
                    "timings":{"prompt_ms":10,"predicted_ms":1}});
                }
                200
            }),
        );
        Command::new(env!("CARGO_BIN_EXE_moenet-pilot"))
            .args(["replay", "condition.json", "fixture.json", out])
            .args(reference.then_some("base"))
            .env("MOENET_RUST_URL", url)
            .current_dir(&temp.0)
            .output()
            .unwrap()
    };
    for dir in ["base", "match"] {
        let result = run(dir, 7, 7, dir == "match");
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let summary: Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(summary["first"]["remotePrompt"][1]["first"], 48);
        assert_eq!(
            summary["referenceSummarySha256"].is_string(),
            dir == "match"
        );
    }
    for (dir, first, warm) in [("changed-warm", 7, 5), ("changed-base", 5, 5)] {
        let result = run(dir, first, warm, true);
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("changed at remotePrompt"));
        assert!(!temp.0.join(dir).join("summary.json").exists());
    }
}

struct Real(Tokenizer);
impl Vocabulary for Real {
    fn control(&self, name: &str) -> Option<u32> {
        self.0.control(name)
    }
    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        Vocabulary::encode(&self.0, text)
    }
    fn bytes(&self, id: u32) -> Result<Vec<u8>, String> {
        self.0.bytes(id)
    }
}
struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// init, check, run a whole fold with one unsupported case, compare.
#[test]
#[ignore = "requires the local Nano vocabulary"]
fn the_binary_runs_and_compares_two_engines() {
    let vocab = env::var_os("MOENET_PILOT_VOCAB").expect("set MOENET_PILOT_VOCAB");
    let real = Arc::new(Real(Tokenizer::open(Path::new(&vocab)).unwrap()));
    for item in items().unwrap() {
        let m = [json!({"role":"user","content":item["turns"][0]})];
        let n = render(&m).unwrap().ids(&*real).unwrap().len();
        assert_eq!(item["nanoInput"], n);
    }
    let temp = Temp(env::temp_dir().join(format!("moenet-engines-{}", std::process::id())));
    fs::create_dir(&temp.0).unwrap();
    let cmd = |url: &str, args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_moenet-pilot"))
            .args(args)
            .env("MOENET_ENGINE_URL", url)
            .current_dir(&temp.0)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    for (dir, kind, window) in [("a", "radiance", 100_000), ("b", "basalt", 1_048_576)] {
        let (url, _) = serve(
            real.clone(),
            Arc::new(move |path, v| {
                if path == "/server_info" {
                    v["server"]["max_model_len"] = window.into();
                }
                200
            }),
        );
        cmd(&url, &["init", dir]);
        let file = temp.0.join(dir).join("condition.json");
        let mut c: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
        for k in ["hardware", "system", "policyId", "conditions"] {
            c[k] = json!("test");
        }
        for (k, v) in condition(kind).as_object().unwrap() {
            c[k] = v.clone();
        }
        c["timeoutMs"] = 600_000.into();
        fs::write(temp.0.join("nano.rad"), "abc").unwrap();
        c["engine"]["weights"] = cmd(&url, &["weights", "nano.rad"]);
        assert_eq!(c["engine"]["weights"][0]["bytes"], 3);
        fs::write(&file, c.to_string()).unwrap();
        let out = cmd(&url, &["run", dir, "development"]);
        let out = out.as_array().unwrap();
        assert_eq!(out.len(), 65);
        let count = |s: &str| out.iter().filter(|r| r["status"] == s).count();
        assert_eq!(count("complete") + count("unsupported"), 65);
        assert_eq!(count("unsupported") > 0, dir == "a");
    }
    let out = cmd("", &["compare", "a", "b"]);
    assert_eq!(out["cases"], 65);
    assert_eq!(out["unsupported"]["b"], 0);
    assert!(out["a"]["measured"]["visible"].is_u64());
    assert_eq!(
        out["a"]["engine"]["weights"][0]["sha256"]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    println!(
        "{}",
        serde_json::to_string_pretty(&out["directAnswers"]).unwrap()
    );
}

#[test]
fn thinking_stays_in_the_private_turn_file() {
    const SECRET: &str = "private loop ";
    // No token IDs here, so the count is known only as far as it is reported.
    for (returned, said) in [(true, "kept"), (false, "missing")] {
        let change = move |path: &str, v: &mut Value| {
            if path == "/v1/chat/completions" {
                let (choice, input) = (&v["choices"][0], v["usage"]["prompt_tokens"].clone());
                let role = choice["message"]["role"].clone();
                let mut m = json!({"role":role,"content":""});
                if returned {
                    m["reasoning"] = json!(SECRET.repeat(40));
                }
                v["choices"][0] = json!({"finish_reason":"length","message":m});
                let n = 1_048_576 - input.as_u64().unwrap();
                v["usage"]["completion_tokens"] = json!(n);
                v["usage"]["total_tokens"] = json!(1_048_576);
            }
            200
        };
        let c = condition("llama");
        let (url, _) = serve(Arc::new(Bytes), Arc::new(change));
        let s = engine::service(&url, &c).unwrap();
        let mut saved = vec![];
        let out = engine::run(&url, &c, &s, &two(), &Bytes, |r| {
            saved.push(r.clone());
            Ok(())
        })
        .unwrap();
        assert_eq!(out["status"], "context-full", "{out}");
        assert!(!out.to_string().contains("private loop"));
        let call = &out["diagnostics"]["telemetry"]["calls"][0];
        assert_eq!(call["thinkingText"], said);
        if returned {
            assert_eq!(saved[0]["thinking"], SECRET.repeat(40));
            assert_eq!(call["ending"]["part"], "thinking");
            assert_eq!(call["ending"]["blockChars"], SECRET.len());
            assert_eq!(call["ending"]["repeats"], 40);
        } else {
            assert!(saved[0]["thinking"].is_null() && call["ending"].is_null());
        }
    }
}
