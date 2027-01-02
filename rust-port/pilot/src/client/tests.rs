use super::*;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::thread;

const SESSION: &str = "1234567890abcdef1234567890abcdef";
const HIDDEN: &str = "private scratch data";

fn target() -> Value {
    json!({"session":SESSION,"family":"nano","model":"nano","remoteCount":1,
        "window":1048576,"bodyBytes":16777216})
}
fn config() -> Value {
    json!({"model":"nano","family":"nano","remoteCount":1,"timeoutMs":120000,"routeUsdPerHour":10})
}
fn estimate(input: u64, window: u64) -> Value {
    json!({"moenet_session":SESSION,"model":"nano","context_length":window,
        "max_output":window,"prompt_tokens":input,"max_tokens":window-input})
}
fn answer(n: u32, input: u64) -> Value {
    json!({"moenet_session":SESSION,"model":"nano","id":format!("chatcmpl-123-{n}"),
        "choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"answer","reasoning_content":HIDDEN}}],
        "moenet":{"batch_rows":16,"coordinator_rows":64,"pipeline":4},
        "timings":{"prompt_ms":13.57,"predicted_ms":20.01},
        "usage":{"prompt_tokens":input,"total_tokens":input+5,"completion_tokens":5,
            "prompt_tokens_details":{"cached_tokens":0},
            "completion_tokens_details":{"visible_tokens":1,"reasoning_tokens":3,"control_tokens":1}}})
}

// The service always closes after one response, including errors.
fn mock(
    steps: usize,
    mut handler: impl FnMut(usize, &str, &[u8]) -> Value + Send + 'static,
) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let job = thread::spawn(move || {
        for n in 0..steps {
            let (mut socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(&socket);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let path = line.split_whitespace().nth(1).unwrap();
            let mut size = 0;
            for header in (&mut reader).lines() {
                let header = header.unwrap();
                if header.is_empty() {
                    break;
                }
                if let Some(len) = header.strip_prefix("Content-Length: ") {
                    size = len.parse().unwrap()
                }
            }
            let mut data = vec![0; size];
            reader.read_exact(&mut data).unwrap();
            let body = handler(n, path, &data).to_string();
            let _ = write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
        }
    });
    (origin, job)
}

fn completion(n: usize, ids: Value) -> Value {
    let len = ids.as_array().unwrap().len();
    json!({"object":"text_completion","moenet_session":SESSION,"model":"flash",
        "id":format!("cmpl-123-{n}"),"choices":[{"index":0,"finish_reason":"stop",
        "token_ids":ids,"text":HIDDEN}],"usage":{"prompt_tokens":4096,
        "total_tokens":4096+len,"completion_tokens":len,"prompt_tokens_details":{"cached_tokens":0}},
        "moenet":{"batch_rows":16,"coordinator_rows":128,"pipeline":8},
        "timings":{"prompt_ms":1000,"predicted_ms":100}})
}

fn flash_pair() -> Value {
    // Two workers, one narrowed by the host. Only the public settings survive.
    let peer = |first, end, tile, frames: usize, format: &str| {
        json!({"first":first,"end":end,"frame_rows":16,"worker_tile_rows":tile,
        "effective_tile_rows":64,"window_frames":frames,"tile_window_frames":frames.max(4),
        "link_format":format,"feature_format":"float32","attention":"exact",
        "residual_only":true,"address":HIDDEN})
    };
    json!([peer(7, 48, 256, 8, "int8"), peer(48, 50, 64, 2, "float32")])
}

#[test]
fn linked_flash_replay_pins_session_and_keeps_early_stop_tokens() {
    let fixture = json!({"shape":"4k","prompt":vec![1;4096]});
    let c = json!({"model":"flash","family":"flash","remoteCount":2,"timeoutMs":120000});
    let (url, server) = mock(4, |n, path, bytes| match n {
        0 => json!({"status":"ok"}),
        1 => json!({"data":[{"id":"flash","family":"flash","remote_count":2,
           "moenet_session":SESSION,"moenet_pilot":1,"max_output":8192,
           "context_length":8192,"body_bytes":16777216}]}),
        _ => {
            assert_eq!(path, "/v1/completions");
            let body: Value = serde_json::from_slice(bytes).unwrap();
            assert_eq!(
                body,
                json!({"prompt":vec![1;4096],"model":"flash",
                "moenet_session":SESSION,"temperature":0,"stream":false,
                "return_token_ids":true,"max_tokens":256})
            );
            let mut row = completion(n, json!([12, 256, 2]));
            row["moenet"]["remote_prompt"] = flash_pair();
            row
        }
    });
    let meta = service(&url, &c).unwrap();
    for seq in 2..4 {
        let row = replay::invoke(&url, &c, &meta, &fixture).unwrap();
        assert_eq!(row["sequence"], seq);
        assert_eq!(row["ids"], json!([12, 256, 2]));
        assert_eq!(row["fullLength"], false);
        assert_eq!(row["decodeTokensPerSecond"], 20.);
        assert_eq!(row["remotePrompt"][0]["first"], 7);
        assert_eq!(row["remotePrompt"][0]["link_format"], "int8");
        assert_eq!(row["remotePrompt"][1]["first"], 48);
        assert_eq!(row["remotePrompt"][1]["effective_tile_rows"], 64);
        assert_eq!(row["remotePrompt"][1]["tile_window_frames"], 4);
        assert!(!row.to_string().contains(HIDDEN));
    }
    server.join().unwrap();
}

#[test]
fn linked_flash_replay_refuses_missing_or_inconsistent_negotiation_even_with_equal_ids() {
    let meta = json!({"family":"flash","model":"flash","remoteCount":2,"session":SESSION,
        "window":8192,"bodyBytes":16777216});
    let fixture = json!({"shape":"4k","prompt":vec![1;4096]});
    let (url, server) = mock(6, |n, _, _| {
        let mut row = completion(n, json!([12, 256, 2]));
        let mut peers = flash_pair();
        match n {
            0 => return row,
            1 => peers = json!([peers[0]]),
            2 => peers[1]["first"] = json!(45),
            3 => peers[0]["effective_tile_rows"] = json!(128),
            4 => peers[1]["attention"] = json!("precise"),
            _ => peers[1]["tile_window_frames"] = json!(2),
        }
        row["moenet"]["remote_prompt"] = peers;
        row
    });
    for _ in 0..6 {
        assert!(replay::invoke(&url, &config(), &meta, &fixture).is_err());
    }
    server.join().unwrap();
}

#[test]
fn replay_checks_the_declared_window_cap_and_uncached_token_accounting() {
    let mut meta = target();
    meta["model"] = json!("flash");
    meta["family"] = json!("flash");
    meta["remoteCount"] = json!(0);
    let fixture = json!({"shape":"4k","prompt":vec![1;4096]});
    let mut good = completion(0, json!(vec![1; 256]));
    good["choices"][0]["finish_reason"] = json!("length");
    good["moenet"]["limited_by"] = json!("max_tokens");
    let (url, server) = mock(6, move |n, _, _| {
        let mut row = good.clone();
        match n {
            0 => (),
            1 => row["moenet_session"] = json!("stale"),
            2 => row["usage"]["prompt_tokens_details"]["cached_tokens"] = json!(1),
            3 => row["choices"][0]["token_ids"][0] = json!(262144),
            4 => row["usage"]["completion_tokens"] = json!(255),
            _ => row["moenet"]["limited_by"] = json!("context"),
        }
        row
    });
    assert_eq!(
        replay::invoke(&url, &config(), &meta, &fixture).unwrap()["fullLength"],
        true
    );
    for _ in 1..6 {
        assert!(replay::invoke(&url, &config(), &meta, &fixture).is_err());
    }
    server.join().unwrap();
    meta["window"] = json!(4351);
    assert!(replay::invoke(&url, &config(), &meta, &fixture)
        .unwrap_err()
        .contains("context"));
}

#[test]
fn the_same_prompt_is_counted_and_submitted_and_only_visible_history_survives() {
    let mut last = Vec::new();
    let (url, server) = mock(7, move |n, path, bytes| match n {
        0 => {
            assert_eq!(path, "/health");
            json!({"status":"ok"})
        }
        1 => {
            assert_eq!(path, "/v1/models");
            json!({"data":[{"id":"nano","family":"nano","remote_count":1,"moenet_session":SESSION,
                "moenet_pilot":1,"max_output":4096,"context_length":4096,"body_bytes":16777216}]})
        }
        2 | 3 | 5 => {
            assert_eq!(path, "/v1/chat/count");
            last = bytes.to_owned();
            let ask: Value = serde_json::from_slice(bytes).unwrap();
            assert_eq!(ask["moenet_session"], SESSION);
            assert!(ask.get("max_tokens").is_none());
            assert_eq!(
                ask["messages"].as_array().unwrap().len(),
                if n == 5 { 3 } else { 1 }
            );
            if n == 5 {
                assert_eq!(
                    ask["messages"][1],
                    json!({"role":"assistant","content":"answer"})
                );
            }
            estimate(if n == 5 { 117 } else { 91 }, 4096)
        }
        _ => {
            assert_eq!(path, "/v1/chat/completions");
            assert_eq!(bytes, last);
            if n == 4 {
                return answer(0, 91);
            }
            let mut a = answer(1, 117);
            a["choices"][0]["finish_reason"] = "length".into();
            a["choices"][0]["message"]["content"] = "byte".repeat(3975).into();
            a["usage"]["completion_tokens"] = 3979.into();
            a["usage"]["total_tokens"] = 4096.into();
            a["usage"]["completion_tokens_details"]["visible_tokens"] = 3975.into();
            a
        }
    });
    let item = json!({"id":"pair","nanoInput":91,"turns":["first","second"]});
    let c = config();
    let s = service(&url, &c).unwrap();
    assert_eq!(s["window"], 4096);
    assert_eq!(check(&url, &c, &s, &item).unwrap()["pendingTurns"], 1);
    let mut records = vec![];
    let capture = run(&url, &c, &s, &item, |e| {
        records.push(e.clone());
        Ok(())
    })
    .unwrap();
    server.join().unwrap();
    assert_eq!(records.len(), 2);
    assert_eq!(capture["status"], "context-full");
    assert_eq!(capture["responses"][1].as_str().unwrap().len(), 4 * 3975);
    assert!(capture["serviceUsd"].as_f64().unwrap() > 0.);
    assert!(!capture.to_string().contains(HIDDEN));
    // Only the private turn file keeps the thinking.
    for r in &records {
        assert_eq!(r["thinking"], HIDDEN);
        assert!(!r["call"].to_string().contains(HIDDEN));
    }
    let calls = &capture["diagnostics"]["telemetry"]["calls"];
    assert_eq!(calls[0]["thinkingText"], "kept");
    assert_eq!(calls[0]["ending"]["repetitive"], false);
    assert_eq!(
        (&calls[0]["room"], &calls[1]["room"]),
        (&json!(4005), &json!(3979))
    );
    assert_eq!(calls[1]["ending"]["repetitive"], true);
    assert_eq!(calls[1]["ending"]["part"], "answer");
    assert_eq!(calls[1]["ending"]["blockChars"], 4);
}

/// The service answers the first turn. The second prompt leaves nothing.
#[test]
fn a_history_that_fills_the_context_is_neither_an_error_nor_cut_off() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        for n in 0..3 {
            let (mut socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(&socket);
            let mut size = 0;
            for header in (&mut reader).lines() {
                let header = header.unwrap();
                if header.is_empty() {
                    break;
                }
                if let Some(len) = header.strip_prefix("Content-Length: ") {
                    size = len.parse().unwrap()
                }
            }
            reader.read_exact(&mut vec![0; size]).unwrap();
            let (code, body) = match n {
                0 => (200, estimate(91, 100)),
                1 => (200, answer(0, 91)),
                _ => (
                    400,
                    json!({"error":{"message":"the prompt is empty or fills the whole context"}}),
                ),
            };
            let body = body.to_string();
            let len = body.len();
            write!(
                socket,
                "HTTP/1.1 {code} X\r\nContent-Length: {len}\r\n\r\n{body}"
            )
            .unwrap();
        }
    });
    let item = json!({"id":"pair","turns":["first","second"],"nanoInput":91});
    let mut s = target();
    s["window"] = 100.into();
    let mut c = config();
    c["timeoutMs"] = Value::Null;
    let out = run(&url, &c, &s, &item, |_| Ok(())).unwrap();
    server.join().unwrap();
    assert_eq!(out["status"], "context-full", "{out}");
    assert_eq!(out["diagnostics"]["reason"], NO_ROOM);
    assert_eq!(out["responses"], json!(["answer"]));
    let calls = &out["diagnostics"]["telemetry"]["calls"];
    assert_eq!(calls.as_array().unwrap().len(), 1);
    assert!(out["serviceUsd"].as_f64().unwrap() > 0.);
}

#[test]
fn a_case_is_admitted_by_its_prompt_and_reserve_alone() {
    let fits = |input: u64, answer: Value, window: u64| {
        let item = json!({"nanoInput":input,"answerWithBos":answer});
        lacks(&json!({"window":window}), &item).unwrap()
    };
    assert!(fits(1000, Value::Null, 9192).is_none());
    let short = fits(1000, Value::Null, 9191).unwrap();
    assert_eq!(
        short,
        json!({"limit":"context","needed":9192,"available":9191,"input":1000,"reserve":8192})
    );
    assert!(fits(247_904, json!(181_308), 437_404).is_none());
    assert!(fits(247_904, json!(181_308), 437_403).is_some());
}

#[test]
fn a_service_with_an_output_limit_is_refused() {
    let (url, server) = mock(2, |n, _, _| {
        if n == 0 {
            return json!({"status":"ok"});
        }
        json!({"data":[{"id":"nano","family":"nano","remote_count":1,"moenet_session":SESSION,
            "moenet_pilot":1,"max_output":256000,"context_length":1048576,"body_bytes":16777216}]})
    });
    let e = service(&url, &config()).unwrap_err();
    server.join().unwrap();
    assert!(e.contains("max_output"), "{e}");
}

#[test]
fn only_a_declared_deadline_ends_a_turn() {
    assert!(timeout(&json!({"timeoutMs":null})).unwrap().is_none());
    assert!(timeout(&json!({})).is_err());
    assert!(timeout(&json!({"timeoutMs":0})).is_err());
    assert_eq!(
        timeout(&json!({"timeoutMs":5})).unwrap(),
        Some(Duration::from_millis(5))
    );
    // Without one the client waits through a silence. Here a short one.
    let (url, server) = mock(1, |_, _, _| {
        thread::sleep(Duration::from_millis(300));
        json!({"late":true})
    });
    let addr = http::address(&url).unwrap();
    assert_eq!(request(addr, "/x", None, None).unwrap()["late"], true);
    server.join().unwrap();
}

#[test]
fn stale_services_invalid_bills_and_timeouts_cannot_earn_credit() {
    for fault in 0..4 {
        let (url, server) = mock(
            if matches!(fault, 0 | 3) { 1 } else { 2 },
            move |i, _, _| {
                if i == 0 {
                    if fault == 3 {
                        thread::sleep(Duration::from_millis(250));
                    }
                    return estimate(if fault == 0 { 6 } else { 7 }, 1048576);
                }
                let mut a = answer(0, 7);
                match fault {
                    1 => a["moenet_session"] = "a".repeat(32).into(),
                    2 => a["usage"]["completion_tokens_details"]["control_tokens"] = 2.into(),
                    _ => unreachable!(),
                }
                a
            },
        );
        let item = json!({"id":"one","turns":["q"],"nanoInput":7});
        let mut c = config();
        if fault == 3 {
            c["timeoutMs"] = 100.into()
        }
        let x = run(&url, &c, &target(), &item, |_| {
            panic!("invalid response saved")
        })
        .unwrap();
        assert_eq!(x["status"], if fault == 3 { "timeout" } else { "error" });
        assert!(x["serviceUsd"].is_null());
        assert!(!x.to_string().contains(HIDDEN));
        server.join().unwrap();
    }
}

#[test]
fn a_finished_long_answer_is_saved_once_and_a_write_failure_stops_the_run() {
    let item = json!({"id":"register","turns":["records"],"nanoInput":247904});
    for failed in [false, true] {
        let (url, server) = mock(2, |n, _, _| {
            if n == 0 {
                return estimate(247904, 1048576);
            }
            let mut a = answer(9, 247904);
            a["choices"][0]["message"]["content"] = "word".repeat(181307).into();
            a["usage"]["completion_tokens"] = 181311.into();
            a["usage"]["total_tokens"] = 429215.into();
            a["usage"]["completion_tokens_details"]["visible_tokens"] = 181307.into();
            a
        });
        let mut saved = 0;
        let result = run(&url, &config(), &target(), &item, |_| {
            saved += 1;
            if failed {
                Err("storage unavailable".into())
            } else {
                Ok(())
            }
        });
        server.join().unwrap();
        assert_eq!(saved, 1);
        if failed {
            assert_eq!(result.unwrap_err(), "storage unavailable");
            continue;
        }
        let result = result.unwrap();
        assert_eq!(result["status"], "complete");
        assert_eq!(result["usage"][0]["visible"], 181307);
        assert_eq!(result["responses"][0].as_str().unwrap().len(), 4 * 181307);
    }
}

#[test]
fn flash_calls_pin_negotiated_precision_and_omit_private_fields() {
    let mut service = target();
    service["family"] = json!("flash");
    let project_one = |a: &Value| {
        let mut call = json!({"turn":1,"input":100,"room":512});
        project(a, &service, &mut call).map(|_| call)
    };
    let mut a = answer(1, 100);
    assert!(project_one(&a).is_err());
    a["moenet"]["remote_prompt"] = json!([{
        "first":3,"end":50,"frame_rows":16,"worker_tile_rows":32,"effective_tile_rows":32,
        "window_frames":1,"tile_window_frames":2,"link_format":"int8","feature_format":"float32",
        "attention":"exact","residual_only":true,"address":"private"
    }]);
    let call = project_one(&a).unwrap();
    assert_eq!(call["remotePrompt"][0]["effective_tile_rows"], 32);
    assert!(call["remotePrompt"][0].get("address").is_none());
    for (field, value) in [
        ("frame_rows", json!(32)),
        ("effective_tile_rows", json!(64)),
        ("attention", json!("precise")),
        ("tile_window_frames", json!(1)),
        ("residual_only", json!(false)),
        ("feature_format", json!("int8")),
    ] {
        let mut bad = a.clone();
        bad["moenet"]["remote_prompt"][0][field] = value;
        assert!(project_one(&bad).is_err(), "{field}");
    }
}

#[test]
fn reports_require_exact_session_sequence_and_matching_sites() {
    let mut call = json!({"turn":1,"input":100,"room":1048476});
    let a = answer(1, 100);
    project(&a, &target(), &mut call).unwrap();
    let mut t = target();
    t["calls"] = json!([call]);
    let study =
        json!({"rows":[{"id":"one","execution":{"diagnostics":{"mode":"rust","telemetry":t}}}]});
    let row = json!({"seq":1,"prompt":100,"output":5,"reused":0,"prompt_ms":13,"output_ms":20,"finish":"stop","draft":[1,2,1]});
    let report = json!({"version":1,"session":"a".repeat(32),
        "coordinator":{"moenet_session":SESSION,"reason":"done","context":1048576,"answers":[row],"ranges":[{"first":4,"end":23}]},
        "workers":[{"part":{"first":4,"end":23,"reason":"done"}}]});
    assert_eq!(join(&study, &report).unwrap()["complete"], true);
    let mut missing = report.clone();
    missing["workers"][0] = "no-answer".into();
    assert_eq!(join(&study, &missing).unwrap()["missingWorkers"], 1);
    missing["coordinator"]["answers"] = json!([]);
    assert_eq!(join(&study, &missing).unwrap()["matched"], 0);
    for (p, v) in [
        ("/coordinator/moenet_session", json!("b".repeat(32))),
        ("/coordinator/answers/0/prompt_ms", json!(14)),
        ("/coordinator/answers", json!([row, row])),
        ("/workers/0/part/end", json!(24)),
    ] {
        let mut changed = report.clone();
        *changed.pointer_mut(p).unwrap() = v;
        assert!(join(&study, &changed).is_err(), "{p}");
    }
}

#[test]
fn only_numeric_loopback_origins_are_accepted() {
    for origin in [
        "https://example.invalid",
        "http://localhost:8000",
        "http://127.0.0.2:8000",
        "http://127.0.0.1:8000/path",
        "http://user@127.0.0.1:8000",
    ] {
        assert!(http::address(origin).is_err());
    }
    assert!(http::address("http://127.0.0.1:8600/").is_ok());
    assert!(http::address("http://[::1]:8600").is_ok());
}
