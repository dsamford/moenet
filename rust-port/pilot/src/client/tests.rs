use super::*;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::thread;

const SESSION: &str = "1234567890abcdef1234567890abcdef";
const HIDDEN: &str = "private scratch data";

fn target() -> Value {
    json!({"session":SESSION,"family":"nano","model":"nano","remoteCount":1,
        "window":1048576,"output":256000,"bodyBytes":16777216})
}
fn config() -> Value {
    json!({"model":"nano","family":"nano","remoteCount":1,"timeoutMs":120000,"routeUsdPerHour":10})
}
fn estimate(input: u64, cap: u64) -> Value {
    json!({"moenet_session":SESSION,"model":"nano","context_length":1048576,
        "max_output":256000,"prompt_tokens":input,"max_tokens":cap})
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
                "moenet_pilot":1,"max_output":256000,"context_length":1048576,"body_bytes":16777216}]})
        }
        2 | 3 | 5 => {
            assert_eq!(path, "/v1/chat/count");
            last = bytes.to_owned();
            let ask: Value = serde_json::from_slice(bytes).unwrap();
            assert_eq!(ask["moenet_session"], SESSION);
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
            estimate(
                if n == 5 { 117 } else { 91 },
                if n == 5 { 256000 } else { 512 },
            )
        }
        _ => {
            assert_eq!(path, "/v1/chat/completions");
            assert_eq!(bytes, last);
            if n == 4 {
                return answer(0, 91);
            }
            let mut a = answer(1, 117);
            a["choices"][0]["finish_reason"] = "length".into();
            a["choices"][0]["message"]["content"] = "byte".repeat(255996).into();
            a["usage"]["completion_tokens"] = 256000.into();
            a["usage"]["total_tokens"] = 256117.into();
            a["usage"]["completion_tokens_details"]["visible_tokens"] = 255996.into();
            a
        }
    });
    let item = json!({"id":"pair","nanoInput":91,"turns":["first","second"],"caps":[512,256000]});
    let c = config();
    let s = service(&url, &c).unwrap();
    assert_eq!(s, target());
    assert_eq!(check(&url, &c, &s, &item).unwrap()["pendingTurns"], 1);
    let mut records = vec![];
    let capture = run(&url, &c, &s, &item, |e| {
        records.push(e.clone());
        Ok(())
    })
    .unwrap();
    server.join().unwrap();
    assert_eq!(records.len(), 2);
    assert_eq!(capture["status"], "truncated");
    assert_eq!(capture["responses"][1].as_str().unwrap().len(), 4 * 255996);
    assert!(capture["serviceUsd"].as_f64().unwrap() > 0.);
    assert!(!capture.to_string().contains(HIDDEN));
    assert!(!json!(records).to_string().contains(HIDDEN));
}

#[test]
fn prior_turns_are_not_sent_if_the_final_cap_is_impossible() {
    let item = json!({"turns":["first","second"],"caps":[512,256000],"nanoInput":91});
    let mut s = target();
    s["output"] = 4096.into();
    assert!(turns(&s, &item).is_err());
    assert!(window(&target(), 990932, 2048).is_ok());
    assert!(window(&target(), 247904, 256000).is_ok());
    assert!(window(&target(), 744001, 256000).is_err());
    assert!(window(&target(), 100, 256001).is_err());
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
                    return estimate(if fault == 0 { 6 } else { 7 }, 512);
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
        let item = json!({"id":"one","turns":["q"],"caps":[512],"nanoInput":7});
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
    let item = json!({"id":"register","turns":["records"],"caps":[256000],"nanoInput":247904});
    for failed in [false, true] {
        let (url, server) = mock(2, |n, _, _| {
            if n == 0 {
                return estimate(247904, 256000);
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
        let mut call = json!({"turn":1,"input":100,"cap":512});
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
    let mut call = json!({"turn":1,"input":100,"cap":512});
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
