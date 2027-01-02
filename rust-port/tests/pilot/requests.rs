//! CPU-only checks with the runner's actual requests and the service's tokenizer.
//! Set MOENET_PILOT_VOCAB to the Nano GGUF or the first calibrated Flash
//! shard. Set MOENET_PILOT_FAMILY=flash for the latter. Both are checked
//! against the frozen token counts. Do not silently replace those counts.
//! cargo +1.97.1 test --locked --offline --release --manifest-path rust-port/device/Cargo.toml
//!   --target-dir .cache/pilot-requests --features intel --bin moenet-gpu
//!   -- --ignored pilot_requests --nocapture
//! The final two checks use isolated loopback listeners. No GPU is opened.
use super::{ask, body_mib, converse, Gate, Job, Listener, Shared};
use moenet_pilot::{client, items};
use moenet_reference::tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    env,
    path::Path,
    sync::{atomic::Ordering, mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

fn family() -> String {
    let family = env::var("MOENET_PILOT_FAMILY").unwrap_or_else(|_| "nano".into());
    assert!(matches!(family.as_str(), "nano" | "flash"));
    family
}

fn vocabulary() -> Arc<Tokenizer> {
    let vocab = env::var_os("MOENET_PILOT_VOCAB").expect("set MOENET_PILOT_VOCAB");
    Arc::new(Tokenizer::open(Path::new(&vocab)).expect("pilot tokenizer"))
}

#[test]
#[ignore = "requires the local Nano or Flash vocabulary"]
fn all_pilot_requests_fit() {
    let tok = vocabulary();
    let limits = ask::Limits {
        capacity: 1_000_000,
        output: 256_000,
    };
    let service = json!({"model":"pilot", "session":"a".repeat(32)});
    let all = items().unwrap();
    let mut measured = BTreeMap::new();
    let mut controls = BTreeMap::new();
    let (mut calls, mut keys) = (0, 0);
    let (mut max_body, mut max_window, mut max_output) = (0, 0, 0);
    for item in &all {
        let id = item["id"].as_str().unwrap();
        let turns = item["turns"].as_array().unwrap();
        let caps = item["caps"].as_array().unwrap();
        assert_eq!(turns.len(), caps.len());
        let mut messages = vec![];
        for (i, content) in turns.iter().enumerate() {
            let cap = caps[i].as_u64().unwrap();
            messages.push(json!({"role":"user","content":content}));
            let body = client::body(&service, &messages, cap);
            assert!(body.len() <= body_mib() << 20);
            let ask = ask::parse(
                body.as_bytes(),
                true,
                &tok,
                "pilot",
                service["session"].as_str().unwrap(),
                &limits,
                0,
            )
            .unwrap_or_else(|e| panic!("{id} turn {}: {e:?}", i + 1));
            assert_eq!(ask.cap as u64, cap);
            assert!(ask.sampling.is_none());
            let input = ask.prompt.len();
            if i == 0 {
                assert_eq!(item["nanoInput"], input, "{id}");
                assert!(measured.insert(id, input).is_none());
            } else {
                assert!(ask.newest > measured[id]);
            }
            max_body = max_body.max(body.len());
            max_window = max_window.max(input + ask.cap);
            max_output = max_output.max(ask.cap);
            calls += 1;
            // Later prompt lengths depend on actual replies during inference.
            messages.push(json!({"role":"assistant","content":
               "My provisional decision follows the current record. I will revisit it if certified evidence changes the calculation."}));
        }
        if let Some(n) = item["answerWithBos"].as_u64() {
            let key = item["expected"].as_str().unwrap();
            assert_eq!(tok.encode(key, true, false).unwrap().len() as u64, n);
            assert!(n <= item["cap"].as_u64().unwrap());
            keys += 1;
        }
    }
    for item in &all {
        if let Some(parent) = item["parent"].as_str() {
            assert_eq!(measured[parent], item["nanoInput"]);
            *controls.entry(parent).or_insert(0) += 1;
        }
    }
    assert_eq!(
        (calls, measured.len(), controls.len(), keys),
        (222, 142, 6, 18)
    );
    assert!(controls.values().all(|&n| n == 2));
    assert_eq!((max_window, max_output), (992_980, 256_000));
    println!("Admitted {calls} requests. Largest body {max_body} bytes, largest reservation {max_window} tokens, highest generation cap {max_output}.");
}

fn loopback(slots: usize) -> (Listener, Shared, mpsc::Receiver<Job>) {
    let listener = Listener::open("127.0.0.1:0").unwrap();
    let (jobs, queue) = mpsc::sync_channel(slots);
    let shared = Shared {
        tok: vocabulary(),
        gate: Gate {
            hosts: listener.hosts().unwrap(),
            origins: vec![],
            body_bytes: body_mib() << 20,
            timeout: Duration::from_secs(5),
        },
        limits: ask::Limits {
            capacity: 1_048_576,
            output: 256_000,
        },
        model: "pilot".into(),
        family: family(),
        session: "a".repeat(32),
        remote_count: 2,
        jobs,
        ready: true.into(),
        share: false,
        open: 0.into(),
        count: 0.into(),
        started: 1,
    };
    (listener, shared, queue)
}

// Serve only the requests made by this test and stop when the client finishes.
fn exercise(
    listener: &Listener,
    shared: &Shared,
    action: impl FnOnce(&str, &Value, &Value) + Send,
) {
    match listener {
        Listener::Tcp(socket) => socket.set_nonblocking(true).unwrap(),
        #[cfg(unix)]
        _ => unreachable!(),
    }
    let origin = format!("http://{}", listener.address());
    thread::scope(|scope| {
        let task = scope.spawn(move || {
            let condition = json!({"model":"pilot","family":family(),"remoteCount":2,
                "timeoutMs":60_000,"routeUsdPerHour":30});
            let service = client::service(&origin, &condition).unwrap();
            action(&origin, &condition, &service)
        });
        let start = Instant::now();
        while !task.is_finished() {
            assert!(start.elapsed() < Duration::from_secs(90));
            match listener.accept() {
                Ok(mut c) => {
                    // Windows can inherit the test listener's polling mode.
                    match &c {
                        super::http::Connection::Tcp(socket) => {
                            socket.set_nonblocking(false).unwrap()
                        }
                        #[cfg(unix)]
                        _ => unreachable!(),
                    }
                    converse(&mut c, shared);
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5))
                }
                Err(e) => panic!("{e}"),
            }
        }
        task.join().unwrap();
    });
}

#[test]
#[ignore = "requires the local Nano or Flash vocabulary and loopback sockets"]
fn counting_uses_the_advertised_session_without_starting_an_answer() {
    let (listener, shared, queue) = loopback(0);
    exercise(&listener, &shared, |origin, condition, service| {
        assert_eq!(service["session"], shared.session);
        let all = items().unwrap();
        let longest = all.iter().max_by_key(|i| i["nanoInput"].as_u64()).unwrap();
        let count = client::check(origin, condition, service, longest).unwrap();
        assert_eq!(count["input"], 990_932);
        assert_eq!(count["cap"], 2_048);
        let mut too_large = longest.clone();
        too_large["caps"][0] = json!(10_000);
        assert!(client::check(origin, condition, service, &too_large).is_err());
        let mut stale = service.clone();
        stale["session"] = json!("b".repeat(32));
        assert!(client::check(origin, condition, &stale, &all[0]).is_err());
    });
    assert_eq!(shared.count.load(Ordering::Relaxed), 0);
    assert!(matches!(queue.try_recv(), Err(mpsc::TryRecvError::Empty)));
}

#[test]
#[ignore = "requires the local Nano or Flash vocabulary and loopback sockets"]
fn dispatcher_receives_256000_ids_from_the_native_answer_sink() {
    use super::{Delta, Event, Live, Reply, Sink, Usage};

    // Only the device loop is a stand-in. The real tokenizer, answer sink,
    // HTTP service and client all process the complete 256,000-token answer.
    let (listener, shared, queue) = loopback(1);
    let tok = shared.tok.clone();
    let worker = thread::spawn(move || {
        let job = queue.recv_timeout(Duration::from_secs(60)).unwrap();
        let ask = &job.ask;
        assert_eq!((ask.prompt.len(), ask.cap), (247_904, 256_000));
        let id = tok.encode("X", false, false).unwrap();
        assert_eq!(id.len(), 1);
        let mut live = Live {
            tok: &tok,
            reply: Reply::new(ask.marks, ask.thinking, ask.stops.clone()),
            job: &job,
            fault: None,
        };
        for chunk in vec![id[0]; ask.cap].chunks(7) {
            assert!(live.tokens(chunk));
        }
        let mut rest = Delta::default();
        live.reply.end(&mut rest);
        live.send(rest, &[]);
        let (reasoning, visible) = live.reply.counts();
        assert_eq!((reasoning, visible), (0, ask.cap));
        let usage =
            Usage {
                prompt: ask.prompt.len(),
                reused: 0,
                output: ask.cap,
                reasoning,
                visible,
                prefill: Duration::from_secs(1),
                decode: Duration::from_secs(2),
                rows: [16, 16, 1],
                limited_by: Some(ask.limit),
                remote: if family() == "flash" {
                    [(3, 27), (27, 50)].map(|(first, end)| json!({
                    "first":first, "end":end, "frame_rows":16, "worker_tile_rows":256,
                    "effective_tile_rows":16, "window_frames":8, "tile_window_frames":8,
                    "link_format":"int8", "residual_only":true, "feature_format":"float32",
                    "attention":"exact"
                })).to_vec()
                } else {
                    vec![]
                },
            };
        job.events
            .send(Event::Done {
                finish: "length",
                usage,
            })
            .unwrap();
    });
    exercise(&listener, &shared, |origin, condition, service| {
        let all = items().unwrap();
        let item = all
            .iter()
            .find(|r| r["cap"] == 256_000 && r.get("parent").is_none())
            .unwrap();
        let mut saved = vec![];
        let row = client::run(origin, condition, service, item, |turn| {
            saved.push(turn.clone());
            Ok(())
        })
        .unwrap();
        assert_eq!(row["status"], "truncated");
        assert_eq!(row["usage"][0]["input"], 247_904);
        assert_eq!(row["usage"][0]["visible"], 256_000);
        assert!(row["responses"][0] == "X".repeat(256_000));
        assert_eq!(saved.len(), 1);
        assert!(saved[0]["visible"] == row["responses"][0]);
        let call = &row["diagnostics"]["telemetry"]["calls"][0];
        assert_eq!(saved[0]["call"], *call);
        assert_eq!(call["id"], "chatcmpl-1-0");
        assert_eq!(call["finish"], "length");
        if family() == "flash" {
            let peers = call["remotePrompt"].as_array().unwrap();
            assert_eq!(peers.len(), 2);
            assert_eq!(peers[0]["link_format"], "int8");
            assert_eq!(peers[1]["end"], 50);
        }
        assert_eq!(call["generated"], 256_000);
        assert_eq!(call["prefillMs"], 1_000.);
        assert_eq!(call["decodeMs"], 2_000.);
        assert!(row["serviceUsd"].as_f64().unwrap() > 0.);
    });
    worker.join().unwrap();
    assert_eq!(shared.count.load(Ordering::Relaxed), 1);
}
