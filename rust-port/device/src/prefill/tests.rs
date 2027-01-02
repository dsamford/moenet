use super::{
    queue,
    wire::{Action, Reader},
    *,
};
use std::{
    io::Cursor,
    sync::{Arc, Mutex},
};

#[path = "flash_tests.rs"]
mod flash;

pub(super) fn settings() -> Settings {
    Settings {
        block: 3,
        capacity: 1048576,
        tile: 16,
        rollback: 7,
        cross_batch: false,
        prompt: 64,
        marks: false,
        stride: 3,
        cap: 64,
        timing: false,
        flags: 0,
        remote: None,
        offer: None,
    }
}

pub(super) fn message(seq: u32, pos: u32, rows: u32) -> Vec<u8> {
    let (tag, packed) = if pos < 65536 {
        (0x3147534d, pos << 16 | rows)
    } else {
        (0x3247534d, pos << 6 | (rows - 1))
    };
    let mut b = words([tag, seq, 3, packed]);
    for k in 0..rows * 3 {
        b.extend(((seq * 100 + k) as f32).to_le_bytes());
    }
    b
}
fn frame(next: Result<Option<wire::Input>>) -> wire::Frame {
    match next {
        Ok(Some(wire::Input::Frame(f))) => f,
        _ => panic!("expected a frame"),
    }
}
fn words(a: [u32; 4]) -> Vec<u8> {
    a.into_iter().flat_map(u32::to_le_bytes).collect()
}

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<u8>>>);
impl Write for Capture {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn readiness_keeps_original_tile_and_layer_count() {
    let s = settings();
    let h = s.ready(Family::Flash, 3, 0xabcd12345678);
    assert_eq!(&h[..16], words([0x34474452, 3, 1048576, 7 << 16 | 16 << 8]));
    assert_eq!(
        u64::from_le_bytes(h[16..].try_into().unwrap()),
        0xabcd12345678
    );
    let old = Settings {
        tile: 8,
        rollback: 3,
        cross_batch: true,
        ..s
    };
    assert_eq!(
        &old.ready(Family::Nano, 4, 0)[..16],
        words([0x33474452, 4, 1048576, 4])
    );
}

#[test]
fn admission_shrinks_to_real_arena_and_propagates_baseline_failures() {
    let mut calls = vec![];
    assert_eq!(
        fit(1024, 16, |w| {
            calls.push(w);
            if w > 128 {
                Err("arena".into())
            } else {
                Ok(123)
            }
        })
        .unwrap(),
        (128, 123)
    );
    assert_eq!(calls, [1024, 512, 256, 128]);
    assert_eq!(fit(32, 16, |_| Err("OOM".into())), Err("OOM".into()));
}

#[test]
fn reject_invalid_shapes_and_inconsistent_plans() {
    for (family, end, files) in [("nano", 5, 1), ("flash", 4, 3)] {
        let mut v = serde_json::json!({"family":family,"shards":vec![serde_json::json!({"file":"a","sha256":"b"});files],
            "stage":{"first":3,"end":end,"device":{"backend":"cuda","index":0,"product":"GPU","budget_mib":9000}},
            "capacity":4096,"rows":16,"rollback":7,"prompt_tokens":2048,
            "prefillWindowRows":2048,"depth":"auto","available_bytes":1u64<<36,"peers":[{"v":1,"rows":1024}]});
        let negotiate = |v: serde_json::Value| {
            serde_json::from_value::<Admission>(v)
                .unwrap()
                .negotiate(2048)
        };
        let (_, w, _, n) = negotiate(v.clone()).unwrap();
        assert_eq!((w.depth, n), (64, end - 3));
        for (key, bad) in [
            ("capacity", 4097),
            ("rows", 64),
            ("rollback", 9),
            ("prompt_tokens", 4097),
        ] {
            let mut other = v.clone();
            other[key] = bad.into();
            assert!(negotiate(other).is_err());
        }
        v["stream_marks"] = true.into();
        assert!(negotiate(v).is_err());
    }
}

#[cfg(feature = "qualification")]
fn nano_admission() -> serde_json::Value {
    let pin = "ab".repeat(32);
    serde_json::json!({
        "family":"nano","shards":[{"file":"a","sha256":pin}],
        "stage":{"first":3,"end":38,"device":{"backend":"hip","index":0,"product":"GPU","budget_mib":9000}},
        "capacity":4096,"rows":16,"rollback":7,"prompt_tokens":2048,"available_bytes":1u64<<36,"peers":[]
    })
}

#[cfg(feature = "qualification")]
#[test]
fn residual_only_requires_a_pinned_nano_admission() {
    let mut v = nano_admission();
    let plan = |v: &serde_json::Value| serde_json::from_value::<Admission>(v.clone()).unwrap();
    assert!(plan(&v).readout_contract(Family::Nano).unwrap().is_none());
    v["residual_only"] = true.into();
    assert!(plan(&v).negotiate(2048).is_err());
    v["dflash2_target_sha256"] = "01".repeat(32).into();
    assert!(plan(&v).negotiate(2048).is_err());
    v["dflash2_target_sha256"] = v["shards"][0]["sha256"].clone();
    assert!(plan(&v).negotiate(2048).is_ok());
    assert_eq!(
        plan(&v)
            .readout_contract(Family::Nano)
            .unwrap()
            .unwrap()
            .mask,
        0
    );
    assert!(plan(&v).readout_contract(Family::Flash).is_err());
    let mut generic = v.clone();
    generic["target_sha256"] = v["dflash2_target_sha256"].clone();
    assert!(plan(&generic).negotiate(2048).is_err());
    generic["dflash2_target_sha256"] = serde_json::Value::Null;
    let hello = |v| {
        plan(v)
            .negotiate(2048)
            .unwrap()
            .2
            .remote
            .unwrap()
            .hello(2048, 5)
    };
    assert_eq!(hello(&generic), hello(&v));
    v["residual_only"] = false.into();
    assert_eq!(
        plan(&v)
            .readout_contract(Family::Nano)
            .unwrap()
            .unwrap()
            .mask,
        15
    );
}

#[cfg(feature = "qualification")]
#[test]
fn remote_formats_require_pins_and_honor_explicit_overrides() {
    use stage::remote_wire::{Contract, FeatureFormat::Int8};
    let admit = |v: &serde_json::Value| {
        serde_json::from_value::<Admission>(v.clone())
            .map_err(|e| e.to_string())?
            .readout_contract(Family::Nano)
    };
    let mut v = nano_admission();
    for (key, value) in [
        ("feature_format", "int8"),
        ("link_format", "int8"),
        ("network", "wan"),
    ] {
        let mut unpinned = v.clone();
        unpinned[key] = value.into();
        assert!(admit(&unpinned).is_err());
    }
    v["dflash2_target_sha256"] = v["shards"][0]["sha256"].clone();
    for key in ["network", "feature_format", "link_format"] {
        let mut bad = v.clone();
        bad[key] = "invalid".into();
        assert!(admit(&bad).is_err());
    }
    let raw = Contract::new(3, 38, &"ab".repeat(32)).unwrap();
    let int8 = raw.with_format(Int8).unwrap();
    let check = |v: &serde_json::Value, expected: Contract| {
        let actual = admit(v).unwrap().unwrap();
        assert_eq!(actual.hello(64, 2), expected.hello(64, 2));
        assert_eq!(
            actual.request_size(16).unwrap(),
            expected.request_size(16).unwrap()
        );
        assert_eq!(
            actual.reply_size(16).unwrap(),
            expected.reply_size(16).unwrap()
        );
    };
    check(&v, raw);
    v["network"] = "lan".into();
    check(&v, raw);
    v["network"] = "wan".into();
    check(&v, int8.with_link(Int8).unwrap());
    let mut control = v.clone();
    control["residual_only"] = true.into();
    check(
        &control,
        raw.with_mode(true, false).unwrap().with_link(Int8).unwrap(),
    );
    v["feature_format"] = "float32".into();
    check(&v, raw.with_link(Int8).unwrap());
    v["link_format"] = "float32".into();
    check(&v, raw);
    v["feature_format"] = "int8".into();
    check(&v, int8);
    v["residual_only"] = true.into();
    assert!(admit(&v).is_err());
}

#[test]
fn strict_sequence_window_finiteness_and_truncation() {
    let first = message(1, 0, 16);
    for bad in [
        message(1, 16, 16),
        message(2, 17, 1),
        message(2, 8, 3),
        message(2, 16, 17),
        words([0x3247534d, 2, 3, 16 << 6]),
        words([0x3147534d, 2, 3, 16 << 16]),
        words([0x3147534d, 2, 4, 16 << 16 | 1]),
        vec![1],
        words([0x3147534d, 2, 3, 16 << 16 | 1]),
        {
            let mut b = message(2, 16, 1);
            b[16..20].copy_from_slice(&f32::NAN.to_le_bytes());
            b
        },
    ] {
        let mut reader = Reader::new(Cursor::new([first.clone(), bad].concat()), settings());
        assert!(reader.next(vec![]).unwrap().is_some());
        assert!(reader.next(vec![]).is_err());
    }
}

#[test]
fn long_positions_and_context_overrun() {
    let mut bytes = Vec::new();
    for k in 0..4097 {
        bytes.extend(message(k + 1, k * 16, 16));
    }
    let mut reader = Reader::new(
        Cursor::new(bytes),
        Settings {
            capacity: 65536,
            ..settings()
        },
    );
    for _ in 0..4096 {
        assert!(reader.next(vec![]).unwrap().is_some());
    }
    assert!(reader.next(vec![]).is_err());
    let mut bytes = Vec::new();
    for k in 0..4097 {
        bytes.extend(message(k + 1, k * 16, 16));
    }
    let mut reader = Reader::new(Cursor::new(bytes), settings());
    for k in 0..4097 {
        assert_eq!(frame(reader.next(vec![])).pos, 16 * k);
    }
}

#[test]
fn data_control_and_resident_boundaries_keep_replies_ordered() {
    let s = Settings {
        marks: true,
        prompt: 0,
        ..settings()
    };
    let mut stream = Vec::new();
    let mut expected = Vec::new();
    let start = |len| words([0x31535845, 1, len, 0]);
    let end = || words([0x31535845, 2, 0, 0]);
    for (i, (p, n)) in [
        (0, 16),
        (0, 16),
        (16, 16),
        (32, 3),
        (35, 16),
        (44, 7),
        (0, 16),
        (16, 16),
    ]
    .into_iter()
    .enumerate()
    {
        if i == 1 {
            stream.extend(start(35));
        }
        if i == 6 {
            stream.extend(end());
            stream.extend(start(32));
        }
        let frame = message(i as u32 + 1, p, n);
        stream.extend(&frame);
        expected.extend(frame);
    }
    stream.extend(end());
    let output = Capture::default();
    let mut calls = vec![];
    queue::run(
        s,
        8,
        Cursor::new(stream),
        output.clone(),
        |action, pos, input| {
            calls.push((action, pos, input.len() / 3));
            Ok(input.to_vec())
        },
    )
    .unwrap();
    assert_eq!(expected, *output.0.lock().unwrap());
    assert_eq!(calls.iter().filter(|c| c.0 == Action::Reset).count(), 3);
    assert_eq!(calls[0], (Action::Reset, 0, 16));
    assert!(calls.contains(&(Action::Append, 32, 3)));
    assert!(calls.contains(&(Action::Append, 35, 16)));
    assert!(calls.contains(&(Action::Rewind, 44, 7)));
    assert!(calls.iter().all(|c| c.2 <= 32));
}

#[test]
fn rejected_draft_ends_eligibility_and_failure_stops_work() {
    let input = [message(1, 0, 16), message(2, 15, 16), message(3, 31, 16)].concat();
    let mut r = Reader::new(Cursor::new(&input), settings());
    assert!(frame(r.next(vec![])).join);
    assert!(!frame(r.next(vec![])).join);
    assert!(!frame(r.next(vec![])).join);
    let mut calls = 0;
    assert!(queue::run(
        settings(),
        4,
        Cursor::new(input),
        Capture::default(),
        |_, _, _| {
            calls += 1;
            Err("poisoned".into())
        }
    )
    .is_err());
    assert_eq!(calls, 1);
}

#[test]
fn no_lookahead_through_unmarked_or_ambiguous_streams() {
    let s = Settings {
        marks: true,
        prompt: 0,
        ..settings()
    };
    for marks in [vec![[2, 0]], vec![[1, 16], [1, 16]], vec![[1, 128]]] {
        let payload: Vec<u8> = marks
            .into_iter()
            .flat_map(|[kind, n]| words([0x31535845, kind, n, 0]))
            .collect();
        assert!(Reader::new(Cursor::new(payload), s).next(vec![]).is_err());
    }
    let mut r = Reader::new(Cursor::new(message(1, 0, 16)), s);
    assert!(!frame(r.next(vec![])).join);
}

#[test]
fn rust_sender_and_resident_worker_drain_before_next_request() {
    use std::{
        io::Read,
        sync::mpsc::{sync_channel, Receiver, SyncSender},
        time::Duration,
    };
    struct Sink(SyncSender<Vec<u8>>);
    impl Write for Sink {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            self.0.send(b.to_vec()).unwrap();
            Ok(b.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    struct Source(Receiver<Vec<u8>>, Cursor<Vec<u8>>);
    impl Read for Source {
        fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
            if self.1.position() == self.1.get_ref().len() as u64 {
                match self.0.recv_timeout(Duration::from_secs(5)) {
                    Ok(v) => self.1 = Cursor::new(v),
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return Ok(0),
                    Err(_) => return Err(io::ErrorKind::TimedOut.into()),
                }
            }
            self.1.read(bytes)
        }
    }
    for (family, tile, cap) in [
        (Family::Nano, 16, 64),
        (Family::Flash, 16, 128),
        (Family::Flash, 8, 8),
    ] {
        let s = Settings {
            marks: true,
            prompt: 0,
            tile,
            cap,
            ..settings()
        };
        let local = Offer { v: 1, rows: 2048 };
        let window =
            prefill::negotiate(family, tile, Pipeline::Fixed(16), &[local], local, 2048, 16)
                .unwrap();
        window.check_decoder(tile, 16, 2048).unwrap();
        let (tx, rx) = sync_channel(32);
        let (out, reply) = sync_channel(32);
        let job = std::thread::spawn(move || {
            queue::run(
                s,
                window.depth,
                Source(rx, Cursor::default()),
                Sink(out),
                |_, _, x| Ok(x.to_vec()),
            )
        });
        let mut first = 1;
        for n in [2065, 64, 35] {
            let mut p = prefill::Prompt::new(window, cap, Some(cap), first, n, 4096).unwrap();
            tx.send(words([0x31535845, 1, n, 0])).unwrap();
            while !p.complete() {
                while let Some(f) = p.submit().unwrap() {
                    let mut data = f.header(s.block).unwrap().to_vec();
                    data.extend_from_slice(&message(f.seq, f.position, f.rows)[16..]);
                    tx.send(data).unwrap();
                }
                let h = reply.recv_timeout(Duration::from_secs(5)).unwrap();
                let payload = reply.recv_timeout(Duration::from_secs(5)).unwrap();
                let f = p
                    .collect(s.block, h.as_slice().try_into().unwrap())
                    .unwrap();
                assert_eq!(payload, message(f.seq, f.position, f.rows)[16..]);
                first += 1;
            }
            tx.send(words([0x31535845, 2, n, 0])).unwrap();
        }
        drop(tx);
        job.join().unwrap().unwrap();
    }
}

#[cfg(feature = "qualification")]
#[test]
#[ignore = "requires disposable pinned TLS plans and the transport binary"]
fn distributed_dflash2_loopback() {
    use stage::generate::remote::fixture::{self, Case};
    use stage::remote_wire::{Batch, FLAG};
    use std::sync::mpsc::{sync_channel, Receiver};

    // At depth two, the first validated reply should release one credit.
    // Hold reply 2 until frame 3 reaches the worker, even for joined frames.
    // A sender that waits for both replies before refilling cannot pass.
    struct Paced<W>(W, Option<Receiver<()>>);
    impl<W: Write> Write for Paced<W> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.write(bytes)
        }
        fn flush(&mut self) -> io::Result<()> {
            self.0.flush()?;
            if let Some(third) = self.1.take() {
                third
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .expect("frame 3 must arrive before reply 2");
            }
            Ok(())
        }
    }
    for case in [
        Case::Full,
        Case::ResidualOnly,
        Case::Int8Taps,
        Case::Int8Both,
        Case::Flash,
        Case::FlashInt8,
    ] {
        fixture::exercise(case, move |input, mut output, contract| {
            let offer = control::Offer {
                tile: 64,
                slots: 0,
                chunks: 0,
                precise: false,
            };
            let s = Settings {
                stride: contract.stride() as u32,
                flags: FLAG,
                remote: Some(contract),
                offer: Some(offer),
                ..settings()
            };
            output
                .write_all(&s.ready(contract.family, contract.layers(), 123))
                .and_then(|_| output.write_all(&contract.hello(s.prompt, 4)))
                .and_then(|_| output.write_all(&offer.bytes()))
                .and_then(|_| output.flush())
                .map_err(|_| "readiness")?;
            let mut rewound = false;
            // This listener bridges process stdio (no child). Unlike a spawned
            // worker's pipe, its stdout only closes after both peers finish.
            // Signal end of test input at the exact final request boundary.
            let bytes = 5 * contract.request_size(16)? + 3 * contract.request_size(4)? + 16;
            let input = std::io::Read::take(input, bytes as u64);
            let (seen, third) = sync_channel(1);
            let output = Paced(output, Some(third));
            queue::serve(s, 4, input, output, queue::Links::default(), |job| {
                let queue::Job::Rows(f, x) = job else {
                    return Err("no states here".into());
                };
                if f.pos == 66 {
                    assert_eq!(f.action, Action::Rewind);
                    rewound = true;
                }
                let n = x.len() / contract.stride();
                if (f.pos as usize..f.pos as usize + n).contains(&32) {
                    seen.send(()).unwrap();
                }
                let contract = if f.plain { contract.plain() } else { contract };
                let taps = contract
                    .blocks()
                    .map(|b| {
                        let data = (0..n)
                            .flat_map(|i| fixture::tap_row(b, f.pos as usize + i, rewound, false))
                            .collect();
                        (b, f.pos as usize, data)
                    })
                    .collect();
                let batch = Batch::capture(contract, f.pos, n as u32, taps)?;
                Ok((x.to_vec(), Some(queue::Extra::Taps(batch))))
            })?;
            assert!(rewound);
            Ok(())
        });
    }
}

#[test]
fn a_named_tile_is_one_computation_and_states_keep_their_order() {
    let offer = control::Offer {
        tile: 64,
        slots: 2,
        chunks: 0,
        precise: false,
    };
    let s = Settings {
        prompt: 0,
        cap: 16,
        offer: Some(offer),
        ..settings()
    };
    let save = |slot, pos| Control::Save { slot, pos };
    let mut stream = vec![];
    let mut replies = vec![];
    let mut seq = 0;
    let mut send = |c: Option<Control>, frames: &[(u32, u32)]| {
        if let Some(c) = c {
            seq += 1;
            stream.extend(c.bytes(seq));
        }
        for &(pos, rows) in frames {
            seq += 1;
            let m = message(seq, pos, rows);
            stream.extend(&m);
            replies.extend(m);
        }
    };
    send(
        Some(Control::Tile {
            rows: 37,
            plain: false,
        }),
        &[(0, 16), (16, 16), (32, 5)],
    );
    send(Some(save(1, 37)), &[(37, 3), (38, 2)]);
    send(Some(Control::Restore { slot: 1, pos: 37 }), &[]);
    send(
        Some(Control::Tile {
            rows: 20,
            plain: false,
        }),
        &[(37, 16), (53, 4)],
    );
    send(Some(Control::Drop { slot: 1 }), &[(57, 1)]);
    let input = stream.clone();
    let output = Capture::default();
    let mut log = vec![];
    queue::serve(
        s,
        1,
        Cursor::new(stream),
        output.clone(),
        queue::Links::default(),
        |job| match job {
            queue::Job::Rows(f, x) => {
                log.push(format!("{:?} {} {}", f.action, f.pos, x.len() / 3));
                Ok((x.to_vec(), None))
            }
            queue::Job::State(c) => {
                log.push(format!("{c:?}"));
                Ok((vec![], None))
            }
        },
    )
    .unwrap();
    assert_eq!(
        log,
        [
            "Reset 0 37",
            "Save { slot: 1, pos: 37 }",
            "Append 37 3",
            "Rewind 38 2",
            "Restore { slot: 1, pos: 37 }",
            "Append 37 20",
            "Drop { slot: 1 }",
            "Append 57 1",
        ]
    );
    assert_eq!(*output.0.lock().unwrap(), replies);
    // Every cut of the input ends in an error, except between two messages
    // outside a tile. No cut waits or computes a part of a tile.
    for end in 0..input.len() {
        let mut rows = vec![];
        let result = queue::serve(
            s,
            1,
            Cursor::new(input[..end].to_vec()),
            io::sink(),
            queue::Links::default(),
            |job| match job {
                queue::Job::Rows(f, x) => {
                    rows.push((f.pos, x.len() / 3));
                    Ok((x.to_vec(), None))
                }
                queue::Job::State(_) => Ok((vec![], None)),
            },
        );
        let first = 16 + 3 * 16 + 37 * 12;
        assert_eq!(rows.is_empty(), end < first, "{end}");
        assert!(end == 0 || end >= first || result.is_err(), "{end}");
    }
}

#[test]
fn control_messages_need_an_offer_and_rising_numbers() {
    let offer = control::Offer {
        tile: 64,
        slots: 1,
        chunks: 0,
        precise: false,
    };
    let read = |offer, parts: &[Vec<u8>]| {
        let s = Settings {
            prompt: 0,
            offer,
            ..settings()
        };
        let mut reader = Reader::new(Cursor::new(parts.concat()), s);
        loop {
            match reader.next(vec![]) {
                Ok(Some(_)) => (),
                Ok(None) => return true,
                Err(_) => return false,
            }
        }
    };
    let tile = |seq| {
        Control::Tile {
            rows: 32,
            plain: false,
        }
        .bytes(seq)
    };
    let frames = [message(2, 0, 16), message(3, 16, 16)].concat();
    assert!(read(Some(offer), &[tile(1), frames.clone()]));
    assert!(!read(None, &[tile(1), frames.clone()]));
    assert!(!read(Some(offer), &[tile(2), frames.clone()]));
    assert!(!read(Some(offer), &[tile(1), message(2, 0, 16)]));
    assert!(!read(
        Some(offer),
        &[tile(1), message(2, 0, 16), message(3, 15, 16)]
    ));
    assert!(!read(
        Some(offer),
        &[frames, Control::Save { slot: 0, pos: 16 }.bytes(4)]
    ));
}

/// A worker whose card only waits, for `prompts_fill_simulated_links`. The
/// test program writes to standard output itself, so frames go to file 3.
#[cfg(all(unix, feature = "qualification"))]
#[test]
#[ignore = "started by another test"]
fn worker_with_a_waiting_card() {
    use crate::stage::{generate::answer::remote::line::timed, remote_wire::Batch};
    use std::io::Write;
    let Some(first) = std::env::var_os("MOENET_TEST_FIRST") else {
        return;
    };
    let contract = timed::contract(first.to_str().unwrap().parse().unwrap());
    let offer = control::Offer {
        tile: 1024,
        slots: 4,
        chunks: 0,
        precise: false,
    };
    let s = Settings {
        block: contract.first,
        capacity: 1 << 17,
        prompt: 0,
        stride: 9216,
        cap: 1024,
        flags: crate::stage::remote_wire::FLAG,
        remote: Some(contract),
        offer: Some(offer),
        ..settings()
    };
    let mut out = std::fs::OpenOptions::new()
        .write(true)
        .open("/dev/fd/3")
        .unwrap();
    out.write_all(&s.ready(Family::Nano, contract.layers(), 1))
        .unwrap();
    out.write_all(&contract.hello(0, 128)).unwrap();
    out.write_all(&offer.bytes()).unwrap();
    queue::serve(
        s,
        128,
        std::io::stdin(),
        out,
        queue::Links::default(),
        |job| match job {
            queue::Job::Rows(f, x) => {
                let rows = x.len() / 9216;
                let ms = timed::COST * 9. * rows as f64;
                std::thread::sleep(std::time::Duration::from_secs_f64(ms / 1e3));
                let none = Batch::capture(contract, f.pos, rows as u32, vec![])?;
                Ok((x.to_vec(), Some(queue::Extra::Taps(none))))
            }
            queue::Job::State(_) => Ok((vec![], None)),
        },
    )
    .unwrap();
}
#[cfg(all(unix, feature = "qualification"))]
#[test]
fn several_tiles_are_on_their_way_to_a_worker() {
    crate::stage::generate::answer::remote::line::timed::tiles_on_the_way(
        "prefill::tests::worker_with_a_waiting_card",
    );
}
/// Real frames and pipes over links with a delay and a rate. It measures time,
/// so it needs a quiet machine. MOENET_LINKSIM is the link simulator.
#[cfg(all(unix, feature = "qualification"))]
#[test]
#[ignore = "needs the link simulator"]
fn prompts_fill_simulated_links() {
    use crate::stage::generate::answer::remote::line::timed;
    let simulator = std::env::var("MOENET_LINKSIM").unwrap();
    for mbit in [265., 187.] {
        let net = timed::Net {
            simulator: &simulator,
            delay: 21.,
            mbit,
            worker: "prefill::tests::worker_with_a_waiting_card",
        };
        for machines in 1..=3 {
            let rate = |serial| timed::speed(&net, machines, 512, 16384, serial);
            let (one, all) = (rate(true), rate(false));
            println!("{machines} machines, {mbit} Mbit/s: {one:.0} -> {all:.0} tokens/s");
            assert!(all > 1.5 * one);
        }
    }
}

// The link may break after any byte. The batches that were complete by then may
// be computed or not, but the next link gets exactly its own answers.
#[test]
fn a_link_lost_anywhere_leaves_nothing_for_the_next_one() {
    use super::pieces::{Input, Output};
    use std::sync::atomic::{AtomicBool, Ordering};
    let offer = stage::remote_wire::control::Offer {
        tile: 64,
        slots: 0,
        chunks: 0,
        precise: false,
    };
    let s = Settings {
        prompt: 0,
        offer: Some(offer),
        ..settings()
    };
    // A tile of 40 rows in three frames, then two short batches.
    let tile = words([0x314c5443, 1, 1, 40]);
    let old = [
        tile,
        message(2, 0, 16),
        message(3, 16, 16),
        message(4, 32, 8),
        message(5, 40, 4),
        message(6, 44, 1),
    ]
    .concat();
    let run = |bytes: &[u8]| {
        let over = Arc::new(AtomicBool::new(false));
        let out = Capture::default();
        let links = queue::Links {
            over: over.clone(),
            ..Default::default()
        };
        let mut seen = vec![];
        let input = Input::new(Cursor::new(bytes.to_vec()), over.clone());
        let r = queue::serve(s, 4, input, Output::new(out.clone()), links, |job| {
            let queue::Job::Rows(f, x) = job else {
                unreachable!()
            };
            seen.push((f.pos, x.len() / 3));
            Ok((x.to_vec(), None))
        });
        let all = out.0.lock().unwrap().clone();
        (r, over.load(Ordering::Acquire), seen, all)
    };
    let pieces = |b: &[u8]| {
        let mut all = vec![];
        for p in b.chunks(50) {
            all.extend((p.len() as u32).to_le_bytes());
            all.extend(p);
        }
        all
    };
    let whole = run(&pieces(&old));
    assert_eq!((&whole.0, whole.1), (&Ok(()), false));
    assert_eq!(whole.2, [(0, 40), (40, 4), (44, 1)]);
    for cut in 0..=old.len() {
        let (r, over, seen, _) = run(&[pieces(&old[..cut]), vec![0; 4]].concat());
        assert_eq!((r, over), (Ok(()), true), "{cut}");
        // Never a part of a tile.
        assert!(whole.2.starts_with(&seen), "{cut}: {seen:?}");
    }
    // A closed pipe in the middle stays an error, and so does a wrong message.
    assert!(run(&pieces(&old[..30])).0.is_err());
    let mut wrong = old.clone();
    wrong[16] ^= 1;
    assert!(run(&[pieces(&wrong), vec![0; 4]].concat()).0.is_err());
}
