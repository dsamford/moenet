use super::*;
use crate::share_files::tests::{model, Dir};
use std::fs;

fn shared(from: &Dir, sha256: Digest) -> Arc<Shared> {
    Arc::new(Shared::open(&options(from, sha256, None)).unwrap())
}

fn options(from: &Dir, sha256: Digest, mbps: Option<u32>) -> Options {
    Options { dir: from.0.clone(), model: crypto::text(sha256), parts: "all".into(), mbps, during: false }
}

fn wants(to: &Dir, sha256: Digest) -> Fetch {
    let (state, worker, model) = (PathBuf::new(), None, crypto::text(sha256));
    Fetch { state, worker, model, parts: "all".into(), to: to.0.clone(), during: false, verify: false }
}

fn same_files(a: &Dir, b: &Dir) {
    for f in ["a.gguf", "b.gguf", "moenet-files.json"] {
        assert!(fs::read(a.0.join(f)).unwrap() == fs::read(b.0.join(f)).unwrap(), "{f}");
    }
    assert_eq!(fs::read_dir(&b.0).unwrap().count(), 3);
}

#[tokio::test]
async fn files_arrive() {
    let ((from, sha256), to) = (model(), Dir::new());
    let (a, b) = io::duplex(1 << 16);
    let (r, w) = io::split(a);
    let (f, got) = (wants(&to, sha256), Cell::new(false));
    let (gave, took) = tokio::join!(
        give(r, w, Ok(shared(&from, sha256)), &|| false),
        take(b, &f, sha256, &got, async || false));
    gave.unwrap();
    assert!(took.unwrap().1 == [0, 1] && got.get());
    same_files(&from, &to);
}

/// The owner's limit is for all transfers together.
#[tokio::test]
async fn two_transfers_share_the_limit() {
    let (from, sha256) = model();
    for bad in [0, 100_001] {
        assert!(Shared::open(&options(&from, sha256, Some(bad))).is_err());
    }
    let all = Arc::new(Shared::open(&options(&from, sha256, Some(100))).unwrap());
    let one = async || {
        let to = Dir::new();
        let (a, b) = io::duplex(1 << 16);
        let (r, w) = io::split(a);
        let (f, got) = (wants(&to, sha256), Cell::new(false));
        let (gave, took) = tokio::join!(
            give(r, w, Ok(all.clone()), &|| false),
            take(b, &f, sha256, &got, async || false));
        gave.unwrap();
        took.unwrap();
        same_files(&from, &to);
    };
    let begin = Instant::now();
    tokio::join!(one(), one());
    // 4 blocks of 4 MiB, apart from the 20 ms that a limit saves up.
    let least = 4. * 4_194_304. * 8. / 100e6 - 0.02;
    assert!(begin.elapsed().as_secs_f64() > least);
}

/// Neither side moves a block while it is busy, and both go on afterwards.
#[tokio::test]
async fn a_session_pauses_both_sides() {
    let paused = async |who: usize| {
        let ((from, sha256), to) = (model(), Dir::new());
        let (a, b) = io::duplex(1 << 16);
        let (r, w) = io::split(a);
        let (f, got, busy) = (wants(&to, sha256), Cell::new(false), [AtomicBool::new(who == 0), AtomicBool::new(who == 1)]);
        let on = |i: usize| busy[i].load(Ordering::Relaxed);
        let session = async {
            // Longer than a silent connection may last.
            sleep(Duration::from_secs(18)).await;
            assert!(!got.get());
            busy[who].store(false, Ordering::Relaxed);
        };
        let gives = || on(0);
        let (gave, took, ()) = tokio::join!(
            give(r, w, Ok(shared(&from, sha256)), &gives),
            take(b, &f, sha256, &got, async || on(1)),
            session);
        gave.unwrap();
        took.unwrap();
        same_files(&from, &to);
    };
    tokio::join!(paused(0), paused(1));
}

/// The one who asks starts a session while its questions are on their way.
#[tokio::test]
async fn a_hold_stops_blocks_that_were_asked_for() {
    let (from, sha256) = model();
    let (a, b) = io::duplex(1 << 20);
    let (r, w) = io::split(a);
    let asks = async {
        let (mut r, mut w) = io::split(b);
        let file = crypto::text(crypto::sha(&fs::read(from.0.join("b.gguf")).unwrap()));
        put(&mut w, &Ask::Open { version: VERSION, model: crypto::text(sha256) }).await.unwrap();
        for _ in 0..2 {
            r = message(r).await.0;
        }
        put(&mut w, &Ask::Hold { on: true }).await.unwrap();
        put(&mut w, &Ask::Block { file, index: 0 }).await.unwrap();
        let mut reply = Box::pin(block(r, 100));
        assert!(timeout(Duration::from_secs(2), &mut reply).await.is_err());
        put(&mut w, &Ask::Hold { on: false }).await.unwrap();
        assert_eq!(reply.await.1.unwrap().1.len(), 100);
        put(&mut w, &Ask::Done {}).await.unwrap();
    };
    let (gave, ()) = tokio::join!(give(r, w, Ok(shared(&from, sha256)), &|| false), asks);
    gave.unwrap();
}

/// Somebody who asks for more than it may.
#[tokio::test]
async fn a_hostile_asker_gets_nothing_else() {
    let (from, sha256) = model();
    let good = crypto::text(crypto::sha(&fs::read(from.0.join("b.gguf")).unwrap()));
    let open = |m: &str| json!({"op": "open", "version": 1, "model": m});
    let ask = |f: &str, i: u64| json!({"op": "block", "file": f, "index": i});
    let model = crypto::text(sha256);
    let many: Vec<_> = (0..12).map(|_| ask(&good, 0)).collect();
    let cases: Vec<(&str, Vec<Value>)> = vec![
        ("invalid control message", vec![json!({"op": "open", "version": 1, "model": model, "dir": "/etc"})]),
        ("expected a model first", vec![ask(&good, 0)]),
        ("second model", vec![open(&model), open(&model)]),
        ("isn't shared", vec![open(&model), ask(&crypto::text(crypto::sha(b"private")), 0)]),
        ("isn't shared", vec![open(&model), ask(&good, 1)]),
        ("isn't shared", vec![open(&model), ask(&good, u64::MAX)]),
        ("64 lowercase", vec![open(&model), ask("../secret.txt", 0)]),
        ("too many blocks", [vec![open(&model), json!({"op": "hold", "on": true})], many].concat()),
    ];
    for (why, messages) in cases {
        let (a, mut b) = io::duplex(1 << 20);
        let (r, w) = io::split(a);
        for m in &messages {
            put(&mut b, m).await.unwrap();
        }
        let e = timeout(Duration::from_secs(5), give(r, w, Ok(shared(&from, sha256)), &|| false)).await.unwrap().unwrap_err();
        let good = e.to_string().contains(why) || why.starts_with("64") && crypto::digest("../secret.txt").err().unwrap().to_string() == e.to_string();
        assert!(good, "{why}: {e}");
    }
    for (version, m, share, why) in [
        (1, "a".repeat(64), true, Why::NotShared),
        (1, model.clone(), false, Why::NotShared),
        (2, model.clone(), true, Why::Version),
    ] {
        let (a, mut b) = io::duplex(1 << 16);
        let (r, w) = io::split(a);
        put(&mut b, &json!({"op": "open", "version": version, "model": m})).await.unwrap();
        let s = if share { Ok(shared(&from, sha256)) } else { Err(Why::NotShared) };
        give(r, w, s, &|| false).await.unwrap();
        let (b, m) = message(b).await;
        let o: Opened = wire::parse(&m.unwrap()).unwrap();
        assert!(o.refused == Some(why) && o.files.is_empty());
        assert!(message(b).await.1.is_err());
    }
}

/// Somebody who sends what nobody asked for.
#[tokio::test]
async fn a_hostile_giver_leaves_no_file() {
    let (from, sha256) = model();
    let text = fs::read(from.0.join("moenet-files.json")).unwrap();
    let opened = json!({"files": [0, 1]});
    let zero = vec![0; 64 << 10];
    let block = |b: &[u8]| json!({"sha256": crypto::text(crypto::sha(b))});
    for (why, list, head, pieces) in [
        ("another list", b"{}".to_vec(), block(b""), vec![]),
        ("longer than its file", text.clone(), block(b""), [vec![zero.clone(); 63], vec![zero[1..].to_vec(), zero.clone()]].concat()),
        ("arrived damaged", text.clone(), block(b""), vec![zero.clone(); 64]),
        ("can't read", text.clone(), json!({"sha256": null}), vec![]),
        ("invalid control message", text.clone(), json!({"sha256": "a", "path": "/"}), vec![]),
    ] {
        let to = Dir::new();
        let (mut a, b) = io::duplex(8 << 20);
        put(&mut a, &opened).await.unwrap();
        wire::frame(&mut a, &list).await.unwrap();
        put(&mut a, &head).await.unwrap();
        for p in pieces {
            wire::frame(&mut a, &p).await.unwrap();
        }
        let (f, got) = (wants(&to, sha256), Cell::new(false));
        let e = take(b, &f, sha256, &got, async || false).await.err().unwrap();
        assert!(e.to_string().contains(why), "{why}: {e}");
        assert!(!to.0.join("a.gguf").exists() && !to.0.join("b.gguf").exists());
    }
}

/// The coordinator's records: who may fetch, one at a time, and every end.
#[tokio::test]
async fn the_owner_decides_who_gets_files() {
    let (from, sha256) = model();
    let desk = Rc::new(Desk::default());
    let share = |workers: &str| {
        let order = json!({"op": "share", "dir": from.0, "model": crypto::text(sha256), "parts": "all", "mbps": null, "during": false, "workers": workers});
        command(&desk, order)
    };
    assert!(desk.files.for_worker(1).is_err());
    share(&format!("{},{}", crypto::code_text(1), crypto::code_text(2))).unwrap();
    assert!(desk.files.for_worker(1).is_ok() && desk.files.for_worker(3).is_err());
    assert!(share("everybody").is_err() && desk.files.for_worker(3).is_err());
    share("all").unwrap();
    assert!(desk.files.for_worker(3).is_ok());
    let ends = async |r: oneshot::Receiver<()>| timeout(Duration::from_secs(1), r).await.is_ok();
    let (place, r) = enter(&desk, 1, true).unwrap();
    assert!(enter(&desk, 1, false).is_none() && enter(&desk, 2, true).is_some());
    gone(&desk, 1);
    assert!(ends(r).await);
    // The old place must not take the new one's.
    let (_new, r) = enter(&desk, 1, true).unwrap();
    drop(place);
    assert!(enter(&desk, 1, true).is_none());
    let (_serve, mut other) = enter(&desk, 2, false).unwrap();
    command(&desk, json!({"op": "unshare"})).unwrap();
    assert!(ends(r).await && desk.files.for_worker(1).is_err());
    // What this side fetches goes on.
    assert!(other.try_recv() == Err(oneshot::error::TryRecvError::Empty));
    stop(&desk);
    assert!(ends(other).await);
    let (_a, b) = io::duplex(64);
    assert!(brought(desk, b, 1, Duration::from_secs(9)).await.unwrap_err().to_string().contains("nobody asked"));
}

#[test]
fn a_session_is_seen_by_other_programs() {
    let d = Dir::new();
    fs::create_dir(state::folder(&d.0)).unwrap();
    assert!(!in_session(&d.0));
    let r = running(&d.0).unwrap();
    assert!(in_session(&d.0) && in_session(&d.0));
    drop(r);
    assert!(!in_session(&d.0));
}
