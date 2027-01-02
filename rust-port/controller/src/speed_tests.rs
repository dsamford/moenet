use super::*;
use crate::offer::File;

const IDENTITY: &str = "same engine, model and driver";

fn key(pci: &str, placement: Placement, layers: usize) -> Key {
    Key { family: "nano".into(), backend: "hip".into(), product: "Card".into(), pci: pci.into(), placement, layers, attention: Some(Attention::Exact) }
}

fn record(key: Key, measured: bool, changed_s: u64, prompt: f64, answer: f64) -> Record {
    let sure = |ms| Phase { last: Some(ms), sure: Some(ms) };
    Record { key, identity: IDENTITY.into(), measured, changed_s, prompt: sure(prompt), answer: sure(answer) }
}

fn known(records: Vec<Record>) -> Known {
    let identities = records.iter().map(|r| (r.key.pci.clone(), r.identity.clone())).collect();
    Known(Arc::new(Mutex::new(Inner { records, identities })))
}

fn device(change: Value) -> Device {
    let mut d = json!({"backend": "hip", "index": 0, "product": "Card", "pci": "a", "budget_mib": 9000});
    d.as_object_mut().unwrap().extend(change.as_object().unwrap().clone());
    serde_json::from_value(d).unwrap()
}

#[test]
fn the_sample_has_the_models_own_mix() {
    let all: Vec<usize> = (0..52).collect();
    assert_eq!(sample(Family::Nano, &all[..40]), Some((4..9, 4)));
    assert_eq!(sample(Family::Nano, &all[7..14]), Some((7..12, 4)));
    assert_eq!(sample(Family::Flash, &all), Some((2..6, 3)));
    for file in [&[][..], &[3, 4, 5, 6, 7], &[4, 5, 6, 7, 9], &[30, 31, 32, 33], &[34, 35, 36, 37, 38]] {
        assert_eq!(sample(Family::Nano, file), None, "{file:?}");
    }
}

#[test]
fn two_requests_have_to_agree() {
    let mut p = Phase::default();
    p.learn(1.);
    assert_eq!(p.sure, None);
    p.learn(2.);
    assert_eq!(p.sure, None);
    p.learn(1.9);
    assert_eq!(p.sure, Some(1.95));
    // One slow request changes nothing yet.
    p.learn(5.);
    assert_eq!(p.sure, Some(1.95));
}

#[test]
fn the_owner_then_requests_then_the_measurement() {
    let speed = |prompt, answer| Some(Speed { prompt, answer });
    let own = device(json!({"layer_ms": {"prompt": 9.0, "answer": 9.0}}));
    let d = device(json!({}));
    let k = known(vec![record(key("a", Placement::Whole, 4), true, 9, 1., 2.)]);
    assert_eq!(k.speed(&d, None, Attention::Exact), speed(1., 2.));
    assert_eq!(k.speed(&d, speed(7., 7.), Attention::Exact), speed(7., 7.));
    assert_eq!(k.speed(&own, speed(7., 7.), Attention::Exact), speed(9., 9.));
    assert_eq!(k.speed(&device(json!({"pci": "b"})), None, Attention::Exact), None);
    // Learned, but only one phase, and the newest of two lengths.
    let mut learned = record(key("a", Placement::Whole, 12), false, 5, 0., 3.);
    learned.prompt = Phase { last: Some(8.), sure: None };
    k.lock().records.push(learned);
    assert_eq!(k.of("a", Placement::Whole, None), Some((Speed { prompt: 1., answer: 3. }, Source::Requests)));
    k.lock().records.push(record(key("a", Placement::Whole, 14), false, 6, 4., 5.));
    assert_eq!(k.speed(&d, None, Attention::Exact), speed(4., 5.));
    // With helpers it's another way to use the card.
    assert_eq!(k.of("a", Placement::Split, None), Some((Speed { prompt: 1., answer: 2. }, Source::Measured)));
    let card = |p, a| Speeds { best: Speed { prompt: p, answer: a }, exact: Speed { prompt: 2. * p, answer: a } };
    assert_eq!(slowest(&[card(1., 4.), card(2., 3.)], Attention::Precise), Speed { prompt: 2., answer: 4. });
    assert_eq!(slowest(&[card(1., 4.), card(2., 3.)], Attention::Exact), Speed { prompt: 4., answer: 4. });
}

#[test]
fn a_request_gives_both_phases() {
    let close = |a: Option<f64>, b: f64| assert!((a.unwrap() - b).abs() < 1e-9, "{a:?} {b}");
    // 32 times 16 rows through 4 layers, and 1 and 4 rows weighted.
    let (prompt, answer) = request("segment_request,1:10:2000,4:30:4000,100:1:9000,512:8:12800", 512, 4).unwrap();
    close(prompt, 0.1);
    close(answer, 0.875);
    assert_eq!(request("segment_request,4:7:4000,256:90:1,512:7:12800", 512, 4), Some((None, None)));
    for bad in ["segment_total,1,2,3,0", "segment_request", "segment_request,", "segment_request,4:9", "segment_request,4:9:0", "segment_request,4:9:1:1", "segment_request,x:9:1", "segment_request,5000:9:1"] {
        assert_eq!(request(bad, 512, 4), None, "{bad}");
    }
    assert_eq!(request("segment_request,4:9:1", 512, 0), None);
}

fn folder() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("moenet-speed-{}", report::session().unwrap()));
    std::fs::create_dir(&dir).unwrap();
    dir
}

fn allowed(engine: &File, model: &File, change: Value) -> Allowed {
    let mut a = json!({"engine": engine, "model": model, "device": {"backend": "hip", "index": 0, "product": "Card", "pci": "a", "budget_mib": 9000}, "capacity": 4096, "available_mib": 1});
    a.as_object_mut().unwrap().extend(change.as_object().unwrap().clone());
    serde_json::from_value(a).unwrap()
}

fn asked(first: usize, end: usize) -> Assignment {
    serde_json::from_value(json!({"version": 1, "family": "nano", "target_sha256": "", "first": first, "end": end, "capacity": 4096, "network": "lan", "readouts": false, "path": "auto"})).unwrap()
}

#[tokio::test]
async fn finished_requests_are_kept_for_the_same_identity_only() {
    let dir = folder();
    let none = File { file: "/x".into(), sha256: "0".repeat(64) };
    let mut a = allowed(&none, &none, json!({}));
    a.known = known(vec![record(key("a", Placement::Whole, 4), true, 9, 1., 2.)]);
    // Blocks 4 to 8 are four routed layers.
    let mut l = Learner::new(&dir, &a, &asked(4, 9)).unwrap();
    l.line("segment_total,1,2,3,0");
    l.line("segment_request,4:30:4000,512:8:12800");
    assert_eq!(a.known.of("a", Placement::Whole, None).unwrap().1, Source::Measured);
    l.line("segment_request,4:30:4200,512:7:12800");
    let now = a.known.speed(&a.device[0], None, Attention::Exact).unwrap();
    assert!(now.prompt == 1. && (now.answer - 1.025).abs() < 1e-9, "{now:?}");
    for _ in 0..500 {
        if load(&dir, IDENTITY).first().is_some_and(|r| r.answer.sure.is_some()) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let kept = load(&dir, IDENTITY);
    assert_eq!((kept.len(), kept[0].key.layers, kept[0].measured), (1, 4, false));
    assert!(load(&dir, "another driver").is_empty());
    // A single layer would carry the whole fixed cost of a batch.
    assert!(Learner::new(&dir, &a, &asked(4, 6)).is_none());
    // The owner's number stays, and several cards share one time.
    for change in [json!({"layer_ms": {"prompt": 1, "answer": 1}}), json!({"device": [{"backend": "hip", "index": 0, "product": "Card", "pci": "a", "budget_mib": 1}, {"backend": "hip", "index": 1, "product": "Card", "pci": "b", "budget_mib": 1}]})] {
        let mut b = allowed(&none, &none, change);
        b.known = a.known.clone();
        assert!(Learner::new(&dir, &b, &asked(4, 9)).is_none());
    }
    // The second number may still be on its way to the disk.
    for _ in 0..500 {
        if std::fs::remove_dir_all(&dir).is_ok() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the folder stays");
}

#[cfg(unix)]
#[tokio::test]
async fn an_engine_measures_and_a_stop_or_a_busy_card_keeps_nothing() {
    use std::os::unix::fs::PermissionsExt;
    let (dir, (_tx, stop)) = (folder(), watch::channel(false));
    let exe = dir.join("engine");
    let model = File { file: "/model".into(), sha256: "1".repeat(64) };
    let go = |script: String, stop: watch::Receiver<bool>| {
        std::fs::write(&exe, format!("#!/bin/sh\n[ \"$1\" = speed ] || exit 9\n{script}\n")).unwrap();
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o700)).unwrap();
        let (dir, model, engine) = (dir.clone(), model.clone(), File { file: exe.clone(), sha256: "0".repeat(64) });
        async move {
            let s = Subject { engine: &engine, family: Family::Nano, shards: std::slice::from_ref(&model), layer_files: false, expert_slots: None, device: json!({"backend": "hip"}), attention: None, skip: false };
            let blocks: Vec<usize> = (3..38).collect();
            measure(&dir, &s, &blocks, Some("precise"), stop).await
        }
    };
    // 512 rows of four layers in 64 ms, and a short batch in 8 ms.
    let copy = dir.join("seen");
    let good = format!("cp \"$2\" {}; echo '{{\"rows\":512,\"prompt_ns\":64000000,\"short\":4,\"answer_ns\":8000000}}' > \"$3\"", copy.display());
    assert_eq!(go(good, stop.clone()).await.unwrap(), Some((Speed { prompt: 0.5, answer: 2. }, 4)));
    let plan: Value = state::load(&copy).unwrap();
    assert_eq!((&plan["stages"][0]["first"], &plan["stages"][0]["end"], &plan["tile"], &plan["attention"]), (&json!(4), &json!(9), &json!(512), &json!("precise")));
    for (script, why) in [
        ("echo '{\"prompt_ns\":null,\"answer_ns\":8}' > \"$3\"", "vary too much"),
        ("echo 'expected version, probe or serve' >&2; exit 1", "an older one"),
        ("echo first >&2; echo 'no memory' >&2; exit 1", "no memory"),
    ] {
        let e = go(script.into(), stop.clone()).await.unwrap_err().to_string();
        assert!(e.contains(why), "{e}");
    }
    let (_end, stopped) = watch::channel(true);
    assert_eq!(go("sleep 30 & wait".into(), stopped).await.unwrap(), None);
    // No input file stays behind.
    assert_eq!(std::fs::read_dir(super::dir(&dir)).unwrap().count(), 0);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn another_memory_limit_keeps_the_numbers() {
    let none = File { file: "/x".into(), sha256: "0".repeat(64) };
    let id = |change: Value| {
        let mut device = json!({"backend": "hip", "index": 0, "product": "Card", "pci": "a", "budget_mib": 9000});
        device.as_object_mut().unwrap().extend(change.as_object().unwrap().clone());
        same(&Subject { engine: &none, family: Family::Nano, shards: std::slice::from_ref(&none), layer_files: false, expert_slots: None, device, attention: None, skip: false }, &json!({"product": "Card", "free": 1})).unwrap()
    };
    assert_eq!(id(json!({})), id(json!({"budget_mib": 5000})));
    assert_ne!(id(json!({})), id(json!({"path": "direct"})));
}

#[test]
fn each_kind_of_attention_has_its_number() {
    let of = |kind, layers, measured, prompt| record(Key { attention: kind, ..key("a", Placement::Whole, layers) }, measured, 5, prompt, 1.);
    let (exact, precise) = (Some(Attention::Exact), Some(Attention::Precise));
    let k = known(vec![of(precise, 4, true, 1.)]);
    let prompt = |kind| k.of("a", Placement::Whole, kind).unwrap().0.prompt;
    // Better another kind's number than none.
    assert_eq!((prompt(precise), prompt(exact), k.has("a", Placement::Whole, exact)), (1., 1., false));
    k.lock().records.push(of(exact, 4, true, 2.));
    assert_eq!((prompt(precise), prompt(exact), k.has("a", Placement::Whole, exact)), (1., 2., true));
    k.lock().records.push(of(exact, 14, false, 3.));
    assert_eq!((prompt(precise), prompt(exact)), (1., 3.));
}

/// Nano's blocks are others, so its numbers would be wrong.
#[tokio::test]
async fn flash_is_neither_measured_nor_learned() {
    let (dir, (_tx, stop)) = (folder(), watch::channel(false));
    // Any use of this engine would be an error.
    let none = File { file: "/x".into(), sha256: "0".repeat(64) };
    let mut a = allowed(&none, &none, json!({"family": "flash", "model": [none, none, none]}));
    assert!(worker(&dir, &a, &stop).await.unwrap());
    assert_eq!(a.known.speed(&a.device[0], None, Attention::Exact), None);
    assert!(!super::dir(&dir).exists());
    a.known = known(vec![record(key("a", Placement::Whole, 4), true, 9, 1., 2.)]);
    let asked = Assignment { family: Family::Flash, ..asked(3, 20) };
    assert!(Learner::new(&dir, &a, &asked).is_none());
    a.layer_ms = Some(Speed { prompt: 3., answer: 1. });
    assert_eq!(a.known.speed(&a.device[0], a.layer_ms, Attention::Exact), a.layer_ms);
    std::fs::remove_dir_all(dir).unwrap();
}
