use super::*;
use crate::{
    peer_rules,
    state::{self, tests::Folder, Identity, Lock},
    wire::Granted,
};

const S: u128 = 77;

/// An enrolled worker without a coordinator.
fn worker(allow: Allow) -> (Folder, Arc<Peers>, Key) {
    let (f, other) = (Folder::new(), Folder::new());
    drop((Lock::take(&f.0).unwrap(), Lock::take(&other.0).unwrap()));
    let id = Identity::open(&other.0).unwrap();
    let key = Key::new().unwrap();
    let certificate = id.authority.issue_for(time::Duration::days(30), crypto::Role::Worker, &key.spki()).unwrap();
    let g = Granted { ca: id.authority.ca.clone(), certificate };
    let secret = crypto::Secret::from_text(&"5".repeat(64)).unwrap();
    state::write(&Credentials::key_path(&f.0), &key.pem()).unwrap();
    Credentials::check(key.clone(), &g.ca, &g.certificate, secret).unwrap().save(&f.0, &g).unwrap();
    let options = Options { allow, ..Default::default() };
    let p = Peers::new(options, f.0.clone(), Address { host: "127.0.0.1".into(), port: 9 }, id.pin());
    (f, Arc::new(p), key)
}

fn card(lasting: &Key, session: u128) -> Card {
    let cert = crypto::for_session(&Key::new().unwrap()).unwrap();
    Card {
        signature: crypto::vouch(lasting, session, &cert).unwrap(),
        public_key: crypto::to_base64(&lasting.spki()),
        certificate: crypto::to_base64(&cert),
    }
}

fn invitation(session: u128, peer: u128, card: Card, to: &str) -> Meet {
    let to = Some(Address { host: to.into(), port: 40000 });
    Meet { session: crypto::code_text(session), peer: crypto::code_text(peer), way: Route::Ipv4, card, to, client: true, delay_ms: 0 }
}

async fn begun(p: &Arc<Peers>, peer: u128) {
    p.now().clear(false);
    *p.sessions.lock().unwrap() = Rate::new(0, FULL);
    let say = p.work(Ask::Begin { session: crypto::code_text(S), neighbours: vec![crypto::code_text(peer)] }).await.unwrap();
    assert!(matches!(say, Some(Say::Ready { .. })));
    port(p, peer);
}

fn port(p: &Peers, peer: u128) {
    let port = Port { local: "127.0.0.1:0".parse().unwrap(), _hold: None };
    p.now().places.entry(peer).or_default().port = Some(port);
}

#[tokio::test]
async fn another_key_or_session_is_refused_for_good() {
    let (_f, p, _) = worker(Allow::Home);
    let (b, c) = (Key::new().unwrap(), Key::new().unwrap());
    let code = crypto::code(&b.spki());
    // Somebody else's key, a signature for another session, another certificate.
    let mut swapped = card(&b, S);
    swapped.certificate = card(&b, S).certificate;
    for bad in [card(&c, S), card(&b, S + 1), swapped] {
        begun(&p, code).await;
        assert_eq!(p.meet(&invitation(S, code, bad, "192.0.2.1")).await.unwrap(), Seen::Refused);
        port(&p, code);
        let t = Instant::now();
        assert_eq!(p.meet(&invitation(S, code, card(&b, S), "192.0.2.1")).await.unwrap(), Seen::Refused);
        assert!(t.elapsed() < Duration::from_secs(1));
        assert!(p.take(S, code).await.is_err());
    }
}

#[tokio::test]
async fn forbidden_addresses_are_never_dialled() {
    let (_f, p, _) = worker(Allow::Internet);
    let b = Key::new().unwrap();
    let code = crypto::code(&b.spki());
    for to in ["127.0.0.1", "169.254.169.254", "10.0.0.1", "192.168.1.1", "::1", "example.org"] {
        begun(&p, code).await;
        let t = Instant::now();
        assert_eq!(p.meet(&invitation(S, code, card(&b, S), to)).await.unwrap(), Seen::Missed, "{to}");
        // A real attempt lasts for seconds.
        assert!(t.elapsed() < Duration::from_secs(1), "{to}");
    }
    for to in ["127.0.0.1", "169.254.1.1", "10.0.0.1", "localhost"] {
        assert!(resolve(&Address { host: to.into(), port: 80 }, false).await.is_none(), "{to}");
    }
    // Permission for the own network isn't one for this computer.
    assert!(resolve(&Address { host: "localhost".into(), port: 80 }, true).await.is_none());
    assert!(resolve(&Address { host: "10.0.0.1".into(), port: 80 }, true).await.is_some());
}

#[tokio::test]
async fn only_invited_neighbours_of_the_current_session() {
    let (_f, p, own) = worker(Allow::Internet);
    let (b, c) = (Key::new().unwrap(), Key::new().unwrap());
    let (code, other) = (crypto::code(&b.spki()), crypto::code(&c.spki()));
    begun(&p, code).await;
    for (s, peer, key) in [(S, other, &c), (S + 1, code, &b)] {
        assert_eq!(p.meet(&invitation(s, peer, card(key, s), "192.0.2.1")).await.unwrap(), Seen::Refused);
    }
    // Before a meeting nothing can start or be taken.
    let ask = Ask::Start { session: crypto::code_text(S), peer: crypto::code_text(code) };
    assert!(matches!(p.work(ask).await.unwrap(), Some(Say::Started { ok: false, .. })));
    assert!(p.take(S, code).await.is_err());
    for bad in [vec![], vec![crypto::code(&own.spki())], vec![1, 1], vec![1, 2, 3]] {
        let neighbours = bad.into_iter().map(crypto::code_text).collect();
        assert!(p.work(Ask::Begin { session: crypto::code_text(S + 2), neighbours }).await.is_err());
    }
}

/// The end comes while `take` waits for the connection.
#[tokio::test(flavor = "current_thread")]
async fn a_link_that_ends_while_it_is_taken_stays_ended() {
    let (_f, p, _) = worker(Allow::Internet);
    for end in [Some(8), None, Some(9)] {
        begun(&p, 8).await;
        let (x, y) = crate::peer_link::tests::pair().await;
        p.now().places.get_mut(&8).unwrap().held = Some(x.hold());
        let same = Met::Said { hi: 1, lo: 1, their_hi: 1, their_lo: 1 };
        assert!(p.now().step(S, 8, |l| l.meet(Way::Ipv4) && l.met(same) && l.start()));
        let late = async { p.end(&crypto::code_text(S), end.map(crypto::code_text).as_deref()).unwrap() };
        let (link, ()) = tokio::join!(p.take(S, 8), late);
        // Only the end of another link changes nothing.
        assert_eq!(link.is_ok(), end == Some(9), "{end:?}");
        drop(y);
    }
}

#[tokio::test]
async fn sessions_are_limited() {
    let (_f, p, _) = worker(Allow::Internet);
    let begin = async |n: u128| p.work(Ask::Begin { session: crypto::code_text(n), neighbours: vec![crypto::code_text(8)] }).await.unwrap();
    for n in 1..=4 {
        assert!(matches!(begin(n).await, Some(Say::Ready { .. })));
    }
    for n in 5..=9 {
        assert!(matches!(begin(n).await, Some(Say::Off { .. })));
    }
    // The last accepted one goes on.
    assert!(p.now().rules.find(4, 8, true).is_some());
    let mut r = Rate::new(0, FULL);
    let hour = (0..3_600_000).step_by(1000).filter(|t| r.take(*t, COST, FULL)).count();
    assert!(hour <= 24, "{hour}");
}

/// A worker whose connection for notes is away hears of it later.
#[tokio::test(flavor = "current_thread")]
async fn an_end_waits_for_the_worker() {
    let desk = Rc::new(Desk::default());
    let pair = Pair { from: crypto::code_text(1), to: crypto::code_text(2), hop: Hop::Pending, round_us: None };
    desk.peers.runs.borrow_mut().insert(S, Run { chain: vec![1, 2], pairs: vec![pair], test: false, done: true });
    gone(&desk, 2);
    for _ in 0..2 {
        // Also a second time, because the first connection may have died.
        let mut place = desk.clone().enter(1, crate::class::Ends::default()).unwrap();
        let note = place.next().await.unwrap();
        assert_eq!(note.body, json!({"op": "end", "session": crypto::code_text(S), "peer": crypto::code_text(2)}));
    }
    let card = card(&Key::new().unwrap(), S);
    let ready = Say::Ready { session: crypto::code_text(S + 1), card: Box::new(card), ipv6: false, named: None, took_ms: 0 };
    receive(&desk, 1, json!(ready)).unwrap();
    assert!(desk.peers.ends.borrow()[&1].is_empty());
}

#[test]
fn options() {
    let a = || Some(Address { host: "example.org".into(), port: 7000 });
    let yes = || Some("internet".to_string());
    assert_eq!(Options::parse(None, None, None).unwrap().allow, Allow::No);
    assert_eq!(Options::parse(yes(), a(), Some("70".into())).unwrap().listen, Some(70));
    for bad in [
        Options::parse(None, a(), None),
        Options::parse(yes(), None, Some("70".into())),
        Options::parse(yes(), a(), Some("0".into())),
        Options::parse(Some("all".into()), None, None),
    ] {
        assert!(bad.is_err());
    }
}

/// What a broken or hostile worker says changes nothing for others.
#[tokio::test(flavor = "current_thread")]
async fn notes_without_a_question_change_nothing() {
    let desk = Rc::new(Desk::default());
    for bad in [json!(1), json!({"op": "ready"}), json!({"op": "off", "session": "x"}), json!({"op": "off", "session": "1".repeat(32), "more": 1})] {
        assert!(receive(&desk, 7, bad).is_err());
    }
    let met = |code| {
        let say = Say::Met { session: crypto::code_text(S), peer: crypto::code_text(8), result: Seen::Missed };
        receive(&desk, code, json!(say)).unwrap();
    };
    met(7);
    let (send, mut back) = oneshot::channel();
    desk.peers.waits.borrow_mut().insert((S, 7, 8, "meet"), send);
    // Another worker can't answer for this one.
    met(9);
    assert!(back.try_recv().is_err());
    met(7);
    assert!(back.try_recv().is_ok());
    let start = |chain: &[&str]| command(&desk, json!({"do": "start", "session": "1".repeat(32), "chain": chain, "test": false}));
    let (a, b) = ("2".repeat(32), "3".repeat(32));
    let set = tokio::task::LocalSet::new();
    set.run_until(async {
        assert!(start(&[&a]).is_err() && start(&[&a, &a]).is_err() && start(&["x", &a]).is_err());
        start(&[&a, &b]).unwrap();
        let status = || command(&desk, json!({"do": "status", "session": "1".repeat(32)}));
        // Nobody is connected, so it is the relay, and at once.
        while status().unwrap()["done"] != true {
            sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(status().unwrap()["pairs"][0]["hop"]["way"], "relay");
        gone(&desk, 2);
        assert!(status().is_ok());
        gone(&desk, crypto::parse_code(&a).unwrap());
        assert!(status().is_err());
    })
    .await;
    assert!(peer_rules::MAX_NEIGHBOURS == 2 && desk.peers.waits.borrow().is_empty());
}
