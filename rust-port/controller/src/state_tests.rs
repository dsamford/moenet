use super::*;
use crate::{
    client::{self, Join},
    link, server,
};
use serde_json::{json, Value};
use std::{cell::Cell, time::Duration};
use tokio::{sync::oneshot, task::LocalSet};

pub struct Folder(pub PathBuf);

impl Folder {
    pub fn new() -> Self {
        let p = std::env::temp_dir().join(format!("moenet-{}", crypto::hex(&crypto::random::<8>().unwrap())));
        platform::private_dir(&p).unwrap();
        Self(p)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Windows has no such bits. There the folder's own rights count.
fn assert_private(path: &std::path::Path) {
    let m = std::fs::metadata(path).unwrap();
    #[cfg(unix)]
    assert_eq!(std::os::unix::fs::PermissionsExt::mode(&m.permissions()) & 0o777, 0o600);
    assert!(m.is_file());
}

#[test]
fn files_are_private_and_complete() {
    let f = Folder::new();
    Lock::take(&f.0).unwrap();
    Identity::open(&f.0).unwrap();
    for name in ["ca.key", "ca.crt", "coordinator.key", "coordinator.crt"] {
        assert_private(&folder(&f.0).join("authority").join(name));
    }
    assert_eq!(std::fs::read_dir(folder(&f.0)).unwrap().count(), 2);
    let pin = |i: Identity| crypto::text(i.pin());
    assert_eq!(pin(Identity::open(&f.0).unwrap()), pin(Identity::open(&f.0).unwrap()));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&f.0, std::fs::Permissions::from_mode(0o750)).unwrap();
        assert!(platform::private_dir(&f.0).is_err());
    }
    // An error names the file, never its content.
    std::fs::write(f.0.join("x.json"), "{\"secret\":\"hunter2\"").unwrap();
    let e = load::<Control>(&f.0.join("x.json")).err().unwrap().to_string();
    assert!(!e.contains("hunter2") && e.contains("x.json"), "{e}");
}

/// The system gives the lock back however its process ends.
#[test]
fn one_program_per_folder() {
    let f = Folder::new();
    let first = Lock::take(&f.0).unwrap();
    assert!(Lock::take(&f.0).is_err());
    drop(first);
    Lock::take(&f.0).unwrap();
}

/// Time runs out, then the same request is approved, then it is known.
#[tokio::test(flavor = "current_thread")]
async fn a_code_lives_for_a_limited_time() {
    let (a, b) = (Folder::new(), Folder::new());
    let (tx, rx) = oneshot::channel();
    let options = server::Options {
        state: a.0.clone(),
        listen: Address { host: "127.0.0.1".into(), port: 0 },
        ttl: Duration::from_millis(700),
        upgrade: true,
    };
    let set = LocalSet::new();
    set.spawn_local(server::serve(options, move |port| tx.send(port).unwrap()));
    set.run_until(async {
        let server = Address { host: "127.0.0.1".into(), port: rx.await.unwrap() };
        let call = |command: &str, id: &str| {
            let m = json!({"command": command, "id": id});
            let state = a.0.clone();
            async move { link::call(&state, m).await.map(|(_, v)| v) }
        };
        let pin = call("list", "").await.unwrap()["pin"].as_str().unwrap().to_string();
        let join = || {
            client::join(Join {
                state: b.0.clone(),
                server: server.clone(),
                pin: pin.clone(),
                name: Some("w".into()),
                devices: vec!["Vulkan0".into()],
            })
        };
        // Closed at first.
        let e = join().await.unwrap_err().to_string();
        assert!(e.contains("moenet-net enrol"), "{e}");
        call("enrol", "").await.unwrap();
        let e = join().await.unwrap_err().to_string();
        assert!(e.contains("denied or expired"), "{e}");
        assert_eq!(call("list", "").await.unwrap()["pending"], json!([]));
        let e: Enrolment = load(&Enrolment::path(&b.0)).unwrap();
        let id = crypto::code_text(crypto::code(&e.request.check().unwrap()));
        assert!(call("approve", &id).await.is_err());

        let owner = async {
            while call("list", "").await.unwrap()["pending"] == json!([]) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            call("approve", &id).await.unwrap();
            assert!(call("approve", &id).await.is_err());
        };
        let (joined, ()) = tokio::join!(join(), owner);
        joined.unwrap();
        // Both sides hold the same secret, in files only for their owner.
        let member = Credentials::load(&b.0).unwrap();
        let (_, r) = records(&a.0).unwrap().pop().unwrap();
        let m = r.member.unwrap();
        assert!(crypto::equal_secrets(&m.secret, &member.secret.text()));
        assert!(crate::rules::same(m.identity().unwrap(), crypto::identity(&member.cert_der).unwrap()));
        for path in [Credentials::path(&b.0), Credentials::key_path(&b.0), record_path(&a.0, crypto::parse_code(&id).unwrap())] {
            assert_private(&path);
        }
        // Joining again only logs in, and changes nothing.
        assert!(join().await.unwrap().contains("already"));
        // Enrolled workers don't need the open time.
        assert!(link::call(&a.0, json!({"command": "enrol", "minutes": 61})).await.is_err());
        link::call(&a.0, json!({"command": "enrol", "minutes": 0})).await.unwrap();
        assert!(join().await.unwrap().contains("already"));
        call("enrol", "").await.unwrap();
        // A lost secret can't be replaced without the owner.
        std::fs::remove_file(Credentials::path(&b.0)).unwrap();
        assert!(join().await.unwrap_err().to_string().contains("denied or expired"));
        // Revoking deletes it here too.
        call("revoke", &id).await.unwrap();
        let text = read(&record_path(&a.0, crypto::parse_code(&id).unwrap())).unwrap();
        assert!(!text.contains(&*m.secret) && !text.contains("secret") && text.contains("farewell"));
        call("stop", "").await.unwrap();
    })
    .await;
    set.await;
    assert!(!Control::path(&a.0).exists());
}

/// One worker whose own certificate ends in `mine` days, and ours of it in
/// `theirs`.
struct Aged {
    ours: Folder,
    its: Folder,
    id: Identity,
    request: Request,
    secret: Secret,
}

impl Aged {
    fn new(mine: i64, theirs: i64) -> Self {
        Self::lasting(time::Duration::days(mine), time::Duration::days(theirs))
    }

    fn lasting(mine: time::Duration, theirs: time::Duration) -> Self {
        let (a, b) = (Folder::new(), Folder::new());
        Lock::take(&a.0).unwrap();
        Lock::take(&b.0).unwrap();
        let id = Identity::open(&a.0).unwrap();
        let key = Key::new().unwrap();
        let spki = key.spki();
        let request = Request::new(&spki, "w", &["gpu0".into()]).unwrap();
        let cert = |life| id.authority.issue_for(life, Role::Worker, &spki).unwrap();
        let old = Granted { ca: id.authority.ca.clone(), certificate: cert(mine) };
        let secret = Secret::from_text(&"5".repeat(64)).unwrap();
        write(&Credentials::key_path(&b.0), &key.pem()).unwrap();
        Credentials::check(key, &old.ca, &old.certificate, secret.clone()).unwrap().save(&b.0, &old).unwrap();
        platform::private_dir(&folder(&a.0).join("workers")).unwrap();
        let member = Member { certificate: cert(theirs), secret: secret.text(), address: None };
        let path = record_path(&a.0, crypto::code(&spki));
        save(&path, &Record { request: request.clone(), member: Some(member), farewell: None, upgraded: None }).unwrap();
        Self { ours: a, its: b, id, request, secret }
    }
}

/// Runs both programs. Returns the days of both certificates after a while.
#[cfg_attr(windows, allow(unused_variables))] // read_only
async fn renewal(mine: i64, theirs: i64, read_only: bool, end: impl Fn([i64; 2], &Value, u32) -> bool) -> [i64; 2] {
    let Aged { ours: a, its: b, id, request, secret } = Aged::new(mine, theirs);
    let path = record_path(&a.0, crypto::code(&request.check().unwrap()));
    let set = LocalSet::new();
    let (tx, rx) = oneshot::channel();
    let listen = Address { host: "127.0.0.1".into(), port: 0 };
    let options = server::Options { state: a.0.clone(), listen, ttl: Duration::from_secs(1), upgrade: true };
    set.spawn_local(server::serve(options, move |port| tx.send(port).unwrap()));
    let days = set.run_until(async {
        // A way in between that counts the connections.
        let port: u16 = rx.await.unwrap();
        let way = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let server = Address { host: "127.0.0.1".into(), port: way.local_addr().unwrap().port() };
        let seen = std::rc::Rc::new(Cell::new(0));
        let count = seen.clone();
        let way = tokio::task::spawn_local(async move {
            while let Ok((mut a, _)) = way.accept().await {
                count.set(count.get() + 1);
                let mut b = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
                tokio::task::spawn_local(async move { tokio::io::copy_bidirectional(&mut a, &mut b).await });
            }
        });
        save(&Enrolment::path(&b.0), &Enrolment { server, pin: crypto::text(id.pin()), request }).unwrap();
        let exe = std::env::current_exe().unwrap();
        let sha256 = crypto::text(crypto::sha(&std::fs::read(&exe).unwrap()));
        let engine = moenet_transport::Worker { exe: exe.clone(), sha256: sha256.clone(), plan: exe };
        let (stop, stopped) = tokio::sync::watch::channel(false);
        let w = client::Work { state: b.0.clone(), plan: client::Plan::Fixed(engine, sha256), once: false, direct: Default::default(), share: None };
        #[cfg(unix)]
        let rights = |mode| std::fs::set_permissions(folder(&b.0), std::os::unix::fs::PermissionsExt::from_mode(mode)).unwrap();
        #[cfg(unix)]
        if read_only {
            rights(0o500);
        }
        let days = || {
            let m: Membership = load(&Credentials::path(&b.0)).unwrap();
            let r: Record = load(&path).unwrap();
            let m = [m.certificate, r.member.unwrap().certificate];
            m.map(|c| crypto::days_left(&crypto::cert_der(&c).unwrap()).unwrap())
        };
        let (r, ()) = tokio::join!(client::work(w, stopped), async {
            for _ in 0..6000 {
                let (_, list) = link::call(&a.0, json!({"command": "list"})).await.unwrap();
                if end(days(), &list, seen.get()) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            stop.send(true).unwrap();
        });
        r.unwrap();
        #[cfg(unix)]
        rights(0o700);
        way.abort();
        // The same identity and secret still work, now with the new one.
        let c = Credentials::load(&b.0).unwrap();
        assert!(crypto::equal_secrets(&c.secret.text(), &secret.text()));
        link::call(&a.0, json!({"command": "stop"})).await.unwrap();
        days()
    });
    let days = days.await;
    set.await;
    days
}

#[tokio::test(flavor = "current_thread")]
async fn a_waiting_worker_is_renewed() {
    // Near the end, a folder from a backup, and a home that was offline.
    for (mine, theirs) in [(5, 5), (5, 30), (30, 5), (-1, -1), (-170, -170)] {
        let days = renewal(mine, theirs, false, |d, _, _| d.iter().all(|d| *d >= 29)).await;
        assert!(days.iter().all(|d| *d >= 29), "{mine} {theirs}: {days:?}");
    }
}

/// True some seconds after the first connection. Before it, the worker checks
/// its programs, which takes a while in a test build.
fn after_first(seconds: u64) -> impl Fn(u32) -> bool {
    let first = Cell::new(None);
    move |connections| {
        if connections > 0 && first.get().is_none() {
            first.set(Some(std::time::Instant::now()));
        }
        first.get().is_some_and(|t| t.elapsed() > Duration::from_secs(seconds))
    }
}

/// Later only the owner can help. The worker keeps trying until then.
#[tokio::test(flavor = "current_thread")]
async fn after_half_a_year_there_is_no_renewal() {
    let over = after_first(4);
    let days = renewal(-182, -182, false, |_, _, n| over(n)).await;
    assert!(days.iter().all(|d| *d < -180), "{days:?}");
}

/// With an old certificate a worker gets a new one and nothing else. Here it
/// can't save it, so the coordinator ends the connection.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn an_expired_worker_has_to_renew_first() {
    let (over, seen) = (after_first(12), Cell::new(0));
    let days = renewal(-1, -1, true, |_, list, n| {
        assert_ne!(list["workers"][0]["status"], "ready");
        seen.set(n);
        over(n)
    });
    let days = days.await;
    assert!(days.iter().all(|d| *d < 0), "{days:?}");
    // The pauses grow.
    assert!((2..=6).contains(&seen.get()), "{} connections", seen.get());
}

/// Signs of life don't replace the answer. No session waits for this worker.
#[tokio::test(flavor = "current_thread")]
async fn a_silent_expired_worker_is_dropped() {
    let old = Aged::new(-1, -1);
    let set = LocalSet::new();
    let (tx, rx) = oneshot::channel();
    let listen = Address { host: "127.0.0.1".into(), port: 0 };
    let options = server::Options { state: old.ours.0.clone(), listen, ttl: Duration::from_secs(1), upgrade: true };
    set.spawn_local(server::serve(options, move |port| tx.send(port).unwrap()));
    let test = set.run_until(async {
        let server = Address { host: "127.0.0.1".into(), port: rx.await.unwrap() };
        let c = Credentials::load(&old.its.0).unwrap();
        let mut tls = client::login(&server, old.id.pin(), &c, crate::wire::Purpose::Work).await.unwrap().ok().unwrap();
        let began = std::time::Instant::now();
        let m: Value = crate::wire::get(&mut tls, crate::wire::MEMBER).await.unwrap();
        assert!(m.to_string().contains("certificate"), "{m}");
        let (_, list) = link::call(&old.ours.0, json!({"command": "list"})).await.unwrap();
        let w = &list["workers"][0];
        assert_eq!(w["status"], "renewing");
        let asked = json!({"command": "inspect", "id": w["id"], "peer_sha256": w["fingerprint"]});
        assert_eq!(link::call(&old.ours.0, asked).await.err().unwrap().to_string(), link::RENEWING);
        while crate::wire::beat(&mut tls).await.is_ok() && began.elapsed() < Duration::from_secs(30) {
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        assert!((9..15).contains(&began.elapsed().as_secs()), "{:?}", began.elapsed());
        link::call(&old.ours.0, json!({"command": "stop"})).await.unwrap();
    });
    test.await;
    set.await;
}

/// It logs in with seconds left, says that it can't save the new one, and
/// waits. Then it gets no work either.
#[tokio::test(flavor = "current_thread")]
async fn a_certificate_can_expire_during_a_connection() {
    let life = time::Duration::seconds(5);
    let old = Aged::lasting(life, life);
    let set = LocalSet::new();
    let (tx, rx) = oneshot::channel();
    let listen = Address { host: "127.0.0.1".into(), port: 0 };
    let options = server::Options { state: old.ours.0.clone(), listen, ttl: Duration::from_secs(1), upgrade: true };
    set.spawn_local(server::serve(options, move |port| tx.send(port).unwrap()));
    let test = set.run_until(async {
        let server = Address { host: "127.0.0.1".into(), port: rx.await.unwrap() };
        let c = Credentials::load(&old.its.0).unwrap();
        let mut tls = client::login(&server, old.id.pin(), &c, crate::wire::Purpose::Work).await.unwrap().ok().unwrap();
        let _: Value = crate::wire::get(&mut tls, crate::wire::MEMBER).await.unwrap();
        crate::wire::put(&mut tls, &json!({"saved": false})).await.unwrap();
        let list = async || link::call(&old.ours.0, json!({"command": "list"})).await.unwrap().1["workers"][0].clone();
        while list().await["status"] != "ready" {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        while c.in_force().is_ok() {
            assert!(crate::wire::beat(&mut tls).await.is_ok());
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        // No order of events gets it work now.
        let w = list().await;
        let open = json!({"command": "open", "id": w["id"], "peer_sha256": w["fingerprint"], "plan_sha256": "0".repeat(64), "timeout_ms": 5000});
        let e = link::call(&old.ours.0, open).await.err().unwrap().to_string();
        assert!([link::RENEWING, link::AWAY].contains(&e.as_str()), "{e}");
        let more: Result<Value> = crate::wire::get(&mut tls, crate::wire::MEMBER).await;
        assert!(more.is_err() || more.unwrap().to_string().contains("certificate"));
        link::call(&old.ours.0, json!({"command": "stop"})).await.unwrap();
    });
    test.await;
    set.await;
}
