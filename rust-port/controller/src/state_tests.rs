use super::*;
use crate::{
    client::{self, Join},
    link, server,
};
use serde_json::json;
use std::time::Duration;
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

/// A worker with an old certificate gets a new one when it connects.
#[tokio::test(flavor = "current_thread")]
async fn a_waiting_worker_is_renewed() {
    let (a, b) = (Folder::new(), Folder::new());
    Lock::take(&a.0).unwrap();
    Lock::take(&b.0).unwrap();
    let id = Identity::open(&a.0).unwrap();
    let key = Key::new().unwrap();
    let spki = key.spki();
    let request = Request::new(&spki, "w", &["gpu0".into()]).unwrap();
    let old = Granted { ca: id.authority.ca.clone(), certificate: id.authority.issue_for(5, Role::Worker, &spki).unwrap() };
    let secret = Secret::from_text(&"5".repeat(64)).unwrap();
    write(&Credentials::key_path(&b.0), &key.pem()).unwrap();
    Credentials::check(key, &old.ca, &old.certificate, secret.clone()).unwrap().save(&b.0, &old).unwrap();
    platform::private_dir(&folder(&a.0).join("workers")).unwrap();
    let path = record_path(&a.0, crypto::code(&spki));
    let member = Member { certificate: old.certificate, secret: secret.text(), address: None };
    save(&path, &Record { request: request.clone(), member: Some(member), farewell: None }).unwrap();

    let set = LocalSet::new();
    let (tx, rx) = oneshot::channel();
    let listen = Address { host: "127.0.0.1".into(), port: 0 };
    let options = server::Options { state: a.0.clone(), listen, ttl: Duration::from_secs(1) };
    set.spawn_local(server::serve(options, move |port| tx.send(port).unwrap()));
    set.run_until(async {
        let server = Address { host: "127.0.0.1".into(), port: rx.await.unwrap() };
        save(&Enrolment::path(&b.0), &Enrolment { server, pin: crypto::text(id.pin()), request }).unwrap();
        let exe = std::env::current_exe().unwrap();
        let sha256 = crypto::text(crypto::sha(&std::fs::read(&exe).unwrap()));
        let engine = moenet_transport::Worker { exe: exe.clone(), sha256: sha256.clone(), plan: exe };
        let (stop, stopped) = tokio::sync::watch::channel(false);
        let w = client::Work { state: b.0.clone(), plan: client::Plan::Fixed(engine, sha256), once: false };
        let days = || {
            let m: Membership = load(&Credentials::path(&b.0)).unwrap();
            let r: Record = load(&path).unwrap();
            let m = [m.certificate, r.member.unwrap().certificate];
            m.map(|c| crypto::days_left(&crypto::cert_der(&c).unwrap()).unwrap())
        };
        let (r, ()) = tokio::join!(client::work(w, stopped), async {
            for _ in 0..500 {
                if days()[1] > 20 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            stop.send(true).unwrap();
        });
        r.unwrap();
        assert!(days().iter().all(|d| *d >= 29), "{:?}", days());
        // The same identity and secret still work, now with the new one.
        let c = Credentials::load(&b.0).unwrap();
        assert!(crypto::equal_secrets(&c.secret.text(), &secret.text()));
        assert_eq!(load::<Record>(&path).unwrap().member.unwrap().address, Some("127.0.0.1".parse().unwrap()));
        link::call(&a.0, json!({"command": "stop"})).await.unwrap();
    })
    .await;
    set.await;
}
