//! The coordinator's side: one open port for enrolment and for the workers'
//! own connections, and a local channel for its owner and its engine.
//!
//! Strangers are handled on another thread, see door.rs. Everything else runs
//! on one thread. A change to the registry and its file is one step between
//! two awaits, so nothing can come between check and use.
use crate::{
    class::{Ends, Links},
    client,
    crypto::{self, Channel, Role, Says, Secret},
    door::{self, network, source, Arrival, Go, Noise, Sock},
    former,
    limit::Limited,
    link, modules::{self, Desk},
    report,
    offer::Offer,
    peers, share,
    plan::Link,
    platform,
    rules::{same, Digest, Gate, Registry, Word},
    state::{self, Control, Identity, Lock, Member, Record, ShutOut, Upgraded},
    tls,
    wire::{self, *},
    Result,
};
use moenet_transport::silence::{self, Heard};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    future::Future,
    net::{IpAddr, SocketAddr},
    path::PathBuf,
    rc::Rc,
    sync::{atomic::Ordering, Arc},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{
    io::{self, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadHalf, WriteHalf},
    net::TcpListener,
    sync::{mpsc, oneshot, watch},
    task::{spawn_local, LocalSet},
    time::{interval, sleep, sleep_until, timeout, Instant, MissedTickBehavior},
};

type TlsStream = tokio_rustls::server::TlsStream<Sock>;

pub struct Options {
    pub state: PathBuf,
    pub listen: Address,
    /// How long a request waits for the owner.
    pub ttl: Duration,
    /// Members of an older enrolment in the same folder may move here.
    pub upgrade: bool,
}

struct Pending {
    request: Request,
    digest: Digest,
    spki: Vec<u8>,
    ip: IpAddr,
    expires: SystemTime,
    /// Empty once the owner said yes and the worker is saving its files.
    answer: Option<oneshot::Sender<Approval>>,
}

/// The owner's yes, on its way to the connection that waits for it.
struct Approval {
    granted: Granted,
    cert: Digest,
    /// When the owner said it.
    at: u64,
    done: oneshot::Sender<Result<Value>>,
}

/// A local program that wants a worker's engine, or to know about it.
struct Job {
    /// None: its offer and the speed of the connection.
    ask: Option<Ask>,
    timeout_ms: u64,
    local: platform::Stream,
}

struct Live {
    session: u64,
    jobs: mpsc::Sender<Job>,
    end: watch::Sender<bool>,
    /// Its certificate has expired. Until it has a new one, it gets no work.
    renewing: bool,
}

struct Hub {
    state: PathBuf,
    listen: Address,
    /// Of our public key.
    pin: Digest,
    ttl: Duration,
    id: Identity,
    token: String,
    start: Instant,
    registry: Registry,
    /// The older enrolment, while somebody may still come from there.
    former: Option<former::Coordinator>,
    shut_out: ShutOut,
    /// The owner said yes to these old keys. Forgotten with each revocation.
    may_come: HashSet<[u128; 2]>,
    records: HashMap<u128, Record>,
    pending: HashMap<u128, Pending>,
    live: HashMap<u128, Live>,
    waiters: Gate,
    door: Arc<door::Shared>,
    /// Lines about requests have a budget of their own.
    requests: Noise,
    noise: Noise,
    stop: watch::Sender<bool>,
    desk: Rc<Desk>,
}

type Shared = Rc<RefCell<Hub>>;

const MINUTE: Duration = Duration::from_secs(60);
/// For a worker to save its new certificate.
const SAVE: Duration = Duration::from_secs(10);
/// After a worker couldn't save its new certificate.
const HOUR: Duration = Duration::from_secs(3600);
const NOBODY: Digest = Digest { hi: 0, lo: 0 };

impl Hub {
    fn now(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    fn restore(&mut self) -> Result<()> {
        for (code, r) in state::records(&self.state)? {
            let cert = r.member.as_ref().map_or(Ok(NOBODY), Member::identity)?;
            if !self.registry.restore(code, cert, r.member.is_none(), r.former()?) {
                return Err("too many workers in this state folder, or two from the same older one".into());
            }
            if let Some(ip) = r.member.as_ref().and_then(|m| m.address) {
                self.door.orders().members.insert(code, ip);
            }
            self.records.insert(code, r);
        }
        Ok(())
    }

    /// The owner's yes. The waiting connection does the rest.
    fn approve(&mut self, code: u128) -> Result<oneshot::Receiver<Result<Value>>> {
        let at = self.now();
        let none = "no pending request with that code";
        self.registry.request(code, at).ok_or(none)?;
        let p = self.pending.get_mut(&code).ok_or(none)?;
        let ca = self.id.authority.ca.clone();
        let certificate = self.id.authority.issue(Role::Worker, &p.spki)?;
        let cert = crypto::sha(&p.spki);
        let answer = p.answer.take().ok_or("this request is being approved already")?;
        let (done, result) = oneshot::channel();
        answer
            .send(Approval { granted: Granted { ca, certificate }, cert, at, done })
            .map_err(|_| none)?;
        Ok(result)
    }

    /// The worker has saved its side and proved it. Save ours, then admit, in
    /// one step. Fails if the owner changed their mind meanwhile.
    fn admit(&mut self, code: u128, certificate: String, cert: Digest, at: u64, secret: &Secret) -> Result<()> {
        let none = "the request ended before the worker answered";
        self.registry.request(code, at).ok_or(none)?;
        let p = self.pending.get(&code).ok_or(none)?;
        let (request, ip) = (p.request.clone(), p.ip);
        let member = Member { certificate, secret: secret.text(), address: Some(ip) };
        let record = Record { request, member: Some(member), farewell: None, upgraded: None };
        state::save(&state::record_path(&self.state, code), &record)?;
        if !self.registry.approve(code, cert, at) {
            return Err(none.into());
        }
        self.pending.remove(&code);
        self.records.insert(code, record);
        self.door.orders().members.insert(code, ip);
        eprintln!("moenet_approved,{}", crypto::code_text(code));
        Ok(())
    }

    fn word(&self, key: Digest) -> Word {
        match key {
            k if self.shut_out.has(k) => Word::No,
            k if self.may_come.contains(&[k.hi, k.lo]) => Word::Yes,
            _ => Word::Nothing,
        }
    }

    /// A worker of that name joined here with a new approval, or somebody was
    /// denied. It could be the same one.
    fn doubt(&self, name: &str) -> bool {
        self.shut_out.denied || self.records.values().any(|r| r.request.name == name && r.upgraded.is_none())
    }

    /// Who from the older enrolment may move to this new key now. Otherwise
    /// the reason, and a line for the log.
    fn mover(&self, shown: Digest, request: &Request, code: u128, now: u64) -> std::result::Result<former::Member, (NoMove, String)> {
        let failed = |e: &str| (NoMove::Failed, format!("moenet_not_upgraded,{e}"));
        let old = self.former.as_ref().ok_or_else(|| failed("upgrades are switched off"))?;
        let old = old.holder(shown).map_err(|e| failed(&e.to_string()))?;
        let m = old.ok_or_else(|| failed("this worker's older record is gone"))?;
        let word = self.word(m.rules.key);
        if m.rules.revoked || word == Word::No {
            return Err((NoMove::Revoked, format!("moenet_not_upgraded,{},revoked", m.code)));
        }
        if let Some(new) = self.registry.successor(m.rules.key) {
            let (old, new) = (&m.code, crypto::code_text(new));
            return Err((NoMove::Taken, format!("moenet_not_upgraded,{old},another key already took its place as {new}. If its owner didn't reinstall this worker, somebody has a copy of its old key: revoke {new}")));
        }
        if m.name != request.name || m.devices != request.devices {
            return Err(failed("the name or the cards differ from the older record"));
        }
        if !self.registry.may_move(m.rules, shown, now, code) {
            return Err(failed("its old certificate has ended, this key is known already, or there are too many workers"));
        }
        if !self.registry.is_free(word, self.doubt(&m.name)) {
            let (old, name) = (&m.code, &m.name);
            return Err((NoMove::Approval, format!("moenet_older,{old},{name},waits for your yes, because somebody was revoked or denied here, or a worker with this name joined. If this is another machine, approve {old}. To shut it out, revoke {old}")));
        }
        Ok(m)
    }

    /// The worker has saved its side and proved it. Save ours, then admit, in
    /// one step. All checks are made again, with the older record as it is now.
    fn take_over(&mut self, shown: Digest, request: Request, certificate: String, cert: Digest, ip: IpAddr, secret: &Secret) -> Result<()> {
        let (code, (on, now)) = (cert.hi, crypto::today());
        let m = self.mover(shown, &request, code, now).map_err(|_| "the older enrolment changed meanwhile")?;
        let (word, doubt) = (self.word(m.rules.key), self.doubt(&m.name));
        let member = Member { certificate, secret: secret.text(), address: Some(ip) };
        let upgraded = Upgraded { from: "P-256".into(), code: m.code.clone(), key: crypto::text(m.rules.key), on };
        let record = Record { request, member: Some(member), farewell: None, upgraded: Some(upgraded) };
        state::save(&state::record_path(&self.state, code), &record)?;
        if !self.registry.upgrade(m.rules, shown, now, code, cert, word, doubt) {
            return Err("the older enrolment changed meanwhile".into());
        }
        self.may_come.remove(&[m.rules.key.hi, m.rules.key.lo]);
        self.records.insert(code, record);
        self.door.orders().members.insert(code, ip);
        eprintln!("moenet_upgraded,{},{}", m.code, crypto::code_text(code));
        self.offer_upgrade(false);
        Ok(())
    }

    /// Members of the older enrolment that could still move here. An error
    /// stands for a record that can't be read right now.
    fn older(&self) -> Vec<Result<former::Member>> {
        let now = crypto::today().1;
        let Some(old) = self.former.as_ref().filter(|old| now < old.ends) else { return vec![] };
        let may = |m: &former::Member| {
            let r = m.rules;
            !r.revoked && now < r.ends && self.word(r.key) != Word::No && self.registry.successor(r.key).is_none()
        };
        old.members().filter(|m| m.as_ref().map_or(true, may)).collect()
    }

    /// Opens the way for members of the older enrolment only while somebody
    /// can use it.
    fn offer_upgrade(&mut self, first: bool) {
        let all = self.older();
        let n = all.iter().flatten().count();
        let way = match &self.former {
            Some(old) if !all.is_empty() => old.tls().map(|cfg| Some((cfg, old.pin))),
            _ => Ok(None),
        };
        let way = way.unwrap_or_else(|e| {
            eprintln!("moenet_warning,no upgrades,{e}");
            None
        });
        if first && way.is_some() {
            eprintln!("moenet_upgrades,{n} workers of the older enrolment can move here without joining again. `--upgrade no` switches this off");
        }
        self.door.orders().former = way;
    }

    /// The owner's word about a worker that hasn't moved yet, by its older code.
    fn tell_older(&mut self, code: &str, yes: bool) -> Result<String> {
        let m = former::member(&self.state, code)?.ok_or("no worker with that code in the older enrolment")?;
        if let Some(new) = self.registry.successor(m.rules.key) {
            return Err(format!("this worker has moved already, as {}", crypto::code_text(new)).into());
        }
        if !yes {
            self.may_come.remove(&[m.rules.key.hi, m.rules.key.lo]);
            self.shut_out.add(&self.state, m.rules.key).map_err(|e| format!("shut out until the next restart only, try again. {e}"))?;
            self.offer_upgrade(false);
            eprintln!("moenet_older,{code},shut out");
            return Ok(format!("{code} can't move here any more. The older program's own files are unchanged"));
        }
        if m.rules.revoked || self.shut_out.has(m.rules.key) {
            return Err("this worker was revoked. Only a new enrolment helps".into());
        }
        if self.former.is_none() {
            return Err("upgrades are switched off".into());
        }
        self.may_come.insert([m.rules.key.hi, m.rules.key.lo]);
        eprintln!("moenet_older,{code},approved");
        Ok(format!("Approved {code}. It can move until you revoke or deny a worker, or end this program"))
    }

    /// After somebody was shut out: how the same person could still come.
    fn back_doors(&self) -> String {
        let all = self.older();
        if all.is_empty() {
            return String::new();
        }
        let names = all.iter().flatten().map(|m| format!("\n  {} {}", m.code, m.name)).collect::<String>();
        format!("\nThe same person may have an approval of the older program too. These older workers haven't moved here yet:{names}\nTo shut one out: moenet-net revoke --state DIR --worker CODE, with the code from this list\nFrom now on, none of them moves without your yes.")
    }

    /// A worker that came from the older enrolment is also revoked there. If
    /// that record is gone, this membership stays valid.
    fn still_welcome(&mut self, code: u128) -> Result<()> {
        let Some(r) = self.records.get(&code).filter(|r| r.member.is_some()) else { return Ok(()) };
        let Some(u) = &r.upgraded else { return Ok(()) };
        let old = former::member(&self.state, &u.code).map_err(|e| format!("cannot read this worker's older record: {e}"))?;
        if old.is_some_and(|m| m.rules.revoked) {
            eprintln!("moenet_revoked,{} in the older enrolment", u.code);
            self.revoke(code)?;
        }
        Ok(())
    }

    fn deny(&mut self, code: u128) -> Result<String> {
        let p = self.pending.get(&code).ok_or("no pending request with that code")?.digest;
        self.shut_out.deny(&self.state).map_err(|e| format!("not denied, try again. {e}"))?;
        self.may_come.clear();
        self.pending.remove(&code);
        self.registry.withdraw(code, p);
        Ok(format!("Denied {}", crypto::code_text(code)))
    }

    /// Takes effect at once, even if the disk is full. Then the owner learns
    /// that it wouldn't survive a restart, and can try again.
    fn revoke(&mut self, code: u128) -> Result<String> {
        let text = crypto::code_text(code);
        self.registry.revoke(code);
        self.may_come.clear();
        let r = self.records.get_mut(&code).ok_or("unknown worker")?;
        // With it goes the secret, here and in the file.
        if let Some(m) = r.member.take() {
            r.farewell = Secret::from_text(&m.secret).and_then(|s| s.farewell()).map(|s| s.text()).ok();
        }
        self.door.orders().members.remove(&code);
        self.desk.end(code);
        if let Some(live) = self.live.remove(&code) {
            let _ = live.end.send(true);
        }
        eprintln!("moenet_revoked,{text}");
        state::save(&state::record_path(&self.state, code), r)
            .map_err(|e| format!("revoked {text} until the next restart only, try again. {e}"))?;
        Ok(format!("Revoked {text}{}", self.back_doors()))
    }

    /// How long strangers may still ask to join.
    fn enrolment(&self) -> u64 {
        let end = self.door.orders().enrolment;
        end.map_or(0, |t| t.saturating_duration_since(Instant::now()).as_secs())
    }

    fn open_enrolment(&mut self, minutes: u64) -> Result<String> {
        if minutes > 60 {
            return Err("enrolment can be open for at most 60 minutes".into());
        }
        let end = Instant::now() + Duration::from_secs(60 * minutes);
        self.door.orders().enrolment = (minutes > 0).then_some(end);
        eprintln!("moenet_enrolment,{minutes} minutes");
        let mut refused = 0;
        if minutes == 0 {
            // Except one that the owner is approving right now.
            let waiting = self.pending.iter().filter(|(_, p)| p.answer.is_some());
            for code in waiting.map(|(code, _)| *code).collect::<Vec<_>>() {
                self.deny(code)?;
                refused += 1;
            }
        }
        Ok(match minutes {
            0 => format!("Enrolment is closed. Waiting requests refused: {refused}"),
            _ => format!("Enrolment is open for {minutes} minutes. Pin {}", crypto::text(self.pin)),
        })
    }

    /// The connected worker came from here. Its home gets places of its own.
    fn remember(&mut self, code: u128, ip: IpAddr) {
        self.door.orders().members.insert(code, ip);
        let Some(r) = self.records.get_mut(&code) else { return };
        let Some(m) = r.member.as_mut() else { return };
        if m.address.map(source) != Some(source(ip)) {
            m.address = Some(ip);
            if let Err(e) = state::save(&state::record_path(&self.state, code), r) {
                eprintln!("moenet_warning,{e}");
            }
        }
    }

    /// New certificates for a worker, if it is time for the one that it shows
    /// or for ours. They differ if its folder came from a backup.
    fn renewal(&self, code: u128, shown: &[u8]) -> Result<Option<Granted>> {
        let Some(m) = self.records.get(&code).and_then(|r| r.member.as_ref()) else { return Ok(None) };
        let der = crypto::cert_der(&m.certificate)?;
        if !crypto::old(&der, state::RENEW)? && !crypto::old(shown, state::RENEW)? {
            return Ok(None);
        }
        let certificate = self.id.authority.issue(Role::Worker, &crypto::spki_of(&der)?)?;
        Ok(Some(Granted { ca: self.id.authority.ca.clone(), certificate }))
    }

    /// The worker has saved it. If this gets lost, it gets another one later.
    fn renewed(&mut self, code: u128, certificate: String) -> Result<()> {
        let Some(r) = self.records.get_mut(&code) else { return Ok(()) };
        let Some(m) = r.member.as_mut() else { return Ok(()) };
        m.certificate = certificate;
        eprintln!("moenet_renewed,{}", crypto::code_text(code));
        state::save(&state::record_path(&self.state, code), r)
    }

    /// Whether any worker runs a session.
    fn runs(&self) -> bool {
        self.records.keys().any(|c| matches!(self.registry.state(*c), Some((_, true, _))))
    }

    /// For the owner's eyes and for programs. Without secrets.
    fn list(&self) -> Value {
        let millis = |t: SystemTime| t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
        let describe = |code: u128, r: &Request| {
            json!({"id": crypto::code_text(code), "name": r.name, "devices": r.devices})
        };
        let mut pending = vec![];
        for (code, p) in &self.pending {
            let mut v = describe(*code, &p.request);
            v["ip"] = json!(p.ip.to_string());
            v["expires"] = json!(millis(p.expires));
            pending.push(v);
        }
        let mut workers = vec![];
        for (code, r) in &self.records {
            let (online, busy, _) = self.registry.state(*code).unwrap_or_default();
            let Some(m) = &r.member else { continue };
            let mut v = describe(*code, &r.request);
            v["status"] = json!(match (online, busy) {
                _ if self.live.get(code).is_some_and(|l| l.renewing) => "renewing",
                (_, true) => "running",
                (true, _) => "ready",
                _ => "offline",
            });
            v["fingerprint"] = json!(m.identity().map(crypto::text).ok());
            v["daysLeft"] = json!(days(&m.certificate).ok());
            if let Some(u) = &r.upgraded {
                v["upgraded"] = json!({"from": u.from, "code": u.code, "on": u.on});
            }
            workers.push(v);
        }
        for list in [&mut pending, &mut workers] {
            list.sort_by_key(|v| v["id"].as_str().map(String::from));
        }
        let older: Vec<_> = self.older().iter().flatten().map(|m| {
            let status = match self.word(m.rules.key) {
                Word::Yes => "approved",
                w if self.registry.is_free(w, self.doubt(&m.name)) => "can move",
                _ => "needs approval",
            };
            json!({"id": m.code, "name": m.name, "devices": m.devices, "status": status})
        }).collect();
        json!({
            "controller": "rust",
            "bind": self.listen,
            "suite": crypto::SUITE,
            "pin": crypto::text(self.pin),
            "daysLeft": days(&self.id.cert).unwrap_or(0),
            "refusedConnections": self.door.refused.load(Ordering::Relaxed),
            "enrolmentSeconds": self.enrolment(),
            "upgrades": self.door.orders().former.is_some(),
            "older": older,
            "pending": pending,
            "workers": workers,
        })
    }
}

fn days(pem: &str) -> Result<i64> {
    crypto::days_left(&crypto::cert_der(pem)?)
}

/// Runs until a local stop command or a signal. `ready` gets the port.
pub async fn serve(options: Options, ready: impl FnOnce(u16)) -> Result<()> {
    let ip = options.listen.host.parse::<IpAddr>().map_err(|_| "--listen needs an IP address")?;
    let _lock = Lock::take(&options.state)?;
    let file = Control::path(&options.state);
    let id = Identity::open(&options.state)?;
    let desk = Rc::new(Desk::new(Links::open(&options.state)?));
    let shared = door::Shared::new(&id)?;
    let listener = TcpListener::bind((ip, options.listen.port)).await.map_err(|e| match e.kind() {
        io::ErrorKind::AddrInUse => "this port is in use. If the older moenet program still runs, end it first".into(),
        _ => crate::Error::from(e),
    })?;
    // Without them everything else still works.
    let former = if options.upgrade { former::Coordinator::open(&options.state) } else { Ok(None) };
    let former = former.unwrap_or_else(|e| {
        eprintln!("moenet_warning,workers of the older enrolment can't move here: {e}");
        None
    });
    let shut_out = ShutOut::load(&options.state)?;
    let port = listener.local_addr()?.port();
    let token = crypto::hex(&crypto::random::<32>()?);
    let name = format!("moenet-admin-{}", crypto::hex(&crypto::random::<16>()?));
    let admin = platform::Listener::bind(&options.state, &name)?;
    let (stop, mut stopping) = watch::channel(false);
    let mut hub = Hub {
        state: options.state,
        listen: Address { port, ..options.listen },
        ttl: options.ttl,
        pin: id.pin(),
        id,
        token: token.clone(),
        start: Instant::now(),
        registry: Registry::new(),
        former,
        shut_out,
        may_come: HashSet::new(),
        records: HashMap::new(),
        pending: HashMap::new(),
        live: HashMap::new(),
        waiters: Gate::new(16, 2),
        door: shared.clone(),
        requests: Noise::default(),
        noise: Noise::default(),
        stop,
        desk,
    };
    hub.restore()?;
    state::save(&file, &Control { pipe: admin.path().into(), token })?;
    eprintln!("moenet_listening,{port}");
    eprintln!("moenet_pin,{}", crypto::text(hub.pin));
    for (code, r) in &hub.records {
        if let Some(Ok(n @ ..=7)) = r.member.as_ref().map(|m| days(&m.certificate)) {
            eprintln!("moenet_expires,{},{n} days", crypto::code_text(*code));
        }
    }
    eprintln!("moenet_enrolment,closed. Open it with `moenet-net enrol`");
    hub.offer_upgrade(true);
    let hub = Rc::new(RefCell::new(hub));
    let mut door = door::open(listener, shared)?;
    ready(port);
    let tasks = LocalSet::new();
    let result = tasks
        .run_until(async {
            spawn_local(control_loop(hub.clone(), admin));
            spawn_local(refresh(hub.clone()));
            let (desk, state) = (hub.borrow().desk.clone(), hub.borrow().state.clone());
            spawn_local(report::collect(desk, state));
            tokio::select! {
                r = receive(&hub, &mut door.arrivals) => r,
                _ = stopping.wait_for(|s| *s) => Ok(()),
                _ = platform::stopped() => Ok(()),
            }
        })
        .await;
    // Workers see a cut connection. Their engines finish the current batch.
    {
        let mut hub = hub.borrow_mut();
        for live in std::mem::take(&mut hub.live).into_values() {
            let _ = live.end.send(true);
        }
        hub.pending.clear();
        hub.desk.end_all();
    }
    tasks.run_until(sleep(Duration::from_millis(200))).await;
    let _ = std::fs::remove_file(&file);
    result
}

/// A place for a request that waits for the owner.
struct Seat {
    hub: Shared,
    slot: usize,
}

impl Seat {
    fn take(hub: &Shared, ip: IpAddr) -> Option<Self> {
        let slot = hub.borrow_mut().waiters.enter(network(ip))?;
        Some(Self { hub: hub.clone(), slot })
    }
}

impl Drop for Seat {
    fn drop(&mut self) {
        self.hub.borrow_mut().waiters.leave(self.slot);
    }
}

/// Everything here has passed the door: a signed request, or a certificate
/// of this authority.
async fn receive(hub: &Shared, arrivals: &mut mpsc::Receiver<(Arrival, SocketAddr)>) -> Result<()> {
    loop {
        let (a, from) = arrivals.recv().await.ok_or("the thread of the open port ended")?;
        let (hub, ip) = (hub.clone(), from.ip());
        spawn_local(async move {
            let result = async {
                match a {
                    Arrival::Enrol { request, spki, go } => enrol(&hub, go, request, spki, ip).await,
                    Arrival::Login { code, identity, hello, tls } => match hello.purpose {
                        Purpose::Work => worker(&hub, tls, code, identity, &hello.proof, ip).await,
                        other => notes(&hub, tls, code, identity, &hello.proof, other, from).await,
                    },
                    Arrival::Move { shown, request, spki, tls } => move_in(&hub, tls, shown, request, spki, ip).await,
                }
            };
            if let Err(e) = result.await {
                let mut h = hub.borrow_mut();
                h.door.refuse();
                h.noise.note(ip, format_args!("moenet_closed,{ip},{e}"));
            }
        });
    }
}

/// Renews this side's own certificates while it runs. The identity stays.
async fn refresh(hub: Shared) {
    loop {
        // Also soon after somebody corrected the clock.
        sleep(MINUTE).await;
        let mut h = hub.borrow_mut();
        let h = &mut *h;
        match h.id.renew(&h.state).and_then(|new| if new { tls::server(&h.id).map(Some) } else { Ok(None) }) {
            Ok(Some(configs)) => h.door.orders().configs = configs,
            Ok(None) => (),
            Err(e) => eprintln!("moenet_expires,{} days,{e}", crypto::days_left(&h.id.cert_der).unwrap_or(0)),
        }
        h.offer_upgrade(false);
        // A worker may have a connection for notes and none for work.
        let all: HashSet<u128> = h.live.keys().copied().chain(h.desk.connected()).collect();
        for code in all {
            if let Err(e) = h.still_welcome(code) {
                eprintln!("moenet_warning,{},{e}", crypto::code_text(code));
            }
        }
    }
}

/// Removes a request that nobody waits for any more.
struct Waits {
    hub: Shared,
    code: u128,
    digest: Digest,
}

impl Drop for Waits {
    fn drop(&mut self) {
        let mut h = self.hub.borrow_mut();
        // False after an admission or a refusal.
        if h.registry.withdraw(self.code, self.digest) {
            h.pending.remove(&self.code);
        }
    }
}

/// The worker proved its key and has to wait for the owner now.
///
/// A certificate is useless without the secret, which both sides take from
/// this connection and never send. Each side first shows that it has saved it.
async fn enrol(hub: &Shared, mut go: Go, request: Request, spki: Vec<u8>, ip: IpAddr) -> Result<()> {
    let (digest, pin) = (request.digest()?, hub.borrow().pin);
    let (code, text) = (crypto::code(&spki), crypto::code_text(crypto::code(&spki)));
    let waiting = Seat::take(hub, ip);
    let (answer, decision) = oneshot::channel();
    let (ttl, ok) = {
        let mut h = hub.borrow_mut();
        let (now, ttl) = (h.now(), h.ttl);
        let ok = waiting.is_some() && h.registry.offer(code, digest, now, ttl.as_millis() as u64);
        if ok {
            let (name, cards) = (&request.name, request.devices.len());
            h.requests.note(ip, format_args!("moenet_pending,{text},{name},{ip},{cards} cards. Compare the code, then approve {text} or deny {text}"));
            let expires = SystemTime::now() + ttl;
            h.pending.insert(code, Pending { request, digest, spki, ip, expires, answer: Some(answer) });
        }
        (ttl, ok)
    };
    let waits = ok.then(|| Waits { hub: hub.clone(), code, digest });
    let yes = tokio::select! {
        d = decision, if ok => d.ok(),
        _ = sleep(ttl), if ok => None,
        _ = go.closed(), if ok => return Err("the worker stopped waiting".into()),
        else => None,
    };
    let Some(Approval { granted, cert, at, done }) = yes else {
        // First the request ends, then the door says no.
        drop(waits);
        drop(go);
        return Ok(());
    };
    let certificate = granted.certificate.clone();
    let result = async {
        let gone = "the worker stopped waiting";
        let (back, tls) = oneshot::channel();
        go.send(back).map_err(|_| gone)?;
        let mut tls: TlsStream = tls.await.map_err(|_| gone)?;
        tls.get_mut().0.move_here()?;
        let secret = Secret::agree(tls.get_ref().1, pin, cert)?;
        put(&mut tls, &Answer { granted: Some(granted) }).await?;
        let saved: Saved = timeout(STEP, get(&mut tls, STRANGER)).await.map_err(|_| "the worker doesn't answer")??;
        let c = tls.get_ref().1;
        secret.check(c, Says::WorkerSaved, pin, cert, &saved.proof)?;
        let proof = secret.prove(c, Says::CoordinatorSaved, pin, cert)?;
        hub.borrow_mut().admit(code, certificate, cert, at, &secret)?;
        Result::Ok((proof, tls))
    }
    .await;
    match result {
        Ok((proof, mut tls)) => {
            let _ = done.send(Ok(format!("Approved {text}").into()));
            // If this gets lost, the worker finds out by logging in.
            put(&mut tls, &Saved { proof }).await?;
            let _ = timeout(STEP, tls.shutdown()).await;
            Ok(())
        }
        Err(e) => {
            let why = e.to_string();
            let _ = done.send(Err(e));
            Err(why.into())
        }
    }
}

/// A member of the older enrolment proved its exact certificate and its new
/// key. The older approval counts once. Like an enrolment from here on.
async fn move_in(hub: &Shared, mut tls: TlsStream, shown: Digest, request: Request, spki: Vec<u8>, ip: IpAddr) -> Result<()> {
    tls.get_mut().0.move_here()?;
    let cert = crypto::sha(&spki);
    let (answer, pin) = {
        let mut h = hub.borrow_mut();
        let answer = match h.mover(shown, &request, cert.hi, crypto::today().1) {
            Ok(_) => Move {
                granted: Some(Granted {
                    ca: h.id.authority.ca.clone(),
                    certificate: h.id.authority.issue(Role::Worker, &spki)?,
                }),
                pin: Some(crypto::text(h.pin)),
                reason: None,
            },
            Err((why, line)) => {
                h.noise.note(ip, format_args!("{line}"));
                Move { reason: Some(why), ..Move::default() }
            }
        };
        (answer, h.pin)
    };
    put(&mut tls, &answer).await?;
    if let Some(Granted { certificate, .. }) = answer.granted {
        let secret = Secret::agree(tls.get_ref().1, pin, cert)?;
        let saved: Saved = timeout(STEP, get(&mut tls, STRANGER)).await.map_err(|_| "the worker doesn't answer")??;
        let c = tls.get_ref().1;
        secret.check(c, Says::WorkerSaved, pin, cert, &saved.proof)?;
        let proof = secret.prove(c, Says::CoordinatorSaved, pin, cert)?;
        hub.borrow_mut().take_over(shown, request, certificate, cert, ip, &secret)?;
        // If this gets lost, the worker finds out by logging in.
        put(&mut tls, &Saved { proof }).await?;
    }
    let _ = timeout(STEP, tls.shutdown()).await;
    Ok(())
}

struct Online {
    hub: Shared,
    code: u128,
    session: u64,
}

impl Online {
    fn renewed(&self) {
        if let Some(l) = self.hub.borrow_mut().live.get_mut(&self.code).filter(|l| l.session == self.session) {
            l.renewing = false;
        }
    }
}

impl Drop for Online {
    fn drop(&mut self) {
        let mut h = self.hub.borrow_mut();
        h.registry.logout(self.code, self.session);
        if h.live.get(&self.code).is_some_and(|l| l.session == self.session) {
            h.live.remove(&self.code);
        }
    }
}

/// Certificate, secret and registry have to agree before this side says
/// anything except no.
async fn worker(hub: &Shared, mut tls: TlsStream, code: u128, cert: Digest, proof: &str, ip: IpAddr) -> Result<()> {
    tls.get_mut().0.move_here()?;
    hub.borrow_mut().still_welcome(code)?;
    let text = crypto::code_text(code);
    let (jobs, queue) = mpsc::channel(1);
    let (end, mut ended) = watch::channel(false);
    let login = (|| {
        let mut h = hub.borrow_mut();
        let Some(r) = h.records.get(&code) else { return Err((Refusal::Unknown, None)) };
        let (c, pin) = (tls.get_ref().1, h.pin);
        let says = |key: &str, what| Secret::from_text(key)?.prove(c, what, pin, cert);
        let revoked = |r: &Record| (Refusal::Revoked, r.farewell.as_ref().and_then(|f| says(f, Says::Revoked).ok()));
        let Some(m) = &r.member else { return Err(revoked(r)) };
        let wrong = (Refusal::Proof, None);
        let answer = prove_back(c, m, pin, cert, proof).map_err(|_| wrong.clone())?;
        let connected = says(&m.secret, Says::Connected).ok();
        match h.registry.login(code, cert) {
            Some(session) => {
                let shown = c.peer_certificates().and_then(|c| c.first());
                let renewing = shown.is_none_or(|c| crypto::in_force(c).is_err());
                h.live.insert(code, Live { session, jobs, end, renewing });
                h.remember(code, ip);
                Ok((Online { hub: hub.clone(), code, session }, answer))
            }
            None => match h.registry.state(code) {
                Some((true, _, false)) => Err((Refusal::Connected, connected)),
                _ => Err(wrong),
            },
        }
    })();
    let (online, proof) = match login {
        Ok(o) => o,
        Err((reason, proof)) => {
            hub.borrow_mut().noise.note(ip, format_args!("moenet_refused,{text},{reason:?}"));
            put(&mut tls, &Welcome { accepted: false, proof, reason: Some(reason) }).await?;
            let _ = timeout(STEP, tls.shutdown()).await;
            return Ok(());
        }
    };
    put(&mut tls, &Welcome { accepted: true, proof: Some(proof), reason: None }).await?;
    tls.get_mut().0.unlimited();
    eprintln!("moenet_connected,{text}");
    let result = tokio::select! {
        r = attend(&online, tls, queue) => r,
        _ = ended.wait_for(|e| *e) => Err("closed by the coordinator".into()),
    };
    drop(online);
    match result {
        Ok(()) => eprintln!("moenet_finished,{text}"),
        Err(e) => eprintln!("moenet_disconnected,{text},{e}"),
    }
    Ok(())
}

/// The same checks as for work, apart from the registry: it counts sessions.
/// A new connection replaces an old one, which may be dead already.
async fn notes(hub: &Shared, mut tls: TlsStream, code: u128, cert: Digest, proof: &str, purpose: Purpose, from: SocketAddr) -> Result<()> {
    tls.get_mut().0.move_here()?;
    hub.borrow_mut().still_welcome(code)?;
    let (desk, proof, left) = {
        let h = hub.borrow();
        let m = h.records.get(&code).and_then(|r| r.member.as_ref());
        let c = tls.get_ref().1;
        let shown = c.peer_certificates().and_then(|c| c.first()).ok_or("no certificate")?;
        let proof = match m {
            Some(m) if same(m.identity()?, cert) && crypto::in_force(shown).is_ok() => prove_back(c, m, h.pin, cert, proof).ok(),
            _ => None,
        };
        (h.desk.clone(), proof, left(shown)?)
    };
    let Some(proof) = proof else {
        put(&mut tls, &Welcome { accepted: false, proof: None, reason: Some(Refusal::Unknown) }).await?;
        let _ = timeout(STEP, tls.shutdown()).await;
        return Ok(());
    };
    if purpose == Purpose::Fetch || purpose == Purpose::Serve {
        put(&mut tls, &Welcome { accepted: true, proof: Some(proof), reason: None }).await?;
        tls.get_mut().0.unlimited();
        // `revoke` may have come between.
        if !hub.borrow().records.get(&code).is_some_and(|r| r.member.is_some()) {
            return Ok(());
        }
        return match purpose {
            Purpose::Fetch => share::asked(desk, tls, code, left, || hub.borrow().runs()).await,
            _ => share::brought(desk, tls, code, left).await,
        };
    }
    if purpose == Purpose::Observe {
        put(&mut tls, &Welcome { accepted: true, proof: Some(proof), reason: None }).await?;
        timeout(STEP, peers::tell(&desk, &mut tls, code, from)).await.map_err(|_| "silent")??;
        let _ = timeout(STEP, tls.shutdown()).await;
        return Ok(());
    }
    // Before any wait, so that `revoke` finds it.
    let ends = Ends { here: tls.get_ref().0.here(), there: Some(from.ip()) };
    let place = desk.enter(code, ends)?;
    put(&mut tls, &Welcome { accepted: true, proof: Some(proof), reason: None }).await?;
    tls.get_mut().0.unlimited();
    place.attend(tls).await
}

fn prove_back(c: &impl Channel, m: &Member, pin: Digest, cert: Digest, proof: &str) -> Result<String> {
    let secret = Secret::from_text(&m.secret)?;
    secret.check(c, Says::WorkerLogin, pin, cert, proof)?;
    secret.prove(c, Says::CoordinatorLogin, pin, cert)
}

/// The next message. Signs of life only keep it waiting.
pub async fn message<R: AsyncRead + Unpin>(mut r: R) -> (R, Result<Vec<u8>>) {
    let result = loop {
        match timeout(LOST, wire::read(&mut r, MEMBER)).await {
            Err(_) => break Err("the connection is silent".into()),
            Ok(Ok(None)) => (),
            Ok(Ok(Some(b))) => break Ok(b),
            Ok(Err(e)) => break Err(e),
        }
    };
    (r, result)
}

const BEAT: Duration = Duration::from_secs(5);
const LOST: Duration = Duration::from_secs(15);
/// A worker asks its card before it offers or opens it.
const PREPARE: Duration = Duration::from_secs(90);

pub fn ticker() -> tokio::time::Interval {
    let mut t = interval(BEAT);
    t.set_missed_tick_behavior(MissedTickBehavior::Delay);
    t
}

/// A waiting worker's answer, which may take a while. Both sides keep
/// showing signs of life.
async fn answer<R>(
    mut incoming: impl Future<Output = (R, Result<Vec<u8>>)> + Unpin,
    w: &mut (impl AsyncWrite + Unpin),
) -> Result<(R, Vec<u8>)> {
    let mut beat = ticker();
    let asked = async {
        loop {
            tokio::select! {
                (r, m) = &mut incoming => break Result::Ok((r, m?)),
                _ = beat.tick() => wire::beat(w).await?,
            }
        }
    };
    timeout(PREPARE, asked).await.map_err(|_| "no answer from the worker")?
}

/// Asks a waiting worker for its offer and measures the connection.
async fn inspect<R: AsyncRead + Unpin>(
    incoming: impl Future<Output = (R, Result<Vec<u8>>)> + Unpin,
    w: &mut (impl AsyncWrite + Unpin),
) -> Result<(R, Value)> {
    put(w, &Ask::Offer {}).await?;
    let (mut r, m) = answer(incoming, w).await?;
    let offer = parse::<Offered>(&m)?.offer.map(Offer::check).transpose()?;
    let mut link = None;
    if offer.is_some() {
        let mut rtt_ms = f64::MAX;
        for _ in 0..3 {
            let t = Instant::now();
            put(w, &Ask::Echo {}).await?;
            let m;
            (r, m) = message(r).await;
            parse::<Took>(&m?)?;
            rtt_ms = rtt_ms.min(t.elapsed().as_secs_f64() * 1e3);
        }
        let rate = |ms: f64| ((BURST / 2 * PIECE * 8) as f64 / 1e3 / ms.max(1e-3)).clamp(0.01, 1e6);
        put(w, &Ask::Take {}).await?;
        burst(w).await?;
        let m;
        (r, m) = message(r).await;
        let ms = parse::<Took>(&m?)?.ms;
        if !(0.0..1e6).contains(&ms) {
            return Err("invalid measurement".into());
        }
        let up_mbps = rate(ms);
        put(w, &Ask::Give {}).await?;
        let (back, ms) = collect(r).await?;
        r = back;
        link = Some(Link { rtt_ms, up_mbps, down_mbps: rate(ms) });
    }
    Ok((r, json!({"offer": offer, "link": link})))
}

/// Reads a burst.
pub async fn collect<R: AsyncRead + Unpin>(mut r: R) -> Result<(R, f64)> {
    let mut half = Instant::now();
    for i in 0..BURST {
        let m;
        (r, m) = message(r).await;
        if m?.len() != PIECE {
            return Err("invalid measurement".into());
        }
        if i + 1 == BURST / 2 {
            half = Instant::now();
        }
    }
    Ok((r, half.elapsed().as_secs_f64() * 1e3))
}

/// Keeps a connected worker until a local program asks for its engine. The
/// connection then carries that one session and closes.
async fn attend(online: &Online, tls: TlsStream, mut queue: mpsc::Receiver<Job>) -> Result<()> {
    let shown = tls.get_ref().1.peer_certificates().and_then(|c| c.first());
    let mut shown = shown.ok_or("no certificate")?.to_vec();
    let (r, w) = io::split(tls);
    let line = online.hub.borrow().desk.links.line(online.code);
    let mut w = Limited::new(w, line);
    let mut incoming = Box::pin(message(r));
    let mut beat = ticker();
    let mut job: Option<(Job, Instant)> = None;
    let mut check = Instant::now();
    loop {
        if job.is_none() && Instant::now() >= check {
            check = Instant::now() + MINUTE.min(left(&shown)?);
            let new = online.hub.borrow().renewal(online.code, &shown);
            if let Some(new) = new.unwrap_or_else(|e| { eprintln!("moenet_warning,{e}"); None }) {
                let certificate = new.certificate.clone();
                put(&mut w, &Ask::Renew(new)).await?;
                let answer = timeout(SAVE, answer(incoming, &mut w)).await;
                let (r, m) = answer.map_err(|_| "the worker doesn't answer to its new certificate")??;
                incoming = Box::pin(message(r));
                if parse::<Renewed>(&m)?.saved {
                    shown = crypto::cert_der(&certificate)?;
                    online.hub.borrow_mut().renewed(online.code, certificate)?;
                } else {
                    check = Instant::now() + HOUR.min(left(&shown)?);
                }
            }
            // `tls::Late` let it in only for a new one.
            if crypto::in_force(&shown).is_err() {
                return Err("the worker's certificate has expired, and it didn't save a new one".into());
            }
            online.renewed();
        }
        let deadline = job.as_ref().map_or_else(Instant::now, |(_, at)| *at);
        tokio::select! {
            (r, m) = &mut incoming => {
                let m = m?;
                let (mut asked, _) = job.take().ok_or("unexpected message")?;
                let o: Opened = parse(&m)?;
                if o.open {
                    put(&mut asked.local, &json!({"value": "open"})).await?;
                    return bridge(asked, r, w).await;
                }
                let why = match o.reason {
                    Some(NotOpened::Plan) => "the worker's owner hasn't chosen this plan",
                    Some(NotOpened::Offer) => "the worker's owner doesn't allow this assignment",
                    Some(NotOpened::Card) => "the worker's card is missing or full",
                    Some(NotOpened::Files) => "the worker's program or plan file is missing or changed",
                    _ => "the worker refused this session",
                };
                let _ = put(&mut asked.local, &json!({"error": why})).await;
                online.hub.borrow_mut().registry.free(online.code, online.session);
                incoming = Box::pin(message(r));
            }
            // No work for an expired worker, also if it expires while connected.
            Some(mut j) = queue.recv(), if job.is_none() => match &j.ask {
                Some(_) if crypto::in_force(&shown).is_err() => {
                    let _ = put(&mut j.local, &json!({"error": link::RENEWING})).await;
                    return Err("the worker's certificate has expired".into());
                }
                Some(open) => {
                    put(&mut w, open).await?;
                    job = Some((j, Instant::now() + PREPARE));
                }
                None => {
                    let (r, value) = match inspect(incoming, &mut w).await {
                        Ok(v) => v,
                        Err(e) => {
                            let _ = put(&mut j.local, &json!({"error": format!("its offer didn't arrive or isn't valid: {e}")})).await;
                            return Err(e);
                        }
                    };
                    incoming = Box::pin(message(r));
                    online.hub.borrow_mut().registry.free(online.code, online.session);
                    let _ = put(&mut j.local, &json!({"value": value})).await;
                }
            },
            _ = sleep_until(deadline), if job.is_some() => return Err("the worker doesn't open its engine".into()),
            // After `open` the worker expects session bytes only.
            _ = beat.tick(), if job.is_none() => wire::beat(&mut w).await?,
        }
    }
}

/// Until the certificate ends, and a second more.
fn left(cert: &[u8]) -> Result<Duration> {
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    Ok(Duration::from_secs(crypto::end(cert)?.saturating_sub(now) + 1))
}

/// The local program and the worker check every byte themselves. This only
/// carries them. Both sides send signs of life, so silence means a fault.
async fn bridge(job: Job, r: ReadHalf<TlsStream>, w: Limited<WriteHalf<TlsStream>>) -> Result<()> {
    let idle = Duration::from_millis(job.timeout_ms) + STEP;
    // A dead connection would also keep this worker from coming back.
    let r = Heard::new(r, Some(silence::limit(client::heartbeat(idle))));
    let (local_r, local_w) = io::split(job.local);
    tokio::try_join!(carry(local_r, w, idle), carry(r, local_w, idle))?;
    Ok(())
}

pub async fn carry(mut r: impl AsyncRead + Unpin, mut w: impl AsyncWrite + Unpin, idle: Duration) -> Result<()> {
    let mut b = vec![0; 64 << 10];
    let silent = |_| "the session is silent";
    loop {
        let n = timeout(idle, r.read(&mut b)).await.map_err(silent)??;
        timeout(idle, async {
            if n == 0 {
                return w.shutdown().await;
            }
            w.write_all(&b[..n]).await?;
            w.flush().await
        })
        .await
        .map_err(silent)??;
        if n == 0 {
            return Ok(());
        }
    }
}

/// The owner's commands, and `open` for the engine's link.
#[derive(Deserialize)]
struct Command {
    command: String,
    token: String,
    id: Option<String>,
    peer_sha256: Option<String>,
    plan_sha256: Option<String>,
    timeout_ms: Option<u64>,
    assignment: Option<String>,
    minutes: Option<u64>,
    module: Option<String>,
    #[serde(default)]
    body: Value,
}

async fn control_loop(hub: Shared, mut admin: platform::Listener) {
    loop {
        match admin.accept().await {
            Ok(s) => drop(spawn_local(control(hub.clone(), s))),
            Err(_) => sleep(Duration::from_millis(100)).await,
        }
    }
}

async fn control(hub: Shared, mut s: platform::Stream) {
    let asked = match timeout(STEP, get::<Command>(&mut s, MEMBER)).await {
        Ok(Ok(c)) if crypto::equal_secrets(&c.token, &hub.borrow().token) => Some(c),
        _ => None,
    };
    let Some(c) = asked else {
        let _ = put(&mut s, &json!({"error": "invalid local control message"})).await;
        return;
    };
    let stop = c.command == "stop";
    let result = if c.command == "open" || c.command == "inspect" {
        match open(&hub, c, s) {
            Ok(()) => return,
            Err((back, e)) => {
                s = back;
                Err(e)
            }
        }
    } else if c.command == share::NAME {
        match crypto::parse_code(c.id.as_deref().unwrap_or_default()) {
            Ok(code) if hub.borrow().records.get(&code).is_some_and(|r| r.member.is_some()) => {
                return share::bring(hub.borrow().desk.clone(), code, s)
            }
            Ok(_) => Err("unknown worker, or a revoked one".into()),
            Err(e) => Err(e),
        }
    } else if c.command == "approve" {
        approve(&hub, c).await
    } else {
        command(&hub, c)
    };
    let _ = match result {
        Ok(v) => put(&mut s, &json!({"value": v})).await,
        Err(e) => put(&mut s, &json!({"error": e.to_string()})).await,
    };
    let _ = s.shutdown().await;
    if stop {
        let _ = hub.borrow().stop.send(true);
    }
}

/// Answers when the worker has confirmed, or failed to.
async fn approve(hub: &Shared, c: Command) -> Result<Value> {
    let id = c.id.as_deref().unwrap_or_default();
    if former::is_code(id) {
        return Ok(hub.borrow_mut().tell_older(id, true)?.into());
    }
    let code = crypto::parse_code(id)?;
    let result = hub.borrow_mut().approve(code)?;
    result.await.map_err(|_| "the worker's connection ended")?
}

fn command(hub: &Shared, c: Command) -> Result<Value> {
    let mut h = hub.borrow_mut();
    match c.command.as_str() {
        "list" => return Ok(h.list()),
        "enrol" => return Ok(h.open_enrolment(c.minutes.unwrap_or(10))?.into()),
        "module" => return modules::command(&h.desk, c.module.as_deref().unwrap_or_default(), c.body),
        "stop" => return Ok("Stopping the coordinator".into()),
        _ => (),
    }
    let id = c.id.as_deref().unwrap_or_default();
    if c.command == "revoke" && former::is_code(id) {
        return Ok(h.tell_older(id, false)?.into());
    }
    let code = crypto::parse_code(id)?;
    Ok(Value::String(match c.command.as_str() {
        "deny" => h.deny(code)? + &h.back_doors(),
        "revoke" => h.revoke(code)?,
        _ => return Err("unknown command for this coordinator".into()),
    }))
}

type Back = (platform::Stream, crate::Error);

/// Hands the local connection to the worker's own task.
fn open(hub: &Shared, c: Command, s: platform::Stream) -> std::result::Result<(), Back> {
    let checked = (|| {
        let code = crypto::parse_code(c.id.as_deref().unwrap_or_default())?;
        let identity = crypto::digest(c.peer_sha256.as_deref().unwrap_or_default())?;
        if c.command == "inspect" {
            return Ok((code, identity, None, 0));
        }
        let plan_sha256 = c.plan_sha256.unwrap_or_default();
        crypto::digest(&plan_sha256)?;
        let timeout_ms = c.timeout_ms.unwrap_or_default();
        if !LIMITS.contains(&timeout_ms) {
            return Err("timeout_ms must be between 1000 and 600000".into());
        }
        let open = Ask::Open { plan_sha256, timeout_ms, assignment: c.assignment };
        Result::Ok((code, identity, Some(open), timeout_ms))
    })();
    let (code, identity, ask, timeout_ms) = match checked {
        Ok(c) => c,
        Err(e) => return Err((s, e)),
    };
    let mut h = hub.borrow_mut();
    if let Err(e) = h.still_welcome(code) {
        return Err((s, e));
    }
    if h.live.get(&code).is_some_and(|l| l.renewing) {
        return Err((s, link::RENEWING.into()));
    }
    let Some(session) = h.registry.claim(code, identity) else {
        let why = match h.registry.state(code) {
            None => "unknown worker",
            Some((_, _, true)) => "this worker was revoked",
            Some((_, true, _)) => link::BUSY,
            Some((false, ..)) => link::AWAY,
            _ => "this worker has another identity",
        };
        return Err((s, why.into()));
    };
    let sent = match h.live.get(&code) {
        Some(l) => l.jobs.try_send(Job { ask, timeout_ms, local: s }).map_err(|e| e.into_inner().local),
        None => Err(s),
    };
    sent.map_err(|s| {
        h.registry.free(code, session);
        (s, link::AWAY.into())
    })
}
