//! The coordinator's side: one open port for enrolment and for the workers'
//! own connections, and a local channel for its owner and its engine.
//!
//! Everything runs on one thread. A change to the registry and its file is
//! one step between two awaits, so nothing can come between check and use.
use crate::{
    crypto::{self, Channel, Role, Says, Secret},
    offer::Offer,
    plan::Link,
    platform,
    rules::{Digest, Gate, Registry},
    state::{self, Control, Identity, Lock, Member, Record},
    tls,
    wire::{self, *},
    Result,
};
use rustls::ServerConfig;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    cell::RefCell,
    collections::HashMap,
    future::Future,
    net::IpAddr,
    path::PathBuf,
    rc::Rc,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{
    io::{self, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadHalf, WriteHalf},
    net::{TcpListener, TcpStream},
    sync::{mpsc, oneshot, watch},
    task::{spawn_local, LocalSet},
    time::{interval, sleep, sleep_until, timeout, Instant, MissedTickBehavior},
};
use tokio_rustls::{server::TlsStream, TlsAcceptor};

pub struct Options {
    pub state: PathBuf,
    pub listen: Address,
    /// How long a request waits for the owner.
    pub ttl: Duration,
}

struct Pending {
    request: Request,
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
}

struct Hub {
    state: PathBuf,
    listen: Address,
    /// Of our certificate.
    pin: Digest,
    ttl: Duration,
    id: Identity,
    token: String,
    start: Instant,
    registry: Registry,
    records: HashMap<u128, Record>,
    pending: HashMap<u128, Pending>,
    live: HashMap<u128, Live>,
    logins: Gate,
    waiters: Gate,
    refused: u64,
    /// Lines that strangers caused in the current minute.
    noise: (u64, u32),
    stop: watch::Sender<bool>,
}

type Shared = Rc<RefCell<Hub>>;

const NOBODY: Digest = Digest { hi: 0, lo: 0 };

impl Hub {
    fn now(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    /// A stranger can't fill the disk with log lines.
    fn note(&mut self, line: std::fmt::Arguments) {
        let minute = self.now() / 60_000;
        if self.noise.0 != minute {
            self.noise = (minute, 0);
        }
        self.noise.1 = self.noise.1.saturating_add(1);
        if self.noise.1 <= 30 {
            eprintln!("{line}");
        }
    }

    fn restore(&mut self) -> Result<()> {
        for (code, r) in state::records(&self.state)? {
            let cert = r.member.as_ref().map_or(Ok(NOBODY), Member::digest)?;
            if !self.registry.restore(code, cert, r.member.is_none()) {
                return Err("too many workers in this state folder".into());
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
        crypto::in_force(&crypto::cert_der(&ca)?)?;
        let certificate = self.id.authority.issue(Role::Worker, &p.spki)?;
        let cert = crypto::sha(&crypto::cert_der(&certificate)?);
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
        let request = self.pending.get(&code).ok_or(none)?.request.clone();
        let member = Member { certificate, secret: secret.text().to_string() };
        let record = Record { request, member: Some(member) };
        state::save(&state::record_path(&self.state, code), &record)?;
        if !self.registry.approve(code, cert, at) {
            return Err(none.into());
        }
        self.pending.remove(&code);
        self.records.insert(code, record);
        eprintln!("moenet_approved,{}", crypto::code_text(code));
        Ok(())
    }

    fn deny(&mut self, code: u128) -> Result<String> {
        let p = self.pending.remove(&code).ok_or("no pending request with that code")?;
        self.registry.withdraw(code, p.request.digest()?);
        Ok(format!("Denied {}", crypto::code_text(code)))
    }

    /// Takes effect at once, even if the disk is full. Then the owner learns
    /// that it wouldn't survive a restart, and can try again.
    fn revoke(&mut self, code: u128) -> Result<String> {
        let text = crypto::code_text(code);
        self.registry.revoke(code);
        let r = self.records.get_mut(&code).ok_or("unknown worker")?;
        // With it goes the secret, here and in the file.
        r.member = None;
        if let Some(live) = self.live.remove(&code) {
            let _ = live.end.send(true);
        }
        eprintln!("moenet_revoked,{text}");
        state::save(&state::record_path(&self.state, code), r)
            .map_err(|e| format!("revoked {text} until the next restart only, try again. {e}"))?;
        Ok(format!("Revoked {text}"))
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
                (_, true) => "running",
                (true, _) => "ready",
                _ => "offline",
            });
            v["fingerprint"] = json!(m.digest().map(crypto::text).ok());
            v["daysLeft"] = json!(days(&m.certificate).ok());
            workers.push(v);
        }
        for list in [&mut pending, &mut workers] {
            list.sort_by_key(|v| v["id"].as_str().map(String::from));
        }
        json!({
            "controller": "rust",
            "bind": self.listen,
            "suite": crypto::SUITE,
            "pin": crypto::text(self.pin),
            "daysLeft": days(&self.id.cert).unwrap_or(0),
            "refusedConnections": self.refused,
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
    let cfg = tls::server(&id)?;
    let listener = TcpListener::bind((ip, options.listen.port)).await?;
    let port = listener.local_addr()?.port();
    let token = crypto::hex(&crypto::random::<32>()?);
    let name = format!("moenet-admin-{}", crypto::hex(&crypto::random::<16>()?));
    let admin = platform::Listener::bind(&options.state, &name)?;
    let (stop, mut stopping) = watch::channel(false);
    let mut hub = Hub {
        state: options.state,
        listen: Address { port, ..options.listen },
        ttl: options.ttl,
        pin: crypto::sha(&id.cert_der),
        id,
        token: token.clone(),
        start: Instant::now(),
        registry: Registry::new(),
        records: HashMap::new(),
        pending: HashMap::new(),
        live: HashMap::new(),
        logins: Gate::new(),
        waiters: Gate::new(),
        refused: 0,
        noise: (0, 0),
        stop,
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
    let hub = Rc::new(RefCell::new(hub));
    ready(port);
    let tasks = LocalSet::new();
    let result = tasks
        .run_until(async {
            spawn_local(control_loop(hub.clone(), admin));
            tokio::select! {
                r = accept(&hub, listener, cfg) => r,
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
    }
    tasks.run_until(sleep(Duration::from_millis(200))).await;
    let _ = std::fs::remove_file(&file);
    result
}

/// One home, for the limits. IPv6 gives each home at least a /64.
fn source(ip: IpAddr) -> u128 {
    match ip.to_canonical() {
        IpAddr::V4(v) => v.to_ipv6_mapped().to_bits(),
        IpAddr::V6(v) => v.to_bits() >> 64 << 64,
    }
}

/// A place in a gate, given back when it is dropped.
struct Seat {
    hub: Shared,
    slot: usize,
    gate: fn(&mut Hub) -> &mut Gate,
}

impl Seat {
    fn take(hub: &Shared, ip: IpAddr, gate: fn(&mut Hub) -> &mut Gate) -> Option<Self> {
        let slot = gate(&mut hub.borrow_mut()).enter(source(ip))?;
        Some(Self { hub: hub.clone(), slot, gate })
    }
}

impl Drop for Seat {
    fn drop(&mut self) {
        (self.gate)(&mut self.hub.borrow_mut()).leave(self.slot);
    }
}

async fn accept(hub: &Shared, listener: TcpListener, cfg: Arc<ServerConfig>) -> Result<()> {
    let acceptor = TlsAcceptor::from(cfg);
    loop {
        // One broken connection or a full file table must not end the service.
        let Ok((tcp, from)) = listener.accept().await else {
            sleep(Duration::from_millis(100)).await;
            continue;
        };
        let ip = from.ip();
        let Some(seat) = Seat::take(hub, ip, |h| &mut h.logins) else {
            hub.borrow_mut().refused += 1;
            continue;
        };
        let (hub, acceptor) = (hub.clone(), acceptor.clone());
        spawn_local(async move {
            if let Err(e) = connection(&hub, acceptor, tcp, ip, seat).await {
                let mut h = hub.borrow_mut();
                h.refused += 1;
                h.note(format_args!("moenet_closed,{ip},{e}"));
            }
        });
    }
}

enum First {
    Enrol(Box<Enrol>),
    Login(u128, Digest, Hello),
}

async fn connection(hub: &Shared, acceptor: TlsAcceptor, tcp: TcpStream, ip: IpAddr, seat: Seat) -> Result<()> {
    tcp.set_nodelay(true)?;
    let login = async {
        let mut tls = acceptor.accept(tcp).await.map_err(|_| "no moenet handshake")?;
        let c = tls.get_ref().1;
        let first = match c.alpn_protocol() {
            Some(ENROL) => First::Enrol(Box::new(get(&mut tls, STRANGER).await?)),
            Some(TUNNEL) => {
                // rustls has checked signature, dates, authority and use.
                let leaf = c.peer_certificates().and_then(|c| c.first()).ok_or("no certificate")?;
                crypto::has_role(leaf, Role::Worker)?;
                let (code, cert) = (crypto::code(&crypto::spki_of(leaf)?), crypto::sha(leaf));
                First::Login(code, cert, get(&mut tls, STRANGER).await?)
            }
            _ => return Err("no moenet protocol".into()),
        };
        Result::Ok((tls, first))
    };
    let (tls, first) = timeout(STEP, login).await.map_err(|_| "slow login")??;
    match first {
        First::Enrol(asked) => enrol(hub, tls, *asked, ip, seat).await,
        First::Login(code, cert, hello) => {
            drop(seat);
            worker(hub, tls, code, cert, &hello.proof).await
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

/// A certificate is useless without the secret, which both sides take from
/// this connection and never send. Each side first shows that it has saved it.
async fn enrol(hub: &Shared, mut tls: TlsStream<TcpStream>, asked: Enrol, ip: IpAddr, seat: Seat) -> Result<()> {
    let request = asked.request;
    let (spki, digest) = (request.check()?, request.digest()?);
    let pin = hub.borrow().pin;
    let signature = crypto::from_base64(&asked.signature, crypto::SIGNATURE)?;
    crypto::check_request(&spki, tls.get_ref().1, pin, digest, &signature)?;
    let (code, text) = (crypto::code(&spki), crypto::code_text(crypto::code(&spki)));
    // Waiting for a person must not use up the places for logins.
    let waiting = Seat::take(hub, ip, |h| &mut h.waiters);
    drop(seat);
    let (answer, decision) = oneshot::channel();
    let (ttl, ok) = {
        let mut h = hub.borrow_mut();
        let (now, ttl) = (h.now(), h.ttl);
        let ok = waiting.is_some() && h.registry.offer(code, digest, now, ttl.as_millis() as u64);
        if ok {
            let (name, cards) = (&request.name, request.devices.len());
            h.note(format_args!("moenet_pending,{text},{name},{ip},{cards} cards. Compare the code, then approve {text} or deny {text}"));
            let expires = SystemTime::now() + ttl;
            h.pending.insert(code, Pending { request, spki, ip, expires, answer: Some(answer) });
        }
        (ttl, ok)
    };
    let waits = ok.then(|| Waits { hub: hub.clone(), code, digest });
    let mut byte = [0];
    let yes = tokio::select! {
        d = decision, if ok => d.ok(),
        _ = sleep(ttl), if ok => None,
        // It may only wait. An end or a byte too many ends the request.
        _ = tls.read(&mut byte), if ok => return Err("the worker stopped waiting".into()),
        else => None,
    };
    let Some(Approval { granted, cert, at, done }) = yes else {
        drop(waits);
        put(&mut tls, &Answer { granted: None }).await?;
        let _ = timeout(STEP, tls.shutdown()).await;
        return Ok(());
    };
    let certificate = granted.certificate.clone();
    let result = async {
        let secret = Secret::agree(tls.get_ref().1, pin, cert)?;
        put(&mut tls, &Answer { granted: Some(granted) }).await?;
        let saved: Saved = timeout(STEP, get(&mut tls, STRANGER)).await.map_err(|_| "the worker doesn't answer")??;
        let c = tls.get_ref().1;
        secret.check(c, Says::WorkerSaved, pin, cert, &saved.proof)?;
        let proof = secret.prove(c, Says::CoordinatorSaved, pin, cert)?;
        hub.borrow_mut().admit(code, certificate, cert, at, &secret)?;
        Result::Ok(proof)
    }
    .await;
    match result {
        Ok(proof) => {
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

struct Online {
    hub: Shared,
    code: u128,
    session: u64,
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
async fn worker(hub: &Shared, mut tls: TlsStream<TcpStream>, code: u128, cert: Digest, proof: &str) -> Result<()> {
    let text = crypto::code_text(code);
    let (jobs, queue) = mpsc::channel(1);
    let (end, mut ended) = watch::channel(false);
    let login = (|| {
        let mut h = hub.borrow_mut();
        let Some(r) = h.records.get(&code) else { return Err(Refusal::Unknown) };
        let Some(m) = &r.member else { return Err(Refusal::Revoked) };
        let (c, pin) = (tls.get_ref().1, h.pin);
        let answer = prove_back(c, m, pin, cert, proof).map_err(|_| Refusal::Proof)?;
        match h.registry.login(code, cert) {
            Some(session) => {
                h.live.insert(code, Live { session, jobs, end });
                Ok((Online { hub: hub.clone(), code, session }, answer))
            }
            None => match h.registry.state(code) {
                Some((_, _, true)) => Err(Refusal::Revoked),
                Some((true, ..)) => Err(Refusal::Connected),
                // Its key is known, but not this certificate.
                _ => Err(Refusal::Proof),
            },
        }
    })();
    let (online, proof) = match login {
        Ok(o) => o,
        Err(reason) => {
            hub.borrow_mut().note(format_args!("moenet_refused,{text},{reason:?}"));
            put(&mut tls, &Welcome { accepted: false, proof: None, reason: Some(reason) }).await?;
            let _ = timeout(STEP, tls.shutdown()).await;
            return Ok(());
        }
    };
    put(&mut tls, &Welcome { accepted: true, proof: Some(proof), reason: None }).await?;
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

/// Asks a waiting worker for its offer and measures the connection.
async fn inspect<R: AsyncRead + Unpin>(
    incoming: impl Future<Output = (R, Result<Vec<u8>>)> + Unpin,
    w: &mut (impl AsyncWrite + Unpin),
) -> Result<(R, Value)> {
    put(w, &Ask::Offer {}).await?;
    let mut beat = ticker();
    let mut incoming = incoming;
    // The worker may have to wait for its card.
    let asked = async {
        loop {
            tokio::select! {
                m = &mut incoming => break Result::Ok(m),
                _ = beat.tick() => wire::beat(w).await?,
            }
        }
    };
    let (mut r, m) = timeout(PREPARE, asked).await.map_err(|_| "no offer from the worker")??;
    let offer = parse::<Offered>(&m?)?.offer.map(Offer::check).transpose()?;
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
async fn attend(online: &Online, tls: TlsStream<TcpStream>, mut queue: mpsc::Receiver<Job>) -> Result<()> {
    let (r, mut w) = io::split(tls);
    let mut incoming = Box::pin(message(r));
    let mut beat = ticker();
    let mut job: Option<(Job, Instant)> = None;
    loop {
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
            Some(mut j) = queue.recv(), if job.is_none() => match &j.ask {
                Some(open) => {
                    put(&mut w, open).await?;
                    job = Some((j, Instant::now() + PREPARE));
                }
                None => {
                    let (r, value) = inspect(incoming, &mut w).await?;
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

/// The local program and the worker check every byte themselves. This only
/// carries them. Both sides send signs of life, so silence means a fault.
async fn bridge(job: Job, r: ReadHalf<TlsStream<TcpStream>>, w: WriteHalf<TlsStream<TcpStream>>) -> Result<()> {
    let idle = Duration::from_millis(job.timeout_ms) + STEP;
    let (local_r, local_w) = io::split(job.local);
    tokio::try_join!(carry(local_r, w, idle), carry(r, local_w, idle))?;
    Ok(())
}

async fn carry(mut r: impl AsyncRead + Unpin, mut w: impl AsyncWrite + Unpin, idle: Duration) -> Result<()> {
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
    let code = crypto::parse_code(c.id.as_deref().unwrap_or_default())?;
    let result = hub.borrow_mut().approve(code)?;
    result.await.map_err(|_| "the worker's connection ended")?
}

fn command(hub: &Shared, c: Command) -> Result<Value> {
    let mut h = hub.borrow_mut();
    match c.command.as_str() {
        "list" => return Ok(h.list()),
        "stop" => return Ok("Stopping the coordinator".into()),
        _ => (),
    }
    let code = crypto::parse_code(c.id.as_deref().unwrap_or_default())?;
    Ok(Value::String(match c.command.as_str() {
        "deny" => h.deny(code)?,
        "revoke" => h.revoke(code)?,
        _ => return Err("unknown command for this coordinator".into()),
    }))
}

type Back = (platform::Stream, crate::Error);

/// Hands the local connection to the worker's own task.
fn open(hub: &Shared, c: Command, s: platform::Stream) -> std::result::Result<(), Back> {
    let checked = (|| {
        let code = crypto::parse_code(c.id.as_deref().unwrap_or_default())?;
        let cert = crypto::digest(c.peer_sha256.as_deref().unwrap_or_default())?;
        if c.command == "inspect" {
            return Ok((code, cert, None, 0));
        }
        let plan_sha256 = c.plan_sha256.unwrap_or_default();
        crypto::digest(&plan_sha256)?;
        let timeout_ms = c.timeout_ms.unwrap_or_default();
        if !LIMITS.contains(&timeout_ms) {
            return Err("timeout_ms must be between 1000 and 600000".into());
        }
        let open = Ask::Open { plan_sha256, timeout_ms, assignment: c.assignment };
        Result::Ok((code, cert, Some(open), timeout_ms))
    })();
    let (code, cert, ask, timeout_ms) = match checked {
        Ok(c) => c,
        Err(e) => return Err((s, e)),
    };
    let mut h = hub.borrow_mut();
    let Some(session) = h.registry.claim(code, cert) else {
        let why = match h.registry.state(code) {
            None => "unknown worker",
            Some((_, _, true)) => "this worker was revoked",
            Some((_, true, _)) => "this worker already runs a session",
            Some((false, ..)) => "this worker isn't connected",
            _ => "this worker has another certificate",
        };
        return Err((s, why.into()));
    };
    let sent = match h.live.get(&code) {
        Some(l) => l.jobs.try_send(Job { ask, timeout_ms, local: s }).map_err(|e| e.into_inner().local),
        None => Err(s),
    };
    sent.map_err(|s| {
        h.registry.free(code, session);
        (s, "this worker isn't connected".into())
    })
}
