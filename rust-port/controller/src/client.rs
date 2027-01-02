//! The worker's side. It opens every connection itself. What it runs comes
//! from its owner: the coordinator can only name the plan it expects.
use crate::{
    crypto::{self, Key, Says, Secret},
    farewell, former,
    keep::{self, Loaded, Origin, Seen, Waiting},
    limit::Limited,
    modules::{self, Notes},
    platform,
    offer::{self, Allowed, Assignment},
    report::{self, Counted, Outbox, Part, Reason, Running, Shared, Tested},
    rules::{pause, Digest},
    selftest, speed,
    server::{collect, message, ticker},
    share,
    state::{self, Credentials, Enrolment, Lock},
    tls,
    wire::{self, *},
    Final, Result,
};
use moenet_transport::{
    relay, verify,
    worker::{self, Kept, Link},
    Worker,
};
use std::{
    future::Future,
    path::PathBuf,
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};
use tokio::{
    io::{self, AsyncRead, AsyncWrite, AsyncWriteExt, ReadBuf},
    net::TcpStream,
    sync::watch,
    time::{sleep, timeout},
};
use tokio_rustls::client::TlsStream;

pub struct Join {
    pub state: PathBuf,
    pub server: Address,
    pub pin: String,
    pub name: Option<String>,
    pub devices: Vec<String>,
}

/// The owner has five minutes. The answer may travel a little longer.
const DECISION: Duration = Duration::from_secs(315);

pub async fn join(j: Join) -> Result<String> {
    let _lock = Lock::take(&j.state)?;
    let pin = crypto::digest(&j.pin)?;
    j.server.check()?;
    let path = Enrolment::path(&j.state);
    let file = Credentials::key_path(&j.state);
    let (e, key) = if path.exists() {
        let e: Enrolment = state::load(&path)?;
        let other = e.server != j.server
            || e.pin != j.pin
            || j.name.is_some_and(|n| e.request.name != n)
            || e.request.devices != j.devices;
        if other {
            return Err("these settings differ from the earlier enrolment. Use a new --state folder".into());
        }
        (e, Key::from_pem(&state::read(&file)?)?)
    } else {
        let key = own_key(&j.state)?;
        let name = j.name.unwrap_or_else(platform::host);
        if !dns(&name) {
            return Err("give this worker a name with --name. Letters, digits, dots and hyphens".into());
        }
        let request = Request::new(&key.spki(), &name, &j.devices)?;
        let e = Enrolment { server: j.server, pin: j.pin, request };
        state::save(&path, &e)?;
        (e, key)
    };
    let spki = e.request.check()?;
    if spki != key.spki() {
        return Err("the saved key and request don't belong together".into());
    }
    let code = crypto::code_text(crypto::code(&spki));
    let unknown = Credentials::path(&j.state).exists();
    if unknown {
        // Also after an enrolment whose last message got lost.
        match login(&e.server, pin, &Credentials::load(&j.state)?, Purpose::Work).await? {
            Ok(_) | Err(Refusal::Connected) => return Ok(format!("{code} is already enrolled")),
            Err(Refusal::Unknown) => (),
            Err(r) => return Err(refused(r)),
        }
    }
    let mut tls = tls::dial(&e.server, tls::client(pin, None)?).await.map_err(|e| {
        if e.is::<Final>() {
            return e;
        }
        format!("{e}. If the address is right, the coordinator's owner first has to run `moenet-net enrol`").into()
    })?;
    eprintln!("moenet_code,{code}. Compare it with the coordinator's owner, who has to approve it");
    let signature = crypto::sign_request(&key, tls.get_ref().1, pin, e.request.digest()?)?;
    let signature = crypto::to_base64(&signature);
    put(&mut tls, &Enrol { request: e.request, signature }).await?;
    let answer: Answer = timeout(DECISION, get(&mut tls, MEMBER))
        .await
        .map_err(|_| "nobody approved this worker in time")??;
    let g = answer.granted.ok_or("the enrolment was denied or expired")?;
    let cert = crypto::sha(&spki);
    let secret = Secret::agree(tls.get_ref().1, pin, cert)?;
    let c = Credentials::check(key, &g.ca, &g.certificate, secret.clone())?;
    let shown = tls.get_ref().1.peer_certificates().and_then(|c| c.first()).ok_or("no certificate")?;
    crypto::signed_by(shown, &c.ca_der)?;
    c.in_force()?;
    if unknown {
        Credentials::set_aside(&j.state)?;
    }
    c.save(&j.state, &g)?;
    let proof = secret.prove(tls.get_ref().1, Says::WorkerSaved, pin, cert)?;
    let lost = "the coordinator didn't confirm the enrolment. Run the same command again";
    put(&mut tls, &Saved { proof }).await.map_err(|_| lost)?;
    let saved: Saved = timeout(STEP, get(&mut tls, STRANGER)).await.map_err(|_| lost)?.map_err(|_| lost)?;
    secret.check(tls.get_ref().1, Says::CoordinatorSaved, pin, cert, &saved.proof)?;
    Ok(format!("{code} is enrolled"))
}

/// A new one is saved before anybody hears of it. An earlier one may be left
/// by a crash before the request was saved.
fn own_key(state: &std::path::Path) -> Result<Key> {
    let file = Credentials::key_path(state);
    if file.exists() {
        return Key::from_pem(&state::read(&file)?);
    }
    let key = Key::new()?;
    state::write(&file, &key.pem())?;
    Ok(key)
}

/// Connects as a member. Both sides prove the secret before anything else.
pub async fn login(
    server: &Address,
    pin: Digest,
    c: &Credentials,
    purpose: Purpose,
) -> Result<std::result::Result<TlsStream<TcpStream>, Refusal>> {
    prove(tls::dial(server, tls::client(pin, Some(c))?).await?, pin, c, purpose).await
}

/// The same on a connection that is open already.
pub async fn login_on(
    tcp: TcpStream,
    pin: Digest,
    c: &Credentials,
    purpose: Purpose,
) -> Result<std::result::Result<TlsStream<TcpStream>, Refusal>> {
    prove(tls::over(async { Ok(tcp) }, tls::client(pin, Some(c))?).await?, pin, c, purpose).await
}

async fn prove(
    mut tls: TlsStream<TcpStream>,
    pin: Digest,
    c: &Credentials,
    purpose: Purpose,
) -> Result<std::result::Result<TlsStream<TcpStream>, Refusal>> {
    let cert = crypto::identity(&c.cert_der)?;
    let proof = c.secret.prove(tls.get_ref().1, Says::WorkerLogin, pin, cert)?;
    put(&mut tls, &Hello { proof, purpose }).await?;
    let w: Welcome = timeout(STEP, get(&mut tls, STRANGER))
        .await
        .map_err(|_| "the coordinator doesn't answer")??;
    match (w.accepted, w.proof, w.reason) {
        (true, Some(proof), None) => {
            c.secret.check(tls.get_ref().1, Says::CoordinatorLogin, pin, cert, &proof)?;
            Ok(Ok(tls))
        }
        (false, Some(proof), Some(r @ (Refusal::Connected | Refusal::Revoked))) => {
            let (key, says) = match r {
                Refusal::Connected => (c.secret.clone(), Says::Connected),
                _ => (c.secret.farewell()?, Says::Revoked),
            };
            key.check(tls.get_ref().1, says, pin, cert, &proof)?;
            Ok(Err(r))
        }
        (false, None, Some(r @ (Refusal::Unknown | Refusal::Proof))) => Ok(Err(r)),
        _ => Err("invalid answer from the coordinator".into()),
    }
}

const UNKNOWN: &str = "the coordinator doesn't know this worker. If that stays so, enrol it again with `join`";

/// Only a proven answer ends this program.
pub fn refused(r: Refusal) -> crate::Error {
    match r {
        Refusal::Revoked => Final("the coordinator's owner revoked this worker".into()).into(),
        Refusal::Connected => "the coordinator still holds the earlier connection".into(),
        Refusal::Unknown => UNKNOWN.into(),
        Refusal::Proof => "the coordinator refused this worker's secret. If that stays so, enrol with a new --state folder".into(),
    }
}

pub struct Work {
    pub state: PathBuf,
    pub plan: Plan,
    pub once: bool,
    pub direct: crate::peers::Options,
    /// Model files that the coordinator's owner may fetch.
    pub share: Option<std::sync::Arc<share::Shared>>,
}

/// What the worker's owner allows.
pub enum Plan {
    /// One engine with one plan file and its SHA-256.
    Fixed(Worker, String),
    /// Any assignment within the owner's limits.
    Offer(Box<Allowed>),
}

/// Connects again after every end, except when that can't help. With `once`
/// it returns the result of the first engine session.
pub async fn work(w: Work, stop: watch::Receiver<bool>) -> Result<()> {
    check_files(&w.plan).await?;
    let _lock = Lock::take(&w.state)?;
    if let Plan::Offer(a) = &w.plan {
        eprintln!("moenet_host_memory,up to {} MiB", a.memory());
        // They only end the connection, without a reason.
        if a.cards().count() > 8 {
            eprintln!("moenet_warning,this offer has {} cards. Coordinators from before 2027-01-02 take 8 at most and leave this worker out", a.cards().count());
        }
    }
    let mut notes = None;
    let mut held = None;
    let result = sessions(&w, &mut notes, &mut held, stop).await;
    if let Some(mut h) = held {
        h.release().await;
    }
    if let Some(n) = notes {
        n.close().await;
    }
    result
}

/// The part of the session's report to which the engine's log belongs now.
type Log = Shared<Shared<Part>>;

async fn sessions(w: &Work, notes: &mut Option<Notes>, held: &mut Option<Waiting<Log>>, mut stop: watch::Receiver<bool>) -> Result<()> {
    let mut older = older(&w.state)?;
    let mut upgrade = !Credentials::path(&w.state).exists();
    if upgrade && older.is_none() {
        return Err("enrol this worker first with `join`".into());
    }
    if let Plan::Offer(a) = &w.plan {
        if !a.verify_layers(&stop).await? {
            return Ok(());
        }
    }
    let tested = match &w.plan {
        Plan::Offer(a) => selftest::all(&w.state, a, stop.clone()).await?,
        Plan::Fixed(..) => Some(vec![]),
    };
    let Some(tested) = tested else { return Ok(()) };
    if let Plan::Offer(a) = &w.plan {
        if !speed::worker(&w.state, a, &stop).await? {
            return Ok(());
        }
    }
    let mut failures = 0;
    loop {
        if *stop.borrow() {
            return Ok(());
        }
        if let Some(old) = older.as_ref().filter(|_| upgrade) {
            let moved = tokio::select! {
                r = old.upgrade(&w.state, own_key(&w.state)?) => r,
                _ = stop.wait_for(|s| *s) => return Ok(()),
            };
            // It may have been saved before the connection broke.
            upgrade = !Credentials::path(&w.state).exists();
            if let Err(e) = moved {
                if e.is::<Final>() {
                    return Err(e);
                }
                eprintln!("moenet_offline,{e}");
                failures += 1;
                rest(failures, &mut stop).await?;
                continue;
            }
        }
        let e: Enrolment = state::load(&Enrolment::path(&w.state))?;
        let code = crypto::code_text(crypto::code(&e.request.check()?));
        let pin = crypto::digest(&e.pin)?;
        let notes = match notes {
            Some(n) => n,
            None => notes.insert(modules::worker(w.state.clone(), e.server.clone(), pin, w.direct.clone(), w.share.clone())?),
        };
        let _ = notes.here.reports.tested.set(tested.clone());
        let mut welcome = false;
        let c = Credentials::load(&w.state)?;
        match crypto::days_left(&c.cert_der)? {
            n if n < -(tls::LATE as i64) => eprintln!(
                "moenet_expired,{} days ago. That is too late to renew it. The coordinator's owner has to revoke this worker. Then enrol it in a new --state folder", -n),
            n @ ..=7 => eprintln!("moenet_expires,{n} days. The coordinator renews this by itself once it is reachable"),
            _ => (),
        }
        let result = session(w, &e.server, pin, &c, notes, &code, &mut welcome, held, &mut stop).await;
        match result {
            Ok(End::Stopped) => return Ok(()),
            Ok(End::Session(r, running)) => {
                notes.send(farewell::NAME, farewell::after(&r, *stop.borrow()));
                match &r {
                    Ok(()) => eprintln!("moenet_session,ok"),
                    Err(e) => eprintln!("moenet_session,failed,{e}"),
                }
                let here = &notes.here.reports;
                if let Some(run) = &running {
                    let reason = match &r {
                        _ if *stop.borrow() => Reason::Stopped,
                        Ok(()) => Reason::Done,
                        Err(_) => Reason::Failed,
                    };
                    if let Some(note) = here.end(run, reason) {
                        notes.send(report::NAME, note);
                    }
                }
                if w.once {
                    if let Some(run) = running.filter(|run| run.send && !*stop.borrow()) {
                        here.settle(&run.session).await;
                    }
                    return r;
                }
            }
            Err(e) if e.is::<Final>() => return Err(e),
            Err(e) => {
                // The connection broke before the coordinator had saved it.
                upgrade = e.to_string() == UNKNOWN;
                eprintln!("moenet_offline,{e}");
            }
        }
        if welcome {
            older = None;
        }
        failures = if welcome { 0 } else { failures + 1 };
        rest(failures, &mut stop).await?;
    }
}

async fn rest(failures: u32, stop: &mut watch::Receiver<bool>) -> Result<()> {
    let ms = pause(failures, u32::from_ne_bytes(crypto::random()?));
    tokio::select! {
        _ = sleep(Duration::from_millis(ms)) => (),
        _ = stop.wait_for(|s| *s) => (),
    }
    Ok(())
}

/// This worker's older enrolment, if it may still be needed. Not if its owner
/// joined another coordinator since.
fn older(state: &std::path::Path) -> Result<Option<former::Worker>> {
    let path = Enrolment::path(state);
    let new: Option<Enrolment> = if path.exists() { Some(state::load(&path)?) } else { None };
    let member = Credentials::path(state).exists();
    match former::Worker::open(state) {
        Ok(old) => Ok(old.filter(|o| new.is_none_or(|e| e.server == o.server))),
        // A member doesn't need it.
        Err(_) if member => Ok(None),
        Err(e) => Err(e),
    }
}

enum End {
    Stopped,
    Session(Result<()>, Option<Running>),
}

async fn check_files(plan: &Plan) -> Result<()> {
    let (worker, plan) = match plan {
        Plan::Fixed(worker, plan) => (worker.clone(), plan.clone()),
        Plan::Offer(a) => return a.verify().await,
    };
    tokio::task::spawn_blocking(move || {
        verify(&worker.exe, moenet_transport::digest(&worker.sha256)?)?;
        verify(&worker.plan, moenet_transport::digest(&plan)?)
    })
    .await?
}

struct Ready {
    worker: Worker,
    asked: Option<Assignment>,
    /// If the engine can outlive a lost connection, and its owner allows it.
    origin: Option<Origin>,
}

/// The engine of the last connection, if it waits for exactly this request.
/// Otherwise the card is free afterwards.
async fn kept(held: &mut Option<Waiting<Log>>, pin: Digest, digest: &str, assignment: Option<&str>) -> Option<Loaded<Log>> {
    let h = held.as_mut()?;
    let l = match assignment {
        Some(text) if crypto::text(crypto::sha(text.as_bytes())) == digest => h.take(&crypto::text(pin), text).await,
        _ => {
            h.release().await;
            None
        }
    };
    *held = None;
    l
}

/// One link of an engine that can outlive it.
async fn drive(
    l: Loaded<Log>,
    socket: impl AsyncRead + AsyncWrite + Unpin,
    timing: relay::Timing,
    most: Duration,
    held: &mut Option<Waiting<Log>>,
    mut stop: watch::Receiver<bool>,
) -> Result<()> {
    let Loaded { engine, origin, more } = l;
    match engine.link(socket, timing, keep::GRACE).await {
        Link::Over(r) => r,
        Link::Lost(e, mut engine) => {
            // The owner's stop frees the card at once.
            let stopped = *stop.borrow();
            let fresh = engine.loaded() && !stopped && tokio::select! {
                r = engine.settle(keep::GRACE) => r.map_err(|e| eprintln!("moenet_warning,the engine can't stay: {e}")).is_ok(),
                _ = stop.wait_for(|s| *s) => false,
            };
            if fresh {
                *held = Some(Waiting::start(Loaded { engine, origin, more }, most, stop.clone()));
            } else {
                engine.close(keep::GRACE).await?;
            }
            Err(e)
        }
    }
}

/// The engine to start, or why not. The details stay in this worker's log.
async fn prepare(w: &Work, pin: Digest, digest: &str, assignment: Option<&str>) -> std::result::Result<Ready, NotOpened> {
    let no = |why: NotOpened| move |e: crate::Error| {
        eprintln!("moenet_refused,{e}");
        why
    };
    match (&w.plan, assignment) {
        (Plan::Fixed(worker, plan), None) if plan == digest => {
            check_files(&w.plan).await.map_err(no(NotOpened::Files))?;
            Ok(Ready { worker: worker.clone(), asked: None, origin: None })
        }
        (Plan::Offer(a), Some(text)) => {
            if crypto::text(crypto::sha(text.as_bytes())) != digest {
                return Err(NotOpened::Plan);
            }
            let asked = a.accept(text).map_err(no(NotOpened::Offer))?;
            check_files(&w.plan).await.map_err(no(NotOpened::Files))?;
            // Before the engine opens them, so that no change stays unseen.
            let seen = [&a.engine].into_iter().chain(&a.model).map(|f| Seen::now(f.file.clone())).collect::<Result<Vec<_>>>();
            let files = seen.map_err(no(NotOpened::Files))?;
            let (file, keeps) = a.admission(&asked).await.map_err(no(NotOpened::Card))?;
            let keeps = keeps && !a.keep().is_zero();
            let origin = keeps.then(|| Origin { pin: crypto::text(pin), assignment: text.into(), files });
            let plan = std::path::absolute(state::folder(&w.state).join("admission.json"))
                .map_err(|e| no(NotOpened::Files)(e.into()))?;
            state::save(&plan, &file).map_err(no(NotOpened::Files))?;
            eprintln!("moenet_assigned,{},{},{}", asked.first, asked.end, asked.capacity);
            let worker = Worker { exe: a.engine.file.clone(), sha256: a.engine.sha256.clone(), plan };
            Ok(Ready { worker, asked: Some(asked), origin })
        }
        _ => Err(NotOpened::Plan),
    }
}

/// Signs of life while this worker is busy with something else.
pub async fn meanwhile<T>(out: &mut (impl AsyncWrite + Unpin), work: impl Future<Output = T>) -> Result<T> {
    let mut beat = ticker();
    tokio::pin!(work);
    loop {
        tokio::select! {
            t = &mut work => return Ok(t),
            _ = beat.tick() => wire::beat(out).await?,
        }
    }
}

/// The report goes on without its file if the disk is full.
fn begin(w: &Work, asked: Option<&Assignment>, here: &Outbox) -> (Option<Running>, Shared<Part>) {
    let product = match &w.plan {
        Plan::Offer(a) => {
            let all: Vec<_> = a.cards().collect();
            offer::products(all.iter().map(|d| d.product.as_str()))
        }
        Plan::Fixed(..) => String::new(),
    };
    let blocks = asked.map_or((0, 0), |a| (a.first as u32, a.end as u32));
    let session = asked.and_then(|a| a.session.as_deref());
    let path = asked.map_or("", |a| a.path.as_str());
    let all = here.tested.get().map_or(&[][..], Vec::as_slice);
    let tested = all.iter().find(|(p, _)| p == path).map_or(Tested::UNKNOWN, |(_, t)| *t);
    let (running, part) = match here.begin(session, blocks, &product, tested) {
        Ok(r) => (Some(r.clone()), r.part),
        Err(e) => {
            eprintln!("moenet_warning,no report: {e}");
            (None, Shared::new(report::part(blocks, &product, tested).into()))
        }
    };
    report::lock(&part).attention = asked.map(|a| a.attention);
    (running, part)
}

#[allow(clippy::too_many_arguments)]
async fn session(
    w: &Work,
    server: &Address,
    pin: Digest,
    c: &Credentials,
    notes: &Notes,
    code: &str,
    welcome: &mut bool,
    held: &mut Option<Waiting<Log>>,
    stop: &mut watch::Receiver<bool>,
) -> Result<End> {
    let tls = tokio::select! {
        r = login(server, pin, c, Purpose::Work) => r?.map_err(refused)?,
        _ = stop.wait_for(|s| *s) => return Ok(End::Stopped),
    };
    *welcome = true;
    eprintln!("moenet_connected,{code}");
    let newer = tls.get_ref().1.alpn_protocol() == Some(TUNNEL);
    let (r, out) = io::split(tls);
    let mut out = Limited::new(out, notes.here.line.clone());
    let mut incoming = Box::pin(message(r));
    let mut beat = ticker();
    let end = stop.clone();
    loop {
        tokio::select! {
            _ = stop.wait_for(|s| *s) => {
                let _ = timeout(STEP, out.shutdown()).await;
                return Ok(End::Stopped);
            }
            _ = beat.tick() => wire::beat(&mut out).await?,
            (r, m) = &mut incoming => {
                let (digest, timeout_ms, assignment) = match parse(&m?)? {
                    Ask::Open { plan_sha256, timeout_ms, assignment } if LIMITS.contains(&timeout_ms) =>
                        (plan_sha256, timeout_ms, assignment),
                    Ask::Open { .. } => return Err("unknown request from the coordinator".into()),
                    ask => {
                        // The answer names the free memory of the cards.
                        if let (Some(h), Ask::Offer {}) = (held.as_mut(), &ask) {
                            meanwhile(&mut out, h.release()).await?;
                            *held = None;
                        }
                        let r = inform(w, c, ask, r, &mut out, welcome, newer).await?;
                        incoming = Box::pin(message(r));
                        continue;
                    }
                };
                let _awake = platform::awake();
                let loaded = meanwhile(&mut out, kept(held, pin, &digest, assignment.as_deref())).await?;
                if let (Some(l), Plan::Offer(a)) = (loaded, &w.plan) {
                    if let Err(e) = put(&mut out, &Opened { open: true, reason: None }).await {
                        *held = Some(Waiting::start(l, a.keep(), end.clone()));
                        return Err(e);
                    }
                    let asked: Assignment = serde_json::from_str(&l.origin.assignment)?;
                    let (running, part) = begin(w, Some(&asked), &notes.here.reports);
                    *report::lock(&l.more) = part.clone();
                    let socket = Counted(io::join(Cut::new(r, &end), Cut::new(out, &end)), part);
                    let _running = share::running(&w.state);
                    return Ok(End::Session(drive(l, socket, timing(timeout_ms), a.keep(), held, end.clone()).await, running));
                }
                let engine = meanwhile(&mut out, prepare(w, pin, &digest, assignment.as_deref())).await?;
                put(&mut out, &Opened { open: engine.is_ok(), reason: engine.as_ref().err().copied() }).await?;
                let Ready { worker, asked, origin } = match engine {
                    Ok(e) => e,
                    Err(reason) => {
                        eprintln!("moenet_not_opened,{reason:?}");
                        incoming = Box::pin(message(r));
                        continue;
                    }
                };
                let (r, out) = (Cut::new(r, &end), Cut::new(out, &end));
                let _running = share::running(&w.state);
                let (running, part) = begin(w, asked.as_ref(), &notes.here.reports);
                let mut learner = match (&w.plan, &asked) {
                    (Plan::Offer(a), Some(asked)) => speed::Learner::new(&w.state, a, asked),
                    _ => None,
                };
                let log: Log = Shared::new(part.clone().into());
                let more = log.clone();
                let line = move |l: &str| {
                    let part = report::lock(&log).clone();
                    report::lock(&part).line(l);
                    learner.iter_mut().for_each(|n| n.line(l));
                };
                let socket = Counted(io::join(r, out), part);
                let timing = timing(timeout_ms);
                let result = match (origin, &w.plan) {
                    (Some(origin), Plan::Offer(a)) => match Kept::start(&worker, line) {
                        Ok(k) => drive(Loaded { engine: k.into(), origin, more }, socket, timing, a.keep(), held, end.clone()).await,
                        Err(e) => Err(e),
                    },
                    _ => worker::run(&worker, socket, timing, keep::GRACE, line).await,
                };
                return Ok(End::Session(result, running));
            }
        }
    }
}

/// Questions before a session.
async fn inform<R: AsyncRead + Unpin>(
    w: &Work,
    c: &Credentials,
    ask: Ask,
    r: R,
    out: &mut (impl AsyncWrite + Unpin),
    welcome: &mut bool,
    newer: bool,
) -> Result<R> {
    match ask {
        Ask::Offer {} => {
            let offer = meanwhile(out, async {
                match &w.plan {
                    Plan::Offer(a) => a.offer(newer).await.map_err(|e| eprintln!("moenet_no_offer,{e}")).ok(),
                    Plan::Fixed(..) => None,
                }
            });
            let offer = offer.await?;
            put(out, &Offered { offer }).await?;
        }
        Ask::Give {} => wire::burst(out).await?,
        Ask::Take {} => {
            let (r, ms) = collect(r).await?;
            put(out, &Took { ms }).await?;
            return Ok(r);
        }
        Ask::Renew(new) => {
            let saved = c.renew(&w.state, &new);
            match &saved {
                Ok(()) => eprintln!("moenet_renewed"),
                Err(e) => eprintln!("moenet_not_renewed,{e}"),
            }
            // Otherwise the pause before the next connection grows.
            *welcome = saved.is_ok() || c.in_force().is_ok();
            put(out, &Renewed { saved: saved.is_ok() }).await?;
        }
        Ask::Echo {} | Ask::Open { .. } => put(out, &Took { ms: 0. }).await?,
    }
    Ok(r)
}

/// All versions of this program give signs of life equally often.
pub fn timing(ms: u64) -> relay::Timing {
    let idle = Duration::from_millis(ms);
    let beat = Some(heartbeat(idle));
    relay::Timing { idle, heartbeat: beat, peer: beat }
}

pub fn heartbeat(idle: Duration) -> Duration {
    (idle / 3).min(Duration::from_secs(5))
}

/// Looks like a lost link once the owner stops this program. The launcher then
/// closes the engine's input and lets the card finish its batch.
struct Cut<R> {
    inner: R,
    stop: Pin<Box<dyn Future<Output = ()>>>,
}

impl<T> Cut<T> {
    fn new(inner: T, stop: &watch::Receiver<bool>) -> Self {
        let mut stop = stop.clone();
        Self { inner, stop: Box::pin(async move { drop(stop.wait_for(|s| *s).await) }) }
    }

    // After this error the relay doesn't use either half again, so the
    // finished future isn't polled twice.
    fn check(&mut self, c: &mut Context<'_>) -> io::Result<()> {
        if self.stop.as_mut().poll(c).is_ready() { Err(io::ErrorKind::ConnectionAborted.into()) } else { Ok(()) }
    }
}

/// The stop also has to reach a worker that only waits for its limit.
impl<W: AsyncWrite + Unpin> AsyncWrite for Cut<W> {
    fn poll_write(mut self: Pin<&mut Self>, c: &mut Context<'_>, b: &[u8]) -> Poll<io::Result<usize>> {
        self.check(c)?;
        Pin::new(&mut self.inner).poll_write(c, b)
    }
    fn poll_flush(mut self: Pin<&mut Self>, c: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(c)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, c: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(c)
    }
}

impl<R: AsyncRead + Unpin> AsyncRead for Cut<R> {
    fn poll_read(mut self: Pin<&mut Self>, c: &mut Context<'_>, b: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        self.check(c)?;
        Pin::new(&mut self.inner).poll_read(c, b)
    }
}
