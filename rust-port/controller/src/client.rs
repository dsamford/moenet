//! The worker's side. It opens every connection itself. What it runs comes
//! from its owner: the coordinator can only name the plan it expects.
use crate::{
    crypto::{self, Key, Says, Secret},
    platform,
    rules::{pause, Digest},
    server::{message, ticker},
    state::{self, Credentials, Enrolment, Lock},
    tls,
    wire::{self, *},
    Final, Result,
};
use moenet_transport::{relay, verify, worker, Worker};
use std::{
    future::Future,
    path::PathBuf,
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};
use tokio::{
    io::{self, AsyncRead, AsyncWriteExt, ReadBuf},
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
        // A key may be left by a crash before the request was saved.
        let key = if file.exists() {
            Key::from_pem(&state::read(&file)?)?
        } else {
            let key = Key::new()?;
            state::write(&file, &key.pem())?;
            key
        };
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
    let member = Credentials::path(&j.state);
    if member.exists() {
        // Also after an enrolment whose last message got lost.
        match login(&e.server, pin, &Credentials::load(&j.state)?).await? {
            Ok(_) | Err(Refusal::Connected) => return Ok(format!("{code} is already enrolled")),
            Err(Refusal::Unknown) => std::fs::remove_file(&member)?,
            Err(r) => return Err(refused(r)),
        }
    }
    let mut tls = tls::dial(&e.server, tls::client(pin, None)?).await?;
    eprintln!("moenet_code,{code}. Compare it with the coordinator's owner, who has to approve it");
    let signature = crypto::sign_request(&key, tls.get_ref().1, pin, e.request.digest()?)?;
    let signature = crypto::to_base64(&signature);
    put(&mut tls, &Enrol { request: e.request, signature }).await?;
    let answer: Answer = timeout(DECISION, get(&mut tls, MEMBER))
        .await
        .map_err(|_| "nobody approved this worker in time")??;
    let g = answer.granted.ok_or("the enrolment was denied or expired")?;
    let cert = crypto::sha(&crypto::cert_der(&g.certificate)?);
    let secret = Secret::agree(tls.get_ref().1, pin, cert)?;
    Credentials::check(key, &g.ca, &g.certificate, secret.clone())?.save(&j.state, &g)?;
    let proof = secret.prove(tls.get_ref().1, Says::WorkerSaved, pin, cert)?;
    let lost = "the coordinator didn't confirm the enrolment. Run the same command again";
    put(&mut tls, &Saved { proof }).await.map_err(|_| lost)?;
    let saved: Saved = timeout(STEP, get(&mut tls, STRANGER)).await.map_err(|_| lost)?.map_err(|_| lost)?;
    secret.check(tls.get_ref().1, Says::CoordinatorSaved, pin, cert, &saved.proof)?;
    Ok(format!("{code} is enrolled"))
}

/// Connects as a member. Both sides prove the secret before anything else.
async fn login(
    server: &Address,
    pin: Digest,
    c: &Credentials,
) -> Result<std::result::Result<TlsStream<TcpStream>, Refusal>> {
    let cert = crypto::sha(&c.cert_der);
    let mut tls = tls::dial(server, tls::client(pin, Some(c))?).await?;
    let proof = c.secret.prove(tls.get_ref().1, Says::WorkerLogin, pin, cert)?;
    put(&mut tls, &Hello { proof }).await?;
    let w: Welcome = timeout(STEP, get(&mut tls, STRANGER))
        .await
        .map_err(|_| "the coordinator doesn't answer")??;
    match (w.accepted, w.proof, w.reason) {
        (true, Some(proof), None) => {
            c.secret.check(tls.get_ref().1, Says::CoordinatorLogin, pin, cert, &proof)?;
            Ok(Ok(tls))
        }
        (false, None, Some(r)) => Ok(Err(r)),
        _ => Err("invalid answer from the coordinator".into()),
    }
}

fn refused(r: Refusal) -> crate::Error {
    Final(
        match r {
            Refusal::Unknown => "the coordinator doesn't know this worker. Enrol it with `join`",
            Refusal::Revoked => "the coordinator's owner revoked this worker",
            Refusal::Proof => "the coordinator refused this worker's secret. Enrol with a new --state folder",
            Refusal::Connected => return "the coordinator still holds the earlier connection".into(),
        }
        .into(),
    )
    .into()
}

pub struct Work {
    pub state: PathBuf,
    pub worker: Worker,
    pub plan_sha256: String,
    pub once: bool,
}

/// Connects again after every end, except when that can't help. With `once`
/// it returns the result of the first engine session.
pub async fn work(w: Work, mut stop: watch::Receiver<bool>) -> Result<()> {
    crypto::digest(&w.plan_sha256)?;
    check_files(&w).await?;
    let _lock = Lock::take(&w.state)?;
    let e: Enrolment = state::load(&Enrolment::path(&w.state))
        .map_err(|_| "enrol this worker first with `join`")?;
    let code = crypto::code_text(crypto::code(&e.request.check()?));
    let pin = crypto::digest(&e.pin)?;
    let mut failures = 0;
    loop {
        if *stop.borrow() {
            return Ok(());
        }
        let mut welcome = false;
        let c = Credentials::load(&w.state)?;
        if let n @ ..=7 = crypto::days_left(&c.cert_der)? {
            eprintln!("moenet_expires,{n} days. Enrol again with a new --state folder");
        }
        let result = session(&w, &e.server, pin, &c, &code, &mut welcome, &mut stop).await;
        match result {
            Ok(End::Stopped) => return Ok(()),
            Ok(End::Session(r)) => {
                match &r {
                    Ok(()) => eprintln!("moenet_session,ok"),
                    Err(e) => eprintln!("moenet_session,failed,{e}"),
                }
                if w.once {
                    return r;
                }
            }
            Err(e) if e.is::<Final>() => return Err(e),
            Err(e) => eprintln!("moenet_offline,{e}"),
        }
        failures = if welcome { 0 } else { failures + 1 };
        let ms = pause(failures, u32::from_ne_bytes(crypto::random()?));
        tokio::select! {
            _ = sleep(Duration::from_millis(ms)) => (),
            _ = stop.wait_for(|s| *s) => (),
        }
    }
}

enum End {
    Stopped,
    Session(Result<()>),
}

async fn check_files(w: &Work) -> Result<()> {
    let (worker, plan) = (w.worker.clone(), w.plan_sha256.clone());
    tokio::task::spawn_blocking(move || {
        verify(&worker.exe, moenet_transport::digest(&worker.sha256)?)?;
        verify(&worker.plan, moenet_transport::digest(&plan)?)
    })
    .await?
}

async fn session(
    w: &Work,
    server: &Address,
    pin: Digest,
    c: &Credentials,
    code: &str,
    welcome: &mut bool,
    stop: &mut watch::Receiver<bool>,
) -> Result<End> {
    let tls = tokio::select! {
        r = login(server, pin, c) => r?.map_err(refused)?,
        _ = stop.wait_for(|s| *s) => return Ok(End::Stopped),
    };
    *welcome = true;
    eprintln!("moenet_connected,{code}");
    let (r, mut out) = io::split(tls);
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
                let open: Open = parse(&m?)?;
                if open.op != "open" || !LIMITS.contains(&open.timeout_ms) {
                    return Err("unknown request from the coordinator".into());
                }
                let reason = if open.plan_sha256 != w.plan_sha256 {
                    Some(NotOpened::Plan)
                } else {
                    check_files(w).await.err().map(|_| NotOpened::Files)
                };
                put(&mut out, &Opened { open: reason.is_none(), reason }).await?;
                if let Some(reason) = reason {
                    eprintln!("moenet_not_opened,{reason:?}");
                    incoming = Box::pin(message(r));
                    continue;
                }
                let idle = Duration::from_millis(open.timeout_ms);
                let timing = relay::Timing { idle, heartbeat: Some(heartbeat(idle)) };
                let mut stop = end.clone();
                let r = Cut {
                    inner: r,
                    stop: Box::pin(async move { drop(stop.wait_for(|s| *s).await) }),
                };
                let grace = Duration::from_secs(30);
                return Ok(End::Session(worker::run(&w.worker, io::join(r, out), timing, grace).await));
            }
        }
    }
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

impl<R: AsyncRead + Unpin> AsyncRead for Cut<R> {
    fn poll_read(mut self: Pin<&mut Self>, c: &mut Context<'_>, b: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        // After this error the relay doesn't read again, so the finished
        // future isn't polled twice.
        if self.stop.as_mut().poll(c).is_ready() {
            return Poll::Ready(Err(io::ErrorKind::ConnectionAborted.into()));
        }
        Pin::new(&mut self.inner).poll_read(c, b)
    }
}
