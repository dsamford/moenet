//! The open port, on a thread of its own. Everything that a stranger can
//! cause happens here: limits, handshakes and the first message. Connections
//! that passed go to the other thread, so sessions don't wait for strangers.
use crate::{
    crypto::{self, Role},
    rules::{Digest, Gate, Rate},
    state::Identity,
    tls::{self, Configs},
    wire::{get, put, Answer, Enrol, Hello, Request, ENROL, STEP, STRANGER, TUNNEL, TUNNEL_3, UPGRADE},
    Result,
};
use rustls::{server::Acceptor, ServerConfig};
use std::{
    cell::RefCell,
    collections::HashMap,
    net::{IpAddr, SocketAddr},
    pin::Pin,
    rc::Rc,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, MutexGuard,
    },
    task::{ready, Context, Poll},
    thread::JoinHandle,
    time::Duration,
};
use tokio::{
    io::{self, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf},
    net::{TcpListener, TcpStream},
    sync::{mpsc, oneshot},
    task::{spawn_local, LocalSet},
    time::{sleep, timeout, Instant},
};
use tokio_rustls::{server::TlsStream, LazyConfigAcceptor};

/// A worker sends its first bytes at once. So a silent connection may keep
/// its place for a short time only.
const HELLO: Duration = Duration::from_secs(3);

/// Costs and savings of a rate limit, in ms.
type Pace = (u64, u64);
/// 2 handshakes per second for one address, 10 at once.
const ADDRESS: Pace = (500, 5000);
/// 20 per second for all strangers together, 40 at once.
const STRANGERS: Pace = (50, 2000);
/// The same again for members' addresses, and half of it for one of them.
const MEMBERS: Pace = (50, 2000);
const MEMBER_ADDRESS: Pace = (100, 3200);
/// Addresses whose pace is remembered.
const ADDRESSES: usize = 4096;

/// Bytes that a stranger may send: handshake and first message, then while it
/// waits, then its last message. TLS has records that carry nothing but cost
/// time, so these limits count everything.
const FIRST: usize = 32 << 10;
const WAITING: usize = 1 << 10;
const LAST: usize = 4 << 10;

/// A socket that can move to the thread which uses it from now on.
pub struct Sock {
    tcp: Option<TcpStream>,
    left: usize,
}

impl Sock {
    fn tcp(self: Pin<&mut Self>) -> io::Result<Pin<&mut TcpStream>> {
        let gone = || io::Error::from(io::ErrorKind::NotConnected);
        self.get_mut().tcp.as_mut().map(Pin::new).ok_or_else(gone)
    }

    /// For a member that proved everything.
    pub fn unlimited(&mut self) {
        self.left = usize::MAX;
    }

    /// This machine's address on this connection.
    pub fn here(&self) -> Option<IpAddr> {
        Some(self.tcp.as_ref()?.local_addr().ok()?.ip())
    }

    pub fn move_here(&mut self) -> Result<()> {
        let tcp = self.tcp.take().ok_or("no socket")?.into_std()?;
        self.tcp = Some(TcpStream::from_std(tcp)?);
        Ok(())
    }
}

impl AsyncRead for Sock {
    fn poll_read(mut self: Pin<&mut Self>, c: &mut Context<'_>, b: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        let before = b.filled().len();
        ready!(self.as_mut().tcp()?.poll_read(c, b))?;
        let left = self.left.checked_sub(b.filled().len() - before);
        self.left = left.ok_or_else(|| io::Error::other("too many bytes before the login"))?;
        Poll::Ready(Ok(()))
    }
}

impl AsyncWrite for Sock {
    fn poll_write(self: Pin<&mut Self>, c: &mut Context<'_>, b: &[u8]) -> Poll<io::Result<usize>> {
        self.tcp()?.poll_write(c, b)
    }
    fn poll_flush(self: Pin<&mut Self>, c: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.tcp()?.poll_flush(c)
    }
    fn poll_shutdown(self: Pin<&mut Self>, c: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.tcp()?.poll_shutdown(c)
    }
}

/// What the other thread tells this one.
pub struct Orders {
    /// Members' last addresses. They have their own places.
    pub members: HashMap<u128, IpAddr>,
    /// Until then somebody may ask to join.
    pub enrolment: Option<Instant>,
    pub configs: Configs,
    /// For members of an older enrolment, with the pin that they know.
    pub former: Option<(Arc<ServerConfig>, Digest)>,
}

pub struct Shared {
    orders: Mutex<Orders>,
    pub refused: AtomicU64,
}

impl Shared {
    pub fn new(id: &Identity) -> Result<Arc<Self>> {
        let orders = Orders { members: HashMap::new(), enrolment: None, configs: tls::server(id)?, former: None };
        Ok(Arc::new(Self { orders: Mutex::new(orders), refused: AtomicU64::new(0) }))
    }

    pub fn orders(&self) -> MutexGuard<'_, Orders> {
        // Every change is one assignment, so nothing is ever half done.
        self.orders.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn refuse(&self) {
        self.refused.fetch_add(1, Ordering::Relaxed);
    }
}

/// The owner's yes sends this for the waiting connection. Dropped, it is a no.
pub type Go = oneshot::Sender<oneshot::Sender<TlsStream<Sock>>>;

#[allow(clippy::large_enum_variant)] // few exist, each for a moment
pub enum Arrival {
    /// Its signature fits this connection, which waits on this thread. So a
    /// stranger never costs the other thread anything after this.
    Enrol { request: Request, spki: Vec<u8>, go: Go },
    /// rustls checked signature, authority and use of its certificate, and
    /// its dates as in `tls::Late`.
    Login { code: u128, identity: Digest, hello: Hello, tls: TlsStream<Sock> },
    /// A member of the older enrolment proved the certificate with the digest
    /// `shown`, and asks for a place for its new key.
    Move { shown: Digest, request: Request, spki: Vec<u8>, tls: TlsStream<Sock> },
}

enum Greeted {
    Enrol { request: Request, spki: Vec<u8>, tls: TlsStream<Sock> },
    Member(Arrival),
}

/// Lines that strangers may cause in one minute. Nobody can fill the disk,
/// and no address can hide the others' lines.
#[derive(Default)]
pub struct Noise {
    since: Option<Instant>,
    lines: u32,
    quiet: bool,
    sources: HashMap<u128, u32>,
}

impl Noise {
    pub fn note(&mut self, from: IpAddr, line: std::fmt::Arguments) {
        match self.may(from) {
            Some(true) => eprintln!("{line}"),
            Some(false) => eprintln!("moenet_quiet,some lines of this minute are left out. `moenet-net list` shows all waiting requests"),
            None => (),
        }
    }

    /// Some(false) once a minute, for the first line that is left out.
    fn may(&mut self, from: IpAddr) -> Option<bool> {
        if self.since.is_none_or(|t| t.elapsed() > Duration::from_secs(60)) {
            *self = Self { since: Some(Instant::now()), ..Self::default() };
        }
        let own = self.sources.get(&network(from)).copied().unwrap_or(0);
        if self.lines < 30 && own < 4 {
            self.lines += 1;
            self.sources.insert(network(from), own + 1);
            return Some(true);
        }
        (!std::mem::replace(&mut self.quiet, true)).then_some(false)
    }
}

/// One home, for the limits. IPv6 gives each home at least a /64.
pub fn source(ip: IpAddr) -> u128 {
    match ip.to_canonical() {
        IpAddr::V4(v) => v.to_ipv6_mapped().to_bits(),
        IpAddr::V6(v) => v.to_bits() >> 64 << 64,
    }
}

/// Many providers give one customer a whole /48.
pub fn network(ip: IpAddr) -> u128 {
    match ip.to_canonical() {
        IpAddr::V4(_) => source(ip),
        IpAddr::V6(v) => v.to_bits() >> 80 << 80,
    }
}

struct Door {
    shared: Arc<Shared>,
    start: Instant,
    gates: [Gate; 3],
    /// Strangers together, members together, and each address.
    strangers: Rate,
    members: Rate,
    addresses: HashMap<u128, Rate>,
    /// At most one for each of the 256 members, plus their latest moves.
    homes: HashMap<u128, Rate>,
    noise: Noise,
}

const STRANGER_GATE: usize = 0;
const NETWORK_GATE: usize = 1;
const MEMBER_GATE: usize = 2;

type Here = Rc<RefCell<Door>>;

impl Door {
    fn new(shared: Arc<Shared>) -> Self {
        Self {
            shared,
            start: Instant::now(),
            // Each place costs a few KiB for at most 13 seconds.
            gates: [Gate::new(64, 4), Gate::new(64, 16), Gate::new(64, 16)],
            strangers: Rate::new(0, STRANGERS.1),
            members: Rate::new(0, MEMBERS.1),
            addresses: HashMap::new(),
            homes: HashMap::new(),
            noise: Noise::default(),
        }
    }

    /// Before the first expensive step.
    fn may_shake(&mut self, ip: IpAddr, member: bool) -> bool {
        let now = self.start.elapsed().as_millis() as u64;
        let (table, pace, all, limit) = if member {
            (&mut self.homes, MEMBER_ADDRESS, &mut self.members, MEMBERS)
        } else {
            (&mut self.addresses, ADDRESS, &mut self.strangers, STRANGERS)
        };
        if table.len() >= ADDRESSES {
            table.retain(|_, r| !r.is_full(now, pace.1));
        }
        let key = network(ip);
        if table.len() >= ADDRESSES && !table.contains_key(&key) {
            return false;
        }
        // First its own pace, so that one address can't use up the others'.
        let own = table.entry(key).or_insert(Rate::new(now, pace.1));
        own.take(now, pace.0, pace.1) && all.take(now, limit.0, limit.1)
    }
}

/// Places in gates, given back when this is dropped.
struct Seat {
    door: Here,
    places: Vec<(usize, usize)>,
}

impl Seat {
    fn take(door: &Here, ip: IpAddr, member: bool) -> Option<Self> {
        let wanted: &[_] = if member {
            &[(MEMBER_GATE, source(ip))]
        } else {
            &[(STRANGER_GATE, source(ip)), (NETWORK_GATE, network(ip))]
        };
        let mut seat = Self { door: door.clone(), places: vec![] };
        for &(gate, from) in wanted {
            let slot = door.borrow_mut().gates[gate].enter(from)?;
            seat.places.push((gate, slot));
        }
        Some(seat)
    }
}

impl Drop for Seat {
    fn drop(&mut self) {
        let mut d = self.door.borrow_mut();
        for &(gate, slot) in &self.places {
            d.gates[gate].leave(slot);
        }
    }
}

async fn accept(door: Here, listener: TcpListener, arrivals: mpsc::Sender<(Arrival, SocketAddr)>) {
    loop {
        // One broken connection or a full file table must not end the service.
        let Ok((tcp, from)) = listener.accept().await else {
            sleep(Duration::from_millis(100)).await;
            continue;
        };
        let ip = from.ip();
        let shared = door.borrow().shared.clone();
        let member = shared.orders().members.values().any(|m| source(*m) == source(ip));
        let Some(seat) = Seat::take(&door, ip, member) else {
            shared.refuse();
            continue;
        };
        let (door, arrivals) = (door.clone(), arrivals.clone());
        spawn_local(async move {
            let greeted = greet(&door, tcp, ip, member).await;
            // What waits from here on has other limits.
            drop(seat);
            match greeted {
                Ok(Greeted::Member(a)) => drop(arrivals.send((a, from)).await),
                Ok(Greeted::Enrol { request, spki, tls }) => {
                    let (go, decision) = oneshot::channel();
                    if arrivals.send((Arrival::Enrol { request, spki, go }, from)).await.is_ok() {
                        let _ = wait(tls, decision).await;
                    }
                }
                Err(e) => {
                    shared.refuse();
                    door.borrow_mut().noise.note(ip, format_args!("moenet_closed,{ip},{e}"));
                }
            }
        });
    }
}

/// Until the owner decided, or the other thread's time limit. An end or a
/// byte too many ends the request: then the decision finds nobody.
async fn wait(mut tls: TlsStream<Sock>, decision: oneshot::Receiver<oneshot::Sender<TlsStream<Sock>>>) -> Result<()> {
    tls.get_mut().0.left = WAITING;
    let mut byte = [0];
    let yes = tokio::select! {
        d = decision => d.ok(),
        _ = tls.read(&mut byte) => return Ok(()),
    };
    if let Some(back) = yes {
        tls.get_mut().0.left = LAST;
        let _ = back.send(tls);
        return Ok(());
    }
    let no = async {
        put(&mut tls, &Answer { granted: None }).await?;
        Result::Ok(tls.shutdown().await?)
    };
    timeout(STEP, no).await?
}

async fn greet(door: &Here, tcp: TcpStream, ip: IpAddr, member: bool) -> Result<Greeted> {
    tcp.set_nodelay(true)?;
    let hello = LazyConfigAcceptor::new(Acceptor::default(), Sock { tcp: Some(tcp), left: FIRST });
    let hello = timeout(HELLO, hello).await.map_err(|_| "silent")?.map_err(|_| "no moenet handshake")?;
    let asks = |what| hello.client_hello().alpn().is_some_and(|mut all| all.any(|p| p == what));
    let (enrols, moves) = (asks(ENROL), asks(UPGRADE));
    let cfg = {
        let mut d = door.borrow_mut();
        let cfg = choose(&d.shared.orders(), enrols, moves)?;
        if !d.may_shake(ip, member) {
            return Err("too many handshakes".into());
        }
        cfg
    };
    let rest = async {
        let mut tls = hello.into_stream(cfg).await.map_err(|_| "no moenet handshake")?;
        let c = tls.get_ref().1;
        Ok(match c.alpn_protocol() {
            Some(ENROL) => {
                let asked: Box<Enrol> = Box::new(get(&mut tls, STRANGER).await?);
                let (spki, digest) = (asked.request.check()?, asked.request.digest()?);
                let signature = crypto::from_base64(&asked.signature, crypto::SIGNATURE)?;
                let pin = door.borrow().shared.orders().configs.pin;
                crypto::check_request(&spki, tls.get_ref().1, pin, digest, &signature)?;
                Greeted::Enrol { request: asked.request, spki, tls }
            }
            Some(TUNNEL | TUNNEL_3) => {
                let leaf = c.peer_certificates().and_then(|c| c.first()).ok_or("no certificate")?;
                crypto::has_role(leaf, Role::Worker)?;
                let identity = crypto::identity(leaf)?;
                let hello = get(&mut tls, STRANGER).await?;
                Greeted::Member(Arrival::Login { code: identity.hi, identity, hello, tls })
            }
            Some(UPGRADE) => {
                let leaf = c.peer_certificates().and_then(|c| c.first()).ok_or("no certificate")?;
                let shown = crypto::sha(leaf);
                let asked: Box<Enrol> = Box::new(get(&mut tls, STRANGER).await?);
                let (spki, digest) = (asked.request.check()?, asked.request.digest()?);
                let signature = crypto::from_base64(&asked.signature, crypto::SIGNATURE)?;
                let pin = door.borrow().shared.orders().former.as_ref().map(|f| f.1);
                crypto::check_move(&spki, tls.get_ref().1, pin.ok_or("upgrades have ended")?, shown, digest, &signature)?;
                Greeted::Member(Arrival::Move { shown, request: asked.request, spki, tls })
            }
            _ => return Err("no moenet protocol".into()),
        })
    };
    timeout(STEP, rest).await.map_err(|_| "slow login")?
}

fn choose(o: &Orders, enrols: bool, moves: bool) -> Result<Arc<ServerConfig>> {
    // Without one, the usual config ends the handshake with a clear no.
    if let Some((cfg, _)) = o.former.as_ref().filter(|_| moves && !enrols) {
        return Ok(cfg.clone());
    }
    match o.enrolment {
        Some(end) if enrols && Instant::now() < end => Ok(o.configs.enrol.clone()),
        _ if enrols => Err("enrolment is closed".into()),
        _ => Ok(o.configs.member.clone()),
    }
}

/// The running thread. It ends with this value.
pub struct Opened {
    pub arrivals: mpsc::Receiver<(Arrival, SocketAddr)>,
    stop: Option<oneshot::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for Opened {
    fn drop(&mut self) {
        self.stop.take();
        self.arrivals.close();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

pub fn open(listener: TcpListener, shared: Arc<Shared>) -> Result<Opened> {
    let listener = listener.into_std()?;
    let (send, arrivals) = mpsc::channel(32);
    let (stop, stopped) = oneshot::channel::<()>();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let thread = std::thread::Builder::new().name("door".into()).spawn(move || {
        LocalSet::new().block_on(&rt, async {
            let door = Rc::new(RefCell::new(Door::new(shared)));
            match TcpListener::from_std(listener) {
                Ok(l) => tokio::select! {
                    _ = accept(door, l, send) => (),
                    _ = stopped => (),
                },
                Err(e) => eprintln!("moenet_closed,the port,{e}"),
            }
        });
    })?;
    Ok(Opened { arrivals, stop: Some(stop), thread: Some(thread) })
}

#[cfg(test)]
#[path = "door_tests.rs"]
mod tests;
