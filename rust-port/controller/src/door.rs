//! The open port, on a thread of its own. Everything that a stranger can
//! cause happens here: limits, handshakes and the first message. Connections
//! that passed go to the other thread, so sessions don't wait for strangers.
use crate::{
    crypto::{self, Role},
    rules::{Digest, Gate, Rate},
    state::Identity,
    tls::{self, Configs},
    wire::{get, Enrol, Hello, Request, ENROL, STEP, STRANGER, TUNNEL},
    Result,
};
use rustls::{server::Acceptor, ServerConfig};
use std::{
    cell::RefCell,
    collections::HashMap,
    net::IpAddr,
    pin::Pin,
    rc::Rc,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, MutexGuard,
    },
    task::{Context, Poll},
    thread::JoinHandle,
    time::Duration,
};
use tokio::{
    io::{self, AsyncRead, AsyncWrite, ReadBuf},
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

/// A socket that can move to the thread which uses it from now on.
pub struct Sock(Option<TcpStream>);

impl Sock {
    fn tcp(self: Pin<&mut Self>) -> io::Result<Pin<&mut TcpStream>> {
        let gone = || io::Error::from(io::ErrorKind::NotConnected);
        self.get_mut().0.as_mut().map(Pin::new).ok_or_else(gone)
    }

    pub fn move_here(&mut self) -> Result<()> {
        let tcp = self.0.take().ok_or("no socket")?.into_std()?;
        self.0 = Some(TcpStream::from_std(tcp)?);
        Ok(())
    }
}

impl AsyncRead for Sock {
    fn poll_read(self: Pin<&mut Self>, c: &mut Context<'_>, b: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        self.tcp()?.poll_read(c, b)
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
}

pub struct Shared {
    orders: Mutex<Orders>,
    pub refused: AtomicU64,
}

impl Shared {
    pub fn new(id: &Identity) -> Result<Arc<Self>> {
        let orders = Orders { members: HashMap::new(), enrolment: None, configs: tls::server(id)? };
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

pub enum First {
    /// Its signature fits this connection.
    Enrol { request: Request, spki: Vec<u8> },
    /// rustls checked signature, dates, authority and use of its certificate.
    Login { code: u128, identity: Digest, hello: Hello },
}

pub struct Arrival {
    pub tls: TlsStream<Sock>,
    pub ip: IpAddr,
    pub first: First,
}

/// Lines that strangers may cause in one minute. Nobody can fill the disk.
#[derive(Default)]
pub struct Noise(Option<Instant>, u32);

impl Noise {
    pub fn note(&mut self, line: std::fmt::Arguments) {
        if self.0.is_none_or(|t| t.elapsed() > Duration::from_secs(60)) {
            *self = Self(Some(Instant::now()), 0);
        }
        self.1 = self.1.saturating_add(1);
        match self.1 {
            0..=30 => eprintln!("{line}"),
            31 => eprintln!("moenet_quiet,more lines of this kind in this minute are left out"),
            _ => (),
        }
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
fn network(ip: IpAddr) -> u128 {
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
    addresses: HashMap<(bool, u128), Rate>,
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
            noise: Noise::default(),
        }
    }

    /// Before the first expensive step.
    fn may_shake(&mut self, ip: IpAddr, member: bool) -> bool {
        let now = self.start.elapsed().as_millis() as u64;
        let pace = if member { MEMBER_ADDRESS } else { ADDRESS };
        if self.addresses.len() >= ADDRESSES {
            self.addresses.retain(|(m, _), r| !r.is_full(now, if *m { MEMBER_ADDRESS.1 } else { ADDRESS.1 }));
        }
        let key = (member, network(ip));
        if self.addresses.len() >= ADDRESSES && !self.addresses.contains_key(&key) {
            return false;
        }
        // First its own pace, so that one address can't use up the others'.
        let own = self.addresses.entry(key).or_insert(Rate::new(now, pace.1));
        let (all, limit) = if member { (&mut self.members, MEMBERS) } else { (&mut self.strangers, STRANGERS) };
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

async fn accept(door: Here, listener: TcpListener, arrivals: mpsc::Sender<Arrival>) {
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
            match greet(&door, tcp, ip, member).await {
                Ok(a) => drop(arrivals.send(a).await),
                Err(e) => {
                    shared.refuse();
                    door.borrow_mut().noise.note(format_args!("moenet_closed,{ip},{e}"));
                }
            }
            drop(seat);
        });
    }
}

async fn greet(door: &Here, tcp: TcpStream, ip: IpAddr, member: bool) -> Result<Arrival> {
    tcp.set_nodelay(true)?;
    let hello = LazyConfigAcceptor::new(Acceptor::default(), Sock(Some(tcp)));
    let hello = timeout(HELLO, hello).await.map_err(|_| "silent")?.map_err(|_| "no moenet handshake")?;
    let enrols = hello.client_hello().alpn().is_some_and(|mut all| all.any(|p| p == ENROL));
    let cfg = {
        let mut d = door.borrow_mut();
        let cfg = choose(&d.shared.orders(), enrols)?;
        if !d.may_shake(ip, member) {
            return Err("too many handshakes".into());
        }
        cfg
    };
    let rest = async {
        let mut tls = hello.into_stream(cfg).await.map_err(|_| "no moenet handshake")?;
        let c = tls.get_ref().1;
        let first = match c.alpn_protocol() {
            Some(ENROL) => {
                let asked: Box<Enrol> = Box::new(get(&mut tls, STRANGER).await?);
                let (spki, digest) = (asked.request.check()?, asked.request.digest()?);
                let signature = crypto::from_base64(&asked.signature, crypto::SIGNATURE)?;
                let pin = door.borrow().shared.orders().configs.pin;
                crypto::check_request(&spki, tls.get_ref().1, pin, digest, &signature)?;
                First::Enrol { request: asked.request, spki }
            }
            Some(TUNNEL) => {
                let leaf = c.peer_certificates().and_then(|c| c.first()).ok_or("no certificate")?;
                crypto::has_role(leaf, Role::Worker)?;
                let identity = crypto::identity(leaf)?;
                First::Login { code: identity.hi, identity, hello: get(&mut tls, STRANGER).await? }
            }
            _ => return Err("no moenet protocol".into()),
        };
        Result::Ok(Arrival { tls, ip, first })
    };
    timeout(STEP, rest).await.map_err(|_| "slow login")?
}

fn choose(o: &Orders, enrols: bool) -> Result<Arc<ServerConfig>> {
    match o.enrolment {
        Some(end) if enrols && Instant::now() < end => Ok(o.configs.enrol.clone()),
        _ if enrols => Err("enrolment is closed".into()),
        _ => Ok(o.configs.member.clone()),
    }
}

/// The running thread. It ends with this value.
pub struct Opened {
    pub arrivals: mpsc::Receiver<Arrival>,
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
