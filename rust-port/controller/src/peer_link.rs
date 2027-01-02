//! One direct connection between two workers: how both dial each other, how
//! each knows the other, and how the connection waits until it is used.
//! Nothing here writes an address to a log.
use crate::{
    crypto::{self, Side},
    rules::{same, Digest},
    tls,
    wire::{Address, STEP},
    Result,
};
use rustls::{pki_types::ServerName, ServerConfig, ClientConfig};
use std::{
    future::Future,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};
use tokio::{
    io::{self, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf},
    net::{TcpListener, TcpSocket, TcpStream},
    sync::oneshot,
    task::{JoinHandle, JoinSet},
    time::{sleep, timeout, timeout_at, Instant},
};
use tokio_rustls::{TlsAcceptor, TlsConnector, TlsStream};

/// For finding each other. A handshake that began gets a little more.
pub const MEET: Duration = Duration::from_secs(if cfg!(test) { 10 } else { 4 });
/// The tests mustn't depend on how busy their machine is.
const SHAKE: Duration = Duration::from_secs(if cfg!(test) { 30 } else { 3 });
/// Each side sends this once in both directions. A connection that never
/// carried much stays slow.
const WARM: usize = 1 << 20;
const PINGS: u32 = 5;
/// Sign of life, and the limit for silence.
const BEAT: Duration = Duration::from_secs(3);
const LOST: Duration = Duration::from_secs(15);

fn any(v6: bool) -> IpAddr {
    if v6 { Ipv6Addr::UNSPECIFIED.into() } else { Ipv4Addr::UNSPECIFIED.into() }
}

/// A socket on a port that an open connection may use already. So the same
/// port looks up its public address and then dials the neighbour.
fn socket(local: SocketAddr) -> io::Result<TcpSocket> {
    let s = if local.is_ipv4() { TcpSocket::new_v4()? } else { TcpSocket::new_v6()? };
    // On Windows this would let other programs take the port.
    #[cfg(unix)]
    s.set_reuseaddr(true)?;
    #[cfg(target_os = "macos")]
    s.set_reuseport(true)?;
    s.bind(local)?;
    Ok(s)
}

/// A port for one meeting.
pub struct Port {
    pub local: SocketAddr,
    /// The look-up's connection. While it exists, no router forgets the port.
    pub _hold: Option<TcpStream>,
}

/// A new connection to the coordinator from a new port, over IPv4. Another
/// program may use a port, or it was used a moment ago: then another one.
pub async fn look_up(server: &Address) -> Result<(TcpStream, SocketAddr)> {
    let all = timeout(STEP, tokio::net::lookup_host((server.host.as_str(), server.port))).await.map_err(|_| "no name service")??;
    let to = all.map(|a| SocketAddr::new(a.ip().to_canonical(), a.port())).find(SocketAddr::is_ipv4);
    let to = to.ok_or("the coordinator has no IPv4 address")?;
    for _ in 0..3 {
        let noise = u16::from_ne_bytes(crypto::random()?);
        let local = SocketAddr::new(any(false), 20000 + noise % 12000);
        let tcp = match socket(local) {
            Ok(s) => timeout(STEP, s.connect(to)).await.map_err(|_| "the coordinator doesn't answer")?,
            Err(e) => Err(e),
        };
        use io::ErrorKind::*;
        match tcp {
            Ok(t) => {
                let local = t.local_addr()?;
                return Ok((t, local));
            }
            Err(e) if matches!(e.kind(), AddrInUse | AddrNotAvailable | PermissionDenied) => (),
            Err(e) => return Err(e.into()),
        }
    }
    Err("no free port".into())
}

impl Port {
    /// After the coordinator answered on this connection.
    pub fn keep(tcp: TcpStream, local: SocketAddr) -> Self {
        // Windows can't share the port. A reset frees it at once.
        #[cfg(windows)]
        let hold = { let _ = tcp.set_zero_linger(); drop(tcp); None };
        #[cfg(not(windows))]
        let hold = Some(tcp);
        Self { local, _hold: hold }
    }

    pub fn ipv6() -> Result<Self> {
        let ip = public_ipv6().ok_or("no public IPv6 address")?;
        let noise = u16::from_ne_bytes(crypto::random()?);
        Ok(Self { local: SocketAddr::new(ip, 20000 + noise % 12000), _hold: None })
    }
}

/// The address that this computer would use. Connecting a UDP socket sends
/// nothing.
pub fn public_ipv6() -> Option<IpAddr> {
    let s = std::net::UdpSocket::bind((Ipv6Addr::UNSPECIFIED, 0)).ok()?;
    s.connect((Ipv6Addr::new(0x2600, 0, 0, 0, 0, 0, 0, 1), 9)).ok()?;
    let ip = s.local_addr().ok()?.ip();
    crate::peer_rules::dialable(crate::peers::plain(ip), false).then_some(ip)
}

/// Who should be at the other end, and what both must agree on.
#[derive(Clone)]
pub struct Meeting {
    pub session: u128,
    pub own: Side,
    pub other: Side,
    pub accept: Arc<ServerConfig>,
    pub dial: Arc<ClientConfig>,
}

impl Meeting {
    pub fn new(session: u128, own: (u128, &[u8], &crypto::Key), other: (u128, &[u8])) -> Result<Self> {
        let (accept, dial) = tls::between(own.1, own.2, other.1)?;
        let side = |code, cert| Side { code, cert: crypto::sha(cert) };
        Ok(Self { session, own: side(own.0, own.1), other: side(other.0, other.1), accept, dial })
    }
}

/// How both find each other.
pub enum Approach {
    /// Both dial at the same moment from their ports. One of them speaks TLS
    /// as the client.
    Cross { port: Port, to: SocketAddr, client: bool },
    /// Only one dials, to an address that its neighbour's owner named, or in
    /// the same home.
    Dial { to: SocketAddr },
    Listen { at: SocketAddr },
}

pub struct Open {
    tls: TlsStream<TcpStream>,
    pub rtt: Duration,
    /// Both sides report the same one.
    pub tag: Digest,
}

pub enum End {
    /// What this side computed and the other side sent. Equal ones mean that
    /// both speak of the same session, certificates and connection.
    Said(Digest, Digest, Option<Box<Open>>),
    Refused,
    Missed,
}

pub async fn meet(m: &Meeting, how: Approach, delay: Duration) -> End {
    sleep(delay).await;
    let until = Instant::now() + MEET;
    match how {
        Approach::Listen { at } => listen(m, at, until).await.unwrap_or(End::Missed),
        Approach::Dial { to } => {
            let local = SocketAddr::new(any(to.is_ipv6()), 0);
            dial(m, local, to, true, until).await
        }
        Approach::Cross { port, to, client } => dial(m, port.local, to, client, until).await,
    }
}

/// Again until the time is up. The neighbour or its router may refuse until
/// the neighbour's own first packet has left.
async fn dial(m: &Meeting, local: SocketAddr, to: SocketAddr, client: bool, until: Instant) -> End {
    while Instant::now() < until {
        let noise = crypto::random::<1>().map_or(0, |b| b[0]);
        let mut pause = 20 + u64::from(noise) / 4;
        let tcp = match socket(local) {
            Ok(s) => match timeout_at(until, s.connect(to)).await {
                Ok(r) => r,
                Err(_) => break,
            },
            Err(e) => Err(e),
        };
        if let Ok(tcp) = tcp {
            // Somebody is there, so it isn't about the routers any more.
            pause = 500;
            match check(m, tcp, client).await {
                End::Missed => (),
                e => return e,
            }
        }
        sleep(Duration::from_millis(pause)).await;
    }
    End::Missed
}

/// Anybody may find an open port, so wrong ones are only ignored here. At
/// most eight at a time, and the port closes with the meeting.
async fn listen(m: &Meeting, at: SocketAddr, until: Instant) -> Result<End> {
    let port: TcpListener = socket(at)?.listen(16)?;
    let mut tries = JoinSet::new();
    loop {
        tokio::select! {
            t = port.accept(), if tries.len() < 8 => {
                let Ok((tcp, _)) = t else { sleep(Duration::from_millis(20)).await; continue };
                let m = m.clone();
                tries.spawn(async move { check(&m, tcp, false).await });
            }
            Some(r) = tries.join_next() => if let Ok(e @ End::Said(..)) = r { return Ok(e) },
            _ = tokio::time::sleep_until(until), if tries.is_empty() => return Ok(End::Missed),
            _ = tokio::time::sleep_until(until + SHAKE) => return Ok(End::Missed),
        }
    }
}

enum Shaken { Tls(Box<TlsStream<TcpStream>>), Refused, Missed }

async fn check(m: &Meeting, tcp: TcpStream, client: bool) -> End {
    let _ = tcp.set_nodelay(true);
    let shake = async {
        let r = if client {
            let name = ServerName::try_from(crypto::PEER).expect("a fixed name");
            TlsConnector::from(m.dial.clone()).connect(name, tcp).await.map(TlsStream::from)
        } else {
            TlsAcceptor::from(m.accept.clone()).accept(tcp).await.map(TlsStream::from)
        };
        match r {
            Ok(t) => Shaken::Tls(Box::new(t)),
            Err(e) if refused(&e) => Shaken::Refused,
            Err(_) => Shaken::Missed,
        }
    };
    let mut tls = match timeout(SHAKE, shake).await {
        Ok(Shaken::Tls(t)) => *t,
        Ok(Shaken::Refused) => return End::Refused,
        _ => return End::Missed,
    };
    // A TLS 1.3 client is done before the server has checked its certificate.
    // So both say what they see, and neither believes the handshake alone.
    let said = timeout(SHAKE, agree(m, &mut tls, client)).await;
    let (ours, theirs) = match said {
        Ok(Ok(x)) => x,
        Ok(Err(e)) if e.downcast_ref::<io::Error>().is_some_and(refused) => return End::Refused,
        _ => return End::Missed,
    };
    if !same(ours, theirs) {
        return End::Said(ours, theirs, None);
    }
    let Ok(tag) = crypto::agreement(&tls, m.session, m.own, m.other, client, 2) else { return End::Missed };
    match timeout(STEP, measure(&mut tls, client)).await {
        Ok(Ok(rtt)) => End::Said(ours, theirs, Some(Box::new(Open { tls, rtt, tag }))),
        _ => End::Missed,
    }
}

/// The other side didn't accept a certificate, or this side didn't.
fn refused(e: &io::Error) -> bool {
    use rustls::Error::*;
    let e = e.get_ref().and_then(|e| e.downcast_ref::<rustls::Error>());
    matches!(e, Some(General(_) | InvalidCertificate(_) | AlertReceived(_) | PeerIncompatible(_) | NoCertificatesPresented | NoApplicationProtocol))
}

fn bytes(d: Digest) -> [u8; 32] {
    let mut b = [0; 32];
    b[..16].copy_from_slice(&d.hi.to_be_bytes());
    b[16..].copy_from_slice(&d.lo.to_be_bytes());
    b
}

fn digest(b: [u8; 32]) -> Digest {
    let half = |b: &[u8]| u128::from_be_bytes(b.try_into().unwrap());
    Digest { hi: half(&b[..16]), lo: half(&b[16..]) }
}

/// What the other side must say, and what it says.
async fn agree(m: &Meeting, tls: &mut TlsStream<TcpStream>, client: bool) -> Result<(Digest, Digest)> {
    let says = |client_speaks: bool| crypto::agreement(tls, m.session, m.own, m.other, client, u8::from(client_speaks));
    let (mine, expected) = (says(client)?, says(!client)?);
    tls.write_all(&bytes(mine)).await?;
    tls.flush().await?;
    let mut b = [0; 32];
    tls.read_exact(&mut b).await?;
    Ok((expected, digest(b)))
}

/// The round trip as the client saw it, told to the server, then the warm-up.
async fn measure(tls: &mut TlsStream<TcpStream>, client: bool) -> Result<Duration> {
    let mut best = u32::MAX;
    for _ in 0..PINGS {
        if client {
            let t = Instant::now();
            tls.write_u32(1).await?;
            tls.flush().await?;
            tls.read_u32().await?;
            best = best.min(t.elapsed().as_micros().try_into().unwrap_or(u32::MAX));
        } else {
            tls.read_u32().await?;
            tls.write_u32(1).await?;
            tls.flush().await?;
        }
    }
    if client {
        tls.write_u32(best).await?;
        tls.flush().await?;
    } else {
        best = tls.read_u32().await?;
    }
    let (mut r, mut w) = io::split(&mut *tls);
    let out = async {
        w.write_all(&vec![0; WARM]).await?;
        w.flush().await
    };
    let back = async {
        let (mut b, mut left) = (vec![0; 64 << 10], WARM);
        while left > 0 {
            let n = left.min(b.len());
            left -= r.read_exact(&mut b[..n]).await?;
        }
        Ok(())
    };
    tokio::try_join!(out, back)?;
    Ok(Duration::from_micros(best.into()))
}

/// A connection that waits for its use.
pub struct Held {
    want: oneshot::Sender<()>,
    task: JoinHandle<Result<Waited>>,
}

struct Waited { tls: TlsStream<TcpStream>, ahead: Vec<u8> }

impl Open {
    pub fn hold(self) -> Held {
        let (want, wanted) = oneshot::channel();
        Held { want, task: tokio::spawn(wait(self.tls, wanted)) }
    }
}

/// Signs of life, in the same form as those of `moenet_transport::relay`. The
/// neighbour may begin first: then its bytes wait here, and in the socket.
async fn wait(mut tls: TlsStream<TcpStream>, mut wanted: oneshot::Receiver<()>) -> Result<Waited> {
    let (mut ahead, mut b) = (vec![], vec![0; 4096]);
    let mut beat = tokio::time::interval(BEAT);
    let mut last = Instant::now();
    loop {
        // A length of 0 is a sign of life. Anything else is for the user.
        let empty = ahead.chunks_exact(4).take_while(|c| *c == [0; 4]).count() * 4;
        ahead.drain(..empty);
        let data = ahead.len() >= 4;
        tokio::select! {
            w = &mut wanted => {
                w.map_err(|_| "a direct link isn't needed any more")?;
                return Ok(Waited { tls, ahead });
            }
            _ = beat.tick() => timeout(LOST, async { tls.write_all(&[0; 4]).await?; tls.flush().await })
                .await.map_err(|_| "a neighbour doesn't read")??,
            n = tls.read(&mut b), if !data => {
                match n? { 0 => return Err("a neighbour closed its link".into()), n => ahead.extend(&b[..n]) }
                last = Instant::now();
            }
            _ = tokio::time::sleep_until(last + LOST), if !data => return Err("a neighbour is silent".into()),
        }
    }
}

impl Held {
    pub fn lost(&self) -> bool {
        self.task.is_finished()
    }

    /// `cut` ends the link from outside, also when it is dropped.
    pub async fn take(self) -> Result<(Link, Cut)> {
        let _ = self.want.send(());
        let Waited { tls, ahead } = self.task.await.map_err(|_| "a direct link failed")??;
        let ((a, x), (b, y)) = (oneshot::channel(), oneshot::channel());
        Ok((Link { tls, ahead, at: 0, reads: x, writes: y }, Cut(a, b)))
    }
}

/// Dropped, it ends the link.
pub struct Cut(#[allow(dead_code)] oneshot::Sender<()>, #[allow(dead_code)] oneshot::Sender<()>);

/// A checked and confirmed connection to one neighbour. Its user frames the
/// bytes, as `moenet_transport::relay` does, and ends it in order with FIN.
pub struct Link {
    tls: TlsStream<TcpStream>,
    ahead: Vec<u8>,
    at: usize,
    reads: oneshot::Receiver<()>,
    writes: oneshot::Receiver<()>,
}

fn open(cut: &mut oneshot::Receiver<()>, c: &mut Context) -> io::Result<()> {
    match Pin::new(cut).poll(c) {
        Poll::Pending => Ok(()),
        Poll::Ready(_) => Err(io::Error::new(io::ErrorKind::ConnectionAborted, "this direct link was ended")),
    }
}

impl AsyncRead for Link {
    fn poll_read(mut self: Pin<&mut Self>, c: &mut Context, b: &mut ReadBuf) -> Poll<io::Result<()>> {
        let me = &mut *self;
        open(&mut me.reads, c)?;
        if me.at < me.ahead.len() {
            let n = b.remaining().min(me.ahead.len() - me.at);
            b.put_slice(&me.ahead[me.at..me.at + n]);
            me.at += n;
            return Poll::Ready(Ok(()));
        }
        Pin::new(&mut me.tls).poll_read(c, b)
    }
}

impl AsyncWrite for Link {
    fn poll_write(mut self: Pin<&mut Self>, c: &mut Context, b: &[u8]) -> Poll<io::Result<usize>> {
        open(&mut self.writes, c)?;
        Pin::new(&mut self.tls).poll_write(c, b)
    }
    fn poll_flush(mut self: Pin<&mut Self>, c: &mut Context) -> Poll<io::Result<()>> {
        open(&mut self.writes, c)?;
        Pin::new(&mut self.tls).poll_flush(c)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, c: &mut Context) -> Poll<io::Result<()>> {
        Pin::new(&mut self.tls).poll_shutdown(c)
    }
}

#[cfg(test)]
#[path = "peer_link_tests.rs"]
pub mod tests;
