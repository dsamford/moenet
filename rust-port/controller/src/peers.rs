//! Direct links between neighbouring workers. The coordinator introduces them
//! and passes on what they need to know of each other. It never sees their
//! data. README.md describes the steps, `peer_link.rs` one connection.
//!
//! An address of another home goes to the two workers that need it, and never
//! into a log or an error text.
use crate::{
    client::{self, refused},
    crypto::{self, Key},
    link,
    modules::{Desk, Here},
    peer_link::{self, public_ipv6, Approach, Cut, End, Held, Link, Meeting, Port},
    peer_rules::{dialable, private, Ip, Met, Neighbours, Way},
    rules::{Digest, Rate},
    state::Credentials,
    wire::{self, get, put, Address, Purpose, STEP, STRANGER},
    Result,
};
use moenet_reference::hierarchy::introductions::{introduce, Attempt, Participant, Path as Order, Reply, Status};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet, VecDeque},
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    path::{Path, PathBuf},
    rc::Rc,
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};
use tokio::{
    sync::{mpsc, oneshot, Semaphore},
    task::{spawn_local, JoinSet},
    time::{sleep, timeout, Instant},
};

pub const NAME: &str = "peers";

/// A link that nobody has used after this time is closed.
const UNUSED: Duration = Duration::from_secs(30 * 60);
/// A link in use may end in order for so long after its session.
const GRACE: Duration = Duration::from_secs(60);
/// For an answer to a note, and for one with a meeting in it.
const ANSWER: Duration = Duration::from_secs(15);
const MEETING: Duration = Duration::from_secs(35);
/// Each session allows new attempts, and the coordinator names the addresses.
/// So it gets 4 sessions at once and 20 per hour, in ms.
const COST: u64 = 180_000;
const FULL: u64 = 4 * COST;
/// As many as a plan can have.
const CHAIN: usize = 28;
const SESSIONS: usize = 16;

pub fn plain(ip: IpAddr) -> Ip {
    match ip.to_canonical() {
        IpAddr::V4(a) => Ip { v6: false, bits: a.to_bits().into() },
        IpAddr::V6(a) => Ip { v6: true, bits: a.to_bits() },
    }
}

fn number(s: &str) -> Result<u128> {
    crypto::parse_code(s).map_err(|_| "expected 32 digits".into())
}

/// What the owner of a worker allows.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Allow {
    #[default]
    No,
    Internet,
    /// Also addresses in the own network, for two workers in one home.
    Home,
}

#[derive(Clone, Default)]
pub struct Options {
    pub allow: Allow,
    /// An address of this worker that its owner opened in the router.
    pub named: Option<Address>,
    /// The port here behind it, if it is another one.
    pub listen: Option<u16>,
}

impl Options {
    pub fn parse(allow: Option<String>, named: Option<Address>, listen: Option<String>) -> Result<Self> {
        let allow = match allow.as_deref() {
            None | Some("no") => Allow::No,
            Some("internet") => Allow::Internet,
            Some("home") => Allow::Home,
            _ => return Err("--direct is no, internet or home".into()),
        };
        if let Some(a) = &named {
            a.check()?;
        }
        let listen = listen.map(|p| p.parse().ok().filter(|p| *p > 0).ok_or("expected a port")).transpose()?;
        if allow == Allow::No && named.is_some() || named.is_none() && listen.is_some() {
            return Err("--direct-address needs --direct, and --direct-listen needs --direct-address".into());
        }
        Ok(Self { allow, named, listen })
    }

    pub fn notice(&self, state: &Path) {
        if self.allow == Allow::No {
            return;
        }
        let home = if self.allow == Allow::Home { ", and in the same network also its private address" } else { "" };
        eprintln!("moenet_direct,on. The owner of a neighbouring worker can learn this computer's public address{home}");
        if let Ok(c) = Credentials::load(state) {
            eprintln!("moenet_own_fingerprint,{}", crypto::text(crypto::sha(&c.key.spki())));
        }
    }
}

/// From the coordinator.
#[derive(Serialize, Deserialize, Clone)]
#[serde(tag = "op", rename_all = "kebab-case", deny_unknown_fields)]
enum Ask {
    /// A new session with at most two neighbours. It ends the one before.
    Begin { session: String, neighbours: Vec<String> },
    /// Open a port and find out how it looks from outside.
    Prepare { session: String, peer: String, ipv6: bool },
    Meet(Box<Meet>),
    /// Both sides reported the link.
    Start { session: String, peer: String },
    /// Measure round trips over it, which uses it up.
    Test { session: String, peer: String, first: bool },
    /// Without `peer`, the whole session.
    End { session: String, peer: Option<String> },
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Meet {
    session: String,
    peer: String,
    way: Route,
    card: Card,
    /// Without it, this worker listens.
    to: Option<Address>,
    /// Who begins the handshake.
    client: bool,
    delay_ms: u64,
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
enum Route {
    Ipv6,
    Ipv4,
    Named,
}

/// A worker's certificate for one session, and its lasting key's word for it.
#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Card {
    certificate: String,
    public_key: String,
    signature: String,
}

/// From a worker.
#[derive(Serialize, Deserialize, Clone)]
#[serde(tag = "op", rename_all = "kebab-case", deny_unknown_fields)]
enum Say {
    Off { session: String },
    Ready { session: String, card: Box<Card>, ipv6: bool, named: Option<Address>, took_ms: u64 },
    Prepared { session: String, peer: String, seen: Option<Address>, own: Option<Address> },
    Met { session: String, peer: String, result: Seen },
    Started { session: String, peer: String, ok: bool },
    Tested { session: String, peer: String, round_us: Option<u64> },
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
enum Seen {
    /// The tag is the same at both ends of one connection.
    Linked { rtt_us: u64, tag: String },
    Refused,
    Missed,
}

// ---------------------------------------------------------------- worker

struct Own {
    session: u128,
    key: Key,
    cert: Vec<u8>,
}

#[derive(Default)]
struct Place {
    /// Its owner has read who the neighbour is.
    named: bool,
    port: Option<Port>,
    held: Option<Held>,
    cut: Option<Cut>,
}

struct Now {
    rules: Neighbours,
    own: Option<Arc<Own>>,
    expected: Vec<u128>,
    places: HashMap<u128, Place>,
}

/// On a worker, as long as the program runs.
pub struct Peers {
    options: Options,
    state: PathBuf,
    server: Address,
    pin: Digest,
    now: Mutex<Now>,
    began: Instant,
    sessions: Mutex<Rate>,
    /// A coordinator can't start any number of tasks.
    tasks: Arc<Semaphore>,
}

impl Peers {
    pub fn new(options: Options, state: PathBuf, server: Address, pin: Digest) -> Self {
        let now = Now { rules: Neighbours::new(), own: None, expected: vec![], places: HashMap::new() };
        Self { options, state, server, pin, now: Mutex::new(now), began: Instant::now(), sessions: Mutex::new(Rate::new(0, FULL)), tasks: Arc::new(Semaphore::new(8)) }
    }

    fn now(&self) -> MutexGuard<'_, Now> {
        self.now.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The link to this neighbour, once. The plan says which neighbours have
    /// one. If it is missing here, that is an error and never a reason for
    /// another way, because the neighbour still counts on it.
    pub async fn take(&self, session: u128, peer: u128) -> Result<Link> {
        let held = {
            let mut now = self.now();
            let ok = now.step(session, peer, |l| l.take());
            let place = if ok { now.places.get_mut(&peer) } else { None };
            place.and_then(|p| p.held.take()).ok_or("there is no direct link to this neighbour any more")?
        };
        let (link, cut) = match held.take().await {
            Ok(x) => x,
            Err(e) => {
                self.now().step(session, peer, |l| { l.lose(); true });
                return Err(e);
            }
        };
        // The session or this link may have ended meanwhile. Then `cut` is
        // dropped too.
        let mut now = self.now();
        if !now.step(session, peer, |l| l.is_taken()) {
            return Err("this direct link was ended".into());
        }
        now.places.entry(peer).or_default().cut = Some(cut);
        Ok(link)
    }
}

impl Now {
    /// Runs one rule for one link. False for another session or neighbour.
    fn step(&mut self, session: u128, peer: u128, f: impl FnOnce(&mut crate::peer_rules::Link) -> bool) -> bool {
        let Some(i) = self.rules.find(session, peer, self.expected.contains(&peer)) else { return false };
        let mut l = self.rules.link(i);
        let ok = f(&mut l);
        self.rules.put(i, l);
        ok
    }

    fn clear(&mut self, grace: bool) {
        self.rules.finish();
        self.own = None;
        self.expected.clear();
        let cuts: Vec<Cut> = self.places.drain().filter_map(|(_, p)| p.cut).collect();
        if grace && !cuts.is_empty() {
            tokio::spawn(async move {
                sleep(GRACE).await;
                drop(cuts);
            });
        }
    }
}

/// A note from the coordinator. With `no` nothing ever opens a socket.
pub fn answer(here: &Arc<Here>, body: Value) -> Result<()> {
    let ask: Ask = serde_json::from_value(body).map_err(|_| "invalid note about direct links")?;
    let p = here.peers.clone();
    if p.options.allow == Allow::No {
        if let Ask::Begin { session, .. } = ask {
            here.send(NAME, json!(Say::Off { session }));
        }
        return Ok(());
    }
    // Ends at once, whatever else is going on.
    if let Ask::End { session, peer } = ask {
        return p.end(&session, peer.as_deref());
    }
    let Ok(place) = p.tasks.clone().try_acquire_owned() else { return Ok(()) };
    let here = here.clone();
    tokio::spawn(async move {
        match p.work(ask).await {
            Ok(Some(say)) => drop(here.send(NAME, json!(say))),
            Ok(None) => (),
            Err(e) => eprintln!("moenet_direct,failed,{e}"),
        }
        drop(place);
    });
    Ok(())
}

impl Peers {
    fn end(&self, session: &str, peer: Option<&str>) -> Result<()> {
        let session = number(session)?;
        let mut now = self.now();
        match peer.map(number).transpose()? {
            None if now.own.as_ref().is_some_and(|o| o.session == session) => now.clear(true),
            Some(p) if now.step(session, p, |l| { l.lose(); true }) => drop(now.places.remove(&p)),
            _ => (),
        }
        Ok(())
    }

    async fn work(self: &Arc<Self>, ask: Ask) -> Result<Option<Say>> {
        Ok(match ask {
            Ask::Begin { session, neighbours } => Some(self.begin(session, &neighbours).await?),
            Ask::Prepare { session, peer, ipv6 } => {
                let (seen, own) = self.prepare(number(&session)?, number(&peer)?, ipv6).await.unwrap_or_default();
                Some(Say::Prepared { session, peer, seen, own })
            }
            Ask::Meet(m) => {
                let result = self.meet(&m).await?;
                Some(Say::Met { session: m.session, peer: m.peer, result })
            }
            Ask::Start { session, peer } => {
                let (s, p) = (number(&session)?, number(&peer)?);
                let mut now = self.now();
                let here = now.places.get(&p).and_then(|p| p.held.as_ref()).is_some_and(|h| !h.lost());
                let ok = here && now.step(s, p, |l| l.start());
                Some(Say::Started { session, peer, ok })
            }
            Ask::Test { session, peer, first } => {
                let round_us = match self.take(number(&session)?, number(&peer)?).await {
                    Ok(l) => test(l, first).await.ok(),
                    Err(_) => None,
                };
                Some(Say::Tested { session, peer, round_us })
            }
            Ask::End { .. } => None,
        })
    }

    async fn begin(self: &Arc<Self>, session: String, neighbours: &[String]) -> Result<Say> {
        let began = Instant::now();
        let s = number(&session)?;
        let expected = neighbours.iter().map(|n| number(n)).collect::<Result<Vec<_>>>()?;
        let c = Credentials::load(&self.state)?;
        let code = crypto::code(&c.key.spki());
        if expected.is_empty() || expected.len() > 2 || expected.contains(&code) || expected.len() == 2 && expected[0] == expected[1] {
            return Err("invalid neighbours".into());
        }
        let now = self.began.elapsed().as_millis() as u64;
        if !self.sessions.lock().unwrap_or_else(|e| e.into_inner()).take(now, COST, FULL) {
            eprintln!("moenet_direct,off,too many sessions in the last hour");
            return Ok(Say::Off { session });
        }
        let key = Key::new()?;
        let cert = crypto::for_session(&key)?;
        let card = Card {
            certificate: crypto::to_base64(&cert),
            public_key: crypto::to_base64(&c.key.spki()),
            signature: crypto::vouch(&c.key, s, &cert)?,
        };
        {
            let mut now = self.now();
            now.clear(true);
            if !now.rules.begin(s) {
                return Err("invalid session".into());
            }
            now.own = Some(Arc::new(Own { session: s, key, cert }));
            now.expected = expected;
        }
        let me = Arc::downgrade(self);
        tokio::spawn(async move {
            sleep(UNUSED).await;
            let Some(me) = me.upgrade() else { return };
            let mut now = me.now();
            if now.own.as_ref().is_some_and(|o| o.session == s) {
                now.places.values_mut().for_each(|p| (p.held, p.port) = (None, None));
            }
        });
        let named = self.options.named.clone();
        let took_ms = began.elapsed().as_millis() as u64;
        Ok(Say::Ready { session, card: Box::new(card), ipv6: public_ipv6().is_some(), named, took_ms })
    }

    /// The port's address as seen from outside, and here for a neighbour in
    /// the same home.
    async fn prepare(&self, session: u128, peer: u128, ipv6: bool) -> Result<(Option<Address>, Option<Address>)> {
        if !self.now().step(session, peer, |l| { l.again(); true }) {
            return Err("unknown neighbour".into());
        }
        let address = |a: SocketAddr| Address { host: a.ip().to_string(), port: a.port() };
        let (port, seen, own) = if ipv6 {
            let port = Port::ipv6()?;
            let seen = address(port.local);
            (port, seen, None)
        } else {
            let (port, seen) = self.observe().await?;
            let own = (self.options.allow == Allow::Home).then(|| address(port.local));
            (port, seen, own)
        };
        let mut now = self.now();
        if !now.step(session, peer, |l| !l.is_over()) {
            return Err("the session or the link is over".into());
        }
        let place = now.places.entry(peer).or_default();
        (place.port, place.held) = (Some(port), None);
        Ok((Some(seen), own))
    }

    async fn observe(&self) -> Result<(Port, Address)> {
        let c = Credentials::load(&self.state)?;
        let (tcp, local) = peer_link::look_up(&self.server).await?;
        let mut tls = client::login_on(tcp, self.pin, &c, Purpose::Observe).await?.map_err(refused)?;
        let seen: Address = timeout(STEP, get(&mut tls, STRANGER)).await.map_err(|_| "the coordinator doesn't answer")??;
        Ok((Port::keep(tls.into_inner().0, local), seen))
    }

    async fn meet(&self, m: &Meet) -> Result<Seen> {
        let (session, peer) = (number(&m.session)?, number(&m.peer)?);
        let way = match m.way {
            Route::Ipv6 => Way::Ipv6,
            Route::Ipv4 => Way::Ipv4,
            Route::Named => Way::Named,
        };
        let (own, port) = {
            let mut now = self.now();
            // First the rules, then everything else.
            if !now.step(session, peer, |l| { l.again(); l.meet(way) }) {
                return Ok(Seen::Refused);
            }
            let place = now.places.entry(peer).or_default();
            place.held = None;
            let port = place.port.take();
            (now.own.clone().ok_or("no session")?, port)
        };
        let end = match self.approach(m, peer, &own, port).await {
            Ok(Some((meeting, how))) => peer_link::meet(&meeting, how, Duration::from_millis(m.delay_ms.min(2000))).await,
            Ok(None) => End::Missed,
            Err(e) => {
                eprintln!("moenet_direct,refused,{},{e}", m.peer);
                End::Refused
            }
        };
        let (met, open) = match end {
            End::Said(a, b, open) => (Met::Said { hi: a.hi, lo: a.lo, their_hi: b.hi, their_lo: b.lo }, open),
            End::Refused => (Met::Refused, None),
            End::Missed => (Met::Missed, None),
        };
        let missed = matches!(met, Met::Missed);
        let mut now = self.now();
        let ok = now.step(session, peer, |l| l.met(met));
        match open {
            Some(open) if ok => {
                let result = Seen::Linked { rtt_us: open.rtt.as_micros() as u64, tag: crypto::text(open.tag) };
                now.places.entry(peer).or_default().held = Some(open.hold());
                Ok(result)
            }
            _ if missed => Ok(Seen::Missed),
            _ => Ok(Seen::Refused),
        }
    }

    /// None without a usable address. An error is a refusal.
    async fn approach(&self, m: &Meet, peer: u128, own: &Own, port: Option<Port>) -> Result<Option<(Meeting, Approach)>> {
        let cert = decode(&m.card.certificate)?;
        let lasting = crypto::check_vouch(&m.card.public_key, &m.card.signature, own.session, &cert)?;
        if lasting.hi != peer {
            return Err("another worker's key".into());
        }
        if !std::mem::replace(&mut self.now().places.entry(peer).or_default().named, true) {
            eprintln!("moenet_neighbour,{}. To be sure who it is, compare this with its owner", crypto::text(lasting));
        }
        let c = Credentials::load(&self.state)?;
        let meeting = Meeting::new(own.session, (crypto::code(&c.key.spki()), &own.cert, &own.key), (peer, &cert))?;
        let home = self.options.allow == Allow::Home;
        let how = match (&m.to, m.way) {
            (Some(to), Route::Named) => resolve(to, home).await.map(|to| Approach::Dial { to }),
            (None, Route::Named) => self.options.named.as_ref().map(|n| {
                let any: IpAddr = if n.host.parse::<Ipv4Addr>().is_ok() { Ipv4Addr::UNSPECIFIED.into() } else { Ipv6Addr::UNSPECIFIED.into() };
                Approach::Listen { at: SocketAddr::new(any, self.options.listen.unwrap_or(n.port)) }
            }),
            (to, way) => match (port, to) {
                (Some(port), Some(to)) => to.host.parse::<IpAddr>().ok().and_then(|ip| {
                    let ok = dialable(plain(ip), home) && ip.is_ipv6() == (way == Route::Ipv6) && to.port >= 1024;
                    let to = SocketAddr::new(ip, to.port);
                    // In one home there is no router to open. Packets are so
                    // fast there that two dialling sides miss each other.
                    ok.then(|| match (private(plain(ip)), m.client) {
                        (false, client) => Approach::Cross { port, to, client },
                        (true, true) => Approach::Dial { to },
                        (true, false) => Approach::Listen { at: port.local },
                    })
                }),
                _ => None,
            },
        };
        Ok(how.map(|h| (meeting, h)))
    }
}

/// Once, and then only this numeric address.
async fn resolve(to: &Address, home: bool) -> Option<SocketAddr> {
    to.check().ok()?;
    let all = timeout(peer_link::MEET, tokio::net::lookup_host((to.host.as_str(), to.port))).await.ok()?.ok()?;
    let mut all = all.map(|a| SocketAddr::new(a.ip().to_canonical(), a.port()));
    all.find(|a| dialable(plain(a.ip()), home))
}

fn decode(s: &str) -> Result<Vec<u8>> {
    // A certificate with an ML-DSA-65 key and signature has about 5.5 KB.
    if s.len() > 12 << 10 || !s.len().is_multiple_of(4) {
        return Err("invalid certificate".into());
    }
    let pad = s.bytes().rev().take_while(|c| *c == b'=').count();
    crypto::from_base64(s, (s.len() / 4 * 3).checked_sub(pad).ok_or("invalid certificate")?)
}

/// 196,608 bytes there and back, about 5 rows, ten times. The median in us.
async fn test(mut link: Link, first: bool) -> Result<u64> {
    const PARTS: usize = 6;
    let (r, w) = tokio::io::split(&mut link);
    let (mut r, mut w) = (r, tokio::io::BufWriter::new(w));
    let part = [&(32u32 << 10).to_be_bytes()[..], &[0; 32 << 10]].concat();
    let mut all = vec![];
    for _ in 0..10 {
        let t = Instant::now();
        for side in [first, !first] {
            for _ in 0..PARTS {
                use tokio::io::AsyncWriteExt;
                if side {
                    timeout(STEP, w.write_all(&part)).await??;
                    timeout(STEP, w.flush()).await??;
                } else {
                    while timeout(STEP, wire::read(&mut r, 64 << 10)).await??.is_none() {}
                }
            }
        }
        all.push(t.elapsed().as_micros() as u64);
    }
    all.sort_unstable();
    Ok(all[all.len() / 2])
}

// ----------------------------------------------------------- coordinator

/// How one pair of neighbours is connected.
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(tag = "way", rename_all = "kebab-case")]
pub enum Hop {
    Pending,
    Direct { rtt_us: u64 },
    /// Through the coordinator, with the reason.
    Relay { why: String },
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
pub struct Pair {
    pub from: String,
    pub to: String,
    pub hop: Hop,
    /// Of `Test`.
    #[serde(default)]
    pub round_us: Option<u64>,
}

struct Run {
    chain: Vec<u128>,
    pairs: Vec<Pair>,
    test: bool,
    done: bool,
}

type Key2 = (u128, u128, u128, &'static str);

/// In the `Desk`.
#[derive(Default)]
pub struct Broker {
    runs: RefCell<HashMap<u128, Run>>,
    waits: RefCell<HashMap<Key2, oneshot::Sender<Say>>>,
    /// Addresses from which each worker just connected.
    seen: RefCell<HashMap<u128, VecDeque<SocketAddr>>>,
    /// What each worker has to end. A note can get lost with its connection,
    /// so the next one brings them again, until a new session began.
    ends: RefCell<HashMap<u128, Vec<Ask>>>,
}

impl Broker {
    /// Of a connection that proved everything.
    pub fn observed(&self, code: u128, from: SocketAddr) -> Address {
        let from = SocketAddr::new(from.ip().to_canonical(), from.port());
        let mut seen = self.seen.borrow_mut();
        let own = seen.entry(code).or_default();
        own.push_back(from);
        if own.len() > 8 {
            own.pop_front();
        }
        Address { host: from.ip().to_string(), port: from.port() }
    }

    fn was_seen(&self, code: u128, a: &SocketAddr) -> bool {
        self.seen.borrow().get(&code).is_some_and(|s| s.contains(a))
    }
}

pub fn receive(desk: &Desk, code: u128, body: Value) -> Result<()> {
    let say: Say = serde_json::from_value(body).map_err(|_| "invalid note about direct links")?;
    let (session, peer, what) = match &say {
        Say::Off { session } | Say::Ready { session, .. } => (session, None, "begin"),
        Say::Prepared { session, peer, .. } => (session, Some(peer), "prepare"),
        Say::Met { session, peer, .. } => (session, Some(peer), "meet"),
        Say::Started { session, peer, .. } => (session, Some(peer), "start"),
        Say::Tested { session, peer, .. } => (session, Some(peer), "test"),
    };
    if let (Say::Ready { .. }, Some(ends)) = (&say, desk.peers.ends.borrow_mut().get_mut(&code)) {
        // The worker has ended everything of older sessions by itself.
        ends.retain(|e| matches!(e, Ask::End { session: s, .. } if s == session));
    }
    let key = (number(session)?, code, peer.map_or(Ok(0), |p| number(p))?, what);
    // A late answer finds nobody.
    if let Some(w) = desk.peers.waits.borrow_mut().remove(&key) {
        let _ = w.send(say);
    }
    Ok(())
}

/// Each one is for one session, so a late one does no harm. A worker knows at
/// most one session and two neighbours that the coordinator ended since.
fn say_end(desk: &Desk, code: u128, session: u128, peer: Option<u128>) {
    let ask = Ask::End { session: crypto::code_text(session), peer: peer.map(crypto::code_text) };
    desk.send(code, NAME, json!(ask));
    let mut ends = desk.peers.ends.borrow_mut();
    let own = ends.entry(code).or_default();
    if own.len() < 3 {
        own.push(ask);
    }
}

/// This worker has a new connection for notes.
pub fn back(desk: &Desk, code: u128) {
    for ask in desk.peers.ends.borrow().get(&code).into_iter().flatten() {
        desk.send(code, NAME, json!(ask));
    }
}

/// This worker was revoked.
pub fn gone(desk: &Desk, code: u128) {
    desk.peers.seen.borrow_mut().remove(&code);
    desk.peers.ends.borrow_mut().remove(&code);
    let mut runs = desk.peers.runs.borrow_mut();
    runs.retain(|session, run| {
        let Some(i) = run.chain.iter().position(|c| *c == code) else { return true };
        for n in [i.checked_sub(1), Some(i + 1)].into_iter().flatten().filter_map(|i| run.chain.get(i)) {
            say_end(desk, *n, *session, Some(code));
        }
        desk.send(code, NAME, json!(Ask::End { session: crypto::code_text(*session), peer: None }));
        false
    });
}

/// The coordinator stops.
pub fn stop(desk: &Desk) {
    let sessions: Vec<u128> = desk.peers.runs.borrow().keys().copied().collect();
    sessions.into_iter().for_each(|s| end(desk, s));
}

fn end(desk: &Desk, session: u128) {
    let Some(run) = desk.peers.runs.borrow_mut().remove(&session) else { return };
    for c in run.chain {
        say_end(desk, c, session, None);
    }
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "do", rename_all = "kebab-case", deny_unknown_fields)]
enum Command {
    Start { session: String, chain: Vec<String>, test: bool },
    Status { session: String },
    End { session: String },
}

/// From a program of the coordinator's owner. So the owner agrees.
pub fn command(desk: &Rc<Desk>, body: Value) -> Result<Value> {
    match serde_json::from_value(body).map_err(|_| "invalid command about direct links")? {
        Command::Start { session, chain, test } => {
            let s = number(&session)?;
            let chain = chain.iter().map(|c| crypto::parse_code(c)).collect::<Result<Vec<_>>>()?;
            let different = chain.iter().collect::<HashSet<_>>().len() == chain.len();
            if !(2..=CHAIN).contains(&chain.len()) || !different || s == 0 {
                return Err("expected 2 to 28 different workers".into());
            }
            // A worker has one session at a time.
            let old: Vec<u128> = {
                let runs = desk.peers.runs.borrow();
                if runs.contains_key(&s) {
                    return Err("this session has begun already".into());
                }
                runs.iter().filter(|(_, r)| r.chain.iter().any(|c| chain.contains(c))).map(|(s, _)| *s).collect()
            };
            // A test that was stopped halfway doesn't count.
            if test && old.iter().any(|s| desk.peers.runs.borrow().get(s).is_some_and(|r| !r.test)) {
                return Err("one of these workers has direct links in a session now. Stop that first".into());
            }
            old.into_iter().for_each(|s| end(desk, s));
            if desk.peers.runs.borrow().len() >= SESSIONS {
                return Err("too many sessions".into());
            }
            let pair = |w: &[u128]| Pair { from: crypto::code_text(w[0]), to: crypto::code_text(w[1]), hop: Hop::Pending, round_us: None };
            let pairs = chain.windows(2).map(pair).collect();
            desk.peers.runs.borrow_mut().insert(s, Run { chain: chain.clone(), pairs, test, done: false });
            let desk = desk.clone();
            spawn_local(async move {
                let pairs = connect(&desk, s, &chain, test).await;
                if let Some(run) = desk.peers.runs.borrow_mut().get_mut(&s) {
                    run.done = true;
                    for (p, hop) in run.pairs.iter_mut().zip(pairs) {
                        (p.hop, p.round_us) = hop;
                    }
                }
            });
            Ok(Value::Null)
        }
        Command::Status { session } => {
            let runs = desk.peers.runs.borrow();
            let run = runs.get(&number(&session)?).ok_or("no such session")?;
            Ok(json!({"done": run.done, "pairs": run.pairs}))
        }
        Command::End { session } => {
            end(desk, number(&session)?);
            Ok(Value::Null)
        }
    }
}

/// Everything about one worker that its neighbours may need.
struct Guest {
    code: u128,
    card: Card,
    ipv6: bool,
    named: Option<Address>,
    rtt: Duration,
}

struct Host {
    desk: Rc<Desk>,
    session: u128,
    text: String,
    guests: Vec<Option<Guest>>,
}

impl Host {
    async fn ask(&self, code: u128, peer: u128, what: &'static str, ask: Ask, limit: Duration) -> Option<Say> {
        let key = (self.session, code, peer, what);
        let (send, back) = oneshot::channel();
        self.desk.peers.waits.borrow_mut().insert(key, send);
        let sent = self.desk.send(code, NAME, json!(ask));
        let say = if sent { timeout(limit, back).await.ok().and_then(|r| r.ok()) } else { None };
        self.desk.peers.waits.borrow_mut().remove(&key);
        say
    }

    async fn invite(&self, code: u128, neighbours: Vec<u128>) -> Option<Guest> {
        let neighbours = neighbours.into_iter().map(crypto::code_text).collect();
        let t = Instant::now();
        match self.ask(code, 0, "begin", Ask::Begin { session: self.text.clone(), neighbours }, ANSWER).await? {
            Say::Ready { card, ipv6, named, took_ms, .. } => {
                let rtt = t.elapsed().saturating_sub(Duration::from_millis(took_ms));
                let named = named.filter(|n| n.check().is_ok());
                Some(Guest { code, card: *card, ipv6, named, rtt })
            }
            _ => None,
        }
    }

    /// Both addresses of a pair, or None.
    async fn addresses(&self, a: &Guest, b: &Guest, ipv6: bool) -> Option<[Address; 2]> {
        let one = |me: u128, other: u128| {
            let ask = Ask::Prepare { session: self.text.clone(), peer: crypto::code_text(other), ipv6 };
            async move {
                match self.ask(me, other, "prepare", ask, ANSWER).await? {
                    Say::Prepared { seen, own, .. } => {
                        let socket = |a: Address| Some(SocketAddr::new(a.host.parse().ok()?, a.port));
                        let seen = socket(seen?)?;
                        // Only what this side saw itself. For IPv6 no router
                        // changes the address, so the worker names it.
                        let ok = if ipv6 { seen.is_ipv6() && dialable(plain(seen.ip()), false) } else { seen.is_ipv4() && self.desk.peers.was_seen(me, &seen) };
                        ok.then_some((seen, own.and_then(socket)))
                    }
                    _ => None,
                }
            }
        };
        let (x, y) = tokio::join!(one(a.code, b.code), one(b.code, a.code));
        let (x, y) = (x?, y?);
        let text = |a: SocketAddr| Address { host: a.ip().to_string(), port: a.port() };
        let inside = |a: &SocketAddr| private(plain(a.ip()));
        // Behind one router, or both beside the coordinator.
        if !ipv6 && (x.0.ip() == y.0.ip() || inside(&x.0) && inside(&y.0)) {
            return match (x.1.filter(inside), y.1.filter(inside)) {
                (Some(x), Some(y)) => Some([text(x), text(y)]),
                _ => None,
            };
        }
        (!inside(&x.0) && !inside(&y.0)).then(|| [text(x.0), text(y.0)])
    }

    async fn attempt(&self, t: Attempt) -> Reply {
        let (Some(a), Some(b)) = (&self.guests[t.from as usize], &self.guests[t.to as usize]) else { return Reply::Unprepared };
        let (way, to) = match t.path {
            Order::Named => (Route::Named, [b.named.clone(), None]),
            p => {
                let Some([x, y]) = self.addresses(a, b, p == Order::Ipv6).await else { return Reply::Unprepared };
                (if p == Order::Ipv6 { Route::Ipv6 } else { Route::Ipv4 }, [Some(y), Some(x)])
            }
        };
        let [at_a, at_b] = to;
        // Both notes should have an effect at the same moment.
        let slow = a.rtt.max(b.rtt);
        let one = |me: &Guest, other: &Guest, to, client| {
            let m = Meet {
                session: self.text.clone(),
                peer: crypto::code_text(other.code),
                way,
                card: other.card.clone(),
                to,
                client,
                delay_ms: ((slow - me.rtt) / 2).as_millis().min(2000) as u64,
            };
            let (me, other) = (me.code, other.code);
            async move {
                match self.ask(me, other, "meet", Ask::Meet(Box::new(m)), MEETING).await {
                    Some(Say::Met { result, .. }) => result,
                    _ => Seen::Missed,
                }
            }
        };
        let (x, y) = tokio::join!(one(a, b, at_a, true), one(b, a, at_b, false));
        let tag = |s: &Seen| match s { Seen::Linked { tag, .. } => Some(tag.clone()), _ => None };
        let views_agree = tag(&x) == tag(&y);
        let status = |s| match s {
            Seen::Linked { rtt_us, .. } => Status::Connected(rtt_us),
            Seen::Refused => Status::Refused,
            Seen::Missed if t.path == Order::Named => Status::Unreachable,
            Seen::Missed => Status::Routers,
        };
        Reply::Report { from: status(x), to: status(y), views_agree }
    }

    /// Both sides at once. Then the link may be used.
    async fn both(&self, i: usize, what: &'static str, ask: impl Fn(String, bool) -> Ask, limit: Duration) -> [Option<Say>; 2] {
        let (Some(a), Some(b)) = (&self.guests[i], &self.guests[i + 1]) else { return [None, None] };
        let one = |me: u128, other: u128, first| self.ask(me, other, what, ask(crypto::code_text(other), first), limit);
        let (x, y) = tokio::join!(one(a.code, b.code, true), one(b.code, a.code, false));
        [x, y]
    }
}

async fn connect(desk: &Rc<Desk>, session: u128, chain: &[u128], test: bool) -> Vec<(Hop, Option<u64>)> {
    let text = crypto::code_text(session);
    let host = Rc::new(Host { desk: desk.clone(), session, text: text.clone(), guests: vec![] });
    let mut invited = JoinSet::new();
    for (i, code) in chain.iter().copied().enumerate() {
        let near = [i.checked_sub(1), Some(i + 1)].into_iter().flatten().filter_map(|i| chain.get(i).copied()).collect();
        let host = host.clone();
        invited.spawn_local(async move { (i, host.invite(code, near).await) });
    }
    let mut guests: Vec<Option<Guest>> = chain.iter().map(|_| None).collect();
    while let Some(Ok((i, g))) = invited.join_next().await {
        guests[i] = g;
    }
    let roster: Vec<Participant> = guests.iter().enumerate().map(|(i, g)| Participant {
        id: i as u32,
        eligible: g.is_some(),
        mesh: false,
        broker: true,
        ipv6: g.as_ref().is_some_and(|g| g.ipv6),
        named: g.as_ref().is_some_and(|g| g.named.is_some()),
    }).collect();
    let host = Rc::new(Host { desk: desk.clone(), session, text: text.clone(), guests });
    // The order of attempts waits for each batch, so it has its own thread.
    type Batch = (Vec<Attempt>, std::sync::mpsc::Sender<Vec<(Attempt, Reply)>>);
    let (send, mut batches) = mpsc::unbounded_channel::<Batch>();
    let order = tokio::task::spawn_blocking(move || {
        introduce(&roster, false, |batch| {
            let (back, replies) = std::sync::mpsc::channel();
            send.send((batch.to_vec(), back)).map_err(|_| "the coordinator stops")?;
            replies.recv().map_err(|_| "the coordinator stops".into())
        })
        .unwrap_or_default()
    });
    while let Some((batch, back)) = batches.recv().await {
        let mut all = JoinSet::new();
        for (i, t) in batch.iter().copied().enumerate() {
            let host = host.clone();
            all.spawn_local(async move { (i, host.attempt(t).await) });
        }
        let mut replies: Vec<_> = batch.into_iter().map(|t| (t, Reply::Unprepared)).collect();
        while let Some(Ok((i, r))) = all.join_next().await {
            replies[i].1 = r;
        }
        let _ = back.send(replies);
    }
    let outcomes = order.await.unwrap_or_default();
    let mut all = vec![];
    for i in 0..chain.len() - 1 {
        let status = outcomes.iter().find(|o| o.pair == (i as u32, i as u32 + 1)).map(|o| o.status);
        let why = match status {
            Some(Status::Connected(rtt_us)) => {
                let said = host.both(i, "start", |peer, _| Ask::Start { session: text.clone(), peer }, ANSWER).await;
                if said.iter().all(|s| matches!(s, Some(Say::Started { ok: true, .. }))) {
                    all.push((Hop::Direct { rtt_us }, None));
                    continue;
                }
                "the link was lost"
            }
            None => "a worker's owner hasn't allowed it, it had too many sessions in the last hour, or it didn't answer",
            Some(Status::Refused) => "refused",
            Some(Status::Routers) => "the routers don't let them through",
            Some(Status::Unreachable) => "the named address can't be reached",
            Some(Status::NoAddress) => "no usable address",
        };
        for (me, other) in [(i, i + 1), (i + 1, i)] {
            say_end(desk, chain[me], session, Some(chain[other]));
        }
        all.push((Hop::Relay { why: why.into() }, None));
    }
    for (i, hop) in all.iter_mut().enumerate() {
        if test && matches!(hop.0, Hop::Direct { .. }) {
            let said = host.both(i, "test", |peer, first| Ask::Test { session: text.clone(), peer, first }, MEETING).await;
            hop.1 = match said {
                [Some(Say::Tested { round_us: Some(x), .. }), Some(Say::Tested { round_us: Some(_), .. })] => Some(x),
                _ => None,
            };
        }
    }
    all
}

/// For programs beside the coordinator: links the chain's neighbours and
/// waits for the result. The links stay until `release`.
pub async fn introduce_chain(state: &Path, session: u128, chain: &[String], test: bool) -> Result<Vec<Pair>> {
    let call = |body: Command| link::call(state, json!({"command": "module", "module": NAME, "body": body}));
    let text = crypto::code_text(session);
    call(Command::Start { session: text.clone(), chain: chain.to_vec(), test }).await?;
    // Two rounds of four ways each, and their answers.
    let end = Instant::now() + Duration::from_secs(480);
    while Instant::now() < end {
        sleep(Duration::from_millis(200)).await;
        let (_, v) = call(Command::Status { session: text.clone() }).await?;
        if v["done"] == true {
            return Ok(serde_json::from_value(v["pairs"].clone())?);
        }
    }
    Err("the workers didn't answer in time".into())
}

pub async fn release(state: &Path, session: u128) -> Result<()> {
    let body = Command::End { session: crypto::code_text(session) };
    link::call(state, json!({"command": "module", "module": NAME, "body": body})).await.map(|_| ())
}

/// `moenet-net direct`: can these workers reach each other?
pub async fn try_out(state: &Path, workers: &str) -> Result<String> {
    let chain: Vec<String> = workers.split(',').map(String::from).collect();
    let session = u128::from_be_bytes(crypto::random()?);
    let pairs = introduce_chain(state, session, &chain, true).await;
    let _ = release(state, session).await;
    let line = |p: Pair| match (p.hop, p.round_us) {
        (Hop::Direct { rtt_us }, Some(t)) => format!("{} {} direct, {:.1} ms there and back, {:.1} ms with 192 KiB each way", p.from, p.to, rtt_us as f64 / 1e3, t as f64 / 1e3),
        (Hop::Direct { .. }, None) => format!("{} {} direct, but the test failed", p.from, p.to),
        (Hop::Relay { why }, _) => format!("{} {} through the coordinator: {why}", p.from, p.to),
        (Hop::Pending, _) => format!("{} {} no result", p.from, p.to),
    };
    Ok(pairs?.into_iter().map(line).collect::<Vec<_>>().join("\n"))
}

/// What the coordinator answers on a connection that only asks for its own
/// address.
pub async fn tell(desk: &Desk, tls: &mut (impl tokio::io::AsyncWrite + Unpin), code: u128, from: SocketAddr) -> Result<()> {
    put(tls, &desk.peers.observed(code, from)).await
}

#[cfg(test)]
#[path = "peers_tests.rs"]
mod tests;
