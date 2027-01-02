//! Whether the way to another machine is a local network or the internet, and
//! what follows from that: number formats, planning and bandwidth limits. It
//! never changes anything about TLS, identities or what an owner allows.
//!
//! Each side forms its own view and sends it, in two words from a fixed list.
//! Both then get the same result from the same two views, by the proven rules
//! of class_bounds.rs. Addresses stay here.
use crate::{
    class_rules::{self, Side},
    crypto,
    limit::Budget,
    modules::{Desk, Here},
    state, Final, Result,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    cell::RefCell,
    collections::HashMap,
    net::IpAddr,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard},
    time::{Duration, Instant},
};

pub const NAME: &str = "class";
/// Round trips to measure. The best one counts.
const PINGS: u32 = 3;
/// Entries in one list of the owner.
const PEERS: usize = 256;
pub const MBPS: std::ops::RangeInclusive<u32> = 1..=100_000;

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum Class {
    Local,
    Internet,
}

impl Class {
    fn of(local: bool) -> Self {
        if local { Self::Local } else { Self::Internet }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum Reason {
    /// The owner named this peer.
    Peer,
    /// The owner set this machine's address aside for one kind of network.
    Bound,
    PrivateNear,
    PrivateFar,
    PublicAddress,
}

/// What one side says.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(deny_unknown_fields)]
pub struct View {
    pub class: Class,
    pub reason: Reason,
}

impl View {
    fn side(self) -> Side {
        let chosen = matches!(self.reason, Reason::Peer | Reason::Bound);
        Side { chosen, local: self.class == Class::Local }
    }

    fn check(self) -> Result<Self> {
        let s = self.side();
        if s.chosen || s.local == (self.reason == Reason::PrivateNear) { Ok(self) } else { Err("invalid view of a link".into()) }
    }
}

fn agree(a: View, b: View) -> Class {
    Class::of(class_rules::local(a.side(), b.side()))
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    Float32,
    Int8,
}

/// Over the internet, with exact attention: that passed the paired 840
/// questions in this engine. Local links send 32-bit values.
pub const DEFAULT: Format = Format::Int8;

/// Of the values between two machines.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(deny_unknown_fields)]
pub struct Formats {
    pub prompt: Format,
    pub answer: Format,
}

impl Formats {
    const fn both(f: Format) -> Self {
        Self { prompt: f, answer: f }
    }
}

/// What a session uses on one link.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Way {
    pub local: bool,
    pub format: Format,
}

impl Way {
    /// From the answer to `command` with an `id`. None while the two sides
    /// haven't agreed yet.
    pub fn read(v: &Value, session: Option<Format>) -> Result<Option<Self>> {
        if v["agreed"] != true {
            return Ok(None);
        }
        let class: Class = serde_json::from_value(v["class"].clone())?;
        Self::of(class, serde_json::from_value(v["formats"].clone())?, session).map(Some)
    }

    pub fn of(class: Class, defaults: Formats, session: Option<Format>) -> Result<Self> {
        // The session selects one format for both phases. Only the effective
        // pair has to fit an engine that cannot switch during a session.
        let f = session.map_or(defaults, Formats::both);
        if f.prompt != f.answer {
            return Err(Final("this engine can't use two formats on one link. Set one with `moenet-net links`".into()).into());
        }
        Ok(Self { local: class == Class::Local, format: f.prompt })
    }
}

/// The owner's file `links.json`.
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(deny_unknown_fields, default)]
pub struct Rules {
    /// Codes, addresses, subnets or "all".
    pub local: Vec<String>,
    pub internet: Vec<String>,
    /// This machine's addresses for the two kinds of networks.
    pub local_address: Option<IpAddr>,
    pub internet_address: Option<IpAddr>,
    /// For what this program sends into that kind of network.
    pub local_mbps: Option<u32>,
    pub internet_mbps: Option<u32>,
    /// The coordinator's owner chooses them for the whole session.
    pub local_formats: Formats,
    pub internet_formats: Formats,
}

impl Default for Rules {
    fn default() -> Self {
        Self {
            local: vec![],
            internet: vec![],
            local_address: None,
            internet_address: None,
            local_mbps: None,
            internet_mbps: None,
            local_formats: Formats::both(Format::Float32),
            internet_formats: Formats::both(DEFAULT),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Who {
    All,
    Code(u128),
    Address(IpAddr),
    Net(IpAddr, u32),
}

impl Who {
    fn parse(s: &str) -> Result<Self> {
        if s == "all" {
            return Ok(Self::All);
        }
        if let Ok(code) = crypto::parse_code(s) {
            return Ok(Self::Code(code));
        }
        let (ip, bits) = s.split_once('/').map_or((s, None), |(a, b)| (a, Some(b)));
        let net = ip.parse::<IpAddr>().ok().and_then(|ip| {
            let Some(bits) = bits else { return Some(Self::Address(ip.to_canonical())) };
            // In a mapped address the bits would mean something else.
            let n: u32 = bits.parse().ok()?;
            (ip == ip.to_canonical() && n <= width(ip)).then_some(Self::Net(ip, n))
        });
        net.ok_or_else(|| "expected a code, an address, a subnet such as 192.168.1.0/24, or all".into())
    }

    /// How exactly it names this peer. None if it doesn't.
    fn names(self, code: u128, ip: Option<IpAddr>) -> Option<u32> {
        match self {
            Self::All => Some(0),
            Self::Code(c) => (c == code).then_some(1000),
            Self::Address(a) => (ip == Some(a)).then_some(500),
            Self::Net(net, bits) => ip.filter(|ip| within(*ip, net, bits)).map(|_| 1 + bits),
        }
    }
}

fn width(ip: IpAddr) -> u32 {
    if ip.is_ipv4() { 32 } else { 128 }
}

fn within(ip: IpAddr, net: IpAddr, bits: u32) -> bool {
    let number = |ip| match ip {
        IpAddr::V4(a) => u128::from(u32::from(a)),
        IpAddr::V6(a) => u128::from(a),
    };
    let rest = width(net).saturating_sub(bits);
    ip.is_ipv4() == net.is_ipv4() && (number(ip) ^ number(net)).checked_shr(rest).unwrap_or(0) == 0
}

/// Loopback, private and link-local networks.
fn private(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(a) => a.is_loopback() || a.is_private() || a.is_link_local(),
        IpAddr::V6(a) => a.is_loopback() || a.is_unique_local() || a.is_unicast_link_local(),
    }
}

/// Both ends of a connection, as this side sees them.
#[derive(Clone, Copy, Default)]
pub struct Ends {
    pub here: Option<IpAddr>,
    pub there: Option<IpAddr>,
}

impl Rules {
    fn path(state: &Path) -> PathBuf {
        state::folder(state).join("links.json")
    }

    /// The default without a file.
    pub fn open(state: &Path) -> Result<Self> {
        let path = Self::path(state);
        if !path.exists() {
            return Ok(Self::default());
        }
        state::load::<Self>(&path)?.check()
    }

    fn check(self) -> Result<Self> {
        for s in self.local.iter().chain(&self.internet) {
            Who::parse(s)?;
        }
        if self.local.len().max(self.internet.len()) > PEERS {
            return Err("too many peers in links.json".into());
        }
        if self.local.iter().any(|s| self.internet.contains(s)) {
            return Err("a peer can't be both local and internet".into());
        }
        if self.local_address.is_some() && self.local_address == self.internet_address {
            return Err("the two kinds of networks need two addresses. With one address, name the peers".into());
        }
        if [self.local_mbps, self.internet_mbps].into_iter().flatten().any(|n| !MBPS.contains(&n)) {
            return Err("a limit must be between 1 and 100000 Mbit/s".into());
        }
        Ok(self)
    }

    /// The most exact entry wins, and "internet" if two are equal.
    fn chosen(&self, code: u128, ip: Option<IpAddr>) -> Option<Class> {
        let best = |list: &[String]| list.iter().filter_map(|s| Who::parse(s).ok()?.names(code, ip)).max();
        match (best(&self.local), best(&self.internet)) {
            (None, None) => None,
            (l, i) => Some(Class::of(l > i)),
        }
    }

    fn view(&self, code: u128, ends: Ends, rtt: Duration) -> View {
        let plain = |ip: Option<IpAddr>| ip.map(|ip| ip.to_canonical());
        let (here, there) = (plain(ends.here), plain(ends.there));
        let bound = |a: Option<IpAddr>| a.is_some() && plain(a) == here;
        let near = [here, there].map(|ip| ip.is_some_and(private));
        let us = rtt.as_micros().try_into().unwrap_or(u64::MAX);
        let (class, reason) = if let Some(class) = self.chosen(code, there) {
            (class, Reason::Peer)
        } else if bound(self.local_address) {
            (Class::Local, Reason::Bound)
        } else if bound(self.internet_address) {
            (Class::Internet, Reason::Bound)
        } else if class_rules::found(near[0], near[1], us) {
            (Class::Local, Reason::PrivateNear)
        } else {
            (Class::Internet, if near == [true, true] { Reason::PrivateFar } else { Reason::PublicAddress })
        };
        View { class, reason }
    }

    pub fn formats(&self, class: Class) -> Formats {
        match class {
            Class::Local => self.local_formats,
            Class::Internet => self.internet_formats,
        }
    }
}

/// One note.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
enum Say {
    Ping(u32),
    Pong(u32),
    View(View),
}

/// What is known since the connection for notes began.
struct Talk {
    ends: Ends,
    /// The last ping and when it left.
    ping: u32,
    left: Instant,
    rtt: Duration,
    /// Pings of the other side.
    answered: u32,
    own: Option<View>,
    other: Option<View>,
}

impl Talk {
    fn new(ends: Ends) -> Self {
        Self { ends, ping: 0, left: Instant::now(), rtt: Duration::MAX, answered: 0, own: None, other: None }
    }

    fn views(&self) -> Option<(View, View)> {
        Some((self.own?, self.other?))
    }
}

/// The way to one peer.
pub struct Line {
    code: u128,
    rules: Arc<Rules>,
    /// For the internet, then for a local network.
    budgets: [Arc<Budget>; 2],
    talk: Mutex<Talk>,
}

impl Line {
    fn talk(&self) -> MutexGuard<'_, Talk> {
        self.talk.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The first note on a new connection. Until both views are known, the
    /// class is "internet".
    fn start(&self, ends: Ends) -> Say {
        *self.talk() = Talk::new(ends);
        Say::Ping(0)
    }

    /// The answer to a note. Every note has its place in the exchange, so a
    /// hostile side can't send more than a few.
    fn take(&self, say: Say) -> Result<Option<Say>> {
        let mut t = self.talk();
        match say {
            Say::Ping(n) if n == t.answered && n < PINGS => {
                t.answered += 1;
                Ok(Some(Say::Pong(n)))
            }
            Say::Pong(n) if n == t.ping && t.own.is_none() => {
                t.rtt = t.rtt.min(t.left.elapsed());
                t.ping += 1;
                if t.ping < PINGS {
                    t.left = Instant::now();
                    return Ok(Some(Say::Ping(t.ping)));
                }
                let own = self.rules.view(self.code, t.ends, t.rtt);
                t.own = Some(own);
                self.tell(&t);
                Ok(Some(Say::View(own)))
            }
            Say::View(v) if t.other.is_none() => {
                t.other = Some(v.check()?);
                self.tell(&t);
                Ok(None)
            }
            _ => Err("unexpected note about the link".into()),
        }
    }

    /// At most once per connection.
    fn tell(&self, t: &Talk) {
        if let Some((a, b)) = t.views() {
            let (code, ms) = (crypto::code_text(self.code), t.rtt.as_secs_f64() * 1e3);
            eprintln!("moenet_link,{code},{:?},here {:?},there {:?},{ms:.1} ms", agree(a, b), a.reason, b.reason);
        }
    }

    /// None until both views are known. Then it is the same on both sides.
    pub fn class(&self) -> Option<Class> {
        self.talk().views().map(|(a, b)| agree(a, b))
    }

    /// For what this side sends. A limit protects its owner, so the other
    /// side's choice alone doesn't lift the one for the internet.
    pub fn budget(&self) -> &Budget {
        let local = self.talk().views().is_some_and(|(a, b)| class_rules::lifts(a.side(), b.side()));
        &self.budgets[usize::from(local)]
    }

    fn describe(&self) -> Value {
        let class = self.class();
        let t = self.talk();
        json!({
            "id": crypto::code_text(self.code),
            "class": class.unwrap_or(Class::Internet),
            "agreed": class.is_some(),
            "here": t.own.map(|v| v.reason),
            "there": t.other.map(|v| v.reason),
            "formats": self.rules.formats(class.unwrap_or(Class::Internet)),
        })
    }
}

/// The owner's rules, with one budget per kind of network for all connections
/// of this program.
pub struct Links {
    rules: Arc<Rules>,
    budgets: [Arc<Budget>; 2],
    /// Only approved workers get here, or the one coordinator.
    lines: RefCell<HashMap<u128, Arc<Line>>>,
}

impl Default for Links {
    fn default() -> Self {
        Self::new(Rules::default())
    }
}

impl Links {
    fn new(rules: Rules) -> Self {
        let budgets = [rules.internet_mbps, rules.local_mbps].map(|n| Arc::new(Budget::new(n)));
        Self { rules: Arc::new(rules), budgets, lines: RefCell::default() }
    }

    pub fn open(state: &Path) -> Result<Self> {
        Ok(Self::new(Rules::open(state)?))
    }

    pub fn line(&self, code: u128) -> Arc<Line> {
        let new = || {
            let talk = Mutex::new(Talk::new(Ends::default()));
            Arc::new(Line { code, rules: self.rules.clone(), budgets: self.budgets.clone(), talk })
        };
        self.lines.borrow_mut().entry(code).or_insert_with(new).clone()
    }
}

/// A lost note could leave the two sides with different results. So the
/// connection ends, and the next one begins again.
fn sent(ok: bool) -> Result<()> {
    if ok { Ok(()) } else { Err("the connection for notes is too slow".into()) }
}

/// On the coordinator, when a worker's connection for notes begins.
pub fn start(desk: &Desk, code: u128, ends: Ends) -> Result<()> {
    sent(desk.send(code, NAME, json!(desk.links.line(code).start(ends))))
}

pub fn receive(desk: &Desk, code: u128, body: Value) -> Result<()> {
    let say = desk.links.line(code).take(serde_json::from_value(body)?)?;
    say.map_or(Ok(()), |s| sent(desk.send(code, NAME, json!(s))))
}

/// The same on the worker.
pub fn begin(here: &Here, ends: Ends) -> Result<()> {
    sent(here.send(NAME, json!(here.line.start(ends))))
}

pub fn answer(here: &Here, body: Value) -> Result<()> {
    let say = here.line.take(serde_json::from_value(body)?)?;
    say.map_or(Ok(()), |s| sent(here.send(NAME, json!(s))))
}

/// With `id` one worker, otherwise all that connected since the start.
pub fn command(desk: &Desk, body: Value) -> Result<Value> {
    let lines = desk.links.lines.borrow();
    if let Some(id) = body["id"].as_str() {
        let line = lines.get(&crypto::parse_code(id)?);
        return Ok(line.ok_or_else(|| Final("this worker hasn't connected since the coordinator started".into()))?.describe());
    }
    let mut all: Vec<Value> = lines.values().map(|l| l.describe()).collect();
    all.sort_by_key(|v| v["id"].as_str().map(String::from));
    Ok(all.into())
}

/// What `moenet-net links` takes.
pub const FLAGS: [&str; 8] = [
    "local", "internet", "local-address", "internet-address", "local-mbps", "internet-mbps", "local-format", "internet-format",
];

fn word<T: DeserializeOwned>(s: &str) -> Result<T> {
    serde_json::from_value(s.into()).map_err(|_| format!("unknown value {s:.40}").into())
}

/// Changes the owner's file. "auto" clears a setting.
pub fn change(state: &Path, flags: &HashMap<String, String>) -> Result<Rules> {
    let mut r = Rules::open(state)?;
    let plain = Rules::default();
    for (name, v) in flags {
        let auto = v == "auto";
        let list = || if auto { vec![] } else { v.split(',').map(|s| s.trim().to_lowercase()).collect() };
        let address = || if auto { Ok(None) } else { word(v).map(Some) };
        let mbps = || if auto { Ok(None) } else { v.parse().map(Some).map_err(|_| "expected a whole number of Mbit/s") };
        let formats = |class| {
            if auto {
                return Ok(plain.formats(class));
            }
            let (p, a) = v.split_once(',').unwrap_or((v, v));
            Result::Ok(Formats { prompt: word(p)?, answer: word(a)? })
        };
        match name.as_str() {
            "local" => r.local = list(),
            "internet" => r.internet = list(),
            "local-address" => r.local_address = address()?,
            "internet-address" => r.internet_address = address()?,
            "local-mbps" => r.local_mbps = mbps()?,
            "internet-mbps" => r.internet_mbps = mbps()?,
            "local-format" => r.local_formats = formats(Class::Local)?,
            "internet-format" => r.internet_formats = formats(Class::Internet)?,
            _ => return Err("unknown setting".into()),
        }
    }
    let r = r.check()?;
    if !flags.is_empty() {
        if !state::folder(state).is_dir() {
            return Err("no enrolment in this state folder".into());
        }
        state::save(&Rules::path(state), &r)?;
    }
    Ok(r)
}

#[cfg(test)]
#[path = "class_tests.rs"]
pub mod tests;
