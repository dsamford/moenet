//! When a direct link between two workers may exist and carry data, and which
//! addresses a worker dials for it. The controller runs exactly these
//! functions. TLS, hashing, sockets and routers are outside the proof.
// Verus wants this form.
#![allow(clippy::assign_op_pattern)]
use vstd::prelude::*;

verus! {

/// A chain gives each worker one neighbour on each side.
pub const MAX_NEIGHBOURS: usize = 2;

#[derive(Clone, Copy)]
pub enum Way { Ipv6, Ipv4, Named }

/// Both directions of a named address, and each of them twice.
pub open spec fn limit(way: Way) -> int {
    match way { Way::Ipv6 => 1, Way::Ipv4 => 2, Way::Named => 4 }
}

#[derive(Clone, Copy)]
pub enum Stage { Apart, Meeting, Checked, Live, Taken, Refused, Lost }

/// How a meeting ended. The two digests cover the session, both names, both
/// certificates and the connection: what this side computed, and what the
/// other side sent.
#[derive(Clone, Copy)]
pub enum Met { Missed, Refused, Said { hi: u128, lo: u128, their_hi: u128, their_lo: u128 } }

/// One neighbour in one session.
#[derive(Clone, Copy)]
pub struct Link { stage: Stage, agreed: bool, ipv6: u8, ipv4: u8, named: u8 }

impl Link {
    pub closed spec fn wf(self) -> bool {
        &&& self.ipv6 <= limit(Way::Ipv6)
        &&& self.ipv4 <= limit(Way::Ipv4)
        &&& self.named <= limit(Way::Named)
        &&& (self.stage is Checked || self.stage is Live || self.stage is Taken ==> self.agreed)
    }

    pub closed spec fn tries(self, way: Way) -> int {
        match way { Way::Ipv6 => self.ipv6 as int, Way::Ipv4 => self.ipv4 as int, Way::Named => self.named as int }
    }

    pub closed spec fn at(self) -> Stage { self.stage }

    /// Both sides named the same session, certificates and connection.
    pub closed spec fn confirmed(self) -> bool { self.agreed }

    /// Nothing leads out of these for the rest of the session.
    pub open spec fn over(self) -> bool { self.at() is Refused || self.at() is Lost }

    pub fn new() -> (l: Self)
        ensures l.wf(), l.at() is Apart, !l.confirmed(), forall|w: Way| l.tries(w) == 0,
    {
        Link { stage: Stage::Apart, agreed: false, ipv6: 0, ipv4: 0, named: 0 }
    }

    /// Before any socket is opened for a meeting.
    pub fn meet(&mut self, way: Way) -> (ok: bool)
        requires old(self).wf(),
        ensures
            final(self).wf(),
            ok == (old(self).at() is Apart && old(self).tries(way) < limit(way)),
            ok ==> final(self).at() is Meeting && final(self).tries(way) == old(self).tries(way) + 1,
            !ok ==> *final(self) == *old(self),
    {
        if !matches!(self.stage, Stage::Apart) { return false; }
        match way {
            Way::Ipv6 => { if self.ipv6 >= 1 { return false; } self.ipv6 = self.ipv6 + 1; }
            Way::Ipv4 => { if self.ipv4 >= 2 { return false; } self.ipv4 = self.ipv4 + 1; }
            Way::Named => { if self.named >= 4 { return false; } self.named = self.named + 1; }
        }
        self.stage = Stage::Meeting;
        true
    }

    /// True if the connection may be kept.
    pub fn met(&mut self, m: Met) -> (ok: bool)
        requires old(self).wf(),
        ensures
            final(self).wf(),
            forall|w: Way| final(self).tries(w) == old(self).tries(w),
            ok == (old(self).at() is Meeting && m is Said && m->hi == m->their_hi && m->lo == m->their_lo),
            ok ==> final(self).at() is Checked && final(self).confirmed(),
            !(old(self).at() is Meeting) ==> *final(self) == *old(self),
            old(self).at() is Meeting && m is Missed ==> final(self).at() is Apart,
            old(self).at() is Meeting && !ok && !(m is Missed) ==> final(self).at() is Refused,
    {
        if !matches!(self.stage, Stage::Meeting) { return false; }
        match m {
            Met::Missed => { self.stage = Stage::Apart; false }
            Met::Refused => { self.stage = Stage::Refused; false }
            Met::Said { hi, lo, their_hi, their_lo } => {
                let same = hi == their_hi && lo == their_lo;
                self.agreed = same;
                self.stage = if same { Stage::Checked } else { Stage::Refused };
                same
            }
        }
    }

    /// The other side didn't report this link, so the coordinator asks for
    /// another meeting. What this side believed doesn't count any more.
    pub fn again(&mut self) -> (ok: bool)
        requires old(self).wf(),
        ensures
            final(self).wf(),
            forall|w: Way| final(self).tries(w) == old(self).tries(w),
            ok == (old(self).at() is Checked),
            ok ==> final(self).at() is Apart && !final(self).confirmed(),
            !ok ==> *final(self) == *old(self),
    {
        if !matches!(self.stage, Stage::Checked) { return false; }
        self.stage = Stage::Apart;
        self.agreed = false;
        true
    }

    /// The coordinator says that both sides reported this link.
    pub fn start(&mut self) -> (ok: bool)
        requires old(self).wf(),
        ensures
            final(self).wf(),
            ok == (old(self).at() is Checked),
            ok ==> final(self).at() is Live && final(self).confirmed(),
            !ok ==> *final(self) == *old(self),
    {
        if !matches!(self.stage, Stage::Checked) { return false; }
        self.stage = Stage::Live;
        true
    }

    /// The one right to send and receive data, given once.
    pub fn take(&mut self) -> (ok: bool)
        requires old(self).wf(),
        ensures
            final(self).wf(),
            ok == (old(self).at() is Live),
            ok ==> old(self).confirmed() && final(self).at() is Taken,
            !ok ==> *final(self) == *old(self),
    {
        if !matches!(self.stage, Stage::Live) { return false; }
        self.stage = Stage::Taken;
        true
    }

    /// A connection that broke, or that nobody wants any more. There is no
    /// other one for this neighbour in this session.
    pub fn lose(&mut self)
        requires old(self).wf(),
        ensures final(self).wf(), final(self).over(), old(self).at() is Refused ==> final(self).at() is Refused,
    {
        if !matches!(self.stage, Stage::Refused) { self.stage = Stage::Lost; }
    }

    /// Nobody ended the link since `take`.
    pub fn is_taken(&self) -> (r: bool)
        requires self.wf(),
        ensures r == (self.at() is Taken), r ==> self.confirmed() && !self.over(),
    {
        matches!(self.stage, Stage::Taken)
    }

    pub fn is_over(&self) -> (r: bool)
        ensures r == self.over(),
    {
        matches!(self.stage, Stage::Refused | Stage::Lost)
    }

    pub fn is_refused(&self) -> (r: bool)
        ensures r == (self.at() is Refused),
    {
        matches!(self.stage, Stage::Refused)
    }
}

/// Everything that one worker knows about its neighbours. A new session
/// forgets the one before.
pub struct Neighbours { session: u128, codes: Vec<u128>, links: Vec<Link> }

impl Neighbours {
    pub closed spec fn wf(self) -> bool {
        &&& self.codes@.len() == self.links@.len()
        &&& self.codes@.len() <= MAX_NEIGHBOURS
        &&& forall|i: int| 0 <= i < self.links@.len() ==> (#[trigger] self.links@[i]).wf()
        &&& forall|i: int, j: int| #![auto] 0 <= i < j < self.codes@.len() ==> self.codes@[i] != self.codes@[j]
    }

    pub closed spec fn current(self) -> u128 { self.session }
    pub closed spec fn all(self) -> Seq<Link> { self.links@ }
    pub closed spec fn names(self) -> Seq<u128> { self.codes@ }

    pub fn new() -> (n: Self)
        ensures n.wf(), n.current() == 0, n.all().len() == 0,
    {
        Neighbours { session: 0, codes: Vec::new(), links: Vec::new() }
    }

    /// Session 0 means none.
    pub fn begin(&mut self, session: u128) -> (ok: bool)
        requires old(self).wf(),
        ensures
            final(self).wf(),
            ok == (session != 0 && session != old(self).current()),
            ok ==> final(self).current() == session && final(self).all().len() == 0,
            !ok ==> *final(self) == *old(self),
    {
        if session == 0 || session == self.session { return false; }
        self.session = session;
        self.codes = Vec::new();
        self.links = Vec::new();
        true
    }

    /// Every link of the session is over. Nothing starts before `begin`.
    pub fn finish(&mut self)
        requires old(self).wf(),
        ensures final(self).wf(), final(self).current() == 0, final(self).all().len() == 0,
    {
        self.session = 0;
        self.codes = Vec::new();
        self.links = Vec::new();
    }

    /// Never for another session, never a third neighbour.
    pub fn find(&mut self, session: u128, code: u128, add: bool) -> (at: Option<usize>)
        requires old(self).wf(),
        ensures
            final(self).wf(),
            final(self).current() == old(self).current(),
            session == 0 || session != old(self).current() ==> at is None,
            !add ==> *final(self) == *old(self),
            at is None ==> *final(self) == *old(self),
            at matches Some(i) ==> i < final(self).all().len() && final(self).names()[i as int] == code,
            final(self).all().len() >= old(self).all().len(),
            forall|i: int| 0 <= i < old(self).all().len() ==> final(self).all()[i] == old(self).all()[i],
            final(self).all().len() <= MAX_NEIGHBOURS,
    {
        if session == 0 || session != self.session { return None; }
        let mut i = 0;
        while i < self.codes.len()
            invariant
                *self == *old(self), self.wf(), i <= self.codes@.len(), session != 0, session == self.current(),
                forall|j: int| 0 <= j < i ==> (#[trigger] self.codes@[j]) != code,
            decreases self.codes@.len() - i,
        {
            if self.codes[i] == code { return Some(i); }
            i += 1;
        }
        if !add || i >= MAX_NEIGHBOURS { return None; }
        self.codes.push(code);
        self.links.push(Link::new());
        Some(i)
    }

    /// Nothing changed but link `i`.
    pub closed spec fn kept(self, old: Self, i: int) -> bool {
        &&& self.session == old.session && self.codes@ == old.codes@
        &&& self.links@.len() == old.links@.len()
        &&& forall|j: int| 0 <= j < self.links@.len() && j != i ==> (#[trigger] self.links@[j]) == old.links@[j]
    }

    pub fn link(&self, i: usize) -> (l: Link)
        requires self.wf(), i < self.all().len(),
        ensures l == self.all()[i as int], l.wf(),
    {
        self.links[i]
    }

    pub fn put(&mut self, i: usize, l: Link)
        requires old(self).wf(), i < old(self).all().len(), l.wf(),
        ensures final(self).wf(), final(self).all()[i as int] == l, final(self).kept(*old(self), i as int),
    {
        self.links.set(i, l);
    }
}

/// IPv4 in the low 32 bits.
#[derive(Clone, Copy)]
pub struct Ip { pub v6: bool, pub bits: u128 }

pub open spec fn within(x: u128, lo: u128, hi: u128) -> bool { lo <= x <= hi }

/// Networks inside a home or a company, and addresses that a provider shares
/// between customers (RFC 1918, 6598, 4193).
pub open spec fn homely(ip: Ip) -> bool {
    if ip.v6 { within(ip.bits, 0xfc00_0000_0000_0000_0000_0000_0000_0000, 0xfdff_ffff_ffff_ffff_ffff_ffff_ffff_ffff) }
    else {
        ||| within(ip.bits, 0x0a00_0000, 0x0aff_ffff)
        ||| within(ip.bits, 0xac10_0000, 0xac1f_ffff)
        ||| within(ip.bits, 0xc0a8_0000, 0xc0a8_ffff)
        ||| within(ip.bits, 0x6440_0000, 0x647f_ffff)
    }
}

/// This machine, its link, groups, reserved ranges, and IPv6 addresses that
/// hide an IPv4 one (Teredo, 6to4). Nobody can send a worker there.
pub open spec fn never(ip: Ip) -> bool {
    if ip.v6 {
        ||| !(homely(ip) || within(ip.bits, 0x2000_0000_0000_0000_0000_0000_0000_0000, 0x3fff_ffff_ffff_ffff_ffff_ffff_ffff_ffff))
        ||| within(ip.bits, 0x2001_0000_0000_0000_0000_0000_0000_0000, 0x2001_0000_ffff_ffff_ffff_ffff_ffff_ffff)
        ||| within(ip.bits, 0x2002_0000_0000_0000_0000_0000_0000_0000, 0x2002_ffff_ffff_ffff_ffff_ffff_ffff_ffff)
    } else {
        ||| within(ip.bits, 0, 0x00ff_ffff)
        ||| within(ip.bits, 0x7f00_0000, 0x7fff_ffff)
        ||| within(ip.bits, 0xa9fe_0000, 0xa9fe_ffff)
        ||| ip.bits >= 0xe000_0000
    }
}

fn inside(x: u128, lo: u128, hi: u128) -> (r: bool)
    ensures r == within(x, lo, hi),
{
    lo <= x && x <= hi
}

pub fn private(ip: Ip) -> (r: bool)
    ensures r == homely(ip),
{
    let x = ip.bits;
    if ip.v6 { return inside(x, 0xfc00_0000_0000_0000_0000_0000_0000_0000, 0xfdff_ffff_ffff_ffff_ffff_ffff_ffff_ffff); }
    inside(x, 0x0a00_0000, 0x0aff_ffff) || inside(x, 0xac10_0000, 0xac1f_ffff)
        || inside(x, 0xc0a8_0000, 0xc0a8_ffff) || inside(x, 0x6440_0000, 0x647f_ffff)
}

/// `home` is the owner's permission for addresses in the own network.
pub fn dialable(ip: Ip, home: bool) -> (r: bool)
    ensures
        r == (!never(ip) && (homely(ip) ==> home)),
        // Loopback in both families.
        !ip.v6 && within(ip.bits, 0x7f00_0000, 0x7fff_ffff) ==> !r,
        ip.v6 && ip.bits <= 1 ==> !r,
{
    let x = ip.bits;
    if private(ip) { return home; }
    if ip.v6 {
        inside(x, 0x2000_0000_0000_0000_0000_0000_0000_0000, 0x3fff_ffff_ffff_ffff_ffff_ffff_ffff_ffff)
            && !inside(x, 0x2001_0000_0000_0000_0000_0000_0000_0000, 0x2001_0000_ffff_ffff_ffff_ffff_ffff_ffff)
            && !inside(x, 0x2002_0000_0000_0000_0000_0000_0000_0000, 0x2002_ffff_ffff_ffff_ffff_ffff_ffff_ffff)
    } else {
        x > 0x00ff_ffff && x < 0xe000_0000 && !inside(x, 0x7f00_0000, 0x7fff_ffff) && !inside(x, 0xa9fe_0000, 0xa9fe_ffff)
    }
}

/// Data flows only on a link that both sides confirmed, and no refusal came
/// before.
pub proof fn only_confirmed(l: Link)
    requires l.wf(), l.at() is Live || l.at() is Taken,
    ensures l.confirmed(), !l.over(),
{}

} // verus!

#[allow(dead_code)]
fn ip(s: &str) -> Ip {
    use std::net::IpAddr;
    match s.parse().unwrap() {
        IpAddr::V4(a) => Ip { v6: false, bits: a.to_bits().into() },
        IpAddr::V6(a) => Ip { v6: true, bits: a.to_bits() },
    }
}

#[allow(dead_code)]
fn addresses() {
    for s in ["127.0.0.1", "0.0.0.0", "169.254.169.254", "224.0.0.1", "255.255.255.255", "::1", "::", "fe80::1",
        "ff02::1", "::ffff:10.0.0.1", "64:ff9b::a00:1", "2002:a00:1::1", "2001:0:a00:1::1"] {
        assert!(!dialable(ip(s), true) && !dialable(ip(s), false), "{s}");
    }
    for s in ["10.0.0.1", "172.16.0.1", "172.31.255.255", "192.168.1.1", "100.64.0.1", "fd00::1"] {
        assert!(dialable(ip(s), true) && !dialable(ip(s), false), "{s}");
    }
    for s in ["1.1.1.1", "172.32.0.1", "100.128.0.1", "192.169.0.1", "2001:db8::1", "2a00::1"] {
        assert!(dialable(ip(s), false), "{s}");
    }
}

#[allow(dead_code)]
fn one_link() {
    let said = |a, b| Met::Said { hi: a, lo: 1, their_hi: b, their_lo: 1 };
    let mut l = Link::new();
    assert!(!l.start() && !l.take() && !l.met(said(1, 1)));
    assert!(l.meet(Way::Ipv4) && !l.meet(Way::Ipv4) && !l.met(Met::Missed));
    assert!(l.meet(Way::Ipv4) && l.met(said(1, 1)) && !l.meet(Way::Ipv4) && !l.take() && l.start() && !l.start());
    assert!(!l.is_taken() && l.take() && !l.take() && l.is_taken() && !l.is_over());
    l.lose();
    assert!(!l.is_taken() && l.is_over());
    assert!(!l.meet(Way::Named) && !l.start() && !l.take());
    let mut l = Link::new();
    assert!(l.meet(Way::Ipv6) && !l.met(said(1, 2)) && l.is_refused());
    l.lose();
    assert!(l.is_refused() && !l.meet(Way::Ipv4));
    let mut n = Neighbours::new();
    assert!(n.find(0, 1, true).is_none() && n.begin(5) && !n.begin(5) && !n.begin(0));
    assert!(n.find(5, 1, true).is_some() && n.find(5, 2, true).is_some() && n.find(5, 3, true).is_none());
    assert!(n.find(4, 1, false).is_none() && n.find(5, 2, false) == Some(1));
    n.finish();
    assert!(n.find(5, 1, true).is_none());
}

#[allow(dead_code)]
pub fn check() {
    addresses();
    one_link();
}
