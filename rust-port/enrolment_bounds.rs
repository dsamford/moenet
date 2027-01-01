//! Who may join, connect and use a worker. The controller runs exactly these
//! functions. Inputs are digests, codes and monotonic times that it computed
//! before. TLS, hashing, files and the task scheduler are outside the proof.
// Verus wants these forms.
#![allow(
    clippy::question_mark,
    clippy::implicit_saturating_sub,
    clippy::too_many_arguments
)]
use vstd::prelude::*;

verus! {

pub const MAX_PENDING: usize = 16;
pub const MAX_MEMBERS: usize = 256;

/// SHA-256, big-endian halves. Public values only, so no constant time needed.
#[derive(Clone, Copy)]
pub struct Digest { pub hi: u128, pub lo: u128 }

pub fn same(a: Digest, b: Digest) -> (ok: bool)
    ensures ok == (a == b),
{
    a.hi == b.hi && a.lo == b.lo
}

#[derive(Clone, Copy)]
pub struct Waiting { code: u128, request: Digest, expires: u64 }

/// `session` 0 means offline. `busy` means that one local user owns the link.
#[derive(Clone, Copy)]
pub struct Member { code: u128, cert: Digest, revoked: bool, session: u64, busy: bool, former: Option<Digest> }

/// A member of an older enrolment, as its record says now. `key` is the
/// digest of its public key, which also a revoked record still has.
#[derive(Clone, Copy)]
pub struct Former { pub key: Digest, pub cert: Digest, pub revoked: bool, pub ends: u64 }

/// What the owner said here about one member of the older enrolment.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Word { Nothing, Yes, No }

pub struct Registry { waiting: Vec<Waiting>, members: Vec<Member>, next: u64 }

impl Registry {
    pub closed spec fn wf(self) -> bool {
        &&& self.waiting@.len() <= MAX_PENDING
        &&& self.members@.len() <= MAX_MEMBERS
        &&& self.next > 0
        &&& forall|i:int, j:int| #![auto] 0 <= i < j < self.waiting@.len()
                ==> self.waiting@[i].code != self.waiting@[j].code
        &&& forall|i:int, j:int| #![auto] 0 <= i < j < self.members@.len()
                ==> self.members@[i].code != self.members@[j].code
        &&& forall|i:int, j:int| #![auto] 0 <= i < self.waiting@.len() && 0 <= j < self.members@.len()
                ==> self.waiting@[i].code != self.members@[j].code
        &&& forall|i:int| 0 <= i < self.members@.len() ==> {
                &&& (#[trigger] self.members@[i]).session < self.next
                &&& (self.members@[i].revoked ==> self.members@[i].session == 0)
                &&& (self.members@[i].session == 0 ==> !self.members@[i].busy)
            }
        &&& forall|i:int, j:int| #![auto] 0 <= i < j < self.members@.len() && self.members@[i].session != 0
                ==> self.members@[i].session != self.members@[j].session
        &&& forall|i:int, j:int| #![auto] 0 <= i < j < self.members@.len() && self.members@[i].former.is_some()
                ==> self.members@[i].former != self.members@[j].former
    }

    /// Somebody came from this key, also if they were revoked since.
    pub closed spec fn came(self, key: Digest) -> bool {
        exists|i:int| 0 <= i < self.members@.len() && (#[trigger] self.members@[i]).former == Some(key)
    }

    /// Somebody was revoked here. They may have another older key, and nobody
    /// can tell which one.
    pub closed spec fn parted(self) -> bool {
        exists|i:int| 0 <= i < self.members@.len() && (#[trigger] self.members@[i]).revoked
    }

    pub open spec fn cleared(self, word: Word, doubt: bool) -> bool {
        match word {
            Word::No => false,
            Word::Yes => true,
            Word::Nothing => !doubt && !self.parted(),
        }
    }

    pub closed spec fn movable(self, was: Former, shown: Digest, now: u64, code: u128) -> bool {
        &&& !was.revoked && was.cert == shown && now < was.ends && !self.came(was.key)
        &&& self.members@.len() < MAX_MEMBERS && !self.known(code)
        &&& forall|i:int| 0 <= i < self.waiting@.len() ==> (#[trigger] self.waiting@[i]).code != code
    }

    pub closed spec fn came_as(self, key: Digest, code: u128) -> bool {
        exists|i:int| 0 <= i < self.members@.len() && (#[trigger] self.members@[i]).former == Some(key)
            && self.members@[i].code == code
    }

    /// No member is forgotten or renamed, and a revoked one stays as it is.
    pub closed spec fn kept(self, old: Registry) -> bool {
        &&& self.members@.len() >= old.members@.len()
        &&& forall|i:int| 0 <= i < old.members@.len() ==> {
                let (a, b) = (old.members@[i], #[trigger] self.members@[i]);
                a.code == b.code && a.cert == b.cert && a.former == b.former && (a.revoked ==> a == b)
            }
    }

    /// Everything about all other workers is unchanged.
    pub closed spec fn others(self, old: Registry, code: u128) -> bool {
        &&& self.members@.len() == old.members@.len()
        &&& forall|i:int| 0 <= i < old.members@.len() && old.members@[i].code != code
                ==> #[trigger] self.members@[i] == old.members@[i]
    }

    pub closed spec fn known(self, code: u128) -> bool {
        exists|i:int| 0 <= i < self.members@.len() && (#[trigger] self.members@[i]).code == code
    }

    pub closed spec fn same_members(self, old: Registry) -> bool {
        self.members@ == old.members@
    }

    /// Exactly one new member, and nobody else changed.
    pub closed spec fn added(self, old: Registry, code: u128) -> bool {
        &&& self.members@.len() == old.members@.len() + 1
        &&& self.members@.last().code == code
        &&& self.members@.drop_last() == old.members@
    }

    pub closed spec fn waits(self, code: u128, request: Digest, now: u64) -> bool {
        exists|i:int| 0 <= i < self.waiting@.len() && (#[trigger] self.waiting@[i]).code == code
            && self.waiting@[i].request == request && now < self.waiting@[i].expires
    }

    pub closed spec fn approvable(self, code: u128, now: u64) -> bool {
        self.members@.len() < MAX_MEMBERS && exists|r: Digest| self.waits(code, r, now)
    }

    /// An approved member that has not been revoked.
    pub closed spec fn active(self, code: u128, cert: Digest) -> bool {
        exists|i:int| 0 <= i < self.members@.len() && (#[trigger] self.members@[i]).code == code
            && self.members@[i].cert == cert && !self.members@[i].revoked
    }

    pub closed spec fn revoked(self, code: u128) -> bool {
        exists|i:int| 0 <= i < self.members@.len() && (#[trigger] self.members@[i]).code == code
            && self.members@[i].revoked
    }

    pub closed spec fn online(self, code: u128, session: u64) -> bool {
        exists|i:int| 0 <= i < self.members@.len() && (#[trigger] self.members@[i]).code == code
            && self.members@[i].session == session && session != 0
    }

    pub closed spec fn used(self, code: u128) -> bool {
        exists|i:int| 0 <= i < self.members@.len() && (#[trigger] self.members@[i]).code == code
            && self.members@[i].busy
    }

    pub fn new() -> (r: Self)
        ensures r.wf(),
    {
        Registry { waiting: Vec::new(), members: Vec::new(), next: 1 }
    }

    fn member(&self, code: u128) -> (at: Option<usize>)
        ensures match at {
            Some(i) => i < self.members@.len() && self.members@[i as int].code == code,
            None => forall|i:int| 0 <= i < self.members@.len() ==> (#[trigger] self.members@[i]).code != code,
        },
    {
        let mut i = 0usize;
        while i < self.members.len()
            invariant
                i <= self.members@.len(),
                forall|j:int| 0 <= j < i ==> (#[trigger] self.members@[j]).code != code,
            decreases self.members@.len() - i,
        {
            if self.members[i].code == code { return Some(i); }
            i += 1;
        }
        None
    }

    fn candidate(&self, code: u128) -> (at: Option<usize>)
        ensures match at {
            Some(i) => i < self.waiting@.len() && self.waiting@[i as int].code == code,
            None => forall|i:int| 0 <= i < self.waiting@.len() ==> (#[trigger] self.waiting@[i]).code != code,
        },
    {
        let mut i = 0usize;
        while i < self.waiting.len()
            invariant
                i <= self.waiting@.len(),
                forall|j:int| 0 <= j < i ==> (#[trigger] self.waiting@[j]).code != code,
            decreases self.waiting@.len() - i,
        {
            if self.waiting[i].code == code { return Some(i); }
            i += 1;
        }
        None
    }

    /// Who came from this key.
    pub fn successor(&self, key: Digest) -> (code: Option<u128>)
        ensures match code {
            Some(c) => self.came_as(key, c),
            None => !self.came(key),
        },
    {
        let mut i = 0usize;
        while i < self.members.len()
            invariant
                i <= self.members@.len(),
                forall|j:int| 0 <= j < i ==> (#[trigger] self.members@[j]).former != Some(key),
            decreases self.members@.len() - i,
        {
            if let Some(f) = self.members[i].former {
                if same(f, key) {
                    let code = self.members[i].code;
                    proof { assert(self.members@[i as int].code == code); }
                    return Some(code);
                }
            }
            i += 1;
        }
        None
    }

    /// May a member of the older enrolment move without a new word from the
    /// owner? `doubt`: a worker with the same name joined here, or somebody
    /// was denied.
    pub fn is_free(&self, word: Word, doubt: bool) -> (ok: bool)
        ensures ok == self.cleared(word, doubt),
    {
        match word {
            Word::No => return false,
            Word::Yes => return true,
            Word::Nothing => (),
        }
        if doubt { return false; }
        let mut i = 0usize;
        while i < self.members.len()
            invariant
                i <= self.members@.len(), word == Word::Nothing, !doubt,
                forall|j:int| 0 <= j < i ==> !(#[trigger] self.members@[j]).revoked,
            decreases self.members@.len() - i,
        {
            let m = self.members[i];
            if m.revoked {
                proof { assert(self.members@[i as int].revoked); }
                return false;
            }
            i += 1;
        }
        true
    }

    /// May this member of the older enrolment move to the key `code` now?
    pub fn may_move(&self, was: Former, shown: Digest, now: u64, code: u128) -> (ok: bool)
        ensures ok == self.movable(was, shown, now, code),
    {
        !was.revoked && same(was.cert, shown) && now < was.ends && self.successor(was.key).is_none()
            && self.members.len() < MAX_MEMBERS && self.member(code).is_none() && self.candidate(code).is_none()
    }

    /// Without an approval, but only for somebody who proved that they hold
    /// the exact certificate of an active member of the older enrolment, and
    /// never against the owner's word. If somebody who joined here was
    /// revoked, the owner has to say yes.
    /// That works once, whatever happens to the new member later. `shown` is
    /// the leaf that TLS verified.
    pub fn upgrade(&mut self, was: Former, shown: Digest, now: u64, code: u128, cert: Digest, word: Word, doubt: bool) -> (ok: bool)
        requires old(self).wf(),
        ensures
            final(self).wf(), final(self).kept(*old(self)),
            ok == (old(self).movable(was, shown, now, code) && old(self).cleared(word, doubt)),
            ok ==> word != Word::No && (old(self).parted() || doubt ==> word == Word::Yes),
            ok ==> !was.revoked && was.cert == shown && now < was.ends && !old(self).came(was.key)
                && !old(self).known(code)
                && final(self).active(code, cert) && final(self).came_as(was.key, code)
                && final(self).added(*old(self), code),
            !ok ==> *final(self) == *old(self),
    {
        if !self.may_move(was, shown, now, code) || !self.is_free(word, doubt) { return false; }
        self.members.push(Member { code, cert, revoked: false, session: 0, busy: false, former: Some(was.key) });
        proof {
            let last = self.members@.len() - 1;
            assert(self.members@[last].code == code);
            assert(self.members@.drop_last() =~= old(self).members@);
        }
        true
    }

    /// A saved member, read before the listener starts.
    pub fn restore(&mut self, code: u128, cert: Digest, revoked: bool, former: Option<Digest>) -> (ok: bool)
        requires old(self).wf(),
        ensures
            final(self).wf(), final(self).kept(*old(self)),
            ok && !revoked ==> final(self).active(code, cert),
            ok && revoked ==> final(self).revoked(code),
            ok && former.is_some() ==> final(self).came_as(former.unwrap(), code) && !old(self).came(former.unwrap()),
            !ok ==> *final(self) == *old(self),
    {
        if self.members.len() >= MAX_MEMBERS || self.member(code).is_some() || self.candidate(code).is_some() {
            return false;
        }
        if let Some(key) = former {
            if self.successor(key).is_some() { return false; }
        }
        self.members.push(Member { code, cert, revoked, session: 0, busy: false, former });
        proof {
            let last = self.members@.len() - 1;
            assert(self.members@[last].code == code);
        }
        true
    }

    /// A signed request from a stranger. All it can do is wait for the owner.
    /// A key that was ever a member, also a revoked one, can't ask again: that
    /// would replace the member's secret without an approval.
    pub fn offer(&mut self, code: u128, request: Digest, now: u64, ttl: u64) -> (ok: bool)
        requires old(self).wf(),
        ensures
            final(self).wf(), final(self).same_members(*old(self)),
            ok ==> final(self).waits(code, request, now) && !old(self).known(code),
            !ok ==> *final(self) == *old(self),
    {
        if self.member(code).is_some() || self.candidate(code).is_some()
            || self.waiting.len() >= MAX_PENDING || ttl == 0 || ttl > u64::MAX - now
        {
            return false;
        }
        self.waiting.push(Waiting { code, request, expires: now + ttl });
        proof {
            let last = self.waiting@.len() - 1;
            assert(self.waiting@[last].code == code);
        }
        true
    }

    /// The owner said no, the time ran out or the stranger left.
    pub fn withdraw(&mut self, code: u128, request: Digest) -> (found: bool)
        requires old(self).wf(),
        ensures
            final(self).wf(), final(self).kept(*old(self)), final(self).others(*old(self), code),
            final(self).same_members(*old(self)),
            !final(self).waits(code, request, 0),
            !found ==> *final(self) == *old(self),
    {
        let Some(i) = self.candidate(code) else { return false; };
        if !same(self.waiting[i].request, request) { return false; }
        let _ = self.waiting.remove(i);
        true
    }

    /// Checked when the owner approves. `now` is that moment for both calls:
    /// the worker then has a few more seconds to save its files.
    pub fn request(&self, code: u128, now: u64) -> (out: Option<Digest>)
        requires self.wf(),
        ensures
            out.is_some() == self.approvable(code, now),
            out.is_some() ==> self.waits(code, out.unwrap(), now),
    {
        if self.members.len() >= MAX_MEMBERS { return None; }
        match self.candidate(code) {
            Some(i) if now < self.waiting[i].expires => {
                let r = self.waiting[i].request;
                proof { assert(self.waits(code, r, now)); }
                Some(r)
            }
            _ => None,
        }
    }

    /// The way in for everybody new.
    pub fn approve(&mut self, code: u128, cert: Digest, now: u64) -> (ok: bool)
        requires old(self).wf(),
        ensures
            final(self).wf(), final(self).kept(*old(self)),
            ok == old(self).approvable(code, now),
            ok ==> final(self).active(code, cert) && final(self).added(*old(self), code),
            !ok ==> *final(self) == *old(self),
    {
        if self.request(code, now).is_none() { return false; }
        let Some(i) = self.candidate(code) else { proof { assert(false); } return false; };
        let _ = self.waiting.remove(i);
        self.members.push(Member { code, cert, revoked: false, session: 0, busy: false, former: None });
        proof {
            let last = self.members@.len() - 1;
            assert(self.members@[last].code == code);
            assert(self.members@.drop_last() =~= old(self).members@);
        }
        true
    }

    /// One connection per worker. The digest is the leaf that TLS verified.
    pub fn login(&mut self, code: u128, cert: Digest) -> (session: Option<u64>)
        requires old(self).wf(),
        ensures
            final(self).wf(), final(self).kept(*old(self)), final(self).others(*old(self), code),
            session.is_some() ==> old(self).active(code, cert) && final(self).online(code, session.unwrap())
                && (forall|s: u64| !old(self).online(code, s))
                && (forall|c: u128| !old(self).online(c, session.unwrap())),
            session.is_none() ==> *final(self) == *old(self),
    {
        let Some(i) = self.member(code) else { return None; };
        let m = self.members[i];
        if m.revoked || !same(m.cert, cert) || m.session != 0 || self.next == u64::MAX { return None; }
        let session = self.next;
        proof { assert(old(self).active(code, cert)); }
        self.next += 1;
        self.members.set(i, Member { session, busy: false, ..m });
        proof { assert(self.members@[i as int].session == session); }
        Some(session)
    }

    /// A late end of an earlier connection leaves the current one alone.
    pub fn logout(&mut self, code: u128, session: u64) -> (found: bool)
        requires old(self).wf(),
        ensures
            final(self).wf(), final(self).kept(*old(self)), final(self).others(*old(self), code),
            found == old(self).online(code, session),
            !final(self).online(code, session),
            !found ==> *final(self) == *old(self),
    {
        let Some(i) = self.member(code) else { return false; };
        let m = self.members[i];
        if session == 0 || m.session != session { return false; }
        proof { assert(old(self).members@[i as int].session == session); }
        self.members.set(i, Member { session: 0, busy: false, ..m });
        true
    }

    /// Give the link to one local user. The user names the certificate too.
    pub fn claim(&mut self, code: u128, cert: Digest) -> (session: Option<u64>)
        requires old(self).wf(),
        ensures
            final(self).wf(), final(self).kept(*old(self)), final(self).others(*old(self), code),
            session.is_some() ==> old(self).active(code, cert) && old(self).online(code, session.unwrap())
                && !old(self).used(code) && final(self).used(code),
            session.is_none() ==> *final(self) == *old(self),
    {
        let Some(i) = self.member(code) else { return None; };
        let m = self.members[i];
        if m.revoked || !same(m.cert, cert) || m.session == 0 || m.busy { return None; }
        proof {
            assert(old(self).members@[i as int].cert == cert);
        }
        self.members.set(i, Member { busy: true, ..m });
        proof { assert(self.members@[i as int].busy); }
        Some(m.session)
    }

    pub fn free(&mut self, code: u128, session: u64)
        requires old(self).wf(),
        ensures
            final(self).wf(), final(self).kept(*old(self)), final(self).others(*old(self), code),
            old(self).online(code, session) ==> !final(self).used(code),
            !old(self).online(code, session) ==> *final(self) == *old(self),
    {
        let Some(i) = self.member(code) else { return; };
        let m = self.members[i];
        if session == 0 || m.session != session { return; }
        proof { assert(old(self).members@[i as int].session == session); }
        self.members.set(i, Member { busy: false, ..m });
    }

    /// Final. Nothing in this type sets `revoked` back to false.
    pub fn revoke(&mut self, code: u128) -> (found: bool)
        requires old(self).wf(),
        ensures
            final(self).wf(), final(self).kept(*old(self)), final(self).others(*old(self), code),
            found ==> final(self).revoked(code) && (forall|c: Digest| !final(self).active(code, c))
                && (forall|s: u64| !final(self).online(code, s)),
            !found ==> *final(self) == *old(self),
    {
        let Some(i) = self.member(code) else { return false; };
        let m = self.members[i];
        if m.revoked { return false; }
        self.members.set(i, Member { revoked: true, session: 0, busy: false, ..m });
        proof { assert(self.members@[i as int].revoked); }
        true
    }

    /// For display: (online, busy, revoked).
    pub fn state(&self, code: u128) -> (out: Option<(bool, bool, bool)>)
        requires self.wf(),
        ensures out.is_some() ==> out.unwrap().2 == self.revoked(code) && out.unwrap().1 == self.used(code),
    {
        let Some(i) = self.member(code) else { return None; };
        let m = self.members[i];
        proof { assert(self.members@[i as int].code == code); }
        Some((m.session != 0, m.busy, m.revoked))
    }
}

#[derive(Clone, Copy)]
struct Slot { taken: bool, source: u128 }

/// Connections that have not proven who they are. One address can't take all.
pub struct Gate { slots: Vec<Slot>, each: usize }

spec fn hit(s: Slot, source: u128) -> nat {
    if s.taken && s.source == source { 1 } else { 0 }
}

spec fn count(s: Seq<Slot>, source: u128, n: nat) -> nat
    decreases n,
{
    if n == 0 { 0 } else { count(s, source, (n - 1) as nat) + hit(s[n - 1], source) }
}

proof fn change(s: Seq<Slot>, i: int, v: Slot, source: u128, n: nat)
    requires 0 <= i < s.len(), n <= s.len(),
    ensures
        i < n ==> count(s.update(i, v), source, n) + hit(s[i], source) == count(s, source, n) + hit(v, source),
        i >= n ==> count(s.update(i, v), source, n) == count(s, source, n),
    decreases n,
{
    if n > 0 { change(s, i, v, source, (n - 1) as nat); }
}

proof fn none(s: Seq<Slot>, source: u128, n: nat)
    requires n <= s.len(), forall|i:int| 0 <= i < n ==> !(#[trigger] s[i]).taken,
    ensures count(s, source, n) == 0,
    decreases n,
{
    if n > 0 { none(s, source, (n - 1) as nat); }
}

impl Gate {
    pub closed spec fn wf(self) -> bool {
        forall|k: u128| count(self.slots@, k, self.slots@.len()) <= self.each
    }
    pub closed spec fn taken(self, i: int) -> bool {
        0 <= i < self.slots@.len() && self.slots@[i].taken
    }
    pub closed spec fn from(self, source: u128) -> nat {
        count(self.slots@, source, self.slots@.len())
    }
    pub closed spec fn size(self) -> nat { self.slots@.len() }
    pub closed spec fn most(self) -> nat { self.each as nat }

    /// So many places, and so many of them for one address.
    pub fn new(size: usize, each: usize) -> (g: Self)
        ensures g.wf(), g.size() == size, g.most() == each, forall|i:int| !g.taken(i),
    {
        let mut slots: Vec<Slot> = Vec::new();
        while slots.len() < size
            invariant slots@.len() <= size, forall|i:int| 0 <= i < slots@.len() ==> !(#[trigger] slots@[i]).taken,
            decreases size - slots@.len(),
        {
            slots.push(Slot { taken: false, source: 0 });
        }
        proof { assert forall|k: u128| count(slots@, k, slots@.len()) <= each by { none(slots@, k, slots@.len()); } }
        Gate { slots, each }
    }

    pub fn enter(&mut self, source: u128) -> (slot: Option<usize>)
        requires old(self).wf(),
        ensures
            final(self).wf(), final(self).size() == old(self).size(), final(self).most() == old(self).most(),
            slot.is_some() ==> !old(self).taken(slot.unwrap() as int) && final(self).taken(slot.unwrap() as int)
                && old(self).from(source) < old(self).most(),
            slot.is_none() ==> *final(self) == *old(self)
                && (old(self).from(source) >= old(self).most() || forall|i:int| 0 <= i < old(self).size() ==> old(self).taken(i)),
    {
        let mut free: Option<usize> = None;
        let mut i = 0usize;
        let mut n = 0usize;
        while i < self.slots.len()
            invariant
                i <= self.slots@.len(), *self == *old(self), n <= i, n == count(self.slots@, source, i as nat),
                match free {
                    Some(f) => f < i && !self.slots@[f as int].taken,
                    None => forall|j:int| 0 <= j < i ==> (#[trigger] self.slots@[j]).taken,
                },
            decreases self.slots@.len() - i,
        {
            if self.slots[i].taken {
                if self.slots[i].source == source { n += 1; }
            } else if free.is_none() {
                free = Some(i);
            }
            i += 1;
        }
        if n >= self.each { return None; }
        let Some(f) = free else { return None; };
        let v = Slot { taken: true, source };
        proof {
            assert forall|k: u128| count(self.slots@.update(f as int, v), k, self.slots@.len()) <= self.each by {
                change(self.slots@, f as int, v, k, self.slots@.len());
                assert(count(self.slots@, k, self.slots@.len()) <= self.each);
            }
        }
        self.slots.set(f, v);
        Some(f)
    }

    pub fn leave(&mut self, slot: usize)
        requires old(self).wf(),
        ensures
            final(self).wf(), final(self).size() == old(self).size(), final(self).most() == old(self).most(),
            !final(self).taken(slot as int),
            forall|i:int| i != slot ==> final(self).taken(i) == old(self).taken(i),
    {
        if slot >= self.slots.len() { return; }
        let v = Slot { taken: false, source: 0 };
        proof {
            assert forall|k: u128| count(self.slots@.update(slot as int, v), k, self.slots@.len()) <= self.each by {
                change(self.slots@, slot as int, v, k, self.slots@.len());
                assert(count(self.slots@, k, self.slots@.len()) <= self.each);
            }
        }
        self.slots.set(slot, v);
    }
}

/// How often something may happen. Each time costs `cost` ms of credit, and
/// at most `full` ms are saved up.
#[derive(Clone, Copy)]
pub struct Rate { left: u64, at: u64 }

impl Rate {
    pub closed spec fn credit(self, now: u64, full: u64) -> int {
        let since: int = if now > self.at { now - self.at } else { 0 };
        if self.left + since > full { full as int } else { self.left + since }
    }

    pub fn new(now: u64, full: u64) -> (r: Self)
        ensures r.credit(now, full) == full,
    {
        Rate { left: full, at: now }
    }

    /// Time never runs backwards here, so an old `now` gives nothing back.
    pub fn take(&mut self, now: u64, cost: u64, full: u64) -> (ok: bool)
        ensures
            ok == (old(self).credit(now, full) >= cost),
            final(self).credit(now, full) == old(self).credit(now, full) - if ok { cost as int } else { 0 },
    {
        let since = if now > self.at { now - self.at } else { 0 };
        let sum = if self.left >= full || since > full - self.left { full } else { self.left + since };
        if now > self.at { self.at = now; }
        let ok = sum >= cost;
        self.left = if ok { sum - cost } else { sum };
        ok
    }

    pub fn is_full(&self, now: u64, full: u64) -> (ok: bool)
        ensures ok == (self.credit(now, full) == full),
    {
        let since = if now > self.at { now - self.at } else { 0 };
        self.left >= full || since >= full - self.left
    }
}

/// Length field of a control message. Checked before any memory is reserved.
/// `Some(0)` is a sign of life. JSON needs at least two bytes.
pub fn body(length: u32, max: u32) -> (n: Option<usize>)
    ensures
        n.is_some() == (length == 0 || 2 <= length <= max),
        n.is_some() ==> n.unwrap() == length,
{
    if length == 0 || (2 <= length && length <= max) { Some(length as usize) } else { None }
}

/// Wait before the next connection, in ms. Half of it is random, so that
/// workers don't all return at once after the coordinator restarts.
pub fn pause(failures: u32, noise: u32) -> (ms: u64)
    ensures 500 <= ms <= 15000,
{
    let full: u32 = match failures { 0 => 1000, 1 => 2000, 2 => 4000, 3 => 8000, _ => 15000 };
    (full / 2 + noise % (full / 2 + 1)) as u64
}

} // verus!

/// Runs the compiled rules against a plain model with random steps.
#[allow(dead_code)]
pub fn check() {
    let digest = |n: u64| Digest { hi: n as u128, lo: 7 };
    let mut noise = 0x6d6f_656e_6574u64;
    let mut next = |n: u64| {
        noise ^= noise << 13;
        noise ^= noise >> 7;
        noise ^= noise << 17;
        noise % n
    };
    for _ in 0..50 {
        let mut r = Registry::new();
        // Per worker: waiting (request, end), member (certificate, revoked, session, busy).
        let mut waiting = [None::<(u64, u64)>; 24];
        let mut member = [None::<(u64, bool, u64, bool)>; 24];
        let (mut now, mut last) = (0, 0);
        for step in 1..2000u64 {
            now += next(3);
            let w = next(24) as usize;
            let code = w as u128;
            let live = waiting[w].filter(|(_, end)| now < *end);
            match next(8) {
                0 => {
                    let room = waiting.iter().flatten().count() < MAX_PENDING;
                    let ok = r.offer(code, digest(step), now, 40);
                    assert_eq!(ok, room && waiting[w].is_none() && member[w].is_none());
                    if ok {
                        waiting[w] = Some((step, now + 40));
                    }
                }
                1 => {
                    let seen = r.request(code, now);
                    assert_eq!(seen.map(|d| d.hi), live.map(|(q, _)| q as u128));
                    let ok = r.approve(code, digest(step), now);
                    assert_eq!(ok, live.is_some());
                    if ok {
                        waiting[w] = None;
                        member[w] = Some((step, false, 0, false));
                    }
                }
                2 => {
                    let q = waiting[w].map_or(step, |(q, _)| q);
                    assert!(!r.withdraw(code, digest(step)) || q == step);
                    assert_eq!(r.withdraw(code, digest(q)), waiting[w].take().is_some());
                }
                3 => {
                    let cert = member[w].map_or(step, |m| m.0);
                    assert!(r.login(code, digest(step)).is_none() || cert == step);
                    let ok = matches!(member[w], Some((_, false, 0, _)));
                    let got = r.login(code, digest(cert));
                    assert_eq!(got.is_some(), ok);
                    if let (Some(session), Some(m)) = (got, member[w].as_mut()) {
                        assert!(session > last);
                        last = session;
                        (m.2, m.3) = (session, false);
                    }
                }
                4 => {
                    let cert = member[w].map_or(step, |m| m.0);
                    let ok = matches!(member[w], Some((_, false, 1.., false)));
                    assert_eq!(r.claim(code, digest(cert)).is_some(), ok);
                    if ok {
                        member[w].as_mut().unwrap().3 = true;
                    }
                }
                5 => {
                    // An old session's end changes nothing.
                    let session = member[w].map_or(0, |m| m.2);
                    r.free(code, session + 1);
                    r.logout(code, session + 1);
                    if next(2) == 0 {
                        r.free(code, session);
                    } else {
                        r.logout(code, session);
                        if let Some(m) = member[w].as_mut() {
                            m.2 = 0;
                        }
                    }
                    if let Some(m) = member[w].as_mut() {
                        m.3 = false;
                    }
                }
                6 if next(10) == 0 => {
                    assert_eq!(r.revoke(code), member[w].is_some_and(|m| !m.1));
                    if let Some(m) = member[w].as_mut() {
                        (m.1, m.2, m.3) = (true, 0, false);
                    }
                }
                _ => (),
            }
            let model = member[w].map(|(_, revoked, session, busy)| (session > 0, busy, revoked));
            assert_eq!(r.state(code), model);
        }
    }
    for _ in 0..200 {
        // Older members move: key n with certificate n + 100, which ends at 50.
        let mut r = Registry::new();
        let (mut came, mut codes, mut gone) = ([None::<u128>; 6], [false; 12], [false; 6]);
        let mut parted = next(3) == 0;
        if parted {
            assert!(r.restore(99, digest(99), true, None));
        }
        for now in 0..60 {
            let (k, c, shown) = (next(6) as usize, next(12) as u128, next(6) + 100);
            if next(20) == 0 {
                gone[k] = true;
            }
            let old = Former { key: digest(k as u64), cert: digest(k as u64 + 100), revoked: gone[k], ends: 50 };
            let fits = !gone[k] && shown == k as u64 + 100 && now < 50 && came[k].is_none();
            let fits = fits && !codes[c as usize];
            assert_eq!(r.may_move(old, digest(shown), now, c), fits);
            let (word, doubt) = ([Word::Nothing, Word::Yes, Word::No][next(3) as usize], next(4) == 0);
            let free = word == Word::Yes || word == Word::Nothing && !doubt && !parted;
            assert_eq!(r.is_free(word, doubt), free);
            let fits = fits && free;
            let ok = r.upgrade(old, digest(shown), now, c, digest(c as u64), word, doubt);
            assert_eq!(ok, fits);
            if ok {
                (came[k], codes[c as usize]) = (Some(c), true);
                if next(3) == 0 {
                    assert!(r.revoke(c));
                    parted = true;
                }
            }
            assert_eq!(r.successor(digest(k as u64)), came[k]);
        }
        let mut again = Registry::new();
        assert!(again.restore(1, digest(1), true, Some(digest(5))));
        assert!(!again.restore(2, digest(2), false, Some(digest(5))));
        assert!(again.restore(2, digest(2), false, Some(digest(6))) && again.restore(3, digest(3), false, None));
    }
    let mut g = Gate::new(32, 4);
    let mut taken = [None; 32];
    for _ in 0..20_000 {
        let source = next(12) as u128;
        if next(2) == 0 {
            let mine = taken.iter().filter(|t| **t == Some(source)).count();
            let slot = g.enter(source);
            assert_eq!(slot.is_some(), mine < 4 && taken.contains(&None));
            if let Some(i) = slot {
                assert!(taken[i].is_none());
                taken[i] = Some(source);
            }
        } else {
            let i = next(32) as usize;
            if taken[i].take().is_some() {
                g.leave(i);
            }
        }
    }
    // 4 at once, then one each 500 ms. A plain count over time has to agree.
    let (mut r, mut now, mut given) = (Rate::new(7, 2000), 7, 0);
    for _ in 0..20_000 {
        now += next(400);
        given += r.take(now, 500, 2000) as u64;
        assert!(given <= 4 + (now - 7) / 500);
    }
    assert!(given > now / 500 * 9 / 10);
    assert!(!r.is_full(now, 2000) && r.is_full(now + 2000, 2000) && !Rate::new(9, 1).take(9, 2, 1));
    for (n, max, ok) in [(0, 9, true), (1, 9, false), (2, 9, true), (9, 9, true), (10, 9, false), (u32::MAX, 9, false)] {
        assert_eq!(body(n, max).is_some(), ok);
    }
    for failures in 0..10 {
        for noise in [0, 1, 7500, u32::MAX] {
            assert!((500..=15_000).contains(&pause(failures, noise)));
        }
    }
}
