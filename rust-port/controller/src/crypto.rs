//! Keys, certificates, proofs, digests, random numbers and the TLS provider.
//! No other file of this crate names a cryptographic library or an algorithm.
//! The TLS provider and the signatures come from the crate `moenet-tls`. The
//! one exception is `former.rs`, which takes an older enrolment over.
//!
//! Everything that authenticates or encrypts a connection resists a quantum
//! computer: X25519MLKEM768, ML-DSA-65 and AES-256. There is no fallback.
use crate::{rules::Digest, Result};
use base64ct::{Base64, Encoding};
use hmac::{Hmac, KeyInit, Mac};
use moenet_tls::{raw_key, verify};
use rustls::{client::ClientConnection, crypto::CryptoProvider, ServerConnection};
use sha2::{Digest as _, Sha256};
use std::sync::{Arc, OnceLock};
use subtle::ConstantTimeEq;
use time::{Duration, OffsetDateTime};
use x509_parser::{
    extensions::{GeneralName, ParsedExtension},
    parse_x509_certificate,
    prelude::X509Certificate,
};
use zeroize::Zeroizing;

pub const COORDINATOR: &str = "coordinator.moenet.test";
pub const WORKER: &str = "worker.moenet.test";

/// In a certificate for one session of two workers. Its exact bytes count,
/// not this name.
pub const PEER: &str = "peer.moenet.test";

/// Names the algorithms below in every saved identity. Another set gets
/// another name, and its members enrol again.
pub const SUITE: &str = "X25519MLKEM768 ML-DSA-65 AES-256-GCM-SHA384";

/// The TLS provider for the whole controller. To change it, change this file.
pub fn provider() -> Arc<CryptoProvider> {
    static ONE: OnceLock<Arc<CryptoProvider>> = OnceLock::new();
    ONE.get_or_init(|| Arc::new(moenet_tls::provider())).clone()
}

pub fn random<const N: usize>() -> Result<[u8; N]> {
    let mut b = [0; N];
    getrandom::fill(&mut b).map_err(|_| "no system randomness")?;
    Ok(b)
}

pub fn hex(b: &[u8]) -> String {
    use std::fmt::Write;
    // Never moved while it grows, because it may be a secret.
    b.iter().fold(String::with_capacity(2 * b.len()), |mut s, x| {
        let _ = write!(s, "{x:02x}");
        s
    })
}

pub fn sha(b: &[u8]) -> Digest {
    bytes(sha2::Sha256::digest(b).into())
}

fn bytes(b: [u8; 32]) -> Digest {
    let (hi, lo) = b.split_at(16);
    Digest {
        hi: u128::from_be_bytes(hi.try_into().unwrap()),
        lo: u128::from_be_bytes(lo.try_into().unwrap()),
    }
}

pub fn text(d: Digest) -> String {
    format!("{:032x}{:032x}", d.hi, d.lo)
}

pub fn to_base64(b: &[u8]) -> String {
    Base64::encode_string(b)
}

/// Exactly this many bytes.
pub fn from_base64(s: &str, n: usize) -> Result<Vec<u8>> {
    match (s.len() == n.div_ceil(3) * 4).then(|| Base64::decode_vec(s)) {
        Some(Ok(b)) if b.len() == n => Ok(b),
        _ => Err("invalid key or signature".into()),
    }
}

pub const SIGNATURE: usize = moenet_tls::SIGNATURE_LEN;

/// Takes the same time wherever two secrets differ.
pub fn equal_secrets(a: &str, b: &str) -> bool {
    let d = |s: &str| sha2::Sha256::digest(s.as_bytes());
    d(a).as_slice().ct_eq(d(b).as_slice()).into()
}

/// Exactly 64 lowercase hexadecimal characters.
pub fn digest(s: &str) -> Result<Digest> {
    Ok(bytes(moenet_transport::digest(s)?))
}

/// The worker's code is the first half of its public key's digest. 64 bits
/// would be too few against a quantum search for a key with the same code.
pub fn code(spki: &[u8]) -> u128 {
    sha(spki).hi
}

pub fn code_text(code: u128) -> String {
    format!("{code:032x}")
}

pub fn parse_code(s: &str) -> Result<u128> {
    let ok = s.len() == 32 && s.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'));
    if !ok {
        return Err("expected a worker code of 32 digits".into());
    }
    Ok(u128::from_str_radix(s, 16)?)
}

fn armor(label: &str, der: &[u8]) -> Zeroizing<String> {
    let body = Zeroizing::new(Base64::encode_string(der));
    let mut s = Zeroizing::new(String::with_capacity(body.len() * 2 + 128));
    s.push_str(&format!("-----BEGIN {label}-----\n"));
    for line in body.as_bytes().chunks(64) {
        s.push_str(std::str::from_utf8(line).unwrap());
        s.push('\n');
    }
    s.push_str(&format!("-----END {label}-----\n"));
    s
}

/// One PEM block and nothing else. No headers, no second block.
fn dearmor(label: &str, pem: &str) -> Result<Zeroizing<Vec<u8>>> {
    let bad = "expected one PEM block";
    let body = pem
        .trim()
        .strip_prefix(&*format!("-----BEGIN {label}-----"))
        .and_then(|s| s.strip_suffix(&*format!("-----END {label}-----")))
        .ok_or(bad)?;
    if body.len() > 16384 {
        return Err(bad.into());
    }
    let joined: Zeroizing<String> =
        Zeroizing::new(body.chars().filter(|c| !c.is_ascii_whitespace()).collect());
    Ok(Zeroizing::new(Base64::decode_vec(&joined).map_err(|_| bad)?))
}

pub fn cert_der(pem: &str) -> Result<Vec<u8>> {
    Ok(dearmor("CERTIFICATE", pem)?.to_vec())
}

/// The PKCS #8 body of a private key.
pub fn key_der(pem: &str) -> Result<Zeroizing<Vec<u8>>> {
    dearmor("PRIVATE KEY", pem)
}

/// An ML-DSA-65 key. It is kept as its seed and wiped when dropped.
#[derive(Clone, Debug)]
pub struct Key(moenet_tls::Key);

impl Key {
    pub fn new() -> Result<Self> {
        Ok(Self(moenet_tls::Key::new()?))
    }

    pub fn from_pem(pem: &str) -> Result<Self> {
        let key = moenet_tls::Key::from_pkcs8(&key_der(pem)?);
        Ok(Self(key.ok_or("expected an ML-DSA-65 private key")?))
    }

    pub fn pem(&self) -> Zeroizing<String> {
        armor("PRIVATE KEY", &self.0.to_pkcs8()[..])
    }

    pub fn spki(&self) -> Vec<u8> {
        self.0.to_spki()
    }

    pub fn for_tls(&self) -> Arc<moenet_tls::Key> {
        Arc::new(self.0.clone())
    }

    fn sign(&self, context: &[u8], message: &[u8]) -> Result<Vec<u8>> {
        Ok(self.0.sign(context, message)?)
    }
}

/// The raw key from its one accepted encoding.
fn raw(spki: &[u8]) -> Result<&[u8]> {
    raw_key(spki).ok_or_else(|| "expected an ML-DSA-65 public key".into())
}

// What both ends of one TLS connection know and nobody else does (RFC 8446
// 7.5). Each use has its own label.
const REQUEST: &[u8] = b"EXPORTER-moenet-enrol-request/2";
const SECRET: &[u8] = b"EXPORTER-moenet-enrol-secret/2";
const LOGIN: &[u8] = b"EXPORTER-moenet-login/2";
const NEIGHBOURS: &[u8] = b"EXPORTER-moenet-peer/1";

/// Either end of a connection.
pub trait Channel {
    fn export(&self, label: &[u8], context: &[u8]) -> Result<Zeroizing<[u8; 32]>>;
}

macro_rules! channel {
    ($($t:ty)*) => {$(
        impl Channel for $t {
            fn export(&self, label: &[u8], context: &[u8]) -> Result<Zeroizing<[u8; 32]>> {
                Ok(Zeroizing::new(self.export_keying_material([0; 32], label, Some(context))?))
            }
        }
    )*};
}
channel!(ClientConnection ServerConnection);

/// Fixed length, so the two certificates can't run into each other.
fn pair(coordinator: Digest, worker: Digest) -> [u8; 64] {
    let mut b = [0; 64];
    for (to, d) in b.chunks_mut(16).zip([coordinator.hi, coordinator.lo, worker.hi, worker.lo]) {
        to.copy_from_slice(&d.to_be_bytes());
    }
    b
}

fn request_text(c: &impl Channel, coordinator: Digest, request: Digest) -> Result<Vec<u8>> {
    let nobody = Digest { hi: 0, lo: 0 };
    let exporter = c.export(REQUEST, &pair(coordinator, nobody))?;
    Ok([&exporter[..], &pair(request, nobody)[..32]].concat())
}

/// One of two workers that speak to each other directly.
#[derive(Clone, Copy)]
pub struct Side {
    pub code: u128,
    pub cert: Digest,
}

/// The same at both ends only if they mean the same session, workers and
/// certificates on the same connection. `what` separates its uses.
pub fn agreement(
    tls: &tokio_rustls::TlsStream<tokio::net::TcpStream>,
    session: u128,
    own: Side,
    other: Side,
    client: bool,
    what: u8,
) -> Result<Digest> {
    let (c, s) = if client { (own, other) } else { (other, own) };
    let mut text = [0; 113];
    for (to, x) in text.chunks_mut(16).zip([session, c.code, s.code, c.cert.hi, c.cert.lo, s.cert.hi, s.cert.lo]) {
        to.copy_from_slice(&x.to_be_bytes());
    }
    text[112] = what;
    let b = match tls {
        tokio_rustls::TlsStream::Client(t) => t.get_ref().1.export(NEIGHBOURS, &text)?,
        tokio_rustls::TlsStream::Server(t) => t.get_ref().1.export(NEIGHBOURS, &text)?,
    };
    Ok(bytes(*b))
}

const VOUCH: &[u8] = b"moenet-peer/1";

fn vouch_text(session: u128, cert: &[u8]) -> [u8; 48] {
    let d = sha(cert);
    pair(Digest { hi: session, lo: d.hi }, Digest { hi: d.lo, lo: 0 })[..48].try_into().unwrap()
}

/// A worker's lasting key says that this certificate is its own in this
/// session. So a neighbour knows who it is, whoever passed it on.
pub fn vouch(key: &Key, session: u128, cert: &[u8]) -> Result<String> {
    Ok(to_base64(&key.sign(VOUCH, &vouch_text(session, cert))?))
}

/// Returns the digest of the lasting key, which both owners can compare.
pub fn check_vouch(spki: &str, signature: &str, session: u128, cert: &[u8]) -> Result<Digest> {
    let spki = from_base64(spki, 1974)?;
    if verify(raw(&spki)?, VOUCH, &vouch_text(session, cert), &from_base64(signature, SIGNATURE)?) {
        Ok(sha(&spki))
    } else {
        Err("invalid signature".into())
    }
}

const ENROL: &[u8] = b"moenet-enrol/2";

/// A request is worth something only on the connection it was made for.
pub fn sign_request(key: &Key, c: &impl Channel, coordinator: Digest, request: Digest) -> Result<Vec<u8>> {
    key.sign(ENROL, &request_text(c, coordinator, request)?)
}

pub fn check_request(
    spki: &[u8],
    c: &impl Channel,
    coordinator: Digest,
    request: Digest,
    signature: &[u8],
) -> Result<()> {
    if verify(raw(spki)?, ENROL, &request_text(c, coordinator, request)?, signature) {
        Ok(())
    } else {
        Err("invalid signature".into())
    }
}

const MOVE: &[u8] = b"EXPORTER-moenet-upgrade-request/1";
const UPGRADE: &[u8] = b"moenet-upgrade/1";

/// The exporter doesn't cover the client's certificate. So its context names
/// both old certificates.
fn move_text(c: &impl Channel, coordinator: Digest, worker: Digest, request: Digest) -> Result<Vec<u8>> {
    let exporter = c.export(MOVE, &pair(coordinator, worker))?;
    Ok([&exporter[..], &pair(request, request)[..32]].concat())
}

/// The new key asks for the place of an old one, on the connection on which
/// the old one proved itself.
pub fn sign_move(key: &Key, c: &impl Channel, coordinator: Digest, worker: Digest, request: Digest) -> Result<Vec<u8>> {
    key.sign(UPGRADE, &move_text(c, coordinator, worker, request)?)
}

pub fn check_move(
    spki: &[u8],
    c: &impl Channel,
    coordinator: Digest,
    worker: Digest,
    request: Digest,
    signature: &[u8],
) -> Result<()> {
    let good = verify(raw(spki)?, UPGRADE, &move_text(c, coordinator, worker, request)?, signature);
    good.then_some(()).ok_or_else(|| "invalid signature".into())
}

/// The second proof of a member. Both sides take it from the connection on
/// which the owner approved the worker, and it never travels.
#[derive(Clone)]
pub struct Secret(Zeroizing<[u8; 32]>);

/// What a proof says. The texts differ, so none passes for another.
#[derive(Clone, Copy)]
pub enum Says {
    WorkerSaved,
    CoordinatorSaved,
    WorkerLogin,
    CoordinatorLogin,
    /// "You are connected already."
    Connected,
    /// "You were revoked." Proven with the farewell key.
    Revoked,
}

impl Secret {
    pub fn agree(c: &impl Channel, coordinator: Digest, worker: Digest) -> Result<Self> {
        Ok(Self(c.export(SECRET, &pair(coordinator, worker))?))
    }

    /// What the coordinator keeps of a revoked worker's secret. It can only
    /// prove the refusal.
    pub fn farewell(&self) -> Result<Self> {
        let mut mac = Hmac::<Sha256>::new_from_slice(&self.0[..])?;
        mac.update(b"moenet-farewell/2");
        Ok(Self(Zeroizing::new(mac.finalize().into_bytes().into())))
    }

    pub fn text(&self) -> Zeroizing<String> {
        Zeroizing::new(hex(&self.0[..]))
    }

    pub fn from_text(s: &str) -> Result<Self> {
        let d = digest(s).map_err(|_| "damaged secret")?;
        let mut b = Zeroizing::new([0; 32]);
        b.copy_from_slice(&pair(d, d)[..32]);
        Ok(Self(b))
    }

    fn mac(&self, c: &impl Channel, says: Says, coordinator: Digest, worker: Digest) -> Result<Hmac<Sha256>> {
        let mut mac = Hmac::<Sha256>::new_from_slice(&self.0[..])?;
        mac.update(match says {
            Says::WorkerSaved => b"moenet-enrol/2 worker",
            Says::CoordinatorSaved => b"moenet-enrol/2 coordinator",
            Says::WorkerLogin => b"moenet-login/2 worker",
            Says::CoordinatorLogin => b"moenet-login/2 coordinator",
            Says::Connected => b"moenet-login/2 connected",
            Says::Revoked => b"moenet-login/2 revoked",
        });
        mac.update(&c.export(LOGIN, &pair(coordinator, worker))?[..]);
        Ok(mac)
    }

    pub fn prove(&self, c: &impl Channel, says: Says, coordinator: Digest, worker: Digest) -> Result<String> {
        let mac = self.mac(c, says, coordinator, worker)?;
        Ok(hex(&mac.finalize().into_bytes()))
    }

    /// In constant time.
    pub fn check(&self, c: &impl Channel, says: Says, coordinator: Digest, worker: Digest, proof: &str) -> Result<()> {
        let d = digest(proof).map_err(|_| "wrong proof")?;
        let mac = self.mac(c, says, coordinator, worker)?;
        mac.verify_slice(&pair(d, d)[..32]).map_err(|_| "wrong proof".into())
    }
}

// DER with definite lengths, for the two fixed certificate profiles below.
fn tlv(tag: u8, parts: &[&[u8]]) -> Vec<u8> {
    let n: usize = parts.iter().map(|p| p.len()).sum();
    let mut out = vec![tag];
    match n {
        0..=127 => out.push(n as u8),
        128..=255 => out.extend([0x81, n as u8]),
        _ => {
            let n = u16::try_from(n).expect("small certificate");
            out.push(0x82);
            out.extend(n.to_be_bytes());
        }
    }
    parts.iter().for_each(|p| out.extend_from_slice(p));
    out
}

const SEQ: u8 = 0x30;
const OCTETS: u8 = 4;
const OID: u8 = 6;
const TRUE: [u8; 3] = [1, 1, 255];
const ML_DSA_65: [u8; 9] = [0x60, 0x86, 0x48, 1, 0x65, 3, 4, 3, 18];

fn name(cn: &str) -> Vec<u8> {
    let cn = tlv(SEQ, &[&tlv(OID, &[&[0x55, 4, 3]]), &tlv(0x0c, &[cn.as_bytes()])]);
    tlv(SEQ, &[&tlv(0x31, &[&cn])])
}

fn moment(t: OffsetDateTime) -> Vec<u8> {
    let rest = format!(
        "{:02}{:02}{:02}{:02}{:02}Z",
        t.month() as u8,
        t.day(),
        t.hour(),
        t.minute(),
        t.second()
    );
    // X.509 wants two digits for the year until 2049.
    if t.year() < 2050 {
        tlv(0x17, &[format!("{:02}", t.year() % 100).as_bytes(), rest.as_bytes()])
    } else {
        tlv(0x18, &[format!("{:04}", t.year()).as_bytes(), rest.as_bytes()])
    }
}

fn extension(id: u8, critical: bool, value: &[u8]) -> Vec<u8> {
    let oid = tlv(OID, &[&[0x55, 0x1d, id]]);
    let flag: &[u8] = if critical { &TRUE } else { &[] };
    tlv(SEQ, &[&oid, flag, &tlv(OCTETS, &[value])])
}

fn key_id(spki: &[u8]) -> [u8; 20] {
    sha2::Sha256::digest(spki)[..20].try_into().unwrap()
}

fn certificate(
    signer: &Key,
    issuer: &[u8],
    subject: &str,
    spki: &[u8],
    life: Duration,
    extensions: &[Vec<u8>],
) -> Result<Vec<u8>> {
    let now = OffsetDateTime::now_utc();
    let end = now + life;
    // One hour back, because clocks in two homes differ a little.
    let life = tlv(SEQ, &[&moment(now.min(end) - Duration::HOUR), &moment(end)]);
    let mut serial = random::<16>()?;
    serial[0] = serial[0] & 0x3f | 0x40; // positive and always 16 bytes
    let algorithm = tlv(SEQ, &[&tlv(OID, &[&ML_DSA_65])]);
    let list: Vec<&[u8]> = extensions.iter().map(Vec::as_slice).collect();
    let body = tlv(
        SEQ,
        &[
            &[0xa0, 3, 2, 1, 2], // version 3
            &tlv(2, &[&serial]),
            &algorithm,
            issuer,
            &life,
            &name(subject),
            spki,
            &tlv(0xa3, &[&tlv(SEQ, &list)]),
        ],
    );
    let signature = signer.sign(&[], &body)?;
    Ok(tlv(SEQ, &[&body, &algorithm, &tlv(3, &[&[0], &signature])]))
}

/// Signed by itself, for one session. Nobody checks anything but its bytes
/// and that the other side holds the key.
pub fn for_session(key: &Key) -> Result<Vec<u8>> {
    let spki = key.spki();
    let extensions = [
        extension(15, true, &[3, 2, 7, 0x80]), // digital signature
        extension(17, false, &tlv(SEQ, &[&tlv(0x82, &[PEER.as_bytes()])])),
    ];
    certificate(key, &name(PEER), PEER, &spki, Duration::days(2), &extensions)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    Coordinator,
    Worker,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::Coordinator => COORDINATOR,
            Role::Worker => WORKER,
        }
    }
}

/// The coordinator's private authority.
pub struct Authority {
    pub key: Key,
    pub ca: String,
    issuer: Vec<u8>,
    key_id: Vec<u8>,
}

impl Authority {
    pub fn create() -> Result<Self> {
        Self::certify(Key::new()?)
    }

    /// A new certificate for the same key. Older leaves stay valid. It lasts
    /// longer than they do, and protects nothing: the key is what counts.
    pub fn certify(key: Key) -> Result<Self> {
        let spki = key.spki();
        let cn = "ca.moenet.test";
        let extensions = [
            extension(19, true, &tlv(SEQ, &[&TRUE, &[2, 1, 0]])), // CA, no further CAs
            extension(15, true, &[3, 2, 2, 4]),                   // signs certificates only
            extension(14, false, &tlv(OCTETS, &[&key_id(&spki)])),
        ];
        let der = certificate(&key, &name(cn), cn, &spki, Duration::days(400), &extensions)?;
        Self::load(key, armor("CERTIFICATE", &der).to_string())
    }

    pub fn load(key: Key, ca: String) -> Result<Self> {
        let der = cert_der(&ca)?;
        let cert = parse(&der)?;
        if cert.public_key().raw != key.spki() || !cert.is_ca() {
            return Err("the authority's key and certificate don't belong together".into());
        }
        signed_by(&der, &der)?;
        let key_id = cert
            .extensions()
            .iter()
            .find_map(|e| match e.parsed_extension() {
                ParsedExtension::SubjectKeyIdentifier(id) => Some(id.0.to_vec()),
                _ => None,
            })
            .ok_or("authority without a key identifier")?;
        let issuer = cert.subject().as_raw().to_vec();
        Ok(Self { key, ca, issuer, key_id })
    }

    pub fn key_pem(&self) -> Zeroizing<String> {
        self.key.pem()
    }

    /// The other side supplies only its public key, never names or rights.
    pub fn issue(&self, role: Role, spki: &[u8]) -> Result<String> {
        self.issue_for(Duration::days(30), role, spki)
    }

    pub fn issue_for(&self, life: Duration, role: Role, spki: &[u8]) -> Result<String> {
        raw(spki)?;
        let usage = match role {
            Role::Coordinator => 1,
            Role::Worker => 2,
        };
        let extensions = [
            extension(19, true, &tlv(SEQ, &[])),
            extension(15, true, &[3, 2, 7, 0x80]), // digital signature
            extension(
                37,
                false,
                &tlv(SEQ, &[&tlv(OID, &[&[0x2b, 6, 1, 5, 5, 7, 3, usage]])]),
            ),
            extension(17, false, &tlv(SEQ, &[&tlv(0x82, &[role.name().as_bytes()])])),
            extension(14, false, &tlv(OCTETS, &[&key_id(spki)])),
            extension(35, false, &tlv(SEQ, &[&tlv(0x80, &[&self.key_id])])),
        ];
        let der = certificate(&self.key, &self.issuer, role.name(), spki, life, &extensions)?;
        Ok(armor("CERTIFICATE", &der).to_string())
    }
}

pub fn parse(der: &[u8]) -> Result<X509Certificate<'_>> {
    match parse_x509_certificate(der) {
        Ok(([], cert)) => Ok(cert),
        _ => Err("invalid certificate".into()),
    }
}

/// Exactly this one name. No wildcard and no common name.
pub fn has_role(der: &[u8], role: Role) -> Result<()> {
    has_name(der, role.name())
}

pub fn has_name(der: &[u8], name: &str) -> Result<()> {
    let cert = parse(der)?;
    let names = cert.subject_alternative_name()?.ok_or("certificate without a name")?;
    match names.value.general_names.as_slice() {
        [GeneralName::DNSName(n)] if *n == name => Ok(()),
        _ => Err("certificate for another role".into()),
    }
}

/// Who somebody is: the digest of their public key. Certificates come and go.
pub fn identity(der: &[u8]) -> Result<Digest> {
    Ok(sha(&spki_of(der)?))
}

/// Did this authority really sign it?
pub fn signed_by(der: &[u8], ca: &[u8]) -> Result<()> {
    let (cert, ca) = (parse(der)?, parse(ca)?);
    let good = ca.is_ca()
        && cert.issuer().as_raw() == ca.subject().as_raw()
        && cert.signature_algorithm.algorithm.as_bytes() == ML_DSA_65
        && verify(raw(ca.public_key().raw)?, &[], cert.tbs_certificate.as_ref(), &cert.signature_value.data);
    good.then_some(()).ok_or_else(|| "a certificate isn't signed by its authority".into())
}

/// Time for a new one: in its second half, or the clock was wrong before.
pub fn old(der: &[u8], days: i64) -> Result<bool> {
    Ok(in_force(der).is_err() || days_left(der)? <= days)
}

pub fn in_force(der: &[u8]) -> Result<()> {
    if parse(der)?.validity().is_valid() {
        Ok(())
    } else {
        Err("a certificate has expired or isn't valid yet. Check the clocks of both computers".into())
    }
}

/// In seconds since 1970.
pub fn end(der: &[u8]) -> Result<u64> {
    Ok(parse(der)?.validity().not_after.timestamp().try_into()?)
}

/// Today, in UTC, and now in seconds since 1970.
pub fn today() -> (String, u64) {
    let now = OffsetDateTime::now_utc();
    (now.date().to_string(), now.unix_timestamp().try_into().unwrap_or(u64::MAX))
}

pub fn days_left(der: &[u8]) -> Result<i64> {
    let end = end(der)? as i64;
    Ok((end - OffsetDateTime::now_utc().unix_timestamp()).div_euclid(86400))
}

pub fn spki_of(der: &[u8]) -> Result<Vec<u8>> {
    Ok(parse(der)?.public_key().raw.to_vec())
}

#[cfg(test)]
#[path = "crypto_tests.rs"]
mod tests;
