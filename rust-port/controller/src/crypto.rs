//! Keys, certificates, proofs, digests, random numbers and the TLS provider.
//! No other file of this crate names a cryptographic library or an algorithm.
//!
//! Everything that authenticates or encrypts a connection resists a quantum
//! computer: X25519MLKEM768, ML-DSA-65 and AES-256. There is no fallback.
use crate::{rules::Digest, Result};
use base64ct::{Base64, Encoding};
use hmac::{Hmac, Mac};
use ml_dsa::{MlDsa65, Signature, SigningKey, VerifyingKey};
use rustls::{
    client::ClientConnection,
    crypto::{CryptoProvider, WebPkiSupportedAlgorithms},
    pki_types::{alg_id, AlgorithmIdentifier, InvalidSignature, SignatureVerificationAlgorithm},
    sign::{Signer, SigningKey as TlsKey},
    CipherSuite, Error, NamedGroup, ServerConnection, SignatureAlgorithm, SignatureScheme,
};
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

/// Names the algorithms below in every saved identity. Another set gets
/// another name, and its members enrol again.
pub const SUITE: &str = "X25519MLKEM768 ML-DSA-65 AES-256-GCM-SHA384";

/// The TLS provider for the whole controller. To change it, change this file.
pub fn provider() -> Arc<CryptoProvider> {
    static ONE: OnceLock<Arc<CryptoProvider>> = OnceLock::new();
    ONE.get_or_init(|| {
        let mut p = rustls_pure::provider();
        p.cipher_suites
            .retain(|s| s.suite() == CipherSuite::TLS13_AES_256_GCM_SHA384);
        // Only the hybrid, never one of its parts or a plain curve.
        p.kx_groups.retain(|g| g.name() == NamedGroup::X25519MLKEM768);
        p.signature_verification_algorithms = WebPkiSupportedAlgorithms {
            all: &[&MlDsa],
            mapping: &[(SignatureScheme::ML_DSA_65, &[&MlDsa])],
        };
        Arc::new(p)
    })
    .clone()
}

/// ML-DSA-65 (FIPS 204) for certificates and TLS 1.3 handshakes.
#[derive(Debug)]
struct MlDsa;

impl SignatureVerificationAlgorithm for MlDsa {
    fn verify_signature(
        &self,
        key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> std::result::Result<(), InvalidSignature> {
        if verify(key, &[], message, signature) {
            Ok(())
        } else {
            Err(InvalidSignature)
        }
    }
    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ML_DSA_65
    }
    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ML_DSA_65
    }
}

/// Every key and signature has one length and one encoding.
fn verify(key: &[u8], context: &[u8], message: &[u8], signature: &[u8]) -> bool {
    let (Ok(key), Ok(signature)) = (key.try_into(), Signature::<MlDsa65>::try_from(signature)) else {
        return false;
    };
    VerifyingKey::<MlDsa65>::decode(key).verify_with_context(message, context, &signature)
}

pub fn random<const N: usize>() -> Result<[u8; N]> {
    let mut b = [0; N];
    getrandom::fill(&mut b).map_err(|_| "no system randomness")?;
    Ok(b)
}

pub fn hex(b: &[u8]) -> String {
    use std::fmt::Write;
    b.iter().fold(String::new(), |mut s, x| {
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

pub const SIGNATURE: usize = 3309;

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

// SubjectPublicKeyInfo and the seed form of PKCS #8 (RFC 9881), without the
// key itself. OpenSSL 3.5 reads and writes the same.
const SPKI: &str = "308207b2300b0609608648016503040312038207a100";
const PKCS8: &str = "3034020100300b06096086480165030403120422 8020";

fn prefix(hex: &str) -> Vec<u8> {
    let digits: Vec<u8> = hex.bytes().filter(|c| *c != b' ').collect();
    let value = |c: u8| (c as char).to_digit(16).unwrap() as u8;
    digits.chunks(2).map(|c| value(c[0]) << 4 | value(c[1])).collect()
}

/// An ML-DSA-65 key. It is kept as its seed and wiped when dropped.
#[derive(Clone)]
pub struct Key(Arc<SigningKey<MlDsa65>>);

impl Key {
    fn from_seed(seed: &[u8; 32]) -> Self {
        Self(Arc::new(SigningKey::from_seed(seed.into())))
    }

    pub fn new() -> Result<Self> {
        Ok(Self::from_seed(&Zeroizing::new(random::<32>()?)))
    }

    pub fn from_pem(pem: &str) -> Result<Self> {
        let bad = "expected an ML-DSA-65 private key";
        let der = dearmor("PRIVATE KEY", pem)?;
        let seed = der.strip_prefix(&prefix(PKCS8)[..]).ok_or(bad)?;
        Ok(Self::from_seed(seed.try_into().map_err(|_| bad)?))
    }

    pub fn pem(&self) -> Zeroizing<String> {
        let mut der = Zeroizing::new(Vec::with_capacity(64));
        der.extend(prefix(PKCS8));
        der.extend_from_slice(self.0.as_seed());
        armor("PRIVATE KEY", &der)
    }

    pub fn spki(&self) -> Vec<u8> {
        let mut der = prefix(SPKI);
        der.extend_from_slice(&self.0.expanded_key().verifying_key().encode());
        der
    }

    /// Hedged: a fault or a weak generator alone doesn't reveal the key.
    fn sign(&self, context: &[u8], message: &[u8]) -> Result<Vec<u8>> {
        let length = u8::try_from(context.len())?;
        let noise = Zeroizing::new(random::<32>()?);
        let parts: [&[u8]; 3] = [&[0, length], context, message];
        let signature = self.0.expanded_key().sign_internal(&parts, (&*noise).into());
        Ok(signature.encode().to_vec())
    }
}

impl std::fmt::Debug for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("Key")
    }
}

impl TlsKey for Key {
    fn choose_scheme(&self, offered: &[SignatureScheme]) -> Option<Box<dyn Signer>> {
        offered
            .contains(&SignatureScheme::ML_DSA_65)
            .then(|| Box::new(self.clone()) as Box<dyn Signer>)
    }
    /// Used by TLS 1.2 only.
    fn algorithm(&self) -> SignatureAlgorithm {
        SignatureAlgorithm::Unknown(0)
    }
}

impl Signer for Key {
    fn sign(&self, message: &[u8]) -> std::result::Result<Vec<u8>, Error> {
        Key::sign(self, &[], message).map_err(|_| Error::General("signing failed".into()))
    }
    fn scheme(&self) -> SignatureScheme {
        SignatureScheme::ML_DSA_65
    }
}

/// The raw key from its one accepted encoding.
fn raw(spki: &[u8]) -> Result<&[u8]> {
    match spki.strip_prefix(&prefix(SPKI)[..]) {
        Some(k) if k.len() == 1952 => Ok(k),
        _ => Err("expected an ML-DSA-65 public key".into()),
    }
}

// What both ends of one TLS connection know and nobody else does (RFC 8446
// 7.5). Each use has its own label.
const REQUEST: &[u8] = b"EXPORTER-moenet-enrol-request/2";
const SECRET: &[u8] = b"EXPORTER-moenet-enrol-secret/2";
const LOGIN: &[u8] = b"EXPORTER-moenet-login/2";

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
}

impl Secret {
    pub fn agree(c: &impl Channel, coordinator: Digest, worker: Digest) -> Result<Self> {
        Ok(Self(c.export(SECRET, &pair(coordinator, worker))?))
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
    days: i64,
    extensions: &[Vec<u8>],
) -> Result<Vec<u8>> {
    let now = OffsetDateTime::now_utc();
    // One hour back, because clocks in two homes differ a little.
    let life = tlv(
        SEQ,
        &[&moment(now - Duration::HOUR), &moment(now + Duration::days(days))],
    );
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
    key: Key,
    pub ca: String,
    issuer: Vec<u8>,
    key_id: Vec<u8>,
}

impl Authority {
    pub fn create() -> Result<Self> {
        let key = Key::new()?;
        let spki = key.spki();
        let cn = "ca.moenet.test";
        let extensions = [
            extension(19, true, &tlv(SEQ, &[&TRUE, &[2, 1, 0]])), // CA, no further CAs
            extension(15, true, &[3, 2, 2, 4]),                   // signs certificates only
            extension(14, false, &tlv(OCTETS, &[&key_id(&spki)])),
        ];
        let der = certificate(&key, &name(cn), cn, &spki, 31, &extensions)?;
        Self::load(key, armor("CERTIFICATE", &der).to_string())
    }

    pub fn load(key: Key, ca: String) -> Result<Self> {
        let der = cert_der(&ca)?;
        let cert = parse(&der)?;
        if cert.public_key().raw != key.spki() || !cert.is_ca() {
            return Err("the authority's key and certificate don't belong together".into());
        }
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
        let der = certificate(&self.key, &self.issuer, role.name(), spki, 30, &extensions)?;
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
    let cert = parse(der)?;
    let names = cert.subject_alternative_name()?.ok_or("certificate without a name")?;
    match names.value.general_names.as_slice() {
        [GeneralName::DNSName(n)] if *n == role.name() => Ok(()),
        _ => Err("certificate for another role".into()),
    }
}

pub fn in_force(der: &[u8]) -> Result<()> {
    if parse(der)?.validity().is_valid() {
        Ok(())
    } else {
        Err("certificate expired or not valid yet. Check the clock".into())
    }
}

pub fn days_left(der: &[u8]) -> Result<i64> {
    let end = parse(der)?.validity().not_after.timestamp();
    Ok((end - OffsetDateTime::now_utc().unix_timestamp()).div_euclid(86400))
}

pub fn spki_of(der: &[u8]) -> Result<Vec<u8>> {
    Ok(parse(der)?.public_key().raw.to_vec())
}

#[cfg(test)]
#[path = "crypto_tests.rs"]
mod tests;
