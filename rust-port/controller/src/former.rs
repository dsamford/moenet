//! Takes members of an older moenet enrolment over, without a new approval.
//! Everything that knows the older one is in this file.
//!
//! The older program keeps its files beside ours, in the same private folder:
//! P-256 keys, certificates for 30 days, and on each side the digest of the
//! other side's certificate. They are only read here. So that program still
//! works afterwards, and what its owner revokes there also counts here.
//!
//! The old keys prove who somebody is ONCE, on a connection with a protocol
//! of its own, which can do nothing but hand over a new identity. Its key
//! exchange and records are the same as everywhere else.
use crate::{
    crypto::{self, Key, Says, Secret},
    platform,
    rules::{Digest, Former},
    state::{self, Credentials, Enrolment},
    tls,
    wire::{get, put, Address, Enrol, Move, NoMove, Request, Saved, MEMBER, STEP, STRANGER, UPGRADE},
    Final, Result,
};
use moenet_tls::former::{self as old, FormerKey};
use rustls::{
    client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
    crypto::verify_tls13_signature,
    pki_types::{CertificateDer, ServerName, UnixTime},
    server::{
        danger::{ClientCertVerified, ClientCertVerifier},
        NoServerSessionStorage,
    },
    sign::{CertifiedKey, SingleCertAndKey},
    version::TLS13,
    ClientConfig, DigitallySignedStruct, DistinguishedName, Error, ServerConfig, SignatureScheme,
};
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::time::timeout;

const COORDINATOR: &str = "coordinator.moenet.test";
const WORKER: &str = "linux.moenet.test";

/// SubjectPublicKeyInfo of a P-256 key, up to the uncompressed point.
const SPKI: [u8; 26] = [
    0x30, 0x59, 0x30, 0x13, 6, 7, 0x2a, 0x86, 0x48, 0xce, 0x3d, 2, 1, 6, 8, 0x2a, 0x86, 0x48, 0xce, 0x3d, 3, 1, 7, 3,
    0x42, 0,
];

/// One side's own old key and certificate.
struct Own {
    key: FormerKey,
    cert: Vec<u8>,
}

impl Own {
    fn read(dir: &Path, name: &str, role: &str) -> Result<Self> {
        platform::private_dir(dir)?;
        let pem = state::read(&dir.join(format!("{name}.key")))?;
        let key = FormerKey::from_pkcs8(&crypto::key_der(&pem)?).ok_or("damaged key")?;
        let cert = crypto::cert_der(&state::read(&dir.join(format!("{name}.crt")))?)?;
        if crypto::spki_of(&cert)? != [&SPKI[..], &key.public()].concat() {
            return Err("key and certificate don't belong together".into());
        }
        crypto::has_name(&cert, role)?;
        crypto::in_force(&cert)?;
        Ok(Self { key, cert })
    }

    fn for_tls(&self) -> Arc<SingleCertAndKey> {
        let chain = vec![CertificateDer::from(self.cert.clone())];
        Arc::new(CertifiedKey::new(chain, Arc::new(self.key.clone())).into())
    }
}

/// The digest and the code of an old public key.
fn who(public_key: &str) -> Result<(Digest, String)> {
    let spki = crypto::from_base64(public_key, 91)?;
    if !spki.starts_with(&SPKI) {
        return Err("expected a P-256 key".into());
    }
    let key = crypto::sha(&spki);
    Ok((key, crypto::text(key)[..16].into()))
}

// The older program's files may have more fields than these.

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct OldRequest {
    public_key: String,
    #[serde(default)]
    hostname: String,
    linux_devices: Vec<String>,
}

// ---------------------------------------------------------------- coordinator

#[derive(Deserialize)]
struct OldRecord {
    request: OldRequest,
    #[serde(default)]
    response: Value,
    #[serde(default)]
    revoked: bool,
}

/// One of the older coordinator's workers, as its record says now.
pub struct Member {
    pub rules: Former,
    /// 16 digits.
    pub code: String,
    pub name: String,
    pub devices: Vec<String>,
}

/// 16 digits, unlike a code of this program.
pub fn is_code(code: &str) -> bool {
    code.len() == 16 && code.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// None if there is no such record (any more).
pub fn member(state: &Path, code: &str) -> Result<Option<Member>> {
    let path = state.join("workers").join(format!("{code}.json"));
    if !path.try_exists()? {
        return Ok(None);
    }
    let r: OldRecord = state::load(&path)?;
    let wrong = || format!("{} isn't this worker's record", path.display());
    let (key, own) = who(&r.request.public_key).map_err(|_| wrong())?;
    if own != code {
        return Err(wrong().into());
    }
    let (mut cert, mut ends) = (Digest { hi: 0, lo: 0 }, 0);
    if !r.revoked {
        let der = crypto::cert_der(r.response["linux"].as_str().unwrap_or_default()).map_err(|_| wrong())?;
        if who(&crypto::to_base64(&crypto::spki_of(&der)?)).map_err(|_| wrong())?.1 != own {
            return Err(wrong().into());
        }
        crypto::has_name(&der, WORKER)?;
        (cert, ends) = (crypto::sha(&der), crypto::end(&der)?);
    }
    let rules = Former { key, cert, revoked: r.revoked, ends };
    Ok(Some(Member { rules, code: own, name: r.request.hostname, devices: r.request.linux_devices }))
}

/// The older coordinator's identity, and who may come.
pub struct Coordinator {
    own: Own,
    /// The digest of its certificate, which its workers pinned.
    pub pin: Digest,
    pub ends: u64,
    state: PathBuf,
    /// From a certificate's digest to the worker's code.
    codes: HashMap<[u128; 2], String>,
}

impl Coordinator {
    /// None if there never was an older coordinator in this folder.
    pub fn open(state: &Path) -> Result<Option<Self>> {
        let dir = state.join("authority");
        if !dir.try_exists()? {
            return Ok(None);
        }
        let own = Own::read(&dir, "coordinator", COORDINATOR)?;
        let (pin, ends) = (crypto::sha(&own.cert), crypto::end(&own.cert)?);
        let mut codes = HashMap::new();
        let workers = state.join("workers");
        if workers.try_exists()? {
            platform::private_dir(&workers)?;
            for entry in std::fs::read_dir(&workers)? {
                let name = entry?.file_name();
                let Some(code) = name.to_str().and_then(|n| n.strip_suffix(".json")) else { continue };
                if !is_code(code) {
                    continue;
                }
                match member(state, code) {
                    Ok(Some(m)) if !m.rules.revoked => drop(codes.insert([m.rules.cert.hi, m.rules.cert.lo], m.code)),
                    Ok(_) => (),
                    // One damaged record doesn't keep the others out.
                    Err(e) => eprintln!("moenet_warning,the older enrolment: {e}"),
                }
            }
        }
        Ok(Some(Self { own, pin, ends, state: state.into(), codes }))
    }

    /// The worker that holds this certificate, from its file as it is now.
    pub fn holder(&self, cert: Digest) -> Result<Option<Member>> {
        match self.codes.get(&[cert.hi, cert.lo]) {
            Some(code) => member(&self.state, code),
            None => Ok(None),
        }
    }

    /// With an error for each record that can't be read right now.
    pub fn members(&self) -> impl Iterator<Item = Result<Member>> + '_ {
        self.codes.values().filter_map(|code| member(&self.state, code).transpose())
    }

    pub fn tls(&self) -> Result<Arc<ServerConfig>> {
        let allowed = Certificates(self.codes.keys().copied().collect());
        let mut cfg = ServerConfig::builder_with_provider(Arc::new(old::provider()))
            .with_protocol_versions(&[&TLS13])?
            .with_client_cert_verifier(Arc::new(allowed))
            .with_cert_resolver(self.own.for_tls());
        cfg.alpn_protocols = vec![UPGRADE.to_vec()];
        cfg.send_tls13_tickets = 0;
        cfg.session_storage = Arc::new(NoServerSessionStorage {});
        Ok(Arc::new(cfg))
    }
}

/// Exactly these certificates, by their SHA-256. This check comes before
/// anything in a certificate is read.
#[derive(Debug)]
struct Certificates(Vec<[u128; 2]>);

impl Certificates {
    fn check(&self, leaf: &[u8], chain: &[CertificateDer<'_>]) -> std::result::Result<(), Error> {
        let d = crypto::sha(leaf);
        if !chain.is_empty() || !self.0.contains(&[d.hi, d.lo]) {
            return Err(Error::General("another certificate than the older enrolment's".into()));
        }
        crypto::in_force(leaf).map_err(|e| Error::General(e.to_string()))
    }
}

/// For TLS 1.3 with P-256 only. Both sides check signatures the same way.
macro_rules! signatures {
    () => {
        fn verify_tls12_signature(
            &self,
            _: &[u8],
            _: &CertificateDer<'_>,
            _: &DigitallySignedStruct,
        ) -> std::result::Result<HandshakeSignatureValid, Error> {
            Err(Error::General("TLS 1.3 only".into()))
        }

        fn verify_tls13_signature(
            &self,
            message: &[u8],
            cert: &CertificateDer<'_>,
            signed: &DigitallySignedStruct,
        ) -> std::result::Result<HandshakeSignatureValid, Error> {
            verify_tls13_signature(message, cert, signed, &old::provider().signature_verification_algorithms)
        }

        fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
            old::provider().signature_verification_algorithms.supported_schemes()
        }
    };
}

impl ClientCertVerifier for Certificates {
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        leaf: &CertificateDer<'_>,
        chain: &[CertificateDer<'_>],
        _: UnixTime,
    ) -> std::result::Result<ClientCertVerified, Error> {
        self.check(leaf, chain).map(|()| ClientCertVerified::assertion())
    }

    signatures!();
}

impl ServerCertVerifier for Certificates {
    fn verify_server_cert(
        &self,
        leaf: &CertificateDer<'_>,
        chain: &[CertificateDer<'_>],
        _: &ServerName<'_>,
        _: &[u8],
        _: UnixTime,
    ) -> std::result::Result<ServerCertVerified, Error> {
        self.check(leaf, chain)?;
        crypto::has_name(leaf, COORDINATOR).map_err(|e| Error::General(e.to_string()))?;
        Ok(ServerCertVerified::assertion())
    }

    signatures!();
}

// --------------------------------------------------------------------- worker

#[derive(Deserialize)]
struct OldEnrolment {
    host: String,
    port: u16,
    pin: String,
    request: OldRequest,
}

/// The older enrolment of this computer as a worker.
pub struct Worker {
    own: Own,
    pub server: Address,
    pin: Digest,
    code: String,
    name: String,
    devices: Vec<String>,
}

impl Worker {
    /// None if there is no complete one in this folder.
    pub fn open(state: &Path) -> Result<Option<Self>> {
        let (dir, file) = (state.join("worker-tls"), state.join("enrollment.json"));
        if !file.try_exists()? || !dir.join("linux.crt").try_exists()? {
            return Ok(None);
        }
        Self::read(&dir, &file).map(Some).map_err(|e| {
            format!("cannot take this worker's older enrolment over: {e}. Enrol it with `join` and a new --state folder").into()
        })
    }

    fn read(dir: &Path, file: &Path) -> Result<Self> {
        let e: OldEnrolment = state::load(file)?;
        let own = Own::read(dir, "linux", WORKER)?;
        let (_, code) = who(&e.request.public_key)?;
        if who(&crypto::to_base64(&crypto::spki_of(&own.cert)?))?.1 != code {
            return Err("request and certificate don't belong together".into());
        }
        let server = Address { host: e.host, port: e.port };
        server.check()?;
        let (name, devices) = (e.request.hostname, e.request.linux_devices);
        Ok(Self { own, server, pin: crypto::digest(&e.pin)?, code, name, devices })
    }

    fn tls(&self) -> Result<Arc<ClientConfig>> {
        let pinned = Certificates(vec![[self.pin.hi, self.pin.lo]]);
        let mut cfg = ClientConfig::builder_with_provider(Arc::new(old::provider()))
            .with_protocol_versions(&[&TLS13])?
            .dangerous() // rustls's name for a verifier of one's own
            .with_custom_certificate_verifier(Arc::new(pinned))
            .with_client_cert_resolver(self.own.for_tls());
        cfg.alpn_protocols = vec![UPGRADE.to_vec()];
        cfg.resumption = rustls::client::Resumption::disabled();
        Ok(Arc::new(cfg))
    }

    /// Gets a new identity for `key` and saves it. After a crash or a lost
    /// connection at any point, the same call with the same key goes on.
    pub async fn upgrade(&self, state: &Path, key: Key) -> Result<()> {
        let request = Request::new(&key.spki(), &self.name, &self.devices)?;
        let mut tls = tls::dial(&self.server, self.tls()?).await.map_err(|e| {
            if e.to_string() != tls::VERSION {
                return e;
            }
            // The coordinator's owner can change each of these.
            "the coordinator doesn't take this worker's older enrolment over. It may still run the older program, \
             or its owner switched this off, or every worker has moved. If this one should be among them and you didn't \
             reinstall it, somebody has a copy of its old key: the owner sees it in `moenet-net list`"
                .into()
        })?;
        let mine = crypto::sha(&self.own.cert);
        let signature = crypto::sign_move(&key, tls.get_ref().1, self.pin, mine, request.digest()?)?;
        let signature = crypto::to_base64(&signature);
        put(&mut tls, &Enrol { request: request.clone(), signature }).await?;
        let silent = "the coordinator doesn't answer";
        let answer: Move = timeout(STEP, get(&mut tls, MEMBER)).await.map_err(|_| silent)??;
        let (g, pin) = match answer {
            Move { granted: Some(g), pin: Some(pin), reason: None } => (g, pin),
            Move { reason: Some(NoMove::Revoked), .. } => {
                return Err(Final("the coordinator's owner revoked this worker".into()).into())
            }
            Move { reason: Some(NoMove::Approval), .. } => {
                return Err(format!(
                    "the coordinator's owner has to approve this worker first, under its older code {}",
                    self.code
                )
                .into())
            }
            Move { reason: Some(NoMove::Taken), .. } => {
                let why = format!(
                    "another key already took the older enrolment {} of this worker over. If you didn't reinstall this \
                     worker, somebody has a copy of its old key. The coordinator's owner has to revoke the other one. \
                     Then enrol this worker with `join` and a new --state folder",
                    self.code
                );
                return Err(Final(why).into());
            }
            _ => return Err("the coordinator couldn't take the older enrolment over. Its log says why".into()),
        };
        let (coordinator, cert) = (crypto::digest(&pin)?, crypto::sha(&key.spki()));
        let secret = Secret::agree(tls.get_ref().1, coordinator, cert)?;
        let c = Credentials::check(key, &g.ca, &g.certificate, secret.clone())?;
        c.in_force()?;
        if Credentials::path(state).exists() {
            Credentials::set_aside(state)?;
        }
        let e = Enrolment { server: self.server.clone(), pin: pin.clone(), request };
        state::save(&Enrolment::path(state), &e)?;
        c.save(state, &g)?;
        // From here on the worker logs in. If the coordinator hasn't saved
        // its side, it says so then, and this starts again.
        let proof = secret.prove(tls.get_ref().1, Says::WorkerSaved, coordinator, cert)?;
        put(&mut tls, &Saved { proof }).await?;
        let saved: Saved = timeout(STEP, get(&mut tls, STRANGER)).await.map_err(|_| silent)??;
        secret.check(tls.get_ref().1, Says::CoordinatorSaved, coordinator, cert, &saved.proof)?;
        eprintln!("moenet_upgraded,{},{}. The coordinator's new pin is {pin}", self.code, crypto::code_text(cert.hi));
        Ok(())
    }
}
