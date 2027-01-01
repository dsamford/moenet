#![forbid(unsafe_code)]

//! One authenticated machine-to-machine link per process. Credentials,
//! endpoints and any executable are local configuration, never peer input.
mod relay;
mod worker;

use rustls::{
    pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer, ServerName},
    server::WebPkiClientVerifier,
    version::TLS13,
    ClientConfig, RootCertStore, ServerConfig,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    error::Error,
    fs::File,
    io::Read,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use tokio::{
    io::{self, AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    task::JoinSet,
    time::timeout,
};
use tokio_rustls::{TlsAcceptor, TlsConnector, TlsStream};
use x509_parser::{extensions::GeneralName, parse_x509_certificate};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Direction {
    Listen,
    Dial,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Worker {
    exe: PathBuf,
    sha256: String,
    plan: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    direction: Direction,
    address: SocketAddr,
    peer_name: String,
    peer_sha256: String,
    ca: PathBuf,
    cert: PathBuf,
    key: PathBuf,
    timeout_ms: u64,
    establishment_timeout_ms: Option<u64>,
    handshake_ms: Option<u64>,
    shutdown_ms: Option<u64>,
    heartbeat_ms: Option<u64>,
    protocol: String,
    plan_sha256: Option<String>,
    worker: Option<Worker>,
}

fn digest(s: &str) -> Result<[u8; 32]> {
    if s.len() != 64
        || !s
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    {
        return Err("expected lowercase SHA-256".into());
    }
    let mut out = [0; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&s[2 * i..2 * i + 2], 16)?;
    }
    Ok(out)
}

fn verify(path: &Path, expected: [u8; 32]) -> Result<()> {
    if !path.is_absolute() || !path.is_file() {
        return Err("expected an absolute local file".into());
    }
    let mut hash = Sha256::new();
    std::io::copy(&mut File::open(path)?, &mut hash)?;
    if <[u8; 32]>::from(hash.finalize()) != expected {
        return Err("local worker or plan pin mismatch".into());
    }
    Ok(())
}

const ATTEMPTS: usize = 8;

impl Plan {
    fn establishment(&self) -> Duration {
        Duration::from_millis(self.establishment_timeout_ms.unwrap_or(self.timeout_ms))
    }

    fn handshake(&self) -> Duration {
        Duration::from_millis(self.handshake_ms.unwrap_or(3000))
    }
    fn shutdown(&self) -> Duration {
        Duration::from_millis(self.shutdown_ms.unwrap_or(30000))
    }
    fn timing(&self) -> Result<relay::Timing> {
        let idle = Duration::from_millis(self.timeout_ms);
        let heartbeat = if matches!(
            self.protocol.as_str(),
            "moenet-prefill/2" | "moenet-chain/2"
        ) {
            let interval = self.heartbeat_ms.unwrap_or(5000.min(self.timeout_ms / 3));
            if !(1..=self.timeout_ms / 3).contains(&interval) {
                return Err("heartbeat_ms must be positive and at most timeout_ms / 3".into());
            }
            Some(Duration::from_millis(interval))
        } else {
            if self.heartbeat_ms.is_some() {
                return Err("heartbeat_ms requires moenet-prefill/2 or moenet-chain/2".into());
            }
            None
        };
        Ok(relay::Timing { idle, heartbeat })
    }

    fn validate(&self) -> Result<()> {
        if !(1..=600_000).contains(&self.timeout_ms)
            || self
                .establishment_timeout_ms
                .is_some_and(|ms| !(1..=600_000).contains(&ms))
            || self
                .handshake_ms
                .is_some_and(|ms| !(1..=10000).contains(&ms))
            || self
                .shutdown_ms
                .is_some_and(|ms| !(1..=60000).contains(&ms))
            || self.direction == Direction::Dial
                && (self.address.port() == 0 || self.address.ip().is_unspecified())
            || !self
                .peer_name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'-'))
            || !matches!(
                ServerName::try_from(self.peer_name.as_str()),
                Ok(ServerName::DnsName(_))
            )
        {
            return Err("invalid timeout, address or expected DNS SAN".into());
        }
        digest(&self.peer_sha256)?;
        self.timing()?;
        match (self.protocol.as_str(), &self.plan_sha256, &self.worker) {
            ("moenet-chain/1" | "moenet-chain/2", None, None) => (),
            ("moenet-prefill/1" | "moenet-prefill/2", Some(pin), worker) => {
                let expected = digest(pin)?;
                if let Some(w) = worker {
                    if self.direction != Direction::Listen {
                        return Err("only the prefill listener can launch a worker".into());
                    }
                    verify(&w.exe, digest(&w.sha256)?)?;
                    verify(&w.plan, expected)?;
                }
            }
            _ => return Err("incompatible protocol, plan pin or worker".into()),
        }
        Ok(())
    }

    // WebPKI validates trust, time, key usage and proof of possession.
    // Additionally require the exact adjacent DNS SAN on both sides, with
    // no CN or wildcard substitution. Check the leaf pin independently.
    fn authorize(&self, tls: &rustls::CommonState) -> Result<()> {
        if tls.alpn_protocol() != Some(self.protocol.as_bytes()) {
            return Err("wrong peer protocol".into());
        }
        let leaf = tls
            .peer_certificates()
            .and_then(|chain| chain.first())
            .ok_or("missing peer certificate")?;
        let (tail, cert) =
            parse_x509_certificate(leaf.as_ref()).map_err(|_| "invalid peer certificate")?;
        let names = cert.subject_alternative_name()?.ok_or("missing peer SAN")?;
        if !tail.is_empty() || !names.value.general_names.iter().any(|n| {
            matches!(n, GeneralName::DNSName(name) if name.eq_ignore_ascii_case(&self.peer_name))
        }) {
            return Err("peer DNS SAN mismatch".into());
        }
        if <[u8; 32]>::from(Sha256::digest(leaf.as_ref())) != digest(&self.peer_sha256)? {
            return Err("peer certificate pin mismatch".into());
        }
        Ok(())
    }

    // A TCP accept is only a candidate. Grant the session to the first
    // completed TLS + SAN + pin + admission check. A slow candidate cannot
    // monopolize the listener. Bound untrusted work, including completed
    // tasks waiting to be collected. The outer deadline never resets.
    async fn listen(self: &Arc<Self>, cfg: ServerConfig) -> Result<TlsStream<TcpStream>> {
        let listener = TcpListener::bind(self.address).await?;
        eprintln!("moenet_listening,{}", listener.local_addr()?.port());
        let acceptor = TlsAcceptor::from(Arc::new(cfg));
        let mut attempts: JoinSet<Option<TlsStream<TcpStream>>> = JoinSet::new();
        loop {
            tokio::select! {
                biased;
                result = attempts.join_next(), if !attempts.is_empty() => {
                    let Some(Ok(Some(mut winner))) = result else { continue };
                    // Only the selected connection can receive the admission
                    // acknowledgement. Drop the other sockets before launch.
                    if let Some(pin) = &self.plan_sha256 {
                        let pin = digest(pin)?;
                        let ack = async {
                            winner.write_all(&pin).await?;
                            winner.flush().await
                        };
                        if !matches!(timeout(self.handshake(),ack).await,Ok(Ok(()))) {
                            continue;
                        }
                    }
                    attempts.shutdown().await;
                    return Ok(winner);
                }
                accepted = listener.accept(), if attempts.len() < ATTEMPTS => {
                    let (tcp, _) = match accepted {
                        Ok(pair) => pair,
                        Err(e) if matches!(e.kind(), io::ErrorKind::ConnectionAborted
                            | io::ErrorKind::ConnectionReset | io::ErrorKind::Interrupted) => continue,
                        Err(e) => return Err(e.into()),
                    };
                    let plan = Arc::clone(self);
                    let acceptor = acceptor.clone();
                    attempts.spawn(async move {
                        let login = async {
                            tcp.set_nodelay(true)?;
                            let stream = acceptor.accept(tcp).await?;
                            plan.admit(stream.into()).await
                        };
                        timeout(plan.handshake(), login).await.ok().and_then(Result::ok)
                    });
                }
            }
        }
    }

    async fn open(self: &Arc<Self>) -> Result<TlsStream<TcpStream>> {
        let provider = Arc::new(rustls_pure::provider());
        let mut roots = RootCertStore::empty();
        for ca in CertificateDer::pem_file_iter(&self.ca)? {
            roots.add(ca?)?;
        }
        if roots.is_empty() {
            return Err("empty trust store".into());
        }
        let cert = CertificateDer::pem_file_iter(&self.cert)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let key = PrivateKeyDer::from_pem_file(&self.key)?;
        let protocols = vec![self.protocol.as_bytes().to_vec()];
        match self.direction {
            Direction::Listen => {
                let verifier =
                    WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider.clone())
                        .build()?;
                let mut cfg = ServerConfig::builder_with_provider(provider)
                    .with_protocol_versions(&[&TLS13])?
                    .with_client_cert_verifier(verifier)
                    .with_single_cert(cert, key)?;
                cfg.alpn_protocols = protocols;
                cfg.send_tls13_tickets = 0;
                self.listen(cfg).await
            }
            Direction::Dial => {
                let mut cfg = ClientConfig::builder_with_provider(provider)
                    .with_protocol_versions(&[&TLS13])?
                    .with_root_certificates(roots)
                    .with_client_auth_cert(cert, key)?;
                cfg.alpn_protocols = protocols;
                let tcp = TcpStream::connect(self.address).await?;
                tcp.set_nodelay(true)?;
                timeout(self.handshake(), async {
                    let stream = TlsConnector::from(Arc::new(cfg))
                        .connect(ServerName::try_from(self.peer_name.clone())?, tcp)
                        .await?;
                    self.admit(stream.into()).await
                })
                .await
                .map_err(|_| "transport handshake timeout")?
            }
        }
    }

    async fn admit(&self, mut stream: TlsStream<TcpStream>) -> Result<TlsStream<TcpStream>> {
        self.authorize(stream.get_ref().1)?;
        // The dedicated prefill tunnel binds its local worker admission
        // before opening any pipes. Chain mode leaves the Node hello intact.
        if let Some(pin) = &self.plan_sha256 {
            let pin = digest(pin)?;
            let mut remote = [0; 32];
            if self.direction == Direction::Dial {
                stream.write_all(&pin).await?;
                stream.flush().await?;
            }
            stream.read_exact(&mut remote).await?;
            if remote != pin {
                return Err("prefill admission mismatch".into());
            }
        }
        Ok(stream)
    }
}

async fn run(plan: Plan) -> Result<()> {
    plan.validate()?;
    let plan = Arc::new(plan);
    let timing = plan.timing()?;
    let socket = timeout(plan.establishment(), plan.open())
        .await
        .map_err(|_| "transport admission timeout")??;
    if let Some(w) = &plan.worker {
        worker::run(w, socket, timing, plan.shutdown()).await
    } else {
        relay::run(socket, io::stdin(), io::stdout(), timing, None).await
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [path] = args.as_slice() else {
        return Err("usage: moenet-transport PLAN.json".into());
    };
    let file = File::open(path)?;
    if file.metadata()?.len() > 65536 {
        return Err("oversized local plan".into());
    }
    let plan = serde_json::from_reader(file.take(65537))?;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let result = rt.block_on(run(plan));
    // Blocking stdin cannot be cancelled after a TLS error. The process
    // owns this runtime and exits immediately with the link's status.
    rt.shutdown_background();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Plan {
        serde_json::from_str(
            r#"{
            "direction":"dial","address":"127.0.0.1:5555","peer_name":"worker.example",
            "ca":"ca.pem","cert":"cert.pem","key":"key.pem","timeout_ms":3000,
            "peer_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "protocol":"moenet-chain/1"
        }"#,
        )
        .unwrap()
    }

    #[test]
    fn endpoint_requires_dns_and_bounded_deadline() {
        let mut p = fixture();
        assert!(p.validate().is_ok());
        for ms in [0, 600001] {
            p.timeout_ms = ms;
            assert!(p.validate().is_err());
        }
        p.timeout_ms = 1;
        for name in [
            "",
            "127.0.0.1",
            "*.example",
            "worker.local/1",
            "worker..example",
        ] {
            p.peer_name = name.into();
            assert!(p.validate().is_err());
        }
    }

    #[test]
    fn establishment_budget_is_independent_of_session_liveness() {
        let mut p = fixture();
        p.protocol = "moenet-prefill/2".into();
        p.plan_sha256 = Some("ff".repeat(32));
        for direction in [Direction::Dial, Direction::Listen] {
            p.direction = direction;
            p.establishment_timeout_ms = None;
            assert_eq!(p.establishment(), p.timing().unwrap().idle);
            for ms in [1, 600_000] {
                p.establishment_timeout_ms = Some(ms);
                p.validate().unwrap();
                assert_eq!(p.establishment(), Duration::from_millis(ms));
                assert_eq!(p.handshake(), Duration::from_secs(3));
                let timing = p.timing().unwrap();
                assert_eq!(timing.idle, Duration::from_secs(3));
                assert_eq!(timing.heartbeat, Some(Duration::from_secs(1)));
            }
            for ms in [0, 600_001, u64::MAX] {
                p.establishment_timeout_ms = Some(ms);
                assert!(p.validate().is_err());
            }
        }
    }

    #[test]
    fn prefill_and_chain_never_share_a_pin_exchange() {
        let mut p = fixture();
        p.plan_sha256 = Some("ab".repeat(32));
        assert!(p.validate().is_err());
        p.protocol = "moenet-prefill/1".into();
        assert!(p.validate().is_ok());
        p.plan_sha256 = None;
        assert!(p.validate().is_err());
        p.protocol = "other".into();
        assert!(p.validate().is_err());
    }

    #[test]
    fn framed_chain_preserves_application_admission() {
        let mut p = fixture();
        p.protocol = "moenet-chain/2".into();
        assert!(p.validate().is_ok());
        assert_eq!(p.timing().unwrap().heartbeat, Some(Duration::from_secs(1)));
        p.heartbeat_ms = Some(1001);
        assert!(p.validate().is_err());
        p.heartbeat_ms = Some(1000);
        assert!(p.validate().is_ok());
        p.plan_sha256 = Some("ab".repeat(32));
        assert!(p.validate().is_err());
        p.plan_sha256 = None;
        p.direction = Direction::Listen;
        p.worker = Some(Worker {
            exe: "worker".into(),
            sha256: "cd".repeat(32),
            plan: "plan".into(),
        });
        assert!(p.validate().is_err());
    }

    #[test]
    fn check_canonical_pins() {
        assert_eq!(digest(&"ab".repeat(32)).unwrap(), [171; 32]);
        for value in [
            "ab".repeat(31),
            "ab".repeat(33),
            "GG".repeat(32),
            "AB".repeat(32),
            "é".repeat(32),
        ] {
            assert!(digest(&value).is_err());
        }
    }

    #[test]
    fn bounded_lifecycle_and_only_versioned_heartbeats() {
        let mut p = fixture();
        assert_eq!(p.handshake(), Duration::from_secs(3));
        assert_eq!(p.shutdown(), Duration::from_secs(30));
        assert_eq!(p.timing().unwrap().heartbeat, None);
        for ms in [0, 10001] {
            p.handshake_ms = Some(ms);
            assert!(p.validate().is_err());
        }
        p.handshake_ms = Some(500);
        for ms in [0, 60001] {
            p.shutdown_ms = Some(ms);
            assert!(p.validate().is_err());
        }
        p.shutdown_ms = Some(5000);
        p.heartbeat_ms = Some(1000);
        assert!(p.validate().is_err());
        p.protocol = "moenet-prefill/1".into();
        p.plan_sha256 = Some("ff".repeat(32));
        assert!(p.validate().is_err());
        p.protocol = "moenet-prefill/2".into();
        assert!(p.validate().is_ok());
        for ms in [0, 1001, u64::MAX] {
            p.heartbeat_ms = Some(ms);
            assert!(p.validate().is_err());
        }
        p.heartbeat_ms = None;
        assert_eq!(p.timing().unwrap().heartbeat, Some(Duration::from_secs(1)));
        p.timeout_ms = 2;
        assert!(p.validate().is_err());
    }

    #[test]
    fn missing_or_malformed_leaf_pin_cannot_start() {
        let mut p = fixture();
        p.peer_sha256.clear();
        assert!(p.validate().is_err());
        assert!(serde_json::from_str::<Plan>(
            r#"{
            "direction":"listen","address":"127.0.0.1:0","peer_name":"peer.example",
            "ca":"ca.pem","cert":"cert.pem","key":"key.pem","timeout_ms":3000,
            "protocol":"moenet-chain/1"
        }"#
        )
        .is_err());
    }
}
