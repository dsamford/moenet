#![forbid(unsafe_code)]

//! One authenticated machine-to-machine link per process. Credentials,
//! endpoints and any executable are local configuration, never peer input.
use rustls::{
    pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer, ServerName},
    server::WebPkiClientVerifier,
    version::TLS13,
    ClientConfig, RootCertStore, ServerConfig,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    cell::Cell,
    error::Error,
    fs::File,
    io::Read,
    net::SocketAddr,
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::Duration,
};
use tokio::{
    io::{self, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    process::Command,
    time::{sleep_until, timeout, Instant},
};
use tokio_rustls::{TlsAcceptor, TlsConnector, TlsStream};
use x509_parser::{extensions::GeneralName, parse_x509_certificate};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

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
    peer_sha256: Option<String>,
    ca: PathBuf,
    cert: PathBuf,
    key: PathBuf,
    timeout_ms: u64,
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

impl Plan {
    fn validate(&self) -> Result<()> {
        if !(1..=600_000).contains(&self.timeout_ms)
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
        if let Some(pin) = &self.peer_sha256 {
            digest(pin)?;
        }
        match (self.protocol.as_str(), &self.plan_sha256, &self.worker) {
            ("moenet-chain/1", None, None) => (),
            ("moenet-prefill/1", Some(pin), worker) => {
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
        if let Some(pin) = &self.peer_sha256 {
            if <[u8; 32]>::from(Sha256::digest(leaf.as_ref())) != digest(pin)? {
                return Err("peer certificate pin mismatch".into());
            }
        }
        Ok(())
    }

    async fn open(&self) -> Result<TlsStream<TcpStream>> {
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
        let mut stream: TlsStream<TcpStream> = match self.direction {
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
                let listener = TcpListener::bind(self.address).await?;
                eprintln!("moenet_listening,{}", listener.local_addr()?.port());
                let (tcp, _) = listener.accept().await?;
                tcp.set_nodelay(true)?;
                TlsAcceptor::from(Arc::new(cfg)).accept(tcp).await?.into()
            }
            Direction::Dial => {
                let mut cfg = ClientConfig::builder_with_provider(provider)
                    .with_protocol_versions(&[&TLS13])?
                    .with_root_certificates(roots)
                    .with_client_auth_cert(cert, key)?;
                cfg.alpn_protocols = protocols;
                let tcp = TcpStream::connect(self.address).await?;
                tcp.set_nodelay(true)?;
                TlsConnector::from(Arc::new(cfg))
                    .connect(ServerName::try_from(self.peer_name.clone())?, tcp)
                    .await?
                    .into()
            }
        };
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
            if self.direction == Direction::Listen {
                stream.write_all(&pin).await?;
                stream.flush().await?;
            }
        }
        Ok(stream)
    }
}

// Own and drop each writer on EOF. In particular the worker must see a
// closed stdin before we wait for its last reply and process exit.
async fn pump(
    mut from: impl AsyncRead + Unpin,
    mut to: impl AsyncWrite + Unpin,
    last: &Cell<Instant>,
) -> io::Result<()> {
    let mut data = vec![0; 64 << 10];
    loop {
        let n = from.read(&mut data).await?;
        if n == 0 {
            return to.shutdown().await;
        }
        to.write_all(&data[..n]).await?;
        to.flush().await?;
        last.set(Instant::now());
    }
}

async fn relay(
    socket: impl AsyncRead + AsyncWrite + Unpin,
    source: impl AsyncRead + Unpin,
    destination: impl AsyncWrite + Unpin,
    idle: Duration,
) -> Result<()> {
    let (input, output) = io::split(socket);
    let last = Cell::new(Instant::now());
    let active =
        async { tokio::try_join!(pump(input, destination, &last), pump(source, output, &last)) };
    let watchdog = async {
        loop {
            sleep_until(last.get() + idle).await;
            if last.get().elapsed() >= idle {
                break;
            }
        }
    };
    tokio::select! {
        result = active => {result?; Ok(())}
        _ = watchdog => Err("transport idle timeout".into()),
    }
}

async fn run(plan: Plan) -> Result<()> {
    plan.validate()?;
    let deadline = Duration::from_millis(plan.timeout_ms);
    let socket = timeout(deadline, plan.open()).await??;
    if let Some(worker) = &plan.worker {
        // The local trust boundary covers the executable, its dependencies
        // and the immutable admission file throughout this process's life.
        let mut child = Command::new(&worker.exe)
            .arg("prefill")
            .arg(&worker.plan)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()?;
        let source = child.stdout.take().ok_or("missing worker stdout")?;
        let destination = child.stdin.take().ok_or("missing worker stdin")?;
        relay(socket, source, destination, deadline).await?;
        if !timeout(deadline, child.wait()).await??.success() {
            return Err("prefill worker failed".into());
        }
    } else {
        relay(socket, io::stdin(), io::stdout(), deadline).await?;
    }
    Ok(())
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

    #[tokio::test(flavor = "current_thread")]
    async fn idle_link_terminates_while_the_caller_is_still_open() {
        let (socket, _peer) = io::duplex(32);
        let (source, _caller) = io::duplex(32);
        let error = relay(socket, source, io::sink(), Duration::from_millis(1))
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "transport idle timeout");
    }
}
