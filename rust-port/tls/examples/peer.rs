//! One TLS connection over loopback for tests/openssl.py. Both sides show a
//! certificate. Receives a number of bytes, prints their SHA-256, then sends.
//! peer listen|dial PORT DIR RECEIVE SEND RECORDS_PER_KEY
use rustls::{
    pki_types::{CertificateDer, ServerName},
    server::WebPkiClientVerifier,
    sign::{CertifiedKey, SingleCertAndKey},
    version::TLS13,
    CipherSuiteCommon, ClientConfig, ClientConnection, ConnectionCommon, RootCertStore, ServerConfig,
    ServerConnection, SideData, SupportedCipherSuite, Tls13CipherSuite,
};
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    ops::DerefMut,
    sync::Arc,
    time::Duration,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [side, port, dir, receive, send, per_key] = args.as_slice() else {
        return Err("peer listen|dial PORT DIR RECEIVE SEND RECORDS_PER_KEY".into());
    };
    let file = |name: &str| std::fs::read(format!("{dir}/{side}{name}"));
    let mut provider = moenet_tls::provider();
    let s = provider.cipher_suites[0].tls13().unwrap();
    let s: &'static _ = Box::leak(Box::new(Tls13CipherSuite {
        common: CipherSuiteCommon {
            suite: s.common.suite,
            hash_provider: s.common.hash_provider,
            confidentiality_limit: per_key.parse()?,
        },
        hkdf_provider: s.hkdf_provider,
        aead_alg: s.aead_alg,
        quic: None,
    }));
    provider.cipher_suites = vec![SupportedCipherSuite::Tls13(s)];
    let provider = Arc::new(provider);
    let key = moenet_tls::Key::from_pkcs8(&file(".key")?).ok_or("unknown key format")?;
    let chain = vec![CertificateDer::from(file(".crt")?)];
    let identity = Arc::new(SingleCertAndKey::from(CertifiedKey::new(chain, Arc::new(key))));
    let mut roots = RootCertStore::empty();
    roots.add(CertificateDer::from(std::fs::read(format!("{dir}/ca.crt"))?))?;
    let roots = Arc::new(roots);

    let (receive, send) = (receive.parse()?, send.parse()?);
    if side == "listen" {
        let verifier = WebPkiClientVerifier::builder_with_provider(roots, provider.clone()).build()?;
        let cfg = ServerConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&TLS13])?
            .with_client_cert_verifier(verifier)
            .with_cert_resolver(identity);
        let listener = TcpListener::bind(format!("127.0.0.1:{port}"))?;
        eprintln!("ready");
        talk(ServerConnection::new(Arc::new(cfg))?, listener.accept()?.0, receive, send)
    } else {
        let cfg = ClientConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&TLS13])?
            .with_root_certificates(roots)
            .with_client_cert_resolver(identity);
        let name = ServerName::try_from("listen.test")?;
        let tcp = TcpStream::connect(format!("127.0.0.1:{port}"))?;
        talk(ClientConnection::new(Arc::new(cfg), name)?, tcp, receive, send)
    }
}

fn talk<D: SideData>(
    mut tls: impl DerefMut<Target = ConnectionCommon<D>>,
    mut tcp: TcpStream,
    receive: usize,
    send: u64,
) -> Result<()> {
    tcp.set_read_timeout(Some(Duration::from_secs(20)))?;
    while tls.is_handshaking() {
        tls.complete_io(&mut tcp)?;
    }
    eprintln!("group {:?}", tls.negotiated_key_exchange_group().unwrap().name());
    let mut stream = rustls::Stream::new(&mut tls, &mut tcp);
    let (mut left, mut hash, mut b) = (receive, Sha256::new(), vec![0; 65536]);
    while left > 0 {
        let n = stream.read(&mut b[..left.min(65536)])?;
        if n == 0 {
            return Err("the other side ended early".into());
        }
        hash.update(&b[..n]);
        left -= n;
    }
    println!("{}", hash.finalize().iter().map(|x| format!("{x:02x}")).collect::<String>());
    // The same bytes as in openssl.py.
    let data: Vec<u8> = (0..send).map(|i| (i.wrapping_mul(0x9e37_79b1) >> 13) as u8).collect();
    for part in data.chunks(40_000) {
        stream.write_all(part)?;
    }
    stream.flush()?;
    stream.conn.send_close_notify();
    stream.conn.complete_io(stream.sock)?;
    // Closing with unread data would reset the connection and lose some of ours.
    let _ = tcp.read_to_end(&mut vec![]);
    Ok(())
}
