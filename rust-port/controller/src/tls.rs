//! TLS 1.3 with certificates that were agreed on by people. No tickets, no
//! early data, no public authorities. The algorithms come from crypto.rs.
use crate::{
    crypto::{self, Role},
    rules::Digest,
    state::{Credentials, Identity},
    wire::{Address, ENROL, PEER, STEP, TUNNEL, TUNNEL_3},
    Final, Result,
};
use rustls::{
    client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
    client::WebPkiServerVerifier,
    crypto::WebPkiSupportedAlgorithms,
    pki_types::{CertificateDer, ServerName, UnixTime},
    server::{
        danger::{ClientCertVerified, ClientCertVerifier},
        NoServerSessionStorage, WebPkiClientVerifier,
    },
    sign::{CertifiedKey, SingleCertAndKey},
    version::TLS13,
    AlertDescription, ClientConfig, DigitallySignedStruct, DistinguishedName, Error, RootCertStore, ServerConfig,
    SignatureScheme,
};
use std::{future::Future, io, sync::Arc, time::Duration};
use tokio::{net::TcpStream, time::timeout};
use tokio_rustls::{client::TlsStream, TlsConnector};

/// One certificate and its key.
fn identity(cert: &[u8], key: &crypto::Key) -> Arc<SingleCertAndKey> {
    let chain = vec![CertificateDer::from(cert.to_vec())];
    Arc::new(CertifiedKey::new(chain, key.for_tls()).into())
}

pub fn roots(ca: Vec<u8>) -> Result<Arc<RootCertStore>> {
    let mut roots = RootCertStore::empty();
    roots.add(CertificateDer::from(ca))?;
    Ok(Arc::new(roots))
}

/// One for each protocol. Only a worker that isn't enrolled yet has no
/// certificate.
pub struct Configs {
    pub enrol: Arc<ServerConfig>,
    pub member: Arc<ServerConfig>,
    pub pin: Digest,
}

pub fn server(id: &Identity) -> Result<Configs> {
    let config = |protocols: &[&[u8]]| {
        let provider = crypto::provider();
        let cfg = ServerConfig::builder_with_provider(provider.clone()).with_protocol_versions(&[&TLS13])?;
        let cfg = if protocols == [ENROL] {
            cfg.with_no_client_auth()
        } else {
            let ca = roots(crypto::cert_der(&id.authority.ca)?)?;
            let strict = WebPkiClientVerifier::builder_with_provider(ca, provider).build()?;
            cfg.with_client_cert_verifier(Arc::new(Late(strict)))
        };
        let mut cfg = cfg.with_cert_resolver(identity(&id.cert_der, &id.key));
        cfg.alpn_protocols = protocols.iter().map(|p| p.to_vec()).collect();
        cfg.send_tls13_tickets = 0;
        cfg.session_storage = Arc::new(NoServerSessionStorage {});
        Result::Ok(Arc::new(cfg))
    };
    Ok(Configs { enrol: config(&[ENROL])?, member: config(&[TUNNEL, TUNNEL_3])?, pin: id.pin() })
}

/// Days after its end for which a worker's certificate still gets it a new
/// one, and nothing else. A home may be offline for months. Its key is checked
/// here, its secret and whether it was revoked at the login.
pub const LATE: u64 = 180;

/// Everything as rustls checks it, but a certificate that ended less than
/// `LATE` days ago counts as on its last day.
#[derive(Debug)]
struct Late(Arc<dyn ClientCertVerifier>);

impl ClientCertVerifier for Late {
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        self.0.root_hint_subjects()
    }

    fn verify_client_cert(
        &self,
        leaf: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        now: UnixTime,
    ) -> std::result::Result<ClientCertVerified, Error> {
        let end = crypto::end(leaf).map_err(|e| Error::General(e.to_string()))?;
        let late = now.as_secs().saturating_sub(end);
        let at = if late <= LATE * 86400 { now.as_secs().min(end) } else { now.as_secs() };
        self.0.verify_client_cert(leaf, intermediates, UnixTime::since_unix_epoch(Duration::from_secs(at)))
    }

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
        self.0.verify_tls13_signature(message, cert, signed)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.supported_verify_schemes()
    }
}

/// The coordinator must hold exactly the key whose digest the two owners
/// compared. Once enrolled, its authority must have signed the certificate.
#[derive(Debug)]
struct Pinned {
    pin: [u128; 2],
    chain: Option<Arc<WebPkiServerVerifier>>,
    algorithms: WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for Pinned {
    fn verify_server_cert(
        &self,
        leaf: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        name: &ServerName<'_>,
        ocsp: &[u8],
        now: UnixTime,
    ) -> std::result::Result<ServerCertVerified, Error> {
        let d = crypto::identity(leaf).map_err(|_| Error::General(PIN.into()))?;
        if [d.hi, d.lo] != self.pin {
            return Err(Error::General(PIN.into()));
        }
        crypto::has_role(leaf, Role::Coordinator)
            .and_then(|()| crypto::in_force(leaf))
            .map_err(|e| Error::General(e.to_string()))?;
        match &self.chain {
            Some(v) => v.verify_server_cert(leaf, intermediates, name, ocsp, now),
            None => Ok(ServerCertVerified::assertion()),
        }
    }

    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &CertificateDer<'_>,
        _: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, Error> {
        Err(Error::General("TLS 1.3 only".into()))
    }

    /// Proof that the other side holds the certificate's key.
    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signed: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, Error> {
        rustls::crypto::verify_tls13_signature(message, cert, signed, &self.algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algorithms.supported_schemes()
    }
}

const PIN: &str = "this coordinator doesn't have the identity that you pinned";
pub const VERSION: &str = "the coordinator has another moenet version or other algorithms";

pub fn client(pin: Digest, member: Option<&Credentials>) -> Result<Arc<ClientConfig>> {
    let provider = crypto::provider();
    let chain = match member {
        Some(m) => {
            let roots = roots(m.ca_der.clone())?;
            Some(WebPkiServerVerifier::builder_with_provider(roots, provider.clone()).build()?)
        }
        None => None,
    };
    let verifier = Pinned {
        pin: [pin.hi, pin.lo],
        chain,
        algorithms: provider.signature_verification_algorithms,
    };
    let cfg = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&TLS13])?
        .dangerous() // rustls's name for a verifier of one's own
        .with_custom_certificate_verifier(Arc::new(verifier));
    let mut cfg = match member {
        Some(m) => cfg.with_client_cert_resolver(identity(&m.cert_der, &m.key)),
        None => cfg.with_no_client_auth(),
    };
    let protocols = if member.is_some() { vec![TUNNEL, TUNNEL_3] } else { vec![ENROL] };
    cfg.alpn_protocols = protocols.into_iter().map(Into::into).collect();
    cfg.resumption = rustls::client::Resumption::disabled();
    Ok(Arc::new(cfg))
}

/// For two workers that were introduced: exactly this certificate, whatever
/// its dates, names or authority say.
#[derive(Debug)]
struct Exactly {
    cert: Vec<u8>,
    algorithms: WebPkiSupportedAlgorithms,
}

impl Exactly {
    fn is(&self, leaf: &[u8], others: usize) -> std::result::Result<(), Error> {
        if leaf == self.cert && others == 0 { Ok(()) } else { Err(Error::General("not the introduced neighbour".into())) }
    }
}

impl ServerCertVerifier for Exactly {
    fn verify_server_cert(
        &self,
        leaf: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        _: &ServerName<'_>,
        _: &[u8],
        _: UnixTime,
    ) -> std::result::Result<ServerCertVerified, Error> {
        self.is(leaf, intermediates.len()).map(|()| ServerCertVerified::assertion())
    }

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
        rustls::crypto::verify_tls13_signature(message, cert, signed, &self.algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algorithms.supported_schemes()
    }
}

impl ClientCertVerifier for Exactly {
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        leaf: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        _: UnixTime,
    ) -> std::result::Result<ClientCertVerified, Error> {
        self.is(leaf, intermediates.len()).map(|()| ClientCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signed: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, Error> {
        ServerCertVerifier::verify_tls12_signature(self, message, cert, signed)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signed: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, Error> {
        ServerCertVerifier::verify_tls13_signature(self, message, cert, signed)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        ServerCertVerifier::supported_verify_schemes(self)
    }
}

/// Both ends of a connection between two workers.
pub fn between(own: &[u8], key: &crypto::Key, other: &[u8]) -> Result<(Arc<ServerConfig>, Arc<ClientConfig>)> {
    let provider = crypto::provider();
    let other = || Arc::new(Exactly { cert: other.to_vec(), algorithms: crypto::provider().signature_verification_algorithms });
    let mut accept = ServerConfig::builder_with_provider(provider.clone())
        .with_protocol_versions(&[&TLS13])?
        .with_client_cert_verifier(other())
        .with_cert_resolver(identity(own, key));
    accept.send_tls13_tickets = 0;
    accept.session_storage = Arc::new(NoServerSessionStorage {});
    let mut dial = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&TLS13])?
        .dangerous() // rustls's name for a verifier of one's own
        .with_custom_certificate_verifier(other())
        .with_client_cert_resolver(identity(own, key));
    dial.resumption = rustls::client::Resumption::disabled();
    accept.alpn_protocols = vec![PEER.to_vec()];
    dial.alpn_protocols = vec![PEER.to_vec()];
    Ok((Arc::new(accept), Arc::new(dial)))
}

pub async fn dial(server: &Address, cfg: Arc<ClientConfig>) -> Result<TlsStream<TcpStream>> {
    over(TcpStream::connect((server.host.as_str(), server.port)), cfg).await
}

pub async fn over(tcp: impl Future<Output = io::Result<TcpStream>>, cfg: Arc<ClientConfig>) -> Result<TlsStream<TcpStream>> {
    let protocols = cfg.alpn_protocols.clone();
    let connect = async {
        let tcp = tcp.await?;
        tcp.set_nodelay(true)?;
        let name = ServerName::try_from(crypto::COORDINATOR)?;
        Result::Ok(TlsConnector::from(cfg).connect(name, tcp).await)
    };
    let tls = match timeout(STEP, connect).await.map_err(|_| "the coordinator doesn't answer")?? {
        Ok(tls) => tls,
        Err(e) => {
            let text = match e.get_ref().and_then(|e| e.downcast_ref::<Error>()) {
                Some(Error::General(t)) if t == PIN => PIN,
                Some(Error::AlertReceived(AlertDescription::NoApplicationProtocol)) => VERSION,
                // No common suite, key exchange or signature.
                Some(Error::AlertReceived(AlertDescription::HandshakeFailure)) => VERSION,
                _ => return Err(e.into()),
            };
            return Err(Final(text.into()).into());
        }
    };
    if !tls.get_ref().1.alpn_protocol().is_some_and(|p| protocols.iter().any(|q| q == p)) {
        return Err("the other side isn't a moenet coordinator of this kind".into());
    }
    Ok(tls)
}
