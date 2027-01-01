//! TLS 1.3 with certificates that were agreed on by people. No tickets, no
//! early data, no public authorities. The algorithms come from crypto.rs.
use crate::{
    crypto::{self, Role},
    rules::Digest,
    state::{Credentials, Identity},
    wire::{Address, ENROL, STEP, TUNNEL},
    Final, Result,
};
use rustls::{
    client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
    client::WebPkiServerVerifier,
    crypto::WebPkiSupportedAlgorithms,
    pki_types::{CertificateDer, ServerName, UnixTime},
    server::{NoServerSessionStorage, WebPkiClientVerifier},
    sign::{CertifiedKey, SingleCertAndKey},
    version::TLS13,
    AlertDescription, ClientConfig, DigitallySignedStruct, Error, RootCertStore, ServerConfig, SignatureScheme,
};
use std::sync::Arc;
use tokio::{net::TcpStream, time::timeout};
use tokio_rustls::{client::TlsStream, TlsConnector};

/// One certificate, and our own key type behind it.
fn identity(cert: &[u8], key: &crypto::Key) -> Arc<SingleCertAndKey> {
    let chain = vec![CertificateDer::from(cert.to_vec())];
    Arc::new(CertifiedKey::new(chain, Arc::new(key.clone())).into())
}

pub fn roots(ca: Vec<u8>) -> Result<Arc<RootCertStore>> {
    let mut roots = RootCertStore::empty();
    roots.add(CertificateDer::from(ca))?;
    Ok(Arc::new(roots))
}

/// A worker that isn't enrolled yet has no certificate. What it may do
/// without one is decided by the protocol it names.
pub fn server(id: &Identity) -> Result<Arc<ServerConfig>> {
    let provider = crypto::provider();
    let ca = roots(crypto::cert_der(&id.authority.ca)?)?;
    let verifier = WebPkiClientVerifier::builder_with_provider(ca, provider.clone())
        .allow_unauthenticated()
        .build()?;
    let mut cfg = ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&TLS13])?
        .with_client_cert_verifier(verifier)
        .with_cert_resolver(identity(&id.cert_der, &id.key));
    cfg.alpn_protocols = vec![ENROL.to_vec(), TUNNEL.to_vec()];
    cfg.send_tls13_tickets = 0;
    cfg.session_storage = Arc::new(NoServerSessionStorage {});
    Ok(Arc::new(cfg))
}

/// The coordinator must show exactly the certificate whose digest the two
/// owners compared. Once enrolled, its authority must have signed it too.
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
        let d = crypto::sha(leaf);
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

const PIN: &str = "this coordinator doesn't have the certificate that you pinned";
const VERSION: &str = "the coordinator has another moenet version or other algorithms";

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
    let protocol = if member.is_some() { TUNNEL } else { ENROL };
    cfg.alpn_protocols = vec![protocol.to_vec()];
    cfg.resumption = rustls::client::Resumption::disabled();
    Ok(Arc::new(cfg))
}

pub async fn dial(server: &Address, cfg: Arc<ClientConfig>) -> Result<TlsStream<TcpStream>> {
    let protocol = cfg.alpn_protocols[0].clone();
    let connect = async {
        let tcp = TcpStream::connect((server.host.as_str(), server.port)).await?;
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
    if tls.get_ref().1.alpn_protocol() != Some(&protocol) {
        return Err("the other side isn't a moenet coordinator of this kind".into());
    }
    Ok(tls)
}
