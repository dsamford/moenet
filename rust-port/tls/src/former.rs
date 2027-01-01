//! ECDSA with P-256 and SHA-256, for one purpose: a member of an older moenet
//! enrolment proves its old certificate once and gets a new identity. Nothing
//! else uses this file. The key exchange and the records are the same as
//! everywhere, so what was recorded today stays secret from a later quantum
//! computer. One that exists during the upgrade could forge the signature.
use p256::{
    ecdsa::{
        signature::{Signer as _, Verifier as _},
        DerSignature, Signature, SigningKey, VerifyingKey,
    },
    pkcs8::DecodePrivateKey,
};
use rustls::{
    crypto::{CryptoProvider, WebPkiSupportedAlgorithms},
    pki_types::{alg_id, AlgorithmIdentifier, InvalidSignature, SignatureVerificationAlgorithm},
    sign::{Signer, SigningKey as TlsKey},
    Error, SignatureAlgorithm, SignatureScheme,
};
use std::sync::Arc;

/// Like `crate::provider`, with the old signatures INSTEAD of the new ones.
/// So nothing that was made for one of the two passes on the other.
pub fn provider() -> CryptoProvider {
    CryptoProvider { signature_verification_algorithms: ALGORITHMS, ..crate::provider() }
}

static ALGORITHMS: WebPkiSupportedAlgorithms = WebPkiSupportedAlgorithms {
    all: &[&P256],
    mapping: &[(SignatureScheme::ECDSA_NISTP256_SHA256, &[&P256])],
};

#[derive(Debug)]
struct P256;

impl SignatureVerificationAlgorithm for P256 {
    fn verify_signature(&self, key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), InvalidSignature> {
        verify(key, message, signature).then_some(()).ok_or(InvalidSignature)
    }
    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ECDSA_P256
    }
    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ECDSA_SHA256
    }
}

/// `key` is an uncompressed point, as in every certificate of moenet.
pub(crate) fn verify(key: &[u8], message: &[u8], signature: &[u8]) -> bool {
    if key.len() != 65 {
        return false;
    }
    let (Ok(key), Ok(signature)) = (VerifyingKey::from_sec1_bytes(key), Signature::from_der(signature)) else {
        return false;
    };
    key.verify(message, &signature).is_ok()
}

/// An old private key. Wiped when its last copy is dropped.
#[derive(Clone)]
pub struct FormerKey(Arc<SigningKey>);

impl FormerKey {
    pub fn from_pkcs8(der: &[u8]) -> Option<Self> {
        Some(Self(Arc::new(SigningKey::from_pkcs8_der(der).ok()?)))
    }

    /// The uncompressed point.
    pub fn public(&self) -> Vec<u8> {
        self.0.verifying_key().to_sec1_point(false).as_bytes().to_vec()
    }
}

impl std::fmt::Debug for FormerKey {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("FormerKey")
    }
}

impl TlsKey for FormerKey {
    fn choose_scheme(&self, offered: &[SignatureScheme]) -> Option<Box<dyn Signer>> {
        offered
            .contains(&SignatureScheme::ECDSA_NISTP256_SHA256)
            .then(|| Box::new(self.clone()) as Box<dyn Signer>)
    }
    /// Used by TLS 1.2 only.
    fn algorithm(&self) -> SignatureAlgorithm {
        SignatureAlgorithm::ECDSA
    }
}

impl Signer for FormerKey {
    /// The nonce comes from key and message (RFC 6979), so a weak random
    /// generator can't reveal the key.
    fn sign(&self, message: &[u8]) -> Result<Vec<u8>, Error> {
        let signature: DerSignature = self.0.try_sign(message).map_err(|_| Error::General("cannot sign".into()))?;
        Ok(signature.as_bytes().to_vec())
    }
    fn scheme(&self) -> SignatureScheme {
        SignatureScheme::ECDSA_NISTP256_SHA256
    }
}
