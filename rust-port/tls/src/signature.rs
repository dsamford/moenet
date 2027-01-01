//! ML-DSA-65 (FIPS 204) for certificates, TLS handshakes and enrolment.
use crate::random;
use ml_dsa::{MlDsa65, Signature, SigningKey, VerifyingKey};
use rustls::{
    crypto::WebPkiSupportedAlgorithms,
    pki_types::{alg_id, AlgorithmIdentifier, InvalidSignature, SignatureVerificationAlgorithm},
    sign::{Signer, SigningKey as TlsKey},
    Error, SignatureAlgorithm, SignatureScheme,
};
use std::sync::Arc;
use zeroize::Zeroizing;

pub const SIGNATURE_LEN: usize = 3309;
const PUBLIC: usize = 1952;

// SubjectPublicKeyInfo, and PKCS #8 in the form that holds only the seed (RFC
// 9881), each up to the key itself. OpenSSL 3.5 reads both and can write both.
const SPKI: [u8; 22] = [
    0x30, 0x82, 0x07, 0xb2, 0x30, 0x0b, 6, 9, 0x60, 0x86, 0x48, 1, 0x65, 3, 4, 3, 18, 3, 0x82,
    0x07, 0xa1, 0,
];
const PKCS8: [u8; 22] = [
    0x30, 0x34, 2, 1, 0, 0x30, 0x0b, 6, 9, 0x60, 0x86, 0x48, 1, 0x65, 3, 4, 3, 18, 4, 0x22, 0x80,
    0x20,
];

pub(crate) static ALGORITHMS: WebPkiSupportedAlgorithms = WebPkiSupportedAlgorithms {
    all: &[&MlDsa],
    mapping: &[(SignatureScheme::ML_DSA_65, &[&MlDsa])],
};

#[derive(Debug)]
struct MlDsa;

impl SignatureVerificationAlgorithm for MlDsa {
    fn verify_signature(&self, key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), InvalidSignature> {
        verify(key, &[], message, signature).then_some(()).ok_or(InvalidSignature)
    }
    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ML_DSA_65
    }
    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ML_DSA_65
    }
}

/// `key` is the raw key. Keys and signatures have one length and one encoding.
pub fn verify(key: &[u8], context: &[u8], message: &[u8], signature: &[u8]) -> bool {
    let (Ok(key), Ok(signature)) = (key.try_into(), Signature::<MlDsa65>::try_from(signature)) else {
        return false;
    };
    VerifyingKey::<MlDsa65>::decode(key).verify_with_context(message, context, &signature)
}

/// The raw key from its one accepted encoding.
pub fn raw_key(spki: &[u8]) -> Option<&[u8]> {
    spki.strip_prefix(&SPKI[..]).filter(|k| k.len() == PUBLIC)
}

/// A private key. Wiped when its last copy is dropped.
#[derive(Clone)]
pub struct Key(Arc<SigningKey<MlDsa65>>);

impl Key {
    pub fn new() -> Result<Self, Error> {
        Ok(Self::from_seed(&*random()?))
    }

    pub(crate) fn from_seed(seed: &[u8; 32]) -> Self {
        Self(Arc::new(SigningKey::from_seed(seed.into())))
    }

    pub fn from_pkcs8(der: &[u8]) -> Option<Self> {
        let seed = der.strip_prefix(&PKCS8[..])?;
        Some(Self::from_seed(seed.try_into().ok()?))
    }

    pub fn to_pkcs8(&self) -> Zeroizing<[u8; 54]> {
        let mut der = Zeroizing::new([0; 54]);
        der[..22].copy_from_slice(&PKCS8);
        der[22..].copy_from_slice(self.0.as_seed());
        der
    }

    pub fn to_spki(&self) -> Vec<u8> {
        [&SPKI[..], &self.0.expanded_key().verifying_key().encode()].concat()
    }

    /// Hedged (FIPS 204 3.4): neither a fault nor a weak random generator
    /// reveals the key on its own.
    pub fn sign(&self, context: &[u8], message: &[u8]) -> Result<Vec<u8>, Error> {
        self.sign_with(&*random()?, context, message)
    }

    pub(crate) fn sign_with(&self, noise: &[u8; 32], context: &[u8], message: &[u8]) -> Result<Vec<u8>, Error> {
        let n = u8::try_from(context.len()).map_err(|_| Error::General("context too long".into()))?;
        let parts: [&[u8]; 3] = [&[0, n], context, message];
        Ok(self.0.expanded_key().sign_internal(&parts, noise.into()).encode().to_vec())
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
    fn sign(&self, message: &[u8]) -> Result<Vec<u8>, Error> {
        Key::sign(self, &[], message)
    }
    fn scheme(&self) -> SignatureScheme {
        SignatureScheme::ML_DSA_65
    }
}
