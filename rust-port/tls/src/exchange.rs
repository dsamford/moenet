//! X25519MLKEM768: ML-KEM-768 (FIPS 203) and X25519 (RFC 7748) together. The
//! secret is safe as long as one of the two holds. In the client's share, the
//! server's share and the secret, ML-KEM's part comes first.
//!
//! From rustls-pure 0.15.6, see lib.rs.
use crate::random;
use ml_kem::{Decapsulate, DecapsulationKey, EncapsulationKey, KeyExport, MlKem768, B32};
use rustls::{
    crypto::{ActiveKeyExchange, CompletedKeyExchange, SharedSecret, SupportedKxGroup},
    Error, NamedGroup, PeerMisbehaved, ProtocolVersion,
};
use x25519_dalek::{PublicKey, StaticSecret};
use zeroize::Zeroizing;

/// The client's ML-KEM share is its encapsulation key.
pub(crate) const CLIENT: usize = 1184;
/// The server's is the ciphertext.
pub(crate) const SERVER: usize = 1088;
const CURVE: usize = 32;

fn invalid() -> Error {
    PeerMisbehaved::InvalidKeyShare.into()
}

/// ML-KEM's part of `n` bytes, then X25519's, and nothing else.
fn split(share: &[u8], n: usize) -> Result<(&[u8], [u8; CURVE]), Error> {
    if share.len() != n + CURVE {
        return Err(invalid());
    }
    let (kem, curve) = share.split_at(n);
    Ok((kem, curve.try_into().map_err(|_| invalid())?))
}

#[derive(Debug)]
pub(crate) struct Hybrid;

impl SupportedKxGroup for Hybrid {
    fn start(&self) -> Result<Box<dyn ActiveKeyExchange>, Error> {
        Ok(Box::new(Started::new(random()?, Curve::new(random()?))))
    }

    fn start_and_complete(&self, client: &[u8]) -> Result<CompletedKeyExchange, Error> {
        respond(client, &random()?, Curve::new(random()?))
    }

    fn name(&self) -> NamedGroup {
        NamedGroup::X25519MLKEM768
    }

    fn usable_for_version(&self, version: ProtocolVersion) -> bool {
        version == ProtocolVersion::TLSv1_3
    }
}

pub(crate) struct Curve {
    secret: StaticSecret,
    public: PublicKey,
}

impl Curve {
    pub(crate) fn new(seed: Zeroizing<[u8; 32]>) -> Self {
        let secret = StaticSecret::from(*seed);
        Self { public: PublicKey::from(&secret), secret }
    }

    pub(crate) fn agree(&self, peer: [u8; CURVE]) -> Result<x25519_dalek::SharedSecret, Error> {
        let shared = self.secret.diffie_hellman(&PublicKey::from(peer));
        // All zeros means a key of low order (RFC 8446 7.4.2). Compared in
        // constant time by x25519-dalek.
        if !shared.was_contributory() {
            return Err(invalid());
        }
        Ok(shared)
    }
}

/// The client between its hello and the server's answer. Used once.
pub(crate) struct Started {
    kem: DecapsulationKey<MlKem768>,
    curve: Curve,
    pub(crate) share: Vec<u8>,
}

impl Started {
    pub(crate) fn new(seed: Zeroizing<[u8; 64]>, curve: Curve) -> Self {
        let kem = DecapsulationKey::from_seed((*seed).into());
        let share = [&kem.encapsulation_key().to_bytes()[..], curve.public.as_bytes()].concat();
        Self { kem, curve, share }
    }
}

impl ActiveKeyExchange for Started {
    fn complete(self: Box<Self>, server: &[u8]) -> Result<SharedSecret, Error> {
        let (ciphertext, curve) = split(server, SERVER)?;
        let ciphertext = ciphertext.try_into().map_err(|_| invalid())?;
        // A damaged ciphertext gives an unrelated secret and no error, as FIPS
        // 203 wants. The handshake then fails at its Finished messages.
        let kem = Zeroizing::new(self.kem.decapsulate(ciphertext));
        Ok(join(&kem, self.curve.agree(curve)?.as_bytes()))
    }

    fn pub_key(&self) -> &[u8] {
        &self.share
    }

    fn group(&self) -> NamedGroup {
        NamedGroup::X25519MLKEM768
    }
}

/// The server's side. `m` is as secret as the result.
pub(crate) fn respond(client: &[u8], m: &Zeroizing<[u8; 32]>, curve: Curve) -> Result<CompletedKeyExchange, Error> {
    let (key, peer) = split(client, CLIENT)?;
    let key = key.try_into().map_err(|_| invalid())?;
    // Refuses a key with unreduced coefficients (FIPS 203 7.2).
    let key = EncapsulationKey::<MlKem768>::new(key).map_err(|_| invalid())?;
    let (ciphertext, kem) = key.encapsulate_deterministic(<&B32>::from(&**m));
    let kem = Zeroizing::new(kem);
    let pub_key = [&ciphertext[..], curve.public.as_bytes()].concat();
    Ok(CompletedKeyExchange {
        group: NamedGroup::X25519MLKEM768,
        pub_key,
        secret: join(&kem, curve.agree(peer)?.as_bytes()),
    })
}

fn join(kem: &[u8], curve: &[u8; 32]) -> SharedSecret {
    let mut both = Zeroizing::new([0; 64]);
    both[..32].copy_from_slice(kem);
    both[32..].copy_from_slice(curve);
    // rustls wipes its copy.
    SharedSecret::from(&both[..])
}
