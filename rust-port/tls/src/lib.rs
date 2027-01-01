//! What rustls needs to speak TLS 1.3 with exactly one set of algorithms:
//! X25519MLKEM768, ML-DSA-65 and AES-256-GCM with SHA-384. There is no second
//! choice, so nobody can talk two computers into a weaker one. `former.rs` is
//! a separate set for members of an older enrolment, see there.
//!
//! rustls runs the protocol and the RustCrypto and dalek crates do the
//! arithmetic. This crate only connects them. `exchange.rs` and `record.rs`
//! are cut down from rustls-pure 0.15.6, Copyright (c) 2025 Furnace
//! Contributors, MIT (`LICENSE-rustls-pure`). REVIEW.md says what was checked.
#![forbid(unsafe_code)]

mod exchange;
pub mod former;
mod record;
mod signature;

pub use signature::{raw_key, verify, Key, SIGNATURE_LEN};

use rustls::{
    crypto::{CryptoProvider, GetRandomFailed, KeyProvider, SecureRandom},
    pki_types::PrivateKeyDer,
    sign::SigningKey,
    Error,
};
use std::sync::Arc;
use zeroize::Zeroizing;

pub fn provider() -> CryptoProvider {
    CryptoProvider {
        cipher_suites: vec![record::SUITE],
        kx_groups: vec![&exchange::Hybrid],
        signature_verification_algorithms: signature::ALGORITHMS,
        secure_random: &Random,
        key_provider: &NoFiles,
    }
}

#[derive(Debug)]
struct Random;

impl SecureRandom for Random {
    fn fill(&self, to: &mut [u8]) -> Result<(), GetRandomFailed> {
        getrandom::fill(to).map_err(|_| GetRandomFailed)
    }
}

/// From the operating system, and wiped when dropped.
fn random<const N: usize>() -> Result<Zeroizing<[u8; N]>, Error> {
    let mut b = Zeroizing::new([0; N]);
    getrandom::fill(&mut b[..]).map_err(|_| Error::FailedToGetRandomBytes)?;
    Ok(b)
}

/// Callers hand rustls a [`Key`] and never an encoded private key.
#[derive(Debug)]
struct NoFiles;

impl KeyProvider for NoFiles {
    fn load_private_key(&self, _: PrivateKeyDer<'static>) -> Result<Arc<dyn SigningKey>, Error> {
        Err(Error::General("use moenet_tls::Key".into()))
    }
}

#[cfg(test)]
mod tests;
