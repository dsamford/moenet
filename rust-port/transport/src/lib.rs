#![forbid(unsafe_code)]

//! Shared by the one-session transport and the controller: the framed relay
//! with heartbeats and the launcher that lets a GPU batch finish.
pub mod pieces;
pub mod relay;
pub mod silence;
pub mod stop;
pub mod worker;

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    error::Error,
    fs::File,
    path::{Path, PathBuf},
};

pub type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// A local executable with its plan. Never named by a peer.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Worker {
    pub exe: PathBuf,
    pub sha256: String,
    pub plan: PathBuf,
}

pub fn digest(s: &str) -> Result<[u8; 32]> {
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

pub fn verify(path: &Path, expected: [u8; 32]) -> Result<()> {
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
