//! Native calibration runner and scoring.
use sha2::{Digest, Sha256};
mod fixtures;
pub use fixtures::items;
pub mod client;
pub mod plan;
pub mod score;
pub const EDITION: &str =
    "pilot-v2-9ab90e0d88403db96cfa09ef1a7d3a058ba50e0d82d4e172dd808c69c7dda2ca";
pub const CODE_LANGUAGES: [&str; 5] = ["Rust", "Python", "Go", "Java", "JavaScript"];
pub fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
