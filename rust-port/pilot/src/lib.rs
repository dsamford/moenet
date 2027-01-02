//! Native calibration runner and scoring.
use sha2::{Digest, Sha256};
mod fixtures;
pub use fixtures::{items, unchanged};
pub mod client;
pub mod compare;
pub mod page;
pub mod plan;
pub mod score;
/// Prompts, grading material and the output rule. Version 4 states 89 of the
/// 130 cases more precisely, so that each has one reading and one key. The
/// others keep their prompt bytes, see [`unchanged`].
pub const EDITION: &str =
    "pilot-v4-f61c164001eb3667c470471f44621b34300ca1e22cc30a12ea2daf62ace1ac6d";
/// Tokens that must be free after the first prompt. It only decides whether a
/// case is sent, never how long an answer may get.
pub const RESERVE: u64 = 8192;
/// The reserve of one case: a register also needs room for its known answer.
pub fn reserve(item: &serde_json::Value) -> u64 {
    RESERVE + item["answerWithBos"].as_u64().unwrap_or(0)
}
/// Stands in every report.
pub const SCOPE: &str = "Public calibration pilot. Its questions, keys and checks are public, so no part of it is a held-out set, and nothing here shows that a model or its settings never saw them.";
/// The direct keys, one answer per case. Every result names the keys that
/// scored it.
pub const KEYS: &str =
    "pilot-keys-v3-be209d4b9fe2cda6a3fbff02e4d832b473ca6ae11fe0df5d8af42314bcf80f79";
pub const CODE_LANGUAGES: [&str; 5] = ["Rust", "Python", "Go", "Java", "JavaScript"];
pub fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
