//! Runs the CUDA kernels on the CPU and checks every memory access.
//!
//! The same kernel source that becomes PTX is compiled for the host here.
//! Built as `libcuda.so.1`, the unmodified worker loads it as its driver, so
//! the kernels see the real parameters, layouts and bank sizes. An access
//! outside the buffers that a launch names ends the process with a message.
//!
//! Not covered: the code ptxas makes of the PTX, kernels written in PTX, and
//! the values of approximate instructions. Neither is this a race detector.
pub mod asm;
mod driver;
pub mod lanes;
pub mod memory;

/// Without the numbers that the compiler counts through the whole module.
fn plain(mut text: &str) -> String {
    let mut out = String::new();
    let names = ["$L__BB", "__local_depot", "callseq ", "anon_$_"];
    while let Some((at, name)) = names.iter().filter_map(|n| Some((text.find(n)?, *n))).min() {
        out += &text[..at + name.len()];
        text = &text[at + name.len()..];
        if name == "anon_$_" {
            let digest = text.trim_start_matches(|c: char| c.is_ascii_hexdigit());
            text = digest.strip_prefix("_$_").unwrap_or(text);
        }
        text = text.trim_start_matches(|c: char| c.is_ascii_digit());
    }
    out + text
}

/// Every kernel of a PTX module and the first 16 hexadecimal digits of the
/// SHA-256 of its `.entry`, which has all helpers inlined.
pub fn texts(ptx: &str) -> Vec<(String, String)> {
    use sha2::{Digest, Sha256};
    let mut out = vec![];
    for part in ptx.split(".entry ").skip(1) {
        // Statements with braces of their own are always indented.
        let body = &part[..part.find("\n}").map_or(part.len(), |i| i + 2)];
        let name = body.split('(').next().unwrap().trim();
        // Like tests/bounds.mjs, with the word before the entry.
        let hash = Sha256::digest(plain(&format!(".visible .entry {body}")))
            .iter()
            .take(8)
            .map(|b| format!("{b:02x}"))
            .collect();
        out.push((name.into(), hash));
    }
    out
}

#[allow(unused, unused_unsafe, unused_parens, clippy::all)]
pub mod kernels {
    use crate::asm::*;
    use crate::memory::P;
    #[no_mangle]
    extern "C" fn native_expf(x: f32) -> f32 {
        x.exp()
    }
    #[no_mangle]
    extern "C" fn native_log1pf(x: f32) -> f32 {
        x.ln_1p()
    }
    #[no_mangle]
    extern "C" fn native_tanhf(x: f32) -> f32 {
        x.tanh()
    }
    mod source {
        use super::*;
        use crate::asm::{asm, mma_f32};
        include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
        impl Args {
            pub fn of(words: [u32; 32]) -> Self {
                Args(words)
            }
        }
    }
    pub use source::*;
}
