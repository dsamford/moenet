//! Read only the tokenizer metadata. GGUF tensor encodings and shard payloads
//! are independent of the vocabulary, and need not be supported by the CPU.
use crate::Result;
use std::collections::BTreeSet;
use std::io::{self, BufReader, Read, Take};

pub(super) const VOCAB: usize = 262_144;
pub(super) const CONTROLS: usize = 1000;
const MERGES: usize = 532_391;
const HEADER_LIMIT: u64 = 128 << 20;

pub(super) struct Raw {
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
}

/// The same vocabulary from a RAD file, whose rules are pairs of token IDs.
pub(super) fn read_rad(file: std::fs::File) -> Result<Raw> {
    let v = crate::rad::vocabulary(file, VOCAB, CONTROLS, MERGES)?;
    let merges = v
        .merges
        .iter()
        .map(|&[l, r]| format!("{} {}", v.tokens[l as usize], v.tokens[r as usize]))
        .collect();
    Ok(Raw {
        tokens: v.tokens,
        merges,
    })
}

struct Header<R>(Take<BufReader<R>>);

impl<R: Read> Header<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0; N];
        self.0
            .read_exact(&mut b)
            .map_err(|_| "truncated or oversized GGUF metadata")?;
        Ok(b)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn text(&mut self, cap: u64) -> Result<String> {
        let n = self.u64()?;
        if n == 0 || n > cap {
            return Err("invalid GGUF tokenizer string length".into());
        }
        let mut buf = vec![0; n as usize];
        self.0
            .read_exact(&mut buf)
            .map_err(|_| "truncated GGUF tokenizer string")?;
        String::from_utf8(buf).map_err(|_| "invalid UTF-8 in GGUF tokenizer".into())
    }

    fn strings(&mut self, expected: usize) -> Result<Vec<String>> {
        if self.u32()? != 8 || self.u64()? != expected as u64 {
            return Err("wrong tokenizer string array type or length".into());
        }
        (0..expected).map(|_| self.text(4096)).collect()
    }

    fn skip(&mut self, n: u64) -> Result<()> {
        if n > self.0.limit()
            || io::copy(&mut self.0.by_ref().take(n), &mut io::sink()).map_err(|e| e.to_string())?
                != n
        {
            return Err("truncated or oversized GGUF field".into());
        }
        Ok(())
    }

    fn ignore(&mut self, ty: u32) -> Result<()> {
        let (item, count) = if ty == 9 {
            (self.u32()?, self.u64()?)
        } else {
            (ty, 1)
        };
        let width = match item {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                if count > self.0.limit() / 8 {
                    return Err("oversized GGUF string array".into());
                }
                for _ in 0..count {
                    let n = self.u64()?;
                    self.skip(n)?;
                }
                return Ok(());
            }
            _ => return Err("unsupported GGUF metadata type".into()),
        };
        self.skip(count.checked_mul(width).ok_or("GGUF array size overflow")?)
    }
}

pub(super) fn read(reader: impl Read) -> Result<Raw> {
    let mut h = Header(BufReader::new(reader).take(HEADER_LIMIT));
    if h.bytes::<4>()? != *b"GGUF" || !matches!(h.u32()?, 2 | 3) {
        return Err("expected little-endian GGUF v2 or v3".into());
    }
    let tensors = h.u64()?;
    let fields = h.u64()?;
    if tensors > 100_000 || fields > 100_000 {
        return Err("invalid GGUF directory counts".into());
    }
    let mut keys = BTreeSet::new();
    let mut tokens = Vec::new();
    let mut merges = Vec::new();
    for _ in 0..fields {
        let name = h.text(256)?;
        if name.contains('\0') || !keys.insert(name.clone()) {
            return Err("invalid or duplicate GGUF key".into());
        }
        let ty = h.u32()?;
        let ok = match (name.as_str(), ty) {
            ("general.architecture", 8) => h.text(256)? == "nemochonk",
            ("tokenizer.ggml.model", 8) => h.text(256)? == "gpt2",
            ("tokenizer.ggml.pre", 8) => h.text(256)? == "tekken-num3",
            ("tokenizer.ggml.unknown_token_id", 4) => h.u32()? == 0,
            ("tokenizer.ggml.bos_token_id", 4) => h.u32()? == 1,
            ("tokenizer.ggml.eos_token_id", 4) => h.u32()? == 2,
            ("tokenizer.ggml.padding_token_id", 4) => h.u32()? == 11,
            ("tokenizer.ggml.add_bos_token", 7) => h.bytes::<1>()? == [1],
            ("tokenizer.ggml.add_eos_token", 7) => h.bytes::<1>()? == [0],
            ("tokenizer.ggml.tokens", 9) => {
                tokens = h.strings(VOCAB)?;
                true
            }
            ("tokenizer.ggml.merges", 9) => {
                merges = h.strings(MERGES)?;
                true
            }
            ("tokenizer.ggml.token_type", 9) => {
                if !matches!(h.u32()?, 4 | 5) || h.u64()? != VOCAB as u64 {
                    return Err("wrong tokenizer token type array".into());
                }
                for id in 0..VOCAB {
                    if h.u32()? != if id < CONTROLS { 3 } else { 1 } {
                        return Err("wrong NemoChonk control token layout".into());
                    }
                }
                true
            }
            ("tokenizer.ggml.scores", 9) => {
                if !matches!(h.u32()?, 5 | 6) || h.u64()? != VOCAB as u64 {
                    return Err("wrong tokenizer score array".into());
                }
                h.skip((VOCAB * 4) as u64)?;
                true // BPE uses merge order, never token scores.
            }
            ("general.architecture", _) => false,
            _ if name.starts_with("tokenizer.ggml.") => false,
            _ => {
                h.ignore(ty)?;
                true
            }
        };
        if !ok {
            return Err(format!("unsupported tokenizer field or value for {name}"));
        }
    }
    for key in [
        "general.architecture",
        "tokenizer.ggml.model",
        "tokenizer.ggml.pre",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.merges",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.unknown_token_id",
        "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.add_eos_token",
    ] {
        if !keys.contains(key) {
            return Err(format!("missing tokenizer metadata {key}"));
        }
    }
    Ok(Raw { tokens, merges })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(name: &str, ty: u32, value: &[u8]) -> Vec<u8> {
        let mut h = b"GGUF".to_vec();
        h.extend(3u32.to_le_bytes());
        h.extend(1u64.to_le_bytes());
        h.extend(1u64.to_le_bytes());
        h.extend((name.len() as u64).to_le_bytes());
        h.extend(name.as_bytes());
        h.extend(ty.to_le_bytes());
        h.extend(value);
        h
    }

    #[test]
    fn refuse_wrong_profile_and_invalid_lengths() {
        for h in [
            one("tokenizer.ggml.add_eos_token", 7, &[1]),
            one(
                "tokenizer.ggml.tokens",
                9,
                &[8, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255],
            ),
            one("tokenizer.ggml.model", 8, &u64::MAX.to_le_bytes()),
            one("tokenizer.ggml.bos_token_id", 4, &[2, 0, 0]),
            one("tokenizer.ggml.pre", 8, &[1, 0, 0, 0, 0, 0, 0, 0, 255]),
            one(
                "custom",
                9,
                &[12, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255],
            ),
        ] {
            assert!(matches!(read(&h[..]), Err(s) if !s.starts_with("missing tokenizer")));
        }
    }
}
