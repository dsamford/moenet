//! Byte-level Tekken-num3 BPE for the NemoChonk Nano and Flash profiles.
//! Reads the vocabulary from a trusted GGUF or RAD file without loading model weights.
//! No chat template execution, text normalization or lossy UTF-8 conversion.
mod classes;
mod header;
mod words;

use crate::Result;
use header::{CONTROLS, VOCAB};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

const MAX_PROMPT_BYTES: usize = 16 << 20; // native segment-context.hpp
const NONE: u32 = u32::MAX;

type Vocab = HashMap<Arc<[u8]>, u32>;
type Rules = HashMap<(u32, u32), (u32, u32)>; // pair -> (rank, replacement)

#[derive(PartialEq)]
pub struct Tokenizer {
    pieces: Vec<Arc<[u8]>>,
    vocab: Vocab,
    byte_ids: [u32; 256],
    rules: Rules,
    max_control: usize,
}

/// Inverse GPT-2 byte alphabet. A token may cover only part of a scalar.
fn bytes(encoded: &str, out: &mut Vec<u8>) -> Result<()> {
    for c in encoded.chars() {
        let b = match c as u32 {
            b @ (33..=126 | 161..=172 | 174..=255) => b,
            b @ 256..=288 => b - 256,
            b @ 289..=322 => b - 289 + 127,
            323 => 173,
            _ => return Err("invalid GPT-2 byte alphabet".into()),
        };
        out.push(b as u8);
    }
    Ok(())
}

fn rules(vocab: &Vocab, merges: Vec<String>) -> Result<Rules> {
    let mut rules = Rules::with_capacity(merges.len());
    let mut word = Vec::new();
    let id = |piece: &[u8]| {
        vocab
            .get(piece)
            .copied()
            .filter(|&id| id >= CONTROLS as u32)
            .ok_or("merge refers to an absent or control token")
    };
    for (rank, rule) in merges.into_iter().enumerate() {
        let (left, right) = rule.split_once(' ').ok_or("malformed BPE rule")?;
        word.clear();
        bytes(left, &mut word)?;
        let l = id(&word)?;
        let split = word.len();
        bytes(right, &mut word)?;
        let r = id(&word[split..])?;
        if rules.insert((l, r), (rank as u32, id(&word)?)).is_some() {
            return Err("duplicate BPE rule".into());
        }
    }
    Ok(rules)
}

impl Tokenizer {
    /// Use the first source shard or a standalone layer with full metadata.
    pub fn open(path: &Path) -> Result<Self> {
        Self::read(File::open(path).map_err(|e| e.to_string())?)
    }

    /// The same from an open file, which must be at its beginning.
    pub fn read(mut file: File) -> Result<Self> {
        let raw = if crate::rad::Rad::starts(&mut file)? {
            header::read_rad(file)?
        } else {
            header::read(file)?
        };
        let mut vocab = Vocab::with_capacity(VOCAB);
        let mut pieces = Vec::with_capacity(VOCAB);
        let mut max_control = 0;
        for (i, token) in raw.tokens.into_iter().enumerate() {
            let piece: Arc<[u8]> = if i < CONTROLS {
                let s = token.as_bytes();
                // The pinned controls are delimited, with no nested openers.
                // This permits an exact single pass over potential matches.
                if !(3..=64).contains(&s.len())
                    || !matches!((s[0], s[s.len() - 1]), (b'[', b']') | (b'<', b'>'))
                    || s[1..s.len() - 1]
                        .iter()
                        .any(|&c| matches!(c, b'[' | b'<' | b']' | b'>'))
                {
                    return Err("invalid NemoChonk control token".into());
                }
                max_control = max_control.max(s.len());
                s.into()
            } else {
                let mut raw = Vec::with_capacity(token.len());
                bytes(&token, &mut raw)?;
                raw.into()
            };
            if vocab.insert(piece.clone(), i as u32).is_some() {
                return Err("duplicate vocabulary entry".into());
            }
            pieces.push(piece);
        }
        for (id, s) in [
            (0, "<unk>"),
            (1, "<s>"),
            (2, "</s>"),
            (11, "<pad>"),
            (36, "[MODEL_SETTINGS]"),
        ] {
            if vocab.get(s.as_bytes()) != Some(&id) {
                return Err("unexpected NemoChonk special token ID".into());
            }
        }
        let mut byte_ids = [0; 256];
        for (b, slot) in byte_ids.iter_mut().enumerate() {
            *slot = *vocab
                .get(&[b as u8][..])
                .ok_or("incomplete byte alphabet")?;
        }
        let rules = rules(&vocab, raw.merges)?;
        Ok(Self {
            pieces,
            vocab,
            byte_ids,
            rules,
            max_control,
        })
    }

    pub fn eog(&self) -> &[u32] {
        &[2]
    }

    /// The ID of a control token by its name, such as `[INST]`.
    pub fn control(&self, name: &str) -> Option<u32> {
        let id = *self.vocab.get(name.as_bytes())?;
        ((id as usize) < CONTROLS).then_some(id)
    }

    /// Mirrors the native worker's prompt policy. Only explicitly templated
    /// instruction prompts opt in to interpreting embedded control tokens.
    pub fn prompt(&self, text: &str) -> Result<Vec<u32>> {
        self.encode(text, true, text.starts_with("[MODEL_SETTINGS]"))
    }

    /// add_special prepends BOS. parse_special enables literal control tokens.
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Result<Vec<u32>> {
        if text.len() > MAX_PROMPT_BYTES {
            return Err("prompt exceeds 16 MiB".into());
        }
        let mut out = Vec::new();
        let mut work = Work::default();
        if add_special {
            out.push(1);
        }
        let plain = |s: &str, work: &mut Work, out: &mut Vec<u32>| {
            words::split(s, |word| work.encode(self, word.as_bytes(), out));
        };
        let mut start = 0;
        if parse_special {
            let b = text.as_bytes();
            for (i, &c) in b.iter().enumerate() {
                if i < start || !matches!(c, b'[' | b'<') {
                    continue;
                }
                let Some(distance) = b[i..]
                    .iter()
                    .take(self.max_control)
                    .position(|&c| matches!(c, b']' | b'>'))
                else {
                    continue;
                };
                let end = i + distance + 1;
                if let Some(&id) = self.vocab.get(&b[i..end]) {
                    if id < CONTROLS as u32 {
                        plain(&text[start..i], &mut work, &mut out);
                        out.push(id);
                        start = end;
                    }
                }
            }
        }
        plain(&text[start..], &mut work, &mut out);
        Ok(out)
    }

    /// With render_special=true, include every literal control, even BOS.
    /// Preserve arbitrary byte boundaries for streaming detokenization.
    pub fn decode(&self, ids: &[u32], render_special: bool) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for &id in ids {
            let piece = self
                .pieces
                .get(id as usize)
                .ok_or("token ID out of range")?;
            if render_special || id >= CONTROLS as u32 {
                out.try_reserve(piece.len())
                    .map_err(|_| "decoded text too large")?;
                out.extend_from_slice(piece);
            }
        }
        Ok(out)
    }
}

use crate::bpe::{merge_plan, Symbol};

/// Scratch reused across words. Prefer lower rule rank then leftmost pair.
#[derive(Default)]
struct Work {
    symbols: Vec<Symbol>,
    queue: BinaryHeap<Reverse<(u32, u32)>>,
}

impl Work {
    fn pair(&self, rules: &Rules, i: u32) -> Option<(u32, u32)> {
        let left = self.symbols.get(i as usize)?;
        let right = self.symbols.get(left.next as usize)?;
        rules.get(&(left.id, right.id)).copied()
    }

    fn enqueue(&mut self, rules: &Rules, i: u32) {
        if let Some((rank, _)) = self.pair(rules, i) {
            self.queue.push(Reverse((rank, i)));
        }
    }

    fn encode(&mut self, tokenizer: &Tokenizer, word: &[u8], out: &mut Vec<u32>) {
        // Tekken's ignore_merges setting takes a whole-word hit immediately.
        if let Some(&id) = tokenizer.vocab.get(word) {
            out.push(id);
            return;
        }
        self.symbols.clear();
        self.symbols
            .extend(word.iter().enumerate().map(|(i, &b)| Symbol {
                id: tokenizer.byte_ids[b as usize],
                prev: (i as u32).wrapping_sub(1),
                next: (i + 1) as u32,
            }));
        for i in 1..word.len() as u32 {
            self.enqueue(&tokenizer.rules, i - 1);
        }
        while let Some(Reverse((rank, left))) = self.queue.pop() {
            // A neighboring merge may have changed either half. Rule ranks
            // uniquely identify pairs, so a stale candidate never commits.
            let Some((current, merged)) = self.pair(&tokenizer.rules, left) else {
                continue;
            };
            let a = self.symbols[left as usize];
            let right = a.next;
            let b = self.symbols[right as usize];
            let Some((combined, retired)) =
                merge_plan(left, a, b, self.symbols.len(), rank, current, merged)
            else {
                continue;
            };
            let Symbol { prev, next, .. } = combined;
            self.symbols[left as usize] = combined;
            self.symbols[right as usize] = retired;
            if let Some(after) = self.symbols.get_mut(next as usize) {
                after.prev = left;
            }
            self.enqueue(&tokenizer.rules, prev);
            self.enqueue(&tokenizer.rules, left);
        }
        out.extend(self.symbols.iter().map(|s| s.id).filter(|&id| id != NONE));
    }
}

impl crate::grammar::Vocabulary for Tokenizer {
    fn size(&self) -> usize {
        self.pieces.len()
    }
    fn text(&self, id: u32) -> Option<&[u8]> {
        let piece = self.pieces.get(id as usize)?;
        (id >= CONTROLS as u32).then_some(piece)
    }
    fn ends(&self, id: u32) -> bool {
        self.eog().contains(&id)
    }
    fn named(&self, text: &str) -> Option<u32> {
        self.vocab.get(text.as_bytes()).copied()
    }
    fn split(&self, text: &str) -> Vec<u32> {
        self.encode(text, false, false).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_gpt2_byte_alphabet_is_a_bijection() {
        let chars: String = (0..=323)
            .filter_map(char::from_u32)
            .filter(|&c| matches!(c as u32, 33..=126 | 161..=172 | 174..=323))
            .collect();
        let mut b = Vec::new();
        bytes(&chars, &mut b).unwrap();
        assert_eq!(&b[b.len() - 3..], &[159, 160, 173]);
        b.sort_unstable();
        assert_eq!(b, (0..=255).collect::<Vec<u8>>());
        assert!(bytes(" ", &mut b).is_err());
        assert!(bytes("😀", &mut b).is_err());
    }

    #[test]
    fn rank_then_leftmost_merge_with_stale_neighbors() {
        let mut vocab = Vocab::new();
        for (i, s) in ["a", "b", "aa", "ab", "ba", "aaa", "aba"]
            .iter()
            .enumerate()
        {
            vocab.insert(s.as_bytes().into(), 1000 + i as u32);
        }
        assert!(rules(&vocab, vec!["b b".into()]).is_err());
        assert!(rules(&vocab, vec!["a b".into(), "a b".into()]).is_err());
        let rules = rules(&vocab, vec!["a a".into(), "b a".into(), "a b".into()]).unwrap();
        let mut byte_ids = [0; 256];
        byte_ids[b'a' as usize] = 1000;
        byte_ids[b'b' as usize] = 1001;
        let tokenizer = Tokenizer {
            vocab,
            rules,
            byte_ids,
            max_control: 0,
            pieces: vec![],
        };
        // a-a outranks both neighbors. The surviving rightmost 'a' merges with b.
        assert_eq!(
            tokenizer.encode("baaab", false, false).unwrap(),
            [1001, 1002, 1003]
        );
        assert_eq!(
            tokenizer.encode("aaaaa", false, false).unwrap(),
            [1002, 1002, 1000]
        );
        // Even when there is no rule building the full word, the shortcut wins.
        assert_eq!(tokenizer.encode("aba", false, false).unwrap(), [1006]);
    }

    #[test]
    #[ignore = "requires local Nano and Flash GGUF headers via MOENET_TOKENIZER_NANO and MOENET_TOKENIZER_FLASH"]
    fn nano_and_flash_vocabularies() {
        let load = |key| Tokenizer::open(Path::new(&std::env::var_os(key).unwrap())).unwrap();
        let nano = load("MOENET_TOKENIZER_NANO");
        let flash = load("MOENET_TOKENIZER_FLASH");
        assert_eq!(nano.pieces.len(), VOCAB);
        assert!(nano.pieces == flash.pieces && nano.rules == flash.rules);
        for tokenizer in [&nano, &flash] {
            assert_eq!(tokenizer.eog(), &[2]);
            assert_eq!(tokenizer.prompt("").unwrap(), [1]);
            assert_eq!(
                tokenizer.prompt("Hello World1234567").unwrap(),
                [1, 21424, 10945, 1049, 16557, 28299]
            );
            assert_eq!(
                tokenizer
                    .prompt("[MODEL_SETTINGS][INST]Hello[/INST]</s>")
                    .unwrap(),
                [1, 36, 3, 21424, 4, 2]
            );
            assert!(!tokenizer.prompt("[INST]").unwrap().contains(&3));
            assert_eq!(
                tokenizer.decode(&[1, 3, 21424, 4, 2], false).unwrap(),
                b"Hello"
            );
            assert_eq!(
                tokenizer.decode(&[1, 3, 21424, 4, 2], true).unwrap(),
                b"<s>[INST]Hello[/INST]</s>"
            );
            assert!(tokenizer.decode(&[VOCAB as u32], false).is_err());
            for text in [
                "Hello, Rust!\t   \r\n  ÀÉa\u{301} 世界 ★\r\n",
                "किताब ٠١٢٣ 🇯🇵🦀\u{200d}👩‍💻 한국어",
                "[[[INST][INST]<s>\0<unk><SPECIAL_999>",
            ] {
                for special in [true, false] {
                    let ids = tokenizer.encode(text, false, special).unwrap();
                    assert_eq!(tokenizer.decode(&ids, special).unwrap(), text.as_bytes());
                }
            }
            let alphabet = tokenizer.decode(&tokenizer.byte_ids, false).unwrap();
            assert_eq!(alphabet, (0..=255).collect::<Vec<u8>>());
        }
    }
}
