//! Opt-in differential test against tests/native/llama_oracle.cpp, vocab mode.
//! Both the original GGUFs and temporary vocabulary fixtures stay local.
use moenet_reference::tokenizer::Tokenizer;
use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

fn path(key: &str) -> PathBuf {
    env::var_os(key)
        .unwrap_or_else(|| panic!("set {key}"))
        .into()
}

// The pinned Flash .gguf.meta is a partial first shard, not a loadable GGUF.
// As in flash-split.mjs, the last three fields are split.no, split.count and
// split.tensors.count. Keep the full metadata prefix byte-for-byte, dropping
// only those fields and the tensor directory for llama.cpp's vocab_only load.
fn vocab_file(source: &Path, dir: &Path) -> PathBuf {
    if !source.to_string_lossy().ends_with(".gguf.meta") {
        return source.to_owned();
    }
    let mut raw = Vec::new();
    File::open(source)
        .unwrap()
        .take(32 << 20)
        .read_to_end(&mut raw)
        .unwrap();
    assert_eq!(&raw[..8], b"GGUF\x03\0\0\0");
    let mut tail = Vec::new();
    for (key, ty, value) in [
        ("split.no", 2u32, &[0u8, 0][..]),
        ("split.count", 2, &[3, 0]),
        ("split.tensors.count", 5, &[]),
    ] {
        tail.extend((key.len() as u64).to_le_bytes());
        tail.extend(key.as_bytes());
        tail.extend(ty.to_le_bytes());
        tail.extend(value);
    }
    let start = raw
        .windows(tail.len())
        .rposition(|x| x == tail)
        .expect("Flash split fields");
    let keys = u64::from_le_bytes(raw[16..24].try_into().unwrap());
    raw[8..16].fill(0);
    raw[16..24].copy_from_slice(&(keys - 3).to_le_bytes());
    raw.truncate(start);
    raw.resize(start.next_multiple_of(32), 0);
    let file = dir.join("flash-vocab.gguf");
    fs::write(&file, raw).unwrap();
    file
}

fn corpus() -> Vec<String> {
    let mut texts: Vec<String> = [
        "",
        "Hello World1234567",
        "test\0embedded\0",
        "\r\n\r\t\r \r\n  ",
        "a\u{301}b中XYZ  \n\r  é\u{a0}z",
        "中文HTTPAPIΩΣǅ中aABC",
        "🦀🇯🇵👩‍💻",
        "  \u{0301}a\u{20dd} --\n///\r\n",
        "a.b?//!///\r\n//--Z",
        "கணினி กำลัง 𐐀𐐨",
        " ۱۲۳٤٥6７8９ᛮⅢ²",
        "1-12-123-1234-12345-123456-1234567-12345678",
        "[MODEL_SETTINGS][INST]Hello[/INST]</s>",
        " [MODEL_SETTINGS] <s></s>",
        "[[INST]<[INST] [INST [] <unk>[/THINK][THINK]<SPECIAL_999>",
        "<s><s></s><pad>",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    texts.push("ab".repeat(1025));
    texts.push(" ".repeat(2049));
    texts.push("0".repeat(3073));
    let units = [
        "a",
        "I",
        "Ï",
        "ß",
        "ǅ",
        "漢",
        "ㅣ",
        "中",
        "λ",
        "Ω",
        "é",
        "ё",
        "¿",
        "²",
        "१",
        "9",
        "1234",
        "\r",
        "\t",
        " ",
        "\n",
        "\u{3000}",
        "\u{a0}",
        "\u{200d}",
        "\u{301}",
        "\u{20dd}",
        "/",
        "//",
        "!",
        "?",
        ".",
        "__",
        "'s",
        "🦀",
        "👋🏽",
        "</s>",
        "[INST]",
        "<SPECIAL_87>",
        "[/THINK]",
        "[",
        "]",
        "🫠",
        "∞",
        "𐐀",
    ];
    let mut state = 0xb13735u32;
    for n in 0..256 {
        let mut text = String::new();
        for _ in 0..(n % 67 + 3) {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            text.push_str(units[(state >> 8) as usize % units.len()]);
        }
        texts.push(text);
    }
    texts
}

fn u32le(buffer: &mut &[u8]) -> u32 {
    let mut bytes = [0; 4];
    buffer.read_exact(&mut bytes).unwrap();
    u32::from_le_bytes(bytes)
}

#[test]
#[ignore = "requires MOENET_VOCAB_ORACLE, MOENET_TEST_DIR, MOENET_TOKENIZER_NANO and MOENET_TOKENIZER_FLASH"]
fn native_tekken_parity() {
    let dir = path("MOENET_TEST_DIR").join(format!("vocab-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let input = dir.join("requests.bin");
    let texts = corpus();
    let cases: Vec<_> = texts
        .iter()
        .flat_map(|s| {
            [(false, false), (true, false), (false, true), (true, true)]
                .map(|(add, parse)| (s, add, parse))
        })
        .collect();
    let mut bytes = Vec::new();
    bytes.extend((cases.len() as u32).to_le_bytes());
    for &(text, add, parse) in &cases {
        bytes.extend((add as u32).to_le_bytes());
        bytes.extend((parse as u32).to_le_bytes());
        bytes.extend((text.len() as u32).to_le_bytes());
        bytes.extend(text.as_bytes());
    }
    fs::write(&input, bytes).unwrap();
    for family in ["NANO", "FLASH"] {
        let source = path(&format!("MOENET_TOKENIZER_{family}"));
        let tokenizer = Tokenizer::open(&source).unwrap();
        let output = dir.join(format!("{family}.bin"));
        let status = Command::new(path("MOENET_VOCAB_ORACLE"))
            .arg("vocab")
            .arg(vocab_file(&source, &dir))
            .arg(&input)
            .arg(&output)
            .status()
            .unwrap();
        assert!(status.success(), "native oracle failed for {family}");
        let result = fs::read(output).unwrap();
        let mut data = result.as_slice();
        assert_eq!(u32le(&mut data) as usize, cases.len());
        for (index, &(text, add, parse)) in cases.iter().enumerate() {
            let n = u32le(&mut data);
            assert!(n as usize <= text.len() + 1);
            let expected: Vec<_> = (0..n).map(|_| u32le(&mut data)).collect();
            let ids = tokenizer.encode(text, add, parse).unwrap();
            assert_eq!(
                ids, expected,
                "{family} case {index} add={add} parse={parse} {text:?}"
            );
            for render in [true, false] {
                let len = u32le(&mut data) as usize;
                let (expected, rest) = data.split_at(len);
                data = rest;
                assert_eq!(
                    tokenizer.decode(&ids, render).unwrap(),
                    expected,
                    "{family} case {index} render={render}"
                );
            }
        }
        assert!(data.is_empty());
        // A single byte-token can be invalid UTF-8. Splitting or reassembling
        // it must not replace or drop bytes, even when controls are omitted.
        let crab = "🦀".as_bytes();
        let ids: Vec<_> = crab.iter().map(|&b| 1000 + u32::from(b)).collect();
        for cut in 0..=ids.len() {
            let mut raw = tokenizer.decode(&ids[..cut], false).unwrap();
            raw.extend(tokenizer.decode(&ids[cut..], false).unwrap());
            assert_eq!(raw, crab);
        }
        assert!(tokenizer.decode(&[u32::MAX], true).is_err());
        eprintln!(
            "{family} matched {} native tokenizations and both decode modes",
            cases.len()
        );
    }
}
