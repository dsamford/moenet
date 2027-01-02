//! The Nano and Flash chat template at low effort, rendered without an engine.
//! Control tokens come only from this file. Message text stays plain text.
use moenet_reference::tokenizer::Tokenizer;
use serde_json::Value;

/// What the client needs of a vocabulary. Tests use a small stand-in.
pub trait Vocabulary {
    fn control(&self, name: &str) -> Option<u32>;
    fn encode(&self, text: &str) -> Result<Vec<u32>, String>;
    /// Plain bytes of one token. Empty for a control token.
    fn bytes(&self, id: u32) -> Result<Vec<u8>, String>;
}
impl Vocabulary for Tokenizer {
    fn control(&self, name: &str) -> Option<u32> {
        Tokenizer::control(self, name)
    }
    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        Tokenizer::encode(self, text, false, false)
    }
    fn bytes(&self, id: u32) -> Result<Vec<u8>, String> {
        self.decode(&[id], false)
    }
}

enum Piece<'a> {
    Control(&'static str),
    Text(&'a str),
}
pub struct Prompt<'a>(Vec<Piece<'a>>);

/// Turns alternate, start with a user and end with a user.
pub fn render(messages: &[Value]) -> Result<Prompt<'_>, String> {
    use Piece::{Control, Text};
    if messages.len().is_multiple_of(2) {
        return Err("A prompt must end with a user turn".into());
    }
    let mut out = vec![
        Control("<s>"),
        Control("[MODEL_SETTINGS]"),
        Text(r#"{"reasoning_effort": "low"}"#),
        Control("[/MODEL_SETTINGS]"),
    ];
    for (i, m) in messages.iter().enumerate() {
        let text = m["content"].as_str().ok_or("Missing message text")?;
        if m["role"] != ["user", "assistant"][i % 2] {
            return Err("Turns must alternate".into());
        }
        if i % 2 == 0 {
            out.extend([Control("[INST]"), Text(text), Control("[/INST]")]);
        } else {
            out.extend([Text(text), Control("</s>")]);
        }
    }
    Ok(Prompt(out))
}

impl Prompt<'_> {
    pub fn text(&self) -> String {
        self.0
            .iter()
            .map(|p| match p {
                Piece::Control(s) => *s,
                Piece::Text(s) => *s,
            })
            .collect()
    }
    pub fn ids(&self, vocab: &dyn Vocabulary) -> Result<Vec<u32>, String> {
        let mut out = vec![];
        for p in &self.0 {
            match p {
                Piece::Control(s) => out.push(vocab.control(s).ok_or("Missing control token")?),
                Piece::Text(s) => out.extend(vocab.encode(s)?),
            }
        }
        Ok(out)
    }
}

/// Generated token IDs split like the native service counts them. Thinking
/// includes its two marks. Other control tokens include the end token.
pub struct Split {
    pub visible: u64,
    pub reasoning: u64,
    pub control: u64,
    pub text: Vec<u8>,
    pub ended: bool,
}
pub fn split(vocab: &dyn Vocabulary, ids: &[u32]) -> Result<Split, String> {
    let id = |s| vocab.control(s).ok_or("Missing control token");
    let (open, close, end) = (id("[THINK]")?, id("[/THINK]")?, id("</s>")?);
    let mut out = Split {
        visible: 0,
        reasoning: 0,
        control: 0,
        text: vec![],
        ended: ids.last() == Some(&end),
    };
    let mut thinking = false;
    for &id in ids {
        if id == open || id == close {
            thinking = id == open;
            out.reasoning += 1;
            continue;
        }
        let bytes = vocab.bytes(id)?;
        if bytes.is_empty() {
            out.control += 1;
        } else if thinking {
            out.reasoning += 1;
        } else {
            out.visible += 1;
            out.text.extend(bytes);
        }
    }
    Ok(out)
}
