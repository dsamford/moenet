//! Independent, greedy full-target answer capture. No generated text is executed.
use moenet_reference::{gguf::Gguf, load::Limits, tokenizer::Tokenizer, CpuPool, Family, Target};
use serde_json::{json, Value};
use std::{
    error::Error,
    io::{self, BufRead, Write},
    path::Path,
    time::Instant,
};

fn capture(model: &Path) -> Result<(), Box<dyn Error>> {
    let limits = Limits {
        capacity: 4096,
        max_rows: 16,
        max_rollback: 7,
        max_bytes: 16384 << 20,
    };
    let tokenizer = Tokenizer::open(model)?;
    let mut target = Target::streamed(Family::Nano, vec![Gguf::open_mapped(model)?], limits)?
        .with_overlap(true)?
        .with_page_budget(512 << 20)?
        .with_ggml_products()?;
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let case: Value = serde_json::from_str(&line?)?;
        let prompt = case["prompt"].as_str().ok_or("missing prompt")?;
        let cap = case["cap"].as_u64().ok_or("missing cap")? as usize;
        let normal_chat = case["normalChat"].as_bool().unwrap_or(false);
        if !(1..=2048).contains(&cap) {
            return Err("invalid cap".into());
        }
        let input = tokenizer.prompt(prompt)?;
        let suffix: &[u32] = if normal_chat { &[4] } else { &[4, 34, 35] };
        if !input.starts_with(&[1, 36]) || !input.ends_with(suffix) || !input.contains(&3) {
            return Err("wrong chat template".into());
        }
        target.reset();
        let start = Instant::now();
        let ids = target.generate(&input, cap, tokenizer.eog())?;
        let ms = start.elapsed().as_millis();
        // Decode only the visible suffix of a complete, unambiguous block.
        // A truncated or malformed block yields no answer tokens.
        let generated = ids.len();
        let done = ids.last().is_some_and(|id| tokenizer.eog().contains(id));
        let ids: &[u32] = if normal_chat {
            match ids.split_first() {
                Some((34, rest)) => match rest.iter().position(|&t| t < 1000) {
                    Some(i) if rest[i] == 35 => &rest[i + 1..],
                    _ => &[],
                },
                _ => &[],
            }
        } else {
            &ids
        };
        if ids.iter().any(|id| *id < 1000 && *id != 2) {
            return Err("unexpected non-answer control".into());
        }
        let answer = String::from_utf8(tokenizer.decode(&ids, false)?)?;
        writeln!(
            out,
            "{}",
            json!({"id":case["id"],"input":input,"ids":ids,"generated":generated,"done":done,"ms":ms,"answer":answer})
        )?;
        out.flush()?;
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args_os().nth(1).ok_or("missing checkpoint")?;
    let threads = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "8".to_string())
        .parse()?;
    CpuPool::new(threads)?.run(|| capture(Path::new(&path)).map_err(|e| e.to_string()))?;
    Ok(())
}
