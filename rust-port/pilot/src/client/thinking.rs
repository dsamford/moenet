//! The thinking text stays in the private turn file. Reports get only numbers
//! that show whether a reply ended going round in circles. Nothing is stopped
//! because of them.
use serde_json::{json, Value};
use std::collections::HashSet;

/// How much of the end is searched, in characters.
const TAIL: usize = 4096;

/// The returned thinking text. Null when the engine left it out, empty only
/// when nothing was generated between the two marks.
pub(super) fn text(message: &Value, tokens: Option<u64>) -> Value {
    let found = ["reasoning_content", "reasoning"]
        .iter()
        .filter_map(|k| message[*k].as_str())
        .find(|s| !s.is_empty());
    match found {
        Some(s) => s.into(),
        None if tokens.is_some_and(|n| n <= 2) => "".into(),
        None => Value::Null,
    }
}

/// Add the derived numbers to a call's public record.
pub(super) fn note(call: &mut Value, thinking: &Value, visible: &str) {
    call["thinkingText"] = match thinking.as_str() {
        None => "missing",
        Some("") => "none",
        Some(_) => "kept",
    }
    .into();
    call["ending"] = match (visible, thinking.as_str()) {
        ("", None | Some("")) => Value::Null,
        ("", Some(s)) => ending("thinking", s),
        (s, _) => ending("answer", s),
    };
}

/// The longest stretch at the end that is one block over and over. A loop
/// with a running counter has no such block but few distinct phrases.
fn ending(part: &str, s: &str) -> Value {
    let mut tail: Vec<char> = s.chars().rev().take(TAIL).collect();
    let (mut block, mut covered) = (0, 0);
    for size in 1..=tail.len() / 2 {
        let same = tail
            .iter()
            .zip(&tail[size..])
            .take_while(|(a, b)| a == b)
            .count();
        // At least twice. The smallest block wins a tie.
        if same >= size && same + size > covered {
            (block, covered) = (size, same + size);
        }
    }
    tail.reverse();
    let last: String = tail.iter().collect();
    let words: Vec<_> = last.split_whitespace().collect();
    let phrases: Vec<_> = words.windows(4).collect();
    let distinct = phrases.iter().collect::<HashSet<_>>().len();
    let repeats = covered.checked_div(block).unwrap_or(0);
    let share = (!phrases.is_empty()).then(|| distinct as f64 / phrases.len() as f64);
    // A hint for whoever reads the answer, not a verdict.
    let same = repeats >= 8 && covered >= TAIL / 4;
    let few = tail.len() == TAIL && share.is_some_and(|s| s < 0.1);
    json!({"part":part,"tailChars":tail.len(),"blockChars":block,"repeats":repeats,
        "repeatedChars":covered,"distinctPhrases":share,"repetitive":same||few})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_loop_is_told_from_long_thinking_without_any_text() {
        let steady: String = (0..3000).map(|n| format!("step {n} ")).collect();
        let open = ending("thinking", &steady);
        assert_eq!(
            (&open["tailChars"], &open["repeats"]),
            (&json!(4096), &json!(0))
        );
        assert_eq!(open["distinctPhrases"], 1.);
        assert_eq!(open["repetitive"], false);
        let round = ending("thinking", &(steady + &"Wait, check again. ".repeat(500)));
        assert_eq!(
            (&round["blockChars"], &round["repeats"]),
            (&json!(19), &json!(215))
        );
        assert!(round["distinctPhrases"].as_f64().unwrap() < 0.01);
        assert_eq!(round["repetitive"], true);
        assert!(!round.to_string().contains("Wait"));
        // The cut may fall inside the block.
        let cut = ending("answer", "start abcdeabcdeabcdeab");
        assert_eq!(
            (&cut["blockChars"], &cut["repeats"]),
            (&json!(5), &json!(3))
        );
        assert_eq!(cut["repeatedChars"], 17);
        assert_eq!(cut["repetitive"], false);
        assert!(ending("answer", "one")["distinctPhrases"].is_null());
    }
    #[test]
    fn missing_thinking_is_not_empty_thinking() {
        let none = json!({});
        assert_eq!(text(&none, Some(2)), "");
        assert!(text(&none, Some(3)).is_null());
        assert!(text(&none, None).is_null());
        assert!(text(&json!({"reasoning_content":""}), Some(900)).is_null());
        assert_eq!(text(&json!({"reasoning":"hm"}), None), "hm");
        for (thinking, visible, finish, said, part) in [
            (json!("hm hm"), "", "length", "kept", json!("thinking")),
            (json!("hm"), "a a a", "length", "kept", json!("answer")),
            (Value::Null, "", "length", "missing", Value::Null),
            (json!("hm"), "x", "stop", "kept", json!("answer")),
        ] {
            let mut call = json!({"finish":finish});
            note(&mut call, &thinking, visible);
            assert_eq!(call["thinkingText"], said);
            assert_eq!(call["ending"]["part"], part);
        }
    }
}
