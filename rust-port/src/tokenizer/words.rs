//! Ordered Tekken-num3 pre-tokenization from llama-vocab.cpp b13735.
//! Match Unicode classes on scalars and pass original UTF-8 slices to BPE.
use super::classes::RUNS;

const OTHER: u8 = 0;
const NUMBER: u8 = 1;
const UPPER: u8 = 2; // Lu or Lt
const LOWER: u8 = 3;
const SHARED: u8 = 4; // Lm or Lo
const MARK: u8 = 5;
const SPACE: u8 = 6;

fn class(c: char) -> u8 {
    if c.is_ascii() {
        return match c {
            'A'..='Z' => UPPER,
            'a'..='z' => LOWER,
            '0'..='9' => NUMBER,
            '\t'..='\r' | ' ' => SPACE,
            _ => OTHER,
        };
    }
    let i = RUNS.partition_point(|&run| (run >> 3) <= c as u32);
    (RUNS[i - 1] & 7) as u8
}

fn word(s: &str) -> usize {
    let mut upper = 0;
    let mut shared = 0;
    for c in s.chars() {
        match class(c) {
            UPPER => upper += c.len_utf8(),
            SHARED | MARK => {
                upper += c.len_utf8();
                shared = upper;
            }
            _ => break,
        }
    }
    let mut end = upper;
    for c in s[upper..].chars() {
        if !matches!(class(c), LOWER | SHARED | MARK) {
            break;
        }
        end += c.len_utf8();
    }
    // The first alternative requires a lowercase, uncased or mark suffix.
    // Greedy backtracking can give back the last uncased character or mark.
    if end == upper && shared != 0 {
        shared
    } else {
        end
    }
}

fn non_number(s: &str, first: char, kind: u8) -> usize {
    let prefix = if matches!(kind, OTHER | SPACE) && !matches!(first, '\r' | '\n') {
        first.len_utf8()
    } else {
        0
    };
    let n = word(&s[prefix..]);
    if n != 0 {
        return prefix + n;
    }
    // Optional literal space, punctuation (including marks), CR/LF/slash.
    let start = usize::from(first == ' ');
    let mut end = start;
    for c in s[start..].chars() {
        if !matches!(class(c), OTHER | MARK) {
            break;
        }
        end += c.len_utf8();
    }
    if end != start {
        return end
            + s[end..]
                .bytes()
                .take_while(|b| matches!(b, b'\r' | b'\n' | b'/'))
                .count();
    }
    // Prefer the last newline in the run. Otherwise leave one whitespace
    // character for a following word unless this is a terminal run.
    let (mut previous, mut last_break, mut end) = (0, 0, 0);
    for c in s.chars() {
        if class(c) != SPACE {
            break;
        }
        previous = end;
        end += c.len_utf8();
        if matches!(c, '\r' | '\n') {
            last_break = end;
        }
    }
    if last_break != 0 {
        last_break
    } else if end < s.len() && previous > 0 {
        previous
    } else {
        end
    }
}

pub(super) fn split<'a>(mut text: &'a str, mut emit: impl FnMut(&'a str)) {
    while let Some(c) = text.chars().next() {
        let kind = class(c);
        if kind == NUMBER {
            // Group from the right in linear time, counting scalars, not bytes.
            let mut count = text.chars().take_while(|&c| class(c) == NUMBER).count();
            while count != 0 {
                let group = (count - 1) % 3 + 1;
                let end = text.chars().take(group).map(char::len_utf8).sum();
                emit(&text[..end]);
                text = &text[end..];
                count -= group;
            }
        } else {
            let end = non_number(text, c, kind);
            debug_assert!(end > 0);
            emit(&text[..end]);
            text = &text[end..];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_tekken_rules() {
        let s = "aHTTPServer_foo  1234567\r\n x ²۳4５!//\n/🦀Rust\t";
        let mut pieces = Vec::new();
        split(s, |part| pieces.push(part));
        assert_eq!(
            pieces,
            [
                "a",
                "HTTPServer",
                "_foo",
                " ",
                " ",
                "1",
                "234",
                "567",
                "\r\n",
                " x",
                " ",
                "²",
                "۳4５",
                "!//\n/",
                "🦀Rust",
                "\t",
            ]
        );
        let mut pieces = Vec::new();
        split("a\u{301}b中XYZ  \n\r  é\u{a0}z", |part| pieces.push(part));
        assert_eq!(
            pieces,
            ["a\u{301}b中", "XYZ", "  \n\r", " ", " é", "\u{a0}z"]
        );
    }
}
