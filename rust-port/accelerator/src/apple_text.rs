//! Messages of Apple's frameworks, before they reach a log or a report.

/// What matters in a diagnostic: the first error, on one line, without
/// folders. A framework can also quote a private file name in the middle,
/// with spaces. Its end can't be found reliably, so such a line is dropped.
pub(super) fn brief(message: &str) -> String {
    const MOST: usize = 240;
    let at = message.find("error:").unwrap_or(0);
    let from = message[..at].rfind('\n').map_or(0, |i| i + 1);
    let mut line = message[from..].lines().next().unwrap_or("");
    if let Some(at) = line.find("error:") {
        if let Some(folder) = line[..at].rfind(['/', '\\']) {
            line = &line[folder + 1..];
        }
    }
    if line.contains(['/', '\\']) {
        return "Metal diagnostic omitted (contains a path)".into();
    }
    let line = line.replace(|c: char| c.is_control(), " ");
    if line.len() <= MOST {
        return line;
    }
    let mut end = MOST - 3;
    while !line.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &line[..end])
}

#[test]
fn diagnostics_are_short_and_name_no_folders() {
    assert_eq!(brief(""), "");
    assert_eq!(brief("out of memory"), "out of memory");
    assert_eq!(
        brief("program_source:1:2: warning: x\n/Users/a b/c.metal:3:4: error: no y\nnote: z"),
        "c.metal:3:4: error: no y"
    );
    assert_eq!(
        brief("error: cannot open /Users/a b/c"),
        "Metal diagnostic omitted (contains a path)"
    );
    assert_eq!(brief("a\tb\u{1b}[0m"), "a b [0m");
    let long = brief(&"ü".repeat(500));
    assert!(long.len() <= 240 && long.ends_with("ü..."));
}
