use super::json::quote;
use super::*;
use std::collections::HashMap;

/// Every byte is a token, then some longer ones, then controls.
struct Small {
    texts: Vec<Vec<u8>>,
    controls: HashMap<String, u32>,
}
impl Small {
    fn new() -> Self {
        let mut texts: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        for s in [
            "ab",
            "abc",
            "\": \"",
            "\"},",
            "12",
            " {\"",
            "é",
            "\u{1f600}",
            "```",
            "\n\n",
        ] {
            texts.push(s.into());
        }
        texts.push(vec![0xf0, 0x9f]);
        let controls = [
            ("</s>", 300),
            ("[THINK]", 301),
            ("[/THINK]", 302),
            ("[TOOL_CALLS]", 303),
            ("[ARGS]", 304),
        ];
        Self {
            texts,
            controls: controls.map(|(s, i)| (s.to_string(), i)).into(),
        }
    }
}
impl Vocabulary for Small {
    fn size(&self) -> usize {
        305
    }
    fn text(&self, id: u32) -> Option<&[u8]> {
        self.texts.get(id as usize).map(|t| &t[..])
    }
    fn ends(&self, id: u32) -> bool {
        id == 300
    }
    fn named(&self, text: &str) -> Option<u32> {
        self.controls.get(text).copied()
    }
    fn split(&self, text: &str) -> Vec<u32> {
        text.bytes().map(u32::from).collect()
    }
}

/// Whether the grammar accepts exactly this text.
fn follow(g: &Grammar, text: &str) -> Result<bool, Error> {
    let (mut m, mut at) = (g.matcher.clone(), g.start);
    for &b in text.as_bytes() {
        m.left = POSITION_WORK;
        at = m.step(at, b)?;
    }
    Ok(m.ends(at))
}
fn fits(g: &Grammar, text: &str) -> bool {
    follow(g, text).unwrap()
}
fn gbnf(text: &str) -> Grammar {
    Grammar::gbnf(text, &Small::new()).unwrap()
}
#[track_caller]
fn check(text: &str, yes: &[&str], no: &[&str]) {
    let g = gbnf(text);
    for s in yes {
        assert!(fits(&g, s), "{s:?} should fit {text}");
    }
    for s in no {
        assert!(!fits(&g, s), "{s:?} should not fit {text}");
    }
}

#[test]
fn gbnf_forms() {
    check(
        "root ::= \"a\" | \"bc\" # note\n",
        &["a", "bc"],
        &["", "b", "abc"],
    );
    check(
        "root ::= [a-c^-]{2,3}",
        &["ab", "^-", "abc"],
        &["a", "abca", "ad"],
    );
    check(
        "root ::= [^a\\n]+",
        &["é", "\u{1f600}x", "b"],
        &["", "a", "b\n"],
    );
    check(
        "root ::= (\"ab\"? \"c\")*",
        &["", "c", "abcc"],
        &["ab", "abab"],
    );
    check("root ::= \"ab\"{2}", &["abab"], &["ab", "ababab", "abb"]);
    check(
        "root ::= x{0} \"a\"{1,}\nx ::= \"b\"",
        &["a", "aaa"],
        &["", "ba"],
    );
    check(
        "root ::= \"\\x41\\u00e9\\U0001F600\\\"\\\\\"",
        &["Aé\u{1f600}\"\\"],
        &["A"],
    );
    check("root ::= (\n\"a\" |\n\"b\"\n)\n\n", &["a", "b"], &["ab"]);
    check("root ::= . .", &["éé", "\n\n"], &["é", "abc"]);
    check(
        "root ::= \"(\" root \")\" | \"\"",
        &["", "()", "((()))"],
        &["(", "(()"],
    );
    check(
        "root ::= x \"a\"{3}\nx ::= \"a\" x |",
        &["aaa", "aaaaaaa"],
        &["aa"],
    );
}
#[test]
fn empty_rounds_end() {
    check(
        "root ::= (\"a\"? \"b\"?){2,3} \"c\"",
        &["c", "ac", "bac", "ababac"],
        &["abababab", "ababababc"],
    );
    check("root ::= ((\"a\"*)*)* \"c\"", &["c", "aac"], &["a"]);
    check(
        "root ::= (\"a\" | \"aa\"){2,3}",
        &["aa", "aaa", "aaaaaa"],
        &["a", "aaaaaaa"],
    );
    check(
        "root ::= (x{2}){2}\nx ::= \"a\" | \"bb\"",
        &["aaaa", "abbabb"],
        &["aaa", "aaaaa"],
    );
}
#[test]
fn bad_grammars_are_refused() {
    let v = Small::new();
    for text in [
        "",
        "root",
        "root ::= (",
        "root ::= x",
        "x ::= \"a\"",
        "root ::= \"a",
        "root ::= [a",
        "root ::= *",
        "root ::= \"\"*",
        "root ::= \"a\"{2,1}",
        "root ::= \"a\"{,2}",
        "root ::= \"\\q\"",
        "root ::= \"\\x4\"",
        "root ::= <nothing>",
        "root ::= <[5-2]>",
        "root ::= \"a\" )",
        "root = \"a\"",
        "root ::= \"\\UFFFFFFFF\"",
        "root ::= root \"a\" | \"b\"",
        "root ::= x root\nx ::= \"a\"?",
        "root ::= \"\"",
        "root ::= <[999999]>",
        "root ::= \"a\"{9999999}",
        "root ::= y\ny ::= z*\nz ::= \"\" y \"a\"",
    ] {
        assert!(
            matches!(Grammar::gbnf(text, &v), Err(Error::Grammar(_))),
            "{text}"
        );
    }
    let deep = format!("root ::= {}\"a\"{}", "(".repeat(500), ")".repeat(500));
    assert!(Grammar::gbnf(&deep, &v).is_err());
    assert!(Grammar::gbnf(&"#".repeat(MAX_TEXT + 1), &v).is_err());
    let Err(Error::Grammar(m)) = Grammar::gbnf("root ::= \"a\"\nx ::= (\"b\"", &v) else {
        panic!()
    };
    assert_eq!(m, "expecting ) at line 2, column 11");
}

fn rules(spec: &str) -> Result<Rules, Error> {
    let spec: Spec = serde_json::from_str(spec).unwrap();
    Ok(spec.rules(Arc::new(Small::new()))?.unwrap())
}
/// Scores with these tokens above all others, in this order.
fn scores(order: &[u32]) -> Vec<u8> {
    let mut row = vec![-9f32; 303];
    for (i, &t) in order.iter().enumerate() {
        row[t as usize] = 5. - i as f32;
    }
    row.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn choose(c: &mut Constraint, at: usize, order: &[u32]) -> Result<u32, Error> {
    c.choose(order[0], at, &mut || Ok::<_, Error>(scores(order)))
}
const A: u32 = b'a' as u32;
const B: u32 = b'b' as u32;
const X: u32 = b'x' as u32;
const END: u32 = 300;
const THINK: u32 = 301;
const ANSWER: u32 = 302;

#[test]
fn named_tokens() {
    let r = rules(
        r#"{"grammar":"root ::= <[301]> [a-z]* <[302]> | \"<\" !<[301]>","constrain":"all"}"#,
    )
    .unwrap();
    let mut c = r.answer(&[]);
    assert!(!c.fits(ANSWER).unwrap());
    c.accept(THINK).unwrap();
    c.accept(256).unwrap();
    // The name of a control token is not text, and its text is not the token.
    assert!(!c.fits(b'[' as u32).unwrap() && !c.fits(END).unwrap());
    c.accept(ANSWER).unwrap();
    assert!(c.must_end() && c.complete());
    let mut c = r.answer(&[]);
    c.accept(b'<' as u32).unwrap();
    assert!(
        !c.fits(THINK).unwrap()
            && !c.fits(ANSWER).unwrap()
            && !c.fits(END).unwrap()
            && c.fits(A).unwrap()
    );
}
#[test]
fn the_best_allowed_token() {
    let mut c = rules(r#"{"grammar":"root ::= \"ab\" \"c\"?"}"#)
        .unwrap()
        .answer(&[]);
    assert_eq!(choose(&mut c, 9, &[END, X, 256, A]), Ok(256));
    c.accept(256).unwrap();
    assert_eq!(choose(&mut c, 10, &[X, B, END]), Ok(END));
    let counts = c.counts();
    assert_eq!((counts.checked, counts.replaced), (2, 2));
    // Its own choice stays, and nobody asks for the scores.
    let mut c = rules(r#"{"grammar":"root ::= \"ab\""}"#)
        .unwrap()
        .answer(&[]);
    assert_eq!(
        c.choose(A, 9, &mut || -> Result<Vec<u8>, Error> { panic!() }),
        Ok(A)
    );
    // Candidates for a second draw.
    let mut c = rules(r#"{"grammar":"root ::= [abc]+"}"#)
        .unwrap()
        .answer(&[]);
    let row: Vec<f32> = scores(&[X, B, END, A, 256])
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(c.ranked(9, &row, 2, f32::NEG_INFINITY).unwrap(), [B, A]);
    assert_eq!(c.ranked(9, &row, 9, 1.).unwrap(), [B, A, 256]);
}
#[test]
fn a_batch_is_checked_in_order() {
    let mut c = rules(r#"{"grammar":"root ::= \"aabb\""}"#)
        .unwrap()
        .answer(&[]);
    assert_eq!(c.keep(&[A, A, B, A, B]), Ok(3));
    assert_eq!(c.keep(&[X]), Ok(0));
    for (i, want) in [A, A, B].into_iter().enumerate() {
        assert_eq!(choose(&mut c, 40 + i, &[want]), Ok(want));
    }
    assert_eq!(choose(&mut c, 43, &[X, B]), Ok(B));
    for t in [A, A, B, B] {
        c.accept(t).unwrap();
    }
    assert_eq!(c.keep(&[A, END]), Ok(0));
    assert_eq!(c.keep(&[END, END, A]), Ok(0));
    assert_eq!(choose(&mut c, 44, &[X]), Ok(END));
    // Choosing alone changes nothing that was accepted.
    let mut c = rules(r#"{"grammar":"root ::= \"ab\""}"#)
        .unwrap()
        .answer(&[]);
    assert_eq!(choose(&mut c, 7, &[A]), Ok(A));
    assert_eq!(choose(&mut c, 7, &[B, A]), Ok(A));
}
#[test]
fn thinking_is_free() {
    let r = rules(r#"{"grammar":"root ::= \"ab\""}"#).unwrap();
    let mut c = r.answer(&[1, 5]);
    c.accept(THINK).unwrap();
    for t in [X, B, THINK] {
        c.accept(t).unwrap();
    }
    assert!(!c.fits(END).unwrap() && !c.complete());
    c.accept(ANSWER).unwrap();
    assert!(!c.fits(X).unwrap() && !c.fits(THINK).unwrap());
    // Opened or closed by the prompt.
    assert!(r.answer(&[THINK, 5]).fits(X).unwrap());
    assert!(!r.answer(&[THINK, 5, ANSWER]).fits(X).unwrap());
    let all = rules(r#"{"grammar":"root ::= \"ab\"","constrain":"all"}"#).unwrap();
    assert!(!all.answer(&[THINK, 5]).fits(X).unwrap());
    assert!(!all.answer(&[]).fits(THINK).unwrap());
}
#[test]
fn triggers() {
    let of = |t: &str| {
        rules(&format!(
            r#"{{"grammar":"root ::= (\"<\" <[302]>? | <[302]>) \"ab\" [xy]","grammar_triggers":[{t}]}}"#
        ))
    };
    let feed = |c: &mut Constraint, s: &str| s.bytes().try_for_each(|b| c.accept(b as u32));
    let mut c = of(r#""<ab""#).unwrap().answer(&[]);
    feed(&mut c, "anything <a <").unwrap();
    assert!(c.fits(END).unwrap());
    c.accept(256).unwrap();
    assert!(!c.fits(END).unwrap() && !c.fits(A).unwrap());
    c.accept(X).unwrap();
    assert!(c.must_end());
    // A token that completes the word but goes on wrongly does not fit.
    let mut c = of(r#""<a""#).unwrap().answer(&[]);
    feed(&mut c, "<").unwrap();
    assert!(!c.fits(257).unwrap() && c.fits(256).unwrap() && c.fits(X).unwrap());
    let mut c = of("302").unwrap().answer(&[]);
    feed(&mut c, "q<ab").unwrap();
    c.accept(ANSWER).unwrap();
    assert!(!c.fits(X).unwrap() && c.fits(256).unwrap());
    let mut c = of(r#"{"pattern":"<[a-c]{1,2}"}"#).unwrap().answer(&[]);
    feed(&mut c, "<<").unwrap();
    assert!(!c.fits(b'c' as u32).unwrap());
    feed(&mut c, "a").unwrap();
    assert!(!c.fits(END).unwrap() && c.fits(B).unwrap());
    for bad in [
        r#""""#,
        r#""zz""#,
        "301",
        "999",
        r#"{"pattern":"a*"}"#,
        r#"{"pattern":"^<"}"#,
        r#"{"pattern":"<a+"}"#,
    ] {
        assert!(of(bad).is_err(), "{bad}");
    }
}
#[test]
fn requests() {
    for ok in [
        r#"{"json_schema":{"type":"integer"}}"#,
        r#"{"response_format":{"type":"json_object"}}"#,
        r#"{"response_format":{"type":"json_schema","json_schema":{"name":"x","strict":true,"schema":{"type":"integer"}}}}"#,
        r#"{"json_schema":{"type":"integer"},"response_format":{"type":"text"}}"#,
    ] {
        assert!(rules(ok).is_ok(), "{ok}");
    }
    for bad in [
        r#"{"grammar":""}"#,
        r#"{"grammar":"root ::= \"a\"","json_schema":{}}"#,
        r#"{"json_schema":1}"#,
        r#"{"response_format":{"type":"xml"}}"#,
        r#"{"response_format":{"type":"json_schema"}}"#,
        r#"{"response_format":{"type":"json_schema","json_schema":{}}}"#,
        r#"{"response_format":{"type":"text"},"grammar_triggers":["a"]}"#,
        r#"{"constrain":"none"}"#,
        r#"{"lenient":true}"#,
    ] {
        assert!(rules(bad).is_err(), "{bad}");
    }
    let none: Spec = serde_json::from_str(r#"{"response_format":{"type":"text"}}"#).unwrap();
    assert!(none.rules(Arc::new(Small::new())).unwrap().is_none());
    let r = rules(r#"{"json_schema":{"unevaluatedItems":false,"type":"null"},"lenient":true}"#)
        .unwrap();
    assert_eq!(r.ignored, ["unevaluatedItems"]);
}
#[test]
fn hostile_grammars_hit_a_limit() {
    for text in [
        "root ::= (x x | x)* \"b\"\nx ::= \"a\" x \"a\" | \"a\" | x2\nx2 ::= \"a\" (x | x2) \"a\" \"a\" | \"a\"",
        "root ::= ((((\"a\" | \"aa\"){1,999} ){1,999}){1,999}){1,999} \"b\"",
        "root ::= \"a\" root \"a\" | \"a\" root \"b\" | \"a\" root \"c\" | \"a\"",
    ] {
        let mut c = rules(&serde_json::json!({ "grammar": text }).to_string()).unwrap().answer(&[]);
        let began = std::time::Instant::now();
        let end = (0..5000).find_map(|_| c.accept(A).err());
        assert!(matches!(end, Some(Error::Limit(_))));
        assert!(began.elapsed().as_secs() < 30);
    }
}
#[test]
fn old_states_are_dropped_without_a_trace() {
    // Every pair of brackets makes new frames.
    let g = gbnf("root ::= x*\nx ::= \"(\" x{0,3} \")\" | [a-z]{1,999999}");
    let (mut a, mut b) = (g.matcher.clone(), g.matcher.clone());
    let (mut at, mut plain) = (g.start, g.start);
    let (mut z, mut taken) = (1u64, 0);
    for i in 0..20_000u64 {
        z = z.wrapping_mul(6364136223846793005).wrapping_add(i | 1);
        let t = b"())0"[(z >> 60) as usize % 4];
        (a.left, b.left) = (POSITION_WORK, POSITION_WORK);
        let (x, y) = (a.step(at, t).unwrap(), b.step(plain, t).unwrap());
        assert_eq!(x == DEAD, y == DEAD);
        if x != DEAD {
            (at, plain) = (x, y);
            taken += 1;
        }
        if i % 97 == 0 {
            at = a.compact(at);
        }
        assert_eq!(a.ends(at), b.ends(plain));
    }
    assert!(taken > 5000);
}

#[track_caller]
fn schema(text: &str, yes: &[&str], no: &[&str]) {
    let standard = Schema {
        standard: true,
        ..Schema::default()
    };
    checked(text, standard, yes, no);
}
#[track_caller]
fn checked(text: &str, options: Schema, yes: &[&str], no: &[&str]) {
    let (g, _) =
        Grammar::schema(text, options, &Small::new()).unwrap_or_else(|e| panic!("{text}: {e}"));
    for s in yes {
        assert!(fits(&g, s), "{s} should fit {text}");
    }
    for s in no {
        assert!(!fits(&g, s), "{s} should not fit {text}");
    }
}
#[test]
fn schema_values() {
    schema(
        "true",
        &[
            "1",
            " {\"a\" : [ 1,{}, null]} ",
            "\"\\ud83d\\ude00 é\"",
            "-0.5e-7",
        ],
        &["", "01", "{a:1}", "[1,]", "\"\\ud83d\"", "\"\n\""],
    );
    schema(
        r#"{"type":"integer"}"#,
        &["0", "-12"],
        &["1.5", "1.0", "01", "\"1\"", "1e3"],
    );
    schema(
        r#"{"type":["null","boolean"]}"#,
        &["null", "true"],
        &["0", "nul"],
    );
    schema(
        r#"{"enum":["a\"b",1,null,{"x":[1],"y":2}]}"#,
        &[r#""a\"b""#, "1", "null", r#"{"y": 2, "x": [1]}"#],
        &["2", "\"a\"", "{}"],
    );
    schema(
        r#"{"enum":["a",1,2],"type":"integer","minimum":2}"#,
        &["2"],
        &["1", "\"a\""],
    );
    schema(
        r#"{"enum":["ab","abc","x"],"minLength":2,"pattern":"^a"}"#,
        &["\"ab\"", "\"abc\""],
        &["\"x\""],
    );
    schema(
        r#"{"not":{"type":"null"},"maxLength":3}"#,
        &["\"abc\""],
        &["null", "1"],
    );
}
#[test]
fn schema_numbers() {
    schema(
        r#"{"type":"integer","minimum":7,"maximum":1203}"#,
        &["7", "10", "999", "1000", "1203"],
        &["6", "1204", "0", "007", "2000", "-7"],
    );
    schema(
        r#"{"type":"integer","minimum":-15,"exclusiveMaximum":3}"#,
        &["-15", "-9", "0", "2"],
        &["-16", "3", "-20", "15"],
    );
    schema(
        r#"{"type":"integer","exclusiveMinimum":1.5}"#,
        &["2", "10", "99999"],
        &["1", "0", "-3"],
    );
    schema(
        r#"{"type":"integer","maximum":-20}"#,
        &["-20", "-21", "-100"],
        &["-19", "-3", "0", "20"],
    );
    schema(
        r#"{"type":"number","minimum":0.25,"maximum":1}"#,
        &["0.25", "0.3", "0.250", "1", "1.0", "0.9999"],
        &["0.2", "0", "1.01", "1.5", "0.249", "-0.5"],
    );
    schema(
        r#"{"type":"number","exclusiveMinimum":0}"#,
        &["0.01", "1", "12.5"],
        &["0", "0.0", "0.00", "-1"],
    );
    schema(
        r#"{"type":"number","exclusiveMaximum":0.1,"minimum":-1.5}"#,
        &["0.09", "0", "-1.5", "-1.4"],
        &["0.1", "0.10", "-1.51", "-2"],
    );
    schema(
        r#"{"type":"integer","multipleOf":7}"#,
        &["0", "7", "-21", "700"],
        &["8", "17"],
    );
    schema(
        r#"{"type":"integer","multipleOf":250,"minimum":1,"maximum":900}"#,
        &["250", "750"],
        &["0", "1000", "300"],
    );
    schema(
        r#"{"type":"number","multipleOf":0.01}"#,
        &["1.25", "3", "0.5"],
        &["1.255"],
    );
    schema(
        r#"{"type":"integer","minimum":5,"exclusiveMinimum":true}"#,
        &["6"],
        &["5"],
    );
}
#[test]
fn schema_strings() {
    schema(
        r#"{"type":"string","minLength":2,"maxLength":3}"#,
        &["\"ab\"", "\"é\u{1f600}\\n\""],
        &["\"a\"", "\"abcd\"", "\"\\u00e9\""],
    );
    schema(
        r#"{"type":"string","pattern":"^[A-Z]{2}-\\d+$"}"#,
        &["\"AB-12\"", "\"\\u0041B-1\""],
        &["\"AB-\"", "\"xAB-1\"", "\"AB-1x\""],
    );
    schema(
        r#"{"type":"string","pattern":"a.b"}"#,
        &["\"a\\\"b\"", "\"xxacbxx\"", "\"\\\\a\\\\b\""],
        &["\"ab\"", "\"a\"b\"", "\"a\\nb\""],
    );
    schema(
        r#"{"type":"string","pattern":"^(ab|c|)$|^x$"}"#,
        &["\"ab\"", "\"\"", "\"x\""],
        &["\"abc\""],
    );
    schema(
        r#"{"type":"string","pattern":"^[a-z_]+$","maxLength":4}"#,
        &["\"a_b\"", "\"abcd\""],
        &["\"\"", "\"abcde\""],
    );
    schema(
        r#"{"type":"string","pattern":"^[^\"\\\\\\s]+$"}"#,
        &["\"a'é\""],
        &["\"a b\"", "\"\\\"\"", "\"\\\\\"", "\"\\u0022\"", "\"\\t\""],
    );
    for (f, yes, no) in [
        (
            "date",
            &["2024-02-29", "2000-02-29", "2023-12-31"][..],
            &["2023-02-29", "1900-02-29", "2024-04-31", "2024-13-01"][..],
        ),
        (
            "date-time",
            &["2024-01-02T03:04:05Z", "2024-01-02T03:04:05.123+01:00"],
            &["2024-01-02", "2024-01-02T25:00:00Z", "2024-01-02T03:04:05"],
        ),
        ("time", &["23:59:59Z"], &["24:00:00Z", "12:00"]),
        (
            "duration",
            &["P1D", "P1Y2M3DT4H5M6S", "PT5M", "P3W"],
            &["P", "PT", "1D", "P1D2M", "P1W1D"],
        ),
        (
            "uuid",
            &["123e4567-e89b-12d3-a456-426614174000"],
            &["123e4567e89b12d3a456426614174000"],
        ),
        (
            "ipv4",
            &["0.0.0.0", "255.249.199.9"],
            &["256.1.1.1", "1.1.1", "01.1.1.1"],
        ),
        (
            "ipv6",
            &[
                "::",
                "::1",
                "1:2:3:4:5:6:7:8",
                "fe80::1:2",
                "1::",
                "1:2:3:4:5:6:7::",
                "::2:3:4:5:6:7:8",
            ],
            &[
                "1:2:3",
                ":::",
                "1::2::3",
                "1:2:3:4:5:6:7:8:9",
                "12345::",
                ":1",
            ],
        ),
        (
            "hostname",
            &["a", "a-b.example.com"],
            &["-a", "a..b", "a-", "a_b"],
        ),
        (
            "email",
            &["a.b+c@example.com"],
            &["a", "a@", ".a@b.c", "a b@c.d"],
        ),
        (
            "uri",
            &[
                "https://example.com/a/b?c=d#e",
                "mailto:a@b.c",
                "http://a:80",
            ],
            &["example.com", "http://a b", "http://a/%zz"],
        ),
    ] {
        let q = |l: &[&str]| l.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>();
        let (yes, no) = (q(yes), q(no));
        schema(
            &format!(r#"{{"type":"string","format":"{f}"}}"#),
            &yes.iter().map(|s| &s[..]).collect::<Vec<_>>(),
            &no.iter().map(|s| &s[..]).collect::<Vec<_>>(),
        );
    }
}
#[test]
fn schema_lists() {
    schema(
        r#"{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":3}"#,
        &["[1]", "[ 1 , 2,\n3 ]"],
        &["[]", "[1,2,3,4]", "[\"a\"]", "[1,]"],
    );
    schema(
        r#"{"prefixItems":[{"type":"integer"},{"type":"string"}],"items":{"type":"null"}}"#,
        &["[]", "[1]", "[1,\"a\"]", "[1,\"a\",null,null]"],
        &["[\"a\"]", "[1,null]", "[1,\"a\",1]"],
    );
    schema(
        r#"{"prefixItems":[{"type":"integer"},{"type":"string"}],"items":false,"minItems":2}"#,
        &["[1,\"a\"]"],
        &["[1]", "[1,\"a\",2]"],
    );
    schema(
        r#"{"items":[{"type":"integer"}],"additionalItems":{"type":"null"},"maxItems":2}"#,
        &["[1,null]", "[]"],
        &["[1,null,null]", "[1,1]"],
    );
    schema(
        r#"{"items":{"enum":["a","b","c"]},"uniqueItems":true,"minItems":2}"#,
        &["[\"b\",\"a\"]", "[\"c\",\"a\",\"b\"]"],
        &["[\"a\"]", "[\"a\",\"a\"]", "[\"a\",\"b\",\"c\",\"a\"]"],
    );
    schema(r#"{"items":false}"#, &["[]"], &["[1]"]);
}
#[test]
fn schema_objects() {
    let abc = r#"{"properties":{"a":{"type":"integer"},"ab":{"type":"string"},"c":{"const":1}},"required":["a","c"]"#;
    schema(
        &format!("{abc}}}"),
        &[
            r#"{"c":1,"a":2}"#,
            r#"{ "a" : 2 , "z\"":[], "c":1,"ab":"x","abc":1}"#,
            r#"{"a":1,"c":1,"":0,"A":1}"#,
        ],
        &[
            r#"{"a":1}"#,
            r#"{"a":1,"c":1,"a":2}"#,
            r#"{"a":1,"c":1,"ab":2}"#,
            r#"{"a":1,"c":1,"\u0061b":2}"#,
            r#"{"a":"x","c":1}"#,
            r#"{"a":1,"c":1,}"#,
        ],
    );
    schema(
        &format!("{abc},\"additionalProperties\":false}}"),
        &[r#"{"ab":"","c":1,"a":2}"#],
        &[r#"{"c":1,"a":2,"z":1}"#, "{}"],
    );
    schema(
        &format!("{abc},\"additionalProperties\":{{\"type\":\"null\"}}}}"),
        &[r#"{"b":null,"c":1,"a":2}"#],
        &[r#"{"c":1,"a":2,"z":1}"#],
    );
    schema(
        &format!("{abc},\"maxProperties\":2}}"),
        &[r#"{"c":1,"a":2}"#],
        &[
            r#"{"ab":"","c":1,"a":2}"#,
            r#"{"c":1,"a":2,"z":1}"#,
            r#"{"ab":"","c":1"#,
        ],
    );
    schema(
        r#"{"type":"object"}"#,
        &["{}", r#"{"a":{"b":[1]}}"#],
        &["[]", "1"],
    );
    schema(
        r#"{"additionalProperties":{"type":"integer"},"minProperties":1,"maxProperties":2}"#,
        &[r#"{"a":1}"#, r#"{"a":1,"b":2}"#],
        &["{}", r#"{"a":1,"b":2,"c":3}"#, r#"{"a":"x"}"#],
    );
    schema(
        r#"{"propertyNames":{"enum":["x","y"]},"additionalProperties":{"type":"integer"}}"#,
        &["{}", r#"{"y":1,"x":2}"#],
        &[r#"{"z":1}"#, r#"{"x":1,"x":1}"#],
    );
    schema(
        r#"{"propertyNames":{"pattern":"^[a-z]+$"}}"#,
        &[r#"{"ab":1}"#],
        &[r#"{"A":1}"#],
    );
    schema(
        r#"{"patternProperties":{"^x-":{"type":"integer"}},"additionalProperties":false}"#,
        &[r#"{"x-a":1}"#, "{}"],
        &[r#"{"y":1}"#, r#"{"x-a":"b"}"#],
    );
    schema(
        r#"{"properties":{"a":false,"b":{}}}"#,
        &[r#"{"b":1}"#, "{}"],
        &[r#"{"a":1}"#],
    );
}
#[test]
fn schema_parts() {
    schema(
        r##"{"$ref":"#/$defs/n","$defs":{"n":{"properties":{"v":{"type":"integer"},"next":{"anyOf":[{"$ref":"#/$defs/n"},{"type":"null"}]}},"required":["v","next"],"additionalProperties":false}}}"##,
        &[r#"{"v":1,"next":{"next":null,"v":2}}"#],
        &[r#"{"v":1}"#, r#"{"v":1,"next":{"v":2}}"#],
    );
    schema(
        r#"{"allOf":[{"properties":{"a":{"type":"integer"}},"required":["a"]},{"properties":{"a":{"minimum":5},"b":{"type":"null"}},"required":["b"]}]}"#,
        &[r#"{"b":null,"a":5}"#],
        &[r#"{"a":5}"#, r#"{"b":null,"a":4}"#],
    );
    schema(
        r#"{"type":"object","properties":{"k":{"type":"string"}},"anyOf":[{"required":["k"]},{"required":["l"]}]}"#,
        &[r#"{"k":"a"}"#, r#"{"l":1}"#],
        &["{}", r#"{"k":1}"#, r#"{"l":1,"k":2}"#],
    );
    schema(
        r#"{"oneOf":[{"type":"integer"},{"type":"string"}]}"#,
        &["1", "\"a\""],
        &["null"],
    );
    schema(
        r#"{"oneOf":[{"properties":{"t":{"const":"a"},"x":{"type":"integer"}},"required":["t","x"]},{"properties":{"t":{"const":"b"}},"required":["t"]}]}"#,
        &[r#"{"x":1,"t":"a"}"#, r#"{"t":"b"}"#],
        &[r#"{"t":"a"}"#, r#"{"t":"c"}"#],
    );
    // A part that can't be satisfied must not become a dead end.
    schema(
        r#"{"properties":{"a":{"type":"integer","minimum":3,"maximum":2},"b":{}}}"#,
        &[r#"{"b":1}"#],
        &["{\"a"],
    );
    schema(
        r##"{"anyOf":[{"type":"null"},{"$ref":"#"},{"type":"array","items":{"$ref":"#"}}]}"##,
        &["null", "[[],[null]]"],
        &["1"],
    );
}
#[test]
fn schemas_are_refused_by_name() {
    let v = Small::new();
    for (text, why) in [
        ("{", "not valid JSON at line 1, column 1"),
        (r#"{"type":"text"}"#, "unknown type"),
        (
            r#"{"if":{"uniqueItems":true},"then":{"minItems":1}}"#,
            "if is not supported here",
        ),
        (
            r#"{"contains":{},"maxContains":2}"#,
            "maxContains is not supported here",
        ),
        (
            r#"{"oneOf":[{"type":"integer"},{"type":"number","multipleOf":1}]}"#,
            "oneOf with parts that can both hold is not supported here",
        ),
        (r##"{"$ref":"#/$defs/x"}"##, "$ref names nothing"),
        (
            r#"{"$ref":"http://x"}"#,
            "$ref can only name a part of the same schema",
        ),
        (
            r#"{"items":{},"uniqueItems":true}"#,
            "uniqueItems without a list of values is not supported here",
        ),
        (r#"{"a":1,"a":2}"#, "not valid JSON at line 1, column 13"),
        (r#"{"minLength":-1}"#, "minLength is not a count"),
    ] {
        match Grammar::schema(text, Schema::default(), &v) {
            Err(Error::Grammar(m)) => assert_eq!(m, format!("schema: {why}"), "{text}"),
            other => panic!("{text}: {:?}", other.map(|g| g.1)),
        }
    }
    for text in [
        "false",
        r#"{"enum":[]}"#,
        r#"{"type":"string","minLength":3,"maxLength":2}"#,
        r##"{"items":{"$ref":"#"},"minItems":1}"##,
        r#"{"pattern":"(?=a)b"}"#,
        r#"{"pattern":"a{3"}"#,
        r#"{"pattern":"("}"#,
        r#"{"pattern":"a\\bc"}"#,
    ] {
        let r = Grammar::schema(text, Schema::default(), &v);
        assert_eq!(r.is_err(), !text.contains("{3"), "{text}");
    }
    let lenient = Schema {
        lenient: true,
        ..Schema::default()
    };
    let (_, ignored) = Grammar::schema(
        r#"{"unevaluatedItems":false,"zz":1,"type":"string","format":"rege"}"#,
        lenient,
        &v,
    )
    .unwrap();
    assert_eq!(ignored, ["format rege", "unevaluatedItems", "zz"]);
    // Unknown ones are notes, and only so many come back.
    let many: Vec<_> = (0..99).map(|i| format!("\"k{i:050}\":1")).collect();
    let text = format!("{{\"requierd\":[\"a\"],\"x-note\":1,{}}}", many.join(","));
    let (_, ignored) = Grammar::schema(&text, Schema::default(), &v).unwrap();
    assert!(ignored.contains(&"requierd".to_string()) && ignored.len() <= 32);
    assert!(ignored.iter().all(|k| k.len() <= 40));
}
#[test]
fn lists_are_complete_by_default() {
    let default = |text: &str, yes: &[&str], no: &[&str]| checked(text, Schema::default(), yes, no);
    default(
        r#"{"properties":{"a":{},"b":{}},"required":["a","c"]}"#,
        &[r#"{"c":1,"a":1}"#, r#"{"a":1,"b":1,"c":1}"#],
        &[r#"{"a":1}"#, r#"{"a":1,"c":1,"d":1}"#],
    );
    for more in ["true", "{}", r#"{"type":"integer"}"#] {
        default(
            &format!(r#"{{"properties":{{"a":{{}}}},"additionalProperties":{more}}}"#),
            &[r#"{"b":1}"#],
            &["1"],
        );
    }
    // Nothing is listed.
    for open in [
        r#"{"type":"object"}"#,
        r#"{"required":["a"]}"#,
        r#"{"properties":{},"type":"object"}"#,
    ] {
        default(open, &[r#"{"a":1,"b":1}"#], &["1"]);
    }
    // The lists of all parts together.
    default(
        r#"{"allOf":[{"properties":{"a":{}}},{"properties":{"b":{}}}]}"#,
        &[r#"{"a":1,"b":1}"#, "{}"],
        &[r#"{"c":1}"#],
    );
    default(
        r#"{"anyOf":[{"properties":{"a":{}}},{"properties":{"b":{}}}]}"#,
        &[r#"{"a":1}"#, r#"{"b":1}"#],
        &[r#"{"a":1,"b":1}"#],
    );
    let pair = r#"{"prefixItems":[{"type":"integer"},{"type":"string"}]"#;
    default(
        &format!("{pair}}}"),
        &["[1,\"a\"]"],
        &["[]", "[1]", "[1,\"a\",1]"],
    );
    default(
        &format!("{pair},\"minItems\":1}}"),
        &["[1]", "[1,\"a\"]"],
        &["[]", "[1,\"a\",1]"],
    );
    default(
        &format!("{pair},\"items\":{{\"type\":\"null\"}}}}"),
        &["[1,\"a\",null]", "[1]"],
        &["[1,\"a\",1]"],
    );
}
#[test]
fn keys_in_order() {
    let ordered = Schema {
        ordered: true,
        ..Schema::default()
    };
    let text =
        r#"{"properties":{"a":{},"b":{},"c":{}},"required":["b"],"additionalProperties":false}"#;
    let (g, _) = Grammar::schema(text, ordered, &Small::new()).unwrap();
    for s in [r#"{"a":1,"b":1}"#, r#"{"b":1,"c":1}"#, r#"{"b":1}"#] {
        assert!(fits(&g, s), "{s}");
    }
    for s in [r#"{"b":1,"a":1}"#, r#"{"a":1,"c"#, "{}"] {
        assert!(!fits(&g, s), "{s}");
    }
}

type Ends = std::collections::BTreeSet<usize>;
/// Every position where this can end, found the slow and obvious way.
/// `known` has the same for the rules so far.
fn ends(e: &program::Expr, known: &[Vec<Ends>], text: &[u8], from: usize) -> Ends {
    use program::Expr::*;
    let after = |e, at: Ends| {
        at.iter()
            .flat_map(|&a| ends(e, known, text, a))
            .collect::<Ends>()
    };
    match e {
        Empty => [from].into(),
        Chars(c) => match text.get(from) {
            Some(&b) if c.iter().any(|r| r.0 <= b as u32 && b as u32 <= r.1) => [from + 1].into(),
            _ => [].into(),
        },
        Seq(all) => all.iter().fold([from].into(), |at, e| after(e, at)),
        Alt(all) => all
            .iter()
            .flat_map(|e| ends(e, known, text, from))
            .collect(),
        Rule(r) => known[*r][from].clone(),
        Repeat(e, min, max) => {
            let (mut at, mut out) = (Ends::from([from]), Ends::new());
            for i in 0..=(*max).min(*min + text.len() as u32 + 1) {
                if i >= *min {
                    out.extend(&at);
                }
                at = after(e, at);
            }
            out
        }
        _ => unreachable!(),
    }
}
fn slow(source: &program::Source, text: &[u8]) -> bool {
    let mut known = vec![vec![Ends::new(); text.len() + 1]; source.rules.len()];
    loop {
        let next: Vec<Vec<Ends>> = source
            .rules
            .iter()
            .map(|e| (0..=text.len()).map(|i| ends(e, &known, text, i)).collect())
            .collect();
        if next == known {
            return known[0][0].contains(&text.len());
        }
        known = next;
    }
}
#[test]
fn random_grammars_match_a_slow_reader() {
    use program::{Expr, Source};
    struct Random(u64);
    impl Random {
        fn below(&mut self, n: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) % n
        }
        fn expr(&mut self, depth: u32) -> Expr {
            let pick = if depth == 0 {
                self.below(4)
            } else {
                self.below(10)
            };
            match pick {
                0..=2 => {
                    let c = 97 + self.below(2) as u32;
                    Expr::Chars(vec![(c, c)])
                }
                3 => Expr::Rule(self.below(3) as usize),
                4 | 5 => Expr::Seq((0..self.below(4)).map(|_| self.expr(depth - 1)).collect()),
                6 | 7 => Expr::Alt(
                    (0..1 + self.below(3))
                        .map(|_| self.expr(depth - 1))
                        .collect(),
                ),
                _ => {
                    let min = self.below(3) as u32;
                    let max = if self.below(3) == 0 {
                        program::UNLIMITED
                    } else {
                        min + self.below(3) as u32
                    };
                    Expr::Repeat(Box::new(self.expr(depth - 1)), min, max)
                }
            }
        }
    }
    let mut r = Random(7);
    let (mut grammars, mut yes, mut no) = (0, 0, 0);
    while grammars < 500 {
        let source = Source {
            rules: (0..3).map(|_| r.expr(3)).collect(),
            objects: vec![],
        };
        let Ok(p) = program::compile(&source, 0) else {
            continue;
        };
        let (mut m, start) = Matcher::new(Arc::new(p)).unwrap();
        grammars += 1;
        for n in 0..63usize {
            // All texts of a and b up to five letters.
            let bits = (n + 1).ilog2();
            let text: Vec<u8> = (0..bits).map(|i| b'a' + ((n + 1) >> i & 1) as u8).collect();
            m.left = POSITION_WORK;
            let Ok(at) = text.iter().try_fold(start, |at, b| m.step(at, *b)) else {
                continue;
            };
            let fits = slow(&source, &text);
            assert_eq!(
                m.ends(at),
                fits,
                "{:?} {:?}",
                String::from_utf8_lossy(&text),
                source.rules
            );
            *if fits { &mut yes } else { &mut no } += 1;
        }
    }
    eprintln!("{yes} fit, {no} do not");
    assert!(yes > 1000 && no > 10_000);
}

/// Decisions of the original llama.cpp engine, from a file. `G Y|N|R|L GRAMMAR`:
/// accepted, refused, refused for left recursion, or left recursion that it
/// did not notice. `S N E TEXT`: the characters that fit, whether the text may
/// end, and the text. All in hex. Two differences are intended: a repeated part
/// that may be empty is no left recursion for us, and what can't be finished is
/// never started, so a text without a possible end may stop fitting earlier.
#[test]
#[ignore = "needs GRAMMAR_CASES"]
fn decisions_match_the_original() {
    let unhex = |s: &str| -> Vec<u8> {
        let s = if s == "-" { "" } else { s };
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    };
    let text = std::fs::read_to_string(std::env::var("GRAMMAR_CASES").unwrap()).unwrap();
    let v = Small::new();
    let mut now: Option<(Grammar, String, bool)> = None;
    let (mut grammars, mut refused, mut strings, mut limits) = (0, 0, 0, 0);
    let (mut wider, mut stricter, mut hopeless, mut earlier, mut never) = (0, 0, 0, 0, false);
    for line in text.lines() {
        match line.split(' ').collect::<Vec<_>>()[..] {
            ["G", kind, g] => {
                let g = String::from_utf8(unhex(g)).unwrap();
                let ours = Grammar::gbnf(&g, &v);
                never = false;
                match (kind, ours) {
                    ("Y", Ok(o)) => {
                        grammars += 1;
                        let dead = program::hopeless(&gbnf::parse(&g, &|_| None).unwrap().0);
                        now = Some((o, g, dead));
                    }
                    (_, Err(Error::Limit(_))) => {
                        limits += 1;
                        now = None;
                    }
                    ("N" | "L" | "R", Err(_)) => refused += 1,
                    ("R" | "L", Ok(_)) => {
                        wider += 1;
                        now = None;
                    }
                    ("Y", Err(Error::Grammar(e)))
                        if e.contains("nothing can satisfy") || e.contains("no first token") =>
                    {
                        hopeless += 1;
                        never = true;
                        now = None;
                    }
                    // Hidden behind a part that may be empty.
                    ("Y", Err(Error::Grammar(e))) if e.contains("left recursion") => {
                        stricter += 1;
                        now = None;
                    }
                    (_, ours) => panic!("{kind} {:?}\n{g}", ours.err()),
                }
            }
            ["S", good, end, s] => {
                assert!(
                    !never || end == "0" || s == "-",
                    "a text fits a grammar we call impossible"
                );
                let Some((g, source, dead)) = &mut now else {
                    continue;
                };
                let s = String::from_utf8(unhex(s)).unwrap();
                let (mut at, mut fit) = (g.start, 0);
                let mut limit = false;
                for c in s.chars() {
                    g.matcher.left = POSITION_WORK;
                    match c
                        .to_string()
                        .bytes()
                        .try_fold(at, |at, b| g.matcher.step(at, b))
                    {
                        Ok(DEAD) => {
                            at = DEAD;
                            break;
                        }
                        Ok(to) => at = to,
                        Err(_) => {
                            limit = true;
                            break;
                        }
                    }
                    fit += 1;
                }
                if limit {
                    limits += 1;
                    continue;
                }
                let (good, end) = (good.parse::<usize>().unwrap(), end == "1");
                assert_eq!(g.matcher.ends(at), end, "{s:?}\n{source}");
                if *dead && fit < good {
                    earlier += 1;
                } else {
                    assert_eq!(fit, good, "{s:?}\n{source}");
                }
                strings += 1;
            }
            _ => {}
        }
    }
    eprintln!("{grammars} grammars, {refused} refused by both, {strings} texts, {limits} at a limit, {wider} only ours, {stricter} only the original, {hopeless} impossible, {earlier} texts ended earlier");
    assert!(grammars > 500 && strings > 30_000);
}

/// Allowed tokens over a model's whole vocabulary, for another engine to
/// repeat. Walks through every grammar of a folder and writes for each step
/// the token taken, the number of allowed tokens and a hash of their IDs.
#[test]
#[ignore = "needs GRAMMAR_MODEL, GRAMMAR_FOLDER and GRAMMAR_OUT"]
fn masks_of_a_whole_vocabulary() {
    use std::io::Write;
    let path = |key: &str| std::path::PathBuf::from(std::env::var_os(key).unwrap());
    let v = crate::tokenizer::Tokenizer::open(&path("GRAMMAR_MODEL")).unwrap();
    let out = path("GRAMMAR_OUT");
    let mut pieces = std::fs::File::create(out.join("pieces")).unwrap();
    for t in 0..v.size() as u32 {
        let text = v.decode(&[t], true).unwrap();
        let kind = v.ends(t) as u8 | (v.text(t).is_none() as u8) << 1;
        pieces
            .write_all(&(text.len() as u32).to_le_bytes())
            .unwrap();
        pieces.write_all(&[kind]).unwrap();
        pieces.write_all(&text).unwrap();
    }
    let mut files: Vec<_> = std::fs::read_dir(path("GRAMMAR_FOLDER"))
        .unwrap()
        .map(|f| f.unwrap().path())
        .collect();
    files.sort();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| loop {
                let n = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(file) = files.get(n) else { break };
                let name = file.file_stem().unwrap().to_str().unwrap();
                let mut log = std::fs::File::create(out.join(format!("{name}.walk"))).unwrap();
                let mut g = match Grammar::gbnf(&std::fs::read_to_string(file).unwrap(), &v) {
                    Ok(g) => g,
                    Err(e) => {
                        writeln!(log, "refused {}", String::from(e)).unwrap();
                        continue;
                    }
                };
                let mut random = n as u64 * 77 + 5;
                let mut roll = |n: usize| {
                    random = random
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (random >> 33) as usize % n
                };
                'walks: for walk in 0..3 {
                    let mut at = g.start;
                    writeln!(log, "walk").unwrap();
                    for step in 0..40 {
                        let (mut all, mut ends, mut hash) = (vec![], None, 0xcbf29ce484222325u64);
                        for t in 0..v.size() as u32 {
                            g.matcher.left = POSITION_WORK;
                            let to = match v.ends(t) {
                                true if g.matcher.ends(at) => {
                                    ends = Some(t);
                                    at
                                }
                                true => DEAD,
                                false => match g.matcher.token(at, t, v.text(t)) {
                                    Ok(to) => to,
                                    Err(_) => {
                                        writeln!(log, "limit").unwrap();
                                        break 'walks;
                                    }
                                },
                            };
                            if to != DEAD {
                                all.push((t, to));
                                hash = (hash ^ t as u64).wrapping_mul(0x100000001b3);
                            }
                        }
                        // Long tokens and short ones, and an end after a while.
                        let (t, to) = match (ends, all.len()) {
                            (_, 0) => panic!("{name}: stuck"),
                            (Some(t), _) if step > 12 && roll(4) == 0 => (t, at),
                            (_, n) if walk == 0 => all[roll(n)],
                            (_, n) => *(0..6)
                                .map(|_| &all[roll(n)])
                                .min_by_key(|t| {
                                    v.text(t.0).map_or(0, |b| {
                                        b.iter().filter(|b| !b.is_ascii_graphic()).count() * 9
                                            + b.len().abs_diff(3)
                                    })
                                })
                                .unwrap(),
                        };
                        writeln!(log, "{t} {} {hash:x}", all.len()).unwrap();
                        if v.ends(t) {
                            break;
                        }
                        at = g.matcher.tidy(to);
                    }
                }
            });
        }
    });
}

/// Answers of the model that are known to fit: nothing is replaced, guesses
/// of any length are kept, and the time per token. Lines with `tokens` and
/// `spec`.
#[test]
#[ignore = "needs GRAMMAR_MODEL and GRAMMAR_ANSWERS"]
fn recorded_answers_pass_unchanged() {
    use std::time::Instant;
    #[derive(serde::Deserialize)]
    struct Line {
        id: String,
        tokens: Vec<u32>,
        spec: Spec,
    }
    let path = |key: &str| std::path::PathBuf::from(std::env::var_os(key).unwrap());
    let v = Arc::new(crate::tokenizer::Tokenizer::open(&path("GRAMMAR_MODEL")).unwrap());
    let (mut compile, mut token, mut worst) = (vec![], vec![], vec![]);
    let text = std::fs::read_to_string(path("GRAMMAR_ANSWERS")).unwrap();
    for line in text.lines() {
        let line: Line = serde_json::from_str(line).unwrap();
        let began = Instant::now();
        let rules = line.spec.rules(v.clone()).unwrap().unwrap();
        compile.push(began.elapsed().as_secs_f64() * 1e3);
        let (mut c, mut other) = (rules.answer(&[]), rules.answer(&[]));
        let mut random = 1u64;
        for (i, &t) in line.tokens.iter().enumerate() {
            let began = Instant::now();
            assert_eq!(c.take(t, i), Ok(Some(t)), "{} at {i}", line.id);
            c.accept(t).unwrap();
            token.push(began.elapsed().as_secs_f64() * 1e6);
            if i % 8 == 0 {
                let guesses = &line.tokens[i..line.tokens.len().min(i + 7)];
                // An end is never guessed.
                let most = guesses.iter().take_while(|&&t| !v.ends(t)).count();
                assert_eq!(other.keep(guesses), Ok(most));
                let scores: Vec<f32> = (0..v.size())
                    .map(|_| {
                        random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                        (random >> 40) as f32
                    })
                    .collect();
                // The model wants something else everywhere.
                let began = Instant::now();
                other.best(i, &scores).unwrap();
                worst.push(began.elapsed().as_secs_f64() * 1e6);
            }
            other.accept(t).unwrap();
        }
        assert!(c.complete(), "{}", line.id);
        assert_eq!(c.counts().replaced, 0);
    }
    for (name, mut all) in [
        ("compile, ms", compile),
        ("token, us", token),
        ("replacement with made-up scores, us", worst),
    ] {
        all.sort_by(f64::total_cmp);
        let at = |p: f64| all[((all.len() - 1) as f64 * p) as usize];
        eprintln!(
            "{name}: {} times, median {:.1}, 99% {:.1}, most {:.1}",
            all.len(),
            at(0.5),
            at(0.99),
            at(1.)
        );
    }
}

fn drafted(spec: &str, so_far: &str, guesses: &str, most: usize) -> String {
    let spec: Spec = serde_json::from_str(spec).unwrap();
    let rules = spec.rules(Arc::new(Small::new())).unwrap().unwrap();
    let mut c = rules.answer(&[302]);
    for b in so_far.bytes() {
        c.accept(b.into()).unwrap();
    }
    let guesses: Vec<u32> = guesses.bytes().map(u32::from).collect();
    let (now, out) = (c.now(), c.draft(&guesses, most).unwrap());
    assert_eq!(now, c.now());
    assert!(out.len() <= most);
    // All of them fit, one after the other.
    out.iter().for_each(|&t| c.accept(t).unwrap());
    out.iter().map(|&t| t as u8 as char).collect()
}
#[test]
fn guesses_from_the_grammar() {
    let schema = r#"{"json_schema":{"type":"object","required":["name","near","list"],"properties":{
        "name":{"type":"string"},"extra":{"type":"string"},"near":{"type":"integer"},
        "list":{"type":"array","items":{"enum":["left","right"]}}}}}"#;
    let draft = |so_far: &str, guesses: &str| drafted(schema, so_far, guesses, 40);
    // The first space is the model's choice, and so are free values.
    assert_eq!(draft("", ""), "{");
    assert_eq!(draft("{", ""), "");
    assert_eq!(draft("{\"", ""), "name\":\"");
    assert_eq!(draft("{\n  \"", ""), "name\": \"");
    assert_eq!(draft("{\"name\":\"", ""), "");
    // Behind good guesses, and instead of bad ones.
    assert_eq!(draft("{\"name\":\"", "ab\""), "ab\",\"extra\":\"");
    assert_eq!(draft("{\"name\":\"ab\"", ""), ",\"extra\":\"");
    assert_eq!(draft("{\"name\":\"ab\"", ",\"near"), ",\"extra\":\"");
    assert_eq!(
        draft("{\"name\":\"ab\"", ",\"extra\":\"cd"),
        ",\"extra\":\"cd"
    );
    assert_eq!(draft("{\"name\":\"ab\",\"n", ""), "ear\":");
    assert_eq!(draft("{\"name\":\"ab\",\"near\":1,", ""), "\"list\":[\"");
    assert_eq!(draft("{\"list\":[\"l", ""), "eft\"");
    assert_eq!(drafted(schema, "{\"", "", 3), "nam");
    assert_eq!(drafted(schema, "{\"", "name\"", 3), "nam");
    assert_eq!(drafted(schema, "{\"", "", 0), "");
    // Another grammar: only what it forces.
    let g = r#"{"grammar":"root ::= \"yes\" \" \"? (\"abc\" | \"abd\")"}"#;
    assert_eq!(drafted(g, "", "", 40), "yes");
    assert_eq!(drafted(g, "yes ", "", 40), "ab");
    assert_eq!(drafted(g, "yes", "x", 40), "");
}

/// How often guesses from the grammar are right, with a made-up drafter that
/// guesses three tokens before them.
#[test]
#[ignore = "needs GRAMMAR_MODEL and GRAMMAR_ANSWERS"]
fn guesses_for_recorded_answers() {
    #[derive(serde::Deserialize)]
    struct Line {
        id: String,
        tokens: Vec<u32>,
        spec: Spec,
    }
    let path = |key: &str| std::path::PathBuf::from(std::env::var_os(key).unwrap());
    let v = Arc::new(crate::tokenizer::Tokenizer::open(&path("GRAMMAR_MODEL")).unwrap());
    let text = std::fs::read_to_string(path("GRAMMAR_ANSWERS")).unwrap();
    let lines: Vec<Line> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let show = std::env::var_os("GRAMMAR_SHOW").is_some();
    for hit in [0.5, 0.7, 0.85, 0.95] {
        for grammar in [false, true] {
            let (mut rounds, mut rows, mut total, mut made) = (0, 0, 0, 0);
            let (mut spent, mut worst) = (0., 0f64);
            let mut random = 1u64;
            for line in &lines {
                let rules = line.spec.rules(v.clone()).unwrap().unwrap();
                let (mut c, t, mut i) = (rules.answer(&[]), &line.tokens, 0);
                total += t.len();
                while i < t.len() {
                    // Row i answers token i. Then guesses follow.
                    let same = |ids: &[u32], at: usize| {
                        ids.iter().zip(&t[at..]).take_while(|(a, b)| a == b).count()
                    };
                    let mut n = 0;
                    while n < 3 && i + n < t.len() {
                        random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                        if (random >> 40) as f64 / (1u64 << 24) as f64 >= hit {
                            break;
                        }
                        n += 1;
                    }
                    // A wrong guess is the unknown token, which fits nowhere.
                    let mut ids = t[i..i + n].to_vec();
                    ids.resize(3, 0);
                    if grammar {
                        let began = std::time::Instant::now();
                        ids = c.draft(&ids, 7).unwrap();
                        let s = began.elapsed().as_secs_f64() * 1e6;
                        (spent, worst) = (spent + s, worst.max(s));
                    }
                    let n = same(&ids, i);
                    if show && grammar && n < ids.len() && i + n < t.len() {
                        let text = |ids: &[u32]| {
                            let all = ids.iter().flat_map(|&t| v.text(t).unwrap_or(b""));
                            String::from_utf8_lossy(&all.copied().collect::<Vec<_>>()).into_owned()
                        };
                        let to = t.len().min(i + 7);
                        eprintln!("{} {:?} not {:?}", line.id, text(&ids), text(&t[i..to]));
                    }
                    rows += ids.len();
                    rounds += 1;
                    rows += 1;
                    let to = t.len().min(i + n + 1);
                    t[i..to].iter().for_each(|&t| c.accept(t).unwrap());
                    i = to;
                }
                made += c.counts().made;
            }
            eprintln!(
                "hit {hit}, grammar {grammar}: {total} tokens, {:.3} per round, {:.2} rows, \
                 made {made}, {:.1} us per round, most {worst:.0}",
                total as f64 / rounds as f64,
                rows as f64 / rounds as f64,
                spent / rounds as f64
            );
        }
    }
}

/// A folder of JSON files with a `schema` and `tests` (`data`, `valid`), as in
/// JSONSchemaBench. An invalid example must never fit. Counts per group.
#[test]
#[ignore = "needs GRAMMAR_BENCH"]
fn schemas_of_a_benchmark() {
    use json::Json;
    use std::collections::BTreeMap;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    };
    #[derive(serde::Deserialize)]
    struct Example {
        valid: bool,
        data: Json,
    }
    #[derive(serde::Deserialize)]
    struct Case {
        schema: Json,
        tests: Vec<Example>,
    }
    let dir = std::env::var("GRAMMAR_BENCH").unwrap();
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|f| f.unwrap().path())
        .collect();
    files.sort();
    let v = Small::new();
    for standard in [true, false] {
        let next = AtomicUsize::new(0);
        // Schemas, accepted, those with every valid example, valid, fitting.
        let groups = Mutex::new(BTreeMap::<String, [usize; 5]>::new());
        let why = Mutex::new(BTreeMap::<String, usize>::new());
        let loose = Mutex::new(vec![]);
        let slow = Mutex::new((0f64, String::new()));
        std::thread::scope(|s| {
            for _ in 0..5 {
                s.spawn(|| {
                    while let Some(file) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let name = file.file_stem().unwrap().to_str().unwrap();
                        let group = match name.split_once("---") {
                            Some((g, _)) => g,
                            None => name.split('_').next().unwrap(),
                        };
                        let mut n = [1, 0, 0, 0, 0];
                        let text = std::fs::read_to_string(file).unwrap();
                        let options = Schema {
                            standard,
                            ..Schema::default()
                        };
                        let began = std::time::Instant::now();
                        let made = serde_json::from_str::<Case>(&text)
                            .map_err(|_| Error::Grammar("unreadable".into()))
                            .and_then(|c| Ok((Grammar::json(&c.schema, options, &v)?.0, c.tests)));
                        let took = began.elapsed().as_secs_f64();
                        if took > 0.5 {
                            eprintln!("limit slow {took:.2} {name}");
                        }
                        if took > slow.lock().unwrap().0 {
                            *slow.lock().unwrap() = (took, name.into());
                        }
                        match made {
                            Err(e) => {
                                eprintln!("refused {name} {e}");
                                *why.lock().unwrap().entry(String::from(e)).or_default() += 1
                            }
                            Ok((g, tests)) => {
                                n[1] = 1;
                                for t in &tests {
                                    let text = schema::text(&t.data);
                                    let Ok(fit) = follow(&g, &text) else {
                                        *why.lock()
                                            .unwrap()
                                            .entry("LIMIT while following".into())
                                            .or_default() += 1;
                                        eprintln!("limit {name}");
                                        n[3] += t.valid as usize;
                                        continue;
                                    };
                                    n[3] += t.valid as usize;
                                    n[4] += (t.valid && fit) as usize;
                                    // Numbers are read by value: 1.0 counts as 1 here, which
                                    // old drafts do not take for an integer.
                                    if !t.valid && fit {
                                        loose.lock().unwrap().push(name.to_string());
                                    }
                                    if t.valid && !fit && standard {
                                        *why.lock()
                                            .unwrap()
                                            .entry("valid example does not fit".into())
                                            .or_default() += 1;
                                        if std::env::var_os("GRAMMAR_SHOW").is_some() {
                                            eprintln!("unfit {name}");
                                        }
                                    }
                                }
                                n[2] = (n[3] == n[4]) as usize;
                            }
                        }
                        let mut all = groups.lock().unwrap();
                        let sum = all.entry(group.into()).or_default();
                        (0..5).for_each(|i| sum[i] += n[i]);
                    }
                });
            }
        });
        eprintln!("standard defaults {standard}: schemas, accepted, with all valid examples; valid examples, fitting");
        for (g, n) in groups.into_inner().unwrap() {
            eprintln!("  {g}: {n:?} {:.1}%", 100. * n[2] as f64 / n[0] as f64);
        }
        let mut why: Vec<_> = why.into_inner().unwrap().into_iter().collect();
        why.sort_by_key(|w| std::cmp::Reverse(w.1));
        why.iter()
            .take(45)
            .for_each(|(w, n)| eprintln!("  {n} {w}"));
        let (slow, loose) = (slow.into_inner().unwrap(), loose.into_inner().unwrap());
        eprintln!(
            "  slowest {:.3} s {}; too loose: {} {loose:?}",
            slow.0,
            slow.1,
            loose.len()
        );
    }
}

#[test]
fn tool_calls() {
    let tool = |name: &str, parameters: &str| Tool {
        name: name.into(),
        parameters: (!parameters.is_empty()).then(|| serde_json::from_str(parameters).unwrap()),
        strict: false,
    };
    let all = [
        tool(
            "add",
            r##"{"properties":{"n":{"$ref":"#/$defs/n"}},"required":["n"],"$defs":{"n":{"type":"integer"}}}"##,
        ),
        tool("now", ""),
        tool(
            "add_all",
            r#"{"type":"object","properties":{"n":{"type":"array","items":{"enum":["q"]}}},"required":["n"]}"#,
        ),
    ];
    let make = |choice, parallel| Rules::tools(&all, choice, parallel, Arc::new(Small::new()));
    // `!` and `:` stand for the two control tokens in front of name and arguments.
    let run = |r: &Rules, s: &str| {
        let mut c = r.answer(&[]);
        for b in s.bytes() {
            let t = match b {
                b'!' => 303,
                b'~' => 304,
                b => b as u32,
            };
            if c.accept(t).is_err() {
                return None;
            }
        }
        Some(c.fits(END).unwrap())
    };
    let auto = make(Choice::Auto, true).unwrap();
    assert_eq!(run(&auto, "plain text: add"), Some(true));
    assert_eq!(run(&auto, "ok!"), Some(false));
    // Guesses go on behind the control tokens.
    let guess = |r: &Rules, s: &str| {
        let mut c = r.answer(&[302]);
        for b in s.bytes() {
            c.accept(match b {
                b'!' => 303,
                b'~' => 304,
                b => b as u32,
            })
            .unwrap();
        }
        let byte = |&t: &u32| match t {
            303 => '!',
            304 => '~',
            t => t as u8 as char,
        };
        c.draft(&[], 40)
            .unwrap()
            .iter()
            .map(byte)
            .collect::<String>()
    };
    assert_eq!(guess(&auto, "ok"), "");
    assert_eq!(guess(&auto, "ok!"), "");
    assert_eq!(guess(&auto, "ok!add_"), "all~{\"n\": [\"q\"");
    assert_eq!(guess(&auto, "ok!add_all~{\"n\": [\"q\", "), "\"q\"");
    assert_eq!(
        guess(&make(Choice::Named("add"), true).unwrap(), ""),
        "!add~{\"n\":"
    );
    assert_eq!(run(&auto, r#"ok!add~{"n":12}"#), Some(true));
    assert_eq!(
        run(&auto, r#"!add~{"n":12}!now~{}!add_all~{"n":["q"]}"#),
        Some(true)
    );
    for bad in [
        r#"!sub"#,
        r#"!add~{"n":"#.trim(),
        r#"!now~{"a"#,
        r#"!add~{"n":"q"#,
        r#"!add_all~{"n":1"#,
        "!now~{}x",
        "!now~[",
    ] {
        assert_ne!(run(&auto, bad), Some(true), "{bad}");
    }
    assert_eq!(run(&auto, r#"!add~{"n":"q"#), None);
    let one = make(Choice::Required, false).unwrap();
    assert_eq!(run(&one, "x"), None);
    assert_eq!(run(&one, ""), Some(false));
    assert_eq!(run(&one, "!now~{}"), Some(true));
    assert_eq!(run(&one, "!now~{}!"), None);
    let named = make(Choice::Named("now"), true).unwrap();
    assert_eq!(run(&named, "!a"), None);
    assert_eq!(run(&named, "!now~{}"), Some(true));
    assert!(make(Choice::Named("none"), true).is_err());
    for bad in [
        vec![],
        vec![tool("a", ""), tool("a", "")],
        vec![tool("a b", "")],
        vec![tool("a", "[]")],
        vec![tool("a", r#"{"type":"string"}"#)],
    ] {
        let strict = bad.into_iter().map(|t| Tool { strict: true, ..t });
        let r = Rules::tools(
            &strict.collect::<Vec<_>>(),
            Choice::Auto,
            true,
            Arc::new(Small::new()),
        );
        // A schema whose arguments cannot be an object has no text.
        assert!(r.is_err());
    }
    // Not enforceable: refused if strict, otherwise left out and named.
    let odd = |strict| {
        let t = Tool {
            strict,
            ..tool(
                "f",
                r#"{"properties":{"a":{"type":"array","unevaluatedItems":false}}}"#,
            )
        };
        Rules::tools(&[t], Choice::Auto, true, Arc::new(Small::new()))
    };
    assert!(odd(true).is_err());
    assert_eq!(odd(false).unwrap().ignored, ["unevaluatedItems"]);
}

#[test]
fn what_is_forbidden_is_turned_around() {
    let standard = Schema {
        standard: true,
        ..Schema::default()
    };
    let schema = |text: &str, yes: &[&str], no: &[&str]| checked(text, standard, yes, no);
    schema(r#"{"not":false,"type":"integer"}"#, &["1"], &["x"]);
    schema(
        r#"{"type":"object","not":{"required":["a","b"]}}"#,
        &["{}", r#"{"a":1}"#, r#"{"b":1,"c":2}"#],
        &[r#"{"a":1,"b":2}"#, r#"{"b":1,"c":1,"a":1}"#],
    );
    schema(
        r#"{"type":"string","not":{"enum":["ab","c",5]}}"#,
        &[r#""a""#, r#""abc""#, r#""""#, r#""x""#],
        &[r#""ab""#, r#""c""#, r#""\u0063""#, r#""a\u0062""#],
    );
    schema(
        r#"{"type":["string","null"],"not":{"pattern":"^a|b$"}}"#,
        &[r#""ba""#, r#""""#],
        // A pattern holds for everything that is no text.
        &["null", r#""a""#, r#""cb""#, r#""ab""#],
    );
    schema(
        r#"{"enum":["a","b",1,2],"not":{"anyOf":[{"const":"a"},{"const":2.0}]}}"#,
        &[r#""b""#, "1"],
        &[r#""a""#, "2"],
    );
    schema(
        r#"{"type":"integer","not":{"minimum":3,"maximum":5}}"#,
        &["2", "6", "-9"],
        &["3", "4", "5"],
    );
    schema(r#"{"not":{"not":{"type":"null"}}}"#, &["null"], &["1"]);
    schema(
        r##"{"type":"object","properties":{"k":{"not":{"$ref":"#/$defs/x"}}},"$defs":{"x":{"type":"string","minLength":2}}}"##,
        &[r#"{"k":"a"}"#, r#"{"k":1}"#, "{}"],
        &[r#"{"k":"ab"}"#],
    );
    // Parts of oneOf that can both hold.
    schema(
        r#"{"type":"object","oneOf":[{"required":["a"]},{"required":["b"]}]}"#,
        &[r#"{"a":1}"#, r#"{"c":0,"b":1}"#],
        &["{}", r#"{"a":1,"b":1}"#],
    );
    schema(
        r#"{"oneOf":[{"type":"string","minLength":2},{"type":"string","maxLength":3}]}"#,
        &[r#""a""#, r#""abcd""#],
        &[r#""ab""#, r#""abc""#],
    );
    for key in ["dependencies", "dependentRequired"] {
        schema(
            &format!(r#"{{"type":"object","{key}":{{"a":["b","c"]}}}}"#),
            &["{}", r#"{"b":1}"#, r#"{"a":1,"c":1,"b":1}"#],
            &[r#"{"a":1}"#, r#"{"a":1,"b":1}"#],
        );
    }
    schema(
        r#"{"type":"object","dependentSchemas":{"a":{"properties":{"b":{"type":"null"}}}}}"#,
        &[r#"{"b":1}"#, r#"{"a":1,"b":null}"#, r#"{"a":1}"#],
        &[r#"{"a":1,"b":1}"#],
    );
    schema(
        r#"{"type":"object","properties":{"t":{"enum":["x","y"]}},"required":["t"],"if":{"properties":{"t":{"const":"x"}}},"then":{"required":["n"]},"else":{"properties":{"n":{"type":"null"}}}}"#,
        &[
            r#"{"t":"x","n":1}"#,
            r#"{"t":"y"}"#,
            r#"{"n":null,"t":"y"}"#,
        ],
        &[r#"{"t":"x"}"#, r#"{"t":"y","n":1}"#, r#"{"n":1,"t":"y"}"#],
    );
    // A property with the name of a keyword, and a key that looks internal.
    schema(
        r#"{"type":"object","properties":{"not":{"type":"null"},"if":{}}}"#,
        &[r#"{"not":null,"if":1}"#],
        &[r#"{"not":1}"#],
    );
    let v = Small::new();
    for text in [
        r#"{"\u0000all":[false]}"#,
        r#"{"items":{"\u0000done":["not"]}}"#,
    ] {
        assert!(Grammar::schema(text, standard, &v).is_err(), "{text}");
    }
    // Every level doubles the work, so this must stop early.
    let mut deep = r#"{"type":"null"}"#.to_string();
    for _ in 0..40 {
        deep = format!(r#"{{"if":{deep},"then":{deep}}}"#)
            .chars()
            .take(200_000)
            .collect();
        if deep.len() == 200_000 {
            break;
        }
        let _ = Grammar::schema(&deep, standard, &v);
    }
}
#[test]
fn several_conditions_on_a_text() {
    let schema = |text: &str, yes: &[&str], no: &[&str]| checked(text, Schema::default(), yes, no);
    schema(
        r#"{"type":"string","pattern":"^(a|bc)*$","minLength":2,"maxLength":4}"#,
        &[r#""aa""#, r#""bc""#, r#""abca""#],
        &[r#""a""#, r#""ab""#, r#""bcbca""#],
    );
    schema(
        r#"{"allOf":[{"type":"string","pattern":"a"},{"pattern":"b"},{"maxLength":3}]}"#,
        &[r#""ab""#, r#""bca""#, r#""b\u0061""#],
        &[r#""aa""#, r#""bccc""#, r#""cbca""#],
    );
    schema(
        r#"{"type":"object","properties":{"a":{"type":"null"}},"patternProperties":{"^x-":{}},"additionalProperties":false}"#,
        &[r#"{"a":null}"#, r#"{"x-":1,"a":null,"x-y":[]}"#],
        &[r#"{"x":1}"#, r#"{"a":1}"#, r#"{"b":1}"#],
    );
    schema(
        r#"{"type":"object","properties":{"ab":{"enum":[1,2]}},"patternProperties":{"^a":{"enum":[2,3]},"b$":{"enum":[3,2,4]}},"additionalProperties":{"type":"null"}}"#,
        &[
            r#"{"ab":2}"#,
            r#"{"a":3}"#,
            r#"{"b":4}"#,
            r#"{"acb":3}"#,
            r#"{"c":null}"#,
            r#"{"c":null,"a":2,"b":3}"#,
        ],
        &[
            r#"{"ab":1}"#,
            r#"{"ab":3}"#,
            r#"{"a":4}"#,
            r#"{"acb":4}"#,
            r#"{"c":2}"#,
            r#"{"\u0061":null}"#,
        ],
    );
    let (_, ignored) = Grammar::schema(
        r#"{"type":"string","format":"int32"}"#,
        Schema::default(),
        &Small::new(),
    )
    .unwrap();
    assert_eq!(ignored, ["format int32"]);
}
#[test]
fn an_end_is_chosen_but_never_guessed() {
    let r = rules(r#"{"grammar":"root ::= \"ab\""}"#).unwrap();
    let mut c = r.answer(&[]);
    let n = c.keep(&[A, B, END, A]).unwrap();
    assert_eq!((n, c.counts().cut), (2, 0));
    // The round that follows: every row gets a token that fits.
    let mut scores = || -> Result<Vec<u8>, Error> { panic!("all fit") };
    for (at, t) in [A, B, END].into_iter().enumerate() {
        assert_eq!(c.choose(t, at, &mut scores), Ok(t));
    }
    // Also in free text before a trigger.
    let lazy = rules(r#"{"grammar":"root ::= \"ab\"","grammar_triggers":["ab"]}"#).unwrap();
    assert_eq!(lazy.answer(&[]).keep(&[X, END, X]).unwrap(), 1);
}
#[test]
fn spaces_between_parts_have_a_limit() {
    let fits = |spaces: Option<u32>, n: usize| {
        let more = spaces.map_or(String::new(), |s| format!(",\"json_spaces\":{s}"));
        let r = rules(&format!(
            r#"{{"json_schema":{{"items":{{"type":"null"}}}}{more}}}"#
        ))
        .unwrap();
        let mut c = r.answer(&[]);
        let text = format!("[{}null]", " ".repeat(n));
        text.bytes().all(|b| c.accept(b as u32).is_ok())
    };
    assert!(fits(None, 64) && !fits(None, 65));
    assert!(fits(Some(0), 0) && !fits(Some(0), 1));
    assert!(fits(Some(256), 256) && !fits(Some(256), 257));
    assert!(rules(r#"{"json_schema":{},"json_spaces":257}"#).is_err());
    assert!(rules(r#"{"grammar":"root ::= \"a\"","json_spaces":1}"#).is_err());
}

#[test]
fn anchors_and_lookahead_in_patterns() {
    let text = |pattern: &str, yes: &[&str], no: &[&str]| {
        let schema = format!("{{\"type\":\"string\",\"pattern\":{}}}", quote(pattern));
        let all = |t: &[&str]| t.iter().map(|t| quote(t)).collect::<Vec<_>>();
        let (yes, no) = (all(yes), all(no));
        let yes: Vec<&str> = yes.iter().map(|t| &t[..]).collect();
        let no: Vec<&str> = no.iter().map(|t| &t[..]).collect();
        checked(&schema, Schema::default(), &yes, &no);
    };
    text("^(a$|b)", &["a", "b", "bc"], &["ab", "c", ""]);
    text("^(|a$|bc$)", &["", "x", "ab"], &[]);
    text("(^a|b)c", &["ac", "xbc", "acx"], &["xac", "c"]);
    text(
        "(^|-)a(-|$)",
        &["a", "a-b", "b-a", "x-a-y"],
        &["ab", "ba", "b-ab"],
    );
    text("(a$)*b", &["b", "cb"], &["a", ""]);
    text("^(?!a)", &["", "b", "ba"], &["a", "ab"]);
    text("^(?!ab$)[a-c]*$", &["", "a", "abc", "cab"], &["ab", "d"]);
    text(
        "^(?=.*[0-9])(?=.*[a-z])[a-z0-9]{3,5}$",
        &["ab1", "1a111"],
        &["abc", "123", "a1"],
    );
    text("^(?!.*--)[a-c-]+$", &["a-b", "-"], &["a--b", "--"]);
    let v = Small::new();
    for bad in [
        "a(?=b)c",
        "(?<=a)b",
        "(?<!a)b",
        "(?i)a",
        "^(a(?!b))",
        "^(?=a)*b",
    ] {
        let schema = format!("{{\"pattern\":{}}}", quote(bad));
        assert!(
            Grammar::schema(&schema, Schema::default(), &v).is_err(),
            "{bad}"
        );
    }
}
#[test]
fn an_item_must_be_contained() {
    let schema = |text: &str, yes: &[&str], no: &[&str]| checked(text, Schema::default(), yes, no);
    schema(
        r#"{"type":"array","items":{"type":"integer"},"contains":{"minimum":5}}"#,
        &["[5]", "[1,7]", "[7,1]", "[1,1,9,1]"],
        &["[]", "[1]", "[1,2]", "[5,null]"],
    );
    schema(
        r#"{"type":"array","items":{"enum":[1,2]},"contains":{"const":2},"minItems":2,"maxItems":3,"minContains":1}"#,
        &["[2,1]", "[1,2]", "[1,1,2]", "[2,2,2]"],
        &["[2]", "[1,1]", "[1,1,1]", "[1,1,1,2]"],
    );
    schema(
        r#"{"type":"array","items":{"enum":[1,2]},"contains":{"const":2},"minItems":3}"#,
        &["[1,1,2]", "[2,1,1]", "[1,1,1,2]", "[1,2,1,1,1]"],
        &["[1,2]", "[1,1,1]", "[1,1,1,1]"],
    );
    schema(
        r#"{"type":"array","contains":{"type":"null"},"minContains":0}"#,
        &["[]", "[1]"],
        &["null"],
    );
    // Not an array of texts only.
    schema(
        r#"{"type":"array","items":{"enum":[1,"a"]},"not":{"items":{"type":"string"}}}"#,
        &["[1]", r#"["a",1,"a"]"#],
        &["[]", r#"["a"]"#, r#"["a","a"]"#],
    );
    schema(
        r#"{"type":"array","items":{"enum":[1,2]},"not":{"contains":{"const":2}}}"#,
        &["[]", "[1,1]"],
        &["[2]", "[1,2]"],
    );
}
#[test]
fn names_of_keys_follow_rules() {
    let schema = |text: &str, yes: &[&str], no: &[&str]| checked(text, Schema::default(), yes, no);
    schema(
        r#"{"type":"object","properties":{"ab":{"type":"null"},"C":{}},"propertyNames":{"pattern":"^[a-c]+$","maxLength":3},"additionalProperties":{"enum":[1]}}"#,
        &["{}", r#"{"ab":null}"#, r#"{"abc":1,"ab":null,"a":1}"#],
        &[
            r#"{"C":1}"#,
            r#"{"d":1}"#,
            r#"{"abca":1}"#,
            r#"{"abc":null}"#,
        ],
    );
    schema(
        r#"{"type":"object","patternProperties":{"^a":{"enum":[2]}},"propertyNames":{"maxLength":2},"additionalProperties":{"enum":[1]}}"#,
        &[r#"{"ab":2,"b":1}"#],
        &[r#"{"ab":1}"#, r#"{"abc":2}"#, r#"{"bcd":1}"#],
    );
}
#[test]
fn all_formats() {
    let format = |name: &str, yes: &[&str], no: &[&str]| {
        let schema = format!("{{\"type\":\"string\",\"format\":\"{name}\"}}");
        for (all, want) in [(yes, true), (no, false)] {
            for t in all {
                let (g, ignored) =
                    Grammar::schema(&schema, Schema::default(), &Small::new()).unwrap();
                assert!(ignored.is_empty(), "{name}");
                assert_eq!(fits(&g, &quote(t)), want, "{name}: {t}");
            }
        }
    };
    format(
        "uri-reference",
        &[
            "",
            "a/b",
            "/a",
            "/",
            "../x?y#z",
            "#a",
            "//h.de/x",
            "https://a.de/b",
            "a:b",
        ],
        &["a b", "%zz", "\\a", "1:b"],
    );
    format("iri-reference", &["a/b"], &["a b"]);
    format("iri", &["https://a.de/b"], &["a/b"]);
    format("idn-email", &["a@b.de"], &["a"]);
    format("idn-hostname", &["a-b.de"], &["a--b", "-a", "a."]);
    format("json-pointer", &["", "/", "/a~0b/~1"], &["a", "/~", "/~2"]);
    format(
        "relative-json-pointer",
        &["0", "1/a", "12#"],
        &["", "01", "/a", "-1", "0##"],
    );
    format(
        "uri-template",
        &["a/{b}", "{?x,y*}", "{a:3}"],
        &["{", "{}", "{a", "a}", "{a:0}"],
    );
    format(
        "regex",
        &[
            "",
            "^a+b?$",
            "[a-z_]*|(?:a|b){2,3}",
            "\\d+\\.(x(y)*)+?",
            "^(?=a)[^\\]]",
        ],
        &["(", ")", "a**", "[", "[z-a]", "\\", "+a", "a{3,2}", "(a"],
    );
}

#[test]
fn closed_objects_are_told_apart() {
    let options = || Schema {
        standard: true,
        ..Schema::default()
    };
    let schema = |text: &str, yes: &[&str], no: &[&str]| checked(text, options(), yes, no);
    // Only the empty object fits both parts.
    schema(
        r#"{"oneOf":[{"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":false},{"type":"object","properties":{"b":{"type":"integer"}},"additionalProperties":false}]}"#,
        &[r#"{"a":1}"#, r#"{"b":1}"#],
        &["{}", r#"{"a":1,"b":1}"#, r#"{"c":1}"#],
    );
    schema(
        r#"{"oneOf":[{"type":"object","properties":{"a":{},"b":{}},"additionalProperties":false},{"type":"object","properties":{"b":{"type":"null"}},"additionalProperties":{"type":"null"}}]}"#,
        &[
            r#"{"a":1}"#,
            r#"{"b":1}"#,
            r#"{"c":null}"#,
            r#"{"a":1,"b":null}"#,
        ],
        &[
            "{}",
            r#"{"a":null}"#,
            r#"{"b":null}"#,
            r#"{"c":1}"#,
            r#"{"a":1,"c":null}"#,
        ],
    );
    schema(
        r#"{"type":"object","not":{"properties":{"a":{}},"additionalProperties":{"type":"null"}}}"#,
        &[r#"{"b":1}"#, r#"{"a":1,"b":null,"c":2}"#],
        &["{}", r#"{"a":1}"#, r#"{"b":null}"#],
    );
    schema(
        r#"{"oneOf":[{"type":"string","format":"ipv4"},{"type":"string","format":"ipv6"},{"type":"string","format":"hostname"}]}"#,
        &["\"::1\"", "\"a-b.de\""],
        &["\"1.2.3.4\"", "\"a b\""],
    );
}

/// Limits of any size are counted in a frame, not written out.
#[test]
fn lengths_are_counted() {
    let words = |n: usize| vec!["word"; n].join(" ");
    for (min, max) in [(650usize, 950usize), (100_000, 100_003)] {
        // The first word stands outside the repetition.
        let g = gbnf(&format!(
            "root ::= w (s w){{{},{}}}\nw ::= [^ \\n]+\ns ::= [ \\n]+",
            min - 1,
            max - 1
        ));
        for (n, fit) in [(min - 1, false), (min, true), (max, true), (max + 1, false)] {
            assert_eq!(fits(&g, &words(n)), fit, "{n} of {min} to {max}");
        }
    }
    let spec = |schema: serde_json::Value| {
        Grammar::schema(&schema.to_string(), Schema::default(), &Small::new())
            .unwrap()
            .0
    };
    let g = spec(serde_json::json!({"type":"string","minLength":649,"maxLength":50_000}));
    for (n, fit) in [(648, false), (649, true), (50_000, true), (50_001, false)] {
        assert_eq!(fits(&g, &format!("\"{}\"", "é".repeat(n))), fit);
    }
    let g = spec(
        serde_json::json!({"type":"array","minItems":649,"maxItems":50_000,
        "items":{"type":"integer"}}),
    );
    for (n, fit) in [(648, false), (649, true), (50_000, true), (50_001, false)] {
        assert_eq!(fits(&g, &format!("[{}]", vec!["7"; n].join(","))), fit);
    }
}

/// Any letter could begin the next word, so the error says how to write it.
#[test]
fn a_word_needs_a_clear_end() {
    let end = |rule: &str| {
        let text = format!("root ::= {rule}\nword ::= [a-z]+\nspace ::= \" \"");
        let spec = serde_json::json!({ "grammar": text }).to_string();
        let mut c = rules(&spec).unwrap().answer(&[]);
        (0..3000).find_map(|i| c.accept(if i % 6 == 5 { b' ' as u32 } else { A }).err())
    };
    assert_eq!(
        end("(word space?){650,950}"),
        Some(Error::Limit(super::ENDED[0]))
    );
    assert_eq!(end("word (space word){649,949}"), None);
}

/// The limit is for the answer. Thinking of any length comes before it.
#[test]
fn lengths_do_not_count_the_thinking() {
    const QUOTE: u32 = b'"' as u32;
    for (spec, answer) in [
        (r#"{"grammar":"root ::= \"a\"{2,3}"}"#, &[A, A, A][..]),
        (
            r#"{"json_schema":{"type":"string","minLength":2,"maxLength":3}}"#,
            &[QUOTE, A, A, A, QUOTE],
        ),
    ] {
        let mut c = rules(spec).unwrap().answer(&[THINK]);
        for _ in 0..5000 {
            c.accept(A).unwrap();
        }
        assert!(!c.fits(END).unwrap());
        c.accept(ANSWER).unwrap();
        // Too short, then long enough, then nothing but the end.
        c.accept(answer[0]).unwrap();
        assert!(!c.fits(END).unwrap());
        for &t in &answer[1..] {
            assert!(!c.must_end());
            c.accept(t).unwrap();
        }
        assert!(c.fits(END).unwrap() && !c.fits(A).unwrap());
    }
}

/// The work for an answer grows with its length, so a long one is not cut.
#[test]
fn a_long_answer_has_work_for_every_token() {
    let r = rules(r#"{"grammar":"root ::= [a-z]{1,999999}"}"#).unwrap();
    let mut c = r.answer(&[]);
    c.counts.work = super::matcher::ANSWER_WORK;
    for _ in 0..50_000 {
        c.accept(A).unwrap();
    }
    c.counts.work += 50_001 * super::matcher::TOKEN_WORK;
    assert!(matches!(c.accept(A), Err(Error::Limit(_))));
}

/// Long tokens, so that one of them can cost a large part of a position's work.
struct Long([Vec<u8>; 3]);
const LONG: u32 = 0;
impl Vocabulary for Long {
    fn size(&self) -> usize {
        3
    }
    fn text(&self, id: u32) -> Option<&[u8]> {
        self.0.get(id as usize).map(|t| &t[..])
    }
    fn ends(&self, _: u32) -> bool {
        false
    }
    fn named(&self, _: &str) -> Option<u32> {
        None
    }
}
fn expensive() -> Constraint {
    // Every "a" leaves many ways to go on, and every round is a new state.
    let more: Vec<String> = (0..400).map(|i| format!("\"b{i}c\"")).collect();
    let text = format!(
        "root ::= ((\"a\" | \"d\") ({})?){{1,99999}}",
        more.join(" | ")
    );
    let spec: Spec = serde_json::from_value(serde_json::json!({ "grammar": text })).unwrap();
    let a = vec![b'a'; 512];
    let (mut x, mut y) = (vec![b'd'; 512], vec![b'd'; 512]);
    x.push(b'x');
    y.push(b'y');
    let r = spec.rules(Arc::new(Long([a, x, y]))).unwrap().unwrap();
    r.answer(&[])
}
/// Checking guesses takes work too. It must never end an answer that comes
/// out without guesses.
#[test]
fn guesses_never_use_up_the_work_of_the_answer() {
    // The model wants token 1, then 2, and neither fits.
    let row: Vec<u8> = [1f32, 3., 2.]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    for (picked, made) in [(LONG, false), (1, false), (LONG, true), (1, true)] {
        let (mut plain, mut c) = (expensive(), expensive());
        let pick = |c: &mut Constraint, at| c.choose::<Error>(picked, at, &mut || Ok(row.clone()));
        for at in 0..24 {
            assert_eq!(pick(&mut plain, at), Ok(LONG), "without guesses");
            plain.accept(LONG).unwrap();
        }
        let (mut at, mut dropped) = (0, 0);
        while at < 24 {
            let n = match made {
                false => c.keep(&[LONG; 7]).unwrap(),
                true => c.draft(&[LONG; 7], 7).unwrap().len(),
            };
            dropped += 7 - n;
            for i in 0..=n {
                assert_eq!(pick(&mut c, at + i), Ok(LONG), "{picked} {at} {i} {n}");
            }
            for _ in 0..=n {
                c.accept(LONG).unwrap();
            }
            at += n + 1;
        }
        eprintln!(
            "{dropped} dropped, work {} and {}",
            plain.counts.work, c.counts.work
        );
        assert!(dropped > 0);
    }
}
