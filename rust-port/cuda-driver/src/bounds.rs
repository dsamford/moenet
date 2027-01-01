//! Test builds only (feature `bounds`): every load, store and atomic of a PTX
//! module is checked on the card against the live buffers, or against the
//! sizes of shared and local memory. A bad access is not made. The first one
//! is reported with its kernel, instruction and place, and ends the work.
//!
//! The check is in the PTX that ships, before the driver compiles it.
use std::collections::BTreeMap;

/// Shared bytes the worker asks for at a start of a kernel that uses any.
pub const SHARED: u32 = 4096;
/// Bytes of shared memory that this kernel's launch must ask for.
pub fn shared_bytes(kernel: &str) -> u32 {
    if kernel == "attn_take" {
        20_868
    } else {
        SHARED
    }
}
/// Buffers the table on the card holds.
pub const BUFFERS: usize = 4096;
pub const TABLE: &str = "moenet_buffers";
pub const FAULT: &str = "moenet_fault";

/// One checked instruction. The card reports its position in the list.
#[derive(Clone, Debug, PartialEq)]
pub struct Site {
    pub kernel: String,
    pub text: String,
}

const SUPPORT: &str = r#"
.visible .global .align 8 .u64 moenet_buffers[8193];
.visible .global .align 8 .u32 moenet_fault[8];
.global .align 16 .u32 moenet_sink[4];
.func moenet_record(.param .b64 at, .param .b32 code, .param .b32 space)
{
    .reg .b32 %r<8>; .reg .b64 %rd<2>; .reg .pred %p<2>;
    atom.global.cas.b32 %r0, [moenet_fault], 0, 1;
    setp.ne.u32 %p0, %r0, 0;
    @%p0 bra $Lrecorded;
    ld.param.b64 %rd0, [at];
    ld.param.b32 %r1, [code];
    ld.param.b32 %r2, [space];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    st.global.u32 [moenet_fault+4], %r1;
    st.global.u32 [moenet_fault+8], %r2;
    st.global.u32 [moenet_fault+12], %r3;
    st.global.u64 [moenet_fault+16], %rd0;
    st.global.u32 [moenet_fault+24], %r4;
$Lrecorded:
    ret;
}
.func (.param .b64 result) moenet_global(.param .b64 at, .param .b32 code)
{
    .reg .b32 %r<12>; .reg .b64 %rd<12>; .reg .pred %p<8>;
    ld.param.b64 %rd0, [at];
    ld.param.b32 %r0, [code];
    shr.u32 %r1, %r0, 1;
    and.b32 %r1, %r1, 7;
    mov.b64 %rd1, 1;
    shl.b64 %rd1, %rd1, %r1;
    sub.u64 %rd2, %rd1, 1;
    and.b64 %rd2, %rd0, %rd2;
    mov.b32 %r6, 1;
    setp.ne.u64 %p0, %rd2, 0;
    @%p0 bra $Lbad;
    mov.b32 %r6, 0;
    mov.b64 %rd3, moenet_buffers;
    ld.global.u64 %rd4, [%rd3];
    cvt.u32.u64 %r3, %rd4;
    mov.b32 %r2, 0;
$Lsearch:
    setp.ge.u32 %p1, %r2, %r3;
    @%p1 bra $Lfound;
    add.u32 %r4, %r2, %r3;
    shr.u32 %r4, %r4, 1;
    mul.wide.u32 %rd5, %r4, 16;
    add.u64 %rd5, %rd5, %rd3;
    ld.global.u64 %rd6, [%rd5+8];
    setp.le.u64 %p2, %rd6, %rd0;
    @%p2 bra $Lupper;
    mov.b32 %r3, %r4;
    bra $Lsearch;
$Lupper:
    add.u32 %r2, %r4, 1;
    bra $Lsearch;
$Lfound:
    setp.eq.u32 %p3, %r2, 0;
    @%p3 bra $Lbad;
    mul.wide.u32 %rd5, %r2, 16;
    add.u64 %rd5, %rd5, %rd3;
    ld.global.u64 %rd7, [%rd5];
    setp.le.u64 %p4, %rd7, %rd0;
    @%p4 bra $Lbad;
    sub.u64 %rd8, %rd7, %rd0;
    setp.lt.u64 %p5, %rd8, %rd1;
    @%p5 bra $Lbad;
    st.param.b64 [result], %rd0;
    ret;
$Lbad:
    {
        .param .b64 a; .param .b32 b; .param .b32 c;
        st.param.b64 [a], %rd0; st.param.b32 [b], %r0; st.param.b32 [c], %r6;
        call moenet_record, (a, b, c);
    }
    mov.b64 %rd9, moenet_sink;
    st.param.b64 [result], %rd9;
    ret;
}
.func (.param .b32 result) moenet_window(.param .b64 at, .param .b32 code, .param .b64 size, .param .b32 space)
{
    .reg .b32 %r<8>; .reg .b64 %rd<8>; .reg .pred %p<4>;
    ld.param.b64 %rd0, [at];
    ld.param.b32 %r0, [code];
    ld.param.b64 %rd1, [size];
    ld.param.b32 %r2, [space];
    shr.u32 %r1, %r0, 1;
    and.b32 %r1, %r1, 7;
    mov.b64 %rd2, 1;
    shl.b64 %rd2, %rd2, %r1;
    sub.u64 %rd3, %rd2, 1;
    and.b64 %rd3, %rd0, %rd3;
    setp.ne.u64 %p0, %rd3, 0;
    @%p0 bra $Lbad;
    setp.ge.u64 %p1, %rd0, %rd1;
    @%p1 bra $Lbad;
    sub.u64 %rd4, %rd1, %rd0;
    setp.lt.u64 %p2, %rd4, %rd2;
    @%p2 bra $Lbad;
    mov.b32 %r3, 1;
    st.param.b32 [result], %r3;
    ret;
$Lbad:
    {
        .param .b64 a; .param .b32 b; .param .b32 c;
        st.param.b64 [a], %rd0; st.param.b32 [b], %r0; st.param.b32 [c], %r2;
        call moenet_record, (a, b, c);
    }
    mov.b32 %r3, 0;
    st.param.b32 [result], %r3;
    ret;
}
"#;

fn uncomment(source: &str) -> String {
    let (mut out, mut rest) = (String::new(), source);
    while let Some(i) = rest.find('/') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        if rest.starts_with("//") {
            rest = &rest[rest.find('\n').unwrap_or(rest.len())..];
        } else if rest.starts_with("/*") {
            rest = &rest[rest.find("*/").map_or(rest.len(), |e| e + 2)..];
        } else {
            out.push('/');
            rest = &rest[1..];
        }
    }
    out + rest
}

pub(super) enum Token {
    /// Ends with its semicolon.
    Statement(String),
    Open(String),
    Close,
    Label(String),
}

/// Statements and block borders. Vector operands and initializers have braces
/// of their own, which belong to the statement.
pub(super) fn tokens(source: &str) -> Vec<Token> {
    let (mut out, mut text, mut inner) = (vec![], String::new(), 0);
    for c in source.chars() {
        let begun = text.trim_start();
        let plain = begun.starts_with(|c: char| c.is_ascii_alphabetic() || c == '@')
            || [".global", ".visible .global", ".const"]
                .iter()
                .any(|p| begun.starts_with(p));
        match c {
            '{' if plain => {
                inner += 1;
                text.push(c)
            }
            '}' if inner > 0 => {
                inner -= 1;
                text.push(c)
            }
            '{' => out.push(Token::Open(std::mem::take(&mut text))),
            '}' => {
                assert!(
                    text.trim().is_empty(),
                    "PTX statement without an end: {text}"
                );
                text.clear();
                out.push(Token::Close)
            }
            ';' => {
                text.push(c);
                out.push(Token::Statement(std::mem::take(&mut text)))
            }
            ':' if begun.starts_with('$') || is_name(begun) => {
                text.push(c);
                out.push(Token::Label(std::mem::take(&mut text)))
            }
            _ => text.push(c),
        }
    }
    assert!(text.trim().is_empty(), "PTX ends inside a statement");
    out
}
fn is_name(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || "_$".contains(c))
}

/// The bytes of an access, from the last two parts of the operation.
fn width(op: &str) -> Result<u32, String> {
    let bits = op
        .rsplit('.')
        .next()
        .and_then(|t| {
            t.trim_start_matches(|c: char| c.is_ascii_alphabetic())
                .parse::<u32>()
                .ok()
        })
        .ok_or_else(|| format!("unknown PTX type in {op}"))?;
    let lanes = if op.contains(".v2.") {
        2
    } else if op.contains(".v4.") {
        4
    } else {
        1
    };
    let bytes = bits / 8 * lanes;
    if !matches!(bytes, 1 | 2 | 4 | 8 | 16) {
        return Err(format!("unknown PTX access size in {op}"));
    }
    Ok(bytes)
}

/// Adds the checks. Returns the module and what each site number means.
pub fn instrument(source: &str) -> Result<(String, Vec<Site>), String> {
    let source = uncomment(source);
    let header = source
        .find(".address_size 64")
        .ok_or("PTX without a 64-bit header")?
        + ".address_size 64".len();
    let mut out = format!("{}\n{SUPPORT}", &source[..header]);
    let mut sites = vec![];
    let (mut kernel, mut depth) = (String::new(), 0);
    // Bytes of each .local array of this function.
    let mut locals = BTreeMap::<String, u64>::new();
    for token in tokens(&source[header..]) {
        match token {
            Token::Open(head) => {
                if depth == 0 {
                    locals.clear();
                    let words = head.replace('(', " ( ");
                    let mut words = words
                        .split_whitespace()
                        .skip_while(|w| *w != ".entry" && *w != ".func");
                    words.next();
                    kernel = words.find(|w| is_name(w)).unwrap_or("function").into();
                }
                depth += 1;
                out.push_str(&head);
                out.push_str("{\n");
            }
            Token::Close => {
                depth -= 1;
                out.push_str("\n}\n");
            }
            Token::Label(l) => out.push_str(&l),
            Token::Statement(s) => {
                let line = s.trim();
                if let Some(array) = line.strip_prefix(".local") {
                    let (name, size) = array_of(array)?;
                    locals.insert(name, size);
                }
                if line.starts_with(".shared") {
                    return Err(format!("static shared memory in {kernel}"));
                }
                match access(line, &locals, sites.len(), shared_bytes(&kernel))? {
                    Some(checked) => {
                        sites.push(Site {
                            kernel: kernel.clone(),
                            text: line.split_whitespace().collect::<Vec<_>>().join(" "),
                        });
                        out.push_str(&checked);
                    }
                    None => out.push_str(&s),
                }
            }
        }
    }
    Ok((out, sites))
}

fn array_of(text: &str) -> Result<(String, u64), String> {
    let bad = || format!("unknown PTX array {text}");
    let (head, size) = text.trim_end_matches(';').split_once('[').ok_or_else(bad)?;
    let count: u64 = size
        .trim_end()
        .trim_end_matches(']')
        .parse()
        .map_err(|_| bad())?;
    let name = head.split_whitespace().last().ok_or_else(bad)?;
    let kind = head.split_whitespace().rev().nth(1).ok_or_else(bad)?;
    Ok((name.into(), count * u64::from(width(kind)?)))
}

/// The statement with its check, or None if it does not use memory.
fn access(
    line: &str,
    locals: &BTreeMap<String, u64>,
    id: usize,
    room: u32,
) -> Result<Option<String>, String> {
    let (guard, body) = match line.strip_prefix('@') {
        Some(rest) => {
            let (p, body) = rest
                .split_once(char::is_whitespace)
                .ok_or("PTX guard without an instruction")?;
            (Some(p), body.trim_start())
        }
        None => (None, line),
    };
    let (op, operands) = body.split_once(char::is_whitespace).unwrap_or((body, ""));
    let parts = op.split('.').collect::<Vec<_>>();
    let family = parts[0];
    match family {
        "ld" | "ldu" | "st" | "atom" | "red" => {}
        // Turns an address into the same one. Its use is checked.
        "cvta" if parts.contains(&"global") => return Ok(None),
        "prefetch" | "prefetchu" | "tex" | "tld4" | "suld" | "sust" | "sured" | "alloca"
        | "cvta" => {
            return Err(format!("no bounds check for {op}"));
        }
        _ => return Ok(None),
    }
    if parts.contains(&"param") || parts.contains(&"const") {
        return Ok(None);
    }
    let space = ["global", "shared", "local"]
        .into_iter()
        .find(|s| parts.contains(s));
    let (open, close) = (operands.rfind('['), operands.rfind(']'));
    let (Some(open), Some(close)) = (open, close) else {
        return Err(format!("no address in {line}"));
    };
    let address = operands[open + 1..close].replace(' ', "");
    let (base, offset) = match address.rfind(['+', '-']).filter(|&i| i > 0) {
        Some(i) => (
            address[..i].trim_end_matches('+'),
            address[i..].trim_start_matches('+').to_string(),
        ),
        None => (&address[..], "0".into()),
    };
    let (before, after) = (&operands[..open], &operands[close + 1..]);
    let bytes = width(op)?;
    let write = u32::from(!matches!(family, "ld" | "ldu"));
    let code = (id as u32) << 4 | bytes.ilog2() << 1 | write;
    let skip = match guard {
        Some(p) if p.starts_with('!') => format!("@{} bra $Lmb_{id};", &p[1..]),
        Some(p) => format!("@!{p} bra $Lmb_{id};"),
        None => String::new(),
    };
    let wide = |narrow: bool| {
        if narrow {
            format!("cvt.u64.u32 mb_a, {base}; add.s64 mb_a, mb_a, {offset}; and.b64 mb_a, mb_a, 0xffffffff;")
        } else {
            format!("mov.b64 mb_a, {base}; add.s64 mb_a, mb_a, {offset};")
        }
    };
    let checked = match space {
        Some("global") | None => {
            // A generic address must be one of global memory as well.
            let to_global = if space.is_none() {
                "cvta.to.global.u64 mb_a, mb_a;"
            } else {
                ""
            };
            let op = if space.is_none() {
                if family == "atom" || family == "red" {
                    return Err(format!("generic atomic {op}"));
                }
                format!("{family}.global.{}", parts[1..].join("."))
            } else {
                op.into()
            };
            format!(
                "{{ .reg .b64 mb_a; {skip} {} {to_global}
  {{ .param .b64 mb_0; .param .b32 mb_1; .param .b64 mb_2;
  st.param.b64 [mb_0], mb_a; st.param.b32 [mb_1], {code};
  call (mb_2), moenet_global, (mb_0, mb_1); ld.param.b64 mb_a, [mb_2]; }}
  {op} {before}[mb_a]{after}\n",
                wide(false)
            )
        }
        Some(window) => {
            let shared = window == "shared";
            let (at, size, number) = if shared {
                (wide(!base.starts_with("%rd")), u64::from(room), 2)
            } else {
                // Only an address relative to the array itself is known to
                // belong to it, which is how the compiler writes them.
                let (name, size) = locals
                    .iter()
                    .next()
                    .filter(|_| locals.len() == 1)
                    .ok_or("local memory without one array")?;
                let from = format!(
                    "{{ .reg .b64 mb_l; mov.b64 mb_l, {name}; sub.s64 mb_a, mb_a, mb_l; }}"
                );
                (wide(false) + &from, *size, 3)
            };
            let other = if family == "ld" || family == "atom" {
                // A load must still set its registers.
                let result = operands[..open].trim_end().trim_end_matches(',');
                let kind = parts[parts.iter().position(|p| *p == window).unwrap() + 1..]
                    .iter()
                    .filter(|p| {
                        p.starts_with(['v', 'b', 'u', 's', 'f'])
                            && p.ends_with(|c: char| c.is_ascii_digit())
                    })
                    .copied()
                    .collect::<Vec<_>>()
                    .join(".");
                format!("@!mb_p ld.global.{kind} {result}, [moenet_sink];")
            } else {
                String::new()
            };
            format!(
                "{{ .reg .b64 mb_a; .reg .b32 mb_r; .reg .pred mb_p; {skip} {at}
  {{ .param .b64 mb_0; .param .b32 mb_1; .param .b64 mb_2; .param .b32 mb_3; .param .b32 mb_4;
  st.param.b64 [mb_0], mb_a; st.param.b32 [mb_1], {code}; st.param.b64 [mb_2], {size}; st.param.b32 [mb_3], {number};
  call (mb_4), moenet_window, (mb_0, mb_1, mb_2, mb_3); ld.param.b32 mb_r, [mb_4]; }}
  setp.ne.b32 mb_p, mb_r, 0; {other}
  @mb_p {body}\n"
            )
        }
    };
    let end = if guard.is_some() {
        format!("$Lmb_{id}:\n")
    } else {
        String::new()
    };
    Ok(Some(format!("{checked}{end} }}\n")))
}

/// The card's record as text. `buffers` are the (start, end) pairs it used.
pub fn describe(fault: &[u32; 8], sites: &[Site], buffers: &[(u64, u64)]) -> Option<String> {
    if fault[0] == 0 {
        return None;
    }
    let (code, at) = (fault[1], u64::from(fault[5]) << 32 | u64::from(fault[4]));
    let site = sites.get((code >> 4) as usize);
    let (kernel, text) = site.map_or(("?", "?"), |s| (&s.kernel, &s.text));
    let (size, what) = (
        1u64 << (code >> 1 & 7),
        ["read", "write"][(code & 1) as usize],
    );
    let place = match fault[2] {
        1 => "misaligned global address".to_string(),
        2 => format!("shared memory, byte {at} of {}", shared_bytes(kernel)),
        3 => format!("local memory, byte {} of the array", at as i64),
        _ => {
            let before = buffers.iter().enumerate().rev().find(|(_, b)| b.0 <= at);
            let after = buffers.iter().enumerate().find(|(_, b)| b.0 > at);
            let past = before.map(|(i, b)| {
                format!(
                    "starts {} bytes into buffer {i} of {} bytes",
                    at - b.0,
                    b.1 - b.0
                )
            });
            let ahead = after.map(|(i, b)| format!("{} bytes before buffer {i}", b.0 - at));
            [past, ahead]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
                .join(", ")
        }
    };
    Some(format!(
        "VIOLATION in {kernel}: {size}-byte {what}, {place}, group {} lane {}, at `{text}`",
        fault[3], fault[6]
    ))
}
