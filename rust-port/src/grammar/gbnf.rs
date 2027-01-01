//! GBNF as in llama.cpp b13735, token names included. Written from its
//! behaviour: https://github.com/ggml-org/llama.cpp/blob/b13735/grammars
use super::program::{complement, normal, Expr, Source, UNLIMITED};
use super::Error;
use std::collections::HashMap;

const DEPTH: usize = 128;
/// More rounds than this are refused.
const ROUNDS: u32 = 1 << 20;

struct Parser<'a> {
    text: &'a str,
    at: usize,
    names: HashMap<&'a str, usize>,
    rules: Vec<Option<Expr>>,
    token: &'a dyn Fn(&str) -> Option<u32>,
}
type Parsed<T> = Result<T, Error>;

impl<'a> Parser<'a> {
    fn fail<T>(&self, what: &str) -> Parsed<T> {
        let before = &self.text[..self.at];
        let line = before.matches('\n').count() + 1;
        let column = before.rsplit('\n').next().unwrap_or("").chars().count() + 1;
        Err(Error::Grammar(format!(
            "{what} at line {line}, column {column}"
        )))
    }
    fn rest(&self) -> &'a str {
        &self.text[self.at..]
    }
    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }
    fn eat(&mut self, s: &str) -> bool {
        let yes = self.rest().starts_with(s);
        if yes {
            self.at += s.len();
        }
        yes
    }
    fn space(&mut self, lines: bool) {
        while let Some(c) = self.peek() {
            match c {
                ' ' | '\t' => self.at += 1,
                '\r' | '\n' if lines => self.at += 1,
                '#' => {
                    let rest = self.rest();
                    self.at += rest.find(['\r', '\n']).unwrap_or(rest.len());
                }
                _ => break,
            }
        }
    }
    fn word(&mut self, ok: impl Fn(char) -> bool) -> &'a str {
        let rest = self.rest();
        let n = rest.find(|c| !ok(c)).unwrap_or(rest.len());
        self.at += n;
        &rest[..n]
    }
    fn number(&mut self) -> Parsed<u32> {
        let s = self.word(|c| c.is_ascii_digit());
        match s.parse() {
            Ok(n) => Ok(n),
            Err(_) => self.fail(if s.is_empty() {
                "expecting a number"
            } else {
                "too large a number"
            }),
        }
    }
    fn rule(&mut self, name: &'a str) -> usize {
        *self.names.entry(name).or_insert_with(|| {
            self.rules.push(None);
            self.rules.len() - 1
        })
    }
    fn char(&mut self) -> Parsed<u32> {
        let Some(c) = self.peek() else {
            return self.fail("unexpected end");
        };
        if c != '\\' {
            self.at += c.len_utf8();
            return Ok(c as u32);
        }
        let Some(c) = self.rest()[1..].chars().next() else {
            return self.fail("unexpected end");
        };
        let digits = match c {
            'x' => 2,
            'u' => 4,
            'U' => 8,
            't' | 'r' | 'n' | '\\' | '"' | '[' | ']' | '-' => {
                self.at += 2;
                return Ok(match c {
                    't' => 9,
                    'r' => 13,
                    'n' => 10,
                    c => c as u32,
                });
            }
            _ => return self.fail("unknown escape"),
        };
        let hex = self
            .rest()
            .get(2..2 + digits)
            .filter(|h| h.bytes().all(|b| b.is_ascii_hexdigit()));
        match hex.and_then(|h| u32::from_str_radix(h, 16).ok()) {
            Some(v) if v <= 0x10ffff => {
                self.at += 2 + digits;
                Ok(v)
            }
            _ => self.fail("bad code point"),
        }
    }
    fn tokens(&mut self) -> Parsed<Expr> {
        let not = self.eat("!");
        let from = self.at;
        if !self.eat("<") {
            return self.fail("expecting <");
        }
        let mut ids = vec![];
        if self.eat("[") {
            loop {
                let a = self.number()?;
                let b = if self.eat("-") { self.number()? } else { a };
                if b < a {
                    return self.fail("invalid token range");
                }
                ids.push((a, b));
                if !self.eat(",") {
                    break;
                }
            }
            if !self.eat("]>") {
                return self.fail("expecting ]>");
            }
        } else {
            let Some(n) = self.rest().find('>') else {
                return self.fail("expecting >");
            };
            let Some(id) = (self.token)(&self.text[from..self.at + n + 1]) else {
                return self.fail("unknown token");
            };
            self.at += n + 1;
            ids.push((id, id));
        }
        Ok(Expr::Token {
            ids: normal(ids),
            not,
        })
    }
    fn alternatives(&mut self, nested: bool, depth: usize) -> Parsed<Expr> {
        if depth > DEPTH {
            return self.fail("too many nested groups");
        }
        let mut all = vec![self.sequence(nested, depth)?];
        while self.eat("|") {
            self.space(true);
            all.push(self.sequence(nested, depth)?);
        }
        Ok(if all.len() == 1 {
            all.remove(0)
        } else {
            Expr::Alt(all)
        })
    }
    fn sequence(&mut self, nested: bool, depth: usize) -> Parsed<Expr> {
        let mut all: Vec<Expr> = vec![];
        // Whether the last item can be repeated.
        let mut item = false;
        while let Some(c) = self.peek() {
            match c {
                '"' => {
                    self.at += 1;
                    let mut out = vec![];
                    while self.peek() != Some('"') {
                        let c = self.char()?;
                        out.push(Expr::Chars(vec![(c, c)]));
                    }
                    self.at += 1;
                    item = !out.is_empty();
                    if item {
                        all.push(Expr::Seq(out));
                    }
                }
                '[' => {
                    self.at += 1;
                    let not = self.eat("^");
                    let mut class = vec![];
                    while self.peek() != Some(']') {
                        let a = self.char()?;
                        let rest = self.rest();
                        let mut b = a;
                        if rest.starts_with('-') && !rest.starts_with("-]") {
                            self.at += 1;
                            b = self.char()?;
                        }
                        class.push((a, b));
                    }
                    self.at += 1;
                    item = !class.is_empty();
                    if item {
                        all.push(Expr::Chars(if not {
                            complement(class)
                        } else {
                            normal(class)
                        }));
                    }
                }
                '<' | '!' => {
                    all.push(self.tokens()?);
                    item = true;
                }
                '.' => {
                    self.at += 1;
                    all.push(Expr::Chars(complement(vec![])));
                    item = true;
                }
                '(' => {
                    self.at += 1;
                    self.space(true);
                    all.push(self.alternatives(true, depth + 1)?);
                    if !self.eat(")") {
                        return self.fail("expecting )");
                    }
                    item = true;
                }
                '*' | '+' | '?' | '{' => {
                    let from = self.at;
                    self.at += 1;
                    let (min, max) = match c {
                        '*' => (0, UNLIMITED),
                        '+' => (1, UNLIMITED),
                        '?' => (0, 1),
                        _ => self.rounds(nested)?,
                    };
                    if !item {
                        self.at = from;
                        return self.fail("nothing to repeat");
                    }
                    let e = all.pop().unwrap_or(Expr::Empty);
                    all.push(Expr::Repeat(Box::new(e), min, max));
                }
                c if name(c) => {
                    let n = self.word(name);
                    let r = self.rule(n);
                    all.push(Expr::Rule(r));
                    item = true;
                }
                _ => break,
            }
            self.space(nested);
        }
        Ok(if all.len() == 1 {
            all.remove(0)
        } else {
            Expr::Seq(all)
        })
    }
    fn rounds(&mut self, nested: bool) -> Parsed<(u32, u32)> {
        self.space(nested);
        let min = self.number()?;
        self.space(nested);
        let mut max = min;
        if self.eat(",") {
            self.space(nested);
            max = UNLIMITED;
            if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                max = self.number()?;
                self.space(nested);
            }
        }
        if !self.eat("}") {
            return self.fail("expecting }");
        }
        if min > max || min > ROUNDS || (max > ROUNDS && max != UNLIMITED) {
            return self.fail("invalid number of repetitions");
        }
        Ok((min, max))
    }
}
fn name(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '-'
}

/// `token` gives the ID of a token by its text, angle brackets included.
pub(super) fn parse(text: &str, token: &dyn Fn(&str) -> Option<u32>) -> Parsed<(Source, usize)> {
    let mut p = Parser {
        text,
        at: 0,
        names: HashMap::new(),
        rules: vec![],
        token,
    };
    p.space(true);
    while !p.rest().is_empty() {
        let n = p.word(name);
        if n.is_empty() {
            return p.fail("expecting a rule name");
        }
        let r = p.rule(n);
        p.space(false);
        if !p.eat("::=") {
            return p.fail("expecting ::=");
        }
        p.space(true);
        let e = p.alternatives(false, 0)?;
        p.rules[r] = Some(e);
        if !p.rest().is_empty() && !p.rest().starts_with(['\r', '\n']) {
            return p.fail("expecting a new line");
        }
        p.space(true);
    }
    let Some(&root) = p.names.get("root") else {
        return Err(Error::Grammar("there is no rule named root".into()));
    };
    let mut rules = vec![];
    for e in p.rules {
        match e {
            Some(e) => rules.push(e),
            None => return Err(Error::Grammar("a rule is used but not defined".into())),
        }
    }
    Ok((
        Source {
            rules,
            objects: vec![],
        },
        root,
    ))
}
