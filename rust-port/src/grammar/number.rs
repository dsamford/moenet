//! Decimal numbers between two bounds, compared digit by digit.
use super::program::{Expr, Source};

/// Digits before and after the point. Stops endless numbers.
pub(super) const DIGITS: usize = 64;

/// A bound, from decimal notation.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Bound {
    pub negative: bool,
    whole: Vec<u8>,
    part: Vec<u8>,
    /// The bound itself does not count.
    pub open: bool,
}
impl Bound {
    pub(super) fn new(text: &str, open: bool) -> Option<Self> {
        let (negative, text) = match text.strip_prefix('-') {
            Some(t) => (true, t),
            None => (false, text),
        };
        let (whole, part) = text.split_once('.').unwrap_or((text, ""));
        let digits = |s: &str| {
            s.bytes()
                .map(|b| b.checked_sub(b'0').filter(|d| *d < 10))
                .collect::<Option<Vec<_>>>()
        };
        let whole = digits(whole.trim_start_matches('0'))?;
        let part = digits(part.trim_end_matches('0'))?;
        if whole.len() >= DIGITS || part.len() >= DIGITS {
            return None;
        }
        let zero = whole.is_empty() && part.is_empty();
        Some(Self {
            negative: negative && !zero,
            whole,
            part,
            open,
        })
    }
    /// The first integer inside, None beyond 30 digits.
    pub(super) fn integer(&self, lower: bool) -> Option<i128> {
        if self.whole.len() > 30 {
            return None;
        }
        let v = self.whole.iter().fold(0, |v, d| v * 10 + *d as i128);
        let v = if self.negative { -v } else { v };
        let away = if self.part.is_empty() {
            self.open
        } else {
            self.negative != lower
        };
        Some(match lower {
            true => v + away as i128,
            false => v - away as i128,
        })
    }
    fn zero() -> Self {
        Self {
            negative: false,
            whole: vec![],
            part: vec![],
            open: false,
        }
    }
    fn is_zero(&self) -> bool {
        self.whole.is_empty() && self.part.is_empty()
    }
}
/// The stricter of two lower bounds, or of two upper ones.
pub(super) fn stricter(a: Option<Bound>, b: Option<Bound>, lower: bool) -> Option<Bound> {
    let (Some(a), Some(b)) = (a.clone(), b.clone()) else {
        return a.or(b);
    };
    let size = |x: &Bound| (x.whole.len(), x.whole.clone(), x.part.clone());
    let order = match (a.negative, b.negative) {
        (false, true) => std::cmp::Ordering::Greater,
        (true, false) => std::cmp::Ordering::Less,
        (false, false) => size(&a).cmp(&size(&b)),
        (true, true) => size(&b).cmp(&size(&a)),
    };
    Some(match order {
        std::cmp::Ordering::Equal => Bound {
            open: a.open || b.open,
            ..a
        },
        o if (o == std::cmp::Ordering::Greater) == lower => a,
        _ => b,
    })
}

fn digit(a: u8, b: u8) -> Expr {
    Expr::Chars(vec![(b'0' as u32 + a as u32, b'0' as u32 + b as u32)])
}
fn many(min: u32, max: u32) -> Expr {
    Expr::Repeat(Box::new(digit(0, 9)), min, max)
}
/// Numbers from `low` to `high`, with up to `places` digits after the point.
pub(super) fn between(
    source: &mut Source,
    low: Option<&Bound>,
    high: Option<&Bound>,
    places: usize,
) -> Expr {
    let zero = Bound::zero();
    let flip = |b: &Bound| Bound {
        negative: false,
        ..b.clone()
    };
    let mut out = vec![];
    if high.is_none_or(|h| !h.negative) {
        let from = low.filter(|l| !l.negative).unwrap_or(&zero);
        out.push(size(source, from, high, places));
    }
    if low.is_none_or(|l| l.negative || (l.is_zero() && !l.open)) {
        let from = high
            .filter(|h| h.negative || h.is_zero())
            .map(flip)
            .unwrap_or(zero);
        let to = low.map(flip);
        out.push(Expr::Seq(vec![
            Expr::Text("-".into()),
            size(source, &from, to.as_ref(), places),
        ]));
    }
    Expr::Alt(out)
}
/// Sizes without a sign.
fn size(source: &mut Source, low: &Bound, high: Option<&Bound>, places: usize) -> Expr {
    let mut out = vec![];
    let least = low.whole.len().max(1);
    let most = high.map_or(least, |h| h.whole.len().max(1));
    for n in least..=most {
        let w = Walk {
            low,
            high,
            n,
            places,
        };
        let (tight_low, tight_high) = (n == least, high.is_some() && n == most);
        out.push(w.whole(source, &mut vec![None; 4 * n], 0, tight_low, tight_high));
    }
    if high.is_none() {
        // Longer numbers are larger.
        let more = vec![
            digit(1, 9),
            many(least as u32, DIGITS as u32 - 1),
            free(places),
        ];
        out.push(Expr::Seq(more));
    }
    Expr::Alt(out)
}
fn free(places: usize) -> Expr {
    if places == 0 {
        return Expr::Empty;
    }
    let part = Expr::Seq(vec![Expr::Text(".".into()), many(1, places as u32)]);
    Expr::Repeat(Box::new(part), 0, 1)
}
struct Walk<'a> {
    low: &'a Bound,
    high: Option<&'a Bound>,
    /// Digits before the point.
    n: usize,
    places: usize,
}
impl Walk<'_> {
    /// The digits from `i` on. `a` and `b`: equal to the bound so far.
    fn whole(
        &self,
        source: &mut Source,
        known: &mut Vec<Option<usize>>,
        i: usize,
        a: bool,
        b: bool,
    ) -> Expr {
        if i == self.n {
            return self.part(source, 0, a, b);
        }
        let slot = 4 * i + 2 * a as usize + b as usize;
        if let Some(r) = known[slot] {
            return Expr::Rule(r);
        }
        let at = |x: &Bound| if x.whole.is_empty() { 0 } else { x.whole[i] };
        let least = if i == 0 && self.n > 1 { 1 } else { 0 };
        let from = if a { at(self.low).max(least) } else { least };
        let to = if b { self.high.map_or(9, at) } else { 9 };
        let mut out = vec![];
        self.split(
            a.then(|| at(self.low)),
            b.then_some(to),
            from,
            to,
            |x, y, a, b| {
                out.push(Expr::Seq(vec![
                    digit(x, y),
                    self.whole(source, known, i + 1, a, b),
                ]));
            },
        );
        source.rules.push(Expr::Alt(out));
        known[slot] = Some(source.rules.len() - 1);
        Expr::Rule(source.rules.len() - 1)
    }
    /// Groups of digits that leave the comparison in the same state.
    fn split(
        &self,
        low: Option<u8>,
        high: Option<u8>,
        from: u8,
        to: u8,
        mut each: impl FnMut(u8, u8, bool, bool),
    ) {
        let mut x = from;
        while x <= to {
            let (a, b) = (low == Some(x), high == Some(x));
            let mut y = x;
            while y < to && (low == Some(y + 1), high == Some(y + 1)) == (a, b) && !a && !b {
                y += 1;
            }
            each(x, y, a, b);
            x = y + 1;
        }
    }
    /// Everything from the point on, `j` digits after it.
    fn part(&self, source: &mut Source, j: usize, a: bool, b: bool) -> Expr {
        let rest = |x: &Bound| x.part.len() > j;
        // Whether the number may stop here.
        let stop = (!a || (!rest(self.low) && !self.low.open))
            && (!b || self.high.is_none_or(|h| rest(h) || !h.open));
        let mut out = vec![];
        if stop {
            out.push(Expr::Empty);
        }
        if j < self.places {
            let point = |e: Expr| {
                if j == 0 {
                    Expr::Seq(vec![Expr::Text(".".into()), e])
                } else {
                    e
                }
            };
            if !a && !b {
                if j == 0 {
                    return free(self.places);
                }
                return many(0, (self.places - j) as u32);
            }
            let at = |x: &Bound| x.part.get(j).copied().unwrap_or(0);
            let (low, high) = (
                a.then(|| at(self.low)),
                if b { self.high.map(at) } else { None },
            );
            let mut more = vec![];
            self.split(
                low,
                high,
                low.unwrap_or(0),
                high.unwrap_or(9),
                |x, y, a, b| {
                    more.push(Expr::Seq(vec![digit(x, y), self.part(source, j + 1, a, b)]));
                },
            );
            source.rules.push(Expr::Alt(more));
            out.push(point(Expr::Rule(source.rules.len() - 1)));
        }
        Expr::Alt(out)
    }
}
