//! Proof for NVIDIA GPUs before Volta (sm_6x): all lanes of a warp reach every
//! shuffle, vote and barrier together. The PTX manual leaves the result
//! undefined otherwise. Newer GPUs wait for the missing lanes, so a test on
//! one of them says nothing about this.
//!
//! The check reads the PTX of one entry. It tracks which bits of a register
//! can differ between the lanes of a warp, finds the branches that can split a
//! warp, and the code between such a branch and its immediate postdominator,
//! where a warp joins again. None of the instructions above may be there.
//! Everything that it doesn't know counts as different, so it can refuse a
//! correct kernel, and then the engine doesn't use that kernel on these GPUs.
//!
//! Assumed: groups have a multiple of 32 threads, lanes that read one address
//! with one instruction get one value, and the driver's compiler keeps the
//! properties of the PTX.
use std::collections::{BTreeMap, BTreeSet};

/// Parameter words in which these bits are always zero. The engine checks that
/// before each launch. The last word selects GGML's arithmetic, which isn't
/// used here. `combine_pack` packs whole blocks of 32 values.
#[allow(dead_code)]
pub fn facts(entry: &str) -> Vec<(usize, u32)> {
    let mut facts = vec![(31, u32::MAX)];
    if entry == "combine_pack" {
        facts.push((4, 31));
    }
    facts
}

/// Bits that can differ between lanes, and bits that are zero or one in all.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Bits {
    differ: u64,
    zero: u64,
    one: u64,
    /// False before the first assignment. Joining a value gives that value.
    set: bool,
}
const ALL: u64 = u64::MAX;
const NOTHING: Bits = Bits {
    differ: 0,
    zero: ALL,
    one: ALL,
    set: false,
};
const SAME: Bits = Bits::new(0, 0);
const ANY: Bits = Bits::new(ALL, 0);

impl Bits {
    const fn new(differ: u64, zero: u64) -> Self {
        Self {
            differ,
            zero,
            one: 0,
            set: true,
        }
    }
    const fn constant(value: u64) -> Self {
        Self {
            differ: 0,
            zero: !value,
            one: value,
            set: true,
        }
    }
    fn known(self) -> Option<u64> {
        (self.set && self.zero ^ self.one == ALL).then_some(self.one)
    }
    fn join(self, other: Self) -> Self {
        Self {
            differ: self.differ | other.differ,
            zero: self.zero & other.zero,
            one: self.one & other.one,
            set: self.set || other.set,
        }
    }
    /// The same in all lanes?
    fn uniform(self) -> bool {
        self.differ == 0
    }
}

struct Step<'a> {
    guard: Option<&'a str>,
    name: &'a str,
    args: Vec<&'a str>,
    text: &'a str,
}

impl Step<'_> {
    /// Number of leading operands that are results: `p|q` and `{a, b}`.
    fn writes(&self) -> usize {
        let operands = self
            .text
            .split_once(self.name)
            .map_or("", |(_, o)| o)
            .trim();
        if let Some(list) = operands.strip_prefix('{').and_then(|o| o.split('}').next()) {
            return list.split(',').count();
        }
        1 + usize::from(operands.split(',').next().is_some_and(|d| d.contains('|')))
    }
}

fn number(text: &str) -> Option<u64> {
    if let Some(bits) = text.strip_prefix("0f") {
        return u64::from_str_radix(bits, 16).ok();
    }
    if let Some(bits) = text.strip_prefix("0x") {
        return u64::from_str_radix(bits, 16).ok();
    }
    text.parse::<i64>().ok().map(|v| v as u64)
}

/// The instructions of a body and the position of each label.
fn steps(body: &str) -> Result<(Vec<Step<'_>>, BTreeMap<&str, usize>), String> {
    let (mut list, mut labels) = (vec![], BTreeMap::new());
    for line in body.lines() {
        let line = line.split("//").next().unwrap_or("").trim();
        if let Some(label) = line.strip_suffix(':') {
            labels.insert(label, list.len());
            continue;
        }
        for text in line.split(';').map(str::trim) {
            let text = text.trim_matches(|c| matches!(c, '{' | '}' | ' ' | '\t'));
            if text.is_empty() || text.starts_with('.') {
                continue;
            }
            let (guard, rest) = match text.strip_prefix('@') {
                Some(rest) => {
                    let (guard, rest) = rest
                        .split_once(char::is_whitespace)
                        .ok_or_else(|| format!("cannot read: {text}"))?;
                    (Some(guard.trim_start_matches('!')), rest.trim())
                }
                None => (None, text),
            };
            let (name, args) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
            let args = args
                .split([',', '|'])
                .map(|arg| {
                    arg.trim()
                        .trim_matches(['(', ')', '[', ']', '{', '}', '!'])
                        .trim()
                })
                .filter(|arg| !arg.is_empty())
                .collect();
            list.push(Step {
                guard,
                name,
                args,
                text,
            });
        }
    }
    Ok((list, labels))
}

struct Check<'a> {
    /// See `facts`.
    facts: &'a [(usize, u32)],
    steps: Vec<Step<'a>>,
    next: Vec<Vec<usize>>,
    values: BTreeMap<&'a str, Bits>,
    alive: Vec<bool>,
}

impl<'a> Check<'a> {
    fn new(body: &'a str, facts: &'a [(usize, u32)]) -> Result<Self, String> {
        let (steps, labels) = steps(body)?;
        let end = steps.len();
        // A trap ends the whole launch with an error, so a branch to it needs
        // no meeting point.
        let traps = |mut at: usize| {
            while at < end {
                match steps[at].name {
                    "trap" => return true,
                    "ret" | "exit" => return false,
                    name if name.starts_with("bra") => return false,
                    _ => at += 1,
                }
            }
            false
        };
        let mut next = vec![];
        for (at, step) in steps.iter().enumerate() {
            let mut to = vec![];
            match step.name {
                "ret" | "exit" | "trap" => to.push(end),
                name if name.starts_with("bra") => {
                    let label = step.args.first().ok_or("a branch without a label")?;
                    to.push(*labels.get(label).ok_or("a branch to an unknown label")?);
                }
                name if name.starts_with("brx") => return Err("brx is not supported".into()),
                _ => to.push(at + 1),
            }
            if step.guard.is_some() && to[0] != at + 1 {
                to.push(at + 1);
                let alive: Vec<_> = to.iter().copied().filter(|&t| !traps(t)).collect();
                if !alive.is_empty() {
                    to = alive;
                }
            }
            next.push(to);
        }
        let alive = vec![true; end + 1];
        Ok(Self {
            facts,
            steps,
            next,
            values: BTreeMap::new(),
            alive,
        })
    }

    fn value(&self, text: &str) -> Bits {
        if let Some(value) = number(text) {
            return Bits::constant(value);
        }
        match text {
            "%tid.x" => Bits::new(31, !1023),
            "%ntid.x" => Bits::new(0, 31),
            _ if text.starts_with("%tid") || text.starts_with("%lane") => ANY,
            "%ctaid.x" | "%nctaid.x" => SAME,
            _ if text.starts_with('%') => match text.split_once('+') {
                Some((base, _)) => sum(self.value(base), SAME),
                None => self.values.get(text).copied().unwrap_or(NOTHING),
            },
            // Inline code may name its own registers.
            _ if self.values.contains_key(text) => self.values[text],
            // Parameters and names of variables. Results of calls are below.
            _ => SAME,
        }
    }

    /// The value that a step writes, from its sources.
    fn result(&self, step: &Step<'a>) -> Bits {
        let name = step.name;
        let kind = name.split('.').next().unwrap_or("");
        let skip = step.writes();
        let v: Vec<Bits> = step.args[skip.min(step.args.len())..]
            .iter()
            .map(|a| self.value(a))
            .collect();
        let constant = |i: usize| step.args.get(skip + i).and_then(|a| number(a));
        let differ = v.iter().fold(0, |d, b| d | b.differ);
        let whole = if differ == 0 { SAME } else { ANY };
        if v.iter().any(|b| !b.set) {
            // A source follows later in the text. The next round has it.
            return NOTHING;
        }
        // Floating-point values have no useful bits.
        let integer = !name
            .split('.')
            .any(|part| matches!(part, "f16" | "f32" | "f64"));
        match kind {
            "mov" | "cvta" if v.len() == 1 => v[0],
            "cvt" if integer && v.len() == 1 => v[0],
            "ld" if name == "ld.param.b32" => {
                let word = |&&(word, _): &&(usize, u32)| {
                    step.args[1].ends_with(&format!("_param_2+{}", word * 4))
                };
                match self.facts.iter().find(word) {
                    Some(&(_, u32::MAX)) => Bits::constant(0),
                    Some(&(_, mask)) => Bits::new(0, mask.into()),
                    None => SAME,
                }
            }
            "ld" => whole,
            "and" if v.len() == 2 => Bits::new(
                v[0].differ & !v[1].zero | v[1].differ & !v[0].zero,
                v[0].zero | v[1].zero,
            ),
            "or" | "xor" if v.len() == 2 => Bits::new(differ, v[0].zero & v[1].zero),
            "shl" | "shr" if integer && v.len() == 2 => match constant(1) {
                Some(by @ 0..64) if kind == "shl" => {
                    Bits::new(v[0].differ << by, v[0].zero << by | !(ALL << by))
                }
                // Signed shifts repeat the top bit.
                Some(by @ 0..64) if name.contains(".u") => {
                    Bits::new(v[0].differ >> by, v[0].zero >> by | !(ALL >> by))
                }
                _ => whole,
            },
            "add" if integer && v.len() == 2 => sum(v[0], v[1]),
            "sub" if integer && v.len() == 2 => Bits::new(carried(differ), 0),
            "mul" if integer && v.len() == 2 && !name.contains(".hi") => product(v[0], v[1]),
            "mad" if integer && v.len() == 3 && !name.contains(".hi") => {
                sum(product(v[0], v[1]), v[2])
            }
            "setp" if v.len() == 2 => {
                let equal = v[0].known().zip(v[1].known()).map(|(a, b)| a == b);
                let op = name.split('.').nth(1).unwrap_or("");
                if let (true, Some(equal), "eq" | "ne") = (integer, equal, op) {
                    return Bits::constant(u64::from(equal == (op == "eq")));
                }
                if v[0].uniform() && v[1].uniform() || integer && self.ordered(step, &v) {
                    SAME
                } else {
                    ANY
                }
            }
            "selp" if v.len() == 3 => {
                let zero = v[0].zero & v[1].zero;
                let either = v[0].differ | v[1].differ;
                Bits::new(if v[2].uniform() { either } else { !zero }, zero)
            }
            "vote"
                if name.contains(".all") || name.contains(".any") || name.contains(".ballot") =>
            {
                SAME
            }
            "atom" | "match" | "activemask" => ANY,
            _ => whole,
        }
    }

    /// Whether a comparison of the lane number, or of a value that only differs
    /// in its low bits, has one result for the warp.
    fn ordered(&self, step: &Step<'a>, v: &[Bits]) -> bool {
        let signed = step.name.contains(".s");
        let low = |d: u64| (64 - d.leading_zeros()) as u64;
        let one = |lanes: Bits, limit: Bits, text: Option<&&str>, strict: bool| {
            let bits = low(lanes.differ);
            if !limit.uniform() || bits >= 31 || signed && lanes.zero >> 31 & 1 == 0 {
                return false;
            }
            let mask = !(ALL << bits);
            if strict {
                // lanes < limit, lanes >= limit
                limit.zero & mask == mask
            } else {
                // lanes <= limit, lanes > limit
                text.and_then(|t| number(t))
                    .is_some_and(|c| c & mask == mask)
            }
        };
        let op = step.name.split('.').nth(1).unwrap_or("");
        let strict = matches!(op, "lt" | "ge" | "lo" | "hs");
        if !strict && !matches!(op, "le" | "gt" | "ls" | "hi") {
            return false;
        }
        {
            let skip = step.writes();
            // `limit < lanes` is `lanes > limit`.
            one(v[0], v[1], step.args.get(skip + 1), strict)
                || one(v[1], v[0], step.args.get(skip), !strict)
        }
    }

    /// Steps from which the end can be reached only through the returned one.
    fn meetings(&self) -> Vec<usize> {
        let end = self.steps.len();
        let mut meet = vec![usize::MAX; end + 1];
        meet[end] = end;
        // Order by a walk from the end, as for dominators.
        let mut before = vec![vec![]; end + 1];
        for (at, to) in self.next.iter().enumerate() {
            if self.alive[at] {
                to.iter().for_each(|&t| before[t].push(at));
            }
        }
        let (mut order, mut seen) = (vec![], vec![false; end + 1]);
        let mut stack = vec![(end, 0)];
        seen[end] = true;
        while let Some((at, i)) = stack.pop() {
            if let Some(&b) = before[at].get(i) {
                stack.push((at, i + 1));
                if !seen[b] {
                    seen[b] = true;
                    stack.push((b, 0));
                }
            } else {
                order.push(at);
            }
        }
        let mut rank = vec![0; end + 1];
        order.iter().enumerate().for_each(|(i, &at)| rank[at] = i);
        loop {
            let mut changed = false;
            for &at in order.iter().rev().skip(1) {
                let mut new = usize::MAX;
                for &t in &self.next[at] {
                    if meet[t] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = t;
                        continue;
                    }
                    let (mut a, mut b) = (new, t);
                    while a != b {
                        while rank[a] < rank[b] {
                            a = meet[a];
                        }
                        while rank[b] < rank[a] {
                            b = meet[b];
                        }
                    }
                    new = a;
                }
                if meet[at] != new {
                    meet[at] = new;
                    changed = true;
                }
            }
            if !changed {
                return meet;
            }
        }
    }

    /// Steps that only some lanes of a warp may execute, with the branch.
    fn apart(&self, meet: &[usize]) -> BTreeMap<usize, usize> {
        let mut found = BTreeMap::new();
        for (at, step) in self.steps.iter().enumerate() {
            let split = self.alive[at]
                && self.next[at].len() > 1
                && step.guard.is_some_and(|g| !self.value(g).uniform());
            if !split {
                continue;
            }
            let mut open = self.next[at].clone();
            let mut seen = BTreeSet::new();
            while let Some(t) = open.pop() {
                if t != meet[at] && t < self.steps.len() && seen.insert(t) {
                    found.entry(t).or_insert(at);
                    open.extend(&self.next[t]);
                }
            }
        }
        found
    }

    /// Without the branches that the zero parameter rules out.
    fn run(mut self) -> Result<(), String> {
        self.solve();
        for at in 0..self.steps.len() {
            let step = &self.steps[at];
            let taken = step.guard.and_then(|g| self.value(g).known());
            if let (true, Some(taken)) = (self.next[at].len() > 1, taken) {
                let jump = (taken != 0) != step.text.starts_with("@!");
                self.next[at] = vec![self.next[at][usize::from(!jump)]];
            }
        }
        let mut open = vec![0];
        let mut alive = vec![false; self.steps.len() + 1];
        while let Some(at) = open.pop() {
            if !std::mem::replace(&mut alive[at], true) && at < self.steps.len() {
                open.extend(&self.next[at]);
            }
        }
        self.alive = alive;
        self.values.clear();
        self.solve();
        self.verdict()
    }

    fn solve(&mut self) {
        let meet = self.meetings();
        let mut call = 0;
        let calls: Vec<usize> = self
            .steps
            .iter()
            .map(|s| {
                call += usize::from(s.name.starts_with("call"));
                call
            })
            .collect();
        // Bits only change from equal to different, so this ends.
        loop {
            let apart = self.apart(&meet);
            let mut new = self.values.clone();
            let mut inputs = BTreeMap::new();
            for (at, step) in self.steps.iter().enumerate() {
                if !self.alive[at] {
                    continue;
                }
                let mut writes: Vec<&str> = vec![];
                let mut bits = self.result(step);
                if step.name.starts_with("st.param") {
                    let all = step
                        .args
                        .iter()
                        .skip(1)
                        .fold(SAME, |b, a| b.join(self.value(a)));
                    let b: &mut Bits = inputs.entry(calls[at] + 1).or_insert(SAME);
                    *b = b.join(all);
                    continue;
                }
                match step.name.split('.').next().unwrap_or("") {
                    "st" | "red" | "bar" | "bra" | "ret" | "exit" | "trap" | "call"
                    | "prefetch" | "fence" | "membar" | "barrier" => continue,
                    "ld" if step.args.get(1).is_some_and(|a| a.starts_with("retval")) => {
                        let same = inputs.get(&calls[at]).is_none_or(|b| b.uniform());
                        bits = if same { SAME } else { ANY };
                        writes.push(step.args[0]);
                    }
                    _ => writes.extend(step.args.get(..step.writes()).into_iter().flatten()),
                }
                if apart.contains_key(&at) || step.guard.is_some_and(|g| !self.value(g).uniform()) {
                    bits = ANY;
                }
                for name in writes {
                    let old = new.get(name).copied().unwrap_or(NOTHING);
                    new.insert(name, old.join(bits));
                }
            }
            if new == self.values {
                return;
            }
            self.values = new;
        }
    }

    fn verdict(&self) -> Result<(), String> {
        let meet = self.meetings();
        let apart = self.apart(&meet);
        for (at, step) in self.steps.iter().enumerate() {
            if !self.alive[at] {
                continue;
            }
            let mut used = step.args.iter().chain(&step.guard);
            if used.any(|a| a.starts_with('%') && !self.value(a).set) {
                return Err(format!("`{}` uses a register without a value", step.text));
            }
            let kind = step.name.split('.').next().unwrap_or("");
            if !matches!(kind, "shfl" | "vote" | "match" | "bar" | "barrier") {
                continue;
            }
            if let Some(branch) = apart.get(&at) {
                return Err(format!(
                    "`{}` after `{}`",
                    step.text, self.steps[*branch].text
                ));
            }
            if step.guard.is_some_and(|g| !self.value(g).uniform()) {
                return Err(format!("`{}` only for some lanes", step.text));
            }
            if kind != "bar"
                && !step
                    .text
                    .replace(' ', "")
                    .to_lowercase()
                    .ends_with("0xffffffff")
            {
                return Err(format!("`{}` without all lanes", step.text));
            }
        }
        Ok(())
    }
}

/// The bits from the lowest differing one on.
fn carried(differ: u64) -> u64 {
    match differ {
        0 => 0,
        _ => ALL << differ.trailing_zeros(),
    }
}

fn sum(a: Bits, b: Bits) -> Bits {
    let (mut differ, mut zero) = (0, 0);
    // Whether the carry can be one, and whether it can differ.
    let (mut carry, mut split) = (false, false);
    for bit in 0..64 {
        let at = |mask: u64| mask >> bit & 1 != 0;
        let ones = u32::from(!at(a.zero)) + u32::from(!at(b.zero)) + u32::from(carry);
        let apart = at(a.differ | b.differ) || split;
        differ |= u64::from(apart) << bit;
        zero |= u64::from(ones == 0) << bit;
        carry = ones > 1;
        split = carry && apart;
    }
    Bits::new(differ, zero)
}

fn product(a: Bits, b: Bits) -> Bits {
    let (za, zb) = (a.zero.trailing_ones(), b.zero.trailing_ones());
    let shift = |mask: u64, by: u32| mask.checked_shl(by).unwrap_or(0);
    // A bit that differs moves up by at least the other factor's zeros.
    Bits::new(
        shift(carried(a.differ), zb) | shift(carried(b.differ), za),
        !shift(ALL, za + zb),
    )
}

/// Every entry of a module with the proof or the reason against it.
pub fn entries(
    ptx: &str,
    facts: fn(&str) -> Vec<(usize, u32)>,
) -> Vec<(String, Result<(), String>)> {
    let mut found = vec![];
    for part in ptx.split(".visible .entry ").skip(1) {
        let name: String = part
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        let body = part
            .split_once("\n{")
            .and_then(|(_, body)| body.split_once("\n}"))
            .map(|(body, _)| body);
        let facts = facts(&name);
        let verdict = body
            .ok_or_else(|| "cannot read the entry".to_string())
            .and_then(|body| Check::new(body, &facts))
            .and_then(Check::run);
        found.push((name, verdict));
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHUFFLE: &str = "shfl.sync.bfly.b32 %r9, %r1, 1, 31, 0xffffffff;\n";

    fn proven(body: &str) -> bool {
        let ptx = format!(
            ".visible .entry test(\n\t.param .align 4 .b8 test_param_2[128]\n)\n{{\n\
             mov.u32 %r1, %tid.x;\nmov.u32 %r2, %ctaid.x;\nmov.u32 %r3, %ntid.x;\n\
             ld.param.b32 %r4, [test_param_2+8];\n{body}ret;\n}}\n"
        );
        let found = entries(&ptx, |_| vec![(31, u32::MAX), (3, 31)]);
        assert_eq!((found.len(), found[0].0.as_str()), (1, "test"));
        found[0].1.is_ok()
    }
    fn branch(condition: &str) -> bool {
        proven(&format!("{condition}\n@%p1 bra $L1;\n{SHUFFLE}$L1:\n"))
    }

    #[test]
    fn warps_may_branch_as_a_whole() {
        for condition in [
            "setp.eq.b32 %p1, %r4, 0;",
            "setp.lt.u32 %p1, %r1, 32;",
            "setp.gt.u32 %p1, %r1, 31;",
            "setp.gt.u32 %p1, 64, %r1;",
            "shr.u32 %r5, %r1, 5;\nsetp.eq.b32 %p1, %r5, 3;",
            "and.b32 %r5, %r1, 96;\nsetp.ne.b32 %p1, %r5, 0;",
            "shl.b32 %r5, %r2, 8;\nadd.s32 %r6, %r5, %r1;\nshr.u32 %r7, %r6, 5;\nsetp.ge.u32 %p1, %r7, %r4;",
            "ld.param.b32 %r5, [test_param_2+12];\nsetp.ge.u32 %p1, %r1, %r5;",
            "ld.param.b32 %r5, [test_param_2+12];\nsetp.gt.u32 %p1, %r5, %r1;",
            "add.s32 %r5, %r1, %r3;\nsetp.lt.u32 %p1, %r5, 1024;",
            "ld.global.b32 %r5, [%rd1];\nsetp.eq.b32 %p1, %r5, 0;",
        ] {
            let condition = format!("ld.param.b64 %rd1, [test_param_0];\n{condition}");
            assert!(branch(&condition), "{condition}");
        }
    }

    #[test]
    fn lanes_may_not() {
        for condition in [
            "setp.eq.b32 %p1, %r1, 0;",
            "setp.lt.u32 %p1, %r1, 33;",
            "setp.lt.u32 %p1, %r1, %r4;",
            "setp.gt.u32 %p1, %r1, 32;",
            "setp.lt.s32 %p1, %r4, %r1;",
            "ld.param.b32 %r5, [test_param_2+12];\nsetp.gt.u32 %p1, %r1, %r5;",
            "shr.u32 %r5, %r1, 4;\nsetp.eq.b32 %p1, %r5, 3;",
            "and.b32 %r5, %r1, 31;\nsetp.ne.b32 %p1, %r5, 0;",
            "add.s32 %r5, %r1, 1;\nshr.u32 %r6, %r5, 5;\nsetp.eq.b32 %p1, %r6, 0;",
            "mov.b32 %r5, 0;\nadd.s32 %r6, %r5, %r1;\nsetp.eq.b32 %p1, %r6, 5;",
            "mul.wide.u32 %rd1, %r1, 4;\nld.global.b32 %r5, [%rd1];\nsetp.eq.b32 %p1, %r5, 0;",
            "shfl.sync.bfly.b32 %r5, %r1, 1, 31, 0xffffffff;\nsetp.eq.b32 %p1, %r5, 0;",
            "setp.eq.b32 %p2, %r1, 0;\nselp.b32 %r5, 1, 2, %p2;\nsetp.eq.b32 %p1, %r5, 1;",
            // The value depends on the way that a lane took.
            "setp.eq.b32 %p2, %r1, 0;\nmov.b32 %r5, 0;\n@%p2 bra $L2;\nmov.b32 %r5, 1;\n$L2:\nsetp.eq.b32 %p1, %r5, 1;",
            "setp.eq.b32 %p1, %r77, 0;",
        ] {
            assert!(!branch(condition), "{condition}");
        }
    }

    #[test]
    fn warps_join_again_at_the_common_end() {
        let split = "setp.eq.b32 %p1, %r1, 0;\n@%p1 bra $L1;\nadd.s32 %r5, %r4, 1;\n$L1:\n";
        assert!(proven(&format!("{split}{SHUFFLE}bar.sync 0;\n")));
        // An early end for some lanes never joins.
        let end = "setp.eq.b32 %p1, %r1, 0;\n@%p1 bra $L1;\nret;\n$L1:\n";
        assert!(!proven(&format!("{end}{SHUFFLE}")));
        // Lanes leave a loop at different times.
        let inside = format!(
            "$L1:\nadd.s32 %r1, %r1, 1;\n{SHUFFLE}setp.lt.u32 %p1, %r1, %r4;\n@%p1 bra $L1;\n"
        );
        assert!(!proven(&inside));
        let after = format!(
            "$L1:\nadd.s32 %r1, %r1, 1;\nsetp.lt.u32 %p1, %r1, %r4;\n@%p1 bra $L1;\n{SHUFFLE}"
        );
        assert!(proven(&after));
        // A whole warp leaves together.
        let steps = format!("mov.b32 %r6, 0;\n$L1:\nadd.s32 %r6, %r6, 1;\n{SHUFFLE}setp.lt.u32 %p1, %r6, %r4;\n@%p1 bra $L1;\n");
        assert!(proven(&steps));
    }

    #[test]
    fn the_zero_parameter_rules_branches_out() {
        let body = |at| {
            format!("ld.param.b32 %r5, [test_param_2+{at}];\nsetp.eq.b32 %p1, %r5, 1;\n@!%p1 bra $L2;\nsetp.eq.b32 %p2, %r1, 0;\n@%p2 bra $L2;\n{SHUFFLE}$L2:\n")
        };
        assert!(proven(&body(124)));
        assert!(!proven(&body(120)));
    }

    #[test]
    fn partial_warps_are_refused() {
        assert!(!proven("shfl.sync.bfly.b32 %r9, %r1, 1, 31, 0xffff;\n"));
        assert!(!proven("setp.eq.b32 %p1, %r1, 0;\n@%p1 bar.sync 0;\n"));
        // Uses %p1 before it has a value.
        assert!(!proven("vote.sync.any.pred %p1, %p1, 0xffffffff;\n"));
    }
}
