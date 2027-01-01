//! The added code on the CPU: a small interpreter for the instructions it
//! uses runs planted faults in simulated memory, so that no bad address
//! reaches a card before the checks are known to work.
use super::bounds::{describe, instrument, tokens, Site, Token, FAULT, SHARED, TABLE};
use std::collections::{BTreeMap, HashMap};

const SYMBOLS: [(&str, u64); 4] = [
    (TABLE, 0x10_0000),
    (FAULT, 0x20_0000),
    ("moenet_sink", 0x30_0000),
    ("depot", 0x500),
];

struct Machine {
    code: HashMap<String, (Vec<String>, Vec<Token>)>,
    global: BTreeMap<u64, u8>,
    shared: Vec<u8>,
    local: Vec<u8>,
    /// Accesses outside the globals of the checks: space, address, bytes.
    seen: Vec<(char, u64, u64)>,
}

fn names(head: &str) -> Vec<String> {
    head.split(['(', ')', ',', ' ', '\n'])
        .filter(|w| !w.is_empty())
        .map(Into::into)
        .collect()
}

impl Machine {
    fn new(source: &str) -> Self {
        let body = &source[source.find(".address_size 64").unwrap() + 16..];
        let (mut code, mut current, mut depth) = (HashMap::new(), None, 0);
        for t in tokens(body) {
            match t {
                Token::Open(h) if depth == 0 => {
                    let words = names(&h);
                    // The name precedes the parameter list, results come first.
                    let known = ["moenet_record", "moenet_global", "moenet_window", "planted"];
                    let name = words.iter().find(|w| known.contains(&w.as_str())).unwrap();
                    let params = words
                        .iter()
                        .skip_while(|w| *w != name)
                        .skip(1)
                        .filter(|w| !w.starts_with('.'))
                        .cloned()
                        .collect::<Vec<_>>();
                    current = Some((name.clone(), params, vec![]));
                    depth = 1;
                }
                Token::Open(_) => depth += 1,
                Token::Close => {
                    depth -= 1;
                    if depth == 0 {
                        let (name, params, body) = current.take().unwrap();
                        code.insert(name, (params, body));
                    }
                }
                t => {
                    if let Some(c) = &mut current {
                        c.2.push(t)
                    }
                }
            }
        }
        Self {
            code,
            global: BTreeMap::new(),
            shared: vec![0; 2 * SHARED as usize],
            local: vec![0; 256],
            seen: vec![],
        }
    }
    fn poke(&mut self, at: u64, bytes: &[u8]) {
        for (i, b) in bytes.iter().enumerate() {
            self.global.insert(at + i as u64, *b);
        }
    }
    fn table(&mut self, buffers: &[(u64, u64)]) {
        let mut words = vec![buffers.len() as u64];
        words.extend(buffers.iter().flat_map(|b| [b.0, b.1]));
        for (i, w) in words.iter().enumerate() {
            self.poke(SYMBOLS[0].1 + 8 * i as u64, &w.to_le_bytes());
        }
    }
    fn fault(&self) -> [u32; 8] {
        std::array::from_fn(|i| {
            let at = |j| self.global.get(&(SYMBOLS[1].1 + 4 * i as u64 + j)).copied();
            u32::from_le_bytes(std::array::from_fn(|j| at(j as u64).unwrap_or(0)))
        })
    }
    fn memory(&mut self, space: char, at: u64, n: u64, write: Option<&[u8]>) -> Vec<u8> {
        let own = space == 'g' && (SYMBOLS[0].1..SYMBOLS[2].1 + 16).contains(&at);
        if !own {
            self.seen.push((space, at, n));
        }
        (0..n)
            .map(|i| {
                let a = at + i;
                let cell = match space {
                    's' => &mut self.shared[a as usize],
                    'l' => &mut self.local[(a - SYMBOLS[3].1) as usize],
                    _ => self.global.entry(a).or_insert(0),
                };
                if let Some(w) = write {
                    *cell = w[i as usize];
                }
                *cell
            })
            .collect()
    }

    fn call(&mut self, name: &str, args: &[u64]) -> Option<u64> {
        let (params, body) = self.code.remove(name).unwrap();
        let mut v: HashMap<String, u64> =
            params.iter().cloned().zip(args.iter().copied()).collect();
        for (s, at) in SYMBOLS {
            v.insert(s.into(), at);
        }
        let labels: HashMap<String, usize> = body
            .iter()
            .enumerate()
            .filter_map(|(i, t)| match t {
                Token::Label(l) => Some((l.trim().trim_end_matches(':').into(), i)),
                _ => None,
            })
            .collect();
        let mut at = 0;
        while at < body.len() {
            let Token::Statement(s) = &body[at] else {
                at += 1;
                continue;
            };
            at += 1;
            let mut s = s.trim().trim_end_matches(';').trim();
            if s.starts_with('.') {
                continue;
            }
            if let Some(g) = s.strip_prefix('@') {
                let (p, rest) = g.split_once(' ').unwrap();
                let (p, want) = p.strip_prefix('!').map_or((p, 1), |p| (p, 0));
                if v[p] != want {
                    continue;
                }
                s = rest.trim();
            }
            let (op, rest) = s.split_once(char::is_whitespace).unwrap_or((s, ""));
            if op == "ret" {
                break;
            }
            if op == "bra" {
                at = labels[rest.trim()];
                continue;
            }
            if op == "call" {
                let lists = rest.split(['(', ')']).collect::<Vec<_>>();
                let list = |i: usize| names(lists[i]);
                let (result, callee, given) = if lists.len() == 3 {
                    (None, lists[0], list(1))
                } else {
                    (Some(lists[1].trim()), lists[2], list(3))
                };
                let given = given.iter().map(|g| v[g]).collect::<Vec<_>>();
                let out = self.call(callee.trim_matches([',', ' ']), &given);
                if let Some(r) = result {
                    v.insert(r.into(), out.unwrap());
                }
                continue;
            }
            let parts = op.split('.').collect::<Vec<_>>();
            let value = |t: &str, v: &HashMap<String, u64>| -> u64 {
                let t = t.trim();
                v.get(t).copied().unwrap_or_else(|| {
                    if let Some(h) = t.strip_prefix("0x") {
                        return u64::from_str_radix(h, 16).unwrap();
                    }
                    match t {
                        "%ctaid.x" => 7,
                        "%tid.x" => 9,
                        _ => t
                            .parse::<i64>()
                            .unwrap_or_else(|_| panic!("value {t} in {s}"))
                            as u64,
                    }
                })
            };
            let bits: u32 = parts.last().unwrap()[1..].parse().unwrap();
            let mask = u64::MAX >> (64 - bits.min(64));
            if let Some((left, right)) = rest.split_once('[') {
                let (place, right) = right.split_once(']').unwrap();
                let lanes = [(".v2.", 2), (".v4.", 4)];
                let lanes = lanes.iter().find(|l| op.contains(l.0)).map_or(1, |l| l.1);
                let list = if parts[0] == "st" { right } else { left };
                let regs = list
                    .split(['{', '}', ','])
                    .map(str::trim)
                    .filter(|r| !r.is_empty());
                let regs = regs.collect::<Vec<_>>();
                if parts[1] == "param" {
                    if parts[0] == "ld" {
                        v.insert(regs[0].into(), v[place.trim()] & mask);
                    } else {
                        v.insert(place.trim().into(), value(regs[0], &v) & mask);
                    }
                    continue;
                }
                let (base, off) = place.split_once('+').unwrap_or((place, "0"));
                let a = value(base, &v).wrapping_add(value(off, &v));
                let space = parts[1].chars().next().unwrap();
                let n = u64::from(bits / 8);
                if parts[0] == "atom" {
                    assert!(op == "atom.global.cas.b32");
                    let old = self.memory(space, a, 4, None);
                    let old = u32::from_le_bytes(old.try_into().unwrap());
                    if old == 0 {
                        self.memory(space, a, 4, Some(&1u32.to_le_bytes()));
                    }
                    v.insert(regs[0].into(), old.into());
                    continue;
                }
                if parts[0] == "st" {
                    let data = regs
                        .iter()
                        .flat_map(|r| value(r, &v).to_le_bytes().into_iter().take(n as usize));
                    let data = data.collect::<Vec<_>>();
                    self.memory(space, a, n * lanes, Some(&data));
                } else {
                    let data = self.memory(space, a, n * lanes, None);
                    for (r, d) in regs.iter().zip(data.chunks(n as usize)) {
                        let x = d.iter().rev().fold(0, |x, b| x << 8 | u64::from(*b));
                        v.insert(r.to_string(), x);
                    }
                }
                continue;
            }
            let o = rest.split(',').map(str::trim).collect::<Vec<_>>();
            let x = |i: usize| value(o[i], &v) & mask;
            let out = match parts[..parts.len() - 1].join(".").as_str() {
                "mov" | "cvta.to.global" => x(1),
                "cvt.u64" | "cvt.u32" => value(o[1], &v) & mask & 0xffff_ffff,
                "add" => x(1).wrapping_add(x(2)) & mask,
                "sub" => x(1).wrapping_sub(x(2)) & mask,
                "and" => x(1) & x(2),
                "shl" => x(1) << x(2) & mask,
                "shr" => x(1) >> x(2),
                "mul.wide" => x(1) * x(2),
                "setp.ne" => (x(1) != x(2)).into(),
                "setp.eq" => (x(1) == x(2)).into(),
                "setp.ge" => (x(1) >= x(2)).into(),
                "setp.le" => (x(1) <= x(2)).into(),
                "setp.lt" => (x(1) < x(2)).into(),
                _ => panic!("instruction {s}"),
            };
            v.insert(o[0].into(), out);
        }
        self.code.insert(name.into(), (params, body));
        v.get("result").copied()
    }
}

const HEAD: &str = ".version 8.0\n.target sm_80\n.address_size 64\n";

/// A kernel with one access of each kind, as the compiler writes it.
fn planted(space: &str, kind: &str, bytes: u32, guard: &str) -> (String, Vec<Site>) {
    let regs = match kind {
        k if k.starts_with("v2") => "{%r1, %r2}",
        k if k.starts_with("v4") => "{%r1, %r2, %r3, %r4}",
        "b64" => "%rd3",
        _ => "%r1",
    };
    let _ = bytes;
    instrument(&format!(
        "{HEAD}
.visible .entry planted(.param .u64 at, .param .u64 out, .param .u32 on)
{{
    .local .align 16 .b8 depot[72];
    .reg .b32 %r<8>; .reg .b64 %rd<4>; .reg .pred %p<2>;
    ld.param.u64 %rd1, [at];
    ld.param.u64 %rd2, [out];
    ld.param.u32 %r5, [on];
    setp.ne.u32 %p1, %r5, 0;
    mov.u32 %r1, 7;
    {guard} ld{space}.{kind} {regs}, [%rd1+16];
    {guard} st{space}.{kind} [%rd1+-16], {regs};
    st.global.u32 [%rd2], %r1;
    ret;
}}"
    ))
    .unwrap()
}
const KINDS: [(&str, u64); 6] = [
    ("b8", 1),
    ("b16", 2),
    ("b32", 4),
    ("b64", 8),
    ("v2.b32", 8),
    ("v4.b32", 16),
];
const OUT: u64 = 0x9000;

fn machine(source: &str) -> Machine {
    let mut m = Machine::new(source);
    m.table(&[(0x1000, 0x1040), (0x2000, 0x2400), (OUT, OUT + 4)]);
    for a in 0xf00..0x2600 {
        m.poke(a, &[a as u8 | 1]);
    }
    m
}

#[test]
fn every_way_out_of_a_buffer_is_caught_and_not_made() {
    for space in [".global", ""] {
        for (kind, n) in KINDS {
            let (source, sites) = planted(space, kind, n as u32, "");
            assert_eq!(sites.len(), 3);
            // First byte of the load, whether it is allowed.
            let mut cases = vec![
                (0x2000, true),
                (0x2400 - n, true),
                (0x1040 - n, true),
                (0x1000, true),
                (0x2400, false),
                (0x1040, false),
                (0x2000 - n, false),
                (0x1000 - n, false),
                (0x10, false),
                (OUT + 0x1000, false),
                (u64::MAX - 15, false),
            ];
            if n > 1 {
                cases.extend([
                    (0x2001, false),
                    (0x2400 - n / 2, false),
                    (0x1000 - n / 2, false),
                ]);
            }
            for (at, good) in cases {
                // The load, then the store.
                for (shift, site) in [(16u64, 0), (16u64.wrapping_neg(), 1)] {
                    let mut m = machine(&source);
                    m.call("planted", &[at.wrapping_sub(shift), OUT, 1]);
                    let mine = |s: &(char, u64, u64)| s.1 == at;
                    assert_eq!(m.seen.iter().any(mine), good, "{space} {kind} {at:#x}");
                    let fault = m.fault();
                    let first = fault[1] >> 4;
                    if good {
                        assert!(fault[0] == 0 || first != site, "{space} {kind} {at:#x}");
                    } else {
                        // The other access is bad too if it came first.
                        assert!(fault[0] == 1 && first <= site, "{space} {kind} {at:#x}");
                        let told = describe(&fault, &sites, &[(0x1000, 0x1040), (0x2000, 0x2400)]);
                        assert!(told.unwrap().contains("VIOLATION in planted"));
                    }
                    for (c, a, n) in &m.seen {
                        let inside = |b: &(u64, u64)| *a >= b.0 && a + n <= b.1;
                        let all = [(0x1000, 0x1040), (0x2000, 0x2400), (OUT, OUT + 4)];
                        assert!(*c == 'g' && all.iter().any(inside), "{a:#x}");
                    }
                }
            }
        }
    }
}

#[test]
fn the_record_names_the_place() {
    let (source, sites) = planted(".global", "b32", 4, "");
    let mut m = machine(&source);
    m.call("planted", &[0x2400 - 16, OUT, 1]);
    let told = describe(&m.fault(), &sites, &[(0x1000, 0x1040), (0x2000, 0x2400)]).unwrap();
    assert_eq!(
        told,
        "VIOLATION in planted: 4-byte read, starts 1024 bytes into buffer 1 of 1024 bytes, \
         group 7 lane 9, at `ld.global.b32 %r1, [%rd1+16];`"
    );
    assert_eq!(describe(&[0; 8], &sites, &[]), None);
}

#[test]
fn good_accesses_keep_their_values_and_bad_loads_give_zero() {
    let (source, _) = planted(".global", "b32", 4, "");
    let mut m = machine(&source);
    m.call("planted", &[0x2010, OUT, 1]);
    assert_eq!(m.fault()[0], 0);
    let word = [0x21, 0x21, 0x23, 0x23];
    assert_eq!(m.memory('g', 0x2000, 4, None), word);
    assert_eq!(m.memory('g', OUT, 4, None), word);
    m.call("planted", &[0x23f0, OUT, 1]);
    assert_eq!(m.memory('g', OUT, 4, None), [0; 4]);
}

#[test]
fn a_guarded_access_is_checked_only_when_it_happens() {
    for (guard, on) in [("@%p1", 1), ("@!%p1", 0)] {
        let (source, _) = planted(".global", "b32", 4, guard);
        for active in [0, 1] {
            let mut m = machine(&source);
            m.call("planted", &[0x8000, OUT, active]);
            assert_eq!(m.fault()[0], u32::from(active == on), "{guard} {active}");
        }
    }
}

#[test]
fn shared_and_local_memory_end_where_they_should() {
    for (space, base, size, number) in [
        (".shared", 0, u64::from(SHARED), 2),
        (".local", 0x500, 72, 3),
    ] {
        for (kind, n) in KINDS {
            let (source, sites) = planted(space, kind, n as u32, "");
            let end = base + size / n * n;
            for (at, good) in [
                (base, true),
                (end - n, true),
                (end, false),
                (base.wrapping_sub(n), false),
                (base + 1, n == 1),
            ] {
                let mut m = machine(&source);
                m.call("planted", &[at.wrapping_sub(16), OUT, 1]);
                let c = space.as_bytes()[1] as char;
                let made = m.seen.iter().any(|s| (s.0, s.1) == (c, at));
                assert_eq!(made, good, "{space} {kind} {at:#x}");
                let fault = m.fault();
                let first = fault[1] >> 4;
                assert!(if good {
                    fault[0] == 0 || first != 0
                } else {
                    first == 0
                });
                assert!(good || (fault[0], fault[2]) == (1, number));
                assert_eq!(describe(&fault, &sites, &[]).is_some(), fault[0] == 1);
            }
        }
    }
}

#[test]
fn unknown_memory_instructions_are_refused() {
    for line in [
        "prefetch.global.L1 [%rd1];",
        "ld.surprise %r1, [%rd1];",
        "atom.add.u32 %r1, [%rd1], 1;",
        "tex.2d.v4.f32.f32 {%r1, %r2, %r3, %r4}, [t, {%r5, %r6}];",
        ".shared .align 4 .b8 window[64];",
    ] {
        let source = format!("{HEAD}.visible .entry planted()\n{{\n{line}\nret;\n}}");
        assert!(instrument(&source).is_err(), "{line}");
    }
}

#[test]
fn nothing_in_the_shipped_modules_stays_unchecked() {
    for source in [
        include_str!("expert.ptx"),
        include_str!("linear.ptx"),
        include_str!("retile.ptx"),
        include_str!("group_mma.ptx"),
        include_str!("group_ggml.ptx"),
        include_str!("group_half.ptx"),
    ] {
        let source = match source.contains(".address_size") {
            true => source.into(),
            false => format!("{HEAD}{source}"),
        };
        let (_, sites) = instrument(&source).unwrap();
        let count = source
            .lines()
            .map(|l| l.split("//").next().unwrap())
            .flat_map(|l| l.split(';'))
            .filter(|l| {
                ["ld.", "st.", "atom.", "red."]
                    .iter()
                    .any(|o| l.split_whitespace().any(|w| w.starts_with(o)))
            })
            .filter(|l| !l.contains(".param."))
            .count();
        assert_eq!(sites.len(), count);
    }
}

/// The same faults on a card. Every address is inside memory that the test
/// owns, only the checks are told of a smaller part of it, so that even a
/// check that does not work reaches nothing else. Misaligned ones come last.
/// No shipped kernel uses local memory, which only the tests above cover.
#[test]
#[ignore = "requires an available CUDA GPU"]
fn planted_faults_on_a_card() -> Result<(), String> {
    use super::{guard, Driver, Handle};
    use std::ptr::{from_mut, null_mut};
    let ordinal = std::env::var("MOENET_TEST_GPU_0").map_or(0, |s| s.parse().unwrap());
    let d = Driver::get()?;
    let (mut device, mut context) = (0, null_mut());
    let (mut memory, mut kernels) = (0u64, vec![]);
    // SAFETY: documented calls in order, one thread, checked results.
    unsafe {
        d.check("init", (d.init)(0))?;
        d.check("device", (d.device)(&mut device, ordinal))?;
        d.check("context", (d.create)(&mut context, 0, device))?;
        d.check("memory", (d.alloc)(&mut memory, 1 << 20))?;
    }
    for (space, size) in [(".global", 0), ("", 0), (".shared", SHARED)] {
        for (kind, n) in KINDS {
            let (mut source, sites) = planted(space, kind, n as u32, "@%p1");
            if size != 0 {
                let size = format!("[mb_2], {size};");
                assert!(source.contains(&size));
                source = source.replace(&size, "[mb_2], 64;");
            }
            let (mut module, mut kernel): (Handle, Handle) = (null_mut(), null_mut());
            // SAFETY: the modules stay loaded until the context ends.
            unsafe {
                d.check("module", guard::load(&mut module, source, sites))?;
                d.check(
                    "kernel",
                    (d.function)(&mut kernel, module, c"planted".as_ptr()),
                )?;
            }
            kernels.push((space, n, kernel));
        }
    }
    let run = |space: &str, kernel: Handle, at: u64, on: u32| -> Result<Option<String>, String> {
        let (mut at, mut out, mut on) = (at, memory + 0x9_0000, on);
        let mut args = [
            from_mut(&mut at).cast(),
            from_mut(&mut out).cast(),
            from_mut(&mut on).cast(),
        ];
        let shared = if space == ".shared" { SHARED } else { 0 };
        // SAFETY: the arguments are those of the kernel.
        unsafe {
            let args = args.as_mut_ptr();
            let started = (d.launch)(
                kernel,
                1,
                1,
                1,
                1,
                1,
                1,
                shared,
                null_mut(),
                args,
                null_mut(),
            );
            d.check("launch", started)?;
            let status = (d.sync)();
            let found = guard::violation();
            assert_eq!(status != 0, found.is_some(), "{status}");
            Ok(found)
        }
    };
    let live = (0x4_0000u64, 0x1000u64);
    guard::narrow(memory, vec![live, (0x9_0000, 4)]);
    let mut count = 0;
    for misaligned in [false, true] {
        for &(space, n, kernel) in &kernels {
            let global = space.is_empty() || space == ".global";
            // The load is at +16 and the store at -16 of the address.
            let (first, bytes) = if global {
                (memory + live.0, live.1)
            } else {
                (0, 64)
            };
            let cases = if misaligned {
                if n == 1 {
                    continue;
                }
                vec![(first + 17, Some("misaligned"))]
            } else if global {
                vec![
                    (first + 16, None),
                    (first + bytes - 16 - n, None),
                    (first + bytes - 16, Some("read")),
                    (first + 16 - n, Some("write")),
                ]
            } else {
                vec![(16, None), (48 - n, None), (48, Some("read"))]
            };
            for (at, expected) in cases {
                let found = run(space, kernel, at, 1)?;
                count += 1;
                match (&found, expected) {
                    (None, None) => {}
                    (Some(f), Some(e)) if e == "misaligned" || f.contains(e) => {}
                    _ => panic!("{space} {n} bytes, {at:#x}: {found:?}, expected {expected:?}"),
                }
                // Switched off by its predicate nothing happens.
                assert_eq!(run(space, kernel, at, 0)?, None);
            }
        }
    }
    println!("{count} launches with planted faults or at the edges, all as expected");
    // SAFETY: ends all work and memory of this test.
    d.check("end", unsafe { (d.destroy)(context) })
}

/// The Q8 and FP16 expert pairs, direct and in groups. Each buffer holds
/// exactly one pair, so the last row of `down` ends with the buffer.
#[test]
#[ignore = "requires a native SM80+ CUDA device and available VRAM"]
fn expert_pairs_on_a_card() -> crate::Result<()> {
    use crate::{Device, Format, Group};
    let ordinal = std::env::var("MOENET_TEST_GPU_0").map_or(0, |s| s.parse().unwrap());
    let gpu = Device::open(ordinal)?;
    for (k, n) in [(768usize, 4096usize), (1536, 7168)] {
        for format in [Format::Q8, Format::F16] {
            let size = match format {
                Format::Q8 => k / 32 * 34 * n,
                _ => 2 * k * n,
            };
            let mut raw: Vec<u8> = (0..size * 2).map(|i| (i * 167 % 251) as u8).collect();
            if format == Format::Q8 {
                raw.chunks_exact_mut(34)
                    .for_each(|b| b[..2].copy_from_slice(&0x1400u16.to_le_bytes()));
            } else {
                raw.chunks_exact_mut(2)
                    .for_each(|b| b[1] = b[1] & 0x80 | 0x24);
            }
            let mut plain = gpu.alloc(size * 2)?;
            plain.write(0, &raw)?;
            let mut tiled = gpu.alloc(size * 2)?;
            if format == Format::Q8 {
                tiled.retile(0, &raw[..size], format, k, n)?;
                tiled.retile(size, &raw[size..], format, n, k)?;
            } else {
                tiled.write(0, &raw)?;
            }
            for jobs in [1usize, 7, 160] {
                let latent: Vec<f32> = (0..jobs * k).map(|i| (i % 97) as f32 / 97. - 0.4).collect();
                let single: Vec<_> = (0..jobs).map(|j| (&plain, 0, size, j)).collect();
                let a = gpu.pair(format, &single, k, n, &latent)?;
                let rows: Vec<_> = (0..jobs).map(|j| (j, j)).collect();
                let groups: Vec<_> = rows
                    .chunks(8)
                    .map(|jobs| Group {
                        buffer: &tiled,
                        up: 0,
                        down: size,
                        jobs,
                    })
                    .collect();
                let b = gpu.grouped_pair(format, &groups, k, n, &latent)?;
                assert!(a.iter().any(|&x| x != 0.));
                let (mut d, mut q) = (0f64, 0f64);
                for (x, y) in a.iter().zip(&b) {
                    d += f64::from(x - y).powi(2);
                    q += f64::from(*x).powi(2);
                }
                let rel = (d / q).sqrt();
                eprintln!("{format:?} {k}x{n}, {jobs} jobs: groups differ by {rel:.1e}");
                assert!(rel < 1e-5);
            }
        }
    }
    assert_eq!(super::guard::violation(), None);
    Ok(())
}
