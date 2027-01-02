//! `copies CARD [CARD]`, for example `copies cuda:0 hip:1`: copies between two
//! GPUs, without model files. One card alone is opened twice. First random
//! copies, mixed with writes and kernels, against a model in host memory.
//! Then times. Needs 1 GiB on each card for about a minute.
use crate::driver::Gpu;
use moenet_reference::Result;
use std::time::Instant;

const ROOM: usize = 24 << 20;
const STEPS: usize = 400;

struct Random(u64);
impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

struct Card {
    gpu: Gpu,
    label: String,
    arena: u32,
    dummy: u32,
    /// What the arena must hold.
    model: Vec<u8>,
    /// A driver stand-in, whose kernels add one to every byte of the arena.
    standin: bool,
}
impl Card {
    fn open(label: &str, random: &mut Random) -> Result<Self> {
        let (backend, ordinal) = label
            .split_once(':')
            .ok_or("expected a card such as cuda:0, hip:0 or intel:0")?;
        let ordinal = ordinal.parse().map_err(|_| "bad card number")?;
        let mut gpu = Gpu::open(backend, ordinal)?;
        println!(
            "{label}: {}, PCI {}",
            gpu.name(),
            gpu.pci().unwrap_or("unknown".into())
        );
        let (arena, dummy) = (gpu.alloc(ROOM)?, gpu.alloc(4)?);
        let model: Vec<u8> = (0..ROOM).map(|_| random.below(256) as u8).collect();
        gpu.write(arena, 0, &model)?;
        let standin = backend != "cuda" && gpu.name().starts_with("Stand-in");
        Ok(Self {
            gpu,
            label: label.into(),
            arena,
            dummy,
            model,
            standin,
        })
    }
    fn check(&mut self, when: &str) -> Result<()> {
        let mut got = vec![0; ROOM];
        self.gpu.read(self.arena, 0, &mut got)?;
        match got.iter().zip(&self.model).position(|(a, b)| a != b) {
            None => Ok(()),
            Some(at) => Err(format!("WRONG: {} at byte {at}, {when}", self.label)),
        }
    }
    /// A kernel that copies `len` bytes from the first half to the second.
    fn launch(&mut self, len: usize) -> Result<()> {
        let words = len.min(ROOM / 2).div_ceil(4);
        let mut params = [0; 32];
        params[..3].copy_from_slice(&[0, ROOM as u32 / 8, words as u32]);
        let groups = words.div_ceil(4096) as u32;
        self.gpu
            .launch("resid_move", groups, 256, self.arena, self.dummy, &params)?;
        if self.standin {
            self.model.iter_mut().for_each(|x| *x = x.wrapping_add(1));
        } else {
            self.model.copy_within(0..words * 4, ROOM / 2);
        }
        Ok(())
    }
}

/// The sender and the receiver.
fn turn(cards: &mut [Card; 2], way: usize) -> (&mut Card, &mut Card) {
    let [a, b] = cards;
    if way == 0 {
        (a, b)
    } else {
        (b, a)
    }
}

fn mixed(cards: &mut [Card; 2], random: &mut Random) -> Result<usize> {
    let mut moved = 0;
    for step in 1..=STEPS {
        let (from, to) = turn(cards, random.below(2));
        let largest = [64, 40_000, 400_000, 10 << 20][random.below(4)];
        let len = 1 + random.below(largest);
        let src = random.below(ROOM - len + 1);
        let dst = random.below(ROOM - len + 1);
        match random.below(10) {
            0 => {
                let bytes: Vec<u8> = (0..len).map(|_| random.below(256) as u8).collect();
                from.gpu.write(from.arena, dst, &bytes)?;
                from.model[dst..dst + len].copy_from_slice(&bytes);
            }
            1 | 2 => from.launch(len)?,
            _ => {
                from.gpu
                    .copy_to((from.arena, src), &mut to.gpu, (to.arena, dst), len)?;
                to.model[dst..dst + len].copy_from_slice(&from.model[src..src + len]);
                moved += len;
            }
        }
        // Rarely, because it waits: the others stay under way together.
        if step % 10 == 0 {
            for card in cards.iter_mut() {
                card.check(&format!("step {step}"))?;
            }
        }
    }
    Ok(moved)
}

/// Seconds from the first call until `count` copies have arrived.
fn timed(cards: &mut [Card; 2], way: usize, size: usize, count: usize) -> Result<f64> {
    let (from, to) = turn(cards, way);
    from.gpu.finish()?;
    to.gpu.finish()?;
    let start = Instant::now();
    for i in 0..count {
        let at = i * size % (ROOM - size + 1) / 64 * 64;
        from.gpu
            .copy_to((from.arena, at), &mut to.gpu, (to.arena, at), size)?;
    }
    to.gpu.finish()?;
    let seconds = start.elapsed().as_secs_f64();
    from.gpu.finish()?;
    Ok(seconds)
}

fn size_name(bytes: usize) -> String {
    match bytes {
        0..0x10_0000 => format!("{} KiB", bytes >> 10),
        _ => format!("{} MiB", bytes >> 20),
    }
}
fn speed((bytes, count): (usize, usize), seconds: f64) -> String {
    if count == 1 {
        format!("{:>7.1} us", seconds * 1e6)
    } else {
        format!("{:>7.1} GB/s", (bytes * count) as f64 / seconds / 1e9)
    }
}

pub fn run(names: &[String]) -> Result<()> {
    let second = names.last().ok_or("expected a card")?;
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let mut cards = [
        Card::open(&names[0], &mut random)?,
        Card::open(second, &mut random)?,
    ];
    let quick = cards.iter().any(|c| c.gpu.name().starts_with("Stand-in"));
    for way in 0..2 {
        let (from, to) = turn(&mut cards, way);
        let route = from.gpu.route(&mut to.gpu)?;
        println!(
            "{} to {}: {} ({})",
            from.label, to.label, route.way, route.why
        );
    }
    let moved = mixed(&mut cards, &mut random)?;
    println!("bytes: right, {} MiB in {STEPS} steps", moved >> 20);

    // (bytes, copies under way together, repeats)
    let mut runs = vec![];
    for bytes in [4 << 10, 12 << 10, 48 << 10, 256 << 10] {
        runs.push((bytes, 1, if quick { 3 } else { 201 }));
    }
    for bytes in [64 << 10, 1 << 20, 4 << 20] {
        let count = if quick { 2 } else { (1 << 30) / bytes };
        runs.push((bytes, count, if quick { 1 } else { 5 }));
    }
    let heads = ["to the other card", "and back"];
    println!("between cards: {} / {}", heads[0], heads[1]);
    for &(bytes, count, repeats) in &runs {
        let mut line = format!("{:>8}", size_name(bytes));
        for way in 0..2 {
            let mut times = vec![];
            for _ in 0..repeats {
                times.push(timed(&mut cards, way, bytes, count)?);
            }
            times.sort_by(f64::total_cmp);
            line += &speed((bytes, count), times[repeats / 2]);
            if count == 1 {
                line += &format!(" (95%: {:.1})", times[repeats * 95 / 100] * 1e6);
            }
        }
        println!("{line}");
    }
    let alone = 1 + usize::from(names.len() == 2 && names[0] != names[1]);
    for card in cards.iter_mut().take(alone) {
        match card.gpu.host_times(card.arena, &runs)? {
            None => println!("{}: no shared buffer", card.label),
            Some(times) => {
                println!("{} alone: to system memory / from it", card.label);
                for (&(bytes, count, _), times) in runs.iter().zip(times) {
                    let [out, back] = times.map(|t| speed((bytes, count), t));
                    println!("{:>8}{out}{back}", size_name(bytes));
                }
            }
        }
    }
    // The timed copies have overwritten the arenas. Once more from the start,
    // and the sender closes while its last copy is on its way.
    for card in &mut cards {
        card.gpu.write(card.arena, 0, &card.model)?;
    }
    mixed(&mut cards, &mut random)?;
    let [mut a, mut b] = cards;
    a.gpu
        .copy_to((a.arena, 0), &mut b.gpu, (b.arena, 0), 5 << 20)?;
    b.model[..5 << 20].copy_from_slice(&a.model[..5 << 20]);
    drop(a);
    b.check("after the sender closed")?;
    b.gpu.finish()?;
    println!("PASSED");
    Ok(())
}
