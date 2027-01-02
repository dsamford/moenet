//! Copies between any two cards, in random order, against a model in host
//! memory. MOENET_COPY_CARDS=hip:0,intel:1 names the pair, MOENET_CARD_COPY
//! the route, MOENET_TEST_GPU_DIR the kernels of a device build.
//! MOENET_COPY_STANDIN=1 is for a driver stand-in, whose kernels add one to
//! every byte of their first buffer. That also tests the order of launches.
use moenet_accelerator::Device;
use std::{env, fs, path::PathBuf, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const ROOM: usize = 24 << 20;

fn open(card: &str) -> Result<Device> {
    let (backend, ordinal) = card.split_once(':').ok_or("expected backend:number")?;
    let ordinal = ordinal.parse()?;
    if backend != "hip" {
        // Copies need no kernels, and the full program takes long to compile.
        let none = b"__kernel void none(__global uint *x) { x[0] = 0; }";
        return Ok(Device::open("intel", ordinal, none)?);
    }
    let dir = PathBuf::from(env::var_os("MOENET_TEST_GPU_DIR").ok_or("no MOENET_TEST_GPU_DIR")?);
    let mut images = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        let name = path.file_name().unwrap().to_string_lossy();
        if name.starts_with("hip-gfx") && name.ends_with(".hsaco") {
            images.push(fs::read(path)?);
        }
    }
    let images = images.iter().map(Vec::as_slice).collect::<Vec<_>>();
    Ok(Device::open_hip(ordinal, &images)?)
}

struct Random(u64);
impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn check(card: &mut Device, buf: u32, want: &[u8], what: &str) -> Result<()> {
    let mut got = vec![0; want.len()];
    card.read(buf, 0, &mut got)?;
    match got.iter().zip(want).position(|(a, b)| a != b) {
        None => Ok(()),
        Some(at) => Err(format!("{what}: wrong byte at {at}").into()),
    }
}

/// Seconds for `count` copies of `size` bytes under way together, in each
/// given direction.
fn timed(
    cards: &mut [Device; 2],
    (buffers, room): ([u32; 2], usize),
    ways: &[usize],
    size: usize,
    count: usize,
) -> Result<f64> {
    for card in cards.iter_mut() {
        card.finish()?;
    }
    let start = Instant::now();
    for i in 0..count {
        for &way in ways {
            let [a, b] = cards;
            let (from, to) = if way == 0 { (a, b) } else { (b, a) };
            let at = (i * size) % (room / 2 - size + 64) / 64 * 64;
            // Each way has its own half, so the two do not depend on each other.
            let at = at + way * room / 2;
            from.copy_to((buffers[way], at), to, (buffers[1 - way], at), size)?;
        }
    }
    // The receiver of a single direction first: it knows when all is here.
    let [a, b] = cards;
    let (last, first) = if ways == [0] { (a, b) } else { (b, a) };
    first.finish()?;
    last.finish()?;
    Ok(start.elapsed().as_secs_f64())
}

fn speeds(cards: &mut [Device; 2], standin: bool) -> Result<()> {
    let room = if standin { ROOM } else { 128 << 20 };
    let buffers = ([cards[0].alloc(room)?, cards[1].alloc(room)?], room);
    let repeats = if standin { 2 } else { 101 };
    for size in [4 << 10, 12 << 10, 24 << 10, 50 << 10, 64 << 10, 256 << 10] {
        let mut line = format!("latency,{size}");
        for way in 0..2 {
            let mut all = Vec::new();
            for _ in 0..repeats {
                all.push(timed(cards, buffers, &[way], size, 1)? * 1e6);
            }
            all.sort_by(f64::total_cmp);
            let (middle, late) = (all[all.len() / 2], all[all.len() * 95 / 100]);
            line += &format!(",way {way},median {middle:.0},p95 {late:.0}");
        }
        println!("{line} us");
    }
    for size in [12 << 10, 64 << 10, 1 << 20, 3_342_336, 16 << 20, 64 << 20] {
        if size > room / 2 {
            continue;
        }
        let count = if standin {
            2
        } else {
            (1usize << 30).div_ceil(size).min(2000)
        };
        let mut line = format!("rate,{size}");
        for ways in [&[0][..], &[1], &[0, 1]] {
            for n in [1, count] {
                let bytes = (size * n * ways.len()) as f64;
                let rounds = if standin { 1 } else { 5 };
                let mut best = f64::MAX;
                for _ in 0..rounds {
                    best = best.min(timed(cards, buffers, ways, size, n)?);
                }
                line += &format!(",ways {ways:?} x{n} {:.1}", bytes / best / 1e9);
            }
        }
        println!("{line} GB/s");
    }
    Ok(())
}

#[test]
#[ignore = "needs two GPUs"]
fn random_copies() -> Result<()> {
    moenet_accelerator::enable_hip_worker_watchdog();
    let names = env::var("MOENET_COPY_CARDS")?;
    let (a, b) = names.split_once(',').ok_or("expected two cards")?;
    let standin = env::var_os("MOENET_COPY_STANDIN").is_some();
    let mut cards = [open(a)?, open(b)?];
    let buffers = [cards[0].alloc(ROOM)?, cards[1].alloc(ROOM)?];
    let mut model = [vec![0u8; ROOM], vec![0u8; ROOM]];
    for way in 0..2 {
        let [a, b] = &mut cards;
        let (from, to) = if way == 0 { (a, b) } else { (b, a) };
        let route = from.route(to)?;
        println!("route,{way},{route:?}");
    }
    let seed = env::var("MOENET_COPY_SEED").map_or(Ok(1), |s| s.parse::<u64>())?;
    // 1 compares after every step, so no later copy can hide a wrong one. But
    // it also waits after every step: the default leaves copies overlapping.
    let every = env::var("MOENET_COPY_CHECK")
        .map_or(Ok(12), |s| s.parse::<usize>())?
        .max(1);
    let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    for i in 0..2 {
        model[i].fill_with(|| random.below(256) as u8);
        cards[i].write(buffers[i], 0, &model[i])?;
    }
    let mut moved = 0;
    let steps = env::var("MOENET_COPY_STEPS").map_or(Ok(300), |s| s.parse::<usize>())?;
    for step in 0..steps {
        let way = random.below(2);
        let largest = [64, 40_000, 400_000, 10 << 20][random.below(4)];
        let len = 1 + random.below(largest);
        let from = random.below(ROOM - len + 1);
        let to = random.below(ROOM - len + 1);
        match random.below(10) {
            0 => {
                let bytes: Vec<u8> = (0..len).map(|_| random.below(256) as u8).collect();
                cards[way].write(buffers[way], to, &bytes)?;
                model[way][to..to + len].copy_from_slice(&bytes);
            }
            1 if standin => {
                let buf = [buffers[way]; 2];
                cards[way].launch("quant_project", [1, 1, 1], 32, &buf, &[0; 32])?;
                model[way].iter_mut().for_each(|x| *x = x.wrapping_add(1));
            }
            2 => cards[way].flush()?,
            3 => drop(cards[way].idle()?),
            _ => {
                let [a, b] = &mut cards;
                let (src, dst) = if way == 0 { (a, b) } else { (b, a) };
                src.copy_to((buffers[way], from), dst, (buffers[1 - way], to), len)?;
                let bytes = model[way][from..from + len].to_vec();
                model[1 - way][to..to + len].copy_from_slice(&bytes);
                moved += len;
            }
        }
        if step % every == every - 1 {
            for i in 0..2 {
                check(
                    &mut cards[i],
                    buffers[i],
                    &model[i],
                    &format!("step {step}, card {i}"),
                )?;
            }
        }
    }
    println!("random,{moved} bytes right");
    speeds(&mut cards, standin)?;
    // A card may close while its last bytes are on their way.
    let [mut a, mut b] = cards;
    a.write(buffers[0], 0, &model[1][..5000])?;
    a.copy_to((buffers[0], 0), &mut b, (buffers[1], 0), 5000)?;
    drop(a);
    let mut got = vec![0; 5000];
    b.read(buffers[1], 0, &mut got)?;
    if got != model[1][..5000] {
        return Err("wrong bytes after the sender closed".into());
    }
    println!("closed,right");
    Ok(())
}
