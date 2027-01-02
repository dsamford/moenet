//! `dots [BACKEND] ORDINAL [speed]`: a card without matrix units against known answers,
//! without model files. Compares the general int8 kernel with a calculation on
//! the CPU, and the packed dot kernels with the general one, bit for bit. Then
//! writes and reads back most of the memory. `speed` adds times by row count.
use super::{dot, Gpu};
use moenet_reference::Result;
use std::time::Instant;

const GUARD: u32 = 16;
const NOTHING: u32 = 0x7fff_ffff;

struct Noise(u32);
impl Noise {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 8
    }
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A file's rows with every exponent class and code.
fn weights(kind: u32, blocks: usize, noise: &mut Noise) -> Vec<u8> {
    let mut out = vec![];
    for i in 0..blocks {
        let r = noise.next();
        match kind {
            39 => out.push(match i % 29 {
                0 => 0,
                1 => 1,
                _ => 110 + (r % 20) as u8,
            }),
            8 => out.extend_from_slice(
                &match i % 23 {
                    0 => 0x8000,
                    1 => 1,
                    2 => 0x83ff,
                    _ => 0x1c00 + (r % 2048) as u16,
                }
                .to_le_bytes(),
            ),
            _ => out.extend_from_slice(&(0x3a00 + (r % 512) as u16).to_le_bytes()),
        }
        let codes = if kind == 39 { 16 } else { 32 };
        out.extend((0..codes).map(|_| noise.next() as u8));
    }
    out
}

/// The layout written out byte by byte, without the kernel's arithmetic.
fn packed(raw: &[u8], blocks: usize, mx: bool) -> Vec<u8> {
    let (size, scale) = if mx { (17, 1) } else { (34, 2) };
    let mut out = vec![];
    for tile in raw.chunks_exact(64 * blocks * size) {
        for b in 0..blocks {
            let column = |c: usize| &tile[(c * blocks + b) * size..][..size];
            for codes in (scale..size).step_by(16) {
                (0..64).for_each(|c| out.extend_from_slice(&column(c)[codes..codes + 16]));
            }
            (0..64).for_each(|c| out.extend_from_slice(&column(c)[..scale]));
        }
    }
    out
}

struct Case {
    gpu: Gpu,
    arena: u32,
    words: u32,
}

impl Case {
    fn new(backend: &str, ordinal: usize, words: u32) -> Result<Self> {
        let mut gpu = Gpu::open(backend, ordinal)?;
        if gpu.matrix_info().is_some() {
            return Err("this check needs a device without matrix units".into());
        }
        let arena = gpu.alloc(words as usize * 4)?;
        Ok(Self { gpu, arena, words })
    }

    /// Runs one kernel and returns `count` words from `at` with their guards.
    fn run(
        &mut self,
        name: &str,
        grid: (u32, u32),
        weight: u32,
        p: &[u32],
        at: u32,
        count: u32,
    ) -> Result<Vec<u32>> {
        assert!(at >= GUARD && at + count + GUARD <= self.words);
        let size = (count + 2 * GUARD) as usize;
        let start = (at - GUARD) as usize * 4;
        self.gpu
            .write(self.arena, start, &bytes(&vec![NOTHING; size]))?;
        self.gpu
            .launch(name, grid.0, grid.1, self.arena, weight, p)?;
        let mut out = vec![0; size * 4];
        self.gpu.read_output(self.arena, start, &mut out)?;
        Ok(out
            .as_chunks()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect())
    }

    /// Uploads a file's rows and repacks them in two launches.
    fn upload(&mut self, raw: &[u8], blocks: u32, kind: u32, check: bool) -> Result<(u32, u32)> {
        let mx = kind == 39;
        let size = blocks as usize * 64 * if mx { 17 } else { 34 };
        let plain = self.gpu.alloc(raw.len())?;
        self.gpu.write(plain, 0, raw)?;
        let target = self.gpu.alloc(raw.len())?;
        let tiles = raw.len() / size;
        // At least two parts, and each one fits into the arena.
        let most = tiles
            .div_ceil(2)
            .min((self.words as usize * 4 - 64) / size)
            .max(1);
        for (i, part) in raw.chunks(most * size).enumerate() {
            // An offset in the arena as the pager has one.
            self.gpu.write(self.arena, 64, part)?;
            let groups = (part.len() / size) as u32 * blocks;
            let base = (i * most) as u32 * blocks;
            let mut p = [0; 32];
            p[..7].copy_from_slice(&[groups, blocks, base, kind, 64, 16, 4]);
            self.gpu
                .launch("dot_pack", groups, 256, target, self.arena, &p)?;
        }
        if check {
            let mut got = vec![0; raw.len()];
            self.gpu.read_output(target, 0, &mut got)?;
            if got != packed(raw, blocks as usize, mx) {
                return Err(format!("dot_pack wrote a wrong layout for kind {kind}"));
            }
        }
        Ok((plain, target))
    }

    /// Activation codes and scales of `rows` rows.
    fn inputs(
        &mut self,
        codes: u32,
        scales: u32,
        blocks: u32,
        noise: &mut Noise,
    ) -> Result<(Vec<u8>, Vec<f32>)> {
        let count = scales - codes;
        assert!((count / 8).is_multiple_of(blocks));
        let words: Vec<u32> = (0..count)
            .map(|_| (noise.next() << 16) ^ noise.next())
            .collect();
        let steps: Vec<f32> = (0..count / 8)
            .map(|i| match i % 31 {
                0 => 0.0,
                _ => 0.001 + (noise.next() % 1000) as f32 * 1e-5,
            })
            .collect();
        let words = bytes(&words);
        self.gpu.write(self.arena, codes as usize * 4, &words)?;
        let bits: Vec<u32> = steps.iter().map(|v| v.to_bits()).collect();
        self.gpu
            .write(self.arena, scales as usize * 4, &bytes(&bits))?;
        Ok((words, steps))
    }
}

/// One output of `quant_project` without activation, calculated on the CPU.
/// `column` holds the file's blocks of one output.
fn reference(kind: u32, column: &[u8], codes: &[u8], steps: &[f32]) -> u32 {
    let size = if kind == 39 { 17 } else { 34 };
    let mut sum = 0.0f32;
    for (b, block) in column.chunks_exact(size).enumerate() {
        let x = &codes[b * 32..][..32];
        let scale = match kind {
            39 if block[0] < 2 => f32::from_bits(2_097_152 << block[0]),
            39 => f32::from_bits((u32::from(block[0]) - 1) << 23),
            8 => half(u16::from_le_bytes([block[0], block[1]])),
            _ => f32::from_bits(u32::from(block[1]) << 24 | u32::from(block[0]) << 16),
        };
        let mut dot = 0;
        for (j, &v) in x.iter().enumerate() {
            let w = if kind == 39 {
                let code = block[1 + j % 16] >> (j / 16 * 4) & 15;
                let size = [0, 1, 2, 3, 4, 6, 8, 12][usize::from(code & 7)];
                if code > 7 {
                    -size
                } else {
                    size
                }
            } else {
                i32::from(block[2 + j] as i8)
            };
            dot += w * i32::from(v as i8);
        }
        sum = (dot as f32).mul_add(scale * steps[b], sum);
    }
    sum.to_bits()
}

fn half(v: u16) -> f32 {
    let (e, m) = (i32::from(v >> 10 & 31), f32::from(v & 1023));
    let value = if e == 0 {
        m * 2f32.powi(-24)
    } else {
        (1024.0 + m) * 2f32.powi(e - 25)
    };
    if v >> 15 == 1 {
        -value
    } else {
        value
    }
}

fn same(want: &[u32], got: &[u32], label: &str) -> Result<()> {
    if let Some(at) = want.iter().zip(got).position(|(a, b)| a != b) {
        let (a, b) = (f32::from_bits(want[at]), f32::from_bits(got[at]));
        return Err(format!("{label}: word {at} is {b:e} instead of {a:e}"));
    }
    let (guard, body) = want.split_at(GUARD as usize);
    if guard.iter().any(|v| *v != NOTHING) || body.iter().all(|v| *v << 1 == 0) {
        return Err(format!(
            "{label}: the general kernel wrote nothing or out of bounds"
        ));
    }
    Ok(())
}

fn dense(c: &mut Case) -> Result<u32> {
    let mut cases = 0;
    let mut noise = Noise(7);
    for (kind, k, n, most) in [
        (8u32, 256u32, 64u32, 33u32),
        (8, 3072, 192, 17),
        (8, 768, 1024, 9),
        (41, 1536, 128, 8),
    ] {
        let blocks = k / 32;
        let raw = weights(kind, (n * blocks) as usize, &mut noise);
        let (plain, target) = c.upload(&raw, blocks, kind, true)?;
        let stride = n + 13;
        let codes = (GUARD * 2 + most * stride).next_multiple_of(64);
        let scales = codes + most * blocks * 8;
        let (values, steps) = c.inputs(codes, scales, blocks, &mut noise)?;
        for rows in [1, 2, 3, 4, 5, 8, 9, 16, 17, 33] {
            if rows > most {
                continue;
            }
            for act in [0, 1] {
                let mut p = [0; 32];
                p[1..8].copy_from_slice(&[GUARD, codes, scales, k, n, stride, kind]);
                (p[11], p[12], p[13]) = (1, act, rows);
                let words = most * stride;
                let want = c.run(
                    "quant_project",
                    (rows * n.div_ceil(64), 256),
                    plain,
                    &p,
                    GUARD,
                    words,
                )?;
                let (groups, batches) = dot::dense_grid(k, n, rows).ok_or("dense grid")?;
                p[16] = batches;
                let got = c.run(
                    "dot_dense",
                    (groups, dot::THREADS),
                    target,
                    &p,
                    GUARD,
                    words,
                )?;
                let label = format!("kind {kind} {k}x{n} rows {rows} activation {act}");
                if act == 0 {
                    let mut truth = vec![NOTHING; want.len()];
                    let column = (blocks * 34) as usize;
                    for row in 0..rows as usize {
                        let first = row * blocks as usize;
                        for (x, weights) in raw.chunks_exact(column).enumerate() {
                            truth[GUARD as usize + row * stride as usize + x] =
                                reference(kind, weights, &values[first * 32..], &steps[first..]);
                        }
                    }
                    same(&truth, &want, &format!("CPU and quant_project, {label}"))?;
                }
                same(&want, &got, &format!("dot_dense, {label}"))?;
                cases += 1;
            }
        }
    }
    Ok(cases)
}

/// Sorts the jobs by expert as the engine does and sets the scratch in `p`.
fn group(c: &mut Case, p: &mut [u32; 32], jobs: u32, records: u32) -> Result<()> {
    let mut run = |name, groups, p: &[u32]| c.gpu.launch(name, groups, 256, c.arena, c.arena, p);
    if jobs <= 160 {
        return run("matrix_group", 1, p);
    }
    let (hist, _, slots) = crate::matrix_bounds::grouped_layout(jobs).ok_or("grouped layout")?;
    (p[16], p[17], p[18]) = (records + slots, records + slots + hist, slots / 10);
    run("group_histogram", hist / 256, p)?;
    run("group_prefix", 1, p)?;
    run("group_scatter", jobs.div_ceil(256), p)
}

fn experts(c: &mut Case) -> Result<u32> {
    let mut cases = 0;
    let mut noise = Noise(11);
    // Up and down products of Nano with fewer columns or experts.
    for (mode, k, n, experts) in [(1u32, 768u32, 128u32, 20u32), (2, 4096, 64, 12)] {
        let blocks = k / 32;
        let raw = weights(39, (experts * n * blocks) as usize, &mut noise);
        // A bank holds the experts from its first one on. The uploads use the
        // arena, so they come before the inputs.
        let mut banks = vec![];
        for (first, act) in [(0, 1), (4, 0)] {
            let part = &raw[(first * n * blocks * 17) as usize..];
            banks.push((first, act, c.upload(part, blocks, 39, true)?));
        }
        for rows in [1u32, 3, 16, 17, 40] {
            let jobs = rows * 10;
            let inputs = if mode == 1 { rows } else { jobs };
            let words = jobs * n;
            let codes = (GUARD * 2 + words).next_multiple_of(64);
            let scales = codes + inputs * blocks * 8;
            let ids = scales + inputs * blocks;
            let records = ids + jobs;
            let (values, steps) = c.inputs(codes, scales, blocks, &mut noise)?;
            // A few experts are common, each row names ten different ones.
            let mut chosen = vec![];
            for _ in 0..rows {
                let first = noise.next()
                    % if noise.next().is_multiple_of(2) {
                        2
                    } else {
                        experts
                    };
                chosen.extend((0..10).map(|i| (first + i) % experts));
            }
            c.gpu.write(c.arena, ids as usize * 4, &bytes(&chosen))?;
            for &(bank, act, (plain, target)) in &banks {
                let mut p = [0; 32];
                p[1..8].copy_from_slice(&[GUARD, codes, scales, k, n, n, 39]);
                (p[8], p[9]) = (mode, ids);
                (p[10], p[11], p[12], p[13], p[14]) = (0, experts, act, jobs, records);
                group(c, &mut p, jobs, records)?;
                p[10] = bank;
                let want = c.run(
                    "quant_project",
                    (jobs * n.div_ceil(64), 256),
                    plain,
                    &p,
                    GUARD,
                    words,
                )?;
                let groups = dot::expert_grid(k, n, jobs).ok_or("expert grid")?;
                let got = c.run(
                    "dot_expert",
                    (groups, dot::THREADS),
                    target,
                    &p,
                    GUARD,
                    words,
                )?;
                let label = format!("mode {mode} rows {rows} from expert {bank}");
                if act == 0 {
                    let mut truth = vec![NOTHING; want.len()];
                    let column = (blocks * 17) as usize;
                    for (job, &id) in chosen.iter().enumerate() {
                        if id < bank {
                            continue;
                        }
                        let first = if mode == 1 { job / 10 } else { job } * blocks as usize;
                        let expert = &raw[(id * n) as usize * column..][..n as usize * column];
                        for (x, weights) in expert.chunks_exact(column).enumerate() {
                            truth[GUARD as usize + job * n as usize + x] =
                                reference(39, weights, &values[first * 32..], &steps[first..]);
                        }
                    }
                    same(&truth, &want, &format!("CPU and quant_project, {label}"))?;
                }
                same(&want, &got, &format!("dot_expert, {label}"))?;
                cases += 1;
            }
        }
    }
    Ok(cases)
}

/// The router's product: FP32 weights and activations.
fn float(c: &mut Case) -> Result<u32> {
    let mut cases = 0;
    let mut noise = Noise(13);
    for (k, n) in [(3072u32, 64u32), (96, 512)] {
        let mut values = |count: u32| -> Vec<f32> {
            (0..count)
                .map(|_| (noise.next() % 65536) as f32 / 4096.0 - 8.0)
                .collect()
        };
        let weights = values(k * n);
        let raw: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
        let plain = c.gpu.alloc(raw.len())?;
        c.gpu.write(plain, 0, &raw)?;
        for rows in [2u32, 5, 8, 9, 16, 40] {
            let (stride, input) = (n + 3, GUARD * 3 + rows * (n + 3));
            let x = values(rows * k);
            let raw: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            c.gpu.write(c.arena, input as usize * 4, &raw)?;
            let mut p = [0; 32];
            p[..8].copy_from_slice(&[input, GUARD, 0, 0, k, n, stride, 0]);
            (p[11], p[13]) = (1, rows);
            let words = rows * stride;
            let groups = rows * n.div_ceil(8);
            let want = c.run("float_project", (groups, 256), plain, &p, GUARD, words)?;
            let (groups, batches) = dot::float_grid(k, n, rows).ok_or("float grid")?;
            p[16] = batches;
            let got = c.run("dot_float", (groups, 256), plain, &p, GUARD, words)?;
            let mut truth = vec![NOTHING; want.len()];
            for (row, x) in x.chunks_exact(k as usize).enumerate() {
                for (col, w) in weights.chunks_exact(k as usize).enumerate() {
                    let mut sums = [0.0f32; 32];
                    for (j, (w, x)) in w.iter().zip(x).enumerate() {
                        sums[j % 32] = w.mul_add(*x, sums[j % 32]);
                    }
                    // Every lane adds its partner's sum, five times.
                    for step in [1, 2, 4, 8, 16] {
                        let old = sums;
                        sums = std::array::from_fn(|i| old[i] + old[i ^ step]);
                    }
                    truth[GUARD as usize + row * stride as usize + col] = sums[0].to_bits();
                }
            }
            let label = format!("{k}x{n} rows {rows}");
            same(&truth, &want, &format!("CPU and float_project, {label}"))?;
            same(&want, &got, &format!("dot_float, {label}"))?;
            cases += 1;
        }
    }
    Ok(cases)
}

/// Writes noise over the free memory and reads it back. A card with a wrong
/// or damaged memory setup fails here or gives other results each time.
fn memory(gpu: &mut Gpu) -> Result<()> {
    const PART: usize = 256 << 20;
    let free = gpu.free_bytes().ok_or("no memory reading")? as usize;
    // Two GiB stay free for the driver and the desktop.
    let parts = (free.saturating_sub(2 << 30) / PART).min(128);
    let mut noise = Noise(3);
    let words: Vec<u32> = (0..PART / 4)
        .map(|_| noise.next() << 16 ^ noise.next())
        .collect();
    let mut data = bytes(&words);
    drop(words);
    let (mut up, mut down) = (0.0, 0.0);
    let mut buffers = vec![];
    for i in 0..parts {
        let b = gpu.alloc(PART)?;
        // Another first word for every part shows mixed up addresses.
        data[..4].copy_from_slice(&(i as u32).to_le_bytes());
        let start = Instant::now();
        gpu.write(b, 0, &data)?;
        gpu.finish()?;
        up += start.elapsed().as_secs_f64();
        buffers.push(b);
    }
    let mut got = vec![0; PART];
    for (i, &b) in buffers.iter().enumerate() {
        data[..4].copy_from_slice(&(i as u32).to_le_bytes());
        let start = Instant::now();
        gpu.read_output(b, 0, &mut got)?;
        down += start.elapsed().as_secs_f64();
        if got != data {
            let wrong = got.iter().zip(&data).filter(|(a, b)| a != b).count();
            return Err(format!("memory part {i}: {wrong} bytes came back wrong"));
        }
    }
    let gib = (parts * PART) as f64 / (1u64 << 30) as f64;
    println!(
        "memory,{gib:.2},GiB,write_gib_s,{:.2},read_gib_s,{:.2}",
        gib / up,
        gib / down
    );
    let (Some(&first), Some(&last)) = (buffers.first(), buffers.last()) else {
        return Ok(());
    };
    // The same bytes from page-locked memory, where paged experts wait.
    #[cfg(feature = "cuda")]
    if let Some(g) = gpu.cuda_mut() {
        g.store_limit(PART as u64);
    }
    let Some(block) = gpu.store(PART)? else {
        println!("memory,locked,refused");
        return Ok(());
    };
    data[..4].copy_from_slice(&0u32.to_le_bytes());
    gpu.store_save((first, 0), (block, 0), PART)?;
    gpu.write(last, 0, &vec![0; PART])?;
    gpu.finish()?;
    let start = Instant::now();
    for _ in 0..8 {
        gpu.store_load((last, 0), (block, 0), PART)?;
    }
    gpu.finish()?;
    let rate = 8.0 * PART as f64 / (1u64 << 30) as f64 / start.elapsed().as_secs_f64();
    gpu.read_output(last, 0, &mut got)?;
    if got != data {
        return Err("page-locked memory came back wrong".into());
    }
    println!("memory,locked,write_gib_s,{rate:.2}");
    // Paged experts arrive in many small copies.
    for (name, size) in [("1.67", 1_671_168), ("3.34", 3_342_336), ("16", 16 << 20)] {
        let count = (1 << 30) / size;
        let start = Instant::now();
        for i in 0..count {
            let at = i % (PART / size) * size;
            gpu.store_load((last, at), (block, at), size)?;
        }
        gpu.finish()?;
        let took = start.elapsed().as_secs_f64();
        println!(
            "memory,locked,copies_of_mb,{name},gb_s,{:.2},ms_each,{:.3}",
            (count * size) as f64 / 1e9 / took,
            took * 1e3 / count as f64
        );
    }
    gpu.read_output(last, 0, &mut got)?;
    if got != data {
        return Err("small copies from page-locked memory came back wrong".into());
    }
    Ok(())
}

/// Milliseconds per launch, after one launch that doesn't count.
fn time(
    c: &mut Case,
    (name, groups, threads): (&str, u32, u32),
    weight: u32,
    p: &[u32],
) -> Result<f64> {
    c.gpu.launch(name, groups, threads, c.arena, weight, p)?;
    c.gpu.finish()?;
    let (start, mut count) = (Instant::now(), 0);
    while count < 200 && (count < 3 || start.elapsed().as_millis() < 300) {
        for _ in 0..4 {
            c.gpu.launch(name, groups, threads, c.arena, weight, p)?;
        }
        c.gpu.finish()?;
        count += 4;
    }
    Ok(start.elapsed().as_secs_f64() * 1e3 / f64::from(count))
}

/// Milliseconds per launch of both kernels on matrices of Nano's size.
fn speed(backend: &str, ordinal: usize) -> Result<()> {
    let mut c = Case::new(backend, ordinal, 48 << 20)?;
    let mut noise = Noise(5);
    println!("speed,product,rows,general_ms,packed_ms");
    for (name, mode, kind, k, n, experts) in [
        ("dense 3072x6144", 0u32, 8u32, 3072u32, 6144u32, 1u32),
        ("expert up 768x4096", 1, 39, 768, 4096, 256),
        ("expert down 4096x768", 2, 39, 4096, 768, 256),
    ] {
        let blocks = k / 32;
        // One expert's noise for all: the time depends on the addresses only.
        let raw = weights(kind, (n * blocks) as usize, &mut noise).repeat(experts as usize);
        let (plain, target) = c.upload(&raw, blocks, kind, false)?;
        for rows in [1u32, 2, 4, 8, 16, 64, 256, 512] {
            let jobs = if mode == 0 { rows } else { rows * 10 };
            let inputs = if mode == 2 { jobs } else { rows };
            let codes = (GUARD * 2 + jobs * n).next_multiple_of(64);
            let scales = codes + inputs * blocks * 8;
            let ids = scales + inputs * blocks;
            let records = ids + jobs;
            assert!(records + (12 << 20) <= c.words);
            c.inputs(codes, scales, blocks, &mut noise)?;
            let mut p = [0; 32];
            p[1..8].copy_from_slice(&[GUARD, codes, scales, k, n, n, kind]);
            (p[8], p[9], p[11], p[13], p[14]) = (mode, ids, experts, jobs, records);
            let packed = if mode == 0 {
                let (groups, batches) = dot::dense_grid(k, n, rows).ok_or("dense grid")?;
                p[16] = batches;
                ("dot_dense", groups)
            } else {
                let chosen: Vec<u32> = (0..rows)
                    .flat_map(|_| {
                        let first = noise.next() % experts;
                        (0..10).map(move |i| (first + i * 23) % experts)
                    })
                    .collect();
                c.gpu.write(c.arena, ids as usize * 4, &bytes(&chosen))?;
                group(&mut c, &mut p, jobs, records)?;
                (
                    "dot_expert",
                    dot::expert_grid(k, n, jobs).ok_or("expert grid")?,
                )
            };
            let general = time(
                &mut c,
                ("quant_project", jobs * n.div_ceil(64), 256),
                plain,
                &p,
            )?;
            let packed = time(&mut c, (packed.0, packed.1, dot::THREADS), target, &p)?;
            println!("speed,{name},{rows},{general:.3},{packed:.3}");
        }
    }
    let (k, n) = (3072, 512);
    let gate = c.gpu.alloc((k * n * 4) as usize)?;
    c.gpu.write(gate, 0, &vec![0; (k * n * 4) as usize])?;
    for rows in [2, 4, 8, 16, 64, 256, 512] {
        let mut p = [0; 32];
        p[..8].copy_from_slice(&[GUARD * 2 + rows * n, GUARD, 0, 0, k, n, n, 0]);
        (p[11], p[13]) = (1, rows);
        let (groups, batches) = dot::float_grid(k, n, rows).ok_or("float grid")?;
        p[16] = batches;
        let general = time(&mut c, ("float_project", rows * n / 8, 256), gate, &p)?;
        let shared = time(&mut c, ("dot_float", groups, 256), gate, &p)?;
        println!("speed,router {k}x{n},{rows},{general:.3},{shared:.3}");
    }
    // What the engine would choose on this card, 0 without a choice.
    #[cfg(feature = "cuda")]
    {
        let (buffers, input) = ((c.arena, gate), GUARD * 2 + 32 * n);
        let from = c.gpu.shared_from(buffers, (input, GUARD), (k, n), 32)?;
        println!("speed,router {k}x{n},shared from,{from}");
    }
    Ok(())
}

/// The only backend with these kernels in most builds.
const BACKEND: &str = if cfg!(feature = "hip") { "hip" } else { "cuda" };

pub(crate) fn run(args: &[String]) -> Result<()> {
    let (backend, args) = match args {
        [b, rest @ ..] if matches!(b.as_str(), "cuda" | "hip") => (b.as_str(), rest),
        _ => (BACKEND, args),
    };
    let [ordinal, rest @ ..] = args else {
        return Err("expected dots [BACKEND] ORDINAL [speed]".into());
    };
    let ordinal = ordinal.parse().map_err(|_| "invalid device ordinal")?;
    let mut c = Case::new(backend, ordinal, 12 << 20)?;
    println!("device,{},{:?}", c.gpu.name(), c.gpu.architecture());
    for turn in 1..=2 {
        println!(
            "turn,{turn},dense,{},experts,{},float,{}",
            dense(&mut c)?,
            experts(&mut c)?,
            float(&mut c)?
        );
    }
    memory(&mut c.gpu)?;
    drop(c);
    match rest {
        [] => (),
        [s] if s == "speed" => speed(backend, ordinal)?,
        _ => return Err("expected dots [BACKEND] ORDINAL [speed]".into()),
    }
    println!("ALL PASSED");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a device without matrix units"]
    fn packed_products_equal_the_general_kernel_and_the_cpu() -> Result<()> {
        let ordinal = std::env::var("MOENET_TEST_DEVICE").map_or(Ok(0), |v| v.parse());
        let backend = std::env::var("MOENET_TEST_BACKEND").unwrap_or(BACKEND.into());
        let ordinal = ordinal.map_err(|_| "invalid device ordinal")?;
        let mut c = Case::new(&backend, ordinal, 12 << 20)?;
        assert_eq!(
            (dense(&mut c)?, experts(&mut c)?, float(&mut c)?),
            (64, 20, 12)
        );
        Ok(())
    }
}
