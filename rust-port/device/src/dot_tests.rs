//! The packed dot kernels against quant_project on made-up weights. Needs a
//! device without matrix units whose image holds them.
use super::{dot, Gpu};
use moenet_reference::Result;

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
    fn new(words: u32) -> Result<Self> {
        let ordinal = std::env::var("MOENET_TEST_DEVICE").map_or(Ok(0), |v| v.parse());
        let mut gpu = Gpu::open("hip", ordinal.map_err(|_| "invalid HIP device ordinal")?)?;
        if gpu.matrix_info().is_some() {
            return Err("this test needs a device without matrix units".into());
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
    fn upload(&mut self, raw: &[u8], blocks: u32, kind: u32) -> Result<(u32, u32)> {
        let mx = kind == 39;
        let size = blocks as usize * 64 * if mx { 17 } else { 34 };
        let plain = self.gpu.alloc(raw.len())?;
        self.gpu.write(plain, 0, raw)?;
        let target = self.gpu.alloc(raw.len())?;
        let tiles = raw.len() / size;
        let first = tiles.div_ceil(2);
        for (tile, part) in [(0, &raw[..first * size]), (first, &raw[first * size..])] {
            if part.is_empty() {
                continue;
            }
            // An offset in the arena as the pager has one.
            self.gpu.write(self.arena, 64, part)?;
            let groups = (part.len() / size) as u32 * blocks;
            let base = tile as u32 * blocks;
            let mut p = [0; 32];
            p[..7].copy_from_slice(&[groups, blocks, base, kind, 64, 16, 4]);
            self.gpu
                .launch("dot_pack", groups, 256, target, self.arena, &p)?;
        }
        let mut got = vec![0; raw.len()];
        self.gpu.read_output(target, 0, &mut got)?;
        assert!(got == packed(raw, blocks as usize, mx), "dot_pack {kind}");
        Ok((plain, target))
    }

    /// Activation codes and scales of `rows` rows.
    fn inputs(&mut self, codes: u32, scales: u32, blocks: u32, noise: &mut Noise) -> Result<()> {
        let count = scales - codes;
        let words: Vec<u32> = (0..count)
            .map(|_| (noise.next() << 16) ^ noise.next())
            .collect();
        self.gpu
            .write(self.arena, codes as usize * 4, &bytes(&words))?;
        let words: Vec<u32> = (0..count / 8)
            .map(|i| match i % 31 {
                0 => 0,
                _ => (0.001 + (noise.next() % 1000) as f32 * 1e-5).to_bits(),
            })
            .collect();
        assert!(words.len().is_multiple_of(blocks as usize));
        self.gpu
            .write(self.arena, scales as usize * 4, &bytes(&words))
    }
}

fn same(want: &[u32], got: &[u32], label: &str) {
    let at = want.iter().zip(got).position(|(a, b)| a != b);
    assert!(at.is_none(), "{label}: first difference at {at:?}");
    assert!(want[GUARD as usize..].iter().any(|v| *v << 1 != 0));
    assert!(want[..GUARD as usize].iter().all(|v| *v == NOTHING));
}

#[test]
#[ignore = "requires a device without matrix units"]
fn packed_dense_products_equal_the_general_kernel() -> Result<()> {
    let mut c = Case::new(4 << 20)?;
    let mut noise = Noise(7);
    for (kind, k, n, most) in [
        (8u32, 256u32, 64u32, 33u32),
        (8, 3072, 192, 17),
        (8, 768, 1024, 9),
        (41, 1536, 128, 8),
    ] {
        let blocks = k / 32;
        let raw = weights(kind, (n * blocks) as usize, &mut noise);
        let (plain, target) = c.upload(&raw, blocks, kind)?;
        let stride = n + 13;
        let codes = GUARD * 2 + most * stride;
        let scales = codes + most * blocks * 8;
        c.inputs(codes, scales, blocks, &mut noise)?;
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
                same(
                    &want,
                    &got,
                    &format!("{kind} {k}x{n} rows {rows} act {act}"),
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a device without matrix units"]
fn packed_experts_equal_the_general_kernel() -> Result<()> {
    let mut c = Case::new(12 << 20)?;
    let mut noise = Noise(11);
    // Up and down products of Nano with fewer columns or experts.
    for (mode, k, n, experts) in [(1u32, 768u32, 128u32, 20u32), (2, 4096, 64, 12)] {
        let blocks = k / 32;
        let raw = weights(39, (experts * n * blocks) as usize, &mut noise);
        let (plain, target) = c.upload(&raw, blocks, 39)?;
        for rows in [1u32, 3, 16, 17, 40] {
            let jobs = rows * 10;
            let inputs = if mode == 1 { rows } else { jobs };
            let words = jobs * n;
            let codes = GUARD * 2 + words;
            let scales = codes + inputs * blocks * 8;
            let ids = scales + inputs * blocks;
            let records = ids + jobs;
            c.inputs(codes, scales, blocks, &mut noise)?;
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
            for (bank, act) in [((0, experts), 1), ((4, experts), 0)] {
                let mut p = [0; 32];
                p[1..8].copy_from_slice(&[GUARD, codes, scales, k, n, n, 39]);
                (p[8], p[9]) = (mode, ids);
                (p[10], p[11], p[12], p[13], p[14]) = (0, bank.1, act, jobs, records);
                if jobs > 160 {
                    let (hist, _, slots) =
                        crate::matrix_bounds::grouped_layout(jobs).ok_or("grouped layout")?;
                    (p[16], p[17], p[18]) = (records + slots, records + slots + hist, slots / 10);
                }
                let mut group =
                    |name, groups| c.gpu.launch(name, groups, 256, c.arena, c.arena, &p);
                if jobs <= 160 {
                    group("matrix_group", 1)?;
                } else {
                    group("group_histogram", jobs.div_ceil(128) * 2)?;
                    group("group_prefix", 1)?;
                    group("group_scatter", jobs.div_ceil(256))?;
                }
                // A bank holds the experts from its first one on.
                p[10] = bank.0;
                let at = (bank.0 * n * blocks * 17) as usize;
                let (plain, target) = if bank.0 == 0 {
                    (plain, target)
                } else {
                    let all = raw.len();
                    let part = c.upload(&raw[at..all], blocks, 39)?;
                    (part.0, part.1)
                };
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
                same(
                    &want,
                    &got,
                    &format!("mode {mode} rows {rows} bank {bank:?}"),
                );
            }
        }
    }
    Ok(())
}
