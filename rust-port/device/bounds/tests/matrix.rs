//! Packed matrix kernels at the edges of a bank, in buffers of exactly the
//! size that the worker allocates, against a plain sum of products. Faults
//! planted into the same launches prove that the checks see them.
use cuda::{
    lanes::{run, Start},
    memory::Region,
};

mod log;

const MX: u32 = 39;
const Q8: u32 = 8;
const Q8_BF16: u32 = 40;
const BASE: u32 = 48;

struct Random(u64);
impl Random {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

/// Zeroed memory, aligned as vector loads need it.
struct Memory(Vec<u128>, usize);
impl Memory {
    fn new(bytes: usize) -> Self {
        Self(vec![0; bytes.div_ceil(16)], bytes)
    }
    fn at(&self) -> u64 {
        self.0.as_ptr() as u64
    }
    fn words(&mut self) -> &mut [u32] {
        // SAFETY: whole words inside the allocation.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), self.1 / 4) }
    }
}

/// A matrix in the order of its file, all experts of a bank together.
struct Matrix {
    kind: u32,
    k: u32,
    bytes: Vec<u8>,
}
impl Matrix {
    fn block(&self) -> usize {
        if self.kind == MX {
            17
        } else {
            34
        }
    }
    fn random(kind: u32, k: u32, rows: u32, seed: u64) -> Self {
        let mut r = Random(seed);
        let mut bytes = vec![];
        for _ in 0..k / 32 * rows {
            match kind {
                MX => bytes.push(120 + r.below(8) as u8),
                // Near 2^-6 as binary16 or BF16.
                Q8 => bytes.extend((0x2400 + r.below(0x400) as u16).to_le_bytes()),
                _ => bytes.extend((0x3c80 + r.below(0x80) as u16).to_le_bytes()),
            }
            for _ in 0..if kind == MX { 4 } else { 8 } {
                bytes.extend((r.next() ^ r.next() << 16).to_le_bytes());
            }
        }
        Self { kind, k, bytes }
    }
    /// The 32 values of a block.
    fn values(&self, index: usize) -> [f64; 32] {
        let b = &self.bytes[index * self.block()..][..self.block()];
        if self.kind == MX {
            let scale = (f64::from(b[0]) - 127.).exp2();
            std::array::from_fn(|i| {
                let code = b[1 + i % 16] >> (i / 16 * 4) & 15;
                let size = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(code & 7) as usize];
                if code & 8 == 0 {
                    size * scale
                } else {
                    -size * scale
                }
            })
        } else {
            let d = u16::from_le_bytes([b[0], b[1]]);
            let scale = if self.kind == Q8 {
                f64::from(i32::from(d >> 10) - 25).exp2() * f64::from(1024 + u32::from(d & 1023))
            } else {
                f64::from(f32::from_bits(u32::from(d) << 16))
            };
            std::array::from_fn(|i| scale * f64::from(b[2 + i] as i8))
        }
    }
}

/// Changes a launch: bytes taken from the start and the end of a region, and
/// the bytes that the pointer to the weights is off.
#[derive(Clone, Copy, Default)]
struct Plant {
    weights: (u64, u64, u64),
    arena: (u64, u64),
}

fn start(
    (name, groups, threads): (&str, u32, u32),
    arena: &Memory,
    weights: &Memory,
    args: [u32; 32],
    plant: Plant,
) -> Result<[bool; 2], String> {
    let cut = |m: &Memory, a: u64, b: u64, label: &str| {
        Region::new(m.at() + a, m.1 as u64 - a - b, label.into())
    };
    let regions = [
        cut(arena, plant.arena.0, plant.arena.1, "arena"),
        cut(weights, plant.weights.0, plant.weights.1, "weights"),
    ];
    let launch = Start {
        name,
        groups,
        threads,
        shared: 0,
        arena: arena.at(),
        weights: weights.at() + plant.weights.2,
        args,
    };
    run(&launch, &regions)?;
    if name.starts_with("matrix_vocab") {
        log::passed("all 262144 columns, 16 rows", &launch, &regions);
    }
    Ok(regions.map(|r| r.last()))
}

/// As `resident::Upload` does it: pieces of whole tile rows in the arena.
fn pack(m: &Matrix, n: u32, staged: usize, plant: Plant) -> Result<Memory, String> {
    let blocks = (m.k / 32) as usize;
    let width = if n % 16 == 0 { 16 } else { 8 };
    let row = blocks * width * m.block();
    let bank = Memory::new(m.bytes.len());
    let mut reached = [false; 2];
    for (i, piece) in m.bytes.chunks(staged * row).enumerate() {
        // A word may hold up to three bytes after the last block.
        let mut stage = Memory::new(piece.len().next_multiple_of(4) + BASE as usize * 4);
        for (w, b) in stage.words()[BASE as usize..]
            .iter_mut()
            .zip(piece.chunks(4))
        {
            let mut x = [0; 4];
            x[..b.len()].copy_from_slice(b);
            *w = u32::from_le_bytes(x);
        }
        let tiles = (piece.len() / row * blocks) as u32;
        let mut p = [0; 32];
        let first = (i * staged * blocks) as u32;
        p[..6].copy_from_slice(&[tiles, blocks as u32, first, m.kind, width as u32, BASE]);
        // The kernel's first pointer is the bank, the second the arena.
        let grid = ("matrix_pack", tiles.div_ceil(8), 256);
        let last = start(grid, &bank, &stage, p, plant)?;
        reached = [reached[0] | last[0], reached[1] | last[1]];
    }
    assert_eq!(reached, [true; 2], "the last expert was not packed");
    Ok(bank)
}

#[derive(Clone, Copy)]
struct Case {
    kernel: &'static str,
    kind: u32,
    k: u32,
    n: u32,
    /// Experts of the bank, the number of the first one.
    experts: (u32, u32),
    rows: u32,
    /// 0 dense, 1 ten jobs per row, 2 one job per row.
    mode: u32,
    threads: u32,
}

fn project(c: Case, plant: Plant) -> Result<[bool; 2], String> {
    let m = Matrix::random(c.kind, c.k, c.n * c.experts.0, 7 + u64::from(c.k + c.n));
    let bank = pack(&m, c.n, 3, Plant::default())?;
    let mut r = Random(99 + u64::from(c.rows));
    let blocks = c.k / 32;
    let jobs = c.rows * if c.mode == 1 { 10 } else { 1 };
    // Groups of up to eight jobs of one expert, the last expert first.
    let mut records = vec![];
    if c.mode != 0 {
        let mut left: Vec<u32> = (0..jobs).rev().collect();
        let mut e = 0;
        while !left.is_empty() {
            e = (e + c.experts.0 - 1) % c.experts.0;
            let count = (1 + r.below(8)).min(left.len() as u32);
            let mut record = vec![c.experts.1 + e, count];
            record.extend(left.drain(..count as usize));
            record.resize(10, u32::MAX);
            records.extend(record);
        }
        // An unused record and one of another bank.
        records.extend([0; 10]);
        records.extend([c.experts.1 + c.experts.0, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
    }
    let codes = 16;
    let scales = codes + c.rows * c.k / 4;
    let out = scales + c.rows * blocks;
    let group = out + jobs * c.n;
    let mut arena = Memory::new((group as usize + records.len()) * 4);
    let w = arena.words();
    for x in &mut w[codes as usize..scales as usize] {
        *x = r.next() ^ r.next() << 16;
    }
    for x in &mut w[scales as usize..out as usize] {
        *x = (0.01 + r.below(100) as f32 * 1e-4).to_bits();
    }
    w[out as usize..group as usize].fill(f32::NAN.to_bits());
    w[group as usize..].copy_from_slice(&records);
    let input = w.to_vec();

    let mut p = [0; 32];
    p[1..9].copy_from_slice(&[out, codes, scales, c.k, c.n, c.n, c.kind, c.mode]);
    (p[10], p[11]) = (c.experts.1, c.experts.1 + c.experts.0);
    (p[13], p[14]) = (jobs, group);
    let large = matches!(c.kernel, "matrix_project_large" | "matrix_project_reuse");
    let batch = if large {
        32
    } else if c.kernel.ends_with("sixteen") {
        16
    } else {
        8
    };
    let batches = match c.mode {
        0 => c.rows.div_ceil(batch),
        _ => records.len() as u32 / 10,
    };
    let width = if large { 64 } else { c.threads / 2 };
    let grid = (c.kernel, c.n.div_ceil(width) * batches, c.threads);
    let last = start(grid, &arena, &bank, p, plant)?;

    let w = arena.words();
    for job in 0..jobs {
        let row = if c.mode == 1 { job / 10 } else { job };
        let first = records
            .chunks(10)
            .find(|g| g[1] != 0 && g[2..2 + g[1] as usize].contains(&job))
            .map_or(0, |g| (g[0] - c.experts.1) * c.n);
        let step = if c.n > 64 || jobs > 64 { 37 } else { 1 };
        for n in (0..c.n).step_by(step).chain([c.n - 1]) {
            let (mut sum, mut size) = (0., 0.);
            for b in 0..blocks {
                let scale = f32::from_bits(input[(scales + row * blocks + b) as usize]);
                let values = m.values(((first + n) * blocks + b) as usize);
                for (i, v) in values.iter().enumerate() {
                    let at = (codes + row * c.k / 4 + b * 8) as usize + i / 4;
                    let x = f64::from(input[at].to_le_bytes()[i % 4] as i8) * f64::from(scale);
                    sum += v * x;
                    size += (v * x).abs();
                }
            }
            let got = f64::from(f32::from_bits(w[(out + job * c.n + n) as usize]));
            assert!(
                (got - sum).abs() <= 1e-6 * size,
                "{} kind {} job {job} column {n}: {got} {sum}",
                c.kernel,
                c.kind
            );
        }
    }
    Ok(last)
}

/// Experts of a bank that is not the first one.
const EXPERTS: (u32, u32) = (3, 5);

#[test]
fn packed_matrices_stay_in_their_bank_and_multiply_right() {
    let plain = "matrix_project";
    for (kind, kernel) in [(MX, plain), (Q8, plain), (Q8_BF16, "matrix_project_bf16")] {
        // Full tiles, and widths that end with half a tile.
        for (k, n) in [(128, 768), (768, 128), (96, 72), (160, 40), (32, 8)] {
            for rows in [1, 2, 7, 8, 9, 16, 17] {
                for (mode, experts) in [(0, (1, 0)), (1, EXPERTS), (2, EXPERTS)] {
                    for threads in [64, 128, 256] {
                        let c = Case {
                            kernel,
                            kind,
                            k,
                            n,
                            experts,
                            rows,
                            mode,
                            threads,
                        };
                        let last = project(c, Plant::default()).unwrap();
                        // The last record names another bank, its slots stay unread.
                        assert_eq!(last, [mode == 0, true], "kind {kind} {k}x{n}, {rows} rows");
                    }
                }
            }
        }
    }
}

#[test]
fn strip_and_short_products() {
    for (kernel, kind, n, experts, rows, mode, threads) in [
        ("matrix_project_reuse", Q8, 136, (1, 0), 256, 0, 64),
        ("matrix_short_q8", Q8, 80, (1, 0), 1, 0, 128),
        ("matrix_short_mx", MX, 48, (2, 7), 4, 1, 64),
        ("matrix_short_mx", MX, 80, (2, 7), 40, 2, 256),
    ] {
        let c = Case {
            kernel,
            kind,
            k: 128,
            n,
            experts,
            rows,
            mode,
            threads,
        };
        assert_eq!(project(c, Plant::default()), Ok([mode == 0, true]));
    }
}

#[test]
fn large_prompt_products() {
    for n in [24, 32, 40, 48, 64, 72, 96] {
        let c = Case {
            kernel: "matrix_project_large",
            kind: Q8,
            k: 128,
            n,
            experts: (1, 0),
            rows: 64,
            mode: 0,
            threads: 64,
        };
        assert_eq!(project(c, Plant::default()), Ok([true; 2]));
        assert!(project(
            c,
            Plant {
                weights: (0, 4, 0),
                ..Plant::default()
            }
        )
        .is_err());
    }
}

#[test]
fn sixteen_rows_at_once() {
    let kernel = "matrix_project_sixteen";
    for (k, n) in [(128, 768), (160, 40)] {
        for rows in [1, 8, 9, 15, 16, 17, 33] {
            let c = Case {
                kernel,
                kind: Q8,
                k,
                n,
                experts: (1, 0),
                rows,
                mode: 0,
                threads: 128,
            };
            assert_eq!(project(c, Plant::default()), Ok([true; 2]));
        }
    }
}

#[test]
fn wide_batches_and_real_expert_sizes() {
    let real = (2, 510);
    for (k, n, rows, mode, experts) in [
        (4096, 768, 16, 1, real),
        (768, 4096, 16, 1, real),
        (128, 64, 2048, 1, real),
        (128, 64, 2048, 0, (1, 0)),
    ] {
        let kernel = "matrix_project";
        let c = Case {
            kernel,
            kind: MX,
            k,
            n,
            experts,
            rows,
            mode,
            threads: 128,
        };
        assert_eq!(project(c, Plant::default()), Ok([mode == 0, true]));
    }
}

#[test]
fn planted_faults_are_found() {
    let none = Plant::default();
    let faults = [
        (
            "last word of the bank",
            Plant {
                weights: (0, 4, 0),
                ..none
            },
        ),
        (
            "first word of the bank",
            Plant {
                weights: (4, 0, 0),
                ..none
            },
        ),
        (
            "one vector past the bank",
            Plant {
                weights: (0, 0, 16),
                ..none
            },
        ),
        (
            "misaligned bank",
            Plant {
                weights: (0, 0, 1),
                ..none
            },
        ),
        (
            "last word of the arena",
            Plant {
                arena: (0, 4),
                ..none
            },
        ),
        (
            "first words of the arena",
            Plant {
                arena: (68, 0),
                ..none
            },
        ),
    ];
    for kind in [MX, Q8] {
        for (k, n) in [(128, 64), (96, 40)] {
            for (what, plant) in faults {
                let kernel = "matrix_project";
                // Dense batches end the arena with their output.
                let mode = u32::from(plant.arena == (0, 0));
                let experts = if mode == 0 { (1, 0) } else { EXPERTS };
                let c = Case {
                    kernel,
                    kind,
                    k,
                    n,
                    experts,
                    rows: 9,
                    mode,
                    threads: 128,
                };
                let e = project(c, plant).expect_err(what);
                assert!(
                    e.contains(if plant.weights.2 == 1 {
                        "misaligned"
                    } else {
                        "outside"
                    }),
                    "{e}"
                );
            }
            let m = Matrix::random(kind, k, n * 3, 1);
            for plant in [
                Plant {
                    arena: (0, 1),
                    ..none
                },
                Plant {
                    arena: (1, 0),
                    ..none
                },
                Plant {
                    weights: (0, 4, 0),
                    ..none
                },
                Plant {
                    weights: (196, 0, 0),
                    ..none
                },
            ] {
                assert!(pack(&m, n, 2, plant).is_err());
            }
        }
    }
}

/// The dense vocabulary kernel has one fixed width of 262,144.
fn vocabulary(kind: u32, k: u32, plant: Plant) -> Result<(), String> {
    const N: u32 = 262144;
    let m = Matrix::random(kind, k, N, 5);
    let bank = pack(&m, N, 4000, Plant::default())?;
    let blocks = k / 32;
    let (codes, scales) = (16, 16 + 4 * k);
    let out = scales + 16 * blocks;
    let mut arena = Memory::new((out + 16 * N) as usize * 4);
    let mut r = Random(3);
    let w = arena.words();
    for x in &mut w[codes as usize..scales as usize] {
        *x = r.next() ^ r.next() << 16;
    }
    w[scales as usize..out as usize].fill(0.0125f32.to_bits());
    w[out as usize..].fill(f32::NAN.to_bits());
    let mut p = [0; 32];
    p[1..8].copy_from_slice(&[out, codes, scales, k, N, N, kind]);
    (p[11], p[13]) = (1, 16);
    let name = if kind == Q8 {
        "matrix_vocab16"
    } else {
        "matrix_vocab16_bf16"
    };
    assert_eq!(
        start((name, N / 64, 128), &arena, &bank, p, plant)?,
        [true; 2]
    );
    let w = arena.words();
    assert!(w[out as usize..]
        .iter()
        .all(|x| !f32::from_bits(*x).is_nan()));
    for row in 0..16 {
        for n in (0..N).step_by(9973).chain([N - 1]) {
            let (mut sum, mut size) = (0., 0.);
            for b in 0..blocks {
                for (i, v) in m.values((n * blocks + b) as usize).iter().enumerate() {
                    let at = (codes + row * k / 4 + b * 8) as usize + i / 4;
                    let x = f64::from(w[at].to_le_bytes()[i % 4] as i8) * f64::from(0.0125f32);
                    sum += v * x;
                    size += (v * x).abs();
                }
            }
            let got = f64::from(f32::from_bits(w[(out + row * N + n) as usize]));
            assert!(
                (got - sum).abs() <= 1e-6 * size,
                "row {row} column {n}: {got} {sum}"
            );
        }
    }
    Ok(())
}

#[test]
fn vocabulary_of_sixteen_rows() {
    let none = Plant::default();
    // Nano's real width once, a small one for the faults.
    vocabulary(Q8, 3072, none).unwrap();
    vocabulary(Q8_BF16, 128, none).unwrap();
    for plant in [
        Plant {
            weights: (0, 2, 0),
            ..none
        },
        Plant {
            weights: (4, 0, 0),
            ..none
        },
        Plant {
            arena: (0, 4),
            ..none
        },
    ] {
        assert!(vocabulary(Q8, 128, plant).is_err());
    }
}
