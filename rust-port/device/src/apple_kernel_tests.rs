//! The kernels for Apple GPUs against the general ones on the same device,
//! with made-up data. Both calculate the same sums in the same order, so the
//! whole arena must have the same bytes afterwards. MOENET_TEST_BACKEND and
//! MOENET_TEST_DEVICE choose the GPU, as in `fusion_tests.rs`.
//!
//! A kernel that the GPU can't compile fails its test, unless
//! MOENET_TEST_MISSING is `allow`. Either way the log names it. These need
//! more than family 5 by Apple's feature table:
//! - family 6, one thread's value for others (`simd_broadcast`,
//!   `simd_broadcast_first`, `simd_shuffle_xor`): all of them;
//! - family 7, sums, minimum and maximum of a SIMD group: `apple_pick`,
//!   `apple_softmax` and `apple_route`;
//! - Metal 4 tensor operations: names that end in `_tensor`.
use super::Gpu;
use moenet_reference::Result;
use std::collections::BTreeMap;
use std::ops::Range;

const MARK: u32 = 0x7fc0_beef;
/// Words behind a case that nobody may write.
const GUARD: usize = 64;
const ARENA: usize = 24 << 20;
const WEIGHTS: usize = 2 << 20;

type Op<'a> = (&'a str, u32, u32, &'a [u32]);

struct Random(u32);
impl Random {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 ^ (self.0 >> 15)).wrapping_mul(2654435761) >> 7
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    fn word(&mut self) -> u32 {
        (self.next() << 16) ^ self.next()
    }
    /// Between -1 and 1, divided by `by`.
    fn float(&mut self, by: f32) -> u32 {
        ((self.below(20_001) as f32 - 10_000.) / 10_000. / by).to_bits()
    }
}

#[derive(Default)]
struct Outcome {
    cases: usize,
    wrong: Option<String>,
    missing: Option<String>,
}

struct Bench {
    gpu: Gpu,
    arena: u32,
    /// In the file's layout, and packed.
    weights: [u32; 2],
    /// The weights in the file's layout, and how to pack them.
    file: Vec<u8>,
    packing: Option<[u32; 32]>,
    random: Random,
    results: BTreeMap<String, Outcome>,
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn open() -> Result<(Gpu, u32, [u32; 2])> {
    let set = |name: &str| std::env::var(name).ok();
    let backend = set("MOENET_TEST_BACKEND").ok_or("set MOENET_TEST_BACKEND")?;
    let ordinal = set("MOENET_TEST_DEVICE").map_or(Ok(0), |s| s.parse());
    let mut gpu = Gpu::open(&backend, ordinal.map_err(|_| "invalid device ordinal")?)?;
    let arena = gpu.alloc(ARENA * 4)?;
    let weights = [gpu.alloc(WEIGHTS * 4)?, gpu.alloc(WEIGHTS * 4)?];
    Ok((gpu, arena, weights))
}

impl Bench {
    /// A device takes no more work after an error. Its successor gets the
    /// same weights.
    fn missing(&mut self, name: &str, why: String) -> Result<()> {
        self.results.entry(name.into()).or_default().missing = Some(why);
        (self.gpu, self.arena, self.weights) = open()?;
        self.load()
    }

    fn load(&mut self) -> Result<()> {
        let [plain, packed] = self.weights;
        self.gpu.write(plain, 0, &self.file)?;
        if let Some(p) = self.packing {
            let name = super::metal::packer(p[3]);
            self.gpu.launch(name, p[0], 64, packed, plain, &p)?;
            self.gpu.finish()?;
        }
        Ok(())
    }

    fn launch(&mut self, weights: usize, op: &Op<'_>) -> Result<()> {
        let mut p = [0; 32];
        p[..op.3.len()].copy_from_slice(op.3);
        let weights = self.weights[weights];
        self.gpu.launch(op.0, op.1, op.2, self.arena, weights, &p)
    }

    fn start(&mut self, start: &[u32]) -> Result<()> {
        let mut data = bytes(start);
        data.extend(bytes(&[MARK; GUARD]));
        self.gpu.write(self.arena, 0, &data)
    }

    fn end(&mut self, words: usize, name: &str) -> Result<Vec<u32>> {
        let mut data = vec![0; (words + GUARD) * 4];
        self.gpu.read_output(self.arena, 0, &mut data)?;
        let mut out: Vec<u32> = data
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let guard = out.split_off(words);
        if guard.iter().any(|&w| w != MARK) {
            return Err(format!("{name} wrote behind its data"));
        }
        Ok(out)
    }

    /// What the general kernels leave.
    fn general(&mut self, start: &[u32], ops: &[Op<'_>]) -> Result<Vec<u32>> {
        self.start(start)?;
        for op in ops {
            self.launch(0, op)?;
        }
        self.end(start.len(), ops[0].0)
    }

    /// Runs `ours` after the general kernels, both from `start`, and returns
    /// what the general ones left. Nobody reads the words of `unused` later.
    fn same(
        &mut self,
        shape: &str,
        start: &[u32],
        general: &[Op<'_>],
        ours: (usize, Op<'_>),
        unused: &[Range<usize>],
    ) -> Result<Vec<u32>> {
        let want = self.general(start, general)?;
        assert!(want != start, "{} did nothing, {shape}", general[0].0);
        let (weights, op) = ours;
        if self
            .results
            .entry(op.0.into())
            .or_default()
            .missing
            .is_some()
        {
            return Ok(want);
        }
        self.start(start)?;
        // The queue is empty, so this error is about the kernel itself.
        if let Err(e) = self.launch(weights, &op) {
            self.missing(op.0, e)?;
            return Ok(want);
        }
        let mut got = self.end(start.len(), op.0)?;
        for r in unused {
            got[r.clone()].copy_from_slice(&want[r.clone()]);
        }
        let known = self.results.get_mut(op.0).unwrap();
        known.cases += 1;
        if let Some(i) = (0..want.len()).find(|&i| want[i] != got[i]) {
            let n = want.iter().zip(&got).filter(|(a, b)| a != b).count();
            known.wrong.get_or_insert(format!(
                "{shape}: {n} words differ, word {i} is {:08x} instead of {:08x}",
                got[i], want[i]
            ));
        }
        Ok(want)
    }

    fn floats(&mut self, n: usize, by: f32) -> Vec<u32> {
        (0..n).map(|_| self.random.float(by)).collect()
    }

    /// Rows of Q8_0 (8), MXFP4 (39) or int8 with one scale for 128 columns
    /// (40, 41) in both layouts.
    fn coded(&mut self, k: u32, rows: u32, kind: u32) -> Result<()> {
        let r = &mut self.random;
        let mut file = Vec::new();
        for _ in 0..rows * k / 32 {
            if kind == 39 {
                file.push(110 + r.below(20) as u8);
            } else {
                // Normal and some subnormal scales of both signs.
                let scale = match (kind, r.below(8)) {
                    (8, 7) => r.below(1024),
                    (8, e) => ((8 + e) << 10) | r.below(1024) | (r.below(2) << 15),
                    _ => 0x3c00 + r.below(300),
                };
                file.extend((scale as u16).to_le_bytes());
            }
            let codes = if kind == 39 { 16 } else { 32 };
            file.extend((0..codes).map(|_| r.next() as u8));
        }
        file.resize(file.len().next_multiple_of(4), 0);
        self.file = file;
        self.packing = rows.is_multiple_of(64).then(|| {
            let mut p = [0; 32];
            p[..6].copy_from_slice(&[rows / 64 * (k / 32), k / 32, 0, kind, 64, 0]);
            p
        });
        self.load()
    }

    fn plain(&mut self, words: &[u32]) -> Result<()> {
        (self.file, self.packing) = (bytes(words), None);
        self.load()
    }
}

/// Runs `cases` and says for each kernel what became of it.
fn check(cases: impl FnOnce(&mut Bench) -> Result<()>) -> Result<()> {
    let (gpu, arena, weights) = open()?;
    eprintln!("{}, matrix {:?}", gpu.name(), gpu.matrix_info());
    let allow = std::env::var("MOENET_TEST_MISSING").is_ok_and(|v| v == "allow");
    let mut bench = Bench {
        gpu,
        arena,
        weights,
        file: Vec::new(),
        packing: None,
        random: Random(1),
        results: BTreeMap::new(),
    };
    let done = cases(&mut bench);
    let mut bad = 0;
    for (name, r) in &bench.results {
        match (&r.missing, &r.wrong) {
            (Some(e), _) => {
                bad += usize::from(!allow);
                eprintln!("{name}: not supported: {e}");
            }
            (_, Some(e)) => {
                bad += 1;
                eprintln!("{name}: wrong bytes, {e}");
            }
            _ => eprintln!("{name}: the same bytes in {} cases", r.cases),
        }
    }
    done?;
    if bad > 0 {
        return Err(format!("{bad} kernels failed"));
    }
    Ok(())
}

/// Heads, earlier positions, rows, chosen positions, many equal scores.
type Attention = (u32, u32, u32, u32, bool);

impl Bench {
    /// `search` checks the two kernels of the search, otherwise the other three.
    fn attention(&mut self, case: Attention, search: bool) -> Result<()> {
        let (h, position, rows, top, ties) = case;
        let g = h / 4;
        let (held, cap) = (position + rows, position + rows + 5);
        let used = held.min(top);
        let chunks = used.div_ceil(64);
        let mut at = 3;
        let mut take = |n: u32| {
            at += n;
            at - n
        };
        let (q, iq, iw) = (take(rows * h * 256), take(rows * g * 128), take(rows * g));
        let (kc, vc, ic) = (take(cap * 128), take(cap * 128), take(cap * 64));
        let (found, picks) = (take(rows * cap), take(rows * top));
        let (scores, part) = (take(rows * h * top), take(rows * h * chunks * 256));
        let out = take(rows * h * 256);
        let mut a = vec![MARK; at as usize];
        for (i, x) in a.iter_mut().enumerate().take(found as usize).skip(3) {
            *x = if i < kc as usize {
                self.random.float(if ties { 2. } else { 0.4 })
            } else if ties && i >= ic as usize {
                0x3c00_3c00
            } else {
                self.random.word() & 0x83ff_83ff | 0x3800_3800
            };
        }
        let p = [
            q, 0, 0, 0, iq, iw, kc, vc, ic, found, picks, scores, part, out, h, g, position, rows,
            cap, top, chunks, 0,
        ];
        let shape = format!("{h} heads, {held} keys, {rows} rows, best {top}");
        assert!(!search || held > top, "nothing to search");
        if held > top {
            let find = ("attn_find", rows * held.div_ceil(8), 256, &p[..]);
            let pick = ("attn_pick", rows, 256, &p[..]);
            if search {
                let groups = rows.div_ceil(16 / g) * held.div_ceil(512);
                let ours = ("apple_find", groups, 256, &p[..]);
                a = self.same(&shape, &a, &[find], (0, ours), &[])?;
                let ours = ("apple_pick", rows, 256, &p[..]);
                self.same(&shape, &a, &[pick], (0, ours), &[])?;
                return Ok(());
            }
            a = self.general(&a, &[find, pick])?;
        }
        let n = rows * h;
        let score = ("attn_score", n * used.div_ceil(8), 256, &p[..]);
        let ours = ("apple_score", (n / 8 * chunks).div_ceil(8), 256, &p[..]);
        a = self.same(&shape, &a, &[score], (0, ours), &[])?;
        let softmax = ("attn_softmax", n, 256, &p[..]);
        let ours = ("apple_softmax", n, 256, &p[..]);
        a = self.same(&shape, &a, &[softmax], (0, ours), &[])?;
        let mut one = p;
        one[21] = 1;
        let value = ("attn_value", n * chunks, 256, &p[..]);
        let ours = ("apple_value", n / 16 * chunks, 256, &one[..]);
        a = self.same(&shape, &a, &[value], (0, ours), &[])?;
        if chunks > 1 {
            // All chunks in one launch.
            let mut all = p;
            all[21] = chunks;
            let gather = ("attn_gather", n, 256, &p[..]);
            let ours = ("apple_value", n / 16, 256, &all[..]);
            self.same(&shape, &a, &[gather], (0, ours), &[])?;
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires an idle Metal GPU"]
fn native_apple_attention() -> Result<()> {
    check(|b| {
        for case in [
            (16, 0, 1, 2048, false),
            (16, 62, 5, 2048, false),
            (16, 250, 16, 2048, false),
            (16, 5000, 2, 2048, false),
            (16, 200, 17, 64, true),
            (32, 130, 4, 2048, false),
            (32, 511, 17, 64, false),
            (16, 64, 64, 2048, false),
        ] {
            b.attention(case, false)?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires an idle Metal GPU"]
fn native_apple_index() -> Result<()> {
    check(|b| {
        for (heads, position, rows, top) in [
            (16, 60, 5, 64),
            (16, 700, 17, 64),
            (32, 511, 4, 64),
            (16, 2047, 2, 2048),
            (16, 5000, 9, 2048),
            (32, 9000, 1, 2048),
            (16, 65_600, 2, 2048),
        ] {
            for ties in [false, true] {
                b.attention((heads, position, rows, top, ties), true)?;
            }
        }
        Ok(())
    })
}

/// A prompt in tiles: one launch against convolution, preparation and update.
#[test]
#[ignore = "requires an idle Metal GPU"]
fn native_apple_recurrence() -> Result<()> {
    check(|b| {
        for (h, slots, base, tiles) in [
            (24u32, 3u32, 0u32, &[1u32, 4, 17][..]),
            (40, 2, 5, &[16, 1, 2][..]),
            (40, 9, 100, &[64, 15][..]),
        ] {
            let most = *tiles.iter().max().unwrap();
            let (stride, width, cols) = (h * 772, h * 704, most + slots + 4);
            let mut at = 5;
            let mut take = |n: u32| {
                at += n;
                at - n
            };
            let (wc, wa, wb) = (take(width * 4), take(h), take(h));
            let (wn, ring) = (take(h * 64), take(cols * width));
            let (state, y) = (take(slots * h * 8192), take(most * stride));
            let (conv, out) = (take(most * width), take(most * h * 64));
            let norm = take(most * h * 64);
            let mut a = vec![MARK; at as usize];
            let small = b.floats(ring as usize - 5, 0.9);
            a[5..ring as usize].copy_from_slice(&small);
            for x in &mut a[wa as usize..wb as usize] {
                *x = (-40. * f32::from_bits(*x).abs()).to_bits();
            }
            let first = (state + base % slots * h * 8192) as usize;
            let kept = b.floats(h as usize * 8192, 9.);
            a[first..first + kept.len()].copy_from_slice(&kept);
            let mut position = base;
            for &rows in tiles {
                let input = b.floats((most * stride) as usize, 0.3);
                a[y as usize..y as usize + input.len()].copy_from_slice(&input);
                let p = [
                    y, ring, state, conv, out, norm, wc, wa, wb, wn, h, rows, position, cols,
                    slots, stride, base,
                ];
                let mut general = vec![("rnn_conv", (rows * width).div_ceil(256), 256, &p[..])];
                if rows > 16 {
                    general.push(("rnn_prepare", rows * h / 2, 256, &p));
                }
                general.push(("rnn_update", h * 8, 256, &p));
                // Scratch, and ring rows that no rollback reaches.
                let span = |from: u32, n: u32| from as usize..(from + n) as usize;
                let mut unused = vec![span(conv, most * width), span(norm, most * h * 64)];
                for r in 0..rows.saturating_sub(slots + 3) {
                    unused.push(span(ring + (position + r) % cols * width, width));
                }
                let shape = format!("{h} heads, {rows} rows after {position}, {slots} slots");
                let ours = ("apple_rnn", h, 256, &p[..]);
                a = b.same(&shape, &a, &general, (0, ours), &unused)?;
                position += rows;
            }
        }
        Ok(())
    })
}

/// The search in the 2-bit draft matrix and its exact scores.
#[test]
#[ignore = "requires an idle Metal GPU"]
fn native_apple_head() -> Result<()> {
    check(|b| {
        for (n, groups, ties) in [(1u32, 2u32, false), (9, 1, true), (44, 2, false)] {
            let (x, d) = (3, 3 + n * 32);
            let out = d + n * 4;
            let mut a = vec![MARK; (out + groups * 20) as usize];
            a[x as usize..d as usize].fill_with(|| b.random.word());
            a[d as usize..out as usize]
                .fill_with(|| (0.01 + b.random.below(100) as f32 / 900.).to_bits());
            let mut w = vec![0u32; (groups * 2 * n * 2304) as usize];
            for tile in w.chunks_exact_mut(2304) {
                for i in 0..2304 {
                    tile[i] = if ties && i % 8 != 0 {
                        tile[i - 1]
                    } else if i < 2048 {
                        b.random.word()
                    } else {
                        (b.random.below(192) << 16) | (0x2c00 + b.random.below(2000))
                    };
                }
            }
            b.plain(&w)?;
            let p = [x, d, out, n];
            let general = ("rough_head", groups, 256, &p[..]);
            let ours = ("apple_rough_head", groups, 256, &p[..]);
            let shape = format!("{} inputs, {} outputs", n * 128, groups * 512);
            b.same(&shape, &a, &[general], (0, ours), &[])?;
        }
        for (k, kind) in [(96u32, 8u32), (1536, 8), (1536, 40), (1536, 41)] {
            let (x, d) = (5, 5 + k / 4);
            let (ids, out) = (d + k / 32, d + k / 32 + 10);
            b.coded(k, 256, kind)?;
            let mut a = vec![MARK; out as usize + 10];
            a[x as usize..d as usize].fill_with(|| b.random.word());
            a[d as usize..ids as usize].fill_with(|| (b.random.below(100) as f32 / 900.).to_bits());
            a[ids as usize..out as usize].fill_with(|| b.random.below(256));
            a[ids as usize + 4] = 262_144; // an empty place
            let p = [x, d, ids, out, k / 32, 0, 0, kind];
            let (name, threads) = super::metal::candidate(true);
            let general = ("rough_exact", 10, 256, &p[..]);
            let ours = (name, 10, threads, &p[..]);
            let shape = format!("{k} inputs, kind {kind}");
            b.same(&shape, &a, &[general], (1, ours), &[])?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires an idle Metal GPU"]
fn native_apple_router() -> Result<()> {
    check(|b| {
        for (rows, flash, ties) in [1u32, 4, 16, 17, 256]
            .into_iter()
            .flat_map(|r| [(r, 0, false), (r, 0, true), (r, 1, false), (r, 1, true)])
        {
            let (x, bias) = (5, 5 + rows * 512);
            let (ids, prob) = (bias + 512, bias + 512 + rows * 10);
            let mut a = vec![MARK; (prob + rows * 10) as usize];
            for i in x..ids {
                a[i as usize] = match ties {
                    false => b.random.float(0.3),
                    true if i >= bias => 0,
                    true => (b.random.below(7) as f32 * 0.25).to_bits(),
                };
            }
            let p = [x, bias, ids, prob, flash];
            let general = ("route", rows, 256, &p[..]);
            let ours = ("apple_route", rows, 32, &p[..]);
            let shape = format!("{rows} rows, flash {flash}, ties {ties}");
            b.same(&shape, &a, &[general], (0, ours), &[])?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires an idle Metal GPU"]
fn native_apple_float() -> Result<()> {
    check(|b| {
        for rows in [1u32, 4, 8, 15, 17, 64] {
            // FP32, FP16 and BF16.
            for kind in [0, 1, 30] {
                let (k, n, ld) = (96, 20, 23);
                let out = 7 + rows * k;
                let mut a = vec![MARK; (out + rows * ld) as usize];
                let input = b.floats((rows * k) as usize, 0.3);
                a[7..out as usize].copy_from_slice(&input);
                let w: Vec<u32> = (0..n * k)
                    .map(|_| match kind {
                        0 => b.random.float(20.),
                        _ => b.random.word() & 0x83ff_83ff | 0x3c00_3a00,
                    })
                    .collect();
                b.plain(&w)?;
                let p = [7, out, 0, 0, k, n, ld, kind, 0, 0, 0, 1, rows & 1, rows];
                let general = ("float_project", n.div_ceil(8) * rows, 256, &p[..]);
                let groups = n.div_ceil(8) * rows.div_ceil(8);
                let ours = ("apple_float", groups, 256, &p[..]);
                let shape = format!("{rows} rows, kind {kind}");
                b.same(&shape, &a, &[general], (0, ours), &[])?;
            }
        }
        Ok(())
    })
}

impl Bench {
    /// `mode` 0 is one matrix. 1 gives the inputs of a row to its ten experts
    /// and 2 has inputs for each job.
    fn product(&mut self, k: u32, n: u32, rows: u32, kind: u32, mode: u32) -> Result<()> {
        const EXPERTS: u32 = 12;
        let blocks = k / 32;
        let jobs = if mode == 0 { rows } else { rows * 10 };
        let inputs = if mode == 2 { jobs } else { rows };
        let room = inputs.next_multiple_of(32);
        let tables = jobs.div_ceil(128) * 512;
        let (codes, scales) = (5, 5 + room * blocks * 8);
        let ids = scales + room * blocks;
        let records = ids + jobs;
        let table = records + jobs.max((jobs + 3584) / 8 + 1) * 10;
        let (out, ld) = (table + tables + 1024, n + 5);
        let mut a = vec![MARK; (out + jobs * ld) as usize];
        for i in 0..(inputs * blocks) as usize {
            a[codes as usize + i * 8..][..8].fill_with(|| self.random.word());
            a[scales as usize + i] = self.random.float(50.) & 0x7fff_ffff;
        }
        for x in &mut a[ids as usize..records as usize] {
            // Three experts take most jobs.
            let many = self.random.below(3) != 0;
            *x = self.random.below(if many { 3 } else { EXPERTS });
        }
        let end = if mode == 0 { 1 } else { EXPERTS };
        self.coded(k, end * n, kind)?;
        let p = [
            0,
            out,
            codes,
            scales,
            k,
            n,
            ld,
            kind,
            mode,
            ids,
            0,
            end,
            rows & 1,
            jobs,
            records,
            0,
            0,
            0,
            0,
        ];
        let mut wide = p;
        wide[17] = table + tables;
        let mut groups = jobs;
        if mode > 0 && rows <= 16 {
            a = self.general(&a, &[("matrix_group", 1, 256, &p)])?;
        } else if mode > 0 {
            groups = jobs.min((jobs + 3584) / 8);
            let mut q = p;
            q[16..19].copy_from_slice(&[table, table + tables, groups]);
            let count = ("group_histogram", tables / 256, 256, &q[..]);
            let sum = ("group_prefix", 1, 256, &q[..]);
            let scatter = ("group_scatter", jobs.div_ceil(256), 256, &q[..]);
            a = self.general(&a, &[count, sum, scatter])?;
        }
        let tiles = n / 64;
        let mut ours = Vec::new();
        if mode == 0 {
            ours.push((
                0,
                ("apple_thin", n.div_ceil(64) * rows.div_ceil(8), 64, &p[..]),
            ));
        }
        if mode == 0 && tiles * 64 == n && kind != 39 {
            let (narrow, wide) = (tiles * rows.div_ceil(16), tiles * rows.div_ceil(32));
            ours.push((1, ("apple_dense", tiles * rows.div_ceil(8), 64, &p[..])));
            ours.push((1, ("apple_dense_tensor", narrow, 32, &p[..])));
            ours.push((1, ("apple_dense_wide", wide, 64, &p[..])));
            ours.push((1, ("apple_dense_wide_tensor", wide, 32, &p[..])));
        }
        if mode > 0 {
            ours.push((1, ("apple_expert", tiles * groups, 64, &p[..])));
            ours.push((1, ("apple_expert_tensor", tiles * groups, 32, &p[..])));
        }
        if mode > 0 && rows > 16 {
            ours.push((1, ("apple_expert_wide", tiles * groups, 64, &wide[..])));
            ours.push((
                1,
                ("apple_expert_wide_tensor", tiles * groups, 32, &wide[..]),
            ));
        }
        let shape = format!("{k} x {n}, {rows} rows, kind {kind}, mode {mode}");
        let general = [("quant_project", n.div_ceil(64) * jobs, 256, &p[..])];
        for ours in ours {
            self.same(&shape, &a, &general, ours, &[])?;
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires an idle Metal GPU"]
fn native_apple_products() -> Result<()> {
    check(|b| {
        for rows in [1, 4, 8, 15, 17, 64] {
            for (k, n, kind) in [(96, 128, 8), (64, 24, 8), (128, 64, 40), (128, 64, 41)] {
                b.product(k, n, rows, kind, 0)?;
            }
            b.product(64, 72, rows, 39, 0)?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires an idle Metal GPU"]
fn native_apple_experts() -> Result<()> {
    check(|b| {
        for rows in [1, 4, 16, 17, 64] {
            for mode in [1, 2] {
                b.product(96, 128, rows, 39, mode)?;
            }
        }
        Ok(())
    })
}
