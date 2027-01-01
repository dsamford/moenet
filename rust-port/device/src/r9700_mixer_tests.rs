//! Opt-in bit comparisons on one physical HIP queue. Launch both entry
//! points directly so the profile selector cannot make the paths identical.
use super::Gpu;
use moenet_reference::Result;

const TOP: u32 = 2048;

struct Queue {
    gpu: Gpu,
    arena: u32,
    dummy: u32,
}

impl Queue {
    fn launch(&mut self, name: &str, groups: u32, p: &[u32]) -> Result<()> {
        self.launch_with(name, groups, 256, p)
    }

    fn launch_with(&mut self, name: &str, groups: u32, threads: u32, p: &[u32]) -> Result<()> {
        let mut params = [0; 32];
        params[..p.len()].copy_from_slice(p);
        self.gpu
            .launch(name, groups, threads, self.arena, self.dummy, &params)
    }

    fn write(&mut self, word: u32, bytes: &[u8]) -> Result<()> {
        self.gpu.write(self.arena, word as usize * 4, bytes)
    }

    fn read(&mut self, word: u32, count: u32) -> Result<Vec<u8>> {
        let mut bytes = vec![0; count as usize * 4];
        self.gpu
            .read_output(self.arena, word as usize * 4, &mut bytes)?;
        Ok(bytes)
    }
}

fn compare(stage: &str, mut run: impl FnMut(bool) -> Result<Vec<u8>>) -> Result<()> {
    let reference = run(false)?;
    let candidate = run(true)?;
    assert_eq!(candidate.len(), reference.len());
    if let Some(i) = candidate.iter().zip(&reference).position(|(a, b)| a != b) {
        return Err(format!("{stage} differs at word {}", i / 4));
    }
    Ok(())
}

// Finite signed FP32 inputs followed by packed pairs of finite FP16 values.
fn inputs(words: u32, packed: u32) -> Vec<u8> {
    let mut seed = 971u32;
    (0..words)
        .flat_map(|i| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let bits = if i < packed {
                0x3d00_0000 | (seed & 0x80ff_ffff)
            } else {
                0x3000_3000 | (seed & 0x83ff_83ff)
            };
            bits.to_le_bytes()
        })
        .collect()
}

fn attention(q: &mut Queue, heads: u32, pos: u32, rows: u32) -> Result<()> {
    let index = heads / 4;
    let end = pos + rows;
    let keys = end.min(TOP);
    let chunks = keys.div_ceil(64);
    let units = rows * heads;
    let mut p = [0u32; 21];
    p[4] = units * 256;
    p[5] = p[4] + rows * index * 128;
    p[6] = p[5] + rows * index;
    p[7] = p[6] + end * 128;
    p[8] = p[7] + end * 128;
    p[9] = p[8] + end * 64;
    p[10] = p[9] + rows * end;
    p[11] = p[10] + rows * TOP;
    p[12] = p[11] + units * TOP;
    p[13] = p[12] + units * chunks * 256;
    p[14..].copy_from_slice(&[heads, index, pos, rows, end, TOP, chunks]);
    q.write(0, &inputs(p[9], p[6]))?;

    if end > TOP {
        // Compare all scores and picks, including untouched dense rows and
        // causal tails, before letting any pick index a cache.
        compare("index", |amd| {
            let words = p[11] - p[9];
            q.write(p[9], &vec![0xa5; words as usize * 4])?;
            if amd {
                q.launch("amd_attn_find", rows.div_ceil(8) * end.div_ceil(8), &p)?;
                q.launch("amd_attn_pick", rows, &p)?;
            } else {
                q.launch("attn_find", rows * end.div_ceil(8), &p)?;
                q.launch("attn_pick", rows, &p)?;
            }
            q.read(p[9], words)
        })?;
    }

    compare("attention", |amd| {
        let cols = keys.div_ceil(8);
        let (score, value, width) = if amd {
            ("amd_attn_score", "amd_attn_value", 8)
        } else if rows > 16 {
            ("attn_score_four", "attn_value_four", 4)
        } else {
            ("attn_score", "attn_value", 1)
        };
        q.write(p[11], &vec![0xa5; (units * TOP * 4) as usize])?;
        q.write(p[13], &vec![u8::from(amd); (units * 256 * 4) as usize])?;
        q.launch(score, units / width * cols, &p)?;
        let mut bits = q.read(p[11], units * TOP)?;
        q.launch("attn_softmax", units, &p)?;
        if amd {
            q.launch(value, units / 4, &p)?;
        } else {
            q.launch(value, units / width * chunks, &p)?;
            if chunks > 1 {
                q.launch("attn_gather", units, &p)?;
            }
        }
        bits.extend(q.read(p[13], units * 256)?);
        Ok(bits)
    })
}

fn half(h: u16) -> f32 {
    let size = f32::from((h & 0x3ff) | if h & 0x7c00 == 0 { 0 } else { 0x400 });
    let value = size * f32::from((h >> 10 & 31).max(1)).mul_add(1., -25.).exp2();
    if h >> 15 == 0 {
        value
    } else {
        -value
    }
}

/// The pair of kernels for long contexts must pick exactly the same keys.
fn index(q: &mut Queue, heads: u32, pos: u32, rows: u32, equal: bool) -> Result<()> {
    let end = pos + rows;
    let mut p = [0u32; 23];
    p[5] = p[4] + rows * heads * 128;
    p[8] = p[5] + rows * heads;
    p[21] = p[8] + end * 64;
    p[22] = p[21] + 128;
    p[9] = p[22] + 128;
    p[10] = p[9] + rows * end;
    p[14..21].copy_from_slice(&[heads * 4, heads, pos, rows, end, TOP, 32]);
    let mut data = inputs(p[21], p[8]);
    if equal {
        let (head, keys) = data.split_at_mut(p[8] as usize * 4);
        for key in keys.chunks_exact_mut(256) {
            key.copy_from_slice(&head[..256]);
            for h in key.chunks_exact_mut(2) {
                h[1] = (h[1] & 0x80) | 0x31;
            }
        }
    }
    q.write(0, &data)?;
    let mut norm = vec![0.25f32.to_le_bytes(); 128];
    norm.resize(256, [0; 4]);
    q.write(p[21], &norm.concat())?;
    compare(
        &format!("{heads} heads, {pos}+{rows}, equal {equal}"),
        |near| {
            q.write(p[10], &vec![0xa5; (rows * TOP * 4) as usize])?;
            if near {
                let block = 128 / heads;
                q.launch("amd_idx_near", rows.div_ceil(block) * end.div_ceil(512), &p)?;
                q.launch("amd_idx_take", rows, &p)?;
            } else {
                q.launch("attn_find", rows * end.div_ceil(8), &p)?;
                q.launch("attn_pick", rows, &p)?;
            }
            q.read(p[10], rows * TOP)
        },
    )
}

#[test]
#[ignore = "requires an available gfx1201 HIP GPU"]
fn gfx1201_near_index() -> Result<()> {
    let ordinal = std::env::var("MOENET_TEST_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .map_err(|_| "invalid HIP ordinal")?;
    let mut gpu = Gpu::open("hip", ordinal)?;
    let arena = gpu.alloc(8 << 20)?;
    let dummy = gpu.alloc(4)?;
    let mut q = Queue { gpu, arena, dummy };
    for (heads, pos, rows) in [
        (4, 2047, 1),
        (4, 2044, 11),
        (8, 2040, 19),
        (4, 9000, 37),
        (8, 5000, 3),
        (4, 20_000, 5),
    ] {
        index(&mut q, heads, pos, rows, false)?;
    }
    for (heads, pos, rows) in [(4, 5000, 3), (8, 2050, 2)] {
        index(&mut q, heads, pos, rows, true)?;
    }
    q.gpu.finish()
}

fn ties(q: &mut Queue, held: u32, all_equal: bool) -> Result<()> {
    let mut p = [0u32; 21];
    p[10] = held;
    p[16..20].copy_from_slice(&[held - 1, 1, held, TOP]);
    let score = |i: u32| {
        if all_equal {
            return 1.0f32;
        }
        match i % 17 {
            0 | 1 => 1.0,
            2 | 3 => 0.0,
            4 | 5 => -0.0,
            _ => -1.0,
        }
    };
    let data: Vec<_> = (0..held).flat_map(|i| score(i).to_le_bytes()).collect();
    q.write(0, &data)?;
    let mut ids: Vec<_> = (0..held).collect();
    ids.select_nth_unstable_by(TOP as usize, |&a, &b| {
        score(b).total_cmp(&score(a)).then(a.cmp(&b))
    });
    ids.truncate(TOP as usize);
    ids.sort_unstable();
    for name in ["attn_pick", "amd_attn_pick"] {
        q.write(held, &vec![0xff; TOP as usize * 4])?;
        q.launch(name, 1, &p)?;
        let bytes = q.read(held, TOP)?;
        for (chunk, &id) in bytes.chunks_exact(4).zip(&ids) {
            assert_eq!(u32::from_le_bytes(chunk.try_into().unwrap()), id, "{name}");
        }
    }
    Ok(())
}

fn recurrent_layout(h: u32, rows: u32, pos: u32, slots: u32) -> [u32; 17] {
    let cols = rows + slots + 3;
    let mut p = [0u32; 17];
    p[1] = rows * h * 772;
    p[2] = p[1] + cols * h * 704;
    p[3] = p[2] + slots * h * 64 * 128;
    p[4] = p[3] + rows * h * 704;
    p[5] = p[4] + rows * h * 64;
    p[6] = p[5] + rows * h * 64;
    p[7] = p[6] + h * 704 * 4;
    p[8] = p[7] + h;
    p[9] = p[8] + h;
    p[10..].copy_from_slice(&[h, rows, pos, cols, slots, h * 772, 0]);
    p
}

fn recurrent(q: &mut Queue, h: u32, rows: u32, pos: u32, slots: u32) -> Result<()> {
    let p = recurrent_layout(h, rows, pos, slots);
    let words = p[9] + h * 64;
    let input = inputs(words, words);
    for name in ["amd_rnn_update", "amd_rnn_scan"] {
        recurrent_pair(q, &p, &input, name)?;
    }
    Ok(())
}

fn recurrent_pair(q: &mut Queue, p: &[u32; 17], input: &[u8], name: &str) -> Result<()> {
    let [h, rows] = [p[10], p[11]];
    let scan = name == "amd_rnn_scan";
    compare(name, |amd| {
        // Restore the same nonzero convolution history and state snapshots.
        q.write(0, input)?;
        if !scan || !amd {
            q.launch("rnn_conv", (rows * h * 704).div_ceil(256), p)?;
        }
        if amd && !scan || !amd && rows > 16 {
            q.launch("rnn_prepare", rows * h / 2, p)?;
        }
        if amd {
            let (groups, threads) = if scan { (h, 256) } else { (h * 4, 256) };
            q.launch_with(name, groups, threads, p)?;
        } else {
            q.launch("rnn_update", h * 8, p)?;
        }
        q.launch("rnn_norm", rows * h / 8, p)?;
        // Include all ring slots, the raw gated readout and normalized output.
        let mut bits = q.read(p[2], p[3] - p[2])?;
        bits.extend(q.read(p[4], p[6] - p[4])?);
        // The rows of the convolution ring that a rollback may need.
        for row in rows.saturating_sub(p[14] + 2)..rows {
            let at = (p[12] + row) % p[13];
            bits.extend(q.read(p[1] + at * h * 704, h * 704)?);
        }
        Ok(bits)
    })
}

#[test]
#[ignore = "requires an available gfx1201 HIP GPU"]
fn gfx1201_attention_index() -> Result<()> {
    let ordinal = std::env::var("MOENET_TEST_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .map_err(|_| "invalid HIP ordinal")?;
    let mut gpu = Gpu::open("hip", ordinal)?;
    assert_eq!(gpu.architecture().as_deref(), Some("gfx1201"));
    eprintln!("gfx1201 mixer on {} {:?}", gpu.name(), gpu.pci());
    let arena = gpu.alloc(32 << 20)?;
    let dummy = gpu.alloc(4)?;
    let mut q = Queue { gpu, arena, dummy };
    for (heads, pos, rows) in [(16, 0, 9), (32, 61, 17), (16, 2044, 11), (32, 4088, 9)] {
        attention(&mut q, heads, pos, rows)?;
    }
    ties(&mut q, 8197, false)?;
    ties(&mut q, 1 << 20, true)?;
    q.gpu.finish()
}

#[test]
#[ignore = "requires an available gfx1201 HIP GPU"]
fn gfx1201_recurrence() -> Result<()> {
    let ordinal = std::env::var("MOENET_TEST_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .map_err(|_| "invalid HIP ordinal")?;
    let mut gpu = Gpu::open("hip", ordinal)?;
    assert_eq!(gpu.architecture().as_deref(), Some("gfx1201"));
    eprintln!("gfx1201 mixer on {} {:?}", gpu.name(), gpu.pci());
    let arena = gpu.alloc(32 << 20)?;
    let dummy = gpu.alloc(4)?;
    let mut q = Queue { gpu, arena, dummy };
    for (heads, rows, pos, slots) in [
        (24, 1, 7, 1),
        (24, 2, 6, 8),
        (24, 4, 5, 8),
        (24, 16, 7, 8),
        (40, 17, 31, 8),
        (24, 73, 3, 8),
        // Less than three rows before the batch, and a full last block.
        (24, 5, 0, 8),
        (40, 8, 1, 8),
        (24, 40, 2, 8),
    ] {
        recurrent(&mut q, heads, rows, pos, slots)?;
    }
    q.gpu.finish()
}

fn floats(bytes: &[u8]) -> Vec<f64> {
    let value = |b: &[u8]| f64::from(f32::from_le_bytes(b.try_into().unwrap()));
    bytes.chunks_exact(4).map(value).collect()
}

// Relative RMS error of each head's output, the largest over all heads.
fn worst(x: &[f64], exact: &[f64]) -> f64 {
    let head = |(x, y): (&[f64], &[f64])| {
        let (d, n) = x.iter().zip(y).fold((0.0, 0.0), |(d, n), (x, y)| {
            (d + (x - y) * (x - y), n + y * y)
        });
        (d / n).sqrt()
    };
    let heads = x.chunks_exact(256).zip(exact.chunks_exact(256)).map(head);
    heads.fold(0.0, f64::max)
}

// Both paths against a double precision sum, and one batch against single rows.
fn online(q: &mut Queue, heads: u32, pos: u32, rows: u32, gain: f32, precise: bool) -> Result<()> {
    let end = pos + rows;
    let (keys, units) = (end.min(TOP), rows * heads);
    let chunks = keys.div_ceil(64);
    let mut p = [0u32; 22];
    p[6] = units * 256;
    p[7] = p[6] + end * 128;
    p[10] = p[7] + end * 128;
    p[11] = p[10] + rows * TOP;
    p[12] = p[11] + units * TOP;
    p[13] = p[12] + units * chunks * 256;
    p[21] = u32::from(precise);
    p[14..21].copy_from_slice(&[heads, 0, pos, rows, end, TOP, chunks]);
    let mut data = inputs(p[10], p[6]);
    for b in data[..p[6] as usize * 4].chunks_exact_mut(4) {
        let x = f32::from_le_bytes((&*b).try_into().unwrap()) * gain;
        b.copy_from_slice(&x.to_le_bytes());
    }
    // Different ascending picks per row: leave out a run of its own length.
    let pick = |row: u32, i: u32| {
        let held = pos + row + 1;
        let cut = (row * 389 + 7) % TOP;
        if held <= TOP || i < cut {
            i
        } else {
            held - TOP + i
        }
    };
    for row in 0..rows {
        data.extend((0..TOP).flat_map(|i| pick(row, i).to_le_bytes()));
    }
    q.write(0, &data)?;
    let word = |i: usize| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
    let half = |base: u32, i: usize| {
        let x = word(base as usize + i / 2) >> (i % 2 * 16) & 0xffff;
        let (e, m) = (x >> 10 & 31, f64::from(x & 1023));
        let size = if e == 0 {
            m / 1024.0 * 2f64.powi(-14)
        } else {
            (1.0 + m / 1024.0) * 2f64.powi(e as i32 - 15)
        };
        if x >> 15 == 1 {
            -size
        } else {
            size
        }
    };
    let mut exact = Vec::new();
    for unit in 0..units {
        let row = unit / heads;
        let count = (pos + row + 1).min(TOP);
        let query = |i: usize| f64::from(f32::from_bits(word(unit as usize * 256 + i)));
        let score: Vec<f64> = (0..count)
            .map(|i| {
                let key = pick(row, i) as usize * 256;
                let dot: f64 = (0..256).map(|j| query(j) * half(p[6], key + j)).sum();
                dot / 16.0
            })
            .collect();
        let peak = score.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = score.iter().map(|x| (x - peak).exp()).sum();
        let mut out = vec![0.0; 256];
        for (i, x) in score.iter().enumerate() {
            let key = pick(row, i as u32) as usize * 256;
            let share = (x - peak).exp() / total;
            for (j, y) in out.iter_mut().enumerate() {
                *y += share * half(p[7], key + j);
            }
        }
        exact.extend(out);
    }
    q.launch("attn_score", units * keys.div_ceil(8), &p)?;
    q.launch("attn_softmax", units, &p)?;
    q.launch("attn_value", units * chunks, &p)?;
    if chunks > 1 {
        q.launch("attn_gather", units, &p)?;
    }
    let before = worst(&floats(&q.read(p[13], units * 256)?), &exact);
    q.write(p[13], &vec![0xa5; units as usize * 1024])?;
    // Groups past the last row must not write.
    q.launch("amd_attn_online", units / 16 + 2, &p)?;
    let batch = q.read(p[13], units * 256)?;
    let after = worst(&floats(&batch), &exact);
    eprintln!("online {heads} heads, {rows} rows at {pos}, gain {gain}, precise {precise}: before {before:.2e}, now {after:.2e}");
    let limit = if precise { 5e-6 } else { 2e-3 };
    assert!(after < limit, "attention error {after}");
    for row in 0..rows {
        let mut one = p;
        one[0] += row * heads * 256;
        one[10] += row * TOP;
        one[13] += row * heads * 256;
        one[16] += row;
        one[17] = 1;
        q.write(one[13], &vec![0xa5; heads as usize * 1024])?;
        q.launch("amd_attn_online", heads / 16, &one)?;
    }
    assert!(
        batch == q.read(p[13], units * 256)?,
        "the batch size changes the result"
    );
    Ok(())
}

#[test]
#[ignore = "requires an available gfx1201 HIP GPU"]
fn gfx1201_online_attention() -> Result<()> {
    let ordinal = std::env::var("MOENET_TEST_DEVICE").unwrap_or_else(|_| "0".into());
    let mut gpu = Gpu::open("hip", ordinal.parse().map_err(|_| "invalid HIP ordinal")?)?;
    let arena = gpu.alloc(32 << 20)?;
    let dummy = gpu.alloc(4)?;
    let mut q = Queue { gpu, arena, dummy };
    for (heads, pos, rows) in [
        (16, 0, 1),
        (16, 0, 19),
        (32, 61, 5),
        (16, 2044, 9),
        (32, 4088, 3),
    ] {
        for gain in [1.0, 300.0, 1.0e-12] {
            for precise in [false, true] {
                online(&mut q, heads, pos, rows, gain, precise)?;
            }
        }
    }
    q.gpu.finish()
}

/// Time score, selection and attention at several context lengths, on index
/// keys, queries and picks recorded from a real prompt. K and V are made up.
/// MOENET_TEST_KEYS is the directory, files are LAYER-HELD-POS-ROWS-*.bin.
#[test]
#[ignore = "requires an idle gfx1201 HIP GPU and a recording"]
fn gfx1201_recorded_index() -> Result<()> {
    let dir = std::env::var("MOENET_TEST_KEYS").map_err(|_| "set MOENET_TEST_KEYS")?;
    let ordinal = std::env::var("MOENET_TEST_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .map_err(|_| "invalid HIP ordinal")?;
    let mut gpu = Gpu::open("hip", ordinal)?;
    let (heads, index, rows, most) = (16u32, 4u32, 256u32, 130_048u32);
    let sizes = [
        rows * heads * 256,
        rows * index * 128,
        rows * index,
        most * 128,
        most * 128,
        most * 64,
        rows * most,
        rows * TOP,
        rows * heads * TOP,
        0,
        rows * heads * 256,
        256,
    ];
    let mut at = [0u32; 13];
    for (i, n) in sizes.iter().enumerate() {
        at[i + 1] = at[i] + n;
    }
    let arena = gpu.alloc(at[12] as usize * 4)?;
    let dummy = gpu.alloc(4)?;
    let mut q = Queue { gpu, arena, dummy };
    q.write(0, &inputs(at[1], at[1]))?;
    q.write(at[3], &inputs(at[5] - at[3], 0))?;
    // A CPU stand-in needs only two sizes, once.
    let quick = std::env::var_os("MOENET_TEST_QUICK").is_some();
    for layer in if quick { vec![12] } else { vec![12, 36] } {
        for held in [4096u32, 16_384, 32_768, 65_536, 98_304, 130_048] {
            if quick && held != 4096 && held != 32_768 {
                continue;
            }
            let file = |held: u32, name: &str| {
                let pos = held - rows;
                let path = format!("{dir}/{layer}-{held}-{pos}-{rows}-{name}.bin");
                std::fs::read(&path).map_err(|e| format!("{path}: {e}"))
            };
            q.write(at[1], &file(held, "query")?)?;
            q.write(at[2], &file(held, "weight")?)?;
            q.write(at[5], &file(most, "keys")?[..held as usize * 256])?;
            // A layer norm that allows just the longest recorded key.
            let norms = file(most, "keys")?;
            let longest = norms
                .chunks_exact(256)
                .map(|k| {
                    k.chunks_exact(2)
                        .map(|h| half(u16::from_le_bytes([h[0], h[1]])).powi(2))
                        .sum::<f32>()
                })
                .fold(0f32, f32::max)
                .sqrt();
            let mut vectors = [0f32; 256];
            vectors[..128].fill(longest / 128f32.sqrt());
            q.write(
                at[11],
                &vectors
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
            let mut p = [0u32; 23];
            p[4..6].copy_from_slice(&at[1..3]);
            p[6..9].copy_from_slice(&at[3..6]);
            p[9..12].copy_from_slice(&at[6..9]);
            p[13] = at[10];
            let pos = held - rows;
            p[14..].copy_from_slice(&[
                heads,
                index,
                pos,
                rows,
                held,
                TOP,
                32,
                at[11],
                at[11] + 128,
            ]);
            let mut best = [f64::MAX; 5];
            for _ in 0..if quick { 1 } else { 5 } {
                for (i, (name, groups)) in [
                    ("amd_attn_find", rows / 8 * held.div_ceil(8)),
                    ("amd_attn_pick", rows),
                    ("amd_attn_online", rows * heads / 16 + 1),
                    ("amd_idx_near", rows / 32 * held.div_ceil(512)),
                    ("amd_idx_take", rows),
                ]
                .into_iter()
                .enumerate()
                {
                    if i == 4 {
                        q.write(at[7], &vec![0xff; (rows * TOP * 4) as usize])?;
                    }
                    q.gpu.finish()?;
                    let t = std::time::Instant::now();
                    q.launch(name, groups, &p)?;
                    q.gpu.finish()?;
                    best[i] = best[i].min(t.elapsed().as_secs_f64() * 1e3);
                    if matches!(i, 1 | 4) {
                        assert!(
                            q.read(at[7], rows * TOP)? == file(held, "picks")?,
                            "{name} picked other keys"
                        );
                    }
                }
            }
            eprintln!("index_ms,{layer},{held},find {:.3}, pick {:.3}, attend {:.3}, near {:.3}, take {:.3}", best[0], best[1], best[2], best[3], best[4]);
            if quick {
                continue;
            }
            // Back to back, at the clock of a real prompt.
            let mut steady = Vec::new();
            for (name, groups) in [
                ("amd_idx_near", rows / 32 * held.div_ceil(512)),
                ("amd_idx_take", rows),
                ("amd_attn_online", rows * heads / 16 + 1),
            ] {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    q.gpu.finish()?;
                    for _ in 0..64 {
                        q.launch(name, groups, &p)?;
                    }
                    q.gpu.finish()?;
                    let t = std::time::Instant::now();
                    for _ in 0..64 {
                        q.launch(name, groups, &p)?;
                    }
                    q.gpu.finish()?;
                    best = best.min(t.elapsed().as_secs_f64() * 1e3 / 64.);
                }
                steady.push(format!("{name} {best:.3}"));
            }
            eprintln!("index_steady_ms,{layer},{held},{}", steady.join(", "));
            // Short batches, as in the output. The last rows of the recording.
            for few in [1u32, 4, 16] {
                let mut p = p;
                p[4] += (rows - few) * index * 128;
                p[5] += (rows - few) * index;
                p[16] = held - few;
                p[17] = few;
                let mut times = [f64::MAX; 2];
                for _ in 0..8 {
                    let mut picks = Vec::new();
                    for (i, time) in times.iter_mut().enumerate() {
                        q.gpu.finish()?;
                        let t = std::time::Instant::now();
                        if i == 0 {
                            let (name, groups) = if few < 8 {
                                ("attn_find", few * held.div_ceil(8))
                            } else {
                                ("amd_attn_find", few / 8 * held.div_ceil(8))
                            };
                            q.launch(name, groups, &p)?;
                            q.launch("amd_attn_pick", few, &p)?;
                        } else {
                            q.launch("amd_idx_near", few.div_ceil(32) * held.div_ceil(512), &p)?;
                            q.launch("amd_idx_take", few, &p)?;
                        }
                        q.gpu.finish()?;
                        *time = time.min(t.elapsed().as_secs_f64() * 1e3);
                        picks.push(q.read(at[7], few * TOP)?);
                    }
                    assert!(picks[0] == picks[1], "{few} rows picked other keys");
                }
                eprintln!(
                    "index_few_ms,{layer},{held},{few},old {:.3}, near {:.3}",
                    times[0], times[1]
                );
            }
        }
    }
    Ok(())
}

/// Microseconds of every recurrent launch for the seven slots of a session.
#[test]
#[ignore = "requires an idle gfx1201 HIP GPU"]
fn gfx1201_timing_recurrence() -> Result<()> {
    let mut gpu = Gpu::open("hip", 0)?;
    let arena = gpu.alloc(512 << 20)?;
    let dummy = gpu.alloc(4)?;
    let mut q = Queue { gpu, arena, dummy };
    for (h, rows) in [1, 4, 16, 64, 256, 1024, 2048]
        .iter()
        .flat_map(|&rows| [(24, rows), (40, rows.min(1024))])
    {
        let p = recurrent_layout(h, rows, 7, 8);
        let words = p[9] + h * 64;
        q.write(0, &inputs(words, words))?;
        for (name, groups, threads) in [
            ("rnn_conv", (rows * h * 704).div_ceil(256), 256),
            ("rnn_prepare", rows * h / 2, 256),
            ("amd_rnn_update", h * 4, 256),
            ("amd_rnn_scan", h, 256),
        ] {
            let mut us = [0f64; 9];
            for t in &mut us {
                let start = std::time::Instant::now();
                for _ in 0..16 {
                    q.launch_with(name, groups, threads, &p)?;
                }
                q.gpu.finish()?;
                *t = start.elapsed().as_secs_f64() * 62_500.;
            }
            us.sort_by(f64::total_cmp);
            eprintln!("recurrence heads {h} rows {rows} {name} us {:.1}", us[4]);
        }
    }
    q.gpu.finish()
}
