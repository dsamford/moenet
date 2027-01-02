//! Bit comparison of the two sets of CUDA mixer kernels on one card. Both
//! entry points are launched directly, so the selection can't make them equal.
use super::*;

const TOP: u32 = 2048;

struct Queue {
    gpu: Device,
    buffers: [u32; 2],
}

impl Queue {
    fn launch(&mut self, name: &str, groups: u32, p: &[u32]) -> Result<()> {
        self.gpu.launch(name, [groups, 1, 1], 256, &self.buffers, p)
    }
    fn write(&mut self, word: u32, bytes: &[u8]) -> Result<()> {
        self.gpu.write(self.buffers[0], word as usize * 4, bytes)
    }
    fn read(&mut self, word: u32, count: u32) -> Result<Vec<u8>> {
        let mut bytes = vec![0; count as usize * 4];
        self.gpu
            .read(self.buffers[0], word as usize * 4, &mut bytes)?;
        Ok(bytes)
    }
}

fn compare(stage: &str, mut run: impl FnMut(bool) -> Result<Vec<u8>>) -> Result<()> {
    let (reference, candidate) = (run(false)?, run(true)?);
    assert_eq!(candidate.len(), reference.len());
    if let Some(i) = candidate.iter().zip(&reference).position(|(a, b)| a != b) {
        return Err(format!("{stage} differs at word {}", i / 4));
    }
    Ok(())
}

// Finite signed FP32 values, then packed pairs of finite FP16 values.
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
        q.launch("attn_find", rows * end.div_ceil(8), &p)?;
        q.launch("attn_pick", rows, &p)?;
    }
    compare(&format!("attention {heads} {pos} {rows}"), |wide| {
        // Scores, partials and the output start from the same marks, so a
        // write outside the live keys would show too.
        q.write(
            p[11],
            &vec![0xa5; ((p[13] - p[11] + units * 256) * 4) as usize],
        )?;
        if wide {
            let warps = units / 8 * keys.div_ceil(64);
            q.launch("attn_score_eight", warps.div_ceil(8), &p)?;
        } else {
            q.launch("attn_score", units * keys.div_ceil(8), &p)?;
        }
        let mut bits = q.read(p[11], units * TOP)?;
        q.launch("attn_softmax", units, &p)?;
        if wide {
            q.launch("attn_value_sixteen", units / 16 * chunks, &p)?;
        } else {
            q.launch("attn_value", units * chunks, &p)?;
        }
        if chunks > 1 {
            let name = if wide {
                "attn_gather_eight"
            } else {
                "attn_gather"
            };
            q.launch(name, units, &p)?;
        }
        bits.extend(q.read(p[11], p[13] - p[11] + units * 256)?);
        Ok(bits)
    })
}

fn recurrent(q: &mut Queue, h: u32, rows: u32, pos: u32, slots: u32) -> Result<()> {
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
    let words = p[9] + h * 64;
    let input = inputs(words, words);
    compare(&format!("recurrence {h} {rows}"), |wide| {
        q.write(0, &input)?;
        q.launch("rnn_conv", (rows * h * 704).div_ceil(256), &p)?;
        if wide || rows > 16 {
            q.launch("rnn_prepare", rows * h / 2, &p)?;
        }
        if wide {
            q.gpu
                .launch("rnn_update_eight", [h * 4, 1, 1], 64, &q.buffers, &p)?;
        } else {
            q.launch("rnn_update", h * 8, &p)?;
        }
        // Every state slot, then the gated readout.
        let mut bits = q.read(p[2], p[3] - p[2])?;
        bits.extend(q.read(p[4], p[5] - p[4])?);
        Ok(bits)
    })
}

// Both dense kernels read the same device tiles, so random words will do.
// Every half word is a finite FP16 value, so the scales are finite as well.
fn dense(q: &mut Queue, rows: u32, k: u32, n: u32) -> Result<()> {
    let blocks = k / 32;
    let bank = inputs(n * blocks * 17 / 2, 0);
    let weights = q.gpu.alloc(bank.len())?;
    q.gpu.write(weights, 0, &bank)?;
    let mut p = [0u32; 32];
    p[1] = rows * blocks * 9;
    p[3] = rows * blocks * 8;
    p[4..8].copy_from_slice(&[k, n, n, 8]);
    p[11] = 1;
    p[13] = rows;
    q.write(0, &inputs(p[1], p[1]))?;
    compare(&format!("dense {rows} {k} {n}"), |wide| {
        q.write(p[1], &vec![0xa5; (rows * n * 4) as usize])?;
        let (name, batches) = if wide {
            ("matrix_project_sixteen", rows.div_ceil(16))
        } else {
            ("matrix_project", rows.div_ceil(8))
        };
        let buffers = [q.buffers[0], weights];
        q.gpu
            .launch(name, [n.div_ceil(64) * batches, 1, 1], 128, &buffers, &p)?;
        q.read(p[1], rows * n)
    })
}

// The two paths see the same packed bytes. Use a padded row stride and
// compare the untouched words too. The bundle includes partial warps and
// recurrent pieces packed eight columns at a time.
#[test]
#[ignore = "requires an available SM120 CUDA GPU"]
fn cuda_large_products() -> Result<()> {
    let ordinal = std::env::var("MOENET_TEST_GPU_0")
        .map_or(Ok(0), |s| s.parse())
        .map_err(|_| "invalid ordinal")?;
    let mut gpu = Device::open(
        ordinal,
        include_bytes!(concat!(env!("OUT_DIR"), "/segment.ptx")),
        include_bytes!(concat!(env!("OUT_DIR"), "/matrix.ptx")),
    )?;
    assert_eq!(gpu.capability(), (12, 0));
    let buffers = [gpu.alloc(32 << 20)?, gpu.alloc(4)?];
    let mut q = Queue { gpu, buffers };
    for (k, tail) in [(3072u32, 24u32), (5632, 40)] {
        let rows = 512;
        let blocks = k / 32;
        let first = rows * blocks * 9;
        let n = 3072;
        let stride = n + tail + 48 + 16;
        let words = rows * stride;
        q.write(0, &inputs(first, first))?;
        let mut p = [0; 32];
        p[1..8].copy_from_slice(&[stride, 0, rows * blocks * 8, k, rows, 0, 8]);
        let mut col = 0;
        for (i, width) in [n, tail, 48].into_iter().enumerate() {
            let bank = inputs(width * blocks * 17 / 2, 0);
            let buf = q.gpu.alloc(bank.len())?;
            q.gpu.write(buf, 0, &bank)?;
            if i == 0 {
                q.buffers[1] = buf;
            }
            let ptr = q.gpu.buffer(buf)?.ptr;
            let a = 8 + 4 * i;
            p[a..a + 4].copy_from_slice(&[width, first + col, ptr as u32, (ptr >> 32) as u32]);
            p[0] += width.div_ceil(64);
            col += width;
        }
        let mut single = [0; 32];
        single[1..8].copy_from_slice(&[first, 0, p[3], k, n, stride, 8]);
        single[11..14].copy_from_slice(&[1, 1, rows]);
        for (name, params, tiles) in [
            ("matrix_project_sixteen", single, n / 64),
            ("matrix_bundle_sixteen", p, p[0]),
        ] {
            for reuse in [false, true] {
                compare(&format!("large {name} K={k} reuse={reuse}"), |large| {
                    q.write(first, &vec![0xa5; words as usize * 4])?;
                    q.gpu.large_products = large;
                    q.gpu.reuse_products = large && reuse;
                    q.gpu
                        .launch(name, [tiles * (rows / 16), 1, 1], 128, &q.buffers, &params)?;
                    q.read(first, words)
                })?;
            }
        }
    }
    for entry in [
        "matrix_project_sixteen",
        "matrix_bundle_sixteen",
        "matrix_project_large",
        "matrix_bundle_large",
        "matrix_project_reuse",
        "matrix_bundle_reuse",
    ] {
        assert!(q.gpu.kernels.contains_key(entry));
    }
    q.gpu.finish()
}

#[test]
#[ignore = "requires an available SM80+ CUDA GPU"]
fn cuda_short_products() -> Result<()> {
    let ordinal = std::env::var("MOENET_TEST_GPU_0")
        .map_or(Ok(0), |s| s.parse())
        .map_err(|_| "invalid ordinal")?;
    let mut gpu = Device::open(
        ordinal,
        include_bytes!(concat!(env!("OUT_DIR"), "/segment.ptx")),
        include_bytes!(concat!(env!("OUT_DIR"), "/matrix.ptx")),
    )?;
    assert!(gpu.capability().0 >= 8);
    let buffers = [gpu.alloc(8 << 20)?, gpu.alloc(4)?];
    let mut q = Queue { gpu, buffers };
    for (mode, k, n, rows) in [
        (0, 3072u32, 3072u32, 1),
        (0, 5632, 768, 1),
        (1, 768, 4096, 1),
        (1, 768, 2048, 4),
        (2, 2048, 768, 4),
        (2, 4096, 768, 1),
    ] {
        let blocks = k / 32;
        let jobs = if mode == 0 { 1 } else { rows * 10 };
        let inputs_count = if mode == 2 { jobs } else { rows };
        let scales = inputs_count * blocks * 8;
        let records = inputs_count * blocks * 9;
        let first = records + 10 * jobs;
        let stride = n + 16;
        let words = jobs * stride;
        // One Q8 bank or two MX experts in an interior bank.
        let mut weights = inputs(n * blocks * 17 / 2, 0);
        let mut p = [0; 32];
        p[1..9].copy_from_slice(&[first, 0, scales, k, n, stride, 8, mode]);
        p[11] = 1;
        p[13] = jobs;
        q.write(0, &inputs(records, records))?;
        if mode != 0 {
            for tile in weights.chunks_exact_mut(272) {
                tile[256..].fill(123);
            }
            p[7] = 39;
            p[10..13].copy_from_slice(&[7, 9, u32::from(mode == 1)]);
            p[14] = records;
            // Padded records, a foreign bank, one singleton, and a
            // shared expert with jobs in reverse token order.
            let mut slots = vec![0u32; (10 * jobs) as usize];
            slots[..3].copy_from_slice(&[6, 1, 0]);
            slots[10..13].copy_from_slice(&[7, 1, jobs - 1]);
            if rows == 4 {
                slots[20..26].copy_from_slice(&[8, 4, 32, 25, 14, 0]);
            }
            q.write(
                records,
                &slots
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )?;
        }
        let bank = q.gpu.alloc(weights.len())?;
        q.gpu.write(bank, 0, &weights)?;
        for threads in [64, 128, 256] {
            let groups = n.div_ceil(threads / 2) * jobs;
            compare(
                &format!("short mode={mode} K={k} threads={threads}"),
                |short| {
                    q.write(first, &vec![0xa5; words as usize * 4])?;
                    q.gpu.short_products = short;
                    q.gpu.launch(
                        "matrix_project",
                        [groups, 1, 1],
                        threads,
                        &[q.buffers[0], bank],
                        &p,
                    )?;
                    q.read(first, words)
                },
            )?;
        }
    }
    for entry in ["matrix_project", "matrix_short_mx", "matrix_short_q8"] {
        assert!(q.gpu.kernels.contains_key(entry));
    }
    q.gpu.finish()
}

fn router(q: &mut Queue, rows: u32, k: u32) -> Result<()> {
    let bank = inputs(512 * k, 512 * k);
    let weights = q.gpu.alloc(bank.len())?;
    q.gpu.write(weights, 0, &bank)?;
    let mut p = [0u32; 32];
    p[1] = rows * k;
    p[4..7].copy_from_slice(&[k, 512, 512]);
    p[11] = 1;
    p[13] = rows;
    q.write(0, &inputs(p[1], p[1]))?;
    compare(&format!("router {rows} {k}"), |wide| {
        q.write(p[1], &vec![0xa5; (rows * 512 * 4) as usize])?;
        let (name, tiles) = if wide {
            ("router_project_eight", rows.div_ceil(8))
        } else {
            ("router_project", rows.div_ceil(4))
        };
        let buffers = [q.buffers[0], weights];
        q.gpu.launch(name, [tiles * 128, 1, 1], 128, &buffers, &p)?;
        q.read(p[1], rows * 512)
    })
}

fn pack(q: &mut Queue, blocks: u32) -> Result<()> {
    let p = [0, blocks * 32, blocks * 40, blocks];
    let mut x = inputs(blocks * 32, blocks * 32);
    // Signed zeros, a tiny block and values halfway between two codes.
    x[..128].fill(0);
    x[3] = 0x80;
    x[128..256].fill(0);
    x[128] = 1; // the smallest subnormal
    for (i, v) in x[256..384].chunks_exact_mut(4).enumerate() {
        let value = if i == 0 { 127.0 } else { i as f32 - 16.5 };
        v.copy_from_slice(&value.to_le_bytes());
    }
    q.write(0, &x)?;
    compare(&format!("pack {blocks}"), |wide| {
        q.write(p[1], &vec![0xa5; (blocks * 36) as usize])?;
        let name = if wide {
            "pack_codes_wide"
        } else {
            "pack_codes"
        };
        q.launch(name, blocks.div_ceil(8), &p)?;
        q.read(p[1], blocks * 9)
    })
}

#[test]
#[ignore = "requires an available CUDA GPU"]
fn cuda_wide_mixer_kernels() -> Result<()> {
    let ordinal = std::env::var("MOENET_TEST_GPU_0")
        .map_or(Ok(0), |s| s.parse())
        .map_err(|_| "invalid ordinal")?;
    let mut gpu = Device::open(
        ordinal,
        include_bytes!(concat!(env!("OUT_DIR"), "/segment.ptx")),
        include_bytes!(concat!(env!("OUT_DIR"), "/matrix.ptx")),
    )?;
    eprintln!("mixer kernels on {} {:?}", gpu.name(), gpu.capability());
    let buffers = [gpu.alloc(256 << 20)?, gpu.alloc(4)?];
    let mut q = Queue { gpu, buffers };
    for (heads, pos, rows) in [
        (16, 0, 1),
        (16, 0, 9),
        (32, 61, 17),
        (16, 1000, 40),
        (16, 2044, 11),
        (32, 4088, 9),
    ] {
        attention(&mut q, heads, pos, rows)?;
    }
    for (heads, rows, pos, slots) in [
        (24, 1, 7, 1),
        (24, 16, 7, 8),
        (40, 17, 31, 8),
        (24, 130, 3, 8),
    ] {
        recurrent(&mut q, heads, rows, pos, slots)?;
    }
    for (rows, k, n) in [
        (9, 3072, 1536),
        (16, 768, 3072),
        (37, 1536, 72),
        (64, 5632, 512),
    ] {
        dense(&mut q, rows, k, n)?;
    }
    for (rows, k) in [(5, 3072), (16, 3072), (43, 5632)] {
        router(&mut q, rows, k)?;
    }
    for blocks in [13, 24, 4096] {
        pack(&mut q, blocks)?;
    }
    q.gpu.finish()
}
