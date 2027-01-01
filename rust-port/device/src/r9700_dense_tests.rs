//! Hardware qualification. Direct entry names keep these tests independent
//! of the production profile and allow A/B comparisons in one HIP context.
use super::Gpu;
use moenet_reference::Result;

const GUARD: u32 = 16;

fn device() -> Result<Gpu> {
    let ordinal = std::env::var("MOENET_TEST_DEVICE")
        .unwrap_or_else(|_| "0".to_owned())
        .parse()
        .map_err(|_| "invalid HIP device ordinal")?;
    let gpu = Gpu::open("hip", ordinal)?;
    if gpu.architecture().as_deref() != Some("gfx1201")
        || gpu.matrix_info() != Some(("amd-wmma-s8", 64, 128))
    {
        return Err("this hardware test requires a gfx1201 wave32 matrix device".into());
    }
    eprintln!(
        "gfx1201 HIP device {ordinal} {} {:?}",
        gpu.name(),
        gpu.pci()
    );
    Ok(gpu)
}

fn floats(count: u32, mut seed: u32, factor: f32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(count as usize * 4);
    for _ in 0..count {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let x = (seed as i32 as f32) * factor;
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    bytes
}

fn exact(expected: &[u8], actual: &[u8], label: &str) {
    assert_eq!(expected.len(), actual.len(), "{label} length");
    if let Some(i) = expected.iter().zip(actual).position(|(a, b)| a != b) {
        panic!(
            "{label} byte {i} expected {:02x} got {:02x}",
            expected[i], actual[i]
        );
    }
}

// Clear the entire destination, including inactive rows and row padding.
// The sentinel is a NaN as FP32 and an invalid expert ID as u32.
fn capture(
    gpu: &mut Gpu,
    name: &str,
    grid: (u32, u32),
    buffers: (u32, u32),
    p: &[u32; 32],
    output: (u32, u32),
) -> Result<Vec<u8>> {
    let mut bytes = vec![0xff; (output.1 + 2 * GUARD) as usize * 4];
    let offset = (output.0 - GUARD) as usize * 4;
    gpu.write(buffers.0, offset, &bytes)?;
    gpu.launch(name, grid.0, grid.1, buffers.0, buffers.1, p)?;
    gpu.read_output(buffers.0, offset, &mut bytes)?;
    let guard = GUARD as usize * 4;
    assert!(bytes[..guard].iter().all(|&v| v == 0xff), "{name} underrun");
    assert!(
        bytes[bytes.len() - guard..].iter().all(|&v| v == 0xff),
        "{name} overrun"
    );
    Ok(bytes)
}

fn check_rows(bytes: &[u8], rows: u32, n: u32, stride: u32) {
    let mut nonzero = false;
    for (i, b) in bytes[GUARD as usize * 4..].chunks_exact(4).enumerate() {
        let i = i as u32;
        if i / stride < rows && i % stride < n {
            let value = f32::from_le_bytes(b.try_into().unwrap());
            assert!(value.is_finite(), "unwritten or nonfinite word {i}");
            nonzero |= value != 0.;
        } else {
            assert_eq!(b, [0xff; 4], "overwritten padding word {i}");
        }
    }
    assert!(nonzero, "degenerate direct projection");
}

// Independent byte oracle. Enumerate columns in each eight-code slice,
// then append the sixteen original half scales. No float conversion.
fn pack_q8(gpu: &mut Gpu, raw: &[u8], blocks: u32) -> Result<u32> {
    let chunk = blocks as usize * 16 * 34;
    let mut expected = Vec::with_capacity(raw.len());
    for panel in raw.chunks_exact(chunk) {
        for b in 0..blocks as usize {
            for j in [2, 10, 18, 26] {
                for column in panel.chunks_exact(blocks as usize * 34) {
                    let start = b * 34 + j;
                    expected.extend_from_slice(&column[start..start + 8]);
                }
            }
            for column in panel.chunks_exact(blocks as usize * 34) {
                expected.extend_from_slice(&column[b * 34..b * 34 + 2]);
            }
        }
    }
    assert_eq!(expected.len(), raw.len());
    expected.extend_from_slice(&[0xff; 544]);
    let packed = gpu.alloc(expected.len())?;
    let mut got = vec![0xff; expected.len()];
    gpu.write(packed, 0, &got)?;
    let staging = gpu.alloc(raw.len())?;
    // Include both a nonzero target offset and a multi-panel launch.
    let mut p = [0; 32];
    p[1] = blocks;
    // A group moves 16 blocks: two panels for an odd multiple of eight.
    let split = if blocks.is_multiple_of(16) {
        chunk
    } else {
        2 * chunk
    };
    for input in [&raw[..split], &raw[split..]] {
        if input.is_empty() {
            continue;
        }
        let panels = (input.len() / 544) as u32;
        gpu.write(staging, 0, input)?;
        gpu.launch("amd_pack_q8", panels / 16, 256, packed, staging, &p)?;
        p[2] += panels;
    }
    gpu.read_output(packed, 0, &mut got)?;
    exact(&expected, &got, "packed Q8_0");
    Ok(packed)
}

#[test]
#[ignore = "requires an idle gfx1201 GPU with the HIP test image"]
fn gfx1201_packed_q8_dense() -> Result<()> {
    let mut gpu = device()?;
    for (k, n, maximum) in [
        (512u32, 16u32, 4096u32),
        (768, 64, 33),
        (1536, 272, 257),
        (3072, 80, 129),
        (5632, 112, 65),
    ] {
        let blocks = k / 32;
        let stride = n + 13;
        let mut raw = vec![0; (n * blocks * 34) as usize];
        for (i, b) in raw.chunks_exact_mut(34).enumerate() {
            let scale = match i % 23 {
                0 => 0x8000u16,
                1 => 1,
                2 => 0x83ff,
                _ => 0x1c00 + ((i * 137) % 2048) as u16,
            };
            b[..2].copy_from_slice(&scale.to_le_bytes());
            for (j, c) in b[2..].iter_mut().enumerate() {
                *c = (i * 173 + j * 47 + i / 11 + j * i) as u8;
            }
        }
        let original = gpu.alloc_weight(raw.len())?;
        gpu.write(original, 0, &raw)?;
        let packed = pack_q8(&mut gpu, &raw, blocks)?;
        let mut p = [0; 32];
        p[0] = GUARD;
        p[2] = p[0] + maximum * k;
        p[3] = p[2] + maximum * blocks * 8;
        p[1] = p[3] + maximum * blocks + GUARD;
        p[4..8].copy_from_slice(&[k, n, stride, 8]);
        p[11] = 1;
        let out = (p[1], (maximum + 32) * stride);
        let arena = gpu.alloc((out.0 + out.1 + GUARD) as usize * 4)?;
        gpu.write(arena, p[0] as usize * 4, &floats(maximum * k, 42, 4.1e-10))?;
        let mut pack = [0; 32];
        pack[..4].copy_from_slice(&[p[0], p[2], p[3], maximum * blocks]);
        gpu.launch(
            "pack_codes",
            maximum * blocks / 8,
            256,
            arena,
            original,
            &pack,
        )?;
        for rows in [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 127, 128,
            129, 255, 256, 257, 4095, 4096,
        ] {
            if rows > maximum {
                continue;
            }
            for activate in [0, 1] {
                p[12] = activate;
                p[13] = rows;
                p[19] = 0;
                let cols = n.div_ceil(64);
                let reference = capture(
                    &mut gpu,
                    "quant_project",
                    (cols * rows, 256),
                    (arena, original),
                    &p,
                    out,
                )?;
                check_rows(&reference, rows, n, stride);
                for (name, weights, live) in [
                    ("matrix_project", original, 8),
                    ("matrix_project", original, 16),
                    ("amd_dense", packed, 16),
                    ("amd_dense", packed, 32),
                ] {
                    p[19] = if live == 8 { 0 } else { live };
                    let actual = capture(
                        &mut gpu,
                        name,
                        (cols * rows.div_ceil(live), 128),
                        (arena, weights),
                        &p,
                        out,
                    )?;
                    exact(
                        &reference,
                        &actual,
                        &format!("{name} K={k} N={n} rows={rows} live={live} act={activate}"),
                    );
                }
                if rows <= 16 {
                    let actual = capture(
                        &mut gpu,
                        "amd_dense_ahead",
                        (cols, 128),
                        (arena, packed),
                        &p,
                        out,
                    )?;
                    exact(
                        &reference,
                        &actual,
                        &format!("amd_dense_ahead K={k} N={n} rows={rows}"),
                    );
                }
                // Two groups past the last row must not write.
                let wide = crate::matrix_bounds::wide_grid(n, rows).unwrap() + 2;
                let actual = capture(
                    &mut gpu,
                    "amd_dense_wide",
                    (wide, 256),
                    (arena, packed),
                    &p,
                    out,
                )?;
                exact(
                    &reference,
                    &actual,
                    &format!("amd_dense_wide K={k} N={n} rows={rows} act={activate}"),
                );
                // The same product as up to four outputs, each dense.
                if activate == 0 && stride > n {
                    let ends = [16, 16.max(n / 32 * 16), n.max(32) - 16, n].map(|e| e.min(n));
                    let mut q = p;
                    q[20..24].copy_from_slice(&ends);
                    let mut at = p[1];
                    for i in 0..4 {
                        q[24 + i] = at;
                        at += rows * (ends[i] - if i == 0 { 0 } else { ends[i - 1] });
                    }
                    let mut pair = Vec::new();
                    for (name, grid) in [
                        ("amd_dense_joined", (cols * rows.div_ceil(32), 128)),
                        ("amd_joined_wide", (wide, 256)),
                    ] {
                        q[19] = 32;
                        pair.push(capture(&mut gpu, name, grid, (arena, packed), &q, out)?);
                    }
                    if rows <= 16 {
                        let got = capture(
                            &mut gpu,
                            "amd_joined_ahead",
                            (cols, 128),
                            (arena, packed),
                            &q,
                            out,
                        )?;
                        exact(
                            &pair[0],
                            &got,
                            &format!("amd_joined_ahead K={k} rows={rows}"),
                        );
                    }
                    exact(
                        &pair[0],
                        &pair[1],
                        &format!("amd_joined_wide K={k} N={n} rows={rows}"),
                    );
                }
            }
        }
    }
    gpu.finish()
}

// Stream 4096 distinct columns at a time. The full-size qualification
// keeps two complete heads on one idle GPU, without a third host copy.
fn short_head(k: u32) -> Result<()> {
    let mut gpu = device()?;
    let n = 262144;
    let blocks = k / 32;
    let bytes = (n * blocks * 34) as usize;
    // Both heads and the staging area are filled in turns, which a weight
    // bank doesn't allow.
    let original = gpu.alloc(bytes)?;
    let packed = gpu.alloc(bytes)?;
    let mut chunk = vec![0u8; (4096 * blocks * 34) as usize];
    let stage = gpu.alloc(chunk.len())?;
    let mut pack = [0; 32];
    pack[1] = blocks;
    for first in (0..n).step_by(4096) {
        for (i, block) in chunk.chunks_exact_mut(34).enumerate() {
            let id = first * blocks + i as u32;
            let scale: u16 = match id % 23 {
                0 => 0x8000,
                1 => 1,
                2 => 0x83ff,
                _ => 0x1c00 + (id.wrapping_mul(137) % 2048) as u16,
            };
            block[..2].copy_from_slice(&scale.to_le_bytes());
            let mut seed = id;
            for word in block[2..].chunks_exact_mut(4) {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                word.copy_from_slice(&seed.to_le_bytes());
            }
        }
        gpu.write(original, (first * blocks * 34) as usize, &chunk)?;
        gpu.write(stage, 0, &chunk)?;
        pack[2] = first / 16 * blocks;
        gpu.launch(
            "amd_pack_q8",
            4096 / 16 * blocks / 16,
            256,
            packed,
            stage,
            &pack,
        )?;
    }
    let mut p = [0; 32];
    p[0] = GUARD;
    p[2] = p[0] + 8 * k;
    p[3] = p[2] + 8 * blocks * 8;
    p[1] = p[3] + 8 * blocks + GUARD;
    p[4..8].copy_from_slice(&[k, n, n, 8]);
    p[11] = 1;
    let out = (p[1], 9 * n);
    let arena = gpu.alloc((out.0 + out.1 + GUARD) as usize * 4)?;
    gpu.write(arena, GUARD as usize * 4, &floats(8 * k, 42, 4.1e-10))?;
    pack.fill(0);
    pack[..4].copy_from_slice(&[p[0], p[2], p[3], 8 * blocks]);
    gpu.launch("pack_codes", blocks, 256, arena, original, &pack)?;
    // The CPU stand-in checks the addresses of a few widths, without times.
    let quick = std::env::var_os("MOENET_TEST_QUICK").is_some();
    let sizes: &[u32] = if quick {
        &[1, 3, 8]
    } else {
        &[1, 2, 3, 4, 5, 6, 7, 8]
    };
    for &rows in sizes {
        p[13] = rows;
        let grid = super::r9700::vocab_bounds::grid(&p[..16]).unwrap();
        let reference = capture(
            &mut gpu,
            "quant_project",
            (grid.0 * rows, 256),
            (arena, original),
            &p,
            out,
        )?;
        check_rows(&reference, rows, n, n);
        for (name, weights, live) in [
            ("matrix_project", original, 0),
            ("amd_dense", packed, 16),
            ("amd_vocab_short", packed, 0),
        ] {
            p[19] = live;
            let actual = capture(&mut gpu, name, grid, (arena, weights), &p, out)?;
            exact(&reference, &actual, &format!("{name} K={k} rows={rows}"));
        }
        // Warm, synchronized A/B then B/A. Exclude upload, readback and
        // validation. These are full head timings, not generation rates.
        for trial in 0..if quick { 0 } else { 6 } {
            for which in 0..2 {
                let (name, live) = if (trial + which) % 2 == 0 {
                    ("amd_dense", 16)
                } else {
                    ("amd_vocab_short", 0)
                };
                p[19] = live;
                let start = std::time::Instant::now();
                for _ in 0..4 {
                    gpu.launch(name, grid.0, grid.1, arena, packed, &p)?;
                }
                gpu.finish()?;
                let us = start.elapsed().as_secs_f64() * 250_000.;
                eprintln!("gfx1201_vocab,k,{k},rows,{rows},trial,{trial},kernel,{name},us,{us:.3}");
            }
        }
    }
    gpu.finish()
}

#[test]
#[ignore = "requires an idle gfx1201 with over 3 GiB free and the HIP test image"]
fn gfx1201_short_vocabulary() -> Result<()> {
    short_head(3072)?;
    short_head(5632)
}

#[test]
#[ignore = "requires an idle gfx1201 GPU with the HIP test image"]
fn gfx1201_gate_and_routing() -> Result<()> {
    let mut gpu = device()?;
    let max = 65u32;
    for k in [3072u32, 5632] {
        let weights = floats(512 * k, 17, 6.3e-12);
        let gate = gpu.alloc_weight(weights.len())?;
        gpu.write(gate, 0, &weights)?;
        let mut p = [0; 32];
        p[0] = GUARD;
        p[1] = p[0] + max * k + GUARD;
        p[4..7].copy_from_slice(&[k, 512, 512]);
        p[11] = 1;
        let out = (p[1], (max + 4) * 512);
        let arena = gpu.alloc((out.0 + out.1 + GUARD) as usize * 4)?;
        gpu.write(arena, p[0] as usize * 4, &floats(max * k, 123, 4.4e-10))?;
        for rows in [1, 3, 4, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
            p[13] = rows;
            let reference = capture(
                &mut gpu,
                "float_project",
                (64 * rows, 256),
                (arena, gate),
                &p,
                out,
            )?;
            check_rows(&reference, rows, 512, 512);
            let actual = capture(
                &mut gpu,
                "amd_router_project",
                (128 * rows.div_ceil(4), 128),
                (arena, gate),
                &p,
                out,
            )?;
            exact(&reference, &actual, &format!("FP32 gate K={k} rows={rows}"));
            let actual = capture(
                &mut gpu,
                "amd_router_wide",
                (32 * rows.div_ceil(32) + 2, 256),
                (arena, gate),
                &p,
                out,
            )?;
            exact(&reference, &actual, &format!("wide gate K={k} rows={rows}"));
        }
    }

    let mut logits = floats(max * 512, 7, 2.1e-9);
    for (i, b) in logits.chunks_exact_mut(4).take(5 * 512).enumerate() {
        let expert = i % 512;
        let value: f32 = match i / 512 {
            0 => 0.,
            1 if expert % 32 == 31 => 5.,
            2 if expert >= 503 => 5.,
            3 => -1000.,
            4 if expert.is_multiple_of(2) => -0.,
            4 => 0.,
            _ => -1.,
        };
        b.copy_from_slice(&value.to_le_bytes());
    }
    let mut p = [0; 32];
    p[0] = GUARD;
    p[1] = p[0] + max * 512;
    p[2] = p[1] + 512 + GUARD;
    p[3] = p[2] + max * 10 + GUARD;
    let out = (p[2], max * 20 + GUARD);
    let arena = gpu.alloc((out.0 + out.1 + GUARD) as usize * 4)?;
    let dummy = gpu.alloc(4)?;
    gpu.write(arena, p[0] as usize * 4, &logits)?;
    for bias in [false, true] {
        let offsets = if bias {
            floats(512, 29, 2.0e-10)
        } else {
            vec![0; 512 * 4]
        };
        gpu.write(arena, p[1] as usize * 4, &offsets)?;
        for flash in [0, 1] {
            p[4] = flash;
            let reference = capture(&mut gpu, "route", (max, 256), (arena, dummy), &p, out)?;
            let actual = capture(&mut gpu, "amd_route", (max, 32), (arena, dummy), &p, out)?;
            exact(
                &reference,
                &actual,
                &format!("top-k bias={bias} flash={flash}"),
            );
            let words = |i: u32| {
                let start = i as usize * 4;
                u32::from_le_bytes(actual[start..start + 4].try_into().unwrap())
            };
            for i in 0..GUARD {
                assert_eq!(words(GUARD + max * 10 + i), u32::MAX);
            }
            for row in 0..max {
                let ids = (0..10)
                    .map(|j| words(GUARD + row * 10 + j))
                    .collect::<Vec<_>>();
                assert!(ids[9] < 512 && ids.windows(2).all(|w| w[0] < w[1]));
                for j in 0..10 {
                    let probability = f32::from_bits(words(2 * GUARD + max * 10 + row * 10 + j));
                    assert!(probability.is_finite() && probability >= 0.);
                }
                if !bias {
                    match row {
                        0 | 3 | 4 => assert_eq!(ids, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
                        1 => assert_eq!(ids, [31, 63, 95, 127, 159, 191, 223, 255, 287, 319]),
                        2 => assert_eq!(ids, [0, 503, 504, 505, 506, 507, 508, 509, 510, 511]),
                        _ => (),
                    }
                }
            }
        }
    }
    gpu.finish()
}

// BF16 values next to those of `floats`, as binary32 and as halves.
fn short_floats(n: u32, seed: u32, scale: f32) -> (Vec<u8>, Vec<u8>) {
    let mut wide = floats(n, seed, scale);
    wide.as_chunks_mut::<4>().0.iter_mut().for_each(|v| {
        v[0] = 0;
        v[1] = 0;
    });
    let short = wide
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|v| [v[2], v[3]])
        .collect();
    (wide, short)
}

#[test]
#[ignore = "requires an idle gfx1201 GPU with the HIP test image"]
fn gfx1201_bf16_products() -> Result<()> {
    let mut gpu = device()?;
    let max = 65u32;
    for (k, n) in [(3072u32, 96u32), (3072, 20), (5632, 160), (3072, 512)] {
        let (_, short) = short_floats(n * k, 17, 6.3e-12);
        let gate = gpu.alloc_weight(short.len())?;
        gpu.write(gate, 0, &short)?;
        let mut p = [0; 32];
        let ld = n + 40;
        p[0] = GUARD;
        p[1] = p[0] + max * k + GUARD;
        p[4..8].copy_from_slice(&[k, n, ld, 30]);
        p[11] = 1;
        let out = (p[1], (max + 4) * ld);
        let arena = gpu.alloc((out.0 + out.1 + GUARD) as usize * 4)?;
        gpu.write(arena, p[0] as usize * 4, &floats(max * k, 123, 4.4e-10))?;
        for rows in [1, 3, 4, 5, 16, 17, 31, 32, 33, 64, 65] {
            p[13] = rows;
            let grid = (n.div_ceil(8) * rows, 256);
            let buffers = (arena, gate);
            let reference = capture(&mut gpu, "float_project", grid, buffers, &p, out)?;
            check_rows(&reference, rows, n, ld);
            let grid = (n / 4 * rows.div_ceil(4) + 1, 128);
            let actual = capture(&mut gpu, "amd_float_rows", grid, buffers, &p, out)?;
            exact(&reference, &actual, &format!("BF16 {k}x{n} rows={rows}"));
            if n.is_multiple_of(16) {
                let grid = (n / 16 * rows.div_ceil(32) + 2, 256);
                let actual = capture(&mut gpu, "amd_float_wide", grid, buffers, &p, out)?;
                exact(&reference, &actual, &format!("wide {k}x{n} rows={rows}"));
            }
        }
    }
    gpu.finish()
}

#[test]
#[ignore = "requires an idle gfx1201 GPU with the HIP test image"]
fn gfx1201_gate_choice() -> Result<()> {
    let mut gpu = device()?;
    let max = 130u32;
    for k in [3072u32, 5632] {
        let (wide, mut short) = short_floats(512 * k, 17, 6.3e-12);
        let size = 2 * k as usize;
        // Equal columns tie in every row. The lower ID has to win.
        for (from, to) in [(3usize, 400usize), (77, 78), (500, 1)] {
            short.copy_within(from * size..(from + 1) * size, to * size);
        }
        drop(wide);
        // Row 6 is the worst case of expert 9: every rounding loss has the
        // sign of its weight. The first launch gives 0, the sum is about 1.5.
        let odd = |j: usize| j % 3 == 1 || j % 6 == 5;
        for (j, v) in short[9 * size..10 * size]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            let m: f32 = if odd(j) { -0.1875 } else { 0.1875 };
            v.copy_from_slice(&m.to_le_bytes()[2..]);
        }
        let short = crate::stage::router_weights(&short, k as usize);
        let gate = gpu.alloc_weight(short.len())?;
        gpu.write(gate, 0, &short)?;
        let (input, bias) = (GUARD, GUARD + max * k + GUARD);
        let logits = bias + 512 + GUARD;
        let ids = logits + max * 512 + GUARD;
        let probs = ids + max * 10 + GUARD;
        let out = (ids, max * 20 + GUARD);
        let arena = gpu.alloc((probs + max * 10 + GUARD) as usize * 4)?;
        let mut x = floats(max * k, 123, 4.4e-10);
        // All sums are zero, then all are far below and far above zero.
        x[..size * 2].fill(0);
        for (i, v) in x[size * 2..size * 6]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            let y = f32::from_le_bytes(*v) * if i < k as usize { 1e-20 } else { 1e6 };
            *v = y.to_le_bytes();
        }
        for (j, v) in x[size * 12..size * 14]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            let y: f32 = if odd(j) { 1. - 0.0017 } else { 1.0035 };
            *v = y.to_le_bytes();
        }
        gpu.write(arena, input as usize * 4, &x)?;
        for with_bias in [false, true] {
            let offsets = if with_bias {
                floats(512, 29, 2.0e-10)
            } else {
                vec![0; 2048]
            };
            gpu.write(arena, bias as usize * 4, &offsets)?;
            for flash in [0, 1] {
                for rows in [1, 4, 63, 64, 65, max] {
                    let mut p = [0; 32];
                    (p[0], p[1]) = (input, logits);
                    p[4..8].copy_from_slice(&[k, 512, 512, 30]);
                    (p[11], p[13]) = (1, rows);
                    let buffers = (arena, gate);
                    gpu.launch("float_project", rows * 64, 256, arena, gate, &p)?;
                    let mut q = [0; 32];
                    q[..5].copy_from_slice(&[logits, bias, ids, probs, flash]);
                    let reference = capture(&mut gpu, "route", (rows, 256), buffers, &q, out)?;
                    let clear = vec![0xff; max as usize * 2048];
                    gpu.write(arena, logits as usize * 4, &clear)?;
                    p[2] = ids;
                    let grid = (rows.div_ceil(64) * 8 + 1, 256);
                    let mut actual = capture(&mut gpu, "amd_gate_near", grid, buffers, &p, out)?;
                    // Without these two sums every expert would be computed.
                    for row in 0..rows as usize {
                        let at = (GUARD as usize + row * 10) * 4;
                        for v in actual[at..at + 8].as_chunks::<4>().0 {
                            assert!(f32::from_le_bytes(*v).is_finite(), "no bound in row {row}");
                        }
                    }
                    let mut q = [0; 32];
                    q[..7].copy_from_slice(&[input, logits, ids, probs, k, bias, flash]);
                    gpu.launch("amd_gate_pick", rows, 128, arena, gate, &q)?;
                    gpu.read_output(arena, (ids - GUARD) as usize * 4, &mut actual)?;
                    let what = format!("K={k} bias={with_bias} flash={flash} rows={rows}");
                    exact(&reference, &actual, &what);
                }
            }
        }
    }
    gpu.finish()
}

#[test]
#[ignore = "timing on an idle gfx1201 HIP GPU"]
fn gfx1201_gate_timing() -> Result<()> {
    let mut gpu = device()?;
    let (k, max) = (3072u32, 2048u32);
    let (wide, short) = short_floats(512 * k, 17, 6.3e-12);
    let short = crate::stage::router_weights(&short, k as usize);
    let old = gpu.alloc_weight(wide.len())?;
    gpu.write(old, 0, &wide)?;
    let new = gpu.alloc_weight(short.len())?;
    gpu.write(new, 0, &short)?;
    let logits = max * k;
    let (bias, ids) = (logits + max * 512, logits + max * 512 + 512);
    let probs = ids + max * 10;
    let arena = gpu.alloc((probs + max * 10) as usize * 4)?;
    gpu.write(arena, 0, &floats(max * k, 42, 4.1e-10))?;
    gpu.write(arena, bias as usize * 4, &floats(512, 29, 2.0e-10))?;
    let gate = |rows: u32, kind: u32, n: u32| {
        let mut p = [0; 32];
        p[1] = logits;
        p[2] = ids;
        p[4..8].copy_from_slice(&[k, n, n, kind]);
        (p[11], p[13]) = (1, rows);
        p
    };
    let mut choice = [0; 32];
    choice[..4].copy_from_slice(&[logits, bias, ids, probs]);
    let mut pick = [0; 32];
    pick[..6].copy_from_slice(&[0, logits, ids, probs, k, bias]);
    let full = super::r9700::unfilled;
    let quick = std::env::var_os("MOENET_TEST_QUICK").is_some();
    let sizes = [1u32, 4, 5, 16, 32, 64, 128, 256, 512, 1024, 2048];
    let (sizes, trials, repeats) = if quick {
        (&sizes[2..6], 2, 1)
    } else {
        (&sizes[..], 9, 16)
    };
    for &rows in sizes {
        let (few, many) = (rows.div_ceil(4), rows.div_ceil(32));
        let product = if rows > 32 {
            ("amd_router_wide", full(many * 32), 256)
        } else {
            ("amd_router_project", few * 128, 128)
        };
        type Call = (&'static str, u32, u32, u32, [u32; 32]);
        let mut cases: Vec<(&str, Vec<Call>)> = vec![
            (
                "router now",
                vec![
                    (product.0, product.1, product.2, old, gate(rows, 0, 512)),
                    ("amd_route", rows, 32, old, choice),
                ],
            ),
            (
                "router new",
                vec![
                    (
                        "amd_gate_near",
                        full(rows.div_ceil(64) * 8),
                        256,
                        new,
                        gate(rows, 30, 512),
                    ),
                    ("amd_gate_pick", rows, 128, new, pick),
                ],
            ),
            (
                "96 now",
                vec![("float_project", rows * 12, 256, new, gate(rows, 30, 96))],
            ),
            (
                "96 rows",
                vec![("amd_float_rows", few * 24, 128, new, gate(rows, 30, 96))],
            ),
            (
                "96 wide",
                vec![(
                    "amd_float_wide",
                    full(many * 6),
                    256,
                    new,
                    gate(rows, 30, 96),
                )],
            ),
        ];
        for i in 0..2 {
            let one = cases[1].1[i];
            cases.push((one.0, vec![one]));
        }
        let mut us = vec![vec![]; cases.len()];
        for trial in 0..trials {
            for which in 0..cases.len() {
                let i = (trial + which) % cases.len();
                // The choice alone starts from sums that are there.
                for (name, groups, threads, weights, p) in &cases[1].1 {
                    gpu.launch(name, *groups, *threads, arena, *weights, p)?;
                }
                gpu.finish()?;
                let start = std::time::Instant::now();
                for _ in 0..repeats {
                    for (name, groups, threads, weights, p) in &cases[i].1 {
                        gpu.launch(name, *groups, *threads, arena, *weights, p)?;
                    }
                }
                gpu.finish()?;
                if trial > 0 {
                    us[i].push(start.elapsed().as_secs_f64() * 1e6 / f64::from(repeats));
                }
            }
        }
        for (case, mut us) in cases.iter().zip(us) {
            us.sort_by(f64::total_cmp);
            eprintln!(
                "gate,{},rows,{rows},us,{:.1},{:.1}",
                case.0,
                us[0],
                us[us.len() / 2]
            );
        }
    }
    gpu.finish()
}

#[test]
#[ignore = "requires an idle gfx1201 HIP GPU"]
fn gfx1201_mx_expert_layout() -> Result<()> {
    let mut gpu = device()?;
    // Partial jobs, odd group starts, and an odd number of 8-row records
    // per expert. Slot zero and the final row are never padding.
    let (n, k, experts, rows) = (48u32, 768u32, 10u32, 33u32);
    let jobs = rows * 10;
    let blocks = k / 32;
    let mut raw = vec![0u8; (n * experts * blocks * 17) as usize];
    for (i, b) in raw.chunks_exact_mut(17).enumerate() {
        b[0] = 118 + (i % 9) as u8;
        for (j, c) in b[1..].iter_mut().enumerate() {
            *c = (17 * i + 129 * j + i * j) as u8;
        }
    }
    let original = gpu.alloc_weight(raw.len())?;
    gpu.write(original, 0, &raw)?;
    let packed = gpu.alloc(raw.len())?;
    let staging = gpu.alloc(raw.len() + 64)?;
    gpu.write(staging, 64, &raw)?;
    let panels = (raw.len() / 272) as u32;
    let mut params = [0; 32];
    params[..6].copy_from_slice(&[panels, blocks, 0, 39, 16, 16]);
    gpu.launch("amd_pack_mx", panels / 8, 256, packed, staging, &params)?;
    let mut actual = vec![0; raw.len()];
    gpu.read_output(packed, 0, &mut actual)?;
    for (tile, bytes) in actual.chunks_exact(272).enumerate() {
        let b = blocks as usize;
        for col in 0..16 {
            let src = ((tile / b * 16 + col) * b + tile % b) * 17;
            assert_eq!(bytes[256 + col], raw[src]);
            for j in 0..16 {
                assert_eq!(bytes[(j / 8) * 128 + col * 8 + j % 8], raw[src + 1 + j]);
            }
        }
    }
    let (hist, _, records) = crate::matrix_bounds::grouped_layout(jobs).unwrap();
    let mut p = [0; 32];
    p[2] = jobs * k;
    p[3] = p[2] + jobs * blocks * 8;
    p[4..8].copy_from_slice(&[k, n, n, 39]);
    p[9] = p[3] + jobs * blocks;
    p[11] = experts;
    p[13] = jobs;
    p[14] = p[9] + jobs;
    p[16] = p[14] + records;
    p[17] = p[16] + hist;
    p[18] = records / 10;
    p[1] = p[17] + 1024 + GUARD;
    let arena = gpu.alloc(((p[1] + jobs * n + GUARD) * 4) as usize)?;
    let ids: Vec<_> = (0..jobs)
        .flat_map(|i| if i % 13 == 5 { u32::MAX } else { i % experts }.to_le_bytes())
        .collect();
    gpu.write(arena, (p[9] * 4) as usize, &ids)?;
    gpu.write(arena, 0, &floats(jobs * k, 23, 4.1e-10))?;
    let mut pack = [0; 32];
    pack[..4].copy_from_slice(&[0, p[2], p[3], jobs * blocks]);
    gpu.launch("pack_codes", jobs * blocks / 8, 256, arena, original, &pack)?;
    for (name, groups) in [
        ("group_histogram", hist / 256),
        ("group_prefix", 1),
        ("group_scatter", jobs.div_ceil(256)),
    ] {
        gpu.launch(name, groups, 256, arena, original, &p)?;
    }
    let out = (p[1], jobs * n);
    for mode in [1, 2] {
        p[8] = mode;
        p[12] = u32::from(mode == 1);
        let reference = capture(
            &mut gpu,
            "quant_project",
            (jobs, 256),
            (arena, original),
            &p,
            out,
        )?;
        for live in [8, 16] {
            p[16] = 1;
            p[19] = if live == 16 { 16 } else { 0 };
            let got = capture(
                &mut gpu,
                "matrix_project",
                (records / 10, 128),
                (arena, packed),
                &p,
                out,
            )?;
            exact(&reference, &got, "MXFP4 expert projection");
        }
    }
    Ok(())
}

// Times of the old and the wide products at Nano's shapes. Generated
// weights and inputs; every launch is repeated without a wait between.
#[test]
#[ignore = "timing on an idle gfx1201 GPU with the HIP test image"]
fn gfx1201_wide_products_timing() -> Result<()> {
    let mut gpu = device()?;
    for (k, n) in [
        (3072u32, 18528u32),
        (1536, 3072),
        (4096, 3072),
        (3072, 9216),
        (3072, 4096),
    ] {
        let size = n * (k / 32) * 34;
        let mut raw = floats(size / 4, 77, 1.);
        // Scales of a normal size: the upper byte of each pair of bytes.
        for b in raw.chunks_exact_mut(2) {
            b[1] = 0x1c | b[1] & 3;
        }
        let w = gpu.alloc_weight(raw.len())?;
        gpu.write(w, 0, &raw)?;
        let arena = gpu.alloc((1024 * (k + n + k / 4 + k / 32)) as usize * 4)?;
        let mut p = [0; 32];
        p[2] = 1024 * (k + n);
        p[3] = p[2] + 1024 * (k / 4);
        p[1] = 1024 * k;
        p[4..8].copy_from_slice(&[k, n, n, 8]);
        p[11] = 1;
        gpu.write(arena, 0, &floats(1024 * k, 42, 4.1e-10))?;
        for rows in [1024u32, 512, 256, 128, 64, 33, 32, 16, 4] {
            p[13] = rows;
            p[19] = if rows > 16 { 32 } else { 16 };
            let blocks = rows * (k / 32);
            gpu.launch("pack_codes", blocks.div_ceil(8), 256, arena, w, &{
                let mut q = [0; 32];
                q[1] = p[2];
                q[2] = p[3];
                q[3] = blocks;
                q
            })?;
            let old = crate::matrix_bounds::packed_grid(n, rows, rows > 16).unwrap();
            let wide = super::r9700::unfilled(crate::matrix_bounds::wide_grid(n, rows).unwrap());
            time(
                &mut gpu,
                &format!("dense {k}x{n}"),
                rows,
                arena,
                w,
                &p,
                [
                    ("amd_dense", old, 128),
                    (
                        if rows > 16 {
                            "amd_dense"
                        } else {
                            "amd_dense_ahead"
                        },
                        old,
                        128,
                    ),
                    ("amd_dense_wide", wide, 256),
                ],
            )?;
        }
    }
    let k = 3072;
    let gate = gpu.alloc_weight(512 * k as usize * 4)?;
    gpu.write(gate, 0, &floats(512 * k, 17, 6.3e-12))?;
    let arena = gpu.alloc(1024 * (k + 512) as usize * 4)?;
    gpu.write(arena, 0, &floats(1024 * k, 42, 4.1e-10))?;
    let mut p = [0; 32];
    p[1] = 1024 * k;
    p[4..7].copy_from_slice(&[k, 512, 512]);
    p[11] = 1;
    for rows in [1024u32, 512, 256, 128, 64, 33, 32, 16, 4] {
        p[13] = rows;
        let wide = super::r9700::unfilled(rows.div_ceil(32) * 32);
        time(
            &mut gpu,
            "router",
            rows,
            arena,
            gate,
            &p,
            [
                ("amd_router_project", rows.div_ceil(4) * 128, 128),
                ("amd_router_project", rows.div_ceil(4) * 128, 128),
                ("amd_router_wide", wide, 256),
            ],
        )?;
    }
    gpu.finish()
}

fn time(
    gpu: &mut Gpu,
    label: &str,
    rows: u32,
    arena: u32,
    weights: u32,
    p: &[u32; 32],
    kernels: [(&str, u32, u32); 3],
) -> Result<()> {
    let mut us = [[0f64; 7]; 3];
    for trial in 0..8 {
        for which in 0..3 {
            let i = (trial + which) % 3;
            let (name, groups, threads) = kernels[i];
            let start = std::time::Instant::now();
            for _ in 0..8 {
                gpu.launch(name, groups, threads, arena, weights, p)?;
            }
            gpu.finish()?;
            if trial > 0 {
                us[i][trial - 1] = start.elapsed().as_secs_f64() * 125_000.;
            }
        }
    }
    us.iter_mut().for_each(|t| t.sort_by(f64::total_cmp));
    eprintln!(
        "{label} rows {rows} us now {:.1} again or ahead {:.1} wide {:.1}",
        us[0][3], us[1][3], us[2][3]
    );
    Ok(())
}

#[test]
#[ignore = "requires an idle gfx1201 HIP GPU"]
fn gfx1201_expert_pack() -> Result<()> {
    let mut gpu = device()?;
    for (k, n) in [(768u32, 64u32), (1536, 128), (768, 2048), (768, 4096)] {
        // Directly generate ten packed MXFP4 experts. Vary the scales
        // independently across each panel's sixteen columns.
        let mut panels = vec![0u8; (10 * n / 16 * (k / 32) * 272) as usize];
        for (i, panel) in panels.chunks_exact_mut(272).enumerate() {
            for (j, b) in panel[..256].iter_mut().enumerate() {
                *b = (17 * i + 129 * j + i * j) as u8;
            }
            for (j, b) in panel[256..].iter_mut().enumerate() {
                // Also the smallest scales, which are not normal floats.
                *b = match (i * 5 + j) % 41 {
                    small @ 0..=2 => small as u8,
                    _ => 116 + ((i + j * 7) % 10) as u8,
                };
            }
        }
        let weights = gpu.alloc(panels.len())?;
        gpu.write(weights, 0, &panels)?;
        let mut anchor = None;
        for rows in (1..=17).chain([31, 32, 33, 63, 64, 65, 100, 130]) {
            if n > 128 && !matches!(rows, 1 | 4 | 16 | 17 | 100) {
                continue;
            }
            let first = expert_pack_case(&mut gpu, weights, k, n, rows)?;
            exact(
                anchor.get_or_insert_with(|| first.clone()),
                &first,
                "first expert row changed with batch composition",
            );
        }
    }
    gpu.finish()
}

fn expert_pack_case(gpu: &mut Gpu, weights: u32, k: u32, n: u32, rows: u32) -> Result<Vec<u8>> {
    let jobs = rows * 10;
    // One input per job also serves mode 2, which indexes by job.
    let inputs = jobs;
    let blocks = inputs * (k / 32);
    let (hist, meta, records) = crate::matrix_bounds::grouped_layout(jobs).unwrap();
    let mut p = [0; 32];
    p[2] = inputs * k;
    p[3] = p[2] + blocks * 8;
    p[4..9].copy_from_slice(&[k, n, n, 39, 1]);
    p[9] = p[3] + blocks;
    p[10..14].copy_from_slice(&[2, 12, 1, jobs]);
    p[14] = p[9] + jobs;
    p[16] = p[14] + records;
    p[17] = p[16] + hist;
    p[18] = records / 10;
    p[1] = p[16] + meta + GUARD;
    p[20] = p[1] + jobs * n + 2 * GUARD;
    p[22] = jobs * n / 32;
    p[21] = p[20] + p[22] * 8 + GUARD;
    let end = p[21] + p[22];
    let arena = gpu.alloc((end + GUARD) as usize * 4)?;
    let buffers = (arena, weights);
    // Both excluded experts and sentinel slots must remain unwritten.
    // Expert 2 receives the first job of every row.
    let ids: Vec<_> = (0..jobs)
        .map(|i| match i % 10 {
            5 if i % 3 == 2 => u32::MAX,
            7 if (i / 10) % 5 == 0 => 1,
            slot => slot + 2,
        })
        .collect();
    let bytes: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    gpu.write(arena, (p[9] * 4) as usize, &bytes)?;
    let mut x = floats(inputs * k, 23 + rows, 4.1e-10);
    x[..k as usize * 4].copy_from_slice(&floats(k, 23, 4.1e-10));
    if rows > 1 {
        x[k as usize * 4..k as usize * 8].fill(0);
    }
    gpu.write(arena, 0, &x)?;
    let mut pack = [0; 32];
    pack[..4].copy_from_slice(&[0, p[2], p[3], blocks]);
    gpu.launch("pack_codes", blocks / 8, 256, arena, weights, &pack)?;
    if rows <= 16 {
        gpu.launch("matrix_group", 1, 256, arena, weights, &p)?;
    } else {
        gpu.launch("group_histogram", hist / 256, 256, arena, weights, &p)?;
        gpu.launch("group_prefix", 1, 256, arena, weights, &p)?;
        gpu.launch("group_scatter", jobs.div_ceil(256), 256, arena, weights, &p)?;
        p[19] = 16;
    }
    p[16] = 1;
    let grid = (p[18] * (n / 64), 128);
    let out = (p[1], jobs * n);
    let label = format!("K={k} N={n} rows={rows}");
    let mut activated = capture(gpu, "matrix_project", grid, buffers, &p, out)?;
    if rows <= 16 {
        let ahead = capture(gpu, "amd_expert_ahead", grid, buffers, &p, out)?;
        exact(&activated, &ahead, &format!("up read-ahead {label}"));
        let mut down = p;
        down[8] = 2;
        down[12] = 0;
        let reference = capture(gpu, "matrix_project", grid, buffers, &down, out)?;
        let ahead = capture(gpu, "amd_expert_ahead", grid, buffers, &down, out)?;
        exact(&reference, &ahead, &format!("down read-ahead {label}"));
    }
    // Standalone packing visits every job. Replace inactive NaN sentinels
    // with zeros for this launch, then restore their expected redzones.
    let guard = GUARD as usize * 4;
    let data = &mut activated[guard..guard + (jobs * n * 4) as usize];
    let active = |id: &u32| (p[10]..p[11]).contains(id);
    for (id, row) in ids.iter().zip(data.chunks_exact_mut(n as usize * 4)) {
        if active(id) {
            assert!(row
                .chunks_exact(4)
                .all(|x| f32::from_le_bytes(x.try_into().unwrap()).is_finite()));
        } else {
            assert!(row.iter().all(|&b| b == 0xff));
            row.fill(0);
        }
    }
    gpu.write(arena, p[1] as usize * 4, data)?;
    pack[..4].copy_from_slice(&[p[1], p[20], p[21], p[22]]);
    let mut expected = capture(
        gpu,
        "pack_codes",
        (p[22].div_ceil(8), 256),
        buffers,
        &pack,
        (p[20], end - p[20]),
    )?;
    let scales = guard + ((p[21] - p[20]) * 4) as usize;
    assert!(expected[scales - guard..scales].iter().all(|&b| b == 0xff));
    let scale_bytes = &expected[scales..scales + p[22] as usize * 4];
    assert!(scale_bytes
        .chunks_exact(4)
        .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()));
    assert!(
        scale_bytes.iter().any(|&b| b != 0),
        "all scales zero {label}"
    );
    for (job, id) in ids.iter().enumerate() {
        if !active(id) {
            for (base, bytes) in [(guard, n as usize), (scales, n as usize / 8)] {
                let start = base + job * bytes;
                expected[start..start + bytes].fill(0xff);
            }
        }
    }
    // Poison the entire float destination too. The fused entry must
    // write only the packed codes and scales, including on a two-tile grid.
    let fused = capture(
        gpu,
        "amd_expert_pack",
        grid,
        buffers,
        &p,
        (p[1], end - p[1]),
    )?;
    let offset = ((p[20] - p[1]) * 4) as usize;
    assert!(fused[..offset].iter().all(|&b| b == 0xff));
    exact(&expected, &fused[offset..], &format!("expert pack {label}"));
    if rows >= 32 && n.is_multiple_of(128) {
        let tiles = jobs / 64 + 512;
        let groups = tiles * (n / 128);
        let mut down = p;
        down[8] = 2;
        down[12] = 0;
        let reference = capture(gpu, "matrix_project", grid, buffers, &down, out)?;
        let mut many = p;
        many[16] = p[17] - hist;
        many[18] = tiles;
        gpu.launch("amd_expert_list", 1, 256, arena, weights, &many)?;
        let all = (p[1], end - p[1]);

        let wide = capture(gpu, "amd_expert_many", (groups, 256), buffers, &many, all)?;
        assert!(wide[..offset].iter().all(|&b| b == 0xff));
        exact(
            &expected,
            &wide[offset..],
            &format!("amd_expert_many {label}"),
        );
        let mut down = many;
        down[8] = 2;
        down[12] = 0;
        down[20..23].fill(0);
        let wide = capture(gpu, "amd_expert_many", (groups, 256), buffers, &down, out)?;
        exact(&reference, &wide, &format!("down amd_expert_many {label}"));
    }
    let codes0 = &fused[offset + guard..offset + guard + 10 * n as usize];
    let scales0 = &fused[offset + scales..offset + scales + 10 * n as usize / 8];
    Ok([codes0, scales0].concat())
}

#[test]
#[ignore = "requires an idle gfx1201 HIP GPU"]
fn gfx1201_expert_sum() -> Result<()> {
    let mut gpu = device()?;
    let dummy = gpu.alloc(4)?;
    for width in [768u32, 1536] {
        // Reserve space for the padded launch on both sides. A missing
        // row check then changes a sentinel without escaping the arena.
        let capacity = 68;
        let products = GUARD;
        let probs = products + capacity * 10 * width;
        let dst = probs + capacity * 10 + GUARD;
        let arena = gpu.alloc(((dst + capacity * width + GUARD) * 4) as usize)?;
        let first = floats(10 * width, 107, 4.1e-10);
        let mut previous = Vec::new();
        for (rows, seed, pad) in [
            (1u32, 1u32, 0),
            (4, 7, 0),
            (4, 37, 3),
            (16, 41, 1),
            (65, 13, 3),
        ] {
            let mut x = floats(rows * 10 * width, seed, 4.1e-10);
            x[..first.len()].copy_from_slice(&first);
            let mut weights = Vec::new();
            for job in 0..rows * 10 {
                let offset = if job < 10 { 0 } else { seed };
                let w = ((job * 19 + offset) % 37 + 1) as f32 / 59.0;
                weights.extend_from_slice(&w.to_le_bytes());
            }
            gpu.write(arena, products as usize * 4, &x)?;
            gpu.write(arena, probs as usize * 4, &weights)?;
            let mut p = [0; 32];
            p[..5].copy_from_slice(&[products, probs, dst, width, rows]);
            let got = capture(
                &mut gpu,
                "expert_sum",
                (rows + pad, 128),
                (arena, dummy),
                &p,
                (dst, capacity * width),
            )?;
            let word = |bytes: &[u8], i: u32| {
                let at = i as usize * 4;
                f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
            };
            let mut expected = vec![0xff; got.len()];
            for row in 0..rows {
                for col in 0..width {
                    let mut v = 0.0f32;
                    for slot in 0..10 {
                        let job = row * 10 + slot;
                        v = word(&weights, job).mul_add(word(&x, job * width + col), v);
                    }
                    let at = ((GUARD + row * width + col) * 4) as usize;
                    expected[at..at + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            exact(
                &expected,
                &got,
                &format!("expert sum width={width} rows={rows} pad={pad}"),
            );
            let row = &got[GUARD as usize * 4..(GUARD + width) as usize * 4];
            if previous.is_empty() {
                previous.extend_from_slice(row);
            } else {
                exact(
                    &previous,
                    row,
                    "expert sum first row changed with neighbors",
                );
            }
        }
    }
    gpu.finish()
}

/// Separates arithmetic from memory: the same number of jobs for few experts
/// (full tiles, weights from the cache) and for all 512.
#[test]
#[ignore = "requires an idle gfx1201 HIP GPU"]
fn gfx1201_expert_many_timing() -> Result<()> {
    // One short pass over every address for the CPU stand-in.
    let quick = std::env::var_os("MOENET_TEST_QUICK").is_some();
    let sizes: &[(u32, u32)] = if quick {
        &[(768, 128), (4096, 768)]
    } else {
        &[(768, 4096), (4096, 768), (768, 2048), (2048, 768)]
    };
    for &(k, n) in sizes {
        let mut gpu = device()?;
        let size = 512 * (n / 16) * (k / 32) * 272;
        let weights = gpu.alloc_weight(size as usize)?;
        let chunk = vec![0x77u8; 1 << 24];
        for at in (0..size as usize).step_by(chunk.len()) {
            gpu.write(weights, at, &chunk[..chunk.len().min(size as usize - at)])?;
        }
        let mut arena = None;
        let widths: &[u32] = if quick { &[64] } else { &[2048, 1024, 512] };
        for &rows in widths {
            let jobs = rows * 10;
            let inputs = if k > 768 && n == 768 { jobs } else { rows };
            let blocks = inputs * (k / 32);
            let (hist, meta, records) = crate::matrix_bounds::grouped_layout(jobs).unwrap();
            let mut p = [0; 32];
            p[3] = blocks * 8;
            p[4..9].copy_from_slice(&[k, n, n, 39, if inputs == rows { 1 } else { 2 }]);
            p[9] = p[3] + blocks;
            p[10..14].copy_from_slice(&[0, 512, u32::from(inputs == rows), jobs]);
            p[14] = p[9] + jobs;
            p[16] = p[14] + records;
            p[17] = p[16] + hist;
            p[18] = records / 10;
            p[1] = p[16] + meta;
            if inputs == rows {
                p[20] = p[1];
                p[22] = jobs * n / 32;
                p[21] = p[20] + p[22] * 8;
            }
            let end = p[1] + jobs * n;
            let arena = match arena {
                Some(arena) => arena,
                None => *arena.insert(gpu.alloc(end as usize * 4)?),
            };
            gpu.write(arena, 0, &vec![1u8; (blocks * 32) as usize])?;
            gpu.write(arena, p[3] as usize * 4, &vec![0x3c; (blocks * 4) as usize])?;
            let counts: &[u32] = if quick {
                &[16, 512]
            } else {
                &[16, 64, 128, 256, 512]
            };
            for &experts in counts {
                let ids: Vec<_> = (0..jobs)
                    .flat_map(|i| ((i * 7 + i / 512) % experts).to_le_bytes())
                    .collect();
                gpu.write(arena, p[9] as usize * 4, &ids)?;
                let mut q = p;
                for (name, groups) in [
                    ("group_histogram", hist / 256),
                    ("group_prefix", 1),
                    ("group_scatter", jobs.div_ceil(256)),
                ] {
                    gpu.launch(name, groups, 256, arena, weights, &q)?;
                }
                q[16] = p[17] - hist;
                let tiles = jobs / 64 + 512;
                q[18] = tiles;
                gpu.launch("amd_expert_list", 1, 256, arena, weights, &q)?;
                gpu.finish()?;

                let mut us = [0f64; 7];
                for trial in 0..8usize {
                    let start = std::time::Instant::now();
                    for _ in 0..if quick { usize::from(trial == 1) } else { 8 } {
                        gpu.launch(
                            "amd_expert_many",
                            tiles * (n / 128),
                            256,
                            arena,
                            weights,
                            &q,
                        )?;
                    }
                    gpu.finish()?;
                    if trial > 0 {
                        us[trial - 1] = start.elapsed().as_secs_f64() * 125_000.;
                    }
                }
                us.sort_by(f64::total_cmp);
                eprintln!(
                    "amd_expert_many {k}x{n} rows {rows} experts {experts} us {:.0}",
                    us[3]
                );
            }
        }
        gpu.finish()?;
    }
    Ok(())
}

// Three small kernels that the block and session tests don't reach. Every
// arena ends with the last word the kernel may touch.
#[test]
#[ignore = "requires an idle gfx1201 HIP GPU"]
fn gfx1201_sampling_and_residual_copies() -> Result<()> {
    let mut gpu = device()?;
    let dummy = gpu.alloc(4)?;
    let words = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

    // Eight rows of 32 IDs and 32 scores, then one picked ID per row. Row 3
    // has no valid candidate, row 5 an infinite best score.
    for (top_k, top_p, draw) in [(32u32, 1f32, 0.999f32), (32, 0.5, 0.), (1, 1., 0.5)] {
        let mut rows = Vec::new();
        for row in 0..8u32 {
            rows.extend((0..32).map(|i| if row == 3 { 262144 } else { 1000 * row + i }));
            rows.extend((0..32).map(|i| {
                let best = if row == 5 { f32::INFINITY } else { 9. };
                (if i == 0 { best } else { 9. - 0.25 * i as f32 }).to_bits()
            }));
        }
        rows.extend([7; 8]);
        let arena = gpu.alloc(rows.len() * 4)?;
        gpu.write(arena, 0, &words(&rows))?;
        let mut p = [0; 32];
        p[1] = 512;
        p[2..5].copy_from_slice(&[top_k, 1f32.to_bits(), top_p.to_bits()]);
        p[5..13].fill(draw.to_bits());
        gpu.launch("df_sample", 8, 256, arena, dummy, &p)?;
        let mut got = [0; 8 * 4];
        gpu.read(arena, 512 * 4, &mut got)?;
        let weight = |i: u32| (-0.25 * i as f64).exp();
        let kept = (1..=top_k)
            .find(|&n| {
                let sum = |n| (0..n).map(weight).sum::<f64>();
                n == top_k || sum(n) >= sum(top_k) * top_p as f64
            })
            .unwrap();
        let mut left = draw as f64 * (0..kept).map(weight).sum::<f64>();
        let pick = (0..kept - 1)
            .find(|&i| {
                left -= weight(i);
                left < 0.
            })
            .unwrap_or(kept - 1);
        let want: Vec<u32> = (0..8)
            .map(|row| {
                if matches!(row, 3 | 5) {
                    262144
                } else {
                    1000 * row + pick
                }
            })
            .collect();
        exact(
            &words(&want),
            &got,
            &format!("df_sample k={top_k} p={top_p}"),
        );
    }

    for count in [1u32, 255, 4096, 4097, 9000] {
        let (from, to) = (GUARD, 2 * GUARD + count);
        let mut all = vec![0x7fc00001; (to + count) as usize];
        for i in 0..count {
            all[(from + i) as usize] = i.wrapping_mul(2654435761);
        }
        let arena = gpu.alloc(all.len() * 4)?;
        gpu.write(arena, 0, &words(&all))?;
        let mut p = [0; 32];
        p[..3].copy_from_slice(&[from, to, count]);
        gpu.launch("resid_move", count.div_ceil(4096), 256, arena, dummy, &p)?;
        all.copy_within(from as usize..(from + count) as usize, to as usize);
        let mut got = vec![0; all.len() * 4];
        gpu.read(arena, 0, &mut got)?;
        exact(&words(&all), &got, &format!("resid_move {count}"));
    }

    // One flag per row: how many lanes saw a value that isn't finite.
    for (stride, rows) in [(4u32, 2u32), (4096 * 3, 5), (1000, 3)] {
        let flags = stride * rows;
        let mut all = vec![1f32.to_bits(); (flags + rows) as usize];
        let bad = (flags - 1) as usize;
        all[bad] = f32::NAN.to_bits();
        let arena = gpu.alloc(all.len() * 4)?;
        gpu.write(arena, 0, &words(&all))?;
        let mut p = [0; 32];
        p[1..3].copy_from_slice(&[flags, stride]);
        gpu.launch("resid_check", rows, 256, arena, dummy, &p)?;
        let mut got = vec![0; rows as usize * 4];
        gpu.read(arena, flags as usize * 4, &mut got)?;
        let mut want = vec![0; rows as usize];
        want[rows as usize - 1] = 1;
        exact(&words(&want), &got, &format!("resid_check {rows}x{stride}"));
    }
    gpu.finish()
}
