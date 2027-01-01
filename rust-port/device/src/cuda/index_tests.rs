use super::*;

#[test]
fn mixer16_pairs_only_complete_nano_and_flash_grids() {
    use vocab_bounds::mixer16;
    for k in [3072, 5632] {
        for rows in 0..=4097u32 {
            // Each piece rounds to a separate tile. Even a batch with
            // an even group count can contain a partial 16-row tail.
            let rank = 74; // Nano attention (64 + 4 + 4 + 2).
            let groups = rank * rows.div_ceil(8);
            let paired = rows != 0 && rows.is_multiple_of(16);
            assert_eq!(
                mixer16(rows, k, groups),
                paired.then_some(rank * (rows / 16))
            );
        }
    }
    for k in [0, 768, 3040, 3104, 4096, 5600, 5664, u32::MAX] {
        assert_eq!(mixer16(16, k, 2), None);
    }
    for groups in [0, 1, 3, 12_582_914, u32::MAX] {
        assert_eq!(mixer16(16, 3072, groups), None);
    }
}

#[test]
fn mixer16_activation_indices_match_the_two_original_batches() {
    for blocks in [96usize, 176] {
        for batch in [0usize, 1, 31, 255] {
            for lane in 0..32 {
                let g = lane / 4;
                let part = lane % 4;
                let code = (batch * 16 + g) * blocks * 8 + part;
                let scale = (batch * 16 + part * 2) * blocks;
                for half in 0..2 {
                    let old_batch = batch * 2 + half;
                    for b in 0..blocks {
                        let c = code + b * 8 + half * 64 * blocks;
                        let s = scale + b + half * 8 * blocks;
                        assert_eq!(c, ((old_batch * 8 + g) * blocks + b) * 8 + part);
                        assert_eq!(s, (old_batch * 8 + part * 2) * blocks + b);
                        assert!(c + 4 < (batch + 1) * 16 * blocks * 8);
                        assert!(s + blocks < (batch + 1) * 16 * blocks);
                    }
                }
            }
        }
    }
}

#[test]
fn vocab16_grid_is_exact_and_each_output_has_one_writer() {
    let mut p = [0u32; 16];
    p[4..8].copy_from_slice(&[3072, 262144, 262144, 8]);
    p[11] = 1;
    p[13] = 16;
    for width in [3072, 5632] {
        p[4] = width;
        assert_eq!(vocab_bounds::grid(&p), Some((4096, 128)));
        assert_eq!(vocab_bounds::grid(&p[..15]), None);
        for field in [4, 5, 6, 7, 8, 10, 11, 12, 13] {
            let mut wrong = p;
            wrong[field] += 1;
            assert_eq!(vocab_bounds::grid(&wrong), None);
        }
    }
    let mut seen = vec![0u8; 262144 * 16];
    for warp in 0..16384 {
        for lane in 0..32 {
            for reg in 0..8 {
                let row = reg / 4 * 8 + lane % 4 * 2 + reg % 2;
                let column = warp * 16 + lane / 4 + reg % 4 / 2 * 8;
                seen[row * 262144 + column] += 1;
            }
        }
    }
    assert!(seen.iter().all(|&count| count == 1));
}

fn check_same(got: &[u8], expected: &[u8]) {
    assert_eq!(got.len(), expected.len());
    if let Some(i) = got.iter().zip(expected).position(|(a, b)| a != b) {
        panic!("mismatch at byte {i}: {} vs {}", got[i], expected[i]);
    }
}

#[test]
#[ignore = "requires an available SM80+ CUDA GPU"]
fn cuda_sparse_index() -> Result<()> {
    let ordinal = std::env::var("MOENET_TEST_GPU_0")
        .map_or(Ok(0), |s| s.parse())
        .map_err(|_| "invalid ordinal")?;
    let mut gpu = Device::open(
        ordinal,
        include_bytes!(concat!(env!("OUT_DIR"), "/segment.ptx")),
        include_bytes!(concat!(env!("OUT_DIR"), "/matrix.ptx")),
    )?;
    assert!(gpu.capability().0 >= 8);
    eprintln!("sparse index on {} {:?}", gpu.name(), gpu.capability());
    let buf = gpu.alloc(48 << 20)?;
    let buffers = [buf, gpu.alloc(4)?];
    let mut seed = 17u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    const TOP: u32 = 2048;
    for heads in [4, 8] {
        for (pos, rows) in [(2044, 11), (4085, 11), (8193, 16), (131055, 17)] {
            let end: u32 = pos + rows;
            let mut p = [0u32; 32];
            p[5] = rows * heads * 128;
            p[8] = p[5] + rows * heads;
            p[9] = p[8] + end * 64;
            p[10] = p[9] + rows * end;
            p[15..20].copy_from_slice(&[heads, pos, rows, end, TOP]);
            let mut input = Vec::new();
            for i in 0..p[9] {
                let bits = if i < p[8] {
                    0x3e00_0000 | (random() & 0x80ff_ffff)
                } else {
                    0x3400_3400 | (random() & 0x83ff_83ff)
                };
                input.extend_from_slice(&bits.to_le_bytes());
            }
            let bytes = (rows * (end + TOP) * 4) as usize + 64;
            let poison = vec![0xa5; bytes];
            let mut reference = vec![0; bytes];
            let mut candidate = vec![0; bytes];
            let mut reuse = vec![0; bytes];
            for (find, pick, tiles, output) in [
                ("attn_find", "attn_pick", rows, &mut reference),
                (
                    "attn_find_reuse",
                    "attn_pick_radix",
                    rows.div_ceil(8),
                    &mut reuse,
                ),
                (
                    "attn_find_eight",
                    "attn_pick_radix",
                    rows.div_ceil(8),
                    &mut candidate,
                ),
            ] {
                gpu.write(buf, 0, &input)?;
                gpu.write(buf, input.len(), &poison)?;
                gpu.launch(find, [tiles * end.div_ceil(8), 1, 1], 256, &buffers, &p)?;
                gpu.launch(pick, [rows, 1, 1], 256, &buffers, &p)?;
                gpu.read(buf, input.len(), output)?;
            }
            check_same(&candidate, &reference);
            check_same(&reuse, &reference);
        }
    }
    // Independent stable total-order oracle including signed zero, all-equal
    // ties, and a partial final warp. Read every selected position in order.
    for (held, pattern) in [(1 << 20, 0), ((1 << 20) - 7, 1), (1 << 20, 2)] {
        let mut p = [0u32; 32];
        p[10] = held;
        p[16..20].copy_from_slice(&[held - 1, 1, held, TOP]);
        let scores: Vec<_> = (0..held)
            .map(|_| match pattern {
                0 => 0.0,
                1 => (random() % 257) as f32 - 128.0,
                _ => f32::from_bits(random() & 0x8000_0000),
            })
            .collect();
        let data: Vec<_> = scores.iter().flat_map(|s| s.to_le_bytes()).collect();
        gpu.write(buf, 0, &data)?;
        gpu.launch("attn_pick_radix", [1, 1, 1], 256, &buffers, &p)?;
        let mut output = vec![0u8; TOP as usize * 4];
        gpu.read(buf, data.len(), &mut output)?;
        let mut ids: Vec<u32> = (0..held).collect();
        ids.select_nth_unstable_by(TOP as usize, |&a, &b| {
            scores[b as usize]
                .total_cmp(&scores[a as usize])
                .then(a.cmp(&b))
        });
        ids.truncate(TOP as usize);
        ids.sort_unstable();
        check_same(
            &output,
            &ids.into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        );
    }
    gpu.finish()
}
