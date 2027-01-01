use super::*;

const TOP: u32 = 2048;
const GUARD: u32 = 16;

fn guarded(gpu: &mut Device, buf: u32, at: u32, len: u32) -> Result<Vec<u8>> {
    let mut bytes = vec![0; ((len + 2 * GUARD) * 4) as usize];
    gpu.read(buf, ((at - GUARD) * 4) as usize, &mut bytes)?;
    let n = GUARD as usize * 4;
    assert!(bytes[..n]
        .iter()
        .chain(&bytes[bytes.len() - n..])
        .all(|&b| b == 0xff));
    Ok(bytes[n..bytes.len() - n].to_vec())
}

fn open() -> Result<Device> {
    let ordinal = std::env::var("MOENET_TEST_GPU_0")
        .map_or(Ok(0), |s| s.parse())
        .map_err(|_| "invalid ordinal")?;
    let gpu = Device::open(
        ordinal,
        include_bytes!(concat!(env!("OUT_DIR"), "/segment.ptx")),
        include_bytes!(concat!(env!("OUT_DIR"), "/matrix.ptx")),
    )?;
    assert!(gpu.capability().0 >= 8);
    eprintln!(
        "mixer differential on {} {:?}",
        gpu.name(),
        gpu.capability()
    );
    Ok(gpu)
}

#[test]
fn cuda_experiment_guards() {
    for (text, expected) in [(None, false), (Some("0"), false), (Some("1"), true)] {
        assert_eq!(
            Experiments::flag("test", text.map(std::ffi::OsStr::new), false).unwrap(),
            expected
        );
    }
    for text in ["", "yes", "2", " 1"] {
        assert!(Experiments::flag("test", Some(text.as_ref()), false).is_err());
    }
    for flag in [
        "MOENET_CUDA_ATTENTION",
        "MOENET_CUDA_RECURRENCE",
        "MOENET_CUDA_MIXER16",
    ] {
        assert_eq!(Experiments::flag(flag, None, true), Ok(false));
        for value in ["0", "1"] {
            assert!(Experiments::flag(flag, Some(value.as_ref()), true).is_err());
        }
    }
    for (r, h, v) in [
        (0, 16, 64),
        (257, 32, 65),
        (16, 24, 64),
        (16, 16, 0),
        (16, 32, 2049),
    ] {
        assert_eq!(attention_reuse_bounds::attention_reuse_grid(r, h, v), None);
    }
    for (r, h) in [(0, 24), (4097, 40), (1, 32)] {
        assert_eq!(recurrence_bounds::prepare_grid(r, h), None);
        assert_eq!(recurrence_bounds::recurrence_grid(r, h), None);
    }
}

#[test]
#[ignore = "requires an available SM80+ CUDA GPU"]
fn cuda_ar_recurrence() -> Result<()> {
    let mut gpu = open()?;
    const BYTES: usize = 256 << 20;
    let buf = gpu.alloc(BYTES)?;
    let buffers = [buf, gpu.alloc(4)?];
    for h in [24u32, 40] {
        for (rows, pos, slots) in [
            (1u32, 0, 1),
            (4, 2, 8),
            (16, 65531, 8),
            (17, 65537, 8),
            (128, 128, 1),
            (256, 0, 8),
            (512, 65535, 8),
        ] {
            let cols = rows + 11;
            let mut p = [0; 32];
            let lengths = [
                rows * h * 772,
                cols * h * 704,
                slots * h * 64 * 128,
                rows * h * 704,
                rows * h * 64,
                rows * h * 64,
                h * 704 * 4,
                h,
                h,
                h * 64,
            ];
            let mut words = GUARD;
            for (i, n) in lengths.into_iter().enumerate() {
                p[i] = words;
                words += n + GUARD;
            }
            p[10..16].copy_from_slice(&[h, rows, pos, cols, slots, h * 772]);
            assert!(words as usize * 4 <= BYTES);
            let mut data = vec![0xff; words as usize * 4];
            let mut seed = 17u32;
            for i in [0, 1, 2, 6, 7, 8, 9] {
                for at in p[i]..p[i] + lengths[i] {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let v = if i == 7 {
                        -0.75
                    } else {
                        (seed as i32 as f32) * 2.0e-10
                    };
                    let j = at as usize * 4;
                    data[j..j + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            let mut reference = Vec::new();
            for candidate in [false, true] {
                gpu.write(buf, 0, &data)?;
                let mut launch = |name, n, t| gpu.launch(name, [n, 1, 1], t, &buffers, &p);
                if candidate {
                    launch(
                        "cuda_rnn_conv",
                        recurrence_bounds::prepare_grid(rows, h).unwrap(),
                        128,
                    )?;
                    launch(
                        "cuda_rnn_update",
                        recurrence_bounds::recurrence_grid(rows, h).unwrap(),
                        64,
                    )?;
                } else {
                    launch("rnn_conv", lengths[3].div_ceil(256), 256)?;
                    if rows > 16 {
                        launch("rnn_prepare", rows * h / 2, 256)?;
                    }
                    launch("rnn_update", h * 8, 256)?;
                }
                launch("rnn_norm", rows * h / 8, 256)?;
                for i in 1..=5 {
                    let actual = guarded(&mut gpu, buf, p[i], lengths[i])?;
                    // At <=16 rows the reference normalizes Q/K in registers.
                    if i == 3 && rows <= 16 {
                        continue;
                    }
                    assert!(actual
                        .chunks_exact(4)
                        .all(|v| f32::from_le_bytes(v.try_into().unwrap()).is_finite()));
                    let hash = <sha2::Sha256 as sha2::Digest>::digest(&actual);
                    if candidate {
                        assert_eq!(reference.remove(0), hash, "heads={h} rows={rows} field={i}");
                    } else {
                        reference.push(hash);
                    }
                }
            }
        }
    }
    gpu.finish()
}

#[test]
#[ignore = "requires an available SM80+ CUDA GPU"]
fn cuda_ar_attention() -> Result<()> {
    let mut gpu = open()?;
    const BYTES: usize = 32 << 20;
    let buf = gpu.alloc(BYTES)?;
    let buffers = [buf, gpu.alloc(4)?];
    for heads in [16u32, 32] {
        for (pos, rows) in [
            (0u32, 16u32),
            (47, 16),
            (48, 16),
            (48, 17),
            (2040, 17),
            (4096, 17),
        ] {
            let end = pos + rows;
            let visible = end.min(TOP);
            let chunks = visible.div_ceil(64);
            let units = rows * heads;
            let mut p = [0u32; 32];
            p[6] = units * 256;
            p[7] = p[6] + end * 128;
            p[10] = p[7] + end * 128;
            p[11] = p[10] + rows * TOP + GUARD;
            p[12] = p[11] + units * TOP + GUARD;
            p[13] = p[12] + units * chunks * 256 + GUARD;
            p[14..21].copy_from_slice(&[heads, heads / 4, pos, rows, end, TOP, chunks]);
            let bytes = ((p[13] + units * 256 + GUARD) * 4) as usize;
            assert!(bytes <= BYTES);
            let mut arena = vec![0xff; bytes];
            let mut seed = 17u32;
            for i in 0..p[11] - GUARD {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let bits = if i < p[6] {
                    0x3e00_0000 | (seed & 0x80ff_ffff)
                } else if i < p[10] {
                    0x3400_3400 | (seed & 0x83ff_83ff)
                } else {
                    // Sorted sparse picks span the row's entire causal range.
                    let j = i - p[10];
                    (j % TOP) * (pos + j / TOP) / (TOP - 1)
                };
                let at = (i * 4) as usize;
                arena[at..at + 4].copy_from_slice(&bits.to_le_bytes());
            }
            let (score, value) =
                attention_reuse_bounds::attention_reuse_grid(rows, heads, visible).unwrap();
            let (old_score, old_value, groups) = if rows > 16 {
                ("attn_score_four", "attn_value_four", units / 4)
            } else {
                ("attn_score", "attn_value", units)
            };
            let mut reference = Vec::new();
            for reuse in [false, true] {
                gpu.write(buf, 0, &arena)?;
                let (sn, vn, sg, vg, threads) = if reuse {
                    ("attn_score_reuse", "attn_value_reuse", score, value, 128)
                } else {
                    (
                        old_score,
                        old_value,
                        groups * visible.div_ceil(8),
                        groups * chunks,
                        256,
                    )
                };
                gpu.launch(sn, [sg, 1, 1], threads, &buffers, &p)?;
                let scores = guarded(&mut gpu, buf, p[11], units * TOP)?;
                gpu.launch("attn_softmax", [units, 1, 1], 256, &buffers, &p)?;
                let probs = guarded(&mut gpu, buf, p[11], units * TOP)?;
                gpu.launch(vn, [vg, 1, 1], threads, &buffers, &p)?;
                if !reuse && chunks > 1 {
                    gpu.launch("attn_gather", [units, 1, 1], 256, &buffers, &p)?;
                }
                let output = guarded(&mut gpu, buf, p[13], units * 256)?;
                if reuse {
                    let scratch = guarded(&mut gpu, buf, p[12], units * chunks * 256)?;
                    assert!(scratch.iter().all(|&b| b == 0xff));
                }
                for (name, data) in [("score", scores), ("softmax", probs), ("value", output)] {
                    if reuse {
                        let expected: Vec<u8> = reference.remove(0);
                        if let Some(i) = data.iter().zip(&expected).position(|(a, b)| a != b) {
                            panic!("{name} byte {i} heads={heads} pos={pos} rows={rows}");
                        }
                    } else {
                        for (i, word) in data.chunks_exact(4).enumerate() {
                            let j = i as u32;
                            if name == "value" || j % TOP <= pos + j / TOP / heads {
                                assert!(f32::from_le_bytes(word.try_into().unwrap()).is_finite());
                            } else {
                                assert_eq!(word, [0xff; 4]);
                            }
                        }
                        reference.push(data);
                    }
                }
            }
        }
    }
    gpu.finish()
}
