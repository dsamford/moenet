//! attn_near and attn_take must pick what attn_find and attn_pick pick.
use super::*;

const TOP: u32 = 2048;

/// Offsets of one arena. The picks come last, so a write past them leaves it.
struct Arena {
    gpu: Device,
    buffers: [u32; 2],
    p: [u32; 32],
}
fn words(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
/// Values in 0..1 from a small deterministic generator.
fn generator(mut state: u64) -> impl FnMut() -> f32 {
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / 16_777_216.0
    }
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
    Ok(gpu)
}
impl Arena {
    fn new(heads: u32, end: u32, rows: u32) -> Result<Self> {
        let mut gpu = open()?;
        let mut p = [0u32; 32];
        p[5] = rows * heads * 128;
        p[21] = p[5] + rows * heads;
        p[22] = p[21] + 128;
        p[8] = (p[22] + 128).next_multiple_of(4);
        p[9] = p[8] + end * 64;
        p[10] = p[9] + rows * end;
        p[15..20].copy_from_slice(&[heads, end - rows, rows, end, TOP]);
        let bytes = (p[10] + rows * TOP) as usize * 4;
        let buffers = [gpu.alloc(bytes)?, gpu.alloc(4)?];
        Ok(Self { gpu, buffers, p })
    }
    fn write(&mut self, word: u32, data: &[u8]) -> Result<()> {
        self.gpu.write(self.buffers[0], word as usize * 4, data)
    }
    fn read(&mut self, word: u32, count: u32) -> Result<Vec<u8>> {
        let mut out = vec![0; count as usize * 4];
        self.gpu
            .read(self.buffers[0], word as usize * 4, &mut out)?;
        Ok(out)
    }
    fn launch(&mut self, name: &str, groups: u32) -> Result<()> {
        self.gpu
            .launch(name, [groups, 1, 1], 256, &self.buffers, &self.p)
    }
    fn near(&mut self, warps: u32) -> Result<()> {
        let [heads, rows, end] = [15, 17, 18].map(|i| self.p[i]);
        self.p[24] = warps;
        let groups = rows.div_ceil(warps * 32 / heads) * end.div_ceil(4096 / warps);
        self.launch("attn_near", groups)
    }
    /// Scores and picks before a run: nothing may be left over.
    fn clear(&mut self) -> Result<()> {
        let n = (self.p[17] * (self.p[18] + TOP)) as usize * 4;
        self.write(self.p[9], &vec![0xff; n])
    }
}

/// Half-precision bits. Only for finite values that fit.
fn half(x: f32) -> u16 {
    let a = x.abs();
    let bits = if a < 2f32.powi(-14) {
        (a * 2f32.powi(24)).round_ties_even() as u32
    } else {
        let e = (a.to_bits() >> 23) - 112;
        let step = 2f32.powi(e as i32 - 25);
        ((a / step).round_ties_even() as u32 - 1024) + (e << 10)
    };
    bits as u16 | if x.is_sign_negative() { 0x8000 } else { 0 }
}

/// Real scores from keys and queries, against the kernels this replaces.
#[test]
#[ignore = "requires an available SM80+ CUDA GPU"]
fn cuda_near_index() -> Result<()> {
    // For the driver stand-in, which needs hours for everything: small sizes,
    // or with "large" the most rows and the most keys apart.
    let quick = std::env::var("MOENET_TEST_QUICK").ok();
    let large = quick.as_deref() == Some("large");
    let mut next = generator(0x9e37_79b9_7f4a_7c15);
    let shapes: &[(u32, u32)] = if large {
        &[(2_060, 256), (131_072, 2), (262_145, 1)]
    } else if quick.is_some() {
        &[(2_050, 9), (4_101, 33), (8_197, 5), (33_001, 2)]
    } else {
        &[
            (2_049, 1),
            (2_050, 9),
            (2_060, 256),
            (4_096, 1),
            (4_101, 33),
            (4_609, 255),
            (8_192, 4),
            (8_197, 5),
            (16_383, 64),
            (32_768, 3),
            (33_001, 100),
            (65_536, 17),
            (131_072, 256),
            (262_145, 7),
        ]
    };
    for heads in [4u32, 8] {
        for &(end, rows) in shapes {
            let mut a = Arena::new(heads, end, rows)?;
            for case in [
                "random",
                "repeated",
                "equal",
                "tiny",
                "mixed sizes",
                "late",
                "large query",
                "small query",
                "zero query",
                "no weight",
            ] {
                if large && case != "random" {
                    continue;
                }
                if end > 40_000 && !matches!(case, "random" | "repeated" | "equal" | "late") {
                    continue;
                }
                let query: Vec<f32> = (0..rows * heads * 128)
                    .map(|i| {
                        let scale = match case {
                            "large query" => 1e30,
                            "small query" => 1e-30,
                            "zero query" if i / (heads * 128) % 2 == 0 => 0.0,
                            "mixed sizes" => (next() * 30.0 - 15.0).exp2(),
                            _ => 1.0,
                        };
                        (next() - 0.45) * scale
                    })
                    .collect();
                let weight: Vec<f32> = (0..rows * heads)
                    .map(|_| if case == "no weight" { 0.0 } else { next() })
                    .collect();
                let mut keys: Vec<u16> = Vec::with_capacity(end as usize * 128);
                for col in 0..end {
                    let from = match case {
                        "repeated" => col % 1_237,
                        "equal" => 0,
                        _ => col,
                    } as usize;
                    if from < col as usize {
                        keys.extend_from_within(from * 128..from * 128 + 128);
                        continue;
                    }
                    let scale = match case {
                        "tiny" => 1e-4,
                        "mixed sizes" => (next() * 20.0 - 14.0).exp2(),
                        "late" if col + 3_000 > end => 3.0,
                        _ => 1.0,
                    };
                    keys.extend((0..128).map(|_| half((next() - 0.5) * scale)));
                }
                // The layer norm bounds the longest key: see take_slack.
                let largest = keys.iter().map(|k| k & 0x7fff).max().unwrap();
                let largest = f32::from_bits(((u32::from(largest) << 13) + (113 << 23)).max(1));
                let mut norm = [0f32; 256];
                norm[..128].fill(largest * 1.001);
                let p = a.p;
                a.write(0, &words(&query))?;
                a.write(p[5], &words(&weight))?;
                a.write(p[21], &words(&norm))?;
                let keys: Vec<u8> = keys.iter().flat_map(|k| k.to_le_bytes()).collect();
                a.write(p[8], &keys)?;
                a.clear()?;
                a.launch("attn_find", rows * end.div_ceil(8))?;
                a.launch("attn_pick", rows)?;
                let scores = a.read(p[9], rows * end)?;
                let picks = a.read(p[10], rows * TOP)?;
                for warps in [1, 2, 4, 8] {
                    a.clear()?;
                    a.near(warps)?;
                    let close = a.read(p[9], rows * end)?;
                    assert!(
                        a.read(p[10], rows * TOP)?.iter().all(|&b| b == 0xff),
                        "attn_near wrote past its scores"
                    );
                    let mut worst = 0f32;
                    for (i, (x, y)) in close
                        .chunks_exact(4)
                        .zip(scores.chunks_exact(4))
                        .enumerate()
                    {
                        let [x, y] = [x, y].map(|b| f32::from_le_bytes(b.try_into().unwrap()));
                        let (row, col) = (i as u32 / end, i as u32 % end);
                        let held = end - rows + row + 1;
                        // Scores outside a row's history stay as they were.
                        if held <= TOP || col >= held {
                            assert!(x.to_bits() == u32::MAX && y.to_bits() == u32::MAX);
                        } else {
                            assert!(x.is_finite(), "{case}: score {row},{col} is {x}");
                            worst = worst.max((x - y).abs() / y.abs().max(f32::MIN_POSITIVE));
                        }
                    }
                    for mode in [0, 1, 2] {
                        if warps != 1 && mode != 0 {
                            continue;
                        }
                        a.write(p[9], &close)?;
                        a.p[23] = mode;
                        a.launch("attn_take", rows)?;
                        let got = a.read(p[10], rows * TOP)?;
                        assert!(
                            got == picks,
                            "{case}, {heads} heads, {end} keys, {rows} rows, {warps} warps, \
                             mode {mode}: other keys"
                        );
                    }
                    if warps == 1 {
                        eprintln!("near,{heads},{end},{rows},{case},relative {worst:.1e},same");
                    }
                }
                assert!(
                    a.read(0, p[5])? == words(&query) && a.read(p[8], end * 64)? == keys,
                    "an input changed"
                );
            }
            a.gpu.finish()?;
        }
    }
    Ok(())
}

/// Planted scores. Many mislead the sample of attn_take or crowd its bounds.
/// The full search is the reference.
#[test]
#[ignore = "requires an available SM80+ CUDA GPU"]
fn cuda_planted_index() -> Result<()> {
    let quick = std::env::var_os("MOENET_TEST_QUICK").is_some();
    let (heads, rows) = (4u32, if quick { 2 } else { 16 });
    let mut next = generator(0x2545_f491_4f6c_dd1d);
    let ends: &[u32] = if quick {
        &[2_064, 16_383]
    } else {
        &[2_064, 4_096, 9_000, 16_383, 32_768, 130_048]
    };
    for &end in ends {
        let mut a = Arena::new(heads, end, rows)?;
        let p = a.p;
        let query: Vec<f32> = (0..p[5]).map(|_| next() - 0.5).collect();
        a.write(0, &words(&query))?;
        a.write(p[5], &words(&vec![1.0; (rows * heads) as usize]))?;
        let keys: Vec<u8> = (0..end * 128)
            .flat_map(|_| half(next() * 0.02 - 0.01).to_le_bytes())
            .collect();
        a.write(p[8], &keys)?;
        // What take_slack finds for each row with a norm of 0.01, within 1%.
        let slack = |row: &[f32]| {
            let heads = row.chunks_exact(128).map(|h| {
                let (mut d, mut x) = (0f32, 0f32);
                for v in h {
                    let ulp = v.abs().max(f32::MIN_POSITIVE).log2().floor().max(-14.0) - 10.0;
                    let ulp = ulp.exp2();
                    d += (v - (v / ulp).round_ties_even() * ulp).powi(2);
                    x += v * v;
                }
                let long = 0.01 * 11.314 * 1.01;
                d.sqrt() * 1.01 * long + x.sqrt() * (long * 3e-5 + 7e-4) + long * 1e-6
            });
            heads.sum::<f32>() * 2.0 / (row.len() as f32).sqrt()
        };
        let slack: Vec<f32> = query
            .chunks_exact(heads as usize * 128)
            .map(slack)
            .collect();
        for case in [
            "random",
            "sample high",
            "sample low",
            "all equal",
            "ties at the cutoff",
            "few levels",
            "zeros",
            "signed zeros",
            "nan some",
            "nan many",
            "nan negative",
            "infinite",
            "negative",
            "rising",
            "falling",
            "late",
            "two values",
            "wide slack",
            "nan slack",
            "upper edge",
            "lower edge",
            "crowded",
        ] {
            if (case.ends_with("edge") || case == "crowded") && end != 16_383 {
                continue;
            }
            let mut norm = [0f32; 256];
            norm[..128].fill(match case {
                "wide slack" => 30.0,
                "nan slack" => f32::NAN,
                _ => 0.01,
            });
            a.write(p[21], &words(&norm))?;
            let mut scores = Vec::with_capacity((rows * end) as usize);
            for row in 0..rows {
                let held = end - rows + row + 1;
                // Where attn_take draws its sample, in rising order.
                let (step, rest) = (held / 8192, held % 8192);
                let mut drawn = (0..if step == 0 { 0 } else { 8192 })
                    .map(|n| n * step + n / 256 * rest / 32 + n % 256 * rest / 8192);
                let mut coming = drawn.next();
                let (mut inside, mut others) = (0, 0);
                let high = f32::from_bits(1f32.to_bits() | 255);
                let s = slack[row as usize];
                for col in 0..end {
                    let u = next();
                    let sampled = coming == Some(col);
                    if sampled {
                        coming = drawn.next();
                    }
                    let n = if sampled { &mut inside } else { &mut others };
                    *n += 1;
                    scores.push(match case {
                        "sample high" if sampled => 10.0 + u,
                        "sample low" if !sampled => 10.0 + u,
                        "all equal" => 1.0,
                        "ties at the cutoff" => match col % 97 {
                            0..=1 => 2.0 + u,
                            2..=8 => 1.0,
                            _ => u * 0.5,
                        },
                        "few levels" => (u * 40.0).floor(),
                        "zeros" if u <= 0.99 => 0.0,
                        "signed zeros" => f32::from_bits(u32::from(u > 0.5) << 31),
                        "nan some" if col % 501 == 3 => f32::NAN,
                        "nan many" if u > 0.5 => f32::NAN,
                        "nan negative" if col % 301 == 7 => -f32::NAN,
                        "infinite" if col % 211 == 1 => f32::INFINITY,
                        "infinite" if u < 0.1 => f32::NEG_INFINITY,
                        "negative" => -u,
                        "rising" => col as f32 + u,
                        "falling" => (end - col) as f32 + u,
                        "late" if col + 2_500 > held => 5.0 + u,
                        "two values" => f32::from(u8::from(col % 64 == 0)) + 1.0,
                        // Both bounds of the sample take one value. The cutoff
                        // lies outside, by less than the slack they allow.
                        "upper edge" => match (sampled, *n) {
                            (true, 0..=1200) => high,
                            (false, 0..=1900) => high + s * (2.1 + 0.4 * u),
                            (false, 1901..=2200) => high + s * (1.5 + 0.4 * u),
                            _ => u * 0.5,
                        },
                        "lower edge" => match (sampled, *n) {
                            (true, 0..=1200) => 1.0,
                            (false, 0..=400) => 2.0 + u,
                            (false, 401..=1000) => 1.0 - s * (1.4 + 0.4 * u),
                            (false, 1001..=1300) => 1.0 - s * (2.1 + 0.3 * u),
                            _ => u * 0.5,
                        },
                        // Far more between the bounds than there is room for.
                        "crowded" => match (sampled, *n) {
                            (true, _) => u,
                            (false, 0..=6000) => 0.862 + 0.026 * u,
                            _ => u * 0.5,
                        },
                        _ => u,
                    });
                }
            }
            let scores = words(&scores);
            let mut reference = None;
            for mode in [1, 2, 0] {
                a.p[23] = mode;
                a.clear()?;
                a.write(p[9], &scores)?;
                a.launch("attn_take", rows)?;
                let picks = a.read(p[10], rows * TOP)?;
                let sorted = picks
                    .chunks_exact(TOP as usize * 4)
                    .enumerate()
                    .all(|(r, row)| {
                        let ids = row
                            .chunks_exact(4)
                            .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
                        let held = end - rows + r as u32 + 1;
                        ids.clone().zip(ids.skip(1)).all(|(x, y)| x < y && y < held)
                    });
                assert!(sorted, "{case} at {end}, mode {mode}: invalid picks");
                let same = *reference.get_or_insert_with(|| picks.clone()) == picks;
                eprintln!(
                    "planted,{end},{case},{mode},{}",
                    if same { "same" } else { "DIFFERENT" }
                );
                assert!(
                    same || std::env::var_os("MOENET_TEST_KEEP_GOING").is_some(),
                    "{case} at {end}, mode {mode}: other keys"
                );
            }
        }
        a.gpu.finish()?;
    }
    Ok(())
}

/// Milliseconds of both ways, back to back.
#[test]
#[ignore = "requires an idle SM80+ CUDA GPU"]
fn cuda_index_times() -> Result<()> {
    let mut next = generator(7);
    for end in [4_096u32, 8_192, 16_384, 32_768, 65_536, 131_072] {
        for rows in [1u32, 4, 8, 16, 64, 256] {
            let mut a = Arena::new(4, end, rows)?;
            let p = a.p;
            let query: Vec<f32> = (0..p[5]).map(|_| next() - 0.45).collect();
            a.write(0, &words(&query))?;
            a.write(p[5], &words(&vec![1.0; rows as usize * 4]))?;
            let keys: Vec<u8> = (0..end * 128)
                .flat_map(|_| half(next() * 2.0 - 1.0).to_le_bytes())
                .collect();
            a.write(p[8], &keys)?;
            let mut norm = [0f32; 256];
            norm[..128].fill(1.0);
            a.write(p[21], &words(&norm))?;
            let fit = rows.div_ceil(8).next_power_of_two().min(8);
            // Each pair first, so that the selection always finds new scores.
            let mut times = vec![];
            for way in 0..7 {
                let mut best = f64::MAX;
                for _ in 0..8 {
                    let start = std::time::Instant::now();
                    for _ in 0..8 {
                        match way {
                            0 => a.launch("attn_find", rows * end.div_ceil(8))?,
                            1 => a.launch("attn_find_eight", rows.div_ceil(8) * end.div_ceil(8))?,
                            2 => a.launch("attn_pick_radix", rows)?,
                            3..=5 => a.near([fit, fit.max(2) / 2, (fit * 2).min(8)][way - 3])?,
                            _ => {
                                a.near(fit)?;
                                a.launch("attn_take", rows)?;
                            }
                        }
                    }
                    a.gpu.finish()?;
                    best = best.min(start.elapsed().as_secs_f64() * 125.0);
                }
                times.push(format!("{best:.3}"));
            }
            eprintln!(
                "index_ms,{end},{rows},find {},eight {},radix {},near {} (half {}, twice {}),near + take {}",
                times[0], times[1], times[2], times[3], times[4], times[5], times[6]
            );
            a.gpu.finish()?;
        }
    }
    Ok(())
}
