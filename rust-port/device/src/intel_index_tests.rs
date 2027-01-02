// The index picks of `intel_pick` against `attn_pick` and the host.
use super::*;
use std::time::Instant;

const TOP: u32 = 2048;

fn picks(scores: &[f32]) -> Vec<u32> {
    let mut ids: Vec<u32> = (0..scores.len() as u32).collect();
    let order = |&a: &u32, &b: &u32| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then(a.cmp(&b))
    };
    ids.select_nth_unstable_by(TOP as usize - 1, order);
    ids.truncate(TOP as usize);
    ids.sort_unstable();
    ids
}

#[test]
#[ignore = "requires an Intel GPU with matrix units"]
fn intel_picks_the_same_keys() -> Result<()> {
    let ordinal = std::env::var("MOENET_TEST_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .map_err(|_| "invalid Intel ordinal")?;
    let mut gpu = Gpu::open("intel", ordinal)?;
    let dummy = gpu.alloc(4)?;
    let sizes = [
        (1, 2049),
        (3, 2305),
        (37, 5000),
        (4, 32_775),
        (256, 32_768),
        (2, 131_072),
    ];
    for (rows, held) in sizes {
        // Nothing lies before the scores or behind the picks.
        let (width, end) = (held, rows * held + rows * TOP);
        let arena = gpu.alloc(end as usize * 4)?;
        let mut p = [0u32; 32];
        p[10] = rows * held;
        p[16..20].copy_from_slice(&[held - rows, rows, width, TOP]);
        for kind in 0..4 {
            let mut seed = 977u32 + kind;
            let scores: Vec<f32> = (0..rows * held)
                .map(|i| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    match kind {
                        0 => (seed >> 8) as f32 * 1e-6,
                        // Few values, so the cutoff has many equal scores.
                        1 => [1.0, 0.0, -0.0, 0.5, -1.0][(seed >> 16) as usize % 5],
                        2 => 1.0,
                        // Every finite size and sign, rising with the position.
                        _ => f32::from_bits(((i % held) * 15_000) | (seed & 0x8000_0000)),
                    }
                })
                .collect();
            let bytes: Vec<u8> = scores.iter().flat_map(|x| x.to_le_bytes()).collect();
            gpu.write(arena, 0, &bytes)?;
            let mut times = vec![];
            for name in ["attn_pick", "intel_pick"] {
                gpu.write(
                    arena,
                    p[10] as usize * 4,
                    &vec![0xa5; (rows * TOP * 4) as usize],
                )?;
                gpu.finish()?;
                let began = Instant::now();
                gpu.launch(name, rows, 256, arena, dummy, &p)?;
                gpu.finish()?;
                times.push(began.elapsed().as_secs_f64() * 1e3);
                let mut out = vec![0; (rows * TOP * 4) as usize];
                gpu.read_output(arena, p[10] as usize * 4, &mut out)?;
                for row in 0..rows as usize {
                    let from = row * held as usize;
                    let want = picks(&scores[from..from + (held - rows) as usize + row + 1]);
                    let got = &out[row * TOP as usize * 4..][..TOP as usize * 4];
                    let same = got
                        .chunks_exact(4)
                        .zip(&want)
                        .all(|(a, b)| a == b.to_le_bytes());
                    assert!(
                        same,
                        "{name}, {rows} rows of {held}, kind {kind}, row {row}"
                    );
                }
            }
            eprintln!("pick_ms,{rows},{held},{kind},{times:.3?}");
        }
    }
    gpu.finish()
}
