//! Kernels on two HIP devices exchange through shared host memory, compared
//! word for word and timed. No model, no device-to-device access. Run
//! explicitly on a reserved pair. MOENET_TEST_TRIALS (default 300).
use moenet_accelerator::Device;
use std::{env, fs, path::PathBuf, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const STEPS: usize = 100;

fn device(index: usize) -> Result<Device> {
    let dir =
        PathBuf::from(env::var_os("MOENET_TEST_GPU_DIR").ok_or("missing MOENET_TEST_GPU_DIR")?);
    let ordinal =
        env::var(format!("MOENET_TEST_GPU_{index}")).map_or(Ok(index), |text| text.parse())?;
    let mut images = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        let name = path.file_name().unwrap().to_string_lossy();
        if name.starts_with("hip-gfx") && name.ends_with(".hsaco") {
            images.push(fs::read(path)?);
        }
    }
    let gpu = Device::open_hip(
        ordinal,
        &images.iter().map(Vec::as_slice).collect::<Vec<_>>(),
    )?;
    eprintln!("exchange {index}: {} {:?}", gpu.name(), gpu.pci());
    Ok(gpu)
}

// Every bit pattern occurs, including signed zero, infinities and NaNs. A
// different generation differs in every word.
fn payload(generation: u32, bytes: usize) -> Vec<u8> {
    let mut words: Vec<u32> = (0..bytes.div_ceil(4) as u32)
        .map(|i| (i ^ generation.wrapping_mul(0x85eb_ca6b)).wrapping_mul(0x9e37_79b1))
        .collect();
    let special = [0x8000_0000, 0, 0x7f80_0001, 0xff80_0000, 0xffff_ffff, 1];
    for (word, value) in words.iter_mut().zip(special) {
        *word = value ^ (generation << 8);
    }
    words
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .take(bytes)
        .collect()
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// Kernels write their result straight into shared host memory and the
/// other device reads it there. Every step depends on the previous fence.
/// Two chains run at once, in opposite directions.
#[test]
#[ignore = "requires two idle HIP devices and the HIP test image"]
fn hip_exchange() -> Result<()> {
    let trials: usize = env::var("MOENET_TEST_TRIALS").map_or(Ok(300), |t| t.parse())?;
    let [mut a, mut b] = [device(0)?, device(1)?];
    const MOST: usize = 61440 / 4;
    let own = [a.alloc(3 * MOST * 4)?, b.alloc(3 * MOST * 4)?];
    // Generation, then the writing device: four separate regions.
    let (at_a, at_b) = a
        .shared_host(&mut b, 4 * MOST * 4)?
        .ok_or("no shared host memory")?;
    assert!(a.shared_host(&mut b, 0).is_err());
    let shared = [at_a, at_b];
    let slot = |step: usize, card: usize| ((step % 2 * 2 + card) * MOST) as u32;
    println!("bytes,steps,trials,median_us,p95_us,p99_us,max_us");
    for bytes in [3072usize, 6144, 12288, 49152, 61440] {
        let words = bytes / 4;
        let groups = [words.div_ceil(256) as u32, 1, 1];
        for steps in [1, STEPS] {
            let mut times = Vec::with_capacity(trials);
            for trial in 0..trials + 10 {
                let gpu = &mut [&mut a, &mut b];
                let input = [0, 1].map(|c| payload((2 * trial + c + 7) as u32, bytes));
                for c in 0..2 {
                    gpu[c].write(own[c], 0, &input[c])?;
                    gpu[c].write(own[c], MOST * 4, &vec![0xa5; 2 * MOST * 4])?;
                }
                let start = Instant::now();
                for step in 0..steps {
                    for c in 0..2 {
                        // The first step reads this device's own memory.
                        let (from, at) = if step == 0 {
                            (own[c], 0)
                        } else {
                            (shared[c], slot(step - 1, 1 - c))
                        };
                        let mut p = [0; 32];
                        p[..4].copy_from_slice(&[slot(step, c), at, words as u32, step as u32]);
                        gpu[c].launch("peer_step", groups, 256, &[shared[c], from], &p)?;
                    }
                    let [x, y] = gpu;
                    assert!(x.exchange_fence(y)?);
                }
                for c in 0..2 {
                    let mut p = [0; 32];
                    p[..4].copy_from_slice(&[
                        MOST as u32,
                        slot(steps - 1, 1 - c),
                        words as u32,
                        steps as u32,
                    ]);
                    gpu[c].launch("peer_step", groups, 256, &[own[c], shared[c]], &p)?;
                }
                for g in gpu.iter_mut() {
                    g.finish()?;
                }
                if trial >= 10 {
                    times.push(start.elapsed().as_secs_f64() * 1e6 / steps as f64);
                }
                for c in 0..2 {
                    let mut got = vec![0; 2 * MOST * 4];
                    gpu[c].read(own[c], MOST * 4, &mut got)?;
                    let home = (c + steps) % 2;
                    for (i, (x, y)) in input[home]
                        .chunks_exact(4)
                        .zip(got.chunks_exact(4))
                        .enumerate()
                    {
                        let mut want = u32::from_le_bytes(x.try_into()?);
                        for step in 0..=steps as u32 {
                            want = want.wrapping_mul(0x9e37_79b1).wrapping_add(step);
                        }
                        let got = u32::from_le_bytes(y.try_into()?);
                        assert_eq!(got, want, "wrong word {i} on device {c}, {bytes} bytes");
                    }
                    assert!(got[bytes..].iter().all(|&v| v == 0xa5));
                }
            }
            times.sort_by(f64::total_cmp);
            println!(
                "{bytes},{steps},{trials},{:.2},{:.2},{:.2},{:.2}",
                quantile(&times, 0.5),
                quantile(&times, 0.95),
                quantile(&times, 0.99),
                times[times.len() - 1],
            );
        }
    }
    Ok(())
}
