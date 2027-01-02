//! Int8 rows with one BF16 scale per 128 columns, from the file's groups to
//! the products of every path. Expected values come from the CPU reference's
//! input step and the product order of quant_project.
use super::*;
use moenet_reference::grouped;

/// Codes without -128 and positive scales. Read as binary16, the scales
/// would be far off, so a launch without its kind cannot pass.
fn rows(kind: DType, k: usize, n: usize) -> Weight {
    let mut data = Vec::new();
    for g in 0..n * k / 128 {
        data.extend((0x3a00u16 + (g * 37 % 251) as u16).to_le_bytes());
        data.extend((0..128).map(|i| (((g * 193 + i * 71 + i * i / 7) % 255) as i32 - 127) as u8));
    }
    Weight::new(kind, k, n, 1, data).unwrap()
}

fn input(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| match i / 128 % 11 {
            // A zero group, and one whose step is below the normal range.
            3 => 0.,
            5 => f32::from_bits((i * 7919 % 1000) as u32),
            g => ((i * 7919 % 2003) as f32 - 1001.) / (33. * (g + 1) as f32),
        })
        .collect()
}

fn expected(w: &Weight, x: &[f32], rotated: bool) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let (k, n, _) = w.shape();
    let (codes, steps) = grouped::quantize(x, rotated).unwrap();
    let rows = w.encoded().as_chunks::<130>().0;
    let mut out = Vec::new();
    for (a, s) in codes.chunks_exact(k).zip(steps.chunks_exact(k / 128)) {
        for row in rows.chunks_exact(k / 128).take(n) {
            let mut sum = 0f32;
            for ((g, a), s) in row.iter().zip(a.chunks_exact(128)).zip(s) {
                let d = f32::from_bits(u32::from(u16::from_le_bytes([g[0], g[1]])) << 16);
                for (b, a) in g[2..].chunks_exact(32).zip(a.chunks_exact(32)) {
                    let dot: i32 = b
                        .iter()
                        .zip(a)
                        .map(|(&b, &a)| b as i8 as i32 * a as i32)
                        .sum();
                    sum = (dot as f32).mul_add(d * s, sum);
                }
            }
            out.push(sum);
        }
    }
    let steps = steps.iter().flat_map(|&s| [s; 4]).collect();
    (codes.iter().map(|&c| c as u8).collect(), steps, out)
}

#[test]
fn device_rows_repeat_the_scale_and_keep_every_code() {
    for kind in [DType::Int8Rotated, DType::Int8Group] {
        let w = rows(kind, 384, 3);
        let (id, data) = device_rows(&w).unwrap();
        assert!(is_int8(id) && id >= GROUPED);
        assert_eq!(
            data.len() as u64,
            device_bytes(kind, w.encoded().len() as u64)
        );
        let groups = w.encoded().as_chunks::<130>().0;
        for (g, blocks) in groups.iter().zip(data.chunks_exact(136)) {
            let codes: Vec<u8> = blocks
                .chunks_exact(34)
                .inspect(|b| assert_eq!(b[..2], g[..2]))
                .flat_map(|b| b[2..].iter().copied())
                .collect();
            assert_eq!(codes, g[2..]);
        }
    }
    assert!(dtype(DType::Uint2Group).is_err());
}

pub(super) fn engine(max_rows: usize) -> Result<Engine> {
    let index = std::env::var("MOENET_TEST_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .map_err(|_| "invalid device")?;
    engine_on(index, max_rows)
}
pub(super) fn engine_on(index: usize, max_rows: usize) -> Result<Engine> {
    let backend = std::env::var("MOENET_TEST_BACKEND").map_err(|_| "set MOENET_TEST_BACKEND")?;
    let mut gpu = Gpu::open(&backend, index)?;
    let native = gpu.select_path("auto")?;
    let limits = Limits {
        capacity: 4096,
        max_rows,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    let plan = layout(0..0, Family::Nano, limits)?;
    let arena = gpu.alloc(plan.words as usize * 4)?;
    let dummy = gpu.alloc(4)?;
    Ok(Engine {
        gpu,
        arena,
        dummy,
        s: plan.s,
        taps: None,
        ggml: false,
        dispatches: 0,
        shared_from: 0,
        chain: None,
        carry: Default::default(),
        fed: None,
        pool: None,
        fusion: super::graph::Fusion::All,
        matrix: native,
    })
}

#[test]
#[ignore = "requires idle native GPU"]
fn native_grouped_products() -> Result<()> {
    let mut e = engine(300)?;
    let (arena, native) = (e.arena, e.matrix);
    let s = e.s;
    for kind in [DType::Int8Rotated, DType::Int8Group] {
        let rotated = kind == DType::Int8Rotated;
        for (k, n) in [
            (128, 77),
            (768, 72),
            (768, 96),
            (1536, 80),
            (3072, 64),
            (3072, 144),
        ] {
            let w = rows(kind, k, n);
            let shape = Shape {
                name: "tail",
                k,
                n,
                m: 1,
                linear: true,
            };
            let (id, data) = device_rows(&w)?;
            for matrix in [false, true] {
                if matrix && !native {
                    continue;
                }
                e.matrix = matrix;
                let m = e.upload(&shape, id, &data, None)?;
                for count in [1, 2, 4, 5, 8, 9, 16, 17, 33, 40, 64, 65, 128, 131, 300] {
                    let x = input(count * k);
                    let (codes, steps, sums) = expected(&w, &x, rotated);
                    let what = format!("kind {id} k {k} n {n} rows {count} matrix {matrix}");
                    e.gpu.write(arena, s.x as usize * 4, raw(&x))?;
                    // One guard column and one guard row around the output.
                    let ld = n + 1;
                    let mut out = vec![-7f32; (count + 1) * ld];
                    e.gpu.write(arena, s.products as usize * 4, raw(&out))?;
                    e.project(&m, s.x, s.products, ld as u32, count as u32, 0, false)?;
                    let mut read = |at: u32, len: usize| -> Result<Vec<u8>> {
                        let mut v = vec![0; len];
                        e.gpu.read(arena, at as usize * 4, &mut v)?;
                        e.gpu.finish()?;
                        Ok(v)
                    };
                    assert!(read(s.codes, codes.len())? == codes, "codes, {what}");
                    assert!(
                        read(s.scales, steps.len() * 4)? == raw(&steps),
                        "steps, {what}"
                    );
                    let got = read(s.products, out.len() * 4)?;
                    for (row, sums) in out.chunks_exact_mut(ld).zip(sums.chunks_exact(n)) {
                        row[..n].copy_from_slice(sums);
                    }
                    let got: Vec<_> = got
                        .as_chunks()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                        .collect();
                    let bad = got
                        .iter()
                        .zip(&out)
                        .position(|(a, b)| a.to_bits() != b.to_bits());
                    assert_eq!(bad.map(|i| (i, got[i], out[i])), None, "products, {what}");
                }
            }
        }
    }
    e.gpu.finish()
}

#[cfg(feature = "qualification")]
/// Relative distance of every row of `a` to `b`, sorted.
fn distances(a: &[f32], b: &[f32], x: &[f32], stride: usize) -> Vec<f64> {
    let mut out: Vec<_> = a
        .chunks_exact(stride)
        .zip(b.chunks_exact(stride))
        .zip(x.chunks_exact(stride))
        .map(|((a, b), x)| {
            // Compare what the block adds. The residual stream hides errors.
            let sum = |f: &dyn Fn(usize) -> f32| {
                (0..stride).map(|i| f64::from(f(i)).powi(2)).sum::<f64>()
            };
            (sum(&|i| a[i] - b[i]) / sum(&|i| b[i] - x[i])).sqrt()
        })
        .collect();
    out.sort_by(f64::total_cmp);
    out
}

/// The first blocks of a file, on a device against the CPU reference, for
/// text read in batches of several widths. MOENET_BLOCK_CACHE keeps the slow
/// reference outputs, so that the next device compares with the same ones.
#[cfg(feature = "qualification")]
#[test]
#[ignore = "requires idle native GPU and a whole Nano checkpoint"]
fn native_grouped_blocks() -> Result<()> {
    let env = |name: &str| std::env::var(name).map_err(|_| format!("set {name}"));
    let model = std::path::PathBuf::from(env("MOENET_BLOCK_MODEL")?);
    let cache = std::path::PathBuf::from(env("MOENET_BLOCK_CACHE")?);
    let text = std::fs::read_to_string(env("MOENET_BLOCK_TEXT")?).map_err(|e| e.to_string())?;
    let vocabulary = std::path::PathBuf::from(env("MOENET_BLOCK_VOCAB")?);
    let family = Family::Nano;
    let d = family.config();
    let stride = d.width * d.streams;
    let mut file = if moenet_reference::rad::Rad::magic(&model)? {
        Gguf::from_rad(moenet_reference::rad::Rad::open(&model)?, family)?
    } else {
        Gguf::open(&model)?
    };
    // A kernel emulator needs fewer rows than a card.
    let total: usize = match std::env::var("MOENET_BLOCK_ROWS") {
        Ok(n) => n.parse().map_err(|_| "invalid MOENET_BLOCK_ROWS")?,
        Err(_) => 560,
    };
    let ids = moenet_reference::tokenizer::Tokenizer::open(&vocabulary)?.prompt(&text)?;
    let ids = ids.get(..total).ok_or("text is too short")?;
    let mut x = Vec::with_capacity(total * stride);
    {
        let table = file.load_tensor("token_embd.weight", u64::MAX)?;
        for &id in ids {
            for v in table.row(0, id as usize)? {
                x.extend([v; 3]);
            }
        }
    }
    let limits = |max_rows| Limits {
        capacity: 4096,
        max_rows,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    let widths: Vec<usize> = match std::env::var("MOENET_BLOCK_WIDTHS") {
        Ok(list) => list
            .split(',')
            .map(|n| {
                n.parse()
                    .map_err(|_| "invalid MOENET_BLOCK_WIDTHS".to_string())
            })
            .collect::<Result<_>>()?,
        Err(_) => vec![512, 40, 16, 4, 1],
    };
    let pool = moenet_reference::CpuPool::new(6)?;
    for id in 0..5 {
        let path = cache.join(format!("{id}.f32"));
        let mut reference: Vec<f32> = match std::fs::read(&path) {
            Ok(data) => data
                .as_chunks()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            Err(_) => {
                let files = std::slice::from_mut(&mut file);
                let mut block = load::load_segment(family, files, id..id + 1, limits(16))?;
                let mut out = Vec::with_capacity(x.len());
                for (i, rows) in x.chunks(16 * stride).enumerate() {
                    out.extend(pool.run(|| block.decode(i * 16, rows))?);
                }
                std::fs::write(&path, raw(&out)).map_err(|e| e.to_string())?;
                out
            }
        };
        // Rows never depend on later ones, so a longer text serves as well.
        reference.truncate(x.len());
        if reference.len() != x.len() {
            return Err("reference outputs of another text".into());
        }
        // Without a device, only prepare the reference.
        let Ok(device) = env("MOENET_BLOCK_DEVICE") else {
            x = reference;
            continue;
        };
        let stage: Stage = serde_json::from_value(serde_json::json!({
            "first": id,
            "end": id + 1,
            "device": serde_json::from_str::<serde_json::Value>(&device)
                .map_err(|e| e.to_string())?,
        }))
        .map_err(|e| e.to_string())?;
        let files = std::slice::from_mut(&mut file);
        let mut block = Segment::new(
            &stage,
            family,
            files,
            limits(512),
            false,
            &mut BTreeSet::new(),
        )?;
        for &width in &widths {
            let rows = if width == 1 { total.min(64) } else { total };
            if width > 2 * total {
                continue;
            }
            let mut run = || -> Result<Vec<f32>> {
                block.reset()?;
                let mut out = Vec::with_capacity(rows * stride);
                for (i, rows) in x[..rows * stride].chunks(width * stride).enumerate() {
                    out.extend(block.decode(i * width, rows)?);
                }
                Ok(out)
            };
            let start = std::time::Instant::now();
            let y = run()?;
            let ms = start.elapsed().as_secs_f64() * 1e3;
            assert!(raw(&y) == raw(&run()?), "a repeat must be identical");
            let n = rows * stride;
            let e = distances(&y, &reference[..n], &x[..n], stride);
            println!(
                "block {id} {:?} {:?} width {width}: median {:.2e}, 90% {:.2e}, worst {:.2e}, {ms:.0} ms, {:.12x}",
                family.block(id)?.mixer,
                family.block(id)?.ffn,
                e[rows / 2],
                e[rows * 9 / 10],
                e[rows - 1],
                <sha2::Sha256 as sha2::Digest>::digest(raw(&y))
            );
            assert!(e[rows / 2] < 0.05 && e[rows * 9 / 10] < 0.1);
        }
        drop(block);
        x = reference;
    }
    Ok(())
}

/// Time of the input step as its own launch, by width of the batch.
#[test]
#[ignore = "requires idle native GPU"]
fn native_grouped_step_cost() -> Result<()> {
    let mut e = engine(512)?;
    let s = e.s;
    let k = 3072;
    // One launch is enough for a kernel emulator.
    let launches: u32 = match std::env::var("MOENET_STEP_LAUNCHES") {
        Ok(n) => n.parse().map_err(|_| "invalid MOENET_STEP_LAUNCHES")?,
        Err(_) => 200,
    };
    let shape = Shape {
        name: "step",
        k,
        n: 16,
        m: 1,
        linear: true,
    };
    let w = rows(DType::Int8Rotated, k, 16);
    let (_, data) = device_rows(&w)?;
    // The same bytes under each kind. Only the input step runs.
    let kinds = [
        ("plain 32", 8),
        ("plain 128", GROUPED + 1),
        ("rotated 128", ROTATED),
    ];
    for count in [1, 4, 16, 512] {
        let x = input(count * k);
        e.gpu.write(e.arena, s.x as usize * 4, raw(&x))?;
        for (name, kind) in kinds {
            let m = e.upload(&shape, kind, &data, None)?;
            let mut times = Vec::new();
            for _ in 0..9 {
                e.gpu.finish()?;
                let start = std::time::Instant::now();
                for _ in 0..launches {
                    e.pack_input(&m, s.x, count as u32)?;
                }
                e.gpu.finish()?;
                times.push(start.elapsed().as_secs_f64() * 1e6 / f64::from(launches));
            }
            times.sort_by(f64::total_cmp);
            println!(
                "{name}, {count} rows: {:.2} us (fastest {:.2}, slowest {:.2})",
                times[4], times[0], times[8]
            );
        }
    }
    Ok(())
}

/// Time of a small product by encoding: the write strengths of a recurrent
/// block are BF16 in one file and Q8_0 in the other.
#[test]
#[ignore = "requires idle native GPU"]
fn native_small_product_cost() -> Result<()> {
    let mut e = engine(512)?;
    let s = e.s;
    let (k, n) = (3072, 16);
    let launches: u32 = match std::env::var("MOENET_STEP_LAUNCHES") {
        Ok(n) => n.parse().map_err(|_| "invalid MOENET_STEP_LAUNCHES")?,
        Err(_) => 200,
    };
    let shape = Shape {
        name: "small",
        k,
        n,
        m: 1,
        linear: true,
    };
    let q8: Vec<u8> = (0..k * n / 32)
        .flat_map(|i| {
            let codes = (0..32).map(move |j| (i * 37 + j * 11) as u8);
            [0x00, 0x1c].into_iter().chain(codes)
        })
        .collect();
    let bf16: Vec<u8> = input(k * n)
        .iter()
        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let cases = [("Q8_0", 8, q8), ("BF16", 30, bf16)];
    for count in [1, 4, 16] {
        let x = input(count * k);
        e.gpu.write(e.arena, s.x as usize * 4, raw(&x))?;
        for (name, kind, data) in &cases {
            let m = e.upload(&shape, *kind, data, None)?;
            let mut times = Vec::new();
            for _ in 0..9 {
                e.gpu.finish()?;
                let start = std::time::Instant::now();
                for _ in 0..launches {
                    e.project(&m, s.x, s.mix, n as u32, count as u32, 0, false)?;
                }
                e.gpu.finish()?;
                times.push(start.elapsed().as_secs_f64() * 1e6 / f64::from(launches));
            }
            times.sort_by(f64::total_cmp);
            println!(
                "{name} {k} x {n}, {count} rows: {:.2} us (fastest {:.2}, slowest {:.2})",
                times[4], times[0], times[8]
            );
        }
    }
    Ok(())
}
