//! An external native oracle is optional. See tests/native for the adapter and pin.
use moenet_reference::{
    gguf::Gguf,
    load::{self, Limits},
    weights::{f32_to_half, DType, Weight},
    *,
};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

struct Random(u32);
impl Random {
    fn byte(&mut self) -> u8 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 24) as u8
    }
    fn number(&mut self) -> f32 {
        (self.byte() as i32 - 128) as f32 / 128.0
    }
    fn tensor(&mut self, s: Shape) -> (DType, u32, Vec<u8>) {
        use DType::*;
        let (kind, id) = match s.name {
            "ffn_up_exps.weight" | "ffn_down_exps.weight" => (MxFp4, 39),
            "attn_output.weight" | "ffn_latent_down.weight" | "ffn_down_shexp.weight" => (Q8_0, 8),
            "attn_gate.weight" | "ssm_beta.weight" | "ffn_up_shexp.weight" => (BF16, 30),
            "attn_q.weight" | "ffn_down.weight" | "ssm_conv1d.weight" => (F16, 1),
            _ => (F32, 0),
        };
        let mut bytes = Vec::new();
        let size = s.k * s.n * s.m;
        if kind == MxFp4 {
            for _ in 0..size / 32 {
                bytes.push(121 + (self.byte() & 1));
                bytes.extend((0..16).map(|_| self.byte()));
            }
        } else if kind == Q8_0 {
            for _ in 0..size / 32 {
                bytes.extend(f32_to_half(0.001).to_le_bytes());
                bytes.extend((0..32).map(|_| self.byte()));
            }
        } else {
            for i in 0..size {
                let z = self.number();
                let v = if s.name.ends_with("norm.weight") {
                    1. + z * 0.1
                } else if s.name.ends_with("_mix.weight") {
                    f32::from(i.is_multiple_of(s.k + 1)) + z * 0.02
                } else if s.name.ends_with("_read.weight") {
                    0.3125 + z * 0.125
                } else if s.name.ends_with("_write.weight") {
                    0.5 + z * 0.25
                } else if s.name == "ssm_a.weight" {
                    -0.8 + z * 0.25
                } else if s.name == "ssm_conv1d.weight" {
                    z * 0.5
                } else if s.name == "exp_probs_b.bias" {
                    z * 0.03125
                } else {
                    z * 0.1875
                };
                match kind {
                    F16 => bytes.extend(f32_to_half(v).to_le_bytes()),
                    BF16 => bytes.extend(((v.to_bits() >> 16) as u16).to_le_bytes()),
                    _ => bytes.extend(v.to_le_bytes()),
                }
            }
        }
        (kind, id, bytes)
    }
}
fn words(bytes: &mut Vec<u8>, words: &[u32]) {
    bytes.extend(words.iter().flat_map(|x| x.to_le_bytes()));
}
fn data(bytes: &mut Vec<u8>, x: &[f32]) {
    bytes.extend(x.iter().flat_map(|v| v.to_le_bytes()));
}
fn fixture(family: Family, fp4: bool) -> Result<(Segment, Vec<f32>, Vec<u8>)> {
    let d = Config {
        capacity: 32,
        max_rows: 16,
        max_rollback: 7,
        width: 32,
        streams: 3,
        heads: 2,
        head_dim: 16,
        index_heads: 2,
        index_dim: 8,
        index_top_k: 3,
        rnn_heads: 2,
        rnn_key: 8,
        rnn_value: 16,
        rnn_steps: 3,
        rnn_conv: 4,
        dense_width: 64,
        experts: 512,
        experts_used: 10,
        latent: 32,
        expert_width: 64,
        ..family.config()
    };
    let mut rng = Random(0x1234_abcd);
    let mut buf = vec![];
    words(&mut buf, &[(family == Family::Flash) as u32, fp4 as u32, 4]);
    let mut layers = vec![];
    for (id, ffn) in [Ffn::Routed, Ffn::Routed, Ffn::None, Ffn::Dense]
        .into_iter()
        .enumerate()
    {
        let b = Block {
            id,
            mixer: if id == 0 {
                MixerKind::Attention
            } else {
                MixerKind::Recurrent
            },
            ffn,
        };
        let shapes = d.shapes(b)?;
        words(
            &mut buf,
            &[
                id as u32,
                if id == 0 { 1 } else { 2 },
                match ffn {
                    Ffn::None => 0,
                    Ffn::Dense => 1,
                    Ffn::Routed => 2,
                },
                shapes.len() as u32,
            ],
        );
        let mut w = Weights::new();
        for s in shapes {
            let (kind, code, bytes) = rng.tensor(s);
            words(&mut buf, &[s.name.len() as u32]);
            buf.extend(s.name.as_bytes());
            words(
                &mut buf,
                &[code, s.k as u32, s.n as u32, s.m as u32, bytes.len() as u32],
            );
            buf.extend_from_slice(&bytes);
            w.insert(s.name, Weight::new(kind, s.k, s.n, s.m, bytes)?)?;
        }
        layers.push((b, w));
    }
    let x = (0..8 * 96).map(|_| rng.number()).collect::<Vec<_>>();
    words(&mut buf, &[8]);
    data(&mut buf, &x);
    Ok((Segment::new(d, layers)?, x, buf))
}

fn compare(name: &str, input: &[u8], tail: Option<&Path>, actual: &[f32], picked: &[Selection]) {
    let ids: Vec<_> = picked.iter().flat_map(|s| s.ids.iter().copied()).collect();
    // Fingerprints of the complete daa8a06 oracle output on Windows x64.
    // Other libm implementations are compared separately against a local build.
    if cfg!(all(target_arch = "x86_64", target_env = "msvc")) {
        let expected = match name {
            "Nano-false" => 0x8fd81d615f816fbe,
            "Nano-true" => 0x5be82b3218a8954e,
            "Flash-false" => 0xc040674c4920c07d,
            "Flash-true" => 0x91b8c3887da1bd00,
            "nano-tail" => 0xb52764c8c9fdb499,
            _ => unreachable!(),
        };
        let hash = actual
            .iter()
            .map(|v| v.to_bits())
            .chain(ids.iter().copied())
            .flat_map(u32::to_le_bytes)
            .fold(0xcbf29ce484222325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
            });
        assert_eq!(hash, expected, "{name}: native output drift");
    }
    let Some(exe) = env::var_os("MOENET_CPU_ORACLE") else {
        return;
    };
    let dir = PathBuf::from(
        env::var_os("MOENET_TEST_DIR").expect("choose an empty local test directory"),
    );
    let src = dir.join(format!("{name}.in"));
    let dst = dir.join(format!("{name}.out"));
    fs::write(&src, input).unwrap();
    let mut c = Command::new(exe);
    c.arg(&src).arg(&dst);
    if let Some(file) = tail {
        c.arg(file);
    }
    assert!(c.status().unwrap().success());
    let out = fs::read(dst).unwrap();
    if !name.starts_with("Flash") {
        if let Some(baseline) = env::var_os("MOENET_NANO_BASELINE") {
            let base = dir.join(format!("{name}.baseline"));
            let mut cmd = Command::new(baseline);
            cmd.arg(&src).arg(&base);
            if let Some(file) = tail {
                cmd.arg(file);
            }
            assert!(cmd.status().unwrap().success());
            let residuals = fs::read(base).unwrap();
            assert!(
                residuals == out[..actual.len() * 4],
                "{name}: active baseline differs"
            );
            eprintln!(
                "{name}: active Nano baseline matched all {} residuals",
                actual.len()
            );
        }
    }
    let words: Vec<_> = out
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(out.len(), 4 * (actual.len() + ids.len()));
    let (native, slots) = words.split_at(actual.len());
    let mismatch = actual
        .iter()
        .zip(native)
        .filter(|(x, y)| x.to_bits() != **y)
        .count();
    let max = actual
        .iter()
        .zip(native)
        .map(|(&x, &y)| (x - f32::from_bits(y)).abs())
        .fold(0f32, f32::max);
    eprintln!(
        "{name}: {} residuals, {mismatch} bit mismatches, max |error| {max}, {} slots",
        actual.len(),
        slots.len()
    );
    assert_eq!(slots, ids);
    assert_eq!(mismatch, 0);
}

#[test]
fn chronological_replay_and_helper_scatter() -> Result<()> {
    for family in [Family::Nano, Family::Flash] {
        for fp4_decoded in [false, true] {
            let (mut s, x, buf) = fixture(family, fp4_decoded)?;
            let opt = Options {
                fp4_decoded,
                observe: true,
                overlap: false,
            };
            s.configure(opt)?;
            assert!(s.decode(1, &x).is_err());
            assert!(s.decode(0, &x[1..]).is_err());
            assert!(s.decode(0, &[f32::NAN; 96]).is_err());
            assert!(!s.failed());
            let y = s.decode(0, &x)?;
            let selected = s.selections().to_vec();
            assert_eq!(selected.len(), 2);
            for r in &selected {
                assert_eq!(r.ids.len(), 80);
                assert!(r
                    .weights
                    .chunks_exact(10)
                    .all(|w| (w.iter().sum::<f32>() - 3.16).abs() < 2e-5));
            }
            compare(
                &format!("{family:?}-{fp4_decoded}"),
                &buf,
                None,
                &y,
                &selected,
            );
            assert!(s.set_pool(0, Pool::suffix(256)?).is_err());
            assert!(s.rollback(0).is_err());
            s.rollback(1)?;
            assert!(s.rollback(0).is_err());
            assert_eq!((s.end(), s.high_water()), (1, 8));
            assert_eq!(s.decode(1, &x[96..])?, y[96..]);
            s.reset();
            let mut replay = Vec::new();
            for (i, row) in x.chunks_exact(96).enumerate() {
                replay.extend(s.decode(i, row)?);
                for (split, all) in s.selections().iter().zip(&selected) {
                    assert_eq!(split.ids, all.ids[i * 10..i * 10 + 10]);
                    assert_eq!(split.weights, all.weights[i * 10..i * 10 + 10]);
                }
            }
            assert_eq!(replay, y);
            s.reset();
            s.set_pool(0, Pool::suffix(224)?)?;
            s.set_pool(
                1,
                Pool::explicit(
                    512,
                    &[(0..512).step_by(3).collect(), (2..512).step_by(3).collect()],
                )?,
            )?;
            s.configure(Options {
                overlap: true,
                ..opt
            })?;
            assert_eq!(s.decode(0, &x)?, y);
            assert_eq!(s.selections(), selected);
            s.seek(30)?;
            assert!(s.decode(30, &x).is_err());
            // Attention sees 30 zero KV rows, unlike a fresh position 0.
            let warm = s.decode(30, &x[..96])?;
            assert!(s.rollback(29).is_err());
            s.seek(30)?;
            assert_eq!(s.decode(30, &x[..96])?, warm);
        }
    }
    Ok(())
}

#[test]
fn consecutive_workers_share_the_verified_frontier() -> Result<()> {
    for family in [Family::Nano, Family::Flash] {
        let (mut s, x, _) = fixture(family, false)?;
        let expected = s.decode(0, &x)?;
        s.reset();
        let mut workers = s.partition(&[1, 2, 4])?;
        workers[1].set_pool(1, Pool::suffix(352)?)?;
        workers[1].configure(Options {
            overlap: true,
            observe: true,
            ..Options::default()
        })?;
        workers.swap(0, 1);
        assert!(Chain::new(workers).is_err());
        let (mut s, _, _) = fixture(family, false)?;
        s.set_pool(1, Pool::suffix(352)?)?;
        s.configure(Options {
            overlap: true,
            observe: true,
            ..Options::default()
        })?;
        let mut chain = Chain::new(s.partition(&[1, 2, 4])?)?;
        assert!(chain.submit(2, 0, false, x.clone()).is_err());
        assert_eq!(chain.progress(), (0, 0, 0));
        assert_eq!(chain.submit(1, 0, false, x.clone())?, expected);
        for (seq, pos, wide) in [
            (1, 3, false),
            (2, 0, false),
            (2, 9, false),
            (2, 1, true),
            (3, 1, false),
        ] {
            assert!(chain.submit(seq, pos, wide, x[..96].to_vec()).is_err());
            assert_eq!(chain.progress(), (1, 8, 8));
        }
        assert_eq!(
            chain.submit(2, 1, false, x[96..192].to_vec())?,
            expected[96..192]
        );
        assert_eq!(chain.progress(), (2, 2, 8));
        assert_eq!(
            chain.submit(3, 2, false, x[192..].to_vec())?,
            expected[192..]
        );
        assert!(chain
            .stages()
            .iter()
            .all(|s| s.end() == 8 && s.high_water() == 8));
        chain.reset();
        assert_eq!(chain.submit(1, 0, false, x)?, expected);
    }
    Ok(())
}
#[test]
fn stage_spans_and_invalid_maps() -> Result<()> {
    for f in [Family::Nano, Family::Flash] {
        let n = f.routed().len() as u32;
        assert!(f.stages(&[1, n - 1]).is_err());
        let spans = f.stages(&[1, n - 1, n])?;
        assert_eq!(
            spans.into_iter().flatten().collect::<Vec<_>>(),
            (3..f.blocks() - 2).collect::<Vec<_>>()
        );
    }
    for moved in [0, 1, 31, 33, 511, 512] {
        assert!(Pool::suffix(moved).is_err())
    }
    for moved in (32..512).step_by(32) {
        let p = Pool::suffix(moved)?;
        for id in 0..512 {
            let (lane, local) = p.location(id).unwrap();
            assert_eq!(p.lanes()[lane][local as usize], id);
        }
    }
    for helpers in [
        vec![vec![7, 6]],
        vec![vec![1, 2], vec![2]],
        vec![vec![512]],
        vec![vec![]],
    ] {
        assert!(Pool::explicit(512, &helpers).is_err())
    }
    Ok(())
}

fn tiny_target(family: Family, poison: bool) -> Result<Target> {
    let (mut s, _, _) = fixture(family, false)?;
    s.configure(Options {
        observe: true,
        ..Options::default()
    })?;
    let mut rng = Random(701);
    let mut projection = |bad: bool| {
        let mut bytes = Vec::new();
        for i in 0..1024 {
            let v = if bad && i == 0 {
                f32::NAN
            } else {
                rng.number()
            };
            bytes.extend(v.to_le_bytes());
        }
        Weight::new(DType::F32, 32, 32, 1, bytes)
    };
    Target::new(
        s,
        projection(false)?,
        projection(poison)?,
        vec![0.5, 0.25, 0.25],
        vec![1.; 32],
    )
}

#[test]
fn target_verification_and_greedy_agree() -> Result<()> {
    let prompt = (0..17).collect::<Vec<_>>();
    for f in [Family::Nano, Family::Flash] {
        let mut t = tiny_target(f, false)?;
        assert!(t.generate(&[32], 3, &[]).is_err());
        assert!(t.generate(&prompt, 17, &[]).is_err());
        assert!(t.verify(0, &[0; 8], &[]).is_err());
        assert!(t.verify(0, &[7], &[7]).is_err());
        assert!(!t.failed());
        let seq = t.generate(&prompt, 10, &[])?;
        assert_eq!(t.segment().end(), 26);
        t.reset();
        assert_eq!(t.generate(&prompt, 10, &[seq[0]])?, seq[..1]);
        assert_eq!(t.segment().end(), 17);
        // Accept all 7 and issue a bonus. The bonus remains pending.
        assert_eq!(t.verify(seq[0], &seq[1..8], &[])?, seq[1..9]);
        assert_eq!(t.segment().end(), 25);
        assert_eq!(t.verify(seq[8], &[], &[])?, seq[9..]);
        for correct in [0, 3, 6] {
            t.reset();
            let pending = t.generate(&prompt, 1, &[])?[0];
            let mut draft = seq[1..8].to_vec();
            draft[correct] = (draft[correct] + 1) % 32;
            let issued = t.verify(pending, &draft, &[])?;
            assert_eq!(issued, seq[1..correct + 2]);
            assert_eq!(
                (t.segment().end(), t.segment().high_water()),
                (18 + correct, 25)
            );
            // Pricing counts all evaluated draft rows, including rejected ones.
            for picks in t.segment().selections() {
                let mut r = pricing::Record::new(picks.block, pricing::Phase::Verify, picks.rows)?;
                r.observe(&picks.ids)?;
                assert_eq!(r.counts().selections, 80);
            }
            let rest = t.generate(&issued[correct..], 8 - correct, &[])?;
            assert_eq!(rest, seq[correct + 2..]);
        }
    }
    Ok(())
}

#[test]
fn output_failure_poison_requires_reset() -> Result<()> {
    let mut t = tiny_target(Family::Nano, true)?;
    assert!(t.logits(&[0]).is_err());
    assert!(t.failed());
    assert_eq!(t.segment().end(), 1);
    assert!(t.generate(&[1], 1, &[]).is_err());
    t.reset();
    assert!(!t.failed());
    assert_eq!(t.segment().end(), 0);
    Ok(())
}

#[test]
#[ignore = "requires MOENET_NANO_TAIL, MOENET_CPU_ORACLE and MOENET_TEST_DIR"]
fn nano_tail() -> Result<()> {
    let file = PathBuf::from(env::var_os("MOENET_NANO_TAIL").unwrap());
    assert!(env::var_os("MOENET_CPU_ORACLE").is_some());
    let mut files = [Gguf::open(&file)?];
    let limits = Limits {
        capacity: 32,
        max_rows: 16,
        max_rollback: 7,
        max_bytes: 512 << 20,
    };
    let cost = load::segment_bytes(Family::Nano, &files, 38..40, limits)?;
    assert!(load::load_segment(
        Family::Nano,
        &mut files,
        38..40,
        Limits {
            max_bytes: cost - 1,
            ..limits
        }
    )
    .is_err());
    let mut s = load::load_segment(Family::Nano, &mut files, 38..40, limits)?;
    let mut rng = Random(9237);
    let x: Vec<_> = (0..3072 * 3).map(|_| rng.number()).collect();
    let mut input = vec![];
    words(&mut input, &[1]);
    data(&mut input, &x);
    let y = s.decode(0, &x)?;
    assert_ne!(x, y);
    compare("nano-tail", &input, Some(&file), &y, &[]);
    if env::var("MOENET_BENCH_TAIL").as_deref() == Ok("1") {
        let mut times = Vec::new();
        for trial in 0..11 {
            s.reset();
            let start = std::time::Instant::now();
            let got = s.decode(0, &x)?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            assert!(got.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()));
            if trial >= 2 {
                times.push(ms)
            }
        }
        eprintln!("Rust tail decode ms {times:.3?}");
    }
    let r = load::global(&mut files, "hc_head_read.weight", 1024)?.floats()?;
    let n = load::global(&mut files, "output_norm.weight", 16384)?.floats()?;
    let head = readout(&y, &r, &n, s.config().rms_eps)?;
    assert_eq!(head.len(), 3072);
    assert!(head.iter().any(|x| x.abs() > 0.01));
    Ok(())
}
