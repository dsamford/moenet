//! The drafters of a published container against the original ones, on one
//! device. Their weights differ by calibrated rounding only.
use super::*;

const DEPTH: u32 = 5;

/// Three commits, then a proposal. Returns tokens and hidden states.
fn propose(
    table: &Weight,
    parts: usize,
    mut round: impl FnMut(&Round) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let mut out = vec![];
    for (i, rows) in [16u32, 16, 5].into_iter().enumerate() {
        let first = 1000 + 400 * i as u32;
        let tokens: Vec<_> = (0..rows).map(|j| first + 7 * j).collect();
        let mut states = vec![];
        for t in &tokens {
            // Any text-like vectors do. Each part of a DFlash2 row differs.
            for part in 0..parts {
                states.extend(table.row(0, *t as usize + 50 * part)?);
            }
        }
        out = round(&Round {
            tokens,
            states,
            pending: first + 200,
            depth: if i == 2 { DEPTH } else { 0 },
        })?;
    }
    Ok(out)
}

/// `same` guesses had equal tokens. Later ones start from another token.
fn compare(what: &str, a: &[f32], b: &[f32], same: usize) {
    assert!(a.len() == b.len() && a.len() == DEPTH as usize * 3072);
    for (i, (a, b)) in a.chunks(3072).zip(b.chunks(3072)).enumerate() {
        let sum = |v: &mut dyn Iterator<Item = f64>| v.sum::<f64>();
        let diff = sum(&mut a.iter().zip(b).map(|(a, b)| f64::from(a - b).powi(2)));
        let size = sum(&mut b.iter().map(|b| f64::from(*b).powi(2)));
        let e = (diff / size).sqrt();
        println!("{what}, guess {i}: distance {e:.4}");
        assert!(i > same || e < 0.15, "{what}");
    }
}

fn equal(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

#[test]
#[ignore = "requires idle native GPU, the published container and both original drafters"]
fn native_published_drafters_follow_the_originals() -> Result<()> {
    let env = |name: &str| std::env::var(name).map_err(|_| format!("set {name}"));
    let [container, dflash, mtp] =
        ["MOENET_RAD", "MOENET_DFLASH", "MOENET_MTP"].map(|n| env(n).map(PathBuf::from));
    let (container, original, mtp) = (container?, dflash?, mtp?);
    let device: Value =
        serde_json::from_str(&env("MOENET_BLOCK_DEVICE")?).map_err(|e| e.to_string())?;
    let rad = moenet_reference::rad::Rad::open(&container)?;
    let mut files = [Gguf::from_rad(rad, Family::Nano)?];
    let plan = |strategy: &str| -> Result<Plan> {
        let mut p: Plan = serde_json::from_value(
            json!({"family":"nano","strategy":strategy,"device":device,"capacity":4096}),
        )
        .map_err(|e| e.to_string())?;
        p.inside = true;
        p.prompt_rows = ROWS;
        p.select(Family::Nano)?;
        Ok(p)
    };
    let table = files[0].load_tensor("token_embd.weight", u64::MAX)?;

    let p = plan("dflash2")?;
    let mut run = |path: Option<&Path>| -> Result<(Vec<f32>, Vec<u32>)> {
        let mut s = dflash::Session::load(&p, path, &mut files)?;
        let mut tokens = vec![];
        let states = propose(&table, 5, |r| {
            let v = s.round(r)?;
            tokens = s.proposal.as_ref().map_or(vec![], |p| p.tokens.clone());
            println!("{v}");
            s.states(r.depth)
        })?;
        Ok((states, tokens))
    };
    let (ours, first) = run(None)?;
    let again = run(None)?;
    assert!(raw(&ours) == raw(&again.0) && first == again.1);
    let (theirs, second) = run(Some(&original))?;
    println!("DFlash2 guesses {first:?}, original {second:?}");
    // Only the selector reads tokens, the states come before it.
    compare("DFlash2", &ours, &theirs, DEPTH as usize);

    let p = plan("mtp")?;
    let run = |file: &mut Gguf| -> Result<(Vec<f32>, Vec<u32>, bool)> {
        let mut s = Session::load(Family::Nano, &p, file, Engine::open)?;
        let mut tokens = vec![];
        let states = propose(&table, 1, |r| {
            println!("{}", s.round(r)?);
            tokens = s.proposal.as_ref().map_or(vec![], |p| p.tokens.clone());
            let data = s.read(s.hidden, r.depth * 3072)?;
            let words = data.as_chunks::<4>().0.iter();
            Ok(words.map(|b| f32::from_le_bytes(*b)).collect())
        })?;
        Ok((states, tokens, s.rough.is_some()))
    };
    let mut inside = files[0].mtp()?;
    let (ours, first, rough) = run(&mut inside)?;
    let again = run(&mut inside)?;
    assert!(raw(&ours) == raw(&again.0) && first == again.1);
    let (theirs, second, other) = run(&mut Gguf::open(&mtp)?)?;
    println!("MTP guesses {first:?} (2-bit ranking: {rough}), original {second:?}");
    assert!(!other);
    compare("MTP", &ours, &theirs, equal(&first, &second));
    Ok(())
}

/// A wide target tile, cut into strips, against 16-row commits.
#[test]
#[ignore = "requires idle native GPU and the published container"]
fn native_drafters_take_wide_tiles() -> Result<()> {
    let env = |name: &str| std::env::var(name).map_err(|_| format!("set {name}"));
    let rad = moenet_reference::rad::Rad::open(&PathBuf::from(env("MOENET_RAD")?))?;
    let mut files = [Gguf::from_rad(rad, Family::Nano)?];
    let device: Value =
        serde_json::from_str(&env("MOENET_BLOCK_DEVICE")?).map_err(|e| e.to_string())?;
    let table = files[0].load_tensor("token_embd.weight", u64::MAX)?;
    // One row past a strip, so that the last strip is short as well.
    let tokens: Vec<u32> = (0..1025).map(|i| 1000 + 7 * i).collect();
    for strategy in ["mtp", "dflash2"] {
        let mut expected = None;
        for (strip, tile) in [(ROWS, ROWS), (256, 2048)] {
            let mut p: Plan = serde_json::from_value(
                json!({"family":"nano","strategy":strategy,"device":device,"capacity":4096}),
            )
            .map_err(|e| e.to_string())?;
            p.inside = true;
            p.prompt_rows = strip;
            p.select(Family::Nano)?;
            let width = p.width(Family::Nano);
            let mut states = vec![];
            for &t in &tokens {
                for part in 0..width / 3072 {
                    states.extend(table.row(0, t as usize + 50 * part)?);
                }
            }
            let mut active = if strategy == "mtp" {
                let mut file = files[0].mtp()?;
                let s = Session::load(Family::Nano, &p, &mut file, Engine::open)?;
                Active::Mtp(Box::new(s))
            } else {
                Active::Dflash(Box::new(dflash::Session::load(&p, None, &mut files)?))
            };
            let tile = tile as usize;
            let count = tokens.len().div_ceil(tile);
            let tiles = tokens.chunks(tile).zip(states.chunks(tile * width));
            for (i, (t, x)) in tiles.enumerate() {
                let depth = if i + 1 == count { DEPTH } else { 0 };
                active.feed(t, x, width, 99, depth, None)?;
            }
            let (pos, limit, proposal) = active.cursor();
            assert_eq!((pos as usize, limit), (tokens.len(), ROWS));
            let guesses = proposal.ok_or("no proposal")?.tokens.clone();
            let hidden = match &mut active {
                Active::Mtp(s) => s.read(s.hidden, DEPTH * 3072)?,
                Active::Dflash(s) => raw(&s.states(DEPTH)?).to_vec(),
            };
            let digest = Sha256::digest(&hidden);
            println!("{strategy}, tile {tile}: {guesses:?} {digest:x}");
            let found = (guesses, hidden);
            assert!(
                *expected.get_or_insert(found.clone()) == found,
                "{strategy}"
            );
        }
    }
    Ok(())
}

/// `draft_far` on embeddings in host memory against `draft_pair` on the card.
#[test]
#[ignore = "requires idle native HIP or CUDA GPU"]
fn native_far_embeddings_match() -> Result<()> {
    let width = FAR_WIDTH;
    let mut e = crate::stage::grouped_tests::engine(16)?;
    let (arena, s) = (e.arena, e.s);
    let mut seed = 5u32;
    // Normal BF16 values between 2^-8 and 2^8, other rows in every chunk.
    let chunk: Vec<u8> = (0..(8 << 20) - 3)
        .flat_map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = (seed >> 16 & 0x807f) | (119 + (seed >> 8 & 15)) << 7;
            (v as u16).to_le_bytes()
        })
        .collect();
    let size = VOCAB as usize * width as usize * 2;
    let far = e.gpu.host_buffer(size)?.ok_or("no host buffers")?;
    let near = e.gpu.alloc(size)?;
    for at in (0..size).step_by(chunk.len()) {
        let part = &chunk[..chunk.len().min(size - at)];
        e.gpu.write(near, at, part)?;
        e.gpu.write(far, at, part)?;
    }
    let floats: Vec<f32> = (0..8 * width)
        .map(|i| (i % 977) as f32 / 311. - 1.5)
        .collect();
    let (ids, norms, carry) = (s.ids, s.q, s.more);
    e.gpu.write(arena, carry as usize * 4, raw(&floats))?;
    e.gpu.write(
        arena,
        norms as usize * 4,
        raw(&floats[7..][..2 * width as usize]),
    )?;
    for tokens in [[0u32, VOCAB - 1, 1, 77_777], [131_072, 9, VOCAB - 2, VOCAB]] {
        let words: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        e.gpu.write(arena, ids as usize * 4, &words)?;
        let mut run = |name: &str, table: u32| -> Result<Vec<u8>> {
            let mut out = vec![0; 8 * width as usize * 4];
            e.gpu
                .write(arena, s.residual as usize * 4, &vec![255; out.len()])?;
            let p = [ids, carry, norms, norms + width, s.residual, width, 1];
            e.launch(name, 8, 256, table, &p)?;
            e.gpu.read(arena, s.residual as usize * 4, &mut out)?;
            Ok(out)
        };
        let expected = run("draft_pair", near)?;
        // The last row of the second set has no such token.
        let valid = if tokens[3] < VOCAB { 8 } else { 6 } * width as usize * 4;
        assert!(finite(&expected[..valid]));
        assert!(expected == run("draft_pair", far)?);
        if std::env::var("MOENET_TEST_BACKEND").as_deref() == Ok("hip") {
            assert!(expected == run("draft_far", far)?);
        }
    }
    e.gpu.finish()
}

/// Weights that two queues of one card use, in either closing order.
#[test]
#[ignore = "requires idle native HIP or CUDA GPU"]
fn native_lent_weights_survive_their_owner() -> Result<()> {
    let data: Vec<u8> = (0..1u32 << 20).flat_map(|v| v.to_le_bytes()).collect();
    for owner_first in [true, false] {
        let mut a = crate::stage::grouped_tests::engine(16)?;
        let mut b = crate::stage::grouped_tests::engine(16)?;
        let buffer = a.gpu.alloc_weight(data.len())?;
        a.gpu.write(buffer, 0, &data)?;
        let lent = a.gpu.lend(buffer, &mut b.gpu)?.ok_or("not lent")?;
        assert!(a.gpu.lend(buffer, &mut b.gpu)?.is_some());
        let keep = if owner_first {
            drop(a);
            (b, lent)
        } else {
            drop(b);
            (a, buffer)
        };
        let (mut e, id) = keep;
        let arena = e.arena;
        let to = e.s.residual;
        let mut out = vec![0; 8192 * 4];
        if std::env::var("MOENET_TEST_BACKEND").as_deref() == Ok("cuda") {
            e.gpu.read(id, 4096 * 4, &mut out)?;
        } else {
            e.launch("half_copy", 32, 256, id, &[4096, to, 8192])?;
            e.gpu.read(arena, to as usize * 4, &mut out)?;
        }
        assert!(out == data[4096 * 4..][..out.len()]);
        assert!(e.gpu.write(id, 0, &data[..4]).is_err());
    }
    Ok(())
}

/// MTP with embeddings in system memory and with the target's output matrix
/// against MTP with its own copies. All bits must agree. With
/// MOENET_TEST_SECOND=1 also with the output matrices in halves on devices
/// 0 and 1.
#[test]
#[ignore = "requires idle native HIP or CUDA GPU and the published container"]
fn native_mtp_needs_no_copies() -> Result<()> {
    let env = |name: &str| std::env::var(name).map_err(|_| format!("set {name}"));
    let rad = moenet_reference::rad::Rad::open(&PathBuf::from(env("MOENET_RAD")?))?;
    let mut files = [Gguf::from_rad(rad, Family::Nano)?];
    let device: Value =
        serde_json::from_str(&env("MOENET_BLOCK_DEVICE")?).map_err(|e| e.to_string())?;
    let quick = std::env::var_os("MOENET_TEST_QUICK").is_some();
    let table = files[0].load_tensor("token_embd.weight", u64::MAX)?;
    let mut target = crate::stage::grouped_tests::engine(16)?;
    let shapes = draft_weights::shapes(Family::Nano)?;
    let shape = shapes.iter().find(|s| s.name == "output.weight").unwrap();
    let w = files[0].load_tensor("output.weight", u64::MAX)?;
    let (kind, rows) = device_rows(&w)?;
    let head = target.upload(shape, kind, &rows, None)?;
    let mut halves = None;
    if std::env::var_os("MOENET_TEST_SECOND").is_some() {
        let mut other = crate::stage::grouped_tests::engine_on(1, 16)?;
        let half = Shape {
            n: shape.n / 2,
            ..*shape
        };
        let (low, high) = rows.split_at(rows.len() / 2);
        let low = target.upload(&half, kind, low, None)?;
        let high = other.upload(&half, kind, high, None)?;
        halves = Some((other, low, high));
    }
    let mut expected = None;
    for (far, shared, split) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (true, true, false),
        (true, true, true),
    ] {
        if split && halves.is_none() {
            continue;
        }
        let mut p: Plan = serde_json::from_value(
            json!({"family":"nano","strategy":"mtp","device":device,"capacity":4096,"host_embeddings":far}),
        )
        .map_err(|e| e.to_string())?;
        p.target_head = shared;
        p.split_head = split;
        p.inside = true;
        p.prompt_rows = ROWS;
        p.select(Family::Nano)?;
        let mut file = files[0].mtp()?;
        let lent = match &mut halves {
            Some((other, low, high)) if split => vec![(&mut target, &*low), (other, &*high)],
            _ if shared => vec![(&mut target, &head)],
            _ => vec![],
        };
        let mut s = Session::load_beside(Family::Nano, &p, &mut file, lent, Engine::open)?;
        let mut out = vec![];
        propose(&table, 1, |r| {
            let other = halves.as_mut().filter(|_| split).map(|h| &mut h.0);
            s.round_with(r, other)?;
            out.push((
                s.proposal.as_ref().map(|p| p.tokens.clone()),
                s.read(s.hidden, r.depth * 3072)?,
            ));
            Ok(vec![])
        })?;
        // One confirmed row and three guesses per round, as while decoding.
        let mut times = vec![];
        for i in 0..if quick { 2 } else { 400 } {
            let round = Round {
                tokens: vec![5000 + 611 * i],
                states: table.row(0, 9000 + i as usize)?,
                pending: 900 + 433 * i,
                depth: 3,
            };
            let other = halves.as_mut().filter(|_| split).map(|h| &mut h.0);
            let v = s.round_with(&round, other)?;
            times.push(v["timing_ns"].as_u64().ok_or("no time")?);
            out.push((s.proposal.as_ref().map(|p| p.tokens.clone()), vec![]));
        }
        times.sort();
        println!(
            "host embeddings {far}, target matrix {shared}, in halves {split}: {} device bytes, three guesses median {} p10 {} us",
            s.device_bytes,
            times[times.len() / 2] / 1000,
            times[times.len() / 10] / 1000
        );
        drop(s);
        assert!(*expected.get_or_insert(out.clone()) == out);
    }
    Ok(())
}
