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
                active.feed(t, x, width, 99, depth)?;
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
