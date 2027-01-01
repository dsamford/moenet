//! Two sequences one after the other in the same stages, with overlapped
//! prompts, against stages that have just been loaded.
use super::*;
use moenet_reference::rad::Rad;

const TILE: usize = 4;

struct Lab {
    plan: Vec<Stage>,
    file: Gguf,
    rows: usize,
}
impl Lab {
    fn stages(&mut self) -> Result<Vec<Segment>> {
        let limits = Limits {
            capacity: 4096,
            max_rows: TILE,
            max_rollback: 7,
            max_bytes: u64::MAX,
        };
        let mut used = BTreeSet::new();
        let mut out = vec![];
        for s in &self.plan {
            let files = std::slice::from_mut(&mut self.file);
            out.push(Segment::new(
                s,
                Family::Nano,
                files,
                limits,
                true,
                &mut used,
            )?);
        }
        Segment::connect(&mut out)?;
        Ok(out)
    }
}

/// Every output of `x`, whose first row is at `from`.
fn serial(s: &mut [Segment], from: usize, x: &[f32], stride: usize) -> Result<Vec<f32>> {
    let mut out = vec![];
    for (i, x) in x.chunks(TILE * stride).enumerate() {
        out.extend(Segment::pipeline(s, from + i * TILE, x)?);
    }
    Ok(out)
}

fn overlapped(s: &mut [Segment], from: usize, x: &[f32], stride: usize) -> Result<Vec<f32>> {
    let mut tiles = x.chunks(TILE * stride).enumerate();
    let mut out = vec![];
    let next = |mut input: Vec<f32>| {
        Ok(tiles.next().map(|(i, x)| {
            input.clear();
            input.extend_from_slice(x);
            (from + i * TILE, input)
        }))
    };
    let done = |_: &mut Segment, at: usize, rows: Vec<f32>| {
        assert_eq!(at, from + out.len() / stride);
        out.extend_from_slice(&rows);
        Ok(rows)
    };
    Segment::overlap(s, next, done)?;
    Ok(out)
}

fn clear(s: &mut [Segment]) -> Result<()> {
    s.iter_mut().try_for_each(Segment::clear)
}

// MOENET_TEST_PLAN: a Nano plan whose first shard also holds the embeddings.
// Everything up to a tile of full length has the same row counts in both runs.
#[test]
#[ignore = "requires the devices of a plan and its weights"]
fn native_sequences_leave_nothing_behind() -> Result<()> {
    let path = std::env::var("MOENET_TEST_PLAN").map_err(|_| "set MOENET_TEST_PLAN")?;
    let text = std::fs::read(path).map_err(|e| e.to_string())?;
    let read = |e: serde_json::Error| e.to_string();
    let plan: serde_json::Value = serde_json::from_slice(&text).map_err(read)?;
    let file = plan["shards"][0]["file"].as_str().ok_or("no shard")?;
    let file = std::path::Path::new(file);
    let file = match Rad::magic(file)? {
        true => Gguf::from_rad(Rad::open(file)?, Family::Nano)?,
        false => Gguf::open(file)?,
    };
    let plan = serde_json::from_value(plan["stages"].clone()).map_err(read)?;
    let mut lab = Lab {
        plan,
        file,
        rows: 4 * TILE + 3,
    };
    let d = Family::Nano.config();
    let stride = d.width * d.streams;
    let files = std::slice::from_mut(&mut lab.file);
    let table = load::global(files, "token_embd.weight", 4 << 30)?;
    let prompt = |first: usize| -> Result<Vec<f32>> {
        let mut x = vec![0.; lab.rows * stride];
        for (i, row) in x.chunks_exact_mut(stride).enumerate() {
            for (v, out) in table
                .row(0, first + 37 * i)?
                .iter()
                .zip(row.chunks_exact_mut(d.streams))
            {
                out.fill(*v);
            }
        }
        Ok(x)
    };
    let (a, b, c) = (prompt(1000)?, prompt(70_000)?, prompt(120_000)?);
    let cut = 2 * TILE;

    // The reference for `b` is the first sequence of new stages.
    let mut fresh = lab.stages()?;
    let b0 = serial(&mut fresh, 0, &b, stride)?;
    clear(&mut fresh)?;
    let a0 = serial(&mut fresh, 0, &a, stride)?;
    drop(fresh);
    // To compare layouts, whose bits may differ.
    if let Ok(path) = std::env::var("MOENET_TEST_OUT") {
        std::fs::write(path, [raw(&b0), raw(&a0)].concat()).map_err(|e| e.to_string())?;
    }

    let same = |x: &[f32], y: &[f32], what: &str| {
        let wrong = |(x, y): (&[f32], &[f32])| raw(x) != raw(y);
        let rows = x.chunks(stride).zip(y.chunks(stride));
        let wrong: Vec<_> = rows
            .enumerate()
            .filter(|r| wrong(r.1))
            .map(|r| r.0)
            .collect();
        println!("{what}: {} rows, different {wrong:?}", x.len() / stride);
        wrong.is_empty() && x.len() == y.len()
    };
    let mut ok = true;
    let mut s = lab.stages()?;
    let a1 = overlapped(&mut s, 0, &a, stride)?;
    ok &= same(&a1, &a0, "overlapped, new stages");
    clear(&mut s)?;
    let b1 = overlapped(&mut s, 0, &b, stride)?;
    ok &= same(&b1, &b0, "overlapped, after another sequence");
    clear(&mut s)?;
    let b2 = serial(&mut s, 0, &b, stride)?;
    ok &= same(&b2, &b0, "serial, after the same sequence");

    // A conversation goes back to a saved place and continues differently.
    clear(&mut s)?;
    let (head, rest) = a.split_at(cut * stride);
    let a2 = overlapped(&mut s, 0, head, stride)?;
    ok &= same(&a2, &a0[..head.len()], "before the saved place");
    let saved: Vec<_> = s.iter_mut().map(Segment::save).collect::<Result<_>>()?;
    overlapped(&mut s, cut, &c[..c.len() - cut * stride], stride)?;
    for (s, saved) in s.iter_mut().zip(&saved) {
        s.restore(saved)?;
    }
    let a3 = overlapped(&mut s, cut, rest, stride)?;
    ok &= same(&a3, &a0[head.len()..], "overlapped, after a restore");
    for (s, saved) in s.iter_mut().zip(&saved) {
        s.restore(saved)?;
    }
    let a4 = serial(&mut s, cut, rest, stride)?;
    ok &= same(&a4, &a0[head.len()..], "serial, after a restore");
    assert!(ok, "a sequence changed the next one");
    Ok(())
}
