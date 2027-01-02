//! `layers PLAN.json NEW_DIR [REFERENCE_DIR]`: time every block of a stage
//! alone, as `steps` does, and keep what it returns. With the folder of an
//! earlier run, on a card of any maker, each block gets the input that it had
//! there and its output is compared row by row. So one slow or wrong kernel
//! shows in its own block and not in all that follow. The report names the
//! card and kernels, but no path, address, serial number or host name.
use super::*;
use serde_json::{json, Value};

const WIDTHS: [usize; 3] = [1, 4, 16];
/// Steps at the start that aren't timed, as in `steps`.
const WARM: usize = 20;
const MOST: usize = 400;

fn output(dir: &Path, block: usize) -> PathBuf {
    dir.join(format!("block-{block:02}.f32"))
}

fn read(path: &Path, words: usize) -> Result<Vec<f32>> {
    let file = File::open(path).map_err(|_| "missing output of a block")?;
    if file.metadata().map_err(|_| "cannot stat output")?.len() != words as u64 * 4 {
        return Err("the folders hold different numbers of rows".into());
    }
    let mut x = Vec::new();
    Source::Residual(file).tile(&[0], 1, words, &mut x)?;
    Ok(x)
}

/// Relative error of the median and the worst row, and the largest difference.
fn distance(a: &[f32], b: &[f32], stride: usize) -> [f64; 3] {
    let mut most = 0f64;
    let mut rows = Vec::new();
    for (a, b) in a.chunks_exact(stride).zip(b.chunks_exact(stride)) {
        let (mut error, mut size) = (0f64, 0f64);
        for (&a, &b) in a.iter().zip(b) {
            let d = f64::from(a) - f64::from(b);
            most = most.max(d.abs());
            error += d * d;
            size += f64::from(b).powi(2);
        }
        rows.push((error / size.max(f64::MIN_POSITIVE)).sqrt());
    }
    rows.sort_unstable_by(f64::total_cmp);
    [rows[rows.len() / 2], rows[rows.len() - 1], most]
}

fn median(v: &mut [u128]) -> f64 {
    v.sort_unstable();
    v[v.len() / 2] as f64 / 1e6
}

pub(crate) fn run(path: &Path, dir: &Path, reference: Option<&Path>) -> Result<()> {
    let (p, attention) = read_plan(path.to_str().ok_or("plan path is not text")?)?;
    if let Some(kind) = attention {
        r9700::attention(kind)?;
    }
    let f = family(&p)?;
    topology(&p, f)?;
    let d = f.config();
    let stride = d.width * d.streams;
    let rows = p.tokens.len();
    let [stage] = p.stages.as_slice() else {
        return Err("the block comparison needs one stage".into());
    };
    if p.logits || p.input.is_some() || p.tile < 16 || !(WARM * 2..=4096).contains(&rows) {
        return Err("the block comparison needs block 0, no logits, a tile of 16 or more and 40 to 4096 tokens".into());
    }
    let mut widths = WIDTHS.to_vec();
    if p.tile > 16 {
        widths.push(p.tile);
    }
    let theirs = match reference {
        Some(r) => {
            let text = std::fs::read(r.join("report.json")).map_err(|_| "missing report.json")?;
            let v: Value = serde_json::from_slice(&text).map_err(|e| e.to_string())?;
            if v["family"] != p.family.as_str() || v["tokens"] != json!(p.tokens) {
                return Err("the reference ran other tokens or another model".into());
            }
            Some(v)
        }
        None => None,
    };
    std::fs::create_dir(dir).map_err(|_| "expected a fresh folder")?;
    let mut files = checkpoints(&p)?;
    let mut input = Vec::new();
    Source::Embedding(load::global(&mut files, "token_embd.weight", 4 << 30)?)
        .tile(&p.tokens, d.streams, stride, &mut input)?;
    let limits = Limits {
        capacity: p.capacity,
        max_rows: p.tile,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    let heads: Vec<_> = widths.iter().map(|n| format!("{n:>8}")).collect();
    let mut blocks = Vec::new();
    for block in 0..stage.end {
        let stage = stage.only(block)?;
        let mut segment = Segment::new(&stage, f, &mut files, limits, false, &mut BTreeSet::new())?;
        if block == 0 {
            println!("card: {}", segment.card());
            println!("kernels: {}", segment.kernels());
            println!("system: {}", std::env::consts::OS);
            if let Some(v) = &theirs {
                println!("reference: {}, {}", v["card"], v["kernels"]);
            }
            println!("median ms per step at these rows; error = relative to the reference, median and worst row");
            println!(
                "block  {}{}",
                heads.join(""),
                if theirs.is_some() {
                    format!(
                        "  reference {}     error     worst   largest",
                        heads.join("")
                    )
                } else {
                    String::new()
                }
            );
        }
        let mut times = Vec::new();
        let mut kept: Option<Vec<f32>> = None;
        let mut same = true;
        // The widest first. Its output covers every row.
        for &n in widths.iter().rev() {
            segment.reset()?;
            let mut out = Vec::new();
            let mut spent = Vec::new();
            let count = if kept.is_none() { usize::MAX } else { MOST };
            for (i, x) in input.chunks(n * stride).take(count).enumerate() {
                lifetime::boundary()?;
                let start = Instant::now();
                let y = Segment::pipeline(std::slice::from_mut(&mut segment), i * n, x)?;
                // A short prompt has too few wide steps to drop any.
                if i >= WARM.min(rows / n / 2) && x.len() == n * stride {
                    spent.push(start.elapsed().as_nanos());
                }
                out.extend_from_slice(&y);
                segment.recycle(y);
            }
            if spent.is_empty() {
                return Err("the plan needs more tokens than one tile".into());
            }
            times.insert(0, median(&mut spent));
            if let Some(kept) = &kept {
                same &= out
                    .iter()
                    .zip(kept)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
            } else {
                kept = Some(out);
            }
        }
        let out = kept.ok_or("no output")?;
        if !out.iter().all(|v| v.is_finite()) {
            return Err("nonfinite output".into());
        }
        let bytes: Vec<_> = out.iter().copied().flat_map(f32::to_le_bytes).collect();
        std::fs::write(output(dir, block), &bytes).map_err(|_| "output write failed")?;
        let show = |v: &[f64]| v.iter().map(|t| format!("{t:>8.3}")).collect::<String>();
        let mut line = format!("{block:>5}  {}", show(&times));
        let mut entry = json!({"block":block,"rows":widths,"ms":times,"same_at_all_rows":same});
        input = if let (Some(r), Some(v)) = (reference, &theirs) {
            let expected = read(&output(r, block), rows * stride)?;
            let [middle, worst, most] = distance(&out, &expected, stride);
            let old: Vec<f64> = widths
                .iter()
                .map(|n| {
                    let b = &v["blocks"][block];
                    let at = b["rows"].as_array()?.iter().position(|x| x == n)?;
                    b["ms"][at].as_f64()
                })
                .map(|x| x.unwrap_or(f64::NAN))
                .collect();
            line += &format!(
                "            {}{middle:>10.1e}{worst:>10.1e}{most:>10.1e}",
                show(&old)
            );
            entry["error"] = json!({"median":middle,"worst":worst,"largest":most});
            expected
        } else {
            out
        };
        println!("{line}{}", if same { "" } else { "  differs by rows" });
        blocks.push(entry);
        segment.audit()?;
        let report = json!({"family":p.family,"tokens":p.tokens,"card":segment.card(),"kernels":segment.kernels(),"blocks":blocks});
        std::fs::write(dir.join("report.json"), report.to_string())
            .map_err(|_| "report write failed")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_distance_finds_the_one_bad_row() {
        let b = [3f32, 4., 3., 4., 3., 4.];
        let mut a = b;
        assert_eq!(distance(&a, &b, 2), [0.; 3]);
        a[5] = 4.5;
        let [middle, worst, most] = distance(&a, &b, 2);
        assert_eq!((middle, most), (0., 0.5));
        assert!((worst - 0.1).abs() < 1e-12);
    }
}
