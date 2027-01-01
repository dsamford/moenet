//! Which layers fit on a card, for a plan over several machines. It reads only
//! the headers of the model's files and never opens a card. The numbers are
//! those of `preflight`, which decides again when a worker starts.
use crate::{stage, Stage};
use moenet_reference::{gguf::Gguf, load::Limits, rad::Rad, Family, Result};
use serde::Deserialize;
use std::{
    io::{self, Read},
    path::PathBuf,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Question {
    family: String,
    shards: Vec<PathBuf>,
    /// The card and its helpers. `first` and `end` are ignored.
    stage: Stage,
    capacities: Vec<usize>,
    /// Most rows at once.
    rows: Vec<usize>,
    rollback: usize,
}

/// `ends[l]` is the largest end of a range of routed layers that begins with
/// layer `l` and fits, or `l` itself if not even that layer does.
fn ends(layers: usize, mut fits: impl FnMut(usize, usize) -> bool) -> Vec<usize> {
    let mut end = 0;
    (0..layers)
        .map(|first| {
            // Mostly, a part of a range that fits also fits.
            while end > first && !fits(first, end) {
                end -= 1;
            }
            end = end.max(first);
            while end < layers && fits(first, end + 1) {
                end += 1;
            }
            end
        })
        .collect()
}

/// The question comes through standard input.
pub(super) fn run() -> Result<()> {
    let text = io::stdin().take(1 << 20);
    let mut q: Question =
        serde_json::from_reader(text).map_err(|e| format!("invalid question: {e}"))?;
    let family = match q.family.as_str() {
        "nano" => Family::Nano,
        "flash" => Family::Flash,
        _ => return Err("unknown family".into()),
    };
    if q.capacities.is_empty() || q.rows.is_empty() || q.capacities.len() * q.rows.len() > 64 {
        return Err("expected 1 to 64 pairs of capacity and rows".into());
    }
    let files = q.shards.iter().map(|f| {
        if Rad::magic(f)? {
            Gguf::from_rad(Rad::open(f)?, family)
        } else {
            Gguf::open(f)
        }
    });
    let files = files.collect::<Result<Vec<_>>>()?;
    let routed = family.routed();
    let cut = |l: usize| routed.get(l).copied().unwrap_or(family.blocks() - 2);
    let mut all = vec![];
    for &capacity in &q.capacities {
        for &max_rows in &q.rows {
            let limits = Limits { capacity, max_rows, max_rollback: q.rollback, max_bytes: u64::MAX };
            let mut why = String::new();
            let ends = ends(routed.len(), |first, end| {
                (q.stage.first, q.stage.end) = (cut(first), cut(end));
                match stage::preflight(&q.stage, family, &files, limits) {
                    Ok(_) => true,
                    Err(e) => { why = e; false }
                }
            });
            // Not a question of memory, so the owner should read it.
            if ends.iter().enumerate().all(|(l, e)| l == *e) && why != "insufficient device budget" {
                return Err(why);
            }
            all.push(serde_json::json!({"capacity": capacity, "rows": max_rows, "ends": ends}));
        }
    }
    println!("{}", serde_json::json!({ "reach": all }));
    Ok(())
}

#[test]
fn longest_ranges() {
    let need = [3, 1, 1, 9, 2, 2];
    let fits = |a: usize, b: usize| need[a..b].iter().sum::<i32>() <= 5;
    assert_eq!(ends(6, fits), [3, 3, 3, 3, 6, 6]);
}
