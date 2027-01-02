//! Which layers fit on a card, for a plan over several machines. It reads only
//! the headers of the model's files and never opens a card. The numbers are
//! those of `preflight`, which decides again when a worker starts.
use crate::{
    stage::{self, generate::answer::fits_without},
    Stage,
};
use moenet_reference::{gguf::Gguf, load::Limits, rad::Rad, Family, Result};
use serde::Deserialize;
use std::{
    collections::BTreeSet,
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
    /// The coordinator's first card: routed layer 0 brings the blocks before it.
    #[serde(default)]
    front: bool,
    /// The coordinator's last card keeps the blocks after the routed layers.
    #[serde(default)]
    tail: bool,
    /// Older callers always put the output matrix on the last card.
    head: Option<bool>,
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

/// Only a one-card Flash coordinator may keep zero routed blocks.
/// Later starts skip the dense prefix and cannot establish that the
/// coordinator can hold both borders and the output matrix.
fn tail_fits(
    family: Family,
    front: bool,
    ends: &[usize],
    mut fits: impl FnMut(usize, usize) -> bool,
) -> bool {
    let empty = ends.iter().enumerate().all(|(l, e)| l == *e);
    !crate::device_bounds::check_borders(
        family == Family::Flash,
        front,
        ends.first().copied().unwrap_or(0),
        empty,
    ) || fits(0, 0)
}

/// The question comes through standard input.
pub(super) fn run() -> Result<()> {
    let text = io::stdin().take(1 << 20);
    let q: Question =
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
    let present: BTreeSet<_> = files.iter().flat_map(Gguf::blocks).collect();
    let here = |first: usize, end: usize| (cut(first)..cut(end)).all(|b| present.contains(&b));
    // A worker may have the files of some layers only. The others aren't a
    // question of memory, and no reason to refuse those that are here.
    let some = !q.front && !q.tail && (0..routed.len()).any(|l| here(l, l + 1));
    let mut all = vec![];
    for &capacity in &q.capacities {
        for &max_rows in &q.rows {
            let limits = Limits {
                capacity,
                max_rows,
                max_rollback: q.rollback,
                max_bytes: u64::MAX,
            };
            let mut why = String::new();
            let mut fits = |first: usize, end: usize| {
                if some && !here(first, end) {
                    return false;
                }
                let begin = if q.front && first == 0 { 0 } else { cut(first) };
                let mut part = q.stage.clone();
                part.first = begin;
                part.end = if q.tail { family.blocks() } else { cut(end) };
                let stop = part.end;
                part.keep_helpers(|b| (begin..stop).contains(&b));
                let head = q.head.unwrap_or(q.tail);
                let fits = if q.tail || head {
                    let until = if q.tail { family.blocks() - 2 } else { stop };
                    fits_without(&mut part, cut(end)..until, head, family, &files, limits).map(drop)
                } else {
                    stage::preflight(&part, family, &files, limits).map(drop)
                };
                fits.map_err(|e| why = e).is_ok()
            };
            let ends = ends(routed.len(), &mut fits);
            if q.tail && !tail_fits(family, q.front, &ends, &mut fits) {
                return Err(why);
            }
            // Not a question of memory, so the owner should read it.
            if ends.iter().enumerate().all(|(l, e)| l == *e)
                && !q.tail
                && why != "insufficient device budget"
            {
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

#[test]
fn later_ranges_cannot_admit_a_borders_only_coordinator() {
    // A 6-unit prefix, 3-unit suffix/head and one unit per routed block.
    // Later starts fit even when the two dense ends alone exceed budget.
    for budget in [8, 9, 10] {
        let fits = |a: usize, b: usize| 6 * usize::from(a == 0) + 3 + (b - a) <= budget;
        let ranges = ends(3, fits);
        assert_eq!(ranges[1..], [3, 3]);
        assert_eq!(ranges[0], usize::from(budget == 10));
        assert_eq!(tail_fits(Family::Flash, true, &ranges, fits), budget >= 9);
    }
    let later = [0, 3, 3];
    let unexpected = |_, _| -> bool { panic!("this card cannot take a border-only assignment") };
    assert!(tail_fits(Family::Flash, false, &later, unexpected));
    assert!(tail_fits(Family::Nano, true, &later, unexpected));
    assert!(!tail_fits(Family::Nano, true, &[0, 1, 2], |_, _| false));
}
