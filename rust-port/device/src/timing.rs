//! How fast this card is, for a plan over several machines: one stage of whole
//! layers, in large batches as in a long prompt and in short ones as in an
//! answer. Only the layers' own work counts, not the way to and from the card.
use super::Segment;
use crate::{lifetime, Result};
use moenet_reference::Config;
use std::time::{Duration, Instant};

/// Rows of a short batch: one token and three guesses.
pub(crate) const SHORT: usize = 4;
/// Batches that count in one group, and those before them that don't. The
/// first ones still fill caches and raise the card's clock.
const SAMPLES: usize = 15;
const WARM: usize = 5;
/// Groups at most, and the rest between two.
const GROUPS: usize = 8;
const REST: Duration = Duration::from_millis(700);
/// A group is calm if the middle half of its times lies within this share of
/// the median. Two groups agree if their medians do.
const CALM: f64 = 0.1;
const AGREE: f64 = 0.05;

/// Median of a group in ns, and how far its middle half spreads.
fn group(mut ns: Vec<u64>) -> (u64, f64) {
    ns.sort_unstable();
    let at = |q: usize| ns[(ns.len() - 1) * q / 4];
    (at(2), (at(3) - at(1)) as f64 / at(2).max(1) as f64)
}

/// Other work on a card only ever makes it slower. So the two fastest calm
/// groups count, and only if they agree. Steady work of another program stays
/// unnoticed.
fn settled(groups: &[(u64, f64)]) -> Option<u64> {
    let mut calm: Vec<u64> = groups.iter().filter(|g| g.1 <= CALM).map(|g| g.0).collect();
    calm.sort_unstable();
    // A restless group that was clearly faster shows what was missed.
    let fastest = groups.iter().map(|g| g.0).min()?;
    let [a, b, ..] = calm[..] else { return None };
    let near = |v: u64| (v - fastest) as f64 <= AGREE * fastest as f64;
    (near(a) && near(b)).then_some(a)
}

/// ns of one batch. None: the times never settled.
pub(crate) fn measure(s: &mut Segment, rows: usize, input: &[f32], d: &Config) -> Result<Option<u64>> {
    let stride = d.width * d.streams;
    let input = input.get(..rows * stride).ok_or("too few rows to measure")?;
    let mut groups = vec![];
    while groups.len() < GROUPS {
        if !groups.is_empty() {
            std::thread::sleep(REST);
        }
        let mut times = vec![];
        for i in 0..WARM + SAMPLES {
            lifetime::boundary()?;
            if (s.window.capacity - s.window.end) < rows as u32 {
                s.reset()?;
            }
            let pos = s.window.end as usize;
            s.accepts(pos, input, stride)?;
            s.upload_input(pos, rows, input)?;
            s.ctx.gpu.finish()?;
            let start = Instant::now();
            s.run_layers(pos, rows, None)?;
            s.ctx.gpu.finish()?;
            let time = start.elapsed();
            if !s.window.append(pos as u32, rows as u32) {
                return Err("inconsistent cursor while measuring".into());
            }
            if i >= WARM {
                times.push(time.as_nanos() as u64);
            }
        }
        // Reading checks that every number is finite.
        let out = s.download(rows * stride)?;
        s.recycle(out);
        groups.push(group(times));
        let (ns, spread) = groups[groups.len() - 1];
        eprintln!("speed_group,{rows},{ns},{spread:.3}");
        if let Some(ns) = settled(&groups) {
            return Ok(Some(ns));
        }
    }
    Ok(None)
}

#[test]
fn only_calm_groups_that_agree_count() {
    assert_eq!(group(vec![100; 15]), (100, 0.));
    // A few slow batches don't matter, many do.
    let with = |slow: usize| group((0..15).map(|i| if i < slow { 300 } else { 100 }).collect());
    assert_eq!(with(3), (100, 0.));
    assert!(with(6).1 > CALM);

    assert_eq!(settled(&[]), None);
    assert_eq!(settled(&[(100, 0.)]), None);
    assert_eq!(settled(&[(100, 0.01), (103, 0.02)]), Some(100));
    assert_eq!(settled(&[(100, 0.01), (120, 0.02)]), None);
    assert_eq!(settled(&[(100, 0.3), (103, 0.3)]), None);
    // Another program that stops: the later, faster groups count.
    assert_eq!(settled(&[(200, 0.), (100, 0.01), (101, 0.)]), Some(100));
    // And one that starts doesn't make two slow groups right.
    assert_eq!(settled(&[(100, 0.01), (200, 0.), (201, 0.)]), None);
    assert_eq!(settled(&[(100, 0.4), (200, 0.), (201, 0.)]), None);
}
