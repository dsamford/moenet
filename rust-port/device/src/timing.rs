//! How fast this card is, for a plan over several machines: one stage of whole
//! layers, in large batches as in a long prompt and in short ones as in an
//! answer. Only the layers' own work counts, not the way to and from the card.
use super::Segment;
use crate::{lifetime, Result};
use moenet_reference::Config;
use std::time::{Duration, Instant};

/// Rows of a short batch: one token and three guesses.
pub(crate) const SHORT: usize = 4;
/// Short batches that count in one group, and those before them that don't.
/// The first ones still fill caches and raise the card's clock.
const SAMPLES: usize = 15;
const WARM: usize = 5;
/// Large batches fill the whole context so many times, after a first time that
/// doesn't count.
const PASSES: usize = 3;
/// Groups at most, and the rest between two.
const GROUPS: usize = 8;
const REST: Duration = Duration::from_millis(700);
/// A card waits between the large batches of a long prompt, here as many times
/// a batch's own time. Without that a card with a low power limit gets slower
/// than it ever is in a session.
const WAIT: u32 = 3;
/// A group is calm if the middle half of its times lies within this share of
/// the median. Two groups agree if their medians do.
const CALM: f64 = 0.1;
const AGREE: f64 = 0.05;

/// A group's time in ns, and how far its middle half spreads. The places in
/// the context take turns, and some kernels need longer at later ones. So each
/// place has its own median, and their mean counts.
fn group(ns: &[u64], places: usize) -> (u64, f64) {
    let medians: Vec<u64> = (0..places)
        .map(|p| {
            let mut at: Vec<u64> = ns.iter().skip(p).step_by(places).copied().collect();
            at.sort_unstable();
            at[(at.len() - 1) / 2]
        })
        .collect();
    let share = |(i, n): (usize, &u64)| *n as f64 / medians[i % places].max(1) as f64;
    let mut shares: Vec<f64> = ns.iter().enumerate().map(share).collect();
    shares.sort_unstable_by(f64::total_cmp);
    let at = |q: usize| shares[(shares.len() - 1) * q / 4];
    (medians.iter().sum::<u64>() / places as u64, at(3) - at(1))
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
pub(crate) fn measure(
    s: &mut Segment,
    rows: usize,
    input: &[f32],
    d: &Config,
) -> Result<Option<u64>> {
    let stride = d.width * d.streams;
    let input = input
        .get(..rows * stride)
        .ok_or("too few rows to measure")?;
    let (places, warm, samples) = match s.window.capacity as usize / rows {
        n if rows > SHORT => (n.max(1), n.max(1), n.max(1) * PASSES),
        _ => (1, WARM, SAMPLES),
    };
    let mut groups = vec![];
    while groups.len() < GROUPS {
        if !groups.is_empty() {
            std::thread::sleep(REST);
        }
        let mut times = vec![];
        s.reset()?;
        for i in 0..warm + samples {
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
            if i >= warm {
                times.push(time.as_nanos() as u64);
            }
            if rows > SHORT {
                std::thread::sleep(time * WAIT);
            }
        }
        // Reading checks that every number is finite.
        let out = s.download(rows * stride)?;
        s.recycle(out);
        groups.push(group(&times, places));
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
    assert_eq!(group(&[100; 15], 1), (100, 0.));
    // A few slow batches don't matter, many do.
    let with = |slow: usize| {
        let ns: Vec<u64> = (0..15).map(|i| if i < slow { 300 } else { 100 }).collect();
        group(&ns, 1)
    };
    assert_eq!(with(3), (100, 0.));
    assert!(with(6).1 > CALM);
    // Longer at later places isn't restless.
    let later: Vec<u64> = (0..24).map(|i| 100 + 20 * (i % 8)).collect();
    assert_eq!(group(&later, 8), (170, 0.));
    assert!(group(&later, 1).1 > CALM);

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
