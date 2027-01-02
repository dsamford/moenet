//! Where the time of an answer goes on the coordinator. These are wall times
//! of the one thread that computes answers, so they are kept in the thread.
//! The prompt and the output are counted separately.
use std::{
    cell::RefCell,
    time::{Duration, Instant},
};

/// Of one machine's link, for one answer.
#[derive(Default)]
struct Link {
    blocks: (u32, u32),
    /// Microseconds from the last row of a batch to its last result: the way
    /// there, the worker's computation, and the way back.
    batches: [Vec<u32>; 2],
}

/// Everything twice: for the prompt, then for the output.
#[derive(Default)]
struct Times {
    output: usize,
    card: [Duration; 2],
    convert: [Duration; 2],
    links: Vec<Link>,
    /// What the system had counted for this thread at the start of a phase.
    before: Option<[u64; 2]>,
    processor: [Option<[u64; 2]>; 2],
}

thread_local!(static TIMES: RefCell<Times> = RefCell::default());

fn change(f: impl FnOnce(&mut Times)) {
    TIMES.with(|t| f(&mut t.borrow_mut()));
}

/// Nanoseconds in which this thread ran, and in which it was ready to run but
/// had no processor. Only Linux counts them.
fn processor() -> Option<[u64; 2]> {
    let text = std::fs::read_to_string("/proc/thread-self/schedstat").ok()?;
    let mut all = text.split_whitespace().map(|n| n.parse().ok());
    Some([all.next()??, all.next()??])
}

/// A new answer.
pub(crate) fn start() {
    let before = processor();
    change(|t| {
        *t = Times {
            before,
            ..Times::default()
        }
    });
}

/// The prompt ends here, or the output.
pub(crate) fn next() {
    let now = processor();
    change(|t| {
        let spent = |(a, b): ([u64; 2], [u64; 2])| [0, 1].map(|i| b[i].saturating_sub(a[i]));
        t.processor[t.output] = t.before.zip(now).map(spent);
        (t.before, t.output) = (now, 1);
    });
}

/// A step that waits for a card here.
pub(crate) fn card<T>(step: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = step();
    computed(start.elapsed());
    result
}

/// A card here had work for so long, while this thread did something else.
pub(crate) fn computed(time: Duration) {
    change(|t| t.card[t.output] += time);
}

/// Rows become bytes for a machine, or its bytes become rows.
pub(crate) fn convert<T>(step: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = step();
    change(|t| t.convert[t.output] += start.elapsed());
    result
}

pub(crate) fn batch(blocks: (u32, u32), time: Duration) {
    let time = u32::try_from(time.as_micros()).unwrap_or(u32::MAX);
    change(|t| {
        let at = t.links.iter().position(|l| l.blocks == blocks);
        let at = at.unwrap_or_else(|| {
            t.links.push(Link {
                blocks,
                ..Link::default()
            });
            t.links.len() - 1
        });
        t.links[at].batches[t.output].push(time);
    });
}

/// How many there are, the middle one, and the one that nine tenths don't exceed.
fn summary(mut all: Vec<u32>) -> [u32; 3] {
    all.sort_unstable();
    let at = |tenths: usize| {
        let rank = (all.len() * tenths).div_ceil(10);
        all.get(rank.saturating_sub(1)).copied().unwrap_or(0)
    };
    [all.len() as u32, at(5), at(9)]
}

/// The answer's lines for the log, in microseconds. None without a remote
/// machine.
pub(crate) fn lines() -> Vec<String> {
    let t = TIMES.with(|t| t.take());
    if t.links.is_empty() {
        return vec![];
    }
    let [a, b] = [0, 1].map(|i| {
        let [ran, waited] = t.processor[i].map_or([String::new(), String::new()], |p| {
            p.map(|ns| (ns / 1000).to_string())
        });
        let (card, convert) = (t.card[i].as_micros(), t.convert[i].as_micros());
        format!("{card},{convert},{ran},{waited}")
    });
    let mut all = vec![format!("answer_times,{a},{b}")];
    for l in t.links {
        let [[n, mid, slow], [m, middle, slowest]] = l.batches.map(summary);
        let (first, end) = l.blocks;
        all.push(format!(
            "link_times,{first},{end},{n},{mid},{slow},{m},{middle},{slowest}"
        ));
    }
    all
}

#[test]
fn an_answer_has_its_own_times_for_prompt_and_output() {
    let ms = Duration::from_millis;
    start();
    (1..=20).for_each(|i| batch((18, 38), ms(i)));
    computed(ms(7));
    next();
    batch((18, 38), ms(50));
    batch((3, 9), ms(4));
    next();
    let all = lines();
    assert!(all[0].starts_with("answer_times,7000,0,"), "{all:?}");
    assert_eq!(all[0].split(',').count(), 9);
    assert_eq!(all[1], "link_times,18,38,20,10000,18000,1,50000,50000");
    assert_eq!(all[2], "link_times,3,9,0,0,0,1,4000,4000");
    // Nothing is left for the next one, and a local model says nothing.
    start();
    computed(ms(1));
    assert!(lines().is_empty());
}
