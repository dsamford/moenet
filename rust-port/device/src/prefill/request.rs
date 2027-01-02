//! Time of the batches of one request by their number of rows, for the
//! planner. A line for the log once the request is over.
use std::{collections::BTreeMap, time::Duration};

/// Batches of answers have at most so many rows.
const SHORT: u32 = 16;
/// Values that count for each size. The median of so many is steady.
const MOST: usize = 4096;

#[derive(Default)]
pub(super) struct Request {
    /// How many, and the times in us of the first ones.
    sizes: BTreeMap<u32, (u64, Vec<u32>)>,
    answering: bool,
}

impl Request {
    pub(super) fn batch(&mut self, rows: u32, time: Duration) {
        // Every prompt follows the answer before it.
        if rows > SHORT && self.answering {
            self.end();
        }
        self.answering |= rows <= SHORT;
        let (count, times) = self.sizes.entry(rows).or_default();
        *count += 1;
        if times.len() < MOST {
            times.push(time.as_micros().clamp(1, u32::MAX.into()) as u32);
        }
    }

    fn line(&mut self) -> Option<String> {
        self.answering = false;
        let all = std::mem::take(&mut self.sizes)
            .into_iter()
            .map(|(rows, (count, mut us))| {
                us.sort_unstable();
                format!(",{rows}:{count}:{}", us[us.len() / 2])
            });
        let all = all.collect::<String>();
        (!all.is_empty()).then(|| format!("segment_request{all}"))
    }

    fn end(&mut self) {
        if let Some(line) = self.line() {
            eprintln!("{line}");
        }
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        self.end();
    }
}

#[test]
fn a_prompt_after_an_answer_begins_a_request() {
    let us = Duration::from_micros;
    let mut r = Request::default();
    assert_eq!(r.line(), None);
    for (rows, time) in [
        (512, 90),
        (512, 70),
        (512, 80),
        (100, 9),
        (4, 5),
        (1, 3),
        (4, 7),
    ] {
        r.batch(rows, us(time));
    }
    assert!(r.answering);
    assert_eq!(
        r.line().unwrap(),
        "segment_request,1:1:3,4:2:7,100:1:9,512:3:80"
    );
    assert!(!r.answering && r.sizes.is_empty());
}
