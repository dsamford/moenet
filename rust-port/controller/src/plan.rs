//! Which worker gets which layers. The search is the engine library's. Its
//! result is checked by proven rules, and memory again by each engine.
use crate::{
    class::{self, Way},
    offer::{block, Speed},
    session_rules::{complete, Part},
    Result,
};
use moenet_reference::{
    hierarchy::{Cost, Endpoint, Format, Formats, Machine, NanoRequest, Pipeline, Quote, Topology},
    Family,
};
use serde::{Deserialize, Serialize};

/// Most workers in one chain.
const MOST: usize = 8;

/// Measured between the coordinator and one worker.
#[derive(Clone, Copy, Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Link {
    pub rtt_ms: f64,
    pub up_mbps: f64,
    pub down_mbps: f64,
}

#[derive(Clone)]
pub struct Card {
    /// For each layer, where the longest range from there ends that fits.
    pub ends: Vec<usize>,
    pub speed: Speed,
}

pub struct Remote {
    /// The chain uses all of them or none.
    pub cards: Vec<Card>,
    pub link: Link,
    pub way: Way,
    pub required: bool,
}

/// Blocks [first, end) for remote number `worker`.
#[derive(Clone, PartialEq, Debug)]
pub struct Range {
    pub worker: usize,
    pub first: usize,
    pub end: usize,
    /// Where each next card of the worker begins.
    pub cuts: Vec<usize>,
}

pub struct Plan {
    /// Where each next card of the coordinator begins.
    pub cuts: Vec<usize>,
    pub ranges: Vec<Range>,
    pub round_ms: f64,
    pub batch_ms: f64,
}

/// Prompt rows in one message between the engines.
pub const FRAME: u32 = 16;

/// The same input gives the same plan. The engine sends tiles of `rows` prompt
/// rows and has at most `frames` messages on the way to a worker. An answer
/// has batches of `decode_rows`. This machine keeps at least the first
/// `local_minimum` layers.
pub fn choose(family: Family, local: &[Card], remotes: &[Remote], rows: u32, frames: u32, decode_rows: usize, local_minimum: usize) -> Result<Plan> {
    let cards = |id: u32| if id == 0 { local } else { &remotes[id as usize - 1].cards };
    let most = |c: &Card, first: usize| c.ends.get(first).copied().unwrap_or(0);
    let mut links = vec![];
    let mut machines = vec![];
    let mut required = vec![];
    for (id, r) in (1..).zip(remotes) {
        let Link { rtt_ms, up_mbps, down_mbps } = r.link;
        let format = match r.way.format {
            class::Format::Int8 => Format::Int8,
            class::Format::Float32 => Format::Float32,
        };
        let formats = Formats { prefill: format, decode: format };
        links.push(Endpoint { id, local: r.way.local, rtt_ms, up_mbps, down_mbps, formats });
        machines.push(Machine { id, cards: r.cards.len(), tail: false });
        if r.required {
            required.push(id);
        }
    }
    // Whole tiles, and the planner counts up to 16.
    let depth = (frames.saturating_mul(FRAME) / rows.max(1)).clamp(1, 16) as usize;
    let request = NanoRequest {
        coordinator: Machine { id: 0, cards: local.len(), tail: false },
        machines: &machines,
        required: &required,
        fixed: None,
        incumbent: None,
        most: MOST,
        pipeline: Pipeline { rows: rows as usize, tile: decode_rows, depth, head: false },
    };
    // `speed` is per 16 rows.
    let batches = f64::from(rows) / f64::from(FRAME);
    let quote = |id: u32, at: usize, r: std::ops::Range<usize>| {
        // The helpers of this machine's first card serve these layers.
        if id == 0 && at == 0 && r.end < local_minimum {
            return None;
        }
        let (c, n) = (&cards(id)[at], r.len() as f64);
        let prefill_ms = n * c.speed.prompt * batches;
        Some(Quote {
            // Only whether it fits. The engine has compared the bytes.
            need: r.end as u64,
            budget: most(c, r.start) as u64,
            fetch: 0,
            cost: Cost { decode_ms: n * c.speed.answer, prefill_ms, service_ms: prefill_ms },
        })
    };
    let chain = Topology::new(&links, &[])?
        .choose_family(family, &request, quote, |_| true)
        .map_err(|_| misfit(family, local, remotes))?;
    let each = std::iter::once(0).chain(chain.route.iter().copied());
    let each: Vec<(u32, &Card)> = each.flat_map(|id| cards(id).iter().map(move |c| (id, c))).collect();
    let mut at = 0;
    let mut parts = vec![];
    for ((_, card), n) in each.iter().zip(&chain.counts) {
        parts.push(Part { first: at, end: at + n, most: most(card, at) });
        at += n;
    }
    // A coordinator with the borders only still owns the dense ends and the
    // head. The verified chain then starts at the first worker's layer.
    let empty = family == Family::Flash && chain.counts.first() == Some(&0);
    let routed = parts.iter().skip(usize::from(empty)).copied().collect();
    if chain.counts.len() != each.len() || !complete(&routed, family.routed().len()) {
        return Err("the planner's result is not a complete chain".into());
    }
    let cut = |l| block(family, l).ok_or("a cut outside the model");
    let (mut cuts, mut ranges) = (vec![], Vec::<Range>::new());
    for (i, ((id, _), p)) in each.iter().zip(&parts).enumerate() {
        let (first, end) = (cut(p.first)?, cut(p.end)?);
        if *id == 0 {
            if i > 0 {
                cuts.push(first);
            }
        } else if each[i - 1].0 == *id {
            let r = ranges.last_mut().ok_or("no range")?;
            r.cuts.push(first);
            r.end = end;
        } else {
            ranges.push(Range { worker: *id as usize - 1, first, end, cuts: vec![] });
        }
    }
    Ok(Plan {
        cuts,
        ranges,
        round_ms: chain.timing.round_ms,
        batch_ms: chain.timing.batch_ms / batches,
    })
}

/// A worker isn't connected, for example because it still tests its card, or
/// nobody has some blocks, or another program fills a card here. That isn't a
/// failed start: a worker may still come, and memory gets free.
#[derive(Debug)]
pub struct Absent(pub String);

impl std::fmt::Display for Absent {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Absent {}

/// Why there is no chain, with what the owner can change.
fn misfit(family: Family, local: &[Card], remotes: &[Remote]) -> crate::Error {
    // One card goes on where the one before ends.
    let end = |cards: &[Card], first: usize| cards.iter().fold(first, |l, c| c.ends.get(l).copied().unwrap_or(l).max(l));
    // This machine is always the first one. A worker may have only some files.
    let all = family.routed().len();
    let has = |l: usize| l < end(local, 0) || remotes.iter().flat_map(|r| &r.cards).any(|c| c.ends.get(l).is_some_and(|e| *e > l));
    let missing: Vec<usize> = (0..all).filter(|l| !has(*l)).collect();
    if !missing.is_empty() && !remotes.is_empty() {
        let runs = missing.chunk_by(|a, b| a + 1 == *b).filter_map(|r| {
            let (first, next) = (block(family, r[0])?, block(family, r[r.len() - 1] + 1)?);
            Some(if first + 1 == next { first.to_string() } else { format!("{first}-{}", next - 1) })
        });
        return Absent(format!(
            "nobody here can take the blocks {}. This machine can hold the first {} of {all} routed layers, and no connected worker offers these blocks. It may lack their files or the memory",
            runs.collect::<Vec<_>>().join(", "), end(local, 0)
        )).into();
    }
    let longest = |cards: &[Card]| (0..all).map(|l| end(cards, l) - l).max().unwrap_or(0);
    let others: Vec<_> = remotes.iter().map(|r| longest(&r.cards).to_string()).collect();
    format!(
        "the layers don't fit on the connected cards. This machine can hold the first {} of {} routed layers, the workers at most {}. A higher `budget_mib` or a smaller `tile` in `serve.plan` leaves more room for them",
        end(local, 0), all, others.join(" + ")
    )
    .into()
}

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;
