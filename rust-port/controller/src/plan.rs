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
    pub card: Card,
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
}

pub struct Plan {
    pub ranges: Vec<Range>,
    pub round_ms: f64,
    pub batch_ms: f64,
}

/// The same input gives the same plan. Price a single tile in flight as a
/// conservative estimate. The engine negotiates live credits independently.
pub fn choose(family: Family, local: &Card, remotes: &[Remote], rows: u32, decode_rows: usize, local_minimum: usize) -> Result<Plan> {
    let card = |id: u32| if id == 0 { local } else { &remotes[id as usize - 1].card };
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
        machines.push(Machine { id, cards: 1, tail: false });
        if r.required {
            required.push(id);
        }
    }
    let request = NanoRequest {
        coordinator: Machine { id: 0, cards: 1, tail: false },
        machines: &machines,
        required: &required,
        fixed: None,
        incumbent: None,
        most: MOST,
        pipeline: Pipeline { rows: rows as usize, tile: decode_rows, depth: 1, head: false },
    };
    // `speed` is per 16 rows.
    let batches = f64::from(rows) / 16.;
    let quote = |id: u32, _, r: std::ops::Range<usize>| {
        if id == 0 && r.end < local_minimum {
            return None;
        }
        let (c, n) = (card(id), r.len() as f64);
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
    let mut parts = vec![];
    let mut at = 0;
    for (id, n) in std::iter::once(0).chain(chain.route.iter().copied()).zip(&chain.counts) {
        let end = at + n;
        let part = Part { first: at, end, most: most(card(id), at) };
        parts.push((id, part));
        at = end;
    }
    let cards: Vec<u32> = parts.iter().map(|(id, _)| *id).collect();
    let parts: Vec<Part> = parts.into_iter().map(|(_, p)| p).collect();
    // A border-only coordinator still owns the dense ends and the head.
    // The verified chain then starts at the first worker's routed layer.
    let empty = family == Family::Flash && chain.counts.first() == Some(&0);
    let routed = parts.iter().skip(usize::from(empty)).copied().collect();
    if chain.counts.len() != chain.route.len() + 1 || !complete(&routed, family.routed().len()) {
        return Err("the planner's result is not a complete chain".into());
    }
    let cut = |l| block(family, l).ok_or("a cut outside the model");
    let ranges = cards.iter().zip(&parts).skip(1);
    let ranges = ranges.map(|(id, p)| Ok(Range { worker: *id as usize - 1, first: cut(p.first)?, end: cut(p.end)? }));
    Ok(Plan {
        ranges: ranges.collect::<Result<_>>()?,
        round_ms: chain.timing.round_ms,
        batch_ms: chain.timing.batch_ms / batches,
    })
}

/// Why there is no chain, in numbers that the owner can change.
fn misfit(family: Family, local: &Card, remotes: &[Remote]) -> String {
    let longest = |c: &Card| (0..c.ends.len()).map(|l| c.ends[l].saturating_sub(l)).max().unwrap_or(0);
    let others: Vec<_> = remotes.iter().map(|r| longest(&r.card).to_string()).collect();
    format!(
        "the layers don't fit on the connected cards. This machine can hold the first {} of {} routed layers, the workers at most {}. A higher `budget_mib` or a smaller `tile` in `serve.plan` leaves more room for them",
        local.ends.first().unwrap_or(&0), family.routed().len(), others.join(" + ")
    )
}

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;
