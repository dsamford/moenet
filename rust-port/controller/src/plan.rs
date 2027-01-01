//! Which worker gets which layers. The search is the engine library's. Its
//! result is checked by proven rules, and memory again by each engine.
use crate::{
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
/// Estimates for the calibrated MXFP4 file, from sessions in mainline: bytes
/// of a layer, of one context position in an attention block, and per card.
const LAYER: u64 = 1_717_986_918;
const POSITION: u64 = 1280;
const CARD: u64 = 1 << 30;

/// Measured between the coordinator and one worker.
#[derive(Clone, Copy, Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Link {
    pub rtt_ms: f64,
    pub up_mbps: f64,
    pub down_mbps: f64,
}

#[derive(Clone, Copy)]
pub struct Card {
    /// For the routed layers.
    pub budget: u64,
    pub speed: Speed,
}

pub struct Remote {
    pub card: Card,
    pub link: Link,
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

pub fn need(first: usize, end: usize, capacity: u32) -> u64 {
    let attention = [3, 7, 12, 17, 22, 27, 32, 36];
    let of = &Family::Nano.routed()[first..end];
    let states = of.iter().filter(|b| attention.contains(b)).count() as u64;
    of.len() as u64 * LAYER + states * POSITION * u64::from(capacity) + CARD
}

/// The same input gives the same plan. `depth` is how many requests of 16
/// prompt rows the engine really has on the way at once.
pub fn choose(local: Card, remotes: &[Remote], capacity: u32, wan: bool, depth: usize) -> Result<Plan> {
    let format = if wan { Format::Int8 } else { Format::Float32 };
    let formats = Formats { prefill: format, decode: format };
    let card = |id: u32| if id == 0 { local } else { remotes[id as usize - 1].card };
    let mut links = vec![];
    let mut machines = vec![];
    let mut required = vec![];
    for (id, r) in (1..).zip(remotes) {
        let Link { rtt_ms, up_mbps, down_mbps } = r.link;
        links.push(Endpoint { id, local: !wan, rtt_ms, up_mbps, down_mbps, formats });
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
        pipeline: Pipeline { rows: 16, tile: 4, depth, head: false },
    };
    let quote = |id: u32, _, r: std::ops::Range<usize>| {
        let (c, n) = (card(id), r.len() as f64);
        let prefill_ms = n * c.speed.prompt;
        Some(Quote {
            need: need(r.start, r.end, capacity),
            budget: c.budget,
            fetch: 0,
            cost: Cost { decode_ms: n * c.speed.answer, prefill_ms, service_ms: prefill_ms },
        })
    };
    let chain = Topology::new(&links, &[])?
        .choose_nano(&request, quote, |_| true)
        .map_err(|_| "the layers don't fit on the connected cards")?;
    let mut parts = vec![];
    let mut at = 0;
    for (id, n) in std::iter::once(0).chain(chain.route.iter().copied()).zip(&chain.counts) {
        let end = at + n;
        let part = Part { first: at, end, need: need(at, end, capacity), budget: card(id).budget };
        parts.push((id, part));
        at = end;
    }
    let cards: Vec<u32> = parts.iter().map(|(id, _)| *id).collect();
    let parts: Vec<Part> = parts.into_iter().map(|(_, p)| p).collect();
    if chain.counts.len() != chain.route.len() + 1 || !complete(&parts, Family::Nano.routed().len()) {
        return Err("the planner's result is not a complete chain".into());
    }
    let cut = |l| block(l).ok_or("a cut outside the model");
    let ranges = cards.iter().zip(&parts).skip(1);
    let ranges = ranges.map(|(id, p)| Ok(Range { worker: *id as usize - 1, first: cut(p.first)?, end: cut(p.end)? }));
    Ok(Plan {
        ranges: ranges.collect::<Result<_>>()?,
        round_ms: chain.timing.round_ms,
        batch_ms: chain.timing.batch_ms,
    })
}

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;
