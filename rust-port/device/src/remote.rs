//! Interleave admitted, remote Nano intervals with the remaining local
//! layers. The local target owns the vocabulary, sampler and draft KV.
use super::super::draft::speculate::Tap;
use super::super::remote_wire::{self as wire, Contract, STRIDE};
use super::*;
use serde_json::Value;
#[path = "remote_pipe.rs"]
mod pipe;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Peer {
    first: usize,
    end: usize,
    endpoint: pipe::Endpoint,
}

pub(crate) struct Session {
    contract: Contract,
    io: pipe::Pipe,
    depth: usize,
    sequence: u32,
    end: usize,
    capacity: usize,
    rows: u64,
    rewinds: u64,
}

fn admit(b: &[u8], c: Contract, capacity: usize, prompt: usize, depth: u32) -> Result<usize> {
    if b.len() != 88 {
        return Err("invalid remote handshake length".into());
    }
    let [magic, count, cap, flags, lo, hi] = pipe::fields(b);
    let [_, _, _, _, _, declared, window, _] = pipe::fields(&b[24..]);
    if magic != 0x33474452
        || count != c.layers()
        || cap as usize != capacity
        || flags != wire::READY
        || (lo | hi) == 0
        || !(1..=128).contains(&window)
        || !(1..=128).contains(&depth)
        || (declared != 0 && declared as usize != prompt)
        || c.hello(declared, window) != b[24..]
    {
        return Err("remote readiness, checkpoint, prompt or interval mismatch".into());
    }
    Ok(window.min(depth) as usize)
}

pub(super) fn place(plan: &mut Plan, family: Family, peers: &[Peer]) -> Result<()> {
    if peers.is_empty() {
        return Ok(());
    }
    if family != Family::Nano
        || plan.tile != 16
        || !plan.capacity.is_power_of_two()
        || peers.len() > Family::Nano.routed().len()
    {
        return Err(
            "remote generation requires Nano with 16-row frames and power-of-two capacity".into(),
        );
    }
    let mut last = 0;
    for peer in peers {
        Contract::new(peer.first, peer.end, &plan.shards[0].sha256)?;
        if peer.first < last {
            return Err("overlapping or out of order remote stages".into());
        }
        let stage = plan
            .stages
            .iter_mut()
            .find(|s| s.first <= peer.first && s.end >= peer.end)
            .ok_or("remote interval crosses a local device boundary")?;
        stage.offloaded.push(peer.first..peer.end);
        last = peer.end;
    }
    for stage in &plan.stages {
        if stage.offloaded.iter().map(|s| s.len()).sum::<usize>() >= stage.end - stage.first {
            return Err("each local device must retain at least one target block".into());
        }
    }
    Ok(())
}

pub(super) fn connect(
    plan: &Plan,
    stages: &mut [Segment],
    peers: Vec<Peer>,
    depth: u32,
) -> Result<()> {
    for p in &peers {
        p.endpoint.validate()?;
    }
    for p in peers {
        let idx = plan
            .stages
            .iter()
            .position(|s| s.offloaded.contains(&(p.first..p.end)))
            .ok_or("missing remote placement")?;
        let c = Contract::new(p.first, p.end, &plan.shards[0].sha256)?;
        let io = p.endpoint.open(c)?;
        let window = admit(&io.read()?, c, plan.capacity, plan.tokens.len(), depth)?;
        stages[idx].remote.push(Session {
            contract: c,
            io,
            depth: window,
            sequence: 0,
            end: 0,
            capacity: plan.capacity,
            rows: 0,
            rewinds: 0,
        });
    }
    Ok(())
}

impl Session {
    fn exchange(
        &mut self,
        pos: usize,
        data: &mut [f32],
        mut taps: Option<&mut Vec<Tap>>,
    ) -> Result<()> {
        let rows = data.len() / STRIDE;
        if !data.len().is_multiple_of(STRIDE)
            || !(1..=256).contains(&rows)
            || pos > self.end
            || self.end - pos > 7
            || pos + rows > self.capacity
            || !all_finite(data)
        {
            return Err("bad remote target cursor, rows or input".into());
        }
        // Bound both directions by negotiated credit. Reading replies while
        // the independent writer is transmitting avoids full-pipe deadlock.
        let mut offset = pos;
        for batch in data.chunks_mut(STRIDE * 16 * self.depth) {
            let mut encoded = Vec::with_capacity(batch.len() * 4 + 16 * self.depth);
            let mut frames = Vec::new();
            for frame in batch.chunks(STRIDE * 16) {
                let n = (frame.len() / STRIDE) as u32;
                self.sequence = self
                    .sequence
                    .checked_add(1)
                    .ok_or("remote sequence exhausted")?;
                encoded.extend(wire::msg(
                    self.sequence,
                    self.contract.first,
                    offset as u32,
                    n,
                )?);
                wire::write_words(&mut encoded, frame).map_err(|_| "encode remote residual")?;
                frames.push((self.sequence, offset as u32, n));
                offset += n as usize;
            }
            self.io.send(encoded)?;
            for (frame, (seq, at, n)) in batch.chunks_mut(STRIDE * 16).zip(frames) {
                let (next, features) = self.contract.parse(&self.io.read()?, seq, at, n)?;
                if let Some(out) = taps.as_mut() {
                    out.extend(features);
                }
                frame.copy_from_slice(&next);
            }
        }
        self.rewinds += (self.end - pos) as u64;
        self.end = offset;
        self.rows += rows as u64;
        Ok(())
    }
}

pub(crate) fn run(
    s: &mut Segment,
    pos: usize,
    rows: usize,
    batch: Option<&CoordinatorBatch>,
) -> Result<()> {
    if s.family != Family::Nano || s.borders.active() || rows == 0 || rows > s.max_rows {
        return Err("unsupported remote execution shape".into());
    }
    let base = s.ctx.s.residual;
    let d = s.family.config();
    let mut cursor = 0;
    // Each gap in the local arena corresponds to one admitted remote
    // interval. No remote weights or rollback state are allocated locally.
    for i in 0..=s.remote.len() {
        let cut = s
            .remote
            .get(i)
            .map_or(usize::MAX, |p| p.contract.first as usize);
        let start = cursor;
        while cursor < s.layers.len() && s.layers[cursor].block.id < cut {
            cursor += 1;
        }
        if cursor > start {
            let span = s.layers[start].block.id..s.layers[cursor - 1].block.id + 1;
            if span.len() != cursor - start {
                return Err("uncovered remote gap".into());
            }
            let mut run = |range: std::ops::Range<usize>, at: u32, n: u32| {
                s.ctx.s.residual = base + (at - pos as u32) * STRIDE as u32;
                for layer in &s.layers[start + range.start..start + range.end] {
                    lifetime::boundary()?;
                    s.ctx.block(layer, &d, at, n, &mut s.helpers, None)?;
                }
                Ok(())
            };
            let result = match batch {
                Some(b) => target_prefill::schedule(span, b, &mut run),
                None => run(0..span.len(), pos as u32, rows as u32),
            };
            s.ctx.s.residual = base;
            result?;
        }
        if i < s.remote.len() {
            let mut x = s.download(rows * STRIDE)?;
            s.remote[i].exchange(pos, &mut x, s.ctx.taps.as_mut())?;
            let (buffer, offset) = s.residual();
            s.ctx.gpu.write(buffer, offset, raw(&x))?;
        }
    }
    Ok(())
}

pub(super) fn close(stages: &mut [Segment]) -> Result<Vec<Value>> {
    let mut output = Vec::new();
    for s in stages {
        for r in &mut s.remote {
            r.io.finish()?;
            let c = r.contract;
            // No final commit is needed for the rejected suffix of the last
            // speculative batch. It cannot be observed after the peer exits.
            let retained = s.window.end as usize;
            if r.end < retained || r.end - retained > 7 || r.rows != r.rewinds + r.end as u64 {
                return Err("remote final position mismatch".into());
            }
            output.push(
                json!({"first":c.first,"end":c.end,"tap_mask":c.mask,"frames":r.sequence,
                "rows":r.rows,"rewound":r.rewinds,"discarded":r.end-retained,"retained":retained,
                "feature_bytes":r.rows*u64::from(c.mask.count_ones())*wire::WIDTH as u64*4,
                "depth":r.depth}),
            );
        }
    }
    Ok(output)
}

#[cfg(test)]
#[path = "remote_fixture.rs"]
pub(crate) mod fixture;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn require_exact_pins_window_flags_and_shape() {
        let c = Contract::new(3, 38, &"af".repeat(32)).unwrap();
        let mut bytes = wire::words([0x33474452, c.layers(), 4096, wire::READY, 1, 0]);
        bytes.extend(c.hello(256, 16));
        let check = |b: &[u8]| admit(b, c, 4096, 256, 8);
        assert_eq!(check(&bytes).unwrap(), 8);
        assert!(check(&bytes[..87]).is_err());
        for index in [0, 4, 8, 12, 15, 16, 24, 28, 32, 36, 40, 44, 51, 52, 56, 87] {
            bytes[index] ^= 1;
            assert!(check(&bytes).is_err(), "accepted modified byte {index}");
            bytes[index] ^= 1;
        }
        assert!(admit(&bytes, c, 4096, 255, 8).is_err());
        assert!(admit(&bytes, c, 4096, 256, 0).is_err());
        assert!(admit(&bytes, c, 8192, 256, 4).is_err());
    }

    #[test]
    fn placement_respects_logical_stages_and_never_owns_a_remote_block() {
        let a = json!({"file":"test","sha256":"ab".repeat(32)});
        let card = json!({"backend":"hip","index":0,"product":"test","budget_mib":2048});
        let peer = |first: usize, end: usize| -> Peer {
            serde_json::from_value(json!({
                "first":first,"end":end,"endpoint":{"transport":a,"link":a,"timeout_ms":1000}
            }))
            .unwrap()
        };
        let plan = || -> Plan {
            serde_json::from_value(json!({
                "family":"nano","tile":16,"shards":[a],"tokens":[1,2],"stages":[
                    {"first":0,"end":12,"device":card},{"first":12,"end":22,"device":card},
                    {"first":22,"end":40,"device":card}]
            }))
            .unwrap()
        };
        let mut p = plan();
        place(
            &mut p,
            Family::Nano,
            &[peer(3, 12), peer(12, 17), peer(27, 38)],
        )
        .unwrap();
        let limits = Limits {
            capacity: 4096,
            max_rows: 64,
            max_rollback: 7,
            max_bytes: u64::MAX,
        };
        let stage = &p.stages[1];
        let local = layout_except(
            12..22,
            Family::Nano,
            limits,
            &Borders::default(),
            &stage.offloaded,
        )
        .unwrap();
        let original = layout(12..22, Family::Nano, limits).unwrap();
        assert_eq!(
            local.layers.iter().map(|l| l.block.id).collect::<Vec<_>>(),
            (17..22).collect::<Vec<_>>()
        );
        assert!(local.words < original.words && local.state.len() < original.state.len());
        for cuts in [
            vec![peer(12, 22)],
            vec![peer(3, 17)],
            vec![peer(3, 9), peer(7, 10)],
            vec![peer(22, 32), peer(3, 9)],
            vec![peer(22, 30), peer(30, 38), peer(34, 38)],
        ] {
            assert!(place(&mut plan(), Family::Nano, &cuts).is_err());
        }
        assert!(place(&mut plan(), Family::Flash, &[peer(3, 12)]).is_err());
    }
}
