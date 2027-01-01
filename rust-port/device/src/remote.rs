//! Interleave admitted, remote Nano intervals with the remaining local
//! layers. The local target owns the vocabulary, sampler and draft KV.
use super::super::draft::speculate::Tap;
use super::super::remote_wire::{self as wire, Contract, STRIDE};
use super::*;
use serde_json::Value;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};
use crate::driver::r9700::Attention;
use wire::control::{Control, Offer, MAX_TILE};
#[path = "remote_pipe.rs"]
mod pipe;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Peer {
    first: usize,
    end: usize,
    #[serde(default)]
    residual_only: bool,
    #[serde(default)]
    network: wire::Network,
    #[serde(default)]
    feature_format: wire::FeatureFormat,
    #[serde(default)]
    link_format: wire::FeatureFormat,
    endpoint: pipe::Endpoint,
}

impl Peer {
    /// Whether rows lose bits on this link.
    pub(super) fn packed(&self) -> bool {
        self.link_format.packed(self.network)
    }
}

/// Bytes before the first frame: readiness, contract and offer.
const READY: usize = 88 + Offer::BYTES;

/// A state on a worker. It lives as long as somebody can still go back to it.
pub(crate) struct Slot {
    index: u32,
    pos: usize,
}

pub(crate) struct Session {
    contract: Contract,
    io: pipe::Pipe,
    depth: usize,
    offer: Offer,
    sequence: u32,
    frames: u64,
    end: usize,
    capacity: usize,
    rows: u64,
    rewinds: i64,
    /// No answer has used this link yet.
    fresh: bool,
    /// Rows that came back with features.
    featured: u64,
    sent: u64,
    received: u64,
    /// What the worker holds. None was never used or is cleared there.
    slots: Vec<Option<Weak<Slot>>>,
    /// Sent with the next frame, so that an answer that ends before it costs
    /// nothing.
    resume: Option<Arc<Slot>>,
}

/// `prompt` is None for a service, whose answers all have another length. The
/// worker must then declare that it does not know it either.
fn admit(
    b: &[u8],
    c: Contract,
    capacity: usize,
    prompt: Option<usize>,
    depth: u32,
) -> Result<(usize, Offer)> {
    if b.len() != READY {
        return Err("invalid remote handshake length".into());
    }
    let [magic, count, cap, flags, lo, hi] = pipe::fields(b);
    let [_, _, _, _, _, declared, window, _] = pipe::fields(&b[24..56]);
    if magic != 0x33474452
        || count != c.layers()
        || cap as usize != capacity
        || flags != wire::READY
        || (lo | hi) == 0
        || !(1..=128).contains(&window)
        || !(1..=128).contains(&depth)
        || (declared != 0 && Some(declared as usize) != prompt)
        || c.hello(declared, window) != b[24..88]
    {
        return Err("remote readiness, checkpoint, prompt or interval mismatch".into());
    }
    let offer = Offer::parse(pipe::fields(&b[88..]))?;
    Ok((window.min(depth) as usize, offer))
}

pub(super) fn place(plan: &mut Plan, family: Family, peers: &[Peer]) -> Result<()> {
    if peers.is_empty() {
        return Ok(());
    }
    if family != Family::Nano
        || !plan.tile.is_multiple_of(16)
        || !(16..=MAX_TILE as usize).contains(&plan.tile)
        || !plan.capacity.is_power_of_two()
        || peers.len() > Family::Nano.routed().len()
    {
        return Err(
            "remote generation requires Nano, a tile of 16 to 1024 rows and a power-of-two capacity".into(),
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

/// The start of every error that ended the link to a worker. The cards here
/// are fine, and a new connection makes the next answer possible.
pub(crate) const LOST: &str = "a remote machine was lost: ";

/// How long a request waits for a lost worker. Loading comes on top.
const RETURN: Duration = Duration::from_secs(30);

struct Link {
    stage: usize,
    /// Kind of attention that the local layers run.
    precise: bool,
    contract: Contract,
    endpoint: pipe::Endpoint,
}
impl Link {
    fn open(&self, capacity: usize, prompt: Option<usize>, depth: u32) -> Result<Session> {
        let c = self.contract;
        let io = self.endpoint.open(c)?;
        let (depth, offer) = admit(&io.read()?, c, capacity, prompt, depth)?;
        if offer.precise != self.precise {
            let [there, here] = [offer.precise, self.precise].map(Attention::label);
            return Err(format!(
                "the worker runs {there} attention and the coordinator {here}"
            ));
        }
        Ok(Session::new(c, io, depth, offer, capacity))
    }
}
/// How to reach every remote interval, in layer order.
pub(super) struct Links {
    links: Vec<Link>,
    capacity: usize,
    depth: u32,
}
impl Links {
    /// Check every override and endpoint, then open all links.
    pub(super) fn open(
        plan: &Plan,
        stages: &mut [Segment],
        peers: Vec<Peer>,
        depth: u32,
        prompt: Option<usize>,
    ) -> Result<Self> {
        let dflash2 = stages.iter().any(|s| s.ctx.taps.is_some());
        let mut links = vec![];
        let precise = match peers.is_empty() {
            true => false,
            false => one_kind(stages.iter().map(Segment::precise))?,
        };
        for p in peers {
            let contract = Contract::new(p.first, p.end, &plan.shards[0].sha256)?
                .with_mode(p.residual_only, dflash2)?
                .formats(p.network, p.link_format, p.feature_format)?;
            p.endpoint.validate()?;
            links.push(Link {
                stage: plan
                    .stages
                    .iter()
                    .position(|s| s.offloaded.contains(&(p.first..p.end)))
                    .ok_or("missing remote placement")?,
                precise,
                contract,
                endpoint: p.endpoint,
            });
        }
        for l in &links {
            let session = l
                .open(plan.capacity, prompt, depth)
                .map_err(|e| lost(l.contract, &e))?;
            stages[l.stage].remote.push(session);
        }
        Ok(Self {
            links,
            capacity: plan.capacity,
            depth,
        })
    }
    /// Before an answer: open again what ended since the last one. Nobody has
    /// to fail for a link that was lost while the service was idle. Some(true):
    /// a worker is new and holds no state, so the others have to forget the
    /// chats that are `waiting`. None: the client left while a worker was away.
    pub(super) fn ready(
        &self,
        stages: &mut [Segment],
        waiting: &[u32],
        cancelled: impl FnMut() -> bool,
    ) -> Result<Option<bool>> {
        let mut lists: Vec<_> = stages.iter_mut().map(|s| &mut s.remote).collect();
        let open = |l: &Link| l.open(self.capacity, None, self.depth);
        self.reopen(&mut lists, waiting, open, cancelled, RETURN)
    }
    fn reopen(
        &self,
        lists: &mut [&mut Vec<Session>],
        waiting: &[u32],
        open: impl Fn(&Link) -> Result<Session>,
        mut cancelled: impl FnMut() -> bool,
        patience: Duration,
    ) -> Result<Option<bool>> {
        for list in lists.iter_mut() {
            list.retain_mut(|r| r.io.idle());
        }
        for l in &self.links {
            let list = &mut *lists[l.stage];
            let first = l.contract.first;
            let at = list.partition_point(|r| r.contract.first < first);
            if list.get(at).is_some_and(|r| r.contract.first == first) {
                continue;
            }
            // A worker needs a moment to connect again after a session.
            let until = Instant::now() + patience;
            let session = loop {
                match open(l) {
                    Ok(session) => break session,
                    Err(e) if Instant::now() >= until || lifetime::cancelled() => {
                        return Err(lost(l.contract, &e));
                    }
                    Err(_) if cancelled() => return Ok(None),
                    Err(_) => std::thread::sleep(Duration::from_secs(1)),
                }
            };
            list.insert(at, session);
            eprintln!("remote_back,{first},{}", l.contract.end);
        }
        // A link that came back before another one failed is still new.
        let all = lists.iter_mut().flat_map(|list| list.iter_mut());
        let (fresh, kept): (Vec<_>, Vec<_>) = all.partition(|r| r.fresh);
        if fresh.is_empty() {
            return Ok(Some(false));
        }
        fresh.into_iter().for_each(|r| r.fresh = false);
        let told = kept.into_iter().try_for_each(|r| {
            let mut chats = waiting.iter();
            chats.try_for_each(|&chat| r.control(Control::Forget { chat }))
        });
        if let Err(e) = told {
            // Nobody knows now what each worker holds.
            lists.iter_mut().for_each(|list| list.clear());
            return Err(e);
        }
        Ok(Some(true))
    }
    /// Most rows of a tile that every worker computes at once.
    pub(super) fn tile(stages: &[Segment]) -> usize {
        let all = stages.iter().flat_map(|s| &s.remote);
        all.map(|r| r.offer.tile).min().unwrap_or(MAX_TILE) as usize
    }
    /// Most chunks of waiting chats on every worker.
    pub(super) fn chunks(stages: &[Segment]) -> usize {
        let all = stages.iter().flat_map(|s| &s.remote);
        all.map(|r| r.offer.chunks as usize)
            .min()
            .unwrap_or(usize::MAX)
    }
    /// Most saved states at a time. A worker needs a free slot for the next one.
    pub(super) fn states(stages: &[Segment]) -> usize {
        let all = stages.iter().flat_map(|s| &s.remote);
        all.map(|r| r.offer.slots.saturating_sub(1) as usize)
            .min()
            .unwrap_or(usize::MAX)
    }
    /// After an error a reply may still be on its way, so no link is used again.
    pub(super) fn drop_all(stages: &mut [Segment]) {
        for s in stages {
            s.remote.clear();
        }
    }
}
/// The kind of attention of all local layers.
fn one_kind(mut all: impl Iterator<Item = Result<bool>>) -> Result<bool> {
    let first = all.next().ok_or("no local layers")??;
    for kind in all {
        if kind? != first {
            return Err("the local cards run different kinds of attention".into());
        }
    }
    Ok(first)
}
fn lost(c: Contract, e: &str) -> String {
    eprintln!("remote_lost,{},{},{e}", c.first, c.end);
    format!("{LOST}{e}")
}

impl Drop for Session {
    fn drop(&mut self) {
        let (c, (frames, rows, sent, received)) = (self.contract, self.totals());
        eprintln!(
            "remote_total,{},{},{frames},{rows},{},{sent},{received}",
            c.first, c.end, self.rewinds
        );
    }
}
impl Session {
    fn new(contract: Contract, io: pipe::Pipe, depth: usize, offer: Offer, room: usize) -> Self {
        Self {
            contract,
            io,
            depth,
            offer,
            sequence: 0,
            frames: 0,
            end: 0,
            capacity: room,
            rows: 0,
            rewinds: 0,
            fresh: true,
            featured: 0,
            sent: 0,
            received: READY as u64,
            slots: vec![None; offer.slots as usize],
            resume: None,
        }
    }
    /// Frames, rows, and the bytes of this stream in each direction.
    pub(crate) fn totals(&self) -> (u64, u64, u64, u64) {
        (self.frames, self.rows, self.sent, self.received)
    }
    fn send(&mut self, bytes: Vec<u8>) -> Result<()> {
        let n = bytes.len() as u64;
        self.io.send(bytes).map_err(|e| lost(self.contract, &e))?;
        self.sent += n;
        Ok(())
    }
    fn control(&mut self, c: Control) -> Result<()> {
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or("remote sequence exhausted")?;
        self.send(c.bytes(self.sequence))
    }
    /// Clear the slots on the worker that nobody can use any more.
    fn sweep(&mut self) -> Result<()> {
        for index in 0..self.slots.len() {
            if self.slots[index]
                .as_ref()
                .is_some_and(|w| w.strong_count() == 0)
            {
                self.slots[index] = None;
                self.control(Control::Drop { slot: index as u32 })?;
            }
        }
        Ok(())
    }
    /// Have the worker keep its state after the last finished row.
    pub(crate) fn save(&mut self, pos: usize) -> Result<Arc<Slot>> {
        if pos != self.end || self.resume.is_some() {
            return Err("remote state is not at the end of a tile".into());
        }
        self.sweep()?;
        let free = self.slots.iter().position(Option::is_none);
        let index = free.ok_or("no room for a remote state")? as u32;
        self.control(Control::Save {
            slot: index,
            pos: pos as u32,
        })?;
        let slot = Arc::new(Slot { index, pos });
        self.slots[index as usize] = Some(Arc::downgrade(&slot));
        Ok(slot)
    }
    /// The next frame starts an empty history.
    pub(crate) fn clear(&mut self) {
        self.rewinds += self.end as i64;
        self.end = 0;
        self.resume = None;
    }
    /// Continue at a kept state.
    pub(crate) fn restore(&mut self, slot: &Arc<Slot>) -> Result<()> {
        let known = self.slots.get(slot.index as usize).and_then(Option::as_ref);
        if !known.is_some_and(|w| std::ptr::eq(w.as_ptr(), Arc::as_ptr(slot))) {
            return Err("state of another connection".into());
        }
        self.rewinds += self.end as i64 - slot.pos as i64;
        self.end = slot.pos;
        self.resume = Some(slot.clone());
        Ok(())
    }
    /// Whether the final position fits that of the cards here. A link that came
    /// back may end before any answer used it.
    fn ended_at(&self, retained: usize) -> bool {
        self.frames == 0
            || (retained..=retained + 7).contains(&self.end)
                && self.rows as i64 == self.rewinds + self.end as i64
    }
    /// The three steps of `Cards` for the rows on this worker.
    pub(crate) fn chat(&mut self, c: Control) -> Result<()> {
        self.control(c)
    }
    /// Before the first frame of a tile or round.
    fn begin(&mut self, pos: usize) -> Result<()> {
        if let Some(slot) = self.resume.take() {
            if pos == slot.pos {
                self.control(Control::Restore {
                    slot: slot.index,
                    pos: pos as u32,
                })?;
            } else if pos != 0 {
                return Err("remote state at another position".into());
            }
        }
        self.sweep()
    }
    fn exchange(
        &mut self,
        pos: usize,
        data: &mut [f32],
        mut taps: Option<&mut Vec<Tap>>,
        whole: bool,
    ) -> Result<()> {
        let rows = data.len() / STRIDE;
        // One computation there, like a tile on a local card. Otherwise each
        // frame is one.
        let plain = whole && taps.is_none() && self.contract.mask != 0;
        let replies = if plain {
            self.contract.plain()
        } else {
            self.contract
        };
        let whole = plain || whole && rows > 16;
        let most = if whole { self.offer.tile } else { 256 };
        if !data.len().is_multiple_of(STRIDE)
            || (taps.is_some() && self.contract.residual_only)
            || !(1..=most as usize).contains(&rows)
            || pos > self.end
            || (pos != 0 && self.end - pos > 7)
            || pos + rows > self.capacity
            || !all_finite(data)
        {
            return Err("bad remote target cursor, rows or input".into());
        }
        self.begin(pos)?;
        if whole {
            self.control(Control::Tile {
                rows: rows as u32,
                plain,
            })?;
        }
        // Only validated replies release a credit. The independent pipe
        // writer takes an owned frame before its input can be overwritten.
        let count = rows.div_ceil(16) as u32;
        let final_sequence = self
            .sequence
            .checked_add(count)
            .ok_or("remote sequence exhausted")?;
        let mut sent = 0;
        let before = self.sequence;
        let span = |i: u32| {
            let first = i as usize * 16;
            let n = 16.min(rows - first);
            (
                before + i + 1,
                (pos + first) as u32,
                n as u32,
                first * STRIDE..(first + n) * STRIDE,
            )
        };
        for retired in 0..count {
            let limit = if whole {
                count
            } else {
                wire::window_end(count, retired, self.depth as u32)
                    .ok_or("invalid remote window")?
            };
            while sent < limit {
                let (seq, at, n, range) = span(sent);
                let mut encoded = Vec::with_capacity(self.contract.request_size(n)?);
                encoded.extend(self.contract.header(seq, at, n)?);
                self.contract.write_residual(&mut encoded, &data[range])?;
                self.send(encoded)?;
                sent += 1;
            }
            let (seq, at, n, range) = span(retired);
            let reply = self.io.read();
            let (next, features) = reply
                .and_then(|b| {
                    self.received += b.len() as u64;
                    replies.parse(&b, seq, at, n)
                })
                .map_err(|e| lost(self.contract, &e))?;
            if let Some(out) = taps.as_mut() {
                out.extend(features);
            }
            data[range].copy_from_slice(&next);
        }
        self.sequence = final_sequence;
        self.frames += u64::from(count);
        self.rewinds += (self.end - pos) as i64;
        self.end = pos + rows;
        self.rows += rows as u64;
        if replies.mask != 0 {
            self.featured += rows as u64;
        }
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
                    s.ctx.block(layer, None, &d, at, n, &mut s.helpers, None)?;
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
            s.remote[i].exchange(pos, &mut x, s.ctx.taps.as_mut(), batch.is_none())?;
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
            if !r.ended_at(retained) {
                return Err("remote final position mismatch".into());
            }
            output.push(
                json!({"first":c.first,"end":c.end,"tap_mask":c.mask,"frames":r.frames,
                "rows":r.rows,"rewound":r.rewinds,"discarded":r.end.saturating_sub(retained),"retained":retained,
                "feature_bytes":r.featured*u64::from(c.mask.count_ones())*c.feature_format.bytes() as u64,
                "feature_format":c.feature_format.label(),"link_format":c.link_format.label(),
                "residual_bytes_each_way":r.rows*3*c.link_format.bytes() as u64,
                "residual_only":c.residual_only,"depth":r.depth,"tile":r.offer.tile,"states":r.offer.slots}),
            );
        }
    }
    Ok(output)
}

#[cfg(all(test, feature = "qualification"))]
#[path = "remote_fixture.rs"]
pub(crate) mod fixture;

#[cfg(test)]
mod tests {
    use super::*;
    const OFFER: Offer = Offer {
        tile: 512,
        slots: 40,
        chunks: 7,
        precise: false,
    };
    /// A link to a program that only waits for the end of its input.
    #[cfg(unix)]
    fn idle(first: u32) -> Session {
        let c = Contract::new(first as usize, first as usize + 1, &"ab".repeat(32)).unwrap();
        let child = std::process::Command::new("cat")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let io = pipe::Pipe::start(child, c, Duration::from_secs(5)).unwrap();
        Session::new(c, io, 2, OFFER, 4096)
    }
    #[cfg(unix)]
    #[test]
    fn a_link_that_is_back_stays_new_until_all_are() {
        let link = |first: u32| {
            Link {
            stage: 0,
            precise: false,
            contract: Contract::new(first as usize, first as usize + 1, &"ab".repeat(32)).unwrap(),
            endpoint: serde_json::from_value(json!({
                "transport":{"file":"/x","sha256":"ab"},"link":{"file":"/y","sha256":"cd"},"timeout_ms":5000
            }))
            .unwrap(),
        }
        };
        let links = Links {
            links: vec![link(4), link(8)],
            capacity: 4096,
            depth: 2,
        };
        let mut list = vec![];
        let away = |l: &Link| match l.contract.first {
            4 => Ok(idle(4)),
            _ => Err("not connected".into()),
        };
        // The second one fails, then a client leaves while it is away.
        let now = Duration::ZERO;
        let got = links.reopen(&mut [&mut list], &[], away, || false, now);
        assert!(got.unwrap_err().starts_with(LOST) && list.len() == 1);
        let long = Duration::from_secs(9);
        let got = links.reopen(&mut [&mut list], &[], away, || true, long);
        assert!(got == Ok(None) && list.len() == 1);
        assert!(list[0].ended_at(700), "unused, so its end doesn't matter");
        // Both are here: the next answer must not reuse anything, later ones may.
        let back = |l: &Link| Ok(idle(l.contract.first));
        for new in [true, false] {
            let got = links.reopen(&mut [&mut list], &[5], back, || false, now);
            assert!(got == Ok(Some(new)) && list.len() == 2);
        }
        // Only a worker that stayed has chats to forget, and only once.
        assert_eq!((list[0].sequence, list[1].sequence), (0, 0));
        list.remove(1);
        for new in [true, false] {
            let got = links.reopen(&mut [&mut list], &[2, 9], back, || false, now);
            assert!(got == Ok(Some(new)));
            assert_eq!((list[0].sequence, list[1].sequence), (2, 0));
        }
        (list[0].frames, list[0].rows, list[0].end) = (1, 16, 16);
        assert!(list[0].ended_at(12) && !list[0].ended_at(17) && !list[0].ended_at(8));
    }
    #[test]
    fn local_cards_have_one_kind_of_attention() {
        let kind = |all: &[bool]| one_kind(all.iter().map(|&k| Ok(k)));
        assert_eq!(kind(&[true, true]), Ok(true));
        assert_eq!(kind(&[false]), Ok(false));
        assert!(kind(&[]).is_err() && kind(&[false, true]).is_err());
        assert!(one_kind([Ok(true), Err("x".into())].into_iter()).is_err());
    }
    #[test]
    fn feature_suppression_is_pinned_even_for_intervals_without_taps() {
        for (first, end) in [(3, 38), (7, 12)] {
            let c = Contract::new(first, end, &"ab".repeat(32)).unwrap();
            assert!(c.with_mode(true, true).is_err());
            let control = c.with_mode(true, false).unwrap();
            assert_eq!(control.mask, 0);
            let mut bytes = wire::words([0x33474452, c.layers(), 4096, wire::READY, 1, 0]);
            bytes.extend(control.hello(64, 4));
            bytes.extend(OFFER.bytes());
            assert!(admit(&bytes, c, 4096, Some(64), 2).is_err());
            assert_eq!(
                admit(&bytes, control, 4096, Some(64), 2).unwrap(),
                (2, OFFER)
            );
            bytes[24..88].copy_from_slice(&c.hello(64, 4));
            assert!(admit(&bytes, control, 4096, Some(64), 2).is_err());
        }
    }

    #[test]
    fn rolling_credit_never_exceeds_depth_or_crosses_a_coordinator_chunk() {
        for total in 1..=16 {
            for depth in 1..=128 {
                let mut sent = 0;
                for retired in 0..total {
                    let next = wire::window_end(total, retired, depth).unwrap();
                    assert!(retired < next && next <= total && next - retired <= depth);
                    if retired == 0 {
                        assert_eq!(next, depth.min(total));
                    } else {
                        assert_eq!(next - sent, u32::from(sent < total));
                    }
                    sent = next;
                }
                assert_eq!(sent, total);
                assert!(wire::window_end(total, total, depth).is_none());
            }
        }
        assert!(wire::window_end(17, 0, 1).is_none());
        assert!(wire::window_end(1, 0, 0).is_none());
        assert!(wire::window_end(1, 0, 129).is_none());
    }
    #[test]
    fn require_exact_pins_window_flags_and_shape() {
        let c = Contract::new(3, 38, &"af".repeat(32)).unwrap();
        let mut bytes = wire::words([0x33474452, c.layers(), 4096, wire::READY, 1, 0]);
        bytes.extend(c.hello(256, 16));
        assert!(admit(&bytes, c, 4096, Some(256), 8).is_err(), "version 1");
        bytes.extend(OFFER.bytes());
        let check = |b: &[u8]| admit(b, c, 4096, Some(256), 8);
        assert_eq!(check(&bytes).unwrap(), (8, OFFER));
        assert!(check(&bytes[..READY - 1]).is_err());
        for index in [
            0, 4, 8, 12, 15, 16, 24, 28, 32, 36, 40, 44, 51, 52, 56, 87, 88, 92, 103,
        ] {
            bytes[index] ^= 1;
            assert!(check(&bytes).is_err(), "accepted modified byte {index}");
            bytes[index] ^= 1;
        }
        assert!(admit(&bytes, c, 4096, Some(255), 8).is_err());
        assert!(admit(&bytes, c, 4096, Some(256), 0).is_err());
        assert!(admit(&bytes, c, 8192, Some(256), 4).is_err());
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
