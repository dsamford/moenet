//! Interleave admitted remote intervals with the remaining local
//! layers. The local target owns the vocabulary, sampler and draft KV.
use super::super::draft::speculate::Tap;
use super::super::remote_wire::{self as wire, Contract};
use super::*;
use crate::driver::{r9700::Attention, times};
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};
use wire::control::{Control, Offer, MAX_TILE};
#[path = "remote_line.rs"]
pub(crate) mod line;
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
    /// Cover both residuals and independently packed Nano draft features.
    pub(super) fn needs_exact(&self, family: Family) -> bool {
        wire::needs_exact(
            family == Family::Flash,
            self.link_format.packed(self.network),
            !self.residual_only && self.feature_format.packed(self.network),
        )
    }
    fn contract(&self, family: Family, pin: &str, dflash2: bool) -> Result<Contract> {
        Contract::for_family(family, self.first, self.end, pin)?
            .with_mode(self.residual_only, dflash2)?
            .formats(self.network, self.link_format, self.feature_format)
    }
}

fn pin(plan: &Plan, family: Family) -> Result<String> {
    let pins: Vec<_> = plan.shards.iter().map(|s| s.sha256.as_str()).collect();
    moenet_reference::target_pin(family, &pins)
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
    /// End of the rows sent.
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
    /// Frames whose replies are still to come, oldest first.
    open: VecDeque<Ask>,
    /// Rows of the named tile that haven't been sent yet.
    left: usize,
    plain: bool,
    /// Since when a due reply has been missing.
    quiet: Option<Instant>,
    flight: Flight,
}
/// Rows that were sent and haven't come back.
struct Flight {
    rows: u32,
    most: u32,
    /// Rows times seconds since `start`, up to `at`.
    sum: f64,
    at: Instant,
    start: Instant,
}
impl Flight {
    fn new() -> Self {
        let now = Instant::now();
        Self {
            rows: 0,
            most: 0,
            sum: 0.,
            at: now,
            start: now,
        }
    }
    fn change(&mut self, rows: u32) {
        self.sum += f64::from(self.rows) * self.at.elapsed().as_secs_f64();
        (self.at, self.rows, self.most) = (Instant::now(), rows, self.most.max(rows));
    }
    /// The most rows at once, and the average since the last call.
    fn take(&mut self) -> (u32, f64) {
        self.change(self.rows);
        let time = self.at.duration_since(self.start).as_secs_f64();
        let got = (self.most, self.sum / time.max(1e-9));
        let rows = self.rows;
        *self = Self::new();
        (self.rows, self.most) = (rows, rows);
        got
    }
}
struct Ask {
    seq: u32,
    pos: u32,
    rows: u32,
    plain: bool,
    /// Only for the last frame of a batch: when it was sent.
    sent: Option<Instant>,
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
    let expected = match c.family {
        Family::Nano => 0x33474452,
        Family::Flash => 0x34474452,
    };
    if magic != expected
        || count != c.layers()
        || cap as usize != capacity
        || flags != wire::READY
        || (lo | hi) == 0
        || !(1..=128).contains(&window)
        || (c.family == Family::Flash && window < 2)
        || !(1..=128).contains(&depth)
        || (declared != 0 && Some(declared as usize) != prompt)
        || c.hello(declared, window) != b[24..88]
    {
        return Err("remote readiness, checkpoint, prompt or interval mismatch".into());
    }
    let offer = Offer::parse(pipe::fields(&b[88..]))?;
    if c.needs_exact() && offer.precise {
        return Err("Flash and INT8 links require exact attention".into());
    }
    Ok((window.min(depth) as usize, offer))
}

impl Peer {
    pub(super) fn holds(&self, block: usize) -> bool {
        (self.first..self.end).contains(&block)
    }
}

/// This stage as it will be loaded: without the blocks that other machines
/// take. `place` checks the intervals later.
pub(super) fn kept(stage: &Stage, peers: &[Peer]) -> Stage {
    let mut s = stage.clone();
    for p in peers {
        if s.first <= p.first && s.end >= p.end {
            s.offloaded.push(p.first..p.end);
            s.keep_helpers(|b| !(p.first..p.end).contains(&b));
        }
    }
    s
}

pub(super) fn place(plan: &mut Plan, family: Family, peers: &[Peer]) -> Result<()> {
    if peers.is_empty() {
        return Ok(());
    }
    if super::family(plan)? != family
        || !plan.tile.is_multiple_of(16)
        || !(16..=MAX_TILE as usize).contains(&plan.tile)
        || !plan.capacity.is_power_of_two()
        || peers.len() > family.routed().len()
    {
        return Err(
            "remote generation requires a matching family, a tile of 16 to 1024 rows and a power-of-two capacity".into(),
        );
    }
    let mut last = 0;
    let pin = pin(plan, family)?;
    for peer in peers {
        peer.contract(family, &pin, false)?;
        if peer.first < last {
            return Err("overlapping or out of order remote stages".into());
        }
        let stage = plan
            .stages
            .iter_mut()
            .find(|s| s.first <= peer.first && s.end >= peer.end)
            .ok_or("remote interval crosses a local device boundary")?;
        stage.offloaded.push(peer.first..peer.end);
        stage.keep_helpers(|b| !(peer.first..peer.end).contains(&b));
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
    /// Wait until the worker has loaded its part.
    fn greet(
        &self,
        io: pipe::Pipe,
        capacity: usize,
        prompt: Option<usize>,
        depth: u32,
    ) -> Result<Session> {
        let c = self.contract;
        let ready = io.first(self.endpoint.startup()?)?;
        let (depth, offer) = admit(&ready, c, capacity, prompt, depth)?;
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
        // Local-only inference also supports other layouts. Only remote
        // sessions require an externally comparable shard-set identity.
        if peers.is_empty() {
            return Ok(Self {
                links: vec![],
                capacity: plan.capacity,
                depth,
            });
        }
        let dflash2 = stages.iter().any(|s| s.ctx.taps.is_some());
        let mut links = Vec::with_capacity(peers.len());
        let precise = one_kind(stages.iter().map(Segment::precise))?;
        let family = super::family(plan)?;
        let target = pin(plan, family)?;
        for p in peers {
            let contract = p.contract(family, &target, dflash2)?;
            if precise && contract.needs_exact() {
                return Err("Flash and INT8 links require exact attention".into());
            }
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
        // All at once: each worker loads its part only when its link opens.
        let dialed: Result<Vec<_>> = links
            .iter()
            .map(|l| {
                l.endpoint
                    .open(l.contract)
                    .map_err(|e| lost(l.contract, &e))
            })
            .collect();
        for (l, io) in links.iter().zip(dialed?) {
            let session = l
                .greet(io, plan.capacity, prompt, depth)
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
        let dial = |l: &Link| l.endpoint.open(l.contract);
        let greet = |l: &Link, io| l.greet(io, self.capacity, None, self.depth);
        self.reopen(&mut lists, waiting, dial, greet, cancelled, RETURN)
    }
    fn reopen<T>(
        &self,
        lists: &mut [&mut Vec<Session>],
        waiting: &[u32],
        dial: impl Fn(&Link) -> Result<T>,
        greet: impl Fn(&Link, T) -> Result<Session>,
        mut cancelled: impl FnMut() -> bool,
        patience: Duration,
    ) -> Result<Option<bool>> {
        for list in lists.iter_mut() {
            list.retain_mut(|r| r.io.idle());
        }
        let place = |list: &[Session], l: &Link| {
            list.binary_search_by_key(&l.contract.first, |r| r.contract.first)
        };
        // A worker needs a moment to connect again after a session.
        let until = Instant::now() + patience;
        loop {
            let away = |l: &&Link| place(&*lists[l.stage], l).is_err();
            // All at once: one that still loads must not use up the time for
            // which another one keeps its model without a link.
            let dialed: Vec<_> = self
                .links
                .iter()
                .filter(away)
                .map(|l| (l, dial(l)))
                .collect();
            let mut missing = vec![];
            for (l, io) in dialed {
                match io.and_then(|io| greet(l, io)) {
                    Ok(session) => {
                        let list = &mut *lists[l.stage];
                        let (Ok(at) | Err(at)) = place(list, l);
                        list.insert(at, session);
                        eprintln!("remote_back,{},{}", l.contract.first, l.contract.end);
                    }
                    Err(e) => missing.push((l, e)),
                }
            }
            if missing.is_empty() {
                break;
            }
            if Instant::now() >= until || lifetime::cancelled() {
                let all: Vec<_> = missing.iter().map(|(l, e)| lost(l.contract, e)).collect();
                // The others wait without a link too, and only for a time.
                lists.iter_mut().for_each(|list| interrupt(list));
                return Err(all.into_iter().next().unwrap_or_default());
            }
            if cancelled() {
                return Ok(None);
            }
            std::thread::sleep(Duration::from_secs(1));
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
            lists.iter_mut().for_each(|list| interrupt(list));
            return Err(e);
        }
        Ok(Some(true))
    }
    /// Most rows of a tile that every worker computes at once. Without workers
    /// only the plan limits a tile.
    pub(super) fn tile(stages: &[Segment]) -> usize {
        let all = stages.iter().flat_map(|s| &s.remote);
        all.map(|r| r.offer.tile as usize)
            .min()
            .unwrap_or(usize::MAX)
    }
    /// Snapshot the live negotiation for each turn. After reconnection a
    /// different worker may set a smaller ceiling. No peer addresses or pins.
    pub(super) fn negotiated(stages: &[Segment], local_rows: usize) -> Vec<Value> {
        let tile = local_rows.min(Self::tile(stages));
        stages
            .iter()
            .flat_map(|s| &s.remote)
            .map(|r| {
                let c = r.contract;
                json!({"first":c.first,"end":c.end,"frame_rows":16,
                       "worker_tile_rows":r.offer.tile,"effective_tile_rows":tile,
                       "window_frames":r.depth,"tile_window_frames":wire::tile_credits(r.depth as u32, tile as u32),
                       "attention":Attention::label(r.offer.precise),
                       "link_format":c.link_format.label(),"residual_only":c.residual_only,
                       "feature_format":c.feature_format.label()})
            })
            .collect()
    }
    /// Most chunks of waiting chats on every worker.
    pub(super) fn chunks(stages: &[Segment]) -> usize {
        let all = stages.iter().flat_map(|s| &s.remote);
        all.map(|r| r.offer.chunks as usize)
            .min()
            .unwrap_or(usize::MAX)
    }
    /// Most saved states at a time. A worker needs free slots for the next ones.
    pub(super) fn states(stages: &[Segment]) -> usize {
        let all = stages.iter().flat_map(|s| &s.remote);
        all.map(|r| r.offer.slots as usize)
            .min()
            .map_or(usize::MAX, |n| n.saturating_sub(if n > 2 { 2 } else { 1 }))
    }
    /// Whether both states of a prompt can be on their way at once. Otherwise
    /// the line runs empty at each of them.
    pub(super) fn keeps_ahead(stages: &[Segment]) -> bool {
        let mut all = stages.iter().flat_map(|s| &s.remote);
        all.all(|r| r.offer.slots > 2)
    }
    /// After an error a reply may still be on its way, so no link is used
    /// again. The coordinator goes on, so the workers should stay loaded.
    pub(super) fn drop_all(stages: &mut [Segment]) {
        for s in stages {
            interrupt(&mut s.remote);
        }
    }
}
/// End links like lost ones. Ended in order, a worker would free its card.
fn interrupt(list: &mut Vec<Session>) {
    list.iter_mut().for_each(|r| r.io.interrupt());
    list.clear();
}
/// The kind of attention of all local layers.
pub(crate) fn one_kind(mut all: impl Iterator<Item = Result<bool>>) -> Result<bool> {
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
            open: VecDeque::new(),
            left: 0,
            plain: false,
            quiet: None,
            flight: Flight::new(),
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
    /// Have the worker keep its state after the last row sent.
    pub(crate) fn save(&mut self, pos: usize) -> Result<Arc<Slot>> {
        if pos != self.end || self.left != 0 || self.resume.is_some() {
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
    /// Name the next tile. Its frames follow with `push`. Only with no reply
    /// outstanding can it lie before the end of the rows sent so far.
    pub(crate) fn announce(&mut self, pos: usize, rows: usize, plain: bool) -> Result<()> {
        if !(1..=self.offer.tile as usize).contains(&rows) {
            return Err("bad rows of a remote tile".into());
        }
        self.seek(pos, rows)?;
        self.control(Control::Tile {
            rows: rows as u32,
            plain,
        })?;
        self.left = rows;
        self.plain = plain;
        Ok(())
    }
    fn seek(&mut self, pos: usize, rows: usize) -> Result<()> {
        if self.left != 0
            || pos > self.end
            || (pos != 0 && self.end - pos > 7)
            || (pos != self.end && !self.open.is_empty())
            || pos + rows > self.capacity
        {
            return Err("bad remote target cursor or rows".into());
        }
        self.begin(pos)?;
        self.rewinds += (self.end - pos) as i64;
        self.end = pos;
        Ok(())
    }
    /// Send the next frame. The pipe takes its own copy and never waits.
    pub(crate) fn push(&mut self, data: &[f32]) -> Result<()> {
        let stride = self.contract.stride();
        let n = data.len() / stride;
        if !data.len().is_multiple_of(stride)
            || !(1..=16).contains(&n)
            || self.left != 0 && n != self.left.min(16)
            || !all_finite(data)
        {
            return Err("bad remote target frame".into());
        }
        let sequence = self.sequence.checked_add(1);
        self.sequence = sequence.ok_or("remote sequence exhausted")?;
        let mut encoded = Vec::with_capacity(self.contract.request_size(n as u32)?);
        let (seq, pos) = (self.sequence, self.end as u32);
        encoded.extend(self.contract.header(seq, pos, n as u32)?);
        times::convert(|| self.contract.write_residual(&mut encoded, data))?;
        self.send(encoded)?;
        self.open.push_back(Ask {
            seq,
            pos,
            rows: n as u32,
            plain: self.plain && self.left != 0,
            sent: (self.left <= n).then(Instant::now),
        });
        self.flight.change(self.flight.rows + n as u32);
        self.end += n;
        self.left = self.left.saturating_sub(n);
        self.quiet = None;
        Ok(())
    }
    /// The oldest outstanding reply. False: `wait` is off and it isn't here yet.
    pub(crate) fn pull(
        &mut self,
        out: &mut [f32],
        taps: Option<&mut Vec<Tap>>,
        wait: bool,
    ) -> Result<bool> {
        let ask = self.open.front().ok_or("no remote reply is due")?;
        if out.len() != ask.rows as usize * self.contract.stride() {
            return Err("bad room for a remote reply".into());
        }
        let c = if ask.plain {
            self.contract.plain()
        } else {
            self.contract
        };
        let reply = if wait {
            self.io.read().map(Some)
        } else {
            self.io.poll()
        };
        let Some(b) = reply.map_err(|e| lost(self.contract, &e))? else {
            let since = self.quiet.get_or_insert_with(Instant::now);
            if since.elapsed() > self.io.timeout() {
                return Err(lost(self.contract, "remote worker response timeout"));
            }
            return Ok(false);
        };
        self.quiet = None;
        self.received += b.len() as u64;
        if let Some(t) = ask.sent {
            times::batch((self.contract.first, self.contract.end), t.elapsed());
        }
        let (next, features) = times::convert(|| c.parse(&b, ask.seq, ask.pos, ask.rows))
            .map_err(|e| lost(self.contract, &e))?;
        if let Some(taps) = taps {
            taps.extend(features);
        }
        out.copy_from_slice(&next);
        self.flight.change(self.flight.rows - ask.rows);
        self.frames += 1;
        self.rows += u64::from(ask.rows);
        if c.mask != 0 {
            self.featured += u64::from(ask.rows);
        }
        self.open.pop_front();
        Ok(true)
    }
    /// Send rows and wait for all of them.
    fn exchange(
        &mut self,
        pos: usize,
        data: &mut [f32],
        mut taps: Option<&mut Vec<Tap>>,
        whole: bool,
    ) -> Result<()> {
        let stride = self.contract.stride();
        let rows = data.len() / stride;
        // One computation there, like a tile on a local card. Otherwise each
        // frame is one.
        let plain = whole && taps.is_none() && self.contract.mask != 0;
        let whole = plain || whole && rows > 16;
        if !data.len().is_multiple_of(stride)
            || (taps.is_some() && self.contract.residual_only)
            || !(1..=if whole { MAX_TILE } else { 256 } as usize).contains(&rows)
            || !self.open.is_empty()
        {
            return Err("bad remote target rows or input".into());
        }
        if whole {
            self.announce(pos, rows, plain)?;
        } else {
            self.seek(pos, rows)?;
        }
        // Only validated replies release a credit. The independent pipe
        // writer takes an owned frame before its input can be overwritten.
        let count = rows.div_ceil(16) as u32;
        let mut sent = 0;
        let span = |i: u32| i as usize * 16 * stride..rows.min((i as usize + 1) * 16) * stride;
        for retired in 0..count {
            let limit = if whole {
                count
            } else {
                wire::window_end(count, retired, self.depth as u32)
                    .ok_or("invalid remote window")?
            };
            while sent < limit {
                self.push(&data[span(sent)])?;
                sent += 1;
            }
            self.pull(&mut data[span(retired)], taps.as_deref_mut(), true)?;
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
    if s.borders.active()
        || rows == 0
        || rows > s.max_rows
        || s.remote.iter().any(|p| p.contract.family != s.family)
    {
        return Err("unsupported remote execution shape".into());
    }
    let base = s.ctx.s.residual;
    let d = s.family.config();
    let stride = d.width * d.streams;
    let mut cursor = 0;
    // Rows that a machine returned and the card doesn't have yet.
    let mut away: Option<Vec<f32>> = None;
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
            if let Some(x) = away.take() {
                let (buffer, offset) = s.residual();
                s.ctx.gpu.write(buffer, offset, raw(&x))?;
            }
            let mut run = |range: std::ops::Range<usize>, at: u32, n: u32| {
                s.ctx.s.residual = base + (at - pos as u32) * stride as u32;
                let layers = &s.layers[start + range.start..start + range.end];
                for (i, layer) in layers.iter().enumerate() {
                    lifetime::boundary()?;
                    let next = layers.get(i + 1);
                    s.ctx.block(layer, next, &d, at, n, &mut s.helpers, None)?;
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
            let mut x = match away.take() {
                Some(x) => x,
                None => s.download(rows * stride)?,
            };
            s.remote[i].exchange(pos, &mut x, s.ctx.taps.as_mut(), batch.is_none())?;
            away = Some(x);
        }
    }
    if let Some(x) = away {
        let (buffer, offset) = s.residual();
        s.ctx.gpu.write(buffer, offset, raw(&x))?;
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
                "feature_bytes":r.featured*u64::from(c.mask.count_ones())*c.feature_format.bytes(c.width()) as u64,
                "feature_format":c.feature_format.label(),"link_format":c.link_format.label(),
                "residual_bytes_each_way":r.rows*3*c.link_format.bytes(c.width()) as u64,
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
        let dial = |_: &Link| Ok(());
        let away = |l: &Link, ()| match l.contract.first {
            4 => Ok(idle(4)),
            _ => Err("not connected".into()),
        };
        // The second one fails, then a client leaves while it is away.
        let now = Duration::ZERO;
        let got = links.reopen(&mut [&mut list], &[], dial, away, || false, now);
        assert!(got.unwrap_err().starts_with(LOST) && list.is_empty());
        let long = Duration::from_secs(9);
        let got = links.reopen(&mut [&mut list], &[], dial, away, || true, long);
        assert!(got == Ok(None) && list.len() == 1);
        assert!(list[0].ended_at(700), "unused, so its end doesn't matter");
        // Both are here: the next answer must not reuse anything, later ones may.
        let back = |l: &Link, ()| Ok(idle(l.contract.first));
        for new in [true, false] {
            let got = links.reopen(&mut [&mut list], &[5], dial, back, || false, now);
            assert!(got == Ok(Some(new)) && list.len() == 2);
        }
        // Only a worker that stayed has chats to forget, and only once.
        assert_eq!((list[0].sequence, list[1].sequence), (0, 0));
        list.remove(1);
        for new in [true, false] {
            let got = links.reopen(&mut [&mut list], &[2, 9], dial, back, || false, now);
            assert!(got == Ok(Some(new)));
            assert_eq!((list[0].sequence, list[1].sequence), (2, 0));
        }
        (list[0].frames, list[0].rows, list[0].end) = (1, 16, 16);
        assert!(list[0].ended_at(12) && !list[0].ended_at(17) && !list[0].ended_at(8));
    }
    #[test]
    fn without_workers_a_tile_keeps_the_width_of_the_plan() {
        assert_eq!(2048.min(Links::tile(&[])), 2048);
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
    fn flash_admission_binds_the_complete_checkpoint_and_family() -> Result<()> {
        let pins = ["a1".repeat(32), "b2".repeat(32), "c3".repeat(32)];
        let a = json!({"file":"test","sha256":pins[0]});
        let card = json!({"backend":"cuda","index":0,"product":"test","budget_mib":2048});
        let mut p: Plan = serde_json::from_value(json!({
            "family":"flash","tile":256,"shards":[a,
                {"file":"b","sha256":pins[1]},{"file":"c","sha256":pins[2]}],
            "tokens":[1,2],"stages":[{"first":0,"end":52,"device":card}]
        }))
        .unwrap();
        let peer = |first: usize, end: usize| -> Peer {
            serde_json::from_value(json!({"first":first,"end":end,
                "residual_only":true,"network":"wan",
                "endpoint":{"transport":a,"link":a,"timeout_ms":1000}}))
            .unwrap()
        };
        let f = Family::Flash;
        let hash = pin(&p, f)?;
        assert!(peer(3, 50).contract(f, &hash, true).is_err());
        let c = peer(3, 50).contract(f, &hash, false)?;
        assert!(c.packed());
        assert!(place(&mut p, Family::Nano, &[peer(3, 38)]).is_err());
        place(&mut p, f, &[peer(3, 50)])?;
        let limits = Limits {
            capacity: 4096,
            max_rows: 256,
            max_rollback: 7,
            max_bytes: u64::MAX,
        };
        let local = layout_except(
            0,
            0..52,
            f,
            limits,
            &Borders::default(),
            &p.stages[0].offloaded,
        )?;
        let worker = layout(3..50, f, limits)?;
        let ids = |l: &Layout| {
            l.layers
                .iter()
                .map(|layer| layer.block.id)
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(&local), [0, 1, 2, 50, 51]);
        assert_eq!(ids(&worker), (3..50).collect::<Vec<_>>());
        p.stages[0].offloaded.clear();
        place(&mut p, f, &[peer(3, 27), peer(27, 48), peer(48, 50)])?;
        assert_eq!(p.stages[0].offloaded, [3..27, 27..48, 48..50]);
        let mut bytes = wire::words([0x34474452, 36, 65536, wire::READY, 1, 0]);
        bytes.extend(c.hello(0, 8));
        bytes.extend(OFFER.bytes());
        let check = |b: &[u8]| admit(b, c, 65536, None, 1);
        assert_eq!(check(&bytes)?, (1, OFFER));
        let mut insufficient = bytes.clone();
        insufficient[24..88].copy_from_slice(&c.hello(0, 1));
        assert!(
            check(&insufficient).is_err(),
            "worker queue needs two credits"
        );
        for j in [0, 4, 24, 28, 32, 36, 40, 52, 56, 87, 103] {
            bytes[j] ^= 1;
            assert!(check(&bytes).is_err(), "bad Flash startup field at {j}");
            bytes[j] ^= 1;
        }
        bytes[103] |= 0x80;
        assert!(check(&bytes).is_err(), "precise Flash worker");
        bytes[103] &= 0x7f;
        p.shards.swap(1, 2);
        let other = peer(3, 50).contract(f, &pin(&p, f)?, false)?;
        assert!(admit(&bytes, other, 65536, None, 1).is_err());
        p.shards.pop();
        assert!(pin(&p, f).is_err());
        Ok(())
    }
    #[test]
    fn nano_rejects_precise_if_any_wire_stream_is_int8() -> Result<()> {
        use wire::{FeatureFormat::*, Network::*};
        let base = Contract::new(3, 38, &"ab".repeat(32))?;
        for (network, link, taps, exact) in [
            (Lan, Unset, Unset, false),
            (Wan, Unset, Unset, true),
            (Wan, Float32, Float32, false),
            (Wan, Float32, Unset, true),
            (Lan, Int8, Float32, true),
            (Lan, Float32, Int8, true),
        ] {
            let c = base.formats(network, link, taps)?;
            assert_eq!(c.needs_exact(), exact);
            for precise in [false, true] {
                let mut bytes = wire::words([0x33474452, c.layers(), 4096, wire::READY, 1, 0]);
                bytes.extend(c.hello(64, 4));
                bytes.extend(Offer { precise, ..OFFER }.bytes());
                assert_eq!(
                    admit(&bytes, c, 4096, Some(64), 4).is_ok(),
                    !precise || !exact
                );
            }
        }
        Ok(())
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
        let peers = [peer(3, 12), peer(12, 17), peer(27, 38)];
        let kept = [0, 1, 2].map(|i| super::kept(&p.stages[i], &peers).offloaded);
        place(&mut p, Family::Nano, &peers).unwrap();
        // Prices before the placement already leave out the same blocks.
        assert_eq!(kept, [0, 1, 2].map(|i| p.stages[i].offloaded.clone()));
        let limits = Limits {
            capacity: 4096,
            max_rows: 64,
            max_rollback: 7,
            max_bytes: u64::MAX,
        };
        let stage = &p.stages[1];
        let local = layout_except(
            0,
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
        let mut split = plan();
        split.stages[1].helpers = serde_json::from_value(json!([
            {"device":card,"blocks":{"12":[1],"13":[2,3],"18":[4]}}, {"device":card,"blocks":{"14":[5]}}
        ]))
        .unwrap();
        place(&mut split, Family::Nano, &[peer(3, 12), peer(12, 17)]).unwrap();
        assert_eq!(
            split.stages[1].helpers.len(),
            1,
            "a card without work stays out"
        );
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
