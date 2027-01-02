//! One persistent residual worker. The caller owns network negotiation and
//! supplies the authenticated local plan. Never infer a prompt from its width.
use crate::driver::r9700::{self, Attention};
use crate::{stage, Artifact, Segment, Stage};
use moenet_reference::{
    load::Limits,
    prefill::{self, Offer, Pipeline, Window},
    Family, Result,
};
use serde::Deserialize;
use stage::generate::answer::{
    chats::{self, Parked},
    Parts,
};
use stage::remote_wire::control::{self, Control};
use std::{
    collections::BTreeSet,
    env,
    fs::File,
    io::{self, Read, Write},
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

mod edge;
mod pieces;
mod queue;
mod request;
mod slots;
#[cfg(test)]
mod tests;
mod wire;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Admission {
    /// A Nano file digest or the aggregate of the three ordered Flash pins.
    /// The legacy, DFlash2-named field is valid only for Nano.
    target_sha256: Option<String>,
    dflash2_target_sha256: Option<String>,
    #[serde(default)]
    residual_only: bool,
    #[serde(default)]
    network: stage::remote_wire::Network,
    #[serde(default)]
    feature_format: stage::remote_wire::FeatureFormat,
    #[serde(default)]
    link_format: stage::remote_wire::FeatureFormat,
    family: String,
    shards: Vec<Artifact>,
    #[serde(default)]
    layer_files: bool,
    #[serde(default)]
    local_slots: bool,
    border: Option<edge::Approvals>,
    host_cards: Option<u32>,
    stage: Stage,
    /// The following blocks on further cards of this computer. Only for a
    /// remote coordinator. Each batch passes all cards in this order.
    #[serde(default)]
    more: Vec<Stage>,
    capacity: u32,
    rows: u32,
    rollback: u32,
    #[serde(default)]
    prompt_tokens: u32,
    #[serde(default, rename = "prefillWindowRows")]
    decoder: u32,
    #[serde(default)]
    depth: Pipeline,
    peers: Vec<Offer>,
    available_bytes: u64,
    legacy: Option<u32>,
    #[serde(default)]
    relays: u32,
    #[serde(default)]
    stream_marks: bool,
    #[serde(default)]
    cross_batch: bool,
    /// Most rows that a remote coordinator may have computed at once. Without
    /// it, the largest tile up to 512 rows that fits.
    tile_rows: Option<u32>,
    /// Host memory for the states of a remote coordinator.
    #[serde(default = "states_mib")]
    states_mib: u64,
    /// Host memory for the attention rows of its waiting chats. Without it, a
    /// quarter of the free memory, at most 4 GiB.
    chats_mib: Option<usize>,
    /// Remote Flash requires exact attention. Nano may inherit this
    /// process's environment when the plan omits the field.
    attention: Option<Attention>,
}
fn states_mib() -> u64 {
    1024
}

#[derive(Clone, Copy, Debug)]
struct Settings {
    block: u32,
    capacity: u32,
    tile: u32,
    rollback: u32,
    cross_batch: bool,
    prompt: u32,
    marks: bool,
    stride: u32,
    /// At admission, the host-safe ceiling for a named tile. Replaced by
    /// the opportunistic join width once the device offer is known.
    cap: u32,
    timing: bool,
    flags: u32,
    remote: Option<stage::remote_wire::Contract>,
    /// Tiles and states for a coordinator of session version 2.
    offer: Option<control::Offer>,
}

fn setting<T: std::str::FromStr>(key: &str) -> Result<Option<T>> {
    env::var_os(key)
        .map(|v| {
            v.to_str()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| format!("invalid {key}"))
        })
        .transpose()
}

impl Admission {
    /// The cards in layer order.
    fn chain(&self) -> impl Iterator<Item = &Stage> {
        std::iter::once(&self.stage).chain(&self.more)
    }
    fn negotiate(&self, queue_mib: u32) -> Result<(Family, Window, Settings, u32)> {
        let f = match self.family.as_str() {
            "nano" if self.layer_files || self.shards.len() == 1 => Family::Nano,
            "flash" if self.layer_files || self.shards.len() == 3 => Family::Flash,
            _ => return Err("invalid prefill family or shard count".into()),
        };
        let stage = &self.stage;
        let end = self.more.last().unwrap_or(stage).end;
        let routes = f.routed();
        if !routes.contains(&stage.first)
            || !self
                .chain()
                .all(|s| s.end > s.first && (routes.contains(&s.end) || s.end == f.blocks() - 2))
            || !self.chain().zip(&self.more).all(|(a, b)| a.end == b.first)
            || !matches!(self.rollback, 3 | 7)
            || (self.cross_batch && f == Family::Flash)
            || self.prompt_tokens > self.capacity
            || !(4096..=1048576).contains(&self.capacity)
            || !self.capacity.is_power_of_two()
            || self.stream_marks && self.prompt_tokens != 0
        {
            return Err("invalid prefill stage, rollback, stream or context".into());
        }
        // Nano and Flash name the pin of their coordinator differently.
        let pinned = self.target_sha256.is_some() || self.dflash2_target_sha256.is_some();
        if !self.more.is_empty() && !pinned {
            return Err("several cards need a pinned remote coordinator".into());
        }
        stage.validate_incoming(None)?;
        for (a, b) in self.chain().zip(&self.more) {
            b.validate_incoming(Some(a))?;
            if b.wants_peer() {
                return Err("the cards of a worker need \"transfer\":\"staged\"".into());
            }
        }
        let count = routes
            .iter()
            .filter(|&&b| (stage.first..end).contains(&b))
            .count() as u32;
        let required = self.chain().map(|s| 1 + s.helpers.len() as u32).sum();
        let cards = self.host_cards.unwrap_or(required);
        if cards < required
            || self.layer_files && self.shards.len() != count as usize + usize::from(self.sends())
        {
            return Err("invalid host card count or layer file count".into());
        }
        let remote = self.readout_contract(f)?;
        let taps = remote.map_or(0, |c| c.mask.count_ones());
        let local = prefill::offer_with_readouts(
            f,
            cards,
            self.relays,
            self.available_bytes,
            queue_mib,
            taps,
        )?;
        let window = prefill::negotiate(
            f,
            self.rows,
            self.depth,
            &self.peers,
            local,
            self.decoder,
            self.legacy.unwrap_or(16),
        )?;
        window.check_offer(local)?;
        let d = f.config();
        // The receive queue can hold two named tiles even with few link
        // credits. Price them at the full, expanded residual width.
        let cap = match remote {
            Some(_) => prefill::remote_ceiling(self.tile_rows.unwrap_or(512), local.rows)
                .ok_or("tile_rows must be a power of two in 16..=1024 and fit the queue")?,
            None if self.tile_rows.is_some() => {
                return Err("tile_rows needs a pinned remote target".into());
            }
            None => self.rows,
        };
        let settings = Settings {
            block: stage.first as u32,
            capacity: self.capacity,
            tile: self.rows,
            rollback: self.rollback,
            cross_batch: self.cross_batch,
            prompt: self.prompt_tokens,
            marks: self.stream_marks,
            stride: (d.width * d.streams) as u32,
            cap,
            timing: false,
            flags: 0,
            remote,
            offer: None,
        };
        Ok((f, window, settings, count))
    }
}

impl Settings {
    fn limits(self, width: u32) -> Limits {
        Limits {
            capacity: self.capacity as usize,
            max_rows: width as usize,
            max_rollback: self.rollback as usize,
            max_bytes: u64::MAX,
        }
    }
    fn ready(self, family: Family, layers: u32, state: u64) -> [u8; 24] {
        let magic = if family == Family::Nano {
            0x33474452
        } else {
            0x34474452
        };
        let flags = self.flags
            | if self.tile == 8 { 0 } else { self.tile << 8 }
            | if self.rollback == 3 {
                0
            } else {
                self.rollback << 16
            }
            | if self.cross_batch { 4 } else { 0 };
        let mut out = [0; 24];
        for (dst, v) in out.chunks_exact_mut(4).zip([
            magic,
            layers,
            self.capacity,
            flags,
            state as u32,
            (state >> 32) as u32,
        ]) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        out
    }
}

// A wide arena or its bank offsets can overflow before the model runs
// out of VRAM. Only reconsider optional widths. A baseline error is fatal.
fn fit(mut width: u32, tile: u32, mut check: impl FnMut(u32) -> Result<u64>) -> Result<(u32, u64)> {
    loop {
        match check(width) {
            Ok(bytes) => return Ok((width, bytes)),
            Err(_) if width > tile => width /= 2,
            Err(e) => return Err(e),
        }
    }
}

fn reject_unsupported() -> Result<()> {
    for key in [
        "MOENET_HANDOFF_IN",
        "MOENET_HANDOFF_OUT",
        "MOENET_RETURN_HEAD",
        "MNB_EXPERT_FILE",
    ] {
        if env::var_os(key).is_some() {
            return Err(format!("{key} requires a different worker protocol"));
        }
    }
    if setting::<u32>("MOENET_WARM_PREFIX")?.unwrap_or(0) != 0 {
        return Err("sparse synthetic warm-up seek is unsupported".into());
    }
    Ok(())
}

/// `several`: the links come one after another, in pieces. Each one finds the
/// state of a new process.
pub(super) fn serve(path: &Path, several: bool) -> Result<()> {
    reject_unsupported()?;
    let file = File::open(path).map_err(|_| "missing local prefill plan")?;
    if file
        .metadata()
        .map_err(|_| "cannot stat prefill plan")?
        .len()
        > 1 << 20
    {
        return Err("prefill plan too large".into());
    }
    let plan: Admission = serde_json::from_reader(io::BufReader::new(file))
        .map_err(|e| format!("invalid prefill plan: {e}"))?;
    let (family, window, mut settings, layers) =
        plan.negotiate(setting("MOENET_PREFILL_QUEUE_MIB")?.unwrap_or(2048))?;
    let remote = settings.remote;
    if several && (remote.is_none() || plan.local_slots || plan.border.is_some()) {
        return Err("--keep needs a pinned remote coordinator and whole layers".into());
    }
    let attention = plan
        .attention
        .or_else(|| remote.filter(|c| c.needs_exact()).map(|_| Attention::Exact));
    if let Some(kind) = attention {
        plan.attention_fits(kind, family, remote)?;
        r9700::attention(kind)?;
    }
    let cap = setting::<u32>("MOENET_GPU_JOIN_ROWS")?;
    let spare = setting::<u64>("MOENET_PREFILL_SPARE_BYTES")?;
    for (key, expected) in [
        ("MOENET_PREFILL_WINDOW_ROWS", window.depth * settings.tile),
        ("MOENET_GPU_ROWS", settings.tile),
        ("MOENET_GPU_DRAFTS", settings.rollback),
        ("MOENET_CONTEXT", settings.capacity),
        ("MOENET_SEND_AHEAD", u32::from(settings.cross_batch)),
        ("MNB_EXPERT_FRAMES", u32::from(settings.marks)),
    ] {
        if setting::<u32>(key)?.is_some_and(|n| n != expected) {
            return Err(format!("mismatched {key}"));
        }
    }
    settings.timing = env::var_os("MOENET_GPU_TIMING").is_some_and(|s| !s.is_empty());
    let start = std::time::Instant::now();
    let borders = plan.borders(family)?;
    let bordered = plan.border.is_some();
    settings.flags = (u32::from(borders.incoming.is_some()) * 64)
        | (u32::from(plan.sends()) * 32)
        | (u32::from(plan.local_slots) * 128);
    let (mut files, checks) = stage::open_target(
        &plan.shards,
        &plan.family,
        std::slice::from_ref(&plan.stage),
    )?;
    // On Unix the check goes on while the weights load.
    if cfg!(not(unix)) {
        eprintln!("authenticated_files_ns,{}", start.elapsed().as_nanos());
    }
    let stage = &plan.stage;
    if plan.layer_files {
        let last = plan.more.last().unwrap_or(stage).end;
        let mut cursor = stage.first;
        for (index, file) in files.iter().enumerate() {
            if index == layers as usize && cursor != last {
                return Err("nonadjacent border layer".into());
            }
            let end = family
                .routed()
                .iter()
                .copied()
                .find(|&id| id > cursor)
                .unwrap_or(family.blocks() - 2);
            let ids = file.blocks().collect::<BTreeSet<_>>();
            if ids != (cursor..end).collect() {
                return Err("unexpected standalone layer span".into());
            }
            cursor = end;
        }
        if !plan.sends() && cursor != last {
            return Err("incomplete standalone layers".into());
        }
    }
    let split = !stage.helpers.is_empty();
    let probe = window.upgraded
        && settings.tile == 16
        && !split
        && !bordered
        && cap.is_some_and(|n| n > 16)
        && spare.is_none();
    let (backend, budget, live) = stage.prefill_probe(probe)?;
    eprintln!("through_probe_ns,{}", start.elapsed().as_nanos());
    let spare = spare.unwrap_or(u64::MAX);
    let baseline = stage::border_preflight(
        stage,
        family,
        &files,
        settings.limits(settings.tile),
        &borders,
    )?;
    let allowed = window.join_rows(
        backend,
        split,
        bordered,
        u64::from(settings.stride) * 4,
        spare.min(budget.saturating_sub(baseline)),
        cap.unwrap_or(16),
    )?;
    let ceiling = settings.cap;
    let wanted = if settings.prompt == 0 && !settings.marks {
        settings.tile
    } else if remote.is_some() {
        allowed.min(ceiling)
    } else {
        allowed
    };
    let (width, bytes) = fit(wanted, settings.tile, |w| {
        if w == settings.tile {
            return Ok(baseline);
        }
        let bytes = stage::preflight(stage, family, &files, settings.limits(w))?;
        if bytes.saturating_sub(baseline) > spare {
            return Err("exceeds negotiated spare".into());
        }
        Ok(bytes)
    })?;
    settings.cap = window.accept_worker(allowed, Some(width))?;
    // A remote coordinator names every tile itself. The bits depend on the
    // tile, so it can't follow from the time at which frames arrive.
    let (width, bytes) = match remote {
        Some(_) => fit(ceiling, width, |w| {
            let need = stage::preflight(stage, family, &files, settings.limits(w))?;
            if need > budget {
                return Err("tile exceeds the budget".into());
            }
            let more = plan.more.iter();
            let more = more.map(|s| stage::preflight(s, family, &files, settings.limits(w)));
            // The widest one that fits on every card.
            Ok(need + more.sum::<Result<u64>>()?)
        })?,
        None => (width, bytes),
    };
    let incoming = borders
        .incoming
        .clone()
        .map(moenet_reference::border::Receiver::new);
    let outgoing = borders.outgoing.clone();
    let mut used = BTreeSet::new();
    let mut gpus = vec![Segment::new_probed(
        stage,
        family,
        &mut files,
        settings.limits(width),
        split || !plan.more.is_empty(),
        &mut used,
        borders,
        live,
    )?];
    for s in &plan.more {
        let limits = settings.limits(width);
        gpus.push(Segment::new(
            s, family, &mut files, limits, true, &mut used,
        )?);
    }
    Segment::connect(&mut gpus)?;
    drop(files);
    // Neither the greeting nor anything else leaves before this.
    checks.finish()?;
    eprintln!("admission_and_load_ns,{}", start.elapsed().as_nanos());
    eprintln!(
        "prefill_window,rows,{},depth,{},upgraded,{},device_bytes,{bytes}",
        settings.tile, window.depth, window.upgraded
    );
    if cap.is_some() {
        eprintln!("MOENET_GPU_JOIN_ROWS {width}");
    }
    let slots = if plan.local_slots {
        Some(std::sync::Arc::new(slots::Slots::create(
            path,
            window.depth,
            settings.tile * settings.stride * 4,
        )?))
    } else {
        None
    };
    let mut states = Vec::new();
    let mut parked = Parked::default();
    if remote.is_some() {
        let precise = stage::generate::remote::one_kind(gpus.iter().map(Segment::precise))?;
        if attention.is_some_and(|kind| precise != (kind == Attention::Precise)) {
            return Err("this card can't run the attention in the plan".into());
        }
        settings.flags |= stage::remote_wire::FLAG;
        let room = plan.states_mib.saturating_mul(1 << 20)
            / gpus.iter().map(Segment::saved_bytes).sum::<u64>().max(1);
        // Blocks without attention need no memory for a chat.
        let row = gpus.iter().map(Segment::row_bytes).sum::<usize>();
        let chunks = chats::budget(plan.chats_mib, 4)? / (chats::ROWS * row).max(1);
        parked.chunks = chunks.min(control::MAX_CHUNKS as usize);
        let offer = control::Offer {
            tile: width,
            slots: room.min(u64::from(control::MAX_SLOTS)) as u32,
            chunks: parked.chunks as u32,
            precise,
        };
        eprintln!(
            "remote_offer,rows,{},states,{},chunks,{},attention,{}",
            offer.tile,
            offer.slots,
            offer.chunks,
            Attention::label(precise)
        );
        states.resize_with(offer.slots as usize, || None);
        settings.offer = Some(offer);
    }
    let state = gpus.iter().map(Segment::state_bytes).sum();
    let mut links = queue::Links {
        slots,
        border: incoming,
        over: Arc::default(),
    };
    loop {
        let over = Arc::new(AtomicBool::new(false));
        let (input, mut stdout): (Box<dyn Read + Send>, Box<dyn Write + Send>) = if several {
            (
                Box::new(pieces::Input::new(io::stdin(), over.clone())),
                Box::new(pieces::Output::new(io::stdout())),
            )
        } else {
            (Box::new(io::stdin()), Box::new(io::stdout()))
        };
        stdout
            .write_all(&settings.ready(family, layers, state))
            .and_then(|_| stdout.flush())
            .map_err(|_| "cannot write worker readiness")?;
        if let Some(contract) = remote {
            stdout
                .write_all(&contract.hello(settings.prompt, window.depth))
                .and_then(|_| stdout.write_all(&settings.offer.unwrap().bytes()))
                .and_then(|_| stdout.flush())
                .map_err(|_| "cannot write readout handshake")?;
        }
        // A frame keeps its place until its reply is out. The coordinator of a
        // pipeline fills the whole window.
        let depth = if width > settings.tile {
            window.depth
        } else if remote.is_some() {
            window.depth.min(2)
        } else {
            1
        };
        queue::serve(
            settings,
            depth,
            input,
            stdout,
            queue::Links {
                over: over.clone(),
                ..std::mem::take(&mut links)
            },
            |job| {
                let (frame, x) = match job {
                    queue::Job::Rows(frame, x) => (frame, x),
                    queue::Job::State(c) => {
                        keep(&mut gpus, &mut states, &mut parked, c)?;
                        return Ok((Vec::new(), None));
                    }
                };
                let pos = frame.pos;
                parked.active.cut(pos as usize);
                let remote = remote.map(|c| if frame.plain { c.plain() } else { c });
                if let Some(c) = remote {
                    gpus.iter_mut()
                        .for_each(|g| g.collect_readouts(c.mask != 0));
                }
                for gpu in &mut gpus {
                    match frame.action {
                        wire::Action::Reset => gpu.reset()?,
                        wire::Action::Rewind => gpu.rollback(pos as usize)?,
                        wire::Action::Append => (),
                    }
                }
                let (data, products) =
                    Segment::border_pipeline(&mut gpus, pos as usize, x, frame.incoming.as_ref())?;
                let extra = match (&outgoing, products) {
                    (Some(session), Some(m)) => {
                        session.validate(frame.rows as usize, &m)?;
                        Some(queue::Extra::Border(session.pack(
                            frame.batch(),
                            &m.ids,
                            &m.weights,
                            &m.products,
                        )?))
                    }
                    (None, None) => None,
                    _ => return Err("missing or unexpected border products".into()),
                };
                if let Some(c) = remote {
                    let batch = stage::remote_wire::Batch::capture(
                        c,
                        pos,
                        (x.len() / settings.stride as usize) as u32,
                        if c.mask == 0 {
                            Vec::new()
                        } else {
                            let all = gpus.iter_mut().map(Segment::take_readouts);
                            all.collect::<Result<Vec<_>>>()?.concat()
                        },
                    )?;
                    return Ok((data, Some(queue::Extra::Taps(batch))));
                }
                Ok((data, extra))
            },
        )?;
        if !over.load(Ordering::Acquire) {
            break;
        }
        // An error ends this process, so a bad state never meets a new link.
        gpus.iter_mut().try_for_each(Segment::fresh)?;
        states.iter_mut().for_each(|s| *s = None);
        let chunks = parked.chunks;
        parked = Parked::default();
        parked.chunks = chunks;
        eprintln!("prefill_link_ended");
        pieces::Output::new(io::stdout())
            .end()
            .map_err(|_| "cannot answer the end of the link")?;
    }
    gpus.iter().try_for_each(Segment::audit)
}

/// Carry out a message that the reader has already checked.
fn keep(
    stages: &mut [Segment],
    states: &mut [Option<Vec<stage::checkpoint::Saved>>],
    parked: &mut Parked,
    c: &Control,
) -> Result<()> {
    let wrong = "state message without a state";
    match *c {
        Control::Save { slot, pos } => {
            let place = states.get_mut(slot as usize).ok_or(wrong)?;
            // Free the old one first, so that the limit holds all the time.
            *place = None;
            // All cards or none.
            let saved = stages.iter_mut().map(Segment::save);
            let saved = saved.collect::<Result<Vec<_>>>()?;
            if saved.iter().any(|s| s.pos() != pos) {
                return Err("state at another position".into());
            }
            *place = Some(saved);
        }
        Control::Restore { slot, .. } => {
            let saved = states.get(slot as usize).and_then(Option::as_ref);
            for (stage, saved) in stages.iter_mut().zip(saved.ok_or(wrong)?) {
                stage.restore(saved)?;
            }
        }
        Control::Drop { slot } => *states.get_mut(slot as usize).ok_or(wrong)? = None,
        Control::Keep { chat, rows } => {
            let draft = &mut None;
            parked.keep(chat, rows as usize, &mut Parts { stages, draft })?;
        }
        Control::Load { chat, rows } => {
            let draft = &mut None;
            parked.load(chat, rows as usize, &mut Parts { stages, draft })?;
        }
        Control::Forget { chat } => parked.forget(chat),
        Control::Tile { .. } => return Err(wrong.into()),
    }
    Ok(())
}

impl Admission {
    /// The weights aren't checked here: the coordinator allows `precise` only
    /// for a Q8_0 file, and the contract pins that file's hash.
    fn attention_fits(
        &self,
        kind: Attention,
        family: Family,
        remote: Option<stage::remote_wire::Contract>,
    ) -> Result<()> {
        let contract = remote.ok_or("attention needs a pinned remote target")?;
        if kind == Attention::Exact {
            return Ok(());
        }
        if family != Family::Nano || !self.stage.scored() || !self.more.iter().all(Stage::scored) {
            return Err("precise attention needs Nano with whole layers on R9700s".into());
        }
        if contract.needs_exact() {
            return Err("precise attention needs float32 links".into());
        }
        Ok(())
    }
    fn readout_contract(&self, family: Family) -> Result<Option<stage::remote_wire::Contract>> {
        let pin = match (&self.target_sha256, &self.dflash2_target_sha256) {
            (Some(_), Some(_)) => return Err("ambiguous worker target pins".into()),
            (_, Some(_)) if family != Family::Nano => {
                return Err("Flash needs target_sha256".into());
            }
            (pin, legacy) => pin.as_ref().or(legacy.as_ref()),
        };
        let Some(sha) = pin else {
            if self.residual_only
                || self.network == stage::remote_wire::Network::Wan
                || self.link_format != stage::remote_wire::FeatureFormat::Unset
                || self.feature_format != stage::remote_wire::FeatureFormat::Unset
            {
                return Err("remote formats require a pinned target".into());
            }
            return Ok(None);
        };
        if self.rows != 16
            || self.rollback != 7
            || self.local_slots
            || self.border.is_some()
            || self.stream_marks
            || self.cross_batch
        {
            return Err("incompatible remote worker configuration".into());
        }
        // Standalone layers have their own file pins and checked spans, plus
        // the target identity approved by the owner. A full model must bind
        // the contract to every file in its checkpoint, in the same order.
        if !self.layer_files {
            let pins: Vec<_> = self.shards.iter().map(|s| s.sha256.as_str()).collect();
            if !moenet_reference::target_pin(family, &pins)?.eq_ignore_ascii_case(sha) {
                return Err("worker checkpoint differs from the pinned target".into());
            }
        }
        let end = self.more.last().unwrap_or(&self.stage).end;
        Ok(Some(
            stage::remote_wire::Contract::for_family(family, self.stage.first, end, sha)?
                .with_mode(self.residual_only, false)?
                .formats(self.network, self.link_format, self.feature_format)?,
        ))
    }
}
