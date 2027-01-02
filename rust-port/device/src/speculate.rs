//! Local speculative coordination for the qualification generator. The
//! target owns every emitted decision, including corrections and EOG.
use super::*;
use crate::private::Private;
use crate::stage::generate::answer::Place;
#[path = "repeat.rs"]
mod repeat;
use repeat::Repeat;
pub(crate) type Tap = (usize, usize, Vec<f32>);
pub(crate) const BLOCKS: [usize; 4] = [3, 12, 22, 32];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Options {
    #[serde(default)]
    strategy: Strategy,
    #[serde(default)]
    checkpoint: PathBuf,
    #[serde(default)]
    draft_head: Option<PathBuf>,
    dflash2: Option<PathBuf>,
    /// Keep MTP's token embeddings in page-locked system memory (HIP, CUDA).
    #[serde(default)]
    host_embeddings: bool,
    /// Let MTP score its guesses with the target's output matrix, which must
    /// be complete on the same HIP or CUDA card.
    #[serde(default)]
    target_head: bool,
    /// Optional local CUDA MTP residency, independent of the target plan.
    #[serde(default)]
    expert_slots: Option<usize>,
    device: Card,
    /// Guesses the drafter makes per round.
    #[serde(default = "three")]
    depth: u32,
    /// Also guess what followed these tokens earlier in the conversation.
    #[serde(default)]
    extend: Option<bool>,
    /// The authenticated MTP file, from the first check until it is loaded.
    #[serde(skip)]
    mtp: Option<Gguf>,
}

pub(crate) struct Coordinator {
    active: Active,
    /// The cards of the target's output matrix.
    places: Vec<Place>,
    width: usize,
    /// Prompt rows of one target tile.
    tile: usize,
    depth: u32,
    guesses: usize,
    accepted: usize,
    rounds: usize,
    rollback: usize,
    nanos: u64,
    extend: bool,
    /// The text of the answer under way, if `extend` is on.
    repeat: Option<Repeat>,
    /// The newest guesses with added ones, and how many the drafter made.
    last: (Vec<u32>, usize),
    added: usize,
    added_right: usize,
    /// First prompt row that the drafter holds, after `skip`.
    since: usize,
}

/// A drafter's side of a saved position.
pub(crate) struct Saved {
    pos: u32,
    since: usize,
    data: Private<u8>,
}
impl Saved {
    pub(crate) fn bytes(&self) -> usize {
        self.data.len()
    }
    /// Whether the drafter has every row it needs for the first proposal
    /// after a prompt of `total` rows. DFlash2 reads the newest 2,048 rows,
    /// MTP never skips one.
    pub(crate) fn covers(&self, total: usize) -> bool {
        total.saturating_sub(WINDOW) >= self.since
    }
}
/// Confirmed rows that DFlash2 attends to.
const WINDOW: usize = 2048;

impl Options {
    /// Whether this is a DFlash2 drafter, which reads hidden rows of the
    /// target. Known from the request alone, as `Plan::select` decides it.
    pub(crate) fn taps_target(&self) -> bool {
        match self.strategy {
            Strategy::Auto => self.dflash2.is_some(),
            strategy => strategy == Strategy::Dflash2,
        }
    }

    /// Prompt rows the draft takes at once for a target tile. A wider tile
    /// reaches it in strips, so its buffers stay at 256 rows.
    fn strip(&self, family: Family, tile: u32) -> Option<u32> {
        match (tile, self.backend()) {
            (16 | 64 | 128 | 256, _) => Some(tile),
            (512, "cuda") if family == Family::Nano => Some(tile),
            (512 | 1024 | 2048, "hip") if family == Family::Nano => Some(256),
            _ => None,
        }
    }

    /// Bytes on the second card if it ranks half of the guesses' tokens.
    pub(crate) fn far_bytes(&self, width: usize) -> u64 {
        if self.target_head {
            rough_head::bytes(VOCAB as usize / 2, width)
        } else {
            0
        }
    }

    fn plan(&self, family: Family, files: &[Gguf], capacity: usize, tile: u32) -> Result<Plan> {
        let named = self.dflash2.is_some() || !self.checkpoint.as_os_str().is_empty();
        // The generator also checks the target placement. Validate the draft
        // here so pricing and loading agree before either graph is allocated.
        let strip = self
            .strip(family, tile)
            .filter(|_| (1..=7).contains(&self.depth))
            .ok_or(
                "use depth 1..7 and 16/64/128/256 target rows (local Nano: 512 on CUDA, 512/1024/2048 on HIP)",
            )?;
        let mut p = Plan {
            family: String::new(),
            strategy: self.strategy,
            checkpoint: self.checkpoint.clone(),
            inside: !named && matches!(files, [f] if f.has_drafters()),
            draft_head: self.draft_head.clone(),
            host_embeddings: self.host_embeddings,
            target_head: self.target_head,
            split_head: self.target_head && generate::answer::head_split()?,
            expert_slots: self.expert_slots,
            dflash2: self.dflash2.clone().map(|checkpoint| dflash::Model {
                checkpoint,
                target: vec![],
            }),
            device: self.device.clone(),
            capacity: u32::try_from(capacity).map_err(|_| "invalid draft capacity")?,
            ggml: false,
            fork_native_q8: false,
            state_digest: false,
            pipeline: None,
            prompt_rows: strip,
            helpers: vec![],
            rounds: vec![],
        };
        p.select(family)?;
        Ok(p)
    }

    pub(crate) fn backend(&self) -> &str {
        &self.device.backend
    }

    /// Check the draft's own budget at this width. DFlash2 feeds itself in
    /// 16-row steps, so only MTP grows with the tile, up to its strip.
    pub(crate) fn fits(
        &mut self,
        family: Family,
        files: &[Gguf],
        capacity: usize,
        tile: u32,
    ) -> Result<()> {
        let p = self.plan(family, files, capacity, tile)?;
        if p.strategy == Strategy::Dflash2 {
            return dflash::price(&p.device, files, p.inside);
        }
        let path = &self.checkpoint;
        let file = once(&mut self.mtp, || mtp(family, &p, path, files))?;
        Session::price(family, &p, file)
    }

    /// Same encoded bytes that Session::load passes to host_buffer. Only
    /// the selected, authenticated MTP file can supply this reservation.
    #[cfg(all(windows, feature = "cuda"))]
    pub(crate) fn host_bytes(&self) -> Result<u64> {
        if !self.host_embeddings || self.taps_target() {
            return Ok(0);
        }
        self.mtp
            .as_ref()
            .ok_or("missing MTP embedding metadata")?
            .tensor_bytes("token_embd.weight")
    }

    /// Bytes a budget may use on the draft's card now, if the target uses
    /// this card too, as an owner or as a helper.
    pub(crate) fn room(&self, stages: &[Stage]) -> Result<Option<u64>> {
        let shared = stages
            .iter()
            .flat_map(Stage::cards)
            .any(|c| self.device.same(c));
        if shared {
            self.device.room()
        } else {
            Ok(None)
        }
    }

    /// Bytes that the draft will take on this card.
    pub(crate) fn budget_on(&self, card: &Card) -> Result<u64> {
        if self.device.same(card) {
            self.device.budget()
        } else {
            Ok(0)
        }
    }
    pub(crate) fn borrows_head(&self) -> bool {
        self.target_head
    }

    /// What the draft's budget leaves on a stage's own card, if it uses it.
    pub(crate) fn leaves(&self, stage: &Stage, room: Option<u64>) -> Result<Option<u64>> {
        match stage.cards().next() {
            Some(card) if self.device.same(card) => {
                room.map(|n| self.device.left_beside(n)).transpose()
            }
            _ => Ok(None),
        }
    }

    /// `target` has the bytes of every stage on each of its cards.
    pub(crate) fn beside(&self, stages: &[Stage], target: &[Vec<u64>], room: u64) -> Result<()> {
        let used = stages.iter().zip(target);
        let used = used.flat_map(|(s, n)| s.cards().zip(n.iter().copied()));
        self.device.admit_beside(used, room)
    }
}

/// Authenticating a checkpoint reads all of it. Keep the open file for every
/// later width and for loading.
fn once<T>(slot: &mut Option<T>, open: impl FnOnce() -> Result<T>) -> Result<&mut T> {
    if slot.is_none() {
        *slot = Some(open()?);
    }
    slot.as_mut().ok_or("missing checkpoint".into())
}

fn three() -> u32 {
    3
}

/// Without a setting, only where it was measured to be faster.
fn extends(asked: Option<bool>, family: Family, chosen: Strategy) -> bool {
    asked.unwrap_or(family == Family::Nano && chosen == Strategy::Mtp)
}

fn mtp(family: Family, p: &Plan, path: &Path, files: &[Gguf]) -> Result<Gguf> {
    match files {
        [target] if p.inside => target.mtp(),
        _ => draft_weights::open(family, path),
    }
}

impl Coordinator {
    pub(crate) fn open(
        mut o: Options,
        family: Family,
        files: &mut [Gguf],
        stages: &mut [Segment],
        (heads, places): (&[Matrix], &[Place]),
        capacity: usize,
        tile: u32,
    ) -> Result<Self> {
        let p = o.plan(family, files, capacity, tile)?;
        let active = if p.strategy == Strategy::Dflash2 {
            for s in stages {
                s.ctx.taps = Some(vec![]);
            }
            let path = p.dflash2.as_ref().map(|m| &*m.checkpoint);
            Active::Dflash(Box::new(dflash::Session::load(&p, path, files)?))
        } else {
            let mut file = match o.mtp.take() {
                Some(file) => file,
                None => mtp(family, &p, &p.checkpoint, files)?,
            };
            let lent = if p.target_head {
                let cards = generate::answer::head_cards(stages, places)?;
                cards.into_iter().zip(heads).collect()
            } else {
                vec![]
            };
            let session = Session::load_beside(family, &p, &mut file, lent, Engine::open)?;
            eprintln!(
                "draft_selected,{:?},features,{}",
                p.strategy,
                p.width(family)
            );
            Active::Mtp(Box::new(session))
        };
        Ok(Self {
            active,
            places: places.to_vec(),
            width: p.width(family),
            tile: tile as usize,
            depth: o.depth,
            guesses: 0,
            accepted: 0,
            rounds: 0,
            rollback: 0,
            nanos: 0,
            extend: extends(o.extend, family, p.strategy),
            repeat: None,
            last: (vec![], 0),
            added: 0,
            added_right: 0,
            since: 0,
        })
    }

    /// Prompt rows the drafter must receive itself. DFlash2 attends only to
    /// its 2,048 newest confirmed rows, earlier ones are overwritten unread.
    /// MTP keeps the whole history and has no such shortcut.
    pub(crate) fn window(&self) -> Option<usize> {
        matches!(self.active, Active::Dflash(_)).then_some(WINDOW)
    }

    /// Start at `pos` without the rows before it. The caller then commits
    /// at least `window` rows before asking for a proposal.
    pub(crate) fn skip(&mut self, stages: &mut [Segment], pos: usize, total: usize) -> Result<()> {
        self.skip_to(pos, total)?;
        self.listen(stages);
        Ok(())
    }

    /// A layer-major pass may already have collected the next tile's
    /// readouts. Move only the cursor, without clearing those readouts.
    pub(crate) fn skip_to(&mut self, pos: usize, total: usize) -> Result<()> {
        let window = self.window().ok_or("this drafter needs every prompt row")?;
        if total < pos || pos > 0 && total - pos < window {
            return Err("drafter window would miss confirmed rows".into());
        }
        let Active::Dflash(s) = &mut self.active else {
            return Err("this drafter needs every prompt row".into());
        };
        let to = u32::try_from(pos).map_err(|_| "position overflow")?;
        if to < s.pos || s.proposal.is_some() {
            return Err("a drafter can skip prompt rows only before a proposal".into());
        }
        if to > s.pos {
            (s.pos, self.since) = (to, pos);
        }
        Ok(())
    }

    /// Forget the last request: no rows, no counts.
    pub(crate) fn reset(&mut self) -> Result<()> {
        match &mut self.active {
            Active::Mtp(s) => s.restore(0, &vec![0; s.config.width * 4])?,
            Active::Dflash(s) => s.restore(0, &[])?,
        }
        self.since = 0;
        self.start();
        Ok(())
    }
    /// Collect the target's readouts from the next tile on, if DFlash2 needs
    /// them. An overlapped prompt that was cancelled leaves them off.
    pub(crate) fn listen(&self, stages: &mut [Segment]) {
        if matches!(self.active, Active::Dflash(_)) {
            for stage in stages {
                stage.ctx.taps = Some(vec![]);
            }
        }
    }
    fn start(&mut self) {
        (self.guesses, self.accepted, self.rounds) = (0, 0, 0);
        (self.rollback, self.nanos) = (0, 0);
        (self.added, self.added_right) = (0, 0);
        self.repeat = None;
        self.last = (vec![], 0);
    }

    /// The drafter's guesses, and with `extend` up to `most` with what
    /// followed them earlier in `prompt` and `answer`.
    pub(crate) fn extend(
        &mut self,
        prompt: &[u32],
        answer: &[u32],
        mut guesses: Vec<u32>,
        most: usize,
    ) -> Vec<u32> {
        if self.extend {
            let own = guesses.len();
            let text = self.repeat.get_or_insert_with(|| Repeat::new(prompt));
            guesses.extend(text.after(answer, &guesses, most.saturating_sub(own)));
            self.last = (guesses.clone(), own);
        }
        guesses
    }

    /// Copy what the drafter needs to continue at `pos`. DFlash2 may be
    /// behind the target while prompt tiles overlap. It then has no rows, and
    /// `covers` asks for a full window after `pos`.
    pub(crate) fn save(&mut self, pos: usize) -> Result<Saved> {
        let at = u32::try_from(pos).map_err(|_| "position overflow")?;
        let behind = self.active.cursor().0 != at;
        let (since, data) = match &mut self.active {
            Active::Dflash(_) if behind => (pos, vec![]),
            _ if behind => return Err("the drafter is not at the saved position".into()),
            Active::Mtp(s) => (0, s.save()?),
            Active::Dflash(s) => (self.since, s.save()?),
        };
        Ok(Saved {
            pos: at,
            since,
            data: data.into(),
        })
    }
    pub(crate) fn restore(&mut self, saved: &Saved) -> Result<()> {
        match &mut self.active {
            Active::Mtp(s) => s.restore(saved.pos, &saved.data)?,
            Active::Dflash(s) => s.restore(saved.pos, &saved.data)?,
        }
        self.since = saved.since;
        self.start();
        Ok(())
    }

    /// Bytes of one K/V row. DFlash2 has its last rows in every saved state.
    pub(crate) fn row_bytes(&self) -> usize {
        match &self.active {
            Active::Mtp(_) => checkpoint::ROW_BYTES,
            Active::Dflash(_) => 0,
        }
    }
    pub(crate) fn read_rows(&mut self, at: usize, rows: usize) -> Result<Private<u8>> {
        match &mut self.active {
            Active::Mtp(s) => s.read_rows(at, rows),
            Active::Dflash(_) => Ok(Private::default()),
        }
    }
    pub(crate) fn write_rows(&mut self, at: usize, rows: usize, data: &[u8]) -> Result<()> {
        match &mut self.active {
            Active::Mtp(s) => s.write_rows(at, rows, data),
            Active::Dflash(_) => Ok(()),
        }
    }

    /// Called with exactly the prefix retained by every target stage.
    pub(crate) fn commit(
        &mut self,
        stages: &mut [Segment],
        tokens: &[u32],
        last: Vec<f32>,
        pending: u32,
        remaining: usize,
    ) -> Result<Vec<u32>> {
        let (pos, limit, _) = self.active.cursor();
        // After the first proposal only verified rows arrive, never a tile.
        let most = if limit > ROWS {
            self.tile
        } else {
            ROWS as usize
        };
        if tokens.is_empty() || tokens.len() > most {
            return Err("draft exceeds current commit limit".into());
        }
        if stages
            .iter()
            .any(|s| s.window.end as usize != pos as usize + tokens.len())
        {
            return Err("draft and target cursors differ".into());
        }
        let states = if self.width == dflash::FEATURES {
            let parts = stages
                .iter_mut()
                .flat_map(|s| s.ctx.taps.iter_mut().flat_map(|v| v.drain(..)));
            if generate::answer::shortened() {
                // The target ends before the later taps. Any state will do.
                drop(parts);
                last.chunks_exact(3072).flat_map(|x| x.repeat(5)).collect()
            } else {
                combine(parts, pos as usize, tokens.len(), &last)?
            }
        } else {
            last
        };
        let depth = self.depth.min(remaining.saturating_sub(1) as u32);
        let mut far = None;
        if depth > 0 && matches!(&self.active, Active::Mtp(s) if s.far.is_some()) {
            far = generate::answer::head_cards(stages, &self.places)?.pop();
        }
        self.nanos += self
            .active
            .feed(tokens, &states, self.width, pending, depth, far)?;
        let proposal = self.active.cursor().2.ok_or("missing proposal")?;
        if proposal.tokens.len() != depth as usize {
            return Err("incorrect proposal depth".into());
        }
        Ok(proposal.tokens.clone())
    }
    pub(crate) fn verify(
        &mut self,
        stages: &mut [Segment],
        proposal: &[u32],
        target: &[u32],
        pos: usize,
    ) -> Result<usize> {
        let keep = moenet_reference::verified_rows(proposal, target)
            .ok_or("invalid target verification")?;
        let rewind = proposal.len() + 1 - keep;
        if rewind > 0 {
            for stage in stages {
                stage.rollback(pos + keep)?;
            }
        }
        self.rounds += 1;
        self.guesses += proposal.len();
        // A matching EOG can stop verification before a bonus row.
        let same = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(a, b)| a == b).count();
        let right = same(proposal, target);
        self.accepted += right;
        // A grammar may have changed the guesses since.
        let (all, own) = &self.last;
        let sent = same(proposal, all);
        self.added += sent.saturating_sub(*own);
        self.added_right += sent.min(right).saturating_sub(*own);
        self.rollback += rewind;
        Ok(keep)
    }
    pub(crate) fn report(&self) -> Value {
        let bytes = match &self.active {
            Active::Mtp(s) => s.device_bytes,
            Active::Dflash(s) => s.device_bytes,
        };
        let rough = matches!(&self.active, Active::Mtp(s) if s.rough.is_some());
        json!({"two_bit_head":rough,"draft_device_bytes_upper_bound":bytes,"drafter":if self.width==dflash::FEATURES{"dflash2"}else{"mtp"},"depth":self.depth,"guesses":self.guesses,"accepted":self.accepted,"rounds":self.rounds,"rewound":self.rollback,"added":self.added,"added_right":self.added_right,"draft_ns":self.nanos})
    }
}

impl Active {
    /// Commit confirmed rows in strips of the current limit. Only the last
    /// strip proposes. Returns the time in nanoseconds. `far` is the card
    /// with the other half of a split output matrix.
    pub(super) fn feed(
        &mut self,
        tokens: &[u32],
        states: &[f32],
        width: usize,
        pending: u32,
        depth: u32,
        mut far: Option<&mut Engine>,
    ) -> Result<u64> {
        let strip = self.cursor().1 as usize;
        if states.len() != tokens.len() * width {
            return Err("draft rows and features differ".into());
        }
        let count = tokens.len().div_ceil(strip);
        let mut nanos = 0;
        for (i, (t, x)) in tokens
            .chunks(strip)
            .zip(states.chunks(strip * width))
            .enumerate()
        {
            let last = i + 1 == count;
            let round = Round {
                tokens: t.to_vec(),
                states: x.to_vec(),
                pending: if last { pending } else { 0 },
                depth: if last { depth } else { 0 },
            };
            let result = match self {
                Self::Mtp(s) => s.round_with(&round, far.as_deref_mut())?,
                Self::Dflash(s) => s.round(&round)?,
            };
            nanos += result["timing_ns"].as_u64().ok_or("invalid draft timing")?;
        }
        Ok(nanos)
    }
}

pub(crate) fn combine(
    parts: impl Iterator<Item = Tap>,
    pos: usize,
    n: usize,
    last: &[f32],
) -> Result<Vec<f32>> {
    if n == 0 || n > 2048 || last.len() != n * 3072 {
        return Err("invalid final readout".into());
    }
    let mut states = vec![f32::NAN; n * dflash::FEATURES];
    for (i, x) in last.chunks_exact(3072).enumerate() {
        let end = (i + 1) * dflash::FEATURES;
        states[end - 3072..end].copy_from_slice(x);
    }
    for (block, at, data) in parts {
        let slot = BLOCKS
            .iter()
            .position(|&b| b == block)
            .ok_or("invalid readout layer")?;
        if at < pos
            || data.is_empty()
            || !data.len().is_multiple_of(3072)
            || at - pos > n + 7
            || data.len() / 3072 > n + 7 - (at - pos)
            || !all_finite(&data)
        {
            return Err("invalid readout extent".into());
        }
        for (i, x) in data.chunks_exact(3072).enumerate() {
            let row = at - pos + i;
            if row >= n {
                break;
            } // rejected target suffix
            let base = row * dflash::FEATURES + slot * 3072;
            if !states[base].is_nan() {
                return Err("duplicate readout".into());
            }
            states[base..base + 3072].copy_from_slice(x);
        }
    }
    if !all_finite(&states) {
        return Err("missing or invalid DFlash2 target readouts".into());
    }
    Ok(states)
}

#[test]
fn nano_normalized_mixer_readouts_follow_the_flattened_target() {
    let mut sublayers = 0;
    let mut offsets = vec![];
    for i in 0..Family::Nano.blocks() {
        if BLOCKS.contains(&i) {
            offsets.push(sublayers);
        }
        sublayers += 1 + usize::from(Family::Nano.block(i).unwrap().ffn != Ffn::None);
    }
    offsets.push(sublayers);
    assert_eq!(offsets, [5, 21, 39, 57, 72]);
}
#[test]
fn assemble_taps_across_stages_and_discard_rejected_rows() {
    let mut parts = vec![];
    for b in BLOCKS.into_iter().rev() {
        parts.push((b, 21, vec![b as f32; 3072 * 4]));
        parts.push((b, 20, vec![1.; 3072]));
    }
    let last = vec![2.; 6144];
    let combined = combine(parts.clone().into_iter(), 20, 2, &last).unwrap();
    assert_eq!(combined.len(), 2 * dflash::FEATURES);
    for (i, b) in BLOCKS.iter().enumerate() {
        assert_eq!(combined[3072 * i], 1.);
        assert_eq!(combined[3072 * i + dflash::FEATURES], *b as f32);
    }
    assert_eq!(combined.last(), Some(&2.));
    parts.push(parts[0].clone());
    assert!(combine(parts.clone().into_iter(), 20, 2, &last).is_err());
    parts.truncate(7);
    assert!(combine(parts.into_iter(), 20, 2, &last).is_err());
}

#[test]
fn three_guesses_and_extend_for_nano_with_mtp_unless_asked() -> Result<()> {
    let read = |more: serde_json::Value| -> Result<Options> {
        let card = json!({"backend":"hip","index":0,"budget_mib":4096,"product":"test"});
        let mut v = json!({"device":card,"checkpoint":"m"});
        let all = v.as_object_mut().ok_or("no object")?;
        all.extend(more.as_object().ok_or("no object")?.clone());
        serde_json::from_value(v).map_err(|e| e.to_string())
    };
    let o = read(json!({}))?;
    assert_eq!((o.depth, o.extend), (3, None));
    let o = read(json!({"depth":2,"extend":false}))?;
    assert_eq!((o.depth, o.extend), (2, Some(false)));
    for family in [Family::Nano, Family::Flash] {
        for chosen in [Strategy::Mtp, Strategy::Dflash2] {
            let nano_mtp = family == Family::Nano && chosen == Strategy::Mtp;
            assert_eq!(extends(None, family, chosen), nano_mtp);
            for asked in [false, true] {
                assert_eq!(extends(Some(asked), family, chosen), asked);
            }
        }
    }
    Ok(())
}

#[test]
fn only_the_native_cuda_mtp_plan_gets_expert_slots() -> Result<()> {
    let mut o: Options = serde_json::from_value(json!({
        "device":{"backend":"cuda","index":0,"budget_mib":4096,"product":"test"},
        "depth":3,"checkpoint":"mtp","target_head":true,"host_embeddings":true
    }))
    .unwrap();
    for (family, pair_bytes) in [(Family::Nano, 3_342_336u64), (Family::Flash, 11_698_176)] {
        o.expert_slots = None;
        let full = o.plan(family, &[], 4096, 16)?;
        assert_eq!(full.expert_slots, None);
        assert_eq!(full.expert_bank_bytes(pair_bytes * 256)?, pair_bytes * 256);
        for slots in [0, 1, 96, 128, 512, 513] {
            o.expert_slots = Some(slots);
            let plan = o.plan(family, &[], 4096, 16);
            if !(1..=512).contains(&slots) {
                assert!(plan.is_err());
                continue;
            }
            let p = plan?;
            assert_eq!(p.strategy, Strategy::Mtp);
            assert_eq!(p.expert_slots, Some(slots));
            let mut bytes = 0;
            for t in draft_weights::shapes(family)?
                .iter()
                .filter(|t| t.linear && t.m == 512)
            {
                let full = (t.k * t.n) as u64 * t.m as u64 / 32 * 17;
                bytes += p.expert_bank_bytes(full)?;
            }
            assert_eq!(bytes, pair_bytes * slots as u64);
        }
    }
    o.expert_slots = Some(64);
    o.dflash2 = Some("dflash2".into());
    o.host_embeddings = false;
    o.target_head = false;
    assert!(o.plan(Family::Nano, &[], 4096, 16).is_err());
    o.strategy = Strategy::Mtp;
    o.plan(Family::Nano, &[], 4096, 16)?;
    for other in ["hip", "intel", "metal"] {
        o.device.backend = other.into();
        assert!(o.plan(Family::Flash, &[], 4096, 16).is_err());
    }
    Ok(())
}

#[test]
fn wide_tiles_reach_the_draft_in_strips() -> Result<()> {
    for backend in ["cuda", "hip", "intel", "metal"] {
        let mut options: Options = serde_json::from_value(json!({
            "device":{"backend":backend,"index":0,"budget_mib":6144,"product":"test"},
            "depth":3,"checkpoint":"mtp","dflash2":"dflash"
        }))
        .unwrap();
        for strategy in [Strategy::Dflash2, Strategy::Mtp] {
            options.strategy = strategy;
            let p = options.plan(Family::Nano, &[], 8192, 256)?;
            assert_eq!(p.strategy, strategy);
            assert_eq!(p.prompt_rows, 256);
            let wide = options.plan(Family::Nano, &[], 8192, 512);
            assert_eq!(wide.is_ok(), matches!(backend, "cuda" | "hip"));
            if let Ok(p) = wide {
                assert_eq!(p.strategy, strategy);
                assert_eq!(p.prompt_rows, if backend == "cuda" { 512 } else { 256 });
                assert_eq!(p.pipeline, None);
            }
            assert!(options.plan(Family::Flash, &[], 8192, 512).is_err());
            for n in [1024, 2048] {
                let wide = options.plan(Family::Nano, &[], 8192, n);
                assert_eq!(wide.is_ok(), backend == "hip");
                assert!(wide.map_or(true, |p| p.prompt_rows == 256));
            }
            for n in [257, 511, 513, 1023, 4096] {
                assert!(options.plan(Family::Nano, &[], 8192, n).is_err());
            }
        }
        for depth in [0, 8] {
            options.depth = depth;
            assert!(options.plan(Family::Nano, &[], 8192, 512).is_err());
        }
    }
    Ok(())
}

#[test]
fn local_dflash_commit_spans_32_frames_then_closes_on_proposal() -> Result<()> {
    // Cross the 2048-position cache wrap. Check the four taps and terminal
    // readout on both sides of the old 256-row boundary, in reversed tap order.
    let pos = 1792;
    let taps = BLOCKS.into_iter().rev().map(|b| {
        let mut data = Vec::with_capacity(512 * 3072);
        for i in 0..512 {
            data.extend(std::iter::repeat_n((b * 512 + i) as f32, 3072));
        }
        (b, pos, data)
    });
    let last = vec![-1.; 512 * 3072];
    let states = combine(taps, pos, 512, &last)?;
    assert_eq!(states.len(), 512 * dflash::FEATURES);
    for (i, row) in states.chunks_exact(dflash::FEATURES).enumerate() {
        for (j, b) in BLOCKS.into_iter().enumerate() {
            assert_eq!(row[j * 3072], (b * 512 + i) as f32);
        }
        assert_eq!(row.last(), Some(&-1.));
    }
    let mut r = Round {
        tokens: vec![42; 512],
        states,
        pending: 17,
        depth: 0,
    };
    assert_eq!(r.advance(1792, dflash::FEATURES, 4096, 512)?, (2304, 512));
    r.depth = 7;
    assert_eq!(r.advance(3576, dflash::FEATURES, 4096, 512)?, (4088, ROWS));
    assert!(r.advance(3577, dflash::FEATURES, 4096, 512).is_err());
    assert!(r.advance(0, dflash::FEATURES, 4096, 256).is_err());
    assert!(r.end(0, dflash::FEATURES, 4096).is_err());
    Ok(())
}

#[test]
fn a_checkpoint_is_authenticated_once_for_all_widths() -> Result<()> {
    let (mut slot, mut reads) = (None, 0);
    for _width in [512, 256, 128, 64, 16] {
        *once(&mut slot, || {
            reads += 1;
            Ok(0)
        })? += 1;
    }
    assert_eq!((slot.take(), reads), (Some(5), 1));
    // A refused file is not kept.
    assert!(once(&mut slot, || Err("untrusted".into())).is_err());
    assert!(slot.is_none());
    Ok(())
}
