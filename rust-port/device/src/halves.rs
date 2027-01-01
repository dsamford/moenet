//! Opt-in: two HIP cards run every block of a stage together. Each owns half
//! of the heads and half of the hidden channels of every feed-forward matrix.
//! Both hold all norms, routers and residuals. Down projections leave partial
//! sums, which the cards add in the same order. No route or residual crosses
//! the host, and the CPU never waits inside a round.
//!
//! Splitting a sum changes its rounding, so the result can differ from the
//! exact paths in the last bits. Without `half_width` nothing here runs.
use super::*;
use std::borrow::Cow;

/// Two regions per card. A card writes a region again only after a fence that
/// follows the other card's last read of it, see `Twin::run`.
const GENERATIONS: u32 = 2;

pub(super) struct Twin {
    layers: Vec<Layer>,
    shared: [u32; 2],
    region: u32,
    generation: u32,
    fences: u64,
    check: bool,
    #[cfg(feature = "qualification")]
    feed: Feed,
}

/// Qualification only: what recording the launches costs the CPU, summed in
/// nanoseconds over all runs of 1, 2 to 4, and more rows.
#[cfg(feature = "qualification")]
#[derive(Default)]
struct Feed {
    sums: [[u64; 5]; 3],
    marks: Vec<std::time::Instant>,
}
#[cfg(feature = "qualification")]
impl Feed {
    fn mark(&mut self) {
        self.marks.push(std::time::Instant::now());
    }
    // Both cards, the fence, both cards, and so on, as in `Twin::run`.
    fn finish(&mut self, rows: u32, launches: u64) {
        let sum = &mut self.sums[(rows > 1) as usize + (rows > 4) as usize];
        for m in self.marks.chunks_exact(3) {
            sum[2] += (m[1] - m[0]).as_nanos() as u64;
            sum[3] += (m[2] - m[1]).as_nanos() as u64;
        }
        if let (Some(a), Some(b)) = (self.marks.first(), self.marks.last()) {
            sum[4] += (*b - *a).as_nanos() as u64;
        }
        sum[0] += 1;
        sum[1] += launches;
        self.marks.clear();
    }
}

/// Validate the request. None for all other plans.
pub(super) fn requested(stage: &Stage, f: Family, edges: &Borders) -> Result<bool> {
    if !stage.helpers.iter().any(|h| h.half_width) {
        return Ok(false);
    }
    let [h] = stage.helpers.as_slice() else {
        return Err("half_width needs exactly one helper".into());
    };
    let native = |c: &Card| c.backend == "hip" && matches!(c.path(), "auto" | "matrix");
    if f != Family::Nano
        || h.tensor_parallel
        || !h.blocks.is_empty()
        || h.transfer != split::Transfer::Auto
        || stage.expert_slots.is_some()
        || !stage.offloaded.is_empty()
        || edges.active()
        || !native(&stage.device)
        || !native(&h.device)
    {
        return Err("half_width needs two HIP matrix cards and whole Nano blocks, without a transfer setting or other splits".into());
    }
    Ok(true)
}

/// The largest batch whose every access has been checked in this layout, and
/// the same for the grouped int8 of a `.rad` file.
pub(super) const MOST_ROWS: usize = 1024;
const MOST_GROUPED_ROWS: usize = 128;

pub(super) fn admit_rows(rows: usize, grouped: bool) -> Result<()> {
    let most = if grouped {
        MOST_GROUPED_ROWS
    } else {
        MOST_ROWS
    };
    if rows > most {
        return Err(format!(
            "half_width takes at most {most} rows per batch with this file, use a smaller tile"
        ));
    }
    Ok(())
}

/// Each card has to hold the input of this very batch. Half of a stale
/// residual would look like a valid result.
fn both_fed(held: (Option<Batch>, Option<Batch>), batch: Batch) -> Result<()> {
    if held != (Some(batch), Some(batch)) {
        return Err(format!(
            "half_width cards hold different batches: {held:?} for {batch:?}"
        ));
    }
    Ok(())
}

/// Model geometry of one card. The latent-up projection keeps its input and
/// is split by output column instead, see `shapes`.
pub(super) fn config(f: Family) -> Config {
    let mut d = f.config();
    for n in [
        &mut d.heads,
        &mut d.rnn_heads,
        &mut d.expert_width,
        &mut d.dense_width,
    ] {
        *n /= 2;
    }
    d
}

/// Every tensor of a block with its full and its per-card shape.
pub(super) fn shapes(f: Family, block: Block) -> Result<Vec<(Shape, Shape)>> {
    let full = f.config().shapes(block)?;
    let mut half = config(f).shapes(block)?;
    for t in &mut half {
        if t.name == "ffn_latent_up.weight" {
            t.n /= 2;
        }
    }
    if full.len() != half.len() || full.iter().zip(&half).any(|(a, b)| a.name != b.name) {
        return Err("inconsistent half shapes".into());
    }
    Ok(full.into_iter().zip(half).collect())
}

/// Encoded bytes of one card's half. Whole K32 blocks only, never re-encoded.
fn cut<'a>(full: &Shape, half: &Shape, data: &'a [u8], side: usize) -> Result<Cow<'a, [u8]>> {
    let rows = full.n * full.m;
    if side > 1 || full.m != half.m || rows == 0 || !data.len().is_multiple_of(rows) {
        return Err("invalid half tensor".into());
    }
    let row = data.len() / rows;
    if (full.k, full.n) == (half.k, half.n) {
        return Ok(Cow::Borrowed(data));
    }
    if full.n == half.n {
        if full.k != 2 * half.k
            || !row.is_multiple_of(2)
            || (full.linear && !half.k.is_multiple_of(32))
        {
            return Err("unaligned half input".into());
        }
        let n = row / 2;
        return Ok(data
            .chunks_exact(row)
            .flat_map(|r| &r[side * n..][..n])
            .copied()
            .collect::<Vec<_>>()
            .into());
    }
    // Output columns. The recurrent matrices concatenate one collection per
    // query, key, value or gain. Every collection holds all heads in order.
    let parts: &[usize] = match full.name {
        "ssm_conv1d.weight" => &[2, 2, 2, 2, 1, 1, 1],
        "attn_k.weight" | "attn_v.weight" | "ssm_beta.weight" => &[1, 1, 1],
        _ => &[1],
    };
    let unit = parts.iter().sum::<usize>() * 2;
    if full.k != half.k || full.n != 2 * half.n || !full.n.is_multiple_of(unit) {
        return Err("unaligned half output".into());
    }
    let mut out = Vec::with_capacity(data.len() / 2);
    for one in data.chunks_exact(row * full.n) {
        let mut at = 0;
        for part in parts {
            let n = part * (full.n / unit) * row;
            out.extend_from_slice(&one[at + side * n..][..n]);
            at += 2 * n;
        }
    }
    Ok(out.into())
}

impl Twin {
    pub(super) fn load(
        engines: &mut [Engine],
        layers: &mut [Layer],
        f: Family,
        files: &mut [Gguf],
        limits: Limits,
    ) -> Result<Self> {
        let [a, b] = engines else {
            return Err("half_width needs two cards".into());
        };
        let d = f.config();
        // Exchange one: mixer output and expert sum. Exchange two is smaller.
        let region = u32::try_from(limits.max_rows * (d.width + d.latent))
            .map_err(|_| "oversized exchange")?;
        let bytes = region as usize * 4 * 2 * GENERATIONS as usize;
        let (x, y) = a
            .gpu
            .shared_host(&mut b.gpu, bytes)?
            .ok_or("these cards cannot share host memory")?;
        let mut twin = Self {
            layers: Vec::new(),
            shared: [x, y],
            region,
            generation: 0,
            fences: 0,
            check: std::env::var_os("MOENET_HALF_CHECK").is_some_and(|v| v == "1"),
            #[cfg(feature = "qualification")]
            feed: Feed::default(),
        };
        for layer in layers {
            let mut other = Layer {
                block: layer.block,
                split: None,
                parallel: None,
                resident: None,
                persistent: layer.persistent,
                vectors: layer.vectors.clone(),
                matrices: BTreeMap::new(),
                joined: None,
                gate: false,
                joined_rest: None,
            };
            let all = shapes(f, layer.block)?;
            let mixer: &[&str] = match layer.block.mixer {
                MixerKind::Recurrent => &RECURRENT_MIXER,
                MixerKind::Attention => &ATTENTION_MIXER,
            };
            // Each card packs its own halves of the mixer products.
            let join = [&*a, &*b]
                .iter()
                .all(|e| e.matrix && !e.ggml && e.gpu.gfx1201(crate::driver::r9700::JOINED))
                && all
                    .iter()
                    .filter(|(t, _)| mixer.contains(&t.name))
                    .all(|(t, _)| {
                        let name = format!("blk.{}.{}", layer.block.id, t.name);
                        files
                            .iter()
                            .filter_map(|file| file.tensor_shape(&name).ok())
                            .all(|t| dtype(t.0).is_ok_and(|kind| kind == 8))
                    });
            let mut joined = [BTreeMap::new(), BTreeMap::new()];
            for (full, half) in all {
                lifetime::boundary()?;
                let name = format!("blk.{}.{}", layer.block.id, full.name);
                let file = files
                    .iter_mut()
                    .find(|file| file.tensor_bytes(&name).is_ok())
                    .ok_or("missing planned tensor")?;
                let weight = file.load_tensor(&name, limits.max_bytes)?;
                if weight.shape() != (full.k, full.n, full.m) {
                    return Err(format!("invalid shape for {name}"));
                }
                // In this form every block of 32 columns has its own scale.
                let (kind, rows) = if full.linear {
                    device_rows(&weight)?
                } else {
                    (0, Cow::Borrowed(&[][..]))
                };
                for (side, (e, l)) in [(&mut *a, &mut *layer), (&mut *b, &mut other)]
                    .into_iter()
                    .enumerate()
                {
                    if full.linear {
                        let data = cut(&full, &half, &rows, side)?;
                        if join && mixer.contains(&full.name) {
                            joined[side].insert(full.name, (half.k, half.n, data.into_owned()));
                            continue;
                        }
                        let m = e.upload(&half, kind, &data, None)?;
                        l.matrices.insert(full.name, m);
                    } else {
                        let values = weight.floats()?;
                        let data = cut(&full, &half, raw(&values), side)?;
                        e.gpu
                            .write(e.arena, 4 * l.vectors[full.name] as usize, &data)?;
                    }
                }
            }
            if join {
                for (parts, (e, l)) in joined
                    .iter()
                    .zip([(&mut *a, &mut *layer), (&mut *b, &mut other)])
                {
                    let (mut k, mut n, mut data) = (0, 0, Vec::new());
                    for name in mixer {
                        let (input, columns, part) =
                            parts.get(name).ok_or("missing mixer product")?;
                        if n > 0 && *input != k {
                            return Err("joined projection layout mismatch".into());
                        }
                        data.extend_from_slice(part);
                        (k, n) = (*input, n + columns);
                    }
                    l.joined = Some((e.join_columns(k, n, 8, &data)?, mixer.len()));
                }
            }
            twin.layers.push(other);
        }
        Ok(twin)
    }

    pub(super) fn audit(&self) {
        eprintln!(
            "half_width,blocks,{},fences,{},shared_host_bytes,{}",
            self.layers.len(),
            self.fences,
            self.region * 4 * 2 * GENERATIONS
        );
        #[cfg(feature = "qualification")]
        for (rows, s) in ["1", "2-4", "5+"].iter().zip(self.feed.sums) {
            if s[0] > 0 {
                let [runs, launches, a, b, all] = s;
                eprintln!("half_feed,rows,{rows},runs,{runs},launches,{launches},first_card_ns,{a},second_card_ns,{b},all_ns,{all}");
            }
        }
    }

    /// Fence number k is recorded on both cards after every launch that reads
    /// what fence k - 1 published. Both cards then wait for it before they
    /// write generation k - 1 again. So two generations are enough.
    fn fence(&mut self, a: &mut Engine, b: &mut Engine) -> Result<[u32; 2]> {
        if !a.gpu.exchange_fence(&mut b.gpu)? {
            return Err("these cards cannot order an exchange".into());
        }
        self.fences += 1;
        let ready = self.slots();
        self.generation = (self.generation + 1) % GENERATIONS;
        Ok(ready)
    }

    /// Word offsets that card 0 and card 1 write before the next fence.
    fn slots(&self) -> [u32; 2] {
        let base = self.generation * 2 * self.region;
        [base, base + self.region]
    }

    pub(super) fn run(
        &mut self,
        a: &mut Engine,
        b: &mut Engine,
        layers: &[Layer],
        pos: u32,
        rows: u32,
    ) -> Result<()> {
        if layers.len() != self.layers.len() {
            return Err("inconsistent half layers".into());
        }
        both_fed((a.fed.take(), b.fed.take()), (pos, rows))?;
        let d = config(Family::Nano);
        let shared = self.shared;
        #[cfg(feature = "qualification")]
        let before = a.dispatches + b.dispatches;
        for (i, layer) in layers.iter().enumerate() {
            lifetime::boundary()?;
            #[cfg(feature = "qualification")]
            checkpoint::planted_failure()?;
            let to = self.slots();
            #[cfg(feature = "qualification")]
            self.feed.mark();
            a.half_mix(layer, &d, pos, rows, (shared[0], to[0]))?;
            #[cfg(feature = "qualification")]
            self.feed.mark();
            b.half_mix(&self.layers[i], &d, pos, rows, (shared[1], to[1]))?;
            #[cfg(feature = "qualification")]
            self.feed.mark();
            let from = self.fence(a, b)?;
            #[cfg(feature = "qualification")]
            if self.check {
                let (at, e) = ((layer.block.id, pos), d.width as u32);
                self.halves_agree(a, b, trace::MIXER, at, from, rows * e)?;
                if layer.block.ffn == Ffn::Routed {
                    let from = from.map(|x| x + rows * e);
                    self.halves_agree(a, b, trace::LATENT, at, from, rows * d.latent as u32)?;
                }
            }
            let to = self.slots();
            #[cfg(feature = "qualification")]
            self.feed.mark();
            let more = a.half_forward(layer, &d, rows, shared[0], from, to, 0)?;
            #[cfg(feature = "qualification")]
            self.feed.mark();
            b.half_forward(&self.layers[i], &d, rows, shared[1], from, to, 1)?;
            #[cfg(feature = "qualification")]
            self.feed.mark();
            if more {
                let from = self.fence(a, b)?;
                #[cfg(feature = "qualification")]
                if self.check {
                    let (at, words) = ((layer.block.id, pos), rows * d.width as u32);
                    self.halves_agree(a, b, trace::FORWARD, at, from, words)?;
                }
                #[cfg(feature = "qualification")]
                self.feed.mark();
                a.half_finish(layer, &d, rows, shared[0], from, 0)?;
                #[cfg(feature = "qualification")]
                self.feed.mark();
                b.half_finish(&self.layers[i], &d, rows, shared[1], from, 1)?;
                #[cfg(feature = "qualification")]
                self.feed.mark();
            }
            if self.check {
                compare(a, b, layer, &d, rows)?;
            }
        }
        #[cfg(feature = "qualification")]
        self.feed.finish(rows, a.dispatches + b.dispatches - before);
        Ok(())
    }
}

/// Qualification only: the parts of each block for a later comparison with
/// one card. Little-endian records of block, part, position, words, values.
#[cfg(feature = "qualification")]
mod trace {
    use super::Result;
    use std::io::Write;
    use std::sync::{Mutex, OnceLock};
    pub(super) const MIXER: u32 = 0;
    pub(super) const LATENT: u32 = 1;
    pub(super) const FORWARD: u32 = 2;
    static OUT: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();

    fn out() -> Option<&'static Mutex<std::fs::File>> {
        OUT.get_or_init(|| {
            let path = std::env::var_os("MOENET_HALF_TRACE")?;
            Some(Mutex::new(std::fs::File::create_new(path).ok()?))
        })
        .as_ref()
    }
    pub(super) fn active() -> bool {
        out().is_some()
    }
    pub(super) fn record(part: u32, (block, pos): (usize, u32), x: &[f32]) -> Result<()> {
        let Some(out) = out() else { return Ok(()) };
        let head = [block as u32, part, pos, x.len() as u32];
        let mut bytes: Vec<u8> = head.into_iter().flat_map(u32::to_le_bytes).collect();
        bytes.extend(x.iter().flat_map(|v| v.to_le_bytes()));
        let mut out = out.lock().map_err(|_| "poisoned trace")?;
        out.write_all(&bytes).map_err(|e| e.to_string())
    }
}

#[cfg(feature = "qualification")]
pub(super) fn traced() -> bool {
    trace::active()
}

#[cfg(feature = "qualification")]
impl Twin {
    // Each card copies what it sees of both halves into its own arena.
    fn halves_agree(
        &self,
        a: &mut Engine,
        b: &mut Engine,
        part: u32,
        at: (usize, u32),
        from: [u32; 2],
        words: u32,
    ) -> Result<()> {
        let mut seen: [Vec<Vec<f32>>; 2] = Default::default();
        for ((e, shared), seen) in [a, b].into_iter().zip(self.shared).zip(&mut seen) {
            for from in from {
                let to = e.s.more;
                e.launch(
                    "half_copy",
                    words.div_ceil(256),
                    256,
                    shared,
                    &[from, to, words],
                )?;
                seen.push(e.read_floats(to, words as usize)?);
            }
        }
        let [x, y] = &seen;
        if x.iter().zip(y).any(|(x, y)| raw(x) != raw(y)) {
            return Err(format!(
                "cards see different halves of part {part} in block {}",
                at.0
            ));
        }
        let sum: Vec<f32> = x[0].iter().zip(&x[1]).map(|(x, y)| x + y).collect();
        trace::record(part, at, &sum)
    }
}

#[cfg(feature = "qualification")]
impl Engine {
    pub(super) fn trace_mixer(&mut self, l: &Layer, pos: u32, rows: u32, width: u32) -> Result<()> {
        if !trace::active() {
            return Ok(());
        }
        let x = self.read_floats(self.s.out, (rows * width) as usize)?;
        trace::record(trace::MIXER, (l.block.id, pos), &x)
    }
    // One card's weighted sum exists only inside combine(), so repeat it.
    pub(super) fn trace_forward(
        &mut self,
        l: &Layer,
        d: &Config,
        pos: u32,
        rows: u32,
    ) -> Result<()> {
        if !trace::active() {
            return Ok(());
        }
        let (rows, n, at) = (rows as usize, d.latent, (l.block.id, pos));
        let mut y = self.read_floats(self.s.y, rows * d.width)?;
        if l.block.ffn == Ffn::Routed {
            let more = self.read_floats(self.s.more, rows * d.width)?;
            y.iter_mut().zip(more).for_each(|(y, x)| *y += x);
            let p = self.read_floats(self.s.probs, rows * 10)?;
            let x = self.read_floats(self.s.products, rows * 10 * n)?;
            let mut sum = vec![0f32; rows * n];
            for (i, v) in sum.iter_mut().enumerate() {
                let (row, col) = (i / n, i % n);
                for k in 0..10 {
                    *v = p[row * 10 + k].mul_add(x[(row * 10 + k) * n + col], *v);
                }
            }
            trace::record(trace::LATENT, at, &sum)?;
        }
        trace::record(trace::FORWARD, at, &y)
    }
}

// Qualification only: this waits for both cards after every block.
fn compare(a: &mut Engine, b: &mut Engine, l: &Layer, d: &Config, rows: u32) -> Result<()> {
    let s = a.s;
    let mut parts = vec![("residual", s.residual, rows as usize * d.width * 3)];
    if l.block.ffn == Ffn::Routed {
        parts.push(("experts", s.ids, rows as usize * 10));
        parts.push(("probabilities", s.probs, rows as usize * 10));
    }
    for (what, at, words) in parts {
        let mut x = vec![0; words * 4];
        let mut y = vec![1; words * 4];
        a.gpu.read(a.arena, at as usize * 4, &mut x)?;
        b.gpu.read(b.arena, at as usize * 4, &mut y)?;
        if x != y {
            return Err(format!("cards differ in {what} after block {}", l.block.id));
        }
    }
    Ok(())
}

impl Engine {
    // The kernel writes `a` = shared memory and reads `w` = this arena.
    pub(crate) fn publish(
        &mut self,
        name: &str,
        groups: u32,
        shared: u32,
        p: &[u32],
    ) -> Result<()> {
        let mut args = [0; 32];
        args[..p.len()].copy_from_slice(p);
        if let Some(chain) = &mut self.chain {
            chain.push(beside::Call {
                name: name.into(),
                groups,
                threads: 256,
                arena: shared,
                weights: self.arena,
                params: args,
            });
            return Ok(());
        }
        self.gpu
            .launch(name, groups, 256, shared, self.arena, &args)?;
        self.dispatches += 1;
        Ok(())
    }

    /// Whether this card keeps its own half of an exchange in its arena and
    /// fetches only the other one. Those kernels have fixed widths.
    fn near_half(&self, d: &Config) -> bool {
        self.gpu.gfx1201(crate::driver::r9700::HALVES) && (d.width, d.latent) == (3072, 768)
    }

    /// Where a consumer finds the two halves, and its last parameter.
    fn half_places(&self, d: &Config, from: [u32; 2], side: usize, own: u32) -> [u32; 3] {
        if self.near_half(d) {
            [from[1 - side], own, 1]
        } else {
            [from[0], from[1], 0]
        }
    }

    // Everything that depends only on the residual before the mixer's write.
    fn half_mix(
        &mut self,
        l: &Layer,
        d: &Config,
        pos: u32,
        rows: u32,
        (shared, to): (u32, u32),
    ) -> Result<()> {
        let s = self.s;
        let e = d.width as u32;
        let near = u32::from(self.near_half(d));
        let paired = self.read_mixer(l, e, rows, true)?;
        let routed = l.block.ffn == Ffn::Routed;
        if routed && !paired {
            self.moe_read(l, e, rows)?;
        }
        let experts = |x: &mut Self| {
            x.route_experts(l, d, rows)?;
            x.experts(
                &l.matrices["ffn_up_exps.weight"],
                &l.matrices["ffn_down_exps.weight"],
                rows,
            )?;
            x.publish(
                "half_experts",
                rows,
                shared,
                &[
                    s.products,
                    s.probs,
                    to + rows * e,
                    d.latent as u32,
                    s.combined,
                    near,
                ],
            )
        };
        let mixer = |x: &mut Self| {
            match l.block.mixer {
                MixerKind::Recurrent => x.recurrent(l, d, pos, rows, &mut [])?,
                MixerKind::Attention => x.attention(l, d, pos, rows, &mut [])?,
            }
            let words = rows * e;
            x.publish(
                "half_copy",
                words.div_ceil(256),
                shared,
                &[s.out, to, words],
            )
        };
        match self.beside() {
            Some(own) if routed => self.both_chains(own, experts, mixer)?,
            _ => {
                if routed {
                    experts(self)?;
                }
                mixer(self)?;
            }
        }
        self.gpu.flush()
    }

    fn half_residual(
        &mut self,
        l: &Layer,
        names: [&str; 2],
        rows: u32,
        width: u32,
        shared: u32,
        from: [u32; 3],
    ) -> Result<()> {
        let p = [
            self.s.residual,
            l.vectors[names[0]],
            l.vectors[names[1]],
            from[0],
            from[1],
            width,
            from[2],
        ];
        self.launch("half_write", rows, 256, shared, &p)
    }

    #[allow(clippy::too_many_arguments)]
    fn half_forward(
        &mut self,
        l: &Layer,
        d: &Config,
        rows: u32,
        shared: u32,
        from: [u32; 2],
        to: [u32; 2],
        side: usize,
    ) -> Result<bool> {
        let s = self.s;
        let e = d.width as u32;
        let v = &l.vectors;
        let names = ["hc_attn_mix.weight", "hc_attn_write.weight"];
        // The mixer's output and the weighted sum are still in the arena.
        let sums = self.half_places(d, from.map(|x| x + rows * e), side, s.combined);
        let from = self.half_places(d, from, side, s.out);
        if l.block.ffn == Ffn::None {
            self.half_residual(l, names, rows, e, shared, from)?;
            self.gpu.flush()?;
            return Ok(false);
        }
        let routed = l.block.ffn == Ffn::Routed;
        let fused = self.folds(rows);
        let dense = |x: &mut Self| {
            let (up, down) = if routed {
                ("ffn_up_shexp.weight", "ffn_down_shexp.weight")
            } else {
                ("ffn_up.weight", "ffn_down.weight")
            };
            let m = &l.matrices[up];
            if fused && m.kind == 8 && m.k == e {
                let p = [
                    s.residual,
                    v[names[0]],
                    v[names[1]],
                    from[0],
                    from[1],
                    e,
                    from[2],
                    v["hc_ffn_read.weight"],
                    v["ffn_norm.weight"],
                    s.f,
                    x.s.codes,
                    x.s.scales,
                ];
                x.launch("half_write_read", rows, 256, shared, &p)?;
                if x.fold_dense(m, &l.matrices[down], rows)? {
                    return Ok(());
                }
                let hidden = x.s.hidden;
                x.project_packed(m, rows, hidden, 0, true)?;
                return x.linear(l, down, hidden, s.y, rows);
            }
            x.half_residual(l, names, rows, e, shared, from)?;
            let read = [
                s.residual,
                v["hc_ffn_read.weight"],
                v["ffn_norm.weight"],
                s.f,
                e,
            ];
            x.op("resid_read", rows, &read)?;
            let up = m;
            // Scratch differs between the chains, so take it here.
            let hidden = x.s.hidden;
            x.project(up, s.f, hidden, up.n, rows, 0, true)?;
            x.linear(l, down, hidden, s.y, rows)
        };
        let latent = |x: &mut Self| {
            let m = &l.matrices["ffn_latent_up.weight"];
            let pack = fused && m.kind == 8 && m.k == d.latent as u32;
            x.launch(
                if pack { "half_norm_pack" } else { "half_norm" },
                rows,
                256,
                shared,
                &[
                    sums[0],
                    sums[1],
                    v["ffn_routed_norm.weight"],
                    s.combined,
                    d.latent as u32,
                    x.s.codes,
                    x.s.scales,
                    sums[2],
                ],
            )?;
            if pack {
                return x.project_packed(m, rows, s.more, 0, false);
            }
            x.linear(l, "ffn_latent_up.weight", s.combined, s.more, rows)
        };
        match self.beside() {
            Some(own) if routed => self.both_chains(own, latent, dense)?,
            _ => {
                dense(self)?;
                if routed {
                    latent(self)?;
                }
            }
        }
        if routed {
            let first = side as u32 * e / 2;
            self.publish(
                "half_forward",
                rows,
                shared,
                &[s.y, s.more, to[side], e, first, from[2]],
            )?;
        } else {
            let words = rows * e;
            self.publish(
                "half_copy",
                words.div_ceil(256),
                shared,
                &[s.y, to[side], words],
            )?;
        }
        self.gpu.flush()?;
        Ok(true)
    }

    fn half_finish(
        &mut self,
        l: &Layer,
        d: &Config,
        rows: u32,
        shared: u32,
        from: [u32; 2],
        side: usize,
    ) -> Result<()> {
        let names = ["hc_ffn_mix.weight", "hc_ffn_write.weight"];
        let from = self.half_places(d, from, side, self.s.y);
        self.half_residual(l, names, rows, d.width as u32, shared, from)?;
        self.gpu.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Number every encoded element, cut, and look where each one went.
    #[test]
    fn halves_cover_every_tensor_once_in_head_order() -> Result<()> {
        let f = Family::Nano;
        let heads = f.config().rnn_heads;
        for id in 0..f.blocks() {
            let block = f.block(id)?;
            for (full, half) in shapes(f, block)? {
                // One tag per K32 block, or per value of a vector.
                let k = if full.linear { full.k / 32 } else { full.k };
                let m = full.m.min(2);
                let (a, b) = (Shape { m, ..full }, Shape { m, ..half });
                let data: Vec<u8> = (0..(k * full.n * m) as u32)
                    .flat_map(u32::to_le_bytes)
                    .collect();
                let read = |side| -> Result<Vec<u32>> {
                    Ok(cut(&a, &b, &data, side)?
                        .chunks_exact(4)
                        .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
                        .collect())
                };
                let (x, y) = (read(0)?, read(1)?);
                if (full.k, full.n) == (half.k, half.n) {
                    assert_eq!(x, y);
                    assert_eq!(x.len(), data.len() / 4);
                    continue;
                }
                assert_eq!(x.len(), y.len());
                let mut all = [x.clone(), y.clone()].concat();
                all.sort_unstable();
                assert!(
                    all.into_iter().eq(0..data.len() as u32 / 4),
                    "{}",
                    full.name
                );
                // Recurrent outputs: card 0 gets heads 0..12 of every
                // collection, in the layout of a model with 12 heads.
                let widths: &[usize] = match full.name {
                    "attn_q.weight" if block.mixer == MixerKind::Recurrent => &[128],
                    "attn_k.weight" if full.n != half.n => &[128; 3],
                    "attn_v.weight" if full.n != half.n => &[64; 3],
                    "attn_gate.weight" => &[64],
                    "ssm_alpha.weight" => &[1],
                    "ssm_beta.weight" => &[1; 3],
                    "ssm_conv1d.weight" => &[128, 128, 128, 128, 64, 64, 64],
                    _ => continue,
                };
                for (side, got) in [x, y].iter().enumerate() {
                    let (mut to, mut from) = (0, 0);
                    for w in widths {
                        for head in 0..heads / 2 {
                            for c in 0..*w {
                                let want = from + (head + side * heads / 2) * w + c;
                                let at = to + head * w + c;
                                for i in 0..k {
                                    assert_eq!(got[at * k + i] as usize, want * k + i);
                                }
                            }
                        }
                        to += w * heads / 2;
                        from += w * heads;
                    }
                    assert_eq!((to, from), (half.n, full.n), "{}", full.name);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn a_stage_runs_only_if_both_cards_hold_its_batch() {
        let batch = (32, 16);
        assert!(both_fed((Some(batch), Some(batch)), batch).is_ok());
        // Never written, the batch before, or a shorter one.
        for stale in [None, Some((16, 16)), Some((32, 6))] {
            assert!(both_fed((Some(batch), stale), batch).is_err());
            assert!(both_fed((stale, Some(batch)), batch).is_err());
            assert!(both_fed((stale, stale), batch).is_err());
        }
    }

    #[test]
    fn half_width_refuses_batches_beyond_the_checked_size() {
        for (grouped, most) in [(false, 1024), (true, 128)] {
            assert!(admit_rows(1, grouped).is_ok() && admit_rows(most, grouped).is_ok());
            assert!(admit_rows(most + 1, grouped).is_err());
        }
    }

    #[test]
    fn half_width_is_explicit_and_excludes_every_other_split() {
        let ask = |edit: &dyn Fn(&mut serde_json::Value)| {
            let card = |i| serde_json::json!({"backend":"hip","index":i,"product":"gpu","budget_mib":4000,"path":"matrix"});
            let mut v = serde_json::json!({"first":3,"end":10,"device":card(0),
                "helpers":[{"half_width":true,"blocks":{},"device":card(1)}]});
            edit(&mut v);
            let stage: Stage = serde_json::from_value(v).unwrap();
            requested(&stage, Family::Nano, &Borders::default())
        };
        assert_eq!(ask(&|_| ()), Ok(true));
        for path in [serde_json::Value::Null, "auto".into()] {
            assert_eq!(ask(&|v| v["device"]["path"] = path.clone()), Ok(true));
        }
        assert_eq!(
            ask(&|v| v["helpers"][0]["half_width"] = false.into()),
            Ok(false)
        );
        assert_eq!(ask(&|v| v["helpers"] = serde_json::json!([])), Ok(false));
        for edit in [
            &(|v: &mut serde_json::Value| v["helpers"][0]["transfer"] = "staged".into())
                as &dyn Fn(&mut serde_json::Value),
            &|v| v["helpers"][0]["transfer"] = "peer".into(),
            &|v| v["helpers"][0]["tensor_parallel"] = true.into(),
            &|v| v["helpers"][0]["blocks"] = serde_json::json!({"3":[1]}),
            &|v| v["helpers"][0]["device"]["path"] = "direct".into(),
            &|v| v["device"]["backend"] = "cuda".into(),
            &|v| v["expert_slots"] = 4.into(),
            &|v| {
                let h = v["helpers"][0].clone();
                v["helpers"].as_array_mut().unwrap().push(h);
            },
        ] {
            assert!(ask(edit).is_err());
        }
    }
}
