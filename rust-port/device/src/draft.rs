//! Native MTP session. A caller supplies only target-confirmed
//! tokens and states. Draft KV writes after the cursor are never committed.
use super::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufRead, Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};

const VOCAB: u32 = 262144;
const ROWS: u32 = 16;
const PLAN_BYTES: u64 = 512 << 20;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    family: String,
    #[serde(default)]
    ggml: bool,
    #[serde(default = "default_capacity")]
    capacity: u32,
    checkpoint: PathBuf,
    device: Card,
    #[serde(default)]
    helpers: Vec<Helper>,
    #[serde(default)]
    rounds: Vec<Round>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Round {
    tokens: Vec<u32>,
    states: Vec<f32>,
    pending: u32,
    depth: u32,
}
fn default_capacity() -> u32 {
    4096
}
impl Round {
    fn end(&self, pos: u32, width: usize, capacity: u32) -> Result<u32> {
        let rows = u32::try_from(self.tokens.len()).map_err(|_| "invalid draft rows")?;
        let next = exchange_bounds::draft_window(pos, rows, self.depth, capacity)
            .ok_or("draft exceeds context or batch")?;
        if self.pending >= VOCAB
            || self.tokens.iter().any(|&t| t >= VOCAB)
            || self.states.len() != width * rows as usize
            || !all_finite(&self.states)
        {
            return Err("invalid confirmed tokens, states or pending token".into());
        }
        Ok(next)
    }
}

fn plan(path: &Path) -> Result<(Family, Plan)> {
    let f = File::open(path).map_err(|_| "cannot open draft plan")?;
    if f.metadata().map_err(|_| "cannot stat draft plan")?.len() > PLAN_BYTES {
        return Err("oversized draft plan".into());
    }
    let p: Plan = serde_json::from_reader(f.take(PLAN_BYTES + 1))
        .map_err(|e| format!("invalid draft plan: {e}"))?;
    let family = match p.family.as_str() {
        "nano" => Family::Nano,
        "flash" => Family::Flash,
        _ => return Err("invalid MTP family".into()),
    };
    Ok((family, p))
}
fn choice(data: &[u8]) -> Result<(u32, u32)> {
    let token = u32::from_le_bytes(data[0..4].try_into().unwrap());
    let top = f32::from_le_bytes(data[4..8].try_into().unwrap());
    let next = f32::from_le_bytes(data[8..12].try_into().unwrap());
    if token >= VOCAB || !top.is_finite() || !next.is_finite() || next > top {
        return Err("invalid GPU draft result".into());
    }
    // Subtract in f32 and preserve the fork's double-precision llround.
    Ok((
        token,
        (1000.0 * f64::from((top - next).min(100.))).round() as u32,
    ))
}

// The optional verified protocol consumes the target's actual greedy
// decisions and hidden rows. Draft scores never select an emitted token.
#[derive(Deserialize)]
#[serde(untagged)]
enum Request {
    Confirm(Round),
    Verify(Verification),
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Verification {
    position: u32,
    target: Vec<u32>,
    states: Vec<f32>,
    depth: u32,
}
struct Proposal {
    pending: u32,
    tokens: Vec<u32>,
}
impl Verification {
    fn accept(
        mut self,
        pos: u32,
        width: usize,
        capacity: u32,
        proposal: &Proposal,
    ) -> Result<(Round, Vec<u32>)> {
        let keep = moenet_reference::verified_rows(&proposal.tokens, &self.target)
            .ok_or("invalid target batch length")?;
        if self.position != pos
            || self.target.iter().any(|&id| id >= VOCAB)
            || self.states.len() != width * self.target.len()
            || !all_finite(&self.states)
        {
            return Err("invalid target verification".into());
        }
        self.target.truncate(keep);
        self.states.truncate(keep * width);
        let mut tokens = Vec::with_capacity(keep);
        tokens.push(proposal.pending);
        tokens.extend_from_slice(&self.target[..keep - 1]);
        let next = Round {
            tokens,
            states: self.states,
            pending: self.target[keep - 1],
            depth: self.depth,
        };
        next.end(pos, width, capacity)?;
        Ok((next, self.target))
    }
}

struct Session {
    proposal: Option<Proposal>,
    ctx: Engine,
    helpers: Vec<Engine>,
    layer: Layer,
    config: Config,
    pos: u32,
    embeddings: u32,
    tokens: u32,
    carry: u32,
    hidden: u32,
    totals: u32,
    logits: u32,
}
impl Drop for Session {
    fn drop(&mut self) {
        if let Some(split) = &self.layer.split {
            let _ = self.ctx.gpu.finish();
            for h in &mut self.helpers {
                let _ = h.gpu.finish();
            }
            split.audit(self.layer.block.id);
        }
    }
}
impl Session {
    fn open(f: Family, p: &Plan) -> Result<Self> {
        Self::load(f, p, Engine::open)
    }
    fn load(
        f: Family,
        p: &Plan,
        mut open: impl FnMut(&Card, &Layout, bool, &mut BTreeSet<Pci>) -> Result<Engine>,
    ) -> Result<Self> {
        if !(4096..=1048576).contains(&p.capacity) {
            return Err("invalid draft context".into());
        }
        let split = Split::draft(&p.helpers, f.blocks())?;
        let mut file = draft_weights::open(f, &p.checkpoint)?;
        let config = f.config();
        let width = config.width as u32;
        let mut plan = layout(
            0..0,
            f,
            Limits {
                capacity: p.capacity as usize,
                max_rows: ROWS as usize,
                max_rollback: 7,
                max_bytes: u64::MAX,
            },
        )?;
        let scratch = Layout {
            words: plan.words,
            s: plan.s,
            layers: vec![],
            state: vec![],
        };
        let mut alloc = |n: u32| -> Result<u32> {
            let (start, end) = reserve(plan.words, n as u64).ok_or("draft arena overflow")?;
            plan.words = end;
            Ok(start)
        };
        let tokens = alloc(ROWS)?;
        let carry = alloc((ROWS + 1) * width)?;
        let hidden = alloc(ROWS * width)?;
        let totals = alloc(ROWS * 3)?;
        let logits = alloc(ROWS * VOCAB)?;
        let mut layer = Layer {
            block: draft_weights::block(f),
            split,
            resident: None,
            persistent: [
                alloc(p.capacity * 128)?,
                alloc(p.capacity * 128)?,
                alloc(p.capacity * 64)?,
            ],
            vectors: BTreeMap::new(),
            matrices: BTreeMap::new(),
        };
        let shapes = draft_weights::shapes(f)?;
        let mut sizes = vec![4 + 4 * scratch.words as u64; 1 + p.helpers.len()];
        sizes[0] = 4;
        let mut max_tensor = 0;
        for t in &shapes {
            if !t.linear {
                layer
                    .vectors
                    .insert(t.name, alloc((t.k * t.n * t.m) as u32)?);
            } else {
                let size = file.tensor_bytes(&draft_weights::name(f, t.name))?;
                max_tensor = max_tensor.max(size);
                if t.m == 512 {
                    if let Some(split) = &layer.split {
                        for (dev, n) in split.shares() {
                            sizes[dev] += size / 512 * n as u64;
                        }
                        continue;
                    }
                }
                sizes[0] += size;
            }
        }
        sizes[0] += 4 * plan.words as u64;
        let cards = std::iter::once(&p.device).chain(p.helpers.iter().map(|h| &h.device));
        for (size, card) in sizes.iter().zip(cards.clone()) {
            if p.ggml && card.backend != "cuda" {
                return Err("GGML CUDA profile requires all CUDA devices".into());
            }
            if *size > card.budget()? {
                return Err(format!("draft needs {size} device bytes"));
            }
        }
        let bytes = sizes.iter().sum::<u64>();
        let mut pci = BTreeSet::new();
        let mut engines = Vec::new();
        for (i, card) in cards.enumerate() {
            engines.push(open(
                card,
                if i == 0 { &plan } else { &scratch },
                !p.helpers.is_empty(),
                &mut pci,
            )?);
        }
        if p.ggml {
            for e in &mut engines {
                if e.matrix || e.gpu.matrix_info().is_none() {
                    return Err("GGML diagnostic profile requires the direct CUDA path".into());
                }
                e.ggml = true;
            }
        }
        Engine::admit_helpers(&mut engines, &p.helpers)?;
        let mut embeddings = None;
        for t in &shapes {
            lifetime::boundary()?;
            let w = file.load_tensor(&draft_weights::name(f, t.name), max_tensor)?;
            if t.m == 512 {
                if let Some(split) = &mut layer.split {
                    split.upload(&mut engines, t, dtype(w.kind())?, w.encoded())?;
                    continue;
                }
            }
            let ctx = &mut engines[0];
            if !t.linear {
                ctx.gpu.write(
                    ctx.arena,
                    4 * layer.vectors[t.name] as usize,
                    raw(&w.floats()?),
                )?;
            } else if t.name == "token_embd.weight" {
                let data = w.encoded();
                let b = ctx.gpu.alloc_weight(data.len())?;
                // Embeddings are addressed by token, never by MMA tile.
                for (i, chunk) in data.chunks(16 << 20).enumerate() {
                    ctx.gpu.write(b, i * (16 << 20), chunk)?;
                }
                embeddings = Some(b);
            } else {
                let m = ctx.upload(t, dtype(w.kind())?, w.encoded(), None)?;
                layer.matrices.insert(t.name, m);
            }
        }
        let mut ctx = engines.remove(0);
        for h in &mut engines {
            h.gpu.finish()?;
        }
        ctx.gpu
            .write(ctx.arena, carry as usize * 4, &vec![0; config.width * 4])?;
        ctx.gpu.finish()?;
        eprintln!("native_draft,block,{},device_bytes,{bytes}", layer.block.id);
        Ok(Self {
            proposal: None,
            ctx,
            helpers: engines,
            layer,
            config,
            pos: 0,
            embeddings: embeddings.ok_or("missing embedding")?,
            tokens,
            carry,
            hidden,
            totals,
            logits,
        })
    }
    fn write(&mut self, offset: u32, data: &[u8]) -> Result<()> {
        self.ctx
            .gpu
            .write(self.ctx.arena, offset as usize * 4, data)
    }
    fn read(&mut self, offset: u32, words: u32) -> Result<Vec<u8>> {
        if words == 0 {
            return Ok(Vec::new());
        }
        let mut data = vec![0; words as usize * 4];
        self.ctx
            .gpu
            .read(self.ctx.arena, offset as usize * 4, &mut data)?;
        Ok(data)
    }
    fn pair(&mut self, rows: u32, carry: u32) -> Result<()> {
        let s = self.ctx.s;
        let v = &self.layer.vectors;
        self.ctx.launch(
            "draft_pair",
            rows * 2,
            256,
            self.embeddings,
            &[
                self.tokens,
                carry,
                v["nextn.enorm.weight"],
                v["nextn.hnorm.weight"],
                s.residual,
                self.config.width as u32,
            ],
        )?;
        self.ctx.linear(
            &self.layer,
            "nextn.eh_proj.weight",
            s.residual,
            s.more,
            rows,
        )
    }
    fn step(&mut self, rows: u32, pos: u32, carry: u32, out: u32) -> Result<()> {
        self.pair(rows, carry)?;
        let l = &self.layer;
        let v = &l.vectors;
        let ctx = &mut self.ctx;
        let s = ctx.s;
        let e = self.config.width as u32;
        ctx.op(
            "draft_norm",
            rows,
            &[s.more, 0, 0, v["attn_norm.weight"], s.x, e, 0, 0],
        )?;
        let mut flash_route = s.q;
        if let Some(&norm) = v.get("ffn_pre_exp_norm.weight") {
            ctx.op("draft_norm", rows, &[s.more, 0, 0, norm, s.q, e, 0, 0])?;
            flash_route = 0;
        }
        // Nano routes from the pre-attention projection. Flash must wait
        // for the post-attention residual, then overlaps the shared branch.
        let mut pending = None;
        if let Some(split) = &l.split {
            if flash_route == 0 {
                ctx.route_experts(l, &self.config, rows)?;
                pending =
                    Some(split.submit(ctx, &mut self.helpers, rows, self.config.latent as u32)?);
            }
        }
        ctx.attention(l, &self.config, pos, rows)?;
        ctx.op(
            "draft_norm",
            rows,
            &[
                s.more,
                s.out,
                s.residual,
                v["ffn_norm.weight"],
                s.f,
                e,
                1,
                flash_route,
            ],
        )?;
        if let Some(split) = &l.split {
            if flash_route != 0 {
                ctx.route_experts(l, &self.config, rows)?;
                pending =
                    Some(split.submit(ctx, &mut self.helpers, rows, self.config.latent as u32)?);
            }
        }
        ctx.feed_forward(l, &self.config, rows, &mut self.helpers, pending)?;
        ctx.op(
            "draft_norm",
            rows,
            &[
                s.residual,
                s.y,
                s.more,
                v["nextn.shared_head_norm.weight"],
                out,
                e,
                2,
                0,
            ],
        )
    }
    fn head(&mut self, rows: u32, input: u32, dst: u32) -> Result<()> {
        let tmp = self.ctx.s.hidden;
        self.ctx
            .linear(&self.layer, "output.weight", input, self.logits, rows)?;
        self.ctx.op(
            "draft_pick",
            rows * 256,
            &[self.logits, tmp, 0, self.tokens],
        )?;
        self.ctx.op("draft_pick", rows, &[tmp, dst, 1, self.tokens])
    }
    fn round(&mut self, r: &Round) -> Result<Value> {
        let pos = r.end(self.pos, self.config.width, self.ctx.s.capacity)?;
        if self.ctx.ggml && pos+r.depth>2048 {return Err("GGML qualification does not cover sparse draft attention".into())}
        let rows = r.tokens.len() as u32;
        let width = self.config.width as u32;
        let start = Instant::now();
        self.write(
            self.tokens,
            &r.tokens
                .iter()
                .flat_map(|t| t.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        // The last confirmed carry from the previous round occupies row zero.
        // For p=0 it was initialized to zero. State p belongs to token p+1.
        self.write(self.carry + width, raw(&r.states))?;
        self.step(rows, self.pos, self.carry, self.hidden)?;
        self.write(
            self.carry,
            raw(&r.states[r.states.len() - self.config.width..]),
        )?;
        self.write(self.tokens, &r.pending.to_le_bytes())?;
        let mut src = self.carry;
        for i in 0..r.depth {
            lifetime::boundary()?;
            let output = self.hidden + i * width;
            self.step(1, pos + i, src, output)?;
            self.head(1, output, self.totals + i * 3)?;
            src = output;
        }
        self.ctx.gpu.finish()?;
        let timing = start.elapsed().as_nanos();
        let choices = self.read(self.totals, r.depth * 3)?;
        let (tokens, gaps): (Vec<_>, Vec<_>) = choices
            .chunks_exact(12)
            .map(choice)
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        let states = self.read(self.hidden, r.depth * width)?;
        if !finite(&states) {
            return Err("nonfinite MTP hidden state".into());
        }
        let mut hash = Sha256::new();
        hash.update(choices);
        hash.update(states);
        self.proposal = Some(Proposal {
            pending: r.pending,
            tokens: tokens.clone(),
        });
        self.pos = pos; // discard the whole speculative suffix, including pending
        Ok(
            json!({"position":pos,"tokens":tokens,"gaps":gaps,"sha256":format!("{:x}",hash.finalize()),"timing_ns":timing}),
        )
    }
}
fn finite(bytes: &[u8]) -> bool {
    bytes
        .chunks_exact(4)
        .all(|v| f32::from_le_bytes(v.try_into().unwrap()).is_finite())
}
fn output(path: &Path, data: &[u8]) -> Result<()> {
    File::create_new(path)
        .and_then(|mut f| f.write_all(data))
        .map_err(|_| "cannot create draft output".into())
}
pub(crate) fn run(path: &Path, out: &Path) -> Result<()> {
    let (family, p) = plan(path)?;
    if p.rounds.is_empty() {
        return Err("no draft rounds".into());
    }
    let width = family.config().width;
    p.rounds
        .iter()
        .try_fold(0, |pos, r| r.end(pos, width, p.capacity))?;
    let mut session = Session::open(family, &p)?;
    let rounds = p
        .rounds
        .iter()
        .map(|r| session.round(r))
        .collect::<Result<Vec<_>>>()?;
    output(out, json!({"rounds":rounds}).to_string().as_bytes())
}

// Long-lived local sidecar. Abort the session on any fault. No speculative
// token is accepted without the caller's next confirmed target batch.
pub(crate) fn serve(path: &Path) -> Result<()> {
    let (family, p) = plan(path)?;
    if !p.rounds.is_empty() {
        return Err("streamed plan cannot include rounds".into());
    }
    let mut session = Session::open(family, &p)?;
    let mut input = std::io::stdin().lock();
    let mut out = std::io::stdout().lock();
    loop {
        let mut line = Vec::new();
        let n = Read::by_ref(&mut input)
            .take(4 << 20)
            .read_until(b'\n', &mut line)
            .map_err(|_| "read draft round")?;
        if n == 0 {
            return Ok(());
        }
        if n == 4 << 20 {
            return Err("oversized draft request".into());
        }
        let request = serde_json::from_slice(&line).map_err(|_| "invalid draft request")?;
        let result = match request {
            Request::Confirm(r) => session.round(&r)?,
            Request::Verify(v) => {
                let proposed = session.proposal.as_ref().ok_or("missing previous draft")?;
                let (next, emitted) = v.accept(
                    session.pos,
                    session.config.width,
                    session.ctx.s.capacity,
                    proposed,
                )?;
                let mut result = session.round(&next)?;
                result["emitted"] = json!(emitted);
                result
            }
        };
        writeln!(out, "{result}")
            .and_then(|()| out.flush())
            .map_err(|_| "draft stream closed")?;
    }
}

// Qualification only. Independent dense inputs exercise the fork's two
// native draft boundaries without requiring its GGML model or logits path.
#[cfg(feature = "qualification")]
pub(crate) fn check(path: &Path, input: &Path, out: &Path, repeats: &str) -> Result<()> {
    let (family, p) = plan(path)?;
    let repeats = repeats
        .parse::<u32>()
        .ok()
        .filter(|r| (1..=100000).contains(r))
        .ok_or("invalid repeat count")?;
    if !p.rounds.is_empty() {
        return Err("qualification plan must omit rounds".into());
    }
    let width = family.config().width as u32;
    let size = 4 * (1 + 2 * width) as usize;
    let mut bytes = Vec::new();
    File::open(input)
        .and_then(|f| {
            f.take((size * ROWS as usize + 1) as u64)
                .read_to_end(&mut bytes)
        })
        .map_err(|_| "cannot read check input")?;
    let n = bytes.len() / size;
    if !(1..=ROWS as usize).contains(&n) || n * size != bytes.len() {
        return Err("invalid check batch".into());
    }
    let rows = n as u32;
    let (ids, data) = bytes.split_at(n * 4);
    if ids
        .chunks_exact(4)
        .any(|v| u32::from_le_bytes(v.try_into().unwrap()) >= VOCAB)
        || !finite(data)
    {
        return Err("invalid check values".into());
    }
    let (carry, hidden) = data.split_at(data.len() / 2);
    let mut s = Session::open(family, &p)?;
    s.write(s.tokens, ids)?;
    s.write(s.carry, carry)?;
    s.write(s.hidden, hidden)?;
    for name in ["input", "head"] {
        let launch = |s: &mut Session| {
            if name == "input" {
                s.pair(rows, s.carry)
            } else {
                s.head(rows, s.hidden, s.totals)
            }
        };
        for _ in 0..8 {
            launch(&mut s)?;
        }
        s.ctx.gpu.finish()?;
        let start = Instant::now();
        for _ in 0..repeats {
            launch(&mut s)?;
        }
        s.ctx.gpu.finish()?;
        let wall = start.elapsed().as_secs_f64() * 1e6 / f64::from(repeats);
        println!("draft_check,{name},repeats={repeats},wall_us={wall:.6}");
    }
    let mut result = s.read(s.ctx.s.residual, rows * 2 * width)?;
    result.extend(s.read(s.ctx.s.more, rows * width)?);
    result.extend(s.read(s.logits, rows * VOCAB)?);
    for record in s.read(s.totals, rows * 3)?.chunks_exact(12) {
        let (token, gap) = choice(record)?;
        result.extend(token.to_le_bytes());
        result.extend(gap.to_le_bytes());
    }
    output(out, &result)
}

#[cfg(test)]
mod tests {
    use super::*;
    // This test alone opens two contexts on the same physical GPU. The
    // production loader still requires distinct, bound PCI addresses.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a pinned CUDA draft plan and its unsplit result"]
    fn split_draft_matches_unsplit() -> Result<()> {
        let root =
            PathBuf::from(std::env::var_os("MOENET_DRAFT_FIXTURE").ok_or("missing fixture")?);
        let (family, mut p) = plan(&root.join("direct.plan.json"))?;
        if !p.helpers.is_empty() || p.device.backend != "cuda" {
            return Err("expected CUDA direct fixture".into());
        }
        let expected: Value = serde_json::from_reader(
            File::open(root.join("direct.result.json")).map_err(|_| "expected results")?,
        )
        .map_err(|_| "bad result")?;
        let helper=serde_json::from_value(json!({
            "device":{"backend":"cuda","product":p.device.product,"pci":p.device.pci,"index":p.device.index,"path":"matrix","budget_mib":6144},
            "transfer":"auto","blocks":{(family.blocks().to_string()):(1..512).step_by(2).collect::<Vec<_>>()}
        })).map_err(|e|e.to_string())?;
        p.helpers.push(helper);
        p.device.path = Some("matrix".into());
        let mut s = Session::load(family, &p, |card, layout, multi, _| {
            assert!(multi);
            Engine::open(card, layout, true, &mut BTreeSet::new())
        })?;
        for (i, r) in p.rounds.iter().enumerate() {
            let result = s.round(r)?;
            for key in ["tokens", "gaps", "position", "sha256"] {
                assert_eq!(result[key], expected["rounds"][i][key], "{i} {key}");
            }
        }
        assert!(s.helpers[0].dispatches > 0);
        Ok(())
    }
    #[test]
    fn target_correction_replaces_every_rejected_suffix() {
        let proposal = Proposal {
            pending: 9,
            tokens: (10..17).collect(),
        };
        for width in [3072, 5632] {
            for submitted in 0..=7 {
                for matched in 0..=submitted {
                    let mut target = proposal.tokens[..submitted].to_vec();
                    target.push(99);
                    target[matched] = 42;
                    let states = (0..width * (submitted + 1))
                        .map(|i| i as f32)
                        .collect::<Vec<_>>();
                    let verify = Verification {
                        position: 20,
                        target: target.clone(),
                        states: states.clone(),
                        depth: 1,
                    };
                    let (confirmed, emitted) = verify.accept(20, width, 4096, &proposal).unwrap();
                    assert_eq!(emitted, target[..=matched]);
                    assert_eq!(confirmed.pending, 42);
                    assert_eq!(confirmed.tokens[0], 9);
                    assert_eq!(confirmed.tokens[1..], proposal.tokens[..matched]);
                    assert_eq!(confirmed.states, states[..(matched + 1) * width]);
                }
            }
        }
        for (position, n) in [(99, 1), (20, 0), (20, 9)] {
            let verify = Verification {
                position,
                target: vec![1; n],
                states: vec![0.; n * 4],
                depth: 1,
            };
            assert!(verify.accept(20, 4, 4096, &proposal).is_err());
        }
    }

    #[test]
    fn top_two_keeps_ties_and_fork_rounding() {
        let result = |id: u32, x: f32, y: f32| {
            choice(&[id.to_le_bytes(), x.to_le_bytes(), y.to_le_bytes()].concat())
        };
        assert_eq!(result(0, 2., 2.), Ok((0, 0)));
        assert_eq!(result(262143, 0.0625, 0.), Ok((262143, 63)));
        assert_eq!(result(5, 250., 1.), Ok((5, 100000)));
        assert!(result(VOCAB, 1., 0.).is_err());
        assert!(result(4, f32::NAN, 1.).is_err());
        assert!(result(1, 0., 1.).is_err());
    }
    #[test]
    fn reject_missing_nonfinite_or_out_of_window_states() {
        let mut r = Round {
            tokens: vec![2, 10],
            states: vec![1.; 8],
            pending: 0,
            depth: 7,
        };
        assert_eq!(r.end(4087, 4, 4096), Ok(4089));
        assert!(r.end(4088, 4, 4096).is_err());
        r.depth = 0;
        assert_eq!(r.end(4094, 4, 4096), Ok(4096));
        r.pending = VOCAB;
        assert!(r.end(0, 4, 4096).is_err());
        r.pending = 3;
        r.states[7] = f32::INFINITY;
        assert!(r.end(0, 4, 4096).is_err());
        r.states.pop();
        assert!(r.end(0, 4, 4096).is_err());
    }
}
