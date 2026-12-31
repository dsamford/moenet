//! Token-level target. No tokenizer, chat policy, sampling, or proposal model.
use crate::{
    gguf::Gguf,
    load::{self, Limits},
    readout,
    weights::Weight,
    Family, Result, Segment,
};
const VOCAB: usize = 262_144;

/// How to read selected experts. Prefetch budgets a second matrix pair even
/// when a particular tile selects only one expert.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ExpertRead {
    #[default]
    Serial,
    Prefetch,
    /// Retain whole up/down pairs by least recent use across tiles, tokens
    /// and resets of this target. This capacity is additional to the one
    /// or two in-flight pairs. Zero capacity streams all requests.
    Resident {
        bytes: u64,
        prefetch: bool,
    },
}

impl ExpertRead {
    pub(crate) fn prefetch(self) -> bool {
        matches!(self, Self::Prefetch | Self::Resident { prefetch: true, .. })
    }
    pub(crate) fn cache_bytes(self) -> u64 {
        match self {
            Self::Resident { bytes, .. } => bytes,
            _ => 0,
        }
    }
}

pub struct Target {
    pub(crate) segment: Segment,
    embedding: Weight,
    output: Weight,
    #[cfg(feature = "mapped")]
    head_hint: u64,
    read: Vec<f32>,
    norm: Vec<f32>,
    failed: bool,
}

impl Target {
    /// Opt in before decoding. Configuring a scoped CpuPool lets the
    /// mixer and routed branch share the same fixed worker budget.
    pub fn with_overlap(mut self, enable: bool) -> Result<Self> {
        if self.failed() {
            return Err("failed target".into());
        }
        self.segment.overlap(enable)?;
        Ok(self)
    }
    /// Limit advisory read-ahead per decoder, including the current expert
    /// set and one dense successor. This does not reserve or pin pages.
    pub fn with_page_budget(self, bytes: u64) -> Result<Self> {
        if self.failed() {
            return Err("failed target".into());
        }
        #[cfg(feature = "mapped")]
        {
            if bytes > 0 && self.output.mapped_data().is_none() {
                return Err("page hints require mapped weights".into());
            }
            let mut target = self;
            target.segment.page_budget(bytes)?;
            target.head_hint = bytes;
            Ok(target)
        }
        #[cfg(not(feature = "mapped"))]
        if bytes > 0 {
            Err("page hints require the mapped feature".into())
        } else {
            Ok(self)
        }
    }
    /// Select the fork's GGML CPU arithmetic before submitting any tokens.
    /// This includes its routing order, products and intermediate rounding.
    pub fn with_ggml_products(mut self) -> Result<Self> {
        if self.failed() {
            return Err("failed target".into());
        }
        self.segment.ggml_products()?;
        self.output.ggml = true;
        Ok(self)
    }
    pub fn streamed_bytes(family: Family, files: &[Gguf], limits: Limits) -> Result<u64> {
        Self::streamed_bytes_with(family, files, limits, ExpertRead::Serial)
    }
    pub fn streamed_bytes_with(
        family: Family,
        files: &[Gguf],
        limits: Limits,
        mode: ExpertRead,
    ) -> Result<u64> {
        let total = Self::bytes(
            family,
            files,
            Limits {
                max_bytes: u64::MAX,
                ..limits
            },
        )?;
        let bytes = load::stream_bytes(family, files, total, mode)?;
        if bytes > limits.max_bytes {
            return Err(format!(
                "streamed target needs {bytes} bytes before scratch"
            ));
        }
        Ok(bytes)
    }

    /// Materialize non-expert tensors and state. Group selected experts per
    /// tile and read each projection pair once from the still-open checkpoint.
    pub fn streamed(family: Family, files: Vec<Gguf>, limits: Limits) -> Result<Self> {
        Self::streamed_with(family, files, limits, ExpertRead::Serial)
    }
    pub fn streamed_with(
        family: Family,
        mut files: Vec<Gguf>,
        limits: Limits,
        mode: ExpertRead,
    ) -> Result<Self> {
        Self::streamed_bytes_with(family, &files, limits, mode)?;
        let read = load::global(&mut files, "hc_head_read.weight", limits.max_bytes)?.floats()?;
        let norm = load::global(&mut files, "output_norm.weight", limits.max_bytes)?.floats()?;
        let embedding = load::global(&mut files, "token_embd.weight", limits.max_bytes)?;
        let output = load::global(&mut files, "output.weight", limits.max_bytes)?;
        let segment = load::stream_segment(family, files, limits, mode)?;
        Self::new(segment, embedding, output, read, norm)
    }
    pub fn bytes(family: Family, files: &[Gguf], limits: Limits) -> Result<u64> {
        let d = family.config();
        let mut bytes = load::segment_bytes(family, files, 0..family.blocks(), limits)?;
        for (name, k, n) in [
            ("token_embd.weight", d.width, VOCAB),
            ("output.weight", d.width, VOCAB),
            ("hc_head_read.weight", d.streams, 1),
            ("output_norm.weight", d.width, 1),
        ] {
            bytes = bytes
                .checked_add(load::global_bytes(files, name, [k, n, 1])?)
                .ok_or("target byte count overflow")?;
        }
        if bytes > limits.max_bytes {
            return Err(format!("target needs {bytes} bytes before scratch"));
        }
        Ok(bytes)
    }
    pub fn from_gguf(family: Family, files: &mut [Gguf], limits: Limits) -> Result<Self> {
        Self::bytes(family, files, limits)?;
        let read = load::global(files, "hc_head_read.weight", limits.max_bytes)?.floats()?;
        let norm = load::global(files, "output_norm.weight", limits.max_bytes)?.floats()?;
        let embedding = load::global(files, "token_embd.weight", limits.max_bytes)?;
        let output = load::global(files, "output.weight", limits.max_bytes)?;
        let segment = load::load_segment(family, files, 0..family.blocks(), limits)?;
        Self::new(segment, embedding, output, read, norm)
    }

    /// The caller supplies an unstarted trunk, including any admitted pools.
    /// Compact synthetic models can use a smaller vocabulary here.
    pub fn new(
        segment: Segment,
        embedding: Weight,
        output: Weight,
        read: Vec<f32>,
        norm: Vec<f32>,
    ) -> Result<Self> {
        let d = segment.config();
        let v = embedding.shape().1;
        if segment.high_water() != 0
            || segment.failed()
            || v == 0
            || v > u32::MAX as usize
            || embedding.shape() != (d.width, v, 1)
            || output.shape() != embedding.shape()
            || norm.len() != d.width
            || read.len() != d.streams
            || !norm.iter().chain(&read).all(|x| x.is_finite())
        {
            return Err("invalid target state or projection geometry".into());
        }
        Ok(Self {
            segment,
            embedding,
            output,
            #[cfg(feature = "mapped")]
            head_hint: 0,
            read,
            norm,
            failed: false,
        })
    }

    pub fn segment(&self) -> &Segment {
        &self.segment
    }
    pub fn failed(&self) -> bool {
        self.failed || self.segment.failed()
    }
    pub fn reset(&mut self) {
        self.segment.reset();
        self.failed = false;
    }
    fn validate(&self, ids: &[u32]) -> Result<()> {
        if ids
            .iter()
            .any(|&id| id as usize >= self.embedding.shape().1)
        {
            return Err("invalid token id".into());
        }
        Ok(())
    }
    fn admit(&self, ids: &[u32], additional: usize) -> Result<()> {
        self.validate(ids)?;
        let room = self.segment.config().capacity - self.segment.end();
        if self.failed() || ids.is_empty() || ids.len() > room || additional > room - ids.len() {
            return Err("failed target, empty prompt or insufficient context".into());
        }
        Ok(())
    }
    fn consume(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let d = self.segment.config();
        let mut x = Vec::with_capacity(d.width * d.streams * ids.len());
        for &token in ids {
            for v in self.embedding.row(0, token as usize)? {
                x.extend(std::iter::repeat_n(v, d.streams));
            }
        }
        self.segment.decode_owned(self.segment.end(), x)
    }
    fn run(&mut self, ids: &[u32], all: bool) -> Result<Vec<f32>> {
        let rows = self.consume(ids)?;
        let d = self.segment.config();
        let (stride, eps) = (d.width * d.streams, d.rms_eps);
        let head = if all {
            &rows[..]
        } else {
            &rows[rows.len() - stride..]
        };
        let timer = crate::profile::start();
        #[cfg(feature = "mapped")]
        if self.head_hint != 0 {
            crate::paging::dense(std::mem::take(&mut self.head_hint), [&self.output]);
        }
        let hidden = if self.output.ggml {
            crate::math::ggml_readout(head, &self.read, &self.norm, eps)?
        } else {
            readout(head, &self.read, &self.norm, eps)?
        };
        let scores = self.output.linear(&hidden, 0, false)?;
        crate::profile::finish(timer, |p, elapsed| p.head += elapsed);
        Ok(scores)
    }
    /// Same state transitions as logits. Includes matrix worker joins.
    /// Expert timings cover work initiated on the calling thread only.
    /// Use serial expert dispatch for a complete breakdown.
    pub fn profile_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, crate::DecodeProfile)> {
        let (scores, profile) = crate::profile::measure(|| self.logits(ids));
        Ok((scores?, profile))
    }
    /// Submit one tile and return every row of logits in vocabulary order.
    pub fn logits(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.admit(ids, 0)?;
        if ids.len() > self.segment.config().max_rows {
            return Err("too many rows for one tile".into());
        }
        self.failed = true;
        let out = self.run(ids, true)?;
        self.failed = false;
        Ok(out)
    }

    /// Evaluate a pending token and caller-provided drafts. The last emitted
    /// token is pending for the next call. Use only non-EOG proposals and cap
    /// the proposal length to the output budget minus one.
    pub fn verify(&mut self, pending: u32, draft: &[u32], eog: &[u32]) -> Result<Vec<u32>> {
        self.admit(&[pending], draft.len())?;
        self.validate(draft)?;
        self.validate(eog)?;
        let d = self.segment.config();
        if draft.len() >= d.max_rows
            || draft.len() > d.max_rollback
            || draft.iter().any(|t| eog.contains(t))
        {
            return Err("unsupported verification depth or stop token in proposal".into());
        }
        let batch = std::iter::once(pending)
            .chain(draft.iter().copied())
            .collect::<Vec<_>>();
        self.failed = true;
        let scores = self.run(&batch, true)?;
        let mut picked: Vec<u32> = scores
            .chunks_exact(self.output.shape().1)
            .map(greedy)
            .collect();
        let matches = self.segment.commit(draft, &picked)?;
        picked.truncate(matches + 1);
        self.failed = false;
        Ok(picked)
    }

    /// Append prompt tokens, greedily generate at most count IDs, and include
    /// the first EOG in the result. The last returned ID has not been evaluated.
    pub fn generate(&mut self, prompt: &[u32], count: usize, eog: &[u32]) -> Result<Vec<u32>> {
        if count == 0 {
            return Err("positive generation count required".into());
        }
        self.admit(prompt, count - 1)?;
        self.validate(eog)?;
        self.failed = true;
        let tile = self.segment.config().max_rows;
        let last = ((prompt.len() - 1) / tile) * tile;
        for chunk in prompt[..last].chunks_exact(tile) {
            self.consume(chunk)?;
        }
        let mut next = greedy(&self.run(&prompt[last..], false)?);
        let mut ids = Vec::with_capacity(count);
        loop {
            ids.push(next);
            if ids.len() == count || eog.contains(&next) {
                break;
            }
            next = greedy(&self.run(&[next], false)?);
        }
        self.failed = false;
        Ok(ids)
    }
}
fn greedy(logits: &[f32]) -> u32 {
    let mut best = 0;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best as u32
}
