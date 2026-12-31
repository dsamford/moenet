use crate::weights::{DType, Weight};
use crate::{router::Ranking, Result};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Nano,
    Flash,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    Attention,
    Recurrent,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ffn {
    None,
    Dense,
    Routed,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    pub id: usize,
    pub mixer: MixerKind,
    pub ffn: Ffn,
}

impl Family {
    pub const fn blocks(self) -> usize {
        match self {
            Self::Nano => 40,
            Self::Flash => 52,
        }
    }
    pub fn routed(self) -> &'static [usize] {
        match self {
            Self::Nano => &[
                3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29,
                30, 32, 33, 34, 36, 37,
            ],
            Self::Flash => &[
                3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20, 21, 23, 24, 25, 27, 28, 29, 30,
                32, 33, 34, 36, 37, 38, 40, 41, 42, 44, 45, 46, 48, 49,
            ],
        }
    }
    pub fn block(self, id: usize) -> Result<Block> {
        if id >= self.blocks() {
            return Err("block outside trunk".into());
        }
        let sparse: &[usize] = match self {
            Self::Nano => &[3, 7, 12, 17, 22, 27, 32, 36],
            Self::Flash => &[3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48],
        };
        let mixer = if sparse.contains(&id) {
            MixerKind::Attention
        } else {
            MixerKind::Recurrent
        };
        let ffn = if self.routed().contains(&id) {
            Ffn::Routed
        } else if id < 2 || id >= self.blocks() - 2 {
            Ffn::Dense
        } else {
            Ffn::None
        };
        Ok(Block { id, mixer, ffn })
    }
    /// Safe defaults for CPU qualification. Choose context and tile before allocating.
    pub fn config(self) -> Config {
        let flash = self == Self::Flash;
        let width = if flash { 5632 } else { 3072 };
        Config {
            capacity: 4096,
            max_rows: 16,
            max_rollback: 7,
            width,
            streams: 3,
            heads: if flash { 32 } else { 16 },
            head_dim: 256,
            index_heads: if flash { 8 } else { 4 },
            index_dim: 128,
            index_top_k: 2048,
            rnn_heads: if flash { 40 } else { 24 },
            rnn_key: 128,
            rnn_value: 64,
            rnn_steps: 3,
            rnn_conv: 4,
            dense_width: width * 4,
            experts: 512,
            experts_used: 10,
            expert_width: if flash { 7168 } else { 4096 },
            latent: if flash { 1536 } else { 768 },
            rms_eps: 1e-5,
            norm_eps: 1e-6,
            expert_scale: 3.16,
            relu_clamp: 16.,
            decay_min: if flash { -20. } else { 0. },
            ranking: if flash {
                Ranking::LogitBias
            } else {
                Ranking::ProbabilityBias
            },
        }
    }
    /// Map routed group ordinals to complete native block ranges, including gaps.
    pub fn stages(self, cuts: &[u32]) -> Result<Vec<std::ops::Range<usize>>> {
        let route = self.routed();
        if !crate::pipeline::valid_cuts(cuts, route.len() as u32) {
            return Err("incomplete stage partition".into());
        }
        let mut from = route[0];
        Ok(cuts
            .iter()
            .map(|&c| {
                let to = route.get(c as usize).copied().unwrap_or(self.blocks() - 2);
                let span = from..to;
                from = to;
                span
            })
            .collect())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub capacity: usize,
    pub max_rows: usize,
    pub max_rollback: usize,
    pub width: usize,
    pub streams: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    pub index_top_k: usize,
    pub rnn_heads: usize,
    pub rnn_key: usize,
    pub rnn_value: usize,
    pub rnn_steps: usize,
    pub rnn_conv: usize,
    pub dense_width: usize,
    pub experts: usize,
    pub experts_used: usize,
    pub expert_width: usize,
    pub latent: usize,
    pub rms_eps: f32,
    pub norm_eps: f32,
    pub expert_scale: f32,
    pub relu_clamp: f32,
    pub decay_min: f32,
    pub ranking: Ranking,
}

impl Config {
    /// The native-library worker has a fixed 16-row ABI. Only the independent
    /// GPU worker opts into wider tiles and model-length context windows.
    pub const SEGMENT_TILE_LIMIT: usize = if cfg!(feature = "device-rows") {
        4096
    } else {
        16
    };
    pub const SEGMENT_CONTEXT_LIMIT: usize = if cfg!(feature = "device-rows") {
        1 << 20
    } else {
        4096
    };

    pub fn validate(&self) -> Result<()> {
        let d = self;
        let valid = [
            (d.max_rows, Self::SEGMENT_TILE_LIMIT.max(64)),
            (d.capacity, 1 << 20),
            (d.width, 65536),
            (d.streams, 32),
            (d.heads, 256),
            (d.head_dim, 512),
            (d.index_heads, 256),
            (d.index_dim, 512),
            (d.index_top_k, 1 << 20),
            (d.rnn_heads, 256),
            (d.rnn_key, 512),
            (d.rnn_value, 512),
            (d.rnn_steps, 16),
            (d.rnn_conv, 64),
            (d.experts, 65536),
            (d.experts_used, d.experts),
            (d.latent, 65536),
            (d.dense_width, 262144),
            (d.expert_width, 262144),
        ]
        .iter()
        .all(|&(v, max)| v > 0 && v <= max);
        if !valid
            || d.capacity < d.max_rows
            || d.max_rollback > 63
            || !d.width.is_multiple_of(32)
            || ![d.rms_eps, d.norm_eps, d.expert_scale, d.relu_clamp]
                .iter()
                .all(|x| x.is_finite() && *x > 0.)
            || !d.decay_min.is_finite()
            || d.decay_min > 0.
        {
            return Err("invalid model or state geometry".into());
        }
        Ok(())
    }

    /// Encoded bytes of persistent mixer state (excluding transient activation scratch).
    pub fn state_bytes(&self, kind: MixerKind) -> Result<u64> {
        self.validate()?;
        let d = self;
        Ok(match kind {
            MixerKind::Attention => 2 * d.capacity as u64 * (2 * d.head_dim + d.index_dim) as u64,
            MixerKind::Recurrent => {
                4 * d.rnn_heads as u64
                    * ((d.max_rollback + 2) * d.rnn_value * d.rnn_key
                        + (d.max_rollback + d.max_rows + d.rnn_conv)
                            * (d.rnn_key + d.rnn_steps * (d.rnn_key + d.rnn_value)))
                        as u64
            }
        })
    }

    pub fn shapes(&self, b: Block) -> Result<Vec<Shape>> {
        self.validate()?;
        let d = self;
        let (e, s, h, i, r, l, f) = (
            d.width,
            d.streams,
            d.heads * d.head_dim,
            d.index_dim,
            d.rnn_steps,
            d.latent,
            d.expert_width,
        );
        let (u, k, v) = (
            d.rnn_heads,
            d.rnn_heads * d.rnn_key,
            d.rnn_heads * d.rnn_value,
        );
        let mut out = Vec::new();
        let mut add = |name, k, n, m, linear| {
            out.push(Shape {
                name,
                k,
                n,
                m,
                linear,
            })
        };
        add("attn_norm.weight", e, 1, 1, false);
        add("hc_attn_read.weight", s, 1, 1, false);
        add("hc_attn_write.weight", s, 1, 1, false);
        add("hc_attn_mix.weight", s, s, 1, false);
        match b.mixer {
            MixerKind::Attention => {
                add("attn_q.weight", e, h, 1, true);
                add("attn_k.weight", e, d.head_dim, 1, true);
                add("attn_v.weight", e, d.head_dim, 1, true);
                add("attn_output.weight", h, e, 1, true);
                add("indexer.attn_k.weight", e, i, 1, true);
                add("indexer.attn_q_b.weight", e, i * d.index_heads, 1, true);
                add("indexer.proj.weight", e, d.index_heads, 1, true);
                add("indexer.k_norm.weight", i, 1, 1, false);
                add("indexer.k_norm.bias", i, 1, 1, false);
                add("indexer.q_norm.weight", e, 1, 1, false);
                add("indexer.q_norm.bias", e, 1, 1, false);
            }
            MixerKind::Recurrent => {
                add("attn_q.weight", e, k, 1, true);
                add("attn_k.weight", e, k * r, 1, true);
                add("attn_v.weight", e, v * r, 1, true);
                add("attn_output.weight", v, e, 1, true);
                add("attn_gate.weight", e, v, 1, true);
                add("ssm_alpha.weight", e, u, 1, true);
                add("ssm_beta.weight", e, u * r, 1, true);
                add("ssm_conv1d.weight", d.rnn_conv, k + r * (k + v), 1, false);
                add("ssm_a.weight", u, 1, 1, false);
                add("ssm_dt.bias", u, 1, 1, false);
                add("ssm_norm.weight", v, 1, 1, false);
            }
        }
        if b.ffn != Ffn::None {
            add("ffn_norm.weight", e, 1, 1, false);
            add("hc_ffn_read.weight", s, 1, 1, false);
            add("hc_ffn_write.weight", s, 1, 1, false);
            add("hc_ffn_mix.weight", s, s, 1, false);
        }
        match b.ffn {
            Ffn::None => (),
            Ffn::Dense => {
                add("ffn_up.weight", e, d.dense_width, 1, true);
                add("ffn_down.weight", d.dense_width, e, 1, true);
            }
            Ffn::Routed => {
                add("hc_moe_read.weight", s, 1, 1, false);
                add("ffn_pre_exp_norm.weight", e, 1, 1, false);
                add("ffn_gate_inp.weight", e, d.experts, 1, true);
                add("exp_probs_b.bias", d.experts, 1, 1, false);
                add("ffn_latent_down.weight", e, l, 1, true);
                add("ffn_latent_up.weight", l, e, 1, true);
                add("ffn_routed_norm.weight", l, 1, 1, false);
                add("ffn_up_exps.weight", l, f, d.experts, true);
                add("ffn_down_exps.weight", f, l, d.experts, true);
                add("ffn_up_shexp.weight", e, f, 1, true);
                add("ffn_down_shexp.weight", f, e, 1, true);
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Shape {
    pub name: &'static str,
    pub k: usize,
    pub n: usize,
    pub m: usize,
    pub linear: bool,
}

#[derive(Debug, Default, Clone)]
pub struct Weights {
    pub(crate) ggml: bool,
    pub(crate) prefetch: bool,
    #[cfg(feature = "mapped")]
    pub(crate) paging: Option<std::sync::Arc<crate::paging::Experts>>,
    pub(crate) cache: Option<crate::residency::Shared>,
    pub(crate) map: BTreeMap<String, Weight>,
    pub(crate) banks: BTreeMap<String, crate::gguf::Bank>,
    small: BTreeMap<String, Vec<f32>>,
}
type Projection<'a> = (std::borrow::Cow<'a, Weight>, usize);

impl Weights {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn insert(&mut self, name: &str, weight: Weight) -> Result<()> {
        if self.map.contains_key(name) || self.banks.contains_key(name) {
            return Err(format!("duplicate tensor {name}"));
        }
        self.map.insert(name.into(), weight);
        Ok(())
    }
    pub(crate) fn get(&self, name: &str) -> Result<&Weight> {
        self.map
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))
    }
    #[cfg(feature = "parallel")]
    pub(crate) fn mapped_pair_bytes(&self) -> Option<u64> {
        let up = self.banks.get("ffn_up_exps.weight")?;
        let down = self.banks.get("ffn_down_exps.weight")?;
        if !up.mapped() || !down.mapped() {
            return None;
        }
        up.matrix_bytes().checked_add(down.matrix_bytes())
    }
    /// Hint only the actual routed IDs. The product path independently
    /// checks every matrix, including IDs skipped by this optimization.
    #[cfg(feature = "mapped")]
    pub(crate) fn hint_experts(&self, ids: impl Iterator<Item = usize>) {
        let Some(hints) = &self.paging else { return };
        let (Some(up), Some(down)) = (
            self.banks.get("ffn_up_exps.weight"),
            self.banks.get("ffn_down_exps.weight"),
        ) else {
            return;
        };
        let fresh: Vec<_> = ids.filter(|&id| hints.first(id)).collect();
        crate::paging::hint(
            hints.budget,
            [up, down]
                .into_iter()
                .flat_map(|bank| fresh.iter().filter_map(move |&id| bank.mapped_data(id))),
        );
    }

    pub(crate) fn expert_pair(
        &self,
        block: usize,
        id: usize,
        buffers: (Vec<u8>, Vec<u8>),
    ) -> Result<(Projection<'_>, Projection<'_>)> {
        use std::borrow::Cow;
        const UP: &str = "ffn_up_exps.weight";
        const DOWN: &str = "ffn_down_exps.weight";
        if self.banks.is_empty() {
            return Ok((
                (Cow::Borrowed(self.get(UP)?), id),
                (Cow::Borrowed(self.get(DOWN)?), id),
            ));
        }
        let up = self.banks.get(UP).ok_or("missing up bank")?;
        let down = self.banks.get(DOWN).ok_or("missing down bank")?;
        let read = |(a, b)| -> Result<_> { Ok((up.matrix(id, a)?, down.matrix(id, b)?)) };
        let (mut u, mut v) = match &self.cache {
            Some(cache) => cache.lock().map_err(|_| "failed expert cache")?.fetch(
                (block, id),
                (up.matrix_bytes(), down.matrix_bytes()),
                buffers,
                read,
            )?,
            None => read(buffers)?,
        };
        // Policy belongs to this invocation. A reset may change the product
        // profile without changing the encoded bytes retained in the cache.
        u.ggml = self.ggml;
        v.ggml = self.ggml;
        Ok(((Cow::Owned(u), 0), (Cow::Owned(v), 0)))
    }
    pub(crate) fn linear(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        self.get(name)?.linear(x, 0, false)
    }
    /// All matrices see the same row. Quantize it once for each required
    /// representation (a checkpoint can mix Q8_0 and Q8_K consumers).
    /// Preserve output slots, matrix-local accumulation and tile order.
    pub(crate) fn projections<const N: usize>(
        &self,
        names: [&str; N],
        x: &[f32],
    ) -> Result<[Vec<f32>; N]> {
        let mut outputs = std::array::from_fn(|_| Vec::new());
        let input = crate::weights::LatentRow::new(x);
        let project = |(out, name): (&mut Vec<f32>, &str)| -> Result<()> {
            let w = self.get(name)?;
            *out = if x.len() == w.shape().0 {
                input.project(w, 0, false)?
            } else {
                w.linear(x, 0, false)?
            };
            Ok(())
        };
        #[cfg(feature = "parallel")]
        if crate::cpu_pool::active() && N > 1 {
            use rayon::prelude::*;
            outputs.par_iter_mut().zip(names).try_for_each(project)?;
            return Ok(outputs);
        }
        outputs.iter_mut().zip(names).try_for_each(project)?;
        Ok(outputs)
    }
    pub fn values(&self, name: &str) -> Result<&[f32]> {
        self.small
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| format!("missing decoded tensor {name}"))
    }
    pub(crate) fn validate(&mut self, d: &Config, b: Block) -> Result<()> {
        let shapes = d.shapes(b)?;
        for s in &shapes {
            if let Some(bank) = self.banks.get(s.name) {
                if !s.linear || s.m != d.experts || bank.shape != (s.k, s.n, s.m) {
                    return Err("invalid file-backed expert geometry".into());
                }
                continue;
            }
            let w = self.get(s.name)?;
            if w.shape() != (s.k, s.n, s.m) {
                return Err(format!("wrong shape for blk.{}.{}", b.id, s.name));
            }
            if !s.linear {
                if !matches!(w.kind(), DType::F32 | DType::F16 | DType::BF16) {
                    return Err(format!("invalid vector encoding for {}", s.name));
                }
                let values = w.floats()?;
                if !values.iter().all(|x| x.is_finite()) {
                    return Err(format!("nonfinite values in {}", s.name));
                }
                self.small.insert(s.name.into(), values);
            }
        }
        if self.map.len() + self.banks.len() != shapes.len() {
            return Err(format!("unexpected tensors in block {}", b.id));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::row_bytes;

    #[test]
    fn shared_projections_match_independent_products_in_slot_order() {
        const K: usize = 512;
        let names = ["q", "k", "v", "gate", "alpha", "beta"];
        for ggml in [false, true] {
            let mut weights = Weights::new();
            let kinds = [
                DType::Q8_0,
                DType::Q4K,
                DType::MxFp4,
                DType::IQ2XXS,
                DType::Q6K,
                DType::F32,
            ];
            for (i, (kind, name)) in kinds.into_iter().zip(names).enumerate() {
                let n = 13 + i;
                let bytes = (0..row_bytes(kind, K).unwrap() * n)
                    .map(|j| ((j * 11 + 3 * i) % 61 + 1) as u8)
                    .collect();
                let mut w = Weight::new(kind, K, n, 1, bytes).unwrap();
                w.ggml = ggml;
                weights.insert(name, w).unwrap();
            }
            for rows in [1, 3] {
                let x: Vec<_> = (0..K * rows)
                    .map(|i| ((i * 37 % 137) as f32 - 75.) / 43.)
                    .collect();
                let expected = names.map(|name| weights.linear(name, &x).unwrap());
                let run = || {
                    let actual = weights.projections(names, &x).unwrap();
                    for (a, b) in actual.iter().zip(&expected) {
                        assert!(a
                            .iter()
                            .map(|v| v.to_bits())
                            .eq(b.iter().map(|v| v.to_bits())));
                    }
                };
                run();
                #[cfg(feature = "parallel")]
                crate::CpuPool::new(3).unwrap().run(run);
                assert!(weights.projections(["q", "missing"], &x).is_err());
                assert!(weights.projections(names, &x[1..]).is_err());
            }
        }
    }
}
