//! Stateful CPU mixers. The segment owns the position and enforces the
//! high-water rollback window. Rewinding never changes the surviving prefix.
use crate::ggml_dot::{f32_dot, reduce};
use crate::math::{
    ggml_exp, ggml_layer_norm, ggml_norm, ggml_scale, ggml_silu, ggml_softplus, layer_norm,
    rms_norm,
};
use crate::weights::{f32_to_half, half_to_f32};
use crate::{Config, MixerKind, Result, Weights};

fn area(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| "mixer size overflow".into())
}

fn zeroed<T: Default + Clone>(len: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| "mixer allocation failed")?;
    data.resize(len, T::default());
    Ok(data)
}

fn row<T>(data: &[T], index: usize, width: usize) -> &[T] {
    &data[index * width..][..width]
}

fn row_mut<T>(data: &mut [T], index: usize, width: usize) -> &mut [T] {
    &mut data[index * width..][..width]
}

pub struct Mixer(State);

enum State {
    Attention(Cache),
    Recurrent(Recurrence),
}

impl Mixer {
    pub fn new(kind: MixerKind, d: &Config) -> Result<Self> {
        Ok(Self(match kind {
            MixerKind::Attention => {
                if d.heads == 0 || d.index_heads == 0 || d.index_top_k == 0 {
                    return Err("invalid attention geometry".into());
                }
                area(d.max_rows, area(d.heads, d.head_dim)?)?;
                area(d.max_rows, area(d.index_heads, d.index_dim)?)?;
                State::Attention(Cache::new(d.capacity, d.head_dim, d.index_dim)?)
            }
            MixerKind::Recurrent => State::Recurrent(Recurrence::new(
                Geometry {
                    heads: d.rnn_heads,
                    key: d.rnn_key,
                    value: d.rnn_value,
                    steps: d.rnn_steps,
                    conv: d.rnn_conv,
                    rms_eps: d.rms_eps as f64,
                    decay_min: d.decay_min as f64,
                },
                d.max_rollback,
                d.max_rows,
            )?),
        }))
    }

    // Seek provides a synthetic all-zero prefix. A reset can leave later
    // entries intact because they must be overwritten before any future read.
    pub fn clear(&mut self, pos: usize) {
        match &mut self.0 {
            State::Attention(cache) => cache.clear(pos),
            State::Recurrent(rnn) => rnn.clear(pos),
        }
    }

    pub fn run(
        &mut self,
        d: &Config,
        w: &Weights,
        x: &[f32],
        pos: usize,
        base: usize,
    ) -> Result<Vec<f32>> {
        if d.width == 0 || x.is_empty() || !x.len().is_multiple_of(d.width) {
            return Err("invalid mixer input shape".into());
        }
        let rows = x.len() / d.width;
        if base > pos || pos > d.capacity || rows > d.max_rows || rows > d.capacity - pos {
            return Err("invalid mixer position or row count".into());
        }
        let out = match &mut self.0 {
            State::Attention(cache) => cache.run(d, w, x, pos, rows)?,
            State::Recurrent(rnn) => rnn.run(w, x, pos, rows, base)?,
        };
        w.linear("attn_output.weight", &out)
    }
}

struct Cache {
    dim: usize,
    index_dim: usize,
    keys: Vec<u16>,
    values: Vec<u16>,
    indices: Vec<u16>,
}

fn half_dot(x: &[f32], y: &[u16]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    x.iter().zip(y).fold(0., |s, (&a, &b)| {
        s + f64::from(a) * f64::from(half_to_f32(b))
    })
}

// b13735 ggml_vec_dot_f16_f32 on AVX2 uses different lane pairs
// from ggml_vec_dot_f32. Inputs in key have been expanded from F16.
fn f16_dot(query: &[f32], key: &[f32]) -> f32 {
    debug_assert_eq!(query.len(), key.len());
    let mut acc = [0f32; 32];
    let (q, qtail) = query.as_chunks::<32>();
    let (k, ktail) = key.as_chunks::<32>();
    for (q, k) in q.iter().zip(k) {
        for j in 0..32 {
            acc[j] = k[j].mul_add(q[j], acc[j]);
        }
    }
    let (q, qtail) = qtail.as_chunks::<8>();
    let (k, ktail) = ktail.as_chunks::<8>();
    for (q, k) in q.iter().zip(k) {
        for j in 0..8 {
            acc[j] = k[j].mul_add(q[j], acc[j]);
        }
    }
    let sum = reduce(std::array::from_fn(|i| {
        (acc[i] + acc[i + 8]) + (acc[i + 16] + acc[i + 24])
    }));
    qtail
        .iter()
        .zip(ktail)
        .fold(f64::from(sum), |s, (&x, &y)| s + f64::from(x * y)) as f32
}

impl Cache {
    fn new(capacity: usize, dim: usize, index_dim: usize) -> Result<Self> {
        if capacity == 0 || dim == 0 || index_dim == 0 {
            return Err("invalid attention cache shape".into());
        }
        Ok(Self {
            dim,
            index_dim,
            keys: zeroed(area(capacity, dim)?)?,
            values: zeroed(area(capacity, dim)?)?,
            indices: zeroed(area(capacity, index_dim)?)?,
        })
    }

    fn clear(&mut self, pos: usize) {
        self.keys[..pos * self.dim].fill(0);
        self.values[..pos * self.dim].fill(0);
        self.indices[..pos * self.index_dim].fill(0);
    }

    fn store(&mut self, pos: usize, k: &[f32], v: &[f32], ik: &[f32]) -> Result<()> {
        let rows = k.len() / self.dim;
        let capacity = self.keys.len() / self.dim;
        if !k.len().is_multiple_of(self.dim)
            || rows == 0
            || pos > capacity
            || rows > capacity - pos
            || v.len() != k.len()
            || ik.len() != rows * self.index_dim
        {
            return Err("invalid attention cache write".into());
        }
        for (cache, width, src) in [
            (&mut self.keys, self.dim, k),
            (&mut self.values, self.dim, v),
            (&mut self.indices, self.index_dim, ik),
        ] {
            for (dst, &x) in cache[pos * width..].iter_mut().zip(src) {
                let bits = f32_to_half(x);
                if bits & 0x7c00 == 0x7c00 {
                    return Err("nonfinite half-precision cache entry".into());
                }
                *dst = bits;
            }
        }
        Ok(())
    }

    // held includes the current row, never a later candidate in the batch.
    fn select(
        &self,
        held: usize,
        limit: usize,
        iq: &[f32],
        iw: &[f32],
        ggml: bool,
    ) -> Result<Vec<usize>> {
        let mut chosen: Vec<_> = (0..held).collect();
        if held <= limit {
            return Ok(chosen);
        }
        let mut scores = Vec::with_capacity(held);
        let divisor = (iq.len() as f64).sqrt();
        let scale = 1. / (iq.len() as f32).sqrt();
        let mut expanded = if ggml {
            vec![0.; self.index_dim]
        } else {
            Vec::new()
        };
        for key in self.indices[..held * self.index_dim].chunks_exact(self.index_dim) {
            let score = if ggml {
                for (v, &k) in expanded.iter_mut().zip(key) {
                    *v = half_to_f32(k);
                }
                let mut score = 0f32;
                for (q, &weight) in iq.chunks_exact(self.index_dim).zip(iw) {
                    score += f32_dot(q, &expanded).max(0.) * (weight * scale);
                }
                score
            } else {
                let mut score = 0.;
                for (q, &weight) in iq.chunks_exact(self.index_dim).zip(iw) {
                    let z = half_dot(q, key);
                    score += (if z < 0. { 0. } else { z }) * f64::from(weight);
                }
                // Round before ranking. Equal scores favor the earlier position.
                (score / divisor) as f32
            };
            if !score.is_finite() {
                return Err("nonfinite index score".into());
            }
            scores.push(score);
        }
        chosen.select_nth_unstable_by(limit - 1, |&i, &j| {
            scores[j].partial_cmp(&scores[i]).unwrap().then(i.cmp(&j))
        });
        chosen.truncate(limit);
        chosen.sort_unstable();
        Ok(chosen)
    }

    fn attend(&self, q: &[f32], chosen: &[usize], out: &mut [f32]) {
        let mut scores = vec![0f64; chosen.len()];
        let mut acc = vec![0f64; self.dim];
        let divisor = (self.dim as f64).sqrt();
        for (query, dst) in q.chunks_exact(self.dim).zip(out.chunks_exact_mut(self.dim)) {
            let mut max = f64::NEG_INFINITY;
            for (score, &id) in scores.iter_mut().zip(chosen) {
                *score = half_dot(query, row(&self.keys, id, self.dim)) / divisor;
                max = max.max(*score);
            }
            let mut sum = 0.;
            for score in &mut scores {
                *score = (*score - max).exp();
                sum += *score;
            }
            acc.fill(0.);
            for (&score, &id) in scores.iter().zip(chosen) {
                let p = score / sum;
                for (a, &v) in acc.iter_mut().zip(row(&self.values, id, self.dim)) {
                    *a += p * f64::from(half_to_f32(v));
                }
            }
            for (result, &a) in dst.iter_mut().zip(&acc) {
                *result = a as f32;
            }
        }
    }

    // GGML's F16 KV, single-query, one-chunk CPU FlashAttention path.
    // F16 keys are widened for the dot and Q stays in F32.
    // The online update scales the previous sum each time the max grows.
    fn ggml_attend(&self, q: &[f32], chosen: &[usize], out: &mut [f32]) -> Result<()> {
        if q.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite GGML query".into());
        }
        let mut key = vec![0.; self.dim];
        let mut value = vec![0.; self.dim];
        let mut stats = vec![(f32::NEG_INFINITY, 0f32); q.len() / self.dim];
        let scale = 1. / (self.dim as f32).sqrt();
        out.fill(0.);
        // K and V are shared across all query heads. Expand each half
        // once while preserving the sequence of updates within a head.
        for &id in chosen {
            for (k, &b) in key.iter_mut().zip(row(&self.keys, id, self.dim)) {
                *k = half_to_f32(b);
            }
            for (v, &b) in value.iter_mut().zip(row(&self.values, id, self.dim)) {
                *v = half_to_f32(b);
            }
            for ((query, dst), (m, sum)) in q
                .chunks_exact(self.dim)
                .zip(out.chunks_exact_mut(self.dim))
                .zip(&mut stats)
            {
                let score = f16_dot(query, &key) * scale;
                let weight = if score > *m {
                    let shrink = ggml_exp(*m - score);
                    *m = score;
                    for v in dst.iter_mut() {
                        *v *= shrink;
                    }
                    *sum *= shrink;
                    1.
                } else {
                    ggml_exp(score - *m)
                };
                for (v, &a) in dst.iter_mut().zip(&value) {
                    *v = a.mul_add(weight, *v);
                }
                *sum += weight;
            }
        }
        for (dst, (_, sum)) in out.chunks_exact_mut(self.dim).zip(stats) {
            if sum <= 0. || !sum.is_finite() {
                return Err("invalid GGML attention denominator".into());
            }
            let inv = 1. / sum;
            for v in dst {
                *v *= inv;
            }
        }
        Ok(())
    }

    fn run(
        &mut self,
        d: &Config,
        w: &Weights,
        x: &[f32],
        pos: usize,
        rows: usize,
    ) -> Result<Vec<f32>> {
        let [q, k, v, mut ik] = w.projections(
            [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "indexer.attn_k.weight",
            ],
            x,
        )?;
        let kw = w.values("indexer.k_norm.weight")?;
        let kb = w.values("indexer.k_norm.bias")?;
        for key in ik.chunks_exact_mut(self.index_dim) {
            if w.ggml {
                ggml_layer_norm(key, kw, kb, d.norm_eps);
            } else {
                layer_norm(key, kw, kb, d.norm_eps as f64);
            }
        }
        self.store(pos, &k, &v, &ik)?;

        // A fully dense prefix still needs the index keys above for later rows.
        let index_queries = if pos + rows > d.index_top_k {
            let mut nx = x.to_vec();
            let qw = w.values("indexer.q_norm.weight")?;
            let qb = w.values("indexer.q_norm.bias")?;
            for query in nx.chunks_exact_mut(d.width) {
                if w.ggml {
                    ggml_layer_norm(query, qw, qb, d.norm_eps);
                } else {
                    layer_norm(query, qw, qb, d.norm_eps as f64);
                }
            }
            Some((
                w.linear("indexer.attn_q_b.weight", &nx)?,
                w.linear("indexer.proj.weight", x)?,
            ))
        } else {
            None
        };

        let width = d.heads * self.dim;
        let mut out = zeroed(rows * width)?;
        for t in 0..rows {
            let (query, weight) = match &index_queries {
                Some((iq, iw)) => (
                    row(iq, t, d.index_heads * self.index_dim),
                    row(iw, t, d.index_heads),
                ),
                None => (&[][..], &[][..]),
            };
            let chosen = self.select(pos + t + 1, d.index_top_k, query, weight, w.ggml)?;
            if w.ggml {
                self.ggml_attend(row(&q, t, width), &chosen, row_mut(&mut out, t, width))?;
            } else {
                self.attend(row(&q, t, width), &chosen, row_mut(&mut out, t, width));
            }
        }
        Ok(out)
    }
}

struct Geometry {
    heads: usize,
    key: usize,
    value: usize,
    steps: usize,
    conv: usize,
    rms_eps: f64,
    decay_min: f64,
}

struct Parameters<'a> {
    ggml: bool,
    conv: &'a [f32],
    a: &'a [f32],
    bias: &'a [f32],
    norm: &'a [f32],
}

struct Recurrence {
    g: Geometry,
    width: usize,
    states: Vec<f32>,
    slots: usize,
    inputs: Vec<f32>,
    columns: usize,
}

fn sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

fn normalize(z: &[f32], unit: &mut [f64]) {
    let sum = z.iter().fold(1e-6, |s, &e| s + f64::from(e) * f64::from(e));
    let div = sum.sqrt();
    for (dst, &e) in unit.iter_mut().zip(z) {
        *dst = f64::from(e) / div;
    }
}

fn dot(v: &[f32], unit: &[f64]) -> f64 {
    v.iter()
        .zip(unit)
        .fold(0., |s, (&e, &u)| s + f64::from(e) * u)
}

// build_gdn_l2_norm in b13735 rescales an RMS norm. Do not fold
// the two multipliers together, since the first result is rounded.
fn ggml_unit(z: &[f32], unit: &mut [f32]) {
    let n = z.len() as f32;
    let scale = ggml_scale(z, 1e-6 / n);
    let div = 1. / n.sqrt();
    for (dst, &v) in unit.iter_mut().zip(z) {
        *dst = v * scale * div;
    }
}

// The CPU graph stores a square state with zero-padded values. The
// padding never contributes to another value's dot, so only keep the
// live columns. Index by [head][value][key], as in the native path.
#[allow(clippy::too_many_arguments)]
fn ggml_gdp(
    g: &Geometry,
    params: &Parameters<'_>,
    prior: &[f32],
    next: &mut [f32],
    mixed: &[f32],
    gate: &[f32],
    alpha: &[f32],
    beta: &[f32],
    out: &mut [f32],
) {
    let d = g.heads * g.key;
    let v = g.heads * g.value;
    let stride = g.key * g.value;
    let read_scale = 1. / (g.key as f32).sqrt();
    // Head state and output slices are disjoint. Leave the recurrence
    // within each head serial, including its precise F32 reduction order.
    let run = |h: usize, state: &mut [f32], y: &mut [f32], unit: &mut [f32]| {
        let mut log_decay = ggml_softplus(alpha[h] + params.bias[h]) * params.a[h];
        if g.decay_min < 0. {
            log_decay = log_decay.clamp(g.decay_min as f32, 0.);
        }
        let decay = ggml_exp(log_decay);
        for (dst, &src) in state.iter_mut().zip(row(prior, h, stride)) {
            *dst = src * decay;
        }
        for step in 0..g.steps {
            let key = row(&mixed[(1 + step) * d..], h, g.key);
            let value = row(&mixed[(1 + g.steps) * d + step * v..], h, g.value);
            ggml_unit(key, unit);
            let b = 1. / (1. + ggml_exp(-beta[step * g.heads + h]));
            for (vector, &target) in state.chunks_exact_mut(g.key).zip(value) {
                let delta = (target - f32_dot(vector, unit)) * b;
                for (e, &u) in vector.iter_mut().zip(unit.iter()) {
                    *e = u.mul_add(delta, *e);
                }
            }
        }
        ggml_unit(row(mixed, h, g.key), unit);
        for ((dst, vector), &a) in y
            .iter_mut()
            .zip(state.chunks_exact(g.key))
            .zip(row(gate, h, g.value))
        {
            *dst = f32_dot(vector, unit) * read_scale * ggml_silu(a);
        }
        ggml_norm(y, row(params.norm, h, g.value), g.rms_eps as f32);
    };
    #[cfg(feature = "parallel")]
    if next.len() >= 64 * 1024 && crate::cpu_pool::active() {
        use rayon::prelude::*;
        next.par_chunks_exact_mut(stride)
            .zip(out.par_chunks_exact_mut(g.value))
            .enumerate()
            .with_min_len(2)
            .for_each_init(
                || vec![0.; g.key],
                |unit, (h, (state, y))| run(h, state, y, unit),
            );
        return;
    }
    let mut unit = vec![0.; g.key];
    for (h, (state, y)) in next
        .chunks_exact_mut(stride)
        .zip(out.chunks_exact_mut(g.value))
        .enumerate()
    {
        run(h, state, y, &mut unit);
    }
}

impl Recurrence {
    fn new(g: Geometry, depth: usize, rows: usize) -> Result<Self> {
        if [g.heads, g.key, g.value, g.steps, g.conv, rows].contains(&0) {
            return Err("invalid recurrent geometry".into());
        }
        let add = |a: usize, b: usize| a.checked_add(b).ok_or("recurrent size overflow");
        let slots = add(depth, 2)?;
        let columns = add(add(depth, rows)?, g.conv)?;
        let width = area(g.heads, add(g.key, area(g.steps, add(g.key, g.value)?)?)?)?;
        let matrix = area(g.heads, area(g.key, g.value)?)?;
        area(width, g.conv)?;
        area(width, rows)?;
        Ok(Self {
            g,
            width,
            states: zeroed(area(matrix, slots)?)?,
            slots,
            inputs: zeroed(area(columns, width)?)?,
            columns,
        })
    }

    fn clear(&mut self, pos: usize) {
        let size = self.states.len() / self.slots;
        row_mut(&mut self.states, pos % self.slots, size).fill(0.);
    }

    fn run(
        &mut self,
        w: &Weights,
        x: &[f32],
        pos: usize,
        rows: usize,
        base: usize,
    ) -> Result<Vec<f32>> {
        let [q, k, v, gate, alpha, beta] = w.projections(
            [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_gate.weight",
                "ssm_alpha.weight",
                "ssm_beta.weight",
            ],
            x,
        )?;
        let params = Parameters {
            ggml: w.ggml,
            conv: w.values("ssm_conv1d.weight")?,
            a: w.values("ssm_a.weight")?,
            bias: w.values("ssm_dt.bias")?,
            norm: w.values("ssm_norm.weight")?,
        };
        let h = self.g.heads;
        let qdim = h * self.g.key;
        let vdim = h * self.g.value;
        let steps = self.g.steps;
        let mut out = zeroed(rows * vdim)?;
        for t in 0..rows {
            let dst = row_mut(&mut self.inputs, (pos + t) % self.columns, self.width);
            let (query, rest) = dst.split_at_mut(qdim);
            let (keys, values) = rest.split_at_mut(qdim * steps);
            query.copy_from_slice(row(&q, t, qdim));
            keys.copy_from_slice(row(&k, t, qdim * steps));
            values.copy_from_slice(row(&v, t, vdim * steps));
            self.update(
                &params,
                pos + t,
                base,
                row(&gate, t, vdim),
                row(&alpha, t, h),
                row(&beta, t, h * steps),
                row_mut(&mut out, t, vdim),
            );
        }
        Ok(out)
    }

    // Each input stores [all queries, all keys by step, all values by step].
    // Matrix snapshots are indexed by the number of inputs already consumed.
    #[allow(clippy::too_many_arguments)]
    fn update(
        &mut self,
        params: &Parameters<'_>,
        p: usize,
        base: usize,
        gate: &[f32],
        alpha: &[f32],
        beta: &[f32],
        out: &mut [f32],
    ) {
        let g = &self.g;
        let mut m = vec![0f32; self.width];
        let oldest = base.max(p.saturating_sub(g.conv - 1));
        if params.ggml {
            // Hoist ring indexing out of the channel loop. Every channel
            // still accumulates in increasing position order.
            for source in oldest..=p {
                let offset = (g.conv - 1) - (p - source);
                let values = row(&self.inputs, source % self.columns, self.width);
                for ((sum, &x), w) in m
                    .iter_mut()
                    .zip(values)
                    .zip(params.conv.chunks_exact(g.conv))
                {
                    *sum += w[offset] * x;
                }
            }
            for v in &mut m {
                *v = ggml_silu(*v);
            }
        } else {
            for (c, value) in m.iter_mut().enumerate() {
                let mut sum = 0.;
                for source in oldest..=p {
                    let offset = (g.conv - 1) - (p - source);
                    let x = self.inputs[(source % self.columns) * self.width + c];
                    sum += f64::from(params.conv[c * g.conv + offset]) * f64::from(x);
                }
                *value = silu(sum) as f32;
            }
        }
        let size = self.states.len() / self.slots;
        let from = p % self.slots * size;
        let to = (p + 1) % self.slots * size;
        // The next slot wraps to zero. Borrow disjoint slices without
        // cloning the complete previous matrix.
        let (prior, next) = if to == 0 {
            let (first, rest) = self.states.split_at_mut(size);
            (&rest[from - size..], first)
        } else {
            let (left, right) = self.states.split_at_mut(to);
            (&left[from..], &mut right[..size])
        };
        if params.ggml {
            ggml_gdp(g, params, prior, next, &m, gate, alpha, beta, out);
            return;
        }
        let mut unit = vec![0f64; g.key];
        let d = g.heads * g.key;
        let v = g.heads * g.value;
        let matrix = g.key * g.value;
        for h in 0..g.heads {
            let z = f64::from(alpha[h]) + f64::from(params.bias[h]);
            let mut log_decay =
                (if z > 20. { z } else { z.exp().ln_1p() }) * f64::from(params.a[h]);
            if g.decay_min < 0. {
                log_decay = log_decay.clamp(g.decay_min, 0.);
            }
            let decay = log_decay.exp();
            let state = row_mut(next, h, matrix);
            for (dst, &src) in state.iter_mut().zip(row(prior, h, matrix)) {
                *dst = (f64::from(src) * decay) as f32;
            }
            for step in 0..g.steps {
                let key = row(&m[(1 + step) * d..], h, g.key);
                let value = row(&m[(1 + g.steps) * d + step * v..], h, g.value);
                normalize(key, &mut unit);
                let b = sigmoid(f64::from(beta[step * g.heads + h]));
                for (vector, &target) in state.chunks_exact_mut(g.key).zip(value) {
                    let delta = b * (f64::from(target) - dot(vector, &unit));
                    for (e, &u) in vector.iter_mut().zip(&unit) {
                        *e = (f64::from(*e) + delta * u) as f32;
                    }
                }
            }
            normalize(row(&m, h, g.key), &mut unit);
            let y = row_mut(out, h, g.value);
            for ((dst, vector), &a) in y
                .iter_mut()
                .zip(state.chunks_exact(g.key))
                .zip(row(gate, h, g.value))
            {
                *dst = (dot(vector, &unit) / (g.key as f64).sqrt() * silu(f64::from(a))) as f32;
            }
            rms_norm(y, row(params.norm, h, g.value), g.rms_eps);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_context_attention_matches_sorted_prefix_through_4096_and_rewrite() {
        // Both families share this threshold. Use one scalar key, value and
        // index per actual position so the oracle can avoid the dot kernels.
        const N: usize = 4113;
        const K: usize = 2048;
        for family in [crate::Family::Nano, crate::Family::Flash] {
            assert_eq!(family.config().index_top_k, K);
        }
        // All samples are exactly representable in F16. Repeated scores
        // force ties at the cutoff. Row zero always wins, with key +1.
        let index: Vec<_> = (0..N).map(|i| (251 - (i * 53) % 251) as f32).collect();
        let keys: Vec<_> = (0..N).map(|i| if i % 3 == 0 { 1. } else { -1. }).collect();
        let values: Vec<_> = (0..N)
            .map(|i| ((i * 71 % 503) as f32 - 235.) / 64.)
            .collect();
        let mut cache = Cache::new(N, 1, 1).unwrap();
        let check = |cache: &Cache, held: usize| {
            let mut ids: Vec<_> = (0..held).collect();
            // Stable full sort, independently of the production nth selection.
            ids.sort_by(|&a, &b| index[b].total_cmp(&index[a]));
            ids.truncate(K);
            ids.sort_unstable();
            assert_eq!(ids[0], 0);
            for ggml in [false, true] {
                let selected = cache.select(held, K, &[1.], &[1.], ggml).unwrap();
                assert_eq!(selected, ids, "held={held} ggml={ggml}");
                let mut out = [0.; 2];
                let q = [1., 0.];
                if ggml {
                    cache.ggml_attend(&q, &selected, &mut out).unwrap();
                } else {
                    cache.attend(&q, &selected, &mut out);
                }
                for (head, query) in q.into_iter().enumerate() {
                    // The first score is already maximal, so online rescaling
                    // is unnecessary. Weights are exactly 1 or exp(-2).
                    let low = (-2f64).exp();
                    let weight = |i: usize| if query == 0. || keys[i] > 0. { 1. } else { low };
                    let expected = if ggml {
                        let mut sum = 0f32;
                        let mut acc = 0f32;
                        for &i in &ids {
                            let w = weight(i) as f32;
                            sum += w;
                            acc = values[i].mul_add(w, acc);
                        }
                        acc * (1. / sum)
                    } else {
                        let sum: f64 = ids.iter().map(|&i| weight(i)).sum();
                        ids.iter()
                            .fold(0., |s, &i| s + (weight(i) / sum) * f64::from(values[i]))
                            as f32
                    };
                    assert_eq!(
                        out[head].to_bits(),
                        expected.to_bits(),
                        "held={held} head={head} ggml={ggml}"
                    );
                }
            }
        };

        // Populate real rows in uneven tiles, including later rows of the
        // same tile across both boundaries. Selection must remain causal.
        let mut start = 0;
        for end in (7..N).step_by(16).chain([N]) {
            cache
                .store(
                    start,
                    &keys[start..end],
                    &values[start..end],
                    &index[start..end],
                )
                .unwrap();
            for held in [1, 2047, 2048, 2049, 2050, 4095, 4096, 4097, N] {
                if start < held && held <= end {
                    check(&cache, held);
                }
            }
            start = end;
        }
        assert!(cache.store(N, &[1.], &[1.], &[1.]).is_err());

        // Replace a rejected seven-row suffix crossing 4096. Poison future
        // values and ranks so reading stale rows changes the selected set.
        cache.store(4093, &[1.; 7], &[64.; 7], &[512.; 7]).unwrap();
        for i in 4093..4100 {
            cache
                .store(i, &[keys[i]], &[values[i]], &[index[i]])
                .unwrap();
            check(&cache, i + 1);
        }
        check(&cache, N);
    }

    #[test]
    fn crossing_sparse_threshold_uses_only_past_positions_and_breaks_ties_by_index() {
        let mut cache = Cache::new(2050, 1, 1).unwrap();
        let mut index = vec![1.; 2050];
        index[2048] = 2.;
        index[2049] = 3.;
        cache.store(0, &index, &index, &index).unwrap();
        let dense = cache.select(2048, 2048, &[], &[], false).unwrap();
        assert_eq!(dense, (0..2048).collect::<Vec<_>>());
        let sparse = cache.select(2049, 2048, &[1.], &[1.], false).unwrap();
        assert_eq!(
            cache.select(2049, 2048, &[1.], &[1.], true).unwrap(),
            sparse
        );
        assert_eq!(&sparse[..2047], &dense[..2047]);
        assert_eq!(sparse[2047], 2048);
        // An extra index head with a negative projection can change the winners.
        assert_eq!(
            cache.select(2050, 2, &[1., 1.], &[1., -2.], false).unwrap(),
            [0, 1]
        );
        assert_eq!(
            cache.select(2050, 2, &[1.], &[1.], false).unwrap(),
            [2048, 2049]
        );
        cache.store(2048, &[1.], &[1.], &[0.]).unwrap();
        assert_eq!(
            cache.select(2049, 2048, &[1.], &[1.], false).unwrap(),
            dense
        );
    }

    #[test]
    fn shared_kv_heads_see_half_values_and_stable_softmax() {
        let mut cache = Cache::new(3, 1, 1).unwrap();
        cache
            .store(0, &[1., -1.], &[1. + 1. / 2048., -3.], &[1., 2.])
            .unwrap();
        let mut out = [0.; 3];
        cache.attend(&[1000., -1000., 0.], &[0, 1], &mut out);
        assert_eq!(out, [1., -3., -1.]);
        cache.clear(1);
        cache.attend(&[0.], &[0, 1], &mut out[..1]);
        assert_eq!(out[0], -1.5);
        assert_eq!(cache.indices[0], 0);
        assert!(cache.store(3, &[1.], &[1.], &[1.]).is_err());
        assert!(cache.store(0, &[65536.], &[1.], &[1.]).is_err());
        assert!(Cache::new(usize::MAX, 2, 1).is_err());
    }

    #[test]
    fn ggml_f16_keys_use_the_mixed_precision_reduction_tree() {
        let key = [1.; 256];
        let mut query = [0.; 256];
        // The F16 x F32 kernel combines AVX accumulators 0+1 and 2+3.
        // The ordinary F32 kernel would cancel 0+2 first and return 2.
        for (i, x) in [1e8, 1., -1e8, 1.].into_iter().enumerate() {
            query[8 * i] = x;
        }
        assert_eq!(f16_dot(&query, &key), 0.);
        // Within the final eight lanes it reduces even then odd positions.
        query.fill(0.);
        query[..4].copy_from_slice(&[1e8, 1., -1e8, 1.]);
        assert_eq!(f16_dot(&query, &key), 2.);
    }

    #[test]
    fn ggml_attention_retains_f32_queries_and_rescales_before_accumulating() {
        let mut cache = Cache::new(3, 1, 1).unwrap();
        cache
            .store(0, &[-1., 1., 0.], &[3., 2., -2.], &[1.; 3])
            .unwrap();
        let mut out = [0.; 2];
        // The queries differ despite rounding to the same half. The first
        // two keys increase the online max and the third leaves it unchanged.
        cache
            .ggml_attend(&[1., 1. + 1. / 2048.], &[0, 1, 2], &mut out)
            .unwrap();
        let a = ggml_exp(-2.);
        let b = ggml_exp(-1.);
        let expected = (-2f32).mul_add(b, 3. * a + 2.) * (1. / (a + 1. + b));
        assert_eq!(out[0], expected);
        assert_ne!(out[0], out[1]);
        assert!(cache.ggml_attend(&[f32::INFINITY], &[0], &mut out).is_err());
        assert!(cache.ggml_attend(&[1.], &[], &mut out).is_err());
    }

    fn recurrent() -> Recurrence {
        Recurrence::new(
            Geometry {
                heads: 2,
                key: 2,
                value: 2,
                steps: 2,
                conv: 4,
                rms_eps: 1e-5,
                decay_min: -20.,
            },
            7,
            8,
        )
        .unwrap()
    }

    fn advance(
        rnn: &mut Recurrence,
        pos: usize,
        base: usize,
        shift: usize,
        ggml: bool,
    ) -> [f32; 4] {
        let inputs = row_mut(&mut rnn.inputs, pos % rnn.columns, rnn.width);
        for (i, x) in inputs.iter_mut().enumerate() {
            *x = (((i * 3 + pos + shift) % 23) as f32 - 9.) / 8.;
        }
        let params = Parameters {
            ggml,
            conv: &[0.25; 80],
            a: &[-1., -0.5],
            bias: &[0.1, 0.2],
            norm: &[1., 2., 1., 0.5],
        };
        let mut result = [0.; 4];
        rnn.update(
            &params,
            pos,
            base,
            &[1., -2., 0.25, 1.],
            &[0.1, 0.2],
            &[0., 1., 0.5, -1.],
            &mut result,
        );
        result
    }

    #[test]
    fn both_rings_restore_rejected_rows_and_seek_hides_old_convolution_inputs() {
        for ggml in [false, true] {
            check_restore(ggml);
        }
    }

    fn check_restore(ggml: bool) {
        let mut clean = recurrent();
        let mut replay = recurrent();
        for p in 0..37 {
            assert_eq!(
                advance(&mut clean, p, 0, 0, ggml),
                advance(&mut replay, p, 0, 0, ggml)
            );
        }
        for p in 37..44 {
            advance(&mut replay, p, 0, 13, ggml);
        }
        // Rewind exactly seven inputs, replacing the first rejected row.
        for p in 37..52 {
            let expected = advance(&mut clean, p, 0, 0, ggml);
            let actual = advance(&mut replay, p, 0, 0, ggml);
            assert!(expected.iter().all(|e| e.is_finite() && *e != 0.));
            assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
            let slot = (p + 1) % clean.slots;
            assert_eq!(row(&clean.states, slot, 8), row(&replay.states, slot, 8));
        }
        let mut fresh = recurrent();
        replay.clear(27);
        for p in 27..36 {
            assert_eq!(
                advance(&mut fresh, p, 27, 3, ggml),
                advance(&mut replay, p, 27, 3, ggml)
            );
        }
    }

    #[test]
    fn flash_decay_clamps_even_at_extreme_alpha() {
        for ggml in [false, true] {
            check_decay(ggml);
        }
    }

    fn check_decay(ggml: bool) {
        let mut rnn = recurrent();
        rnn.states[..8].fill(1.);
        let params = Parameters {
            ggml,
            conv: &[0.; 80],
            a: &[-1., 1.],
            bias: &[0.; 2],
            norm: &[1.; 4],
        };
        let mut result = [0.; 4];
        rnn.update(&params, 0, 0, &[1.; 4], &[100.; 2], &[1.; 4], &mut result);
        assert_eq!(&rnn.states[8..12], &[(-20f64).exp() as f32; 4]);
        assert_eq!(&rnn.states[12..16], &[1.; 4]);
        assert_eq!(result, [0.; 4]);
    }
}
