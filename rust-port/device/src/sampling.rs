//! Only the target distribution supplies emitted tokens. A draw belongs
//! to an absolute output position, even when a rejected row is recomputed.
use super::*;

#[derive(Clone, Copy, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Options {
    temperature: f32,
    #[serde(default)]
    top_k: u32,
    #[serde(default = "whole")]
    top_p: f32,
    /// Keep every token with at least this share of the most likely one.
    /// Replaces top_k and top_p, which stop at 32 candidates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    min_p: Option<f32>,
    seed: u64,
}
fn whole() -> f32 {
    1.0
}
impl Options {
    /// With `min_p`, leave `top_k` at 0 and `top_p` at 1.
    pub(crate) fn new(
        temperature: f32,
        top_k: u32,
        top_p: f32,
        min_p: Option<f32>,
        seed: u64,
    ) -> Result<Self> {
        let o = Self {
            temperature,
            top_k,
            top_p,
            min_p,
            seed,
        };
        o.validate()?;
        Ok(o)
    }
    pub(crate) fn validate(self) -> Result<()> {
        if let Some(p) = self.min_p {
            if self.top_k != 0 || self.top_p != 1. || !(p > 0.0 && p < 1.) {
                return Err("min_p must be in (0,1) and replaces top_k and top_p".into());
            }
        } else if !(1..=32).contains(&self.top_k) {
            return Err("sampling requires min_p or top_k 1..32".into());
        }
        if !(self.temperature.is_normal() && self.temperature > 0.0 && self.temperature <= 100.)
            || !(self.top_p > 0.0 && self.top_p <= 1.)
        {
            return Err("sampling requires temperature in (0,100] and top_p in (0,1]".into());
        }
        Ok(())
    }
    /// No token that `min_p` keeps has a score below this. The margin covers
    /// all rounding, so the weight must still decide about the rest.
    fn low(self, min_p: f32, best: f32) -> f32 {
        let low = best as f64 + (min_p as f64).ln() * self.temperature as f64;
        (low - 1e-6 * (low.abs() + best.abs() as f64 + 1.)) as f32
    }
    /// One draw from a complete row of scores, over the kept tokens in ID
    /// order. The number of kept tokens has no limit, so this runs on the CPU.
    fn pick(self, min_p: f32, scores: &[u8], position: usize) -> Result<u32> {
        if scores.len() != VOCAB * 4 {
            return Err("incomplete or nonfinite target logits".into());
        }
        let (blocks, _) = scores.as_chunks::<64>();
        // Whole blocks without early exits, so that the compiler uses vectors.
        let value = |b: &[u8; 64], i: usize| {
            f32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]])
        };
        let (mut top, mut finite) = ([f32::NEG_INFINITY; 16], true);
        for b in blocks {
            for (i, top) in top.iter_mut().enumerate() {
                let z = value(b, i);
                *top = if z > *top { z } else { *top };
                finite &= z.is_finite();
            }
        }
        if !finite {
            return Err("incomplete or nonfinite target logits".into());
        }
        let best = top.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let low = self.low(min_p, best);
        let mut near: Vec<(u32, f32)> = vec![];
        for (n, b) in blocks.iter().enumerate() {
            let mut any = false;
            for i in 0..16 {
                any |= value(b, i) >= low;
            }
            if any {
                near.extend((0..16).map(|i| ((n * 16 + i) as u32, value(b, i))));
            }
        }
        self.among(min_p, best, &near, position)
    }
    /// The draw from a list that holds at least every token that `min_p`
    /// keeps, in ID order. Its other tokens do not change the result.
    fn among(self, min_p: f32, best: f32, near: &[(u32, f32)], position: usize) -> Result<u32> {
        let weight = |z: f32| ((z as f64 - best as f64) / self.temperature as f64).exp();
        let kept: Vec<(u32, f64)> = near
            .iter()
            .map(|&(id, z)| (id, weight(z)))
            .filter(|k| k.1 >= min_p as f64)
            .collect();
        let sum: f64 = kept.iter().map(|k| k.1).sum();
        let mut left = self.draw(position) as f64 * sum;
        for &(id, w) in &kept {
            if left < w {
                return Ok(id);
            }
            left -= w;
        }
        // Rounding may leave a remainder after the last token.
        Ok(kept.last().ok_or("empty distribution")?.0)
    }
    /// The tokens that a free draw can return, with their scores.
    pub(crate) fn kept(self, scores: &[f32]) -> Vec<(u32, f32)> {
        let all = (0..).zip(scores.iter().copied());
        if let Some(p) = self.min_p {
            let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let low = self.low(p, best);
            // The same arithmetic as in `pick`.
            let weight = |z: f32| ((z as f64 - best as f64) / self.temperature as f64).exp();
            let kept = all.filter(|t| t.1 >= low && weight(t.1) >= p as f64);
            return kept.collect();
        }
        let mut all: Vec<(u32, f32)> = all.collect();
        let order = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        let k = (self.top_k as usize).min(all.len());
        if k < all.len() {
            all.select_nth_unstable_by(k, order);
            all.truncate(k);
        }
        all.sort_unstable_by(order);
        self.nucleus(all)
    }
    /// Cut a list, best first, after the entry that reaches `top_p`.
    pub(crate) fn nucleus(self, mut all: Vec<(u32, f32)>) -> Vec<(u32, f32)> {
        let best = all.first().map_or(0., |t| t.1);
        let weight = |z: f32| ((z - best) / self.temperature).exp();
        let whole: f32 = all.iter().map(|t| weight(t.1)).sum();
        let (mut sum, mut n) = (0., 0);
        while n < all.len() && (n == 0 || sum < whole * self.top_p) {
            sum += weight(all[n].1);
            n += 1;
        }
        all.truncate(n);
        all
    }
    /// For a list of other tokens: how many, and the lowest score.
    pub(crate) fn reach(self, best: f32) -> (usize, f32) {
        match self.min_p {
            Some(p) => (32, best + p.ln() * self.temperature),
            None => (self.top_k as usize, f32::NEG_INFINITY),
        }
    }
    /// Random keys for a second draw among `all`. The token with the highest
    /// key is a draw by probability, and so is the highest one of any part of
    /// the list (Gumbel's method). The random numbers belong to seed, position
    /// and token, so drafting does not change them, and they have nothing in
    /// common with the first draw.
    pub(crate) fn keys(self, all: &[(u32, f32)], position: usize) -> Vec<f32> {
        let mix = |mut z: u64| {
            z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let place = mix(mix(!self.seed) ^ position as u64);
        let mut out = vec![f32::NEG_INFINITY; VOCAB];
        for &(id, z) in all {
            let u = ((mix(place ^ id as u64) >> 12) as f64 + 0.5) / (1u64 << 52) as f64;
            out[id as usize] = (z as f64 / self.temperature as f64 - (-u.ln()).ln()) as f32;
        }
        out
    }
    /// A free draw from `kept`.
    #[cfg(test)]
    pub(crate) fn free(self, kept: &[(u32, f32)], position: usize) -> u32 {
        let weight = |z: f32| ((z - kept[0].1) / self.temperature).exp();
        let whole: f32 = kept.iter().map(|t| weight(t.1)).sum();
        let mut left = self.draw(position) * whole;
        let hit = kept.iter().find(|t| {
            left -= weight(t.1);
            left < 0.
        });
        hit.unwrap_or(&kept[kept.len() - 1]).0
    }
    fn draw(self, position: usize) -> f32 {
        // The SplitMix64 output permutation indexed directly by position.
        // The top 24 bits form a binary32 fraction in [0,1).
        let mut z = self.seed.wrapping_add(
            (position as u64)
                .wrapping_add(1)
                .wrapping_mul(0x9e3779b97f4a7c15),
        );
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 40) as f32 * (1.0 / 16777216.0)
    }
}

// Attention is complete. Reuse its partial sums for up to eight complete
// vocabulary rows. A short allocation still has the preflight-checked
// single-row hidden scratch. In either case the shortlist uses s.mid,
// with 24*704 (Nano) or 40*704 (Flash) words per row, exceeding 256*64.
fn layout(words: u32) -> (bool, usize) {
    let n = (words as usize / VOCAB).min(8);
    (n > 0, n.max(1))
}

/// Ask the rule about row `i`. It is asked in order and only as long as every
/// earlier choice equals the guess there: the later rows are discarded.
fn confirm(
    check: &mut Option<(&mut Checked, &[u32])>,
    i: usize,
    picked: u32,
    position: usize,
    scores: impl FnMut() -> Result<Vec<u8>>,
) -> Result<u32> {
    let Some((rule, guesses)) = check else {
        return Ok(picked);
    };
    let chosen = rule.choose(picked, position + i, scores)?;
    if chosen.is_none() || guesses.get(i) != chosen.as_ref() {
        *check = None;
    }
    Ok(chosen.unwrap_or(picked))
}

/// Words per 1024 scores in the lists of `draft_keep`: a number and 15 pairs.
const LIST: usize = 31;
/// One row's best score and its candidates, or None for too many of them.
type Near = Option<(f32, Vec<(u32, f32)>)>;

/// The few scores that a draw with `min_p` can need, instead of 1 MiB per row.
/// The lists lie behind the partial results of `draft_pick` in the same
/// scratch: 256 * 34 words per row of at least 24 * 704.
fn near(ctx: &mut Engine, o: Options, min_p: f32, dst: u32, rows: u32) -> Result<Vec<Near>> {
    let s = ctx.s;
    for (name, groups, p) in passes(o, min_p, [dst, s.mid, s.out, s.ids], rows) {
        ctx.op(name, groups, &p)?;
    }
    lists(&mut ctx.gpu, ctx.arena, s.mid, rows)
}
/// Launches of 256 threads. `at`: scores, scratch, best record and its token.
fn passes(o: Options, min_p: f32, at: [u32; 4], rows: u32) -> [(&'static str, u32, [u32; 4]); 3] {
    let [dst, mid, best, ids] = at;
    let reach = ((min_p as f64).ln() * o.temperature as f64) as f32;
    let keep = [dst, best, reach.to_bits(), mid + rows * 256 * 3];
    [
        ("draft_pick", rows * 256, [dst, mid, 0, 0]),
        ("draft_pick", rows, [mid, best, 1, ids]),
        ("draft_keep", rows * 256, keep),
    ]
}
fn lists(gpu: &mut Gpu, arena: u32, mid: u32, rows: u32) -> Result<Vec<Near>> {
    let mut data = vec![0u8; rows as usize * 256 * LIST * 4];
    gpu.read_output(arena, (mid + rows * 256 * 3) as usize * 4, &mut data)?;
    Ok(data.chunks_exact(256 * LIST * 4).map(unpack).collect())
}
fn unpack(row: &[u8]) -> Near {
    let (words, _) = row.as_chunks::<4>();
    let mut list = vec![];
    for block in words.chunks_exact(LIST) {
        let n = u32::from_le_bytes(block[0]) as usize;
        let pairs = block[1..].chunks_exact(2).take(n);
        if n > pairs.len() {
            return None;
        }
        list.extend(pairs.map(|p| (u32::from_le_bytes(p[0]), f32::from_le_bytes(p[1]))));
    }
    list.sort_unstable_by_key(|t| t.0);
    let best = list.iter().map(|t| t.1).fold(f32::NEG_INFINITY, f32::max);
    Some((best, list))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn project(
    ctx: &mut Engine,
    matrix: &Matrix,
    normalized: &[f32],
    position: usize,
    options: Option<Options>,
    audit: bool,
    logits: &mut Vec<u8>,
    mut check: Option<(&mut Checked, &[u32])>,
) -> Result<Vec<u32>> {
    let s = ctx.s;
    let width = matrix.k as usize;
    if !matches!(width, 3072 | 5632)
        || matrix.n as usize != VOCAB
        || !normalized.len().is_multiple_of(width)
        || !(1..=8).contains(&(normalized.len() / width))
    {
        return Err("invalid target verification shape".into());
    }
    let (partials, slice) = layout(s.partial_words);
    let dst = if partials { s.partials } else { s.hidden };
    logits.clear();
    let mut ids = Vec::with_capacity(normalized.len() / width);
    for x in normalized.chunks(slice * width) {
        let rows = (x.len() / width) as u32;
        ctx.gpu.write(ctx.arena, s.x as usize * 4, raw(x))?;
        ctx.project(matrix, s.x, dst, VOCAB as u32, rows, 0, false)?;
        if let Some((o, min_p)) = options.and_then(|o| Some((o, o.min_p?))) {
            let lists = near(ctx, o, min_p, dst, rows)?;
            if audit {
                let base = logits.len();
                logits.resize(base + rows as usize * VOCAB * 4, 0);
                ctx.gpu
                    .read_output(ctx.arena, dst as usize * 4, &mut logits[base..])?;
            }
            for (i, list) in lists.into_iter().enumerate() {
                let at = position + ids.len();
                let mut row = || {
                    let mut row = vec![0u8; VOCAB * 4];
                    let from = (dst as usize + i * VOCAB) * 4;
                    ctx.gpu.read_output(ctx.arena, from, &mut row)?;
                    Ok(row)
                };
                let free = match &list {
                    Some((best, list)) => o.among(min_p, *best, list, at)?,
                    None => o.pick(min_p, &row()?, at)?,
                };
                if audit && list.is_some() && o.pick(min_p, &row()?, at)? != free {
                    return Err("GPU candidates disagree with audited logits".into());
                }
                let id = confirm(&mut check, ids.len(), free, position, row)?;
                ids.push(id);
            }
            continue;
        }
        if let Some(o) = options {
            ctx.op("df_top32", rows * 256, &[dst, s.mid])?;
            ctx.op("df_candidates", rows, &[s.mid, s.f])?;
            let mut args = [
                s.f,
                s.ids,
                o.top_k,
                o.temperature.to_bits(),
                o.top_p.to_bits(),
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ];
            for i in 0..rows as usize {
                args[5 + i] = o.draw(position + ids.len() + i).to_bits();
            }
            ctx.op("df_sample", rows, &args)?;
        } else {
            ctx.op("draft_pick", rows * 256, &[dst, s.mid, 0, 0])?;
            ctx.op("draft_pick", rows, &[s.mid, s.out, 1, s.ids])?;
        }
        let mut picked = [0u8; 8 * 4];
        let bytes = &mut picked[..rows as usize * 4];
        ctx.gpu.read_output(ctx.arena, s.ids as usize * 4, bytes)?;
        let base = logits.len();
        if audit {
            logits.resize(base + rows as usize * VOCAB * 4, 0);
            ctx.gpu
                .read_output(ctx.arena, dst as usize * 4, &mut logits[base..])?;
        }
        for (i, b) in bytes.chunks_exact(4).enumerate() {
            let token = u32::from_le_bytes(b.try_into().unwrap());
            if token as usize >= VOCAB {
                return Err("invalid target GPU decision".into());
            }
            if audit && options.is_none() {
                let at = base + i * VOCAB * 4;
                if greedy(&logits[at..at + VOCAB * 4])? != token {
                    return Err("GPU target argmax disagrees with audited logits".into());
                }
            }
            let id = confirm(&mut check, ids.len(), token, position, || {
                let mut row = vec![0u8; VOCAB * 4];
                let at = (dst as usize + i * VOCAB) * 4;
                ctx.gpu.read_output(ctx.arena, at, &mut row)?;
                Ok(row)
            })?;
            ids.push(id);
        }
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn options() -> Options {
        Options {
            temperature: 0.7,
            top_k: 32,
            top_p: 0.9,
            min_p: None,
            seed: 0,
        }
    }
    fn min_p(temperature: f32, min_p: f32) -> Options {
        Options {
            temperature,
            top_k: 0,
            top_p: 1.,
            min_p: Some(min_p),
            seed: 77,
        }
    }
    /// Scores of `set`, every other token far below them.
    fn scores(set: &[(usize, f32)]) -> Vec<u8> {
        let mut row = vec![-50f32; VOCAB];
        for &(id, p) in set {
            row[id] = p.ln() + 7.;
        }
        row.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    #[test]
    fn min_p_draws_by_probability() {
        // 0.002 lies below 0.005 of the best, 0.003 above it.
        let all = [
            (0, 0.3f32),
            (9, 0.002),
            (70, 0.5),
            (71, 0.003),
            (VOCAB - 1, 0.195),
        ];
        let row = scores(&all);
        let o = min_p(1., 0.005);
        let mut n = BTreeMap::new();
        for at in 0..2000 {
            *n.entry(o.pick(0.005, &row, at).unwrap() as usize)
                .or_insert(0) += 1;
        }
        assert!(n.keys().all(|id| all.iter().any(|a| a.0 == *id)) && !n.contains_key(&9));
        for (id, p) in all.into_iter().filter(|a| a.0 != 9) {
            let (got, want) = (n[&id] as f32, 2000. * p / 0.998);
            assert!((got - want).abs() < 4. * want.sqrt(), "{id}: {got} {want}");
        }
        // A low temperature leaves only the best token.
        assert!((0..50).all(|at| min_p(0.05, 0.005).pick(0.005, &row, at).unwrap() == 70));
    }
    /// The plain form that `pick` must equal: a weight for every token.
    fn slow(o: Options, min_p: f32, scores: &[u8], position: usize) -> u32 {
        let z: Vec<f32> = scores
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert!(z.iter().all(|z| z.is_finite()));
        let best = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weight = |z: f32| ((z as f64 - best as f64) / o.temperature as f64).exp();
        let kept: Vec<(u32, f64)> = (0u32..)
            .zip(z.iter().map(|&z| weight(z)))
            .filter(|&(_, w)| w >= min_p as f64)
            .collect();
        let sum: f64 = kept.iter().map(|k| k.1).sum();
        let mut left = o.draw(position) as f64 * sum;
        for &(id, w) in &kept {
            if left < w {
                return id;
            }
            left -= w;
        }
        kept.last().unwrap().0
    }
    /// On any device: every list holds what a draw from the whole row keeps,
    /// and the time of both ways.
    #[test]
    #[ignore = "requires an idle GPU, MOENET_TEST_BACKEND and MOENET_TEST_DEVICE"]
    fn native_min_p_candidates() -> Result<()> {
        let backend =
            std::env::var("MOENET_TEST_BACKEND").map_err(|_| "set MOENET_TEST_BACKEND")?;
        let index = std::env::var("MOENET_TEST_DEVICE").unwrap_or_else(|_| "0".into());
        let mut gpu = Gpu::open(&backend, index.parse().map_err(|_| "invalid device")?)?;
        gpu.select_path("auto")?;
        const ROWS: u32 = 8;
        let n = VOCAB as u32;
        let at = [
            0,
            n * ROWS,
            n * ROWS + 8704 * ROWS,
            n * ROWS + 8704 * ROWS + 24,
        ];
        let arena = gpu.alloc((at[3] + ROWS) as usize * 4)?;
        let dummy = gpu.alloc(4)?;
        let mut seed = 9u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) as f32 / 16777216.
        };
        for (o, shift) in [
            (min_p(1., 0.005), 0.),
            (min_p(0.3, 0.5), -900.),
            (min_p(1.5, 0.02), 1e6),
            (min_p(1., 1e-30), 3.),
        ] {
            // Row 5 has too many candidates in one block, row 6 a NaN.
            let mut all: Vec<f32> = (0..n * ROWS).map(|_| shift - 3000. * random()).collect();
            for (i, z) in all.iter_mut().enumerate() {
                if i / VOCAB == 5 && (4096..4112).contains(&(i % VOCAB)) {
                    *z = shift + 1.;
                }
            }
            for row in 0..5 {
                // Ties of the best, in the first and the last lane of blocks.
                for id in [0, 1023, 1024, VOCAB - 1] {
                    all[row * VOCAB + id] = shift + row as f32;
                }
            }
            all[6 * VOCAB + 77] = f32::NAN;
            gpu.write(arena, 0, raw(&all))?;
            let limit = o.min_p.unwrap();
            for rows in [1, 4, ROWS] {
                for (name, groups, p) in passes(o, limit, at, rows) {
                    let mut args = [0; 32];
                    args[..4].copy_from_slice(&p);
                    gpu.launch(name, groups, 256, arena, dummy, &args)?;
                }
                let got = lists(&mut gpu, arena, at[1], rows)?;
                for (row, near) in got.iter().enumerate() {
                    let scores = raw(&all[row * VOCAB..(row + 1) * VOCAB]);
                    let Some((best, list)) = near else {
                        assert!(row > 4 || limit < 1e-20, "row {row} without a list");
                        continue;
                    };
                    assert!(!(5..7).contains(&row), "row {row} must be read whole");
                    for position in 0..40 {
                        assert_eq!(
                            o.among(limit, *best, list, position)?,
                            o.pick(limit, scores, position)?
                        );
                    }
                }
            }
        }
        let o = min_p(1., 0.005);
        let mut sink = 0u32;
        for rows in [1, 4] {
            let mut time = [vec![], vec![], vec![]];
            for _ in 0..200 {
                gpu.finish()?;
                let t = Instant::now();
                let mut whole = vec![0u8; rows as usize * VOCAB * 4];
                gpu.read_output(arena, 0, &mut whole)?;
                time[0].push(t.elapsed());
                for row in whole.chunks_exact(VOCAB * 4) {
                    sink ^= o.pick(0.005, row, 1)?;
                }
                time[1].push(t.elapsed());
                let t = Instant::now();
                for (name, groups, p) in passes(o, 0.005, at, rows) {
                    let mut args = [0; 32];
                    args[..4].copy_from_slice(&p);
                    gpu.launch(name, groups, 256, arena, dummy, &args)?;
                }
                for (best, list) in lists(&mut gpu, arena, at[1], rows)?.iter().flatten() {
                    sink ^= o.among(0.005, *best, list, 1)?;
                }
                time[2].push(t.elapsed());
            }
            let [copy, all, near] = time.map(|mut t| {
                t.sort();
                t[t.len() / 2].as_secs_f64() * 1e6
            });
            eprintln!("{rows} rows, median us: copy {copy:.0}, copy and draw {all:.0}, lists and draw {near:.0}");
        }
        std::hint::black_box(sink);
        gpu.finish()
    }
    #[test]
    fn a_quick_draw_equals_the_plain_one() {
        let mut seed = 3u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / 16777216.
        };
        for (at, (t, p)) in [
            (1., 0.005),
            (0.3, 0.5),
            (100., 0.9),
            (1., 1e-30),
            (2., 0.999),
        ]
        .into_iter()
        .enumerate()
        {
            for shift in [0., 30., -1e4] {
                // Many scores lie exactly at the limit or one step beside it.
                let limit = shift + f32::ln(p) * t;
                let mut row: Vec<f32> = (0..VOCAB).map(|_| shift - 200. * next()).collect();
                for v in row.iter_mut().step_by(7) {
                    let side = [limit, limit.next_up(), limit.next_down()];
                    *v = side[(next() * 3.) as usize];
                }
                row[5000] = shift;
                let o = min_p(t, p);
                let weight = |z: f32| ((z as f64 - shift as f64) / t as f64).exp();
                let all = (0u32..).zip(row.iter().copied());
                let kept: Vec<_> = all.filter(|k| weight(k.1) >= p as f64).collect();
                assert_eq!(o.kept(&row), kept);
                let row: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
                for i in 0..4 {
                    let at = at * 100 + i;
                    assert_eq!(o.pick(p, &row, at).unwrap(), slow(o, p, &row, at));
                }
            }
        }
    }
    /// Time and equality on recorded rows: MOENET_LOGITS=FILE.f32.
    #[test]
    #[ignore]
    fn time_of_a_draw() {
        let all = std::fs::read(std::env::var("MOENET_LOGITS").unwrap()).unwrap();
        let rows: Vec<_> = all.chunks_exact(VOCAB * 4).collect();
        let o = min_p(1., 0.005);
        let median = |mut t: Vec<u128>| {
            t.sort_unstable();
            (t[t.len() / 2], t[t.len() * 9 / 10])
        };
        let run = |f: &dyn Fn(&[u8], usize) -> u32| {
            let (mut ids, mut times) = (vec![], vec![]);
            for pass in 0..5 {
                for (i, row) in rows.iter().enumerate() {
                    let t = std::time::Instant::now();
                    ids.push(f(row, pass * 100 + i));
                    times.push(t.elapsed().as_micros());
                }
            }
            (ids, median(times))
        };
        let plain = run(&|r, at| slow(o, 0.005, r, at));
        let quick = run(&|r, at| o.pick(0.005, r, at).unwrap());
        let copy = run(&|r, _| {
            let mut v = vec![0u8; r.len()];
            v.copy_from_slice(r);
            std::hint::black_box(&v)[0] as u32
        });
        assert_eq!(plain.0, quick.0);
        let micros = (plain.1, quick.1, copy.1);
        println!(
            "rows {} us (median, p90): plain, quick, copy {micros:?}",
            rows.len()
        );
    }
    #[test]
    fn min_p_keeps_more_than_32_tokens() {
        let even: Vec<_> = (0..1000).map(|i| (i * 200, 0.001)).collect();
        let row = scores(&even);
        let o = min_p(1., 0.005);
        let ids: BTreeSet<_> = (0..300)
            .map(|at| o.pick(0.005, &row, at).unwrap())
            .collect();
        assert!(ids.len() > 200 && ids.iter().all(|id| id % 200 == 0));
        assert_eq!(o.pick(0.005, &row, 5), o.pick(0.005, &row, 5));
    }
    #[test]
    fn min_p_refuses_bad_scores() {
        let o = min_p(1., 0.005);
        let mut row = scores(&[(3, 1.)]);
        assert_eq!(o.pick(0.005, &row, 0), Ok(3));
        row[400..404].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(o.pick(0.005, &row, 0).is_err());
        assert!(o.pick(0.005, &row[4..], 0).is_err());
    }
    #[test]
    fn min_p_replaces_the_other_limits() {
        let read = |s: &str| serde_json::from_str::<Options>(s).unwrap();
        let o = read(r#"{"temperature":1,"min_p":0.005,"seed":1}"#);
        assert!(o.validate().is_ok());
        assert!(Options { top_k: 8, ..o }.validate().is_err());
        assert!(Options { top_p: 0.9, ..o }.validate().is_err());
        for p in [0., 1., -1., f32::NAN] {
            assert!(min_p(1., p).validate().is_err());
        }
        // Without min_p the candidates must still be limited.
        assert!(read(r#"{"temperature":1,"seed":1}"#).validate().is_err());
        // Older requests and their reports stay as they were.
        let old = r#"{"temperature":0.5,"top_k":32,"top_p":0.5,"seed":1}"#;
        assert!(read(old).validate().is_ok());
        assert_eq!(serde_json::to_string(&read(old)).unwrap(), old);
    }
    #[test]
    fn target_projection_reuses_complete_rows_only() {
        assert_eq!(layout(0), (false, 1));
        assert_eq!(layout(VOCAB as u32 - 1), (false, 1));
        for i in 1..=10 {
            let n = i * VOCAB as u32;
            assert_eq!(layout(n), (true, (i as usize).min(8)));
            assert_eq!(layout(n + VOCAB as u32 - 1), layout(n));
        }
        for f in [Family::Nano, Family::Flash] {
            assert!(f.config().rnn_heads * 704 >= 256 * 64);
        }
    }
    #[test]
    fn target_sampling_is_position_stable() {
        let o = options();
        assert_eq!(o.draw(0), 0xe220a8u32 as f32 / 16777216.);
        let all: Vec<_> = (2012..2100).map(|i| o.draw(i)).collect();
        assert!(all.iter().all(|x| (0.0..1.0).contains(x)));
        for slice in 1..=8 {
            for (j, chunk) in all.chunks(slice).enumerate() {
                let first = 2012 + j * slice;
                for (i, &x) in chunk.iter().enumerate() {
                    assert_eq!(o.draw(first + i), x);
                }
            }
        }
        assert_ne!(o.draw(2012), Options { seed: 99, ..o }.draw(2012));
    }
    #[test]
    fn validate_sampling_parameters() {
        let o = options();
        assert!(o.validate().is_ok());
        for t in [0., -1., f32::NAN, f32::INFINITY, 101.] {
            assert!(Options {
                temperature: t,
                ..o
            }
            .validate()
            .is_err());
        }
        for p in [0., -1., f32::NAN, 1.1] {
            assert!(Options { top_p: p, ..o }.validate().is_err());
        }
        for k in [0, 33, u32::MAX] {
            assert!(Options { top_k: k, ..o }.validate().is_err());
        }
        assert!(Options {
            top_p: 1.,
            top_k: 1,
            ..o
        }
        .validate()
        .is_ok());
    }
}
