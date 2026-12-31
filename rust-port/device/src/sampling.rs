//! Only the target distribution supplies emitted tokens. A draw belongs
//! to an absolute output position, even when a rejected row is recomputed.
use super::*;

#[derive(Clone, Copy, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Options {
    temperature: f32,
    top_k: u32,
    top_p: f32,
    seed: u64,
}
impl Options {
    pub(super) fn validate(self) -> Result<()> {
        if !(1..=32).contains(&self.top_k)
            || !(self.temperature.is_normal() && self.temperature > 0.0 && self.temperature <= 100.)
            || !(self.top_p > 0.0 && self.top_p <= 1.)
        {
            return Err(
                "sampling requires temperature in (0,100], top_k 1..32 and top_p in (0,1]".into(),
            );
        }
        Ok(())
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

pub(super) fn project(
    ctx: &mut Engine,
    matrix: &Matrix,
    normalized: &[f32],
    position: usize,
    options: Option<Options>,
    audit: bool,
    logits: &mut Vec<u8>,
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
            ids.push(token);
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
            seed: 0,
        }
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
