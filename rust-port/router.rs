//! CPU router. Floating-point evaluation and key conversion are outside the proof.
use crate::experts::{exact_ranked, exact_set};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ranking {
    ProbabilityBias,
    LogitBias,
}

pub(crate) fn key(x: f32) -> u32 {
    if x < 0.0 {
        !x.to_bits()
    } else {
        x.abs().to_bits() ^ 0x8000_0000
    }
}

pub fn route(
    logits: &[f32],
    bias: &[f32],
    k: usize,
    scale: f32,
    ranking: Ranking,
) -> Result<Vec<(u32, f32)>, String> {
    route_with(logits, bias, k, scale, ranking, None)
}

// The fork's GGML graph gathers experts in score order and rounds each
// normalization operator to binary32. The native worker uses ID order.
pub(crate) fn route_with(
    logits: &[f32],
    bias: &[f32],
    k: usize,
    scale: f32,
    ranking: Ranking,
    ggml_exp: Option<fn(f32) -> f32>,
) -> Result<Vec<(u32, f32)>, String> {
    if logits.len() != bias.len()
        || logits.len() > u32::MAX as usize
        || k == 0
        || k > logits.len()
        || !scale.is_finite()
        || scale <= 0.
    {
        return Err("invalid router shape or scale".into());
    }
    let mut p = Vec::with_capacity(logits.len());
    let mut keys = Vec::with_capacity(logits.len());
    for (&z, &b) in logits.iter().zip(bias) {
        if !z.is_finite() || !b.is_finite() {
            return Err("nonfinite gate input".into());
        }
        let prob = match ggml_exp {
            Some(exp) => 1.0 / (1.0 + exp(-z)),
            None => (1.0 / (1.0 + (-f64::from(z)).exp())) as f32,
        };
        p.push(prob);
        let raw = match ranking {
            Ranking::ProbabilityBias => prob,
            Ranking::LogitBias => z,
        };
        if !(raw + b).is_finite() {
            return Err("nonfinite ranking score".into());
        }
        keys.push(key(raw + b));
    }
    let mut ids: Vec<_> = (0..logits.len() as u32).collect();
    ids.select_nth_unstable_by_key(k - 1, |&id| (std::cmp::Reverse(keys[id as usize]), id));
    ids.truncate(k);
    ids.sort_unstable();
    if ggml_exp.is_some() {
        let original = ids.clone();
        ids.sort_unstable_by_key(|&id| (std::cmp::Reverse(keys[id as usize]), id));
        if !exact_ranked(&keys, &original, &ids, k as u32) {
            return Err("invalid ranked selection".into());
        }
    } else if !exact_set(&keys, &ids, k as u32) {
        return Err("invalid selection".into());
    }
    let sum = ids
        .iter()
        .map(|&i| f64::from(p[i as usize]))
        .sum::<f64>()
        .max(1.0 / 16384.0);
    Ok(ids
        .into_iter()
        .map(|i| {
            (
                i,
                if ggml_exp.is_some() {
                    (p[i as usize] / sum as f32) * scale
                } else {
                    (f64::from(p[i as usize]) / sum * f64::from(scale)) as f32
                },
            )
        })
        .collect())
}

pub fn check_profiles() {
    for ranking in [Ranking::LogitBias, Ranking::ProbabilityBias] {
        let z = [0., 2., 2., 1.];
        let got = route_with(&z, &[0.; 4], 4, 1., ranking, Some(f32::exp)).unwrap();
        assert_eq!(got.iter().map(|p| p.0).collect::<Vec<_>>(), [1, 2, 3, 0]);
    }
    let bias = [0., 0.5];
    let z = [2., 1.];
    assert_eq!(
        route(&z, &bias, 1, 1., Ranking::ProbabilityBias).unwrap(),
        [(1, 1.)]
    );
    assert_eq!(
        route(&z, &bias, 1, 1., Ranking::LogitBias).unwrap(),
        [(0, 1.)]
    );
    assert_eq!(
        route(&[0., 0.], &[0., 1.], 2, 3., Ranking::LogitBias).unwrap(),
        [(0, 1.5), (1, 1.5)]
    );
    assert_eq!(
        route(&[-1000.; 512], &[0.; 512], 10, 1., Ranking::ProbabilityBias).unwrap(),
        (0..10).map(|i| (i, 0.)).collect::<Vec<_>>()
    );
}

// Compare the score-ordered JS fixture by ID. Its normalization rounds at
// different points, so report error independently of exact set agreement.
pub fn compare_flash() {
    let mut count = 0;
    let mut worst = 0f32;
    let mut changed = 0;
    for line in std::io::stdin().lines() {
        let row = line.unwrap();
        let mut fields = row.split_whitespace();
        let mut expected: Vec<_> = (0..10)
            .map(|_| {
                let id = fields.next().unwrap().parse::<u32>().unwrap();
                let weight = fields.next().unwrap().parse::<f32>().unwrap();
                assert!(weight.is_finite());
                (id, weight)
            })
            .collect();
        assert!(fields.next().is_none());
        expected.sort_by_key(|x| x.0);
        let bias: Vec<_> = (0..512).map(|i| ((i % 7) - 3) as f32 / 64.).collect();
        let logits: Vec<_> = (0..512)
            .map(|i| (((i * 17 + count * 29) % 101) - 50) as f32 / 16.)
            .collect();
        let got = route(&logits, &bias, 10, 3.16, Ranking::LogitBias).unwrap();
        for ((id, w), (ref_id, ref_w)) in got.into_iter().zip(expected) {
            assert_eq!(id, ref_id);
            changed += usize::from(w.to_bits() != ref_w.to_bits());
            worst = worst.max((w - ref_w).abs());
        }
        count += 1;
    }
    assert_eq!(count, 16);
    assert!(worst <= 1e-6);
    println!(
        "Flash: 160/160 selected IDs match, {changed} weights differ in bits, max abs {worst:e}."
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_and_malformed_rankings() {
        check_profiles();
        let scores = [1, 3, 3, 4];
        let original = [1, 2, 3];
        let ranked = [3, 1, 2];
        assert!(exact_ranked(&scores, &original, &ranked, 3));
        for ids in [
            [3, 2, 1],
            [1, 3, 2],
            [3, 1, 1],
            [3, 1, 0],
            [4, 1, 2],
            [3, 1, u32::MAX],
        ] {
            assert!(!exact_ranked(&scores, &original, &ids, 3));
        }
        for ids in [[1, 2, u32::MAX], [2, 1, 3], [0, 1, 2]] {
            assert!(!exact_ranked(&scores, &ids, &ranked, 3));
        }
        assert!(!exact_ranked(&scores, &original, &ranked[..2], 3));
        assert!(!exact_ranked(&scores, &[], &[], 0));
    }

    #[test]
    fn exhaustive_four_expert_rankings() {
        for row in 0..3u32.pow(4) {
            let scores: [u32; 4] = std::array::from_fn(|i| row / 3u32.pow(i as u32) % 3);
            let mut expected = [0, 1, 2, 3];
            expected.sort_by_key(|&id| std::cmp::Reverse(scores[id as usize]));
            for k in 1..=4 {
                let top = &expected[..k];
                let mut original = top.to_vec();
                original.sort_unstable();
                for code in 0..4u32.pow(k as u32) {
                    let ids: [u32; 4] = std::array::from_fn(|i| (code >> (2 * i)) & 3);
                    assert_eq!(
                        exact_ranked(&scores, &original, &ids[..k], k as u32),
                        &ids[..k] == top
                    );
                }
            }
        }
    }
}
