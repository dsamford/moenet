//! Two independent launch chains of a routed block on one queue.
//!
//! Between its first residual read and its last residual write, a block has
//! two chains that share no memory: the mixer with the dense feed-forward
//! part, and the routed experts. Each chain keeps its own order. Launches
//! from different chains may run at the same time.

/// One recorded launch. Nothing has reached the device yet.
pub(crate) struct Call {
    pub name: Box<str>,
    pub groups: u32,
    pub threads: u32,
    pub arena: u32,
    pub weights: u32,
    pub params: [u32; 32],
}

/// Rough running time in tenths of a microsecond, measured on one R9700. It
/// only chooses which launches meet. A wrong value costs time, never a result.
fn cost(name: &str, groups: u32, k: u32) -> u64 {
    let (g, k) = (u64::from(groups), u64::from(k));
    match name {
        "matrix_project" | "amd_dense" | "amd_dense_joined" | "amd_dense_ahead"
        | "amd_joined_ahead" | "amd_expert_ahead" | "amd_expert_pack" => 20 + k / 10 + g * k / 2300,
        "amd_dense_fold" | "amd_expert_fold" => 20 + k / 10 + g * k / 2300,
        "amd_dense_wide" | "amd_joined_wide" => 20 + k / 10 + g * k / 270,
        // An estimate from the memory it reads, not measured.
        "amd_expert_many" => 20 + k / 10 + g * k / 800,
        "amd_router_wide" => 200 + g * 7 / 2,
        "amd_router_project" | "float_project" => 170 + g / 3,
        "amd_route" => 90,
        // Estimates, not measured.
        "amd_gate_near" => 100 + g * 2,
        "amd_gate_pick" => 150 + g / 8,
        "amd_float_rows" => 150 + g / 3,
        "amd_float_wide" => 150 + g * 3,
        "resid_read" | "resid_write" | "resid_pair" | "resid_ffn" | "resid_ffn_pack"
        | "half_write_read" | "resid_peek" => 90,
        _ => 30 + g / 20,
    }
}

/// The same with the launches whose time grows with the rows, measured on one
/// R9700 at 1,024 and 2,048 rows.
fn wide_cost(c: &Call) -> u64 {
    let (g, p) = (u64::from(c.groups), c.params.map(u64::from));
    match &*c.name {
        "amd_rnn_scan" => 30 + p[11] * p[10] * 2 / 5,
        "amd_rnn_update" => 30 + p[11] * p[10] / 2,
        "rnn_conv" => 30 + g / 14,
        "rnn_prepare" => 30 + g / 6,
        "rnn_norm" => 30 + g / 9,
        "amd_attn_find" => 30 + g / 3,
        "amd_attn_pick" => 30 + g * 5 / 2,
        "amd_attn_score" => 30 + g / 6,
        "amd_attn_value" => 30 + g * 12,
        "amd_attn_online" | "amd_attn_half" => 30 + g * 45,
        "attn_softmax" => 30 + g / 4,
        "resid_read" => 90.max(g * 3 / 2),
        "resid_write" => 90.max(g * 2),
        "layernorm" => 30 + g * p[4] / 4600,
        "combine" => 30 + g * 3 / 4,
        "group_prefix" => 30 + p[13] / 20,
        "group_histogram" => 30 + g / 2,
        _ => cost(&c.name, c.groups, c.params[4]),
    }
}

/// One step starts after everything before it has finished. It holds the
/// index of a launch of the first chain, of the second, or of both.
pub(crate) type Step = (Option<usize>, Option<usize>);

/// The order with the smallest expected time. Every launch appears once, and
/// both chains stay in order.
///
/// `share` is the part, in quarters, of the shorter launch that two at once
/// take longer than the other alone. Large products read memory all the time:
/// 0.7 to 0.95 of it measured on one R9700 at 1 to 16 rows.
pub(crate) fn plan(a: &[u64], b: &[u64], share: u64) -> Vec<Step> {
    let width = b.len() + 1;
    let mut best = vec![0u64; (a.len() + 1) * width];
    let at = |i: usize, j: usize| i * width + j;
    let pick = |best: &[u64], i: usize, j: usize| {
        let mut out = (u64::MAX, (None, None));
        if i < a.len() && j < b.len() {
            // Both use the same memory, so the shorter one is not free.
            let both = a[i].max(b[j]) + a[i].min(b[j]) * share / 4;
            out = (best[at(i + 1, j + 1)] + both, (Some(i), Some(j)));
        }
        if i < a.len() && best[at(i + 1, j)] + a[i] < out.0 {
            out = (best[at(i + 1, j)] + a[i], (Some(i), None));
        }
        if j < b.len() && best[at(i, j + 1)] + b[j] < out.0 {
            out = (best[at(i, j + 1)] + b[j], (None, Some(j)));
        }
        out
    };
    for i in (0..=a.len()).rev() {
        for j in (0..=b.len()).rev() {
            if (i, j) != (a.len(), b.len()) {
                best[at(i, j)] = pick(&best, i, j).0;
            }
        }
    }
    let (mut i, mut j) = (0, 0);
    let mut steps = Vec::with_capacity(a.len() + b.len());
    while (i, j) != (a.len(), b.len()) {
        let step = pick(&best, i, j).1;
        i += usize::from(step.0.is_some());
        j += usize::from(step.1.is_some());
        steps.push(step);
    }
    steps
}

pub(crate) fn costs(calls: &[Call], wide: bool) -> Vec<u64> {
    let one = |c: &Call| match wide {
        true => wide_cost(c),
        false => cost(&c.name, c.groups, c.params[4]),
    };
    calls.iter().map(one).collect()
}

#[cfg(test)]
mod tests {
    use super::{costs, plan, Call};

    #[test]
    fn wide_batches_know_their_long_launches() {
        let call = |name: &str, groups, k, rows, heads| {
            let mut params = [0; 32];
            (params[4], params[10], params[11]) = (k, heads, rows);
            Call {
                name: name.into(),
                groups,
                threads: 256,
                arena: 0,
                weights: 0,
                params,
            }
        };
        // A recurrent mixer and the two expert products of 2,048 rows.
        let mixer = [
            call("amd_dense_wide", 2320, 3072, 0, 0),
            call("amd_rnn_scan", 24, 0, 2048, 24),
        ];
        let experts = [
            call("amd_expert_many", 26624, 768, 0, 0),
            call("amd_expert_many", 4992, 4096, 0, 0),
        ];
        let steps = |wide| plan(&costs(&mixer, wide), &costs(&experts, wide), 1);
        assert_eq!(steps(true), [(Some(0), Some(0)), (Some(1), Some(1))]);
        assert_ne!(steps(false), steps(true));
    }

    #[test]
    fn every_launch_runs_once_and_in_its_order() {
        let mut seed = 7u64;
        let mut next = |n: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        for _ in 0..500 {
            let a = (0..next(14)).map(|_| next(900)).collect::<Vec<_>>();
            let b = (0..next(14)).map(|_| next(900)).collect::<Vec<_>>();
            let steps = plan(&a, &b, 1);
            let of = |v: Vec<usize>, n: usize| assert_eq!(v, (0..n).collect::<Vec<_>>());
            of(steps.iter().filter_map(|s| s.0).collect(), a.len());
            of(steps.iter().filter_map(|s| s.1).collect(), b.len());
            assert!(steps.iter().all(|s| *s != (None, None)));
        }
    }

    #[test]
    fn long_launches_meet() {
        assert_eq!(
            plan(&[1000, 30, 300], &[200, 90, 900, 300], 1),
            [
                (None, Some(0)),
                (None, Some(1)),
                (Some(0), Some(2)),
                (Some(1), None),
                (Some(2), Some(3)),
            ]
        );
    }
}
