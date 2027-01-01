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
        | "resid_peek" => 90,
        _ => 30 + g / 20,
    }
}

/// One step starts after everything before it has finished. It holds the
/// index of a launch of the first chain, of the second, or of both.
pub(crate) type Step = (Option<usize>, Option<usize>);

/// The order with the smallest expected time. Every launch appears once, and
/// both chains stay in order.
pub(crate) fn plan(a: &[u64], b: &[u64]) -> Vec<Step> {
    let width = b.len() + 1;
    let mut best = vec![0u64; (a.len() + 1) * width];
    let at = |i: usize, j: usize| i * width + j;
    let pick = |best: &[u64], i: usize, j: usize| {
        let mut out = (u64::MAX, (None, None));
        if i < a.len() && j < b.len() {
            // Both use the same memory, so the shorter one is not free.
            let both = a[i].max(b[j]) + a[i].min(b[j]) / 4;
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

pub(crate) fn costs(calls: &[Call]) -> Vec<u64> {
    calls
        .iter()
        .map(|c| cost(&c.name, c.groups, c.params[4]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::plan;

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
            let steps = plan(&a, &b);
            let of = |v: Vec<usize>, n: usize| assert_eq!(v, (0..n).collect::<Vec<_>>());
            of(steps.iter().filter_map(|s| s.0).collect(), a.len());
            of(steps.iter().filter_map(|s| s.1).collect(), b.len());
            assert!(steps.iter().all(|s| *s != (None, None)));
        }
    }

    #[test]
    fn long_launches_meet() {
        assert_eq!(
            plan(&[1000, 30, 300], &[200, 90, 900, 300]),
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
