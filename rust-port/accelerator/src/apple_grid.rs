//! Geometry of one `matrix_project` launch on Apple GPUs. It is kept apart
//! from the driver so that its tests run on every system.
use super::WORDS;

/// Jobs of one launch. The same limits as `matrix_bounds::matrix_grid`.
const DENSE: u32 = 4096;
const ROUTED: u32 = 40960;
const EXPERTS: u32 = 512;

/// Whether `groups` is a grid that the graph makes for these parameters.
/// Routed products have a record for every job, or from 17 rows on only as
/// many as `matrix_bounds::grouped_limit` allows.
pub(super) fn valid(p: &[u32; WORDS], columns: u32, groups: u32) -> bool {
    let jobs = p[13];
    // Also the two kinds of int8 with one scale for 128 columns.
    if !matches!(p[7], 8 | 39 | 40 | 41)
        || p[4] == 0
        || !p[4].is_multiple_of(32)
        || p[5] == 0
        || p[6] < p[5]
        || p[10] >= p[11]
        || jobs == 0
    {
        return false;
    }
    let is = |batches: u32| p[5].div_ceil(columns).checked_mul(batches) == Some(groups);
    match p[8] {
        0 => jobs <= DENSE && is(jobs.div_ceil(8)),
        1 | 2 => {
            jobs <= ROUTED
                && jobs.is_multiple_of(10)
                && (is(jobs) || is(jobs.min((jobs + 7 * EXPERTS) / 8)))
        }
        _ => false,
    }
}

#[test]
fn launches_of_every_batch_size_are_accepted() {
    let params = |n: u32, mode: u32, jobs: u32| {
        let mut p = [0; WORDS];
        (p[4], p[5], p[6], p[7], p[8]) = (2048, n, n, 39, mode);
        (p[11], p[13]) = (512, jobs);
        p
    };
    for (kind, ok) in [
        (8, true),
        (39, true),
        (40, true),
        (41, true),
        (30, false),
        (42, false),
    ] {
        let mut p = params(64, 0, 8);
        p[7] = kind;
        assert_eq!(valid(&p, 64, 1), ok, "{kind}");
    }
    for rows in [1, 7, 8, 16, 17, 64, 160, 161, 256, 512, 1024, 2048, 4096] {
        let dense = params(8192, 0, rows);
        assert!(valid(&dense, 64, 128 * rows.div_ceil(8)), "{rows}");
        assert!(!valid(&dense, 64, 128 * rows.div_ceil(8) + 1));
        for mode in [1, 2] {
            let p = params(2048, mode, rows * 10);
            let few = (rows * 10).min((rows * 10 + 3584) / 8);
            assert!(valid(&p, 64, 32 * if rows > 16 { few } else { rows * 10 }));
            assert!(!valid(&p, 64, 32 * few - 1));
        }
    }
    assert!(!valid(&params(64, 0, 4097), 64, 513));
    assert!(!valid(&params(64, 1, 40970), 64, 5569));
    assert!(!valid(&params(64, 1, 15), 64, 15));
    assert!(!valid(&params(64, 3, 10), 64, 10));
    assert!(!valid(&params(64, 0, 0), 64, 0));
}
