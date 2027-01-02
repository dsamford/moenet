//! Choice between the CUDA kernels that take several heads, state rows or
//! positions per warp and the one-vector kernels they replace. Both write the
//! same bits. Unset, SM89 takes each of them from the row count on at which it
//! was faster. GPUs before SM80 do the same without a measurement: they have
//! less memory bandwidth, and these kernels read less. `MOENET_CUDA_KERNELS` is `all`, `off` or a
//! comma-separated subset for every card, read once per process.
use std::sync::OnceLock;

// Its own copy, because the peer test builds this file without the driver.
#[allow(clippy::duplicate_mod)]
#[path = "../selection.rs"]
pub(super) mod selection;

pub(crate) const ATTENTION: u8 = 1;
pub(crate) const RECURRENT: u8 = 2;
pub(crate) const DENSE: u8 = 4;
pub(crate) const ROUTER: u8 = 8;
pub(crate) const PACK: u8 = 16;
pub(crate) const INDEX: u8 = 32;
const ALL: u8 = ATTENTION | RECURRENT | DENSE | ROUTER | PACK | INDEX;
const NAMES: [(&str, u8); 6] = [
    ("attention", ATTENTION),
    ("recurrent", RECURRENT),
    ("dense", DENSE),
    ("router", ROUTER),
    ("pack", PACK),
    ("index", INDEX),
];

fn parse(value: &str) -> Option<u8> {
    match value {
        "all" => Some(ALL),
        "off" => Some(0),
        _ => value.split(',').try_fold(0, |flags, item| {
            let bit = NAMES.iter().find(|(name, _)| *name == item)?.1;
            (flags & bit == 0).then_some(flags | bit)
        }),
    }
}

static SELECTED: OnceLock<Result<Option<u8>, String>> = OnceLock::new();

pub(super) fn initialize() -> Result<(), String> {
    SELECTED
        .get_or_init(|| {
            let Some(value) = selection::explicit("MOENET_CUDA_KERNELS")? else {
                return Ok(if selection::baseline()? {
                    Some(0)
                } else {
                    None
                });
            };
            let flags = parse(&value).ok_or("invalid MOENET_CUDA_KERNELS")?;
            eprintln!("cuda_kernels,{value}");
            Ok(Some(flags))
        })
        .clone()
        .map(|_| ())
}

/// The automatic choice. The RTX 4090 is the only card timed so far.
fn automatic(bit: u8, rows: u32, capability: (i32, i32)) -> bool {
    // First row count at which the kernel was faster in the traces.
    let from = match bit {
        PACK | INDEX => 1,
        ATTENTION | RECURRENT => 4,
        DENSE => 17,
        ROUTER => 32,
        _ => return false,
    };
    (capability == (8, 9) || capability.0 < 8) && rows >= from
}

pub(crate) fn selected(bit: u8, rows: u32, capability: (i32, i32)) -> bool {
    match SELECTED.get() {
        Some(Ok(Some(flags))) => flags & bit != 0,
        Some(Ok(None)) => automatic(bit, rows, capability),
        _ => false,
    }
}

/// Groups of a sixteen-row dense launch, or None for the eight-row kernel.
/// The wider tile is faster only once its groups fill the card: on 128
/// multiprocessors it lost below two groups each and won from there on.
/// The caller has checked `selected(DENSE, ..)`.
pub(crate) fn sixteen(tiles: u32, rows: u32) -> Option<u32> {
    let groups = tiles * rows.div_ceil(16);
    (groups >= 256).then_some(groups)
}

/// Same parameter layout as the validated sixteen-row paths. A large
/// block has two warps and processes twice the rows, still 64 columns.
pub(super) fn large(
    name: &str,
    groups: [u32; 3],
    threads: u32,
    p: &[u32; 32],
) -> Option<(&'static str, [u32; 3], u32)> {
    if groups[1..] != [1, 1] || threads != 128 || p[7] != 8 {
        return None;
    }
    let (kernel, rows, tiles) = match name {
        "matrix_project_sixteen"
            if p[8] == 0 && p[10] == 0 && p[11] == 1 && p[5].is_multiple_of(8) =>
        {
            ("matrix_project_large", p[13], p[5].div_ceil(64))
        }
        "matrix_bundle_sixteen" => ("matrix_bundle_large", p[5], p[0]),
        _ => return None,
    };
    let grid = super::large_product_bounds::grid(rows, p[4], groups[0])?;
    (tiles.checked_mul(rows / 32)? == grid).then_some((kernel, [grid, 1, 1], 64))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn large_grids_keep_all_tiles_and_decline_other_layouts() {
        let mut p = [0; 32];
        let k = "matrix_project_sixteen";
        p[4..8].copy_from_slice(&[3072, 3072, 3072, 8]);
        p[11] = 1;
        p[13] = 512;
        let proj = |p: &[u32; 32]| large(k, [1536, 1, 1], 128, p);
        assert_eq!(proj(&p), Some(("matrix_project_large", [768, 1, 1], 64)));
        for (i, value) in [
            (4, 3072 + 32),
            (5, 3071),
            (7, 39),
            (7, 40),
            (8, 1),
            (10, 1),
            (11, 2),
            (13, 511),
            (13, 513),
            (13, 0),
        ] {
            let mut bad = p;
            bad[i] = value;
            assert!(proj(&bad).is_none());
        }
        assert!(large(k, [1535, 1, 1], 128, &p).is_none());
        assert!(large(k, [1536, 1, 1], 64, &p).is_none());
        assert!(large("matrix_project", [1536, 1, 1], 128, &p).is_none());
        p[0] = 80;
        p[4] = 5632;
        p[5] = 128;
        let bundle = |p: &[u32; 32]| large("matrix_bundle_sixteen", [640, 1, 1], 128, p);
        assert_eq!(bundle(&p), Some(("matrix_bundle_large", [320, 1, 1], 64)));
        p[0] = 79;
        assert!(bundle(&p).is_none());
        assert!(large("matrix_bundle_sixteen", [632, 1, 1], 128, &p).is_none());
    }

    #[test]
    fn large_owners_cover_each_channel_and_row_once() {
        let mut seen = [false; 64 * 32];
        for tid in 0..64 {
            for right in [0, 16] {
                for first in [0, 8, 16, 24] {
                    for reg in 0..4 {
                        let col = tid / 32 * 32 + right + tid % 32 / 4 + reg / 2 * 8;
                        let row = first + tid % 4 * 2 + reg % 2;
                        assert!(!std::mem::replace(&mut seen[row * 64 + col], true));
                    }
                }
            }
        }
        assert!(seen.into_iter().all(|x| x));
    }
    #[test]
    fn automatic_choice_is_the_measured_one() {
        for (_, bit) in NAMES {
            assert!(automatic(bit, 32, (8, 9)));
            assert!(automatic(bit, 32, (6, 1)));
            assert!(!automatic(bit, 32, (12, 0)));
        }
        let at = |rows| {
            NAMES
                .iter()
                .filter(|(_, bit)| automatic(*bit, rows, (8, 9)))
                .map(|(name, _)| *name)
                .collect::<Vec<_>>()
        };
        assert_eq!(at(1), ["pack", "index"]);
        assert_eq!(at(4), ["attention", "recurrent", "pack", "index"]);
        assert_eq!(at(16), at(4));
        assert_eq!(at(17), ["attention", "recurrent", "dense", "pack", "index"]);
    }
    #[test]
    fn selection_is_explicit() {
        assert_eq!(parse("all"), Some(ALL));
        assert_eq!(parse("off"), Some(0));
        for (name, bit) in NAMES {
            assert_eq!(parse(name), Some(bit));
            assert_eq!(parse(&format!("{name},{name}")), None);
        }
        for invalid in ["", "on", "all,attention", "attention,"] {
            assert_eq!(parse(invalid), None);
        }
    }
}
