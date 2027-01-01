//! Choice between the CUDA kernels that take several heads, state rows or
//! positions per warp and the one-vector kernels they replace. Both write the
//! same bits. Unset, SM89 takes each of them from the row count on at which it
//! was faster. `MOENET_CUDA_KERNELS` is `all`, `off` or a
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

/// The measured choice. The RTX 4090 is the only card timed so far.
fn measured(bit: u8, rows: u32, capability: (i32, i32)) -> bool {
    // First row count at which the kernel was faster in the traces.
    let from = match bit {
        PACK | INDEX => 1,
        ATTENTION | RECURRENT => 4,
        DENSE => 17,
        ROUTER => 32,
        _ => return false,
    };
    capability == (8, 9) && rows >= from
}

pub(crate) fn selected(bit: u8, rows: u32, capability: (i32, i32)) -> bool {
    match SELECTED.get() {
        Some(Ok(Some(flags))) => flags & bit != 0,
        Some(Ok(None)) => measured(bit, rows, capability),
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn automatic_choice_is_the_measured_one() {
        for (_, bit) in NAMES {
            assert!(measured(bit, 32, (8, 9)));
            assert!(!measured(bit, 32, (12, 0)));
        }
        let at = |rows| {
            NAMES
                .iter()
                .filter(|(_, bit)| measured(*bit, rows, (8, 9)))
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
