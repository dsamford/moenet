//! Choice between the CUDA kernels that take several heads, state rows or
//! positions per warp and the one-vector kernels they replace. Both write the
//! same bits. Unset, SM89 takes them, except attention and packing of a single
//! row, where they were slower. `MOENET_CUDA_KERNELS` is `all`, `off` or a
//! comma-separated subset for every card, read once per process.
use std::sync::OnceLock;

pub(crate) const ATTENTION: u8 = 1;
pub(crate) const RECURRENT: u8 = 2;
pub(crate) const DENSE: u8 = 4;
pub(crate) const ROUTER: u8 = 8;
pub(crate) const PACK: u8 = 16;
const ALL: u8 = ATTENTION | RECURRENT | DENSE | ROUTER | PACK;
const NAMES: [(&str, u8); 5] = [
    ("attention", ATTENTION),
    ("recurrent", RECURRENT),
    ("dense", DENSE),
    ("router", ROUTER),
    ("pack", PACK),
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
            let Some(value) = crate::selection::explicit("MOENET_CUDA_KERNELS")? else {
                return Ok(if crate::selection::baseline()? {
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
    capability == (8, 9) && (rows > 1 || bit & (ATTENTION | PACK) == 0)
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
            assert!(measured(bit, 4, (8, 9)));
            assert!(!measured(bit, 4, (12, 0)));
        }
        assert!(!measured(ATTENTION, 1, (8, 9)));
        assert!(!measured(PACK, 1, (8, 9)));
        assert!(measured(RECURRENT, 1, (8, 9)));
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
