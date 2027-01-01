//! Choice between the CUDA kernels that take several heads, state rows or
//! positions per warp and the one-vector kernels they replace. Both write the
//! same bits. `MOENET_CUDA_KERNELS` is read once per process: `all` when unset,
//! `off`, or a comma-separated subset for comparisons.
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

static SELECTED: OnceLock<Result<u8, String>> = OnceLock::new();

pub(super) fn initialize() -> Result<(), String> {
    SELECTED
        .get_or_init(|| {
            let value = std::env::var_os("MOENET_CUDA_KERNELS").unwrap_or_else(|| "all".into());
            let flags = value
                .to_str()
                .and_then(parse)
                .ok_or("invalid MOENET_CUDA_KERNELS")?;
            eprintln!("cuda_kernels,{}", value.to_string_lossy());
            Ok(flags)
        })
        .clone()
        .map(|_| ())
}

pub(crate) fn selected(bit: u8) -> bool {
    matches!(SELECTED.get(), Some(Ok(flags)) if flags & bit != 0)
}

/// Groups of a sixteen-row dense launch, or None for the eight-row kernel.
/// The wider tile is faster only once its groups fill the card: on 128
/// multiprocessors it lost below two groups each, and up to 16 rows at any
/// number of groups.
pub(crate) fn sixteen(tiles: u32, rows: u32) -> Option<u32> {
    let groups = tiles * rows.div_ceil(16);
    (selected(DENSE) && rows > 16 && groups >= 256).then_some(groups)
}

#[cfg(test)]
mod tests {
    use super::*;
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
