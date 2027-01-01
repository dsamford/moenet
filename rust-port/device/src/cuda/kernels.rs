//! Choice between the CUDA kernels that take several heads, state rows or
//! positions per warp and the one-vector kernels they replace. Both write the
//! same bits. `MOENET_CUDA_KERNELS` is read once per process: `all` when unset,
//! `off`, or a comma-separated subset for comparisons.
use std::sync::OnceLock;

pub(crate) const ATTENTION: u8 = 1;
pub(crate) const RECURRENT: u8 = 2;
const ALL: u8 = ATTENTION | RECURRENT;
const NAMES: [(&str, u8); 2] = [("attention", ATTENTION), ("recurrent", RECURRENT)];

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
