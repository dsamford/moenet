//! Per-process A/B selection. An unset profile leaves the qualified path intact.
//! Only gfx1201 code objects export these additional entry points.
#[path = "../../amd_vocab_bounds.rs"]
pub(crate) mod vocab_bounds;

pub(crate) const MATRIX: u16 = 1;
pub(crate) const ATTENTION: u16 = 2;
pub(crate) const INDEX: u16 = 4;
pub(crate) const RECURRENT: u16 = 8;
pub(crate) const ROUTER: u16 = 16;
pub(crate) const DENSE: u16 = 32;
pub(crate) const VOCAB: u16 = 64;
pub(crate) const REUSE: u16 = 128;
pub(crate) const EXPERTS: u16 = 256;
// Experimental output head. Keep existing A/B profiles stable during qualification.
pub(crate) const SHORT: u16 = 512;
// One packed matrix for the six products of a recurrent mixer. Same bits, opt-in until qualified.
pub(crate) const JOINED: u16 = 1024;
// Load eight K32 blocks at a time in batches of up to 16 rows. Same bits, opt-in until qualified.
pub(crate) const AHEAD: u16 = 2048;
const ALL: u16 = EXPERTS | MATRIX | ATTENTION | INDEX | RECURRENT | ROUTER | DENSE | VOCAB | REUSE;

#[cfg(any(feature = "hip", test))]
fn parse(value: &str) -> Option<u16> {
    match value {
        "off" => Some(0),
        "all" => Some(ALL),
        "all,short" => Some(ALL | SHORT),
        "all,joined" => Some(ALL | JOINED),
        "all,short,joined" => Some(ALL | SHORT | JOINED),
        "all,ahead" => Some(ALL | AHEAD),
        "all,joined,ahead" => Some(ALL | JOINED | AHEAD),
        "all,short,joined,ahead" => Some(ALL | SHORT | JOINED | AHEAD),
        _ => value
            .split(',')
            .try_fold(0, |flags, item| {
                let bit = match item {
                    "experts" => EXPERTS,
                    "matrix" => MATRIX,
                    "attention" => ATTENTION,
                    "index" => INDEX,
                    "recurrent" => RECURRENT,
                    "router" => ROUTER,
                    "dense" => DENSE,
                    "vocab" => VOCAB,
                    "reuse" => REUSE,
                    "short" => SHORT,
                    "joined" => JOINED,
                    "ahead" => AHEAD,
                    _ => return None,
                };
                (flags & bit == 0).then_some(flags | bit)
            })
            .filter(|bits| bits & REUSE == 0 || bits & (DENSE | VOCAB) != 0)
            .filter(|bits| bits & SHORT == 0 || bits & VOCAB != 0)
            .filter(|bits| bits & JOINED == 0 || bits & DENSE != 0)
            .filter(|bits| bits & AHEAD == 0 || bits & (DENSE | EXPERTS) != 0),
    }
}

#[cfg(feature = "hip")]
static PROFILE: std::sync::OnceLock<Result<u16, String>> = std::sync::OnceLock::new();

#[cfg(feature = "hip")]
pub(super) fn initialize() -> Result<(), String> {
    PROFILE
        .get_or_init(|| {
            let value = std::env::var_os("MOENET_GFX1201").unwrap_or_else(|| "off".into());
            let flags = value
                .to_str()
                .and_then(parse)
                .ok_or("invalid MOENET_GFX1201 profile")?;
            if flags != 0 {
                eprintln!("rust_gfx1201,{}", value.to_string_lossy());
            }
            Ok(flags)
        })
        .clone()
        .map(|_| ())
}

impl super::Gpu {
    #[inline]
    pub(crate) fn gfx1201(&self, bit: u16) -> bool {
        #[cfg(feature = "hip")]
        if let Some(Ok(flags)) = PROFILE.get() {
            return flags & bit != 0
                && matches!(self, Self::Other(d) if d.architecture() == Some("gfx1201"));
        }
        let _ = (bit, ALL);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_head_grid_and_tail_writers() {
        vocab_bounds::check();
    }

    #[test]
    fn profile_is_explicit_and_composable() {
        assert_eq!(parse("all"), Some(ALL));
        assert_eq!(parse("off"), Some(0));
        assert_eq!(parse("index,router"), Some(INDEX | ROUTER));
        assert_eq!(parse("vocab,short"), Some(VOCAB | SHORT));
        assert_eq!(parse("all,short"), Some(ALL | SHORT));
        assert_eq!(parse("all,joined"), Some(ALL | JOINED));
        assert_eq!(parse("all,short,joined"), Some(ALL | SHORT | JOINED));
        assert_eq!(parse("dense,joined"), Some(DENSE | JOINED));
        assert_eq!(parse("all,ahead"), Some(ALL | AHEAD));
        assert_eq!(parse("all,joined,ahead"), Some(ALL | JOINED | AHEAD));
        assert_eq!(parse("experts,ahead"), Some(EXPERTS | AHEAD));
        assert_eq!(parse("router,ahead"), None);
        assert_eq!(ALL & (SHORT | JOINED | AHEAD), 0);
        for invalid in [
            "",
            "all,index",
            "matrix,",
            "matrix,matrix",
            "indexer",
            "off,router",
            "reuse",
            "short",
            "dense,short",
            "joined",
            "vocab,joined",
            "vocab,short,short",
        ] {
            assert_eq!(parse(invalid), None);
        }
    }
}
