//! One switch over the kernel choice of every backend.
//!
//! Without any variable a device runs the fastest kernels that wrote the
//! same bits as the earlier ones and were faster on a card of its kind.
//! Cards without such a measurement keep the earlier kernels.
//! `MOENET_KERNELS=baseline` selects the earlier kernels everywhere. The
//! variable of one backend still picks single kernels for a comparison.
use std::sync::OnceLock;

/// gfx1201, all measured on R9700s. `wide` starts above 64 rows, `ahead`
/// ends at 16. `online` and `precise` write other last bits. `short`, `pack`
/// and `turn` have no proven gain.
#[allow(dead_code)]
pub(crate) const GFX1201: &str = "all,joined,beside,wide,ahead,many,near,scan,times,gate";

/// The same plus the attention that passed the paired 840 questions. Only
/// for the sessions that `r9700::scored_session` names.
#[allow(dead_code)]
pub(crate) const GFX1201_SCORED: &str =
    "all,joined,beside,wide,ahead,many,near,scan,times,gate,online,precise";

fn parse(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("auto") => Ok(false),
        Some("baseline") => Ok(true),
        _ => Err("MOENET_KERNELS must be auto or baseline".into()),
    }
}

/// Whether this process keeps the earlier kernels. Read once.
pub(crate) fn baseline() -> Result<bool, String> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            let value = std::env::var_os("MOENET_KERNELS");
            let value = value
                .as_ref()
                .map(|v| v.to_str().ok_or("invalid MOENET_KERNELS"))
                .transpose()?;
            let baseline = parse(value)?;
            if baseline {
                eprintln!("kernels,baseline");
            }
            Ok(baseline)
        })
        .clone()
}

/// The variable of one backend, or None for the automatic choice. Both at
/// once would leave open which one counts.
pub(crate) fn explicit(name: &str) -> Result<Option<String>, String> {
    let Some(value) = std::env::var_os(name) else {
        return Ok(None);
    };
    let value = value.to_str().ok_or_else(|| format!("invalid {name}"))?;
    if value == "auto" {
        return Ok(None);
    }
    if baseline()? {
        return Err(format!("MOENET_KERNELS=baseline excludes {name}"));
    }
    Ok(Some(value.into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_two_values() {
        assert_eq!(parse(None), Ok(false));
        assert_eq!(parse(Some("auto")), Ok(false));
        assert_eq!(parse(Some("baseline")), Ok(true));
        for v in ["", "off", "all", "Baseline"] {
            assert!(parse(Some(v)).is_err());
        }
    }
}
