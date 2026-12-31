//! Select the module before creating the context. CUDA JIT compiles the
//! complete module, so unused MMA entries also exclude pre-Ampere devices.
use super::Result;
use std::borrow::Cow;
use std::ffi::{CStr, CString};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Image {
    Direct,
    Grouped,
}

impl Image {
    pub(super) fn select((major, minor): (i32, i32)) -> Result<Self> {
        match (major, minor) {
            (6, 1 | 2) | (7, 0 | 2 | 5) => Ok(Self::Direct),
            (8.., 0..) => Ok(Self::Grouped),
            _ => Err(format!(
                "unsupported CUDA SM{major}{minor}, native DP4A requires SM61+"
            )),
        }
    }

    pub(super) fn experts(self) -> Result<Cow<'static, CStr>> {
        match self {
            Self::Direct => direct(concat!(
                include_str!("expert.ptx"),
                "\n",
                include_str!("linear.ptx")
            )),
            Self::Grouped => embedded(concat!(
                include_str!("expert.ptx"),
                "\n",
                include_str!("linear.ptx"),
                "\n",
                include_str!("retile.ptx"),
                "\n",
                include_str!("group_mma.ptx"),
                "\n",
                include_str!("group_ggml.ptx"),
                "\n",
                include_str!("group_half.ptx"),
                "\0"
            )),
        }
    }

    #[cfg(test)]
    pub(super) fn probes(self) -> Result<Cow<'static, CStr>> {
        match self {
            Self::Direct => direct(include_str!("precision.ptx")),
            Self::Grouped => embedded(concat!(include_str!("precision.ptx"), "\0")),
        }
    }
}

fn embedded(image: &'static str) -> Result<Cow<'static, CStr>> {
    CStr::from_bytes_with_nul(image.as_bytes())
        .map(Cow::Borrowed)
        .map_err(|_| "invalid embedded CUDA image".into())
}

// The direct kernels share one PTX source for all generations. Retarget
// only the header of the embedded direct-only module, once at open.
fn direct(source: &'static str) -> Result<Cow<'static, CStr>> {
    let (version, body) = source
        .split_once(".target sm_80")
        .ok_or("invalid CUDA target")?;
    CString::new(format!("{version}.target sm_61{body}"))
        .map(Cow::Owned)
        .map_err(|_| "invalid direct CUDA image".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capability_selects_the_module_before_jit() {
        for cc in [(5, 2), (6, 0), (-1, 0), (8, -1)] {
            assert!(Image::select(cc).is_err());
        }
        for cc in [(6, 1), (6, 2), (7, 0), (7, 2), (7, 5)] {
            assert_eq!(Image::select(cc), Ok(Image::Direct));
        }
        for cc in [(8, 0), (8, 9), (9, 0), (12, 0)] {
            assert_eq!(Image::select(cc), Ok(Image::Grouped));
        }
    }

    #[test]
    fn direct_module_never_includes_grouped_instructions_or_symbols() {
        let image = Image::Direct.experts().unwrap();
        let src = image.to_str().unwrap();
        assert!(src.contains(".target sm_61"));
        assert_eq!(src.matches("dp4a.s32.s32").count(), 2);
        for entry in [
            "mx_project",
            "mx_activate",
            "mx_pack",
            "q8_project",
            "half_project",
        ] {
            assert!(src.contains(&format!(".entry {entry}(")));
        }
        for needle in ["sm_80", "mma.sync", ".entry group_", ".entry retile"] {
            assert!(!src.contains(needle));
        }
        let probe = Image::Direct.probes().unwrap();
        assert!(probe.to_str().unwrap().contains(".target sm_61"));
        let image = Image::Grouped.experts().unwrap();
        let src = image.to_str().unwrap();
        assert!(src.contains(".target sm_80") && src.contains("mma.sync"));
    }
}
