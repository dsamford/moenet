//! Int8 products with packed dot instructions, for AMD GPUs without matrix
//! units. Weights are rearranged once at loading into tiles of 64 columns, and
//! up to eight rows share one read of them. Values, integer sums and the order
//! of the rounded sums are those of `quant_project`, so the bits are the same.
//!
//! The kernels need packed dot instructions and groups of 64 lanes, not a
//! certain card. `auto` uses them on gfx906 and only there. An explicit list in
//! `MOENET_DOT` applies to every AMD GPU without matrix units.
use moenet_reference::Result;

pub(crate) const DENSE: u8 = 1;
pub(crate) const EXPERTS: u8 = 2;
const ALL: u8 = DENSE | EXPERTS;
pub(crate) const THREADS: u32 = 64;
/// Rows that share a weight read.
const ROWS: u32 = 8;

fn parse(value: &str) -> Option<u8> {
    match value {
        "off" => Some(0),
        "all" => Some(ALL),
        _ => value.split(',').try_fold(0, |flags, item| {
            let bit = match item {
                "dense" => DENSE,
                "experts" => EXPERTS,
                _ => return None,
            };
            (flags & bit == 0).then_some(flags | bit)
        }),
    }
}

/// The kernels for every AMD GPU without matrix units and those for gfx906.
static PROFILE: std::sync::OnceLock<std::result::Result<[u8; 2], String>> =
    std::sync::OnceLock::new();

/// Read once per process, before any device is used.
pub(super) fn initialize() -> Result<()> {
    use super::selection;
    PROFILE
        .get_or_init(|| {
            let value = selection::explicit("MOENET_DOT")?;
            let flags = match &value {
                Some(v) => {
                    [parse(v).ok_or(
                        "MOENET_DOT must be auto, off, all or a list of dense and experts",
                    )?; 2]
                }
                None if selection::baseline()? => [0; 2],
                None => [0, ALL],
            };
            if let Some(v) = value {
                eprintln!("rust_dot,{v}");
            }
            Ok(flags)
        })
        .clone()
        .map(|_| ())
}

impl super::Gpu {
    /// Whether this device uses the dot kernels in `bit` on the path `direct`.
    pub(crate) fn dots(&self, bit: u8) -> bool {
        #[cfg(feature = "hip")]
        if let (Some(Ok([any, gfx906])), Self::Other(d)) = (PROFILE.get(), self) {
            let flags = if d.architecture() == Some("gfx906") {
                gfx906
            } else {
                any
            };
            return d.is_hip() && d.matrix_info().is_none() && flags & bit != 0;
        }
        let _ = bit;
        false
    }
}

/// Whether a matrix has whole tiles of 64 columns and eight K32 blocks.
pub(crate) fn fits(k: usize, n: usize) -> bool {
    k > 0 && k.is_multiple_of(256) && n > 0 && n.is_multiple_of(64) && n <= 262_144
}

/// Groups and row batches of one int8 product.
pub(crate) fn dense_grid(k: u32, n: u32, rows: u32) -> Option<(u32, u32)> {
    if !fits(k as usize, n as usize) || !(1..=4096).contains(&rows) {
        return None;
    }
    let groups = crate::matrix_bounds::matrix_grid(n, rows, 0, 64, THREADS)?;
    Some((groups, rows.div_ceil(ROWS)))
}

/// Groups for the records of one routed batch, see group.rs.
pub(crate) fn expert_grid(k: u32, n: u32, jobs: u32) -> Option<u32> {
    if !fits(k as usize, n as usize) || !jobs.is_multiple_of(10) {
        return None;
    }
    if jobs > 160 {
        crate::matrix_bounds::grouped_grid(n, jobs, 512, 64, THREADS)
    } else {
        crate::matrix_bounds::matrix_grid(n, jobs, 1, 64, THREADS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_name_each_kernel_once() {
        assert_eq!(parse("off"), Some(0));
        assert_eq!(parse("all"), parse("experts,dense"));
        for bad in ["", "dense,dense", "router", "all,dense", "auto"] {
            assert_eq!(parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn grids_cover_every_row_and_column() {
        for (k, n) in [(3072, 9216), (768, 4096), (4096, 768), (3072, 262_144)] {
            for rows in [1, 7, 8, 9, 16, 512, 4096] {
                let (groups, batches) = dense_grid(k, n, rows).unwrap();
                assert_eq!(groups, n / 64 * batches);
                assert!(batches * ROWS >= rows && (batches - 1) * ROWS < rows);
            }
        }
        assert_eq!(expert_grid(768, 4096, 10), Some(640));
        assert_eq!(expert_grid(4096, 768, 160), Some(12 * 160));
        // (5120 + 7 * 512) / 8 records.
        assert_eq!(expert_grid(4096, 768, 5120), Some(12 * 1088));
        for (k, n) in [(3072, 72), (128, 64), (0, 64), (256, 0)] {
            assert_eq!(dense_grid(k, n, 8), None);
        }
        assert_eq!(expert_grid(768, 4096, 15), None);
    }
}
