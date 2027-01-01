//! Products on Intel's matrix unit from weights rearranged once at loading.
//! Values, integer sums and the order of the rounded sums are those of
//! `matrix_project`, so outputs are bit-identical. `MOENET_INTEL=off` keeps
//! the file layout and the earlier kernel.
use moenet_reference::Result;

pub(crate) const DENSE: u8 = 1;
pub(crate) const EXPERTS: u8 = 2;
pub(crate) const ATTENTION: u8 = 4;
pub(crate) const FLOAT: u8 = 8;
pub(crate) const RECURRENT: u8 = 16;
const ALL: u8 = DENSE | EXPERTS | ATTENTION | FLOAT | RECURRENT;
/// Work items per group: two subgroups of 32 outputs each.
pub(crate) const THREADS: u32 = 32;

fn parse(value: &str, qualified: bool) -> Option<u8> {
    match value {
        "auto" => Some(if qualified { ALL } else { 0 }),
        "off" => Some(0),
        "all" | "dense,experts,attention,float,recurrent" => Some(ALL),
        "dense" => Some(DENSE),
        "experts" => Some(EXPERTS),
        "attention" => Some(ATTENTION),
        "float" => Some(FLOAT),
        "recurrent" => Some(RECURRENT),
        _ => None,
    }
}

static PROFILE: std::sync::OnceLock<std::result::Result<[u8; 2], String>> =
    std::sync::OnceLock::new();

/// Read once per process, before any Intel device is used.
pub(super) fn initialize() -> Result<()> {
    PROFILE
        .get_or_init(|| {
            let value = match crate::driver::selection::explicit("MOENET_INTEL")? {
                Some(value) => value,
                None if crate::driver::selection::baseline()? => "off".into(),
                None => "auto".into(),
            };
            let value = value.as_str();
            let flags = [parse(value, false), parse(value, true)];
            let [Some(other), Some(tested)] = flags else {
                return Err("MOENET_INTEL must be auto, off, all, dense, experts, attention, float or recurrent".into());
            };
            eprintln!("rust_intel,{value}");
            Ok([other, tested])
        })
        .clone()
        .map(|_| ())
}

impl super::Gpu {
    /// Whether this Intel device uses the packed kernels in `bit`. SIMD16
    /// matrix units only. `auto` selects them on Battlemage, where they
    /// have run. Other architectures need an explicit setting.
    pub(crate) fn intel(&self, bit: u8) -> bool {
        #[cfg(feature = "intel")]
        if let (Some(Ok(flags)), Self::Other(d)) = (PROFILE.get(), self) {
            return match d.architecture() {
                Some("xe2-bmg") => flags[1] & bit != 0,
                Some("xe-hpc-pvc" | "xe2-lnl") => flags[0] & bit != 0,
                _ => false,
            };
        }
        let _ = bit;
        false
    }
}

/// One group computes 64 outputs for up to 16 rows.
pub(crate) fn dense_grid(n: u32, rows: u32) -> Option<u32> {
    if n == 0 || n > 262144 || !n.is_multiple_of(64) || rows == 0 || rows > 4096 {
        return None;
    }
    let groups = (n / 64).checked_mul(rows.div_ceil(16))?;
    groups.checked_mul(THREADS).is_some().then_some(groups)
}

/// One group computes 32 outputs for one record of up to eight jobs, or,
/// with compact records, every fourth group for up to 32.
pub(crate) fn expert_grid(n: u32, records: u32) -> Option<u32> {
    if n == 0 || n > 262144 || !n.is_multiple_of(32) || records == 0 || records > 40960 {
        return None;
    }
    let groups = (n / 32).checked_mul(records)?;
    groups.checked_mul(THREADS).is_some().then_some(groups)
}

/// One subgroup computes 16 outputs, the last one fewer, for 16 rows.
pub(crate) fn narrow_grid(k: u32, n: u32, rows: u32) -> Option<u32> {
    if k == 0 || !k.is_multiple_of(64) || n == 0 || n > 262144 || rows == 0 || rows > 4096 {
        return None;
    }
    let groups = n.div_ceil(16).checked_mul(rows.div_ceil(16))?.div_ceil(2);
    groups.checked_mul(THREADS).is_some().then_some(groups)
}

/// Work items per group of a product with few outputs: eight subgroups that
/// share the inputs of 16 outputs.
pub(crate) const FEW_THREADS: u32 = 128;

/// Groups of 16 outputs for one to four rows, or None where memory speed and
/// not the number of subgroups limits the product. Local memory holds 128
/// blocks of 32 inputs per row.
pub(crate) fn few_grid(k: u32, n: u32, rows: u32) -> Option<u32> {
    let fits = (1024..=4096).contains(&k) && k.is_multiple_of(64);
    (fits && (1..=1536).contains(&n) && (1..=4).contains(&rows)).then(|| n.div_ceil(16))
}

/// One subgroup computes 4 outputs for up to eight rows. None leaves the
/// product to float_project.
pub(crate) fn float_grid(k: u32, n: u32, rows: u32) -> Option<u32> {
    if k == 0 || !k.is_multiple_of(32) || n == 0 || n > 262144 || rows == 0 || rows > 4096 {
        return None;
    }
    let subgroups = n.div_ceil(4).checked_mul(rows.div_ceil(8))?;
    let groups = subgroups.div_ceil(2);
    groups.checked_mul(THREADS).is_some().then_some(groups)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn profile_is_explicit_and_bounded() {
        assert_eq!(parse("auto", false), Some(0));
        assert_eq!(parse("auto", true), Some(ALL));
        assert_eq!(parse("off", true), Some(0));
        assert_eq!(parse("dense", false), Some(DENSE));
        assert_eq!(parse("experts", false), Some(EXPERTS));
        for bad in ["", "dense,", "on", "all,dense"] {
            assert_eq!(parse(bad, true), None);
        }
    }
    #[test]
    fn dense_groups_cover_every_output_once() {
        for n in [64, 128, 512, 768, 3072, 9216, 262144] {
            for rows in [1, 2, 3, 4, 8, 9, 16, 17, 512, 4096] {
                let g = dense_grid(n, rows).unwrap();
                let tiles = n / 64;
                let mut seen = vec![0u8; rows as usize];
                for batch in 0..g / tiles {
                    for r in batch * 16..rows.min(batch * 16 + 16) {
                        seen[r as usize] += 1;
                    }
                }
                assert!(g.is_multiple_of(tiles) && seen.iter().all(|&x| x == 1));
            }
        }
        for (n, rows) in [(0, 1), (96, 1), (262208, 1), (64, 0), (64, 4097)] {
            assert_eq!(dense_grid(n, rows), None);
        }
    }
    /// The byte positions the packer writes are those the kernel reads.
    #[test]
    fn other_grids_cover_every_row_and_output() {
        for rows in [1, 3, 8, 9, 16, 17, 512, 4096] {
            for n in [1, 24, 72, 120, 512] {
                // Two subgroups per group, as the kernels count them.
                let narrow = narrow_grid(4096, n, rows).unwrap() * 2;
                assert!(narrow >= n.div_ceil(16) * rows.div_ceil(16));
                let float = float_grid(4096, n, rows).unwrap() * 2;
                assert!(float >= n.div_ceil(4) * rows.div_ceil(8));
            }
            assert_eq!(expert_grid(768, rows), Some(24 * rows));
        }
        for (k, n, rows) in [(0, 8, 1), (48, 8, 1), (64, 0, 1), (64, 8, 0), (64, 8, 4097)] {
            assert_eq!(narrow_grid(k, n, rows), None);
            assert_eq!(float_grid(k, n, rows), None);
        }
        assert_eq!(expert_grid(48, 1), None);
    }

    /// Eight parts cover every block once, and their sums fit local memory.
    #[test]
    fn few_outputs_share_every_block_once() {
        for k in (1024..=4096).step_by(64) {
            assert_eq!(few_grid(k, 72, 4), Some(5));
            for unit in [32, 64] {
                let n = k / unit;
                let parts: Vec<_> = (0..8).map(|i| (n * i / 8, n * (i + 1) / 8)).collect();
                assert!(parts[0].0 == 0 && parts[7].1 == n);
                assert!(parts.windows(2).all(|x| x[0].1 == x[1].0));
            }
            assert!(k / 32 * 32 <= 4096);
        }
        for (k, n, rows) in [
            (960, 72, 1),
            (4160, 72, 1),
            (3040, 72, 1),
            (3072, 0, 1),
            (3072, 1537, 1),
            (3072, 72, 0),
            (3072, 72, 5),
        ] {
            assert_eq!(few_grid(k, n, rows), None);
        }
    }

    #[test]
    fn panels_keep_every_code_and_scale() {
        let mut seen = [false; 544];
        for lane in 0..16usize {
            for k in 0..32usize {
                let at = (k / 4 * 16 + lane) * 4 + k % 4;
                assert!(!std::mem::replace(&mut seen[at], true));
            }
            for byte in 0..2 {
                assert!(!std::mem::replace(&mut seen[512 + lane * 2 + byte], true));
            }
        }
        assert!(seen.iter().all(|&x| x));
    }
}
