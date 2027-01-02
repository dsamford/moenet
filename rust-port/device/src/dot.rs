//! Products for AMD and NVIDIA GPUs without matrix units: int8 with packed dot
//! instructions, and the router's FP32 rows. Int8 weights are rearranged once
//! at loading into tiles of 64 columns, and
//! up to eight rows share one read of them. Values, integer sums and the order
//! of the rounded sums are those of `quant_project`, so the bits are the same.
//! The router keeps the file's layout and the sums of `float_project`.
//!
//! The kernels need packed dot instructions and groups of 64 lanes, not a
//! certain card. `auto` uses them on gfx906 and on NVIDIA GPUs before sm_80. An
//! explicit list in `MOENET_DOT` applies to every AMD GPU without matrix units.
use moenet_reference::Result;

pub(crate) const DENSE: u8 = 1;
pub(crate) const EXPERTS: u8 = 2;
/// Shares weight reads of FP32 matrices between rows.
pub(crate) const FLOAT: u8 = 4;
const ALL: u8 = DENSE | EXPERTS | FLOAT;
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
                "float" => FLOAT,
                _ => return None,
            };
            (flags & bit == 0).then_some(flags | bit)
        }),
    }
}

/// The kernels for every AMD GPU without matrix units, those for gfx906 and
/// NVIDIA, and whether `MOENET_DOT` named them.
type Profile = ([u8; 2], bool);
static PROFILE: std::sync::OnceLock<std::result::Result<Profile, String>> =
    std::sync::OnceLock::new();

/// Read once per process, before any device is used.
pub(super) fn initialize() -> Result<()> {
    use super::selection;
    PROFILE
        .get_or_init(|| {
            let value = selection::explicit("MOENET_DOT")?;
            let named = value.is_some();
            let flags =
                match &value {
                    Some(v) => [parse(v).ok_or(
                        "MOENET_DOT must be auto, off, all or a list of dense, experts and float",
                    )?; 2],
                    None if selection::baseline()? => [0; 2],
                    None => [0, ALL],
                };
            if let Some(v) = value {
                eprintln!("rust_dot,{v}");
            }
            Ok((flags, named))
        })
        .clone()
        .map(|_| ())
}

impl super::Gpu {
    /// From how many rows the router shares weight reads. CUDA has measured it
    /// on the card, the other makers have a fixed number.
    pub(crate) fn shares_from(&self, measured: u32) -> u32 {
        #[cfg(feature = "cuda")]
        if matches!(self, Self::Cuda(_)) {
            return measured;
        }
        measured.max(FEW_FLOAT_ROWS + 1)
    }

    /// Whether this device uses the dot kernels in `bit` on the path `direct`.
    pub(crate) fn dots(&self, bit: u8) -> bool {
        #[cfg(feature = "cuda")]
        if let (Some(Ok(([_, flags], _))), Self::Cuda(g)) = (PROFILE.get(), self) {
            return g.capability().0 < 8 && flags & bit != 0;
        }
        #[cfg(feature = "hip")]
        if let (Some(Ok(([any, gfx906], _))), Self::Other(d)) = (PROFILE.get(), self) {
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

/// Batches that the router's choice is measured with.
#[cfg(feature = "cuda")]
const SIZES: [u32; 5] = [2, 4, 8, 16, 32];

#[cfg(feature = "cuda")]
impl super::Gpu {
    /// From how many rows the router's shared weight reads are faster than
    /// `float_project`. Both give the same bits, and the number differs a lot
    /// between cards: eight rows on a Tesla P40, sixteen on an RTX 4090 with
    /// the same kernels. So it is measured, in about 50 ms on a P40.
    ///
    /// Overwrites `input` (rows of k words) and `output` (rows of n words) in
    /// the arena. No choice, so zero, where `MOENET_DOT` names the kernels.
    pub(crate) fn shared_from(
        &mut self,
        (arena, weights): (u32, u32),
        (input, output): (u32, u32),
        (k, n): (u32, u32),
        most: u32,
    ) -> Result<u32> {
        let named = !matches!(PROFILE.get(), Some(Ok((_, false))));
        if named || !matches!(self, Self::Cuda(_)) || !self.dots(FLOAT) {
            return Ok(0);
        }
        for rows in SIZES {
            let Some((groups, batches)) = float_grid(k, n, rows).filter(|_| rows <= most) else {
                return Ok(rows);
            };
            let mut p = [0; 32];
            p[..8].copy_from_slice(&[input, output, 0, 0, k, n, n, 0]);
            (p[11], p[13], p[16]) = (1, rows, batches);
            let kernels = [("float_project", rows * (n / 8)), ("dot_float", groups)];
            let mut best = [f64::INFINITY; 2];
            // The first round wakes the card up and doesn't count.
            for round in 0..4 {
                for ((name, groups), best) in kernels.iter().zip(&mut best) {
                    self.finish()?;
                    let start = std::time::Instant::now();
                    for _ in 0..4 {
                        self.launch(name, *groups, 256, arena, weights, &p)?;
                    }
                    self.finish()?;
                    if round > 0 {
                        *best = best.min(start.elapsed().as_secs_f64() * 250.0);
                    }
                }
            }
            eprintln!("rust_router,{rows},{:.4},{:.4}", best[0], best[1]);
            if best[1] < best[0] {
                return Ok(rows);
            }
        }
        Ok(SIZES[SIZES.len() - 1] + 1)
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

/// Up to here `float_project` is faster on an MI50: 0.185 against 0.368 ms at
/// 16 rows, 0.533 against 0.362 at 64. Interpolated between the two.
const FEW_FLOAT_ROWS: u32 = 40;

/// Groups of 256 lanes and row batches of one FP32 product. One row gains
/// nothing.
pub(crate) fn float_grid(k: u32, n: u32, rows: u32) -> Option<(u32, u32)> {
    let whole = k > 0 && k.is_multiple_of(32) && n > 0 && n.is_multiple_of(8);
    if !whole || !(2..=4096).contains(&rows) {
        return None;
    }
    let batches = rows.div_ceil(ROWS);
    Some(((n / 8).checked_mul(batches)?, batches))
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
        assert_eq!(parse("all"), parse("float,experts,dense"));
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
        assert_eq!(float_grid(3072, 512, 17), Some((64 * 3, 3)));
        for (k, n, rows) in [(3072, 512, 1), (3072, 4, 8), (40, 8, 8), (32, 8, 4097)] {
            assert_eq!(float_grid(k, n, rows), None);
        }
    }
}
