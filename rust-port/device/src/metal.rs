//! Products for Apple GPUs from weights rearranged once at loading, see
//! `apple_packed.metal`. Codes, scales and the order of the rounded sums are
//! those of `quant_project`, so the outputs have the same bits.
//! `MOENET_APPLE=off` keeps the file layout and the general kernels.

/// Q8_0 matrices of whole 64-output tiles.
pub(crate) const DENSE: u8 = 1;
/// Other coded matrices, in the file's layout.
pub(crate) const THIN: u8 = 2;
/// MXFP4 experts.
pub(crate) const EXPERTS: u8 = 4;
/// Metal 4 tensor operations where the device has them.
pub(crate) const TENSOR: u8 = 8;
const ALL: u8 = DENSE | THIN | EXPERTS | TENSOR;

/// Outputs of one tile and one group.
pub(crate) const COLUMNS: u32 = 64;
/// Threads of a packing or broadcast group, one for each output.
pub(crate) const THREADS: u32 = 64;
/// One SIMD group executes a tensor operation.
pub(crate) const TENSOR_THREADS: u32 = 32;
/// Rows of one tensor group.
const TENSOR_ROWS: u32 = 16;

/// The kernels of `MOENET_APPLE`. `simd` is everything without tensor
/// operations.
pub(crate) fn parse(value: &str) -> Option<u8> {
    match value {
        "auto" | "all" => return Some(ALL),
        "simd" => return Some(ALL & !TENSOR),
        "off" => return Some(0),
        _ => {}
    }
    value.split(',').try_fold(0, |bits, item| {
        let bit = match item {
            "dense" => DENSE,
            "thin" => THIN,
            "experts" => EXPERTS,
            "tensor" => TENSOR,
            _ => return None,
        };
        (bits & bit == 0).then_some(bits | bit)
    })
}

static PROFILE: std::sync::OnceLock<std::result::Result<u8, String>> = std::sync::OnceLock::new();

/// Read once per process, before any Apple device is used.
pub(super) fn initialize() -> std::result::Result<(), String> {
    PROFILE
        .get_or_init(|| {
            let value = match crate::driver::selection::explicit("MOENET_APPLE")? {
                Some(value) => value,
                None if crate::driver::selection::baseline()? => "off".into(),
                None => "auto".into(),
            };
            let bits = parse(&value).ok_or(
                "MOENET_APPLE must be auto, off, simd, all or a list of dense, thin, experts and tensor",
            )?;
            eprintln!("rust_apple,{value}");
            Ok(bits)
        })
        .clone()
        .map(|_| ())
}

impl super::Gpu {
    /// The chosen kernels of an Apple device whose matrix path works.
    /// No bits on any other device.
    pub(crate) fn apple(&self) -> u8 {
        match (PROFILE.get(), self.matrix_info()) {
            (Some(Ok(bits)), Some(("tensor-int8", ..))) => *bits,
            (Some(Ok(bits)), Some(("simdgroup-f32", ..))) => bits & !TENSOR,
            _ => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// Codes passed on by SIMD broadcast.
    Simd,
    /// Tensor operations.
    Tensor,
}

/// Row counts at which a device is measured.
pub(crate) const MEASURED: [u32; 7] = [1, 2, 4, 8, 16, 64, 256];
/// Nanoseconds of the same product in both forms at `MEASURED` rows. Zero
/// stands for a failed or missing measurement.
pub(crate) type Times = [[u64; 2]; MEASURED.len()];

/// The form for `rows` rows. A row count takes the times of the next larger
/// measured one, whose tiles it fills in part. Equal times take `Simd`.
/// Without times the choice is the one that was faster in an earlier backend
/// on one device of each family. That backend had no expert product with
/// tensor operations, so experts only take them where they were measured.
pub(crate) fn choose(
    rows: u32,
    expert: bool,
    family10: bool,
    tensor: bool,
    times: Option<&Times>,
) -> Form {
    if !tensor {
        return Form::Simd;
    }
    if let Some(times) = times {
        let at = MEASURED
            .iter()
            .position(|&m| m >= rows)
            .unwrap_or(MEASURED.len() - 1);
        let [simd, tensor] = times[at];
        return if tensor != 0 && (simd == 0 || tensor < simd) {
            Form::Tensor
        } else {
            Form::Simd
        };
    }
    if !expert && rows > if family10 { 2 } else { 4 } {
        Form::Tensor
    } else {
        Form::Simd
    }
}

/// Whether the loader rearranges this matrix. Experts may come one at a time.
pub(crate) fn packs(bits: u8, kind: u32, k: usize, n: usize, paged: bool) -> bool {
    let whole = k > 0 && k.is_multiple_of(32) && n > 0 && n.is_multiple_of(COLUMNS as usize);
    whole
        && match kind {
            39 => bits & EXPERTS != 0,
            8 | 40 | 41 => bits & DENSE != 0 && !paged,
            _ => false,
        }
}

/// The kernel that rearranges tiles of one kind. It takes a group per tile.
pub(crate) fn packer(kind: u32) -> &'static str {
    if kind == 39 {
        "apple_pack_mx"
    } else {
        "apple_pack_q8"
    }
}

/// Whether a tensor operation may read `TENSOR_ROWS` rows at a time from
/// `codes` on. Absent rows are read but not used, so they only have to lie
/// inside the arena. All numbers are in words.
fn padded(codes: u32, k: u32, rows: u32, arena: u64) -> bool {
    let rows = u64::from(rows.div_ceil(TENSOR_ROWS)) * u64::from(TENSOR_ROWS);
    u64::from(codes) + rows * u64::from(k / 4) <= arena
}

/// Kernel, groups and threads of a product with `p[13]` input rows, in the
/// parameters of `quant_project`. None leaves it to the general kernels.
/// `packed` tells the layout of the weights and `arena` the
/// end of the words that may be read.
pub(crate) fn dense(
    p: &[u32],
    bits: u8,
    packed: bool,
    form: Form,
    arena: u64,
) -> Option<(&'static str, u32, u32)> {
    let (codes, k, n, kind, mode, rows) = (p[2], p[4], p[5], p[7], p[8], p[13]);
    if mode != 0 || (p[10], p[11]) != (0, 1) || k == 0 || !k.is_multiple_of(32) || p[15] != 0 {
        return None;
    }
    if !packed {
        if bits & THIN == 0 || !matches!(kind, 8 | 39..=41) {
            return None;
        }
        let groups = crate::matrix_bounds::matrix_grid(n, rows, 0, COLUMNS, THREADS)?;
        return Some(("apple_thin", groups, THREADS));
    }
    if !matches!(kind, 8 | 40 | 41) || !n.is_multiple_of(COLUMNS) {
        return None;
    }
    if form == Form::Tensor && padded(codes, k, rows, arena) {
        let groups = crate::matrix_bounds::wmma16_grid(n, rows)?;
        return Some(("apple_dense_tensor", groups, TENSOR_THREADS));
    }
    let groups = crate::matrix_bounds::matrix_grid(n, rows, 0, COLUMNS, THREADS)?;
    Some(("apple_dense", groups, THREADS))
}

/// The same for routed experts of packed weights. `records` of up to eight
/// jobs start at `p[14]`, as `matrix_group` or `group_scatter` wrote them.
pub(crate) fn expert(p: &[u32], form: Form) -> Option<(&'static str, u32, u32)> {
    let (k, n, kind, mode, jobs) = (p[4], p[5], p[7], p[8], p[13]);
    if kind != 39
        || !matches!(mode, 1 | 2)
        || k == 0
        || !k.is_multiple_of(32)
        || !n.is_multiple_of(COLUMNS)
        || p[10] >= p[11]
    {
        return None;
    }
    let (name, threads) = match form {
        Form::Simd => ("apple_expert", THREADS),
        Form::Tensor => ("apple_expert_tensor", TENSOR_THREADS),
    };
    let groups = if jobs > 160 {
        crate::matrix_bounds::grouped_grid(n, jobs, 512, COLUMNS, threads)?
    } else {
        crate::matrix_bounds::matrix_grid(n, jobs, mode, COLUMNS, threads)?
    };
    Some((name, groups, threads))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_are_explicit() {
        assert_eq!(parse("auto"), Some(ALL));
        assert_eq!(parse("simd"), Some(DENSE | THIN | EXPERTS));
        assert_eq!(parse("off"), Some(0));
        assert_eq!(parse("experts,dense"), Some(DENSE | EXPERTS));
        for bad in ["", "dense,", "on", "all,dense", "dense,dense"] {
            assert_eq!(parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn the_form_follows_the_times() {
        let at = |rows, family10| choose(rows, false, family10, true, None);
        assert_eq!(
            [1, 2, 3, 4].map(|r| at(r, true) == Form::Tensor),
            [false, false, true, true]
        );
        assert_eq!(
            [4, 5, 8].map(|r| at(r, false) == Form::Tensor),
            [false, true, true]
        );
        let mut times: Times = [[10, 20]; 7];
        for rows in [1, 5, 300] {
            assert_eq!(choose(rows, false, true, false, Some(&times)), Form::Simd);
            assert_eq!(choose(rows, true, true, true, None), Form::Simd);
            assert_eq!(choose(rows, true, true, true, Some(&times)), Form::Simd);
        }
        times[3] = [20, 10];
        times[4] = [0, 10];
        times[5] = [10, 10];
        times[6] = [10, 0];
        for (rows, tensor) in [
            (4, false),
            (5, true),
            (8, true),
            (9, true),
            (17, false),
            (999, false),
        ] {
            let form = choose(rows, true, false, true, Some(&times));
            assert_eq!(form == Form::Tensor, tensor, "{rows}");
        }
    }

    fn params(k: u32, n: u32, rows: u32, kind: u32) -> [u32; 32] {
        let mut p = [0; 32];
        (p[4], p[5], p[6], p[7], p[11], p[13]) = (k, n, n, kind, 1, rows);
        p
    }

    /// Every row and output has one group, as the kernels count them.
    #[test]
    fn dense_groups_cover_every_row_once() {
        for n in [24, 64, 72, 4096, 262144] {
            for rows in [1, 2, 4, 8, 15, 16, 17, 64, 256, 4096] {
                let p = params(4096, n, rows, 8);
                let tiles = n.div_ceil(64);
                let thin = dense(&p, ALL, false, Form::Tensor, u64::MAX).unwrap();
                assert_eq!(thin, ("apple_thin", tiles * rows.div_ceil(8), 64));
                if n % 64 != 0 {
                    assert_eq!(dense(&p, ALL, true, Form::Simd, u64::MAX), None);
                    continue;
                }
                let simd = dense(&p, ALL, true, Form::Simd, u64::MAX).unwrap();
                assert_eq!(simd, ("apple_dense", tiles * rows.div_ceil(8), 64));
                let tensor = dense(&p, ALL, true, Form::Tensor, u64::MAX).unwrap();
                assert_eq!(
                    tensor,
                    ("apple_dense_tensor", tiles * rows.div_ceil(16), 32)
                );
            }
        }
    }

    #[test]
    fn padded_rows_stay_inside_the_arena() {
        let mut p = params(64, 64, 5, 8);
        p[2] = 100;
        let end = 100 + 16 * 16;
        let name = |arena| dense(&p, ALL, true, Form::Tensor, arena).unwrap().0;
        assert_eq!(name(end), "apple_dense_tensor");
        assert_eq!(name(end - 1), "apple_dense");
        p[2] = u32::MAX;
        assert!(!padded(p[2], 4096, 4096, u64::from(u32::MAX)));
    }

    #[test]
    fn other_products_stay_with_the_general_kernels() {
        let good = params(64, 64, 4, 8);
        for (at, value) in [
            (4, 48),
            (4, 0),
            (7, 30),
            (8, 1),
            (10, 1),
            (11, 2),
            (13, 0),
            (15, 1),
        ] {
            let mut p = good;
            p[at] = value;
            assert_eq!(dense(&p, ALL, false, Form::Simd, u64::MAX), None, "p[{at}]");
            assert_eq!(dense(&p, ALL, true, Form::Simd, u64::MAX), None, "p[{at}]");
        }
        assert_eq!(dense(&good, DENSE, false, Form::Simd, u64::MAX), None);
        let mx = params(64, 64, 4, 39);
        assert_eq!(dense(&mx, ALL, true, Form::Simd, u64::MAX), None);
        assert!(packs(ALL, 39, 768, 2048, true) && packs(ALL, 8, 4096, 64, false));
        assert!(!packs(ALL, 8, 4096, 64, true) && !packs(ALL, 8, 4096, 72, false));
        assert!(!packs(ALL, 30, 4096, 64, false) && !packs(EXPERTS, 8, 64, 64, false));
    }

    #[test]
    fn expert_groups_cover_every_record() {
        for rows in [1, 2, 8, 16, 17, 64, 256, 4096] {
            for mode in [1, 2] {
                let mut p = params(768, 2048, rows * 10, 39);
                (p[8], p[11]) = (mode, 512);
                let jobs = rows * 10;
                let records = if rows > 16 {
                    jobs.min((jobs + 3584) / 8)
                } else {
                    jobs
                };
                assert_eq!(
                    expert(&p, Form::Simd),
                    Some(("apple_expert", 32 * records, 64))
                );
                let tensor = ("apple_expert_tensor", 32 * records, 32);
                assert_eq!(expert(&p, Form::Tensor), Some(tensor));
                p[5] = 2080;
                assert_eq!(expert(&p, Form::Simd), None);
            }
        }
    }
}
