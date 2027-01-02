//! Products for Apple GPUs from weights rearranged once at loading, see
//! `apple_packed.metal`. Codes, scales and the order of the rounded sums are
//! those of `quant_project`, so the outputs have the same bits.
//! `MOENET_APPLE=off` keeps the file layout and the general kernels.

/// Q8_0 matrices of whole 64-output tiles.
pub(crate) const DENSE: u16 = 1;
/// Other coded matrices, in the file's layout.
pub(crate) const THIN: u16 = 2;
/// MXFP4 experts.
pub(crate) const EXPERTS: u16 = 4;
/// Metal 4 tensor operations where the device has them.
pub(crate) const TENSOR: u16 = 8;
/// Up to 32 rows from one pass over the weights, in batches of more than 16.
pub(crate) const WIDE: u16 = 16;
/// FP32, FP16 and BF16 weights, one pass for eight rows.
pub(crate) const FLOAT: u16 = 32;
/// The search in the 2-bit draft matrix.
pub(crate) const HEAD: u16 = 64;
/// The choice of experts.
pub(crate) const ROUTE: u16 = 128;
/// Attention for 16 or 32 heads, which share every cached key and value.
pub(crate) const ATTENTION: u16 = 256;
/// The search for the best 2,048 earlier positions.
pub(crate) const INDEX: u16 = 512;
/// The recurrence of a prompt in one launch.
pub(crate) const RECURRENCE: u16 = 1024;
/// The products of a mixer's input in one launch instead of one each. Off
/// until a Mac has shown what a launch costs.
pub(crate) const JOINED: u16 = 2048;
/// What `auto` chooses.
const AUTO: u16 = ALL & !JOINED;
const ALL: u16 = DENSE
    | THIN
    | EXPERTS
    | TENSOR
    | WIDE
    | FLOAT
    | HEAD
    | ROUTE
    | ATTENTION
    | INDEX
    | RECURRENCE
    | JOINED;

/// Outputs of one tile and one group.
pub(crate) const COLUMNS: u32 = 64;
/// Threads of a packing or broadcast group, one for each output.
pub(crate) const THREADS: u32 = 64;
/// One SIMD group executes a tensor operation.
pub(crate) const TENSOR_THREADS: u32 = 32;
/// Rows of one tensor group, and the widest batch without `WIDE` kernels.
const NARROW: u32 = 16;

/// The kernels of `MOENET_APPLE`. `all` has those that wait for a measurement
/// too, and `simd` is `auto` without tensor operations.
pub(crate) fn parse(value: &str) -> Option<u16> {
    match value {
        "auto" => return Some(AUTO),
        "all" => return Some(ALL),
        "simd" => return Some(AUTO & !TENSOR),
        "off" => return Some(0),
        _ => {}
    }
    value.split(',').try_fold(0, |bits, item| {
        let bit = match item {
            "dense" => DENSE,
            "thin" => THIN,
            "experts" => EXPERTS,
            "tensor" => TENSOR,
            "wide" => WIDE,
            "float" => FLOAT,
            "head" => HEAD,
            "route" => ROUTE,
            "attention" => ATTENTION,
            "index" => INDEX,
            "recurrence" => RECURRENCE,
            "joined" => JOINED,
            _ => return None,
        };
        (bits & bit == 0).then_some(bits | bit)
    })
}

/// From how many rows `apple_rnn` replaces three launches. 64 is a guess, not a
/// measurement: one group per head leaves part of a large GPU idle, as with few
/// rows. The first session on a Mac compares it with other values.
static SCAN_ROWS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();

/// `MOENET_APPLE_RECURRENCE_ROWS`, for measurements. 0 is never.
fn scan_rows(value: &str) -> Option<u32> {
    match value.parse() {
        Ok(0) => Some(u32::MAX),
        Ok(rows) => (rows <= 4096).then_some(rows),
        Err(_) => None,
    }
}

static PROFILE: std::sync::OnceLock<std::result::Result<u16, String>> = std::sync::OnceLock::new();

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
                "MOENET_APPLE must be auto, off, simd, all or a list of dense, thin, experts, tensor, wide, float, head, route, attention, index, recurrence and joined",
            )?;
            if let Some(rows) =
                crate::driver::selection::explicit("MOENET_APPLE_RECURRENCE_ROWS")?
            {
                let rows = scan_rows(&rows)
                    .ok_or("MOENET_APPLE_RECURRENCE_ROWS must be a row count, or 0 for never")?;
                let _ = SCAN_ROWS.set(rows);
            }
            eprintln!("rust_apple,{value}");
            Ok(bits)
        })
        .clone()
        .map(|_| ())
}

impl super::Gpu {
    /// The chosen kernels of an Apple device whose matrix path works.
    /// No bits on any other device.
    pub(crate) fn apple(&self) -> u16 {
        match (PROFILE.get(), self.matrix_info()) {
            (Some(Ok(bits)), Some(("tensor-int8" | "simdgroup-f32", ..))) => {
                bits & if self.tensors() { ALL } else { !TENSOR }
            }
            _ => 0,
        }
    }
    /// Whether a recurrent block with `rows` rows takes one launch.
    pub(crate) fn apple_scan(&self, rows: u32) -> bool {
        rows >= *SCAN_ROWS.get().unwrap_or(&64) && self.apple() & RECURRENCE != 0
    }
    /// Whether the kernels with tensor operations can run.
    pub(crate) fn tensors(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => false,
            #[cfg(any(feature = "hip", feature = "intel", feature = "metal"))]
            Self::Other(gpu) => gpu.tensors(),
        }
    }
    /// The form of a product with `rows` rows on this device.
    pub(crate) fn apple_form(&self, rows: u32, expert: bool) -> Form {
        let family10 = matches!(self.matrix_info(), Some(("tensor-int8", ..)));
        let tensor = self.apple() & TENSOR != 0;
        choose(
            rows,
            expert,
            family10,
            tensor,
            POLICY.get().unwrap_or(&Policy::Fixed),
        )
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
/// Nanoseconds of the same product in both forms at `MEASURED` rows, dense
/// products first. None where there was no time left to measure.
pub(crate) type Times = [[Option<[u64; 2]>; MEASURED.len()]; 2];

/// How a device chooses between the two forms.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)] // One value per process.
pub(crate) enum Policy {
    /// The form that was faster in an earlier backend on one device of each
    /// family. That backend had no expert product with tensor operations.
    Fixed,
    /// Tensor operations from this many rows on, dense and expert products.
    /// Zero stands for never.
    From([u32; 2]),
    /// The faster form at the next larger measured row count, whose tiles a
    /// batch fills in part. Equal times take `Simd`.
    Measured(Times),
}

static POLICY: std::sync::OnceLock<Policy> = std::sync::OnceLock::new();

/// `MOENET_APPLE_LIMITS`. None asks for a measurement.
pub(crate) fn limits(value: &str) -> Option<Option<Policy>> {
    match value {
        "measure" => return Some(None),
        "fixed" => return Some(Some(Policy::Fixed)),
        _ => {}
    }
    let (dense, expert) = value.split_once(',')?;
    let rows = |v: &str| v.parse().ok().filter(|&v: &u32| v <= 4096);
    Some(Some(Policy::From([rows(dense)?, rows(expert)?])))
}

pub(crate) fn choose(
    rows: u32,
    expert: bool,
    family10: bool,
    tensor: bool,
    policy: &Policy,
) -> Form {
    let fixed = !expert && rows > if family10 { 2 } else { 4 };
    let better = match policy {
        Policy::Fixed => fixed,
        Policy::From(from) => {
            let from = from[usize::from(expert)];
            from != 0 && rows >= from
        }
        Policy::Measured(times) => {
            let at = MEASURED
                .iter()
                .position(|&m| m >= rows)
                .unwrap_or(MEASURED.len() - 1);
            times[usize::from(expert)][at].map_or(fixed, |[simd, tensor]| tensor < simd)
        }
    };
    if tensor && better {
        Form::Tensor
    } else {
        Form::Simd
    }
}

/// Made-up products for a measurement. Weights are random codes.
#[derive(Clone, Copy)]
struct Sample {
    dense: [u32; 2],
    expert: [u32; 2],
    /// Experts in the bank.
    bank: u32,
}

/// The widths of Mistral 5 Nano, with half the outputs.
const SAMPLE: Sample = Sample {
    dense: [3072, 1536],
    expert: [768, 2048],
    bank: 64,
};

/// Word offsets in the arena of a measurement.
struct Places {
    steps: u32,
    records: u32,
    table: u32,
    output: u32,
    end: u32,
}

impl Sample {
    /// Jobs of the routed product that stands for `rows` rows. Wide batches
    /// take fewer, with about as many jobs for each expert as a real one.
    fn jobs(rows: u32) -> u32 {
        match rows {
            0..=NARROW => rows * 10,
            17..=64 => 320,
            _ => 1024,
        }
    }
    fn places(&self) -> Places {
        let rows = MEASURED[MEASURED.len() - 1];
        let k = self.dense[0].max(self.expert[0]);
        let steps = rows * k / 4;
        let records = steps + rows * k / 32;
        let table = records + 1024 * 10;
        let output = table + 1024;
        let end = output + (rows * self.dense[1]).max(1024 * self.expert[1]);
        Places {
            steps,
            records,
            table,
            output,
            end,
        }
    }
    fn params(&self, rows: u32, expert: bool) -> [u32; 32] {
        let at = self.places();
        let [k, n] = if expert { self.expert } else { self.dense };
        let mut p = [0; 32];
        (p[1], p[3], p[4], p[5], p[6], p[11]) = (at.output, at.steps, k, n, n, 1);
        if expert {
            (p[7], p[8], p[11], p[12]) = (39, 1, self.bank, 1);
            (p[13], p[14]) = (Self::jobs(rows), at.records);
            p[17] = if rows > NARROW { at.table } else { 0 };
        } else {
            (p[7], p[13]) = (8, rows);
        }
        p
    }
    /// Records and table of a routed product, jobs dealt out in turn.
    fn records(&self, rows: u32) -> Vec<u32> {
        let jobs = Self::jobs(rows);
        let mut words = vec![0; 1024 * 10 + 1024];
        let mut record = 0;
        for expert in 0..self.bank.min(jobs) {
            words[1024 * 10 + expert as usize] = record as u32;
            let mine: Vec<u32> = (expert..jobs).step_by(self.bank as usize).collect();
            words[1024 * 10 + 512 + expert as usize] = mine.len() as u32;
            for eight in mine.chunks(8) {
                let to = &mut words[record * 10..][..10];
                (to[0], to[1]) = (expert, eight.len() as u32);
                to[2..2 + eight.len()].copy_from_slice(eight);
                record += 1;
            }
        }
        words
    }
    /// Kernel, groups, threads and parameters of one form.
    fn launch(&self, rows: u32, expert: bool, form: Form, bits: u16) -> Option<Call> {
        let p = self.params(rows, expert);
        let (name, groups, threads) = if expert {
            self::expert(&p, bits, rows > NARROW, form)
        } else {
            self::dense(&p, bits, true, form, u64::from(self.places().end))
        }?;
        Some((name, groups, threads, p))
    }
}

type Call = (&'static str, u32, u32, [u32; 32]);

/// Runs of one form at one row count.
const RUNS: usize = 5;

/// Measures both forms in turn. `time` runs a product and returns its
/// nanoseconds, `prepare` is called before the routed products of a row
/// count, and `go` ends the measurement when its time is over.
fn measure_with<E>(
    sample: &Sample,
    bits: u16,
    mut prepare: impl FnMut(&[u32]) -> Result<(), E>,
    mut time: impl FnMut(bool, &Call) -> Result<u64, E>,
    mut go: impl FnMut() -> bool,
) -> Result<Times, E> {
    let mut times = Times::default();
    for (at, &rows) in MEASURED.iter().enumerate() {
        for expert in [false, true] {
            let calls = [Form::Simd, Form::Tensor].map(|f| sample.launch(rows, expert, f, bits));
            let (true, [Some(simd), Some(tensor)]) = (bits & TENSOR != 0, calls) else {
                continue;
            };
            if expert {
                prepare(&sample.records(rows))?;
            }
            let mut runs = [[0; RUNS]; 2];
            // The first pair builds the kernels and wakes the device.
            for run in 0..=RUNS {
                for (form, call) in [&simd, &tensor].into_iter().enumerate() {
                    if !go() {
                        return Ok(times);
                    }
                    let took = time(expert, call)?;
                    if run > 0 {
                        runs[form][run - 1] = took;
                    }
                }
            }
            times[usize::from(expert)][at] = Some(runs.map(|mut r| {
                r.sort_unstable();
                r[RUNS / 2]
            }));
        }
    }
    Ok(times)
}

/// Measures on a device of its own. It gives its memory back afterwards, and
/// an error there leaves the device of the model usable.
#[cfg(feature = "metal")]
fn measure_on(
    mut gpu: moenet_accelerator::Device,
    sample: &Sample,
    bits: u16,
    budget: std::time::Duration,
    tensor: &std::cell::Cell<bool>,
) -> std::result::Result<Times, String> {
    use std::time::Instant;
    let at = sample.places();
    let mut seed = 0x9e37_79b9u32;
    let mut random = |words: u32| -> Vec<u8> {
        let mut bytes = Vec::with_capacity(words as usize * 4);
        for _ in 0..words {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            bytes.extend((seed & 0x7f7f_7f7f).to_le_bytes());
        }
        bytes
    };
    let repeat = |word: u32, words: u32| word.to_le_bytes().repeat(words as usize);
    let arena = gpu.alloc(at.end as usize * 4)?;
    gpu.write(arena, 0, &random(at.steps))?;
    let steps = repeat(0.01f32.to_bits(), at.records - at.steps);
    gpu.write(arena, at.steps as usize * 4, &steps)?;
    // Whole matrices of one repeated tile, whose scales follow the codes.
    let mut bank = |tile: Vec<u8>, count: u32| -> std::result::Result<u32, String> {
        let chunk = tile.repeat(64);
        let id = gpu.alloc(tile.len() * count as usize)?;
        for from in (0..count as usize).step_by(64) {
            let most = (count as usize - from).min(64);
            gpu.write(id, from * tile.len(), &chunk[..most * tile.len()])?;
        }
        Ok(id)
    };
    let tiles = |[k, n]: [u32; 2]| k / 32 * (n / COLUMNS);
    let q8 = [random(512), repeat(0x2c00_2c00, 32)].concat();
    let mx = [random(256), repeat(0x7878_7878, 16)].concat();
    let weights = [
        bank(q8, tiles(sample.dense))?,
        bank(mx, tiles(sample.expert) * sample.bank)?,
    ];
    let begin = Instant::now();
    let gpu = std::cell::RefCell::new(gpu);
    measure_with(
        sample,
        bits,
        |words| {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            gpu.borrow_mut()
                .write(arena, at.records as usize * 4, &bytes)
        },
        |expert, (name, groups, threads, p)| {
            let mut gpu = gpu.borrow_mut();
            tensor.set(name.ends_with("_tensor"));
            let start = Instant::now();
            gpu.launch(
                name,
                [*groups, 1, 1],
                *threads,
                &[arena, weights[usize::from(expert)]],
                p,
            )?;
            gpu.finish()?;
            Ok(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX))
        },
        || begin.elapsed() < budget,
    )
}

/// Longest time for the whole measurement. Row counts that it does not reach
/// keep the fixed limits.
#[cfg(feature = "metal")]
const BUDGET: std::time::Duration = std::time::Duration::from_millis(1500);

/// Decides the policy once per process, for a device that has both forms.
#[cfg(feature = "metal")]
pub(super) fn tune(
    gpu: &super::Gpu,
    open: impl FnOnce() -> std::result::Result<moenet_accelerator::Device, String>,
) -> std::result::Result<(), String> {
    let bits = gpu.apple();
    if bits & TENSOR == 0 || POLICY.get().is_some() {
        return Ok(());
    }
    let value = crate::driver::selection::explicit("MOENET_APPLE_LIMITS")?;
    let chosen = limits(value.as_deref().unwrap_or("measure"))
        .ok_or("MOENET_APPLE_LIMITS must be measure, fixed or two row counts such as 4,8")?;
    let policy = chosen.unwrap_or_else(|| {
        let tensor = std::cell::Cell::new(false);
        match open().and_then(|gpu| measure_on(gpu, &SAMPLE, bits, BUDGET, &tensor)) {
            Ok(times) => Policy::Measured(times),
            // They would fail in the same way on the device of the model.
            Err(reason) if tensor.get() => {
                eprintln!("Apple measurement failed, no tensor operations: {reason}");
                Policy::From([0, 0])
            }
            Err(reason) => {
                eprintln!("Apple measurement failed, fixed limits: {reason}");
                Policy::Fixed
            }
        }
    });
    eprintln!("rust_apple_forms,{}", describe(&policy));
    let _ = POLICY.set(policy);
    Ok(())
}

/// Chunks of 64 positions for one group of `apple_value`: all of them, or one
/// while few rows would leave most of the GPU idle. `attn_gather` adds single
/// chunks up.
#[cfg_attr(not(feature = "metal"), allow(dead_code))]
pub(crate) fn value_span(rows: u32, chunks: u32) -> u32 {
    if rows >= 16 {
        chunks
    } else {
        1
    }
}

/// For the log: microseconds of both forms, SIMD first.
#[cfg_attr(not(feature = "metal"), allow(dead_code))]
fn describe(policy: &Policy) -> String {
    let Policy::Measured(times) = policy else {
        return format!("{policy:?}");
    };
    let mut line = "measured_us".to_string();
    for (kind, times) in ["dense", "expert"].into_iter().zip(times) {
        line += &format!(",{kind}");
        for (rows, pair) in MEASURED.iter().zip(times) {
            line += &match pair {
                Some([a, b]) => format!(",{rows}:{}/{}", a / 1000, b / 1000),
                None => format!(",{rows}:-"),
            };
        }
    }
    line
}

/// Whether the loader rearranges this matrix. Experts may come one at a time.
pub(crate) fn packs(bits: u16, kind: u32, k: usize, n: usize, paged: bool) -> bool {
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

/// Whether a tensor operation may read `tile` rows at a time from `codes` on. Absent rows are read but not used, so they only have to lie
/// inside the arena. All numbers are in words.
fn padded(codes: u32, k: u32, rows: u32, tile: u32, arena: u64) -> bool {
    let rows = u64::from(rows.div_ceil(tile)) * u64::from(tile);
    u64::from(codes) + rows * u64::from(k / 4) <= arena
}

/// Kernel, groups and threads of a product with `p[13]` input rows, in the
/// parameters of `quant_project`. None leaves it to the general kernels.
/// `packed` tells the layout of the weights and `arena` the
/// end of the words that may be read.
pub(crate) fn dense(
    p: &[u32],
    bits: u16,
    packed: bool,
    form: Form,
    arena: u64,
) -> Option<(&'static str, u32, u32)> {
    let (codes, k, n, kind, mode, rows) = (p[2], p[4], p[5], p[7], p[8], p[13]);
    let coded = !matches!(kind, 0 | 1 | 30);
    if mode != 0
        || (p[10], p[11]) != (0, 1)
        || k == 0
        || (coded && !k.is_multiple_of(32))
        || p[15] != 0
    {
        return None;
    }
    if !packed && !coded {
        // One SIMD group for each of eight outputs. The proven grid has 64
        // columns: `(t-1)*64 < 8n <= t*64` is `(t-1)*8 < n <= t*8`.
        let wide = n.checked_mul(8)?;
        let groups = crate::matrix_bounds::matrix_grid(wide, rows, 0, COLUMNS, 256)?;
        return (bits & FLOAT != 0).then_some(("apple_float", groups, 256));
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
    if bits & WIDE != 0 && rows > NARROW {
        let groups = crate::matrix_bounds::packed_grid(n, rows, true)?;
        // A last tile of at most 16 rows reads no more than 16.
        if form == Form::Tensor && padded(codes, k, rows, NARROW, arena) {
            return Some(("apple_dense_wide_tensor", groups, TENSOR_THREADS));
        }
        return Some(("apple_dense_wide", groups, THREADS));
    }
    if form == Form::Tensor && padded(codes, k, rows, NARROW, arena) {
        let groups = crate::matrix_bounds::wmma16_grid(n, rows)?;
        return Some(("apple_dense_tensor", groups, TENSOR_THREADS));
    }
    let groups = crate::matrix_bounds::matrix_grid(n, rows, 0, COLUMNS, THREADS)?;
    Some(("apple_dense", groups, THREADS))
}

/// Kernel and threads for the exact score of one draft candidate from an
/// output matrix in packed tiles or in the file's layout.
pub(crate) fn candidate(packed: bool) -> (&'static str, u32) {
    if packed {
        ("apple_rough_exact", TENSOR_THREADS)
    } else {
        ("rough_exact", 256)
    }
}

/// Kernel, groups and threads for routed experts of packed weights. `records` of up to eight
/// jobs start at `p[14]`, as `matrix_group` or `group_scatter` wrote them.
/// `table` tells that `p[17]` has the first record of each expert. Then every
/// fourth record of an expert answers for four, and the others do nothing.
pub(crate) fn expert(
    p: &[u32],
    bits: u16,
    table: bool,
    form: Form,
) -> Option<(&'static str, u32, u32)> {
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
    let compact = jobs > 10 * NARROW;
    let (name, threads) = match (form, compact && table && bits & WIDE != 0) {
        (Form::Simd, false) => ("apple_expert", THREADS),
        (Form::Simd, true) => ("apple_expert_wide", THREADS),
        (Form::Tensor, false) => ("apple_expert_tensor", TENSOR_THREADS),
        (Form::Tensor, true) => ("apple_expert_wide_tensor", TENSOR_THREADS),
    };
    let groups = if compact {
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
        assert_eq!(parse("auto"), Some(AUTO));
        assert_eq!(parse("all"), Some(AUTO | JOINED));
        assert_eq!(parse("simd"), Some(AUTO & !TENSOR));
        assert_eq!(parse("dense,joined"), Some(DENSE | JOINED));
        assert_eq!(parse("off"), Some(0));
        assert_eq!(
            parse("index,attention,recurrence"),
            Some(ATTENTION | INDEX | RECURRENCE)
        );
        assert_eq!(parse("experts,dense"), Some(DENSE | EXPERTS));
        for bad in ["", "dense,", "on", "all,dense", "dense,dense"] {
            assert_eq!(parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn the_form_follows_the_times() {
        let fixed = Policy::Fixed;
        let at = |rows, family10| choose(rows, false, family10, true, &fixed);
        assert_eq!(
            [1, 2, 3, 4].map(|r| at(r, true) == Form::Tensor),
            [false, false, true, true]
        );
        assert_eq!(
            [4, 5, 8].map(|r| at(r, false) == Form::Tensor),
            [false, true, true]
        );
        let mut times = [Some([10, 20]); 7];
        times[3] = Some([20, 10]);
        times[4] = Some([20, 10]);
        times[5] = Some([10, 10]);
        times[6] = None;
        let measured = Policy::Measured([[None; 7], times]);
        for rows in [1, 5, 300] {
            assert_eq!(choose(rows, true, true, true, &fixed), Form::Simd);
            assert_eq!(choose(rows, true, true, false, &measured), Form::Simd);
            // Not measured: the fixed limits.
            let want = choose(rows, false, true, true, &fixed);
            assert_eq!(choose(rows, false, true, true, &measured), want);
        }
        for (rows, tensor) in [(4, false), (5, true), (9, true), (17, false), (999, false)] {
            let form = choose(rows, true, false, true, &measured);
            assert_eq!(form == Form::Tensor, tensor, "{rows}");
        }
        let from = Policy::From([0, 8]);
        for (rows, expert, tensor) in [(7, true, false), (8, true, true), (99, false, false)] {
            let form = choose(rows, expert, true, true, &from);
            assert_eq!(form == Form::Tensor, tensor, "{rows}");
        }
    }

    #[test]
    fn recurrence_rows_are_explicit() {
        assert_eq!(scan_rows("1"), Some(1));
        assert_eq!(scan_rows("0"), Some(u32::MAX));
        for bad in ["", "-1", "4097", "64 ", "auto"] {
            assert_eq!(scan_rows(bad), None, "{bad}");
        }
    }
    #[test]
    fn limits_are_explicit() {
        assert_eq!(limits("measure"), Some(None));
        assert_eq!(limits("fixed"), Some(Some(Policy::Fixed)));
        assert_eq!(limits("4,0"), Some(Some(Policy::From([4, 0]))));
        for bad in ["", "4", "4,", "-1,2", "1,2,3", "4097,1", "off"] {
            assert_eq!(limits(bad), None, "{bad}");
        }
    }

    const SMALL: Sample = Sample {
        dense: [64, 64],
        expert: [64, 128],
        bank: 7,
    };

    /// Everything that a measurement reads or writes lies in its arena and
    /// bank, and its records name every job once.
    #[test]
    fn a_measurement_stays_inside_its_memory() {
        for sample in [SAMPLE, SMALL] {
            let at = sample.places();
            for rows in MEASURED {
                let [jobs, k] = [Sample::jobs(rows), sample.expert[0]];
                for (expert, inputs, outputs, k) in [
                    (false, rows.next_multiple_of(32), rows, sample.dense[0]),
                    (true, (jobs.div_ceil(10)).next_multiple_of(32), jobs, k),
                ] {
                    assert!(inputs * k / 4 <= at.steps, "{rows}");
                    assert!(at.steps + inputs * k / 32 <= at.records);
                    for form in [Form::Simd, Form::Tensor] {
                        let (name, groups, threads, p) =
                            sample.launch(rows, expert, form, ALL).unwrap();
                        assert_eq!(name.ends_with("_tensor"), form == Form::Tensor);
                        assert_eq!(name.contains("_wide"), rows > NARROW);
                        assert_eq!(threads, if form == Form::Tensor { 32 } else { 64 });
                        assert!(p[1] + outputs * p[6] <= at.end);
                        if expert {
                            assert!(groups / (p[5] / 64) * 10 <= at.table - at.records);
                        }
                    }
                }
                let words = sample.records(rows);
                assert_eq!(words.len() as u32, at.output - at.records);
                let (records, table) = words.split_at(1024 * 10);
                let mut seen = vec![0; jobs as usize];
                for (i, r) in records.chunks(10).enumerate().filter(|(_, r)| r[1] != 0) {
                    let (expert, count) = (r[0] as usize, r[1] as usize);
                    assert!(count <= 8 && r[0] < sample.bank);
                    let rank = i - table[expert] as usize;
                    assert!(rank * 8 + count <= table[512 + expert] as usize);
                    r[2..2 + count].iter().for_each(|&j| seen[j as usize] += 1);
                }
                assert!(seen.iter().all(|&n| n == 1), "{rows}");
            }
        }
    }

    #[test]
    fn a_measurement_takes_medians_and_ends_in_time() {
        let run = |limit: usize, fail: bool| {
            let count = std::cell::Cell::new(0);
            let time = |expert: bool, call: &Call| {
                let n = count.replace(count.get() + 1);
                if fail && n == 30 {
                    return Err(());
                }
                let tensor = call.0.ends_with("_tensor");
                // The first pair and single late runs are far off.
                let late = if n % 12 < 2 || n % 12 > 9 { 1000 } else { 0 };
                Ok(late + 20 + u64::from(tensor != expert))
            };
            measure_with(&SMALL, ALL, |_| Ok(()), time, || count.get() < limit)
        };
        let all = run(usize::MAX, false).unwrap();
        assert_eq!(all, [[Some([20, 21]); 7], [Some([21, 20]); 7]]);
        // 30 launches are two whole products and half of the third.
        let some = run(30, false).unwrap();
        assert_eq!(some[0][..2], [Some([20, 21]), None]);
        assert_eq!(some[1][..2], [Some([21, 20]), None]);
        assert_eq!(run(0, false), Ok(Times::default()));
        assert_eq!(run(usize::MAX, true), Err(()));
        // Without tensor operations there is nothing to compare.
        let none = measure_with(
            &SMALL,
            DENSE,
            |_| Ok(()),
            |_, _| -> Result<u64, ()> { panic!("no launch") },
            || true,
        );
        assert_eq!(none, Ok(Times::default()));
        assert!(describe(&Policy::Measured(some)).starts_with("measured_us,dense,1:0/0,2:-"));
    }

    /// Small products, to see that every launch of a measurement works.
    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "requires idle native GPU"]
    fn native_measurement() {
        let source = include_bytes!(concat!(env!("OUT_DIR"), "/segment.metal"));
        let gpu = moenet_accelerator::Device::open("metal", 0, source).unwrap();
        let tensor = std::cell::Cell::new(false);
        let budget = std::time::Duration::from_secs(600);
        let times = measure_on(gpu, &SMALL, ALL, budget, &tensor).unwrap();
        assert!(times.iter().flatten().all(Option::is_some), "{times:?}");
        eprintln!("{}", describe(&Policy::Measured(times)));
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
                let mut q = p;
                for kind in [0, 1, 30] {
                    (q[4], q[7]) = (40, kind);
                    let want = ("apple_float", n.div_ceil(8) * rows.div_ceil(8), 256);
                    let want = (n <= 32768).then_some(want);
                    assert_eq!(dense(&q, FLOAT, false, Form::Simd, 0), want);
                    assert_eq!(dense(&q, ALL & !FLOAT, false, Form::Simd, 0), None);
                }
                let thin = dense(&p, ALL, false, Form::Tensor, u64::MAX).unwrap();
                assert_eq!(thin, ("apple_thin", tiles * rows.div_ceil(8), 64));
                if n % 64 != 0 {
                    assert_eq!(dense(&p, ALL, true, Form::Simd, u64::MAX), None);
                    continue;
                }
                for (bits, form, name, tile, threads) in [
                    (ALL & !WIDE, Form::Simd, "apple_dense", 8, 64),
                    (ALL & !WIDE, Form::Tensor, "apple_dense_tensor", 16, 32),
                    (ALL, Form::Simd, "apple_dense_wide", 32, 64),
                    (ALL, Form::Tensor, "apple_dense_wide_tensor", 32, 32),
                ] {
                    if tile == 32 && rows <= NARROW {
                        continue;
                    }
                    let want = Some((name, tiles * rows.div_ceil(tile), threads));
                    assert_eq!(dense(&p, bits, true, form, u64::MAX), want);
                    if rows <= NARROW {
                        assert_eq!(dense(&p, ALL, true, form, u64::MAX), want);
                    }
                }
            }
        }
    }

    #[test]
    fn padded_rows_stay_inside_the_arena() {
        let mut p = params(64, 64, 5, 8);
        p[2] = 100;
        let end = 100 + 16 * 16;
        let name = |p: &[u32], arena| dense(p, ALL, true, Form::Tensor, arena).unwrap().0;
        assert_eq!(name(&p, end), "apple_dense_tensor");
        assert_eq!(name(&p, end - 1), "apple_dense");
        // 17 and more rows of a wide tile are read as 32, fewer as 16.
        for (rows, read) in [(33, 48), (49, 64)] {
            p[13] = rows;
            let end = 100 + read * 16;
            assert_eq!(name(&p, end), "apple_dense_wide_tensor");
            assert_eq!(name(&p, end - 1), "apple_dense_wide");
        }
        p[2] = u32::MAX;
        assert!(!padded(p[2], 4096, 4096, 16, u64::from(u32::MAX)));
    }

    #[test]
    fn other_products_stay_with_the_general_kernels() {
        let good = params(64, 64, 4, 8);
        for (at, value) in [
            (4, 48),
            (4, 0),
            (7, 29),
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
                for (form, threads) in [(Form::Simd, 64), (Form::Tensor, 32)] {
                    let end = if threads == 32 { "_tensor" } else { "" };
                    for (bits, table) in [(ALL, true), (ALL, false), (ALL & !WIDE, true)] {
                        let wide = rows > 16 && table && bits & WIDE != 0;
                        let middle = if wide { "_wide" } else { "" };
                        let (name, groups, t) = expert(&p, bits, table, form).unwrap();
                        assert_eq!(name, format!("apple_expert{middle}{end}"));
                        assert_eq!((groups, t), (32 * records, threads));
                    }
                }
                p[5] = 2080;
                assert_eq!(expert(&p, ALL, true, Form::Simd), None);
            }
        }
    }

    #[test]
    fn value_groups_cover_every_chunk() {
        for rows in 1..=256u32 {
            for chunks in 1..=32u32 {
                let span = value_span(rows, chunks);
                // Group `part` starts at `part * span`.
                let parts = chunks.div_ceil(span);
                assert!((parts - 1) * span < chunks && parts * span >= chunks);
                // Groups that don't hold every chunk hold one, for attn_gather.
                assert!(span == chunks || span == 1);
            }
        }
    }
}
