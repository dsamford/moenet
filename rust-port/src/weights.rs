//! Little-endian GGUF weight rows and the native CPU reference products.
//! The last matrix dimension indexes experts. Products keep their native
//! rounding points, including the separate FP4-decoded diagnostic path.
use crate::{grouped, iq2, kquant, Result};
use std::fmt;
use std::sync::{Arc, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    Q8_0,
    MxFp4,
    Q4K,
    Q5K,
    Q6K,
    IQ2XXS,
    IQ2XS,
    IQ2S,
    IQ1S,
    IQ4XS,
    /// One scale per 128 columns, see [crate::grouped].
    Int8Rotated,
    Int8Group,
    Uint2Group,
}

impl DType {
    /// GGML K and IQ superblocks encode exactly 256 consecutive weights.
    pub(crate) fn k_bytes(self) -> Option<usize> {
        match self {
            Self::Q4K => Some(144),
            Self::Q5K => Some(176),
            Self::Q6K => Some(210),
            Self::IQ2XXS => Some(66),
            Self::IQ2XS => Some(74),
            Self::IQ2S => Some(82),
            Self::IQ1S => Some(50),
            Self::IQ4XS => Some(136),
            _ => None,
        }
    }

    fn k_dot(self, bytes: &[u8], input: &[iq2::Q8K], ggml: bool) -> f32 {
        if ggml {
            return match self {
                Self::Q4K | Self::Q5K | Self::Q6K => kquant::ggml_dot(self, bytes, input),
                _ => iq2::ggml_dot(self, bytes, input),
            };
        }
        match self {
            Self::Q4K | Self::Q5K | Self::Q6K => kquant::dot(self, bytes, input),
            _ => iq2::dot(self, bytes, input),
        }
    }
}

pub fn row_bytes(kind: DType, k: usize) -> Result<usize> {
    if k == 0 {
        return Err("empty weight row".into());
    }
    let (count, bytes) = match kind {
        DType::F32 => (k, 4),
        DType::F16 | DType::BF16 => (k, 2),
        DType::Q8_0 | DType::MxFp4 if !k.is_multiple_of(32) => {
            return Err("quantized row width must be a multiple of 32".into());
        }
        DType::Q8_0 => (k / 32, 34),
        DType::MxFp4 => (k / 32, 17),
        DType::Int8Rotated | DType::Int8Group | DType::Uint2Group => {
            if !k.is_multiple_of(grouped::GROUP) {
                return Err("grouped row widths must be multiples of 128".into());
            }
            let size = grouped::block_bytes(kind).ok_or("unknown group format")?;
            (k / grouped::GROUP, size)
        }
        _ => {
            if !k.is_multiple_of(256) {
                return Err("K and IQ row widths must be multiples of 256".into());
            }
            (k / 256, kind.k_bytes().ok_or("unknown block format")?)
        }
    };
    count
        .checked_mul(bytes)
        .ok_or_else(|| "weight row byte count overflow".into())
}

pub fn half_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exponent = u32::from(h >> 10) & 31;
    let mantissa = u32::from(h & 1023);
    if exponent == 0 {
        let value = mantissa as f32 / 16_777_216.0;
        return f32::from_bits(sign | value.to_bits());
    }
    let exp = if exponent == 31 { 255 } else { exponent + 112 };
    f32::from_bits(sign | (exp << 23) | (mantissa << 13))
}

/// GGML's BF16 matrix path rounds the right-hand operand as well.
#[inline]
pub(crate) fn round_bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
}

/// Round once to binary16, nearest with ties to even. Cache entries retain
/// negative zero. NaNs use the same canonical payload as tensors.hpp.
pub fn f32_to_half(value: f32) -> u16 {
    let sign = ((value.to_bits() >> 16) & 0x8000) as u16;
    let bits = value.to_bits() & 0x7fff_ffff;
    if bits > 0x7f80_0000 {
        return sign | 0x7e00;
    }
    if bits >= 0x477f_f000 {
        return sign | 0x7c00;
    }
    let exponent = bits >> 23;
    if exponent < 102 {
        return sign;
    }
    let (m, shift) = if exponent < 113 {
        ((bits & 0x7f_ffff) | 0x80_0000, 126 - exponent)
    } else {
        (bits - (112 << 23), 13)
    };
    let kept = m >> shift;
    let halfway = 1 << (shift - 1);
    let rest = m & ((1 << shift) - 1);
    let up = rest > halfway || (rest == halfway && kept & 1 != 0);
    sign | (kept + u32::from(up)) as u16
}

// Codes use twice the E2M1 value, with the factor 1/2 in the block scale.
pub(crate) const MX: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

pub(crate) fn mx_scale(e: u8) -> f32 {
    f32::from_bits(if e < 2 {
        0x0020_0000 << e
    } else {
        u32::from(e - 1) << 23
    })
}

fn read_half(bytes: &[u8]) -> f32 {
    half_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn reserve<T>(count: usize) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| "CPU reference allocation failed".to_string())?;
    Ok(out)
}

/// One INT8 step per 32 adjacent inputs. Concatenating whole rows preserves
/// the boundaries. Multiplication by the rounded reciprocal is intentional.
pub fn quantize(x: &[f32]) -> Result<(Vec<i8>, Vec<f32>)> {
    if x.is_empty() || !x.len().is_multiple_of(32) {
        return Err("expected whole blocks of 32 activations".into());
    }
    let mut codes = reserve(x.len())?;
    let mut scales = reserve(x.len() / 32)?;
    for block in x.chunks_exact(32) {
        let mut max = 0.0f32;
        for v in block {
            if !v.is_finite() {
                return Err("nonfinite activation".into());
            }
            max = max.max(v.abs());
        }
        let step = max / 127.0;
        let (d, inv) = if step < f32::MIN_POSITIVE {
            (0., 0.)
        } else {
            (step, 1.0 / step)
        };
        scales.push(d);
        codes.extend(block.iter().map(|v| (v * inv).round_ties_even() as i8));
    }
    Ok((codes, scales))
}

#[derive(Clone)]
enum Encoded {
    Owned(Arc<Vec<u8>>),
    #[cfg(feature = "mapped")]
    View {
        owner: Arc<moenet_checkpoint_map::Mapping>,
        span: std::ops::Range<usize>,
    },
}

impl std::ops::Deref for Encoded {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v,
            #[cfg(feature = "mapped")]
            Self::View { owner, span } => &owner.bytes()[span.clone()],
        }
    }
}

/// The encoded bytes are immutable and shared by clones. Exponent checks
/// are lazy, so INT8 runs never scan the expert bank at load time.
#[derive(Clone)]
pub struct Weight {
    pub(crate) ggml: bool,
    kind: DType,
    k: usize,
    n: usize,
    m: usize,
    stride: usize,
    data: Encoded,
    fp4_ok: Arc<Vec<OnceLock<bool>>>,
}

impl fmt::Debug for Weight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Weight")
            .field("kind", &self.kind)
            .field("shape", &self.shape())
            .finish()
    }
}

impl Weight {
    pub fn new(kind: DType, k: usize, n: usize, m: usize, data: Vec<u8>) -> Result<Self> {
        Self::from_encoded(kind, k, n, m, Encoded::Owned(Arc::new(data)))
    }

    #[cfg(feature = "mapped")]
    pub(crate) fn mapped(
        kind: DType,
        shape: (usize, usize, usize),
        owner: &Arc<moenet_checkpoint_map::Mapping>,
        offset: u64,
        len: u64,
    ) -> Result<Self> {
        let (lo, hi) = crate::resident::view(offset, len, owner.bytes().len() as u64)
            .ok_or("mapped tensor exceeds file")?;
        Self::from_encoded(
            kind,
            shape.0,
            shape.1,
            shape.2,
            Encoded::View {
                owner: Arc::clone(owner),
                span: lo..hi,
            },
        )
    }

    fn from_encoded(kind: DType, k: usize, n: usize, m: usize, data: Encoded) -> Result<Self> {
        let stride = row_bytes(kind, k)?;
        let bytes = stride.checked_mul(n).and_then(|v| v.checked_mul(m));
        if n == 0 || m == 0 || bytes != Some(data.len()) {
            return Err("invalid weight shape or encoded byte count".into());
        }
        let mut fp4_ok = Vec::new();
        if kind == DType::MxFp4 {
            fp4_ok = reserve(m)?;
            fp4_ok.resize_with(m, OnceLock::new);
        }
        Ok(Self {
            ggml: false,
            kind,
            k,
            n,
            m,
            stride,
            data,
            fp4_ok: Arc::new(fp4_ok),
        })
    }

    #[cfg(feature = "mapped")]
    pub(crate) fn mapped_data(&self) -> Option<&[u8]> {
        match &self.data {
            Encoded::View { .. } => Some(&self.data),
            Encoded::Owned(_) => None,
        }
    }

    /// Original contiguous GGUF bytes, with the borrow tied to the file view or owned tensor.
    /// Native backends copy/repack them synchronously and must never retain the pointer.
    pub fn encoded(&self) -> &[u8] {
        &self.data
    }

    pub fn kind(&self) -> DType {
        self.kind
    }
    pub(crate) fn into_buffer(self) -> Vec<u8> {
        match self.data {
            Encoded::Owned(v) => Arc::into_inner(v).unwrap_or_default(),
            #[cfg(feature = "mapped")]
            Encoded::View { .. } => Vec::new(),
        }
    }
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.k, self.n, self.m)
    }

    pub(crate) fn matrix_bytes(&self, matrix: usize) -> Result<&[u8]> {
        let len = self.data.len() as u64;
        let (start, end) =
            crate::resident::matrix(0, len, matrix as u64, (self.stride * self.n) as u64, len)
                .ok_or("matrix index outside tensor")?;
        Ok(&self.data[start..end])
    }

    /// Decode a single row without materializing an embedding table.
    pub fn row(&self, matrix: usize, row: usize) -> Result<Vec<f32>> {
        if row >= self.n {
            return Err("row outside weight matrix".into());
        }
        let bytes = &self.matrix_bytes(matrix)?[row * self.stride..(row + 1) * self.stride];
        let mut out = reserve(self.k)?;
        match self.kind {
            DType::MxFp4 => {
                for b in bytes.chunks_exact(17) {
                    let d = mx_scale(b[0]);
                    for shift in [0, 4] {
                        out.extend(
                            b[1..]
                                .iter()
                                .map(|v| d * f32::from(MX[((v >> shift) & 15) as usize])),
                        );
                    }
                }
            }
            DType::Q8_0 => {
                for b in bytes.chunks_exact(34) {
                    let d = read_half(b);
                    out.extend(b[2..].iter().map(|v| d * f32::from(*v as i8)));
                }
            }
            DType::Q4K | DType::Q5K | DType::Q6K => kquant::decode(self.kind, bytes, &mut out),
            DType::F32 | DType::F16 | DType::BF16 => self.copy_floats(bytes, &mut out),
            DType::Int8Rotated | DType::Int8Group | DType::Uint2Group => {
                grouped::decode(self.kind, bytes, &mut out);
            }
            _ => iq2::decode(self.kind, bytes, &mut out),
        }
        finite_output(out)
    }

    /// Unquantized norms, biases, and stream mixing tensors.
    pub fn floats(&self) -> Result<Vec<f32>> {
        if !matches!(self.kind, DType::F32 | DType::F16 | DType::BF16) {
            return Err("expected an unquantized tensor".into());
        }
        let mut out = reserve(self.k * self.n * self.m)?;
        self.copy_floats(&self.data, &mut out);
        finite_output(out)
    }

    fn copy_floats(&self, bytes: &[u8], out: &mut Vec<f32>) {
        match self.kind {
            DType::F32 => out.extend(
                bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            ),
            DType::F16 => out.extend(bytes.chunks_exact(2).map(read_half)),
            DType::BF16 => out.extend(
                bytes
                    .chunks_exact(2)
                    .map(|b| f32::from_le_bytes([0, 0, b[0], b[1]])),
            ),
            _ => unreachable!("quantized rows are decoded separately"),
        }
    }

    /// The FP4 diagnostic path needs a row factor that puts all nonzero
    /// weights within 17 exponent steps. A single failing row disqualifies
    /// the entire matrix, without changing the other experts.
    pub fn uses_nvfp4(&self, matrix: usize) -> Result<bool> {
        let bytes = self.matrix_bytes(matrix)?;
        if self.kind != DType::MxFp4 {
            return Ok(false);
        }
        Ok(*self.fp4_ok[matrix].get_or_init(|| {
            bytes.chunks_exact(self.stride).all(|row| {
                let (mut lo, mut hi) = (u8::MAX, 0u8);
                for b in row.chunks_exact(17) {
                    if b[1..].iter().any(|v| v & 0x77 != 0) {
                        lo = lo.min(b[0]);
                        hi = hi.max(b[0]);
                    }
                }
                hi.saturating_sub(lo) <= 17
            })
        }))
    }

    /// Apply one matrix to each concatenated activation row. `fp4` requests
    /// the CPU emulation of the optional NVFP4 expert path, never hardware.
    pub fn linear(&self, x: &[f32], matrix: usize, fp4: bool) -> Result<Vec<f32>> {
        let bytes = self.matrix_bytes(matrix)?;
        if x.is_empty() || !x.len().is_multiple_of(self.k) {
            return Err("incomplete linear input rows".into());
        }
        if self.ggml && !fp4 && matches!(self.kind, DType::Q8_0 | DType::MxFp4) {
            return finite_output(crate::ggml_dot::linear(
                self.kind,
                bytes,
                self.stride,
                self.k,
                x,
            )?);
        }
        let rows = x.len() / self.k;
        let mut out = reserve(
            rows.checked_mul(self.n)
                .ok_or("linear output size overflow")?,
        )?;
        if fp4 && self.uses_nvfp4(matrix)? {
            for input in x.chunks_exact(self.k) {
                let rounded = NvInput::new(input)?;
                out.extend(bytes.chunks_exact(self.stride).map(|w| rounded.dot(w)));
            }
        } else if self.kind.k_bytes().is_some() {
            for input in x.chunks_exact(self.k) {
                let q = iq2::quantize(input)?;
                self.project_rows(&mut out, bytes, |w| self.kind.k_dot(w, &q, self.ggml));
            }
        } else if grouped::block_bytes(self.kind).is_some() {
            for input in x.chunks_exact(self.k) {
                let (a, d) = grouped::quantize(input, self.kind == DType::Int8Rotated)?;
                self.project_rows(&mut out, bytes, |w| grouped::dot(self.kind, w, &a, &d));
            }
        } else if matches!(self.kind, DType::Q8_0 | DType::MxFp4) {
            let (codes, scales) = quantize(x)?;
            for (a, d) in codes
                .chunks_exact(self.k)
                .zip(scales.chunks_exact(self.k / 32))
            {
                self.project_rows(&mut out, bytes, |w| dot_codes(self.kind, w, a, d));
            }
        } else {
            if !x.iter().all(|v| v.is_finite()) {
                return Err("nonfinite activation".into());
            }
            let rounded;
            let x = if self.ggml && self.kind == DType::BF16 {
                rounded = x.iter().copied().map(round_bf16).collect::<Vec<_>>();
                &rounded[..]
            } else {
                x
            };
            for input in x.chunks_exact(self.k) {
                if self.ggml {
                    self.project_rows(&mut out, bytes, |w| {
                        crate::ggml_dot::floats(self.kind, w, input)
                    });
                } else {
                    self.project_rows(&mut out, bytes, |w| dot_floats(self.kind, w, input));
                }
            }
        }
        finite_output(out)
    }

    // Each job writes disjoint output channels. No cross-thread reductions.
    #[inline]
    fn project_rows(&self, out: &mut Vec<f32>, bytes: &[u8], dot: impl Fn(&[u8]) -> f32 + Sync) {
        append_rows(out, bytes, self.stride, dot)
    }
}

#[inline]
pub(crate) fn append_rows(
    out: &mut Vec<f32>,
    bytes: &[u8],
    stride: usize,
    dot: impl Fn(&[u8]) -> f32 + Sync,
) {
    #[cfg(feature = "parallel")]
    if bytes.len() >= 256 * 1024 && bytes.len() / stride >= 64 && crate::cpu_pool::active() {
        use rayon::prelude::*;
        let start = out.len();
        out.resize(start + bytes.len() / stride, 0.);
        let grain = (64 * 1024 / stride).max(4);
        out[start..]
            .par_iter_mut()
            .zip(bytes.par_chunks_exact(stride))
            .with_min_len(grain)
            .for_each(|(v, row)| *v = dot(row));
        return;
    }
    out.extend(bytes.chunks_exact(stride).map(dot));
}

type Codes = (Vec<i8>, Vec<f32>);

/// An expert row is shared by all top-k jobs, even across CPU helper lanes.
/// A mixed bank can require both encodings. Never apply the FP4 exception
/// from one expert to its neighbors.
pub(crate) struct LatentRow<'a> {
    x: &'a [f32],
    ggml: OnceLock<Result<crate::ggml_dot::Input>>,
    int8: OnceLock<Result<Codes>>,
    q8_k: OnceLock<Result<Vec<iq2::Q8K>>>,
    fp4: OnceLock<Result<NvInput>>,
    // [plain, rotated], one step per 128 values.
    grouped: [OnceLock<Result<Codes>>; 2],
}
impl<'a> LatentRow<'a> {
    pub(crate) fn new(x: &'a [f32]) -> Self {
        Self {
            x,
            ggml: OnceLock::new(),
            int8: OnceLock::new(),
            q8_k: OnceLock::new(),
            fp4: OnceLock::new(),
            grouped: [OnceLock::new(), OnceLock::new()],
        }
    }
    pub(crate) fn project(&self, w: &Weight, expert: usize, fp4: bool) -> Result<Vec<f32>> {
        if self.x.len() != w.k {
            return Err("wrong expert input width".into());
        }
        if w.ggml && !fp4 && matches!(w.kind, DType::Q8_0 | DType::MxFp4) {
            let activation = self
                .ggml
                .get_or_init(|| crate::ggml_dot::Input::new(self.x))
                .as_ref()
                .map_err(Clone::clone)?;
            return finite_output(activation.project(
                w.kind,
                w.matrix_bytes(expert)?,
                w.stride,
                w.k,
            )?);
        }
        if matches!(w.kind, DType::F32 | DType::F16 | DType::BF16) {
            return w.linear(self.x, expert, false);
        }
        let bytes = w.matrix_bytes(expert)?;
        let mut out = reserve(w.n)?;
        if w.kind.k_bytes().is_some() {
            let q = self
                .q8_k
                .get_or_init(|| iq2::quantize(self.x))
                .as_ref()
                .map_err(Clone::clone)?;
            w.project_rows(&mut out, bytes, |r| w.kind.k_dot(r, q, w.ggml));
        } else if grouped::block_bytes(w.kind).is_some() {
            let rotated = w.kind == DType::Int8Rotated;
            let (a, d) = self.grouped[usize::from(rotated)]
                .get_or_init(|| grouped::quantize(self.x, rotated))
                .as_ref()
                .map_err(Clone::clone)?;
            w.project_rows(&mut out, bytes, |r| grouped::dot(w.kind, r, a, d));
        } else if fp4 && w.uses_nvfp4(expert)? {
            let nv = self
                .fp4
                .get_or_init(|| NvInput::new(self.x))
                .as_ref()
                .map_err(Clone::clone)?;
            out.extend(bytes.chunks_exact(w.stride).map(|r| nv.dot(r)));
        } else {
            let (a, d) = self
                .int8
                .get_or_init(|| quantize(self.x))
                .as_ref()
                .map_err(Clone::clone)?;
            w.project_rows(&mut out, bytes, |r| dot_codes(w.kind, r, a, d));
        }
        finite_output(out)
    }
}

fn finite_output(out: Vec<f32>) -> Result<Vec<f32>> {
    if !out.iter().all(|v| v.is_finite()) {
        return Err("nonfinite weight or projection result".into());
    }
    Ok(out)
}

fn dot_floats(kind: DType, bytes: &[u8], x: &[f32]) -> f32 {
    fn dot(w: impl Iterator<Item = f32>, x: &[f32]) -> f32 {
        w.zip(x)
            .fold(0f64, |y, (v, &a)| y + f64::from(v) * f64::from(a)) as f32
    }
    match kind {
        DType::F32 => dot(
            bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            x,
        ),
        DType::F16 => dot(bytes.chunks_exact(2).map(read_half), x),
        DType::BF16 => dot(
            bytes
                .chunks_exact(2)
                .map(|b| f32::from_le_bytes([0, 0, b[0], b[1]])),
            x,
        ),
        _ => unreachable!("quantized rows require input codes"),
    }
}

fn dot_codes(kind: DType, w: &[u8], a: &[i8], d: &[f32]) -> f32 {
    let mut y = 0f64;
    if kind == DType::Q8_0 {
        for ((b, input), &step) in w
            .as_chunks::<34>()
            .0
            .iter()
            .zip(a.as_chunks::<32>().0)
            .zip(d)
        {
            let scale = read_half(b);
            #[cfg(not(feature = "simd"))]
            let s = crate::quant::q8_dot(b, input);
            #[cfg(feature = "simd")]
            let s = crate::packed::sum(crate::packed::q8(b, input));
            y += f64::from(s) * (f64::from(scale) * f64::from(step));
        }
    } else {
        for ((b, input), &step) in w
            .as_chunks::<17>()
            .0
            .iter()
            .zip(a.as_chunks::<32>().0)
            .zip(d)
        {
            #[cfg(not(feature = "simd"))]
            let s = crate::iqdot::mx_dot(b, input, &MX);
            #[cfg(feature = "simd")]
            let s = crate::packed::sum(crate::packed::mx(b, input));
            y += f64::from(s) * (f64::from(mx_scale(b[0])) * f64::from(step));
        }
    }
    y as f32
}

const E2M1: [f64; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
const E4M3: [f64; 127] = {
    let mut values = [0.; 127];
    let mut i = 0;
    while i < 127 {
        values[i] = if i < 8 {
            i as f64 / 512.
        } else {
            (8 + i % 8) as f64 * (1u32 << (i / 8)) as f64 / 1024.
        };
        i += 1;
    }
    values
};

fn nearest(x: f64, grid: &[f64]) -> f64 {
    let i = grid.partition_point(|&v| v < x);
    if i == 0 {
        return grid[0];
    }
    if i == grid.len() {
        return grid[i - 1];
    }
    let (low, high) = (grid[i - 1], grid[i]);
    let (a, b) = (x - low, high - x);
    if a < b || (a == b && i & 1 == 1) {
        low
    } else {
        high
    }
}

struct NvInput {
    values: Vec<f64>,
    step: f32,
}

impl NvInput {
    fn new(x: &[f32]) -> Result<Self> {
        let mut row = 0f32;
        for v in x {
            if !v.is_finite() {
                return Err("nonfinite activation".into());
            }
            row = row.max(v.abs());
        }
        let mut values = reserve(x.len())?;
        values.resize(x.len(), 0f64);
        if row < f32::from_bits((127 - 100) << 23) {
            return Ok(Self { values, step: 0.0 });
        }
        let step = row / (6.0 * 448.0);
        for (input, output) in x.chunks_exact(16).zip(values.chunks_exact_mut(16)) {
            let top = input.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            if top == 0.0 {
                continue;
            }
            let scale = nearest(f64::from(top / (6.0 * step)), &E4M3).max(E4M3[1]);
            let inv = 1.0f32 / (scale as f32 * step);
            for (&x, y) in input.iter().zip(output) {
                *y = nearest(f64::from(x.abs() * inv), &E2M1).copysign(f64::from(x)) * scale;
            }
        }
        Ok(Self { values, step })
    }

    fn dot(&self, bytes: &[u8]) -> f32 {
        let mut sum = 0f32;
        for (b, x) in bytes.chunks_exact(17).zip(self.values.chunks_exact(32)) {
            for half in 0..2 {
                let mut part = 0f64;
                for j in 0..16 {
                    let nibble = (b[j + 1] >> (half * 4)) & 15;
                    part += f64::from(MX[nibble as usize]) * x[half * 16 + j];
                }
                // Reference accumulates a rounded binary32 value every 16 products.
                sum = (f64::from(sum) + part * f64::from(mx_scale(b[0]))) as f32;
            }
        }
        sum * self.step
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_half_roundtrips_except_canonical_nan_payloads() {
        for bits in 0..=u16::MAX {
            let x = half_to_f32(bits);
            let canonical = if bits & 0x7fff > 0x7c00 {
                (bits & 0x8000) | 0x7e00
            } else {
                bits
            };
            assert_eq!(f32_to_half(x), canonical);
        }
        assert_eq!(half_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(half_to_f32(1), 2f32.powi(-24));
        assert_eq!(f32_to_half(2f32.powi(-25)), 0);
        assert_eq!(f32_to_half(-3.0 * 2f32.powi(-25)), 0x8002);
        assert_eq!(f32_to_half(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(f32_to_half(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(f32_to_half(65519.0), 0x7bff);
        assert_eq!(f32_to_half(65520.0), 0x7c00);
    }

    #[test]
    fn floating_matrices_have_ordered_rows_and_double_accumulation() {
        let v = [1f32, -2., 3., 4., -2., 5., 6., 7.];
        for kind in [DType::F32, DType::F16, DType::BF16] {
            let bytes = match kind {
                DType::F32 => v.iter().flat_map(|a| a.to_le_bytes()).collect(),
                DType::F16 => v
                    .iter()
                    .flat_map(|&a| f32_to_half(a).to_le_bytes())
                    .collect(),
                DType::BF16 => v
                    .iter()
                    .flat_map(|a| ((a.to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
                _ => unreachable!(),
            };
            let w = Weight::new(kind, 2, 2, 2, bytes).unwrap();
            assert_eq!(w.floats().unwrap(), v);
            assert_eq!(w.row(1, 0).unwrap(), [-2., 5.]);
            assert_eq!(
                w.linear(&[2., -1., 1., 1.], 0, false).unwrap(),
                [4., 2., -1., 7.]
            );
            assert_eq!(
                w.linear(&[2., -1., 1., 1.], 1, true).unwrap(),
                [-9., 5., 3., 13.]
            );
        }
        let data = [16_777_216f32, 1., -16_777_216.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let w = Weight::new(DType::F32, 3, 1, 1, data).unwrap();
        assert_eq!(w.linear(&[1.; 3], 0, false).unwrap(), [1.]);
    }

    #[test]
    fn activation_ties_negative_codes_and_tiny_steps() {
        let mut x = [f32::MIN_POSITIVE; 64];
        x[..9].copy_from_slice(&[127., 0.5, 1.5, 2.5, -1.5, -2.5, -3.5, 126.5, -127.]);
        let (a, d) = quantize(&x).unwrap();
        assert_eq!(&a[..9], &[127, 0, 2, 2, -2, -2, -4, 126, -127]);
        assert_eq!(d, [1., 0.]);
        assert!(a[32..].iter().all(|&v| v == 0));
        assert!(quantize(&[0.; 31]).is_err());
        assert!(quantize(&[f32::INFINITY; 32]).is_err());
    }

    #[test]
    fn q8_two_signed_blocks_and_independent_input_steps() {
        let mut data = vec![0; 68];
        data[..2].copy_from_slice(&f32_to_half(0.5).to_le_bytes());
        data[2] = 128; // -128
        data[34..36].copy_from_slice(&f32_to_half(-2.).to_le_bytes());
        data[36] = 3;
        let w = Weight::new(DType::Q8_0, 64, 1, 1, data).unwrap();
        let row = w.row(0, 0).unwrap();
        assert_eq!((row[0], row[32]), (-64., -6.));
        let mut x = [0.; 128];
        x[0] = 127.;
        x[32] = -254.;
        x[64] = -127.;
        assert_eq!(w.linear(&x, 0, false).unwrap(), [-6604., 8128.]);
        assert_eq!(w.linear(&x, 0, true).unwrap(), [-6604., 8128.]);
    }

    fn mx(e: u8, pair: u8) -> [u8; 17] {
        let mut b = [0u8; 17];
        b[0] = e;
        b[1] = pair;
        b
    }

    #[test]
    fn mxfp4_uses_separate_nibble_halves_and_binary_scales() {
        assert_eq!(mx_scale(0).to_bits(), 0x0020_0000);
        assert_eq!(mx_scale(1).to_bits(), 0x0040_0000);
        assert_eq!(mx_scale(2), f32::MIN_POSITIVE);
        assert_eq!(mx_scale(255).to_bits(), 0x7f00_0000);
        let w = Weight::new(DType::MxFp4, 32, 1, 1, mx(127, 0xc6).to_vec()).unwrap();
        let row = w.row(0, 0).unwrap();
        assert_eq!((row[0], row[1], row[16]), (4., 0., -2.));
        let mut x = [0f32; 32];
        x[0] = 127.;
        x[16] = 1.5; // ties to INT8 code 2
        assert_eq!(w.linear(&x, 0, false).unwrap(), [504.]);
        assert!(w.floats().is_err());
    }

    #[test]
    fn fp4_input_grids_and_partial_sum_rounding() {
        assert_eq!(E4M3[1], 1. / 512.);
        assert_eq!(E4M3[126], 448.);
        for grid in [&E2M1[..], &E4M3[..]] {
            for (i, pair) in grid.windows(2).enumerate() {
                assert_eq!(nearest((pair[0] + pair[1]) / 2., grid), pair[i % 2]);
            }
        }
        let w = Weight::new(DType::MxFp4, 32, 1, 1, mx(127, 0x46).to_vec()).unwrap();
        let mut x = [0f32; 32];
        x[0] = 6. * 448.; // unit row step
        x[16] = -2.5;
        x[17] = 6.; // second half scale 1, -2.5 rounds to -2
        assert_eq!(w.linear(&x, 0, true).unwrap(), [4. * 2688. - 4.]);
        assert_eq!(w.linear(&x, 0, false).unwrap(), [4. * 2688.]);
        assert_eq!(w.linear(&[2f32.powi(-101); 32], 0, true).unwrap(), [0.]);
        // Three half-block sums 2^24, 1, -2^24. A single final cast yields 1.
        let mut values = vec![0.; 64];
        values[0] = 16_777_216.;
        values[16] = 1.;
        values[32] = -16_777_216.;
        let a = NvInput { values, step: 1. };
        assert_eq!(a.dot(&[mx(128, 0x11), mx(128, 1)].concat()), 0.);
    }

    #[test]
    fn exception_is_per_matrix_and_excludes_signed_zero_blocks() {
        let data = [
            mx(127, 1),
            mx(144, 1),
            mx(127, 1),
            mx(251, 0x88),
            mx(127, 1),
            mx(127, 1),
            mx(127, 1),
            mx(145, 1),
        ]
        .concat();
        let w = Weight::new(DType::MxFp4, 64, 2, 2, data).unwrap();
        assert!(w.uses_nvfp4(0).unwrap());
        assert!(!w.uses_nvfp4(1).unwrap());
        let mut x = [0.; 64];
        x[0] = 6. * 448.;
        x[32] = 1.;
        let shared = LatentRow::new(&x);
        for id in [0, 1, 1, 0] {
            assert_eq!(
                shared.project(&w, id, true).unwrap(),
                w.linear(&x, id, true).unwrap()
            );
        }
        assert!(shared.fp4.get().is_some() && shared.int8.get().is_some());
        assert_eq!(
            w.linear(&x, 1, true).unwrap(),
            w.linear(&x, 1, false).unwrap()
        );
    }

    #[test]
    fn reject_bad_extents_data_and_nonfinite_arithmetic() {
        assert!(row_bytes(DType::F32, usize::MAX).is_err());
        assert!(row_bytes(DType::Q8_0, usize::MAX - 31).is_err());
        assert!(Weight::new(DType::F16, 1, usize::MAX, 2, vec![]).is_err());
        assert!(Weight::new(DType::F16, 1, 0, 1, vec![]).is_err());
        assert!(Weight::new(DType::MxFp4, 31, 1, 1, vec![0; 17]).is_err());
        assert!(Weight::new(DType::MxFp4, 32, 1, 1, vec![0; 18]).is_err());
        let w = Weight::new(DType::MxFp4, 32, 1, 1, mx(127, 2).to_vec()).unwrap();
        assert!(w.row(1, 0).is_err());
        assert!(w.row(0, 1).is_err());
        assert!(w.linear(&[0.; 32], 1, true).is_err());
        assert!(w.linear(&[0.; 33], 0, false).is_err());
        assert!(w.linear(&[], 0, false).is_err());
        assert!(w.linear(&[f32::NAN; 32], 0, true).is_err());
        let w = Weight::new(DType::F16, 1, 1, 1, vec![0, 0x7c]).unwrap();
        assert!(w.floats().is_err());
        assert!(w.linear(&[0.], 0, false).is_err());
    }
}

#[cfg(test)]
#[path = "precision_tests.rs"]
mod precision_tests;
