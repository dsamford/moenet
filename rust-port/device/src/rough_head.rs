//! The MTP drafter's 2-bit output matrix. It only ranks tokens: the ten best
//! get their exact score from the full matrix, so a guess differs from the
//! full head's only if that token is missing among the ten.
use super::*;
use moenet_reference::{rad::Rad, weights::Weight};

const CANDIDATES: u32 = 10;
const COLUMNS: usize = 512;
const PANEL: usize = 256;
/// Words of one group of 128 inputs for one token.
const WORDS: usize = 9;

/// Read and repack the matrix. Codes and scales keep their values.
pub(super) fn read(path: &Path, vocab: usize, width: usize) -> Result<Vec<u32>> {
    words(&Rad::open(path)?.draft_head(vocab, width)?)
}

/// Device bytes of the repacked matrix.
pub(super) fn bytes(vocab: usize, width: usize) -> u64 {
    (vocab * (width / 128) * WORDS * 4) as u64
}

pub(super) fn words(w: &Weight) -> Result<Vec<u32>> {
    eprintln!(
        "draft_head,two_bit,sha256,{:x}",
        Sha256::digest(w.encoded())
    );
    pack(w)
}

/// Code 4m+k of a word moves from bit 2(4m+k) to bit 2(m+4k). A mask then
/// yields four consecutive codes in one step.
fn spread(v: u32) -> u32 {
    (0..16).fold(0, |out, i| {
        out | (v >> (2 * i) & 3) << (2 * (i / 4 + i % 4 * 4))
    })
}

fn pack(w: &Weight) -> Result<Vec<u32>> {
    let (k, n, m) = w.shape();
    if w.kind() != DType::Uint2Group || m != 1 || !k.is_multiple_of(128) {
        return Err("invalid 2-bit matrix".into());
    }
    let groups = k / 128;
    // 44 sums share the scratch memory with the reduction.
    if groups > 64 || !n.is_multiple_of(COLUMNS) || n > VOCAB as usize {
        return Err("unsupported 2-bit matrix size".into());
    }
    let mut out = vec![0; n * groups * WORDS];
    for (i, b) in w.encoded().as_chunks::<35>().0.iter().enumerate() {
        let (column, g) = (i / groups, i % groups);
        let at = (column / PANEL * groups + g) * WORDS * PANEL + column % PANEL;
        for (j, c) in b[3..].as_chunks::<4>().0.iter().enumerate() {
            out[at + j * PANEL] = spread(u32::from_le_bytes(*c));
        }
        out[at + 8 * PANEL] = u32::from_le_bytes([b[0], b[1], b[2], 0]);
    }
    Ok(out)
}

pub(super) struct RoughHead {
    buffer: u32,
    launches: u32,
    groups: u32,
}
impl RoughHead {
    /// False if this device packs the full matrix in a way `pick` can't read.
    pub(super) fn supported(ctx: &Engine) -> bool {
        #[cfg(feature = "cuda")]
        if ctx.matrix && matches!(&ctx.gpu, Gpu::Cuda(_)) {
            return false;
        }
        let _ = ctx;
        true
    }
    pub(super) fn new(ctx: &mut Engine, full: &Matrix, words: &[u32]) -> Result<Self> {
        let groups = full.k / 128;
        if !Self::supported(ctx) {
            return Err("the 2-bit draft matrix does not read CUDA's packed layout yet".into());
        }
        if !is_int8(full.kind)
            || full.banks.len() != 1
            || !full.k.is_multiple_of(128)
            || words.len() != full.n as usize * groups as usize * WORDS
        {
            return Err("the draft matrices do not match".into());
        }
        let buffer = ctx.gpu.alloc_weight(words.len() * 4)?;
        let chunk = (16 << 20) / 4;
        for (i, part) in words.chunks(chunk).enumerate() {
            let bytes: Vec<u8> = part.iter().flat_map(|v| v.to_le_bytes()).collect();
            ctx.gpu.write(buffer, i * chunk * 4, &bytes)?;
        }
        Ok(Self {
            buffer,
            launches: full.n / COLUMNS as u32,
            groups,
        })
    }

    /// One row. `tmp` needs room for all pairs, `dst` for a pick record.
    pub(super) fn pick(
        &self,
        ctx: &mut Engine,
        full: &Matrix,
        input: u32,
        tmp: u32,
        dst: u32,
        tokens: u32,
    ) -> Result<()> {
        let s = ctx.s;
        let pairs = self.launches * CANDIDATES;
        let ids = tmp + pairs * 2;
        let scores = ids + CANDIDATES;
        ctx.op(
            "pack_rotated",
            self.groups.div_ceil(8),
            &[input, s.codes, s.scales, self.groups, 0],
        )?;
        let head = if ctx.gpu.apple() & crate::driver::metal::HEAD != 0 {
            "apple_rough_head"
        } else {
            "rough_head"
        };
        ctx.launch(
            head,
            self.launches,
            256,
            self.buffer,
            &[s.codes, s.scales, tmp, self.groups],
        )?;
        ctx.op("rough_merge", 1, &[tmp, pairs, ids])?;
        // The full matrix has its own input step.
        ctx.pack_input(full, input, 1)?;
        let (exact, threads) = crate::driver::metal::candidate(full.apple_packed);
        ctx.launch(
            exact,
            CANDIDATES,
            threads,
            full.banks[0].buffer,
            &[
                s.codes,
                s.scales,
                ids,
                scores,
                full.k / 32,
                u32::from(full.amd_packed) + 2 * u32::from(full.intel_packed),
                0,
                full.kind,
            ],
        )?;
        ctx.op("rough_pick", 1, &[ids, scores, dst, tokens])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: u32) -> impl FnMut() -> u32 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            s >> 8
        }
    }
    fn matrix(k: usize, n: usize) -> Weight {
        let mut r = noise(7);
        let mut data = Vec::new();
        for _ in 0..n * k / 128 {
            data.extend((0x1400u16 + (r() % 1024) as u16).to_le_bytes());
            data.push((r() % 4) as u8);
            data.extend((0..32).map(|_| r() as u8));
        }
        Weight::new(DType::Uint2Group, k, n, 1, data).unwrap()
    }

    #[test]
    fn packing_keeps_every_code_scale_and_zero() {
        for (k, n) in [(128, 512), (384, 1024)] {
            let w = matrix(k, n);
            let out = pack(&w).unwrap();
            let groups = k / 128;
            for (c, row) in w.encoded().chunks_exact(groups * 35).enumerate() {
                for (g, b) in row.as_chunks::<35>().0.iter().enumerate() {
                    let at = (c / 256 * groups + g) * 2304 + c % 256;
                    assert_eq!(out[at + 2048].to_le_bytes(), [b[0], b[1], b[2], 0]);
                    for i in 0..128 {
                        let v = out[at + i / 16 * 256];
                        // What the kernel's mask gives for input byte i.
                        let byte = (v >> (2 * (i % 16 / 4)) & 0x0303_0303).to_le_bytes()[i % 4];
                        assert_eq!(byte, b[3 + i / 4] >> (2 * (i % 4)) & 3);
                    }
                }
            }
        }
        assert!(pack(&matrix(128, 256)).is_err());
    }

    /// Full-size vocabulary, short rows. The best ten by the rough matrix
    /// and their exact scores against the processor.
    #[test]
    #[ignore = "requires idle native GPU"]
    fn native_rough_head() -> Result<()> {
        let (k, n) = (512usize, VOCAB as usize);
        let mut e = crate::stage::grouped_tests::engine(16)?;
        let arena = e.arena;
        let rough = matrix(k, n);
        let mut r = noise(99);
        let mut data = Vec::new();
        for _ in 0..n * k / 32 {
            data.extend((0x1400u16 + (r() % 1024) as u16).to_le_bytes());
            data.extend((0..32).map(|_| (r() % 255) as u8 ^ 128));
        }
        let data: Vec<u8> = data
            .chunks_exact(34)
            .flat_map(|b| {
                let code = |v: &u8| if *v == 128 { 0 } else { *v };
                b[..2].iter().copied().chain(b[2..].iter().map(code))
            })
            .collect();
        let shape = Shape {
            name: "output.weight",
            k,
            n,
            m: 1,
            linear: true,
        };
        let full = e.upload(&shape, 8, &data, None)?;
        let head = RoughHead::new(&mut e, &full, &pack(&rough)?)?;
        let s = e.s;
        let (work, dst) = (s.products, s.x + 8192);
        for seed in 1..6 {
            let mut r = noise(seed);
            let x: Vec<f32> = (0..k).map(|_| (r() % 2001) as f32 / 311. - 3.2).collect();
            e.gpu.write(arena, s.x as usize * 4, raw(&x))?;
            e.gpu.write(arena, dst as usize * 4, &[255; 20])?;
            head.pick(&mut e, &full, s.x, work, dst + 1, dst + 4)?;
            let mut read = |at: u32, words: usize| -> Result<Vec<u32>> {
                let mut v = vec![0u8; words * 4];
                e.gpu.read(arena, at as usize * 4, &mut v)?;
                Ok(v.as_chunks()
                    .0
                    .iter()
                    .map(|b| u32::from_le_bytes(*b))
                    .collect())
            };
            let pairs = read(work, 512 * 20)?;
            let ids = read(work + 512 * 20, 10)?;
            let scores = read(work + 512 * 20 + 10, 10)?;
            let pick = read(dst, 5)?;
            // The processor sums in double precision.
            let want = rough.linear(&x, 0, false)?;
            let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (g, rows) in pairs.chunks_exact(20).enumerate() {
                let mut last = (f32::INFINITY, 0);
                for p in rows.chunks_exact(2) {
                    let (t, v) = (p[0], f32::from_bits(p[1]));
                    assert_eq!(t as usize / 512, g);
                    assert!((v - want[t as usize]).abs() <= size * 1e-6, "{t} {v}");
                    assert!(v < last.0 || (v == last.0 && t > last.1));
                    last = (v, t);
                }
                // Nothing better was left out.
                let kept: Vec<_> = rows.chunks_exact(2).map(|p| p[0]).collect();
                for (i, &score) in want[g * 512..][..512].iter().enumerate() {
                    let out = !kept.contains(&((g * 512 + i) as u32));
                    assert!(!out || score <= last.0 + size * 1e-6);
                }
            }
            let mut all: Vec<_> = pairs
                .chunks_exact(2)
                .map(|p| (f32::from_bits(p[1]), p[0]))
                .collect();
            all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let best: Vec<_> = all[..10].iter().map(|p| p.1).collect();
            assert_eq!(ids, best);
            // Exact scores, in quant_project's order.
            let (codes, steps) = {
                let (mut c, mut d) = (vec![], vec![]);
                for b in x.chunks_exact(32) {
                    let step = b.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.;
                    d.push(step);
                    c.extend(b.iter().map(|v| (v * (1. / step)).round_ties_even() as i32));
                }
                (c, d)
            };
            let exact = |t: u32| {
                let row = &data[t as usize * k / 32 * 34..][..k / 32 * 34];
                let mut sum = 0f32;
                for (b, q) in row.chunks_exact(34).enumerate() {
                    let scale = half(u16::from_le_bytes([q[0], q[1]]));
                    let dot: i32 = (0..32)
                        .map(|i| q[2 + i] as i8 as i32 * codes[b * 32 + i])
                        .sum();
                    sum = (dot as f32).mul_add(scale * steps[b], sum);
                }
                sum
            };
            let want: Vec<_> = ids.iter().map(|&t| exact(t).to_bits()).collect();
            assert_eq!(scores, want);
            let mut ranked: Vec<_> = ids.iter().map(|&t| (exact(t), t)).collect();
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let (top, next) = (ranked[0], ranked[1]);
            assert_eq!(
                pick,
                [u32::MAX, top.1, top.0.to_bits(), next.0.to_bits(), top.1]
            );
        }
        e.gpu.finish()
    }

    /// Normal binary16 values only.
    fn half(v: u16) -> f32 {
        f32::from_bits((u32::from(v & 0x7fff) << 13) + (112 << 23))
    }
}
