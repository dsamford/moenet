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
    /// The first token, if the matrix is the second half.
    first: u32,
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
    pub(super) fn new(ctx: &mut Engine, full: &Matrix, words: &[u32], first: u32) -> Result<Self> {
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
            first,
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
        let ids = self.rank(ctx, full, input, tmp)?;
        ctx.op("rough_pick", 1, &[ids, ids + CANDIDATES, dst, tokens])
    }

    /// Where the ten best tokens, their exact and their rough scores are.
    fn rank(&self, ctx: &mut Engine, full: &Matrix, input: u32, tmp: u32) -> Result<u32> {
        let s = ctx.s;
        let pairs = self.launches * CANDIDATES;
        let ids = tmp + pairs * 2;
        let scores = ids + CANDIDATES;
        ctx.op(
            "pack_rotated",
            self.groups.div_ceil(8),
            &[input, s.codes, s.scales, self.groups, 0],
        )?;
        ctx.launch(
            "rough_head",
            self.launches,
            256,
            self.buffer,
            &[s.codes, s.scales, tmp, self.groups, self.first],
        )?;
        ctx.op("rough_merge", 1, &[tmp, pairs, ids])?;
        // The full matrix has its own input step.
        ctx.pack_input(full, input, 1)?;
        ctx.launch(
            "rough_exact",
            CANDIDATES,
            256,
            full.banks[0].buffer,
            &[
                s.codes,
                s.scales,
                ids,
                scores,
                full.k / 32,
                u32::from(full.amd_packed)
                    + 2 * u32::from(full.intel_packed)
                    + 3 * u32::from(full.dot_packed),
                self.first,
                full.kind,
            ],
        )?;
        Ok(ids)
    }
}

/// The second half of both output matrices on another card. The cards meet in
/// a page-locked host buffer, as in the half-width layout: first the draft's
/// hidden row, then the other card's candidates. The CPU does not wait.
pub(super) struct Far {
    rough: RoughHead,
    full: Matrix,
    shared: [u32; 2],
}
impl Far {
    pub(super) fn new(
        near: &mut Engine,
        far: &mut Engine,
        full: &Matrix,
        rough: RoughHead,
    ) -> Result<Self> {
        let pairs = rough.launches * CANDIDATES * 2;
        if far.s.mid + pairs + LIST > far.s.norm {
            return Err("no room for draft candidates on the second card".into());
        }
        let bytes = (full.k + LIST) as usize * 4;
        let (a, b) = near
            .gpu
            .shared_host(&mut far.gpu, bytes)?
            .ok_or("these cards cannot share host memory")?;
        let bank = |b: &Bank| Bank { ..*b };
        Ok(Self {
            rough,
            full: Matrix {
                banks: full.banks.iter().map(bank).collect(),
                ..*full
            },
            shared: [a, b],
        })
    }
    /// `at`: the hidden row, scratch, record and token, as in `RoughHead::pick`.
    /// A fence makes each card wait for all earlier work of the other one. So
    /// each side reads a region before the other side writes it again.
    pub(super) fn pick(
        &self,
        near: &mut Engine,
        far: &mut Engine,
        rough: &RoughHead,
        full: &Matrix,
        at: [u32; 4],
    ) -> Result<()> {
        let [input, tmp, dst, tokens] = at;
        let width = self.full.k;
        let [here, there] = self.shared;
        let groups = width.div_ceil(256);
        near.publish("half_copy", groups, here, &[input, 0, width])?;
        fence(near, far)?;
        let ids = rough.rank(near, full, input, tmp)?;
        let x = far.s.x;
        far.launch("half_copy", groups, 256, there, &[0, x, width])?;
        let list = self.rough.rank(far, &self.full, x, far.s.mid)?;
        far.publish("half_copy", 1, there, &[list, width, LIST])?;
        fence(near, far)?;
        let other = ids + LIST;
        near.launch("half_copy", 1, 256, here, &[width, other, LIST])?;
        near.op("rough_join", 1, &[ids, other, dst, tokens])
    }
}
/// Tokens, exact scores and rough scores of the candidates.
const LIST: u32 = 3 * CANDIDATES;

fn fence(a: &mut Engine, b: &mut Engine) -> Result<()> {
    if !a.gpu.exchange_fence(&mut b.gpu)? {
        return Err("these cards cannot order an exchange".into());
    }
    Ok(())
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

    /// INT8 rows with any code but -128.
    fn exact_matrix(k: usize, n: usize) -> Vec<u8> {
        let mut r = noise(99);
        let mut data = Vec::new();
        for _ in 0..n * k / 32 {
            data.extend((0x1400u16 + (r() % 1024) as u16).to_le_bytes());
            data.extend((0..32).map(|_| (r() % 255) as u8 ^ 128));
        }
        for b in data.chunks_exact_mut(34) {
            for code in &mut b[2..] {
                if *code == 128 {
                    *code = 0;
                }
            }
        }
        data
    }

    /// Both matrices on one card against halves of them on two: the same
    /// records, with equal best rows on both sides of the cut and without.
    #[test]
    #[ignore = "requires two idle native HIP GPUs"]
    fn native_split_rough_head() -> Result<()> {
        let (k, n) = (512usize, VOCAB as usize);
        let half = n / 2;
        let inputs: Vec<Vec<f32>> = (1..9)
            .map(|seed| {
                let mut r = noise(seed);
                (0..k).map(|_| (r() % 2001) as f32 / 311. - 3.2).collect()
            })
            .collect();
        // The winners of the first inputs: a pair across the cut, one on each
        // side of it, and the last token.
        let winners = [
            vec![half - 1, half],
            vec![half - 2],
            vec![half + 1],
            vec![77, n - 1],
        ];
        let mut full = exact_matrix(k, n);
        let mut rough = matrix(k, n).encoded().to_vec();
        for (ids, x) in winners.iter().zip(&inputs) {
            for id in ids {
                for (b, x) in full[id * k / 32 * 34..][..k / 32 * 34]
                    .chunks_exact_mut(34)
                    .zip(x.chunks_exact(32))
                {
                    b[..2].copy_from_slice(&0x1800u16.to_le_bytes());
                    for (code, x) in b[2..].iter_mut().zip(x) {
                        *code = if *x < 0. { 129 } else { 127 };
                    }
                }
                for (b, x) in rough[id * k / 128 * 35..][..k / 128 * 35]
                    .chunks_exact_mut(35)
                    .zip(x.chunks_exact(128))
                {
                    b[..2].copy_from_slice(&0x1c00u16.to_le_bytes());
                    b[2] = 1;
                    for (codes, x) in b[3..].iter_mut().zip(x.chunks_exact(4)) {
                        *codes =
                            (0..4).fold(0, |c, i| c | if x[i] < 0. { 0 } else { 2 } << (2 * i));
                    }
                }
            }
        }
        let words = pack(&Weight::new(DType::Uint2Group, k, n, 1, rough)?)?;
        let shape = |n| Shape {
            name: "output.weight",
            k,
            n,
            m: 1,
            linear: true,
        };
        let mut one = crate::stage::grouped_tests::engine_on(0, 16)?;
        let mut near = crate::stage::grouped_tests::engine_on(0, 16)?;
        let mut far = crate::stage::grouped_tests::engine_on(1, 16)?;
        let whole = one.upload(&shape(n), 8, &full, None)?;
        let single = RoughHead::new(&mut one, &whole, &words, 0)?;
        let (a, b) = full.split_at(full.len() / 2);
        let (low, high) = words.split_at(words.len() / 2);
        let lower = near.upload(&shape(half), 8, a, None)?;
        let upper = far.upload(&shape(half), 8, b, None)?;
        let left = RoughHead::new(&mut near, &lower, low, 0)?;
        let right = RoughHead::new(&mut far, &upper, high, half as u32)?;
        let pair = Far::new(&mut near, &mut far, &upper, right)?;
        let mut all = inputs;
        // No number at all, and only ties.
        all.push(vec![f32::NAN; k]);
        all.push(vec![0.; k]);
        // Several guesses follow each other without a wait, as in a round.
        let (input, tmp, dst) = (one.s.q, one.s.products, one.s.out);
        for e in [&mut one, &mut near] {
            e.gpu
                .write(e.arena, input as usize * 4, raw(&all.concat()))?;
        }
        for (i, _) in all.iter().enumerate() {
            let (x, to) = (input + (i * k) as u32, dst + 4 * i as u32);
            single.pick(&mut one, &whole, x, tmp, to, to + 3)?;
            pair.pick(&mut near, &mut far, &left, &lower, [x, tmp, to, to + 3])?;
        }
        let read = |e: &mut Engine| -> Result<Vec<u32>> {
            let mut v = vec![0u8; all.len() * 16];
            e.gpu.read_output(e.arena, dst as usize * 4, &mut v)?;
            Ok(v.as_chunks()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect())
        };
        let (want, got) = (read(&mut one)?, read(&mut near)?);
        for (i, (want, got)) in want.chunks(4).zip(got.chunks(4)).enumerate() {
            assert_eq!(want, got, "input {i}");
            if let Some(ids) = winners.get(i) {
                assert_eq!(want[0] as usize, ids[0], "input {i}");
                assert_eq!(want[3], want[0]);
            }
        }
        far.gpu.finish()?;
        near.gpu.finish()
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
        let data = exact_matrix(k, n);
        let shape = Shape {
            name: "output.weight",
            k,
            n,
            m: 1,
            linear: true,
        };
        let full = e.upload(&shape, 8, &data, None)?;
        let head = RoughHead::new(&mut e, &full, &pack(&rough)?, 0)?;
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
