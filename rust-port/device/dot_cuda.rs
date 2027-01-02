// Exact int8 products with packed dot instructions, for NVIDIA GPUs without
// matrix units (before sm_80). Tiles, records and parameters are those of
// amd_dot.cl. A group is 64 lanes, two warps, one lane per output column.
//
// Nothing crosses lanes in the int8 products. Every lane reads its own weight words, 512
// neighboring bytes per warp, and the same activation words as the others.
// Up to eight rows share one weight read.
const DOT_ROWS: usize = 8;
const DOT_AHEAD: usize = 8;

/// The body once per number, so that no array needs memory.
macro_rules! each {
    ($i:ident, $($n:literal)*, $body:block) => {
        $({ const $i: usize = $n; $body })*
    };
}

/// Four neighboring words at an address that is a multiple of 16 bytes.
#[inline(always)]
unsafe fn dot_four(p: *const u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    asm!("ld.global.v4.u32 {{{}, {}, {}, {}}}, [{}];", out(reg32) a, out(reg32) b,
        out(reg32) c, out(reg32) d, in(reg64) p, options(pure, readonly, nostack));
    [a, b, c, d]
}

#[inline(always)]
unsafe fn dot_add(sum: i32, a: u32, b: u32) -> i32 {
    let z: i32;
    asm!("dp4a.s32.s32 {}, {}, {}, {};", out(reg32) z, in(reg32) a, in(reg32) b,
        in(reg32) sum, options(pure, nomem, nostack));
    z
}

impl Thread {
    /// The products of `R` rows with one tile. `q[r]` is the first activation
    /// block of row r. Integer sums are exact. Scales and additions follow the
    /// order of quant_project, with one rounding per FMA.
    #[inline(always)]
    unsafe fn dot_run<const MX: bool, const BF: bool, const R: usize>(
        &self,
        tile: u32,
        q: &[u32; DOT_ROWS],
        dst: &[u32; DOT_ROWS],
        count: u32,
    ) {
        let lane = self.id() % 64;
        let blocks = self.param(4) / 32;
        let words = if MX { 272 } else { 544 };
        let codes = self.arena.add(self.param(2) as usize).cast_const();
        let scales = self.arena.add(self.param(3) as usize).cast_const();
        let mut acc = [0.0f32; R];
        let mut b = 0;
        while b < blocks {
            // Weights of eight blocks first, so that their reads overlap.
            let mut low = [[0; 4]; DOT_AHEAD];
            let mut high = [[0; 4]; DOT_AHEAD];
            let mut d = [0.0; DOT_AHEAD];
            each!(J, 0 1 2 3 4 5 6 7, {
                let w = self.weights.add(((tile * blocks + b + J as u32) * words) as usize);
                low[J] = dot_four(w.add(lane as usize * 4));
                if MX {
                    let e = *w.add(256).cast::<u8>().add(lane as usize) as u32;
                    d[J] = f32::from_bits(if e < 2 { 2097152 << e } else { (e - 1) << 23 });
                } else {
                    high[J] = dot_four(w.add(256 + lane as usize * 4));
                    let e = *w.add(512).cast::<u16>().add(lane as usize) as u32;
                    d[J] = if BF { f32::from_bits(e << 16) } else { self.float(e) };
                }
            });
            each!(J, 0 1 2 3 4 5 6 7, {
                let (mut u, mut v) = (low[J], high[J]);
                if MX {
                    each!(I, 0 1 2 3, {
                        v[I] = self.proj_mx(u[I] >> 4);
                        u[I] = self.proj_mx(u[I]);
                    });
                }
                each!(ROW, 0 1 2 3 4 5 6 7, { if ROW < R {
                    let at = (q[ROW] + b + J as u32) as usize;
                    let x = dot_four(codes.add(at * 8));
                    let y = dot_four(codes.add(at * 8 + 4));
                    let mut sum = 0;
                    each!(I, 0 1 2 3, { sum = dot_add(sum, u[I], x[I]); });
                    each!(I, 0 1 2 3, { sum = dot_add(sum, v[I], y[I]); });
                    acc[ROW] = self.fma(sum as f32, d[J] * f32::from_bits(*scales.add(at)), acc[ROW]);
                }});
            });
            b += DOT_AHEAD as u32;
        }
        let col = tile % (self.param(5) / 64) * 64 + lane;
        each!(ROW, 0 1 2 3 4 5 6 7, { if ROW < R {
            if (ROW as u32) < count {
                let value = if self.param(12) != 0 { self.act(acc[ROW]) } else { acc[ROW] };
                self.put(self.param(1) + dst[ROW] * self.param(6) + col, value);
            }
        }});
    }

    /// Rows beyond the last repeat row 0 and are not stored.
    #[inline(always)]
    unsafe fn dot_rows<const MX: bool, const BF: bool>(
        &self,
        tile: u32,
        q: &[u32; DOT_ROWS],
        dst: &[u32; DOT_ROWS],
        count: u32,
    ) {
        if count > 4 {
            self.dot_run::<MX, BF, 8>(tile, q, dst, count)
        } else if count > 2 {
            self.dot_run::<MX, BF, 4>(tile, q, dst, count)
        } else if count > 1 {
            self.dot_run::<MX, BF, 2>(tile, q, dst, count)
        } else {
            self.dot_run::<MX, BF, 1>(tile, q, dst, count)
        }
    }
}

/// Int8 rows, one input row per output row. Groups of the same tile follow
/// each other. p[16] is the number of row batches.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dot_dense(arena: *mut u32, weights: *const u32, args: Args) {
    let t = Thread { arena, weights, args };
    let tile = t.group() / t.param(16);
    let first = t.group() % t.param(16) * DOT_ROWS as u32;
    if first >= t.param(13) || tile * 64 >= t.param(5) {
        return;
    }
    let count = (t.param(13) - first).min(DOT_ROWS as u32);
    let (mut q, mut dst) = ([0; DOT_ROWS], [0; DOT_ROWS]);
    each!(ROW, 0 1 2 3 4 5 6 7, {
        dst[ROW] = first + if (ROW as u32) < count { ROW as u32 } else { 0 };
        q[ROW] = dst[ROW] * (t.param(4) / 32);
    });
    if t.param(7) >= 40 {
        t.dot_rows::<false, true>(tile, &q, &dst, count)
    } else {
        t.dot_rows::<false, false>(tile, &q, &dst, count)
    }
}

/// MXFP4 experts. A record names an expert and up to eight jobs that use it,
/// see group.rs. The groups of one record and tile are never split.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dot_expert(arena: *mut u32, weights: *const u32, args: Args) {
    let t = Thread { arena, weights, args };
    let tiles = t.param(5) / 64;
    let record = t.param(14) + t.group() / tiles * 10;
    let (expert, count) = (t.bits(record), t.bits(record + 1));
    if count == 0 || count > DOT_ROWS as u32 || expert < t.param(10) || expert >= t.param(11) {
        return;
    }
    let (mut q, mut dst) = ([0; DOT_ROWS], [0; DOT_ROWS]);
    each!(ROW, 0 1 2 3 4 5 6 7, {
        dst[ROW] = t.bits(record + 2 + if (ROW as u32) < count { ROW as u32 } else { 0 });
        let row = if t.param(8) == 1 { dst[ROW] / 10 } else { dst[ROW] };
        q[ROW] = row * (t.param(4) / 32);
    });
    let tile = (expert - t.param(10)) * tiles + t.group() % tiles;
    t.dot_rows::<true, false>(tile, &q, &dst, count)
}

/// FP32 rows, for the router. Each warp keeps the partial sums of one column,
/// as in float_project, and up to eight rows share one weight read. The
/// weights stay in the file's order. p[16] is the number of row batches.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dot_float(arena: *mut u32, weights: *const u32, args: Args) {
    let t = Thread { arena, weights, args };
    let (col, lane) = (t.group() / t.param(16) * 8 + t.id() / 32, t.id() % 32);
    let first = t.group() % t.param(16) * DOT_ROWS as u32;
    // Whole warps leave here, so that the sums below always have 32 lanes.
    if first >= t.param(13) || col >= t.param(5) {
        return;
    }
    let (k, count) = (t.param(4), (t.param(13) - first).min(DOT_ROWS as u32));
    let mut acc = [0.0f32; DOT_ROWS];
    let mut j = lane;
    while j < k {
        let v = f32::from_bits(t.weight(col * k + j));
        each!(ROW, 0 1 2 3 4 5 6 7, {
            let row = first + if (ROW as u32) < count { ROW as u32 } else { 0 };
            acc[ROW] = t.fma(v, t.get(t.param(0) + row * k + j), acc[ROW]);
        });
        j += 32;
    }
    each!(ROW, 0 1 2 3 4 5 6 7, {
        let x = t.sum(acc[ROW]);
        if (ROW as u32) < count && lane == 0 {
            t.put(t.param(1) + (first + ROW as u32) * t.param(6) + col, x);
        }
    });
}

/// Lossless permutation of GGUF rows into the tiles above. One group per tile
/// and K32 block. p[1] blocks per row, p[2] first destination block, p[5] the
/// source in the upload arena, which starts at a whole tile.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dot_pack(arena: *mut u32, weights: *const u32, args: Args) {
    let t = Thread { arena, weights, args };
    let blocks = t.param(1);
    if t.group() >= t.param(0) {
        return;
    }
    let mx = t.param(3) == 39;
    let (words, bytes, codes) = if mx { (272, 17, 256) } else { (544, 34, 512) };
    let (tile, block) = (t.group() / blocks, t.group() % blocks);
    let source = weights.add(t.param(5) as usize).cast::<u8>();
    // Byte `i` of this block in an output column.
    let byte = |col: u32, i: u32| {
        let at = ((tile * 64 + col) * blocks + block) as usize * bytes as usize + i as usize;
        *source.add(at) as u32
    };
    let mut j = t.id();
    while j < words {
        let mut value = 0;
        for i in 0..4 {
            let (col, at) = if j < codes {
                let head = if mx { 1 } else { 2 };
                (j % 256 / 4, head + j / 256 * 16 + j % 4 * 4 + i)
            } else if mx {
                ((j - codes) * 4 + i, 0)
            } else {
                ((j - codes) * 2 + i / 2, i % 2)
            };
            value |= byte(col, at) << (8 * i);
        }
        t.store((t.param(2) + t.group()) * words + j, value);
        j += t.threads();
    }
}
