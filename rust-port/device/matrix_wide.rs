// Dense Q8_0 products for sixteen input rows at a time, SM80+ only. Same
// tiles, scales and order of additions as matrix_project and matrix_bundle.
// A warp uses each weight fragment for rows 0..8 and 8..16 of its batch, so
// a wide batch reads the matrix half as often.
impl Thread {
    #[inline(always)]
    unsafe fn matrix_run_sixteen<const HALF: bool>(
        &self,
        blocks: u32,
        tile: u32,
        other: u32,
        codes: [u32; 2],
        scales: [u32; 4],
    ) -> ([f32; 4], [f32; 4]) {
        let blocks = blocks as usize;
        let (tile, other) = (tile as usize, other as usize);
        let (c0, c1) = (codes[0] as usize, codes[1] as usize);
        let (s0, s1) = (scales[0] as usize, scales[1] as usize);
        let (s2, s3) = (scales[2] as usize, scales[3] as usize);
        let load = |j: usize| {
            let lo = self.matrix_read::<8, HALF>(tile + j, other + j, c0 + j * 8, s0 + j, s1 + j);
            let hi = Operands {
                a: lo.a,
                d: lo.d,
                b: [*self.arena.add(c1 + j * 8), *self.arena.add(c1 + j * 8 + 4)],
                x: [
                    f32::from_bits(*self.arena.add(s2 + j)),
                    f32::from_bits(*self.arena.add(s3 + j)),
                ],
            };
            (lo, hi)
        };
        let mut lower = [0.; 4];
        let mut upper = [0.; 4];
        let mut consume = |(lo, hi)| {
            self.matrix_dot::<8>(lo, &mut lower);
            self.matrix_dot::<8>(hi, &mut upper);
        };
        let mut b = 0;
        while b + 4 <= blocks {
            let w = load(b);
            let x = load(b + 1);
            let y = load(b + 2);
            let z = load(b + 3);
            consume(w);
            consume(x);
            consume(y);
            consume(z);
            b += 4;
        }
        while b < blocks {
            consume(load(b));
            b += 1;
        }
        (lower, upper)
    }

    // (columns, output, address, tile) of the matrix that holds this tile.
    // Literal parameter offsets, so no local array is needed.
    #[inline(always)]
    fn bundle_piece(&self, mut tile: u32) -> Option<(u32, u32, u64, u32)> {
        macro_rules! piece {
            ($at:literal) => {{
                let n = self.param($at);
                let width = (n + 63) / 64;
                if tile < width {
                    let high = (self.param($at + 3) as u64) << 32;
                    let ptr = self.param($at + 2) as u64 | high;
                    return Some((n, self.param($at + 1), ptr, tile));
                }
                tile -= width;
            }};
        }
        piece!(8);
        piece!(12);
        piece!(16);
        piece!(20);
        piece!(24);
        piece!(28);
        None
    }

    // One 16 x 16 output tile a warp, from column start. Reads past the last
    // row repeat it and their results are dropped.
    #[inline(always)]
    unsafe fn matrix_tile_sixteen(
        &self,
        batch: u32,
        rows: u32,
        n: u32,
        start: u32,
        out: u32,
        stride: u32,
        activate: bool,
    ) {
        let g = (self.id() & 31) >> 2;
        let part = self.id() & 3;
        let blocks = self.param(4) / 32;
        let last = rows - 1;
        let first = batch * 16;
        let code = |row: u32| self.param(2) + row.min(last) * blocks * 8 + part;
        let scale = |row: u32| self.param(3) + row.min(last) * blocks;
        let row = first + part * 2;
        let codes = [code(first + g), code(first + 8 + g)];
        let scales = [scale(row), scale(row + 1), scale(row + 8), scale(row + 9)];
        let (lower, upper) = if n % 16 == 0 {
            self.matrix_run_sixteen::<false>(blocks, start / 16 * blocks, 0, codes, scales)
        } else {
            let other = (start + 8).min(n - 8) / 8 * blocks;
            self.matrix_run_sixteen::<true>(blocks, start / 8 * blocks, other, codes, scales)
        };
        let col = start + g;
        let write = |row: u32, col: u32, value: f32| {
            if row < rows && col < n {
                let y = if activate { self.act(value) } else { value };
                self.put(out + row * stride + col, y);
            }
        };
        write(row, col, lower[0]);
        write(row + 1, col, lower[1]);
        write(row, col + 8, lower[2]);
        write(row + 1, col + 8, lower[3]);
        write(row + 8, col, upper[0]);
        write(row + 9, col, upper[1]);
        write(row + 8, col + 8, upper[2]);
        write(row + 9, col + 8, upper[3]);
    }
}

// The parameter record of matrix_project for one dense matrix, 64 columns a
// group of four warps.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_project_sixteen(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let n = t.param(5);
    let tiles = (n + 63) / 64;
    let start = (t.group() % tiles) * 64 + (t.id() >> 5) * 16;
    if start < n {
        t.matrix_tile_sixteen(
            t.group() / tiles,
            t.param(13),
            n,
            start,
            t.param(1),
            t.param(6),
            t.param(12) != 0,
        );
    }
}

// The parameter record of matrix_bundle.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_bundle_sixteen(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    let mut t = Thread {
        arena,
        weights,
        args,
    };
    let batch = t.group() / t.param(0);
    let Some((n, dst, ptr, tile)) = t.bundle_piece(t.group() % t.param(0)) else {
        return;
    };
    t.weights = ptr as *const u32;
    let start = tile * 64 + (t.id() >> 5) * 16;
    if start < n {
        let stride = if t.param(1) == 0 { n } else { t.param(1) };
        t.matrix_tile_sixteen(batch, t.param(5), n, start, dst, stride, false);
    }
}

// Large Q8_0 prompt products. A warp computes 32 rows by 32 columns.
// Each K block loads two A fragments and four B fragments, then issues
// their Cartesian product of eight IMMA instructions. Nothing crosses
// warps. The prior sixteen-row kernel would load twice as many fragments.
impl Thread {
    #[inline(always)]
    unsafe fn matrix_tile_large(
        &self,
        batch: u32,
        rows: u32,
        n: u32,
        tile: u32,
        dst: u32,
        stride: u32,
        activate: bool,
    ) {
        let start = tile * 64 + (self.id() >> 5) * 32;
        if start >= n {
            return;
        }
        // A bundle can contain a narrow recurrent piece, including 24 or
        // 40 channels packed eight at a time. Use the existing tail logic
        // for those pieces, always picking a single path for the whole warp.
        if n % 16 != 0 || start + 32 > n {
            for side in 0..2 {
                let col = start + side * 16;
                if col < n {
                    for half in 0..2 {
                        self.matrix_tile_sixteen(
                            2 * batch + half,
                            rows,
                            n,
                            col,
                            dst,
                            stride,
                            activate,
                        );
                    }
                }
            }
            return;
        }
        let g = (self.id() & 31) / 4;
        let part = self.id() & 3;
        let first = batch * 32;
        let blocks = self.param(4) as usize / 32;
        let tile0 = start as usize / 16 * blocks;
        let code = self.param(2) as usize + (first + g) as usize * blocks * 8 + part as usize;
        let scale = self.param(3) as usize + (first + part * 2) as usize * blocks;
        let load = |j: usize| {
            let c = code + j * 8;
            let s = scale + j;
            let left = self.matrix_read::<8, false>(tile0 + j, 0, c, s, s + blocks);
            let right = self.matrix_read::<8, false>(tile0 + blocks + j, 0, c, s, s + blocks);
            let input = |row: usize| {
                let c = c + row * blocks * 8;
                let s = s + row * blocks;
                (
                    [*self.arena.add(c), *self.arena.add(c + 4)],
                    [
                        f32::from_bits(*self.arena.add(s)),
                        f32::from_bits(*self.arena.add(s + blocks)),
                    ],
                )
            };
            (left, right, input(8), input(16), input(24))
        };
        // Literal fragment indices avoid a dynamically addressed local
        // array on NVPTX. Each output retains the original per-block FMA.
        let mut acc = [[0.0; 4]; 8];
        let mut consume = |(left, right, x1, x2, x3): (Operands, Operands, _, _, _)| {
            macro_rules! panel {
                ($a:literal, $b:literal, $pair:expr) => {{
                    let (b, x) = $pair;
                    self.matrix_dot::<8>(
                        Operands {
                            a: left.a,
                            d: left.d,
                            b,
                            x,
                        },
                        &mut acc[$a],
                    );
                    self.matrix_dot::<8>(
                        Operands {
                            a: right.a,
                            d: right.d,
                            b,
                            x,
                        },
                        &mut acc[$b],
                    );
                }};
            }
            panel!(0, 1, (left.b, left.x));
            panel!(2, 3, x1);
            panel!(4, 5, x2);
            panel!(6, 7, x3);
        };
        let mut b = 0;
        while b < blocks {
            let p = load(b);
            let q = load(b + 1);
            consume(p);
            consume(q);
            b += 2;
        }
        let out = dst + (first + 2 * part) * stride + start + g;
        let store = |row: u32, side: u32, v: [f32; 4]| {
            let base = out + row * stride + side;
            let act = |x| if activate { self.act(x) } else { x };
            self.put(base, act(v[0]));
            self.put(base + stride, act(v[1]));
            self.put(base + 8, act(v[2]));
            self.put(base + stride + 8, act(v[3]));
        };
        store(0, 0, acc[0]);
        store(0, 16, acc[1]);
        store(8, 0, acc[2]);
        store(8, 16, acc[3]);
        store(16, 0, acc[4]);
        store(16, 16, acc[5]);
        store(24, 0, acc[6]);
        store(24, 16, acc[7]);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_project_large(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    project_large::<false>(arena, weights, args);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_project_reuse(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    project_large::<true>(arena, weights, args);
}

impl Thread {
    // Issue four adjacent blocks on the same weights before moving to
    // the next 64 columns. Host dispatch admits complete strips only.
    #[inline(always)]
    fn large_coordinates<const REUSE: bool>(&self, tiles: u32) -> (u32, u32) {
        let group = self.group();
        if REUSE {
            let ordinal = group >> 2;
            (ordinal / tiles * 4 + (group & 3), ordinal % tiles)
        } else {
            (group / tiles, group % tiles)
        }
    }
}

#[inline(always)]
unsafe fn project_large<const REUSE: bool>(arena: *mut u32, weights: *const u32, args: Args) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let n = t.param(5);
    let (batch, tile) = t.large_coordinates::<REUSE>((n + 63) / 64);
    t.matrix_tile_large(
        batch,
        t.param(13),
        n,
        tile,
        t.param(1),
        t.param(6),
        t.param(12) != 0,
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_bundle_large(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    bundle_large::<false>(arena, weights, args);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_bundle_reuse(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    bundle_large::<true>(arena, weights, args);
}

#[inline(always)]
unsafe fn bundle_large<const REUSE: bool>(arena: *mut u32, weights: *const u32, args: Args) {
    let mut t = Thread {
        arena,
        weights,
        args,
    };
    let (batch, index) = t.large_coordinates::<REUSE>(t.param(0));
    let Some((n, dst, ptr, tile)) = t.bundle_piece(index) else {
        return;
    };
    t.weights = ptr as *const u32;
    let stride = if t.param(1) == 0 { n } else { t.param(1) };
    t.matrix_tile_large(batch, t.param(5), n, tile, dst, stride, false);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_short_q8(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    short_product::<8>(Thread {
        arena,
        weights,
        args,
    });
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_short_mx(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    short_product::<39>(Thread {
        arena,
        weights,
        args,
    });
}

// Decode uses a full 16-column warp tile but often just one distinct B
// vector. Scalarize the singleton job before entering K, keeping the same
// signed tensor-core product and ordered FP32 FMA chain for each column.
#[inline(always)]
unsafe fn short_product<const KIND: u32>(t: Thread) {
    let n = t.param(5);
    let columns = t.threads() >> 1;
    let tiles = (n + columns - 1) / columns;
    let (batch, tile_id) = if KIND == 39 {
        (t.group() / tiles, t.group() % tiles)
    } else {
        (0, t.group())
    };
    let start = tile_id * columns + (t.id() >> 5) * 16;
    if start >= n {
        return;
    }
    let (bank_row, count) = if KIND == 39 {
        let record = t.param(14) + batch * 10;
        let count = t.bits(record + 1);
        if count == 0 {
            return;
        }
        let expert = t.bits(record);
        if expert < t.param(10) || expert >= t.param(11) {
            return;
        }
        ((expert - t.param(10)) * n, count)
    } else {
        (0, 1)
    };
    let g = (t.id() & 31) >> 2;
    let part = t.id() & 3;
    let col = start + g;
    let blocks = t.param(4) / 32;
    let tile = (bank_row + start) / 16 * blocks;
    if count == 1 {
        let (job, row) = if KIND == 39 {
            let slot = t.bits(t.param(14) + batch * 10 + 2);
            (slot, t.matrix_row(slot))
        } else {
            (0, 0)
        };
        let codes = t.param(2) + row * blocks * 8 + part;
        let scale = t.param(3) + row * blocks;
        let [lo, _, hi, _] = t.matrix_run::<KIND, false>(blocks, tile, 0, codes, scale, scale);
        if part == 0 {
            t.matrix_write(job, col, lo);
            t.matrix_write(job, col + 8, hi);
        }
    } else {
        // Several tokens can choose the same expert, even at four rows.
        // Keep one read of the weights for all jobs in such a record.
        let src = t.matrix_row(t.matrix_slot(batch, count, g));
        let dst0 = t.matrix_slot(batch, count, part * 2);
        let dst1 = t.matrix_slot(batch, count, part * 2 + 1);
        let s0 = t.param(3) + t.matrix_row(dst0) * blocks;
        let s1 = t.param(3) + t.matrix_row(dst1) * blocks;
        let codes = t.param(2) + src * blocks * 8 + part;
        let [a, b, c, d] = t.matrix_run::<KIND, false>(blocks, tile, 0, codes, s0, s1);
        if part * 2 < count {
            t.matrix_write(dst0, col, a);
            t.matrix_write(dst0, col + 8, c);
        }
        if part * 2 + 1 < count {
            t.matrix_write(dst1, col, b);
            t.matrix_write(dst1, col + 8, d);
        }
    }
}
