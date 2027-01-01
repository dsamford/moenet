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
            let lo =
                self.matrix_read::<false, HALF>(tile + j, other + j, c0 + j * 8, s0 + j, s1 + j);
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
            self.matrix_dot::<false>(lo, &mut lower);
            self.matrix_dot::<false>(hi, &mut upper);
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
