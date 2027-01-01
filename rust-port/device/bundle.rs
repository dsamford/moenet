// All mixer projections in one Q8_0 family see the same activation.
// Each CTA selects one matrix, producing an independent 8x64 or 16x64 tile.
// Word 7 is the kind they share, always 8 for the 16-row form.
// Words 8..32 hold up to six (width, output, address_lo, address_hi)
// descriptors. Only the CUDA host driver can supply device addresses.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_bundle(arena: *mut u32, weights: *const u32, args: Args) {
    bundle_run::<8, false>(arena, weights, args);
}

// For weights with BF16 scales, see matrix_project_bf16.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_bundle_bf16(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    bundle_run::<40, false>(arena, weights, args);
}

// Separate entry so the ordinary kernel pays no register cost for a
// second accumulator. The host admits only complete 16-row batches.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_bundle16(arena: *mut u32, weights: *const u32, args: Args) {
    bundle_run::<8, true>(arena, weights, args);
}

#[inline(always)]
unsafe fn bundle_run<const KIND: u32, const PAIRED: bool>(arena: *mut u32, weights: *const u32, args: Args) {
    let mut t = Thread {
        arena,
        weights,
        args,
    };
    let batch = t.group() / t.param(0);
    let mut tile = t.group() % t.param(0);
    // Use literal parameter offsets so no per-thread local array is needed.
    let (n, dst, ptr) = 'find: {
        macro_rules! piece {
            ($at:literal) => {{
                let n = t.param($at);
                let width = (n + 63) / 64;
                if tile < width {
                    let ptr = (t.param($at + 2) as u64) | ((t.param($at + 3) as u64) << 32);
                    break 'find (n, t.param($at + 1), ptr);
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
        return;
    };
    t.weights = ptr as *const u32;
    let start = tile * 64 + (t.id() >> 5) * 16;
    if start >= n {
        return;
    }
    let g = (t.id() & 31) >> 2;
    let part = t.id() & 3;
    let blocks = t.param(4) / 32;
    let stride = if t.param(1) == 0 { n } else { t.param(1) };
    let col = start + g;
    if PAIRED {
        let row = batch * 16 + part * 2;
        let codes = t.param(2) + (batch * 16 + g) * blocks * 8 + part;
        let scale = t.param(3) + row * blocks;
        let (lower, upper) = if n % 16 == 0 {
            t.bundle_pair::<false>(blocks, start / 16 * blocks, 0, codes, scale)
        } else {
            // Recurrent alpha and beta are packed in 8-column panels.
            // Repeat only the final input panel and mask its second store.
            let other = (start + 8).min(n - 8) / 8 * blocks;
            t.bundle_pair::<true>(blocks, start / 8 * blocks, other, codes, scale)
        };
        let write = |dst: u32, acc: [f32; 4]| {
            t.put(dst, acc[0]);
            t.put(dst + stride, acc[1]);
            if col + 8 < n {
                t.put(dst + 8, acc[2]);
                t.put(dst + stride + 8, acc[3]);
            }
        };
        let out = dst + row * stride + col;
        write(out, lower);
        write(out + 8 * stride, upper);
        return;
    }
    let last = t.param(5) - 1;
    let row = batch * 8 + part * 2;
    let codes = t.param(2) + (batch * 8 + g).min(last) * blocks * 8 + part;
    let s0 = t.param(3) + row.min(last) * blocks;
    let s1 = t.param(3) + (row + 1).min(last) * blocks;
    let [y00, y01, y10, y11] = if n % 16 == 0 {
        let tile = start / 16 * blocks;
        t.matrix_run::<KIND, false>(blocks, tile, 0, codes, s0, s1)
    } else {
        let tile = start / 8 * blocks;
        let other = (start + 8).min(n - 8) / 8 * blocks;
        t.matrix_run::<KIND, true>(blocks, tile, other, codes, s0, s1)
    };
    let out = dst + row * stride + col;
    if row <= last {
        t.put(out, y00);
        if col + 8 < n {
            t.put(out + 8, y10);
        }
    }
    if row < last {
        t.put(out + stride, y01);
        if col + 8 < n {
            t.put(out + stride + 8, y11);
        }
    }
}

impl Thread {
    // As in matrix_vocab16, only the activation codes and scales change
    // in the second MMA. Both halves preserve their own ordered K32 FMAs.
    #[inline(always)]
    unsafe fn bundle_pair<const HALF: bool>(
        &self,
        blocks: u32,
        tile: u32,
        other: u32,
        codes: u32,
        scale: u32,
    ) -> ([f32; 4], [f32; 4]) {
        let blocks = blocks as usize;
        let load = |j: usize| {
            let c = codes as usize + j * 8;
            let s = scale as usize + j;
            let lo = self.matrix_read::<8, HALF>(
                tile as usize + j, other as usize + j, c, s, s + blocks,
            );
            let c = c + 8 * blocks * 8;
            let s = s + 8 * blocks;
            let hi = Operands {
                a: lo.a,
                d: lo.d,
                b: [*self.arena.add(c), *self.arena.add(c + 4)],
                x: [
                    f32::from_bits(*self.arena.add(s)),
                    f32::from_bits(*self.arena.add(s + blocks)),
                ],
            };
            (lo, hi)
        };
        let mut lower = [0.; 4];
        let mut upper = [0.; 4];
        let mut b = 0;
        // Both admitted K dimensions give an integral number of groups of four.
        while b < blocks {
            let w = load(b);
            let x = load(b + 1);
            let y = load(b + 2);
            let z = load(b + 3);
            let mut consume = |(lo, hi)| {
                self.matrix_dot::<8>(lo, &mut lower);
                self.matrix_dot::<8>(hi, &mut upper);
            };
            consume(w);
            consume(x);
            consume(y);
            consume(z);
            b += 4;
        }
        (lower, upper)
    }
}
