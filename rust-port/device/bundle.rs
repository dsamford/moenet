// All mixer projections in one Q8_0 family see the same activation.
// Each CTA selects exactly one matrix, producing an independent 8x64 tile.
// Word 7 is the kind they share. Words 8..32 hold up to six (width, output, address_lo, address_hi)
// descriptors. Only the CUDA host driver can supply device addresses.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_bundle(arena: *mut u32, weights: *const u32, args: Args) {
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
    let last = t.param(5) - 1;
    let row = batch * 8 + part * 2;
    let codes = t.param(2) + (batch * 8 + g).min(last) * blocks * 8 + part;
    let s0 = t.param(3) + row.min(last) * blocks;
    let s1 = t.param(3) + (row + 1).min(last) * blocks;
    let [y00, y01, y10, y11] = if n % 16 == 0 {
        let tile = start / 16 * blocks;
        if t.param(7) == 8 {
            t.matrix_run::<8, false>(blocks, tile, 0, codes, s0, s1)
        } else {
            t.matrix_run::<40, false>(blocks, tile, 0, codes, s0, s1)
        }
    } else {
        let tile = start / 8 * blocks;
        let other = (start + 8).min(n - 8) / 8 * blocks;
        if t.param(7) == 8 {
            t.matrix_run::<8, true>(blocks, tile, other, codes, s0, s1)
        } else {
            t.matrix_run::<40, true>(blocks, tile, other, codes, s0, s1)
        }
    };
    let stride = if t.param(1) == 0 { n } else { t.param(1) };
    let col = start + g;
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
