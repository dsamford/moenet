// A warp reads each router weight once for four positions. Issue four
// consecutive K stripes together. Keep the original per-lane accumulation
// order, then the original ascending-XOR warp reduction for each column.
// The host restricts this to dense 512-column FP32 with K a multiple of 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn router_project(arena: *mut u32, weights: *const u32, args: Args) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    // Four warps per CTA. Every warp is live, including on a short last
    // row tile. Repeat the final valid input and mask its duplicate writes.
    let col = (t.group() % 128) * 4 + t.id() / 32;
    let row = (t.group() / 128) * 4;
    let lane = t.id() % 32;
    let width = t.param(4);
    let rows = t.param(13);
    let src = t.param(0) + lane;
    let x0 = src + row * width;
    let x1 = src + (row + 1).min(rows - 1) * width;
    let x2 = src + (row + 2).min(rows - 1) * width;
    let x3 = src + (row + 3).min(rows - 1) * width;
    let w = col * width + lane;
    let mut a0 = 0.0;
    let mut a1 = 0.0;
    let mut a2 = 0.0;
    let mut a3 = 0.0;
    let mut k = 0;
    while k < width {
        macro_rules! stripe {
            ($offset:expr) => {{
                let j = k + $offset;
                (
                    f32::from_bits(t.weight(w + j)),
                    t.get(x0 + j),
                    t.get(x1 + j),
                    t.get(x2 + j),
                    t.get(x3 + j),
                )
            }};
        }
        let first = stripe!(0);
        let second = stripe!(32);
        let third = stripe!(64);
        let fourth = stripe!(96);
        macro_rules! step {
            ($v:ident) => {{
                a0 = t.fma($v.0, $v.1, a0);
                a1 = t.fma($v.0, $v.2, a1);
                a2 = t.fma($v.0, $v.3, a2);
                a3 = t.fma($v.0, $v.4, a3);
            }};
        }
        step!(first);
        step!(second);
        step!(third);
        step!(fourth);
        k += 128;
    }
    let y0 = t.sum(a0);
    let y1 = t.sum(a1);
    let y2 = t.sum(a2);
    let y3 = t.sum(a3);
    if lane == 0 {
        let dest = t.param(1) + row * 512 + col;
        t.put(dest, y0);
        if row + 1 < rows {
            t.put(dest + 512, y1);
        }
        if row + 2 < rows {
            t.put(dest + 1024, y2);
        }
        if row + 3 < rows {
            t.put(dest + 1536, y3);
        }
    }
}

// router_project for eight positions. One read of a weight serves all eight.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn router_project_eight(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let col = (t.group() % 128) * 4 + t.id() / 32;
    let row = (t.group() / 128) * 8;
    let lane = t.id() % 32;
    let width = t.param(4);
    let rows = t.param(13);
    let x = |i: u32| t.param(0) + lane + (row + i).min(rows - 1) * width;
    let x = [x(0), x(1), x(2), x(3), x(4), x(5), x(6), x(7)];
    let w = col * width + lane;
    let load = |j: u32| {
        (
            f32::from_bits(t.weight(w + j)),
            [
                t.get(x[0] + j),
                t.get(x[1] + j),
                t.get(x[2] + j),
                t.get(x[3] + j),
                t.get(x[4] + j),
                t.get(x[5] + j),
                t.get(x[6] + j),
                t.get(x[7] + j),
            ],
        )
    };
    let mut acc = [0.0; 8];
    let mut add = |(v, x): (f32, [f32; 8])| {
        for i in 0..8 {
            acc[i] = t.fma(v, x[i], acc[i]);
        }
    };
    let mut k = 0;
    while k < width {
        let first = load(k);
        let second = load(k + 32);
        let third = load(k + 64);
        let fourth = load(k + 96);
        add(first);
        add(second);
        add(third);
        add(fourth);
        k += 128;
    }
    let dest = t.param(1) + row * 512 + col;
    for i in 0..8 {
        let y = t.sum(acc[i]);
        if lane == 0 && row + (i as u32) < rows {
            t.put(dest + i as u32 * 512, y);
        }
    }
}
