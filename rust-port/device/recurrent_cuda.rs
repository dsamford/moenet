// Native CUDA recurrence. Parameter ABI and persistent state match recurrent.rs.
// A 128-thread CTA produces four complete 128-wide vectors. Both head counts
// make the 704*H row an exact multiple of this 512-word tile. Each warp
// keeps the convolution results for a whole vector in four registers per lane.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cuda_rnn_conv(arena: *mut u32, weights: *const u32, args: Args) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let h = t.param(10);
    let width = 704 * h;
    let stride = t.param(15);
    let tiles = (width / 512).max(1);
    let row = t.group() / tiles;
    let first = (t.group() - row * tiles) * 512 + t.id() / 32 * 128;
    let c = first + t.id() % 32;
    let pos = t.param(12);
    let at = pos + row;
    let cols = t.param(13).max(1);
    let y = t.param(0) + row * stride;
    let ring = t.param(1) + (at % cols) * width;
    let mid = t.param(3) + row * width;
    let weight = t.param(6);
    let mut a = [0.0f32; 4];
    // Only a prefix needs the ring. Compute each tap address once per
    // lane and feed four independent accumulators in the same tap order.
    macro_rules! tap {
        ($offset:expr, $src:expr) => {{
            let src = $src;
            a[0] = t.fma(t.get(weight + c * 4 + $offset), t.get(src + c), a[0]);
            a[1] = t.fma(
                t.get(weight + (c + 32) * 4 + $offset),
                t.get(src + c + 32),
                a[1],
            );
            a[2] = t.fma(
                t.get(weight + (c + 64) * 4 + $offset),
                t.get(src + c + 64),
                a[2],
            );
            a[3] = t.fma(
                t.get(weight + (c + 96) * 4 + $offset),
                t.get(src + c + 96),
                a[3],
            );
        }};
    }
    if row >= 3 && at >= t.param(16) + 3 {
        tap!(0, y - 3 * stride);
        tap!(1, y - 2 * stride);
        tap!(2, y - stride);
    } else {
        for k in 0..3 {
            if at + k >= t.param(16) + 3 {
                let src = at + k - 3;
                let off = if src >= pos {
                    t.param(0) + (src - pos) * stride
                } else {
                    t.param(1) + (src % cols) * width
                };
                tap!(k, off);
            }
        }
    }
    // A live invocation always has at >= base. Preserve the base-mask
    // semantics on synthetic/qualified inputs too.
    if at >= t.param(16) {
        tap!(3, y);
    }
    for j in 0..4 {
        let ch = c + 32 * j as u32;
        t.put(ring + ch, t.get(y + ch));
        a[j] = t.rnn_silu(a[j]);
    }
    // All lanes in a query or key warp use exactly the prepare kernel's
    // lane layout, four FP32 FMAs and ascending five XOR reductions.
    if first < 512 * h {
        let mut sq = t.fma(a[0], a[0], 0.0);
        sq = t.fma(a[1], a[1], sq);
        sq = t.fma(a[2], a[2], sq);
        sq = t.fma(a[3], a[3], sq);
        let inv = 1.0 / t.sqrt(t.sum(sq) + 1.0e-6);
        for j in 0..4 {
            a[j] *= inv;
        }
    }
    for j in 0..4 {
        t.put(mid + c + 32 * j as u32, a[j]);
    }

    // The final H*64 channels are complete vectors. Compute each SiLU
    // gate once here, with full active warps, outside the serial state
    // loop. The gate occupies its own readout word until the owning warp
    // has consumed it. No additional allocation or cross-warp read.
    if first >= 640 * h {
        for j in 0..4 {
            let unit = c + 32 * j - 640 * h;
            let gate = t.get(y + width + unit);
            t.put(t.param(4) + row * h * 64 + unit, t.rnn_silu(gate));
        }
    }
    // Keep the four shared coefficient vectors in the same temporary
    // prefix of the normalized output as the ordinary convolution.
    for j in 0..4 {
        let ch = c + 32 * j;
        if ch < h * 4 {
            let raw = t.get(y + h * 768 + ch);
            let value = if ch < h {
                let x = raw + t.get(t.param(8) + ch);
                let positive = if x <= 20.0 { t.log1p(t.exp(x)) } else { x };
                let mut decay = positive * t.get(t.param(7) + ch);
                if h == 40 {
                    decay = t.minf(t.maxf(decay, -20.0), 0.0);
                }
                t.exp(decay)
            } else {
                t.rnn_sigmoid(raw)
            };
            t.put(t.param(5) + row * h * 4 + ch, value);
        }
    }
}

#[inline(always)]
fn cuda_rnn_vector(t: &Thread, src: u32) -> [f32; 4] {
    [
        t.get(src),
        t.get(src + 32),
        t.get(src + 64),
        t.get(src + 96),
    ]
}

#[inline(always)]
fn cuda_rnn_dot(t: &Thread, a: &[f32; 4], z: [f32; 4]) -> f32 {
    let mut s = t.fma(a[0], z[0], 0.0);
    s = t.fma(a[1], z[1], s);
    s = t.fma(a[2], z[2], s);
    s = t.fma(a[3], z[3], s);
    t.sum(s)
}

#[inline(always)]
fn cuda_rnn_step(t: &Thread, a: &mut [f32; 4], z: [f32; 4], gain: f32, v: f32) {
    let delta = gain * (v - cuda_rnn_dot(t, a, z));
    a[0] = t.fma(delta, z[0], a[0]);
    a[1] = t.fma(delta, z[1], a[1]);
    a[2] = t.fma(delta, z[2], a[2]);
    a[3] = t.fma(delta, z[3], a[3]);
}

// Two independent warps per CTA distribute the fixed 1,536/2,560 state
// rows more evenly across SMs, including at short sequence lengths.
// The three rank-one updates are serial within each row. Load all three
// vectors, the query and their coefficients ahead of the dependent steps.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cuda_rnn_update(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let h = t.param(10);
    let rows = t.param(11);
    let slots = t.param(14).max(1);
    let unit = t.group() * 2 + t.id() / 32;
    let lane = t.id() % 32;
    let head = unit / 64;
    let values = h * 64;
    let keys = h * 128;
    let snapshot = values * 128;
    let state = t.param(2) + unit * 128 + lane;
    let mut slot = t.param(12) % slots;
    let mut a = cuda_rnn_vector(&t, state + slot * snapshot);
    let mut row = 0;
    while row < rows {
        let coeff = t.param(5) + row * h * 4 + head;
        let m = t.param(3) + row * h * 704;
        let q = m + head * 128 + lane;
        let v = m + keys * 4 + unit;
        let out = t.param(4) + row * values + unit;
        let decay = t.get(coeff);
        let z1 = cuda_rnn_vector(&t, q + keys);
        let z2 = cuda_rnn_vector(&t, q + keys * 2);
        let z3 = cuda_rnn_vector(&t, q + keys * 3);
        let query = cuda_rnn_vector(&t, q);
        let v1 = t.get(v);
        let v2 = t.get(v + values);
        let v3 = t.get(v + values * 2);
        let g1 = t.get(coeff + h);
        let g2 = t.get(coeff + h * 2);
        let g3 = t.get(coeff + h * 3);
        let gate = if lane == 0 { t.get(out) } else { 0.0 };

        a[0] *= decay;
        a[1] *= decay;
        a[2] *= decay;
        a[3] *= decay;
        cuda_rnn_step(&t, &mut a, z1, g1, v1);
        cuda_rnn_step(&t, &mut a, z2, g2, v2);
        cuda_rnn_step(&t, &mut a, z3, g3, v3);
        let product = cuda_rnn_dot(&t, &a, query);
        if lane == 0 {
            let readout = product / t.sqrt(128.0);
            t.put(out, readout * gate);
        }

        // Roll on every row, including the unretained prefix. The old
        // state read and every later store have exactly the same owner.
        slot = if slot + 1 == slots { 0 } else { slot + 1 };
        if row + slots >= rows {
            let dst = state + slot * snapshot;
            t.put(dst, a[0]);
            t.put(dst + 32, a[1]);
            t.put(dst + 64, a[2]);
            t.put(dst + 96, a[3]);
        }
        row += 1;
    }
}
