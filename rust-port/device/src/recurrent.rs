// Device code for both Nano (24 heads) and Flash (40 heads). Each head has
// one query, three keys, three values, a gate, alpha and three beta logits.
// The first four collections occupy 128 + 3*128 + 3*64 + 64 = 768 words.
//
// Parameters 0..10 are f32 buffer offsets in words: packed projections,
// convolution ring, state snapshots, convolved projections, unnormalized
// readout, normalized output, conv weights, SSM A, dt bias and norm weights.
// Parameters 10..17 are heads, rows, position, columns, slots, stride, base.
// Dispatch the three kernels in order on the same stream.

fn rnn_sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

fn rnn_silu(x: f32) -> f32 {
    return x * rnn_sigmoid(x);
}

// Prompt-only normalization. Each logical warp owns a complete vector.
// Normalize the query and three update keys once per row and head before
// the ordered state scan. All 64 value channels reuse those FP32 inputs.
fn rnn_prepare() {
    let heads: u32 = param(10);
    let vector: u32 = group() * 8 + id() / 32;
    let row: u32 = vector / (4 * heads);
    let src: u32 = param(3) + row * heads * 704 + (vector % (4 * heads)) * 128 + id() % 32;
    let x0: f32 = get(src);
    let x1: f32 = get(src + 32);
    let x2: f32 = get(src + 64);
    let x3: f32 = get(src + 96);
    let mut sq: f32 = fma(x0, x0, 0.0);
    sq = fma(x1, x1, sq);
    sq = fma(x2, x2, sq);
    sq = fma(x3, x3, sq);
    let inv: f32 = 1.0 / sqrt(sum(sq) + 1.0e-6);
    put(src, x0 * inv);
    put(src + 32, x1 * inv);
    put(src + 64, x2 * inv);
    put(src + 96, x3 * inv);
}

// One thread per (row, channel). The ring is at least max_rows + rollback
// + 4 columns, so no write can invalidate an earlier batch's live inputs.
// Within this batch read directly from Y, independent of execution order.
fn rnn_conv() {
    let heads: u32 = param(10);
    let width: u32 = heads * 704;
    let idx: u32 = group() * threads() + id();
    if idx >= param(11) * width {
        return;
    }
    let row: u32 = idx / width;
    let ch: u32 = idx % width;
    let pos: u32 = param(12);
    let cols: u32 = param(13);
    let stride: u32 = param(15);
    let at: u32 = pos + row;
    let mut acc: f32 = 0.0;
    let mut tap: u32 = 0;
    while tap < 4 {
        // Compare before subtraction so the initial three positions never
        // underflow. The host bounds pos + rows by the context capacity.
        if at + tap >= param(16) + 3 {
            let src: u32 = at + tap - 3;
            let mut addr: u32 = 0;
            if src >= pos {
                addr = param(0) + (src - pos) * stride + ch;
            } else {
                addr = param(1) + (src % cols) * width + ch;
            }
            acc = fma(get(param(6) + ch * 4 + tap), get(addr), acc);
        }
        tap += 1;
    }
    let y: u32 = param(0) + row * stride;
    put(param(1) + (at % cols) * width + ch, get(y + ch));
    put(param(3) + idx, rnn_silu(acc));

    // The output remains unused until normalization. Stage four shared
    // coefficients per head here once for all 64 state rows and 32 lanes.
    if ch < heads * 4 {
        let scratch: u32 = param(5) + row * heads * 4 + ch;
        let raw: f32 = get(y + heads * 768 + ch);
        if ch < heads {
            let x: f32 = raw + get(param(8) + ch);
            let mut positive: f32 = x;
            if x <= 20.0 {
                positive = log1p(exp(x));
            }
            let mut decay: f32 = positive * get(param(7) + ch);
            if heads == 40 {
                decay = minf(maxf(decay, -20.0), 0.0);
            }
            put(scratch, exp(decay));
        } else {
            put(scratch, rnn_sigmoid(raw));
        }
    }
}

// Launch exactly heads * 64 logical warps. One warp holds 128 state
// elements, four registers per lane. All sums use ascending XOR offsets.
fn rnn_update() {
    let heads: u32 = param(10);
    let rows: u32 = param(11);
    let pos: u32 = param(12);
    let slots: u32 = param(14);
    let unit: u32 = (group() * threads() + id()) / 32;
    let lane: u32 = id() % 32;
    let head: u32 = unit / 64;
    let values: u32 = heads * 64;
    let keys: u32 = heads * 128;
    let snapshot: u32 = values * 128;
    let state: u32 = param(2) + unit * 128 + lane;
    let initial: u32 = state + (pos % slots) * snapshot;
    let mut a0: f32 = get(initial);
    let mut a1: f32 = get(initial + 32);
    let mut a2: f32 = get(initial + 64);
    let mut a3: f32 = get(initial + 96);
    let mut row: u32 = 0;
    while row < rows {
        let coeff: u32 = param(5) + row * heads * 4 + head;
        let m: u32 = param(3) + row * heads * 704;
        let decay: f32 = get(coeff);
        a0 *= decay;
        a1 *= decay;
        a2 *= decay;
        a3 *= decay;

        // Three ordered rank-one updates, then read back using the query.
        let mut step: u32 = 0;
        while step < 4 {
            let mut src: u32 = m + head * 128 + lane;
            if step < 3 {
                src += (step + 1) * keys;
            }
            let x0: f32 = get(src);
            let x1: f32 = get(src + 32);
            let x2: f32 = get(src + 64);
            let x3: f32 = get(src + 96);
            let mut inv: f32 = 1.0;
            if rows <= 16 {
                let mut sq: f32 = fma(x0, x0, 0.0);
                sq = fma(x1, x1, sq);
                sq = fma(x2, x2, sq);
                sq = fma(x3, x3, sq);
                inv = 1.0 / sqrt(sum(sq) + 1.0e-6);
            }
            let z0: f32 = x0 * inv;
            let z1: f32 = x1 * inv;
            let z2: f32 = x2 * inv;
            let z3: f32 = x3 * inv;
            let mut dot: f32 = fma(a0, z0, 0.0);
            dot = fma(a1, z1, dot);
            dot = fma(a2, z2, dot);
            dot = fma(a3, z3, dot);
            let product: f32 = sum(dot);
            if step < 3 {
                let value: f32 = get(m + keys * 4 + step * values + unit);
                let gain: f32 = get(coeff + (step + 1) * heads);
                let delta: f32 = gain * (value - product);
                a0 = fma(delta, z0, a0);
                a1 = fma(delta, z1, a1);
                a2 = fma(delta, z2, a2);
                a3 = fma(delta, z3, a3);
            } else {
                if lane == 0 {
                    let gate: f32 = get(param(0) + row * param(15) + heads * 704 + unit);
                    let readout: f32 = product / sqrt(128.0);
                    put(param(4) + row * values + unit, readout * rnn_silu(gate));
                }
            }
            step += 1;
        }
        // Preserve the exact last slots snapshots. Rewinding reads the
        // requested slot without mutating the surviving state prefix.
        if row + slots >= rows {
            let dst: u32 = state + ((pos + row + 1) % slots) * snapshot;
            put(dst, a0);
            put(dst + 32, a1);
            put(dst + 64, a2);
            put(dst + 96, a3);
        }
        row += 1;
    }
}

// Launch exactly rows * heads logical warps, each covering 64 elements.
// The update kernel must have finished reading all staged coefficients.
fn rnn_normalize(pack: u32) -> u32 {
    let unit: u32 = (group() * threads() + id()) / 32;
    let lane: u32 = id() % 32;
    let src: u32 = unit * 64 + lane;
    let w: u32 = param(9) + (unit % param(10)) * 64 + lane;
    let lo: f32 = get(param(4) + src);
    let hi: f32 = get(param(4) + src + 32);
    let sq: f32 = fma(hi, hi, fma(lo, lo, 0.0));
    let inv: f32 = 1.0 / sqrt(sum(sq) / 64.0 + 1.0e-5);
    let x: f32 = lo * inv * get(w);
    let y: f32 = hi * inv * get(w + 32);
    if pack == 1 {
        pack_epilogue(x, unit * 2, param(17), param(18), param(19));
        pack_epilogue(y, unit * 2 + 1, param(17), param(18), param(19));
    } else {
        put(param(5) + src, x);
        put(param(5) + src + 32, y);
    }
    return 0;
}

fn rnn_norm() {
    rnn_normalize(0);
}

fn rnn_norm_pack() {
    rnn_normalize(1);
}
