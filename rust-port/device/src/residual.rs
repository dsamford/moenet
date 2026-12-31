// The host launches one group per row. Each offset is a 32-bit word
// index. Nano and Flash use three streams and ten out of 512 experts.

fn resid_stream(src: u32, w: u32) -> f32 {
    let mut v: f32 = fma(get(src), get(w), 0.0);
    v = fma(get(src + 1), get(w + 1), v);
    return fma(get(src + 2), get(w + 2), v);
}

// Reduce logical warps in their original order, after XOR-reducing each.
// The lower 512 shared words are available for subgroup shuffle scratch
// on devices that need more than one subgroup per logical warp.
fn resid_ordered(warps: u32) -> f32 {
    barrier();
    let mut v: f32 = 0.0;
    let mut w: u32 = 0;
    while w < warps {
        v += shared(512 + w);
        w += 1;
    }
    barrier();
    return v;
}

fn resid_sum(v: f32) -> f32 {
    let s: f32 = sum(v);
    if id() % 32 == 0 {
        share(512 + id() / 32, s);
    }
    return resid_ordered(threads() / 32);
}

// b13735's CUDA reduction combines lanes in descending XOR distance,
// first per warp and then across the zero-padded array of warp sums.
fn ggml_warp(v: f32) -> f32 {
    let mut x: f32 = v;
    x += xor(x, 16);
    x += xor(x, 8);
    x += xor(x, 4);
    x += xor(x, 2);
    x += xor(x, 1);
    return x;
}

fn ggml_finish_sum(warps: u32) -> f32 {
    barrier();
    let lane: u32 = id() & 31;
    let mut v: f32 = 0.0;
    if lane < warps {
        v = shared(512 + lane);
    }
    barrier();
    return ggml_warp(v);
}

fn ggml_block_sum(value: f32) -> f32 {
    let x: f32 = ggml_warp(value);
    if (id() & 31) == 0 {
        share(512 + (id() >> 5), x);
    }
    return ggml_finish_sum(threads() >> 5);
}

// Match the aligned float4 RMS kernel. The grid still uses 256 physical
// threads, with logical widths of 256, 512 or 1024 for draft matrices.
fn ggml_rms(src: u32, width: u32) -> f32 {
    barrier();
    let mut size: u32 = 256;
    if width > 1024 {
        size = 512;
    }
    if width > 2048 {
        size = 1024;
    }
    let mut tid: u32 = id();
    while tid < size {
        let mut sq: f32 = 0.0;
        let mut i: u32 = tid * 4;
        while i < width {
            let a: f32 = get(src + i);
            let b: f32 = get(src + i + 1);
            let c: f32 = get(src + i + 2);
            let d: f32 = get(src + i + 3);
            let ab: f32 = fma(a, a, b * b);
            sq += fma(d, d, fma(c, c, ab));
            i += size * 4;
        }
        let value: f32 = ggml_warp(sq);
        if (tid & 31) == 0 {
            share(512 + (tid >> 5), value);
        }
        tid += threads();
    }
    let total: f32 = ggml_finish_sum(size >> 5);
    // The SM120 four-vector variant contracts the mean and epsilon
    // into one FFMA. Its one-vector counterpart rounds the mean first.
    if width > 4096 {
        return fast_sqrt_inv(fma(total, fast_div(1.0, width as f32), 1.0e-5));
    }
    return fast_sqrt_inv(fast_div(total, width as f32) + 1.0e-5);
}

// [residual, row_status, stride]. One group per row. Check the exponent
// bits exactly as the host does, even for signaling NaNs. The logits
// scratch is dead once the final layer has written its residual.
fn resid_check() {
    let stride: u32 = param(2);
    let start: u32 = param(0) + group() * stride;
    let mut bad: f32 = 0.0;
    let mut i: u32 = id();
    while i < stride {
        if (bits(start + i) & 2139095040) == 2139095040 {
            bad = 1.0;
        }
        i += threads();
    }
    let count: f32 = resid_sum(bad);
    if id() == 0 {
        store(param(1) + group(), count as u32);
    }
}

// [from, read, norm, output, width]. Preserve the same 32 logical warps
// on both 1024-thread and 256-thread devices. Output cannot alias from.
fn resid_read() {
    let width: u32 = param(4);
    let base: u32 = group() * width;
    let mut tid: u32 = id();
    while tid < 1024 {
        let mut sq: f32 = 0.0;
        let mut col: u32 = tid;
        while col < width {
            let idx: u32 = base + col;
            let x: f32 = resid_stream(param(0) + idx * 3, param(1));
            put(param(3) + idx, x);
            sq = fma(x, x, sq);
            col += 1024;
        }
        let reduced: f32 = sum(sq);
        if id() % 32 == 0 {
            share(512 + tid / 32, reduced);
        }
        tid += threads();
    }
    let inv: f32 = 1.0 / sqrt(resid_ordered(32) / (width as f32) + 1.0e-5);
    let mut e: u32 = id();
    while e < width {
        let out: u32 = param(3) + base + e;
        put(out, get(out) * inv * get(param(2) + e));
        e += threads();
    }
}

fn resid_mix(off: u32, y: f32, x0: f32, x1: f32, x2: f32) -> f32 {
    let w: u32 = param(1) + off * 3;
    let mut v: f32 = get(param(2) + off) * y;
    v = fma(get(w), x0, v);
    v = fma(get(w + 1), x1, v);
    return fma(get(w + 2), x2, v);
}

// [X, mix, write, y, y2, width, has_y2]. Load all streams before
// committing this column in place. A missing y2 is never dereferenced.
fn resid_write() {
    let width: u32 = param(5);
    let mut e: u32 = id();
    while e < width {
        let idx: u32 = group() * width + e;
        let mut y: f32 = get(param(3) + idx);
        if param(6) != 0 {
            y += get(param(4) + idx);
        }
        let src: u32 = param(0) + idx * 3;
        let x0: f32 = get(src);
        let x1: f32 = get(src + 1);
        let x2: f32 = get(src + 2);
        put(src, resid_mix(0, y, x0, x1, x2));
        put(src + 1, resid_mix(1, y, x0, x1, x2));
        put(src + 2, resid_mix(2, y, x0, x1, x2));
        e += threads();
    }
}

// [input, w, b, out, n, input_stride]. Launch 128 threads for index
// keys and 256 for normalized queries. The cache pass rounds keys to f16.
fn layernorm() {
    let n: u32 = param(4);
    let src: u32 = param(0) + group() * param(5);
    if ggml_profile() == 1 {
        // The 128-value index key uses a single logical warp. For the
        // full-width query, replay a 1024-thread block in four passes.
        let mut size: u32 = 1024;
        if n < 1024 {
            size = 32;
        }
        let mut tid: u32 = id();
        let mut pass: u32 = 0;
        while pass < size {
            let mut xsum: f32 = 0.0;
            let mut x2sum: f32 = 0.0;
            let mut j: u32 = tid;
            while j < n && tid < size {
                let x: f32 = get(src + j);
                xsum += x;
                x2sum = fma(x, x, x2sum);
                j += size;
            }
            xsum = ggml_warp(xsum);
            x2sum = ggml_warp(x2sum);
            if (tid & 31) == 0 && tid < size {
                share(512 + (tid >> 5), xsum);
                share(544 + (tid >> 5), x2sum);
            }
            tid += threads();
            pass += threads();
        }
        barrier();
        let lane: u32 = id() & 31;
        let mut m: f32 = 0.0;
        let mut s2: f32 = 0.0;
        if lane < (size >> 5) {
            m = shared(512 + lane);
            s2 = shared(544 + lane);
        }
        let reciprocal: f32 = fast_div(1.0, n as f32);
        let avg: f32 = ggml_warp(m) * reciprocal;
        let variance: f32 = fma(ggml_warp(s2), reciprocal, -(avg * avg));
        let rs: f32 = fast_sqrt_inv(variance + 1.0e-6);
        let mut col: u32 = id();
        while col < n {
            let normalized: f32 = (get(src + col) - avg) * rs;
            let result: f32 = normalized * get(param(1) + col) + get(param(2) + col);
            put(param(3) + group() * n + col, result);
            col += threads();
        }
        return;
    }
    let mut s: f32 = 0.0;
    let mut e: u32 = id();
    while e < n {
        s += get(src + e);
        e += threads();
    }
    let mean: f32 = resid_sum(s) / (n as f32);
    s = 0.0;
    e = id();
    while e < n {
        let x: f32 = get(src + e) - mean;
        s = fma(x, x, s);
        e += threads();
    }
    let inv: f32 = 1.0 / sqrt(resid_sum(s) / (n as f32) + 1.0e-6);
    e = id();
    while e < n {
        let scaled: f32 = (get(src + e) - mean) * inv;
        let affine: f32 = fma(scaled, get(param(1) + e), get(param(2) + e));
        put(param(3) + group() * n + e, affine);
        e += threads();
    }
}

fn resid_sigmoid(x: f32) -> f32 {
    if ggml_profile() == 1 {
        return fast_div(1.0, 1.0 + fast_exp(-x));
    }
    return 1.0 / (1.0 + exp(-x));
}

fn resid_score(logits: u32, expert: u32) -> f32 {
    let mut z: f32 = get(logits + expert);
    if param(4) == 0 {
        z = resid_sigmoid(z);
    }
    return maxf(z + get(param(1) + expert), -as_f(2139095039));
}

// [logits, bias, ids, probabilities, flash]. Exactly 256 threads. Two
// candidates per lane, with the lower original ID winning every tie.
// The bias changes selection only. All final weights use raw logits.
fn route() {
    let logits: u32 = param(0) + group() * 512;
    let ids: u32 = param(2) + group() * 10;
    let weights: u32 = param(3) + group() * 10;
    let mut lo: f32 = resid_score(logits, id());
    let mut hi: f32 = resid_score(logits, id() + 256);
    let mut rank: u32 = 0;
    while rank < 10 {
        let mut score: f32 = lo;
        let mut expert: u32 = id();
        if hi > lo {
            score = hi;
            expert += 256;
        }
        let mut offset: u32 = 1;
        while offset < 32 {
            let other: f32 = xor(score, offset);
            let peer: u32 = xor(expert as f32, offset) as u32;
            if other > score || (other == score && peer < expert) {
                score = other;
                expert = peer;
            }
            offset *= 2;
        }
        if id() % 32 == 0 {
            share(512 + id() / 32, score);
            share(520 + id() / 32, expert as f32);
        }
        barrier();
        if id() == 0 {
            let mut w: u32 = 1;
            while w < 8 {
                let best: f32 = shared(512 + w);
                let best_id: u32 = shared(520 + w) as u32;
                if best > score || (best == score && best_id < expert) {
                    score = best;
                    expert = best_id;
                }
                w += 1;
            }
            share(528, expert as f32);
            // GGML consumes the selected experts in descending score order.
            // The independent engine uses ascending expert IDs.
            let mut j: u32 = rank;
            while j > 0 && ggml_profile() == 0 {
                let prev: u32 = bits(ids + j - 1);
                if prev < expert {
                    break;
                }
                store(ids + j, prev);
                j -= 1;
            }
            store(ids + j, expert);
        }
        barrier();
        let chosen: u32 = shared(528) as u32;
        if id() == chosen {
            lo = -as_f(2139095040);
        }
        if id() + 256 == chosen {
            hi = -as_f(2139095040);
        }
        barrier();
        rank += 1;
    }
    if ggml_profile() == 1 {
        let mut x: f32 = 0.0;
        if id() < 10 {
            x = resid_sigmoid(get(logits + bits(ids + id())));
        }
        let denominator: f32 = maxf(ggml_warp(x), 6.103515625e-5);
        if id() < 10 {
            put(weights + id(), fast_div(x, denominator) * 3.16);
        }
        return;
    }
    if id() == 0 {
        let mut total: f32 = 0.0;
        let mut i: u32 = 0;
        while i < 10 {
            let x: f32 = resid_sigmoid(get(logits + bits(ids + i)));
            total += x;
            put(weights + i, x);
            i += 1;
        }
        let scale: f32 = 3.16 / maxf(total, 6.103515625e-5);
        i = 0;
        while i < 10 {
            put(weights + i, get(weights + i) * scale);
            i += 1;
        }
    }
}

// [products, probabilities, norm, output, latent]. Exactly 256 threads.
// Stage the ordered sum in the output so normalization does not reread
// the ten expert products. Each thread consumes only its own columns.
fn combine() {
    let latent: u32 = param(4);
    let weights: u32 = param(1) + group() * 10;
    let part: u32 = param(0) + group() * 10 * latent;
    let dst: u32 = param(3) + group() * latent;
    let mut sq: f32 = 0.0;
    let mut e: u32 = id();
    while e < latent {
        let mut v: f32 = 0.0;
        let mut i: u32 = 0;
        while i < 10 {
            if ggml_profile() == 1 {
                // MUL is materialized before GGML's nine ordered ADDs.
                v += get(weights + i) * get(part + i * latent + e);
            } else {
                v = fma(get(weights + i), get(part + i * latent + e), v);
            }
            i += 1;
        }
        put(dst + e, v);
        sq = fma(v, v, sq);
        e += threads();
    }
    let mut inv: f32 = 0.0;
    if ggml_profile() == 1 {
        inv = ggml_rms(dst, latent);
    } else {
        inv = 1.0 / sqrt(resid_sum(sq) / (latent as f32) + 1.0e-5);
    }
    e = id();
    while e < latent {
        put(dst + e, get(dst + e) * inv * get(param(2) + e));
        e += threads();
    }
}
