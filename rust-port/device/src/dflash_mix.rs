// Nano DFlash2. Each launch has 256 lanes. All offsets count FP32 words.
// Convolution spans one proposal only. The projection of the normalized
// input supplies both the pre- and post-sublayer corrections. Neither
// position zero nor a new proposal may see a previous block's last row.
//
// rows * 12 groups, [src, delta, base, dst, phase]. The two activation
// buffers must be disjoint. The learned base is [2, 2, 3072], while the
// input-dependent delta is [rows, 2, 2, 192] with 16 channels per group.
fn df_conv() {
    let row: u32 = group() / 12;
    let col: u32 = (group() % 12) * 256 + id();
    let i: u32 = row * 3072 + col;
    let base: u32 = param(2) + param(4) * 6144 + col;
    let delta: u32 = param(1) + row * 768 + param(4) * 384 + (col >> 4);
    let mut x: f32 = (get(base) + get(delta)) * get(param(0) + i);
    if row != 0 {
        x = fma(
            get(base + 3072) + get(delta + 192),
            get(param(0) + i - 3072),
            x,
        );
    }
    put(param(3) + i, x);
}

// rows groups, [inv_freq, angles, position]. inv_freq[i] = 10000^(-i/64).
// Construct the shared 64 cosine/sine pairs once per position, outside
// the layer loop. Range reduction uses the high and low parts of pi/2.
// Even at the context limit (2^20), the reduced argument stays within
// +/-0.91. Evaluate both Taylor series by FMA on this small interval.
fn df_angles() {
    if id() >= 64 {
        return;
    }
    let x: f32 = ((param(2) + group()) as f32) * get(param(0) + id());
    let quadrant: u32 = fma(x, 0.6366197723675814, 0.5) as u32;
    let q: f32 = quadrant as f32;
    let hi: f32 = fma(-q, 1.5707963705062866, x);
    let r: f32 = fma(q, 4.371138828673793e-8, hi);
    let z: f32 = r * r;
    let mut s: f32 = fma(z, 1.6059043836821613e-10, -2.505210838544172e-8);
    s = fma(s, z, 2.7557319223985893e-6);
    s = fma(s, z, -1.984126984126984e-4);
    s = fma(s, z, 8.333333333333333e-3);
    s = fma(s, z, -0.16666666666666666);
    s = fma(s * z, r, r);
    let mut c: f32 = fma(z, 2.08767569878681e-9, -2.755731922398589e-7);
    c = fma(c, z, 2.48015873015873e-5);
    c = fma(c, z, -1.388888888888889e-3);
    c = fma(c, z, 0.041666666666666664);
    c = fma(c, z, -0.5);
    c = fma(c, z, 1.0);
    if (quadrant & 1) != 0 {
        let tmp: f32 = c;
        c = -s;
        s = tmp;
    }
    if (quadrant & 2) != 0 {
        c = -c;
        s = -s;
    }
    let dst: u32 = param(1) + group() * 128 + id();
    put(dst, c);
    put(dst + 64, s);
}

// [Q,K,V,q_norm,k_norm,K_cache,V_cache,angles,position,speculative].
// Rows of Q have 16 heads. K and V have 2. Each group processes two
// 128-dimensional heads. A commit only computes K/V (rows groups). A
// proposal also normalizes Q in place (rows * 9 groups). Store its K/V
// in separate [2048,2064) slots, leaving all committed rows intact.
fn df_rope() {
    let mut row: u32 = group();
    let mut pair: u32 = 8;
    if param(9) != 0 {
        row = group() / 9;
        pair = group() % 9;
    }
    let col: u32 = id() & 127;
    let mut src: u32 = param(0) + (row * 8 + pair) * 256 + id();
    let mut dst: u32 = src;
    let mut norm: u32 = param(3);
    if pair == 8 {
        let mut slot: u32 = (param(8) + row) & 2047;
        if param(9) != 0 {
            slot = 2048 + row;
        }
        src = param(1) + row * 256 + id();
        dst = param(5) + slot * 256 + id();
        norm = param(4);
        store(
            param(6) + slot * 256 + id(),
            bits(param(2) + row * 256 + id()),
        );
    }
    let v: f32 = get(src);
    let partial: f32 = sum(v * v);
    if (id() & 31) == 0 {
        share(256 + (id() >> 5), partial);
    }
    barrier();
    let first: u32 = 256 + ((id() >> 7) * 4);
    let sq: f32 = shared(first) + shared(first + 1) + shared(first + 2) + shared(first + 3);
    let inv: f32 = 1.0 / sqrt(sq * 0.0078125 + 1.0e-6);
    let x: f32 = (v * inv) * get(norm + col);
    share(id(), x);
    barrier();
    let angle: u32 = param(7) + row * 128 + (col & 63);
    let mut y: f32 = shared(id() ^ 64);
    if col < 64 {
        y = -y;
    }
    put(dst, fma(y, get(angle + 64), x * get(angle)));
}

// Each logical warp computes a 128-term dot with four coalesced loads.
// All lanes participate even on a short tail because Intel's SIMD16
// exchange across the logical warp uses a workgroup barrier.
fn df_score(q: u32, a: f32, b: f32, c: f32, d: f32) -> f32 {
    let mut x: f32 = get(q) * a;
    x = fma(get(q + 32), b, x);
    x = fma(get(q + 64), c, x);
    x = fma(get(q + 96), d, x);
    let z: f32 = sum(x) * 0.08838834764831845;
    // A negative infinity must also contaminate the denominator. Otherwise
    // its zero softmax weight could mask a failed projection.
    if (as_u(z) & 2139095040) == 2139095040 {
        return as_f(2143289344);
    }
    return z;
}

fn df_peak(base: u32) -> f32 {
    let a: f32 = maxf(shared(base), shared(base + 1));
    let b: f32 = maxf(shared(base + 2), shared(base + 3));
    let c: f32 = maxf(shared(base + 4), shared(base + 5));
    let d: f32 = maxf(shared(base + 6), shared(base + 7));
    return maxf(maxf(a, b), maxf(c, d));
}

fn df_denom(base: u32) -> f32 {
    return (shared(base) + shared(base + 1)) + (shared(base + 2) + shared(base + 3));
}

fn df_slot(position: u32, committed: u32) -> u32 {
    if position < committed {
        return position & 2047;
    }
    return 2048 + (position - committed);
}

// Both launches take [Q,K_cache,V_cache,out,partials,committed,rows].
// Each 128-key tile yields four 130-word partials (128 numerator values,
// peak, denominator), for four neighboring queries sharing a KV head.
// Partial storage is [rows,16,tiles,130], where tiles is the largest live
// row's tile count. No full attention-score matrix is materialized.
//
// rows * 4 * ceil(min(2048, committed + rows)/128) groups.
fn df_attn() {
    let pos: u32 = param(5);
    let tiles: u32 = (attn_limit(2048, pos + param(6)) + 127) / 128;
    let quartet: u32 = group() / tiles;
    let end: u32 = pos + quartet / 4 + 1;
    let window: u32 = attn_limit(end, 2048);
    let offset: u32 = (group() % tiles) * 128;
    if offset >= window {
        return;
    }
    let start: u32 = (end - window) + offset;
    let count: u32 = attn_limit(window - offset, 128);
    let kv: u32 = ((quartet >> 1) & 1) * 128;
    let warp: u32 = id() >> 5;
    let lane: u32 = id() & 31;
    let q: u32 = param(0) + quartet * 512 + lane;
    let mut p0: f32 = as_f(4286578688);
    let mut p1: f32 = p0;
    let mut p2: f32 = p0;
    let mut p3: f32 = p0;
    let mut i: u32 = 0;
    while i < count {
        let col: u32 = i + warp;
        let slot: u32 = df_slot(start + attn_limit(col, count - 1), pos);
        let key: u32 = param(1) + slot * 256 + kv + lane;
        let a: f32 = get(key);
        let b: f32 = get(key + 32);
        let c: f32 = get(key + 64);
        let d: f32 = get(key + 96);
        let s0: f32 = df_score(q, a, b, c, d);
        let s1: f32 = df_score(q + 128, a, b, c, d);
        let s2: f32 = df_score(q + 256, a, b, c, d);
        let s3: f32 = df_score(q + 384, a, b, c, d);
        if lane == 0 && col < count {
            p0 = maxf(p0, s0);
            p1 = maxf(p1, s1);
            p2 = maxf(p2, s2);
            p3 = maxf(p3, s3);
            share(col, s0);
            share(col + 128, s1);
            share(col + 256, s2);
            share(col + 384, s3);
        }
        i += 8;
    }
    if lane == 0 {
        share(512 + warp, p0);
        share(520 + warp, p1);
        share(528 + warp, p2);
        share(536 + warp, p3);
    }
    barrier();
    p0 = df_peak(512);
    p1 = df_peak(520);
    p2 = df_peak(528);
    p3 = df_peak(536);
    let mut w0: f32 = 0.0;
    let mut w1: f32 = 0.0;
    let mut w2: f32 = 0.0;
    let mut w3: f32 = 0.0;
    if id() < count {
        w0 = exp(shared(id()) - p0);
        w1 = exp(shared(id() + 128) - p1);
        w2 = exp(shared(id() + 256) - p2);
        w3 = exp(shared(id() + 384) - p3);
        share(id(), w0);
        share(id() + 128, w1);
        share(id() + 256, w2);
        share(id() + 384, w3);
    }
    let d0: f32 = sum(w0);
    let d1: f32 = sum(w1);
    let d2: f32 = sum(w2);
    let d3: f32 = sum(w3);
    if lane == 0 && warp < 4 {
        share(544 + warp, d0);
        share(548 + warp, d1);
        share(552 + warp, d2);
        share(556 + warp, d3);
    }
    barrier();
    let stride: u32 = tiles * 130;
    let dst: u32 = param(4) + quartet * 4 * stride + (group() % tiles) * 130;
    if id() == 0 {
        put(dst + 128, p0);
        put(dst + 129, df_denom(544));
        put(dst + stride + 128, p1);
        put(dst + stride + 129, df_denom(548));
        put(dst + 2 * stride + 128, p2);
        put(dst + 2 * stride + 129, df_denom(552));
        put(dst + 3 * stride + 128, p3);
        put(dst + 3 * stride + 129, df_denom(556));
    }
    // Two half-tiles run concurrently. Each V load feeds four weighted
    // sums. Reuse the peak and denominator scratch for the second half.
    let k: u32 = id() & 127;
    let mut y0: f32 = 0.0;
    let mut y1: f32 = 0.0;
    let mut y2: f32 = 0.0;
    let mut y3: f32 = 0.0;
    i = (id() >> 7) * 64;
    let last: u32 = attn_limit(i + 64, count);
    while i < last {
        let value: f32 = get(param(2) + df_slot(start + i, pos) * 256 + kv + k);
        y0 = fma(shared(i), value, y0);
        y1 = fma(shared(i + 128), value, y1);
        y2 = fma(shared(i + 256), value, y2);
        y3 = fma(shared(i + 384), value, y3);
        i += 1;
    }
    barrier();
    if id() >= 128 {
        share(512 + k, y0);
        share(640 + k, y1);
        share(768 + k, y2);
        share(896 + k, y3);
    }
    barrier();
    if id() < 128 {
        put(dst + k, y0 + shared(512 + k));
        put(dst + stride + k, y1 + shared(640 + k));
        put(dst + 2 * stride + k, y2 + shared(768 + k));
        put(dst + 3 * stride + k, y3 + shared(896 + k));
    }
}

// rows * 16 groups. Merge only this row's live tiles with a common
// logit maximum. A short first row can have fewer tiles than the last.
fn df_reduce() {
    let pos: u32 = param(5);
    let stride: u32 = (attn_limit(2048, pos + param(6)) + 127) / 128;
    let tiles: u32 = (attn_limit(2048, pos + group() / 16 + 1) + 127) / 128;
    let src: u32 = param(4) + group() * stride * 130;
    if id() < tiles {
        let mut peak: f32 = get(src + 128);
        let mut i: u32 = 1;
        while i < tiles {
            peak = maxf(peak, get(src + i * 130 + 128));
            i += 1;
        }
        let m: f32 = exp(get(src + id() * 130 + 128) - peak);
        share(id(), m);
        share(id() + 16, m * get(src + id() * 130 + 129));
    }
    barrier();
    if id() < 128 {
        let mut numerator: f32 = 0.0;
        let mut denominator: f32 = 0.0;
        let mut j: u32 = 0;
        while j < tiles {
            numerator = fma(shared(j), get(src + j * 130 + id()), numerator);
            denominator += shared(j + 16);
            j += 1;
        }
        put(param(3) + group() * 128 + id(), numerator / denominator);
    }
}
