// The scheduler gives each helper a unique, ascending list of top-k slots.
// Preserve raw product bits including signed zero across both transfers.
fn peer_pack() {
    let i: u32 = group() * 256 + id();
    if i < param(3) {
        let w: u32 = param(2);
        let slot: u32 = bits(param(0) + i / w);
        store(param(4) + i, bits(param(1) + slot * w + i % w));
    }
}
fn peer_scatter() {
    let i: u32 = group() * 256 + id();
    if i < param(3) {
        let w: u32 = param(2);
        let slot: u32 = bits(param(0) + i / w);
        store(param(1) + slot * w + i % w, bits(param(4) + i));
    }
}

// Two groups per row. The token embedding stays in its original Q8_0 or BF16
// representation. Avoid a 4-byte read across the final code in the file.
fn draft_pair() {
    let width: u32 = param(5);
    let row: u32 = group() / 2;
    let source: u32 = group() & 1;
    let token: u32 = bits(param(0) + row);
    let base: u32 = param(4) + group() * width;
    let mut sq: f32 = 0.0;
    let mut k: u32 = id();
    while k < width {
        let mut v: f32 = 0.0;
        if source == 1 {
            v = get(param(1) + row * width + k);
        } else {
            if token < 262144 {
                if param(6) == 1 {
                    // Use a word index throughout. Byte offsets can exceed
                    // signed 32 bits for a 5632-wide embedding.
                    let elem: u32 = token * width + k;
                    let pair: u32 = weight(elem >> 1);
                    v = as_f(((pair >> ((elem & 1) * 16)) & 65535) << 16);
                } else {
                    let block: u32 = (token * (width / 32) + k / 32) * 34;
                    let off: u32 = block + 2 + (k & 31);
                    let code: u32 = (weight(off >> 2) >> ((off & 3) * 8)) & 255;
                    v = float(proj_word(block) & 65535) * (((code ^ 128) as f32) - 128.0);
                }
            } else {
                v = as_f(2143289344);
            }
        }
        put(base + k, v);
        sq = fma(v, v, sq);
        k += 256;
    }
    let mut inv: f32 = 0.0;
    if ggml_profile() == 1 {
        inv = ggml_rms(base, width);
    } else {
        inv = 1.0 / sqrt(resid_sum(sq) / (width as f32) + 1.0e-5);
    }
    let mut norm: u32 = param(2);
    if source == 1 {
        norm = param(3);
    }
    k = id();
    while k < width {
        put(base + k, (get(base + k) * inv) * get(norm + k));
        k += 256;
    }
}

// mode 0: norm(x), 1: norm(x + attn), 2: norm(x + (shared + routed)).
// Save the unnormalized residual for the FFN. Flash uses the same
// normalized FFN input for both the shared branch and the router.
fn draft_norm() {
    let width: u32 = param(5);
    let base: u32 = group() * width;
    let mode: u32 = param(6);
    let mut k: u32 = id();
    let mut sq: f32 = 0.0;
    while k < width {
        let i: u32 = base + k;
        let mut x: f32 = get(param(0) + i);
        if mode == 1 {
            x += get(param(1) + i);
            put(param(2) + i, x);
        }
        if mode == 2 {
            x += get(param(1) + i) + get(param(2) + i);
        }
        put(param(4) + i, x);
        sq = fma(x, x, sq);
        k += 256;
    }
    let mut inv: f32 = 0.0;
    if ggml_profile() == 1 {
        inv = ggml_rms(param(4) + base, width);
    } else {
        inv = 1.0 / sqrt(resid_sum(sq) / (width as f32) + 1.0e-5);
    }
    k = id();
    while k < width {
        let v: f32 = (get(param(4) + base + k) * inv) * get(param(3) + k);
        put(param(4) + base + k, v);
        if mode == 1 && param(7) != 0 {
            put(param(7) + base + k, v);
        }
        k += 256;
    }
}

// Reduce 1024 logits per group then 256 partial pairs per row. The best
// token is the smallest index on ties. A second winner yields gap zero.
// Propagate a nonfinite flag across both passes before accepting any row.
// A card that holds only a part of the vocabulary passes its groups per row in
// param(4) and the first one in param(5). Zero groups mean the complete one.
fn draft_pick() {
    let lane: u32 = id();
    let mut parts: u32 = param(4);
    if parts == 0 {
        parts = 256;
    }
    let mut top: f32 = -as_f(2139095040);
    let mut second: f32 = top;
    let mut token: u32 = 262144;
    let mut invalid: f32 = 0.0;
    if param(2) == 0 {
        let shift: u32 = param(5) * 1024;
        let first: u32 = param(0) + (group() / parts) * (parts * 1024);
        let mut k: u32 = (group() % parts) * 1024 + lane;
        let mut j: u32 = 0;
        while j < 4 {
            let x: f32 = get(first + k);
            if (as_u(x) & 2139095040) == 2139095040 {
                invalid = 1.0;
            }
            if x > top {
                second = top;
                top = x;
                token = shift + k;
            } else {
                second = maxf(second, x);
            }
            j += 1;
            k += 256;
        }
    } else if lane < parts {
        let src: u32 = param(0) + (group() * parts + lane) * 3;
        token = bits(src);
        top = get(src + 1);
        second = get(src + 2);
        if token >= 262144 {
            invalid = 1.0;
        }
    }
    share(lane, top);
    share(lane + 256, second);
    share(lane + 512, token as f32);
    share(lane + 768, invalid);
    let mut step: u32 = 128;
    while step > 0 {
        barrier();
        if lane < step {
            let b: u32 = lane + step;
            let x: f32 = shared(b);
            let t: u32 = shared(b + 512) as u32;
            if x > top || (x == top && t < token) {
                second = maxf(top, shared(b + 256));
                token = t;
                top = x;
            } else {
                second = maxf(second, x);
            }
            invalid = maxf(invalid, shared(b + 768));
            share(lane, top);
            share(lane + 256, second);
            share(lane + 512, token as f32);
            share(lane + 768, invalid);
        }
        step = step / 2;
    }
    if lane == 0 {
        let dst: u32 = param(1) + group() * 3;
        if invalid != 0.0 {
            token = 262144;
        }
        store(dst, token);
        put(dst + 1, top);
        put(dst + 2, second);
        if param(2) == 1 {
            store(param(3) + group(), token);
        }
    }
}

// Every score that a draw with min_p may accept, per 1024 scores: their
// number, then up to 15 pairs of token and score. The bound lies below the
// host's, which decides with the exact weights. More than 15, or a row that
// draft_pick found invalid, makes the host read the complete row. param(4) and
// param(5) select a part of the vocabulary as in draft_pick.
fn draft_keep() {
    let lane: u32 = id();
    let mut parts: u32 = param(4);
    if parts == 0 {
        parts = 256;
    }
    let row: u32 = group() / parts;
    let best: u32 = param(1) + row * 3;
    let top: f32 = get(best + 1);
    let reach: f32 = as_f(param(2));
    let low: f32 = (top + reach) - 4.0e-6 * (2.0 * maxf(top, -top) - reach + 1.0);
    let shift: u32 = param(5) * 1024;
    let first: u32 = param(0) + row * (parts * 1024);
    let base: u32 = (group() % parts) * 1024 + lane;
    let mut n: u32 = 0;
    let mut j: u32 = 0;
    while j < 1024 {
        if get(first + base + j) >= low {
            n += 1;
        }
        j += 256;
    }
    share(lane, n as f32);
    barrier();
    let mut at: u32 = 0;
    let mut i: u32 = 0;
    while i < lane {
        at += shared(i) as u32;
        i += 1;
    }
    let dst: u32 = param(3) + group() * 31;
    if lane == 255 {
        n += at;
        if bits(best) >= 262144 {
            n = 1024;
        }
        store(dst, n);
    }
    j = 0;
    while j < 1024 {
        let x: f32 = get(first + base + j);
        if x >= low && at < 15 {
            store(dst + 1 + 2 * at, shift + base + j);
            store(dst + 2 + 2 * at, as_u(x));
            at += 1;
        }
        j += 256;
    }
}

// Two contiguous column shards. Preserve every output bit, including -0.
fn tensor_join() {
    let i: u32 = group() * 256 + id();
    let n: u32 = param(2);
    if i < param(3) {
        let dst: u32 = param(1) + (i / n) * (2 * n) + i % n;
        store(dst, bits(param(0) + i));
        store(dst + n, bits(param(0) + param(3) + i));
    }
}
