// Rough scores from a 2-bit output matrix, then the exact scores of the best
// ten tokens from the full matrix. Order: higher score, then smaller token.

// Strictly after the previous winner in the output order.
fn rough_after(x: f32, token: u32, top: f32, last: u32) -> u32 {
    if x < top || (x == top && token > last) {
        return 1;
    }
    return 0;
}

// Best token of all 256 lanes, 262144 for none. Waves reduce by shuffles.
// Their eight winners stay in shared words 64..80 until the next barrier.
fn rough_reduce(best: f32, token: u32) -> u32 {
    let mut m: f32 = best;
    let mut step: u32 = 1;
    while step < 32 {
        m = maxf(m, xor(m, step));
        step *= 2;
    }
    let mut k: f32 = 262144.0;
    if best == m {
        k = token as f32;
    }
    step = 1;
    while step < 32 {
        k = minf(k, xor(k, step));
        step *= 2;
    }
    if (id() & 31) == 0 {
        share(64 + (id() >> 5), m);
        share(72 + (id() >> 5), k);
    }
    barrier();
    let mut top: f32 = shared(64);
    let mut at: f32 = shared(72);
    let mut i: u32 = 1;
    while i < 8 {
        let x: f32 = shared(64 + i);
        let t: f32 = shared(72 + i);
        if x > top || (x == top && t < at) {
            top = x;
            at = t;
        }
        i += 1;
    }
    return at as u32;
}
fn rough_top() -> f32 {
    let mut top: f32 = shared(64);
    let mut i: u32 = 1;
    while i < 8 {
        top = maxf(top, shared(64 + i));
        i += 1;
    }
    return top;
}

// Four consecutive codes per byte mask, in the input's own byte order. The
// host has already put code 4m+k of a word at bit 2(m+4k).
fn rough_dot(v: u32, x: u32) -> f32 {
    let mask: u32 = 50529027;
    return dot4(v & mask, bits(x))
        + dot4((v >> 2) & mask, bits(x + 1))
        + dot4((v >> 4) & mask, bits(x + 2))
        + dot4((v >> 6) & mask, bits(x + 3));
}

// One column per lane. Panels hold 256 columns, a group of 128 inputs has
// eight code words and one word with its binary16 scale and zero point.
// Shared words 0..44 hold the sums of the input codes.
fn rough_score(column: u32) -> f32 {
    let n: u32 = param(3);
    let mut acc: f32 = 0.0;
    let mut g: u32 = 0;
    while g < n {
        let at: u32 = ((column >> 8) * n + g) * 2304 + id();
        // Name all loads first, so that they can wait together.
        let a: u32 = weight(at);
        let b: u32 = weight(at + 256);
        let c: u32 = weight(at + 512);
        let d: u32 = weight(at + 768);
        let e: u32 = weight(at + 1024);
        let f: u32 = weight(at + 1280);
        let h: u32 = weight(at + 1536);
        let i: u32 = weight(at + 1792);
        let scale: u32 = weight(at + 2048);
        let x: u32 = param(0) + g * 32;
        let mut dot: f32 = rough_dot(a, x) + rough_dot(b, x + 4);
        dot += rough_dot(c, x + 8) + rough_dot(d, x + 12);
        dot += rough_dot(e, x + 16) + rough_dot(f, x + 20);
        dot += rough_dot(h, x + 24) + rough_dot(i, x + 28);
        // Both terms are exact integers below 2^24.
        dot = dot - ((scale >> 16) as f32) * shared(g);
        acc = fma(dot, float(scale & 65535) * get(param(1) + g * 4), acc);
        g += 1;
    }
    return acc;
}

// 512 columns per group. Writes its ten best pairs (token, score).
fn rough_head() {
    let lane: u32 = id();
    let n: u32 = param(3);
    let mut i: u32 = 0;
    while i < n {
        let g: u32 = i + (lane >> 5);
        let mut x: f32 = 0.0;
        if g < n {
            x = dot4(bits(param(0) + g * 32 + (lane & 31)), 16843009);
        }
        x = sum(x);
        if g < n && (lane & 31) == 0 {
            share(g, x);
        }
        i += 8;
    }
    barrier();
    // param(4) is the first token of this card's part of the matrix.
    let column: u32 = group() * 512 + lane;
    let s0: f32 = rough_score(column);
    let s1: f32 = rough_score(column + 256);
    let c0: u32 = param(4) + column;
    let c1: u32 = c0 + 256;
    barrier();
    let mut top: f32 = as_f(2139095040);
    let mut last: u32 = 0;
    let mut r: u32 = 0;
    while r < 10 {
        let mut best: f32 = as_f(4286578688);
        let mut token: u32 = 262144;
        if rough_after(s0, c0, top, last) != 0 {
            best = s0;
            token = c0;
        }
        if rough_after(s1, c1, top, last) != 0 && s1 > best {
            best = s1;
            token = c1;
        }
        last = rough_reduce(best, token);
        top = rough_top();
        if lane == 0 {
            store(param(2) + (group() * 10 + r) * 2, last);
            put(param(2) + (group() * 10 + r) * 2 + 1, top);
        }
        barrier();
        r += 1;
    }
}

// The ten best of all groups' pairs, in one group: tokens, and their scores
// 20 words behind them.
fn rough_merge() {
    let lane: u32 = id();
    let mut top: f32 = as_f(2139095040);
    let mut last: u32 = 0;
    let mut r: u32 = 0;
    while r < 10 {
        let mut best: f32 = as_f(4286578688);
        let mut token: u32 = 262144;
        let mut i: u32 = lane;
        while i < param(1) {
            let t: u32 = bits(param(0) + i * 2);
            let x: f32 = get(param(0) + i * 2 + 1);
            if rough_after(x, t, top, last) != 0 && (x > best || (x == best && t < token)) {
                best = x;
                token = t;
            }
            i += 256;
        }
        last = rough_reduce(best, token);
        top = rough_top();
        if lane == 0 {
            store(param(2) + r, last);
            put(param(2) + 20 + r, top);
        }
        barrier();
        r += 1;
    }
}

// One token per group, from the full INT8 matrix. The sums follow the order
// of quant_project, so the score has the bits of the full product.
fn rough_exact() {
    let lane: u32 = id();
    let token: u32 = bits(param(2) + group());
    let column: u32 = token - param(6);
    if token >= 262144 {
        if lane == 0 {
            store(param(3) + group(), 2143289344);
        }
        return;
    }
    let blocks: u32 = param(4);
    let word: u32 = lane & 7;
    let mut i: u32 = 0;
    while i < blocks {
        let b: u32 = i + (lane >> 3);
        let mut dot: f32 = 0.0;
        let mut d: f32 = 0.0;
        if b < blocks {
            let mut a: u32 = 0;
            if param(5) == 3 {
                // Tiles of 64 columns, dot_pack.
                let col: u32 = column & 63;
                let at: u32 = ((column >> 6) * blocks + b) * 544;
                a = weight(at + (word >> 2) * 256 + col * 4 + (word & 3));
                d = proj_scale(weight(at + 512 + (col >> 1)) >> ((col & 1) * 16));
            } else if param(5) != 0 {
                // Panels of 16 columns, amd_pack_q8 (1) or intel_pack_q8 (2).
                let col: u32 = column & 15;
                let at: u32 = ((column >> 4) * blocks + b) * 136;
                let mut code: u32 =
                    (word >> 2) * 64 + (col + ((word >> 1) & 1) * 16) * 2 + (word & 1);
                if param(5) == 2 {
                    code = word * 16 + col;
                }
                a = weight(at + code);
                d = proj_scale(weight(at + 128 + (col >> 1)) >> ((col & 1) * 16));
            } else {
                let at: u32 = (column * blocks + b) * 34;
                a = proj_word(at + 2 + word * 4);
                d = proj_scale(proj_word(at));
            }
            dot = dot4(a, bits(param(0) + b * 8 + word));
        }
        dot += xor(dot, 1);
        dot += xor(dot, 2);
        dot += xor(dot, 4);
        if b < blocks && word == 0 {
            share(b, dot);
            share(256 + b, d * get(param(1) + b));
        }
        i += 32;
    }
    barrier();
    if lane == 0 {
        let mut result: f32 = 0.0;
        let mut b: u32 = 0;
        while b < blocks {
            result = fma(shared(b), shared(256 + b), result);
            b += 1;
        }
        put(param(3) + group(), result);
    }
}

// Same record as draft_pick. The second score is that of the second best
// candidate, which can be lower than the second best of the whole vocabulary.
fn rough_pick() {
    if id() != 0 {
        return;
    }
    let mut top: f32 = as_f(4286578688);
    let mut second: f32 = top;
    let mut token: u32 = 262144;
    let mut invalid: u32 = 0;
    let mut i: u32 = 0;
    while i < 10 {
        let x: f32 = get(param(1) + i);
        let t: u32 = bits(param(0) + i);
        if (as_u(x) & 2139095040) == 2139095040 {
            invalid = 1;
        }
        if x > top || (x == top && t < token) {
            second = maxf(top, second);
            top = x;
            token = t;
        } else {
            second = maxf(second, x);
        }
        i += 1;
    }
    if invalid != 0 {
        token = 262144;
    }
    store(param(2), token);
    put(param(2) + 1, top);
    put(param(2) + 2, second);
    store(param(3), token);
}

// `rough_pick` for two lists, each from one half of the tokens: ten tokens,
// their exact scores, their rough ones. Only the ten best by rough score
// count, as if one card had ranked all tokens.
fn rough_join() {
    if id() != 0 {
        return;
    }
    let mut top: f32 = as_f(4286578688);
    let mut second: f32 = top;
    let mut token: u32 = 262144;
    let mut invalid: u32 = 0;
    let mut i: u32 = 0;
    while i < 20 {
        let at: u32 = param(i / 10) + i % 10;
        let t: u32 = bits(at);
        let x: f32 = get(at + 10);
        let rough: f32 = get(at + 20);
        let mut before: u32 = 0;
        let mut j: u32 = 0;
        while j < 20 {
            let other: u32 = param(j / 10) + j % 10;
            if rough_after(rough, t, get(other + 20), bits(other)) != 0 {
                before += 1;
            }
            j += 1;
        }
        if before < 10 {
            if (as_u(x) & 2139095040) == 2139095040 {
                invalid = 1;
            }
            if x > top || (x == top && t < token) {
                second = maxf(top, second);
                top = x;
                token = t;
            } else {
                second = maxf(second, x);
            }
        }
        i += 1;
    }
    if invalid != 0 {
        token = 262144;
    }
    store(param(2), token);
    put(param(2) + 1, top);
    put(param(2) + 2, second);
    store(param(3), token);
}
