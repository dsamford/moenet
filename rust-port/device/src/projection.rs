// Device operations. Matrix offsets are GGUF row-major and never widened on
// the host. Codes for a latent row serve all its selected up projections.
fn pack_codes_group() -> u32 {
    let lane: u32 = id() & 31;
    let block: u32 = group() * 8 + (id() >> 5);
    let mut x: f32 = 0.0;
    if block < param(3) {
        x = get(param(0) + block * 32 + lane);
    }
    let scale: f32 = pack_scale(x);
    let code: u32 = pack_byte(x, scale);
    share(512 + id(), code as f32);
    barrier();
    if block < param(3) && (lane & 3) == 0 {
        let i: u32 = 512 + id();
        let word: u32 = (shared(i) as u32)
            | ((shared(i + 1) as u32) << 8)
            | ((shared(i + 2) as u32) << 16)
            | ((shared(i + 3) as u32) << 24);
        store(param(1) + block * 8 + (lane >> 2), word);
        if lane == 0 {
            put(param(2) + block, scale);
        }
    }
    return 0;
}

fn pack_codes() {
    pack_codes_group();
}

// Identical K32 reduction, minimum normal scale and rounding on both
// standalone and fused paths. The inputs are already rounded to f32.
fn pack_scale(x: f32) -> f32 {
    let mut m: f32 = absf(x);
    let mut step: u32 = 1;
    while step < 32 {
        m = maxf(m, xor(m, step));
        step *= 2;
    }
    let scale: f32 = m / 127.0;
    if scale >= as_f(8388608) {
        return scale;
    }
    return 0.0;
}

fn pack_byte(x: f32, scale: f32) -> u32 {
    if scale != 0.0 {
        return round8(x * (1.0 / scale));
    }
    return 0;
}

// One logical warp owns a K32 block. Shuffle individual unsigned bytes
// (exact as floats), never the packed word. No shared scratch or group
// barrier is needed between consecutive columns on native warp32 devices.
fn pack_epilogue(x: f32, block: u32, codes: u32, scales: u32, limit: u32) -> u32 {
    let scale: f32 = pack_scale(x);
    let a: u32 = pack_byte(x, scale);
    let b: u32 = xor(a as f32, 1) as u32;
    let c: u32 = xor(a as f32, 2) as u32;
    let d: u32 = xor(a as f32, 3) as u32;
    let lane: u32 = id() & 31;
    if block < limit && (lane & 3) == 0 {
        store(
            codes + block * 8 + (lane >> 2),
            a | (b << 8) | (c << 16) | (d << 24),
        );
        if lane == 0 {
            put(scales + block, scale);
        }
    }
    return 0;
}

// Kinds 40 and 41 keep Radiance's int8 rows in Q8_0 blocks. Four of them
// repeat the BF16 scale of their 128 columns. Every other kind has binary16.
fn proj_scale(v: u32) -> f32 {
    if param(7) >= 40 {
        return as_f((v & 65535) << 16);
    }
    return float(v & 65535);
}

// The lower half of a butterfly keeps the sum, the upper half the
// difference, in the order of the reference's FP32 additions.
fn turn(x: f32, step: u32) -> f32 {
    let y: f32 = xor(x, step);
    if (id() & step) == 0 {
        return x + y;
    }
    return y - x;
}

// One scale for 128 values, after an unnormalized Hadamard rotation if
// param(4) is set. A lane owns four neighbors and writes their code word, so
// strides 1 and 2 stay in the lane and no shared memory is needed.
fn pack_rotated() {
    let lane: u32 = id() & 31;
    let unit: u32 = group() * (threads() >> 5) + (id() >> 5);
    let at: u32 = param(0) + unit * 128 + lane * 4;
    let mut a: f32 = 0.0;
    let mut b: f32 = 0.0;
    let mut c: f32 = 0.0;
    let mut d: f32 = 0.0;
    if unit < param(3) {
        a = get(at);
        b = get(at + 1);
        c = get(at + 2);
        d = get(at + 3);
    }
    if param(4) != 0 {
        let e: f32 = a + b;
        let f: f32 = a - b;
        let g: f32 = c + d;
        let h: f32 = c - d;
        a = e + g;
        b = f + h;
        c = e - g;
        d = f - h;
        let mut step: u32 = 1;
        while step < 32 {
            a = turn(a, step);
            b = turn(b, step);
            c = turn(c, step);
            d = turn(d, step);
            step *= 2;
        }
    }
    let scale: f32 = pack_scale(maxf(maxf(absf(a), absf(b)), maxf(absf(c), absf(d))));
    let word: u32 = pack_byte(a, scale)
        | (pack_byte(b, scale) << 8)
        | (pack_byte(c, scale) << 16)
        | (pack_byte(d, scale) << 24);
    if unit < param(3) {
        store(param(1) + unit * 32 + lane, word);
        if (lane & 7) == 0 {
            put(param(2) + unit * 4 + (lane >> 3), scale);
        }
    }
}

fn proj_word(offset: u32) -> u32 {
    let i: u32 = offset >> 2;
    let bit: u32 = (offset & 3) * 8;
    let a: u32 = weight(i);
    if bit == 0 {
        return a;
    }
    return (a >> bit) | (weight(i + 1) << (32 - bit));
}

// Each byte contains one E2M1 nibble. Convert the magnitudes to signed
// half-unit codes 0,1,2,3,4,6,8,12 without a lookup or carries between bytes.
fn proj_mx(v: u32) -> u32 {
    let lo: u32 = v & 16843009;
    let mid: u32 = (v >> 1) & 16843009;
    let high: u32 = (v >> 2) & 16843009;
    let sign: u32 = (v >> 3) & 16843009;
    let positive: u32 =
        lo + mid * 2 + high * 4 + (high & mid) * 2 + (high & lo) + (high & mid & lo) * 2;
    // Complement only seven bits so negative zero cannot carry across bytes.
    return ((positive ^ (sign * 127)) + sign) ^ (sign << 7);
}

// One group per 64 outputs. Four lanes calculate one 32-code dot, then
// accumulate whole blocks in increasing K order with a single rounded FMA.
fn quant_project() {
    let k: u32 = param(4);
    let n: u32 = param(5);
    let tiles: u32 = (n + 63) / 64;
    let job: u32 = param(15) + group() / tiles;
    let col: u32 = (group() % tiles) * 64 + (id() >> 2);
    let lane: u32 = id() & 3;
    let mut expert: u32 = 0;
    let mut row: u32 = job;
    if param(8) != 0 {
        expert = bits(param(9) + job);
        if param(8) == 1 {
            row = job / 10;
        }
    }
    if expert < param(10) || expert >= param(11) {
        return;
    }
    let blocks: u32 = k / 32;
    let mut index: u32 = (expert - param(10)) * n;
    if col < n {
        index += col;
    }
    let mut result: f32 = 0.0;
    let mut b: u32 = 0;
    while b < blocks {
        let q: u32 = row * blocks + b;
        let base: u32 = param(2) + q * 8;
        let mut d: f32 = 0.0;
        let mut a: u32 = 0;
        let mut c: u32 = 0;
        if param(7) == 39 {
            let off: u32 = (index * blocks + b) * 17;
            let e: u32 = proj_word(off) & 255;
            let t: u32 = proj_word(off + 1 + lane * 4);
            a = proj_mx(t);
            c = proj_mx(t >> 4);
            if e < 2 {
                d = as_f(2097152 << e);
            } else {
                d = as_f((e - 1) << 23);
            }
        } else {
            let off: u32 = (index * blocks + b) * 34;
            d = proj_scale(proj_word(off));
            a = proj_word(off + 2 + lane * 4);
            c = proj_word(off + 18 + lane * 4);
        }
        let mut dot: f32 = dot4(a, bits(base + lane)) + dot4(c, bits(base + lane + 4));
        dot += xor(dot, 1);
        dot += xor(dot, 2);
        result = fma(dot, d * get(param(3) + q), result);
        b += 1;
    }
    if col < n && lane == 0 {
        if param(12) != 0 {
            result = act(result);
        }
        put(param(1) + job * param(6) + col, result);
    }
}

// FP32, FP16 and BF16 keep full-precision activations and a separate
// accumulator for every logical CUDA lane, also on other wave widths.
fn float_project() {
    let k: u32 = param(4);
    let n: u32 = param(5);
    let tiles: u32 = (n + 7) / 8;
    let job: u32 = param(15) + group() / tiles;
    let col: u32 = (group() % tiles) * 8 + (id() >> 5);
    let mut expert: u32 = 0;
    let mut row: u32 = job;
    if param(8) != 0 {
        expert = bits(param(9) + job);
        if param(8) == 1 {
            row = job / 10;
        }
    }
    if expert < param(10) || expert >= param(11) {
        return;
    }
    let mut index: u32 = (expert - param(10)) * n;
    if col < n {
        index += col;
    }
    let mut j: u32 = id() & 31;
    let mut acc: f32 = 0.0;
    while j < k {
        let at: u32 = index * k + j;
        let mut w: f32 = 0.0;
        if param(7) == 0 {
            w = as_f(weight(at));
        } else {
            let halfword: u32 = (weight(at >> 1) >> ((j & 1) * 16)) & 65535;
            if param(7) == 1 {
                w = float(halfword);
            } else {
                w = as_f(halfword << 16);
            }
        }
        acc = fma(w, get(param(0) + row * k + j), acc);
        j += 32;
    }
    acc = sum(acc);
    if col < n && (id() & 31) == 0 {
        if param(12) != 0 {
            acc = act(acc);
        }
        put(param(1) + job * param(6) + col, acc);
    }
}
