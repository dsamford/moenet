// The two adjacent K lanes request the same aligned weight word. Select
// its low or high BF16 by moving the original bits into FP32's high half.
fn df_bf16(word: u32, shift: u32) -> f32 {
    return as_f((weight(word) << shift) & 4294901760);
}

// [input, output, K, N, rows], distinct FP32 ranges, K % 32 == N % 8 == 0.
// Launch ceil(rows / 4) * (N / 8) groups of 256 threads. As in float_project,
// lane l visits l, l+32, ... in order, then sum uses XOR 1, 2, 4, 8, 16.
fn df_project() {
    let k: u32 = param(2);
    let n: u32 = param(3);
    let tiles: u32 = n >> 3;
    let first: u32 = (group() / tiles) * 4;
    let live: u32 = param(4) - first;
    let col: u32 = (group() % tiles) * 8 + (id() >> 5);
    let lane: u32 = id() & 31;
    let shift: u32 = ((lane ^ 1) & 1) * 16;
    let weights: u32 = col * (k >> 1) + (lane >> 1);
    let src: u32 = param(0) + first * k;
    let mut a: f32 = 0.0;
    let mut b: f32 = 0.0;
    let mut c: f32 = 0.0;
    let mut d: f32 = 0.0;
    let mut at: u32 = 0;
    if live >= 4 {
        // Each 128-lane half loads one strip from each of two rows. All
        // eight output columns consume the same 512 floats. Alternate the
        // two banks so the next barrier also retires the previous reads.
        let load: u32 = src + (id() >> 7) * k + (id() & 127);
        let mut bank: u32 = 0;
        while k - at >= 128 {
            let x: f32 = get(load + at);
            let y: f32 = get(load + at + 2 * k);
            let w: u32 = weights + (at >> 1);
            let w0: f32 = df_bf16(w, shift);
            let w1: f32 = df_bf16(w + 16, shift);
            let w2: f32 = df_bf16(w + 32, shift);
            let w3: f32 = df_bf16(w + 48, shift);
            share(bank + id(), x);
            share(bank + id() + 256, y);
            barrier();
            let s: u32 = bank + lane;
            a = fma(w0, shared(s), a);
            b = fma(w0, shared(s + 128), b);
            c = fma(w0, shared(s + 256), c);
            d = fma(w0, shared(s + 384), d);
            a = fma(w1, shared(s + 32), a);
            b = fma(w1, shared(s + 160), b);
            c = fma(w1, shared(s + 288), c);
            d = fma(w1, shared(s + 416), d);
            a = fma(w2, shared(s + 64), a);
            b = fma(w2, shared(s + 192), b);
            c = fma(w2, shared(s + 320), c);
            d = fma(w2, shared(s + 448), d);
            a = fma(w3, shared(s + 96), a);
            b = fma(w3, shared(s + 224), b);
            c = fma(w3, shared(s + 352), c);
            d = fma(w3, shared(s + 480), d);
            bank = bank ^ 512;
            at += 128;
        }
    }
    // Short row groups and the K32 tail need no staging or padding.
    while at < k {
        let v: f32 = df_bf16(weights + (at >> 1), shift);
        let i: u32 = src + at + lane;
        a = fma(v, get(i), a);
        if live > 1 {
            b = fma(v, get(i + k), b);
        }
        if live > 2 {
            c = fma(v, get(i + 2 * k), c);
        }
        if live > 3 {
            d = fma(v, get(i + 3 * k), d);
        }
        at += 32;
    }
    // Intel's final XOR crosses SIMD16 subgroups via a collective barrier.
    // Every branch that contains sum is uniform over the entire workgroup.
    let dst: u32 = param(1) + first * n + col;
    a = sum(a);
    if live > 1 {
        b = sum(b);
    }
    if live > 2 {
        c = sum(c);
    }
    if live > 3 {
        d = sum(d);
    }
    if lane == 0 {
        put(dst, a);
        if live > 1 {
            put(dst + n, b);
        }
        if live > 2 {
            put(dst + 2 * n, c);
        }
        if live > 3 {
            put(dst + 3 * n, d);
        }
    }
}
