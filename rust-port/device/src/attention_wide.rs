// CUDA attention over several heads per warp. The parameter record, scratch
// layout and order of additions are those of attention.rs, so either set of
// kernels may run. Compiled for CUDA only. No static shared allocation.

// Sums of eight values over the 32 lanes. Every step halves the values a
// lane holds and adds the same pairs as the ascending XOR tree of sum().
// Lane l returns the sum of value eight_owner(l).
fn sum_eight(mut v: [f32; 8]) -> f32 {
    let lane: u32 = id();
    let mut half: usize = 4;
    for step in 0..3 {
        let upper: bool = (lane >> step) & 1 == 1;
        for i in 0..half {
            let keep: f32 = if upper { v[i + half] } else { v[i] };
            let give: f32 = if upper { v[i] } else { v[i + half] };
            v[i] = keep + xor(give, 1 << step);
        }
        half /= 2;
    }
    let x: f32 = v[0] + xor(v[0], 8);
    return x + xor(x, 16);
}

fn eight_owner(lane: u32) -> u32 {
    return (lane & 1) * 4 + (lane & 2) + ((lane >> 2) & 1);
}

// rows * heads / 8 * ceil(min(position + rows, top) / 64) warps, eight to a
// group. A warp keeps eight query heads in registers for 64 keys and widens
// each FP16 key once. Its first eight lanes write one head each.
fn attn_score_eight() {
    let top: u32 = param(19);
    let heads: u32 = param(14);
    let ranges: u32 = (attn_limit(param(16) + param(17), top) + 63) / 64;
    let warp: u32 = group() * 8 + id() / 32;
    let lane: u32 = id() & 31;
    let set: u32 = warp / ranges;
    let row: u32 = set * 8 / heads;
    if row >= param(17) {
        return;
    }
    let count: u32 = attn_limit(param(16) + row + 1, top);
    let mut col: u32 = (warp % ranges) * 64;
    let end: u32 = attn_limit(col + 64, count);
    let src: u32 = param(0) + set * 2048 + lane;
    let mut q: [[f32; 8]; 8] = [[0.0; 8]; 8];
    for h in 0..8 {
        for i in 0..8 {
            q[h][i] = get(src + h as u32 * 256 + i as u32 * 32);
        }
    }
    let dst: u32 = param(11) + (set * 8 + eight_owner(lane & 7)) * top;
    while col < end {
        let key: u32 = attn_key(row, col) * 256 + lane;
        let mut k: [f32; 8] = [0.0; 8];
        for i in 0..8 {
            k[i] = load_half(param(6), key + i as u32 * 32);
        }
        let mut acc: [f32; 8] = [0.0; 8];
        for i in 0..8 {
            for h in 0..8 {
                acc[h] = fma(q[h][i], k[i], acc[h]);
            }
        }
        let score: f32 = sum_eight(acc) * 0.0625;
        if lane < 8 {
            put(dst + col, score);
        }
        col += 1;
    }
}

// Written out below rather than looped over, which keeps the eight values in
// registers instead of in a local array.
fn wide_value(row: u32, first: u32, i: u32, live: u32) -> f32 {
    if i >= live {
        return 0.0;
    }
    return load_half(param(7), attn_key(row, first + i) * 256 + id());
}

fn wide_add(mut acc: [f32; 16], i: u32, live: u32, x: f32) -> [f32; 16] {
    if i < live {
        for h in 0..16 {
            acc[h as usize] = fma(shared(i * 16 + h), x, acc[h as usize]);
        }
    }
    return acc;
}

// rows * heads / 16 * chunks groups. Sixteen heads share the 64 keys of a
// chunk. Their weights fill the 4 KiB of shared memory, one key after the
// other, and eight values are in flight at a time.
fn attn_value_sixteen() {
    let chunks: u32 = param(20);
    let top: u32 = param(19);
    let set: u32 = group() / chunks;
    let chunk: u32 = group() % chunks;
    let row: u32 = set * 16 / param(14);
    let count: u32 = attn_limit(param(16) + row + 1, top);
    let first: u32 = chunk * 64;
    let mut live: u32 = 0;
    if first < count {
        live = attn_limit(count - first, 64);
    }
    let weights: u32 = param(11) + set * 16 * top + first;
    for i in 0..4 {
        let at: u32 = id() + i * 256;
        if at % 64 < live {
            share(
                (at % 64) * 16 + at / 64,
                get(weights + at / 64 * top + at % 64),
            );
        }
    }
    barrier();
    let mut acc: [f32; 16] = [0.0; 16];
    let mut i: u32 = 0;
    while i < live {
        // All eight loads come first, so that they wait together.
        let x0: f32 = wide_value(row, first, i + 0, live);
        let x1: f32 = wide_value(row, first, i + 1, live);
        let x2: f32 = wide_value(row, first, i + 2, live);
        let x3: f32 = wide_value(row, first, i + 3, live);
        let x4: f32 = wide_value(row, first, i + 4, live);
        let x5: f32 = wide_value(row, first, i + 5, live);
        let x6: f32 = wide_value(row, first, i + 6, live);
        let x7: f32 = wide_value(row, first, i + 7, live);
        acc = wide_add(acc, i + 0, live, x0);
        acc = wide_add(acc, i + 1, live, x1);
        acc = wide_add(acc, i + 2, live, x2);
        acc = wide_add(acc, i + 3, live, x3);
        acc = wide_add(acc, i + 4, live, x4);
        acc = wide_add(acc, i + 5, live, x5);
        acc = wide_add(acc, i + 6, live, x6);
        acc = wide_add(acc, i + 7, live, x7);
        i += 8;
    }
    if chunks == 1 {
        let out: u32 = param(13) + set * 4096 + id();
        for h in 0..16 {
            put(out + h * 256, 0.0 + acc[h as usize]);
        }
    } else {
        let out: u32 = param(12) + (set * 16 * chunks + chunk) * 256 + id();
        for h in 0..16 {
            put(out + h * chunks * 256, acc[h as usize]);
        }
    }
}

// attn_gather with eight loads in flight. rows * heads groups.
fn attn_gather_eight() {
    let chunks: u32 = param(20);
    let src: u32 = param(12) + group() * chunks * 256 + id();
    let mut acc: f32 = 0.0;
    let mut i: u32 = 0;
    while i < chunks {
        let mut x: [f32; 8] = [0.0; 8];
        for j in 0..8 {
            if i + j < chunks {
                x[j as usize] = get(src + (i + j) * 256);
            }
        }
        for j in 0..8 {
            if i + j < chunks {
                acc += x[j as usize];
            }
        }
        i += 8;
    }
    put(param(13) + group() * 256 + id(), acc);
}
