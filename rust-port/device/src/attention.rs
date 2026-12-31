// Attention for Nano (16 query heads, 4 index heads) and Flash (32, 8).
// One parameter layout for every launch. All offsets are in u32 words.
//
//   0 Q, 1 K, 2 V, 3 normalized index K, 4 index Q, 5 index weights
//   6..=8 persistent K, V and index caches, each packed two halves per word
//   9 index scores [rows, capacity], 10 picks [rows, top]
//   11 scores then probabilities [rows, heads, top]
//   12 partial values [rows, heads, chunks, 256], 13 output [rows, heads, 256]
//   14 heads, 15 index heads, 16 position, 17 rows, 18 capacity, 19 top,
//   20 chunks = ceil(min(position + rows, top) / 64)
//
// All launches use 256 threads. The current batch is cached first. Selection
// and scoring limit each row independently, even when crossing the sparse
// boundary or replaying a shorter suffix over stale cache entries.

fn attn_limit(a: u32, b: u32) -> u32 {
    if a < b {
        return a;
    }
    return b;
}

fn attn_pair(src: u32) -> u32 {
    return half(get(src)) | (half(get(src + 1)) << 16);
}

fn attn_load(base: u32, index: u32) -> f32 {
    let word: u32 = bits(base + (index >> 1));
    return float((word >> ((index & 1) * 16)) & 65535);
}

// rows groups. A single lane owns both halves so concurrent cache writes
// never require read-modify-write or an atomic operation.
fn attn_cache() {
    let row: u32 = group();
    let dst: u32 = param(16) + row;
    let lane: u32 = id();
    if lane < 128 {
        let src: u32 = row * 256 + lane * 2;
        store(param(6) + dst * 128 + lane, attn_pair(param(1) + src));
        store(param(7) + dst * 128 + lane, attn_pair(param(2) + src));
    } else if lane < 192 {
        let j: u32 = lane - 128;
        let src: u32 = param(3) + row * 128 + j * 2;
        store(param(8) + dst * 64 + j, attn_pair(src));
    }
}

// rows * ceil((position + rows) / 8) groups. A warp holds one index
// key over all 4 or 8 query heads. The four FMA steps precede the same
// increasing-XOR reduction as CUDA. Do the head accumulation in order.
fn attn_find() {
    let stride: u32 = (param(16) + param(17) + 7) / 8;
    let row: u32 = group() / stride;
    let held: u32 = param(16) + row + 1;
    let col: u32 = (group() % stride) * 8 + id() / 32;
    if held <= param(19) {
        return;
    }
    let lane: u32 = id() & 31;
    let key: u32 = attn_limit(col, held - 1) * 128 + lane;
    let k0: f32 = attn_load(param(8), key);
    let k1: f32 = attn_load(param(8), key + 32);
    let k2: f32 = attn_load(param(8), key + 64);
    let k3: f32 = attn_load(param(8), key + 96);
    let heads: u32 = param(15);
    let mut acc: f32 = 0.0;
    let mut h: u32 = 0;
    while h < heads {
        let q: u32 = param(4) + (row * heads + h) * 128 + lane;
        let mut z: f32 = fma(get(q), k0, 0.0);
        z = fma(get(q + 32), k1, z);
        z = fma(get(q + 64), k2, z);
        z = fma(get(q + 96), k3, z);
        let positive: f32 = maxf(sum(z), 0.0);
        acc = fma(get(param(5) + row * heads + h), positive, acc);
        h += 1;
    }
    if col < held && lane == 0 {
        let norm: f32 = sqrt((heads * 128) as f32);
        let score: f32 = acc / norm + 0.0;
        put(param(9) + row * param(18) + col, score);
    }
}

// Warp sums in increasing order, then the warp leaders in lane order.
// The last barrier is needed before the scratch is reused by another pass.
fn attn_block_sum(x: f32) -> f32 {
    let partial: f32 = sum(x);
    if (id() & 31) == 0 {
        share(id() / 32, partial);
    }
    barrier();
    let mut total: f32 = 0.0;
    let mut i: u32 = 0;
    while i < 8 {
        total += shared(i);
        i += 1;
    }
    barrier();
    return total;
}

fn attn_ordered(s: f32) -> u32 {
    let key: u32 = as_u(s);
    if (key >> 31) != 0 {
        return key ^ 4294967295;
    }
    return key | 2147483648;
}

// rows groups. Radix selection on ordered IEEE bits avoids a quadratic
// rank computation. All counts fit exactly in f32 for contexts <= 2^20.
// Each thread owns a contiguous range so equal keys keep the earliest
// positions, and the final keys are stored in ascending position order.
fn attn_pick() {
    let row: u32 = group();
    let held: u32 = param(16) + row + 1;
    let top: u32 = param(19);
    if held <= top {
        return;
    }
    let src: u32 = param(9) + row * param(18);
    let span: u32 = (held + 255) / 256;
    let start: u32 = id() * span;
    let end: u32 = attn_limit(start + span, held);
    let mut cutoff: u32 = 0;
    let mut mask: u32 = 2147483648;
    while mask != 0 {
        let pivot: u32 = cutoff | mask;
        let mut count: f32 = 0.0;
        // Only totals matter here. Adjacent lanes read adjacent positions,
        // unlike the contiguous ranges required for the stable final rank.
        let mut col: u32 = id();
        while col < held {
            if attn_ordered(get(src + col)) >= pivot {
                count += 1.0;
            }
            col += 256;
        }
        let total: f32 = attn_block_sum(count);
        if total >= top as f32 {
            cutoff = pivot;
        }
        mask = mask >> 1;
    }

    let mut bigger: u32 = 0;
    let mut same: u32 = 0;
    let mut i: u32 = start;
    while i < end {
        let key: u32 = attn_ordered(get(src + i));
        if key > cutoff {
            bigger += 1;
        }
        if key == cutoff {
            same += 1;
        }
        i += 1;
    }
    share(id(), bigger as f32);
    share(id() + 256, same as f32);
    barrier();
    if id() == 0 {
        let mut prefix_above: f32 = 0.0;
        let mut prefix_equal: f32 = 0.0;
        let mut t: u32 = 0;
        while t < 256 {
            let larger: f32 = shared(t);
            let equal: f32 = shared(t + 256);
            share(t, prefix_above);
            share(t + 256, prefix_equal);
            prefix_above += larger;
            prefix_equal += equal;
            t += 1;
        }
        share(512, prefix_above);
    }
    barrier();
    bigger = shared(id()) as u32;
    same = shared(id() + 256) as u32;
    let needed: u32 = top - shared(512) as u32;
    let dst: u32 = param(10) + row * top;
    i = start;
    while i < end {
        let key: u32 = attn_ordered(get(src + i));
        if key > cutoff || (key == cutoff && same < needed) {
            store(dst + bigger + attn_limit(same, needed), i);
        }
        if key > cutoff {
            bigger += 1;
        }
        if key == cutoff {
            same += 1;
        }
        i += 1;
    }
}

// Dense rows do not read picks. The sparse selector must never expose a
// future key even when the final group covers only one position.
fn attn_key(row: u32, col: u32) -> u32 {
    let top: u32 = param(19);
    if param(16) + row < top {
        return col;
    }
    return bits(param(10) + row * top + col);
}

// rows * heads * ceil(min(position + rows, top) / 8) groups.
// Use the same ordered eight-term FMA chains for both head counts.
fn attn_score() {
    let top: u32 = param(19);
    let stride: u32 = (attn_limit(param(16) + param(17), top) + 7) / 8;
    let unit: u32 = group() / stride;
    let row: u32 = unit / param(14);
    let count: u32 = attn_limit(param(16) + row + 1, top);
    let col: u32 = (group() % stride) * 8 + id() / 32;
    let lane: u32 = id() & 31;
    let key: u32 = attn_key(row, attn_limit(col, count - 1));
    let mut acc: f32 = 0.0;
    let mut i: u32 = lane;
    while i < 256 {
        let q: f32 = get(param(0) + unit * 256 + i);
        acc = fma(q, attn_load(param(6), key * 256 + i), acc);
        i += 32;
    }
    let score: f32 = sum(acc) * 0.0625;
    if lane == 0 && col < count {
        put(param(11) + unit * top + col, score);
    }
}

// Multi-query prefill. Four adjacent heads use the same selected key.
// Widen each FP16 key once per quartet. The per-lane FMA chain, logical
// 32-lane reduction and subsequent softmax are identical to attn_score.
fn attn_score_four() {
    let top: u32 = param(19);
    let stride: u32 = (attn_limit(param(16) + param(17), top) + 7) / 8;
    let unit: u32 = (group() / stride) * 4;
    let row: u32 = unit / param(14);
    let count: u32 = attn_limit(param(16) + row + 1, top);
    let col: u32 = (group() % stride) * 8 + id() / 32;
    let lane: u32 = id() & 31;
    let key: u32 = attn_key(row, attn_limit(col, count - 1));
    let mut a0: f32 = 0.0;
    let mut a1: f32 = 0.0;
    let mut a2: f32 = 0.0;
    let mut a3: f32 = 0.0;
    let mut i: u32 = lane;
    while i < 256 {
        let src: u32 = param(0) + unit * 256 + i;
        let k: f32 = attn_load(param(6), key * 256 + i);
        a0 = fma(get(src), k, a0);
        a1 = fma(get(src + 256), k, a1);
        a2 = fma(get(src + 512), k, a2);
        a3 = fma(get(src + 768), k, a3);
        i += 32;
    }
    let s0: f32 = sum(a0) * 0.0625;
    let s1: f32 = sum(a1) * 0.0625;
    let s2: f32 = sum(a2) * 0.0625;
    let s3: f32 = sum(a3) * 0.0625;
    if lane == 0 && col < count {
        let dst: u32 = param(11) + unit * top + col;
        put(dst, s0);
        put(dst + top, s1);
        put(dst + 2 * top, s2);
        put(dst + 3 * top, s3);
    }
}

// rows * heads groups. Match the native CUDA accumulation order exactly:
// strided lane sums, then the ascending XOR tree, then eight warp totals.
fn attn_softmax() {
    let top: u32 = param(19);
    let row: u32 = group() / param(14);
    let count: u32 = attn_limit(param(16) + row + 1, top);
    let base: u32 = param(11) + group() * top;
    let mut peak: f32 = as_f(4286578688);
    let mut i: u32 = id();
    while i < count {
        peak = maxf(peak, get(base + i));
        i += 256;
    }
    let mut step: u32 = 1;
    while step < 32 {
        peak = maxf(peak, xor(peak, step));
        step = step << 1;
    }
    if (id() & 31) == 0 {
        share(id() / 32, peak);
    }
    barrier();
    i = 0;
    while i < 8 {
        peak = maxf(peak, shared(i));
        i += 1;
    }
    barrier();
    let mut partial: f32 = 0.0;
    i = id();
    while i < count {
        let mut weight: f32 = exp(get(base + i) - peak);
        if ggml_profile() == 1 {
            weight = fast_exp(get(base + i) - peak);
        }
        put(base + i, weight);
        partial += weight;
        i += 256;
    }
    let mut inverse: f32 = 1.0 / attn_block_sum(partial);
    if ggml_profile() == 1 {
        inverse = fast_div(1.0, ggml_block_sum(partial));
    }
    i = id();
    while i < count {
        put(base + i, get(base + i) * inverse);
        i += 256;
    }
}

// rows * heads * chunks groups. Stage the weights and key offsets once
// for all 256 output coordinates. Every chunk starts its own FMA chain.
// Bypass the partial buffer for short sequences, preserving 0 + partial.
fn attn_value() {
    let chunks: u32 = param(20);
    let top: u32 = param(19);
    let unit: u32 = group() / chunks;
    let row: u32 = unit / param(14);
    let count: u32 = attn_limit(param(16) + row + 1, top);
    let first: u32 = (group() % chunks) * 64;
    let end: u32 = attn_limit(count, first + 64);
    if first + id() < end {
        let col: u32 = first + id();
        share(id(), get(param(11) + unit * top + col));
        share(id() + 64, attn_key(row, col) as f32);
    }
    barrier();
    let mut acc: f32 = 0.0;
    let mut i: u32 = 0;
    while first + i < end {
        let key: u32 = shared(i + 64) as u32;
        let x: f32 = attn_load(param(7), key * 256 + id());
        acc = fma(shared(i), x, acc);
        i += 1;
    }
    if chunks == 1 {
        put(param(13) + unit * 256 + id(), 0.0 + acc);
    } else {
        put(param(12) + group() * 256 + id(), acc);
    }
}

// rows * heads groups, only when chunks > 1.
fn attn_gather() {
    let chunks: u32 = param(20);
    let mut acc: f32 = 0.0;
    let mut i: u32 = 0;
    while i < chunks {
        let idx: u32 = (group() * chunks + i) * 256 + id();
        acc += get(param(12) + idx);
        i += 1;
    }
    put(param(13) + group() * 256 + id(), acc);
}

// One 64-key strip for four heads. Reuse the selected indices and
// widened values, retaining the same chunk boundaries and gather order.
fn attn_value_four() {
    let chunks: u32 = param(20);
    let top: u32 = param(19);
    let unit: u32 = (group() / chunks) * 4;
    let row: u32 = unit / param(14);
    let count: u32 = attn_limit(param(16) + row + 1, top);
    let chunk: u32 = group() % chunks;
    let first: u32 = chunk * 64;
    let end: u32 = attn_limit(count, first + 64);
    if first + id() < end {
        let col: u32 = first + id();
        let src: u32 = param(11) + unit * top + col;
        share(id(), get(src));
        share(id() + 64, get(src + top));
        share(id() + 128, get(src + top * 2));
        share(id() + 192, get(src + top * 3));
        share(id() + 256, attn_key(row, col) as f32);
    }
    barrier();
    let mut a0: f32 = 0.0;
    let mut a1: f32 = 0.0;
    let mut a2: f32 = 0.0;
    let mut a3: f32 = 0.0;
    let mut i: u32 = 0;
    while first + i < end {
        let key: u32 = shared(i + 256) as u32;
        let x: f32 = attn_load(param(7), key * 256 + id());
        a0 = fma(shared(i), x, a0);
        a1 = fma(shared(i + 64), x, a1);
        a2 = fma(shared(i + 128), x, a2);
        a3 = fma(shared(i + 192), x, a3);
        i += 1;
    }
    if chunks == 1 {
        let out: u32 = param(13) + unit * 256 + id();
        put(out, 0.0 + a0);
        put(out + 256, 0.0 + a1);
        put(out + 512, 0.0 + a2);
        put(out + 768, 0.0 + a3);
    } else {
        let dst: u32 = param(12) + (unit * chunks + chunk) * 256 + id();
        put(dst, a0);
        put(dst + chunks * 256, a1);
        put(dst + chunks * 512, a2);
        put(dst + chunks * 768, a3);
    }
}
