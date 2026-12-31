// Nano DFlash2, tlwu architecture A. The host slices off the anchor row
// before these launches. Each workgroup has 256 threads. A sorted list is
// 32 token IDs followed by their 32 FP32 unary logits, in descending order
// with lower vocabulary IDs first on ties. All offsets are in 32-bit words.
//
// First pass: 256 groups per position, four 256-logit tiles per group.
// Second pass: one group per position, merging all 256 resulting lists.
// Every shuffle is collective, including on paired Intel SIMD16 subgroups.
fn df_shortlist(merge: u32) -> u32 {
    let lane: u32 = id() & 31;
    let mut best: f32 = -as_f(2139095040);
    let mut token: u32 = 262144;
    let mut tiles: u32 = 4;
    if merge != 0 {
        tiles = 32;
    }
    let mut tile: u32 = 0;
    while tile < tiles {
        let mut x: f32 = 0.0;
        let mut t: u32 = 0;
        if merge == 0 {
            t = (group() % 256) * 1024 + tile * 256 + id();
            x = get(param(0) + (group() / 256) * 262144 + t);
            // Never lose an invalid logit to the top-k filter. The sentinel
            // wins every reduction and is rejected before any weight read.
            if (as_u(x) & 2139095040) == 2139095040 {
                x = as_f(2139095040);
                t = 262144;
            }
            // Ascending bitonic sort of this incoming warp-sized list.
            let mut span: u32 = 2;
            while span <= 32 {
                let mut step: u32 = span / 2;
                while step > 0 {
                    let y: f32 = xor(x, step);
                    let u: u32 = xor(t as f32, step) as u32;
                    let high: bool = ((lane & step) != 0) == ((lane & span) == 0);
                    if high == (y > x || (y == x && u < t)) {
                        x = y;
                        t = u;
                    }
                    step /= 2;
                }
                span *= 2;
            }
        } else {
            // The preceding pass already sorted these in descending order.
            let list: u32 = group() * 256 + tile * 8 + id() / 32;
            let src: u32 = param(0) + list * 64 + (lane ^ 31);
            t = bits(src);
            x = get(src + 32);
        }
        // Keep the better half of a bitonic sequence of length 64, then
        // restore descending order. No assumptions about the logit range.
        if x > best || (x == best && t < token) {
            best = x;
            token = t;
        }
        let mut offset: u32 = 16;
        while offset > 0 {
            let y: f32 = xor(best, offset);
            let u: u32 = xor(token as f32, offset) as u32;
            if ((lane & offset) == 0) == (y > best || (y == best && u < token)) {
                best = y;
                token = u;
            }
            offset /= 2;
        }
        tile += 1;
    }
    // Merge the eight sorted lists in shared memory. Keep the last five
    // compare-exchange stages of each merge entirely within a logical warp.
    let mut half: u32 = 128;
    while half >= 32 {
        share(id(), best);
        share(id() + 256, token as f32);
        barrier();
        if id() < half {
            let other: u32 = (id() ^ 31) + half;
            let x: f32 = shared(other);
            let t: u32 = shared(other + 256) as u32;
            if x > best || (x == best && t < token) {
                best = x;
                token = t;
            }
        }
        barrier();
        let mut stride: u32 = 16;
        while stride > 0 {
            let y: f32 = xor(best, stride);
            let u: u32 = xor(token as f32, stride) as u32;
            if ((lane & stride) == 0) == (y > best || (y == best && u < token)) {
                best = y;
                token = u;
            }
            stride /= 2;
        }
        half /= 2;
    }
    if id() < 32 {
        let dst: u32 = param(1) + group() * 64 + lane;
        store(dst, token);
        put(dst + 32, best);
    }
    return 0;
}

// [logits, work]. Input [positions,262144], work [positions,256,64].
fn df_top32() {
    df_shortlist(0);
}

// [work, candidates]. Output [positions,64].
fn df_candidates() {
    df_shortlist(1);
}

// [candidates, hidden_projection, anchor_id, positions, out]. One group.
// The candidate path is conditional on the last choice. Only score the
// 32 outgoing edges from that token instead of building a 32x32 lattice.
// Weight buffer: predecessor then successor, both BF16 [262144,256].
fn df_select() {
    let mut prev: u32 = param(2);
    let mut row: u32 = 0;
    let col: u32 = id() & 31;
    let shard: u32 = id() / 32;
    while row < param(3) {
        let base: u32 = param(0) + row * 64;
        let mut token: u32 = bits(base + col);
        // Project the preceding code exactly once for all successor edges.
        let mut gated: f32 = 0.0;
        if prev < 262144 {
            let pair: u32 = weight(prev * 128 + id() / 2);
            let v: f32 = as_f(((pair >> ((id() & 1) * 16)) & 65535) << 16);
            gated = v * get(param(1) + row * 256 + id());
        }
        share(id(), gated);
        barrier();
        // Eight contiguous slices of rank 256. Keep the multiply and FMA
        // order fixed across wave widths, then combine in increasing order.
        let mut dot: f32 = 0.0;
        if token < 262144 {
            let src: u32 = (262144 + token) * 128 + shard * 16;
            let mut j: u32 = 0;
            while j < 16 {
                let pair: u32 = weight(src + j);
                let i: u32 = shard * 32 + 2 * j;
                dot = fma(shared(i), as_f(pair << 16), dot);
                dot = fma(shared(i + 1), as_f(pair & 4294901760), dot);
                j += 1;
            }
        }
        share(256 + id(), dot);
        barrier();
        if id() < 32 {
            let mut score: f32 = shared(256 + col);
            let mut s: u32 = 1;
            while s < 8 {
                score += shared(256 + s * 32 + col);
                s += 1;
            }
            score += get(base + 32 + col);
            if prev >= 262144 || token >= 262144 || (as_u(score) & 2139095040) == 2139095040 {
                score = as_f(2139095040);
                token = 262144;
            }
            share(512 + col, score);
            share(544 + col, token as f32);
        }
        barrier();
        if id() == 0 {
            let mut first: f32 = -as_f(2139095040);
            let mut second: f32 = first;
            let mut chosen: u32 = 262144;
            let mut c: u32 = 0;
            while c < 32 {
                let x: f32 = shared(512 + c);
                let t: u32 = shared(544 + c) as u32;
                if x > first || (x == first && t < chosen) {
                    second = first;
                    first = x;
                    chosen = t;
                } else {
                    second = maxf(second, x);
                }
                c += 1;
            }
            let dst: u32 = param(4) + row * 3;
            store(dst, chosen);
            put(dst + 1, first);
            put(dst + 2, second);
            share(576, chosen as f32);
        }
        barrier();
        prev = shared(576) as u32;
        row += 1;
    }
}
