// CUDA SM80+ index selection. The host uses the regular attention parameter
// record and 256-thread groups. No extra slots or global workspace required.

// Each warp loads one FP16 key, then reuses it across eight query positions.
// Adjacent CTAs reuse the same cache lines across subsequent query tiles.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn attn_find_eight(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let tiles = ((t.param(17) + 7) / 8).max(1);
    let first = (t.group() % tiles) * 8;
    let stop = (first + 8).min(t.param(17));
    let col = t.group() / tiles * 8 + (t.id() >> 5);
    if col >= t.param(16) + stop || t.param(16) + stop <= t.param(19) {
        return;
    }
    let lane = t.id() & 31;
    let key = col * 128 + lane;
    let k0 = t.attn_load(t.param(8), key);
    let k1 = t.attn_load(t.param(8), key + 32);
    let k2 = t.attn_load(t.param(8), key + 64);
    let k3 = t.attn_load(t.param(8), key + 96);
    let heads = t.param(15);
    let mut acc = [0.0; 8];
    for h in 0..heads {
        // Repeat a valid query on a partial tile. All 32 lanes of one
        // warp execute the same four-term FMA and XOR tree as attn_find.
        let accumulate = |i: u32, prior: f32| {
            let head = (first + i).min(stop - 1) * heads + h;
            let q = t.param(4) + head * 128 + lane;
            let z = t.fma(t.get(q), k0, 0.0);
            let z = t.fma(t.get(q + 32), k1, z);
            let z = t.fma(t.get(q + 64), k2, z);
            let z = t.fma(t.get(q + 96), k3, z);
            let positive = t.maxf(t.sum(z), 0.0);
            t.fma(t.get(t.param(5) + head), positive, prior)
        };
        acc[0] = accumulate(0, acc[0]);
        acc[1] = accumulate(1, acc[1]);
        acc[2] = accumulate(2, acc[2]);
        acc[3] = accumulate(3, acc[3]);
        acc[4] = accumulate(4, acc[4]);
        acc[5] = accumulate(5, acc[5]);
        acc[6] = accumulate(6, acc[6]);
        acc[7] = accumulate(7, acc[7]);
    }
    let norm = t.sqrt((heads * 128) as f32);
    for i in 0..8 {
        let row = first + i;
        let held = t.param(16) + row + 1;
        if lane == 0 && row < stop && held > t.param(19) && col < held {
            t.put(
                t.param(9) + row * t.param(18) + col,
                acc[i as usize] / norm + 0.0,
            );
        }
    }
}

#[inline(always)]
unsafe fn index_ballot(bit: bool) -> u32 {
    let members: u32;
    asm!(
        "{{ .reg .pred p; setp.ne.u32 p, {1}, 0;",
        "vote.sync.ballot.b32 {0}, p, 0xffffffff; }}",
        out(reg32) members, in(reg32) bit as u32, options(nomem, nostack),
    );
    members
}

#[inline(always)]
unsafe fn index_hist_read(i: u32) -> u32 {
    let x: u32;
    asm!("ld.shared.u32 {0}, [{1}];", out(reg32) x, in(reg32) (i * 4));
    x
}

// All lanes participate, including a final partial warp. The sentinel 256
// is outside the digit range and cannot contaminate a live histogram bin.
#[inline(always)]
unsafe fn index_hist_add(digit: u32, replica: u32, earlier: u32) {
    let peers: u32;
    asm!(
        "match.any.sync.b32 {0}, {1}, 0xffffffff;",
        out(reg32) peers, in(reg32) digit, options(nomem, nostack),
    );
    if digit != 256 && peers & earlier == 0 {
        asm!(
            "red.shared.add.u32 [{0}], {1};",
            in(reg32) ((replica + digit) * 4), in(reg32) peers.count_ones(),
        );
    }
}

// One thread per byte in descending order. Warp prefix scans are followed
// by eight warp totals. The unique interval containing rank publishes the
// chosen byte and the residual rank within that byte (both one-based ranks).
#[inline(always)]
unsafe fn index_select(t: &Thread, rank: u32) -> (u32, u32) {
    let lane = t.id() & 31;
    let warp = t.id() >> 5;
    let bin = 255 - t.id();
    let n = index_hist_read(bin)
        + index_hist_read(bin + 256)
        + index_hist_read(bin + 512)
        + index_hist_read(bin + 768);
    let mut prefix = n;
    for d in 0..5 {
        let prev: u32;
        let offset = 1u32 << d;
        asm!(
            "shfl.sync.up.b32 {0}, {1}, {2}, 0, 0xffffffff;",
            out(reg32) prev, in(reg32) prefix, in(reg32) offset, options(nomem, nostack),
        );
        if lane >= offset {
            prefix += prev;
        }
    }
    t.barrier();
    if lane == 31 {
        t.share(warp, prefix as f32);
    }
    t.barrier();
    for i in 0..warp {
        prefix += t.shared(i) as u32;
    }
    if prefix - n < rank && rank <= prefix {
        t.share(8, bin as f32);
        t.share(9, (rank - (prefix - n)) as f32);
    }
    t.barrier();
    let pair = (t.shared(8) as u32, t.shared(9) as u32);
    t.barrier();
    pair
}

// Four coalesced radix passes determine the cutoff and exact number of
// ties required. The final two passes preserve increasing position order.
// Each warp owns a contiguous interval. Every shared count fits exactly in
// binary32 at 1M positions. No approximate thresholds or unordered appends.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn attn_pick_radix(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let row = t.group();
    let held = t.param(16) + row + 1;
    let top = t.param(19);
    if held <= top {
        return;
    }
    let src = t.param(9) + row * t.param(18);
    let lane = t.id() & 31;
    let earlier = (1u32 << lane) - 1;
    let replica = (t.id() >> 6) * 256;
    let ordered = |i: u32| t.attn_ordered(t.get(src + i));
    let mut cutoff = 0;
    let mut mask = 0;
    let mut needed = top;
    for pass in 0..4 {
        let shift = (3 - pass) * 8;
        for r in 0..4 {
            t.share(t.id() + r * 256, 0.0);
        }
        t.barrier();
        let mut col = t.id();
        // Never issue a warp vote on a divergent tail. Every warp includes
        // its inactive lanes, which vote only for the sentinel.
        while col - lane < held {
            let key = ordered(col.min(held - 1));
            let digit = if col < held && key & mask == cutoff {
                (key >> shift) & 255
            } else {
                256
            };
            index_hist_add(digit, replica, earlier);
            col += 256;
        }
        t.barrier();
        let (byte, rank) = index_select(&t, needed);
        cutoff |= byte << shift;
        mask |= 255 << shift;
        needed = rank;
    }

    index_rank(&t, src, t.param(10) + row * top, cutoff, needed, held);
}

/// The picks in ascending order: every key above the cutoff and the first
/// `needed` equal ones.
#[inline(always)]
unsafe fn index_rank(t: &Thread, src: u32, dst: u32, cutoff: u32, needed: u32, held: u32) {
    let (lane, warp) = (t.id() & 31, t.id() >> 5);
    let earlier = (1u32 << lane) - 1;
    let ordered = |i: u32| t.attn_ordered(t.get(src + i));
    let span = (held + 255) / 256 * 32;
    let start = warp * span;
    let end = (start + span).min(held);
    let mut greater = 0;
    let mut equal = 0;
    let mut i = start + lane;
    while i < end {
        let key = ordered(i);
        greater += (key > cutoff) as u32;
        equal += (key == cutoff) as u32;
        i += 32;
    }
    let above = t.sum(greater as f32);
    let same = t.sum(equal as f32);
    if lane == 0 {
        t.share(warp, above);
        t.share(8 + warp, same);
    }
    t.barrier();
    greater = 0;
    equal = 0;
    for w in 0..warp {
        greater += t.shared(w) as u32;
        equal += t.shared(w + 8) as u32;
    }
    i = start + lane;
    while i - lane < end {
        let key = ordered(i.min(end - 1));
        let high = index_ballot(i < end && key > cutoff);
        let tied = index_ballot(i < end && key == cutoff);
        let prior_equal = equal + (tied & earlier).count_ones();
        if i < end && (key > cutoff || (key == cutoff && prior_equal < needed)) {
            let prior_high = greater + (high & earlier).count_ones();
            t.store(dst + prior_high + prior_equal.min(needed), i);
        }
        equal += tied.count_ones();
        greater += high.count_ones();
        i += 32;
    }
}

// CUDA prompt attention. Four warps in a block cover 64 selected keys
// for four query heads. Each lane keeps its query coordinates in registers
// for up to sixteen keys. The score and value kernels use the existing
// attention ABI, including rebased row pointers and absolute cache indices.
impl Thread {
    #[inline(always)]
    fn query_strip(&self, base: u32) -> [f32; 8] {
        [
            self.get(base),
            self.get(base + 32),
            self.get(base + 64),
            self.get(base + 96),
            self.get(base + 128),
            self.get(base + 160),
            self.get(base + 192),
            self.get(base + 224),
        ]
    }

    // Select half of the live heads per XOR step. At offset one the
    // even lane keeps heads 0,1 and its neighbor keeps 2,3. At offset
    // two the lower pair keeps 0,2 and the upper pair keeps 1,3. Send
    // the discarded half to the peer. Preserve the order of the two
    // operands from the original lane-zero tree at each step.
    #[inline(always)]
    fn score_pair(&self, a: f32, b: f32, bit: u32, lane: u32) -> f32 {
        let upper = lane & bit != 0;
        let peer = self.xor(if upper { a } else { b }, bit);
        if upper {
            peer + b
        } else {
            a + peer
        }
    }

    #[inline(always)]
    fn score_quartet(&self, z: [f32; 4], lane: u32) -> f32 {
        let a = self.score_pair(z[0], z[2], 1, lane);
        let b = self.score_pair(z[1], z[3], 1, lane);
        let v = self.score_pair(a, b, 2, lane);
        let v = v + self.xor(v, 4);
        let v = v + self.xor(v, 8);
        v + self.xor(v, 16)
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn attn_score_reuse(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let top = t.param(19);
    let chunks = t.param(20).max(1);
    let unit = t.group() / chunks * 4;
    let row = unit / t.param(14).max(1);
    let count = (t.param(16) + row + 1).min(top);
    let first = t.group() % chunks * 64 + (t.id() >> 5) * 16;
    if first >= count {
        return;
    }
    let lane = t.id() & 31;
    let query = t.param(0) + unit * 256 + lane;
    let q0 = t.query_strip(query);
    let q1 = t.query_strip(query + 256);
    let q2 = t.query_strip(query + 512);
    let q3 = t.query_strip(query + 768);
    let head = unit + (lane & 1) * 2 + ((lane >> 1) & 1);
    let dst = t.param(11) + head * top;
    for col in first..(first + 16).min(count) {
        let key = t.attn_key(row, col) * 256 + lane;
        let mut z = [0.0; 4];
        // Fixed length and offsets let the device compiler keep all
        // four query strips and the accumulators in scalar registers.
        for i in 0..8 {
            let k = t.attn_load(t.param(6), key + i as u32 * 32);
            z[0] = t.fma(q0[i], k, z[0]);
            z[1] = t.fma(q1[i], k, z[1]);
            z[2] = t.fma(q2[i], k, z[2]);
            z[3] = t.fma(q3[i], k, z[3]);
        }
        let score = t.score_quartet(z, lane) * 0.0625;
        if lane < 4 {
            t.put(dst + col, score);
        }
    }
}

// Use the same quartet reduction across query rows as across heads.
// The two quartets share one key, and have independent causal masks.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn attn_find_reuse(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let tiles = ((t.param(17) + 7) / 8).max(1);
    let first = (t.group() % tiles) * 8;
    let stop = (first + 8).min(t.param(17));
    let col = t.group() / tiles * 8 + (t.id() >> 5);
    if col >= t.param(16) + stop || t.param(16) + stop <= t.param(19) {
        return;
    }
    let lane = t.id() & 31;
    let key = col * 128 + lane;
    let k0 = t.attn_load(t.param(8), key);
    let k1 = t.attn_load(t.param(8), key + 32);
    let k2 = t.attn_load(t.param(8), key + 64);
    let k3 = t.attn_load(t.param(8), key + 96);
    let heads = t.param(15);
    let slot = (lane & 1) * 2 + ((lane >> 1) & 1);
    let mut acc = [0.0; 2];
    for h in 0..heads {
        for part in 0..2 {
            let base = first + part as u32 * 4;
            let mut z = [0.0; 4];
            for i in 0..4 {
                let row = (base + i as u32).min(stop - 1);
                let q = t.param(4) + (row * heads + h) * 128 + lane;
                let x = t.fma(t.get(q), k0, 0.0);
                let x = t.fma(t.get(q + 32), k1, x);
                let x = t.fma(t.get(q + 64), k2, x);
                z[i] = t.fma(t.get(q + 96), k3, x);
            }
            let positive = t.maxf(t.score_quartet(z, lane), 0.0);
            let head = (base + slot).min(stop - 1) * heads + h;
            acc[part] = t.fma(t.get(t.param(5) + head), positive, acc[part]);
        }
    }
    let norm = t.sqrt((heads * 128) as f32);
    for part in 0..2 {
        let row = first + part as u32 * 4 + slot;
        let held = t.param(16) + row + 1;
        if lane < 4 && row < stop && held > t.param(19) && col < held {
            t.put(t.param(9) + row * t.param(18) + col, acc[part] / norm + 0.0);
        }
    }
}

// Each lane owns two consecutive output coordinates of four heads. Each
// warp preloads 32 selected V offsets and four strips of coefficients.
// A broadcast delivers the same column to all lanes without a CTA barrier.
#[inline(always)]
unsafe fn attn_broadcast(x: u32, lane: u32) -> u32 {
    let y: u32;
    asm!(
        "shfl.sync.idx.b32 {0}, {1}, {2}, 31, 0xffffffff;",
        out(reg32) y, in(reg32) x, in(reg32) lane, options(nomem, nostack),
    );
    y
}

struct ValueStripe {
    offset: u32,
    coeff: [u32; 4],
}

impl ValueStripe {
    #[inline(always)]
    unsafe fn packed(&self, t: &Thread, lane: u32) -> u32 {
        t.bits(attn_broadcast(self.offset, lane) + t.id())
    }

    #[inline(always)]
    unsafe fn accumulate(&self, t: &Thread, lane: u32, packed: u32, partial: &mut [f32; 8]) {
        let lo = t.float(packed);
        let hi = t.float(packed >> 16);
        for h in 0..4 {
            let p = f32::from_bits(attn_broadcast(self.coeff[h], lane));
            partial[2 * h] = t.fma(p, lo, partial[2 * h]);
            partial[2 * h + 1] = t.fma(p, hi, partial[2 * h + 1]);
        }
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn attn_value_reuse(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let top = t.param(19);
    let unit = t.group() * 4;
    let row = unit / t.param(14).max(1);
    let count = (t.param(16) + row + 1).min(top);
    let mut total = [0.0; 8];
    for chunk in 0..t.param(20) {
        let mut partial = [0.0; 8];
        for half in 0..2 {
            let first = chunk * 64 + half * 32;
            if first >= count {
                break;
            }
            let live = (count - first).min(32);
            // Inactive lanes load a valid column in the same stripe.
            // Every warp then shuffles only lanes strictly below live.
            let col = first + (t.id() & 31).min(live - 1);
            let src = t.param(11) + unit * top + col;
            let strip = ValueStripe {
                offset: t.param(7) + t.attn_key(row, col) * 128,
                coeff: [
                    t.bits(src),
                    t.bits(src + top),
                    t.bits(src + 2 * top),
                    t.bits(src + 3 * top),
                ],
            };
            let mut j = 0;
            while j + 4 <= live {
                // Issue four independent cache reads before their uses.
                // The four FMA steps still run in increasing key order.
                let a = strip.packed(&t, j);
                let b = strip.packed(&t, j + 1);
                let c = strip.packed(&t, j + 2);
                let d = strip.packed(&t, j + 3);
                strip.accumulate(&t, j, a, &mut partial);
                strip.accumulate(&t, j + 1, b, &mut partial);
                strip.accumulate(&t, j + 2, c, &mut partial);
                strip.accumulate(&t, j + 3, d, &mut partial);
                j += 4;
            }
            while j < live {
                let x = strip.packed(&t, j);
                strip.accumulate(&t, j, x, &mut partial);
                j += 1;
            }
        }
        // Fuse the gather without changing any reduction boundaries.
        // Empty trailing chunks must contribute positive zero too.
        for i in 0..8 {
            total[i] += partial[i];
        }
    }
    let dst = t.param(13) + unit * 256 + 2 * t.id();
    for h in 0..4 {
        let at = dst + h as u32 * 256;
        t.put(at, total[2 * h]);
        t.put(at + 1, total[2 * h + 1]);
    }
}
