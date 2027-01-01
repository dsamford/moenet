// Index scores and selection for long contexts, SM80+ only. Same picks as
// attn_find and attn_pick. attn_near scores every key with FP16 queries on the
// matrix units. attn_take finds the cutoff among these scores and calculates
// only those again, in the order of attn_find, whose rounding could put them
// on the other side of it. Same method as amd_near.cl.
// param(21) and param(22) are the weight and bias of the key's layer norm.
// They bound the length of every key. param(8) is a multiple of four words.

const NEAR_KEYS: u32 = 512;

impl Thread {
    /// Sixteen queries: two FP16 words of rows g and g+8 for each of the
    /// eight K steps, in the instruction's order.
    #[inline(always)]
    unsafe fn near_dot(&self, q: &[[u32; 4]; 2], k: Quad, z: &mut [f32; 4]) {
        let [mut a, mut b, mut c, mut d] = *z;
        // K may come in any order that A and B share. A lane takes four
        // neighbouring words of a key, two for each of two steps.
        asm!(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{ {0},{1},{2},{3} }}, {{ {4},{5},{6},{7} }}, {{ {8},{9} }}, {{ {0},{1},{2},{3} }};",
            inout(reg32) a, inout(reg32) b, inout(reg32) c, inout(reg32) d,
            in(reg32) q[0][0], in(reg32) q[0][1], in(reg32) q[0][2], in(reg32) q[0][3],
            in(reg32) k.0, in(reg32) k.1, options(nomem, nostack));
        asm!(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{ {0},{1},{2},{3} }}, {{ {4},{5},{6},{7} }}, {{ {8},{9} }}, {{ {0},{1},{2},{3} }};",
            inout(reg32) a, inout(reg32) b, inout(reg32) c, inout(reg32) d,
            in(reg32) q[1][0], in(reg32) q[1][1], in(reg32) q[1][2], in(reg32) q[1][3],
            in(reg32) k.2, in(reg32) k.3, options(nomem, nostack));
        *z = [a, b, c, d];
    }

    /// Sixteen queries from `first` on as FP16 fragments, each times a power
    /// of two that puts its largest value just below 2^15, and the factors
    /// that undo it and apply the head's weight.
    #[inline(always)]
    unsafe fn near_queries(
        &self,
        first: u32,
        count: u32,
        norm: f32,
    ) -> ([[[u32; 4]; 2]; 4], [f32; 2]) {
        let lane = self.id() & 31;
        let (g, part) = (lane >> 2, lane & 3);
        let mut out = [[[0u32; 4]; 2]; 4];
        let mut factor = [0.0f32; 2];
        for high in 0..2u32 {
            let v = g + high * 8;
            let live = v < count;
            let from = self.param(4) + if live { (first + v) * 128 } else { 0 };
            let value = |j: u32, i: u32| {
                // Word 4p+i of a group of sixteen holds floats 8p+2i, +1.
                if live {
                    self.get(from + j * 32 + part * 8 + i)
                } else {
                    0.0
                }
            };
            let mut most = 0.0f32;
            for j in 0..4 {
                for i in 0..8 {
                    most = self.maxf(most, self.absf(value(j, i)));
                }
            }
            most = self.maxf(most, self.xor(most, 1));
            most = self.maxf(most, self.xor(most, 2));
            let e = (most.to_bits() >> 23).clamp(15, 254);
            let scale = f32::from_bits((268 - e) << 23);
            for j in 0..4 {
                let pack = |i: u32| {
                    self.half(value(j, i) * scale) | self.half(value(j, i + 1) * scale) << 16
                };
                let at = high as usize;
                out[j as usize][0][at] = pack(0);
                out[j as usize][0][at + 2] = pack(2);
                out[j as usize][1][at] = pack(4);
                out[j as usize][1][at + 2] = pack(6);
            }
            let weight = if live {
                self.get(self.param(5) + first + v)
            } else {
                0.0
            };
            factor[high as usize] = weight * f32::from_bits((e - 14) << 23) / norm;
        }
        (out, factor)
    }

    /// Scores of eight keys by sixteen queries. The heads of a row lie in
    /// neighbouring groups of four lanes, which then share the writes.
    #[inline(always)]
    unsafe fn near_write(&self, z: [f32; 4], factor: [f32; 2], first: u32, rows: u32, col: u32) {
        let lane = self.id() & 31;
        let (g, part) = (lane >> 2, lane & 3);
        let four = self.param(15) == 4;
        let mut sum = [0.0f32; 4];
        for i in 0..4usize {
            let mut x = factor[i >> 1] * self.maxf(z[i], 0.0);
            x += self.xor(x, 4);
            x += self.xor(x, 8);
            if !four {
                x += self.xor(x, 16);
            }
            sum[i] = x;
        }
        let j = g & 3;
        let r = if four {
            (j >> 1) * 2 + (g >> 2)
        } else {
            j >> 1
        };
        let score = if j < 2 {
            if j == 0 {
                sum[0]
            } else {
                sum[1]
            }
        } else if j == 2 {
            sum[2]
        } else {
            sum[3]
        };
        let row = first + r;
        let held = self.param(16) + row + 1;
        let at = col + part * 2 + (j & 1);
        if (four || g < 4) && r < rows && held > self.param(19) && at < held {
            self.put(self.param(9) + row * self.param(18) + at, score + 0.0);
        }
    }
}

// ceil(rows / (wide * 32 / heads)) * ceil((position + rows) / (8 / wide * 512))
// groups of 256, 4 or 8 heads. param(24) = wide, 1 to 8: so many warps of a
// group take different queries, 32 each, for the same keys. They stay in
// registers.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn attn_near(arena: *mut u32, weights: *const u32, args: Args) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let heads = t.param(15);
    let deep = 16 / heads; // rows of sixteen queries
    let wide = t.param(24);
    let block = wide * 2 * deep;
    let blocks = (t.param(17) + block - 1) / block;
    let warp = t.id() >> 5;
    let lane = t.id() & 31;
    let first = t.group() % blocks * block + warp % wide * 2 * deep;
    let base = (t.group() / blocks * (8 / wide) + warp / wide) * NEAR_KEYS;
    if first >= t.param(17) {
        return;
    }
    let rows = (t.param(17) - first).min(2 * deep);
    let limit = t.param(16) + first + rows;
    if base >= limit || limit <= t.param(19) {
        return;
    }
    let norm = t.sqrt((heads * 128) as f32);
    let (q0, f0) = t.near_queries(first * heads, rows * heads, norm);
    let lower = rows.saturating_sub(deep);
    let (q1, f1) = t.near_queries((first + deep) * heads, lower * heads, norm);
    let end = (base + NEAR_KEYS).min(limit);
    let mut at = base;
    while at < end {
        let key = (at + (lane >> 2)).min(limit - 1);
        let from = t
            .arena
            .add((t.param(8) + key * 64 + (lane & 3) * 4) as usize)
            .cast::<Quad>();
        let mut z0 = [0.0f32; 4];
        let mut z1 = [0.0f32; 4];
        for j in 0..4usize {
            let k = *from.add(j * 4);
            t.near_dot(&q0[j], k, &mut z0);
            t.near_dot(&q1[j], k, &mut z1);
        }
        t.near_write(z0, f0, first, rows, at);
        t.near_write(z1, f1, first + deep, lower, at);
        at += 8;
    }
}

// Words of shared memory, after four histograms of 256 digits.
const TAKE_KEPT: u32 = 1024; // positions between the sampled bounds
const TAKE_ROOM: u32 = 2048;
const TAKE_UNSURE: u32 = 3072; // positions near the cutoff
const TAKE_EXACT: u32 = 4096; // and the ordered keys of their exact scores
const TAKE_NEAR: u32 = 1024;
const TAKE_PARTS: u32 = 5120; // squares of error and value, [warp][head]
const TAKE_TOTALS: u32 = 5200; // two for each warp
const TAKE_COUNT: u32 = 5216;

#[inline(always)]
unsafe fn take_put(i: u32, x: u32) {
    asm!("st.shared.u32 [{0}], {1};", in(reg32) (i * 4), in(reg32) x);
}

#[inline(always)]
unsafe fn take_add(i: u32, x: u32) -> u32 {
    let old: u32;
    asm!("atom.shared.add.u32 {0}, [{1}], {2};", out(reg32) old, in(reg32) (i * 4), in(reg32) x);
    old
}

/// Places for the lanes that vote, in lane order, and how many there are.
#[inline(always)]
unsafe fn take_place(lane: u32, votes: u32) -> u32 {
    let mut n = 0;
    if lane == 0 {
        n = take_add(TAKE_COUNT, votes.count_ones());
    }
    asm!(
        "shfl.sync.idx.b32 {0}, {1}, 0, 31, 0xffffffff;",
        out(reg32) n, in(reg32) n, options(nomem, nostack),
    );
    n + (votes & ((1 << lane) - 1)).count_ones()
}

impl Thread {
    /// The exact score of one key for a row, as attn_find calculates it.
    #[inline(always)]
    unsafe fn take_exact(&self, row: u32, col: u32) -> f32 {
        let lane = self.id() & 31;
        let heads = self.param(15);
        let key = col * 128 + lane;
        let k0 = self.attn_load(self.param(8), key);
        let k1 = self.attn_load(self.param(8), key + 32);
        let k2 = self.attn_load(self.param(8), key + 64);
        let k3 = self.attn_load(self.param(8), key + 96);
        let mut acc = 0.0;
        for h in 0..heads {
            let q = self.param(4) + (row * heads + h) * 128 + lane;
            let z = self.fma(self.get(q), k0, 0.0);
            let z = self.fma(self.get(q + 32), k1, z);
            let z = self.fma(self.get(q + 64), k2, z);
            let z = self.fma(self.get(q + 96), k3, z);
            let positive = self.maxf(self.sum(z), 0.0);
            acc = self.fma(self.get(self.param(5) + row * heads + h), positive, acc);
        }
        acc / self.sqrt((heads * 128) as f32) + 0.0
    }

    /// Clear this thread's bin of each histogram.
    #[inline(always)]
    unsafe fn take_clear(&self) {
        for r in 0..4 {
            take_put(self.id() + r * 256, 0);
        }
        self.barrier();
    }

    /// How far a score of attn_near can be from the exact one.
    ///
    /// The PTX manual promises at least single precision for the products and
    /// their sum, in any order and with any rounding, and leaves it open
    /// whether subnormal FP16 inputs count as zero. With e = 2^-23 for each of
    /// 128 additions that is 1.54e-5 of the product of the lengths; attn_find
    /// itself adds 5.4e-7 and the sum over the heads less than 1e-6. 3e-5
    /// covers them. A key value below 2^-14 may be lost, in all 128 places:
    /// 2^-14 * sqrt(128) = 6.9e-4 of the query's length. The rest is the
    /// rounding of the query to FP16.
    #[inline(always)]
    unsafe fn take_slack(&self, row: u32) -> f32 {
        let heads = self.param(15);
        let (warp, lane) = (self.id() >> 5, self.id() & 31);
        let live = self.id() < 128;
        if live {
            let mut widest = self.absf(self.get(self.param(21) + self.id()));
            let shift = self.get(self.param(22) + self.id());
            for d in 0..5 {
                widest = self.maxf(widest, self.xor(widest, 1 << d));
            }
            let shift = self.sum(shift * shift);
            if lane == 0 {
                self.share(TAKE_TOTALS + warp, widest);
                self.share(TAKE_TOTALS + 8 + warp, shift);
            }
            for h in 0..heads {
                let x = self.get(self.param(4) + (row * heads + h) * 128 + self.id());
                let d = if self.absf(x) < 65504.0 {
                    x - self.float(self.half(x))
                } else {
                    x * 0.00048828125
                };
                let d = self.sum(d * d);
                let x = self.sum(x * x);
                if lane == 0 {
                    self.share(TAKE_PARTS + warp * 8 + h, d);
                    self.share(TAKE_PARTS + 32 + warp * 8 + h, x);
                }
            }
        }
        self.barrier();
        let (mut widest, mut shift) = (0.0f32, 0.0f32);
        for i in 0..4 {
            widest = self.maxf(widest, self.shared(TAKE_TOTALS + i));
            shift += self.shared(TAKE_TOTALS + 8 + i);
        }
        // sqrt(128) times the largest weight, then the bias.
        let longest = (widest * 11.314 + self.sqrt(shift)) * 1.01;
        let mut slack = 0.0f32;
        for h in 0..heads {
            let (mut d, mut x) = (0.0f32, 0.0f32);
            for i in 0..4 {
                d += self.shared(TAKE_PARTS + i * 8 + h);
                x += self.shared(TAKE_PARTS + 32 + i * 8 + h);
            }
            let weight = self.absf(self.get(self.param(5) + row * heads + h));
            let (d, x) = (self.sqrt(d) * 1.01, self.sqrt(x));
            slack += weight * (d * longest + x * (longest * 3.0e-5 + 7.0e-4) + longest * 1.0e-6);
        }
        self.barrier();
        slack * 2.0 / self.sqrt((heads * 128) as f32)
    }
}

/// The score that attn_ordered turns into this key.
#[inline(always)]
fn take_value(key: u32) -> f32 {
    f32::from_bits(if key >> 31 != 0 {
        key ^ 0x8000_0000
    } else {
        !key
    })
}

// One group of 256 per row. param(23) is for tests: 1 forces the full search,
// 2 the sampled one from 8,192 keys on.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn attn_take(arena: *mut u32, weights: *const u32, args: Args) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let row = t.group();
    let held = t.param(16) + row + 1;
    let top = t.param(19);
    if row >= t.param(17) || held <= top {
        return;
    }
    let id = t.id();
    let (lane, warp) = (id & 31, id >> 5);
    let earlier = (1u32 << lane) - 1;
    let replica = (id >> 6) * 256;
    let span = (held + 255) / 256 * 32;
    let start = warp * span;
    let end = (start + span).min(held);
    let src = t.param(9) + row * t.param(18);
    let dst = t.param(10) + row * top;
    let slack = t.take_slack(row);
    if id == 0 {
        take_put(TAKE_COUNT, 0);
    }
    t.barrier();

    // Two ranks of an even sample enclose the cutoff. One pass over all scores
    // then counts those above and keeps those between. Nothing here decides a
    // pick: if the cutoff or its slack could lie outside, the full search runs.
    let mode = t.param(23);
    let mut fast = false;
    let mut kept = 0;
    let mut cutoff = 0u32;
    if held >= 8192 && (mode == 2 || (mode == 0 && held >= 32768 && held <= 262144)) {
        let middle = top as f32 * 8192.0 / held as f32;
        let margin = (3.5 * t.sqrt(middle)) as u32 + 2;
        let rank = middle as u32;
        let (step, rest) = (held / 8192, held % 8192);
        let own = id * step + id * rest / 8192;
        let mut some = [0u32; 32];
        for i in 0..32u32 {
            let at = i * 256 * step + i * rest / 32 + own;
            some[i as usize] = t.attn_ordered(t.get(src + at));
        }
        let mut bound = [u32::MAX, 0u32];
        for side in 0..2usize {
            let mut need = if side == 0 {
                rank.saturating_sub(margin)
            } else {
                rank + margin
            };
            if need == 0 || need > 8192 {
                continue;
            }
            let (mut value, mut mask) = (0u32, 0u32);
            for pass in 0..3 {
                let shift = 24 - pass * 8;
                t.take_clear();
                for &key in some.iter() {
                    let digit = if key & mask == value {
                        key >> shift & 255
                    } else {
                        256
                    };
                    index_hist_add(digit, replica, earlier);
                }
                t.barrier();
                let (byte, left) = index_select(&t, need);
                value |= byte << shift;
                mask |= 255 << shift;
                need = left;
            }
            if side == 0 {
                bound[0] = value | 255;
            } else {
                bound[1] = value;
            }
        }
        // The pass below must also see every score within the slack. Without a
        // bound the value is not a number, and every comparison is false.
        let most = take_value(bound[0]) + 2.0 * slack;
        let least = take_value(bound[1]) - 2.0 * slack;
        let mut over = 0;
        let mut i = start + lane;
        while i - lane < end {
            let s = t.get(src + i.min(end - 1));
            over += index_ballot(i < end && s > most).count_ones();
            // Scores that are not numbers are kept, as in the full search.
            let keep = index_ballot(i < end && !(s > most) && !(s < least));
            if keep != 0 {
                let n = take_place(lane, keep);
                if keep >> lane & 1 != 0 && n < TAKE_ROOM {
                    take_put(TAKE_KEPT + n, i);
                }
            }
            i += 32;
        }
        if lane == 0 {
            take_put(TAKE_TOTALS + 8 + warp, over);
        }
        t.barrier();
        kept = index_hist_read(TAKE_COUNT);
        let mut past = 0;
        for w in 0..8 {
            past += index_hist_read(TAKE_TOTALS + 8 + w);
        }
        t.barrier();
        fast = kept <= TAKE_ROOM && past < top && past + kept >= top;
        if fast {
            let mut need = top - past;
            let mut mask = 0u32;
            for pass in 0..4 {
                let shift = 24 - pass * 8;
                t.take_clear();
                let mut i = id;
                while i - lane < kept {
                    let col = index_hist_read(TAKE_KEPT + i.min(kept - 1));
                    let key = t.attn_ordered(t.get(src + col));
                    let digit = if i < kept && key & mask == cutoff {
                        key >> shift & 255
                    } else {
                        256
                    };
                    index_hist_add(digit, replica, earlier);
                    i += 256;
                }
                t.barrier();
                let (byte, left) = index_select(&t, need);
                cutoff |= byte << shift;
                mask |= 255 << shift;
                need = left;
            }
            let s = take_value(cutoff);
            fast =
                (bound[0] == u32::MAX || s + slack < most) && (bound[1] == 0 || s - slack > least);
        }
    }

    // The second round runs only if too many scores lie near the cutoff, for
    // example equal ones. It selects among exact scores of all keys.
    for exact in 0..2 {
        let full = exact == 1;
        if full {
            let mut i = start;
            while i < end {
                let s = t.take_exact(row, i);
                if lane == 0 {
                    t.put(src + i, s);
                }
                i += 1;
            }
            t.barrier();
        }
        let mut needed = top;
        if full || !fast {
            cutoff = 0;
            let mut mask = 0u32;
            for pass in 0..4 {
                let shift = 24 - pass * 8;
                t.take_clear();
                let mut i = id;
                while i - lane < held {
                    let key = t.attn_ordered(t.get(src + i.min(held - 1)));
                    let digit = if i < held && key & mask == cutoff {
                        key >> shift & 255
                    } else {
                        256
                    };
                    index_hist_add(digit, replica, earlier);
                    i += 256;
                }
                t.barrier();
                let (byte, left) = index_select(&t, needed);
                cutoff |= byte << shift;
                mask |= 255 << shift;
                needed = left;
            }
        }
        if full {
            index_rank(&t, src, dst, cutoff, needed, held);
            return;
        }

        let middle = take_value(cutoff);
        let (high, low) = (middle + slack, middle - slack);
        if id == 0 {
            take_put(TAKE_COUNT, 0);
        }
        if lane == 0 && !fast {
            take_put(TAKE_TOTALS + warp, 0);
        } else if lane == 0 {
            // Every score past the bounds is settled; the kept ones are here.
            take_put(TAKE_TOTALS + warp, index_hist_read(TAKE_TOTALS + 8 + warp));
        }
        t.barrier();
        if fast {
            let mut i = id;
            while i < kept {
                let col = index_hist_read(TAKE_KEPT + i);
                let s = t.get(src + col);
                if s > high {
                    take_add(TAKE_TOTALS + col / span, 1);
                } else if !(s < low) {
                    let n = take_add(TAKE_COUNT, 1);
                    if n < TAKE_NEAR {
                        take_put(TAKE_UNSURE + n, col);
                    }
                }
                i += 256;
            }
        } else {
            let mut sure = 0;
            let mut i = start + lane;
            while i - lane < end {
                let s = t.get(src + i.min(end - 1));
                sure += index_ballot(i < end && s > high).count_ones();
                // Negated so that a slack that is not a number keeps every key.
                let near = index_ballot(i < end && !(s > high) && !(s < low));
                if near != 0 {
                    let n = take_place(lane, near);
                    if near >> lane & 1 != 0 && n < TAKE_NEAR {
                        take_put(TAKE_UNSURE + n, i);
                    }
                }
                i += 32;
            }
            if lane == 0 {
                take_put(TAKE_TOTALS + warp, sure);
            }
        }
        t.barrier();
        let n = index_hist_read(TAKE_COUNT);
        if n > TAKE_NEAR {
            t.barrier();
            continue;
        }
        let mut i = warp;
        while i < n {
            let s = t.take_exact(row, index_hist_read(TAKE_UNSURE + i));
            if lane == 0 {
                take_put(TAKE_EXACT + i, t.attn_ordered(s));
            }
            i += 8;
        }
        if lane == 0 {
            take_put(TAKE_TOTALS + 8 + warp, 0);
        }
        t.barrier();
        let mut needed = top;
        for w in 0..8 {
            needed -= index_hist_read(TAKE_TOTALS + w);
        }
        // Few enough to compare every pair. The result replaces the score.
        let mut i = id;
        while i < n {
            let key = index_hist_read(TAKE_EXACT + i);
            let col = index_hist_read(TAKE_UNSURE + i);
            let mut place = 0;
            for j in 0..n {
                let other = index_hist_read(TAKE_EXACT + j);
                place += (other > key || (other == key && index_hist_read(TAKE_UNSURE + j) < col))
                    as u32;
            }
            t.put(
                src + col,
                if place < needed {
                    f32::INFINITY
                } else {
                    f32::NEG_INFINITY
                },
            );
            if place < needed {
                take_add(TAKE_TOTALS + 8 + col / span, 1);
            }
            i += 256;
        }
        t.barrier();
        let mut before = 0;
        for w in 0..warp {
            before += index_hist_read(TAKE_TOTALS + w) + index_hist_read(TAKE_TOTALS + 8 + w);
        }
        let mut i = start + lane;
        while i - lane < end {
            let take = i < end && t.get(src + i.min(end - 1)) > high;
            let votes = index_ballot(take);
            if take {
                t.store(dst + before + (votes & earlier).count_ones(), i);
            }
            before += votes.count_ones();
            i += 32;
        }
        return;
    }
}
