impl Thread {
    #[inline(always)]
    fn fast_tanh(&self, x: f32) -> f32 {
        unsafe {
            let z: f32;
            asm!("tanh.approx.f32 {}, {};",out(reg32) z,in(reg32)x,options(pure,nomem,nostack));
            z
        }
    }
}
// SM80+ GGML attention profile. For a single query MMVF evaluates two
// consecutive columns per lane and combines warp totals by descending XOR.
// For a batch the MMA path groups K in 64-element warp slices. Keep the
// same half conversions and partial reduction boundaries.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ggml_attention(arena: *mut u32, weights: *const u32, args: Args) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let value = t.param(21) != 0;
    let n = t.param(17);
    let h = t.param(14);
    let top = t.param(19);
    let held = t.param(16) + n;
    let count = held.min(top);
    let len = if value { 256 } else { count };
    let k = if value { count } else { 256 };
    let output = if value { t.param(13) } else { t.param(11) };
    let ld = if value { 256 } else { top };
    if n == 1 {
        let col = t.group() % len;
        let head = t.group() / len;
        let mut x = 0.0;
        let mut y = 0.0;
        let mut i = t.id() * 2;
        while i < k {
            if value {
                let v = |j| t.attn_load(t.param(7), t.attn_key(0, j) * 256 + col);
                let a = |j| t.float(t.half(t.get(t.param(11) + head * top + j)));
                x = t.float(t.half(t.fma(v(i), a(i), x)));
                if i + 1 < k {
                    y = t.float(t.half(t.fma(v(i + 1), a(i + 1), y)));
                }
            } else {
                let q = t.param(0) + head * 256;
                let key = t.attn_key(0, col) * 256;
                x = t.fma(t.attn_load(t.param(6), key + i), t.get(q + i), x);
                x = t.fma(t.attn_load(t.param(6), key + i + 1), t.get(q + i + 1), x);
            }
            i += 2 * t.threads();
        }
        let acc = t.ggml_block_sum(x + y);
        if t.id() == 0 {
            t.put(
                output + head * ld + col,
                if value { acc } else { acc * 0.0625 },
            );
        }
        return;
    }
    let warp = t.id() / 32;
    let lane = t.id() & 31;
    let col0 = t.group() % len.div_ceil(16) * 16;
    let unit = t.group() / len.div_ceil(16);
    let head = unit % h;
    let row0 = unit / h * 8;
    let col = col0 + lane / 4;
    let row = row0 + lane / 4;
    let mut a = 0.0f32;
    let mut b = 0.0f32;
    let mut c = 0.0f32;
    let mut d = 0.0f32;
    // GGML computes this launch from a count of half2 words, not scalars.
    let units = k.div_ceil(256) * 2;
    let active = units.div_ceil(units.div_ceil(8).max(1));
    let mut base = warp * 64;
    while warp < active && base < k {
        let mut off = 0;
        while off < 64 {
            let i = base + off + 2 * (lane & 3);
            let left = |r: u32, j: u32| {
                if r >= len || j >= k {
                    0
                } else if value {
                    t.half(t.attn_load(t.param(7), j * 256 + r))
                } else {
                    t.half(t.attn_load(t.param(6), r * 256 + j))
                }
            };
            let right = |j: u32| {
                let idx = row * h + head;
                if row >= n || j >= k {
                    0
                } else if value {
                    if j >= t.param(16) + row + 1 {
                        0
                    } else {
                        t.half(t.get(t.param(11) + idx * top + j))
                    }
                } else {
                    t.half(t.get(t.param(0) + idx * 256 + j))
                }
            };
            let ap = |r, j| left(r, j) | (left(r, j + 1) << 16);
            let bp = |j| right(j) | (right(j + 1) << 16);
            asm!(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{ {0},{1},{2},{3} }}, {{ {4},{5},{6},{7} }}, {{ {8},{9} }}, {{ {0},{1},{2},{3} }};",
                inout(reg32)a,inout(reg32)b,inout(reg32)c,inout(reg32)d,
                in(reg32)ap(col,i),in(reg32)ap(col+8,i),in(reg32)ap(col,i+8),in(reg32)ap(col+8,i+8),
                in(reg32)bp(i),in(reg32)bp(i+8),options(nomem,nostack));
            off += 16;
        }
        base += active * 64;
    }
    t.share(t.id() * 4, a);
    t.share(t.id() * 4 + 1, b);
    t.share(t.id() * 4 + 2, c);
    t.share(t.id() * 4 + 3, d);
    t.barrier();
    if t.id() < 128 {
        let idx = t.id();
        let r = row0 + ((idx >> 2) & 3) * 2 + (idx & 1);
        let c = col0 + idx / 16 + ((idx >> 1) & 1) * 8;
        if r < n && c < len {
            let mut sum = 0.0;
            let mut j = idx;
            while j < active * 128 {
                sum += t.shared(j);
                j += 128;
            }
            t.put(
                output + (r * h + head) * ld + c,
                if value { sum } else { sum * 0.0625 },
            );
        }
    }
}
