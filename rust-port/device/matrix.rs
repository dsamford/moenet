// SM80+ only. Signed integer tensor cores, with the same 32-code blocks,
// scales and accumulation order as quant_project. The shared Rust group
// builder is in src/group.rs. Jobs and group records use args 13 and 14.

// Make two 16-bit PRMT selectors out of the four split GGUF bytes.
// The low nibbles encode K 4t..4t+3, the high ones K 16+4t..19+4t.
#[inline(always)]
fn selectors(v: u32) -> u32 {
    let lo = (v & 0x0f0f_0f0f) | ((v >> 4) & 0x00f0_00f0);
    let hi = ((v >> 4) & 0x0f0f_0f0f) | ((v >> 8) & 0x00f0_00f0);
    (lo & 255) | ((lo >> 8) & 0xff00) | ((hi & 255) << 16) | ((hi & 0xff0000) << 8)
}

// One warp packs a 16x32 or 8x32 tile during upload. The first pointer is the
// destination bank and the second the staging area in the idle arena.
// Only whole groups enter this kernel. Tile indices restart per bank.
// Each lane owns rows g and g+8 (only g on 8x32 tiles) for one 4-code
// part in both halves of K. Store scales immediately after each tile.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_pack(arena: *mut u32, weights: *const u32, args: Args) {
    // Initialization starts at word zero. On-demand expert uploads use
    // only the expired attention partials, never the live routing inputs.
    let weights = weights.add(args.0[5] as usize);
    let t = Thread {
        arena,
        weights,
        args,
    };
    let tile = t.group() * 8 + (t.id() >> 5);
    if tile >= t.param(0) {
        return;
    }
    let blocks = t.param(1);
    let dst = t.param(2) + tile;
    let lane = t.id() & 31;
    let part = lane & 3;
    if t.param(4) == 8 {
        // Narrow recurrent projections (24/72 and 40/120) cannot pad
        // the last eight rows without increasing the memory budget.
        let col = lane / 4;
        let block = (tile / blocks * 8 + col) * blocks + tile % blocks;
        if t.param(3) == 39 {
            let off = block * 17;
            t.store(dst * 34 + lane, selectors(t.proj_word(off + 1 + part * 4)));
            if part == 0 {
                *arena.cast::<u8>().add((dst * 136 + 128 + col) as usize) =
                    *weights.cast::<u8>().add(off as usize);
            }
        } else {
            let off = block * 34;
            let out = dst * 68 + lane * 2;
            t.store(out, t.proj_word(off + 2 + part * 4));
            t.store(out + 1, t.proj_word(off + 18 + part * 4));
            if part == 0 {
                *arena.cast::<u16>().add((dst * 136 + 128 + col) as usize) =
                    *weights.cast::<u16>().add((off / 2) as usize);
            }
        }
        return;
    }
    let first = (tile / blocks * 16 + lane / 4) * blocks + tile % blocks;
    for hi in 0..2 {
        let block = first + hi * 8 * blocks;
        let col = lane / 4 + hi * 8;
        if t.param(3) == 39 {
            let off = block * 17;
            let word = t.proj_word(off + 1 + part * 4);
            t.store(dst * 68 + lane * 2 + hi, selectors(word));
            if part == 0 {
                *arena.cast::<u8>().add((dst * 272 + 256 + col) as usize) =
                    *weights.cast::<u8>().add(off as usize);
            }
        } else {
            let off = block * 34;
            let out = dst * 136 + lane * 4 + hi;
            t.store(out, t.proj_word(off + 2 + part * 4));
            t.store(out + 2, t.proj_word(off + 18 + part * 4));
            if part == 0 {
                *arena.cast::<u16>().add((dst * 272 + 256 + col) as usize) =
                    *weights.cast::<u16>().add((off / 2) as usize);
            }
        }
    }
}

// PRMT selects one byte per E2M1 magnitude. A negative selector
// sign-extends a table entry with a clear sign bit, giving zero.
// Bias each byte before subtraction so no borrow crosses a byte.
#[inline(always)]
fn expand_mx(s: u32) -> u32 {
    let (pos, neg): (u32, u32);
    unsafe {
        asm!(
            "prmt.b32 {0}, {2}, {3}, {4};",
            "prmt.b32 {1}, {2}, {3}, {5};",
            out(reg32) pos, out(reg32) neg,
            in(reg32) 0x0302_0100u32, in(reg32) 0x0c08_0604u32,
            in(reg32) s, in(reg32) (s ^ 0x8888),
            options(pure, nomem, nostack),
        );
    }
    ((pos | 0x8080_8080) - neg) ^ 0x8080_8080
}

#[inline(always)]
fn mx_d(e: u32) -> f32 {
    f32::from_bits(if e < 2 { 2097152 << e } else { (e - 1) << 23 })
}

#[repr(C, align(8))]
struct Pair(u32, u32);
#[repr(C, align(16))]
#[derive(Copy, Clone)]
struct Quad(u32, u32, u32, u32);

struct Operands {
    a: [u32; 4],
    d: [f32; 2],
    b: [u32; 2],
    x: [f32; 2],
}

impl Thread {
    // Binary16 in Q8_0, BF16 in the kinds of proj_scale.
    #[inline(always)]
    unsafe fn int8_scale<const KIND: u32>(&self, v: u16) -> f32 {
        if KIND == 8 {
            self.float(v as u32)
        } else {
            f32::from_bits((v as u32) << 16)
        }
    }

    // Both packed forms retain vector alignment across tile boundaries.
    // Defer PRMT expansion until after issuing the independent reads.
    #[inline(always)]
    unsafe fn matrix_read<const KIND: u32, const HALF: bool>(
        &self,
        tile: usize,
        other: usize,
        code: usize,
        s0: usize,
        s1: usize,
    ) -> Operands {
        let lane = (self.id() & 31) as usize;
        let g = lane / 4;
        let (a, d) = if HALF && KIND == 39 {
            let scale = |i| mx_d(*self.weights.cast::<u8>().add(i * 136 + 128 + g) as u32);
            (
                [
                    *self.weights.add(tile * 34 + lane),
                    *self.weights.add(other * 34 + lane),
                    0,
                    0,
                ],
                [scale(tile), scale(other)],
            )
        } else if HALF {
            let load = |i| self.weights.add(i * 68 + lane * 2).cast::<Pair>().read();
            let scale =
                |i| self.int8_scale::<KIND>(*self.weights.cast::<u16>().add(i * 136 + 128 + g));
            let (p, q) = (load(tile), load(other));
            ([p.0, q.0, p.1, q.1], [scale(tile), scale(other)])
        } else if KIND == 39 {
            let p = self.weights.add(tile * 68 + lane * 2).cast::<Pair>().read();
            let s = self.weights.cast::<u8>().add(tile * 272 + 256 + g);
            ([p.0, p.1, 0, 0], [mx_d(*s as u32), mx_d(*s.add(8) as u32)])
        } else {
            let q = self
                .weights
                .add(tile * 136 + lane * 4)
                .cast::<Quad>()
                .read();
            let s = self.weights.cast::<u16>().add(tile * 272 + 256 + g);
            (
                [q.0, q.1, q.2, q.3],
                [
                    self.int8_scale::<KIND>(*s),
                    self.int8_scale::<KIND>(*s.add(8)),
                ],
            )
        };
        Operands {
            a,
            d,
            b: [*self.arena.add(code), *self.arena.add(code + 4)],
            x: [
                f32::from_bits(*self.arena.add(s0)),
                f32::from_bits(*self.arena.add(s1)),
            ],
        }
    }

    #[inline(always)]
    unsafe fn matrix_dot<const KIND: u32>(&self, q: Operands, acc: &mut [f32; 4]) {
        let [a0, a1, a2, a3] = if KIND == 39 {
            [
                expand_mx(q.a[0]),
                expand_mx(q.a[1]),
                expand_mx(q.a[0] >> 16),
                expand_mx(q.a[1] >> 16),
            ]
        } else {
            q.a
        };
        // Reset C at each K block, then multiply the two scales and FMA.
        let (c0, c1, c2, c3): (i32, i32, i32, i32);
        asm!(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32",
            "{{{0}, {1}, {2}, {3}}}, {{{4}, {5}, {6}, {7}}},",
            "{{{8}, {9}}}, {{{10}, {10}, {10}, {10}}};",
            out(reg32) c0, out(reg32) c1, out(reg32) c2, out(reg32) c3,
            in(reg32) a0, in(reg32) a1, in(reg32) a2, in(reg32) a3,
            in(reg32) q.b[0], in(reg32) q.b[1], in(reg32) 0u32,
            options(nomem, nostack),
        );
        acc[0] = self.fma(c0 as f32, q.d[0] * q.x[0], acc[0]);
        acc[1] = self.fma(c1 as f32, q.d[0] * q.x[1], acc[1]);
        acc[2] = self.fma(c2 as f32, q.d[1] * q.x[0], acc[2]);
        acc[3] = self.fma(c3 as f32, q.d[1] * q.x[1], acc[3]);
    }

    #[inline(always)]
    unsafe fn matrix_run<const KIND: u32, const HALF: bool>(
        &self,
        blocks: u32,
        tile: u32,
        other: u32,
        code: u32,
        s0: u32,
        s1: u32,
    ) -> [f32; 4] {
        let mut acc = [0.; 4];
        let mut b = 0;
        // Widen once before K induction. NVPTX can fold constant offsets
        // into the vector loads, with no per-iteration 32-bit wrap checks.
        let blocks = blocks as usize;
        let tile = tile as usize;
        let other = other as usize;
        let code = code as usize;
        let s0 = s0 as usize;
        let s1 = s1 as usize;
        // Independent memory requests can overlap. Arithmetic stays in
        // increasing K order, including the final one to three blocks.
        let load =
            |j| self.matrix_read::<KIND, HALF>(tile + j, other + j, code + j * 8, s0 + j, s1 + j);
        while b + 4 <= blocks {
            let w = load(b);
            let x = load(b + 1);
            let y = load(b + 2);
            let z = load(b + 3);
            self.matrix_dot::<KIND>(w, &mut acc);
            self.matrix_dot::<KIND>(x, &mut acc);
            self.matrix_dot::<KIND>(y, &mut acc);
            self.matrix_dot::<KIND>(z, &mut acc);
            b += 4;
        }
        while b < blocks {
            self.matrix_dot::<KIND>(load(b), &mut acc);
            b += 1;
        }
        acc
    }
    // Pad only reads, repeating the first valid job in a short group.
    #[inline(always)]
    fn matrix_slot(&self, batch: u32, count: u32, i: u32) -> u32 {
        let slot = if i < count { i } else { 0 };
        if self.param(8) == 0 {
            batch * 8 + slot
        } else {
            self.bits(self.param(14) + batch * 10 + 2 + slot)
        }
    }

    #[inline(always)]
    fn matrix_row(&self, slot: u32) -> u32 {
        if self.param(8) == 1 {
            slot / 10
        } else {
            slot
        }
    }

    #[inline(always)]
    fn matrix_fragment(&self, block: u32, part: u32) -> (u32, u32, f32) {
        if self.param(7) == 39 {
            let off = block * 17;
            let e = self.proj_word(off) & 255;
            let word = self.proj_word(off + 1 + part * 4);
            let scale = if e < 2 { 2097152 << e } else { (e - 1) << 23 };
            (
                self.proj_mx(word),
                self.proj_mx(word >> 4),
                f32::from_bits(scale),
            )
        } else {
            let off = block * 34;
            let d = self.proj_scale(self.proj_word(off));
            (
                self.proj_word(off + 2 + part * 4),
                self.proj_word(off + 18 + part * 4),
                d,
            )
        }
    }

    #[inline(always)]
    fn matrix_write(&self, slot: u32, col: u32, value: f32) {
        if col < self.param(5) {
            let output = if self.param(12) == 0 {
                value
            } else {
                self.act(value)
            };
            self.put(self.param(1) + slot * self.param(6) + col, output);
        }
    }
}

// A full Q8 vocabulary batch is much wider than L2. Running the ordinary
// eight-row grid twice re-reads the entire bank. Keep one 16x32 weight
// fragment and its two scales in registers for *both* m16n8k32 products.
// Every FP32 accumulator sees the same sequence of 32-code sums as before.
// Host guard and ownership proof: vocab_bounds.rs.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_vocab16(arena: *mut u32, weights: *const u32, args: Args) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    vocab16::<8>(t)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_vocab16_bf16(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    vocab16::<40>(Thread {
        arena,
        weights,
        args,
    })
}

#[inline(always)]
unsafe fn vocab16<const KIND: u32>(t: Thread) {
    let arena = t.arena;
    let blocks = (t.param(4) / 32) as usize;
    let warp = t.group() * 4 + (t.id() >> 5);
    let tile = warp as usize * blocks;
    let g = (t.id() & 31) >> 2;
    let part = t.id() & 3;
    let code = t.param(2) as usize + g as usize * blocks * 8 + part as usize;
    let scale = t.param(3) as usize + part as usize * 2 * blocks;
    let load = |j: usize| {
        let c = code + j * 8;
        let s = scale + j;
        let lo = t.matrix_read::<KIND, false>(tile + j, 0, c, s, s + blocks);
        let c = c + 8 * blocks * 8;
        let s = s + 8 * blocks;
        let hi = Operands {
            a: lo.a,
            d: lo.d,
            b: [*arena.add(c), *arena.add(c + 4)],
            x: [
                f32::from_bits(*arena.add(s)),
                f32::from_bits(*arena.add(s + blocks)),
            ],
        };
        (lo, hi)
    };
    let mut lower = [0.; 4];
    let mut upper = [0.; 4];
    let mut b = 0;
    while b < blocks {
        let w = load(b);
        let x = load(b + 1);
        let y = load(b + 2);
        let z = load(b + 3);
        // An array iterator makes NVPTX allocate a private stack frame.
        let mut consume = |(lo, hi)| {
            t.matrix_dot::<8>(lo, &mut lower);
            t.matrix_dot::<8>(hi, &mut upper);
        };
        consume(w);
        consume(x);
        consume(y);
        consume(z);
        b += 4;
    }
    let col = warp * 16 + g;
    let out = t.param(1) + part * 2 * 262144 + col;
    let write = |dst, acc: [f32; 4]| {
        t.put(dst, acc[0]);
        t.put(dst + 262144, acc[1]);
        t.put(dst + 8, acc[2]);
        t.put(dst + 262144 + 8, acc[3]);
    };
    write(out, lower);
    write(out + 8 * 262144, upper);
}

// Each warp writes 16 columns. A block holds two, four or eight
// independent warps, selected by the verified host grid. Dense projections
// have ceil(jobs/8) batches. Routed projections have one batch per record.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_project(arena: *mut u32, weights: *const u32, args: Args) {
    project_run::<8>(arena, weights, args);
}

// Kinds 40 and 41 have BF16 scales. Their own entry keeps the code of the
// ordinary one short, which a launch of a few rows pays for each time.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn matrix_project_bf16(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    project_run::<40>(arena, weights, args);
}

#[inline(always)]
unsafe fn project_run<const INT8: u32>(arena: *mut u32, weights: *const u32, args: Args) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let n = t.param(5);
    let columns = t.threads() >> 1;
    let tiles = if columns == 32 {
        (n + 31) >> 5
    } else if columns == 128 {
        (n + 127) >> 7
    } else {
        (n + 63) >> 6
    };
    let batch = t.group() / tiles;
    let (expert, count) = if t.param(8) == 0 {
        (0, (t.param(13) - batch * 8).min(8))
    } else {
        let record = t.param(14) + batch * 10;
        let count = t.bits(record + 1);
        if count == 0 {
            return;
        }
        (t.bits(record), count)
    };
    if expert < t.param(10) || expert >= t.param(11) {
        return;
    }
    let start = (t.group() % tiles) * columns + (t.id() >> 5) * 16;
    if start >= n {
        return;
    }
    // Each group of four lanes supplies one B vector and two A rows.
    // Its four output pairs cover all eight B vectors at those A rows.
    let g = (t.id() & 31) >> 2;
    let part = t.id() & 3;
    let col0 = start + g;
    let col1 = col0 + 8;
    let row = (expert - t.param(10)) * n;
    let blocks = t.param(4) / 32;
    let w0 = (row + col0.min(n - 1)) * blocks;
    let w1 = (row + col1.min(n - 1)) * blocks;
    let src = t.matrix_row(t.matrix_slot(batch, count, g));
    let dst0 = t.matrix_slot(batch, count, part * 2);
    let dst1 = t.matrix_slot(batch, count, part * 2 + 1);
    let scales0 = t.param(3) + t.matrix_row(dst0) * blocks;
    let scales1 = t.param(3) + t.matrix_row(dst1) * blocks;
    let codes = t.param(2) + src * blocks * 8 + part;
    let [y00, y01, y10, y11] = if n % 16 == 0 {
        let tile = ((row + start) / 16) * blocks;
        if INT8 == 8 && t.param(7) == 39 {
            t.matrix_run::<39, false>(blocks, tile, 0, codes, scales0, scales1)
        } else {
            t.matrix_run::<INT8, false>(blocks, tile, 0, codes, scales0, scales1)
        }
    } else if n % 8 == 0 {
        // For the final half-tile read the same eight rows twice. Stores
        // above n are predicated out by matrix_write.
        let tile = (row + start) / 8 * blocks;
        let other = (row + (start + 8).min(n - 8)) / 8 * blocks;
        if INT8 == 8 && t.param(7) == 39 {
            t.matrix_run::<39, true>(blocks, tile, other, codes, scales0, scales1)
        } else {
            t.matrix_run::<INT8, true>(blocks, tile, other, codes, scales0, scales1)
        }
    } else {
        // Odd widths keep the native row-major path. Never read padding
        // beyond a bank or allocate a partial zero-filled device tile.
        let mut acc = [0.; 4];
        for b in 0..blocks {
            let (a0, a2, d0) = t.matrix_fragment(w0 + b, part);
            let (a1, a3, d1) = t.matrix_fragment(w1 + b, part);
            let q = Operands {
                a: [a0, a1, a2, a3],
                d: [d0, d1],
                b: [t.bits(codes + b * 8), t.bits(codes + b * 8 + 4)],
                x: [t.get(scales0 + b), t.get(scales1 + b)],
            };
            t.matrix_dot::<8>(q, &mut acc);
        }
        acc
    };
    if part * 2 < count {
        t.matrix_write(dst0, col0, y00);
        t.matrix_write(dst0, col1, y10);
    }
    if part * 2 + 1 < count {
        t.matrix_write(dst1, col0, y01);
        t.matrix_write(dst1, col1, y11);
    }
}
