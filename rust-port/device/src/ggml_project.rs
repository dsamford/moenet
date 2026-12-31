// CUDA b13735 draft graph arithmetic. The normal projection path deliberately
// has a different contract (FP32 activation scales and one FMA per block).
// Here the reduction shape, scale precision and operation order are also ABI.
fn ggml_pack() {
    let lane: u32 = id() & 31;
    let block: u32 = group() * 8 + (id() >> 5);
    let mut x: f32 = 0.0;
    if block < param(3) {
        x = get(param(0) + block * 32 + lane);
    }
    let mut m: f32 = absf(x);
    let mut step: u32 = 1;
    while step < 32 {
        m = maxf(m, xor(m, step));
        step *= 2;
    }
    let mut scale: f32 = 0.0;
    let mut code: u32 = 0;
    if m > 0.0 {
        let mut value: f32 = 0.0;
        if param(4) != 0 {
            // Few-row MMQ stores a reciprocal of the quantization
            // multiplier in FP32. Do not simplify to m / 127.
            let inv: f32 = fast_div(127.0, m);
            scale = fast_div(1.0, inv);
            value = x * inv;
        } else {
            let d: f32 = m * (1.0 / 127.0);
            scale = float(half(d));
            value = fast_div(x, d);
        }
        // CUDA roundf rounds ties away from zero. Adding 0.5 before
        // truncation changes values immediately below the midpoint.
        let magnitude: f32 = absf(value);
        let mut q: u32 = magnitude as u32;
        if magnitude - (q as f32) >= 0.5 {
            q += 1;
        }
        code = q;
        if x < 0.0 {
            code = (256 - q) & 255;
        }
    }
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
}

// One workgroup per output. Parameter layout follows quant_project, with
// p[13] counting *all* jobs before any dispatch slicing, not grid size.
fn ggml_project() {
    let k: u32 = param(4);
    let n: u32 = param(5);
    let job: u32 = param(15) + group() / n;
    let col: u32 = group() % n;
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
    let index: u32 = (expert - param(10)) * n + col;
    let mut result: f32 = 0.0;
    if param(7) == 0 {
        // MMVF reads pairs of consecutive F32 values per lane.
        let mut i: u32 = id() * 2;
        let src: u32 = param(0) + row * k;
        while i < k {
            result = fma(as_f(weight(index * k + i)), get(src + i), result);
            result = fma(as_f(weight(index * k + i + 1)), get(src + i + 1), result);
            i += 512;
        }
        result = ggml_block_sum(result);
        if id() == 0 {
            put(param(1) + job * param(6) + col, result);
        }
        return;
    }
    if (param(8) == 0 && param(7) == 8 && param(13) >= 5 && k >= 2048 && k % 512 == 0)
        || (param(7) == 8 && param(13) > 8 && k < 2048)
        || (param(7) == 39 && param(13) > 80 && k % 512 == 0)
    {
        // Few-row MMQ splits K into cyclic 512-value chunks over
        // four warps. Each integer dot is exact. Round weight_scale*dot
        // before the FMA with the FP32 activation scale.
        let offset: u32 = (id() & 3) * 2;
        let mut first: u32 = 0;
        while first < blocks {
            let b: u32 = first + (id() >> 2);
            let mut d: f32 = 0.0;
            let mut dot: f32 = 0.0;
            if b < blocks {
                let base: u32 = param(2) + (row * blocks + b) * 8;
                if param(7) == 39 {
                    let off: u32 = (index * blocks + b) * 17;
                    let e: u32 = proj_word(off) & 255;
                    let lane: u32 = id() & 3;
                    let t: u32 = proj_word(off + 1 + lane * 4);
                    if e < 2 {
                        d = as_f(2097152 << e);
                    } else {
                        d = as_f((e - 1) << 23);
                    }
                    dot = dot4(proj_mx(t), bits(base + lane))
                        + dot4(proj_mx(t >> 4), bits(base + lane + 4));
                } else {
                    let off: u32 = (index * blocks + b) * 34;
                    d = float(proj_word(off) & 65535);
                    dot = dot4(proj_word(off + 2 + offset * 4), bits(base + offset))
                        + dot4(proj_word(off + 6 + offset * 4), bits(base + offset + 1));
                }
            }
            dot += xor(dot, 1);
            dot += xor(dot, 2);
            if offset == 0 {
                share(512 + (id() >> 2), d * dot);
            }
            barrier();
            if k < 2048 {
                if param(7) == 39 {
                    // For Flash K=1536 the MMQ-ID warps split output
                    // columns instead of K. Preserve a single FMA chain.
                    if id() == 0 {
                        let mut i: u32 = 0;
                        while i < blocks {
                            result = fma(shared(512 + i), get(param(3) + row * blocks + i), result);
                            i += 1;
                        }
                    }
                } else {
                    // Q8 latent-up, rows 9..16. Full MMQ schedules 128
                    // outputs per tile and 256 input elements per chunk.
                    // GGML uses one CTA per tile when the final wave
                    // is efficient. Otherwise it splits K over the SMs
                    // and merges partial tiles in reverse CTA order.
                    let chunks: u32 = blocks / 8;
                    let tiles: u32 = n / 128;
                    let work: u32 = tiles * chunks;
                    let sm: u32 = param(16);
                    let waves: u32 = (tiles + sm - 1) / sm;
                    let mut grid: u32 = tiles;
                    if 100 * tiles < 90 * sm * waves {
                        grid = sm;
                        if work < grid {
                            grid = work;
                        }
                    }
                    let start: u32 = col / 128 * chunks;
                    let mut partial: f32 = 0.0;
                    if id() < chunks {
                        let owner: u32 = ((start + id() + 1) * grid - 1) / work;
                        let mut from: u32 = owner * work / grid;
                        let mut end: u32 = (owner + 1) * work / grid;
                        if from < start {
                            from = start;
                        }
                        if end > start + chunks {
                            end = start + chunks;
                        }
                        if end == start + id() + 1 {
                            let mut i: u32 = (from - start) * 8;
                            while i < (end - start) * 8 {
                                partial =
                                    fma(shared(512 + i), get(param(3) + row * blocks + i), partial);
                                i += 1;
                            }
                        }
                        share(576 + id(), partial);
                    }
                    barrier();
                    if id() == 0 {
                        let mut i: u32 = chunks - 1;
                        let mut fixup: f32 = 0.0;
                        while i > 0 {
                            i -= 1;
                            fixup += shared(576 + i);
                        }
                        result = shared(576 + chunks - 1) + fixup;
                    }
                }
            } else if id() < 4 && first + id() * 16 < blocks {
                let mut i: u32 = id() * 16;
                while i < (id() + 1) * 16 {
                    let scale: f32 = get(param(3) + row * blocks + first + i);
                    result = fma(shared(512 + i), scale, result);
                    i += 1;
                }
            }
            barrier();
            first += 64;
        }
        share(512 + id(), result);
        barrier();
        if id() == 0 {
            result += shared(513);
            result += shared(514);
            result += shared(515);
        }
    } else {
        // MMVQ computes two packed words per lane. A multi-token
        // MUL_MAT_ID uses a single warp, even for ten experts per row.
        let mut warps: u32 = 4;
        if param(8) != 0 {
            if param(13) > 10 {
                warps = 1;
            }
        } else {
            if param(13) > 4 {
                warps = 2;
            }
        }
        let mut lanes: u32 = 4;
        if param(7) == 39 {
            lanes = 2;
        }
        let offset: u32 = (id() % lanes) * 2;
        let mut b: u32 = id() / lanes;
        if id() < warps * 32 {
            while b < blocks {
                let q: u32 = row * blocks + b;
                let base: u32 = param(2) + q * 8 + offset;
                let mut dot: f32 = 0.0;
                let mut d: f32 = 0.0;
                if param(7) == 39 {
                    let off: u32 = (index * blocks + b) * 17;
                    let e: u32 = proj_word(off) & 255;
                    if e < 2 {
                        d = as_f(2097152 << e);
                    } else {
                        d = as_f((e - 1) << 23);
                    }
                    let t: u32 = proj_word(off + 1 + offset * 4);
                    let u: u32 = proj_word(off + 5 + offset * 4);
                    dot = dot4(proj_mx(t), bits(base))
                        + dot4(proj_mx(t >> 4), bits(base + 4))
                        + dot4(proj_mx(u), bits(base + 1))
                        + dot4(proj_mx(u >> 4), bits(base + 5));
                } else {
                    let off: u32 = (index * blocks + b) * 34;
                    d = float(proj_word(off) & 65535);
                    dot = dot4(proj_word(off + 2 + offset * 4), bits(base))
                        + dot4(proj_word(off + 6 + offset * 4), bits(base + 1));
                }
                result = fma(dot, d * get(param(3) + q), result);
                b += warps * 32 / lanes;
            }
        }
        share(512 + id(), result);
        barrier();
        if id() < 32 {
            let mut w: u32 = 1;
            while w < warps {
                result += shared(512 + w * 32 + id());
                w += 1;
            }
        }
        // GGML combines corresponding lanes across warps first, then
        // reduces one warp in descending XOR distance.
        result = ggml_warp(result);
    }
    if id() == 0 {
        if param(12) != 0 {
            let x: f32 = maxf(fast_tanh(result * 0.0625) * 16.0, 0.0);
            result = x * x;
        }
        put(param(1) + job * param(6) + col, result);
    }
}
