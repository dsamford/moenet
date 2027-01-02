// CUDA index selection for eight rows at a time. The host uses the regular attention parameter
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
