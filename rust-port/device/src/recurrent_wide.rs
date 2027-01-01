// CUDA recurrence with eight state rows per warp. Parameters, scratch layout
// and order of additions are those of recurrent.rs, so either kernel may run.
// The queries and keys must have been normalized by rnn_prepare.

// The inverse of sum_eight: every lane gets the values of all eight owners.
fn spread_eight(x: f32) -> [f32; 8] {
    let lane: u32 = id();
    let mut v: [f32; 8] = [x; 8];
    let mut held: usize = 1;
    for back in 0..3 {
        let step: u32 = 2 - back;
        let upper: bool = (lane >> step) & 1 == 1;
        for i in 0..held {
            let own: f32 = v[i];
            let other: f32 = xor(own, 1 << step);
            v[i] = if upper { other } else { own };
            v[i + held] = if upper { own } else { other };
        }
        held *= 2;
    }
    return v;
}

fn rnn_vector(src: u32) -> [f32; 4] {
    return [get(src), get(src + 32), get(src + 64), get(src + 96)];
}

// Everything one batch row contributes to this lane: three keys and the
// query, the three values of its own state row, decay, three gains, gate.
fn rnn_row(row: u32, head: u32, mine: u32, lane: u32) -> ([[f32; 4]; 4], [f32; 3], [f32; 4], f32) {
    let heads: u32 = param(10);
    let keys: u32 = heads * 128;
    let m: u32 = param(3) + row * heads * 704;
    let src: u32 = m + head * 128 + lane;
    let value: u32 = m + keys * 4 + mine;
    let coeff: u32 = param(5) + row * heads * 4 + head;
    return (
        [
            rnn_vector(src + keys),
            rnn_vector(src + keys * 2),
            rnn_vector(src + keys * 3),
            rnn_vector(src),
        ],
        [
            get(value),
            get(value + heads * 64),
            get(value + heads * 128),
        ],
        [
            get(coeff),
            get(coeff + heads),
            get(coeff + heads * 2),
            get(coeff + heads * 3),
        ],
        get(param(0) + row * param(15) + heads * 704 + mine),
    );
}

fn rnn_products(a: [[f32; 4]; 8], z: [f32; 4]) -> f32 {
    let mut dot: [f32; 8] = [0.0; 8];
    for i in 0..4 {
        for h in 0..8 {
            dot[h] = fma(a[h][i], z[i], dot[h]);
        }
    }
    return sum_eight(dot);
}

fn rnn_rank_one(mut a: [[f32; 4]; 8], z: [f32; 4], value: f32, gain: f32) -> [[f32; 4]; 8] {
    let delta: [f32; 8] = spread_eight(gain * (value - rnn_products(a, z)));
    for h in 0..8 {
        for i in 0..4 {
            a[h][i] = fma(delta[h], z[i], a[h][i]);
        }
    }
    return a;
}

// heads * 8 warps, 64 state rows a head. A lane holds four of the 128
// elements of each of its eight rows. The next batch row is on its way
// while this one is calculated.
fn rnn_update_eight() {
    let heads: u32 = param(10);
    let rows: u32 = param(11);
    let pos: u32 = param(12);
    let slots: u32 = param(14);
    let warp: u32 = (group() * threads() + id()) / 32;
    let lane: u32 = id() % 32;
    let head: u32 = warp / 8;
    let mine: u32 = warp * 8 + eight_owner(lane & 7);
    let values: u32 = heads * 64;
    let snapshot: u32 = values * 128;
    let state: u32 = param(2) + warp * 1024 + lane;
    let initial: u32 = state + (pos % slots) * snapshot;
    let mut a: [[f32; 4]; 8] = [[0.0; 4]; 8];
    for h in 0..8 {
        a[h] = rnn_vector(initial + h as u32 * 128);
    }
    let mut next: ([[f32; 4]; 4], [f32; 3], [f32; 4], f32) = rnn_row(0, head, mine, lane);
    let mut row: u32 = 0;
    while row < rows {
        let (z, value, coeff, gate) = next;
        if row + 1 < rows {
            next = rnn_row(row + 1, head, mine, lane);
        }
        for h in 0..8 {
            for i in 0..4 {
                a[h][i] *= coeff[0];
            }
        }
        a = rnn_rank_one(a, z[0], value[0], coeff[1]);
        a = rnn_rank_one(a, z[1], value[1], coeff[2]);
        a = rnn_rank_one(a, z[2], value[2], coeff[3]);
        let readout: f32 = rnn_products(a, z[3]) / sqrt(128.0);
        if lane < 8 {
            put(param(4) + row * values + mine, readout * rnn_silu(gate));
        }
        if row + slots >= rows {
            let dst: u32 = state + ((pos + row + 1) % slots) * snapshot;
            for h in 0..8 {
                for i in 0..4 {
                    put(dst + h as u32 * 128 + i as u32 * 32, a[h][i]);
                }
            }
        }
        row += 1;
    }
}
