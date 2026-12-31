// DFlash2 Nano uses raw target embeddings and a separate 1e-6 RMS epsilon.
fn df_embed() {
    let i: u32 = group() * 256 + id();
    let mut token: u32 = 999;
    if i < 3072 {
        token = param(1);
    }
    let elem: u32 = token * 3072 + i % 3072;
    let mut v: f32 = 0.0;
    if param(2) == 1 {
        v = as_f(((weight(elem >> 1) >> ((elem & 1) * 16)) & 65535) << 16);
    } else {
        let block: u32 = (elem / 32) * 34;
        let off: u32 = block + 2 + (elem & 31);
        let code: u32 = (weight(off >> 2) >> ((off & 3) * 8)) & 255;
        v = float(proj_word(block) & 65535) * (((code ^ 128) as f32) - 128.0);
    }
    put(param(0) + i, v);
}

fn df_norm() {
    let base: u32 = group() * 3072;
    let mut sq: f32 = 0.0;
    let mut k: u32 = id();
    while k < 3072 {
        let x: f32 = get(param(0) + base + k);
        sq = fma(x, x, sq);
        k += 256;
    }
    let inv: f32 = 1.0 / sqrt(resid_sum(sq) / 3072.0 + 1.0e-6);
    k = id();
    while k < 3072 {
        put(
            param(2) + base + k,
            (get(param(0) + base + k) * inv) * get(param(1) + k),
        );
        k += 256;
    }
}

fn df_add() {
    let i: u32 = group() * 256 + id();
    put(param(0) + i, get(param(0) + i) + get(param(1) + i));
}

fn df_swiglu() {
    let i: u32 = group() * 256 + id();
    let g: f32 = get(param(0) + i);
    put(param(0) + i, (g * resid_sigmoid(g)) * get(param(1) + i));
}

// One sorted [32 ids, 32 logits] row per group. Temperature precedes
// nucleus truncation in the top-k distribution. Retain the entry crossing
// the top-p threshold and renormalize over exactly that prefix.
fn df_sample() {
    let src: u32 = param(0) + group() * 64;
    let k: u32 = param(2);
    let peak: f32 = get(src + 32);
    if id() < k {
        let z: f32 = get(src + 32 + id());
        share(id(), exp((z - peak) / as_f(param(3))));
    }
    barrier();
    if id() == 0 {
        let dst: u32 = param(1) + group();
        if bits(src) >= 262144 || (as_u(peak) & 2139095040) == 2139095040 {
            store(dst, 262144);
            return;
        }
        let mut mass: f32 = 0.0;
        let mut i: u32 = 0;
        while i < k {
            mass += shared(i);
            share(i, mass);
            i += 1;
        }
        let cut: f32 = mass * as_f(param(4));
        let mut end: u32 = 0;
        while end + 1 < k && shared(end) < cut {
            end += 1;
        }
        // Dynamic indexing into the by-value launch record spills it to
        // private memory on gfx906. Use only literal argument offsets.
        let mut uniform_draw: u32 = param(5);
        if group() == 1 {
            uniform_draw = param(6);
        }
        if group() == 2 {
            uniform_draw = param(7);
        }
        if group() == 3 {
            uniform_draw = param(8);
        }
        if group() == 4 {
            uniform_draw = param(9);
        }
        if group() == 5 {
            uniform_draw = param(10);
        }
        if group() == 6 {
            uniform_draw = param(11);
        }
        if group() == 7 {
            uniform_draw = param(12);
        }
        let draw: f32 = shared(end) * as_f(uniform_draw);
        let mut pick: u32 = 0;
        while pick < end && shared(pick) <= draw {
            pick += 1;
        }
        store(dst, bits(src + pick));
    }
}
