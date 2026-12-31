// Blackwell SM120a only. The 768-wide Nano routed projection cannot use
// the two-unit MMQ ring. Above eight rows GGML selects native W4A4.
// Keep codes in the same split-nibble order as the raw GGUF weight blocks.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ggml_mx120_pack(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let lane = t.id() & 31;
    let block = t.group() * 8 + (t.id() >> 5);
    if block >= t.param(3) {
        return;
    }
    let x = t.get(t.param(0) + block * 32 + lane);
    let mut m = x.abs();
    for i in 0..5 {
        m = m.max(t.xor(m, 16 >> i));
    }
    let mut scale = 0;
    let mut y = 0.0_f32;
    if m > 0.0 {
        let log: f32;
        let nearest: i32;
        asm!("lg2.approx.ftz.f32 {}, {};",out(reg32) log,in(reg32)m,options(pure,nomem,nostack));
        asm!("cvt.rni.s32.f32 {}, {};",out(reg32) nearest,in(reg32)log,options(pure,nomem,nostack));
        scale = (nearest + 125).clamp(0, 254) as u32;
        y = x * f32::from_bits((254 - scale) << 23);
    }
    let upper = t.xor(y, 16);
    if lane == 0 {
        t.store(t.param(2) + block, scale);
    }
    if lane < 16 {
        let byte: u32;
        asm!(
            "{{ .reg .b8 f; cvt.rn.satfinite.e2m1x2.f32 f, {1}, {2};",
            "mov.b32 {0}, {{f,f,f,f}}; }}",
            out(reg32) byte, in(reg32) upper, in(reg32) y, options(pure,nomem,nostack)
        );
        let off = (t.param(1) + 4 * block) * 4 + lane;
        *arena.cast::<u8>().add(off as usize) = byte as u8;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ggml_mx120_project(
    arena: *mut u32,
    weights: *const u32,
    args: Args,
) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let n = t.param(5);
    let job = t.param(15) + t.group() / (n / 16);
    let expert = t.bits(t.param(9) + job);
    if expert < t.param(10) || expert >= t.param(11) {
        return;
    }
    let lane = t.id();
    let col = t.group() % (n / 16) * 16 + lane / 4;
    let index = (expert - t.param(10)) * n + col;
    let blocks = t.param(4) / 32;
    let x = job / 10 * blocks;
    let mut a = 0.0_f32;
    let mut b = 0.0_f32;
    let mut c = 0.0_f32;
    let mut d = 0.0_f32;
    let mut block = 0;
    while block < blocks {
        let w = (index * blocks + block) * 17;
        let other = w + 8 * blocks * 17;
        let scale = if lane & 1 == 0 { w } else { other };
        let sa = (t.proj_word(scale) & 255) | ((t.proj_word(scale + 17) & 255) << 8);
        let sb = t.bits(t.param(3) + x + block) | (t.bits(t.param(3) + x + block + 1) << 8);
        let offset = (lane & 3) * 4 + 1;
        let code = t.param(2) + (x + block) * 4 + (lane & 3);
        // Replicate the selected row across B. Only its first output column
        // is written, so no expert grouping or token permutation is required.
        asm!(
            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0",
            "{{{0},{1},{2},{3}}}, {{{4},{5},{6},{7}}}, {{{8},{9}}}, {{{0},{1},{2},{3}}},",
            "{10}, {{0,0}}, {11}, {{0,0}};",
            inout(reg32) a, inout(reg32) b, inout(reg32) c, inout(reg32) d,
            in(reg32) t.proj_word(w + offset), in(reg32) t.proj_word(other + offset),
            in(reg32) t.proj_word(w + offset + 17), in(reg32) t.proj_word(other + offset + 17),
            in(reg32) t.bits(code), in(reg32) t.bits(code + 4),
            in(reg32) sa, in(reg32) sb, options(nomem, nostack),
        );
        block += 2;
    }
    if lane & 3 == 0 {
        let out = t.param(1) + job * t.param(6) + col;
        let activate = |v| {
            let u = (t.fast_tanh(v * 0.0625) * 16.0).max(0.0);
            u * u
        };
        t.put(out, activate(a));
        t.put(out + 8, activate(c));
    }
}
