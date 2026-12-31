// SM80+ TF32 path for the b13735 F32 expert gate. The host chooses this
// kernel only where GGML takes MMF instead of the small-batch MMVF path.
// Each CTA computes 16 experts x 8 rows. Eight warps traverse alternate
// chunks of 32 inputs, then add their FP32 accumulators in warp order.
// Width is 3072 or 5632 and is divisible by 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ggml_gate(arena: *mut u32, weights: *const u32, args: Args) {
    let t = Thread {
        arena,
        weights,
        args,
    };
    let k = t.param(4);
    let tiles = t.param(5) >> 4;
    let base = (t.group() % tiles) * 16;
    let first = (t.group() / tiles) * 8;
    let warp = t.id() >> 5;
    let lane = t.id() & 31;
    let i = lane >> 2;
    let j = lane & 3;
    let w = (base + i) * k + j;
    let x = t.param(0) + (first + i) * k + j;
    let mut c0 = 0.0_f32;
    let mut c1 = 0.0_f32;
    let mut c2 = 0.0_f32;
    let mut c3 = 0.0_f32;
    let mut block = warp * 32;
    while block < k {
        for part in 0..4 {
            let offset = block + part * 8;
            let a = w + offset;
            let (b0, b1) = if first + i < t.param(13) {
                (t.bits(x + offset), t.bits(x + offset + 4))
            } else {
                (0, 0)
            };
            // Pass the original F32 bit patterns, as in the pinned kernel.
            // Pre-rounding them with cvt.rna.tf32.f32 changes gate rankings.
            asm!(
                "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32",
                "{{{0}, {1}, {2}, {3}}}, {{{4}, {5}, {6}, {7}}},",
                "{{{8}, {9}}}, {{{0}, {1}, {2}, {3}}};",
                inout(reg32) c0, inout(reg32) c1, inout(reg32) c2, inout(reg32) c3,
                in(reg32) t.weight(a), in(reg32) t.weight(a + 8 * k),
                in(reg32) t.weight(a + 4), in(reg32) t.weight(a + 8 * k + 4),
                in(reg32) b0, in(reg32) b1,
                options(nomem, nostack),
            );
        }
        block += 256;
    }
    let slot = warp * 128 + j * 32 + i;
    t.share(slot, c0);
    t.share(slot + 16, c1);
    t.share(slot + 8, c2);
    t.share(slot + 24, c3);
    t.barrier();
    let row = first + (t.id() >> 4);
    if t.id() < 128 && row < t.param(13) {
        let mut sum = 0.0_f32;
        for h in 0..8 {
            sum += t.shared(h * 128 + t.id());
        }
        t.put(t.param(1) + row * t.param(6) + base + (t.id() & 15), sum);
    }
}
