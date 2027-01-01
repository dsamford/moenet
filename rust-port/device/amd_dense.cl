// RDNA4 packed Q8_0 dense projection. The host admits one dense bank
// with N divisible by 16 and K divisible by 512. The GGUF quantized
// bytes and binary16 scales are permuted, never requantized.
#if defined(__gfx1201__)

// A wave consumes both K16 halves of one activation and weight panel.
// Start the signed integer sum from zero for each K32 block. Scale and
// accumulate in increasing block order, exactly as in matrix_project.
static inline __attribute__((always_inline)) float8 amd_dense_step(
    __global const uint *a, uint codes, uint scales, uint q, uint part,
    int2 lower, int2 upper, float d, float8 acc, uint live) {
    uint base = codes + q * 8u + part * 2u;
    int2 x0 = as_int2(vload2(0, a + base));
    int2 x1 = as_int2(vload2(0, a + base + 4u));
    int dx = as_int(a[scales + q]);
    int8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
        true, x0, true, lower, (int8)0, false);
    dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
        true, x1, true, upper, dot, false);
#pragma unroll
    for (uint i = 0u; i < live; ++i) {
        // Input lane j supplies row j's scale. Lanes 0..15 produce rows
        // 0..7 in the accumulator and lanes 16..31 produce rows 8..15.
        uint job = part * 8u + i;
        float scale = as_float(__builtin_amdgcn_ds_bpermute(job * 4u, dx));
        acc[i] = fma(convert_float(dot[i]), d * scale, acc[i]);
    }
    return acc;
}

// Four wave32s per workgroup cover 64 columns. At p[19] == 32 a wave
// keeps a second 16-row accumulator, sharing both weight fragments and
// their scale. All lanes take the same branch, even on a partial tile.
static inline __attribute__((always_inline)) void amd_dense_run(
    __global uint *a, __global const uint *w, __private const uint *p, uint joined) {
    uint tid = MN_LANE, gid = (uint)get_group_id(0);
    uint lane = tid & 31u, part = lane >> 4, col = lane & 15u;
    uint tiles = (p[5] + 63u) / 64u;
    uint panel = (gid % tiles) * 4u + (tid >> 5);
    uint first = (gid / tiles) * p[19];
    uint rows = p[13];
    if (panel * 16u >= p[5] || first >= rows) return;

    // Repeat only the final valid input for padding. No lane may leave
    // before the wave matrix operations and scale broadcasts complete.
    uint paired = p[19] == 32u && first + 16u < rows;
    uint blocks = p[4] / 32u;
    uint q0 = min(first + col, rows - 1u) * blocks;
    uint q1 = min(first + 16u + col, rows - 1u) * blocks;
    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    for (uint b = 0u; b < blocks; ++b) {
        // 16 columns x 34 encoded bytes = 136 words. Each K16 half
        // occupies 64 contiguous words, then eight packed scale pairs.
        uint off = (panel * blocks + b) * 136u;
        int2 lower = as_int2(vload2(0, w + off + lane * 2u));
        int2 upper = as_int2(vload2(0, w + off + 64u + lane * 2u));
        uint scales = w[off + 128u + col / 2u];
        float d = mn_scale(p[7], (scales >> ((col & 1u) * 16u)) & 65535u);
        acc0 = amd_dense_step(a, p[2], p[3], q0 + b, part, lower, upper, d, acc0, 8u);
        if (paired) {
            acc1 = amd_dense_step(a, p[2], p[3], q1 + b, part, lower, upper, d, acc1, 8u);
        }
    }

    uint column = panel * 16u + col, dst = p[1] + column, stride = p[6];
    if (joined) {
        // p[20..23] are the exclusive column ends of up to four outputs,
        // p[24..27] their dense destinations. No panel crosses an end.
        uint i = 0u, start = 0u;
        while (i < 3u && column >= p[20u + i]) { start = p[20u + i]; ++i; }
        stride = p[20u + i] - start;
        dst = p[24u + i] + column - start;
    }
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint row = first + part * 8u + i;
        if (row < rows) {
            float value = p[12] == 0u ? acc0[i] : mn_act(acc0[i]);
            a[dst + row * stride] = as_uint(value);
        }
        if (paired && row + 16u < rows) {
            float value = p[12] == 0u ? acc1[i] : mn_act(acc1[i]);
            a[dst + (row + 16u) * stride] = as_uint(value);
        }
    }
}

MN_ENTRY void amd_dense(__global uint *a, __global const uint *w, mn_parameters params) {
    amd_dense_run(a, w, params.words, 0u);
}

// Four products of one input, packed as adjacent columns of one matrix.
MN_ENTRY void amd_dense_joined(__global uint *a, __global const uint *w, mn_parameters params) {
    amd_dense_run(a, w, params.words, 1u);
}

// One wave for 16 vocabulary columns. Put even verification rows in
// accumulator slots 0..3, odd rows in 8..11. Every lane participates in
// both signed K16 dots, but each needs only ceil(rows/2) scales and FMAs.
// Odd tails replicate the final input before WMMA and suppress its store.
static inline __attribute__((always_inline)) void amd_vocab_rows(
    __global uint *a, __global const uint *w, __private const uint *p, uint live) {
    uint tid = MN_LANE, panel = (uint)get_group_id(0) * 4u + (tid >> 5);
    uint lane = tid & 31u, part = lane >> 4, col = lane & 15u;
    uint rows = p[13], blocks = p[4] / 32u;
    uint input = (col & 7u) * 2u + (col >> 3);
    uint q = min(input, rows - 1u) * blocks;
    float8 acc = (float8)(0.0f);
    // Both head widths contain an even number of K32 blocks. Load the
    // second weight panel early, then consume both in original K order.
    for (uint b = 0u; b < blocks; b += 2u) {
        uint off = (panel * blocks + b) * 136u;
        uint codes = off + lane * 2u, scales = off + 128u + col / 2u;
        int2 l0 = as_int2(vload2(0, w + codes));
        int2 h0 = as_int2(vload2(0, w + codes + 64u));
        uint s0 = w[scales];
        int2 l1 = as_int2(vload2(0, w + codes + 136u));
        int2 h1 = as_int2(vload2(0, w + codes + 200u));
        uint s1 = w[scales + 136u];
        uint shift = (col & 1u) * 16u;
        float d0 = mn_scale(p[7], (s0 >> shift) & 65535u);
        float d1 = mn_scale(p[7], (s1 >> shift) & 65535u);
        acc = amd_dense_step(a, p[2], p[3], q + b, part, l0, h0, d0, acc, live);
        acc = amd_dense_step(a, p[2], p[3], q + b + 1u, part, l1, h1, d1, acc, live);
    }
#pragma unroll
    for (uint i = 0u; i < live; ++i) {
        uint row = i * 2u + part;
        if (row < rows) a[p[1] + row * p[6] + panel * 16u + col] = as_uint(acc[i]);
    }
}

// The checked host dispatch admits exactly 4096 groups of 128 threads
// and a 262144-column single bank. All branches are wave uniform.
MN_ENTRY void amd_vocab_short(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint rows = p[13];
    if (rows <= 2u) amd_vocab_rows(a, w, p, 1u);
    else if (rows <= 4u) amd_vocab_rows(a, w, p, 2u);
    else if (rows <= 6u) amd_vocab_rows(a, w, p, 3u);
    else amd_vocab_rows(a, w, p, 4u);
}
#endif
