#if defined(__gfx1201__)
// Products for wide prompt batches. Each group shares its inputs over local
// memory and keeps many sums in registers, so that weights and inputs are
// read far less often than in amd_dense and amd_router_project. Every sum has
// the same operations in the same order as there: the bits are equal.

// Eight waves: four take two panels of 16 columns each, twice, for 64 rows
// each. Inputs and all scales pass through local memory, 64 values of K at a
// time; the weights go straight to registers.
#define WIDE_COLS 128u
#define WIDE_ROWS 128u
#define WIDE_PITCH 18u // words, not a power of two: spreads rows over banks
// The integer sums start here: as a float this is 12582912 plus the sum,
// exactly, and the subtraction is cheaper than a conversion.
#define WIDE_BIAS 0x4b400000
// Finish these sums before the next loads. Otherwise the compiler keeps
// every integer sum until the end of the step and runs out of registers.
#define WIDE_ORDER(x, y) __asm__ volatile("" : "+v"(x), "+v"(y) : : "memory")

static inline __attribute__((always_inline)) void amd_wide_run(
    __global uint *a, __global const uint *w, __private const uint *p, uint joined,
    __local uint (*codes)[2304], __local float (*in_scale)[256], __local float (*out_scale)[256]) {
    uint me = MN_LANE, lane = me & 31u, c = lane & 15u, h = lane >> 4;
    uint wn = (me >> 5) & 3u, wm = me >> 7;
    uint rows = p[13], blocks = p[4] / 32u, steps = blocks / 2u, panels = p[5] / 16u;
    uint tiles = (p[5] + WIDE_COLS - 1u) / WIDE_COLS, gid = (uint)get_group_id(0);
    uint first = gid / tiles * WIDE_ROWS, left = gid % tiles * 8u;
    if (first >= rows) return; // the launch may have idle groups

    // Rows and columns past the end repeat the last one and are not stored.
    uint sr = me >> 1, sb = me & 1u, so = me & 127u, sk = me >> 7;
    uint row_block = min(first + sr, rows - 1u) * blocks + sb;
    uint scale_at = (min(left + so / 16u, panels - 1u) * blocks + sk) * 136u + 128u + (so & 15u) / 2u;
    uint scale_shift = (so & 1u) * 16u;
    uint own[2];
    own[0] = min(left + wn * 2u, panels - 1u) * blocks * 136u + lane * 2u;
    own[1] = min(left + wn * 2u + 1u, panels - 1u) * blocks * 136u + lane * 2u;

#define WIDE_FETCH(s, lo, hi, x, y) \
    lo = vload4(0, a + p[2] + (row_block + (s) * 2u) * 8u); \
    hi = vload4(1, a + p[2] + (row_block + (s) * 2u) * 8u); \
    x = as_float(a[p[3] + row_block + (s) * 2u]); \
    y = mn_scale(p[7], (w[scale_at + (s) * 272u] >> scale_shift) & 65535u)
#define WIDE_PUT(t, lo, hi, x, y) \
    vstore4(lo, 0, codes[t] + sr * WIDE_PITCH + sb * 8u); \
    vstore4(hi, 1, codes[t] + sr * WIDE_PITCH + sb * 8u); \
    in_scale[t][sb * 128u + sr] = x; \
    out_scale[t][sk * 128u + so] = y
#define WIDE_WEIGHTS(s, to) \
    _Pragma("unroll") for (uint i = 0u; i < 2u; ++i) \
        _Pragma("unroll") for (uint k = 0u; k < 4u; ++k) \
            to[i * 4u + k] = vload2(0, w + own[i] + (s) * 272u + (k >> 1) * 136u + (k & 1u) * 64u)

    float8 acc[8]; // [panel][16 rows]
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) acc[i] = (float8)(0.0f);
    uint4 lo, hi;
    float x, y;
    uint2 now[8], next[8];
    WIDE_FETCH(0u, lo, hi, x, y);
    WIDE_PUT(0u, lo, hi, x, y);
    WIDE_FETCH(min(1u, steps - 1u), lo, hi, x, y);
    WIDE_WEIGHTS(0u, now);
    WIDE_WEIGHTS(min(1u, steps - 1u), next);
#pragma clang loop unroll(disable)
    for (uint s = 0u; s < steps; ++s) {
        uint t = s & 1u, after = min(s + 2u, steps - 1u);
        barrier(CLK_LOCAL_MEM_FENCE);
        WIDE_PUT(t ^ 1u, lo, hi, x, y);
        WIDE_FETCH(after, lo, hi, x, y);
#pragma unroll
        for (uint b = 0u; b < 2u; ++b) {
            float8 d[2];
#pragma unroll
            for (uint i = 0u; i < 2u; ++i) d[i] = vload8(0, out_scale[t] + b * 128u + wn * 32u + i * 16u + h * 8u);
#pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint row = wm * 64u + j * 16u + c;
                __local const uint *from = codes[t] + row * WIDE_PITCH + b * 8u + h * 2u;
                int2 x0 = as_int2(vload2(0, from)), x1 = as_int2(vload2(2, from));
                float scale = in_scale[t][b * 128u + row];
#pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    int8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, as_int2(now[i * 4u + b * 2u]), true, x0, (int8)(WIDE_BIAS), false);
                    dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, as_int2(now[i * 4u + b * 2u + 1u]), true, x1, dot, false);
#pragma unroll
                    for (uint k = 0u; k < 8u; ++k)
                        acc[i * 4u + j][k] = fma(as_float(dot[k]) - 12582912.0f, d[i][k] * scale, acc[i * 4u + j][k]);
                }
                WIDE_ORDER(acc[j], acc[4u + j]);
            }
        }
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) now[i] = next[i];
        WIDE_WEIGHTS(after, next);
    }
#undef WIDE_FETCH
#undef WIDE_PUT
#undef WIDE_WEIGHTS
#pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint panel = left + wn * 2u + i, column = panel * 16u + h * 8u;
        if (panel >= panels) continue;
        uint dst = p[1] + column, stride = p[6];
        if (joined) { // up to four outputs, as in amd_dense_run
            uint start = 0u, end = p[20], to = p[24];
            if (column >= p[20]) { start = p[20]; end = p[21]; to = p[25]; }
            if (column >= p[21]) { start = p[21]; end = p[22]; to = p[26]; }
            if (column >= p[22]) { start = p[22]; end = p[23]; to = p[27]; }
            stride = end - start;
            dst = to + column - start;
        }
#pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint row = first + wm * 64u + j * 16u + c;
            if (row >= rows) continue;
            float8 v = acc[i * 4u + j];
            if (p[12] != 0u) {
#pragma unroll
                for (uint k = 0u; k < 8u; ++k) v[k] = mn_act(v[k]);
            }
            vstore4(as_uint4((float4)(v[0], v[1], v[2], v[3])), 0, a + dst + row * stride);
            vstore4(as_uint4((float4)(v[4], v[5], v[6], v[7])), 1, a + dst + row * stride);
        }
    }
}

MN_ENTRY void amd_dense_wide(__global uint *a, __global const uint *w, mn_parameters params) {
    __local uint codes[2][2304];  // [step][row][WIDE_PITCH]
    __local float in_scale[2][256];  // [step][block][row]
    __local float out_scale[2][256]; // [step][block][column]
    amd_wide_run(a, w, params.words, 0u, codes, in_scale, out_scale);
}
MN_ENTRY void amd_joined_wide(__global uint *a, __global const uint *w, mn_parameters params) {
    __local uint codes[2][2304];  // [step][row][WIDE_PITCH]
    __local float in_scale[2][256];  // [step][block][row]
    __local float out_scale[2][256]; // [step][block][column]
    amd_wide_run(a, w, params.words, 1u, codes, in_scale, out_scale);
}

// The same products for up to 16 rows, with the loads of eight K32 blocks
// on their way before the first is used. A short batch otherwise waits for
// memory once per block. The order of additions, and so every bit, is the same.
#define AMD_AHEAD 8u
typedef struct {
    int2 x0, x1, lower, upper;
    uint scales;
    int dx;
} amd_ahead_block;

static inline __attribute__((always_inline)) float8 amd_ahead_step(
    amd_ahead_block v, float d, uint part, float8 acc) {
    int8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
        true, v.x0, true, v.lower, (int8)0, false);
    dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
        true, v.x1, true, v.upper, dot, false);
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        float scale = as_float(__builtin_amdgcn_ds_bpermute((part * 8u + i) * 4u, v.dx));
        acc[i] = fma(convert_float(dot[i]), d * scale, acc[i]);
    }
    return acc;
}

static inline __attribute__((always_inline)) void amd_dense_ahead_run(
    __global uint *a, __global const uint *w, __private const uint *p, uint joined) {
    uint tid = MN_LANE, gid = (uint)get_group_id(0);
    uint lane = tid & 31u, part = lane >> 4, col = lane & 15u;
    uint panel = gid * 4u + (tid >> 5), rows = p[13];
    if (panel * 16u >= p[5]) return;
    // K is a multiple of 256: the blocks come in whole groups of eight.
    uint blocks = p[4] / 32u, q = min(col, rows - 1u) * blocks;
    float8 acc = (float8)(0.0f);
    for (uint b = 0u; b < blocks; b += AMD_AHEAD) {
        amd_ahead_block v[AMD_AHEAD];
#pragma unroll
        for (uint j = 0u; j < AMD_AHEAD; ++j) {
            uint off = (panel * blocks + b + j) * 136u;
            uint base = p[2] + (q + b + j) * 8u + part * 2u;
            v[j].lower = as_int2(vload2(0, w + off + lane * 2u));
            v[j].upper = as_int2(vload2(0, w + off + 64u + lane * 2u));
            v[j].scales = w[off + 128u + col / 2u];
            v[j].x0 = as_int2(vload2(0, a + base));
            v[j].x1 = as_int2(vload2(0, a + base + 4u));
            v[j].dx = as_int(a[p[3] + q + b + j]);
        }
#pragma unroll
        for (uint j = 0u; j < AMD_AHEAD; ++j) {
            float d = mn_scale(p[7], (v[j].scales >> ((col & 1u) * 16u)) & 65535u);
            acc = amd_ahead_step(v[j], d, part, acc);
        }
    }
    uint column = panel * 16u + col, dst = p[1] + column, stride = p[6];
    if (joined) {
        uint i = 0u, start = 0u;
        while (i < 3u && column >= p[20u + i]) { start = p[20u + i]; ++i; }
        stride = p[20u + i] - start;
        dst = p[24u + i] + column - start;
    }
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint row = part * 8u + i;
        if (row < rows) {
            float value = p[12] == 0u ? acc[i] : mn_act(acc[i]);
            a[dst + row * stride] = as_uint(value);
        }
    }
}

MN_ENTRY void amd_dense_ahead(__global uint *a, __global const uint *w, mn_parameters params) {
    amd_dense_ahead_run(a, w, params.words, 0u);
}

MN_ENTRY void amd_joined_ahead(__global uint *a, __global const uint *w, mn_parameters params) {
    amd_dense_ahead_run(a, w, params.words, 1u);
}
#undef AMD_AHEAD

// 16 of the 512 columns by 32 rows per group, 8 by 8 per wave. A lane sums
// K = lane + 32*i in increasing i, then the lanes in mn_sum's order.
MN_ENTRY void amd_router_wide(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    __local float input[2][1024]; // [step][row][32]
    uint tid = MN_LANE, lane = tid & 31u, wave = tid >> 5, gid = (uint)get_group_id(0);
    uint k = p[4], rows = p[13], steps = k / 32u;
    uint first = gid / 32u * 32u, left = gid % 32u * 16u;
    if (first >= rows) return; // the launch may have idle groups
    uint from = p[0] + min(first + (tid >> 3), rows - 1u) * k + (tid & 7u) * 4u;
    uint column = left + (wave & 1u) * 8u, band = (wave >> 1) * 8u;
    uint gate = column * k + lane;
    float8 acc[8]; // [row][column]
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) acc[i] = (float8)(0.0f);
    vstore4(as_float4(vload4(0, a + from)), tid, input[0]);
    uint4 ahead = vload4(0, a + from + min(1u, steps - 1u) * 32u);
#pragma clang loop unroll(disable)
    for (uint s = 0u; s < steps; ++s) {
        uint t = s & 1u;
        float weight[8];
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) weight[i] = as_float(w[gate + i * k + s * 32u]);
        barrier(CLK_LOCAL_MEM_FENCE);
        vstore4(as_float4(ahead), tid, input[t ^ 1u]);
        ahead = vload4(0, a + from + min(s + 2u, steps - 1u) * 32u);
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            float x = input[t][(band + r) * 32u + lane];
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) acc[r][i] = fma(weight[i], x, acc[r][i]);
        }
    }
    __local float *s = 0;
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        uint row = first + band + r;
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float y = mn_sum(acc[r][i], tid, s);
            if (lane == 0u && row < rows) a[p[1] + row * 512u + column + i] = as_uint(y);
        }
    }
}
#undef WIDE_COLS
#undef WIDE_ROWS
#undef WIDE_PITCH
#undef WIDE_BIAS
#undef WIDE_ORDER
#endif
