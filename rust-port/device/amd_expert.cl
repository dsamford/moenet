#if defined(__gfx1201__)
// Expert products for wide prompt batches. A group takes one expert, up to 64
// of its jobs and 128 output columns. The jobs' inputs pass through local
// memory once for all eight waves, and a wave keeps 16 columns for all jobs,
// so each weight is read once per 64 jobs. The sums have the same operations
// in the same order as in matrix_project: the bits are equal.
#define MANY_JOBS 64u
#define MANY_COLS 128u
#define MANY_PITCH 18u // words per job, not a power of two: spreads jobs over banks
// The integer sums start here: as a float this is 12582912 plus the sum,
// exactly, and the subtraction is cheaper than a conversion.
#ifndef MN_KEEP
// The compiler can't look through this point.
#define MN_KEEP(x) __asm__ volatile("" : "+v"(x))
#endif
#define MANY_BIAS 0x4b400000

// List one entry per expert and 64 jobs after the counting sort. p[16] is the
// finished histogram, whose cells are free again. p[18] bounds the list.
MN_ENTRY void amd_expert_list(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint me = MN_LANE, now = 0u;
    __local uint ends[2][512];
#pragma unroll
    for (uint e = me; e < 512u; e += 256u)
        ends[0][e] = (a[p[17] + 512u + e] + MANY_JOBS - 1u) / MANY_JOBS;
    for (uint step = 1u; step < 512u; step <<= 1, now ^= 1u) {
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (uint e = me; e < 512u; e += 256u)
            ends[now ^ 1u][e] = ends[now][e] + (e >= step ? ends[now][e - step] : 0u);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint i = me; i < p[18]; i += 256u) {
        uint expert = 0u; // the first whose end is past i
        for (uint step = 256u; step != 0u; step >>= 1)
            if (ends[now][expert + step - 1u] <= i) expert += step;
        uint entry = 0xffffffffu;
        if (ends[now][expert] > i)
            entry = expert | (i - (expert ? ends[now][expert - 1u] : 0u)) << 16;
        a[p[16] + i] = entry;
    }
}

// Four E2M1 codes to signed half units, two's complement: three byte lookups.
// The same values as proj_mx.
static inline __attribute__((always_inline)) uint amd_many_mx(uint v) {
    uint code = v & 0x07070707u;
    uint sign = __builtin_amdgcn_perm(0u, 0u, ((v >> 3) & 0x01010101u) | 0x0c0c0c0cu);
    uint plus = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, code);
    uint minus = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, code);
    return (sign & minus) | (~sign & plus);
}

// Without p[22] the sums go to a[p[1]][job][p[6]]. With it the activated sums
// are packed as inputs of the next product, p[20] codes and p[21] scales.
static inline __attribute__((always_inline)) void amd_expert_tile(
    __global uint *a, __global const uint *w, __private const uint *p,
    __local uint (*codes)[1152],  // [step][job][MANY_PITCH]
    __local float (*scales)[128], // [step][block][job]
    __local uint *job_ids, const bool quads) {
    uint tid = MN_LANE, gid = (uint)get_group_id(0), dim = MN_WIDTH;
    uint lane = tid & 31u, c = lane & 15u, h = lane >> 4, wave = tid >> 5;
    uint across = p[5] / MANY_COLS, tile = gid / across, left = gid % across * MANY_COLS;
    if (tile >= p[18]) return;
    uint entry = a[p[16] + tile];
    if (entry == 0xffffffffu) return;
    uint expert = entry & 65535u, rank = entry >> 16;
    if (expert < p[10] || expert >= p[11]) return;
    uint count = min(a[p[17] + 512u + expert] - rank * MANY_JOBS, MANY_JOBS);
    uint blocks = p[4] / 32u, steps = blocks / 2u;

    // The records of one expert follow each other, eight jobs in each.
    uint slot = tid & 63u, half_block = tid >> 7, second = (tid >> 6) & 1u;
    uint job = 0u;
    if (slot < count)
        job = a[p[14] + (a[p[17] + expert] + rank * 8u + slot / 8u) * 10u + 2u + (slot & 7u)];
    if (tid < 64u) job_ids[slot] = job;
    uint from = (p[8] == 1u ? job / 10u : job) * blocks + second;
    __global const uint *own =
        w + ((expert - p[10]) * (p[5] / 16u) + left / 16u + wave) * blocks * 68u;

#define MANY_FETCH(s, x, d) \
    x = (uint4)(0u); d = 0.0f; \
    if (slot < count) { \
        x = vload4(half_block, a + p[2] + (from + (s) * 2u) * 8u); \
        if (half_block == 0u) d = as_float(a[p[3] + from + (s) * 2u]); \
    }
#define MANY_PUT(t, x, d) \
    vstore4(x, 0, codes[t] + slot * MANY_PITCH + second * 8u + half_block * 4u); \
    if (half_block == 0u) scales[t][second * 64u + slot] = d
#define MANY_WEIGHTS(s, v, e) \
    _Pragma("unroll") for (uint b = 0u; b < 2u; ++b) { \
        v[b] = vload2(lane, own + ((s) * 2u + b) * 68u); \
        e[b] = own[((s) * 2u + b) * 68u + 64u + c / 4u]; \
    }
// A scale for all lanes of a quad. Exchanges within a quad take one cycle,
// those within sixteen lanes two.
#define MANY_QUAD(k) as_float(__builtin_amdgcn_update_dpp( \
    0, as_int(dx[i][(k) / 4]), ((k) & 3) * 0x55, 15, 15, true))
// The weight scale d is a power of two, so the first line is exact and the sum
// has the same bits as with d * MANY_ROW(k) as one factor.
#define MANY_ADD(k) { \
    float value = fma(as_float(dot[k]), d, zero); \
    acc[j][k] = fma(MANY_QUAD(k), value, acc[j][k]); \
}
// The same with one exchange in sixteen lanes, for the earlier order of reads.
#define MANY_ROW(k) \
    as_float(__builtin_amdgcn_update_dpp(0, as_int(own_dx), 0x150 + k, 15, 15, true))
#define MANY_ADD_ROW(k) \
    acc[j][k] = fma(as_float(dot[k]) - 12582912.0f, d * MANY_ROW(k), acc[j][k])

    float8 acc[4];
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) acc[j] = (float8)(0.0f);
    int8 bias = (int8)(MANY_BIAS);
    if (quads) MN_KEEP(bias);
    uint4 x;
    float dx0;
    uint2 now[2], next[2];
    uint e_now[2], e_next[2];
    MANY_FETCH(0u, x, dx0);
    MANY_PUT(0u, x, dx0);
    MANY_FETCH(min(1u, steps - 1u), x, dx0);
    MANY_WEIGHTS(0u, now, e_now);
    MANY_WEIGHTS(min(1u, steps - 1u), next, e_next);
#pragma clang loop unroll(disable)
    for (uint s = 0u; s < steps; ++s) {
        uint t = s & 1u, after = min(s + 2u, steps - 1u);
        barrier(CLK_LOCAL_MEM_FENCE);
        MANY_PUT(t ^ 1u, x, dx0);
        MANY_FETCH(after, x, dx0);
        // First every read of the step, then the arithmetic.
        int2 x0[8], x1[8];
        float2 dx[8];
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            uint j = i / 2u, b = i & 1u;
            if (quads && j * 16u < count) {
                // Lane c holds job c; the dots of job h*8+k return in dot[k].
                __local const uint *row = codes[t] + (j * 16u + c) * MANY_PITCH + b * 8u + h * 2u;
                __local const float *scale = scales[t] + b * 64u + j * 16u + h * 8u + (c & 3u);
                x0[i] = as_int2(vload2(0, row));
                x1[i] = as_int2(vload2(2, row));
                dx[i] = (float2)(scale[0], scale[4]);
            }
        }
#pragma unroll
        for (uint b = 0u; b < 2u; ++b) {
            int2 w0 = as_int2((uint2)(amd_many_mx(now[b].x), amd_many_mx(now[b].y)));
            int2 w1 = as_int2((uint2)(amd_many_mx(now[b].x >> 4), amd_many_mx(now[b].y >> 4)));
            uint e = (e_now[b] >> (8u * (c & 3u))) & 255u;
            float d = as_float(e < 2u ? 2097152u << e : (e - 1u) << 23), zero = -12582912.0f * d;
#pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if (j * 16u >= count) break;
                if (!quads) {
                    __local const uint *row = codes[t] + (j * 16u + c) * MANY_PITCH + b * 8u + h * 2u;
                    int2 y0 = as_int2(vload2(0, row)), y1 = as_int2(vload2(2, row));
                    float own_dx = scales[t][b * 64u + j * 16u + h * 8u + (c & 7u)];
                    int8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, y0, true, w0, (int8)(MANY_BIAS), false);
                    dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, y1, true, w1, dot, false);
                    MANY_ADD_ROW(0); MANY_ADD_ROW(1); MANY_ADD_ROW(2); MANY_ADD_ROW(3);
                    MANY_ADD_ROW(4); MANY_ADD_ROW(5); MANY_ADD_ROW(6); MANY_ADD_ROW(7);
                    continue;
                }
                uint i = j * 2u + b;
                int8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, x0[i], true, w0, bias, false);
                dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, x1[i], true, w1, dot, false);
                MANY_ADD(0) MANY_ADD(1) MANY_ADD(2) MANY_ADD(3)
                MANY_ADD(4) MANY_ADD(5) MANY_ADD(6) MANY_ADD(7)
            }
        }
#pragma unroll
        for (uint b = 0u; b < 2u; ++b) {
            now[b] = next[b];
            e_now[b] = e_next[b];
        }
        MANY_WEIGHTS(after, next, e_next);
    }
#undef MANY_FETCH
#undef MANY_PUT
#undef MANY_WEIGHTS
#undef MANY_QUAD
#undef MANY_ROW
#undef MANY_ADD_ROW
#undef MANY_ADD
    if (p[22] == 0u) {
#pragma unroll
        for (uint j = 0u; j < 4u; ++j)
#pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                uint i = j * 16u + h * 8u + k;
                if (i >= count) continue;
                float v = p[12] == 0u ? acc[j][k] : mn_act(acc[j][k]);
                a[p[1] + job_ids[i] * p[6] + left + wave * 16u + c] = as_uint(v);
            }
        return;
    }
    // The input codes are no longer needed. Sixteen jobs at a time pass
    // through their place, so that a wave gets the 32 columns of one scale.
    __local float *values = (__local float *)codes[0];
    __local float *none = 0;
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        if (j * 16u >= count) break;
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (uint k = 0u; k < 8u; ++k)
            values[(h * 8u + k) * MANY_COLS + wave * 16u + c] = mn_act(acc[j][k]);
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (uint i = wave; i < 64u; i += 8u) {
            uint at = j * 16u + i / 4u;
            if (at >= count) break;
            uint block = job_ids[at] * (p[5] / 32u) + left / 32u + (i & 3u);
            pack_epilogue(a, w, p, none, tid, gid, dim, values[i * 32u + lane],
                          block, p[20], p[21], p[22]);
        }
    }
}

MN_ENTRY void amd_expert_many(__global uint *a, __global const uint *w, mn_parameters params) {
    __local uint codes[2][1152];
    __local float scales[2][128];
    __local uint job_ids[64];
    amd_expert_tile(a, w, params.words, codes, scales, job_ids, false);
}

// Every read of a step before its arithmetic, and scales shared within quads.
MN_ENTRY void amd_expert_quads(__global uint *a, __global const uint *w, mn_parameters params) {
    __local uint codes[2][1152];
    __local float scales[2][128];
    __local uint job_ids[64];
    amd_expert_tile(a, w, params.words, codes, scales, job_ids, true);
}
#undef MANY_JOBS
#undef MANY_COLS
#undef MANY_PITCH
#undef MANY_BIAS
#endif
