
// Packed weights for SIMD16 matrix units (Xe-HPC, Xe2). A panel holds one
// K32 block of 16 outputs in the order the DPAS instruction reads: dword j
// of output l is word j * 16 + l. The scales follow. Codes and scales are
// those of the file, only their places change.
#if defined(MN_INTEL_XMX) && !defined(MN_INTEL_DPAS8)
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#define MN_PANEL_Q8 136u

// A group waits for one load after another, because each block's sum needs
// the previous one. Fetching some blocks ahead hides that latency. Only
// addresses inside the operands are fetched: a fetch outside a buffer
// stops the engine. LINE takes 16 words and Q8 takes 128.
#ifdef cl_intel_subgroup_buffer_prefetch
#pragma OPENCL EXTENSION cl_intel_subgroup_buffer_prefetch : enable
#define MN_FETCH_LINE(x) intel_sub_group_block_prefetch_ui((__global const uint *)(x))
#define MN_FETCH_Q8(x) intel_sub_group_block_prefetch_ui8(x)
#else
#define MN_FETCH_LINE(x)
#define MN_FETCH_Q8(x)
#endif
#ifndef MN_AHEAD
#define MN_AHEAD 2u
#endif

// One subgroup per panel. The source is a run of whole rows of panels.
__attribute__((reqd_work_group_size(32,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(16)))
void intel_pack_q8(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    const uint lane = (uint)get_sub_group_local_id(), blocks = p[1];
    const uint tile = (uint)get_group_id(0) * 2u + (uint)get_sub_group_id();
    __global const uchar *src = (__global const uchar *)(w + p[5]);
    src += (size_t)((tile / blocks * 16u + lane) * blocks + tile % blocks) * 34u;
    const size_t dst = (size_t)(p[2] + tile) * MN_PANEL_Q8;
    for (uint j = 0; j < 8u; ++j) a[dst + j * 16u + lane] = as_uint(vload4(0, src + 2u + j * 4u));
    ((__global ushort *)(a + dst + 128u))[lane] = as_ushort(vload2(0, src));
}

// One K32 block. Each integer sum is exact in binary32. One ordered FMA.
static inline __attribute__((always_inline))
float8 mn_block(short8 x, int8 weights, float8 steps, float scale, float8 acc, uint m) {
    if (m == 1u) {
        const int dots = intel_sub_group_i8_i8_matrix_mad_k32(x.s0, weights, 0);
        acc.s0 = fma(convert_float(dots), steps.s0 * scale, acc.s0);
    } else if (m == 2u) {
        const int2 dots = intel_sub_group_i8_i8_matrix_mad_k32(x.s01, weights, (int2)(0));
        acc.s01 = fma(convert_float2(dots), steps.s01 * scale, acc.s01);
    } else if (m == 4u) {
        const int4 dots = intel_sub_group_i8_i8_matrix_mad_k32(x.lo, weights, (int4)(0));
        acc.lo = fma(convert_float4(dots), steps.lo * scale, acc.lo);
    } else {
        const int8 dots = intel_sub_group_i8_i8_matrix_mad_k32(x, weights, (int8)(0));
        acc = fma(convert_float8(dots), steps * scale, acc);
    }
    return acc;
}

// `m * sets` rows by 32 outputs. The codes are read once for both panels
// and the weights once for all rows.
static inline __attribute__((always_inline))
void mn_dense(__global uint *a, __global const uint *w, __private const uint *p, const uint m, const uint sets) {
    const uint lane = (uint)get_sub_group_local_id(), blocks = p[4] / 32u, tiles = p[5] / 32u;
    const uint group = (uint)get_group_id(0) * 2u + (uint)get_sub_group_id();
    const uint first = group / tiles * 16u, tile = group % tiles;
    uint at[2][8];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i)
        #pragma unroll
        for (uint r = 0; r < 8u; ++r) at[i][r] = min(first + i * 8u + r, p[13] - 1u) * blocks;
    float8 acc[2][2];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) { acc[i][0] = (float8)(0.0f); acc[i][1] = (float8)(0.0f); }
    for (uint j = 0; j < blocks; ++j) {
        if (j + MN_AHEAD < blocks) {
            const uint far = j + MN_AHEAD;
            #pragma unroll
            for (uint t = 0; t < 2u; ++t) {
                __global const uint *panel = w + (size_t)((tile * 2u + t) * blocks + far) * MN_PANEL_Q8;
                MN_FETCH_Q8(panel);
                MN_FETCH_LINE(panel + 120u);
            }
            if (far % 2u == 0u) {
                #pragma unroll
                for (uint i = 0; i < sets; ++i)
                    #pragma unroll
                    for (uint r = 0; r < m; ++r) MN_FETCH_LINE(a + p[2] + (at[i][r] + far) * 8u);
            }
        }
        short8 x[2] = {(short8)(0), (short8)(0)};
        float8 steps[2] = {(float8)(0.0f), (float8)(0.0f)};
        #pragma unroll
        for (uint i = 0; i < sets; ++i) {
            #pragma unroll
            for (uint r = 0; r < m; ++r) {
                const uint q = at[i][r] + j;
                x[i][r] = as_short(intel_sub_group_block_read_us((__global const ushort *)(a + p[2] + q * 8u)));
                steps[i][r] = as_float(a[p[3] + q]);
            }
        }
        #pragma unroll
        for (uint t = 0; t < 2u; ++t) {
            __global const uint *panel = w + (size_t)((tile * 2u + t) * blocks + j) * MN_PANEL_Q8;
            const int8 weights = as_int8(intel_sub_group_block_read8(panel));
            const float scale = mn_scale(p[7], (uint)intel_sub_group_block_read_us((__global const ushort *)(panel + 128u)));
            #pragma unroll
            for (uint i = 0; i < sets; ++i) acc[i][t] = mn_block(x[i], weights, steps[i], scale, acc[i][t], m);
        }
    }
    #pragma unroll
    for (uint i = 0; i < sets; ++i)
        #pragma unroll
        for (uint t = 0; t < 2u; ++t)
            #pragma unroll
            for (uint r = 0; r < m; ++r) {
                const uint row = first + i * 8u + r;
                if (row < p[13]) a[p[1] + row * p[6] + (tile * 2u + t) * 16u + lane] = as_uint(p[12] ? mn_act(acc[i][t][r]) : acc[i][t][r]);
            }
}

// Two subgroups of 32 outputs. Absent rows of a short tile read the last
// live row and are never stored.
__attribute__((reqd_work_group_size(32,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(16)))
void intel_dense(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    const uint left = p[13] - (uint)get_group_id(0) / (p[5] / 64u) * 16u;
    if (left > 8u) mn_dense(a, w, p, 8u, 2u);
    else if (left > 4u) mn_dense(a, w, p, 8u, 1u);
    else if (left > 2u) mn_dense(a, w, p, 4u, 1u);
    else if (left == 2u) mn_dense(a, w, p, 2u, 1u);
    else mn_dense(a, w, p, 1u, 1u);
}

// MXFP4 panels: 4 dwords of nibble pairs for 16 outputs, then 16 exponents.
#define MN_PANEL_MX 68u

__attribute__((reqd_work_group_size(32,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(16)))
void intel_pack_mx(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    const uint lane = (uint)get_sub_group_local_id(), blocks = p[1];
    const uint tile = (uint)get_group_id(0) * 2u + (uint)get_sub_group_id();
    __global const uchar *src = (__global const uchar *)(w + p[5]);
    src += (size_t)((tile / blocks * 16u + lane) * blocks + tile % blocks) * 17u;
    const size_t dst = (size_t)(p[2] + tile) * MN_PANEL_MX;
    for (uint j = 0; j < 4u; ++j) a[dst + j * 16u + lane] = as_uint(vload4(0, src + 1u + j * 4u));
    ((__global uchar *)(a + dst + 64u))[lane] = src[0];
}

// `m * sets` jobs of one expert by 16 outputs. Codes are read and widened
// once for all jobs. Every absent job repeats the first.
static inline __attribute__((always_inline))
void mn_expert(__global uint *a, __global const uint *w, __private const uint *p, const uint record, const uint live, const uint m, const uint sets) {
    const uint lane = (uint)get_sub_group_local_id(), blocks = p[4] / 32u;
    const uint tile = (uint)get_group_id(0) % (p[5] / 32u) * 2u + (uint)get_sub_group_id();
    const uint first = (a[record] - p[10]) * p[5] / 16u + tile;
    uint slot[4][8], at[4][8];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i)
        #pragma unroll
        for (uint r = 0; r < 8u; ++r) {
            const uint n = i * 8u + r;
            slot[i][r] = a[n < live ? record + i * 10u + 2u + r : record + 2u];
            at[i][r] = (p[8] == 1u ? slot[i][r] / 10u : slot[i][r]) * blocks;
        }
    float8 acc[4] = {(float8)(0.0f), (float8)(0.0f), (float8)(0.0f), (float8)(0.0f)};
    for (uint j = 0; j < blocks; ++j) {
        __global const uint *panel = w + (size_t)(first * blocks + j) * MN_PANEL_MX;
        if (j + MN_AHEAD < blocks) {
            #pragma unroll
            for (uint t = 0; t < 5u; ++t) MN_FETCH_LINE(panel + MN_AHEAD * MN_PANEL_MX + min(t * 16u, MN_PANEL_MX - 16u));
            if (j % 2u == 0u) {
                #pragma unroll
                for (uint i = 0; i < sets; ++i)
                    #pragma unroll
                    for (uint r = 0; r < m; ++r) MN_FETCH_LINE(a + p[2] + (at[i][r] + j + MN_AHEAD) * 8u);
            }
        }
        const uint4 codes = intel_sub_group_block_read4(panel);
        const uint e = (uint)intel_sub_group_block_read_uc((__global const uchar *)(panel + 64u));
        const float scale = as_float(e < 2u ? 0x00200000u << (e & 1u) : (e - 1u) << 23u);
        int8 weights;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            weights[i] = as_int(proj_mx(a, w, p, (__local float *)0, 0u, 0u, 0u, codes[i]));
            weights[i + 4u] = as_int(proj_mx(a, w, p, (__local float *)0, 0u, 0u, 0u, codes[i] >> 4u));
        }
        #pragma unroll
        for (uint i = 0; i < sets; ++i) {
            short8 x = (short8)(0);
            float8 steps = (float8)(0.0f);
            #pragma unroll
            for (uint r = 0; r < m; ++r) {
                const uint q = at[i][r] + j;
                x[r] = as_short(intel_sub_group_block_read_us((__global const ushort *)(a + p[2] + q * 8u)));
                steps[r] = as_float(a[p[3] + q]);
            }
            acc[i] = mn_block(x, weights, steps, scale, acc[i], m);
        }
    }
    #pragma unroll
    for (uint i = 0; i < sets; ++i)
        #pragma unroll
        for (uint r = 0; r < m; ++r)
            if (i * 8u + r < live) a[p[1] + slot[i][r] * p[6] + tile * 16u + lane] = as_uint(p[12] ? mn_act(acc[i][r]) : acc[i][r]);
}

// Two subgroups of 16 outputs for one record. With compact records (p[17]
// is the table of first records, then of job counts, per expert) the first
// of every four records serves up to 32 jobs and the others return.
__attribute__((reqd_work_group_size(32,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(16)))
void intel_expert(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    const uint batch = (uint)get_group_id(0) / (p[5] / 32u), record = p[14] + batch * 10u;
    uint live = a[record + 1u];
    if (live == 0u) return;
    const uint expert = a[record];
    if (expert < p[10] || expert >= p[11]) return;
    if (p[17] != 0u) {
        const uint rank = batch - a[p[17] + expert];
        if (rank % 4u != 0u) return;
        live = min(32u, a[p[17] + 512u + expert] - rank * 8u);
    }
    if (live == 1u) mn_expert(a, w, p, record, live, 1u, 1u);
    else if (live == 2u) mn_expert(a, w, p, record, live, 2u, 1u);
    else if (live <= 4u) mn_expert(a, w, p, record, live, 4u, 1u);
    else if (live <= 8u) mn_expert(a, w, p, record, live, 8u, 1u);
    else if (live <= 16u) mn_expert(a, w, p, record, live, 8u, 2u);
    else mn_expert(a, w, p, record, live, 8u, 4u);
}

// 16 blocks of 32 floats per subgroup to codes and scales, as in
// pack_codes. Nothing leaves the subgroup.
__attribute__((reqd_work_group_size(32,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(16)))
void intel_pack_codes(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    const uint lane = (uint)get_sub_group_local_id();
    const uint first = ((uint)get_group_id(0) * 2u + (uint)get_sub_group_id()) * 16u;
    for (uint b = first; b < min(first + 16u, p[3]); ++b) {
        const float2 x = as_float2(intel_sub_group_block_read_ui2(a + p[0] + b * 32u));
        float m = fmax(fabs(x.s0), fabs(x.s1));
        #pragma unroll
        for (uint step = 1u; step < 16u; step <<= 1u) m = fmax(m, intel_sub_group_shuffle(m, lane ^ step));
        float scale = m / 127.0f;
        if (!(scale >= as_float(0x00800000u))) scale = 0.0f;
        uchar2 codes = (uchar2)(0);
        if (scale != 0.0f) {
            const float inverse = 1.0f / scale;
            codes = (uchar2)((uchar)mn_round8(x.s0 * inverse), (uchar)mn_round8(x.s1 * inverse));
        }
        intel_sub_group_block_write_uc2((__global uchar *)(a + p[1] + b * 8u), codes);
        if (lane == 0u) a[p[2] + b] = as_uint(scale);
    }
}

// Q8_0 matrices whose outputs fill no whole panels keep the file layout.
// Two blocks are 17 words: scale and codes of the even one are shifted by
// half a word, those of the odd one start at word 8.5 and 9.
static inline __attribute__((always_inline))
void mn_thin(__global uint *a, __global const uint *w, __private const uint *p, const uint m, const uint sets) {
    const uint lane = (uint)get_sub_group_local_id(), blocks = p[4] / 32u, tiles = (p[5] + 15u) / 16u;
    const uint group = (uint)get_group_id(0) * 2u + (uint)get_sub_group_id();
    const uint first = group / tiles * 16u, out = group % tiles * 16u + lane;
    if (first >= p[13]) return;
    uint at[2][8];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i)
        #pragma unroll
        for (uint r = 0; r < 8u; ++r) at[i][r] = min(first + i * 8u + r, p[13] - 1u) * blocks;
    float8 acc[2] = {(float8)(0.0f), (float8)(0.0f)};
    __global const uint *src = w + (size_t)min(out, p[5] - 1u) * (blocks / 2u * 17u);
    for (uint j = 0; j < blocks; j += 2u) {
        const uint8 u = vload8(0, src + j / 2u * 17u), v = vload8(0, src + j / 2u * 17u + 9u);
        const uint mid = src[j / 2u * 17u + 8u];
        int8 codes[2];
        codes[0] = as_int8((u >> 16u) | ((uint8)(u.s1234, u.s567, mid) << 16u));
        codes[1] = as_int8(v);
        const float scale[2] = {mn_scale(p[7], u.s0 & 65535u), mn_scale(p[7], mid >> 16u)};
        #pragma unroll
        for (uint b = 0; b < 2u; ++b)
            #pragma unroll
            for (uint i = 0; i < sets; ++i) {
                short8 x = (short8)(0);
                float8 steps = (float8)(0.0f);
                #pragma unroll
                for (uint r = 0; r < m; ++r) {
                    const uint q = at[i][r] + j + b;
                    x[r] = as_short(intel_sub_group_block_read_us((__global const ushort *)(a + p[2] + q * 8u)));
                    steps[r] = as_float(a[p[3] + q]);
                }
                acc[i] = mn_block(x, codes[b], steps, scale[b], acc[i], m);
            }
    }
    #pragma unroll
    for (uint i = 0; i < sets; ++i)
        #pragma unroll
        for (uint r = 0; r < m; ++r)
            if (first + i * 8u + r < p[13] && out < p[5])
                a[p[1] + (first + i * 8u + r) * p[6] + out] = as_uint(p[12] ? mn_act(acc[i][r]) : acc[i][r]);
}

__attribute__((reqd_work_group_size(32,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(16)))
void intel_narrow(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    if (p[13] > 8u) mn_thin(a, w, p, 8u, 2u);
    else if (p[13] > 4u) mn_thin(a, w, p, 8u, 1u);
    else if (p[13] > 2u) mn_thin(a, w, p, 4u, 1u);
    else mn_thin(a, w, p, p[13] > 1u ? 2u : 1u, 1u);
}

// One to four rows of a product with few outputs. A subgroup that walks a
// whole row of weights waits for memory at every block, about 20 us for
// 3,072 inputs however few outputs there are. Here eight subgroups take an
// eighth of the blocks each. Integer sums are exact in any order, so they
// and the scales meet in local memory, and one subgroup per row then adds
// them in the order of mn_dense. Results are bit-identical.
// Fewer rows compute the last one again, which costs no time here.
#define MN_PARTS 8u
#define MN_FEW_WORDS 4096u // per row: 128 blocks of 16 sums and scales

static inline __attribute__((always_inline))
void mn_few_block(__global const uint *a, __private const uint *p, __local uint *q, const uint j, const int8 weights, const float scale) {
    const uint blocks = p[4] / 32u;
    short4 x;
    float4 steps;
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        const uint at = min(r, p[13] - 1u) * blocks + j;
        x[r] = as_short(intel_sub_group_block_read_us((__global const ushort *)(a + p[2] + at * 8u)));
        steps[r] = as_float(a[p[3] + at]);
    }
    const float4 dots = convert_float4(intel_sub_group_i8_i8_matrix_mad_k32(x, weights, (int4)(0)));
    #pragma unroll
    for (uint r = 0; r < 4u; ++r)
        intel_sub_group_block_write_ui2(q + (r * blocks + j) * 32u, as_uint2((float2)(dots[r], steps[r] * scale)));
}

static inline __attribute__((always_inline))
void mn_few_sums(__global uint *a, __private const uint *p, __local const uint *q) {
    const uint r = (uint)get_sub_group_id(), blocks = p[4] / 32u;
    const uint out = (uint)get_group_id(0) * 16u + (uint)get_sub_group_local_id();
    if (r >= p[13]) return;
    float acc = 0.0f;
    for (uint j = 0; j < blocks; ++j) {
        const float2 v = as_float2(intel_sub_group_block_read_ui2(q + (r * blocks + j) * 32u));
        acc = fma(v.s0, v.s1, acc);
    }
    if (out < p[5]) a[p[1] + r * p[6] + out] = as_uint(p[12] ? mn_act(acc) : acc);
}

static inline __attribute__((always_inline))
void mn_few_dense(__global const uint *a, __global const uint *w, __private const uint *p, __local uint *q) {
    const uint part = (uint)get_sub_group_id(), blocks = p[4] / 32u, end = blocks * (part + 1u) / MN_PARTS;
    for (uint j = blocks * part / MN_PARTS; j < end; ++j) {
        __global const uint *panel = w + (size_t)((uint)get_group_id(0) * blocks + j) * MN_PANEL_Q8;
        if (j + MN_AHEAD < end) {
            MN_FETCH_Q8(panel + MN_AHEAD * MN_PANEL_Q8);
            MN_FETCH_LINE(panel + MN_AHEAD * MN_PANEL_Q8 + 120u);
        }
        const float scale = mn_scale(p[7], (uint)intel_sub_group_block_read_us((__global const ushort *)(panel + 128u)));
        mn_few_block(a, p, q, j, as_int8(intel_sub_group_block_read8(panel)), scale);
    }
}

// The file layout of mn_thin.
static inline __attribute__((always_inline))
void mn_few_thin(__global const uint *a, __global const uint *w, __private const uint *p, __local uint *q) {
    const uint part = (uint)get_sub_group_id(), pairs = p[4] / 64u;
    const uint out = (uint)get_group_id(0) * 16u + (uint)get_sub_group_local_id();
    __global const uint *src = w + (size_t)min(out, p[5] - 1u) * (pairs * 17u);
    for (uint i = pairs * part / MN_PARTS; i < pairs * (part + 1u) / MN_PARTS; ++i) {
        const uint8 u = vload8(0, src + i * 17u), v = vload8(0, src + i * 17u + 9u);
        const uint mid = src[i * 17u + 8u];
        mn_few_block(a, p, q, i * 2u, as_int8((u >> 16u) | ((uint8)(u.s1234, u.s567, mid) << 16u)), mn_scale(p[7], u.s0 & 65535u));
        mn_few_block(a, p, q, i * 2u + 1u, as_int8(v), mn_scale(p[7], mid >> 16u));
    }
}

__attribute__((reqd_work_group_size(128,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(16)))
void intel_dense_few(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    __local uint q[MN_FEW_WORDS * 4u];
    mn_few_dense(a, w, p, q);
    barrier(CLK_LOCAL_MEM_FENCE);
    mn_few_sums(a, p, q);
}

__attribute__((reqd_work_group_size(128,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(16)))
void intel_narrow_few(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    __local uint q[MN_FEW_WORDS * 4u];
    mn_few_thin(a, w, p, q);
    barrier(CLK_LOCAL_MEM_FENCE);
    mn_few_sums(a, p, q);
}
#endif
