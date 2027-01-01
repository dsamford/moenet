
// Packed weights for SIMD16 matrix units (Xe-HPC, Xe2). A panel holds one
// K32 block of 16 outputs in the order the DPAS instruction reads: dword j
// of output l is word j * 16 + l. The scales follow. Codes and scales are
// those of the file, only their places change.
#if defined(MN_INTEL_XMX) && !defined(MN_INTEL_DPAS8)
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#define MN_PANEL_Q8 136u

// A group waits for one load after another, because each block's sum needs
// the previous one. Fetching some blocks ahead hides that latency. Only
// addresses inside the operands are fetched.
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
            const float scale = mn_widen((uint)intel_sub_group_block_read_us((__global const ushort *)(panel + 128u)));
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
#endif
