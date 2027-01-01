#if defined(MN_INTEL_XMX) && !defined(MN_INTEL_DPAS8)
// Attention of one row at a time. All heads of a row use the same keys, so
// 16 heads run in the 16 lanes and a key is read once for them. Every sum
// keeps the order of attn_score and attn_value, results are bit-identical.
#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable
#define MN_KEYS 2u

// The reduction of mn_sum over 32 lanes that each hold 16 sums.
static inline __attribute__((always_inline)) float mn_tree(__private const float *x) {
    float y[16];
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) y[i] = x[i * 2u] + x[i * 2u + 1u];
    #pragma unroll
    for (uint n = 8u; n > 0u; n >>= 1u)
        #pragma unroll
        for (uint i = 0; i < n; ++i) y[i] = y[i * 2u] + y[i * 2u + 1u];
    return y[0];
}

// 16 heads by 256 keys of one row: eight subgroups with 32 keys each.
__attribute__((reqd_work_group_size(128,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(16)))
void intel_score(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    __local float q[4096];
    const uint lane = (uint)get_sub_group_local_id(), sub = (uint)get_sub_group_id();
    const uint top = p[19], sets = p[14] / 16u, spans = (min(p[16] + p[17], top) + 255u) / 256u;
    const uint gid = (uint)get_group_id(0), unit = gid / spans, span = gid % spans;
    const uint row = unit / sets, head = unit * 16u + lane;
    const uint held = p[16] + row + 1u, count = min(held, top), first = span * 256u;
    if (first >= count) return;
    // Transpose the queries: 32 elements per subgroup.
    for (uint i = sub * 32u; i < sub * 32u + 32u; ++i)
        intel_sub_group_block_write_ui(((__local uint *)q) + i * 16u, a[p[0] + head * 256u + i]);
    barrier(CLK_LOCAL_MEM_FENCE);
    const bool picked = held > top;
    for (uint c = first + sub * 32u; c < min(first + sub * 32u + 32u, count); c += MN_KEYS) {
        __global const ushort *key[MN_KEYS];
        #pragma unroll
        for (uint n = 0; n < MN_KEYS; ++n) {
            const uint col = min(c + n, count - 1u);
            key[n] = (__global const ushort *)(a + p[6]) + (picked ? a[p[10] + row * top + col] : col) * 256u;
        }
        float acc[MN_KEYS][32];
        #pragma unroll
        for (uint n = 0; n < MN_KEYS; ++n)
            #pragma unroll
            for (uint i = 0; i < 32u; ++i) acc[n][i] = 0.0f;
        for (uint t = 0; t < 8u; ++t) {
            float k[MN_KEYS][2];
            #pragma unroll
            for (uint n = 0; n < MN_KEYS; ++n) {
                const ushort2 half2 = intel_sub_group_block_read_us2(key[n] + t * 32u);
                k[n][0] = convert_float(as_half(half2.s0));
                k[n][1] = convert_float(as_half(half2.s1));
            }
            #pragma unroll
            for (uint i = 0; i < 32u; ++i) {
                const float x = as_float(intel_sub_group_block_read_ui(((__local const uint *)q) + (t * 32u + i) * 16u));
                #pragma unroll
                for (uint n = 0; n < MN_KEYS; ++n) acc[n][i] = fma(x, sub_group_broadcast(k[n][i / 16u], i % 16u), acc[n][i]);
            }
        }
        #pragma unroll
        for (uint n = 0; n < MN_KEYS; ++n) {
            const float s = mn_tree(acc[n]) * 0.0625f;
            if (c + n < count) a[p[11] + head * top + c + n] = as_uint(s);
        }
    }
}

// 16 elements of 16 heads per subgroup, over all keys. Chains of 64 keys are
// added in order, as attn_gather does.
__attribute__((reqd_work_group_size(256,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(16)))
void intel_value(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    const uint sub = (uint)get_sub_group_id(), top = p[19], sets = p[14] / 16u;
    const uint unit = (uint)get_group_id(0), row = unit / sets;
    const uint held = p[16] + row + 1u, count = min(held, top);
    const bool picked = held > top;
    __global const uint *score = a + p[11] + unit * 16u * top, *pick = a + p[10] + row * top;
    __global const ushort *values = (__global const ushort *)(a + p[7]) + sub * 16u;
    float sum[16];
    #pragma unroll
    for (uint h = 0; h < 16u; ++h) sum[h] = 0.0f;
    // p[20] chains: a short row still adds the zeros of its absent ones.
    for (uint c = 0; c < p[20] * 64u; c += 64u) {
        float acc[16];
        #pragma unroll
        for (uint h = 0; h < 16u; ++h) acc[h] = 0.0f;
        for (uint i = c; i < min(c + 64u, count); i += 16u) {
            uint s[16], id[1];
            #pragma unroll
            for (uint h = 0; h < 16u; ++h) s[h] = intel_sub_group_block_read_ui(score + h * top + i);
            id[0] = picked ? intel_sub_group_block_read_ui(pick + i) : i + (uint)get_sub_group_local_id();
            #pragma unroll
            for (uint n = 0; n < 16u; ++n) {
                if (i + n < count) {
                    const float v = convert_float(as_half(intel_sub_group_block_read_us(values + sub_group_broadcast(id[0], n) * 256u)));
                    #pragma unroll
                    for (uint h = 0; h < 16u; ++h) acc[h] = fma(as_float(sub_group_broadcast(s[h], n)), v, acc[h]);
                }
            }
        }
        #pragma unroll
        for (uint h = 0; h < 16u; ++h) sum[h] += acc[h];
    }
    #pragma unroll
    for (uint h = 0; h < 16u; ++h) intel_sub_group_block_write_ui(a + p[13] + (unit * 16u + h) * 256u + sub * 16u, as_uint(sum[h]));
}
#endif
