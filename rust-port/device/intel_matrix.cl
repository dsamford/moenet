// Intel XMX. The minimum supported subgroup size fixes the DPAS operand ABI:
// four bytes of A per lane on Xe-HPG, two bytes on Xe-HPC and Xe2.
#ifdef MN_INTEL_XMX
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#ifdef MN_INTEL_DPAS8
#define MN_XMX_SIMD 8
typedef int8 mn_activation;
#else
#define MN_XMX_SIMD 16
typedef short8 mn_activation;
#endif

// Specialize the complete K loop once per live row class. Sparse experts
// with a single token do not redundantly load eight identical activations.
static inline __attribute__((always_inline))
float8 mn_tile(MN_CONTEXT, uint8 src, uint row, const uint m) {
    const uint lane = (uint)get_sub_group_local_id();
    const uint blocks = p[4] / 32u;
    __global const uchar *bank = (__global const uchar *)w;
    float8 acc = (float8)(0.0f);
    for (uint j = 0; j < blocks; ++j) {
        const uint off = row * blocks + j;
        float scale;
        int8 weights;
        if (p[7] == 39u) {
            __global const uchar *block = bank + off * 17u;
            const uint e = block[0];
            scale = as_float(e < 2u ? 0x00200000u << e : (e - 1u) << 23u);
            const uint4 codes = as_uint4(vload16(0, block + 1));
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                weights[i] = as_int(proj_mx(a,w,p,s,tid,gid,dim,codes[i]));
                weights[i+4u] = as_int(proj_mx(a,w,p,s,tid,gid,dim,codes[i] >> 4u));
            }
        } else {
            __global const uchar *block = bank + off * 34u;
            scale = mn_scale(p[7], (uint)as_ushort(vload2(0, block)));
            weights.lo = as_int4(vload16(0, block + 2));
            weights.hi = as_int4(vload16(1, block + 2));
        }

        mn_activation x;
        float8 steps;
        #pragma unroll
        for (uint r = 0; r < m; ++r) {
            const uint q = src[r] + j;
#ifdef MN_INTEL_DPAS8
            x[r] = as_int(a[p[2] + q * 8u + lane]);
#else
            const uint word = a[p[2] + q * 8u + (lane >> 1)];
            x[r] = as_short((ushort)(word >> ((lane & 1u) * 16u)));
#endif
            steps[r] = as_float(a[p[3] + q]);
        }
        // Dot starts at zero for each GGUF block. Its integer result is
        // exactly representable as binary32. Keep one ordered FMA per block.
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
    }
    return acc;
}

// Uniform branches select a single K32 operation for the whole subgroup.
// Tail lanes read a valid column but never store. Empty records exit early.
__attribute__((reqd_work_group_size(64,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(MN_XMX_SIMD)))
void matrix_project(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    const uint tid = MN_XMX_SIMD * (uint)get_sub_group_id() + (uint)get_sub_group_local_id();
    const uint gid = (uint)get_group_id(0), n = p[5], blocks = p[4] / 32u;
    const uint tiles = (n + 63u) / 64u;
    const uint batch = gid / tiles, col = (gid % tiles) * 64u + tid;
    const uint mode = p[8], record = p[14] + batch * 10u;
    const uint count = mode ? a[record + 1u] : min(8u, p[13] - batch * 8u);
    if (count == 0u) return;
    const uint expert = mode ? a[record] : 0u;
    if (expert < p[10] || expert >= p[11]) return;
    uint8 slots;
    #pragma unroll
    for (uint r = 0; r < 8u; ++r) {
        const uint slot = r < count ? r : 0u;
        slots[r] = mode ? a[record + 2u + slot] : batch * 8u + slot;
    }
    const uint8 src = (mode == 1u ? slots / 10u : slots) * blocks;
    const uint row = (expert - p[10]) * n + min(col, n - 1u);
    __local float scratch[1];
#define MN_TILE(m) mn_tile(a,w,p,scratch,tid,gid,64u,src,row,m)
    const float8 acc = count == 1u ? MN_TILE(1u) : count == 2u ? MN_TILE(2u) :
                       count <= 4u ? MN_TILE(4u) : MN_TILE(8u);
#undef MN_TILE
    if (col < n) {
        #pragma unroll
        for (uint r = 0; r < 8u; ++r) {
            if (r < count) {
                a[p[1] + slots[r] * p[6] + col] = as_uint(p[12] ? mn_act(acc[r]) : acc[r]);
            }
        }
    }
}
#endif
