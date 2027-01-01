// Optional suffix of the Rust-generated Metal library. The host sets the
// native family only while compiling the matrix pipeline. No other kernel
// depends on Metal 4. The shared matrix_group kernel records at most 8 jobs.
#ifdef MOENET_APPLE_MATRIX
#if MOENET_APPLE_MATRIX == 10
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if MOENET_MPP_ROWS != 8 && MOENET_MPP_ROWS != 16
#error Unsupported Apple matrix tile
#endif
#else
#include <metal_simdgroup_matrix>
#endif

// MXFP4 holds the first 16 values in low nibbles and the next 16 in
// high nibbles. Use the very same unaligned read and nibble expansion
// functions as quant_project. Q8_0 stores 32 contiguous signed bytes.
inline uint mn_apple_word(MN_CONTEXT, uint base, uint part) {
    if (p[7] == 39u) {
        uint bytes = proj_word(a, w, p, s, tid, gid, dim, base + 1u + 4u * (part & 3u));
        return proj_mx(a, w, p, s, tid, gid, dim, bytes >> (part & 4u));
    }
    return proj_word(a, w, p, s, tid, gid, dim, base + 2u + 4u * part);
}

inline float mn_apple_scale(MN_CONTEXT, uint base) {
    uint bits = proj_word(a, w, p, s, tid, gid, dim, base);
    if (p[7] != 39u) return mn_scale(p[7], bits & 65535u);
    uint e = bits & 255u;
    return as_type<float>(e < 2u ? (2097152u << e) : ((e - 1u) << 23u));
}

// One threadgroup per 8 x 64 output tile. Every thread participates in
// every matrix op, even for a short row group or a partial column tile.
// Duplicate a legal input for padding and predicate only the final stores.
kernel void matrix_project(device uint *a [[buffer(0)]],
                           device const uint *w [[buffer(1)]],
                           constant const uint *p [[buffer(2)]],
                           uint3 grid [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    uint gid = grid.x;
    uint tid = sg * 32u + lane;
    uint n = p[5], blocks = p[4] / 32u;
    uint tiles = (n + 63u) / 64u;
    uint batch = gid / tiles, first = (gid % tiles) * 64u;
    uint record = p[14] + 10u * batch;
    uint count = p[8] == 0u ? min(8u, p[13] - batch * 8u) : a[record + 1u];
    if (count == 0u) return;
    uint expert = p[8] == 0u ? 0u : a[record];
    if (expert < p[10] || expert >= p[11]) return;
    uint weight_row = (expert - p[10]) * n;
    uint bytes = p[7] == 39u ? 17u : 34u;

    threadgroup uint slot[8], row[8];
    threadgroup float scale[8];
    if (tid < 8u) {
        uint i = tid < count ? tid : 0u;
        uint job = p[8] == 0u ? 8u * batch + i : a[record + 2u + i];
        slot[tid] = job;
        row[tid] = (p[8] == 1u ? job / 10u : job) * blocks;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if MOENET_APPLE_MATRIX == 10
    // M5. A single SIMD group executes an INT8 Metal Performance Primitives
    // multiplication. Threadgroup tensors handle arbitrary routed gathers
    // and keep the signed integer destination independent of private
    // cooperative-tensor layouts and padded elements on different systems.
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(MOENET_MPP_ROWS, 64, 32, false, true, false);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    threadgroup uint xbits[MOENET_MPP_ROWS * 8], wbits[64 * 8];
    threadgroup int dots[MOENET_MPP_ROWS * 64];
    using Codes = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>;
    using Sums = tensor<threadgroup int, dextents<int, 2>, tensor_inline>;
    Codes x((threadgroup int8_t *)xbits, dextents<int, 2>{32, MOENET_MPP_ROWS}, array<int, 2>{1, 32});
    Codes weights((threadgroup int8_t *)wbits, dextents<int, 2>{32, 64}, array<int, 2>{1, 32});
    Sums out(dots, dextents<int, 2>{64, MOENET_MPP_ROWS}, array<int, 2>{1, 64});
    float acc[2][8] = {};
    // Keep block scales beside the packed weights across the tensor op.
    threadgroup float factors[64];
    for (uint b = 0; b < blocks; ++b) {
        if (lane < 8u) scale[lane] = as_type<float>(a[p[3] + row[lane] + b]);
        #pragma unroll
        for (uint i = 0; i < 2u; ++i) {
            uint word = lane + 32u * i;
            uint codes = a[p[2] + 8u * (row[word / 8u] + b) + word % 8u];
            xbits[word] = codes;
#if MOENET_MPP_ROWS == 16
            // Some MPP compilers require a height of 16. Pad inside
            // the tile only. No extra rows enter the arena or reduction.
            xbits[64u + word] = codes;
#endif
            uint col = min(first + word, n - 1u);
            uint base = ((weight_row + col) * blocks + b) * bytes;
            factors[word] = mn_apple_scale(a, w, p, scale, tid, gid, 32u, base);
            #pragma unroll
            for (uint j = 0; j < 8u; ++j)
                wbits[8u * word + j] = mn_apple_word(a, w, p, scale, tid, gid, 32u, base, j);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op.run(x, weights, out);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 2u; ++i) {
            #pragma unroll
            for (uint r = 0; r < 8u; ++r) {
                float value = float(dots[r * 64u + i * 32u + lane]);
                acc[i][r] = fma(value, factors[i * 32u + lane] * scale[r], acc[i][r]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2u; ++i) {
        uint col = first + lane + 32u * i;
        if (col < n) {
            for (uint r = 0; r < count; ++r) {
                float y = acc[i][r];
                a[p[1] + slot[r] * p[6] + col] = as_type<uint>(p[12] != 0u ? mn_act(y) : y);
            }
        }
    }
#else
    // M4. Four SIMD groups share a single activation tile. Each group
    // issues two 8x8 matrix products per K slice. Integer inputs fit in
    // binary32, and any partial dot is bounded by 32 * 128 * 127 < 2^19.
    // Reset both matrices before applying the next pair of block scales.
    threadgroup float x[8 * 32], weights[32 * 64], dots[8 * 64];
    uint local_col = tid % 64u, side = tid / 64u;
    uint col = first + local_col;
    uint block_row = (weight_row + min(col, n - 1u)) * blocks;
    float acc[4] = {};
    for (uint b = 0; b < blocks; ++b) {
        uint base = (block_row + b) * bytes;
        float d = mn_apple_scale(a, w, p, scale, tid, gid, 128u, base);
        if (tid < 8u) scale[tid] = as_type<float>(a[p[3] + row[tid] + b]);
        if (tid < 64u) {
            uint word = a[p[2] + 8u * (row[tid / 8u] + b) + tid % 8u];
            float4 v = float4(as_type<char4>(word));
            for (uint j = 0; j < 4u; ++j) x[4u * tid + j] = v[j];
        }
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            uint part = 4u * side + i;
            uint word = mn_apple_word(a, w, p, scale, tid, gid, 128u, base, part);
            float4 v = float4(as_type<char4>(word));
            for (uint j = 0; j < 4u; ++j) weights[(4u * part + j) * 64u + local_col] = v[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 lo(0.0f), hi(0.0f);
        #pragma unroll
        for (uint k = 0; k < 32u; k += 8u) {
            simdgroup_float8x8 lhs, rhs0, rhs1;
            simdgroup_load(lhs, x + k, 32u);
            simdgroup_load(rhs0, weights + k * 64u + sg * 16u, 64u);
            simdgroup_load(rhs1, weights + k * 64u + sg * 16u + 8u, 64u);
            simdgroup_multiply_accumulate(lo, lhs, rhs0, lo);
            simdgroup_multiply_accumulate(hi, lhs, rhs1, hi);
        }
        simdgroup_store(lo, dots + sg * 16u, 64u);
        simdgroup_store(hi, dots + sg * 16u + 8u, 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            uint r = side + 2u * i;
            acc[i] = fma(dots[r * 64u + local_col], d * scale[r], acc[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col < n) {
        for (uint i = 0; i < 4u; ++i) {
            uint r = side + 2u * i;
            if (r < count)
                a[p[1] + slot[r] * p[6] + col] = as_type<uint>(p[12] != 0u ? mn_act(acc[i]) : acc[i]);
        }
    }
#endif
}
#endif
