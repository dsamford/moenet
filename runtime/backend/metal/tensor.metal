// Products with Metal 4 tensor operations. On GPUs of family 10 (M5) and later they run on the matrix units of the GPU cores.
// One operation covers exactly one quantization block, so every block's int32 sums get their own scales. The structure
// follows the 8-bit products of Apple's MLX (MIT), see THIRD_PARTY_NOTICES.md. SPDX-License-Identifier: MIT
#ifndef MNB_EMULATE
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

typedef tensor<device char, dextents<int, 2>, tensor_inline> code_matrix;

// One simdgroup computes M rows by 64 outputs.
template <int M>
inline void product_tensor_body(constant product_args &p, device uint *code, device const ushort *scale, device uint *in, device const float *d,
                                device float *y, uint2 group) {
    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(M, MNB_TILE, MNB_BLOCK, false, true, false);
    mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
    const uint r0 = group.y * M, tile = group.x, blocks = p.k / MNB_BLOCK;
    code += ulong(tile) * blocks * (MNB_TILE * 8);
    scale += ulong(tile) * blocks * MNB_TILE;
    auto s = multiply.template get_destination_cooperative_tensor<code_matrix, code_matrix, int>();
    float sum[M * MNB_TILE / 32];
    for (uint i = 0; i < M * MNB_TILE / 32; ++i) sum[i] = 0.0f;
    // More elements than this per thread would not fit; the test at opening then finds missing outputs.
    const int held = int(min(uint(s.get_capacity()), uint(M * MNB_TILE / 32)));
    for (uint b = 0; b < blocks; ++b) {
        for (int i = 0; i < held; ++i) s[i] = 0;
        code_matrix a((device char *) (in + (ulong(b) * p.sb + ulong(r0) * p.sr)), dextents<int, 2>(MNB_BLOCK, M), array<int, 2>{1, int(p.sr * 4)});
        code_matrix w((device char *) (code + b * (MNB_TILE * 8)), dextents<int, 2>(MNB_BLOCK, MNB_TILE), array<int, 2>{1, MNB_BLOCK});
        multiply.run(a, w, s);
        for (int i = 0; i < held; ++i) {
            if (!s.is_valid_element(i)) continue;
            auto at = s.get_multidimensional_index(i);  // [0] the output, [1] the row
            sum[i] = fma(float(s[i]), half_to_float(scale[b * MNB_TILE + uint(at[0])]) * d[ulong(b) * p.db + ulong(r0 + uint(at[1])) * p.dr], sum[i]);
        }
    }
    for (int i = 0; i < held; ++i) {
        if (!s.is_valid_element(i)) continue;
        auto at = s.get_multidimensional_index(i);
        y[ulong(r0 + uint(at[1])) * p.stride + tile * MNB_TILE + uint(at[0])] = sum[i];
    }
}

#define PRODUCT_TENSOR(name, M)                                                                                                         \
    kernel void name(constant product_args &p [[buffer(0)]], device uint *code [[buffer(1)]], device const ushort *scale [[buffer(2)]], \
                     device uint *in [[buffer(3)]], device const float *d [[buffer(4)]], device float *y [[buffer(5)]], AT) {           \
        product_tensor_body<M>(p, code, scale, in, d, y, group);                                                                        \
    }
// Only 16 rows are proven on an M5 so far, so the host can leave the smaller shapes out.
#if MNB_FEWEST_ROWS <= 4
PRODUCT_TENSOR(product_tensor_4, 4)
#endif
#if MNB_FEWEST_ROWS <= 8
PRODUCT_TENSOR(product_tensor_8, 8)
#endif
PRODUCT_TENSOR(product_tensor_16, 16)
