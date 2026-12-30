// Products with simdgroup matrices, for Apple GPUs of family 7 and later. SPDX-License-Identifier: MIT

// One simdgroup computes M rows (8 or 16) by 64 outputs. The codes of one block become binary32 in threadgroup memory. The
// sum of a block is an integer of at most 2^19, so binary32 matrices compute it exactly; then it gets its two scales.
template <int M>
inline void product_simd_body(constant product_args &p, device const uint *code, device const ushort *scale, device const uint *in, device const float *d,
                              device float *y, threadgroup float *w, threadgroup float *a, threadgroup float *s, uint2 group, uint lane) {
    const uint r0 = group.y * M, tile = group.x, blocks = p.k / MNB_BLOCK;
    code += ulong(tile) * blocks * (MNB_TILE * 8);
    scale += ulong(tile) * blocks * MNB_TILE;
    float sum[M * MNB_TILE / 32];
    for (uint i = 0; i < M * MNB_TILE / 32; ++i) sum[i] = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        for (uint i = lane; i < MNB_TILE * 8; i += 32) {
            const float4 v = float4(as_type<char4>(code[b * (MNB_TILE * 8) + i]));
            for (uint j = 0; j < 4; ++j) w[i * 4 + j] = v[j];
        }
        for (uint i = lane; i < M * 8; i += 32) {
            const float4 v = float4(as_type<char4>(in[ulong(b) * p.sb + ulong(r0 + i / 8) * p.sr + i % 8]));
            for (uint j = 0; j < 4; ++j) a[i * 4 + j] = v[j];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint o = 0; o < MNB_TILE / 8; ++o) {
            simdgroup_float8x8 c[M / 8];
            for (uint k = 0; k < 4; ++k) {
                simdgroup_float8x8 wt;
                simdgroup_load(wt, w + (o * 8 * MNB_BLOCK + k * 8), MNB_BLOCK, ulong2(0, 0), true);
                for (uint t = 0; t < M / 8; ++t) {
                    simdgroup_float8x8 at;
                    simdgroup_load(at, a + (t * 8 * MNB_BLOCK + k * 8), MNB_BLOCK);
                    if (k == 0) simdgroup_multiply(c[t], at, wt);
                    else simdgroup_multiply_accumulate(c[t], at, wt, c[t]);
                }
            }
            for (uint t = 0; t < M / 8; ++t) simdgroup_store(c[t], s + (t * 8 * MNB_TILE + o * 8), MNB_TILE);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < M * MNB_TILE; i += 32) {
            const uint r = i / MNB_TILE, n = i % MNB_TILE;
            sum[i / 32] = fma(s[i], half_to_float(scale[b * MNB_TILE + n]) * d[ulong(b) * p.db + ulong(r0 + r) * p.dr], sum[i / 32]);
        }
    }
    for (uint i = lane; i < M * MNB_TILE; i += 32) y[ulong(r0 + i / MNB_TILE) * p.stride + tile * MNB_TILE + i % MNB_TILE] = sum[i / 32];
}

#define PRODUCT_SIMD(name, M)                                                                                                                 \
    kernel void name(constant product_args &p [[buffer(0)]], device const uint *code [[buffer(1)]], device const ushort *scale [[buffer(2)]], \
                     device const uint *in [[buffer(3)]], device const float *d [[buffer(4)]], device float *y [[buffer(5)]], AT) {           \
        GROUP_ARRAY(float, w, MNB_TILE * MNB_BLOCK);                                                                                          \
        GROUP_ARRAY(float, a, M * MNB_BLOCK);                                                                                                 \
        GROUP_ARRAY(float, s, M * MNB_TILE);                                                                                                  \
        product_simd_body<M>(p, code, scale, in, d, y, w, a, s, group, lane);                                                                 \
    }
PRODUCT_SIMD(product_simd_8, 8)
PRODUCT_SIMD(product_simd_16, 16)
