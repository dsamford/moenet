// Products that share inputs within a simdgroup, for Apple GPUs of family 7 and later. SPDX-License-Identifier: MIT

// Every thread computes one output, as in the baseline. But the 32 threads load the inputs of a block together, 4 bytes each,
// and pass them on by broadcast, so nothing is loaded twice and nothing goes through threadgroup memory. Kernels with
// simdgroup_float8x8 took twice as long as the baseline on an M4, because the codes had to go through threadgroup memory.
// The sum of a block is an integer of at most 2^19, so binary32 is exact and all paths give the same bits.
// All threads of a simdgroup must exist: the number of outputs is a multiple of 64.

inline float4 as_floats(uint x) { return float4(as_type<char4>(x)); }

template <int R>
inline void product_simd_body(constant product_args &p, device const uint *code, device const ushort *scale, device const uint *in, device const float *d,
                              device float *y, uint2 gid, uint lane) {
    const uint o = gid.x, r0 = gid.y * R, tile = o / MNB_TILE, at = o % MNB_TILE, blocks = p.k / MNB_BLOCK;
    code += ulong(tile) * blocks * (MNB_TILE * 8) + at * 8;
    scale += ulong(tile) * blocks * MNB_TILE + at;
    const uint most = min(R, 4), word = lane % 8, row = lane / 8 % most;  // what this thread loads
    float sum[R];
    for (int r = 0; r < R; ++r) sum[r] = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        float4 w[8];
        for (uint j = 0; j < 8; ++j) w[j] = as_floats(code[b * (MNB_TILE * 8) + j]);
        const float f = half_to_float(scale[b * MNB_TILE]);
        for (uint first = 0; first < uint(R); first += 4) {
            const float4 mine = as_floats(in[ulong(b) * p.sb + ulong(r0 + first + row) * p.sr + word]);
            for (uint r = 0; r < most; ++r) {
                float s = 0.0f;
                for (uint j = 0; j < 8; ++j) s += dot(w[j], simd_broadcast(mine, ushort(r * 8 + j)));
                sum[first + r] = fma(s, f * d[ulong(b) * p.db + ulong(r0 + first + r) * p.dr], sum[first + r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) y[ulong(r0 + r) * p.stride + o] = sum[r];
}

#define PRODUCT_SIMD(name, R)                                                                                                                 \
    kernel void name(constant product_args &p [[buffer(0)]], device const uint *code [[buffer(1)]], device const ushort *scale [[buffer(2)]], \
                     device const uint *in [[buffer(3)]], device const float *d [[buffer(4)]], device float *y [[buffer(5)]], AT) {           \
        product_simd_body<R>(p, code, scale, in, d, y, gid, lane);                                                                            \
    }
PRODUCT_SIMD(product_simd_1, 1)
PRODUCT_SIMD(product_simd_2, 2)
PRODUCT_SIMD(product_simd_4, 4)
PRODUCT_SIMD(product_simd_8, 8)

// Pair gid.y multiplies expert ids[gid.y] with input row gid.y / share.
kernel void expert_simd(constant expert_args &p [[buffer(0)]], device const uchar *experts [[buffer(1)]], device const uint *ids [[buffer(2)]],
                        device const uint *in [[buffer(3)]], device const float *d [[buffer(4)]], device float *y [[buffer(5)]], AT) {
    const uint n = gid.x, i = gid.y, row = i / p.share, tile = n / MNB_TILE, at = n % MNB_TILE, blocks = p.k / MNB_BLOCK;
    device const uchar *blob = experts + ulong(ids[i]) * p.blob;
    device const uint *code = (device const uint *) blob + (ulong(tile) * blocks * (MNB_TILE * 4) + at * 4);
    device const uchar *exps = blob + p.codes + (ulong(tile) * blocks * MNB_TILE + at);
    float sum = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        const float4 mine = as_floats(in[ulong(b) * p.sb + ulong(row) * p.sr + lane % 8]);
        float s = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            const uint c = code[b * (MNB_TILE * 4) + j];
            s += dot(as_floats(widen(c & 0x0f0f0f0fu)), simd_broadcast(mine, ushort(j)));
            s += dot(as_floats(widen((c >> 4) & 0x0f0f0f0fu)), simd_broadcast(mine, ushort(4 + j)));
        }
        sum = fma(s, expert_scale(exps[b * MNB_TILE]) * d[ulong(b) * p.db + ulong(row) * p.dr], sum);
    }
    y[ulong(i) * p.n + n] = sum;
}
