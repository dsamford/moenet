// Single-buffer GGUF pairs. All input and output widths are multiples of 128.
// One record contains expert, valid count and four original output slots.
#include <metal_stdlib>
using namespace metal;

// Decode binary16 via integers so tiny half values survive the conversion.
inline float widen_half(uint bits) {
    uint magnitude = bits & 32767u;
    uint sign = (bits & 32768u) << 16;
    uint ieee = magnitude < 1024u ? as_type<uint>(float(magnitude) * 5.9604644775390625e-8f)
              : magnitude >= 31744u ? 0x7f800000u | ((magnitude & 1023u) << 13)
              : (magnitude << 13) + (112u << 23);
    return as_type<float>(sign | ieee);
}

// Match the CUDA 13.2 small-argument expansion used by the PTX reference.
// For larger arguments Metal has no promise of matching CUDA's approximate
// exp2 / reciprocal bits. Compare every result externally before qualification.
inline float activate(float value) {
    float x = max(value, 0.0f) * 0.0625f;
    float z;
    if (x < 0.6f) {
        float b = x*x;
        float p = fma(b, as_type<float>(0x3c80f082u), as_type<float>(0xbd563caeu));
        p = fma(p, b, as_type<float>(0x3e085941u));
        p = fma(p, b, as_type<float>(0xbeaaa9edu));
        z = fma(p*b, x, x);
    } else if (x >= as_type<float>(0x41102cb4u)) {
        z = 1.0f;
    } else {
        float y = precise::exp2(x * as_type<float>(0x4038aa3bu));
        z = fma(1.0f / (y + 1.0f), -2.0f, 1.0f);
    }
    z *= 16.0f;
    return z*z;
}

inline void put(device float *out, uint at, float sum, bool up, device atomic_uint *bad) {
    if (!isfinite(sum)) {
        atomic_store_explicit(bad, 1u, memory_order_relaxed);
        sum = 0.0f;
    }
    out[at] = up ? activate(sum) : sum;
}

// One SIMD group packs each contiguous block. Only the distinct source rows
// are quantized before the up projection, regardless of routing fan-out.
kernel void pack_rows(device const float *x [[buffer(0)]],
                      device char *codes [[buffer(1)]],
                      device float *steps [[buffer(2)]],
                      uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float value = x[i];
    float step = simd_max(fabs(value)) / 127.0f;
    if (step < 1.17549435e-38f) step = 0.0f;
    float inv = step == 0.0f ? 0.0f : 1.0f / step;
    codes[i] = char(rint(value * inv));
    if (lane == 0) steps[i/32] = step;
}

inline float4 mx_digit(uint4 digits) {
    uint4 m = digits & 7u;
    // Magnitudes are 0, 1, 2, 3, 4, 6, 8, 12.
    float4 v = float4(m + max(m, uint4(4u)) - 4u + 2u * (m >> 2u) * (m & (m >> 1u) & 1u));
    return select(v, -v, digits >= 8u);
}

// dims = (columns, outputs, fan-out, 1 for up / 0 for down).
// Each lane owns one output feature. Broadcast the activation block in
// four-byte chunks across 32 output features. Reuse each weight among R
// jobs. Original bytes remain in GGUF order with no alignment assumptions.
template<uint R, uint B>
inline void coded(uint4 dims, device const uchar *bank, device const uint *record,
                  device const char4 *codes, device const float *steps,
                  device float *out, device atomic_uint *bad, uint feature, uint lane) {
    uint blocks = dims.x / 32u;
    bool up = dims.w != 0u;
    ulong row = (2ul * record[0] + (up ? 0ul : 1ul)) * dims.y + feature;
    device const uchar *w = bank + row * blocks * B;
    uint in[R];
    float acc[R];
    for (uint r = 0; r < R; ++r) {
        in[r] = (up ? record[r+2]/dims.z : record[r+2]) * blocks;
        acc[r] = 0.0f;
    }
    for (uint b = 0; b < blocks; ++b, w += B) {
        float4 weights[8];
        float factor;
        if (B == 17) {
            uint exponent = w[0];
            // Family 9/10 may flush binary32 subnormals. Flag the block
            // rather than silently accept a zero scale for nonzero codes.
            if (exponent < 2u) atomic_store_explicit(bad, 2u, memory_order_relaxed);
            factor = as_type<float>((max(exponent, 2u) - 1u) << 23);
            for (uint j = 0; j < 4; ++j) {
                uint at = 1 + 4*j;
                uint4 digits(w[at], w[at+1], w[at+2], w[at+3]);
                weights[j] = mx_digit(digits & 15u);
                weights[j+4] = mx_digit(digits >> 4u);
            }
        } else {
            factor = widen_half(uint(w[0]) | (uint(w[1]) << 8));
            for (uint j = 0; j < 8; ++j) {
                uint at = 2 + 4*j;
                weights[j] = float4(as_type<char4>(uchar4(w[at], w[at+1], w[at+2], w[at+3])));
            }
        }
        uint source = in[(lane / 8) % R] + b;
        float4 mine = float4(codes[8*source + (lane & 7u)]);
        for (uint r = 0; r < R; ++r) {
            float block_dot = 0.0f;
            // All integer products and partial sums fit in 19 magnitude bits.
            for (uint j = 0; j < 8; ++j)
                block_dot += dot(weights[j], simd_broadcast(mine, ushort(8*r + j)));
            float d = factor * steps[in[r] + b];
            acc[r] = fma(block_dot, d, acc[r]);
        }
    }
    for (uint r = 0; r < R; ++r) {
        if (r < record[1]) put(out, record[r+2]*dims.y + feature, acc[r], up, bad);
    }
}

#define CODED(NAME, R, B) \
kernel void NAME(constant uint4 &dims [[buffer(0)]], device const uchar *bank [[buffer(1)]], \
                 device const uint *jobs [[buffer(2)]], device const char4 *codes [[buffer(3)]], \
                 device const float *steps [[buffer(4)]], device float *out [[buffer(5)]], \
                 device atomic_uint *bad [[buffer(6)]], uint2 gid [[thread_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    coded<R, B>(dims, bank, jobs + 6*gid.y, codes, steps, out, bad, gid.x, lane); \
}
CODED(mx_1, 1, 17)
CODED(mx_2, 2, 17)
CODED(mx_4, 4, 17)
CODED(q8_1, 1, 34)
CODED(q8_2, 2, 34)
CODED(q8_4, 4, 34)

// One SIMD group per output. Widen the half weight once and share across
// jobs. Each lane accumulates its strided FP32 FMA chain in column order.
template<uint R>
inline void floating(uint4 dims, device const ushort *bank, device const uint *record,
                     device const float *x, device float *out, device atomic_uint *bad,
                     uint feature, uint lane) {
    bool up = dims.w != 0u;
    ulong row = (2ul * record[0] + (up ? 0ul : 1ul)) * dims.y + feature;
    device const ushort *w = bank + row * dims.x;
    uint in[R];
    float acc[R];
    for (uint r = 0; r < R; ++r) {
        in[r] = (up ? record[r+2]/dims.z : record[r+2]) * dims.x;
        acc[r] = 0.0f;
    }
    for (uint c = lane; c < dims.x; c += 32u) {
        float weight = widen_half(w[c]);
        for (uint r = 0; r < R; ++r) acc[r] = fma(weight, x[in[r]+c], acc[r]);
    }
    for (uint r = 0; r < R; ++r) {
        for (ushort offset = 1; offset < 32; offset <<= 1)
            acc[r] += simd_shuffle_xor(acc[r], offset);
        if (lane == 0 && r < record[1]) put(out, record[r+2]*dims.y + feature, acc[r], up, bad);
    }
}

#define FLOATING(NAME, R) \
kernel void NAME(constant uint4 &dims [[buffer(0)]], device const ushort *bank [[buffer(1)]], \
                 device const uint *jobs [[buffer(2)]], device const float *x [[buffer(3)]], \
                 device float *out [[buffer(5)]], device atomic_uint *bad [[buffer(6)]], \
                 uint2 gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    floating<R>(dims, bank, jobs + 6*gid.y, x, out, bad, gid.x/32u, lane); \
}
FLOATING(half_1, 1)
FLOATING(half_2, 2)
FLOATING(half_4, 4)
