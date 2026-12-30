// Helpers of all kernels. The shaders are also compiled as C++ for tests, see emulate/. SPDX-License-Identifier: MIT
// engine_metal.mm puts <metal_stdlib> and params.h in front.
#ifndef MNB_EMULATE
// `static thread_local` in the emulation, where one system thread runs a whole threadgroup.
#define GROUP_ARRAY(type, name, size) threadgroup type name[size]
#endif

#define AT uint2 gid [[thread_position_in_grid]], uint2 group [[threadgroup_position_in_grid]], \
           uint lid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

// binary16 bits to binary32: exact, subnormals included.
inline float half_to_float(uint h) {
    const uint m = h & 0x7fffu, s = (h & 0x8000u) << 16;
    const float normal = as_type<float>((m << 13) + (112u << 23));
    const float small = float(int(m)) * 5.9604644775390625e-8f;  // 2^-24
    const float special = as_type<float>((m << 13) | 0x7f800000u);
    const float v = m >= 0x7c00u ? special : m >= 0x400u ? normal : small;
    return as_type<float>(as_type<uint>(v) | s);
}

// binary32 to binary16 bits, round half to even, subnormals and overflow included.
inline uint float_to_half(float f) {
    const uint u = as_type<uint>(f), s = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return s | (a > 0x7f800000u ? 0x7e00u : 0x7c00u);
    if (a >= 0x477ff000u) return s | 0x7c00u;
    if (a >= 0x38800000u) {
        const uint v = a - (112u << 23), q = v >> 13, rest = v & 0x1fffu;
        return s | (q + ((rest > 0x1000u || (rest == 0x1000u && (q & 1u))) ? 1u : 0u));
    }
    if (a < 0x33000000u) return s;  // below half of the smallest subnormal
    const uint shift = 126u - (a >> 23), m = (a & 0x7fffffu) | 0x800000u;
    const uint q = m >> shift, rest = m & ((1u << shift) - 1u), mid = 1u << (shift - 1u);
    return s | (q + ((rest > mid || (rest == mid && (q & 1u))) ? 1u : 0u));
}

// 2^(e-128). e < 2 is subnormal: Apple GPUs before family 11 may read that as zero.
inline float expert_scale(uint e) { return as_type<float>(e >= 2u ? (e - 1u) << 23 : 0x200000u << e); }

// Four MXFP4 codes, one in the low half of each byte, to four int8 values.
// Magnitudes 0,1,2,3,4,6,8,12: m for m < 4, else 4 + low + (low == 3 ? 2 : 0) + low.
inline uint widen(uint x) {
    const uint low = x & 0x03030303u, big = (x >> 2) & 0x01010101u, neg = (x >> 3) & 0x01010101u;
    const uint both = low & (low >> 1) & 0x01010101u;
    const uint mag = low + ((big * 0xffu) & (0x04040404u + low + (both << 1)));
    const uint minus = (0x80808080u - mag) ^ 0x80808080u;
    const uint mask = neg * 0xffu;
    return (mag & ~mask) | (minus & mask);
}

inline int signed_byte(uint x) { return int((x & 255u) ^ 128u) - 128; }

// Sum of the products of four int8 pairs with 32-bit integers.
inline int dot_int(uint a, uint b) {
    return signed_byte(a) * signed_byte(b) + signed_byte(a >> 8) * signed_byte(b >> 8) +
           signed_byte(a >> 16) * signed_byte(b >> 16) + signed_byte(a >> 24) * signed_byte(b >> 24);
}
// The same in binary32. Exact: a block's sum is an integer of at most 32 * 128 * 128 = 2^19.
inline float dot_float(uint a, uint b) { return dot(float4(as_type<char4>(a)), float4(as_type<char4>(b))); }

template <bool F> struct sum_of { typedef int type; static int dot4(uint a, uint b) { return dot_int(a, b); } };
template <> struct sum_of<true> { typedef float type; static float dot4(uint a, uint b) { return dot_float(a, b); } };

inline float act(float x, float limit) {
    if (!(x > 0.0f)) return 0.0f;
    const float v = limit * precise::tanh(x / limit);
    return v * v;
}
inline float sigmoid(float x) { return 1.0f / (1.0f + precise::exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }
// max(x, 0) + log(1 + u) with u = exp(-|x|). Metal has no log1p; the quotient corrects the rounding of 1 + u.
inline float softplus(float x) {
    const float u = precise::exp(-fabs(x)), w = 1.0f + u;
    return fmax(x, 0.0f) + (w == 1.0f ? u : precise::log(w) * (u / (w - 1.0f)));
}
