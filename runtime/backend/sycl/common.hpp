// Shared types of the SYCL backend. SPDX-License-Identifier: MIT
#pragma once
#include <sycl/sycl.hpp>

#include <cstdint>

namespace msy {

inline constexpr uint32_t B = 32;  // inputs per quantization block

// Quantized matrix, K inputs, N outputs (padded to whole tiles of 32 with zero weights).
// Outputs are grouped in tiles of `nt`. code: dword [tile][K/4][nt], each holding 4 int8 codes of
// consecutive inputs, the lowest input in the lowest byte. scale: binary16 bits [tile][K/32][nt].
struct mat {
    uint32_t k = 0, n = 0, nt = 16;
    uint32_t *code = nullptr;
    uint16_t *scale = nullptr;
};

// Experts of one tensor. table[e] is the device address of expert e:
//   dword [tile][K/32][4][nt]: dword q of a block holds inputs 8q..8q+7 as 4-bit codes, inputs 8q+i in the low and
//                              8q+4+i in the high half of byte i, so one mask or shift gives 4 int8-sized fields
//   uint8 [tile][K/32][nt]   : the exponents, value = T[code] * 2^(e-128)
struct experts {
    uint32_t k = 0, n = 0, nt = 16, count = 0;
    uint64_t *table = nullptr;
    size_t code_bytes() const { return (size_t) n * k / 2; }
    size_t blob_bytes() const { return (code_bytes() + (size_t) n * (k / B) + 63) / 64 * 64; }
};

// Quantized inputs: 32 codes of block b and row r start at dword b*sb + r*sr; their scale is d[b*db + r*dr].
struct acts {
    uint32_t *code = nullptr;
    float *d = nullptr;
    uint32_t sb = 0, sr = 0, db = 0, dr = 0;
};
// Jobs (row, expert) sorted by expert, for reading each expert once per run of rows. order[j] is the job at place j and
// place its inverse; group g covers the places first .. first+count of one expert.
struct run_of { uint32_t expert, first, count; };
struct runs {
    uint32_t *order = nullptr, *place = nullptr, *bits = nullptr, *start = nullptr, *total = nullptr;
    run_of *run = nullptr;
    static size_t most(size_t jobs, uint32_t experts, uint32_t rows) { return jobs < experts ? jobs : experts + jobs / rows; }
};

inline acts block_major(uint32_t *c, float *d, uint32_t rows) { return {c, d, rows * 8, 8, rows, 1}; }
inline acts row_major(uint32_t *c, float *d, uint32_t blocks) { return {c, d, 8, blocks * 8, 1, blocks}; }

// binary16 bits to binary32 without binary16 arithmetic: exact, subnormals included.
inline float half_to_float(uint32_t h) {
    const uint32_t m = h & 0x7fffu, s = (h & 0x8000u) << 16;
    const float normal = sycl::bit_cast<float>((m << 13) + (112u << 23));
    const float small = (float) (int) m * 0x1p-24f;
    const float special = sycl::bit_cast<float>((m << 13) | 0x7f800000u);
    const float v = m >= 0x7c00u ? special : m >= 0x400u ? normal : small;
    return sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(v) | s);
}

// binary32 to binary16 bits, round half to even, subnormals and overflow included.
inline uint16_t float_to_half(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f), s = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return (uint16_t) (s | (a > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (a >= 0x477ff000u) return (uint16_t) (s | 0x7c00u);
    if (a >= 0x38800000u) {  // normal
        const uint32_t v = a - (112u << 23), q = v >> 13, rest = v & 0x1fffu;
        return (uint16_t) (s | (q + ((rest > 0x1000u || (rest == 0x1000u && (q & 1u))) ? 1u : 0u)));
    }
    if (a < 0x33000000u) return (uint16_t) s;  // below half of the smallest subnormal
    const uint32_t shift = 126u - (a >> 23), m = (a & 0x7fffffu) | 0x800000u;  // 14..24
    const uint32_t q = m >> shift, rest = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
    return (uint16_t) (s | (q + ((rest > half || (rest == half && (q & 1u))) ? 1u : 0u)));
}

// 2^(e-128) for e in 0..255, exact (e < 2 is subnormal).
inline float expert_scale(uint32_t e) { return sycl::bit_cast<float>(e >= 2u ? (e - 1u) << 23 : 0x200000u << e); }

// Four MXFP4 codes, one in the low half of each byte, to four int8 values, all in one dword.
// Magnitudes 0,1,2,3,4,6,8,12: m for m < 4, else 4 + low + (low == 3 ? 2 : 0) + low.
inline uint32_t widen(uint32_t x) {
    const uint32_t low = x & 0x03030303u, big = (x >> 2) & 0x01010101u, neg = (x >> 3) & 0x01010101u;
    const uint32_t both = low & (low >> 1) & 0x01010101u;
    const uint32_t mag = low + ((big * 0xffu) & (0x04040404u + low + (both << 1)));
    const uint32_t minus = (0x80808080u - mag) ^ 0x80808080u;
    const uint32_t mask = neg * 0xffu;
    return (mag & ~mask) | (minus & mask);
}

// Extract signed bytes without shifting a negative int or converting an
// out-of-range unsigned value to a signed type under C++17.
inline int signed_byte(uint32_t x) { return (int) ((x & 255u) ^ 128u) - 128; }

// Sum of the products of four int8 pairs, with plain integer arithmetic.
inline int dot4(uint32_t a, uint32_t b) {
    return signed_byte(a) * signed_byte(b) + signed_byte(a >> 8) * signed_byte(b >> 8) +
           signed_byte(a >> 16) * signed_byte(b >> 16) + signed_byte(a >> 24) * signed_byte(b >> 24);
}

inline float act(float x, float clamp) {
    if (!(x > 0.0f)) return 0.0f;
    const float v = clamp * sycl::tanh(x / clamp);
    return v * v;
}
inline float sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }
inline float softplus(float x) { return sycl::fmax(x, 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(x))); }

inline uint32_t up(uint32_t a, uint32_t b) { return (a + b - 1) / b * b; }

}  // namespace msy
