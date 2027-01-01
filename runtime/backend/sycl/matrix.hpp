// Kernels for Intel's matrix engine (XMX): int8 products of 8 rows by `N` outputs by 32 inputs per instruction, with N = 16
// on Xe2 and N = 8 on Xe1 (Alchemist). One instruction covers exactly one quantization block, so every block's int32 sums
// get their own scales. Used only when the device's matrix_combinations query offers that shape.
//
// The tile layout and the register blocking follow the Glint Decision Server's SYCL kernels (Apache-2.0), rewritten for
// per-block scales and 4-bit floating-point experts. See THIRD_PARTY_NOTICES.md.
// SPDX-License-Identifier: MIT
#pragma once
#include "common.hpp"

#ifdef MSY_STAND_IN
#  include "tools/stand_in.hpp"
#else
#  include <sycl/ext/intel/esimd.hpp>
#  include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#  include <sycl/ext/intel/experimental/esimd/math.hpp>
#endif

// The matrix width a device code image is compiled for: 16, 8, 0 for targets without the unit, -1 for portable code
// (compiled on the user's machine, only for the kernels that are used).
// The SYCL headers define all of these as 0 or 1, so their values are tested, not whether they are defined.
#if __SYCL_TARGET_INTEL_GPU_BMG_G21__ || __SYCL_TARGET_INTEL_GPU_BMG_G31__ || __SYCL_TARGET_INTEL_GPU_LNL_M__
#  define MSY_MATRIX_WIDTH 16
#elif __SYCL_TARGET_INTEL_GPU_ACM_G10__ || __SYCL_TARGET_INTEL_GPU_ACM_G11__ || __SYCL_TARGET_INTEL_GPU_ACM_G12__
#  define MSY_MATRIX_WIDTH 8
#elif __SYCL_TARGET_INTEL_GPU_TGLLP__ || __SYCL_TARGET_INTEL_GPU_RKL__ || __SYCL_TARGET_INTEL_GPU_ADL_S__ || \
      __SYCL_TARGET_INTEL_GPU_ADL_P__ || __SYCL_TARGET_INTEL_GPU_ADL_N__ || __SYCL_TARGET_INTEL_GPU_DG1__
#  define MSY_MATRIX_WIDTH 0
#else
#  define MSY_MATRIX_WIDTH -1
#endif

namespace msy::mx {

#ifdef MSY_STAND_IN
namespace es = esimd_stand_in;
namespace xes = esimd_stand_in;
namespace xmx = esimd_stand_in::xmx;
#else
namespace es = sycl::ext::intel::esimd;
namespace xes = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
#endif
using queue = sycl::queue;

template <int N> inline constexpr bool compiled = MSY_MATRIX_WIDTH == -1 || MSY_MATRIX_WIDTH == N;

// Kernels are structs, not lambdas: their members, and so the arguments, stay the same in every device image.

template <int N, int RC, int RT, int NB> struct product_kernel {
    mat w;
    acts in;
    float *y;
    uint32_t stride;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        if constexpr (compiled<N>) {
            const uint32_t r0 = (uint32_t) it.get_global_id(0) * RC * RT, t0 = (uint32_t) it.get_global_id(1) * NB, blocks = w.k / B;
            es::simd<float, RC * N> sum[RT][NB];
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < NB; ++j) sum[i][j] = 0.0f;
            const uint32_t *code = w.code + (size_t) t0 * blocks * 8 * N;
            const uint16_t *scale = w.scale + (size_t) t0 * blocks * N;
            for (uint32_t b = 0; b < blocks; ++b) {
                es::simd<int8_t, RC * 32> a[RT];
                es::simd<float, RC> d[RT];
#pragma unroll
                for (int i = 0; i < RT; ++i) {
                    const size_t row = r0 + i * RC;
                    a[i].copy_from((const int8_t *) (in.code + (size_t) b * in.sb + row * in.sr), es::overaligned_tag<32>{});
                    d[i].copy_from(in.d + (size_t) b * in.db + row * in.dr);
                }
#pragma unroll
                for (int j = 0; j < NB; ++j) {
                    es::simd<int8_t, N * 32> c;
                    c.copy_from((const int8_t *) (code + ((size_t) j * blocks + b) * 8 * N), es::overaligned_tag<64>{});
                    es::simd<sycl::half, N> h;
                    h.copy_from((const sycl::half *) (scale + ((size_t) j * blocks + b) * N), es::overaligned_tag<16>{});
                    es::simd<float, N> f = es::convert<float>(h);
#pragma unroll
                    for (int i = 0; i < RT; ++i) {
                        es::simd<int, RC * N> s = xmx::dpas<8, RC, int, int8_t, int8_t>(c, a[i]);
#pragma unroll
                        for (int r = 0; r < RC; ++r) {
                            es::simd<float, N> v = es::convert<float>(es::simd<int, N>(s.template select<N, 1>(r * N)));
                            es::simd<float, N> g = f * (float) d[i][r];
                            sum[i][j].template select<N, 1>(r * N) = xes::fma<float, N>(v, g, es::simd<float, N>(sum[i][j].template select<N, 1>(r * N)));
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < NB; ++j)
#pragma unroll
                    for (int r = 0; r < RC; ++r) {
                        es::simd<float, N> v = sum[i][j].template select<N, 1>(r * N);
                        v.copy_to(y + (size_t) (r0 + i * RC + r) * stride + (size_t) (t0 + j) * N);
                    }
        }
    }
};

template <int N, int RC, int RT> void product_rows(queue &q, const mat &w, const acts &in, uint32_t rows, float *y, uint32_t stride) {
    constexpr int NB = 32 / N;
    q.parallel_for(sycl::nd_range<2>({rows / (RC * RT), w.n / 32}, {1, 1}), product_kernel<N, RC, RT, NB>{w, in, y, stride});
}

template <int N> void product_width(queue &q, const mat &w, const acts &in, uint32_t rows, float *y, uint32_t stride) {
    if (rows % 16 == 0) product_rows<N, 8, 2>(q, w, in, rows, y, stride);
    else if (rows % 8 == 0) product_rows<N, 8, 1>(q, w, in, rows, y, stride);
    else if (rows == 4) product_rows<N, 4, 1>(q, w, in, rows, y, stride);
    else if (rows == 2) product_rows<N, 2, 1>(q, w, in, rows, y, stride);
    else product_rows<N, 1, 1>(q, w, in, rows, y, stride);
}

// All outputs of w. rows: 1, 2, 4 or a multiple of 8.
inline void product(queue &q, const mat &w, const acts &in, uint32_t rows, float *y, uint32_t stride) {
    if (w.nt == 16) product_width<16>(q, w, in, rows, y, stride);
    else product_width<8>(q, w, in, rows, y, stride);
}

// Four codes per dword to four int8 values, see widen() in common.hpp.
template <int L> ESIMD_INLINE es::simd<uint32_t, L> widen_codes(es::simd<uint32_t, L> x) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, L> low = x & 0x03030303u, big = (x >> 2) & 0x01010101u, neg = (x >> 3) & 0x01010101u;
    es::simd<uint32_t, L> both = low & (low >> 1) & 0x01010101u;
    big = (big << 8) - big;
    neg = (neg << 8) - neg;
    es::simd<uint32_t, L> mag = low + (big & (low + 0x04040404u + (both << 1)));
    es::simd<uint32_t, L> minus = (es::simd<uint32_t, L>(0x80808080u) - mag) ^ 0x80808080u;
    return (mag & ~neg) | (minus & neg);
}

// One tile of a block: 32 inputs by N outputs of 4-bit codes, widened to int8 in the order dpas wants.
template <int N> ESIMD_INLINE es::simd<int8_t, 32 * N> expert_codes(const uint32_t *p) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 4 * N> c;
    c.copy_from(p, es::overaligned_tag<64>{});
    es::simd<uint32_t, 8 * N> v;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        es::simd<uint32_t, N> part = c.template select<N, 1>(k * N);
        v.template select<N, 1>(2 * k * N) = part & 0x0f0f0f0fu;
        v.template select<N, 1>((2 * k + 1) * N) = (part >> 4) & 0x0f0f0f0fu;
    }
    v = widen_codes<8 * N>(v);
    es::simd<int8_t, 32 * N> bytes = v.template bit_cast_view<int8_t>();
    return bytes;
}

template <int N> ESIMD_INLINE es::simd<float, N> expert_scales(const uint8_t *p) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, N / 4> packed;
    packed.copy_from((const uint32_t *) p);
    es::simd<uint8_t, N> e8 = packed.template bit_cast_view<uint8_t>();
    es::simd<uint32_t, N> e = es::convert<uint32_t>(e8);
    es::simd<uint32_t, N> bits = (e - 1u) << 23;
    // Every lane shifts before the merge, including normal exponents above 31.
    bits.merge(es::simd<uint32_t, N>(0x200000u) << (e & 1u), e < 2u);  // subnormal scales
    es::simd<float, N> f = bits.template bit_cast_view<float>();
    return f;
}

// One pair and NB tiles per thread. Inputs are row-major (in.sb == 8).
template <int N, int NB, bool placed> struct expert_kernel {
    experts w;
    const uint32_t *ids;
    uint32_t share;
    acts in;
    float *y;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        if constexpr (compiled<N>) {
            const uint32_t i = (uint32_t) it.get_global_id(0), t0 = (uint32_t) it.get_global_id(1) * NB, blocks = w.k / B, row = i / share;
            const uint8_t *blob = (const uint8_t *) w.table[ids[i]];
            if constexpr (placed) if (!blob) {
                es::simd<float, N> zero = 0.0f;
                for (int j = 0; j < NB; ++j) zero.copy_to(y + (size_t) i * w.n + (size_t) (t0 + j) * N);
                return;
            }
            const uint32_t *code = (const uint32_t *) blob + (size_t) t0 * blocks * 4 * N;
            const uint8_t *exps = blob + w.code_bytes() + (size_t) t0 * blocks * N;
            const uint32_t *a = in.code + (size_t) row * in.sr;
            const float *d = in.d + (size_t) row * in.dr;
            es::simd<float, N> sum[NB];
#pragma unroll
            for (int j = 0; j < NB; ++j) sum[j] = 0.0f;
            for (uint32_t b = 0; b < blocks; ++b) {
                es::simd<int8_t, 32> av;
                av.copy_from((const int8_t *) (a + (size_t) b * 8), es::overaligned_tag<32>{});
                const float dv = d[b];
#pragma unroll
                for (int j = 0; j < NB; ++j) {
                    const size_t at = (size_t) j * blocks + b;
                    es::simd<int8_t, 32 * N> bytes = expert_codes<N>(code + at * 4 * N);
                    es::simd<int, N> s = xmx::dpas<8, 1, int, int8_t, int8_t>(bytes, av);
                    es::simd<float, N> f = expert_scales<N>(exps + at * N);
                    es::simd<float, N> g = f * dv;
                    sum[j] = xes::fma<float, N>(es::simd<float, N>(es::convert<float>(s)), g, sum[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < NB; ++j) sum[j].copy_to(y + (size_t) i * w.n + (size_t) (t0 + j) * N);
        }
    }
};

template <bool placed = false>
inline void expert_product(queue &q, const experts &w, const uint32_t *ids, uint32_t pairs, uint32_t share, const acts &in, float *y) {
    if (w.nt == 16) q.parallel_for(sycl::nd_range<2>({pairs, w.n / 16}, {1, 1}), expert_kernel<16, 1, placed>{w, ids, share, in, y});
    else q.parallel_for(sycl::nd_range<2>({pairs, w.n / 8}, {1, 1}), expert_kernel<8, 1, placed>{w, ids, share, in, y});
}

// `RC * RT` rows of one run and NB tiles per thread. The weights are read and widened once for all rows.
template <int N, int RC, int RT, int NB>
ESIMD_INLINE void run_tiles(const experts &w, const run_of &g, uint32_t t0, const acts &in, float *y) SYCL_ESIMD_FUNCTION {
    const uint32_t blocks = w.k / B;
    const uint8_t *blob = (const uint8_t *) w.table[g.expert];
    const uint32_t *code = (const uint32_t *) blob + (size_t) t0 * blocks * 4 * N;
    const uint8_t *exps = blob + w.code_bytes() + (size_t) t0 * blocks * N;
    es::simd<float, RC * N> sum[RT][NB];
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int j = 0; j < NB; ++j) sum[i][j] = 0.0f;
    for (uint32_t b = 0; b < blocks; ++b) {
        es::simd<int8_t, RC * 32> a[RT];
        es::simd<float, RC> d[RT];
#pragma unroll
        for (int i = 0; i < RT; ++i) {
            const size_t row = g.first + i * RC;
            a[i].copy_from((const int8_t *) (in.code + (size_t) b * in.sb + row * in.sr), es::overaligned_tag<32>{});
            d[i].copy_from(in.d + (size_t) b * in.db + row * in.dr);
        }
#pragma unroll
        for (int j = 0; j < NB; ++j) {
            const size_t at = (size_t) j * blocks + b;
            es::simd<int8_t, 32 * N> bytes = expert_codes<N>(code + at * 4 * N);
            es::simd<float, N> f = expert_scales<N>(exps + at * N);
#pragma unroll
            for (int i = 0; i < RT; ++i) {
                es::simd<int, RC * N> s = xmx::dpas<8, RC, int, int8_t, int8_t>(bytes, a[i]);
#pragma unroll
                for (int r = 0; r < RC; ++r) {
                    es::simd<float, N> v = es::convert<float>(es::simd<int, N>(s.template select<N, 1>(r * N)));
                    es::simd<float, N> h = f * (float) d[i][r];
                    sum[i][j].template select<N, 1>(r * N) = xes::fma<float, N>(v, h, es::simd<float, N>(sum[i][j].template select<N, 1>(r * N)));
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int r = 0; r < RC; ++r) {
            const uint32_t row = i * RC + r;
            if (row >= g.count) return;
#pragma unroll
            for (int j = 0; j < NB; ++j) {
                es::simd<float, N> v = sum[i][j].template select<N, 1>(r * N);
                v.copy_to(y + (size_t) (g.first + row) * w.n + (size_t) (t0 + j) * N);
            }
        }
}

// Runs of up to RUN rows. Input and output rows are in sorted order. Shorter runs also read the rows after their end, so the
// inputs need RUN rows of room behind the last job.
inline constexpr uint32_t RUN = 32;

template <int N, int NB> struct run_kernel {
    experts w;
    const run_of *run;
    const uint32_t *total;
    acts in;
    float *y;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        if constexpr (compiled<N>) {
            const uint32_t i = (uint32_t) it.get_global_id(0), t0 = (uint32_t) it.get_global_id(1) * NB;
            if (i >= *total) return;
            const run_of g = run[i];
            if (g.count == 1) run_tiles<N, 1, 1, NB>(w, g, t0, in, y);
            else if (g.count == 2) run_tiles<N, 2, 1, NB>(w, g, t0, in, y);
            else if (g.count <= 4) run_tiles<N, 4, 1, NB>(w, g, t0, in, y);
            else if (g.count <= 8) run_tiles<N, 8, 1, NB>(w, g, t0, in, y);
            else if (g.count <= 16) run_tiles<N, 8, 2, NB>(w, g, t0, in, y);
            else run_tiles<N, 8, 4, NB>(w, g, t0, in, y);
        }
    }
};

inline void run_product(queue &q, const experts &w, const runs &s, uint32_t jobs, const acts &in, float *y) {
    constexpr int NB = 1;
    const size_t most = runs::most(jobs, w.count, RUN);
    if (w.nt == 16) q.parallel_for(sycl::nd_range<2>({most, w.n / (16 * NB)}, {1, 1}), run_kernel<16, NB>{w, s.run, s.total, in, y});
    else q.parallel_for(sycl::nd_range<2>({most, w.n / (8 * NB)}, {1, 1}), run_kernel<8, NB>{w, s.run, s.total, in, y});
}

}  // namespace msy::mx
