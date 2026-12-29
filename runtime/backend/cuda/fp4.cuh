// Products of MXFP4 weights with 4-bit float inputs, for the FP4 tensor cores of Blackwell cards.
//
// Weights keep every value. Inputs are rounded at run time to E2M1 (0 .5 1 1.5 2 3 4 6, with sign), 16 or 32 to a scale:
//   NV16   scale E4M3, and one binary32 step a row        weights: scale E4M3, and one binary32 factor an output row
//   MX16   scale 2^e for 16 inputs                        weights: scale 2^e as stored
//   MX32   scale 2^e for 32 inputs                        weights: scale 2^e as stored
//
// The product is `mma.sync.aligned.m16n8k64` with block scaling, which PTX offers for the target sm_120a only. NVIDIA
// leaves the order and the rounding of its sums open. For other targets the same kernel is built with a replica of the
// instruction that computes in the specified way below. IT IS SLOW AND FOR CHECKING ONLY.
//
//   v[j] = (sum over 16 inputs of a*b) * sA[j] * sB[j], exact        j = 0..3, the quarters of 64 inputs
//   acc  = (((acc + v[0]) + v[1]) + v[2]) + v[3], in binary32        64 inputs after 64 inputs
//   y    = acc                                       MX16, MX32
//   y    = (acc * step of the input row) * factor of the output row          NV16
//
// Device layout, as the lanes of a warp read it. A tile has 16 rows and 64 inputs. Lane 4*g+t holds 8 codes each of
//   row g, inputs 8t..;  row g+8, inputs 8t..;  row g, inputs 32+8t..;  row g+8, inputs 32+8t..
// which is the operand A fragment of PTX ISA, "Matrix Fragments for mma.m16n8k64". Two scale bytes a row and tile, one
// for 32 inputs, as in MXFP4. Input rows are packed 8 codes a word in order, with one scale byte for 16 inputs.
#pragma once
#include "linear.cuh"

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || (defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ == 1200)
#define MNC_FP4_MMA 1
#else
#define MNC_FP4_MMA 0
#endif

namespace mnc {
enum : int { NV16 = 1, MX16 = 2, MX32 = 3 };
constexpr float FP4_CLIP_NV = 6.0f, FP4_CLIP_MX = 7.0f; // a block's largest value is at most this many scales

// E2M1 code to twice its value: the MXFP4 table
__device__ __forceinline__ int e2m1_twice(unsigned c) {
    const int v = (int)(0xC8643210u >> (4 * (c & 7)) & 15);
    return c & 8 ? -v : v;
}
__device__ __forceinline__ float ue4m3(unsigned b) { // 7 bits
    const unsigned x = b >> 3 & 15, m = b & 7;
    return x ? __uint_as_float((x + 120) << 23 | m << 20) : (float)m * 0x1p-9f;
}
__device__ __forceinline__ float ue8m0(unsigned b) { return b ? __uint_as_float(b << 23) : 0x1p-127f; }
__device__ __forceinline__ float fp4_scale(int form, unsigned b) { return form == NV16 ? ue4m3(b) : ue8m0(b); }

// ---- The instruction, or its replica -----------------------------------------
// Operands as in PTX: a = 4 words and b = 2 words of the lane's fragments, c = rows g, g, g+8, g+8 and columns 2t, 2t+1.
// sa: the four scales of row g on lanes with t = 0, of row g+8 on lanes with t = 1. sb: those of column g, with t = 0.
template <int FORM> __device__ __forceinline__ void mma_fp4_replica(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, unsigned sa, unsigned sb) {
    const int lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
    const unsigned all = 0xffffffffu;
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const unsigned as = __shfl_sync(all, sa, 4 * g + r);
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int col = 2 * t + i;
            const unsigned bs = __shfl_sync(all, sb, 4 * col);
            int sum[4] = {0, 0, 0, 0};
#pragma unroll
            for (int q = 0; q < 4; q++)
#pragma unroll
                for (int half = 0; half < 2; half++) {
                    const unsigned x = __shfl_sync(all, a[2 * half + r], 4 * g + q), y = __shfl_sync(all, half ? b1 : b0, 4 * col + q);
#pragma unroll
                    for (int k = 0; k < 32; k += 4) sum[2 * half + q / 2] += e2m1_twice(x >> k) * e2m1_twice(y >> k);
                }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float s = fp4_scale(FORM, as >> (8 * j) & 255) * fp4_scale(FORM, bs >> (8 * j) & 255);
                c[2 * r + i] += (float)sum[j] * 0.25f * s;
            }
        }
    }
}
// Without FP4 units in the target, REPLICA = false computes nothing; the test at opening then refuses the path.
template <int FORM, bool REPLICA> __device__ __forceinline__ void mma_fp4(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, unsigned sa, unsigned sb) {
    if constexpr (REPLICA) mma_fp4_replica<FORM>(c, a, b0, b1, sa, sb);
#if MNC_FP4_MMA
    else if constexpr (FORM == NV16)
        asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
    else
        asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
#endif
}

// ---- Run-time rounding of the inputs --------------------------------------------
__device__ __forceinline__ unsigned e2m1_round(float q) { // q >= 0: nearest, a tie to the even code, 6 above
    return q <= .25f ? 0 : q < .75f ? 1 : q <= 1.25f ? 2 : q < 1.75f ? 3 : q <= 2.5f ? 4 : q < 3.5f ? 5 : q <= 5.0f ? 6 : 7;
}
__device__ __forceinline__ unsigned ue4m3_round(float u) { // u >= 0: nearest, ties to even, 2^-9 .. 448
    if (u >= 448.0f) return 0x7E;
    if (u < 0x1p-6f) { const unsigned m = (unsigned)rintf(u * 0x1p9f); return m ? m : 1; } // 8 is 2^-6
    const unsigned v = __float_as_uint(u);
    unsigned r = v >> 20;
    const unsigned rest = v & 0xFFFFFu;
    if (rest > 0x80000u || (rest == 0x80000u && (r & 1))) r++;
    return min(r - (120u << 3), 0x7Eu);
}
// x [rows, k] to codes a [rows, k/2 bytes] and d [rows, k/8 bytes]: k/16 scale bytes, then the row's step. A block a row.
__global__ void fp4_quantize_kernel(const float *x, int8_t *a, float *d, int rows, int k, int form) {
    __shared__ float part[32];
    const int row = blockIdx.x, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    x += (int64_t)row * k;
    unsigned *codes = reinterpret_cast<unsigned *>(a + (int64_t)row * (k / 2));
    uint8_t *scales = reinterpret_cast<uint8_t *>(d) + (int64_t)row * (k / 8);
    float top = 0.0f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) top = fmaxf(top, fabsf(x[i]));
    top = warp_max(top);
    if (lane == 0) part[threadIdx.x >> 5] = top;
    __syncthreads();
    for (int i = 0; i < warps; i++) top = fmaxf(top, part[i]);
    const bool zero = !(top >= 0x1p-100f);
    const float step = top / (FP4_CLIP_NV * 448.0f), clip = FP4_CLIP_NV * step;
    if (threadIdx.x == 0) *reinterpret_cast<float *>(scales + k / 16) = zero ? 0.0f : step;
    for (int b = threadIdx.x >> 5; b < k / 32; b += warps) {
        const float v = x[b * 32 + lane];
        float m = fabsf(v);
        for (int i = 1; i < (form == MX32 ? 32 : 16); i <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i));
        unsigned s = 0, c = 0;
        if (!zero && m > 0.0f) {
            float r;
            if (form == NV16) {
                s = ue4m3_round(m / clip);
                r = 1.0f / (ue4m3(s) * step);
            } else { // the smallest e with m <= clip * 2^e
                int e = max((int)(__float_as_uint(m) >> 23) - 127 - 3, -127);
                while (e < 127 && m > FP4_CLIP_MX * ue8m0(e + 127)) e++;
                s = e + 127;
                r = ue8m0(127 - e);
            }
            c = e2m1_round(m == 0.0f ? 0.0f : fabsf(v) * r);
            if (c && v < 0.0f) c |= 8;
        }
        c <<= 4 * (lane & 7);
#pragma unroll
        for (int i = 1; i < 8; i <<= 1) c |= __shfl_xor_sync(0xffffffffu, c, i);
        if ((lane & 7) == 0) codes[b * 4 + (lane >> 3)] = c;
        if ((lane & 15) == 0) scales[b * 2 + (lane >> 4)] = (uint8_t)s;
    }
}

// ---- Products -------------------------------------------------------------------
struct fp4_args {
    const uint8_t *w, *s;   // codes and scale bytes
    const float *factor;    // [n]: NV16, else null
    int64_t wm, sm;         // bytes from one matrix of the stack to the next
    const int *slot;        // [experts], >= 0: this matrix does not fit NV16 and takes the int8 product; or null
    const int8_t *a;
    const float *d;
    float *y;
    int64_t ld;
    int k, n, tiles, rows, map, used, post, swap; // swap: lanes with t = 1 supply the scales of row g
    float clamp;
    const expert_group *groups;
    const int *order, *n_groups;
};
template <int FORM, bool REPLICA> __global__ void __launch_bounds__(TILE_WARPS * 32) fp4_kernel(const fp4_args p) {
    constexpr int U = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
    tokens tok;
    if (!find_tokens(p, blockIdx.x / p.tiles, 8, tok)) return;
    if (p.slot && p.slot[tok.expert] >= 0) return;
    const int g16 = (blockIdx.x % p.tiles) * TILE_WARPS + warp, row0 = g16 * 16, blocks = p.k >> 6;
    if (row0 >= p.n) return;
    const int64_t first = (int64_t)g16 * blocks;
    const uint8_t *w = p.w + tok.expert * p.wm + (first * 32 + lane) * 16;
    const uint8_t *s = p.s + tok.expert * p.sm + (first * 16 + g + 8 * ((t & 1) ^ p.swap)) * 2;
    const int64_t in = tok.in(g < tok.count ? g : 0);
    const int8_t *a = p.a + in * (p.k >> 1) + 4 * t;
    const uint8_t *d = reinterpret_cast<const uint8_t *>(p.d) + in * (p.k >> 3);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const auto step = [&](int kb, auto count) { // all loads first, so that they wait together
        constexpr int N = decltype(count)::value;
        unsigned x[N][4], b[N][2], sa[N], sb[N];
#pragma unroll
        for (int u = 0; u < N; u++) {
            const uint4 v = *reinterpret_cast<const uint4 *>(w + (int64_t)(kb + u) * 512);
            x[u][0] = v.x; x[u][1] = v.y; x[u][2] = v.z; x[u][3] = v.w;
            const unsigned e = *reinterpret_cast<const unsigned short *>(s + (int64_t)(kb + u) * 32);
            sa[u] = (e & 255) * 0x0101u | (e >> 8) * 0x01010000u;
            b[u][0] = *reinterpret_cast<const unsigned *>(a + (kb + u) * 32);
            b[u][1] = *reinterpret_cast<const unsigned *>(a + (kb + u) * 32 + 16);
            sb[u] = *reinterpret_cast<const unsigned *>(d + (kb + u) * 4);
        }
#pragma unroll
        for (int u = 0; u < N; u++) mma_fp4<FORM, REPLICA>(acc, x[u], b[u][0], b[u][1], sa[u], sb[u]);
    };
    int kb = 0;
    for (; kb + U <= blocks; kb += U) step(kb, std::integral_constant<int, U>());
    for (; kb < blocks; kb++) step(kb, std::integral_constant<int, 1>());
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int q = 2 * t + (i & 1), r = row0 + g + 8 * (i >> 1);
        if (q >= tok.count || r >= p.n) continue;
        float y = acc[i];
        if (FORM == NV16) {
            const uint8_t *z = reinterpret_cast<const uint8_t *>(p.d) + (int64_t)tok.in(q) * (p.k >> 3);
            y = y * *reinterpret_cast<const float *>(z + (p.k >> 4)) * p.factor[(int64_t)tok.expert * p.n + r];
        }
        p.y[tok.out(q) * p.ld + r] = p.post == POST_NONE ? y : act(y, p.clamp);
    }
}

// ---- Weights --------------------------------------------------------------------
// File rows (first..first+count of the whole stack) into the layout above. A block of 32 zeros gets the scale byte `none`.
__global__ void fp4_repack_kernel(const uint8_t *raw, uint8_t *w, uint8_t *s, int64_t first, int64_t count, int blocks, int n, int none) {
    const int groups = (n + 15) / 16;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count * blocks; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t r = first + i / blocks;
        const int row = (int)(r % n), kb = (int)(i % blocks), g = row & 7, hi = row >> 3 & 1;
        const int64_t tile = (r / n * groups + (row >> 4)) * (blocks / 2) + kb / 2;
        const uint8_t *in = raw + i * 17;
        unsigned any = 0;
#pragma unroll
        for (int t = 0; t < 4; t++) { // 8 codes: the low, then the high nibbles of bytes 0..7, 8..15
            unsigned v = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const unsigned c = in[1 + 8 * (t & 1) + j];
                v |= (t < 2 ? c & 15 : c >> 4) << (4 * j);
            }
            any |= v & 0x77777777u;
            reinterpret_cast<unsigned *>(w + tile * 512)[(g * 4 + t) * 4 + 2 * (kb & 1) + hi] = v;
        }
        s[tile * 32 + (row & 15) * 2 + (kb & 1)] = any || none < 0 ? in[0] : (uint8_t)none;
    }
}
constexpr int FP4_NONE = 255; // no weight has this exponent byte: it stands for NaN
// Scale bytes 2^e to E4M3 with one factor a row. In the first pass (`write` = 0) rows whose exponents span more than the
// 18 powers of two of E4M3 only mark their matrix.
__global__ void fp4_scales_kernel(uint8_t *s, float *factor, int *misfit, int64_t rows, int blocks, int n, int write) {
    const int groups = (n + 15) / 16;
    for (int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += (int64_t)gridDim.x * blockDim.x) {
        const int64_t matrix = r / n;
        const int row = (int)(r % n);
        uint8_t *at = s + ((matrix * groups + (row >> 4)) * (blocks / 2) * 16 + (row & 15)) * 2;
        int top = -1, low = 999;
        for (int b = 0; b < blocks; b++) {
            const int e = at[(b / 2) * 32 + (b & 1)];
            if (e != FP4_NONE) { top = max(top, e); low = min(low, e); }
        }
        if (!write) { if (top >= 0 && top - low > 17) misfit[matrix] = 1; continue; }
        if (misfit[matrix]) continue; // not used
        for (int b = 0; b < blocks; b++) {
            uint8_t &e = at[(b / 2) * 32 + (b & 1)];
            const int v = e == FP4_NONE ? -9 : e - top + 8; // 2^v
            e = (uint8_t)(v >= -6 ? (v + 7) << 3 : 1 << (v + 9));
        }
        factor[r] = top < 0 ? 0.0f : top >= 9 ? __uint_as_float((unsigned)(top - 8) << 23) : 0x1p-126f * ue8m0(127 + top - 9); // 2^(top-135)
    }
}
// Selected matrices from the FP4 layout to the int8 layout of linear.cuh.
__global__ void fp4_to_int8_kernel(const uint8_t *w, const uint8_t *s, uint8_t *w8, uint8_t *s8, const int *list, int count, int blocks, int n, int64_t wm, int64_t sm, int64_t wm8, int64_t sm8) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t)count * n * blocks; i += (int64_t)gridDim.x * blockDim.x) {
        const int kb = (int)(i % blocks), row = (int)(i / blocks % n), c = (int)(i / blocks / n), g = row & 7, hi = row >> 3 & 1;
        const uint8_t *in = w + list[c] * wm + ((int64_t)(row >> 4) * (blocks / 2) + kb / 2) * 512;
        const int64_t tile = (int64_t)(row >> 4) * blocks + kb;
        const unsigned e = s[list[c] * sm + ((int64_t)(row >> 4) * (blocks / 2) + kb / 2) * 32 + (row & 15) * 2 + (kb & 1)];
        s8[c * sm8 + tile * 16 + (row & 15)] = (uint8_t)(e == FP4_NONE ? 0 : e);
        unsigned v[4];
#pragma unroll
        for (int t = 0; t < 4; t++) v[t] = reinterpret_cast<const unsigned *>(in)[(g * 4 + t) * 4 + 2 * (kb & 1) + hi];
#pragma unroll
        for (int t = 0; t < 4; t++) // lane t: inputs 4t..4t+3 and 16+4t..
            reinterpret_cast<unsigned *>(w8 + c * wm8 + tile * 256)[(g * 4 + t) * 2 + hi] =
                (v[t >> 1] >> (16 * (t & 1)) & 0xFFFFu) | (v[2 + (t >> 1)] >> (16 * (t & 1)) & 0xFFFFu) << 16;
    }
}

// ---- Test of the instruction ------------------------------------------------------
// Every pair of codes with every pair of scales, one product at a time at changing places among the 64 inputs, must be
// exact. The scales of all other rows, columns and quarters differ, so a wrong selection shows. Then sums of 64 full
// products onto an earlier value, against the replica. bad[0], bad[1]: wrong products with swap = 0 and 1; bad[2 + swap]:
// wrong sums; bad[4]: products compared; bad[5]: set if this build has the instruction. A warp takes one pair of scales.
template <int FORM, bool REPLICA> __global__ void fp4_table_kernel(unsigned long long *bad, int seed) {
    constexpr int S = FORM == NV16 ? 127 : 255; // the last code is NaN
    const int lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
    const int64_t unit = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (unit >= (int64_t)S * S * 2) return;
    if (unit == 0 && lane == 0) bad[5] = REPLICA || MNC_FP4_MMA;
    const int phase = (int)(unit & 1), at = (int)(unit * 29 % 64), quarter = at >> 4;
    const int sa0 = (int)(unit / 2 % S), sb0 = (int)(unit / 2 / S);
    const auto sa_of = [&](int row) { return (sa0 + 5 * row) % S; };
    const auto sb_of = [&](int col) { return (sb0 + 11 * col) % S; };
    const auto others = [&](int s, int by) { // the four scales: s in the quarter under test
        unsigned v = 0;
        for (int j = 0; j < 4; j++) { const int o = by * ((j - quarter) & 3); v |= (unsigned)(s + o < S ? s + o : s - o) << (8 * j); }
        return v;
    };
    // Row r holds code r at input `at` and zeros elsewhere, column c holds code c + 8*phase everywhere.
    unsigned a[4] = {0, 0, 0, 0};
    if (at % 32 / 8 == t) {
        a[at / 32 * 2] = (unsigned)g << (4 * (at % 8));
        a[at / 32 * 2 + 1] = (unsigned)(g + 8) << (4 * (at % 8));
    }
    const unsigned b = (unsigned)(g + 8 * phase) * 0x11111111u;
    unsigned wrong[2] = {0, 0}, seen = 0;
    for (int swap = 0; swap < 2; swap++) {
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fp4<FORM, REPLICA>(c, a, b, b, others(sa_of(g + 8 * ((t & 1) ^ swap)), 1), others(sb_of(g), 2));
        for (int i = 0; i < 4; i++) {
            const int row = g + 8 * (i >> 1), col = 2 * t + (i & 1), sa = sa_of(row), sb = sb_of(col);
            if (FORM != NV16 && (sa + sb - 254 < -110 || sa + sb - 254 > 110)) continue; // near the ends of binary32
            const float want = (float)(e2m1_twice(row) * e2m1_twice(col + 8 * phase)) * 0.25f * (fp4_scale(FORM, sa) * fp4_scale(FORM, sb));
            wrong[swap] += !(c[i] == want);
            seen += swap == 0;
        }
    }
    unsigned h = (unsigned)unit * 2654435761u + lane * 40503u + seed;
    const auto next = [&] { h ^= h << 13; h ^= h >> 17; h ^= h << 5; return h; };
    for (int i = 0; i < 8; i++) next();
    unsigned x[4], y[2];
    for (int i = 0; i < 4; i++) x[i] = next();
    y[0] = next(); y[1] = next();
    const auto small = [&] { unsigned v = 0; for (int j = 0; j < 4; j++) v |= (next() >> 8) % 16u << (8 * j); return v + (FORM == NV16 ? 0x30303030u : 0x78787878u); };
    const unsigned rows[2] = {small(), small()}, sb = small(); // one lane a row and column decides
    const unsigned low = __shfl_sync(0xffffffffu, rows[0], 4 * g), high = __shfl_sync(0xffffffffu, rows[1], 4 * g);
    float from[4], size[4];
    for (int i = 0; i < 4; i++) from[i] = (float)(int)(next() >> 20) - 2048.0f;
    float want[4] = {from[0], from[1], from[2], from[3]};
    mma_fp4_replica<FORM>(want, x, y[0], y[1], t & 1 ? high : low, sb);
    const unsigned ax[4] = {x[0] & 0x77777777u, x[1] & 0x77777777u, x[2] & 0x77777777u, x[3] & 0x77777777u};
    for (int i = 0; i < 4; i++) size[i] = fabsf(from[i]);
    mma_fp4_replica<FORM>(size, ax, y[0] & 0x77777777u, y[1] & 0x77777777u, t & 1 ? high : low, sb);
    unsigned off[2] = {0, 0};
    for (int swap = 0; swap < 2; swap++) {
        float c[4] = {from[0], from[1], from[2], from[3]};
        mma_fp4<FORM, REPLICA>(c, x, y[0], y[1], (t & 1) ^ swap ? high : low, sb);
        for (int i = 0; i < 4; i++) off[swap] += !(fabsf(c[i] - want[i]) <= 1e-6f * size[i]);
    }
    for (int i = 0; i < 2; i++) {
        if (wrong[i]) atomicAdd(&bad[i], (unsigned long long)wrong[i]);
        if (off[i]) atomicAdd(&bad[2 + i], (unsigned long long)off[i]);
    }
    atomicAdd(&bad[4], (unsigned long long)seen);
}
}
