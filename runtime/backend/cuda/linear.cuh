// Matrix products of the CUDA backend: exact int8 block sums, scaled in binary32.
//
// Device layout of a Q8_0 or MXFP4 matrix. Rows are taken 16 at a time and
// inputs 32 at a time. One such 16 x 32 tile lies in memory as the 32 lanes of
// a warp read it: lane 4*g+t holds, for rows g and g+8, the inputs 4*t..4*t+3
// and 16+4*t..16+4*t+3. That is the operand A fragment of
// mma.sync.aligned.m16n8k32, so the matrix path needs no shared memory, and
// the other paths read the same tiles. The value of every weight is unchanged:
//   Q8_0   codes 16 bytes a lane, 512 a tile;  scales 16 x binary16 a tile
//   MXFP4  codes  8 bytes a lane, 256 a tile;  scales 16 x the exponent byte
// F32, F16 and BF16 matrices stay as they are in the file.
//
// The fragment layout is the one of NVIDIA's PTX ISA, "Matrix Fragments for
// mma.m16n8k32".
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <cstdint>
#ifdef MNB_CUDA_CHECK_WARPS
#define MNB_WARP_FILE 0
#include "warps.cuh"
#endif

namespace mnc {
enum : int { Q8 = 0, MX4 = 1 };                 // coded weights
enum : int { SCALAR = 0, DOT = 1, MATRIX = 2 }; // arithmetic of the integer sums
enum : int { POST_NONE = 0, POST_ACT = 1, POST_ACTQ = 2 }; // raw, act(), act() and quantized
enum : int { MAP_DENSE = 0, MAP_ROW = 1, MAP_JOB = 2 };    // which input row a token slot reads
constexpr int MAX_PIECES = 8;
constexpr int TILE_WARPS = 4, TILE_ROWS = 16 * TILE_WARPS;

struct expert_group { int expert, first, count; };

// One matrix (or one stack of expert matrices) with its input and output.
struct piece {
    const uint8_t *w;      // codes, or the raw values of a float matrix
    const uint8_t *s;      // scales
    int64_t wm, sm;        // bytes from one matrix of the stack to the next
    const int8_t *a;       // [input rows, k] codes
    const float *d;        // [input rows, k/32] scales
    const float *x;        // [input rows, k] float inputs, for float matrices
    float *y;              // [output rows, ld]
    int64_t ld;
    int8_t *ya;            // POST_ACTQ: [output rows, n], [output rows, n/32]
    float *yd;
    int k, n, first, post; // first: first block of this piece in the launch
    const int *slot;       // null, or [experts]: matrix of this stack for each expert, -1: not here
};
struct lin_args {
    piece p[MAX_PIECES];
    int pieces, tiles;     // tiles per token group, over all pieces
    int rows, map, used;   // used: experts per row
    float clamp;
    const expert_group *groups; // null: consecutive rows of a dense product
    const int *order, *n_groups;
};

__device__ __forceinline__ float half_bits(unsigned h) { return __half2float(__ushort_as_half((unsigned short)h)); }
__device__ __forceinline__ float bf16_bits(unsigned h) { return __uint_as_float(h << 16); }
// 2^(e-128): the scale that goes with the integer codes 0,1,2,3,4,6,8,12
__device__ __forceinline__ float mx_scale(unsigned e) { return __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23); }
__device__ __forceinline__ float act(float x, float c) {
    const float y = fmaxf(0.0f, c * tanhf(x / c));
    return y * y;
}
template <class T> __device__ __forceinline__ T warp_sum(T v) {
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) v += __shfl_xor_sync(0xffffffffu, v, i);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, i));
    return v;
}
__device__ __forceinline__ int warp_min(int v) {
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) v = min(v, __shfl_xor_sync(0xffffffffu, v, i));
    return v;
}
// Run-time quantization of 32 values, one a lane. The build must keep
// --prec-div=true and --ftz=false: both divisions round correctly.
__device__ __forceinline__ int quantize32(float x, float &d) {
    d = warp_max(fabsf(x)) / 127.0f;
    if (d < 0x1p-126f) d = 0.0f; // its reciprocal could overflow
    const float r = d != 0.0f ? 1.0f / d : 0.0f;
    return (int)rintf(x * r);
}

// Four MXFP4 codes (16 bits) to four int8. A selector nibble of prmt picks a
// byte of the table with three bits; its top bit replicates that byte's sign,
// which is 0 here, so it yields the positive and the negative part in turn.
__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned c) {
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ unsigned mx_codes(unsigned n) {
    const unsigned pos = prmt(0x03020100u, 0x0C080604u, n), neg = prmt(0x03020100u, 0x0C080604u, n ^ 0x8888u);
    return ((pos | 0x80808080u) - neg) ^ 0x80808080u;
}

template <int MODE> __device__ __forceinline__ int dot4(unsigned a, unsigned b, int c) {
    if constexpr (MODE == DOT) {
        int r;
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
        return r;
    } else {
#pragma unroll
        for (int i = 0; i < 4; i++) c += (int)(signed char)(a >> (8 * i)) * (int)(signed char)(b >> (8 * i));
        return c;
    }
}
__device__ __forceinline__ void mma_s8(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ int find_piece(const lin_args &p, int &tile) {
    int i = 0;
    while (i + 1 < p.pieces && tile >= p.p[i + 1].first) i++;
    tile -= p.p[i].first;
    return i;
}

// The rows a block's token slots read and write.
struct tokens {
    int count, expert, first;
    const int *order;
    int map, used;
    __device__ __forceinline__ int out(int q) const { return map == MAP_DENSE ? first + q : order[first + q]; }
    __device__ __forceinline__ int in(int q) const {
        const int j = out(q);
        return map == MAP_ROW ? j / used : j;
    }
};
template <class ARGS> __device__ __forceinline__ bool find_tokens(const ARGS &p, int group, int width, tokens &t) {
    t.map = p.map; t.used = p.used; t.order = p.order;
    if (p.map == MAP_DENSE) {
        t.expert = 0; t.first = group * width; t.count = min(width, p.rows - t.first);
        return t.count > 0;
    }
    if (group >= *p.n_groups) return false;
    const expert_group g = p.groups[group];
    t.expert = g.expert; t.first = g.first; t.count = g.count;
    return true;
}

// A block computes TILE_ROWS outputs of one piece for up to TG rows of input.
// Every block sum is an exact int32 and is scaled before it is added, and the
// arithmetic of a row does not depend on the other rows of the batch.
template <int FMT, int MODE, int TG>
__global__ void __launch_bounds__(TILE_WARPS * 32) coded_kernel(const lin_args p) {
    __shared__ float act_rows[TG][TILE_ROWS];
    constexpr int BYTES = FMT == Q8 ? 16 : 8, SBYTES = FMT == Q8 ? 2 : 1, U = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
    int tile = blockIdx.x % p.tiles;
    const int group = blockIdx.x / p.tiles;
    tokens tok;
    if (!find_tokens(p, group, TG, tok)) return;
    const piece &m = p.p[find_piece(p, tile)];
    if (m.slot && (tok.expert = m.slot[tok.expert]) < 0) return;
    const int g16 = tile * TILE_WARPS + warp, blocks = m.k >> 5, row0 = g16 * 16;
    const bool live = row0 < m.n;
    if (live) {
        const uint8_t *wp = m.w + tok.expert * m.wm + ((int64_t)g16 * blocks * 32 + lane) * BYTES;
        const uint8_t *sp = m.s + tok.expert * m.sm + ((int64_t)g16 * blocks * 16 + g) * SBYTES;
        constexpr int NG = TG / 8;
        constexpr int SLOTS = MODE == MATRIX ? NG : TG;       // input rows whose codes this lane loads
        constexpr int SUMS = MODE == MATRIX ? 2 * NG : TG;    // input rows whose sums this lane keeps
        const int8_t *ap[SLOTS];
        const float *dp[SUMS];
        float acc[SUMS][2];
#pragma unroll
        for (int i = 0; i < SLOTS; i++) {
            const int q = MODE == MATRIX ? g + 8 * i : i;
            ap[i] = m.a + (int64_t)tok.in(q < tok.count ? q : 0) * m.k + 4 * t;
        }
#pragma unroll
        for (int i = 0; i < SUMS; i++) {
            const int q = MODE == MATRIX ? 2 * t + (i & 1) + 8 * (i >> 1) : i;
            dp[i] = m.d + (int64_t)tok.in(q < tok.count ? q : 0) * blocks;
            acc[i][0] = acc[i][1] = 0.0f;
        }
        const int slots = MODE == MATRIX ? NG : tok.count;
        // U tiles are requested before the first is used, so a warp has that many reads in flight.
        const auto step = [&](int kb, auto count) {
            constexpr int N = decltype(count)::value;
            unsigned w[N][4];
            [[maybe_unused]] unsigned b[N][MODE == MATRIX ? NG : 1][2];
            float s[N][2];
            [[maybe_unused]] float e[N][MODE == MATRIX ? SUMS : 1];
#pragma unroll
            for (int u = 0; u < N; u++) {
                const uint8_t *q = wp + (int64_t)(kb + u) * 32 * BYTES, *z = sp + (int64_t)(kb + u) * 16 * SBYTES;
                if constexpr (FMT == Q8) {
                    const uint4 v = *reinterpret_cast<const uint4 *>(q);
                    w[u][0] = v.x; w[u][1] = v.y; w[u][2] = v.z; w[u][3] = v.w;
                    s[u][0] = half_bits(reinterpret_cast<const unsigned short *>(z)[0]);
                    s[u][1] = half_bits(reinterpret_cast<const unsigned short *>(z)[8]);
                } else {
                    const uint2 v = *reinterpret_cast<const uint2 *>(q);
                    w[u][0] = v.x; w[u][1] = v.y;
                    s[u][0] = mx_scale(z[0]);
                    s[u][1] = mx_scale(z[8]);
                }
                if constexpr (MODE == MATRIX) {
#pragma unroll
                    for (int i = 0; i < NG; i++) {
                        const unsigned *c = reinterpret_cast<const unsigned *>(ap[i] + (kb + u) * 32);
                        b[u][i][0] = c[0]; b[u][i][1] = c[4];
                    }
#pragma unroll
                    for (int i = 0; i < SUMS; i++) e[u][i] = dp[i][kb + u];
                }
            }
#pragma unroll
            for (int u = 0; u < N; u++) {
                if constexpr (FMT == MX4) {
                    const unsigned lo = w[u][0], hi = w[u][1];
                    w[u][0] = mx_codes(lo); w[u][1] = mx_codes(hi); w[u][2] = mx_codes(lo >> 16); w[u][3] = mx_codes(hi >> 16);
                }
                if constexpr (MODE == MATRIX) {
#pragma unroll
                    for (int i = 0; i < NG; i++) {
                        int c[4];
                        mma_s8(c, w[u], b[u][i][0], b[u][i][1]); // rows g, g and g+8, g+8; inputs 2t, 2t+1
#pragma unroll
                        for (int j = 0; j < 4; j++)
                            acc[2 * i + (j & 1)][j >> 1] = __fmaf_rn((float)c[j], __fmul_rn(s[u][j >> 1], e[u][2 * i + (j & 1)]), acc[2 * i + (j & 1)][j >> 1]);
                    }
                } else {
                    for (int i = 0; i < slots; i++) {
                        const unsigned *c = reinterpret_cast<const unsigned *>(ap[i] + (kb + u) * 32);
                        const unsigned b0 = c[0], b1 = c[4];
                        const float dd = dp[i][kb + u];
#pragma unroll
                        for (int j = 0; j < 2; j++) {
                            int v = dot4<MODE>(w[u][2 + j], b1, dot4<MODE>(w[u][j], b0, 0));
                            v += __shfl_xor_sync(0xffffffffu, v, 1);
                            v += __shfl_xor_sync(0xffffffffu, v, 2);
                            acc[i][j] = __fmaf_rn((float)v, __fmul_rn(s[u][j], dd), acc[i][j]);
                        }
                    }
                }
            }
        };
        int kb = 0;
        for (; kb + U <= blocks; kb += U) step(kb, std::integral_constant<int, U>());
        for (; kb < blocks; kb++) step(kb, std::integral_constant<int, 1>());

#pragma unroll
        for (int i = 0; i < SUMS; i++) {
            const int q = MODE == MATRIX ? 2 * t + (i & 1) + 8 * (i >> 1) : i;
            if (q >= tok.count || (MODE != MATRIX && (i & 3) != t)) continue; // the lanes of a quad share sums
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int r = g + 8 * j;
                if (row0 + r >= m.n) continue;
                if (m.post == POST_NONE) m.y[tok.out(q) * m.ld + row0 + r] = acc[i][j];
                else act_rows[q][warp * 16 + r] = act(acc[i][j], p.clamp);
            }
        }
    }
    if (m.post == POST_NONE) return;
    __syncthreads();
    if (m.post == POST_ACT) {
        for (int i = threadIdx.x; i < tok.count * TILE_ROWS; i += blockDim.x) {
            const int r = tile * TILE_ROWS + i % TILE_ROWS;
            if (r < m.n) m.y[tok.out(i / TILE_ROWS) * m.ld + r] = act_rows[i / TILE_ROWS][i % TILE_ROWS];
        }
        return;
    }
    for (int i = warp; i < tok.count * (TILE_ROWS / 32); i += TILE_WARPS) {
        const int q = i / (TILE_ROWS / 32), half = i % (TILE_ROWS / 32), r = tile * TILE_ROWS + half * 32;
        if (r >= m.n) continue;
        float d;
        const int c = quantize32(act_rows[q][half * 32 + lane], d);
        const int o = tok.out(q);
        m.ya[(int64_t)o * m.n + r + lane] = (int8_t)c;
        if (lane == 0) m.yd[(int64_t)o * (m.n >> 5) + (r >> 5)] = d;
    }
}

// y = W x in binary32 for F32, F16 and BF16 matrices. A warp computes one
// output for up to TG rows. `type` is the GGUF number.
template <int TG> __global__ void float_kernel(const lin_args p, int type) {
    const piece &m = p.p[0];
    const int lane = threadIdx.x & 31, units = blockDim.x >> 5;
    const int tile = blockIdx.x % p.tiles, n = tile * units + (threadIdx.x >> 5);
    tokens tok;
    if (n >= m.n || !find_tokens(p, blockIdx.x / p.tiles, TG, tok)) return;
    const int64_t at = (int64_t)n * m.k;
    const uint8_t *w = m.w + tok.expert * m.wm;
    const float *x[TG];
    float acc[TG];
#pragma unroll
    for (int q = 0; q < TG; q++) { x[q] = m.x + (int64_t)tok.in(q < tok.count ? q : 0) * m.k; acc[q] = 0.0f; }
    const auto weight = [&](int k) {
        return type == 0 ? reinterpret_cast<const float *>(w)[at + k]
             : type == 1 ? half_bits(reinterpret_cast<const unsigned short *>(w)[at + k])
                         : bf16_bits(reinterpret_cast<const unsigned short *>(w)[at + k]);
    };
    int k = lane;
    for (; k + 96 < m.k; k += 128) { // the loads of 4 values first, so that they wait together
        float v[4], u[TG][4];
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = weight(k + 32 * i);
#pragma unroll
        for (int q = 0; q < TG; q++) if (q < tok.count)
#pragma unroll
            for (int i = 0; i < 4; i++) u[q][i] = x[q][k + 32 * i];
#pragma unroll
        for (int q = 0; q < TG; q++) if (q < tok.count)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[q] = __fmaf_rn(v[i], u[q][i], acc[q]);
    }
    for (; k < m.k; k += 32) {
        const float v = weight(k);
#pragma unroll
        for (int q = 0; q < TG; q++) if (q < tok.count) acc[q] = __fmaf_rn(v, x[q][k], acc[q]);
    }
#pragma unroll
    for (int q = 0; q < TG; q++) if (q < tok.count) {
        const float v = warp_sum(acc[q]);
        if (lane == 0) m.y[tok.out(q) * m.ld + n] = m.post == POST_NONE ? v : act(v, p.clamp);
    }
}

// x [rows, k] to codes and scales. A warp takes 32 values.
__global__ void quantize_kernel(const float *x, int8_t *a, float *d, int64_t blocks) {
    const int64_t b = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= blocks) return;
    float s;
    a[b * 32 + lane] = (int8_t)quantize32(x[b * 32 + lane], s);
    if (lane == 0) d[b] = s;
}

// Copies file rows (first..first+rows of the whole stack) into the tile layout.
template <int FMT> __global__ void repack_kernel(const uint8_t *raw, uint8_t *w, uint8_t *s, int64_t first, int64_t count, int blocks, int n) {
    constexpr int IN = FMT == Q8 ? 34 : 17;
    const int groups = (n + 15) / 16;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count * blocks; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t r = first + i / blocks, matrix = r / n;
        const int row = (int)(r % n), kb = (int)(i % blocks), g = row & 7, hi = (row >> 3) & 1;
        const int64_t tile = (matrix * groups + (row >> 4)) * blocks + kb;
        const uint8_t *in = raw + i * IN;
        if (FMT == Q8) {
            reinterpret_cast<unsigned short *>(s)[tile * 16 + (row & 15)] = (unsigned short)(in[0] | in[1] << 8);
            unsigned *o = reinterpret_cast<unsigned *>(w + tile * 512);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const uint8_t *c = in + 2 + 4 * j;
                o[(g * 4 + (j & 3)) * 4 + (j >> 2) * 2 + hi] = c[0] | c[1] << 8 | c[2] << 16 | (unsigned)c[3] << 24;
            }
        } else {
            s[tile * 16 + (row & 15)] = in[0];
            unsigned *o = reinterpret_cast<unsigned *>(w + tile * 256);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                unsigned v = 0;
#pragma unroll
                for (int b = 0; b < 4; b++) {
                    const unsigned c = in[1 + 4 * j + b];
                    v |= (c & 15) << (4 * b) | (c >> 4) << (16 + 4 * b);
                }
                o[(g * 4 + j) * 2 + hi] = v;
            }
        }
    }
}
} // namespace mnc
