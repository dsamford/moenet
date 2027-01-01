// The recurrence and the index scores for batches with many rows. Both do the calculation of the kernels in ops.cuh in the
// same order of additions, so the results have the same bits and a batch may use either.
//
// Origin: recur_wide_kernel is derived from gdp_scan_prompt_kernel of Basalt (MIT, Copyright (c) 2026 Jesús Gulfo, licence
// text in THIRD_PARTY_NOTICES.md). It keeps how state rows are spread over lanes, warps and blocks, so sums need 3 exchanges,
// not 5. The order of sums, the fetching of inputs and the stored states are Moenet's. Reading a stretch of keys once for many
// rows follows the idea of Strata's k_dsa_indexer_scores_fast (MIT), which calculates in BF16. No code of Strata is in here.
#pragma once
#include "ops.cuh"

namespace mnc {
// ---- Recurrence ------------------------------------------------------------
constexpr int WIDE_D = 128, WIDE_WARPS = 4, WIDE_ROWS = 4 * WIDE_WARPS; // values of a state row, warps and state rows a block

// What recur_kernel calculates again for each of the V state rows, once: keys and queries of length 1, decays, betas and
// gates. They replace the raw values in p.m and p.y. A warp a vector.
__global__ void unit_kernel(const rnn_args p) {
    const int64_t i = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), each = (int64_t)p.H * (1 + p.R);
    if (i >= each * p.rows) return;
    float *v = p.m + i / each * p.U + i % each * WIDE_D + (threadIdx.x & 31), z[4], s = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) { z[j] = v[32 * j]; s = __fmaf_rn(z[j], z[j], s); }
    const float r = 1.0f / sqrtf(warp_sum(s) + 1e-6f);
#pragma unroll
    for (int j = 0; j < 4; j++) v[32 * j] = z[j] * r;
}
__global__ void factor_kernel(const rnn_args p) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int each = p.H * (p.V + 1 + p.R);
    if (i >= (int64_t)p.rows * each) return;
    float *y = const_cast<float *>(p.y) + i / each * p.ld;
    int c = (int)(i % each);
    if (c < p.H * p.V) { y[p.gate + c] = silu(y[p.gate + c]); return; }
    c -= p.H * p.V;
    if (c >= p.H) { c -= p.H; y[p.beta + c] = sigmoid(y[p.beta + c]); return; }
    const float x = y[p.alpha + c] + p.bias[c];
    float g = (x > 20.0f ? x : log1pf(expf(x))) * p.a[c];
    if (p.decay_min < 0.0f) g = fminf(fmaxf(g, p.decay_min), 0.0f);
    y[p.alpha + c] = expf(g);
}

// Lanes 4 g .. 4 g + 3 of recur_kernel in one lane: element [j][l] is value 32 j + 4 g + l.
struct wide_vector { float4 j[4]; };
__device__ __forceinline__ wide_vector wide_load(const float *v, int g) {
    wide_vector r;
#pragma unroll
    for (int j = 0; j < 4; j++) r.j[j] = *reinterpret_cast<const float4 *>(v + 32 * j + 4 * g);
    return r;
}
__device__ __forceinline__ float wide_product(const wide_vector &a, const wide_vector &b) {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        x = __fmaf_rn(a.j[j].x, b.j[j].x, x); y = __fmaf_rn(a.j[j].y, b.j[j].y, y);
        z = __fmaf_rn(a.j[j].z, b.j[j].z, z); w = __fmaf_rn(a.j[j].w, b.j[j].w, w);
    }
    float s = (x + y) + (z + w); // the first two steps of warp_sum
#pragma unroll
    for (int i = 1; i < 8; i <<= 1) s += __shfl_xor_sync(0xffffffffu, s, i);
    return s;
}
template <int R> struct wide_input { wide_vector q, k[R]; float v[R], beta[R], decay, gate; };

// A warp carries 4 of the V rows of one head's state through all rows of the batch. The next row's inputs are read while
// this one is calculated. After every row that a rollback can return to, the state is stored.
template <int R> __global__ void __launch_bounds__(32 * WIDE_WARPS) recur_wide_kernel(const rnn_args p) {
    const int lane = threadIdx.x & 31, g = lane & 7, per = p.V / WIDE_ROWS;
    const int h = blockIdx.x / per, i = blockIdx.x % per * WIDE_ROWS + (threadIdx.x >> 5) * 4 + (lane >> 3), unit = h * p.V + i;
    const auto slot = [&](uint32_t end) { return p.state + ((int64_t)(end % p.slots) * p.H * p.V + unit) * WIDE_D; };
    wide_vector M = wide_load(slot(p.pos), g);
    const float root = sqrtf((float)WIDE_D);
    const auto read = [&](int t) {
        wide_input<R> n;
        const float *y = p.y + t * p.ld, *m = p.m + (int64_t)t * p.U;
        n.q = wide_load(m + h * WIDE_D, g);
#pragma unroll
        for (int r = 0; r < R; r++) {
            n.k[r] = wide_load(m + ((int64_t)p.H * (1 + r) + h) * WIDE_D, g);
            n.v[r] = m[(int64_t)p.H * WIDE_D * (1 + R) + (int64_t)r * p.H * p.V + unit];
            n.beta[r] = y[p.beta + r * p.H + h];
        }
        n.decay = y[p.alpha + h]; n.gate = y[p.gate + unit];
        return n;
    };
    const auto step = [&](const wide_input<R> &n, int t) {
#pragma unroll
        for (int j = 0; j < 4; j++) { M.j[j].x *= n.decay; M.j[j].y *= n.decay; M.j[j].z *= n.decay; M.j[j].w *= n.decay; }
#pragma unroll
        for (int r = 0; r < R; r++) {
            const float delta = n.beta[r] * (n.v[r] - wide_product(M, n.k[r]));
#pragma unroll
            for (int j = 0; j < 4; j++) {
                M.j[j].x = __fmaf_rn(delta, n.k[r].j[j].x, M.j[j].x); M.j[j].y = __fmaf_rn(delta, n.k[r].j[j].y, M.j[j].y);
                M.j[j].z = __fmaf_rn(delta, n.k[r].j[j].z, M.j[j].z); M.j[j].w = __fmaf_rn(delta, n.k[r].j[j].w, M.j[j].w);
            }
        }
        const float o = wide_product(M, n.q) / root;
        if (g == 0) p.o[(int64_t)t * p.H * p.V + unit] = o * n.gate;
        if (t + p.slots >= p.rows) {
            float *to = slot(p.pos + t + 1);
#pragma unroll
            for (int j = 0; j < 4; j++) *reinterpret_cast<float4 *>(to + 32 * j + 4 * g) = M.j[j];
        }
    };
    wide_input<R> even = read(0), odd;
    for (int t = 0; t < p.rows; t += 2) {
        if (t + 1 < p.rows) odd = read(t + 1);
        step(even, t);
        if (t + 1 >= p.rows) break;
        if (t + 2 < p.rows) even = read(t + 2);
        step(odd, t + 1);
    }
}
__host__ __device__ constexpr bool wide_recurrence(int D, int V, int R) { return D == WIDE_D && V % WIDE_ROWS == 0 && R == 3; }

// ---- Index scores ----------------------------------------------------------
// A block has the queries of 16 rows in shared memory and takes `stretch` keys, 64 at a time, so a key is read once for
// 16 rows. The next 64 keys are on their way while these are calculated. A thread calculates whole products for one row,
// 4 heads at a time, and 4 keys: no exchange between lanes.
constexpr int SEARCH_ROWS = 16, SEARCH_KEYS = 64, SEARCH_I = 128;
__host__ __device__ constexpr size_t tile_bytes(int G) { return ((size_t)SEARCH_ROWS * G + SEARCH_KEYS) * SEARCH_I * 4; }
__global__ void __launch_bounds__(256) find_tile_kernel(const attn_args p, int stretch) {
    extern __shared__ __align__(16) float room[];
    const int64_t n = (int64_t)p.pos + p.row0 + p.rows;
    const int sets = (p.rows + SEARCH_ROWS - 1) / SEARCH_ROWS, first = (int)(blockIdx.x % sets) * SEARCH_ROWS;
    const int64_t from = (int64_t)(blockIdx.x / sets) * stretch;
    if (from >= n) return;
    const int rows = min(SEARCH_ROWS, p.rows - first), tid = threadIdx.x, mine = tid & 15, part = tid >> 4; // 16 rows x 16 groups of keys
    float *Q = room, *K = room + (size_t)SEARCH_ROWS * p.G * SEARCH_I;
#pragma unroll 4
    for (int i = tid; i < SEARCH_ROWS * p.G * SEARCH_I / 4; i += 256) {
        const int vector = i / (SEARCH_I / 4), row = vector / p.G, e = i % (SEARCH_I / 4) * 4;
        reinterpret_cast<float4 *>(Q)[i] = row < rows && e < p.I ?
            *reinterpret_cast<const float4 *>(p.iq + ((int64_t)(p.row0 + first) * p.G + vector) * p.I + e) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    uint4 next[4]; // 8 halves each
    const auto read = [&](int64_t at) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = tid + 256 * j, e = i % (SEARCH_I / 8) * 8;
            const int64_t c = at + i / (SEARCH_I / 8);
            next[j] = c < n && e < p.I ? *reinterpret_cast<const uint4 *>(p.index + c * p.I + e) : make_uint4(0, 0, 0, 0);
        }
    };
    const auto keep = [&] {
        const auto two = [](unsigned v) { return make_float2(half_bits(v & 0xffff), half_bits(v >> 16)); };
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 a = two(next[j].x), b = two(next[j].y), c = two(next[j].z), d = two(next[j].w);
            float4 *to = reinterpret_cast<float4 *>(K) + 2 * (tid + 256 * j);
            to[0] = make_float4(a.x, a.y, b.x, b.y); to[1] = make_float4(c.x, c.y, d.x, d.y);
        }
    };
    read(from);
    const float norm = sqrtf((float)(p.G * p.I));
    const float *weights = p.iw + (int64_t)(p.row0 + first + mine) * p.G;
    const int64_t row = first + mine, last = (int64_t)p.pos + p.row0 + row; // the last key that this row sees
    const int64_t to = min(n, from + stretch);
    for (int64_t at = from; at < to; at += SEARCH_KEYS) {
        __syncthreads(); // everybody is done with the keys before
        keep();
        if (at + SEARCH_KEYS < to) read(at + SEARCH_KEYS);
        __syncthreads();
        if (mine >= rows || at + 4 * part > last) continue;
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int h0 = 0; h0 < p.G; h0 += 4) {
            const int heads = min(4, p.G - h0);
            float a[16], b[16], c[16]; // sums of 1, 2 and 4 groups that wait for their partner; c is the result
#pragma unroll
            for (int m = 0; m < 8; m++) {
                float4 q[4][4], k[4][4], z[16];
#pragma unroll
                for (int j = 0; j < 4; j++)
#pragma unroll
                    for (int x = 0; x < 4; x++) {
                        q[x][j] = x < heads ? *reinterpret_cast<const float4 *>(Q + (mine * p.G + h0 + x) * SEARCH_I + 32 * j + 4 * m) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        k[x][j] = *reinterpret_cast<const float4 *>(K + (4 * part + x) * SEARCH_I + 32 * j + 4 * m);
                    }
#pragma unroll
                for (int x = 0; x < 16; x++) {
                    z[x] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float4 &u = q[x >> 2][j], &v = k[x & 3][j];
                        z[x].x = __fmaf_rn(u.x, v.x, z[x].x); z[x].y = __fmaf_rn(u.y, v.y, z[x].y);
                        z[x].z = __fmaf_rn(u.z, v.z, z[x].z); z[x].w = __fmaf_rn(u.w, v.w, z[x].w);
                    }
                    float sum = (z[x].x + z[x].y) + (z[x].z + z[x].w); // pairs, as warp_sum adds the lanes
                    if (m & 1) {
                        sum = a[x] + sum;
                        if (m & 2) {
                            sum = b[x] + sum;
                            c[x] = m & 4 ? c[x] + sum : sum;
                        } else b[x] = sum;
                    } else a[x] = sum;
                }
            }
#pragma unroll
            for (int h = 0; h < 4; h++) if (h < heads)
#pragma unroll
                for (int x = 0; x < 4; x++) s[x] = __fmaf_rn(weights[h0 + h], fmaxf(0.0f, c[4 * h + x]), s[x]);
        }
#pragma unroll
        for (int x = 0; x < 4; x++) {
            const int64_t key = at + 4 * part + x;
            if (key <= last) p.found[row * n + key] = s[x] / norm + 0.0f; // + 0: no negative zero
        }
    }
}
} // namespace mnc
