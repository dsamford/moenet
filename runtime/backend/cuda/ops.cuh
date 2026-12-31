// Everything of the CUDA backend except the matrix products. All arithmetic is
// binary32. A row's arithmetic never depends on the other rows of its batch,
// so a rollback leaves exactly the state that shorter batches would have left.
#pragma once
#include "linear.cuh"

namespace mnc {
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }

// The sum of one value per thread over the whole block, in a fixed order.
__device__ __forceinline__ float block_sum(float v, float *shared) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) s += shared[i];
    __syncthreads();
    return s;
}

struct vec { float *x; int8_t *a; float *d; }; // [rows, k], and the same quantized
__device__ __forceinline__ void put(const vec &o, int64_t row, int k, int e, float v) {
    o.x[row * k + e] = v;
    if (o.a) { // all 32 lanes hold one block
        float d;
        const int c = quantize32(v, d);
        o.a[row * k + e] = (int8_t)c;
        if ((e & 31) == 0) o.d[row * (k >> 5) + (e >> 5)] = d;
    }
}

__device__ __forceinline__ float stream_read(const float *x, const float *w, int S) {
    float v = 0.0f;
    for (int s = 0; s < S; s++) v = __fmaf_rn(x[s], w[s], v);
    return v;
}

// X = mix X + write (y + y2), then out[i] = rms(X read[i], norm[i]). Either part may be absent. A block a row.
struct resid_args {
    const float *from;          // [rows, E*S]
    float *X;
    const float *mix, *write, *y, *y2;
    int64_t ld, ld2;
    int reads;
    const float *read[2], *norm[2];
    vec out[2];
    int E, S;
    float eps;
};
__global__ void resid_kernel(const resid_args p) {
    __shared__ float part[32];
    const int64_t row = blockIdx.x;
    const float *from = p.from + row * p.E * p.S;
    float *X = p.X + row * p.E * p.S;
    if (p.y) for (int e = threadIdx.x; e < p.E; e += blockDim.x) {
        const float y = p.y2 ? p.y[row * p.ld + e] + p.y2[row * p.ld2 + e] : p.y[row * p.ld + e];
        float n[8];
        for (int s = 0; s < p.S; s++) {
            n[s] = p.write[s] * y;
            for (int i = 0; i < p.S; i++) n[s] = __fmaf_rn(p.mix[s * p.S + i], from[e * p.S + i], n[s]);
        }
        for (int s = 0; s < p.S; s++) X[e * p.S + s] = n[s];
    }
    if (p.y) from = X;
    for (int i = 0; i < p.reads; i++) {
        const auto value = [&](int e) { return stream_read(from + e * p.S, p.read[i], p.S); };
        float ss = 0.0f;
        for (int e = threadIdx.x; e < p.E; e += blockDim.x) { const float v = value(e); ss = __fmaf_rn(v, v, ss); }
        ss = block_sum(ss, part);
        const float r = 1.0f / sqrtf(ss / (float)p.E + p.eps);
        for (int e = threadIdx.x; e < p.E; e += blockDim.x)
            put(p.out[i], row, p.E, e, value(e) * r * p.norm[i][e]); // E is a multiple of 32: whole warps
    }
}

// out = norm(x, w, b), and its quantized form. A block a row.
struct layernorm_args { const float *x; int64_t ld; const float *w, *b; vec out; __half *half; int n; float eps; };
__global__ void layernorm_kernel(const layernorm_args p) {
    __shared__ float part[32];
    const int64_t row = blockIdx.x;
    const float *x = p.x + row * p.ld;
    float s = 0.0f;
    for (int e = threadIdx.x; e < p.n; e += blockDim.x) s += x[e];
    const float mean = block_sum(s, part) / (float)p.n;
    s = 0.0f;
    for (int e = threadIdx.x; e < p.n; e += blockDim.x) { const float v = x[e] - mean; s = __fmaf_rn(v, v, s); }
    const float r = 1.0f / sqrtf(block_sum(s, part) / (float)p.n + p.eps);
    for (int e = threadIdx.x; e < p.n; e += blockDim.x) {
        const float v = (x[e] - mean) * r * p.w[e] + p.b[e];
        if (p.half) p.half[row * p.n + e] = __float2half_rn(v);
        else put(p.out, row, p.n, e, v);
    }
}

// ---- Recurrent mixer ------------------------------------------------------
struct rnn_args {
    const float *y;              // [rows, ld]: u = q | k | v, then gate, alpha, beta
    int64_t ld;
    int gate, alpha, beta;       // columns of y
    float *ring;                 // [columns, U] the inputs of the last rows
    float *m;                    // [rows, U]
    float *o;                    // [rows, H*V]
    float *state;                // [slots, H, V, D] after e rows in slot e % slots
    const float *conv, *a, *bias, *norm;
    vec out;
    int H, D, V, R, C, U, slots, columns, rows;
    uint32_t pos, base;          // rows below base count as zero
    float decay_min, eps;
};
__global__ void conv_kernel(const rnn_args p) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)p.rows * p.U) return;
    const int t = (int)(i / p.U), c = (int)(i % p.U);
    const int64_t at = (int64_t)p.pos + t;
    float s = 0.0f;
    for (int j = 0; j < p.C; j++) {
        const int64_t from = at - p.C + 1 + j;
        if (from < (int64_t)p.base) continue;
        const float u = from >= (int64_t)p.pos ? p.y[(from - p.pos) * p.ld + c] : p.ring[(from % p.columns) * p.U + c];
        s = __fmaf_rn(p.conv[(int64_t)c * p.C + j], u, s);
    }
    if (p.rows <= MNB_MAX_ROWS) p.ring[(at % p.columns) * p.U + c] = p.y[t * p.ld + c];
    p.m[i] = silu(s);
}
// Keeps the last `kept` rows of a larger batch. Runs after conv_kernel, because the ring is shorter than the batch and these
// rows replace some that it reads.
__global__ void ring_kernel(const rnn_args p, int kept) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)kept * p.U) return;
    const int64_t t = p.rows - kept + i / p.U, c = i % p.U;
    p.ring[((int64_t)p.pos + t) % p.columns * p.U + c] = p.y[t * p.ld + c];
}

// A warp carries one of the V rows of one head's state in registers, L values
// a lane, through all rows of the batch. After every row it is stored once more.
template <int L> __global__ void recur_kernel(const rnn_args p) {
    const int64_t unit = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (unit >= (int64_t)p.H * p.V) return;
    const int h = (int)(unit / p.V), i = (int)(unit % p.V), lane = threadIdx.x & 31;
    const auto slot = [&](uint32_t end) { return p.state + ((int64_t)(end % p.slots) * p.H * p.V + unit) * p.D + lane; };
    float M[L], z[L];
    const float *in = slot(p.pos);
#pragma unroll
    for (int j = 0; j < L; j++) M[j] = lane + 32 * j < p.D ? in[32 * j] : 0.0f;
    const auto unit_vector = [&](const float *v) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < L; j++) { z[j] = lane + 32 * j < p.D ? v[lane + 32 * j] : 0.0f; s = __fmaf_rn(z[j], z[j], s); }
        const float r = 1.0f / sqrtf(warp_sum(s) + 1e-6f);
#pragma unroll
        for (int j = 0; j < L; j++) z[j] *= r;
    };
    const auto product = [&] {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < L; j++) s = __fmaf_rn(M[j], z[j], s);
        return warp_sum(s);
    };
    for (int t = 0; t < p.rows; t++) {
        const float *y = p.y + t * p.ld, *m = p.m + (int64_t)t * p.U;
        const float x = y[p.alpha + h] + p.bias[h];
        float g = (x > 20.0f ? x : log1pf(expf(x))) * p.a[h];
        if (p.decay_min < 0.0f) g = fminf(fmaxf(g, p.decay_min), 0.0f);
        const float decay = expf(g);
#pragma unroll
        for (int j = 0; j < L; j++) M[j] *= decay;
        for (int r = 0; r < p.R; r++) {
            unit_vector(m + (int64_t)p.H * p.D * (1 + r) + h * p.D);
            const float v = m[(int64_t)p.H * p.D * (1 + p.R) + (int64_t)r * p.H * p.V + h * p.V + i];
            const float delta = sigmoid(y[p.beta + r * p.H + h]) * (v - product());
#pragma unroll
            for (int j = 0; j < L; j++) M[j] = __fmaf_rn(delta, z[j], M[j]);
        }
        unit_vector(m + h * p.D);
        const float o = product() / sqrtf((float)p.D);
        if (lane == 0) p.o[(int64_t)t * p.H * p.V + unit] = o * silu(y[p.gate + unit]);
        if (t + p.slots >= p.rows) {
            float *to = slot(p.pos + t + 1);
#pragma unroll
            for (int j = 0; j < L; j++) if (lane + 32 * j < p.D) to[32 * j] = M[j];
        }
    }
}
// rms over each head's V values. A warp a head and row.
__global__ void headnorm_kernel(const rnn_args p) {
    const int64_t unit = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (unit >= (int64_t)p.rows * p.H) return;
    const float *o = p.o + unit * p.V, *w = p.norm + (unit % p.H) * p.V;
    float s = 0.0f;
    for (int i = threadIdx.x & 31; i < p.V; i += 32) s = __fmaf_rn(o[i], o[i], s);
    const float r = 1.0f / sqrtf(warp_sum(s) / (float)p.V + p.eps);
    for (int i = threadIdx.x & 31; i < p.V; i += 32) p.out.x[unit * p.V + i] = o[i] * r * w[i];
}

// ---- Attention -------------------------------------------------------------
struct attn_args {
    const float *y;              // [rows, ld]: q | k | v | index key
    int64_t ld;
    int k, v;                    // columns of y
    const float *iq, *iw;        // [rows, G*I], [rows, G]
    __half *key, *value, *index; // [capacity, D], [capacity, D], [capacity, I]
    float *found;                // [tile rows, capacity] index scores
    int *pick;                   // [rows, top] positions, ascending, where a row has more than `top`
    float *w;                    // [rows, H, top] scores, then softmax weights
    float *part;                 // [rows, chunks, H, D]
    float *out;                  // [rows, H*D]
    int H, D, G, I, top, rows, row0, chunks;
    uint32_t pos;
    const int *counts;           // null, or for a check: keys of each row, all taken from `pick`
};
constexpr int CHUNK = 64;        // keys of one partial sum of values
constexpr int MAX_HEADS = 32;

__global__ void cache_kernel(const attn_args p) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)p.rows * p.D) return;
    const int64_t t = i / p.D, e = i % p.D, at = (p.pos + t) * p.D + e;
    p.key[at] = __float2half_rn(p.y[t * p.ld + p.k + e]);
    p.value[at] = __float2half_rn(p.y[t * p.ld + p.v + e]);
}

// The same for up to 4 index heads of 128 values, as the model has them. This runs over every position held, so its time grows
// with the length of the text: a warp reads each key once for 8 rows, whose queries it keeps in registers. Additions
// happen in the order of the general kernel below, so both give the same bits.
constexpr int FIND_ROWS = 8, FIND_HEADS = 4, FIND_KEYS = 64;
__global__ void find8_kernel(const attn_args p) {
    const int64_t n = (int64_t)p.pos + p.row0 + p.rows, unit = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int sets = (p.rows + FIND_ROWS - 1) / FIND_ROWS, lane = threadIdx.x & 31, first = (int)(unit % sets) * FIND_ROWS;
    const int64_t from = unit / sets * FIND_KEYS, to = min(n, from + FIND_KEYS);
    if (from >= n) return;
    float q[FIND_ROWS][FIND_HEADS][4], w = 0.0f;
#pragma unroll
    for (int r = 0; r < FIND_ROWS; r++)
#pragma unroll
        for (int g = 0; g < FIND_HEADS; g++) {
            const bool used = first + r < p.rows && g < p.G;
            const float *from_q = p.iq + ((int64_t)(p.row0 + first + r) * p.G + g) * p.I;
#pragma unroll
            for (int i = 0; i < 4; i++) q[r][g][i] = used && i * 32 + lane < p.I ? from_q[i * 32 + lane] : 0.0f;
        }
    // After the sums below, lane l holds value `mine`: bit b of the lane chose the upper half at step b.
    const int mine = (lane & 1) << 4 | (lane & 2) << 2 | (lane & 4) | (lane & 8) >> 2 | (lane & 16) >> 4, r = mine / FIND_HEADS, g = mine % FIND_HEADS;
    if (first + r < p.rows && g < p.G) w = p.iw[(int64_t)(p.row0 + first + r) * p.G + g];
    const float norm = sqrtf((float)(p.G * p.I));
    float *out = p.found + (int64_t)(first + r) * n;
    for (int64_t c = from; c < to; c++) {
        const __half *key = p.index + c * p.I;
        float k[4], z[FIND_ROWS * FIND_HEADS];
#pragma unroll
        for (int i = 0; i < 4; i++) k[i] = i * 32 + lane < p.I ? __half2float(key[i * 32 + lane]) : 0.0f;
#pragma unroll
        for (int j = 0; j < FIND_ROWS * FIND_HEADS; j++) {
            z[j] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; i++) z[j] = __fmaf_rn(q[j / FIND_HEADS][j % FIND_HEADS][i], k[i], z[j]);
        }
#pragma unroll
        for (int b = 0; b < 5; b++) {
            const int half = 16 >> b;
            const bool upper = lane >> b & 1;
#pragma unroll
            for (int i = 0; i < half; i++) z[i] = (upper ? z[i + half] : z[i]) + __shfl_xor_sync(0xffffffffu, upper ? z[i] : z[i + half], 1 << b);
        }
        // Heads in order. Lanes of the same row differ in bits 4 and 3: head 0, 2 (bit 3), 1 (bit 4), 3.
        const float v = fmaxf(0.0f, z[0]);
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < FIND_HEADS; h++) {
            const int from_lane = (lane & 7) | (h & 2) << 2 | (h & 1) << 4;
            const float a = __shfl_sync(0xffffffffu, w, from_lane), x = __shfl_sync(0xffffffffu, v, from_lane);
            if (h < p.G) s = __fmaf_rn(a, x, s);
        }
        if (g == 0 && first + r < p.rows && c <= (int64_t)p.pos + p.row0 + first + r) out[c] = s / norm + 0.0f; // + 0: no negative zero
    }
}
// score[c] = sum_h iw[h] max(0, iq[h] . I[c]) / sqrt(G I). A warp a row and position.
__global__ void find_kernel(const attn_args p) {
    const int64_t n = (int64_t)p.pos + p.row0 + p.rows, unit = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int64_t c = unit / p.rows, t = p.row0 + unit % p.rows;
    if (c >= n || c > (int64_t)p.pos + t) return;
    const __half *key = p.index + c * p.I;
    const float *q = p.iq + t * p.G * p.I;
    float z[MAX_HEADS], s = 0.0f;
    for (int g = 0; g < p.G; g++) z[g] = 0.0f;
    for (int e = threadIdx.x & 31; e < p.I; e += 32) {
        const float v = __half2float(key[e]);
        for (int g = 0; g < p.G; g++) z[g] = __fmaf_rn(q[g * p.I + e], v, z[g]);
    }
    for (int g = 0; g < p.G; g++) s = __fmaf_rn(p.iw[t * p.G + g], fmaxf(0.0f, warp_sum(z[g])), s);
    if ((threadIdx.x & 31) == 0) p.found[(t - p.row0) * n + c] = s / sqrtf((float)(p.G * p.I)) + 0.0f; // + 0: no negative zero
}

// The `top` largest scores of a row, ties to the lowest position, in ascending
// order of position. One block a row: four radix passes find the smallest
// score that is kept, then every thread writes the picks of its own stretch.
__device__ __forceinline__ unsigned ordered(float v) { const unsigned u = __float_as_uint(v); return u >> 31 ? ~u : u | 0x80000000u; }
__global__ void pick_kernel(const attn_args p) {
    __shared__ int bins[256];
    __shared__ int above[1025], equal[1025];
    const int t = p.row0 + blockIdx.x, tid = threadIdx.x, threads = blockDim.x;
    const int64_t n = (int64_t)p.pos + t + 1, stride = (int64_t)p.pos + p.row0 + p.rows;
    if (n <= p.top) return;
    const float *s = p.found + (int64_t)blockIdx.x * stride;
    const int64_t step = (n + threads - 1) / threads, from = min(n, tid * step), to = min(n, from + step);
    unsigned prefix = 0;
    int need = p.top;            // still to take among the scores that share the prefix
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) bins[tid] = 0;
        __syncthreads();
        for (int64_t c = from; c < to; c++) {
            const unsigned u = ordered(s[c]);
            if (shift == 24 || u >> (shift + 8) == prefix) atomicAdd(&bins[u >> shift & 255], 1);
        }
        __syncthreads();
        int b = 255, left = need;
        while (b > 0 && bins[b] < left) left -= bins[b--];
        need = left;
        prefix = prefix << 8 | (unsigned)b;
        __syncthreads();
    }
    int a = 0, q = 0;
    for (int64_t c = from; c < to; c++) { const unsigned u = ordered(s[c]); a += u > prefix; q += u == prefix; }
    above[tid] = a; equal[tid] = q;
    __syncthreads();
    if (tid == 0) {
        int x = 0, y = 0;
        for (int i = 0; i < threads; i++) {
            const int c = above[i], d = equal[i];
            above[i] = x; equal[i] = y;
            x += c; y += d;
        }
    }
    __syncthreads();
    // Picks before position c: all larger scores, and equal ones up to `need`.
    int larger = above[tid], same = equal[tid];
    int *out = p.pick + (int64_t)t * p.top;
    for (int64_t c = from; c < to; c++) {
        const unsigned u = ordered(s[c]);
        const bool take = u > prefix || (u == prefix && same < need);
        if (take) out[larger + min(same, need)] = (int)c;
        larger += u > prefix;
        same += u == prefix;
    }
}

__device__ __forceinline__ int64_t key_at(const attn_args &p, int t, int c) {
    return !p.counts && (int64_t)p.pos + t < p.top ? c : p.pick[(int64_t)t * p.top + c];
}
__device__ __forceinline__ int key_count(const attn_args &p, int t) {
    return p.counts ? p.counts[t] : (int)min((int64_t)p.top, (int64_t)p.pos + t + 1);
}

// Sums of 8 values over the 32 lanes: lane l < 8 gets the sum of value head8(l). Every step halves the values a lane holds.
__device__ __forceinline__ int head8(int lane) { return (lane & 1) << 2 | (lane & 2) | (lane & 4) >> 2; }
__device__ __forceinline__ float warp_sum8(float (&v)[8], int lane) {
#pragma unroll
    for (int b = 0; b < 3; b++) {
        const int n = 4 >> b;
        const bool upper = lane >> b & 1;
#pragma unroll
        for (int i = 0; i < n; i++) v[i] = (upper ? v[i + n] : v[i]) + __shfl_xor_sync(0xffffffffu, upper ? v[i] : v[i + n], 1 << b);
    }
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 8);
    return v[0] + __shfl_xor_sync(0xffffffffu, v[0], 16);
}
// Q[h] . K[c] / sqrt(D). A warp takes 8 heads and SCORE_KEYS keys of a row, and keeps its part of Q in registers:
// LANES values a head and thread, D <= 32 * LANES.
constexpr int SCORE_KEYS = 64;
template <int LANES> __global__ void score_kernel(const attn_args p) {
    const int unit = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int sets = (p.H + 7) / 8, ranges = (p.top + SCORE_KEYS - 1) / SCORE_KEYS;
    const int t = unit / (sets * ranges), h0 = unit % sets * 8, range = unit / sets % ranges;
    if (t >= p.rows) return;
    const int end = min(key_count(p, t), (range + 1) * SCORE_KEYS), mine = h0 + head8(lane & 7);
    const float *y = p.y + t * p.ld;
    float q[8][LANES];
#pragma unroll
    for (int h = 0; h < 8; h++)
#pragma unroll
        for (int i = 0; i < LANES; i++) { const int e = i * 32 + lane; q[h][i] = h0 + h < p.H && e < p.D ? y[(h0 + h) * p.D + e] : 0.0f; }
    const float r = 1.0f / sqrtf((float)p.D);
    float *out = p.w + ((int64_t)t * p.H + mine) * p.top;
    for (int c = range * SCORE_KEYS; c < end; c++) {
        const __half *key = p.key + key_at(p, t, c) * p.D;
        float k[LANES], z[8];
#pragma unroll
        for (int i = 0; i < LANES; i++) k[i] = i * 32 + lane < p.D ? __half2float(key[i * 32 + lane]) : 0.0f;
#pragma unroll
        for (int h = 0; h < 8; h++) {
            z[h] = 0.0f;
#pragma unroll
            for (int i = 0; i < LANES; i++) z[h] = __fmaf_rn(q[h][i], k[i], z[h]);
        }
        const float s = warp_sum8(z, lane) * r;
        if (lane < 8 && mine < p.H) out[c] = s;
    }
}

// Scores to weights, one head and row a block.
__global__ void softmax_kernel(const attn_args p) {
    __shared__ float part[32];
    const int t = blockIdx.x / p.H, n = key_count(p, t);
    float *w = p.w + (int64_t)blockIdx.x * p.top;
    float top = -INFINITY, s = 0.0f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) top = fmaxf(top, w[c]);
    top = warp_max(top);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = top;
    __syncthreads();
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) top = fmaxf(top, part[i]);
    __syncthreads();
    for (int c = threadIdx.x; c < n; c += blockDim.x) { w[c] = expf(w[c] - top); s += w[c]; }
    s = 1.0f / block_sum(s, part);
    for (int c = threadIdx.x; c < n; c += blockDim.x) w[c] *= s;
}
// The weighted values of CHUNK keys: a thread takes one of the D columns for all heads. The block first collects the
// weights of its keys, all heads of a key side by side.
__global__ void value_kernel(const attn_args p) {
    __shared__ float share[CHUNK][MAX_HEADS];
    const int t = blockIdx.x / p.chunks, chunk = blockIdx.x % p.chunks, first = chunk * CHUNK, n = min(key_count(p, t) - first, CHUNK);
    const float *w = p.w + (int64_t)t * p.H * p.top + first;
    float *out = p.part + ((int64_t)t * p.chunks + chunk) * p.H * p.D;
    for (int i = threadIdx.x; i < p.H * CHUNK; i += blockDim.x) if (i % CHUNK < n) share[i % CHUNK][i / CHUNK] = w[(int64_t)(i / CHUNK) * p.top + i % CHUNK];
    __syncthreads();
    for (int e = threadIdx.x; e < p.D; e += blockDim.x) {
        float o[MAX_HEADS];
#pragma unroll
        for (int h = 0; h < MAX_HEADS; h++) o[h] = 0.0f;
        for (int c = 0; c < n; c += 8) {
            float v[8]; // all loads first, so that they wait together
#pragma unroll
            for (int i = 0; i < 8; i++) v[i] = c + i < n ? __half2float(p.value[key_at(p, t, first + c + i) * p.D + e]) : 0.0f;
#pragma unroll
            for (int g = 0; g < MAX_HEADS; g += 8) if (g < p.H) {
#pragma unroll
                for (int i = 0; i < 8; i++) if (c + i < n)
#pragma unroll
                    for (int h = g; h < g + 8; h++) o[h] = __fmaf_rn(share[c + i][h], v[i], o[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < MAX_HEADS; h++) if (h < p.H) out[h * p.D + e] = o[h];
    }
}
__global__ void gather_kernel(const attn_args p) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, width = (int64_t)p.H * p.D;
    if (i >= p.rows * width) return;
    const int64_t t = i / width, e = i % width;
    float s = 0.0f;
    for (int c = 0; c < p.chunks; c++) s += p.part[(t * p.chunks + c) * width + e];
    p.out[i] = s;
}

// ---- Routing ----------------------------------------------------------------
struct route_args {
    const float *z;              // [rows, N] router outputs
    const float *bias;
    int *ids;                    // [rows, used] ascending
    float *w;                    // [rows, used]
    int *order;                  // [rows*used] jobs sorted by expert; job = row*used + i
    expert_group *groups;
    int *n_groups;
    float *part;                 // [jobs, L] expert outputs
    const float *norm;
    vec out;
    int N, used, L, rows, width; // width: most jobs in a group
    float scale, eps;
    bool logit_bias;
};
// Top corrected scores, ties to the lowest id. The selected weights always
// use sigmoid of the original raw logits. A block a row.
__global__ void route_kernel(const route_args p) {
    extern __shared__ float s[];
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, warps = blockDim.x >> 5;
    const float *z = p.z + (int64_t)t * p.N;
    for (int e = tid; e < p.N; e += blockDim.x) s[e] = fmaxf((p.logit_bias ? z[e] : sigmoid(z[e])) + p.bias[e], -FLT_MAX); // -INFINITY: taken
    int *ids = p.ids + (int64_t)t * p.used;
    float *w = p.w + (int64_t)t * p.used, *best = s + p.N; // best[warp]: the largest score a warp still has
    int *where = (int *)(best + warps);
    for (int i = 0; i < p.used; i++) {
        // The warps' best scores, then the best of those. Equal scores go to the lowest id.
        float v = -INFINITY;
        int id = p.N;
        __syncthreads();
        for (int e = tid; e < p.N; e += blockDim.x) if (s[e] > v) { v = s[e]; id = e; }
        const float top = warp_max(v);
        id = warp_min(v == top ? id : p.N);
        if ((tid & 31) == 0) { best[warp] = top; where[warp] = id; }
        __syncthreads();
        v = tid < warps ? best[tid] : -INFINITY;
        id = tid < warps ? where[tid] : p.N;
        if (tid < 32) {
            const float all = warp_max(v);
            id = warp_min(v == all ? id : p.N);
            if (tid == 0) { ids[i] = id; s[id] = -INFINITY; }
        }
    }
    __syncthreads();
    if (tid) return;
    for (int i = 1; i < p.used; i++) { // ascending ids
        const int id = ids[i];
        int k = i;
        while (k > 0 && ids[k - 1] > id) { ids[k] = ids[k - 1]; k--; }
        ids[k] = id;
    }
    float sum = 0.0f;
    for (int i = 0; i < p.used; i++) sum += w[i] = sigmoid(z[ids[i]]);
    const float r = p.scale / fmaxf(sum, 6.103515625e-5f);
    for (int i = 0; i < p.used; i++) w[i] *= r;
}
// Jobs of the same expert become groups of at most `width`, so that a weight is read once for all of them.
__global__ void group_kernel(const route_args p) {
    const int jobs = p.rows * p.used;
    extern __shared__ int rank[];    // [jobs] place in the order, then [jobs] first of a group
    int *head = rank + jobs;
    for (int j = threadIdx.x; j < jobs; j += blockDim.x) {
        const int e = p.ids[j];
        int before = 0, same = 0;
        for (int i = 0; i < jobs; i++) { const int f = p.ids[i]; before += f < e; same += f == e && i < j; }
        rank[j] = before + same;
        p.order[before + same] = j;
        head[before + same] = same % p.width == 0;
    }
    __syncthreads();
    if (threadIdx.x) return;
    int n = 0;
    for (int i = 0; i < jobs; i++) {
        if (head[i]) { p.groups[n].expert = p.ids[p.order[i]]; p.groups[n].first = i; p.groups[n++].count = 0; }
        p.groups[n - 1].count++;
    }
    *p.n_groups = n;
}
// Large batches: the same order and groups for any number of rows, in time proportional to the jobs. An expert occurs at most
// once per row, so one bit per expert and row holds a batch, and the bits before a job's row give its place among its expert's.
__global__ void mark_kernel(const route_args p, unsigned *bits, int words) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < p.rows * p.used) atomicOr(&bits[p.ids[j] * words + j / p.used / 32], 1u << (j / p.used % 32));
}
__global__ void plan_kernel(const route_args p, const unsigned *bits, int *start, int words) {
    extern __shared__ int job[];     // [N] jobs before each expert's, then [N] groups before
    int *group = job + p.N;
    for (int e = threadIdx.x; e < p.N; e += blockDim.x) {
        int c = 0;
        for (int w = 0; w < words; w++) c += __popc(bits[e * words + w]);
        start[e] = c;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int j = 0, g = 0;
        for (int e = 0; e < p.N; e++) {
            const int c = start[e];
            job[e] = j; group[e] = g;
            j += c; g += (c + p.width - 1) / p.width;
        }
        *p.n_groups = g;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < p.N; e += blockDim.x) {
        const int c = start[e];
        for (int k = 0, g = group[e]; k < c; k += p.width) p.groups[g++] = expert_group{e, job[e] + k, min(c - k, p.width)};
        start[e] = job[e];
    }
}
__global__ void place_jobs_kernel(const route_args p, const unsigned *bits, const int *start, int words) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.rows * p.used) return;
    const int e = p.ids[j], row = j / p.used;
    const unsigned *b = bits + e * words;
    int rank = __popc(b[row / 32] & ((1u << (row % 32)) - 1));
    for (int w = 0; w < row / 32; w++) rank += __popc(b[w]);
    p.order[start[e] + rank] = j;
}
// z = sum_i w[i] part[i], then rms(z, norm). A block a row.
__global__ void combine_kernel(const route_args p) {
    __shared__ float sum[32];
    const int64_t t = blockIdx.x;
    const float *part = p.part + t * p.used * p.L, *w = p.w + t * p.used;
    const auto value = [&](int e) {
        float v = 0.0f;
        for (int i = 0; i < p.used; i++) v = __fmaf_rn(w[i], part[(int64_t)i * p.L + e], v);
        return v;
    };
    float s = 0.0f;
    for (int e = threadIdx.x; e < p.L; e += blockDim.x) { const float v = value(e); s = __fmaf_rn(v, v, s); }
    const float r = 1.0f / sqrtf(block_sum(s, sum) / (float)p.L + p.eps);
    for (int e = threadIdx.x; e < p.L; e += blockDim.x) put(p.out, t, p.L, e, value(e) * r * p.norm[e]);
}

// ---- Only for mnb_segment_check: steps that decoding fuses into larger kernels ----
__global__ void act_kernel(const float *x, float *y, int64_t n, float clamp) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = act(x[i], clamp);
}
__global__ void read_kernel(const float *x, const float *w, float *y, int64_t n, int S) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = stream_read(x + i * S, w, S);
}
__global__ void half_kernel(const float *x, __half *y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(x[i]);
}
} // namespace mnc
