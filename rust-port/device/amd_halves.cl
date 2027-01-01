// Two cards run every block together. Each owns half of the hidden channels
// and leaves partial sums in page-locked host memory that both can address.
// A producer launches with a = shared memory and w = its arena, a consumer
// with a = its arena and w = shared memory. Both cards add the same halves
// in the same order, so their residuals stay bit-identical.
//
// With the last parameter of a kernel set, each card also keeps its own half
// in its arena. A consumer then fetches only the other half from the host,
// and issues all those loads before it waits for the first one. A sum of two
// halves does not depend on their order, so the bits stay the same.
// The host checks the widths: 256 lanes times HALF_LATENT or HALF_STEPS.
#define HALF_LATENT 3u
#define HALF_STEPS 12u

static inline __attribute__((always_inline)) void half_fetch(
    const __global uint *w, uint from, uint steps, __private float *x) {
#pragma unroll
    for (uint i = 0u; i < steps; ++i) x[i] = as_float(w[from + i * 256u + MN_LANE]);
}

// [from, to, words]. One group per MN_WIDTH words.
MN_ENTRY void half_copy(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint i = (uint)get_group_id(0) * MN_WIDTH + MN_LANE;
    if (i < p[2]) a[p[1] + i] = w[p[0] + i];
}

// [products, probabilities, to, latent, own, keep]. One group per row. The ordered
// weighted sum of the ten experts, without combine()'s normalization.
MN_ENTRY void half_experts(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint row = (uint)get_group_id(0), latent = p[3];
    uint weights = p[1] + row * 10u, part = p[0] + row * 10u * latent;
    for (uint e = MN_LANE; e < latent; e += MN_WIDTH) {
        float v = 0.0f;
        for (uint i = 0u; i < 10u; ++i) {
            v = fma(as_float(w[weights + i]), as_float(w[part + i * latent + e]), v);
        }
        a[p[2] + row * latent + e] = as_uint(v);
        if (p[5] != 0u) ((__global uint *)w)[p[4] + row * latent + e] = as_uint(v);
    }
}

// [y, more, to, width, first, keep]. One group per row. `more` holds only this
// card's width / 2 output columns of the latent projection, from `first`.
MN_ENTRY void half_forward(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint row = (uint)get_group_id(0), width = p[3], own = width / 2u;
    for (uint e = MN_LANE; e < width; e += MN_WIDTH) {
        float y = as_float(w[p[0] + row * width + e]);
        if (e >= p[4] && e - p[4] < own) y += as_float(w[p[1] + row * own + e - p[4]]);
        a[p[2] + row * width + e] = as_uint(y);
        if (p[5] != 0u) ((__global uint *)w)[p[0] + row * width + e] = as_uint(y);
    }
}

// [first half, second half, norm, output, latent, -, -, near]. With `near`,
// p[0] is the other card's half and p[1] this card's, in the arena. Exactly 256 threads, one
// group per row. The normalization of combine(), after the last addition.
static inline __attribute__((always_inline)) void half_normalize(
    __global uint *a, __global const uint *w, __private const uint *p, __local float *s) {
    uint tid = MN_LANE, gid = (uint)get_group_id(0), dim = MN_WIDTH, latent = p[4];
    uint at = gid * latent;
    float sq = 0.0f;
    if (p[7] != 0u) {
        float far[HALF_LATENT];
        half_fetch(w, p[0] + at, HALF_LATENT, far);
#pragma unroll
        for (uint i = 0u; i < HALF_LATENT; ++i) {
            uint e = at + i * 256u + tid;
            float v = far[i] + as_float(a[p[1] + e]);
            a[p[3] + e] = as_uint(v);
            sq = fma(v, v, sq);
        }
    } else {
        for (uint e = tid; e < latent; e += dim) {
            float v = as_float(w[p[0] + at + e]) + as_float(w[p[1] + at + e]);
            a[p[3] + at + e] = as_uint(v);
            sq = fma(v, v, sq);
        }
    }
    float inv = 1.0f / sqrt(resid_sum(a, w, p, s, tid, gid, dim, sq) / (float)latent + 1.0e-5f);
    for (uint e = tid; e < latent; e += dim) {
        a[p[3] + at + e] = as_uint(as_float(a[p[3] + at + e]) * inv * as_float(a[p[2] + e]));
    }
}

MN_ENTRY void half_norm(__global uint *a, __global const uint *w, mn_parameters params) {
    __local float s[MN_LOCAL_WORDS];
    half_normalize(a, w, params.words, s);
}

// [residual, mix, write, first half, second half, width, near]. One group
// per row. resid_write() with its input added from both cards. With `near`,
// p[3] is the other card's half and p[4] this card's, in the arena.
static inline __attribute__((always_inline)) void half_commit(
    __global uint *a, __global const uint *w, __private const uint *p) {
    uint tid = MN_LANE, gid = (uint)get_group_id(0), dim = MN_WIDTH, width = p[5];
    if (p[6] != 0u) {
        // resid_mix() for all columns of this lane, with every load first.
        float far[HALF_STEPS], own[HALF_STEPS], x[HALF_STEPS * 3u], m[9], k[3];
        half_fetch(w, p[3] + gid * width, HALF_STEPS, far);
        half_fetch(a, p[4] + gid * width, HALF_STEPS, own);
        uint at = p[0] + (gid * width + tid) * 3u;
#pragma unroll
        for (uint n = 0u; n < HALF_STEPS * 3u; ++n)
            x[n] = as_float(a[at + n / 3u * 768u + n % 3u]);
#pragma unroll
        for (uint n = 0u; n < 9u; ++n) m[n] = as_float(a[p[1] + n]);
#pragma unroll
        for (uint n = 0u; n < 3u; ++n) k[n] = as_float(a[p[2] + n]);
#pragma unroll
        for (uint n = 0u; n < HALF_STEPS; ++n) {
            float y = far[n] + own[n];
#pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                float v = k[j] * y;
                v = fma(m[j * 3u], x[n * 3u], v);
                v = fma(m[j * 3u + 1u], x[n * 3u + 1u], v);
                a[at + n * 768u + j] = as_uint(fma(m[j * 3u + 2u], x[n * 3u + 2u], v));
            }
        }
        return;
    }
    for (uint e = tid; e < width; e += dim) {
        uint i = gid * width + e, src = p[0] + i * 3u;
        float y = as_float(w[p[3] + i]) + as_float(w[p[4] + i]);
        float x0 = as_float(a[src]), x1 = as_float(a[src + 1u]), x2 = as_float(a[src + 2u]);
        a[src] = as_uint(resid_mix(a, w, p, 0, tid, gid, dim, 0u, y, x0, x1, x2));
        a[src + 1u] = as_uint(resid_mix(a, w, p, 0, tid, gid, dim, 1u, y, x0, x1, x2));
        a[src + 2u] = as_uint(resid_mix(a, w, p, 0, tid, gid, dim, 2u, y, x0, x1, x2));
    }
}

MN_ENTRY void half_write(__global uint *a, __global const uint *w, mn_parameters params) {
    half_commit(a, w, params.words);
}

// draft_pair() for embeddings in page-locked host memory: BF16, 3,072 wide,
// 256 threads, the same parameters and bits. All loads from the host go out
// before the first wait.
MN_ENTRY void draft_far(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    __local float s[MN_LOCAL_WORDS];
    uint tid = MN_LANE, gid = (uint)get_group_id(0), dim = MN_WIDTH, width = p[5];
    uint row = gid / 2u, base = p[4] + gid * width, norm = p[2 + (gid & 1u)];
    float v[HALF_STEPS];
    if ((gid & 1u) != 0u) {
        half_fetch(a, p[1] + row * width, HALF_STEPS, v);
    } else {
        uint token = a[p[0] + row], x[HALF_STEPS];
        uint from = min(token, 262143u) * (width / 2u) + tid / 2u;
#pragma unroll
        for (uint i = 0u; i < HALF_STEPS; ++i) x[i] = w[from + i * 128u];
#pragma unroll
        for (uint i = 0u; i < HALF_STEPS; ++i) {
            v[i] = as_float(token < 262144u ? (x[i] >> ((tid & 1u) * 16u)) << 16 : 2143289344u);
        }
    }
    float sq = 0.0f;
#pragma unroll
    for (uint i = 0u; i < HALF_STEPS; ++i) sq = fma(v[i], v[i], sq);
    float inv = 1.0f / sqrt(resid_sum(a, w, p, s, tid, gid, dim, sq) / (float)width + 1.0e-5f);
#pragma unroll
    for (uint i = 0u; i < HALF_STEPS; ++i) {
        uint k = i * 256u + tid;
        a[base + k] = as_uint((v[i] * inv) * as_float(a[norm + k]));
    }
}
