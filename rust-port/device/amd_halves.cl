// Two cards run every block together. Each owns half of the hidden channels
// and leaves partial sums in page-locked host memory that both can address.
// A producer launches with a = shared memory and w = its arena, a consumer
// with a = its arena and w = shared memory. Both cards add the same halves
// in the same order, so their residuals stay bit-identical.

// [from, to, words]. One group per MN_WIDTH words.
MN_ENTRY void half_copy(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint i = (uint)get_group_id(0) * MN_WIDTH + MN_LANE;
    if (i < p[2]) a[p[1] + i] = w[p[0] + i];
}

// [products, probabilities, to, latent]. One group per row. The ordered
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
    }
}

// [y, more, to, width, first]. One group per row. `more` holds only this
// card's width / 2 output columns of the latent projection, from `first`.
MN_ENTRY void half_forward(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint row = (uint)get_group_id(0), width = p[3], own = width / 2u;
    for (uint e = MN_LANE; e < width; e += MN_WIDTH) {
        float y = as_float(w[p[0] + row * width + e]);
        if (e >= p[4] && e - p[4] < own) y += as_float(w[p[1] + row * own + e - p[4]]);
        a[p[2] + row * width + e] = as_uint(y);
    }
}

// [first half, second half, norm, output, latent]. Exactly 256 threads, one
// group per row. The normalization of combine(), after the last addition.
static inline __attribute__((always_inline)) void half_normalize(
    __global uint *a, __global const uint *w, __private const uint *p, __local float *s) {
    uint tid = MN_LANE, gid = (uint)get_group_id(0), dim = MN_WIDTH, latent = p[4];
    uint at = gid * latent;
    float sq = 0.0f;
    for (uint e = tid; e < latent; e += dim) {
        float v = as_float(w[p[0] + at + e]) + as_float(w[p[1] + at + e]);
        a[p[3] + at + e] = as_uint(v);
        sq = fma(v, v, sq);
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

// [residual, mix, write, first half, second half, width]. One group per
// row. resid_write() with its input added from both cards.
static inline __attribute__((always_inline)) void half_commit(
    __global uint *a, __global const uint *w, __private const uint *p) {
    uint tid = MN_LANE, gid = (uint)get_group_id(0), dim = MN_WIDTH, width = p[5];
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
