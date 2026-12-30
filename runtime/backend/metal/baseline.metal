// Baseline kernels: 32-bit integers and binary32 only, for every Apple GPU with simdgroups of 32 (family 7 and later).
// Ported from ../sycl/baseline.hpp. SPDX-License-Identifier: MIT

// One run-time scale per 32 inputs. Rows from p.rows on get zero codes. With clamp > 0, act() comes first.
kernel void quantize(constant quantize_args &p [[buffer(0)]], device const float *x [[buffer(1)]], device uint *code [[buffer(2)]],
                     device float *scale [[buffer(3)]], AT) {
    const uint b = gid.x, r = gid.y;
    device uint *out = code + (ulong(b) * p.sb + ulong(r) * p.sr);
    device float *d_out = scale + (ulong(b) * p.db + ulong(r) * p.dr);
    if (r >= p.rows) {
        for (uint j = 0; j < 8; ++j) out[j] = 0;
        *d_out = 0.0f;
        return;
    }
    device const float *in = x + (ulong(r) * p.stride + b * MNB_BLOCK);
    float v[MNB_BLOCK], most = 0.0f;
    for (uint j = 0; j < MNB_BLOCK; ++j) {
        v[j] = p.clamp > 0.0f ? act(in[j], p.clamp) : in[j];
        most = fmax(most, fabs(v[j]));
    }
    const float q0 = most / 127.0f, d = q0 < 1.17549435e-38f ? 0.0f : q0, inv = d != 0.0f ? 1.0f / d : 0.0f;  // 2^-126
    for (uint j = 0; j < 8; ++j) {
        uint w = 0;
        for (uint i = 0; i < 4; ++i) w |= (uint(int(rint(v[j * 4 + i] * inv))) & 0xffu) << (8 * i);
        out[j] = w;
    }
    *d_out = d;
}

// ---- products ----

// One output and R rows per thread.
template <int R, bool F>
inline void product_body(constant product_args &p, device const uint *code, device const ushort *scale, device const uint *in, device const float *d,
                         device float *y, uint2 gid) {
    typedef typename sum_of<F>::type T;
    const uint o = gid.x, r0 = gid.y * R, tile = o / MNB_TILE, at = o % MNB_TILE, blocks = p.k / MNB_BLOCK;
    code += ulong(tile) * blocks * (MNB_TILE * 8) + at * 8;
    scale += ulong(tile) * blocks * MNB_TILE + at;
    float sum[R];
    for (int r = 0; r < R; ++r) sum[r] = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        T s[R];
        for (int r = 0; r < R; ++r) s[r] = 0;
        for (uint j = 0; j < 8; ++j) {
            const uint c = code[b * (MNB_TILE * 8) + j];
            for (int r = 0; r < R; ++r) s[r] += sum_of<F>::dot4(c, in[ulong(b) * p.sb + ulong(r0 + r) * p.sr + j]);
        }
        const float f = half_to_float(scale[b * MNB_TILE]);
        for (int r = 0; r < R; ++r) sum[r] = fma(float(s[r]), f * d[ulong(b) * p.db + ulong(r0 + r) * p.dr], sum[r]);
    }
    for (int r = 0; r < R; ++r) y[ulong(r0 + r) * p.stride + o] = sum[r];
}

#define PRODUCT(name, R, F)                                                                                                             \
    kernel void name(constant product_args &p [[buffer(0)]], device const uint *code [[buffer(1)]], device const ushort *scale [[buffer(2)]], \
                     device const uint *in [[buffer(3)]], device const float *d [[buffer(4)]], device float *y [[buffer(5)]], AT) {     \
        product_body<R, F>(p, code, scale, in, d, y, gid);                                                                              \
    }
PRODUCT(product_int_1, 1, false)
PRODUCT(product_int_2, 2, false)
PRODUCT(product_int_4, 4, false)
PRODUCT(product_int_8, 8, false)
PRODUCT(product_float_1, 1, true)
PRODUCT(product_float_2, 2, true)
PRODUCT(product_float_4, 4, true)
PRODUCT(product_float_8, 8, true)

// Pair gid.y multiplies expert ids[gid.y] with input row gid.y / share.
template <bool F>
inline void expert_body(constant expert_args &p, device const uchar *experts, device const uint *ids, device const uint *in, device const float *d,
                        device float *y, uint2 gid) {
    typedef typename sum_of<F>::type T;
    const uint n = gid.x, i = gid.y, row = i / p.share, tile = n / MNB_TILE, at = n % MNB_TILE, blocks = p.k / MNB_BLOCK;
    device const uchar *blob = experts + ulong(ids[i]) * p.blob;
    device const uint *code = (device const uint *) blob + (ulong(tile) * blocks * (MNB_TILE * 4) + at * 4);
    device const uchar *exps = blob + p.codes + (ulong(tile) * blocks * MNB_TILE + at);
    float sum = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uint *a = in + (ulong(b) * p.sb + ulong(row) * p.sr);
        T s = 0;
        for (uint j = 0; j < 4; ++j) {
            const uint c = code[b * (MNB_TILE * 4) + j];
            s += sum_of<F>::dot4(widen(c & 0x0f0f0f0fu), a[j]) + sum_of<F>::dot4(widen((c >> 4) & 0x0f0f0f0fu), a[4 + j]);
        }
        sum = fma(float(s), expert_scale(exps[b * MNB_TILE]) * d[ulong(b) * p.db + ulong(row) * p.dr], sum);
    }
    y[ulong(i) * p.n + n] = sum;
}

#define EXPERT(name, F)                                                                                                                      \
    kernel void name(constant expert_args &p [[buffer(0)]], device const uchar *experts [[buffer(1)]], device const uint *ids [[buffer(2)]], \
                     device const uint *in [[buffer(3)]], device const float *d [[buffer(4)]], device float *y [[buffer(5)]], AT) {          \
        expert_body<F>(p, experts, ids, in, d, y, gid);                                                                                      \
    }
EXPERT(expert_int, false)
EXPERT(expert_float, true)

// y = W x for binary32 weights stored as [K][n], in pieces of 128 inputs. part: [pieces][rows][n].
template <int R>
inline void dense_body(constant dense_args &p, device const float *w, device const float *x, device float *part, uint2 gid) {
    const uint from = gid.y * 128, to = min(from + 128, p.k);
    float sum[R];
    for (int r = 0; r < R; ++r) sum[r] = 0.0f;
    for (uint j = from; j < to; ++j) {
        const float v = w[ulong(j) * p.n + gid.x];
        for (int r = 0; r < R; ++r) sum[r] = fma(x[ulong(p.row0 + r) * p.k + j], v, sum[r]);
    }
    for (int r = 0; r < R; ++r) part[ulong(gid.y * p.rows + p.row0 + r) * p.n + gid.x] = sum[r];
}
#define DENSE(name, R)                                                                                                              \
    kernel void name(constant dense_args &p [[buffer(0)]], device const float *w [[buffer(1)]], device const float *x [[buffer(2)]], \
                     device float *part [[buffer(3)]], AT) {                                                                        \
        dense_body<R>(p, w, x, part, gid);                                                                                          \
    }
DENSE(dense_1, 1)
DENSE(dense_2, 2)
DENSE(dense_8, 8)

kernel void dense_sum(constant dense_args &p [[buffer(0)]], device const float *part [[buffer(1)]], device float *y [[buffer(2)]], AT) {
    float sum = 0.0f;
    for (uint c = 0; c < p.pieces; ++c) sum += part[ulong(c * p.rows + gid.y) * p.n + gid.x];
    y[ulong(gid.y) * p.stride + gid.x] = sum;
}

// x, or act(x) with clamp > 0, as contiguous rows of n values
kernel void copy_act(constant copy_args &p [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], AT) {
    const float v = x[ulong(gid.y) * p.stride + gid.x];
    y[ulong(gid.y) * p.n + gid.x] = p.clamp > 0.0f ? act(v, p.clamp) : v;
}

// ---- norms and residual streams ----

inline float read_streams(constant rms_args &p, device const float *in, uint e) {
    float v = 0.0f;
    for (uint s = 0; s < p.streams; ++s) v = fma(in[e * p.streams + s], p.read[s], v);
    return v;
}

// y = rms(X read, weight), one simdgroup per row. X holds `streams` interleaved values per element.
// Without a weight: y = X read, for the checks.
kernel void rms(constant rms_args &p [[buffer(0)]], device const float *x [[buffer(1)]], device const float *weight [[buffer(2)]],
                device float *y [[buffer(3)]], AT) {
    const uint r = group.y;
    device const float *in = x + ulong(r) * p.n * p.streams;
    device float *out = y + ulong(r) * p.n;
    if (!p.weighted) {
        for (uint e = lane; e < p.n; e += 32) out[e] = read_streams(p, in, e);
        return;
    }
    float sum = 0.0f;
    for (uint e = lane; e < p.n; e += 32) { const float v = read_streams(p, in, e); sum = fma(v, v, sum); }
    sum = simd_sum(sum);
    const float f = 1.0f / sqrt(sum / float(p.n) + p.eps);
    for (uint e = lane; e < p.n; e += 32) out[e] = read_streams(p, in, e) * f * weight[e];
}

kernel void norm(constant norm_args &p [[buffer(0)]], device const float *x [[buffer(1)]], device const float *weight [[buffer(2)]],
                 device const float *bias [[buffer(3)]], device float *y [[buffer(4)]], AT) {
    device const float *in = x + ulong(group.y) * p.stride;
    device float *out = y + ulong(group.y) * p.n;
    float sum = 0.0f;
    for (uint e = lane; e < p.n; e += 32) sum += in[e];
    const float mean = simd_sum(sum) / float(p.n);
    sum = 0.0f;
    for (uint e = lane; e < p.n; e += 32) sum = fma(in[e] - mean, in[e] - mean, sum);
    sum = simd_sum(sum);
    const float f = 1.0f / sqrt(sum / float(p.n) + p.eps);
    for (uint e = lane; e < p.n; e += 32) out[e] = fma((in[e] - mean) * f, weight[e], bias[e]);
}

// X[e,s] = sum_t mix[s,t] X[e,t] + write[s] y[e]
kernel void residual(constant residual_args &p [[buffer(0)]], device float *x [[buffer(1)]], device const float *y [[buffer(2)]], AT) {
    const ulong at = ulong(gid.y) * p.n + gid.x;
    device float *v = x + at * p.streams;
    const float add = y[at];
    float out[4];
    for (uint s = 0; s < p.streams; ++s) {
        out[s] = p.write[s] * add;
        for (uint t = 0; t < p.streams; ++t) out[s] = fma(p.mix[s * p.streams + t], v[t], out[s]);
    }
    for (uint s = 0; s < p.streams; ++s) v[s] = out[s];
}

// ---- routed feed-forward ----

// ids and weights of the `used` best experts per row, ids ascending; ties go to the lowest id. gate, score, pick: [rows][n].
kernel void route_score(constant route_args &p [[buffer(0)]], device const float *logits [[buffer(1)]], device const float *bias [[buffer(2)]],
                        device float *gate [[buffer(3)]], device float *score [[buffer(4)]], AT) {
    const float logit = logits[gid.y * p.stride + gid.x], v = sigmoid(logit);
    gate[gid.y * p.n + gid.x] = v;
    score[gid.y * p.n + gid.x] = (p.logit_bias ? logit : v) + bias[gid.x];
}
kernel void route_rank(constant route_args &p [[buffer(0)]], device const float *score [[buffer(1)]], device uint *pick [[buffer(2)]], AT) {
    device const float *s = score + gid.y * p.n;
    const float own = s[gid.x];
    uint better = 0;
    for (uint j = 0; j < p.n; ++j) better += s[j] > own || (s[j] == own && j < gid.x) ? 1u : 0u;
    pick[gid.y * p.n + gid.x] = better < p.used ? 1u : 0u;
}
kernel void route_list(constant route_args &p [[buffer(0)]], device const float *gate [[buffer(1)]], device const uint *pick [[buffer(2)]],
                       device uint *ids [[buffer(3)]], device float *weights [[buffer(4)]], AT) {
    const uint r = gid.y;
    uint at = 0;
    float sum = 0.0f;
    for (uint j = 0; j < p.n && at < p.used; ++j)
        if (pick[r * p.n + j]) {
            const float v = gate[r * p.n + j];
            ids[r * p.used + at] = j;
            weights[r * p.used + at++] = v;
            sum += v;
        }
    for (uint i = 0; i < p.used; ++i) weights[r * p.used + i] = weights[r * p.used + i] / fmax(sum, 6.103515625e-5f) * p.scale;  // 2^-14
}

// z = sum_i weights[i] y[i]
kernel void mix_experts(constant route_args &p [[buffer(0)]], device const float *y [[buffer(1)]], device const float *weights [[buffer(2)]],
                        device float *z [[buffer(3)]], AT) {
    float sum = 0.0f;
    for (uint i = 0; i < p.used; ++i) sum = fma(weights[gid.y * p.used + i], y[ulong(gid.y * p.used + i) * p.n + gid.x], sum);
    z[gid.y * p.n + gid.x] = sum;
}

kernel void add(constant copy_args &p [[buffer(0)]], device float *y [[buffer(1)]], device const float *x [[buffer(2)]], AT) {
    y[gid.y * p.n + gid.x] += x[gid.y * p.stride + gid.x];
}

// ---- attention ----

kernel void store_half(constant copy_args &p [[buffer(0)]], device const float *x [[buffer(1)]], device ushort *out [[buffer(2)]], AT) {
    out[ulong(gid.y) * p.n + gid.x] = ushort(float_to_half(x[ulong(gid.y) * p.stride + gid.x]));
}

// score[r][c] for c <= pos + r. One position per thread; its key is read once for R rows and H index heads.
template <int R, int H>
inline void score_body(constant score_args &p, device const float *iq, device const float *iw, device const ushort *keys, device float *score, uint2 gid) {
    const float f = 1.0f / sqrt(float(H * p.dim));
    const uint c = gid.x;
    device const ushort *k = keys + ulong(c) * p.dim;
    float sums[R][H];
    for (int r = 0; r < R; ++r) for (int h = 0; h < H; ++h) sums[r][h] = 0.0f;
    for (uint j = 0; j < p.dim; ++j) {
        const float v = half_to_float(k[j]);
        for (int r = 0; r < R; ++r) for (int h = 0; h < H; ++h) sums[r][h] = fma(iq[(p.row0 + r) * p.qs + h * p.dim + j], v, sums[r][h]);
    }
    for (int r = 0; r < R; ++r) {
        if (c > p.pos + p.row0 + r) continue;
        float sum = 0.0f;
        for (int h = 0; h < H; ++h) sum = fma(iw[(p.row0 + r) * p.ws + h] * f, fmax(sums[r][h], 0.0f), sum);
        score[ulong(p.row0 + r) * p.stride + c] = sum;
    }
}
#define SCORES(name, R, H)                                                                                                            \
    kernel void name(constant score_args &p [[buffer(0)]], device const float *iq [[buffer(1)]], device const float *iw [[buffer(2)]], \
                     device const ushort *keys [[buffer(3)]], device float *score [[buffer(4)]], AT) {                                \
        score_body<R, H>(p, iq, iw, keys, score, gid);                                                                                \
    }
SCORES(scores_1_2, 1, 2)
SCORES(scores_4_2, 4, 2)
SCORES(scores_1_4, 1, 4)
SCORES(scores_4_4, 4, 4)
SCORES(scores_1_8, 1, 8)
SCORES(scores_4_8, 4, 8)

// Keys keep the order of the scores; -0 and +0 are equal.
inline uint score_key(float v) {
    const uint u = as_type<uint>(v == 0.0f ? 0.0f : v);
    return u >> 31 ? ~u : u | 0x80000000u;
}

// The `top` best positions of every row in ascending order; ties go to the lowest position. Four rounds of 256-bin
// counting find the exact score at the cut, then one ordered pass writes the positions. One group of 256 threads per row.
kernel void select_top(constant select_args &p [[buffer(0)]], device const float *score [[buffer(1)]], device uint *picked [[buffer(2)]], AT) {
    GROUP_ARRAY(atomic_uint, bins, 256);
    GROUP_ARRAY(uint, above, 256);
    GROUP_ARRAY(uint, equal, 256);
    GROUP_ARRAY(uint, found, 2);
    const uint r = group.y, n = p.pos + r + 1;
    device uint *out = picked + ulong(r) * p.top;
    if (n <= p.top) {
        for (uint c = lid; c < n; c += 256) out[c] = c;
        return;
    }
    device const float *s = score + ulong(r) * p.stride;
    const uint each = (n + 255) / 256, from = min(lid * each, n), to = min(from + each, n);
    uint prefix = 0, need = p.top;  // the cut lies among keys with this prefix, at rank `need`
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&bins[lid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = from; c < to; ++c) {
            const uint k = score_key(s[c]);
            if (shift == 24 || (k >> (shift + 8)) == prefix) atomic_fetch_add_explicit(&bins[(k >> shift) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0) {
            uint left = need, digit = 0;
            for (int i = 255; i >= 0; --i) {
                const uint count = atomic_load_explicit(&bins[i], memory_order_relaxed);
                if (left <= count) { digit = uint(i); break; }
                left -= count;
            }
            found[0] = digit;
            found[1] = left;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = shift == 24 ? found[0] : prefix << 8 | found[0];
        need = found[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint more = 0, same = 0;
    for (uint c = from; c < to; ++c) {
        const uint k = score_key(s[c]);
        more += k > prefix ? 1u : 0u;
        same += k == prefix ? 1u : 0u;
    }
    above[lid] = more;
    equal[lid] = same;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint a = 0, e = 0;
    for (uint i = 0; i < lid; ++i) { a += above[i]; e += equal[i]; }
    for (uint c = from; c < to; ++c) {
        const uint k = score_key(s[c]);
        if (k > prefix) { out[a + min(e, need)] = c; ++a; }
        else if (k == prefix) { if (e < need) out[a + e] = c; ++e; }
    }
}

// Softmax attention over the picked positions with one shared key and value head. Every key and value is read once for
// all H heads. prob: [rows][top][H].
template <int H>
inline void attend_dot_body(constant attend_args &p, device const float *query, device const ushort *keys, device const uint *picked, device float *prob,
                            uint2 gid) {
    const uint r = gid.y, i = gid.x;
    if (i >= min(p.pos + r + 1, p.top)) return;
    device const ushort *k = keys + ulong(picked[r * p.top + i]) * p.dim;
    device const float *q = query + ulong(r) * p.qs;
    float sum[H];
    for (int h = 0; h < H; ++h) sum[h] = 0.0f;
    for (uint j = 0; j < p.dim; ++j) {
        const float v = half_to_float(k[j]);
        for (int h = 0; h < H; ++h) sum[h] = fma(q[h * p.dim + j], v, sum[h]);
    }
    const float f = 1.0f / sqrt(float(p.dim));
    for (int h = 0; h < H; ++h) prob[ulong(r * p.top + i) * H + h] = sum[h] * f;
}
// One simdgroup per row and head.
template <int H> inline void attend_softmax_body(constant attend_args &p, device float *all, uint g, uint lane) {
    const uint n = min(p.pos + g / H + 1, p.top);
    device float *v = all + (ulong(g / H) * p.top * H + g % H);
    float most = -INFINITY, sum = 0.0f;
    for (uint i = lane; i < n; i += 32) most = fmax(most, v[i * H]);
    most = simd_max(most);
    for (uint i = lane; i < n; i += 32) { const float e = precise::exp(v[i * H] - most); v[i * H] = e; sum += e; }
    sum = simd_sum(sum);
    for (uint i = lane; i < n; i += 32) v[i * H] /= sum;
}
template <int H>
inline void attend_sum_body(constant attend_args &p, device const float *all, device const ushort *values, device const uint *picked, device float *out,
                            uint2 gid) {
    const uint r = gid.y, j = gid.x, n = min(p.pos + r + 1, p.top);
    device const float *w = all + ulong(r) * p.top * H;
    float sum[H];
    for (int h = 0; h < H; ++h) sum[h] = 0.0f;
    for (uint i = 0; i < n; ++i) {
        const float v = half_to_float(values[ulong(picked[r * p.top + i]) * p.dim + j]);
        for (int h = 0; h < H; ++h) sum[h] = fma(w[i * H + h], v, sum[h]);
    }
    for (int h = 0; h < H; ++h) out[(r * H + h) * p.dim + j] = sum[h];
}
#define ATTEND(H)                                                                                                                                \
    kernel void attend_dot_##H(constant attend_args &p [[buffer(0)]], device const float *query [[buffer(1)]], device const ushort *keys [[buffer(2)]], \
                               device const uint *picked [[buffer(3)]], device float *prob [[buffer(4)]], AT) {                                  \
        attend_dot_body<H>(p, query, keys, picked, prob, gid);                                                                                   \
    }                                                                                                                                            \
    kernel void attend_softmax_##H(constant attend_args &p [[buffer(0)]], device float *prob [[buffer(1)]], AT) {                                \
        attend_softmax_body<H>(p, prob, group.y, lane);                                                                                          \
    }                                                                                                                                            \
    kernel void attend_sum_##H(constant attend_args &p [[buffer(0)]], device const float *prob [[buffer(1)]], device const ushort *values [[buffer(2)]], \
                               device const uint *picked [[buffer(3)]], device float *out [[buffer(4)]], AT) {                                   \
        attend_sum_body<H>(p, prob, values, picked, out, gid);                                                                                   \
    }
ATTEND(4)
ATTEND(16)
ATTEND(32)

// ---- recurrent mixer ----

// out = weight * rms norm over each head's values of o * silu(gate), or of o without a gate.
kernel void head_norm(constant head_norm_args &p [[buffer(0)]], device const float *o [[buffer(1)]], device const float *gate [[buffer(2)]],
                      device const float *weight [[buffer(3)]], device float *out [[buffer(4)]], AT) {
    const uint h = gid.x, r = gid.y, at = (r * p.heads + h) * p.n;
    float sum = 0.0f;
    for (uint v = 0; v < p.n; ++v) {
        const float x = p.gated ? o[at + v] * silu(gate[r * p.gs + h * p.n + v]) : o[at + v];
        out[at + v] = x;
        sum = fma(x, x, sum);
    }
    const float f = 1.0f / sqrt(sum / float(p.n) + p.eps);
    for (uint v = 0; v < p.n; ++v) out[at + v] = out[at + v] * f * weight[h * p.n + v];
}

// t = silu(convolution over the last `conv` rows of u). y: [rows][ys] starts with u; ring: rows of earlier batches.
kernel void recur_conv(constant recur_args &c [[buffer(0)]], device const float *y [[buffer(1)]], device const float *weight [[buffer(2)]],
                       device const float *ring [[buffer(3)]], device float *t [[buffer(4)]], AT) {
    const uint i = gid.x, r = gid.y, p = c.pos + r;
    float sum = 0.0f;
    for (uint j = 0; j < c.conv; ++j) {
        const uint back = c.conv - 1 - j;
        if (back > p) continue;
        const float v = back <= r ? y[(r - back) * c.ys + i] : ring[((p - back) % c.slots) * c.width + i];
        sum = fma(weight[j * c.width + i], v, sum);
    }
    t[r * c.width + i] = silu(sum);
}
kernel void recur_keep(constant recur_args &c [[buffer(0)]], device const float *y [[buffer(1)]], device float *ring [[buffer(2)]], AT) {
    ring[((c.pos + gid.y) % c.slots) * c.width + gid.x] = y[gid.y * c.ys + gid.x];
}
// 1 / length of q and of the keys of every step
kernel void recur_length(constant recur_args &c [[buffer(0)]], device const float *t [[buffer(1)]], device float *lens [[buffer(2)]], AT) {
    device const float *v = t + (gid.y * c.width + gid.x * c.key);
    float sum = 0.0f;
    for (uint j = 0; j < c.key; ++j) sum = fma(v[j], v[j], sum);
    lens[gid.y * c.heads * (1 + c.steps) + gid.x] = 1.0f / sqrt(sum + 1e-6f);
}
// One simdgroup per row of M; every thread holds key / 32 elements (at most 8).
kernel void recur_update(constant recur_args &c [[buffer(0)]], device const float *y [[buffer(1)]], device const float *t [[buffer(2)]],
                         device const float *lens [[buffer(3)]], device const float *a [[buffer(4)]], device const float *dt [[buffer(5)]],
                         device float *states [[buffer(6)]], device float *o [[buffer(7)]], AT) {
    const uint hv = group.y, h = hv / c.value, v = hv % c.value, vecs = c.heads * (1 + c.steps), each = c.key / 32;
    const ulong snap = ulong(c.heads) * c.value * c.key, cell = ulong(hv) * c.key;
    float m[8];
    for (uint e = 0; e < each; ++e) m[e] = states[ulong(c.pos % c.snaps) * snap + cell + e * 32 + lane];
    for (uint r = 0; r < c.rows; ++r) {
        device const float *in = t + ulong(r) * c.width;
        device const float *len = lens + r * vecs;
        device const float *own = y + ulong(r) * c.ys;
        float decay = softplus(own[c.at_alpha + h] + dt[h]) * a[h];
        if (c.decay_min < 0.0f) decay = clamp(decay, c.decay_min, 0.0f);
        const float keep = precise::exp(decay);
        for (uint e = 0; e < each; ++e) m[e] *= keep;
        for (uint i = 0; i < c.steps; ++i) {
            const uint kv = (1 + i) * c.heads + h;
            float k[8], sum = 0.0f;
            for (uint e = 0; e < each; ++e) { k[e] = in[kv * c.key + e * 32 + lane] * len[kv]; sum = fma(m[e], k[e], sum); }
            const float target = in[vecs * c.key + (i * c.heads + h) * c.value + v];
            const float step = sigmoid(own[c.at_beta + i * c.heads + h]) * (target - simd_sum(sum));
            for (uint e = 0; e < each; ++e) m[e] = fma(step, k[e], m[e]);
        }
        if (r + 1 >= c.first_kept) {
            device float *to = states + (ulong((c.pos + r + 1) % c.snaps) * snap + cell);
            for (uint e = 0; e < each; ++e) to[e * 32 + lane] = m[e];
        }
        float sum = 0.0f;
        for (uint e = 0; e < each; ++e) sum = fma(m[e], in[h * c.key + e * 32 + lane] * len[h], sum);
        sum = simd_sum(sum);
        if (lane == 0) o[r * c.heads * c.value + hv] = sum / sqrt(float(c.key));
    }
}
