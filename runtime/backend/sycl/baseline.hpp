// Baseline kernels: plain work items, 32-bit integers and binary32 only. No subgroup size, matrix unit, dot product,
// binary16, binary64 or 64-bit atomics are assumed. SPDX-License-Identifier: MIT
#pragma once
#include "common.hpp"

#include <limits>

namespace msy::base {

using sycl::nd_item;
using sycl::nd_range;
using sycl::range;
using queue = sycl::queue;

// ---- loading: raw GGUF blocks to the layouts of common.hpp ----

// `count` output rows of raw Q8_0 blocks; the first is output n0 of w.
inline void repack_q8(queue &q, const uint8_t *raw, mat w, uint32_t n0, uint32_t count) {
    const uint32_t blocks = w.k / B;
    q.parallel_for(range<2>(count, blocks), [=](sycl::id<2> id) {
        const uint32_t n = n0 + (uint32_t) id[0], b = (uint32_t) id[1], tile = n / w.nt, lane = n % w.nt;
        const uint8_t *p = raw + ((size_t) id[0] * blocks + b) * 34;
        w.scale[((size_t) tile * blocks + b) * w.nt + lane] = (uint16_t) (p[0] | p[1] << 8);
        uint32_t *out = w.code + ((size_t) tile * blocks + b) * 8 * w.nt + lane;
        for (uint32_t j = 0; j < 8; ++j) {
            const uint8_t *c = p + 2 + j * 4;
            out[j * w.nt] = (uint32_t) c[0] | (uint32_t) c[1] << 8 | (uint32_t) c[2] << 16 | (uint32_t) c[3] << 24;
        }
    });
}

// Whole output rows n0.. of one expert from raw MXFP4 blocks.
inline void repack_mxfp4(queue &q, const uint8_t *raw, experts w, uint32_t e, uint32_t n0, uint32_t count) {
    const uint32_t blocks = w.k / B;
    const size_t code_bytes = w.code_bytes();
    q.parallel_for(range<2>(count, blocks), [=](sycl::id<2> id) {
        const uint32_t n = n0 + (uint32_t) id[0], b = (uint32_t) id[1], tile = n / w.nt, lane = n % w.nt;
        const uint8_t *p = raw + ((size_t) id[0] * blocks + b) * 17;
        uint32_t *code = (uint32_t *) w.table[e];
        uint8_t *exps = (uint8_t *) w.table[e] + code_bytes;
        const size_t at = ((size_t) tile * blocks + b) * w.nt;
        exps[at + lane] = p[0];
        for (uint32_t d = 0; d < 4; ++d) {  // inputs 8d .. 8d+7
            uint32_t v = 0;
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t j0 = d * 8 + i, j1 = j0 + 4;
                const uint32_t c0 = j0 < 16 ? p[1 + j0] & 15u : p[1 + j0 - 16] >> 4;
                const uint32_t c1 = j1 < 16 ? p[1 + j1] & 15u : p[1 + j1 - 16] >> 4;
                v |= (c0 | c1 << 4) << (8 * i);
            }
            code[at * 4 + d * w.nt + lane] = v;
        }
    });
}

// ---- quantizer ----

// One run-time scale per 32 inputs. Rows from `rows` to `padded` get zero codes. With clamp > 0, act() comes first.
// With `order`, row r comes from input row order[r] / share.
inline void quantize(queue &q, const float *x, uint32_t rows, uint32_t padded, uint32_t stride, uint32_t k, acts a, float clamp = 0.0f,
                     const uint32_t *order = nullptr, uint32_t share = 1) {
    q.parallel_for(range<2>(padded, k / B), [=](sycl::id<2> id) {
        const uint32_t r = (uint32_t) id[0], b = (uint32_t) id[1];
        uint32_t *out = a.code + (size_t) b * a.sb + (size_t) r * a.sr;
        float *scale = a.d + (size_t) b * a.db + (size_t) r * a.dr;
        if (r >= rows) {
            for (uint32_t j = 0; j < 8; ++j) out[j] = 0;
            *scale = 0.0f;
            return;
        }
        const float *in = x + (size_t) (order ? order[r] / share : r) * stride + b * B;
        float v[B], top = 0.0f;
        for (uint32_t j = 0; j < B; ++j) {
            v[j] = clamp > 0.0f ? act(in[j], clamp) : in[j];
            top = sycl::fmax(top, sycl::fabs(v[j]));
        }
        const float q0 = top / 127.0f, d = q0 < 0x1p-126f ? 0.0f : q0, inv = d != 0.0f ? 1.0f / d : 0.0f;
        for (uint32_t j = 0; j < 8; ++j) {
            uint32_t w = 0;
            for (uint32_t i = 0; i < 4; ++i) w |= ((uint32_t) (int) sycl::rint(v[j * 4 + i] * inv) & 0xffu) << (8 * i);
            out[j] = w;
        }
        *scale = d;
    });
}

// ---- products ----

template <int R> void product_rows(queue &q, mat w, uint32_t n0, uint32_t n, acts a, uint32_t rows, float *y, uint32_t stride) {
    const uint32_t blocks = w.k / B;
    q.parallel_for(nd_range<2>({rows / R, n}, {1, B}), [=](nd_item<2> it) {
        const uint32_t r0 = (uint32_t) it.get_global_id(0) * R, o = (uint32_t) it.get_global_id(1), g = n0 + o;
        const size_t tile = g / w.nt, lane = g % w.nt;
        const uint32_t *code = w.code + tile * blocks * 8 * w.nt + lane;
        const uint16_t *scale = w.scale + tile * blocks * w.nt + lane;
        float sum[R];
        for (int r = 0; r < R; ++r) sum[r] = 0.0f;
        for (uint32_t b = 0; b < blocks; ++b) {
            int s[R];
            for (int r = 0; r < R; ++r) s[r] = 0;
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t c = code[(b * 8 + j) * w.nt];
                for (int r = 0; r < R; ++r) s[r] += dot4(c, a.code[(size_t) b * a.sb + (r0 + r) * a.sr + j]);
            }
            const float f = half_to_float(scale[b * w.nt]);
            for (int r = 0; r < R; ++r) sum[r] = sycl::fma((float) s[r], f * a.d[(size_t) b * a.db + (r0 + r) * a.dr], sum[r]);
        }
        for (int r = 0; r < R; ++r) y[(size_t) (r0 + r) * stride + o] = sum[r];
    });
}

// Outputs n0 .. n0+n of w (n a multiple of 32) for `rows` rows.
inline void product(queue &q, mat w, uint32_t n0, uint32_t n, acts a, uint32_t rows, float *y, uint32_t stride) {
    if (rows % 8 == 0) product_rows<8>(q, w, n0, n, a, rows, y, stride);
    else if (rows % 4 == 0) product_rows<4>(q, w, n0, n, a, rows, y, stride);
    else if (rows % 2 == 0) product_rows<2>(q, w, n0, n, a, rows, y, stride);
    else product_rows<1>(q, w, n0, n, a, rows, y, stride);
}

// Pair i multiplies expert ids[i] with input row i / share.
template <bool placed = false>
inline void expert_product(queue &q, experts w, const uint32_t *ids, uint32_t pairs, uint32_t share, acts a, float *y) {
    const uint32_t blocks = w.k / B;
    const size_t code_bytes = w.code_bytes();
    q.parallel_for(nd_range<2>({pairs, w.n}, {1, B}), [=](nd_item<2> it) {
        const uint32_t i = (uint32_t) it.get_global_id(0), n = (uint32_t) it.get_global_id(1), row = i / share;
        const size_t tile = n / w.nt, lane = n % w.nt;
        const uint64_t blob = w.table[ids[i]];
        // A placed bank has no allocation for a helper's matrices. Initialize
        // even the intermediate rows since the next quantizer reads them all.
        if constexpr (placed) if (!blob) { y[(size_t) i * w.n + n] = 0.0f; return; }
        const uint32_t *code = (const uint32_t *) blob + tile * blocks * 4 * w.nt + lane;
        const uint8_t *exps = (const uint8_t *) blob + code_bytes + tile * blocks * w.nt + lane;
        float sum = 0.0f;
        for (uint32_t b = 0; b < blocks; ++b) {
            const uint32_t *in = a.code + (size_t) b * a.sb + (size_t) row * a.sr;
            int s = 0;
            for (uint32_t d = 0; d < 4; ++d) {
                const uint32_t c = code[(b * 4 + d) * w.nt];
                s += dot4(widen(c & 0x0f0f0f0fu), in[d * 2]) + dot4(widen((c >> 4) & 0x0f0f0f0fu), in[d * 2 + 1]);
            }
            sum = sycl::fma((float) s, expert_scale(exps[b * w.nt]) * a.d[(size_t) b * a.db + (size_t) row * a.dr], sum);
        }
        y[(size_t) i * w.n + n] = sum;
    });
}

// Sorts `jobs` = rows * used jobs by expert, by row within an expert, and cuts every expert's jobs into runs of up to `most`.
// The time grows with the jobs, not with their square: an expert occurs at most once per row, so one bit per expert and
// row holds the batch, and the bits before a job's row give its place among its expert's jobs. n: up to 512 experts.
inline void sort_jobs(queue &q, const uint32_t *ids, uint32_t rows, uint32_t used, uint32_t n, uint32_t most, const runs &s, uint32_t local) {
    const runs c = s;
    const uint32_t words = (rows + 31) / 32, jobs = rows * used;
    q.parallel_for(range<1>((size_t) n * words), [=](sycl::id<1> i) { c.bits[i] = 0; });
    q.parallel_for(range<1>(jobs), [=](sycl::id<1> i) {
        const uint32_t row = (uint32_t) i[0] / used;
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(
            c.bits[(size_t) ids[i] * words + row / 32]) |= 1u << (row % 32);
    });
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint32_t, 1> count(n, h), group(n, h);
        h.parallel_for(nd_range<1>(local, local), [=](nd_item<1> it) {
            const uint32_t l = (uint32_t) it.get_local_id(0);
            for (uint32_t e = l; e < n; e += local) {
                uint32_t v = 0;
                for (uint32_t w = 0; w < words; ++w) v += sycl::popcount(c.bits[(size_t) e * words + w]);
                count[e] = v;
            }
            sycl::group_barrier(it.get_group());
            if (l == 0) {
                uint32_t j = 0, g = 0;
                for (uint32_t e = 0; e < n; ++e) {
                    c.start[e] = j;
                    group[e] = g;
                    j += count[e];
                    g += (count[e] + most - 1) / most;
                }
                *c.total = g;
            }
            sycl::group_barrier(it.get_group(), sycl::memory_scope::device);
            for (uint32_t e = l; e < n; e += local)
                for (uint32_t k = 0, g = group[e]; k < count[e]; k += most, ++g) c.run[g] = {e, c.start[e] + k, sycl::min(count[e] - k, most)};
        });
    });
    q.parallel_for(range<1>(jobs), [=](sycl::id<1> i) {
        const uint32_t e = ids[i], row = (uint32_t) i[0] / used;
        const uint32_t *b = c.bits + (size_t) e * words;
        uint32_t at = c.start[e] + sycl::popcount(b[row / 32] & ((1u << (row % 32)) - 1u));
        for (uint32_t w = 0; w < row / 32; ++w) at += sycl::popcount(b[w]);
        c.order[at] = (uint32_t) i[0];
        c.place[i] = at;
    });
}

// R rows of one run by one output. The weights are read and widened once for all of them.
template <int R> inline void run_output(const experts &w, const run_of &g, uint32_t n, const acts &a, float *y) {
    const uint32_t blocks = w.k / B;
    const size_t tile = n / w.nt, lane = n % w.nt;
    const uint64_t blob = w.table[g.expert];
    const uint32_t *code = (const uint32_t *) blob + tile * blocks * 4 * w.nt + lane;
    const uint8_t *exps = (const uint8_t *) blob + w.code_bytes() + tile * blocks * w.nt + lane;
    float sum[R];
    for (int r = 0; r < R; ++r) sum[r] = 0.0f;
    for (uint32_t b = 0; b < blocks; ++b) {
        int s[R];
        for (int r = 0; r < R; ++r) s[r] = 0;
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t c = code[(b * 4 + j) * w.nt], c0 = widen(c & 0x0f0f0f0fu), c1 = widen((c >> 4) & 0x0f0f0f0fu);
            for (int r = 0; r < R; ++r) {
                const uint32_t *in = a.code + (size_t) b * a.sb + (size_t) (g.first + r) * a.sr;
                s[r] += dot4(c0, in[j * 2]) + dot4(c1, in[j * 2 + 1]);
            }
        }
        const float f = expert_scale(exps[b * w.nt]);
        for (int r = 0; r < R; ++r) sum[r] = sycl::fma((float) s[r], f * a.d[(size_t) b * a.db + (size_t) (g.first + r) * a.dr], sum[r]);
    }
    for (uint32_t r = 0; r < g.count; ++r) y[(size_t) (g.first + r) * w.n + n] = sum[r];
}

// The product of every run. Input and output rows are in sorted order. Shorter runs also read the rows after their end, so
// the inputs need RUN rows of room behind the last job.
inline constexpr uint32_t RUN = 8;
inline void run_product(queue &q, experts w, const runs &s, uint32_t jobs, acts a, float *y) {
    const run_of *run = s.run;
    const uint32_t *total = s.total;
    q.parallel_for(nd_range<2>({runs::most(jobs, w.count, RUN), w.n}, {1, B}), [=](nd_item<2> it) {
        const uint32_t i = (uint32_t) it.get_global_id(0), n = (uint32_t) it.get_global_id(1);
        if (i >= *total) return;
        const run_of g = run[i];
        if (g.count > 4) run_output<8>(w, g, n, a, y);
        else if (g.count > 2) run_output<4>(w, g, n, a, y);
        else if (g.count == 2) run_output<2>(w, g, n, a, y);
        else run_output<1>(w, g, n, a, y);
    });
}

// y = W x for binary32 weights stored as [K][n], in pieces of 128 inputs. part: [pieces][rows][n].
template <int R> void dense_rows(queue &q, const float *w, uint32_t k, uint32_t n, const float *x, uint32_t row0, uint32_t rows, float *part) {
    constexpr uint32_t P = 128;
    q.parallel_for(range<2>((k + P - 1) / P, n), [=](sycl::id<2> id) {
        const uint32_t from = (uint32_t) id[0] * P, to = sycl::min(from + P, k);
        float sum[R];
        for (int r = 0; r < R; ++r) sum[r] = 0.0f;
        for (uint32_t j = from; j < to; ++j) {
            const float v = w[(size_t) j * n + id[1]];
            for (int r = 0; r < R; ++r) sum[r] = sycl::fma(x[(size_t) (row0 + r) * k + j], v, sum[r]);
        }
        for (int r = 0; r < R; ++r) part[(id[0] * rows + row0 + r) * n + id[1]] = sum[r];
    });
}

inline void dense_product(queue &q, const float *w, uint32_t k, uint32_t n, const float *x, uint32_t rows, float *part, float *y, uint32_t ys) {
    const uint32_t pieces = (k + 127) / 128;
    uint32_t r = 0;
    for (; r + 8 <= rows; r += 8) dense_rows<8>(q, w, k, n, x, r, rows, part);
    for (; r + 2 <= rows; r += 2) dense_rows<2>(q, w, k, n, x, r, rows, part);
    if (r < rows) dense_rows<1>(q, w, k, n, x, r, rows, part);
    q.parallel_for(range<2>(rows, n), [=](sycl::id<2> id) {
        float sum = 0.0f;
        for (uint32_t c = 0; c < pieces; ++c) sum += part[((size_t) c * rows + id[0]) * n + id[1]];
        y[id[0] * ys + id[1]] = sum;
    });
}

// x, or act(x) with clamp > 0, as contiguous rows of k values
inline void copy_act(queue &q, const float *x, uint32_t stride, uint32_t rows, uint32_t k, float clamp, float *y) {
    q.parallel_for(range<2>(rows, k), [=](sycl::id<2> id) {
        const float v = x[id[0] * stride + id[1]];
        y[id[0] * k + id[1]] = clamp > 0.0f ? act(v, clamp) : v;
    });
}

// ---- norms and residual streams ----

// y = rms(X read, weight). X holds `streams` interleaved values per element; read == {1} and streams 1 gives plain rms.
// Without a weight: y = X read, for the checks.
inline void rms(queue &q, const float *x, uint32_t streams, sycl::float4 read, const float *weight, uint32_t rows, uint32_t n, float eps,
                float *y, uint32_t local) {
    q.parallel_for(nd_range<2>({rows, local}, {1, local}), [=](nd_item<2> it) {
        const uint32_t r = (uint32_t) it.get_global_id(0), l = (uint32_t) it.get_local_id(1);
        const float *in = x + (size_t) r * n * streams;
        auto get = [&](uint32_t e) {
            float v = 0.0f;
            for (uint32_t s = 0; s < streams; ++s) v = sycl::fma(in[e * streams + s], read[s], v);
            return v;
        };
        if (!weight) {
            for (uint32_t e = l; e < n; e += local) y[(size_t) r * n + e] = get(e);
            return;
        }
        float sum = 0.0f;
        for (uint32_t e = l; e < n; e += local) { const float v = get(e); sum = sycl::fma(v, v, sum); }
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        const float f = 1.0f / sycl::sqrt(sum / (float) n + eps);
        for (uint32_t e = l; e < n; e += local) y[(size_t) r * n + e] = get(e) * f * weight[e];
    });
}

// y = norm(x, weight, bias)
inline void norm(queue &q, const float *x, uint32_t xs, const float *weight, const float *bias, uint32_t rows, uint32_t n, float eps, float *y,
                 uint32_t local) {
    q.parallel_for(nd_range<2>({rows, local}, {1, local}), [=](nd_item<2> it) {
        const uint32_t r = (uint32_t) it.get_global_id(0), l = (uint32_t) it.get_local_id(1);
        const float *in = x + (size_t) r * xs;
        float sum = 0.0f;
        for (uint32_t e = l; e < n; e += local) sum += in[e];
        const float mean = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / (float) n;
        sum = 0.0f;
        for (uint32_t e = l; e < n; e += local) sum = sycl::fma(in[e] - mean, in[e] - mean, sum);
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        const float f = 1.0f / sycl::sqrt(sum / (float) n + eps);
        for (uint32_t e = l; e < n; e += local) y[(size_t) r * n + e] = sycl::fma((in[e] - mean) * f, weight[e], bias[e]);
    });
}

struct streams_mix { float mix[16]; float write[4]; };

// X[e,s] = sum_t mix[s,t] X[e,t] + write[s] y[e]
inline void residual(queue &q, float *x, uint32_t streams, const streams_mix &m, const float *y, uint32_t rows, uint32_t n) {
    q.parallel_for(range<2>(rows, n), [=](sycl::id<2> id) {
        float *v = x + (id[0] * n + id[1]) * streams;
        const float add = y[id[0] * n + id[1]];
        float out[4];
        for (uint32_t s = 0; s < streams; ++s) {
            out[s] = m.write[s] * add;
            for (uint32_t t = 0; t < streams; ++t) out[s] = sycl::fma(m.mix[s * streams + t], v[t], out[s]);
        }
        for (uint32_t s = 0; s < streams; ++s) v[s] = out[s];
    });
}

// ---- routed feed-forward ----

// ids and weights of the `used` best experts per row, ids ascending; ties go to the lowest id. gate, score, pick: [rows][n].
inline void route(queue &q, const float *logits, uint32_t ls, const float *bias, uint32_t rows, uint32_t n, uint32_t used, float scale, float *gate,
                  float *score, uint32_t *pick, uint32_t *ids, float *weights, bool logit_bias) {
    q.parallel_for(range<2>(rows, n), [=](sycl::id<2> id) {
        const float logit = logits[id[0] * ls + id[1]], p = sigmoid(logit);
        gate[id[0] * n + id[1]] = p;
        score[id[0] * n + id[1]] = (logit_bias ? logit : p) + bias[id[1]];
    });
    q.parallel_for(range<2>(rows, n), [=](sycl::id<2> id) {
        const float *s = score + id[0] * n;
        const float own = s[id[1]];
        uint32_t better = 0;
        for (uint32_t j = 0; j < n; ++j) better += s[j] > own || (s[j] == own && j < id[1]) ? 1u : 0u;
        pick[id[0] * n + id[1]] = better < used ? 1u : 0u;
    });
    q.parallel_for(range<1>(rows), [=](sycl::id<1> id) {
        uint32_t at = 0;
        float sum = 0.0f;
        for (uint32_t j = 0; j < n && at < used; ++j)
            if (pick[id[0] * n + j]) {
                const float p = gate[id[0] * n + j];
                ids[id[0] * used + at] = j;
                weights[id[0] * used + at++] = p;
                sum += p;
            }
        for (uint32_t i = 0; i < used; ++i) weights[id[0] * used + i] = weights[id[0] * used + i] / sycl::fmax(sum, 0x1p-14f) * scale;
    });
}

// z = sum_i weights[i] y[i]. With `place`, the product of job j is at place[j].
inline void mix_experts(queue &q, const float *y, const float *weights, uint32_t rows, uint32_t used, uint32_t n, float *z, const uint32_t *place = nullptr) {
    q.parallel_for(range<2>(rows, n), [=](sycl::id<2> id) {
        float sum = 0.0f;
        for (uint32_t i = 0; i < used; ++i) {
            const size_t job = id[0] * used + i;
            sum = sycl::fma(weights[job], y[(place ? place[job] : job) * n + id[1]], sum);
        }
        z[id[0] * n + id[1]] = sum;
    });
}

inline void add(queue &q, float *y, const float *x, size_t n) {
    q.parallel_for(range<1>(n), [=](sycl::id<1> i) { y[i] += x[i]; });
}

// ---- attention ----

inline void store_half(queue &q, const float *x, uint32_t stride, uint32_t rows, uint32_t n, uint16_t *out) {
    q.parallel_for(range<2>(rows, n), [=](sycl::id<2> id) { out[id[0] * n + id[1]] = float_to_half(x[id[0] * stride + id[1]]); });
}

// Two cached halves per load.
inline void load_pair(const uint16_t *p, float &a, float &b) {
    const uint32_t v = *(const uint32_t *) p;
    a = half_to_float((uint16_t) v);
    b = half_to_float((uint16_t) (v >> 16));
}

// R rows by H index heads per item: every key is read and converted once for all of them.
template <int R, int H> void index_score_rows(queue &q, const float *iq, uint32_t qs, const float *iw, uint32_t ws, const uint16_t *keys, uint32_t pos,
                                              uint32_t row0, uint32_t dim, float *score, uint32_t stride) {
    const float f = 1.0f / sycl::sqrt((float) (H * dim));
    const uint32_t end = pos + row0 + R;
    q.parallel_for(nd_range<1>((end + B - 1) / B * B, B), [=](nd_item<1> it) {
        const uint32_t c = (uint32_t) it.get_global_id(0);
        if (c >= end) return;
        const uint16_t *k = keys + (size_t) c * dim;
        float dot[R][H];
        for (int r = 0; r < R; ++r) for (int h = 0; h < H; ++h) dot[r][h] = 0.0f;
        for (uint32_t j = 0; j < dim; j += 2) {
            float k0, k1;
            load_pair(k + j, k0, k1);
            for (int r = 0; r < R; ++r) for (int h = 0; h < H; ++h) {
                const float *v = iq + (size_t) (row0 + r) * qs + h * dim + j;
                dot[r][h] = sycl::fma(v[1], k1, sycl::fma(v[0], k0, dot[r][h]));
            }
        }
        for (int r = 0; r < R; ++r) {
            if (c > pos + row0 + r) continue;
            float sum = 0.0f;
            for (int h = 0; h < H; ++h) sum = sycl::fma(iw[(row0 + r) * ws + h] * f, sycl::fmax(dot[r][h], 0.0f), sum);
            score[(size_t) (row0 + r) * stride + c] = sum;
        }
    });
}

// Explicit template instantiations for Flash (32/8), Nano (16/4) and the small checker (4/2).
inline bool attention_shape(uint32_t heads, uint32_t dim, uint32_t index_heads, uint32_t index_dim) {
    const bool supported = (heads == 32 && index_heads == 8) ||
                           ((heads == 16 || heads == 4) && (index_heads == 4 || index_heads == 2));
    return supported && dim % B == 0 && index_dim % 2 == 0;
}

template <int H> void index_scores_heads(queue &q, const float *iq, uint32_t qs, const float *iw, uint32_t ws, const uint16_t *keys, uint32_t pos,
                                         uint32_t rows, uint32_t dim, float *score, uint32_t stride) {
    uint32_t r = 0;
    for (; r + 4 <= rows; r += 4) index_score_rows<4, H>(q, iq, qs, iw, ws, keys, pos, r, dim, score, stride);
    for (; r < rows; ++r) index_score_rows<1, H>(q, iq, qs, iw, ws, keys, pos, r, dim, score, stride);
}

// score[r][c] for c <= pos + r
inline void index_scores(queue &q, const float *iq, uint32_t qs, const float *iw, uint32_t ws, const uint16_t *keys, uint32_t pos, uint32_t rows, uint32_t heads, uint32_t dim,
                         float *score, uint32_t stride) {
    if (heads == 8) index_scores_heads<8>(q, iq, qs, iw, ws, keys, pos, rows, dim, score, stride);
    else if (heads == 4) index_scores_heads<4>(q, iq, qs, iw, ws, keys, pos, rows, dim, score, stride);
    else index_scores_heads<2>(q, iq, qs, iw, ws, keys, pos, rows, dim, score, stride);
}

// The `top` best positions of every row in ascending order; ties go to the lowest position. Four rounds of 256-bin
// counting find the exact score at the cut, then one ordered pass writes the positions. score needs 3 spare values at the end.
inline void select_top(queue &q, const float *score, uint32_t stride, uint32_t pos, uint32_t rows, uint32_t top, uint32_t *picked, uint32_t local) {
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint32_t, 1> bins(256, h);
        h.parallel_for(nd_range<2>({rows, local}, {1, local}), [=](nd_item<2> it) {
            const auto g = it.get_group();
            const uint32_t r = (uint32_t) it.get_global_id(0), l = (uint32_t) it.get_local_id(1), n = pos + r + 1;
            uint32_t *out = picked + (size_t) r * top;
            if (n <= top) {
                for (uint32_t c = l; c < n; c += local) out[c] = c;
                return;
            }
            const float *s = score + (size_t) r * stride;
            const uint32_t each = (n + 4 * local - 1) / (4 * local) * 4, from = sycl::min(l * each, n), to = sycl::min(from + each, n);
            // use(c, key) for the group's part of the positions, four scores per load. Keys keep the order; -0 and +0 are equal.
            auto visit = [&](auto use) {
                for (uint32_t c = from; c < to; c += 4) {
                    sycl::vec<float, 4> v;
                    v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(s + c));
                    for (uint32_t i = 0; i < 4 && c + i < to; ++i) {
                        const uint32_t u = sycl::bit_cast<uint32_t>(v[i] + 0.0f);
                        use(c + i, u >> 31 ? ~u : u | 0x80000000u);
                    }
                }
            };
            uint32_t prefix = 0, need = top;  // the cut lies among keys with this prefix, at rank `need`
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (uint32_t i = l; i < 256; i += local) bins[i] = 0;
                sycl::group_barrier(g);
                visit([&](uint32_t, uint32_t k) {
                    if (shift == 24 || (k >> (shift + 8)) == prefix)
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(bins[(k >> shift) & 255u]) += 1u;
                });
                sycl::group_barrier(g);
                uint32_t digit = 0, left = need;
                if (l == 0)
                    for (int i = 255; i >= 0; --i) {
                        if (left <= bins[i]) { digit = (uint32_t) i; break; }
                        left -= bins[i];
                    }
                digit = sycl::group_broadcast(g, digit);
                need = sycl::group_broadcast(g, left);
                prefix = shift == 24 ? digit : prefix << 8 | digit;
            }
            uint32_t above = 0, equal = 0;
            visit([&](uint32_t, uint32_t k) { above += k > prefix; equal += k == prefix; });
            uint32_t a = sycl::exclusive_scan_over_group(g, above, sycl::plus<uint32_t>());
            uint32_t e = sycl::exclusive_scan_over_group(g, equal, sycl::plus<uint32_t>());
            visit([&](uint32_t c, uint32_t k) {
                if (k > prefix) { out[a + sycl::min(e, need)] = c; ++a; }
                else if (k == prefix) { if (e < need) out[a + e] = c; ++e; }
            });
        });
    });
}

// H heads per item: every key and value is read once for all heads. prob: [rows][top][H].
template <int H> void attend_heads(queue &q, const float *query, uint32_t qs, const uint16_t *keys, const uint16_t *values, const uint32_t *picked, uint32_t top,
                                   uint32_t pos, uint32_t rows, uint32_t dim, float *prob, float *out, uint32_t local) {
    const uint32_t most = sycl::min(pos + rows, top);
    const float f = 1.0f / sycl::sqrt((float) dim);
    q.parallel_for(nd_range<2>({rows, (most + B - 1) / B * B}, {1, B}), [=](nd_item<2> it) {
        const uint32_t r = (uint32_t) it.get_global_id(0), i = (uint32_t) it.get_global_id(1);
        if (i >= sycl::min(pos + r + 1, top)) return;
        const uint16_t *k = keys + (size_t) picked[(size_t) r * top + i] * dim;
        const float *qv = query + (size_t) r * qs;
        float sum[H];
        for (int h = 0; h < H; ++h) sum[h] = 0.0f;
        for (uint32_t j = 0; j < dim; j += 2) {
            float k0, k1;
            load_pair(k + j, k0, k1);
            for (int h = 0; h < H; ++h) sum[h] = sycl::fma(qv[h * dim + j + 1], k1, sycl::fma(qv[h * dim + j], k0, sum[h]));
        }
        for (int h = 0; h < H; ++h) prob[((size_t) r * top + i) * H + h] = sum[h] * f;
    });
    q.parallel_for(nd_range<2>({rows * H, local}, {1, local}), [=](nd_item<2> it) {
        const uint32_t g = (uint32_t) it.get_global_id(0), l = (uint32_t) it.get_local_id(1), n = sycl::min(pos + g / H + 1, top);
        float *p = prob + (size_t) (g / H) * top * H + g % H;
        float best = -std::numeric_limits<float>::infinity(), sum = 0.0f;
        for (uint32_t i = l; i < n; i += local) best = sycl::fmax(best, p[i * H]);
        best = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<float>());
        for (uint32_t i = l; i < n; i += local) { const float v = sycl::exp(p[i * H] - best); p[i * H] = v; sum += v; }
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        for (uint32_t i = l; i < n; i += local) p[i * H] /= sum;
    });
    q.parallel_for(nd_range<2>({rows, dim}, {1, B}), [=](nd_item<2> it) {
        const uint32_t r = (uint32_t) it.get_global_id(0), j = (uint32_t) it.get_global_id(1), n = sycl::min(pos + r + 1, top);
        const float *p = prob + (size_t) r * top * H;
        float sum[H];
        for (int h = 0; h < H; ++h) sum[h] = 0.0f;
        for (uint32_t i = 0; i < n; ++i) {
            const float v = half_to_float(values[(size_t) picked[(size_t) r * top + i] * dim + j]);
            for (int h = 0; h < H; ++h) sum[h] = sycl::fma(p[(size_t) i * H + h], v, sum[h]);
        }
        for (int h = 0; h < H; ++h) out[((size_t) r * H + h) * dim + j] = sum[h];
    });
}

// Softmax attention over the picked positions with one shared key and value head.
inline void attend(queue &q, const float *query, uint32_t qs, const uint16_t *keys, const uint16_t *values, const uint32_t *picked, uint32_t top,
                   uint32_t pos, uint32_t rows, uint32_t heads, uint32_t dim, float *prob, float *out, uint32_t local) {
    if (heads == 32) attend_heads<32>(q, query, qs, keys, values, picked, top, pos, rows, dim, prob, out, local);
    else if (heads == 16) attend_heads<16>(q, query, qs, keys, values, picked, top, pos, rows, dim, prob, out, local);
    else attend_heads<4>(q, query, qs, keys, values, picked, top, pos, rows, dim, prob, out, local);
}

// ---- recurrent mixer ----

struct recurrent {
    uint32_t heads, key, value, steps, conv, width;  // width: channels of u = H D (1 + R) + H V R
    uint32_t slots, snaps;                           // ring sizes: rows of u, snapshots of M
    float decay_min;
    const float *conv_w;    // [conv][width]
    const float *a, *dt;    // [heads]
    const float *norm;      // [heads * value]
    float *u;               // [slots][width], row of position p at p % slots
    float *m;               // [snaps][H][V][D], state after `end` rows at end % snaps
};

// out = weight * rms norm over each head's values of o * silu(gate), or of o without a gate.
inline void head_norm(queue &q, const float *o, const float *gate, uint32_t gs, const float *weight, uint32_t rows, uint32_t heads, uint32_t n, float eps,
                      float *out) {
    q.parallel_for(range<2>(rows, heads), [=](sycl::id<2> id) {
        const size_t at = (id[0] * heads + id[1]) * n;
        float sum = 0.0f;
        for (uint32_t v = 0; v < n; ++v) {
            const float x = gate ? o[at + v] * silu(gate[id[0] * gs + id[1] * n + v]) : o[at + v];
            out[at + v] = x;
            sum = sycl::fma(x, x, sum);
        }
        const float f = 1.0f / sycl::sqrt(sum / (float) n + eps);
        for (uint32_t v = 0; v < n; ++v) out[at + v] = out[at + v] * f * weight[id[1] * n + v];
    });
}

// Everything between the linear layers. y: [rows][ys] holds u, then gate, alpha and beta at the given offsets.
inline void recur(queue &q, const recurrent &s, const float *y, uint32_t ys, uint32_t at_gate, uint32_t at_alpha, uint32_t at_beta, uint32_t pos,
                  uint32_t rows, uint32_t first_kept, float eps, float *t, float *lens, float *o, float *out) {
    const recurrent c = s;
    const uint32_t vecs = c.heads * (1 + c.steps);  // q, then k of every step
    q.parallel_for(range<2>(rows, c.width), [=](sycl::id<2> id) {
        const uint32_t p = pos + (uint32_t) id[0];
        float sum = 0.0f;
        for (uint32_t i = 0; i < c.conv; ++i) {
            const uint32_t back = c.conv - 1 - i;
            if (back > p) continue;
            const float v = back <= id[0] ? y[(id[0] - back) * ys + id[1]] : c.u[(size_t) ((p - back) % c.slots) * c.width + id[1]];
            sum = sycl::fma(c.conv_w[(size_t) i * c.width + id[1]], v, sum);
        }
        t[id[0] * c.width + id[1]] = silu(sum);
    });
    // The ring only holds the rows that a rollback and the next convolution can still need.
    const uint32_t old = rows > c.slots ? rows - c.slots : 0;
    q.parallel_for(range<2>(rows - old, c.width), [=](sycl::id<2> id) {
        const size_t r = old + id[0];
        c.u[(size_t) ((pos + r) % c.slots) * c.width + id[1]] = y[r * ys + id[1]];
    });
    q.parallel_for(range<2>(rows, vecs), [=](sycl::id<2> id) {
        const float *v = t + id[0] * c.width + id[1] * c.key;
        float sum = 0.0f;
        for (uint32_t j = 0; j < c.key; ++j) sum = sycl::fma(v[j], v[j], sum);
        lens[id[0] * vecs + id[1]] = 1.0f / sycl::sqrt(sum + 1e-6f);
    });
    // One group per row of M; its items hold one element each.
    q.parallel_for(nd_range<2>({c.heads * c.value, c.key}, {1, c.key}), [=](nd_item<2> it) {
        const auto g = it.get_group();
        const uint32_t hv = (uint32_t) it.get_global_id(0), h = hv / c.value, v = hv % c.value, j = (uint32_t) it.get_local_id(1);
        const size_t cell = (size_t) hv * c.key + j, snap = (size_t) c.heads * c.value * c.key;
        float m = c.m[(size_t) (pos % c.snaps) * snap + cell];
        for (uint32_t r = 0; r < rows; ++r) {
            const float *in = t + (size_t) r * c.width, *len = lens + (size_t) r * vecs, *own = y + (size_t) r * ys;
            float decay = softplus(own[at_alpha + h] + c.dt[h]) * c.a[h];
            if (c.decay_min < 0.0f) decay = sycl::clamp(decay, c.decay_min, 0.0f);
            m *= sycl::exp(decay);
            for (uint32_t i = 0; i < c.steps; ++i) {
                const uint32_t kv = (1 + i) * c.heads + h;
                const float k = in[kv * c.key + j] * len[kv];
                const float target = in[(size_t) vecs * c.key + (i * c.heads + h) * c.value + v];
                const float dot = sycl::reduce_over_group(g, m * k, sycl::plus<float>());
                m = sycl::fma(sigmoid(own[at_beta + i * c.heads + h]) * (target - dot), k, m);
            }
            if (r + 1 >= first_kept) c.m[(size_t) ((pos + r + 1) % c.snaps) * snap + cell] = m;
            const float dot = sycl::reduce_over_group(g, m * (in[h * c.key + j] * len[h]), sycl::plus<float>());
            if (j == 0) o[(size_t) r * c.heads * c.value + hv] = dot / sycl::sqrt((float) c.key);
        }
    });
    head_norm(q, o, y + at_gate, ys, c.norm, rows, c.heads, c.value, eps, out);
}

// ---- recurrent mixer with staged inputs ----
//
// The same calculation as recur() for key 128, 3 steps and a multiple of 32 values, on devices with sub-groups of 16.
// The scan keeps M in registers and reads its inputs through local memory. That follows an idea from Strata's gdp_scan
// (MIT, https://github.com/Niko1221/Strata). Taking all products of a row from the state before it follows one from Basalt's
// gdp_scan_prompt_kernel (MIT, https://github.com/jesdga95/basalt). The code is written for Moenet.
// Sums run over one row at a time, never over a piece of the batch, so where a batch is cut does not change any bit.

// Item i of a sub-group holds the elements i, i + 16, i + 32 .. of a vector.
inline constexpr uint32_t rec_lanes = 16, rec_key = 128, rec_each = rec_key / rec_lanes;
// Values per row and head: decay, 3 betas, products k0 k1, k0 k2, k1 k2, q k0, q k1, q k2.
inline constexpr uint32_t rec_rates = 10;
// Rows of inputs in local memory at a time, and rows of M per group. The first never changes a bit.
#ifndef MSY_REC_STAGE
#define MSY_REC_STAGE 16
#endif
inline constexpr uint32_t rec_stage = MSY_REC_STAGE, rec_group = 32, rec_items = rec_group / 2 * rec_lanes;
inline constexpr size_t rec_local = (size_t) rec_stage * (4 * rec_key + 3 * rec_group + rec_rates) * sizeof(float);

inline bool can_stage(const sycl::device &dev, uint32_t key, uint32_t value, uint32_t steps) {
    if (key != rec_key || steps != 3 || !value || value % rec_group) return false;
    if (dev.get_info<sycl::info::device::max_work_group_size>() < rec_items || dev.get_info<sycl::info::device::local_mem_size>() < rec_local) return false;
    for (size_t n : dev.get_info<sycl::info::device::sub_group_sizes>()) if (n == rec_lanes) return true;
    return false;
}

// Everything the scan needs that does not depend on M. y: [rows][ys] holds u, then gate, alpha and beta at the given offsets.
// t: [rows][width] unit vectors q and k, then the values. rates: [rows][heads][rec_rates].
inline void recur_prepare(queue &q, const recurrent &s, const float *y, uint32_t ys, uint32_t at_alpha, uint32_t at_beta, uint32_t pos, uint32_t rows,
                          float *t, float *rates) {
    const recurrent c = s;
    const uint32_t vecs = c.heads * 4;  // q, then k of every step
    const auto mixed = [=](uint32_t r, uint32_t at) {  // silu of the convolution, channel `at` of row r
        const uint32_t p = pos + r;
        float sum = 0.0f;
        for (uint32_t i = 0; i < c.conv; ++i) {
            const uint32_t back = c.conv - 1 - i;
            if (back > p) continue;
            const float v = back <= r ? y[(size_t) (r - back) * ys + at] : c.u[(size_t) ((p - back) % c.slots) * c.width + at];
            sum = sycl::fma(c.conv_w[(size_t) i * c.width + at], v, sum);
        }
        return silu(sum);
    };
    // q and k as unit vectors, then the values.
    q.parallel_for(nd_range<2>({rows, (size_t) vecs * rec_lanes}, {1, rec_lanes}), [=](nd_item<2> it) [[sycl::reqd_sub_group_size(rec_lanes)]] {
        const uint32_t r = (uint32_t) it.get_global_id(0), first = (uint32_t) it.get_group(1) * rec_key + (uint32_t) it.get_sub_group().get_local_linear_id();
        float v[rec_each], sum = 0.0f;
        for (uint32_t e = 0; e < rec_each; ++e) {
            v[e] = mixed(r, first + e * rec_lanes);
            sum = sycl::fma(v[e], v[e], sum);
        }
        sum = sycl::reduce_over_group(it.get_sub_group(), sum, sycl::plus<float>());
        const float f = 1.0f / sycl::sqrt(sum + 1e-6f);
        for (uint32_t e = 0; e < rec_each; ++e) t[(size_t) r * c.width + first + e * rec_lanes] = v[e] * f;
    });
    q.parallel_for(range<2>(rows, c.width - vecs * rec_key), [=](sycl::id<2> id) {
        const uint32_t at = vecs * rec_key + (uint32_t) id[1];
        t[id[0] * c.width + at] = mixed((uint32_t) id[0], at);
    });
    // The ring only holds the rows that a rollback and the next convolution can still need.
    const uint32_t old = rows > c.slots ? rows - c.slots : 0;
    q.parallel_for(range<2>(rows - old, c.width), [=](sycl::id<2> id) {
        const size_t r = old + id[0];
        c.u[(size_t) ((pos + r) % c.slots) * c.width + id[1]] = y[r * ys + id[1]];
    });
    q.parallel_for(nd_range<2>({rows, (size_t) c.heads * rec_lanes}, {1, rec_lanes}), [=](nd_item<2> it) [[sycl::reqd_sub_group_size(rec_lanes)]] {
        const auto sg = it.get_sub_group();
        const size_t r = it.get_global_id(0);
        const uint32_t h = (uint32_t) it.get_group(1), lane = (uint32_t) it.get_sub_group().get_local_linear_id();
        const float *in = t + r * c.width + (size_t) h * rec_key + lane, *own = y + r * ys;
        const size_t step = (size_t) c.heads * rec_key;
        float sum[6] = {};
        for (uint32_t e = 0; e < rec_key; e += rec_lanes) {
            const float qv = in[e], k0 = in[step + e], k1 = in[2 * step + e], k2 = in[3 * step + e];
            sum[0] = sycl::fma(k0, k1, sum[0]);
            sum[1] = sycl::fma(k0, k2, sum[1]);
            sum[2] = sycl::fma(k1, k2, sum[2]);
            sum[3] = sycl::fma(qv, k0, sum[3]);
            sum[4] = sycl::fma(qv, k1, sum[4]);
            sum[5] = sycl::fma(qv, k2, sum[5]);
        }
        for (float &x : sum) x = sycl::reduce_over_group(sg, x, sycl::plus<float>());
        if (lane) return;
        float *to = rates + (r * c.heads + h) * rec_rates;
        float decay = softplus(own[at_alpha + h] + c.dt[h]) * c.a[h];
        if (c.decay_min < 0.0f) decay = sycl::clamp(decay, c.decay_min, 0.0f);
        to[0] = sycl::exp(decay);
        for (uint32_t i = 0; i < 3; ++i) to[1 + i] = sigmoid(own[at_beta + i * c.heads + h]);
        for (uint32_t i = 0; i < 6; ++i) to[4 + i] = sum[i];
    });
}

// M after rows from first_kept on goes into the snapshots. out: [rows][heads * value], normalized per head.
inline void recur_scan(queue &q, const recurrent &s, const float *y, uint32_t ys, uint32_t at_gate, uint32_t pos, uint32_t rows, uint32_t first_kept,
                       float eps, const float *t, const float *rates, float *o, float *out) {
    const recurrent c = s;
    const uint32_t vecs = c.heads * 4;
    // One group for 32 rows of M of one head. A sub-group holds two of them from the first row to the last.
    q.submit([&](sycl::handler &g) {
        sycl::local_accessor<float, 1> vec(range<1>(rec_stage * 4 * rec_key), g), val(range<1>(rec_stage * 3 * rec_group), g), rate(range<1>(rec_stage * rec_rates), g);
        g.parallel_for(nd_range<1>((size_t) c.heads * (c.value / rec_group) * rec_items, rec_items), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(rec_lanes)]] {
            const auto sg = it.get_sub_group();
            const uint32_t group = (uint32_t) it.get_group(0), parts = c.value / rec_group, h = group / parts, v0 = group % parts * rec_group;
            // SYCL doesn't say which items of a group form a sub-group, so ask the sub-group.
            const uint32_t lane = (uint32_t) sg.get_local_linear_id(), part = (uint32_t) sg.get_group_linear_id(), own = part * 2, me = part * rec_lanes + lane;
            const size_t snap = (size_t) c.heads * c.value * rec_key, cell = ((size_t) h * c.value + v0 + own) * rec_key + lane;
            const float scale = 1.0f / sycl::sqrt((float) rec_key);
            float m[2][rec_each];
            for (uint32_t a = 0; a < 2; ++a)
                for (uint32_t e = 0; e < rec_each; ++e) m[a][e] = c.m[(size_t) (pos % c.snaps) * snap + cell + a * rec_key + e * rec_lanes];
            for (uint32_t at = 0; at < rows; at += rec_stage) {
                const uint32_t n = sycl::min(rec_stage, rows - at);
                for (uint32_t i = me; i < n * 4 * rec_key; i += rec_items) {
                    const uint32_t r = i / (4 * rec_key), j = i % (4 * rec_key);
                    vec[i] = t[(size_t) (at + r) * c.width + (j / rec_key * c.heads + h) * rec_key + j % rec_key];
                }
                for (uint32_t i = me; i < n * 3 * rec_group; i += rec_items) {
                    const uint32_t r = i / (3 * rec_group), j = i % (3 * rec_group);
                    val[i] = t[(size_t) (at + r) * c.width + vecs * rec_key + (j / rec_group * c.heads + h) * c.value + v0 + j % rec_group];
                }
                for (uint32_t i = me; i < n * rec_rates; i += rec_items) rate[i] = rates[((size_t) (at + i / rec_rates) * c.heads + h) * rec_rates + i % rec_rates];
                sycl::group_barrier(it.get_group());
                for (uint32_t r = 0; r < n; ++r) {
                    const uint32_t in = r * 4 * rec_key + lane;
                    float w[rec_rates], delta[2][3];
                    for (uint32_t i = 0; i < rec_rates; ++i) w[i] = rate[r * rec_rates + i];
                    // Products of the decayed state with q and the keys. The products between the keys then give what each
                    // step sees after the steps before it.
                    for (uint32_t a = 0; a < 2; ++a) {
                        float dot[4] = {};
                        for (uint32_t e = 0; e < rec_each; ++e) {
                            m[a][e] *= w[0];
                            for (uint32_t i = 0; i < 4; ++i) dot[i] = sycl::fma(m[a][e], vec[in + i * rec_key + e * rec_lanes], dot[i]);
                        }
                        for (float &x : dot) x = sycl::reduce_over_group(sg, x, sycl::plus<float>());
                        const uint32_t row = r * 3 * rec_group + own + a;
                        const float d0 = w[1] * (val[row] - dot[1]);
                        const float d1 = w[2] * (val[row + rec_group] - sycl::fma(d0, w[4], dot[2]));
                        const float d2 = w[3] * (val[row + 2 * rec_group] - sycl::fma(d1, w[6], sycl::fma(d0, w[5], dot[3])));
                        delta[a][0] = d0, delta[a][1] = d1, delta[a][2] = d2;
                        if (!lane)
                            o[((size_t) (at + r) * c.heads + h) * c.value + v0 + own + a] =
                                sycl::fma(d2, w[9], sycl::fma(d1, w[8], sycl::fma(d0, w[7], dot[0]))) * scale;
                    }
                    for (uint32_t e = 0; e < rec_each; ++e)
                        for (uint32_t i = 0; i < 3; ++i) {
                            const float k = vec[in + (1 + i) * rec_key + e * rec_lanes];
                            for (uint32_t a = 0; a < 2; ++a) m[a][e] = sycl::fma(delta[a][i], k, m[a][e]);
                        }
                    if (at + r + 1 >= first_kept)
                        for (uint32_t a = 0; a < 2; ++a)
                            for (uint32_t e = 0; e < rec_each; ++e) c.m[(size_t) ((pos + at + r + 1) % c.snaps) * snap + cell + a * rec_key + e * rec_lanes] = m[a][e];
                }
                sycl::group_barrier(it.get_group());
            }
        });
    });
    // As head_norm(), one sub-group per head.
    const float *gate = y + at_gate, *weight = c.norm;
    const uint32_t n = c.value;
    q.parallel_for(nd_range<2>({rows, (size_t) c.heads * rec_lanes}, {1, rec_lanes}), [=](nd_item<2> it) [[sycl::reqd_sub_group_size(rec_lanes)]] {
        const size_t r = it.get_global_id(0), h = it.get_group(1), at = (r * c.heads + h) * n;
        const uint32_t lane = (uint32_t) it.get_sub_group().get_local_linear_id();
        float sum = 0.0f;
        for (uint32_t v = lane; v < n; v += rec_lanes) {
            const float x = o[at + v] * silu(gate[r * ys + h * n + v]);
            out[at + v] = x;
            sum = sycl::fma(x, x, sum);
        }
        sum = sycl::reduce_over_group(it.get_sub_group(), sum, sycl::plus<float>());
        const float f = 1.0f / sycl::sqrt(sum / (float) n + eps);
        for (uint32_t v = lane; v < n; v += rec_lanes) out[at + v] = out[at + v] * f * weight[h * n + v];
    });
}

}  // namespace msy::base
