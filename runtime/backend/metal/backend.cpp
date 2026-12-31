// libmoenet_metal: moenet's segment backend for Apple GPUs. Interface and arithmetic: ../moenet_backend.h.
// Ported from ../sycl/moenet_sycl.cpp. The GPU is behind engine.hpp, so this file also runs with the emulation.
// SPDX-License-Identifier: MIT
#include "../moenet_backend.h"
#include "../tensors.hpp"
#include "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mmt {
typedef uint32_t uint;
#include "params.h"
}  // namespace mmt

using namespace mmt;

namespace {

constexpr uint32_t B = MNB_BLOCK, T = MNB_TILE;

struct failure { std::string text; };
[[noreturn]] void fail(const char *format, ...) {
    char text[400];
    va_list args;
    va_start(args, format);
    std::vsnprintf(text, sizeof text, format, args);
    va_end(args);
    throw failure{text};
}

thread_local std::string g_error;

uint32_t up(uint32_t a, uint32_t b) { return (a + b - 1) / b * b; }
void put(char *to, size_t size, const std::string &text) { std::snprintf(to, size, "%s", text.c_str()); }

// "key=value;key=value"
std::map<std::string, std::string> parse_options(const char *text) {
    std::map<std::string, std::string> out;
    std::string s = text ? text : "";
    for (size_t at = 0; at < s.size();) {
        size_t end = s.find(';', at);
        if (end == std::string::npos) end = s.size();
        const std::string item = s.substr(at, end - at);
        const size_t eq = item.find('=');
        if (!item.empty() && eq == std::string::npos) fail("option without a value: %s", item.c_str());
        if (!item.empty()) out[item.substr(0, eq)] = item.substr(eq + 1);
        at = end + 1;
    }
    return out;
}

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct mat { uint32_t k = 0, n = 0; uint32_t *code = nullptr; uint16_t *scale = nullptr; };
struct experts {
    uint32_t k = 0, n = 0, count = 0;
    uint8_t *data = nullptr;
    size_t code_bytes() const { return (size_t) n * k / 2; }
    size_t blob_bytes() const { return (code_bytes() + (size_t) n * (k / B) + 63) / 64 * 64; }
};
// Quantized inputs: 32 codes of block b and row r start at dword b*sb + r*sr; their scale is d[b*db + r*dr].
struct acts { uint32_t *code = nullptr; float *d = nullptr; uint32_t sb = 0, sr = 0, db = 0, dr = 0; };
acts block_major(uint32_t *c, float *d, uint32_t rows) { return {c, d, rows * 8, 8, rows, 1}; }
acts row_major(uint32_t *c, float *d, uint32_t blocks) { return {c, d, 8, blocks * 8, 1, blocks}; }

enum class way { baseline, simd, tensor };
const char *path_name(way w) { return w == way::tensor ? "matrix" : w == way::simd ? "simd" : "baseline"; }

// Splits 0..n between host threads.
template <class F> void share(uint64_t n, int threads, F f) {
    const uint64_t each = (n + (uint64_t) threads - 1) / (uint64_t) threads;
    std::vector<std::thread> pool;
    for (uint64_t at = each; at < n; at += each) pool.emplace_back([=, &f] { f(at, std::min(n, at + each)); });
    f((uint64_t) 0, std::min(n, each));
    for (auto &t : pool) t.join();
}

}  // namespace

struct mnb_device {
    std::unique_ptr<engine> gpu;
    std::string path, error;
    way products = way::baseline;
    // With the option kernels=measure, warm() times every path and `best` names the fastest for 1, 2, 4, 8 and 16 rows. With
    // kernels=change, for tests, every batch takes the next path. Both need paths that agree in every bit.
    enum { fixed, measure, change } kernels = fixed;
    std::vector<way> ways;
    way best[5] = {};
    bool measured = false;
    uint32_t batches = 0;
    uint32_t fewest = 8;  // rows of the smallest tensor operation in use: 8 or 16
    bool profile = false;
    mmt::engine::awake awake = mmt::engine::awake::mains;  // keep the GPU busy in short pauses
    int threads = 1;
    uint64_t max_alloc = 0;
    std::map<std::string, std::pair<double, uint64_t>> times;

    template <class P> void run(const char *kernel, const P &p, std::initializer_list<const void *> buffers, uint32_t x, uint32_t y, uint32_t group) {
        gpu->run(kernel, &p, sizeof p, buffers, x, y, group);
    }
    template <class P> void items(const char *kernel, const P &p, std::initializer_list<const void *> buffers, uint32_t x, uint32_t y) {
        run(kernel, p, buffers, x, y, std::min(x, 64u));
    }

    // ---- kernels with their arguments ----

    void quantize(const float *x, uint32_t rows, uint32_t padded, uint32_t stride, uint32_t k, const acts &a, float clamp = 0.0f) {
        items("quantize", quantize_args{rows, stride, a.sb, a.sr, a.db, a.dr, clamp}, {x, a.code, a.d}, k / B, padded);
    }
    // All outputs of w. rows as padded() gives them.
    void product(way by, const mat &w, const acts &a, uint32_t rows, float *y, uint32_t stride) {
        const product_args p{w.k, a.sb, a.sr, a.db, a.dr, stride};
        const std::initializer_list<const void *> buffers = {w.code, w.scale, a.code, a.d, y};
        if (by == way::tensor) {  // one simdgroup per tile of 64 outputs
            const uint32_t each = rows % 16 ? 8 : 16;
            run(each == 16 ? "product_tensor_16" : "product_tensor_8", p, buffers, w.n / T * 32, rows / each, 32);
            return;
        }
        const uint32_t each = rows % 8 == 0 ? 8 : rows % 4 == 0 ? 4 : rows % 2 == 0 ? 2 : 1;
        const std::string name = std::string(by == way::baseline ? "product_int_" : "product_simd_") + std::to_string(each);
        items(name.c_str(), p, buffers, w.n, rows / each);
    }
    // Pair i multiplies expert ids[i] with input row i / share.
    void expert_product(way by, const experts &w, const uint32_t *ids, uint32_t pairs, uint32_t share, const acts &a, float *y) {
        items(by == way::baseline ? "expert_int" : "expert_simd",
              expert_args{w.k, w.n, share, (uint32_t) w.blob_bytes(), (uint32_t) w.code_bytes(), a.sb, a.sr, a.db, a.dr}, {w.data, ids, a.code, a.d, y}, w.n, pairs);
    }
    void dense_product(const float *w, uint32_t k, uint32_t n, const float *x, uint32_t rows, float *part, float *y, uint32_t stride) {
        const uint32_t pieces = (k + 127) / 128;
        uint32_t r = 0;
        for (const uint32_t each : {8u, 2u, 1u})
            for (; r + each <= rows; r += each)
                items(each == 8 ? "dense_8" : each == 2 ? "dense_2" : "dense_1", dense_args{k, n, r, rows, pieces, stride}, {w, x, part}, n, pieces);
        items("dense_sum", dense_args{k, n, 0, rows, pieces, stride}, {part, y}, n, rows);
    }
    void copy_act(const float *x, uint32_t stride, uint32_t rows, uint32_t k, float clamp, float *y) { items("copy_act", copy_args{stride, k, clamp}, {x, y}, k, rows); }
    // Without a weight: y = X read. `weight` must still be a buffer.
    void rms(const float *x, uint32_t streams, const std::vector<float> &read, const float *weight, uint32_t rows, uint32_t n, float eps, float *y) {
        rms_args p{streams, n, weight ? 1u : 0u, eps, {}};
        std::copy(read.begin(), read.end(), p.read);
        run("rms", p, {x, weight ? weight : x, y}, 32, rows, 32);
    }
    void norm(const float *x, uint32_t stride, const float *weight, const float *bias, uint32_t rows, uint32_t n, float eps, float *y) {
        run("norm", norm_args{stride, n, eps}, {x, weight, bias, y}, 32, rows, 32);
    }
    void residual(float *x, const residual_args &m, const float *y, uint32_t rows) { items("residual", m, {x, y}, m.n, rows); }
    void store_half(const float *x, uint32_t stride, uint32_t rows, uint32_t n, uint16_t *out) { items("store_half", copy_args{stride, n, 0}, {x, out}, n, rows); }
    void head_norm(const float *o, const float *gate, uint32_t gs, const float *weight, uint32_t rows, uint32_t heads, uint32_t n, float eps, float *out) {
        items("head_norm", head_norm_args{gs, heads, n, gate ? 1u : 0u, eps}, {o, gate ? gate : o, weight, out}, heads, rows);
    }
    void index_scores(const float *iq, uint32_t qs, const float *iw, uint32_t ws, const uint16_t *keys, uint32_t pos, uint32_t rows, uint32_t heads, uint32_t dim,
                      float *score, uint32_t stride) {
        for (uint32_t r = 0; r < rows;) {
            const uint32_t each = r + 4 <= rows ? 4 : 1;
            const std::string name = "scores_" + std::to_string(each) + "_" + std::to_string(heads);
            items(name.c_str(), score_args{qs, ws, pos, r, dim, stride}, {iq, iw, keys, score}, pos + r + each, 1);
            r += each;
        }
    }
    // score needs no values when every row has at most `top` positions, but must be a buffer.
    void select_top(const float *score, uint32_t stride, uint32_t pos, uint32_t rows, uint32_t top, uint32_t *picked) {
        run("select_top", select_args{stride, pos, top}, {score, picked}, 256, rows, 256);
    }
    void attend(const float *query, uint32_t qs, const uint16_t *keys, const uint16_t *values, const uint32_t *picked, uint32_t top, uint32_t pos, uint32_t rows,
                uint32_t heads, uint32_t dim, float *prob, float *out) {
        const attend_args p{qs, top, pos, dim};
        const std::string h = std::to_string(heads);
        items(("attend_dot_" + h).c_str(), p, {query, keys, picked, prob}, std::min(pos + rows, top), rows);
        run(("attend_softmax_" + h).c_str(), p, {prob}, 32, rows * heads, 32);
        items(("attend_sum_" + h).c_str(), p, {prob, values, picked, out}, dim, rows);
    }

    void wait() { gpu->wait(); }
};

namespace {

// Memory owned by a segment. The host and the GPU use the same addresses.
struct arena {
    mnb_device *dev = nullptr;
    size_t bytes = 0;
    std::vector<void *> all;
    arena() = default;
    explicit arena(mnb_device *d) : dev(d) {}
    arena(const arena &) = delete;
    ~arena() {
        if (all.empty()) return;
        try { dev->wait(); } catch (...) {}
        for (void *p : all) dev->gpu->free(p);
    }
    template <class V> V *get(size_t n, const char *what) {
        const size_t size = std::max<size_t>(n * sizeof(V), 64);
        if (dev->max_alloc && size > dev->max_alloc) fail("%s needs %zu bytes in one buffer, the device allows %llu", what, size, (unsigned long long) dev->max_alloc);
        all.push_back(nullptr);
        all.back() = dev->gpu->alloc(size, what);
        bytes += size;
        return (V *) all.back();
    }
};

struct recurrent {
    uint32_t slots = 0;
    const float *conv_w = nullptr, *a = nullptr, *dt = nullptr, *norm = nullptr;
    float *u = nullptr;  // [slots][width], row of position p at p % slots
    float *m = nullptr;  // [snaps][H][V][D], state after `end` rows at end % snaps
};

struct part {
    std::string name;
    uint32_t n = 0, at = 0;     // outputs, first output in the bundle
    float *dense = nullptr;     // [K][n] when the tensor is not quantized
    bool loaded = false;
};

// Linear layers that share an input are one matrix, so they run as one kernel.
struct bundle {
    std::vector<part> parts;
    mat w;                      // zero rows where a part is dense
    uint32_t used = 0;          // outputs before padding
    bool any_dense = false, any_quantized = false;
};

struct tensor_slot { bool loaded = false; uint64_t k, n, m; };

struct layer {
    mnb_layer desc{};
    std::map<std::string, tensor_slot> slots;
    std::map<std::string, float *> vectors;          // device
    std::map<std::string, std::vector<float>> small; // host: residual stream weights
    bundle mixer, output, index_query, index_weight; // mixers
    bundle gate, latent_down, latent_up, shared_up, shared_down;
    experts up, down;
    uint16_t *keys = nullptr, *values = nullptr, *index = nullptr;
    recurrent rec;
};

bool is_linear_type(uint32_t t) { return t == MNB_Q8_0 || t == MNB_F32 || t == MNB_F16 || t == MNB_BF16; }

float read_float(const uint8_t *p, uint32_t type) {
    if (type == MNB_F32) { float v; std::memcpy(&v, p, 4); return v; }
    uint16_t h;
    std::memcpy(&h, p, 2);
    return type == MNB_BF16 ? mnb::bf16_to_float(h) : mnb::half_to_float(h);
}

}  // namespace

struct mnb_segment {
    mnb_device *dev = nullptr;
    mnb_segment_desc d{};
    std::vector<layer> layers;
    arena weights, state, scratch;
    bool finished = false, broken = false;
    bool measuring = false;
    uint32_t end = 0, floor = 0, rows_cap = 0, top = 0, snaps = 0;
    uint32_t rec_width = 0;

    // scratch
    float *x = nullptr, *a = nullptr, *f = nullptr, *r = nullptr, *y = nullptr, *mix = nullptr, *ffn = nullptr, *dense_part = nullptr, *dense_in = nullptr;
    uint32_t *codes = nullptr;
    float *scales = nullptr;
    float *logits = nullptr, *expert_w = nullptr, *latent = nullptr, *mid = nullptr, *low = nullptr, *z = nullptr, *shared = nullptr;
    uint32_t *pick = nullptr, *ids = nullptr;
    float *gate_p = nullptr, *score_e = nullptr;
    // Private expert counts. With MNB_EXPERT_FILE each routed block of a batch has its own
    // part of `ids`, so that the choices outlive the block. The host reads the same memory.
    uint32_t *chosen = nullptr;  // where `ids` starts, or null without a list
    uint32_t chosen_rows = 0;    // rows of a finished decode that nobody has read yet
    bool listing = false;        // on from the first read, so warm-up is never listed
    float *iq_in = nullptr, *iq = nullptr, *iw = nullptr, *ik = nullptr, *score = nullptr, *prob = nullptr, *att = nullptr;
    uint32_t *picked = nullptr;
    float *t = nullptr, *lens = nullptr, *o = nullptr, *gated = nullptr;

    // ---- creation ----

    void want(layer &l, const std::string &name, uint64_t k, uint64_t n = 1, uint64_t m = 1) { l.slots[name] = {false, k, n, m}; }

    void make_bundle(layer &l, bundle &b, uint32_t k, const std::vector<std::pair<std::string, uint32_t>> &parts) {
        if (k % B) fail("block %d: %s needs an input width that is a multiple of 32", l.desc.block, parts[0].first.c_str());
        for (const auto &p : parts) {
            part x;
            x.name = p.first;
            x.n = p.second;
            x.at = b.used;
            b.used += p.second;
            b.parts.push_back(x);
            want(l, p.first, k, p.second);
        }
        b.w.k = k;
        b.w.n = up(b.used, T);
    }

    void create(const mnb_segment_desc &desc) {
        mnb::check_desc(&desc);
        d = desc;
        if (d.streams > 4) fail("unsupported stream count");
        if (d.width % T) fail("the width must be a multiple of %u", T);
        rows_cap = up(d.max_rows, 16);
        top = std::min(d.index_top_k, d.capacity);
        snaps = d.max_rollback + 1;
        for (arena *m : {&weights, &state, &scratch}) m->dev = dev;
        const uint32_t E = d.width, S = d.streams;
        for (uint32_t i = 0; i < d.n_layers; ++i) {
            layers.emplace_back();
            layer &l = layers.back();
            l.desc = d.layers[i];
            want(l, "attn_norm.weight", E);
            want(l, "hc_attn_read.weight", S);
            want(l, "hc_attn_write.weight", S);
            want(l, "hc_attn_mix.weight", S, S);
            if (l.desc.mixer == MNB_MIXER_ATTENTION) {
                if ((d.heads != 32 && d.heads != 16 && d.heads != 4) || (d.index_heads != 8 && d.index_heads != 4 && d.index_heads != 2)) fail("no kernels for %u attention heads of %u and %u index heads of %u", d.heads, d.head_dim, d.index_heads, d.index_dim);
                const uint32_t hd = d.heads * d.head_dim;
                make_bundle(l, l.mixer, E, {{"attn_q.weight", hd}, {"attn_k.weight", d.head_dim}, {"attn_v.weight", d.head_dim}, {"indexer.attn_k.weight", d.index_dim}});
                make_bundle(l, l.output, hd, {{"attn_output.weight", E}});
                make_bundle(l, l.index_query, E, {{"indexer.attn_q_b.weight", d.index_heads * d.index_dim}});
                make_bundle(l, l.index_weight, E, {{"indexer.proj.weight", d.index_heads}});
                want(l, "indexer.k_norm.weight", d.index_dim);
                want(l, "indexer.k_norm.bias", d.index_dim);
                want(l, "indexer.q_norm.weight", E);
                want(l, "indexer.q_norm.bias", E);
                l.keys = state.get<uint16_t>((size_t) d.capacity * d.head_dim, "attention keys");
                l.values = state.get<uint16_t>((size_t) d.capacity * d.head_dim, "attention values");
                l.index = state.get<uint16_t>((size_t) d.capacity * d.index_dim, "index keys");
            } else if (l.desc.mixer == MNB_MIXER_RECURRENT) {
                const uint32_t H = d.rnn_heads, D = d.rnn_key, V = d.rnn_value, R = d.rnn_steps;
                if (D % 32 || D > 256 || d.rnn_conv > 32) fail("unsupported recurrent sizes");
                rec_width = H * D * (1 + R) + H * V * R;
                make_bundle(l, l.mixer, E, {{"attn_q.weight", H * D}, {"attn_k.weight", H * D * R}, {"attn_v.weight", H * V * R},
                                            {"attn_gate.weight", H * V}, {"ssm_alpha.weight", H}, {"ssm_beta.weight", H * R}});
                make_bundle(l, l.output, H * V, {{"attn_output.weight", E}});
                want(l, "ssm_conv1d.weight", d.rnn_conv, rec_width);
                want(l, "ssm_a.weight", H);
                want(l, "ssm_dt.bias", H);
                want(l, "ssm_norm.weight", H * V);
                recurrent &c = l.rec;
                c.slots = d.rnn_conv + d.max_rollback + d.max_rows;
                c.u = state.get<float>((size_t) c.slots * rec_width, "convolution state");
                c.m = state.get<float>((size_t) snaps * H * V * D, "recurrent state");
            } else fail("block %d: unknown mixer", l.desc.block);
            if (l.desc.ffn != MNB_FFN_NONE) {
                want(l, "ffn_norm.weight", E);
                want(l, "hc_ffn_read.weight", S);
                want(l, "hc_ffn_write.weight", S);
                want(l, "hc_ffn_mix.weight", S, S);
            }
            if (l.desc.ffn == MNB_FFN_DENSE) {
                make_bundle(l, l.shared_up, E, {{"ffn_up.weight", d.dense_width}});
                make_bundle(l, l.shared_down, d.dense_width, {{"ffn_down.weight", E}});
            } else if (l.desc.ffn == MNB_FFN_ROUTED) {
                if (d.latent % T || d.expert_width % T) fail("unsupported expert sizes");
                want(l, "ffn_pre_exp_norm.weight", E);
                want(l, "hc_moe_read.weight", S);
                want(l, "ffn_routed_norm.weight", d.latent);
                want(l, "exp_probs_b.bias", d.experts);
                make_bundle(l, l.gate, E, {{"ffn_gate_inp.weight", d.experts}});
                make_bundle(l, l.latent_down, E, {{"ffn_latent_down.weight", d.latent}});
                make_bundle(l, l.latent_up, d.latent, {{"ffn_latent_up.weight", E}});
                make_bundle(l, l.shared_up, E, {{"ffn_up_shexp.weight", d.expert_width}});
                make_bundle(l, l.shared_down, d.expert_width, {{"ffn_down_shexp.weight", E}});
                want(l, "ffn_up_exps.weight", d.latent, d.expert_width, d.experts);
                want(l, "ffn_down_exps.weight", d.expert_width, d.latent, d.experts);
                l.up = {d.latent, d.expert_width, d.experts, nullptr};
                l.down = {d.expert_width, d.latent, d.experts, nullptr};
            } else if (l.desc.ffn != MNB_FFN_NONE) fail("block %d: unknown feed-forward part", l.desc.block);
        }
    }

    // ---- loading ----

    // Rows of raw Q8_0 blocks become outputs n0.. of w. New memory: the GPU does not use it yet.
    void load_q8(mat &w, const uint8_t *data, uint32_t n0, uint64_t rows) {
        const uint32_t blocks = w.k / B;
        share(rows, dev->threads, [&](uint64_t from, uint64_t to) {
            for (uint64_t i = from; i < to; ++i) {
                const uint64_t n = n0 + i;
                const uint8_t *p = data + i * blocks * 34;
                for (uint32_t b = 0; b < blocks; ++b, p += 34) {
                    const size_t at = ((size_t) (n / T) * blocks + b) * T + n % T;
                    std::memcpy(&w.scale[at], p, 2);
                    std::memcpy(&w.code[at * 8], p + 2, 32);
                }
            }
        });
    }
    void load_experts(experts &w, const uint8_t *data, const char *name) {
        const size_t blob = w.blob_bytes(), codes_at = w.code_bytes();
        const uint32_t blocks = w.k / B;
        w.data = weights.get<uint8_t>(w.count * blob, name);
        share((uint64_t) w.count * w.n, dev->threads, [&](uint64_t from, uint64_t to) {
            for (uint64_t i = from; i < to; ++i) {
                const uint64_t n = i % w.n;
                const uint8_t *p = data + i * blocks * 17;
                uint8_t *out = w.data + i / w.n * blob;
                for (uint32_t b = 0; b < blocks; ++b, p += 17) {
                    const size_t at = ((size_t) (n / T) * blocks + b) * T + n % T;
                    out[codes_at + at] = p[0];
                    std::memcpy(out + at * 16, p + 1, 16);
                }
            }
        });
    }
    float *upload(arena &m, const std::vector<float> &v, const char *name) {
        float *p = m.get<float>(v.size(), name);
        std::memcpy(p, v.data(), v.size() * 4);
        return p;
    }

    void load(const mnb_tensor &t) {
        if (finished) fail("the segment is already finished");
        if (!t.name || !t.data) fail("a tensor needs a name and data");
        layer *l = nullptr;
        for (layer &x : layers) if (x.desc.block == t.block) l = &x;
        const std::string name = t.name;
        const auto slot = l ? l->slots.find(name) : std::map<std::string, tensor_slot>::iterator{};
        if (!l || slot == l->slots.end()) fail("block %d has no tensor %.80s here", t.block, t.name);
        tensor_slot &s = slot->second;
        if (s.loaded) fail("block %d: %s was given twice", t.block, name.c_str());
        if (t.k != s.k || t.n != s.n || t.m != s.m) fail("block %d: %s has the wrong shape", t.block, name.c_str());
        const uint64_t values = t.k * t.n * t.m;
        uint64_t bytes = 0;
        switch (t.type) {
            case MNB_F32: bytes = values * 4; break;
            case MNB_F16: case MNB_BF16: bytes = values * 2; break;
            case MNB_Q8_0: bytes = values / 32 * 34; break;
            case MNB_MXFP4: bytes = values / 32 * 17; break;
            default: fail("block %d: %s has an unknown type", t.block, name.c_str());
        }
        if (bytes != t.bytes || ((t.type == MNB_Q8_0 || t.type == MNB_MXFP4) && t.k % B)) fail("block %d: %s has the wrong size", t.block, name.c_str());
        const uint8_t *data = (const uint8_t *) t.data;

        if (s.m > 1 || name == "ffn_up_exps.weight" || name == "ffn_down_exps.weight") {
            if (t.type != MNB_MXFP4) fail("block %d: %s must be MXFP4", t.block, name.c_str());
            load_experts(name == "ffn_up_exps.weight" ? l->up : l->down, data, "experts");
            s.loaded = true;
            return;
        }
        for (bundle *b : {&l->mixer, &l->output, &l->index_query, &l->index_weight, &l->gate, &l->latent_down, &l->latent_up, &l->shared_up, &l->shared_down})
            for (part &p : b->parts) {
                if (p.name != name) continue;
                if (!is_linear_type(t.type)) fail("block %d: %s has an unsupported type", t.block, name.c_str());
                if (t.type == MNB_Q8_0) {
                    if (!b->w.code) {
                        b->w.code = weights.get<uint32_t>((size_t) b->w.n * b->w.k / 4, name.c_str());
                        b->w.scale = weights.get<uint16_t>((size_t) b->w.n * (b->w.k / B), name.c_str());
                        std::memset(b->w.code, 0, (size_t) b->w.n * b->w.k);
                        std::memset(b->w.scale, 0, (size_t) b->w.n * (b->w.k / B) * 2);
                    }
                    load_q8(b->w, data, p.at, t.n);
                    b->any_quantized = true;
                } else {
                    const size_t size = t.type == MNB_F32 ? 4 : 2;
                    std::vector<float> v(values);
                    for (uint64_t n = 0; n < t.n; ++n)
                        for (uint64_t k = 0; k < t.k; ++k) v[k * t.n + n] = read_float(data + (n * t.k + k) * size, t.type);
                    p.dense = upload(weights, v, name.c_str());
                    b->any_dense = true;
                }
                p.loaded = s.loaded = true;
                return;
            }
        if (t.type != MNB_F32 && t.type != MNB_F16 && t.type != MNB_BF16) fail("block %d: %s has an unsupported type", t.block, name.c_str());
        const size_t size = t.type == MNB_F32 ? 4 : 2;
        std::vector<float> v(values);
        if (name == "ssm_conv1d.weight") {
            for (uint64_t n = 0; n < t.n; ++n)
                for (uint64_t k = 0; k < t.k; ++k) v[k * t.n + n] = read_float(data + (n * t.k + k) * size, t.type);
        } else
            for (uint64_t i = 0; i < values; ++i) v[i] = read_float(data + i * size, t.type);
        if (name.compare(0, 3, "hc_") == 0) l->small[name] = v;
        else l->vectors[name] = upload(weights, v, name.c_str());
        s.loaded = true;
    }

    void finish() {
        if (finished) fail("the segment is already finished");
        uint32_t k_max = d.width, y_max = 0, dense_n = 0;
        bool any_att = false, any_rec = false, any_moe = false;
        for (layer &l : layers) {
            for (const auto &s : l.slots) if (!s.second.loaded) fail("block %d: %s is missing", l.desc.block, s.first.c_str());
            for (bundle *b : {&l.mixer, &l.output, &l.index_query, &l.index_weight, &l.gate, &l.latent_down, &l.latent_up, &l.shared_up, &l.shared_down}) {
                k_max = std::max(k_max, b->w.k);
                y_max = std::max(y_max, b->w.n);
                for (const part &p : b->parts) if (p.dense) dense_n = std::max(dense_n, p.n * ((b->w.k + 127) / 128));
            }
            if (l.desc.mixer == MNB_MIXER_ATTENTION) any_att = true;
            else {
                any_rec = true;
                l.rec.conv_w = l.vectors.at("ssm_conv1d.weight");
                l.rec.a = l.vectors.at("ssm_a.weight");
                l.rec.dt = l.vectors.at("ssm_dt.bias");
                l.rec.norm = l.vectors.at("ssm_norm.weight");
            }
            if (l.desc.ffn == MNB_FFN_ROUTED) any_moe = true;
        }
        const size_t R = rows_cap, E = d.width;
        auto floats = [&](size_t n, const char *what) { return scratch.get<float>(n, what); };
        const size_t pairs = any_moe ? R * d.experts_used : 0;
        size_t code_bytes = R * k_max;
        if (any_moe) code_bytes = std::max(code_bytes, pairs * d.expert_width);
        x = floats(R * E * d.streams, "streams");
        a = floats(R * E, "scratch");
        f = floats(R * E, "scratch");
        r = floats(R * E, "scratch");
        y = floats(R * y_max, "scratch");
        mix = floats(R * E, "scratch");
        ffn = floats(R * E, "scratch");
        dense_part = floats(R * std::max(dense_n, 1u), "scratch");
        dense_in = floats(dense_n ? R * k_max : 1, "scratch");
        codes = scratch.get<uint32_t>(code_bytes / 4, "codes");
        scales = floats(code_bytes / B, "scales");
        if (any_moe) {
            logits = floats(R * up(d.experts, T), "scratch");
            pick = scratch.get<uint32_t>(R * d.experts, "scratch");
            gate_p = floats(R * d.experts, "scratch");
            score_e = floats(R * d.experts, "scratch");
            const char *profile = std::getenv("MNB_EXPERT_FILE");
            const bool list = profile && *profile;
            ids = scratch.get<uint32_t>(std::max(pairs * (list ? routed_blocks() : 1), R), "scratch");
            if (list) chosen = ids;
            expert_w = floats(pairs, "scratch");
            latent = floats(R * d.latent, "scratch");
            mid = floats(std::max(pairs, R) * d.expert_width, "scratch");
            low = floats(std::max(pairs, R) * d.latent, "scratch");
            z = floats(R * d.latent, "scratch");
            shared = floats(R * E, "scratch");
        }
        if (any_att) {
            iq_in = floats(R * E, "scratch");
            iq = floats(R * up(d.index_heads * d.index_dim, T), "scratch");
            iw = floats(R * up(d.index_heads, T), "scratch");
            ik = floats(R * d.index_dim, "scratch");
            score = floats(d.capacity > top ? R * d.capacity : 1, "index scores");
            picked = scratch.get<uint32_t>(R * top, "scratch");
            prob = floats(R * d.heads * top, "scratch");
            att = floats(R * d.heads * d.head_dim, "scratch");
        }
        if (any_rec) {
            t = floats(R * rec_width, "scratch");
            lens = floats(R * d.rnn_heads * (1 + d.rnn_steps), "scratch");
            o = floats(R * d.rnn_heads * d.rnn_value, "scratch");
            gated = floats(R * d.rnn_heads * d.rnn_value, "scratch");
        }
        dev->gpu->keep(dev->awake);
        finished = true;
        reset(0);
    }

    // ---- state ----

    void need_ready() { if (!finished) fail("the segment is not finished"); }

    void reset(uint32_t pos) {
        need_ready();
        if (pos > d.capacity) fail("position %u is beyond the capacity %u", pos, d.capacity);
        dev->wait();
        chosen_rows = 0;
        if (chosen) ids = chosen;
        for (layer &l : layers) {
            if (l.desc.mixer == MNB_MIXER_ATTENTION) {
                if (!pos) continue;  // positions at and after the end are never read before they are written
                std::memset(l.keys, 0, (size_t) pos * d.head_dim * 2);
                std::memset(l.values, 0, (size_t) pos * d.head_dim * 2);
                std::memset(l.index, 0, (size_t) pos * d.index_dim * 2);
            } else {
                std::memset(l.rec.u, 0, (size_t) l.rec.slots * rec_width * 4);
                std::memset(l.rec.m, 0, (size_t) snaps * d.rnn_heads * d.rnn_value * d.rnn_key * 4);
            }
        }
        end = floor = pos;
        broken = false;
    }

    void rollback(uint32_t pos) {
        need_ready();
        if (broken) fail("a decode failed: reset the segment first");
        if (pos > end || end - pos > d.max_rollback) fail("cannot roll back from %u to %u (at most %u rows)", end, pos, d.max_rollback);
        if (pos < floor) fail("cannot roll back to %u: the state is kept from %u on", pos, floor);
        end = pos;
    }

    // ---- computing ----

    uint32_t padded(uint32_t rows) const {
        if (dev->products == way::tensor) return rows <= 8 && dev->fewest <= 8 ? 8 : up(rows, 16);
        return rows <= 2 ? rows : rows <= 4 ? 4 : up(rows, 8);
    }

    void timed(const char *what) {
        if (!dev->profile) return;
        dev->wait();
        static thread_local double last = 0;
        const double t = now_ms();
        if (what) { auto &e = dev->times[what]; e.first += t - last; ++e.second; }
        last = t;
    }

    // out: [rows][b.w.n]. With clamp > 0 the input goes through act() first.
    void linear(bundle &b, const float *in, uint32_t stride, uint32_t rows, float *out, float clamp = 0.0f) {
        const uint32_t pad = padded(rows);
        if (b.any_quantized) {
            const acts c = block_major(codes, scales, pad);
            dev->quantize(in, rows, pad, stride, b.w.k, c, clamp);
            dev->product(dev->products, b.w, c, pad, out, b.w.n);
        }
        if (!b.any_dense) return;
        if (clamp > 0.0f || stride != b.w.k) {
            dev->copy_act(in, stride, rows, b.w.k, clamp, dense_in);
            in = dense_in;
        }
        for (const part &p : b.parts) if (p.dense) dev->dense_product(p.dense, b.w.k, p.n, in, rows, dense_part, out + p.at, b.w.n);
    }

    // Everything between the linear layers of a recurrent block. in: [rows][stride] holds u, then gate, alpha and beta.
    void recur(layer &l, const float *in, uint32_t stride, uint32_t pos, uint32_t rows) {  // -> gated
        const uint32_t H = d.rnn_heads, V = d.rnn_value, kept = rows > d.max_rollback ? rows - d.max_rollback : 1;
        const recur_args p{H, d.rnn_key, V, d.rnn_steps, d.rnn_conv, rec_width, l.rec.slots, snaps, stride, l.mixer.parts[4].at, l.mixer.parts[5].at, pos, rows, kept, d.decay_min};
        dev->items("recur_conv", p, {in, l.rec.conv_w, l.rec.u, t}, rec_width, rows);
        dev->items("recur_keep", p, {in, l.rec.u}, rec_width, rows);
        dev->items("recur_length", p, {t, lens}, H * (1 + d.rnn_steps), rows);
        dev->run("recur_update", p, {in, t, lens, l.rec.a, l.rec.dt, l.rec.m, o}, 32, H * V, 32);
        dev->head_norm(o, in + l.mixer.parts[3].at, stride, l.rec.norm, rows, H, V, d.rms_eps, gated);
    }

    void mixer(layer &l, uint32_t pos, uint32_t rows) {  // a -> mix, state stored for pos .. pos+rows
        linear(l.mixer, a, d.width, rows, y);
        timed("mixer in");
        const uint32_t ys = l.mixer.w.n;
        if (l.desc.mixer == MNB_MIXER_ATTENTION) {
            const uint32_t hd = d.heads * d.head_dim, at_k = l.mixer.parts[1].at, at_v = l.mixer.parts[2].at, at_i = l.mixer.parts[3].at;
            dev->store_half(y + at_k, ys, rows, d.head_dim, l.keys + (size_t) pos * d.head_dim);
            dev->store_half(y + at_v, ys, rows, d.head_dim, l.values + (size_t) pos * d.head_dim);
            dev->norm(y + at_i, ys, l.vectors.at("indexer.k_norm.weight"), l.vectors.at("indexer.k_norm.bias"), rows, d.index_dim, d.norm_eps, ik);
            dev->store_half(ik, d.index_dim, rows, d.index_dim, l.index + (size_t) pos * d.index_dim);
            if (pos + rows > top) {
                dev->norm(a, d.width, l.vectors.at("indexer.q_norm.weight"), l.vectors.at("indexer.q_norm.bias"), rows, d.width, d.norm_eps, iq_in);
                linear(l.index_query, iq_in, d.width, rows, iq);
                linear(l.index_weight, a, d.width, rows, iw);
                dev->index_scores(iq, l.index_query.w.n, iw, l.index_weight.w.n, l.index, pos, rows, d.index_heads, d.index_dim, score, d.capacity);
            }
            dev->select_top(score, d.capacity, pos, rows, top, picked);
            timed("attention index");
            dev->attend(y, ys, l.keys, l.values, picked, top, pos, rows, d.heads, d.head_dim, prob, att);
            timed("attention");
            linear(l.output, att, hd, rows, mix);
        } else {
            recur(l, y, ys, pos, rows);
            timed("recurrent");
            linear(l.output, gated, d.rnn_heads * d.rnn_value, rows, mix);
        }
        timed("mixer out");
    }

    void router(layer &l, uint32_t rows) {  // r -> ids, expert_w
        linear(l.gate, r, d.width, rows, logits);
        const route_args p{l.gate.w.n, d.experts, d.experts_used, (d.parts & MNB_PART_LOGIT_ROUTER_V1) ? 1u : 0u, d.expert_scale};
        dev->items("route_score", p, {logits, l.vectors.at("exp_probs_b.bias"), gate_p, score_e}, d.experts, rows);
        dev->items("route_rank", p, {score_e, pick}, d.experts, rows);
        dev->items("route_list", p, {gate_p, pick, ids, expert_w}, 1, rows);
        timed("router");
    }

    void expert_product(const experts &w, uint32_t pairs, uint32_t share, const acts &in, float *out) {
        dev->expert_product(dev->products, w, ids, pairs, share, in, out);
    }

    void feed_forward(layer &l, uint32_t rows) {  // f (and r) -> ffn
        if (l.desc.ffn == MNB_FFN_ROUTED) {
            router(l, rows);
            const uint32_t pairs = rows * d.experts_used;
            linear(l.latent_down, r, d.width, rows, latent);
            timed("latent");
            acts c = row_major(codes, scales, d.latent / B);
            dev->quantize(latent, rows, rows, l.latent_down.w.n, d.latent, c);
            expert_product(l.up, pairs, d.experts_used, c, mid);
            timed("experts up");
            c = row_major(codes, scales, d.expert_width / B);
            dev->quantize(mid, pairs, pairs, d.expert_width, d.expert_width, c, d.relu_clamp);
            expert_product(l.down, pairs, 1, c, low);
            timed("experts down");
            dev->items("mix_experts", route_args{0, d.latent, d.experts_used, 0, 0}, {low, expert_w, z}, d.latent, rows);
            dev->rms(z, 1, {1.0f}, l.vectors.at("ffn_routed_norm.weight"), rows, d.latent, d.rms_eps, z);
            linear(l.latent_up, z, d.latent, rows, shared);
            timed("latent");
        }
        linear(l.shared_up, f, d.width, rows, y);
        linear(l.shared_down, y, l.shared_up.w.n, rows, ffn, d.relu_clamp);
        if (l.desc.ffn == MNB_FFN_ROUTED) dev->items("add", copy_args{d.width, d.width, 0}, {ffn, shared}, d.width, rows);
        timed("shared expert");
    }

    residual_args mix_of(const layer &l, const char *mix_name, const char *write_name) const {
        residual_args m{d.streams, d.width, {}, {}};
        const auto &v = l.small.at(mix_name), &w = l.small.at(write_name);
        std::copy(v.begin(), v.end(), m.mix);
        std::copy(w.begin(), w.end(), m.write);
        return m;
    }

    void block(layer &l, uint32_t pos, uint32_t rows) {
        const uint32_t E = d.width, S = d.streams;
        dev->rms(x, S, l.small.at("hc_attn_read.weight"), l.vectors.at("attn_norm.weight"), rows, E, d.rms_eps, a);
        if (l.desc.ffn == MNB_FFN_ROUTED)
            dev->rms(x, S, l.small.at("hc_moe_read.weight"), l.vectors.at("ffn_pre_exp_norm.weight"), rows, E, d.rms_eps, r);
        timed("streams");
        mixer(l, pos, rows);
        dev->residual(x, mix_of(l, "hc_attn_mix.weight", "hc_attn_write.weight"), mix, rows);
        if (l.desc.ffn == MNB_FFN_NONE) return;
        dev->rms(x, S, l.small.at("hc_ffn_read.weight"), l.vectors.at("ffn_norm.weight"), rows, E, d.rms_eps, f);
        timed("streams");
        feed_forward(l, rows);
        dev->residual(x, mix_of(l, "hc_ffn_mix.weight", "hc_ffn_write.weight"), ffn, rows);
        timed("streams");
    }

    void send(const float *in, float *to, size_t n) { dev->wait(); std::memcpy(to, in, n * 4); }
    void receive(const float *from, float *out, size_t n) { dev->wait(); std::memcpy(out, from, n * 4); }

    size_t routed_blocks() const {
        size_t n = 0;
        for (const layer &l : layers) n += l.desc.ffn == MNB_FFN_ROUTED;
        return n;
    }

    // Ids only, no times. Each decode can be read once.
    int read_experts(mnb_expert_sink_v2_fn sink, void *context) {
        if (!sink) {
            if (listing || !chosen) return -1;
            listing = true;
            chosen_rows = 0;
            return 0;
        }
        if (!chosen_rows) return -1;
        const uint32_t rows = chosen_rows;
        chosen_rows = 0;
        std::vector<int32_t> row((size_t) rows * d.experts_used);
        const uint32_t *at = chosen;
        for (const layer &l : layers) {
            if (l.desc.ffn != MNB_FFN_ROUTED) continue;
            std::copy_n(at, row.size(), row.begin());
            if (sink(context, l.desc.block, rows, d.experts_used, row.data(), -1, -1, -1)) return -1;
            at += row.size();
        }
        return 0;
    }

    void decode(uint32_t pos, uint32_t rows, const float *in, float *out) {
        need_ready();
        if (broken) fail("a decode failed: reset the segment first");
        if (!in || !out) fail("missing input or output");
        if (pos != end) fail("position %u does not continue at %u", pos, end);
        if (!rows || rows > d.max_rows || rows > d.capacity - pos) fail("bad row count %u at position %u", rows, pos);
        broken = true;
        chosen_rows = 0;
        if (chosen) ids = chosen;
        if (dev->kernels == mnb_device::change) dev->products = dev->ways[dev->batches++ % dev->ways.size()];
        else if (dev->kernels == mnb_device::measure && !measuring) dev->products = dev->best[row_class(rows)];
        const size_t n = (size_t) rows * d.width * d.streams;
        timed(nullptr);
        send(in, x, n);
        for (layer &l : layers) {
            block(l, pos, rows);
            dev->gpu->flush();
            if (listing && l.desc.ffn == MNB_FFN_ROUTED) ids += (size_t) rows * d.experts_used;
        }
        if (chosen) ids = chosen;
        receive(x, out, n);
        if (listing) chosen_rows = rows;
        end = pos + rows;
        floor = std::max(floor, end > d.max_rollback ? end - d.max_rollback : 0);
        broken = false;
    }

    void warm() {
        need_ready();
        std::vector<float> v((size_t) d.max_rows * d.width * d.streams, 0.5f);
        // Warm every width, including a four-proposal verification (five
        // rows). Cross the indexer threshold whenever the context allows.
        auto run = [&](uint32_t pos, uint32_t n) {
            reset(pos);
            decode(pos, n, v.data(), v.data());
            std::fill(v.begin(), v.end(), 0.5f);
        };
        for (uint32_t n = 1; n <= d.max_rows; ++n) {
            run(0, n);
            if (d.capacity > top && n < d.capacity) run(std::min(top, d.capacity - n), n);
        }
        if (dev->kernels == mnb_device::measure) measure(v);
        reset(0);
    }

    static uint32_t row_class(uint32_t rows) { return rows <= 1 ? 0 : rows <= 2 ? 1 : rows <= 4 ? 2 : rows <= 8 ? 3 : 4; }

    // Times whole batches of this segment on every path and keeps the fastest for each row count. Which one that is depends
    // on the chip, its number of cores and macOS, so no list of names could tell. A path has to be 5% faster to replace one
    // that comes before it, so a near tie always ends the same way.
    void measure(std::vector<float> &v) {
        measuring = true;
        std::vector<double> ms[5][3];
        // A width limit such as 5 or 12 still uses the next row class.
        const uint32_t last = row_class(d.max_rows);
        const auto width = [&](uint32_t c) { return std::min(1u << c, d.max_rows); };
        const double begin = now_ms();
        for (int turn = 0; turn < 5; ++turn) {
            if (turn && now_ms() - begin > (turn < 3 ? 3000 : 1500)) break;
            for (uint32_t c = 0; c <= last; ++c)
                for (size_t w = 0; w < dev->ways.size(); ++w) {
                    dev->products = dev->ways[w];
                    std::fill(v.begin(), v.end(), 0.5f);
                    reset(0);
                    const double t = now_ms();
                    decode(0, width(c), v.data(), v.data());
                    ms[c][w].push_back(now_ms() - t);
                }
        }
        measuring = false;
        std::string text;
        for (uint32_t c = 0; c <= last; ++c) {
            double least = 0;
            text += (c ? "; " : "") + std::to_string(width(c)) + (c ? " rows" : " row");
            for (size_t w = 0; w < dev->ways.size(); ++w) {
                std::sort(ms[c][w].begin(), ms[c][w].end());
                const double t = ms[c][w][ms[c][w].size() / 2];
                if (!w || t < 0.95 * least) { least = t; dev->best[c] = dev->ways[w]; }
                char figure[64];
                std::snprintf(figure, sizeof figure, " %s %.2f", path_name(dev->ways[w]), t);
                text += figure;
            }
            text += std::string(" -> ") + path_name(dev->best[c]);
        }
        dev->measured = true;
        std::fprintf(stderr, "MOENET_GPU_KERNELS median ms per batch: %s\n", text.c_str());
    }

    // ---- checks ----

    void check(const mnb_check_args &c) {
        need_ready();
        if (!c.rows || c.rows > d.max_rows || !c.in || !c.out) fail("bad check arguments");
        // Diagnostic kernels reuse the ID workspace. Never publish their
        // values as an unread decode, including after a failed batch.
        chosen_rows = 0;
        if (chosen) ids = chosen;
        layer *l = nullptr;
        for (layer &v : layers) if (v.desc.block == c.block) l = &v;
        if (!l) fail("block %d is not in this segment", c.block);
        const size_t R = c.rows, E = d.width;
        arena tmp(dev);
        auto sizes = [&](size_t in, size_t out) { if (c.in_count != R * in || c.out_count != R * out) fail("wrong check sizes, expected %zu and %zu", R * in, R * out); };
        if (c.op == MNB_CHECK_LINEAR) {
            const std::string name = c.name ? c.name : "";
            if (name == "ffn_up_exps.weight" || name == "ffn_down_exps.weight") {
                if (l->desc.ffn != MNB_FFN_ROUTED || c.index >= d.experts) fail("no such expert");
                const bool is_up = name == "ffn_up_exps.weight";
                const experts &w = is_up ? l->up : l->down;
                sizes(w.k, w.n);
                send(c.in, is_up ? low : mid, R * w.k);
                std::fill_n(ids, R, c.index);
                const acts v = row_major(codes, scales, w.k / B);
                dev->quantize(is_up ? low : mid, c.rows, c.rows, w.k, w.k, v);
                expert_product(w, c.rows, 1, v, is_up ? mid : low);
                receive(is_up ? mid : low, c.out, R * w.n);
                return;
            }
            for (bundle *b : {&l->mixer, &l->output, &l->index_query, &l->index_weight, &l->gate, &l->latent_down, &l->latent_up, &l->shared_up, &l->shared_down})
                for (const part &p : b->parts) {
                    if (p.name != name) continue;
                    sizes(b->w.k, p.n);
                    float *in = put(tmp, c.in, R * b->w.k);
                    linear(*b, in, b->w.k, c.rows, y);
                    dev->wait();
                    for (size_t i = 0; i < R; ++i) std::memcpy(c.out + i * p.n, y + i * b->w.n + p.at, p.n * 4);
                    return;
                }
            fail("block %d has no linear tensor %.80s", c.block, name.c_str());
        }
        if (c.op == MNB_CHECK_MIXER) {
            sizes(E, E);
            if (c.rows > d.capacity - end) fail("no room for the rows");
            send(c.in, a, R * E);
            mixer(*l, end, c.rows);
            receive(mix, c.out, R * E);
        } else if (c.op == MNB_CHECK_ROUTER) {
            if (l->desc.ffn != MNB_FFN_ROUTED) fail("block %d has no router", c.block);
            const size_t u = d.experts_used;
            sizes(E, 2 * u);
            send(c.in, r, R * E);
            router(*l, c.rows);
            dev->wait();
            for (size_t i = 0; i < R; ++i)
                for (size_t j = 0; j < u; ++j) { c.out[i * 2 * u + j] = (float) ids[i * u + j]; c.out[i * 2 * u + u + j] = expert_w[i * u + j]; }
        } else if (c.op == MNB_CHECK_FFN) {
            if (l->desc.ffn == MNB_FFN_NONE) fail("block %d has no feed-forward part", c.block);
            const bool routed = l->desc.ffn == MNB_FFN_ROUTED;
            sizes(routed ? 2 * E : E, E);
            dev->wait();
            for (size_t i = 0; i < R; ++i) {
                std::memcpy(f + i * E, c.in + i * (routed ? 2 * E : E), E * 4);
                if (routed) std::memcpy(r + i * E, c.in + (2 * i + 1) * E, E * 4);
            }
            feed_forward(*l, c.rows);
            receive(ffn, c.out, R * E);
        } else step(*l, c, tmp);
    }

    float *put(arena &m, const float *v, size_t n) {
        float *p = m.get<float>(n, "check");
        std::memcpy(p, v, n * 4);
        return p;
    }

    // One step between the products, from given inputs.
    void step(layer &l, const mnb_check_args &c, arena &tmp) {
        const uint32_t rows = c.rows, E = d.width, S = d.streams, D = d.head_dim, I = d.index_dim, G = d.index_heads, hd = d.heads * D;
        const size_t R = rows;
        const std::string name = c.name ? c.name : "";
        auto sizes = [&](size_t in, size_t out) { if (!in || c.in_count != R * in || c.out_count != R * out) fail("wrong check sizes, expected %zu and %zu", R * in, R * out); };
        auto get = [&](const float *from, float *out, size_t n) { receive(from, out, n); };
        auto weight = [&](const std::string &n) { const auto it = l.vectors.find(n); if (it == l.vectors.end()) fail("unknown tensor %.80s", n.c_str()); return it->second; };
        auto small = [&](const std::string &n) -> const std::vector<float> & { const auto it = l.small.find(n); if (it == l.small.end()) fail("unknown tensor %.80s", n.c_str()); return it->second; };
        auto need_mixer = [&](uint32_t kind) { if (l.desc.mixer != kind) fail("wrong kind of block"); };
        switch (c.op) {
            case MNB_CHECK_CODES: {
                const uint32_t k = c.index, blocks = k / B;
                sizes(k, (size_t) k + blocks);
                if (k % B) fail("the width is not a multiple of 32");
                const acts v = row_major(tmp.get<uint32_t>(R * k / 4, "check"), tmp.get<float>(R * blocks, "check"), blocks);
                dev->quantize(put(tmp, c.in, R * k), rows, rows, k, k, v);
                std::vector<int8_t> code(R * k);
                std::vector<float> scale(R * blocks);
                dev->wait();
                std::memcpy(code.data(), v.code, code.size());
                dev->wait();
                std::memcpy(scale.data(), v.d, scale.size() * 4);
                for (size_t r = 0; r < R; ++r) {
                    float *out = c.out + r * (k + blocks);
                    for (uint32_t i = 0; i < k; ++i) out[i] = (float) code[r * k + i];
                    std::copy_n(&scale[r * blocks], blocks, out + k);
                }
                return;
            }
            case MNB_CHECK_LINEAR_CODES: {
                const bool is_up = name == "ffn_up_exps.weight", is_down = name == "ffn_down_exps.weight";
                bundle *b = nullptr;
                const part *p = nullptr;
                for (bundle *x : {&l.mixer, &l.output, &l.index_query, &l.index_weight, &l.gate, &l.latent_down, &l.latent_up, &l.shared_up, &l.shared_down})
                    for (const part &y : x->parts) if (y.name == name && !y.dense) { b = x; p = &y; }
                if (!b && !((is_up || is_down) && l.desc.ffn == MNB_FFN_ROUTED && c.index < d.experts)) fail("unknown tensor %.80s", name.c_str());
                const uint32_t k = b ? b->w.k : is_up ? l.up.k : l.down.k, n = b ? p->n : is_up ? l.up.n : l.down.n, blocks = k / B, pad = b ? padded(rows) : rows;
                sizes((size_t) k + blocks, n);
                std::vector<int8_t> code((size_t) pad * k, 0);
                std::vector<float> scale((size_t) pad * blocks, 0.0f);
                uint32_t *dc = tmp.get<uint32_t>(code.size() / 4, "check");
                float *ds = tmp.get<float>(scale.size(), "check");
                const acts v = b ? block_major(dc, ds, pad) : row_major(dc, ds, blocks);
                for (size_t r = 0; r < R; ++r)
                    for (uint32_t i = 0; i < blocks; ++i) {
                        const float *in = c.in + r * (k + blocks);
                        for (uint32_t j = 0; j < B; ++j) {
                            const float x = in[i * B + j];
                            if (!(std::fabs(x) <= 127.0f) || x != std::nearbyint(x)) fail("invalid code");
                            code[((size_t) i * v.sb + r * v.sr) * 4 + j] = (int8_t) x;
                        }
                        scale[(size_t) i * v.db + r * v.dr] = in[k + i];
                    }
                dev->wait();
                std::memcpy(dc, code.data(), code.size());
                dev->wait();
                std::memcpy(ds, scale.data(), scale.size() * 4);
                const uint32_t stride = b ? b->w.n : n;
                float *out = tmp.get<float>((size_t) pad * stride, "check");
                if (b) dev->product(dev->products, b->w, v, pad, out, stride);
                else { std::fill_n(ids, R, c.index); expert_product(is_up ? l.up : l.down, rows, 1, v, out); }
                std::vector<float> host(R * stride);
                get(out, host.data(), host.size());
                for (size_t r = 0; r < R; ++r) std::copy_n(&host[r * stride + (b ? p->at : 0)], n, c.out + r * n);
                return;
            }
            case MNB_CHECK_ACT: {
                sizes(c.index, c.index);
                float *v = put(tmp, c.in, R * c.index);
                dev->copy_act(v, c.index, rows, c.index, d.relu_clamp, v);
                return get(v, c.out, R * c.index);
            }
            case MNB_CHECK_NORM: {
                if (name.size() < 12 || name.compare(name.size() - 11, 11, "norm.weight")) fail("unknown norm");
                const float *w = weight(name);
                const uint32_t n = (uint32_t) l.slots.at(name).k;
                sizes(n, n);
                float *v = put(tmp, c.in, R * n);
                if (name == "ssm_norm.weight") dev->head_norm(v, nullptr, 0, w, rows, d.rnn_heads, d.rnn_value, d.rms_eps, v);
                else if (name.compare(0, 8, "indexer.") == 0) dev->norm(v, n, w, weight(name.substr(0, name.size() - 6) + "bias"), rows, n, d.norm_eps, v);
                else dev->rms(v, 1, {1.0f}, w, rows, n, d.rms_eps, v);
                return get(v, c.out, R * n);
            }
            case MNB_CHECK_READ: {
                if (name.find("_read") == std::string::npos) fail("unknown read");
                sizes((size_t) E * S, E);
                float *out = tmp.get<float>(R * E, "check");
                dev->rms(put(tmp, c.in, R * E * S), S, small(name), nullptr, rows, E, d.rms_eps, out);
                return get(out, c.out, R * E);
            }
            case MNB_CHECK_WRITE: {
                if (name != "hc_attn_mix.weight" && name != "hc_ffn_mix.weight") fail("unknown write");
                small(name);
                sizes((size_t) E * (S + 1), (size_t) E * S);
                std::vector<float> xs(R * E * S), us(R * E);
                for (size_t r = 0; r < R; ++r) {
                    const float *in = c.in + r * E * (S + 1);
                    std::copy_n(in, E * S, &xs[r * E * S]);
                    std::copy_n(in + E * S, E, &us[r * E]);
                }
                float *v = put(tmp, xs.data(), xs.size());
                dev->residual(v, mix_of(l, name.c_str(), name == "hc_attn_mix.weight" ? "hc_attn_write.weight" : "hc_ffn_write.weight"), put(tmp, us.data(), us.size()), rows);
                return get(v, c.out, R * E * S);
            }
            case MNB_CHECK_CACHE: {
                need_mixer(MNB_MIXER_ATTENTION);
                const uint32_t n = 2 * D + I;
                sizes(n, n);
                if (rows > d.capacity || c.index > d.capacity - rows) fail("invalid position");
                const float *v = put(tmp, c.in, R * n);
                const std::pair<uint16_t *, uint32_t> parts[3] = {{l.keys, D}, {l.values, D}, {l.index, I}};
                uint32_t at = 0;
                for (const auto &p : parts) {
                    std::vector<uint16_t> h(R * p.second);
                    dev->store_half(v + at, n, rows, p.second, p.first + (size_t) c.index * p.second);
                    dev->wait();
                    std::memcpy(h.data(), p.first + (size_t) c.index * p.second, h.size() * 2);
                    for (size_t r = 0; r < R; ++r) for (uint32_t i = 0; i < p.second; ++i) c.out[r * n + at + i] = mnb::half_to_float(h[r * p.second + i]);
                    at += p.second;
                }
                return;
            }
            case MNB_CHECK_SCORES: case MNB_CHECK_SELECT: {
                need_mixer(MNB_MIXER_ATTENTION);
                if (rows > d.capacity - end) fail("invalid position");
                const uint32_t held = end + rows, most = std::min(held, d.index_top_k), n = G * (I + 1);
                const bool select = c.op == MNB_CHECK_SELECT;
                sizes(n, select ? most : held);
                const float *v = put(tmp, c.in, R * n);
                float *s = tmp.get<float>(R * held, "check");
                dev->index_scores(v, n, v + G * I, n, l.index, end, rows, G, I, s, held);
                if (select) dev->select_top(s, held, end, rows, top, picked);
                dev->wait();
                if (!select) {
                    get(s, c.out, R * held);
                    for (uint32_t r = 0; r < rows; ++r) std::fill(c.out + (size_t) r * held + end + r + 1, c.out + (size_t) (r + 1) * held, -std::numeric_limits<float>::infinity());
                    return;
                }
                std::vector<uint32_t> id(R * top);
                dev->wait();
                std::memcpy(id.data(), picked, id.size() * 4);
                for (uint32_t r = 0; r < rows; ++r) for (uint32_t i = 0; i < most; ++i) c.out[(size_t) r * most + i] = i < std::min(end + r + 1, top) ? (float) id[(size_t) r * top + i] : -1.0f;
                return;
            }
            case MNB_CHECK_ATTEND: {
                need_mixer(MNB_MIXER_ATTENTION);
                if (rows > d.capacity - end) fail("invalid position");
                const uint32_t most = std::min(end + rows, d.index_top_k), n = hd + most;
                sizes(n, hd);
                std::vector<uint32_t> id(R * top, 0);
                for (uint32_t r = 0; r < rows; ++r) for (uint32_t i = 0; i < most; ++i) {
                    const float p = c.in[(size_t) r * n + hd + i];
                    const bool wanted = i < std::min(end + r + 1, top);
                    if (wanted != (p >= 0.0f) || p > (float) (end + r)) fail("invalid position");
                    if (wanted) id[(size_t) r * top + i] = (uint32_t) p;
                }
                dev->wait();
                std::memcpy(picked, id.data(), id.size() * 4);
                dev->attend(put(tmp, c.in, R * n), n, l.keys, l.values, picked, top, end, rows, d.heads, D, prob, att);
                return get(att, c.out, R * hd);
            }
            case MNB_CHECK_UPDATE: {
                need_mixer(MNB_MIXER_RECURRENT);
                if (rows > d.capacity - end) fail("invalid position");
                const size_t hv = (size_t) d.rnn_heads * d.rnn_value, n = rec_width + hv + d.rnn_heads * (1 + d.rnn_steps), state_n = hv * d.rnn_key;
                if (c.in_count != R * n || c.out_count != R * hv + state_n) fail("wrong check sizes, expected %zu and %zu", R * n, R * hv + state_n);
                recur(l, put(tmp, c.in, R * n), (uint32_t) n, end, rows);
                get(gated, c.out, R * hv);
                return get(l.rec.m + (size_t) ((end + rows) % snaps) * state_n, c.out + R * hv, state_n);
            }
            default: fail("unknown check");
        }
    }

};


// Runs the faster product kernels on made-up codes and compares them with the baseline kernels. With scales of 1 every sum is
// an exact integer, so the results must be equal; with other scales only the last bits may differ. This catches a wrong
// compiler, chip or system before any model is loaded.
// True if all bits agree, as they should: every path adds the same integers, scaled in the same order.
static bool prove(mnb_device &dev, way by) {
    constexpr uint32_t K = 96, N = 128, R = 16;
    arena m(&dev);
    mat w{K, N, m.get<uint32_t>(K * N / 4, "test"), m.get<uint16_t>(K / B * N, "test")};
    experts e{K, N, 2, nullptr};
    e.data = m.get<uint8_t>(e.count * e.blob_bytes(), "test");
    uint32_t *code = m.get<uint32_t>(R * K / 4, "test"), *ids = m.get<uint32_t>(R, "test"), seed = 1;
    float *d = m.get<float>(R * K / B, "test"), *got = m.get<float>(2 * R * N, "test"), *want = m.get<float>(R * N, "test");
    auto next = [&] { seed = seed * 1664525u + 1013904223u; return seed ^ seed >> 15; };
    bool same = true;
    for (const bool ones : {true, false}) {
        dev.wait();
        for (uint32_t i = 0; i < K * N / 4; ++i) w.code[i] = i / 8 % 5 ? next() : i / 8 % 2 ? 0x80808080u : 0x7f7f7f7fu;  // some rows of -128 and 127
        for (uint32_t i = 0; i < K / B * N; ++i) w.scale[i] = ones ? (uint16_t) 0x3c00u : (uint16_t) (0x1000u + (next() >> 20));
        for (uint32_t j = 0; j < e.count; ++j) {
            uint8_t *p = e.data + j * e.blob_bytes();
            for (size_t i = 0; i < e.code_bytes(); ++i) p[i] = (uint8_t) (next() >> 24);
            for (size_t i = 0; i < N * K / B; ++i) p[e.code_bytes() + i] = ones ? 128 : (uint8_t) (110u + (next() >> 29));
        }
        for (uint32_t i = 0; i < R * K / 4; ++i) code[i] = i / 8 % 7 ? next() : 0x80808080u;
        for (uint32_t i = 0; i < R * K / B; ++i) d[i] = ones ? 1.0f : 0.01f + (float) (next() >> 16) / 65536.0f;
        for (uint32_t i = 0; i < R; ++i) ids[i] = i % e.count;
        for (const uint32_t rows : {1u, 2u, 4u, 8u, 16u}) {
            if (by == way::tensor && rows < dev.fewest) continue;
            for (const bool expert : {false, true}) {
                dev.wait();
                std::fill_n(got, 2 * R * N, -1.0f);
                std::fill_n(want, R * N, -2.0f);
                const acts a = expert ? row_major(code, d, K / B) : block_major(code, d, rows);
                if (expert) {
                    dev.expert_product(by, e, ids, rows, 1, a, got);
                    dev.expert_product(way::baseline, e, ids, rows, 1, a, want);
                } else {
                    dev.product(by, w, a, rows, got, N);
                    dev.product(way::baseline, w, a, rows, want, N);
                }
                dev.wait();
                float most = 0.0f, off = 0.0f;
                for (uint32_t i = 0; i < rows * N; ++i) {
                    most = std::max(most, std::fabs(want[i]));
                    const float x = std::fabs(got[i] - want[i]);
                    if (!std::isfinite(x)) fail("the path \"%s\" produced a nonfinite test result", path_name(by));
                    off = std::max(off, x);
                }
                same &= std::memcmp(got, want, size_t(rows) * N * sizeof(float)) == 0;
                for (uint32_t i = rows * N; i < 2 * R * N; ++i)
                    if (got[i] != -1.0f) fail("the path \"%s\" writes beyond its result on this device (%u rows%s)", path_name(by), rows, expert ? ", experts" : "");
                if (!(most > 0.0f) || !(off <= (ones ? 0.0f : 1e-6f * most))) fail("the path \"%s\" gives wrong results on this device (%u rows%s)", path_name(by), rows, expert ? ", experts" : "");
            }
        }
    }
    return same;
}

// The paths that work on this device, best first. Each faster path is proved once per process.
struct choice {
    std::vector<way> paths;
    std::map<std::string, std::string> refused;  // why a path is missing
    uint32_t fewest = 8;
    std::string note;  // why the matrix path does without its smallest tensor operations
    bool same = true;  // the paths agree in every bit
};
static const choice &usable(int index) {
    static std::map<int, choice> known;
    const auto it = known.find(index);
    if (it != known.end()) return it->second;
    mnb_device dev;
    dev.gpu = open(index);
    choice c;
    std::vector<way> &list = c.paths;
    auto works = [&](way w) {
        try {
            std::string why;
            if (w == way::tensor && !dev.gpu->tensors(dev.fewest, why)) throw failure{why};
            c.same &= prove(dev, w);
            return true;
        } catch (const failure &e) { c.refused[path_name(w)] = e.text; }
        catch (const std::exception &e) { c.refused[path_name(w)] = e.what(); }
        return false;
    };
    bool tensor = false;
    for (const uint32_t rows : {8u, 16u}) {
        c.fewest = dev.fewest = rows;
        if ((tensor = works(way::tensor))) break;
        if (c.note.empty()) c.note = c.refused[path_name(way::tensor)];
    }
    if (!tensor) c.note.clear();
    else {
        c.refused.erase(path_name(way::tensor));
        if (!c.note.empty()) c.note = "no tensor operations below " + std::to_string(c.fewest) + " rows: " + c.note;
    }
    const bool simd = works(way::simd), first = query(index).matrix_unit;
    if (tensor && first) list.push_back(way::tensor);
    if (simd) list.push_back(way::simd);
    if (tensor && !first) list.push_back(way::tensor);  // correct, but without matrix units probably no faster
    list.push_back(way::baseline);
    return known[index] = c;
}

// ---- the C interface ---------------------------------------------------------

namespace {

template <class F> int guard(mnb_device *dev, F f) {
    std::string text;
    try { f(); return 0; }
    catch (const failure &e) { text = e.text; }
    catch (const std::exception &e) { text = e.what(); }
    catch (...) { text = "unknown failure"; }
    (dev ? dev->error : g_error) = text;
    return -1;
}

// Copy of a caller's struct, limited to what the caller has.
template <class T> T read_struct(const T *p) {
    T v{};
    if (!p || p->struct_size < 8) fail("missing or empty struct");
    std::memcpy(&v, p, std::min<size_t>(p->struct_size, sizeof(T)));
    return v;
}
template <class T> void write_struct(T *p, T v) {
    const uint32_t size = p->struct_size;
    v.struct_size = size;
    std::memcpy(p, &v, std::min<size_t>(size, sizeof(T)));
}

void need_device(int index) { if (index < 0 || index >= count()) fail("no device %d", index); }

}  // namespace

extern "C" {

uint32_t mnb_abi_version(void) { return MNB_ABI_VERSION; }
const char *mnb_backend_name(void) { return "metal"; }

int mnb_device_count(void) {
    try { return count(); } catch (...) { return 0; }
}

int mnb_device_query(int index, mnb_device_info *info) {
    return guard(nullptr, [&] {
        if (!info || info->struct_size < 8) fail("missing or empty struct");
        need_device(index);
        const std::vector<way> &list = usable(index).paths;
        const facts f = query(index);
        mnb_device_info v{};
        v.flags = MNB_HAS_LOGIT_ROUTER_V1 | MNB_HAS_FP16 | MNB_IS_DISPLAY | MNB_IS_INTEGRATED;
        std::string paths;
        for (const way w : list) {
            paths += (paths.empty() ? "" : ",") + std::string(path_name(w));
            if (w != way::tensor || !f.matrix_unit) continue;
            v.flags |= MNB_HAS_MATRIX_I8;
            v.matrix_rows = 16; v.matrix_cols = T; v.matrix_depth = B;
        }
        v.memory_total = f.memory_total;
        v.memory_free = f.memory_free;
        v.max_allocation = f.max_allocation;
        v.subgroup_sizes = 32;
        put(v.name, sizeof v.name, f.name);
        put(v.arch, sizeof v.arch, f.arch);
        put(v.driver, sizeof v.driver, f.driver);
        put(v.paths, sizeof v.paths, paths);
        write_struct(info, v);
    });
}

int mnb_open(const mnb_open_options *options, mnb_device **device) {
    return guard(nullptr, [&] {
        if (!device) fail("no place for the device");
        *device = nullptr;
        const mnb_open_options o = read_struct(options);
        need_device(o.index);
        auto dev = std::make_unique<mnb_device>();
        const std::string path = o.path ? o.path : "";
        const choice &list = usable(o.index);
        bool found = false;
        for (const way w : list.paths)
            if (!found && (path.empty() || path == path_name(w))) { dev->products = w; found = true; }
        if (!found) {
            const auto why = list.refused.find(path);
            fail("this device cannot run the path \"%.40s\"%s%.300s", path.c_str(), why == list.refused.end() ? "" : ": ", why == list.refused.end() ? "" : why->second.c_str());
        }
        dev->path = path_name(dev->products);
        dev->max_alloc = query(o.index).max_allocation;
        dev->threads = o.threads > 0 ? std::min(o.threads, 64) : (int) std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
        for (const auto &kv : parse_options(o.options)) {
            if (kv.first == "max_alloc") dev->max_alloc = std::min<uint64_t>(dev->max_alloc, std::stoull(kv.second));
            else if (kv.first == "profile") dev->profile = kv.second != "0";
            else if (kv.first == "awake") dev->awake = kv.second == "0" ? mmt::engine::awake::never : mmt::engine::awake::always;
            else if (kv.first == "kernels" && (kv.second == "measure" || kv.second == "change")) {
                if (list.same && list.paths.size() > 1) dev->kernels = kv.second == "change" ? mnb_device::change : mnb_device::measure;
                else std::fprintf(stderr, "MOENET_GPU_KERNELS fixed %s: %s\n", dev->path.c_str(),
                                  list.same ? "only one usable path" : "paths differ in the opening check");
            } else fail("unknown option %.40s", kv.first.c_str());
        }
        dev->gpu = open(o.index);
        std::string why;
        dev->fewest = list.fewest;
        dev->ways = list.paths;
        for (auto &w : dev->best) w = dev->products; // before the first measured warm-up
        const bool tensors = std::find(list.paths.begin(), list.paths.end(), way::tensor) != list.paths.end();
        if (tensors && (dev->products == way::tensor || dev->kernels) && !dev->gpu->tensors(dev->fewest, why)) fail("%.300s", why.c_str());
        if (dev->products != way::baseline) prove(*dev, dev->products);
        if (dev->products == way::tensor) dev->error = list.note;  // no failure: a remark for the self-test
        *device = dev.release();
    });
}

void mnb_close(mnb_device *device) {
    if (!device) return;
    if (device->profile)
        for (const auto &t : device->times) std::fprintf(stderr, "moenet_metal profile: %-16s %10.3f ms %8llu calls\n", t.first.c_str(), t.second.first, (unsigned long long) t.second.second);
    try { delete device; } catch (...) {}
}
// Opening handshakes use the requested path. Profiles taken after warm-up
// describe the actual selection policy, including fallback to a fixed path.
const char *mnb_path(mnb_device *device) {
    if (!device) return "";
    if (device->measured) return "auto";
    if (device->kernels == mnb_device::change && device->batches) return "change";
    return device->path.c_str();
}
const char *mnb_last_error(mnb_device *device) { return device ? device->error.c_str() : g_error.c_str(); }

int mnb_segment_create(mnb_device *device, const mnb_segment_desc *desc, mnb_segment **segment) {
    return guard(device, [&] {
        if (!device || !segment) fail("missing device or place for the segment");
        *segment = nullptr;
        const mnb_segment_desc d = read_struct(desc);
        auto s = std::make_unique<mnb_segment>();
        s->dev = device;
        s->create(d);
        *segment = s.release();
    });
}
int mnb_segment_tensor(mnb_segment *s, const mnb_tensor *tensor) {
    if (!s) return -1;
    return guard(s->dev, [&] { s->load(read_struct(tensor)); });
}
int mnb_segment_finish(mnb_segment *s) { return s ? guard(s->dev, [&] { s->finish(); }) : -1; }
void mnb_segment_destroy(mnb_segment *s) {
    if (!s) return;
    try { delete s; } catch (...) {}
}
int mnb_segment_reset(mnb_segment *s) { return s ? guard(s->dev, [&] { s->reset(0); }) : -1; }
int mnb_segment_decode(mnb_segment *s, uint32_t pos, uint32_t rows, const float *in, float *out) {
    return s ? guard(s->dev, [&] { s->decode(pos, rows, in, out); }) : -1;
}
int mnb_segment_rollback(mnb_segment *s, uint32_t pos) { return s ? guard(s->dev, [&] { s->rollback(pos); }) : -1; }
int mnb_segment_seek(mnb_segment *s, uint32_t pos) { return s ? guard(s->dev, [&] { s->reset(pos); }) : -1; }
int mnb_segment_warm(mnb_segment *s) { return s ? guard(s->dev, [&] { s->warm(); }) : -1; }
MNB_EXPORT int mnb_expert_read_v2(mnb_segment *s, mnb_expert_sink_v2_fn sink, void *context) {
    return s ? guard(s->dev, [&] { if (s->read_experts(sink, context)) fail("no expert list to read"); }) : -1;
}
int mnb_segment_memory(mnb_segment *s, mnb_memory *memory) {
    if (!s) return -1;
    return guard(s->dev, [&] {
        if (!memory || memory->struct_size < 8) fail("missing or empty struct");
        mnb_memory m{};
        m.weights = s->weights.bytes;
        m.state = s->state.bytes;
        m.scratch = s->scratch.bytes;
        write_struct(memory, m);
    });
}
int mnb_segment_check(mnb_segment *s, const mnb_check_args *args) {
    return s ? guard(s->dev, [&] { s->check(read_struct(args)); }) : -1;
}

}  // extern "C"
