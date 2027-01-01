// libmoenet_sycl: moenet's segment backend for Intel GPUs. Interface and arithmetic: ../moenet_backend.h.
// SPDX-License-Identifier: MIT
#include "../moenet_backend.h"
#include "../tensors.hpp"
#include "baseline.hpp"
#include "matrix.hpp"
#include "pool-protocol.hpp"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <dlfcn.h>
#endif

using namespace msy;

namespace {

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

// Intel's 2026.2 runtime crashes with the Level Zero loader of Ubuntu 24.04 (1.16.1), and the launcher lists all
// backends in one process. zeInitDrivers is missing there. 1.20.2, the oldest one tested, has it.
bool loader_usable() {
#ifndef _WIN32
    void *loader = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_LOCAL);
    return !loader || dlsym(loader, "zeInitDrivers");
#else
    return true;
#endif
}

const std::vector<sycl::device> &devices() {
    static const std::vector<sycl::device> list = [] {
#ifdef MSY_STAND_IN
        return sycl::device::get_devices(sycl::info::device_type::cpu);
#endif
        std::vector<sycl::device> found, other;
        if (!loader_usable()) return found;
        for (const auto &d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
            if (d.get_info<sycl::info::device::vendor_id>() != 0x8086) continue;
            if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) found.push_back(d);
            else if (d.get_backend() == sycl::backend::opencl) other.push_back(d);
        }
        return found.empty() ? other : found;  // the same cards appear once per driver interface
    }();
    return list;
}

// Every buffer comes from here.
void *take(size_t size, bool host, sycl::queue &q) {
#ifdef MSY_STAND_IN
    return esimd_stand_in::guard_get(size, host ? 16 : 64);
#else
    return host ? sycl::malloc_host(size, q) : sycl::aligned_alloc_device(64, size, q);
#endif
}
void give_back(void *p, sycl::queue &q) {
#ifdef MSY_STAND_IN
    esimd_stand_in::guard_free(p);
#else
    sycl::free(p, q);
#endif
}

namespace syclex = sycl::ext::oneapi::experimental;

// int8 tile of the matrix unit, only from the device's own answer: 8 rows, `columns` outputs, 32 inputs.
uint32_t matrix_columns(const sycl::device &d) {
#ifdef MSY_STAND_IN
    const char *width = std::getenv("STAND_IN_WIDTH");
    return width && !std::strcmp(width, "8") ? 8 : 16;
#endif
    if (!d.has(sycl::aspect::ext_intel_matrix) || !d.has(sycl::aspect::ext_intel_esimd)) return 0;
    try {
        for (const auto &c : d.get_info<syclex::info::device::matrix_combinations>())
            if (c.atype == syclex::matrix::matrix_type::sint8 && c.btype == syclex::matrix::matrix_type::sint8 &&
                c.ctype == syclex::matrix::matrix_type::sint32 && c.max_msize >= 8 && c.ksize == 32 && (c.nsize == 16 || c.nsize == 8))
                return (uint32_t) c.nsize;
    } catch (const sycl::exception &) {}
    return 0;
}

const char *arch_name(const sycl::device &d) {
    using a = syclex::architecture;
    try {
        switch (d.get_info<syclex::info::device::architecture>()) {
            case a::intel_gpu_tgllp: return "intel_gpu_tgllp";
            case a::intel_gpu_rkl: return "intel_gpu_rkl";
            case a::intel_gpu_adl_s: return "intel_gpu_adl_s";
            case a::intel_gpu_adl_p: return "intel_gpu_adl_p";
            case a::intel_gpu_adl_n: return "intel_gpu_adl_n";
            case a::intel_gpu_dg1: return "intel_gpu_dg1";
            case a::intel_gpu_acm_g10: return "intel_gpu_dg2_g10";
            case a::intel_gpu_acm_g11: return "intel_gpu_dg2_g11";
            case a::intel_gpu_acm_g12: return "intel_gpu_dg2_g12";
            case a::intel_gpu_mtl_u: return "intel_gpu_mtl_u";
            case a::intel_gpu_mtl_h: return "intel_gpu_mtl_h";
            case a::intel_gpu_arl_h: return "intel_gpu_arl_h";
            case a::intel_gpu_bmg_g21: return "intel_gpu_bmg_g21";
            case a::intel_gpu_bmg_g31: return "intel_gpu_bmg_g31";
            case a::intel_gpu_lnl_m: return "intel_gpu_lnl_m";
            default: break;
        }
    } catch (const sycl::exception &) {}
    return "intel_gpu";
}

template <class T> void put(char *to, size_t size, const T &text) { std::snprintf(to, size, "%s", std::string(text).c_str()); }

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

// After about 90 ms without work, Battlemage cards lower their clock, and the next batch of a few rows then takes 6 to 10 ms
// longer. During an output that travels between machines, every round has such a pause. This thread writes one number on the
// card whenever it has been idle for `every` ms, until `hold` ms after the last batch. Then it sleeps until the next batch.
// It has its own queue and memory, so it cannot change a result.
class keep_awake {
    using clock = std::chrono::steady_clock;
    static constexpr std::chrono::milliseconds hold{900};
    std::chrono::milliseconds every;
    sycl::queue q;
    std::mutex mutex;
    std::condition_variable changed;
    clock::time_point batch{}, touched{};
    bool busy = false, armed = false, stop = false;
    std::thread thread;

    void touch(uint32_t *word) {
        q.single_task([=] { *word += 1; });
        q.wait_and_throw();
    }

    void run() noexcept {
        uint32_t *word = nullptr;
        try {
            word = sycl::malloc_device<uint32_t>(16, q);
            if (!word) return;
            q.fill(word, 0u, 16).wait_and_throw();
            std::unique_lock<std::mutex> lock(mutex);
            while (!stop) {
                if (busy || !armed) { changed.wait(lock); continue; }
                const auto due = touched + every;
                if (due >= batch + hold) { armed = false; continue; }
                if (clock::now() < due) { changed.wait_until(lock, due); continue; }
                lock.unlock();
                touch(word);
                lock.lock();
                touched = std::max(touched, clock::now());
            }
        } catch (...) {}  // a real fault shows up in the next batch, which reports it
        if (word) try { sycl::free(word, q); } catch (...) {}
    }

public:
    keep_awake(const sycl::queue &main, uint32_t ms)
        : every(ms), q(main.get_context(), main.get_device(), [](sycl::exception_list) {}, sycl::property::queue::in_order()),
          thread([this] { run(); }) {}
    ~keep_awake() {
        { std::lock_guard<std::mutex> lock(mutex); stop = true; }
        changed.notify_all();
        thread.join();
    }
    void begin() { std::lock_guard<std::mutex> lock(mutex); busy = true; }
    void end() {
        { std::lock_guard<std::mutex> lock(mutex); busy = false; armed = true; batch = touched = clock::now(); }
        changed.notify_all();
    }
};

// MOENET_GPU_KEEP_AWAKE: longest idle time in ms, 0 for off. Tests of other values use it, the launcher only passes on 0.
uint32_t keep_awake_ms() {
    const char *v = std::getenv("MOENET_GPU_KEEP_AWAKE");
    if (!v || !*v) return 50;
    char *end = nullptr;
    const unsigned long ms = std::strtoul(v, &end, 10);
    if (*v < '0' || *v > '9' || *end || ms > 1000) fail("MOENET_GPU_KEEP_AWAKE must be 0 to 1000");
    return (uint32_t) ms;
}

}  // namespace

struct mnb_device {
    // The runtime can deliver errors while destroying its last queue handle.
    // Keep the callback independent of the device and retain the first error.
    struct async_state {
        std::mutex mutex;
        std::exception_ptr pending;
    };
    std::shared_ptr<async_state> errors = std::make_shared<async_state>();
    sycl::device dev;
    std::unique_ptr<sycl::queue> q;
    std::string path, error;
    bool matrix = false, profile = false;
    uint32_t tile = 16, local = 256;
    uint32_t sort_from = 16;    // rows from which sorting the jobs by expert pays; it never changes a bit
    enum { REC_AUTO, REC_PLAIN, REC_STAGED } recurrent = REC_AUTO;  // both give the same result within rounding
    size_t max_alloc = 0, staging = 64u << 20, scores = 64u << 20;
    std::map<std::string, std::pair<double, uint64_t>> times;
    uint32_t awake_ms = 0;
    std::unique_ptr<keep_awake> awake;  // last, so that its thread ends first

    void check_async() {
        std::exception_ptr err;
        {
            std::lock_guard<std::mutex> lock(errors->mutex);
            std::swap(err, errors->pending);
        }
        if (err) std::rethrow_exception(err);
    }

    void wait() {
        q->wait_and_throw();
        check_async();
    }

    // Keep temporary host buffers alive until their copy completes.
    void copy(void *to, const void *from, size_t bytes) {
        q->memcpy(to, from, bytes);
        wait();
    }
};

namespace {

// Device memory owned by a segment.
struct arena {
    sycl::queue *q = nullptr;
    size_t limit = 0, bytes = 0, host_bytes = 0;
    std::vector<void *> all;
    ~arena() noexcept {
        if (all.empty()) return;
        // Kernel submission can fail after earlier commands started. Do not
        // release USM still in use or throw while unwinding a C ABI call.
        try { q->wait(); } catch (...) { return; }
        for (void *p : all) if (p) {
            try { give_back(p, *q); } catch (...) {}
        }
    }
    template <class T> T *get(size_t n, const char *what) {
        const size_t size = std::max<size_t>(n * sizeof(T), 64);
        if (limit && size > limit) fail("%s needs %zu bytes in one allocation, the device allows %zu", what, size, limit);
        all.push_back(nullptr);
        void *p = all.back() = take(size, false, *q);
        if (!p) fail("out of device memory for %s (%zu bytes)", what, size);
        bytes += size;
        return (T *) p;
    }
    template <class T> T *host(size_t n) {
        all.push_back(nullptr);
        void *p = all.back() = take(n * sizeof(T), true, *q);
        if (!p) fail("out of host memory (%zu bytes)", n * sizeof(T));
        host_bytes += n * sizeof(T);
        return (T *) p;
    }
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

struct placed_block : split::placement {
    using split::placement::placement;
    mnb_helpers helpers{};
    uint32_t rows = 0;
    sycl::event began, sent, computed, joined;
};

// Shared by every placed block in one segment, on its in-order queue.
struct exchange_buffers {
    int32_t *ids = nullptr, *positions = nullptr, *device_positions = nullptr;
    float *latent = nullptr, *products = nullptr, *device_products = nullptr;
};

double elapsed_ms(uint64_t start, uint64_t end) {
    return end >= start ? double(end - start) / 1e6 : 0.0;
}

constexpr uint32_t most_rows = 2048;  // of one decode

struct layer {
    mnb_layer desc{};
    std::map<std::string, tensor_slot> slots;
    std::map<std::string, float *> vectors;          // device
    std::map<std::string, std::vector<float>> small; // host: residual stream weights
    bundle mixer, output, index_query, index_weight; // mixers
    bundle gate, latent_down, latent_up, shared_up, shared_down;
    experts up, down;
    std::unique_ptr<placed_block> placement;
    uint16_t *keys = nullptr, *values = nullptr, *index = nullptr;
    base::recurrent rec{};
};

bool is_linear_type(uint32_t t) { return t == MNB_Q8_0 || t == MNB_F32 || t == MNB_F16 || t == MNB_BF16; }

float read_float(const uint8_t *p, uint32_t type) {
    if (type == MNB_F32) { float v; std::memcpy(&v, p, 4); return v; }
    uint16_t h;
    std::memcpy(&h, p, 2);
    return type == MNB_BF16 ? sycl::bit_cast<float>((uint32_t) h << 16) : half_to_float(h);
}

}  // namespace

struct mnb_segment {
    mnb_device *dev = nullptr;
    mnb_segment_desc d{};
    std::vector<layer> layers;
    arena weights, state, scratch, loading;
    uint8_t *raw_host = nullptr, *raw = nullptr;
    size_t raw_size = 0;
    size_t staging_limit = SIZE_MAX;
    uint32_t placed = 0;
    exchange_buffers exchange;
    bool finished = false, broken = false;
    uint32_t end = 0, floor = 0, rows_cap = 0, top = 0, snaps = 0;
    uint32_t rec_width = 0;
    bool staged = false;  // which of the two recurrent kernels runs

    // scratch
    float *x = nullptr, *a = nullptr, *f = nullptr, *r = nullptr, *y = nullptr, *mix = nullptr, *ffn = nullptr, *dense_part = nullptr, *dense_in = nullptr;
    uint32_t *codes = nullptr;
    float *scales = nullptr;
    float *logits = nullptr, *expert_w = nullptr, *latent = nullptr, *mid = nullptr, *low = nullptr, *z = nullptr, *shared = nullptr;
    uint32_t *pick = nullptr, *ids = nullptr;
    float *gate_p = nullptr, *score_e = nullptr;
    runs sorted;                // jobs of a decode by expert
    uint32_t attention_rows = 0;  // rows whose scores and probabilities fit in the scratch memory
    // Private expert counts: the router's choices of the last decode, [routed block][rows][experts_used].
    // Without MNB_EXPERT_FILE there is no list and no copy.
    int32_t *chosen = nullptr;
    size_t chosen_at = 0;       // ids copied in this decode
    uint32_t chosen_rows = 0;   // rows of a finished decode that nobody has read yet
    bool listing = false;       // on from the first read, so warm-up is never listed
    float *iq_in = nullptr, *iq = nullptr, *iw = nullptr, *ik = nullptr, *score = nullptr, *prob = nullptr, *att = nullptr;
    uint32_t *picked = nullptr;
    float *t = nullptr, *rates = nullptr, *o = nullptr, *gated = nullptr;
    float *ones = nullptr;
    float *host_io = nullptr;

    sycl::queue &q() { return *dev->q; }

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
        b.w.n = up(b.used, B);
        b.w.nt = dev->tile;
    }

    void create(const mnb_segment_desc &desc) {
        mnb::check_desc(&desc, most_rows);
        d = desc;
        if (d.streams > 4) fail("unsupported stream count");
        rows_cap = up(d.max_rows, 8);
        top = std::min(d.index_top_k, d.capacity);
        snaps = d.max_rollback + 1;
        for (arena *m : {&weights, &state, &scratch, &loading}) { m->q = dev->q.get(); m->limit = dev->max_alloc; }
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
                if (!base::attention_shape(d.heads, d.head_dim, d.index_heads, d.index_dim)) fail("no kernels for %u attention heads of %u and %u index heads of %u", d.heads, d.head_dim, d.index_heads, d.index_dim);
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
                if (D > dev->local) fail("recurrent key width %u is above this device's group size %u", D, dev->local);
                rec_width = H * D * (1 + R) + H * V * R;
                make_bundle(l, l.mixer, E, {{"attn_q.weight", H * D}, {"attn_k.weight", H * D * R}, {"attn_v.weight", H * V * R},
                                            {"attn_gate.weight", H * V}, {"ssm_alpha.weight", H}, {"ssm_beta.weight", H * R}});
                make_bundle(l, l.output, H * V, {{"attn_output.weight", E}});
                want(l, "ssm_conv1d.weight", d.rnn_conv, rec_width);
                want(l, "ssm_a.weight", H);
                want(l, "ssm_dt.bias", H);
                want(l, "ssm_norm.weight", H * V);
                staged = dev->recurrent != mnb_device::REC_PLAIN && base::can_stage(dev->dev, D, V, R);
                if (dev->recurrent == mnb_device::REC_STAGED && !staged) fail("recurrent=staged does not fit this model or device");
                base::recurrent &c = l.rec;
                c = {H, D, V, R, d.rnn_conv, rec_width, d.rnn_conv + d.max_rollback, snaps, d.decay_min};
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
                if (d.latent % B || d.expert_width % B) fail("unsupported expert sizes");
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
                l.up = {d.latent, d.expert_width, dev->tile, d.experts, nullptr};
                l.down = {d.expert_width, d.latent, dev->tile, d.experts, nullptr};
            } else if (l.desc.ffn != MNB_FFN_NONE) fail("block %d: unknown feed-forward part", l.desc.block);
        }
    }

    // ---- loading ----

    void begin_loading(size_t row) {
        const size_t size = std::max<size_t>(std::min(dev->staging, staging_limit), row);
        if (size <= raw_size) return;
        raw_host = loading.host<uint8_t>(size);
        raw = loading.get<uint8_t>(size, "loading");
        raw_size = size;
    }

    void end_loading() {
        loading.~arena();
        new (&loading) arena{dev->q.get(), dev->max_alloc};
        raw = raw_host = nullptr;
        raw_size = 0;
    }

    // Copies `row`-byte rows to the device in pieces and calls put(first row, count) for each.
    template <class F> void stream(const uint8_t *data, size_t row, uint64_t rows, F put) {
        begin_loading(row);
        for (uint64_t at = 0; at < rows;) {
            const uint64_t count = std::min<uint64_t>(rows - at, raw_size / row);
            std::memcpy(raw_host, data + at * row, count * row);
            q().memcpy(raw, raw_host, count * row);
            put(at, count);
            dev->wait();
            at += count;
        }
    }

    // Upload only the selected matrices. The owner indexes by original ID,
    // leaving zero pointers for absent weights. Helpers use compact slots.
    void load_experts(experts &w, const uint8_t *data, const char *name,
                      const std::vector<uint32_t> *ids_of = nullptr, bool owner = false) {
        const uint32_t selected = ids_of ? uint32_t(ids_of->size()) : w.count;
        if (!selected) return;
        const auto destination = [&](uint32_t i) { return owner ? (*ids_of)[i] : i; };
        const size_t blob = w.blob_bytes(), limit = dev->max_alloc ? dev->max_alloc : SIZE_MAX;
        const uint32_t each = (uint32_t) std::min<size_t>(selected, limit / blob);
        if (!each) fail("%s: one expert is larger than the device's allocation limit", name);
        std::vector<uint64_t> table(w.count);
        for (uint32_t e = 0; e < selected; e += each) {
            const uint32_t count = std::min(each, selected - e);
            uint8_t *p = weights.get<uint8_t>(count * blob, name);
            for (uint32_t i = 0; i < count; ++i) table[destination(e + i)] = (uint64_t) (p + i * blob);
        }
        // The owner keeps the same full pointer table as an unsplit block.
        // The helper charges its extra compact table to scratch so only
        // actual packed projection bytes move between weight budgets.
        w.table = (ids_of && !owner ? scratch : weights).get<uint64_t>(w.count, name);
        dev->copy(w.table, table.data(), table.size() * 8);
        const size_t row = (size_t) w.k / B * 17;
        if (ids_of) {
            for (uint32_t e = 0; e < selected; ++e)
                stream(data + (size_t) (*ids_of)[e] * w.n * row, row, w.n, [&](uint64_t at, uint64_t count) {
                    base::repack_mxfp4(q(), raw, w, destination(e), (uint32_t) at, (uint32_t) count);
                });
            return;
        }
        stream(data, row, (uint64_t) w.count * w.n, [&](uint64_t at, uint64_t count) {
            for (uint64_t i = 0; i < count;) {  // split at expert borders
                const uint32_t e = (uint32_t) ((at + i) / w.n), n0 = (uint32_t) ((at + i) % w.n);
                const uint32_t n = (uint32_t) std::min<uint64_t>(w.n - n0, count - i);
                base::repack_mxfp4(q(), raw + i * row, w, e, n0, n);
                i += n;
            }
        });
    }

    float *upload(arena &m, const std::vector<float> &v, const char *name) {
        float *p = m.get<float>(v.size(), name);
        dev->copy(p, v.data(), v.size() * 4);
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
            load_experts(name == "ffn_up_exps.weight" ? l->up : l->down, data, "experts",
                         l->placement ? &l->placement->kept : nullptr, bool(l->placement));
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
                        q().memset(b->w.code, 0, (size_t) b->w.n * b->w.k);
                        q().memset(b->w.scale, 0, (size_t) b->w.n * (b->w.k / B) * 2);
                    }
                    stream(data, t.k / 32 * 34, t.n, [&](uint64_t at, uint64_t n) { base::repack_q8(q(), raw, b->w, p.at + (uint32_t) at, (uint32_t) n); });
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
        end_loading();
        const size_t R = rows_cap, E = d.width;
        auto floats = [&](size_t n, const char *what) { return scratch.get<float>(n, what); };
        const size_t pairs = any_moe ? R * d.experts_used : 0;
        size_t code_bytes = R * k_max;
        // Behind the last job there is room for one run, see run_product.
        if (any_moe) code_bytes = std::max(code_bytes, (pairs + run_rows()) * std::max(d.expert_width, d.latent));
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
            // A short final expert run can read a full tile past the active
            // rows. The scratch stride varies with the batch, so initialize
            // both buffers once at load time. Only active results are stored.
            q().fill(codes, 0u, code_bytes / 4);
            q().fill(scales, 0.0f, code_bytes / B);
            logits = floats(R * up(d.experts, B), "scratch");
            pick = scratch.get<uint32_t>(R * d.experts, "scratch");
            gate_p = floats(R * d.experts, "scratch");
            score_e = floats(R * d.experts, "scratch");
            ids = scratch.get<uint32_t>(std::max(pairs, R), "scratch");
            expert_w = floats(pairs, "scratch");
            latent = floats(R * d.latent, "scratch");
            mid = floats(std::max(pairs, R) * d.expert_width, "scratch");
            low = floats(std::max(pairs, R) * d.latent, "scratch");
            const size_t most = runs::most(pairs, d.experts, run_rows());
            sorted.order = scratch.get<uint32_t>(pairs, "scratch");
            sorted.place = scratch.get<uint32_t>(pairs, "scratch");
            sorted.bits = scratch.get<uint32_t>((size_t) d.experts * ((R + 31) / 32), "scratch");
            sorted.start = scratch.get<uint32_t>(d.experts, "scratch");
            sorted.total = scratch.get<uint32_t>(1, "scratch");
            sorted.run = scratch.get<run_of>(most, "scratch");
            z = floats(R * d.latent, "scratch");
            shared = floats(R * E, "scratch");
            const char *profile = std::getenv("MNB_EXPERT_FILE");
            if (profile && *profile) chosen = scratch.host<int32_t>(pairs * routed_blocks());
            if (placed) {
                exchange.ids = scratch.host<int32_t>(pairs);
                exchange.latent = scratch.host<float>(R * d.latent);
                exchange.positions = scratch.host<int32_t>(pairs);
                exchange.products = scratch.host<float>(pairs * d.latent);
                exchange.device_positions = scratch.get<int32_t>(pairs, "helper positions");
                exchange.device_products = floats(pairs * d.latent, "helper products");
            }
        }
        if (any_att) {
            iq_in = floats(R * E, "scratch");
            iq = floats(R * up(d.index_heads * d.index_dim, B), "scratch");
            iw = floats(R * up(d.index_heads, B), "scratch");
            ik = floats(R * d.index_dim, "scratch");
            // Every row scores the whole context and keeps one probability per head and picked position. Large batches do
            // that in pieces of at most `scores` bytes, but never less than 16 rows, so small batches stay in one piece.
            const size_t each = std::max<size_t>(d.capacity > top ? d.capacity : 0, (size_t) d.heads * top) * 4;
            attention_rows = (uint32_t) std::min<size_t>(R, std::max<size_t>(16, dev->scores / each / 4 * 4));
            const size_t P = attention_rows;
            if (d.capacity > top) score = floats(P * d.capacity + 3, "index scores");
            picked = scratch.get<uint32_t>(R * top, "scratch");
            prob = floats(P * d.heads * top, "scratch");
            att = floats(R * d.heads * d.head_dim, "scratch");
        }
        if (any_rec) {
            t = floats(R * rec_width, "scratch");
            rates = floats(R * d.rnn_heads * std::max(base::rec_rates, 1 + d.rnn_steps), "scratch");
            o = floats(R * d.rnn_heads * d.rnn_value, "scratch");
            gated = floats(R * d.rnn_heads * d.rnn_value, "scratch");
        }
        host_io = scratch.host<float>(R * std::max<size_t>(E * d.streams, std::max<size_t>(2 * E, (size_t) k_max + y_max)));
        finished = true;
        reset(0);
    }

    // ---- state ----

    void need_ready() { if (!finished) fail("the segment is not finished"); }

    void reset(uint32_t pos) {
        need_ready();
        if (pos > d.capacity) fail("position %u is beyond the capacity %u", pos, d.capacity);
        for (layer &l : layers) {
            if (l.desc.mixer == MNB_MIXER_ATTENTION) {
                if (!pos) continue;  // positions at and after the end are never read before they are written
                q().memset(l.keys, 0, (size_t) pos * d.head_dim * 2);
                q().memset(l.values, 0, (size_t) pos * d.head_dim * 2);
                q().memset(l.index, 0, (size_t) pos * d.index_dim * 2);
            } else {
                q().memset(l.rec.u, 0, (size_t) l.rec.slots * rec_width * 4);
                q().memset(l.rec.m, 0, (size_t) snaps * d.rnn_heads * d.rnn_value * d.rnn_key * 4);
            }
        }
        dev->wait();
        end = floor = pos;
        chosen_rows = 0;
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

    static uint32_t padded(uint32_t rows) { return rows <= 2 ? rows : rows <= 4 ? 4 : up(rows, 8); }

    void timed(const char *what) {
        if (!dev->profile) return;
        dev->wait();
        static thread_local double last = 0;
        const double t = now_ms();
        if (what) { auto &e = dev->times[what]; e.first += t - last; ++e.second; }
        last = t;
    }

    void quantized_product(const mat &w, const acts &in, uint32_t rows, float *out, uint32_t stride) {
        if (dev->matrix) mx::product(q(), w, in, rows, out, stride);
        else base::product(q(), w, 0, w.n, in, rows, out, stride);
    }

    // out: [rows][b.w.n]. With clamp > 0 the input goes through act() first.
    void linear(bundle &b, const float *in, uint32_t stride, uint32_t rows, float *out, float clamp = 0.0f) {
        const uint32_t pad = padded(rows);
        if (b.any_quantized) {
            const acts c = block_major(codes, scales, pad);
            base::quantize(q(), in, rows, pad, stride, b.w.k, c, clamp);
            quantized_product(b.w, c, pad, out, b.w.n);
        }
        if (!b.any_dense) return;
        if (clamp > 0.0f || stride != b.w.k) {
            base::copy_act(q(), in, stride, rows, b.w.k, clamp, dense_in);
            in = dense_in;
        }
        for (const part &p : b.parts) if (p.dense) base::dense_product(q(), p.dense, b.w.k, p.n, in, rows, dense_part, out + p.at, b.w.n);
    }

    void recurrence(layer &l, const float *in, uint32_t ys, uint32_t pos, uint32_t rows, uint32_t kept) {  // -> gated
        const uint32_t gate = l.mixer.parts[3].at, alpha = l.mixer.parts[4].at, beta = l.mixer.parts[5].at;
        if (staged) {
            base::recur_prepare(q(), l.rec, in, ys, alpha, beta, pos, rows, t, rates);
            timed("recurrent, staged: prepare");
            base::recur_scan(q(), l.rec, in, ys, gate, pos, rows, kept, d.rms_eps, t, rates, o, gated);
            timed("recurrent, staged: scan");
        } else {
            base::recur(q(), l.rec, in, ys, gate, alpha, beta, pos, rows, kept, d.rms_eps, t, rates, o, gated);
            timed("recurrent, plain");
        }
    }

    void mixer(layer &l, uint32_t pos, uint32_t rows) {  // a -> mix, state stored for pos .. pos+rows
        linear(l.mixer, a, d.width, rows, y);
        timed("mixer in");
        const uint32_t ys = l.mixer.w.n;
        if (l.desc.mixer == MNB_MIXER_ATTENTION) {
            const uint32_t hd = d.heads * d.head_dim, at_k = l.mixer.parts[1].at, at_v = l.mixer.parts[2].at, at_i = l.mixer.parts[3].at;
            base::store_half(q(), y + at_k, ys, rows, d.head_dim, l.keys + (size_t) pos * d.head_dim);
            base::store_half(q(), y + at_v, ys, rows, d.head_dim, l.values + (size_t) pos * d.head_dim);
            base::norm(q(), y + at_i, ys, l.vectors.at("indexer.k_norm.weight"), l.vectors.at("indexer.k_norm.bias"), rows, d.index_dim, d.norm_eps, ik, dev->local);
            base::store_half(q(), ik, d.index_dim, rows, d.index_dim, l.index + (size_t) pos * d.index_dim);
            if (pos + rows > top) {
                base::norm(q(), a, d.width, l.vectors.at("indexer.q_norm.weight"), l.vectors.at("indexer.q_norm.bias"), rows, d.width, d.norm_eps, iq_in, dev->local);
                linear(l.index_query, iq_in, d.width, rows, iq);
                linear(l.index_weight, a, d.width, rows, iw);
            }
            for (uint32_t r = 0; r < rows; r += attention_rows) {
                const uint32_t n = std::min(attention_rows, rows - r), at = pos + r;
                uint32_t *to = picked + (size_t) r * top;
                if (at + n > top)
                    base::index_scores(q(), iq + (size_t) r * l.index_query.w.n, l.index_query.w.n, iw + (size_t) r * l.index_weight.w.n, l.index_weight.w.n,
                                       l.index, at, n, d.index_heads, d.index_dim, score, d.capacity);
                base::select_top(q(), score, d.capacity, at, n, top, to, dev->local);
                timed("attention index");
                base::attend(q(), y + (size_t) r * ys, ys, l.keys, l.values, to, top, at, n, d.heads, d.head_dim, prob, att + (size_t) r * hd, dev->local);
                timed("attention");
            }
            linear(l.output, att, hd, rows, mix);
        } else {
            const uint32_t kept = rows > d.max_rollback ? rows - d.max_rollback : 1;
            recurrence(l, y, ys, pos, rows, kept);
            linear(l.output, gated, d.rnn_heads * d.rnn_value, rows, mix);
        }
        timed("mixer out");
    }

    void router(layer &l, uint32_t rows) {  // r -> ids, expert_w
        linear(l.gate, r, d.width, rows, logits);
        base::route(q(), logits, l.gate.w.n, l.vectors.at("exp_probs_b.bias"), rows, d.experts, d.experts_used, d.expert_scale, gate_p, score_e, pick, ids, expert_w,
                    (d.parts & MNB_PART_LOGIT_ROUTER_V1) != 0);
        timed("router");
    }

    template <bool sparse = false>
    void expert_product(const experts &w, uint32_t pairs, uint32_t share, const acts &in, float *out) {
        if (dev->matrix) mx::expert_product<sparse>(q(), w, ids, pairs, share, in, out);
        else base::expert_product<sparse>(q(), w, ids, pairs, share, in, out);
    }

    uint32_t run_rows() const { return dev->matrix ? mx::RUN : base::RUN; }
    void run_product(const experts &w, uint32_t jobs, const acts &in, float *out) {
        if (dev->matrix) mx::run_product(q(), w, sorted, jobs, in, out);
        else base::run_product(q(), w, sorted, jobs, in, out);
    }

    // The same products and bits as products(), in sorted order: job j is at sorted.place[j] of low.
    void sorted_products(layer &l, uint32_t rows) {
        const uint32_t jobs = rows * d.experts_used;
        base::sort_jobs(q(), ids, rows, d.experts_used, d.experts, run_rows(), sorted, dev->local);
        timed("experts sort");
        const acts c = block_major(codes, scales, jobs);
        base::quantize(q(), latent, jobs, jobs, l.latent_down.w.n, d.latent, c, 0.0f, sorted.order, d.experts_used);
        run_product(l.up, jobs, c, mid);
        timed("experts up");
        base::quantize(q(), mid, jobs, jobs, d.expert_width, d.expert_width, c, d.relu_clamp);
        run_product(l.down, jobs, c, low);
        timed("experts down");
    }

    template <bool sparse>
    void products(layer &l, uint32_t rows) {
        const uint32_t pairs = rows * d.experts_used;
        acts c = row_major(codes, scales, d.latent / B);
        base::quantize(q(), latent, rows, rows, l.latent_down.w.n, d.latent, c);
        expert_product<sparse>(l.up, pairs, d.experts_used, c, mid);
        if constexpr (!sparse) timed("experts up");
        c = row_major(codes, scales, d.expert_width / B);
        base::quantize(q(), mid, pairs, pairs, d.expert_width, d.expert_width, c, d.relu_clamp);
        expert_product<sparse>(l.down, pairs, 1, c, low);
        if constexpr (!sparse) timed("experts down");
    }

    void placed_products(layer &l, uint32_t rows) {
        auto &p = *l.placement;
        const uint32_t jobs = rows * d.experts_used, width = d.latent;
        auto &e = exchange;
        const bool timing = q().has_property<sycl::property::queue::enable_profiling>();
        // Queue the local products before waiting for the inputs of the
        // helper. Waiting only on sent lets both devices work concurrently.
        p.began = q().memcpy(e.ids, ids, size_t(jobs) * 4);
        p.sent = q().memcpy(e.latent, latent, size_t(rows) * width * 4);
        if (!p.kept.empty()) products<true>(l, rows);
        if (timing) p.computed = q().ext_oneapi_submit_barrier();
        p.sent.wait_and_throw();
        dev->check_async();
        const auto &h = p.helpers;
        const int n = h.start(h.context, l.desc.block, rows, e.ids, e.latent);
        if (n < 0 || uint32_t(n) > jobs) fail("invalid helper submission for block %d", l.desc.block);
        if (n && h.finish(h.context, e.positions, e.products) != n) fail("helper failed for block %d", l.desc.block);
        p.check_results(e.ids, jobs, e.positions, uint32_t(n));
        if (n) {
            // Keep the original top-k order, including the weights and
            // observer's IDs. Subsequent blocks share the same in-order
            // queue, so their sent event protects reuse of these host buffers.
            auto *to = low, *from = e.device_products;
            auto *positions = e.device_positions;
            q().memcpy(positions, e.positions, size_t(n) * 4);
            q().memcpy(from, e.products, size_t(n) * width * 4);
            q().parallel_for(sycl::range<2>(size_t(n), width), [=](sycl::id<2> i) {
                to[size_t(positions[i[0]]) * width + i[1]] = from[i[0] * width + i[1]];
            });
        }
        if (timing) p.joined = q().ext_oneapi_submit_barrier();
        p.rows = rows;
    }

    void feed_forward(layer &l, uint32_t rows, bool capture) {  // f (and r) -> ffn
        if (l.desc.ffn == MNB_FFN_ROUTED) {
            router(l, rows);
            const uint32_t pairs = rows * d.experts_used;
            if (capture) {
                // The queue runs in order, so this reads the ids before the next block replaces them.
                q().memcpy(chosen + chosen_at, ids, (size_t) pairs * 4);
                chosen_at += pairs;
            }
            linear(l.latent_down, r, d.width, rows, latent);
            timed("latent");
            if (l.placement) placed_products(l, rows);
            else if (rows >= dev->sort_from) sorted_products(l, rows);
            else products<false>(l, rows);
            base::mix_experts(q(), low, expert_w, rows, d.experts_used, d.latent, z, !l.placement && rows >= dev->sort_from ? sorted.place : nullptr);
            base::rms(q(), z, 1, sycl::float4(1.0f), l.vectors.at("ffn_routed_norm.weight"), rows, d.latent, d.rms_eps, z, dev->local);
            linear(l.latent_up, z, d.latent, rows, shared);
            timed("latent");
        }
        linear(l.shared_up, f, d.width, rows, y);
        linear(l.shared_down, y, l.shared_up.w.n, rows, ffn, d.relu_clamp);
        if (l.desc.ffn == MNB_FFN_ROUTED) base::add(q(), ffn, shared, (size_t) rows * d.width);
        timed("shared expert");
    }

    static sycl::float4 read_of(const std::vector<float> &v) {
        sycl::float4 r(0.0f);
        for (size_t i = 0; i < v.size(); ++i) r[(int) i] = v[i];
        return r;
    }
    base::streams_mix mix_of(const layer &l, const char *mix_name, const char *write_name) const {
        base::streams_mix m{};
        const auto &v = l.small.at(mix_name), &w = l.small.at(write_name);
        std::copy(v.begin(), v.end(), m.mix);
        std::copy(w.begin(), w.end(), m.write);
        return m;
    }

    void block(layer &l, uint32_t pos, uint32_t rows) {
        const uint32_t E = d.width, S = d.streams;
        base::rms(q(), x, S, read_of(l.small.at("hc_attn_read.weight")), l.vectors.at("attn_norm.weight"), rows, E, d.rms_eps, a, dev->local);
        if (l.desc.ffn == MNB_FFN_ROUTED)
            base::rms(q(), x, S, read_of(l.small.at("hc_moe_read.weight")), l.vectors.at("ffn_pre_exp_norm.weight"), rows, E, d.rms_eps, r, dev->local);
        timed("streams");
        mixer(l, pos, rows);
        base::residual(q(), x, S, mix_of(l, "hc_attn_mix.weight", "hc_attn_write.weight"), mix, rows, E);
        if (l.desc.ffn == MNB_FFN_NONE) return;
        base::rms(q(), x, S, read_of(l.small.at("hc_ffn_read.weight")), l.vectors.at("ffn_norm.weight"), rows, E, d.rms_eps, f, dev->local);
        timed("streams");
        feed_forward(l, rows, listing);
        base::residual(q(), x, S, mix_of(l, "hc_ffn_mix.weight", "hc_ffn_write.weight"), ffn, rows, E);
        timed("streams");
    }

    void send(const float *in, float *to, size_t n) {
        std::memcpy(host_io, in, n * 4);
        q().memcpy(to, host_io, n * 4);
    }
    void receive(const float *from, float *out, size_t n) {
        q().memcpy(host_io, from, n * 4);
        dev->wait();
        std::memcpy(out, host_io, n * 4);
    }

    size_t routed_blocks() const {
        size_t n = 0;
        for (const layer &l : layers) n += l.desc.ffn == MNB_FFN_ROUTED;
        return n;
    }

    // Ids only, no times. Reading ends with the values of one decode, each once.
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
        const int32_t *at = chosen;
        for (const layer &l : layers) {
            if (l.desc.ffn != MNB_FFN_ROUTED) continue;
            if (sink(context, l.desc.block, rows, d.experts_used, at, -1, -1, -1)) return -1;
            at += (size_t) rows * d.experts_used;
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
        chosen_at = 0;
        chosen_rows = 0;
        const size_t n = (size_t) rows * d.width * d.streams;
        timed(nullptr);
        send(in, x, n);
        for (layer &l : layers) block(l, pos, rows);
        receive(x, out, n);  // waits for the ids as well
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
        // Above 16 rows the kernels stay the same, so powers of two and the largest batch are enough.
        for (uint32_t n = 1; n <= d.max_rows; n = n < 16 || n == d.max_rows ? n + 1 : std::min(n * 2, d.max_rows)) {
            run(0, n);
            if (d.capacity > top && n < d.capacity) run(std::min(top, d.capacity - n), n);
        }
        reset(0);
    }

    // ---- checks ----

    void check(const mnb_check_args &c) {
        need_ready();
        if (!c.rows || c.rows > d.max_rows || !c.in || !c.out) fail("bad check arguments");
        layer *l = nullptr;
        for (layer &v : layers) if (v.desc.block == c.block) l = &v;
        if (!l) fail("block %d is not in this segment", c.block);
        const size_t R = c.rows, E = d.width;
        arena tmp;
        tmp.q = &q();
        auto sizes = [&](size_t in, size_t out) { if (c.in_count != R * in || c.out_count != R * out) fail("wrong check sizes, expected %zu and %zu", R * in, R * out); };
        if (c.op == MNB_CHECK_LINEAR) {
            const std::string name = c.name ? c.name : "";
            if (name == "ffn_up_exps.weight" || name == "ffn_down_exps.weight") {
                if (l->desc.ffn != MNB_FFN_ROUTED || c.index >= d.experts ||
                    (l->placement && l->placement->slots[c.index] < 0)) fail("no such local expert");
                const bool is_up = name == "ffn_up_exps.weight";
                const experts &w = is_up ? l->up : l->down;
                sizes(w.k, w.n);
                send(c.in, is_up ? low : mid, R * w.k);
                q().fill(ids, c.index, R);
                const acts v = row_major(codes, scales, w.k / B);
                base::quantize(q(), is_up ? low : mid, c.rows, c.rows, w.k, w.k, v);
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
                    q().memcpy(host_io, y, R * b->w.n * 4);
                    dev->wait();
                    for (size_t i = 0; i < R; ++i) std::memcpy(c.out + i * p.n, host_io + i * b->w.n + p.at, p.n * 4);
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
            std::vector<uint32_t> id(R * u);
            std::vector<float> w(R * u);
            dev->copy(id.data(), ids, R * u * 4);
            dev->copy(w.data(), expert_w, R * u * 4);
            for (size_t i = 0; i < R; ++i)
                for (size_t j = 0; j < u; ++j) { c.out[i * 2 * u + j] = (float) id[i * u + j]; c.out[i * 2 * u + u + j] = w[i * u + j]; }
        } else if (c.op == MNB_CHECK_FFN) {
            if (l->desc.ffn == MNB_FFN_NONE) fail("block %d has no feed-forward part", c.block);
            const bool routed = l->desc.ffn == MNB_FFN_ROUTED;
            sizes(routed ? 2 * E : E, E);
            for (size_t i = 0; i < R; ++i) {
                std::memcpy(host_io + i * E, c.in + i * (routed ? 2 * E : E), E * 4);
                if (routed) std::memcpy(host_io + (R + i) * E, c.in + (2 * i + 1) * E, E * 4);
            }
            q().memcpy(f, host_io, R * E * 4);
            if (routed) q().memcpy(r, host_io + R * E, R * E * 4);
            // A diagnostic can run after a full decode, when the capture
            // buffer is already full. Only a decode owns slots in it.
            feed_forward(*l, c.rows, false);
            receive(ffn, c.out, R * E);
        } else step(*l, c, tmp);
    }

    float *put(arena &m, const float *v, size_t n) {
        float *p = m.get<float>(n, "check");
        dev->copy(p, v, n * 4);
        return p;
    }

    // One step between the products, from given inputs.
    void step(layer &l, const mnb_check_args &c, arena &tmp) {
        const uint32_t rows = c.rows, E = d.width, S = d.streams, D = d.head_dim, I = d.index_dim, G = d.index_heads, hd = d.heads * D;
        const size_t R = rows;
        const std::string name = c.name ? c.name : "";
        auto sizes = [&](size_t in, size_t out) { if (!in || c.in_count != R * in || c.out_count != R * out) fail("wrong check sizes, expected %zu and %zu", R * in, R * out); };
        auto get = [&](const float *from, float *out, size_t n) { q().memcpy(out, from, n * 4); dev->wait(); };
        auto weight = [&](const std::string &n) { const auto it = l.vectors.find(n); if (it == l.vectors.end()) fail("unknown tensor %.80s", n.c_str()); return it->second; };
        auto small = [&](const std::string &n) -> const std::vector<float> & { const auto it = l.small.find(n); if (it == l.small.end()) fail("unknown tensor %.80s", n.c_str()); return it->second; };
        auto need_mixer = [&](uint32_t kind) { if (l.desc.mixer != kind) fail("wrong kind of block"); };
        switch (c.op) {
            case MNB_CHECK_CODES: {
                const uint32_t k = c.index, blocks = k / B;
                sizes(k, (size_t) k + blocks);
                if (k % B) fail("the width is not a multiple of 32");
                const acts v = row_major(tmp.get<uint32_t>(R * k / 4, "check"), tmp.get<float>(R * blocks, "check"), blocks);
                base::quantize(q(), put(tmp, c.in, R * k), rows, rows, k, k, v);
                std::vector<int8_t> code(R * k);
                std::vector<float> scale(R * blocks);
                dev->copy(code.data(), v.code, code.size());
                dev->copy(scale.data(), v.d, scale.size() * 4);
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
                if (!b && l.placement && l.placement->slots[c.index] < 0) fail("no such local expert");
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
                dev->copy(dc, code.data(), code.size());
                dev->copy(ds, scale.data(), scale.size() * 4);
                const uint32_t stride = b ? b->w.n : n;
                float *out = tmp.get<float>((size_t) pad * stride, "check");
                if (b) quantized_product(b->w, v, pad, out, stride);
                else { q().fill(ids, c.index, R); expert_product(is_up ? l.up : l.down, rows, 1, v, out); }
                std::vector<float> host(R * stride);
                get(out, host.data(), host.size());
                for (size_t r = 0; r < R; ++r) std::copy_n(&host[r * stride + (b ? p->at : 0)], n, c.out + r * n);
                return;
            }
            case MNB_CHECK_ACT: {
                sizes(c.index, c.index);
                float *v = put(tmp, c.in, R * c.index);
                base::copy_act(q(), v, c.index, rows, c.index, d.relu_clamp, v);
                return get(v, c.out, R * c.index);
            }
            case MNB_CHECK_NORM: {
                if (name.size() < 12 || name.compare(name.size() - 11, 11, "norm.weight")) fail("unknown norm");
                const float *w = weight(name);
                const uint32_t n = (uint32_t) l.slots.at(name).k;
                sizes(n, n);
                float *v = put(tmp, c.in, R * n);
                if (name == "ssm_norm.weight") base::head_norm(q(), v, nullptr, 0, w, rows, d.rnn_heads, d.rnn_value, d.rms_eps, v);
                else if (name.compare(0, 8, "indexer.") == 0) base::norm(q(), v, n, w, weight(name.substr(0, name.size() - 6) + "bias"), rows, n, d.norm_eps, v, dev->local);
                else base::rms(q(), v, 1, sycl::float4(1.0f), w, rows, n, d.rms_eps, v, dev->local);
                return get(v, c.out, R * n);
            }
            case MNB_CHECK_READ: {
                if (name.find("_read") == std::string::npos) fail("unknown read");
                sizes((size_t) E * S, E);
                float *out = tmp.get<float>(R * E, "check");
                base::rms(q(), put(tmp, c.in, R * E * S), S, read_of(small(name)), nullptr, rows, E, d.rms_eps, out, dev->local);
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
                base::residual(q(), v, S, mix_of(l, name.c_str(), name == "hc_attn_mix.weight" ? "hc_attn_write.weight" : "hc_ffn_write.weight"), put(tmp, us.data(), us.size()), rows, E);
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
                    base::store_half(q(), v + at, n, rows, p.second, p.first + (size_t) c.index * p.second);
                    q().memcpy(h.data(), p.first + (size_t) c.index * p.second, h.size() * 2);
                    dev->wait();
                    for (size_t r = 0; r < R; ++r) for (uint32_t i = 0; i < p.second; ++i) c.out[r * n + at + i] = half_to_float(h[r * p.second + i]);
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
                float *s = tmp.get<float>(R * held + 3, "check");
                base::index_scores(q(), v, n, v + G * I, n, l.index, end, rows, G, I, s, held);
                if (select) base::select_top(q(), s, held, end, rows, top, picked, dev->local);
                dev->wait();
                if (!select) {
                    get(s, c.out, R * held);
                    for (uint32_t r = 0; r < rows; ++r) std::fill(c.out + (size_t) r * held + end + r + 1, c.out + (size_t) (r + 1) * held, -std::numeric_limits<float>::infinity());
                    return;
                }
                std::vector<uint32_t> id(R * top);
                dev->copy(id.data(), picked, id.size() * 4);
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
                dev->copy(picked, id.data(), id.size() * 4);
                const float *v = put(tmp, c.in, R * n);
                for (uint32_t r = 0; r < rows; r += attention_rows)
                    base::attend(q(), v + (size_t) r * n, n, l.keys, l.values, picked + (size_t) r * top, top, end + r, std::min(attention_rows, rows - r), d.heads, D, prob,
                                 att + (size_t) r * hd, dev->local);
                return get(att, c.out, R * hd);
            }
            case MNB_CHECK_UPDATE: {
                need_mixer(MNB_MIXER_RECURRENT);
                if (rows > d.capacity - end) fail("invalid position");
                const size_t hv = (size_t) d.rnn_heads * d.rnn_value, n = rec_width + hv + d.rnn_heads * (1 + d.rnn_steps), state_n = hv * d.rnn_key;
                if (c.in_count != R * n || c.out_count != R * hv + state_n) fail("wrong check sizes, expected %zu and %zu", R * n, R * hv + state_n);
                recurrence(l, put(tmp, c.in, R * n), (uint32_t) n, end, rows, rows > d.max_rollback ? rows - d.max_rollback : 1);
                get(gated, c.out, R * hv);
                return get(l.rec.m + (size_t) ((end + rows) % snaps) * state_n, c.out + R * hv, state_n);
            }
            default: fail("unknown check");
        }
    }

};

// Runs both matrix kernels once on made-up codes and compares them with the baseline kernels. This catches a library built
// without matrix code for this card, and a driver that gives other results.
static void prove_matrix(mnb_device *dev) {
    sycl::queue &q = *dev->q;
    arena m;
    m.q = &q;
    constexpr uint32_t K = 64, N = 32, R = 16;
    mat w{K, N, dev->tile, m.get<uint32_t>(K * N / 4, "test"), m.get<uint16_t>(K / B * N, "test")};
    experts e{K, N, dev->tile, 1, m.get<uint64_t>(1, "test")};
    uint8_t *blob = m.get<uint8_t>(e.blob_bytes(), "test");
    uint32_t *code = m.get<uint32_t>(R * K / 4, "test"), *ids = m.get<uint32_t>(R, "test");
    float *d = m.get<float>(R * K / B, "test"), *y = m.get<float>(4 * R * N, "test");
    uint32_t seed = 1;
    auto next = [&] { seed = seed * 1664525u + 1013904223u; return seed; };
    auto fill = [&](void *to, size_t n, auto make) {
        std::vector<decltype(make())> v(n);
        for (auto &x : v) x = make();
        dev->copy(to, v.data(), n * sizeof v[0]);
    };
    fill(w.code, K * N / 4, next);
    fill(w.scale, K / B * N, [&] { return (uint16_t) (0x1000u + (next() >> 20)); });
    fill(blob, e.code_bytes(), [&] { return (uint8_t) (next() >> 24); });
    fill(blob + e.code_bytes(), K / B * N, [&] { return (uint8_t) (110u + (next() >> 29)); });
    fill(code, R * K / 4, next);
    fill(d, R * K / B, [&] { return 0.01f + (float) (next() >> 16) * 0x1p-16f; });
    fill(ids, R, [] { return 0u; });
    fill(y, 4 * R * N, [] { return -1.0f; });
    const uint64_t at = (uint64_t) blob;
    dev->copy(e.table, &at, 8);
    const acts rows = block_major(code, d, R), line = row_major(code, d, K / B);
    mx::product(q, w, rows, R, y, N);
    base::product(q, w, 0, N, rows, R, y + R * N, N);
    mx::expert_product(q, e, ids, R, 1, line, y + 2 * R * N);
    base::expert_product(q, e, ids, R, 1, line, y + 3 * R * N);
    std::vector<float> got(4 * R * N);
    q.memcpy(got.data(), y, got.size() * 4);
    dev->wait();
    // Runs of every width that run_product has code for, against the same jobs one by one.
    constexpr uint32_t E = 16, J = 48;
    const uint32_t counts[] = {1, 2, 3, 6, 12, 24};
    experts all{K, N, dev->tile, E, m.get<uint64_t>(E, "test")};
    runs s;
    s.total = m.get<uint32_t>(1, "test");
    s.run = m.get<run_of>(E, "test");
    uint32_t *many = m.get<uint32_t>((J + mx::RUN) * K / 4, "test"), *first = m.get<uint32_t>(J, "test");
    float *scale = m.get<float>((J + mx::RUN) * K / B, "test"), *z = m.get<float>(2 * J * N, "test");
    fill(all.table, E, [&] { return at; });
    fill(many, (J + mx::RUN) * K / 4, next);
    fill(scale, (J + mx::RUN) * K / B, [&] { return 0.01f + (float) (next() >> 16) * 0x1p-16f; });
    fill(first, J, [] { return 0u; });
    fill(z, 2 * J * N, [] { return -1.0f; });
    std::vector<run_of> cut;
    uint32_t from = 0;
    for (uint32_t c : counts)
        for (uint32_t k = 0; k < c; k += mx::RUN) { cut.push_back({(uint32_t) cut.size(), from, std::min(c - k, mx::RUN)}); from += cut.back().count; }
    if (cut.size() > E) fail("the matrix test needs more experts");
    const uint32_t total = (uint32_t) cut.size();
    dev->copy(s.run, cut.data(), total * sizeof cut[0]);
    dev->copy(s.total, &total, 4);
    const acts sorted = block_major(many, scale, J);
    mx::run_product(q, all, s, J, sorted, z);
    base::expert_product(q, all, first, J, 1, sorted, z + J * N);
    std::vector<float> runs_got(2 * J * N);
    q.memcpy(runs_got.data(), z, runs_got.size() * 4);
    dev->wait();
    float top = 0.0f;
    for (uint32_t i = 0; i < J * N; ++i) top = std::max(top, std::fabs(runs_got[J * N + i]));
    for (uint32_t i = 0; i < J * N; ++i)
        if (!(std::fabs(runs_got[i] - runs_got[J * N + i]) <= 1e-6f * top) || !(top > 0.0f)) fail("the matrix path gives wrong results on this device: use the path \"baseline\"");
    for (uint32_t part : {0u, 2 * R * N}) {
        float most = 0.0f;
        for (uint32_t i = 0; i < R * N; ++i) most = std::max(most, std::fabs(got[part + R * N + i]));
        for (uint32_t i = 0; i < R * N; ++i)
            if (!(std::fabs(got[part + i] - got[part + R * N + i]) <= 1e-6f * most) || !(most > 0.0f)) fail("the matrix path gives wrong results on this device: use the path \"baseline\"");
    }
}

// ---- the C interface ---------------------------------------------------------

namespace {

template <class F> int guard(mnb_device *dev, F f) {
    std::string text;
    try { f(); return 0; }
    catch (const failure &e) { text = e.text; }
    catch (const sycl::exception &e) { text = std::string("SYCL: ") + e.what(); }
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

const sycl::device &device_at(int index) {
    const auto &all = devices();
    if (index < 0 || (size_t) index >= all.size()) fail("no device %d", index);
    return all[(size_t) index];
}

}  // namespace

extern "C" {

uint32_t mnb_abi_version(void) { return MNB_ABI_VERSION; }
const char *mnb_backend_name(void) { return "sycl"; }

int mnb_device_count(void) {
    try { return (int) devices().size(); } catch (...) { return 0; }
}

int mnb_device_query(int index, mnb_device_info *info) {
    return guard(nullptr, [&] {
        if (!info || info->struct_size < 8) fail("missing or empty struct");
        const sycl::device &d = device_at(index);
        mnb_device_info v{};
        const uint32_t columns = matrix_columns(d);
        v.flags |= MNB_HAS_LOGIT_ROUTER_V1;
        if (d.has(sycl::aspect::fp16)) v.flags |= MNB_HAS_FP16;
        if (d.has(sycl::aspect::fp64)) v.flags |= MNB_HAS_FP64;
        if (d.has(sycl::aspect::atomic64)) v.flags |= MNB_HAS_ATOMIC_I64;
        if (columns) {
            v.flags |= MNB_HAS_MATRIX_I8;
            v.matrix_rows = 8; v.matrix_cols = columns; v.matrix_depth = B;
            for (const auto &c : d.get_info<syclex::info::device::matrix_combinations>()) {
                if (c.atype == syclex::matrix::matrix_type::bf16) v.flags |= MNB_HAS_MATRIX_BF16;
                if (c.atype == syclex::matrix::matrix_type::fp16) v.flags |= MNB_HAS_MATRIX_FP16;
            }
        }
        // SYCL cannot tell whether a monitor is attached, so every card counts as one that may drive a display.
        v.flags |= MNB_IS_DISPLAY;
        if (d.has(sycl::aspect::ext_oneapi_is_integrated_gpu)) v.flags |= MNB_IS_INTEGRATED;
        v.memory_total = d.get_info<sycl::info::device::global_mem_size>();
        try {
            if (d.has(sycl::aspect::ext_intel_free_memory)) v.memory_free = d.get_info<sycl::ext::intel::info::device::free_memory>();
        } catch (const sycl::exception &) {}
        v.max_allocation = d.get_info<sycl::info::device::max_mem_alloc_size>();
        for (size_t s : d.get_info<sycl::info::device::sub_group_sizes>()) v.subgroup_sizes |= (uint32_t) s;
        put(v.name, sizeof v.name, d.get_info<sycl::info::device::name>());
        put(v.arch, sizeof v.arch, std::string(arch_name(d)));
        put(v.driver, sizeof v.driver, d.get_info<sycl::info::device::driver_version>());
        put(v.paths, sizeof v.paths, std::string(columns ? "matrix,baseline" : "baseline"));
        write_struct(info, v);
    });
}

int mnb_device_location(int index, char *out, size_t size) {
    return guard(nullptr, [&] {
        if (!out || !size) fail("no place for the location");
        const sycl::device &d = device_at(index);
        if (!d.has(sycl::aspect::ext_intel_pci_address)) fail("this driver does not report the PCI address");
        std::string at = d.get_info<sycl::ext::intel::info::device::pci_address>();
        for (char &c : at) if (c >= 'A' && c <= 'F') c = (char) (c + 32);
        if (at.size() != 12) fail("unexpected form of the PCI address");
        if (at.size() >= size) fail("the location needs %zu bytes", at.size() + 1);
        put(out, size, at);
    });
}

int mnb_open(const mnb_open_options *options, mnb_device **device) {
    return guard(nullptr, [&] {
        if (!device) fail("no place for the device");
        *device = nullptr;
        const mnb_open_options o = read_struct(options);
        auto dev = std::make_unique<mnb_device>();
        dev->dev = device_at(o.index);
        const uint32_t columns = matrix_columns(dev->dev);
        const std::string path = o.path ? o.path : "";
        if (path.empty()) dev->path = columns ? "matrix" : "baseline";
        else if (path == "baseline" || (path == "matrix" && columns)) dev->path = path;
        else fail("this device cannot run the path \"%.40s\"", path.c_str());
        dev->matrix = dev->path == "matrix";
        dev->tile = dev->matrix ? columns : 16;
        dev->max_alloc = dev->dev.get_info<sycl::info::device::max_mem_alloc_size>();
        dev->local = (uint32_t) std::min<size_t>(256, dev->dev.get_info<sycl::info::device::max_work_group_size>());
        for (const auto &kv : parse_options(o.options)) {
            if (kv.first == "max_alloc") dev->max_alloc = std::min<size_t>(dev->max_alloc, std::stoull(kv.second));
            else if (kv.first == "staging") dev->staging = std::stoull(kv.second);
            else if (kv.first == "scores") dev->scores = std::stoull(kv.second);
            else if (kv.first == "sort_from") dev->sort_from = (uint32_t) std::stoul(kv.second);
            else if (kv.first == "recurrent") {
                if (kv.second == "plain") dev->recurrent = mnb_device::REC_PLAIN;
                else if (kv.second == "staged") dev->recurrent = mnb_device::REC_STAGED;
                else if (kv.second != "auto") fail("recurrent is auto, plain or staged");
            }
            else if (kv.first == "profile") dev->profile = kv.second != "0";
            else fail("unknown option %.40s", kv.first.c_str());
        }
        dev->q = std::make_unique<sycl::queue>(dev->dev, [errors = dev->errors](sycl::exception_list list) {
            std::lock_guard<std::mutex> lock(errors->mutex);
            for (const auto &e : list) if (!errors->pending) errors->pending = e;
        }, std::getenv("MOENET_EXPERT_TIMES") ? sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()} : sycl::property_list{sycl::property::queue::in_order()});
        if (dev->matrix) prove_matrix(dev.get());
        if (!dev->dev.has(sycl::aspect::ext_oneapi_is_integrated_gpu)) dev->awake_ms = keep_awake_ms();
        *device = dev.release();
    });
}

void mnb_close(mnb_device *device) {
    if (!device) return;
    if (device->profile)
        for (const auto &t : device->times) std::fprintf(stderr, "moenet_sycl profile: %-16s %10.3f ms %8llu calls\n", t.first.c_str(), t.second.first, (unsigned long long) t.second.second);
    try { delete device; } catch (...) {}
}
const char *mnb_path(mnb_device *device) { return device ? device->path.c_str() : ""; }
const char *mnb_last_error(mnb_device *device) { return device ? device->error.c_str() : g_error.c_str(); }

// Every kernel gives a row the same bits at any batch size, and memory is the only thing that grows with the rows.
MNB_EXPORT int mnb_rows_v1(mnb_device *device, const mnb_segment_desc *desc, mnb_rows *rows) {
    return guard(device, [&] {
        if (!device || !rows || rows->struct_size < 8) fail("missing device or place for the answer");
        mnb_segment_desc d = read_struct(desc);
        d.max_rows = 1;
        mnb::check_desc(&d);
        mnb_rows v{};
        v.max_rows = most_rows;
        v.flags = MNB_ROWS_EXACT;
        write_struct(rows, v);
    });
}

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
    try { s->q().wait(); } catch (...) {}
    try { delete s; } catch (...) {}
}
int mnb_segment_reset(mnb_segment *s) { return s ? guard(s->dev, [&] { s->reset(0); }) : -1; }
int mnb_segment_decode(mnb_segment *s, uint32_t pos, uint32_t rows, const float *in, float *out) {
    if (!s) return -1;
    return guard(s->dev, [&] {
        mnb_device &dev = *s->dev;
        if (dev.awake_ms && !dev.awake) {
            try { dev.awake = std::make_unique<keep_awake>(*dev.q, dev.awake_ms); }
            catch (...) { dev.awake_ms = 0; }  // only slower without it
        }
        struct pause {  // no touches during a batch
            keep_awake *k;
            ~pause() { if (k) k->end(); }
        } paused{dev.awake.get()};
        if (paused.k) paused.k->begin();
        s->decode(pos, rows, in, out);
    });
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
        m.scratch = s->scratch.bytes + s->loading.bytes;
        m.host = s->scratch.host_bytes + s->loading.host_bytes;
        write_struct(memory, m);
    });
}

MNB_EXPORT int mnb_place_experts_v1(mnb_segment *s, int32_t block, const int32_t *slots, const mnb_helpers *h) {
    return s ? guard(s->dev, [&] {
        if (s->finished || !slots || !h || !h->start || !h->finish) fail("invalid expert placement");
        const auto &d = s->d;
        if (!d.experts_used || d.experts_used > split::max_used || d.max_rows > split::max_rows)
            fail("unsupported placed expert shape");
        split::check_shape(d.latent, d.expert_width, d.max_rows * d.experts_used, d.relu_clamp);
        for (auto &l : s->layers) if (l.desc.block == block) {
            if (l.desc.ffn != MNB_FFN_ROUTED || l.placement) fail("place a routed block only once");
            for (const auto &t : l.slots) if (t.second.loaded) fail("place experts before loading");
            l.placement = std::make_unique<placed_block>(slots, d.experts);
            l.placement->helpers = *h;
            ++s->placed;
            return;
        }
        fail("unknown expert block");
    }) : -1;
}

MNB_EXPORT int mnb_place_times_v1(mnb_segment *s, mnb_place_times *t, uint32_t count) {
    return s ? guard(s->dev, [&] {
        if (!s->finished || !t || s->placed != count || !s->q().has_property<sycl::property::queue::enable_profiling>())
            fail("expert times unavailable");
        namespace ep = sycl::info::event_profiling;
        for (const auto &l : s->layers) if (l.placement) {
            const auto &p = *l.placement;
            if (!p.rows) fail("no expert times");
            const auto a = p.began.get_profiling_info<ep::command_start>(), b = p.sent.get_profiling_info<ep::command_end>();
            const auto c = p.computed.get_profiling_info<ep::command_end>(), e = p.joined.get_profiling_info<ep::command_end>();
            *t++ = {l.desc.block, p.rows, elapsed_ms(a, b), elapsed_ms(b, c), elapsed_ms(c, e)};
        }
    }) : -1;
}

// Experts of other cards' blocks. Uses the kernels and memory of a segment, nothing else of it.
struct mnb_pool {
    mnb_segment s;
    struct pair { experts up, down; std::vector<uint32_t> selection; };
    std::map<int32_t, pair> blocks;
    uint32_t *host_slots = nullptr;
    float *host_in = nullptr, *host_out = nullptr;
    sycl::event begun, sent, done;
    bool busy = false, timed = false, failed = false;
};
MNB_EXPORT int mnb_pool_create_v1(mnb_device *device, const mnb_pool_desc *desc, mnb_pool **pool) {
    return guard(device, [&] {
        if (!device || !desc || desc->struct_size < sizeof(*desc) || !pool) fail("invalid expert pool");
        *pool = nullptr;
        const size_t J = desc->max_jobs, D = desc->latent, F = desc->expert_width;
        split::check_shape(desc->latent, desc->expert_width, desc->max_jobs, desc->relu_clamp);
        auto p = std::make_unique<mnb_pool>();
        mnb_segment &s = p->s;
        s.dev = device;
        // Never count the ordinary 64 MiB loading buffer against a 16 MiB
        // helper allowance. Even during upload the split stays within budget.
        s.staging_limit = 4u << 20;
        for (arena *m : {&s.weights, &s.state, &s.scratch, &s.loading}) { m->q = device->q.get(); m->limit = device->max_alloc; }
        s.d.latent = desc->latent;
        s.d.expert_width = desc->expert_width;
        s.d.relu_clamp = desc->relu_clamp;
        s.d.max_rows = desc->max_jobs;
        s.ids = s.scratch.get<uint32_t>(J, "experts");
        s.codes = s.scratch.get<uint32_t>(J * std::max(D, F) / 4, "experts");
        s.scales = s.scratch.get<float>(J * std::max(D, F) / B, "experts");
        s.latent = s.scratch.get<float>(J * D, "experts");
        s.mid = s.scratch.get<float>(J * F, "experts");
        s.low = s.scratch.get<float>(J * D, "experts");
        p->host_slots = s.scratch.host<uint32_t>(J);
        p->host_in = s.scratch.host<float>(J * D);
        p->host_out = s.scratch.host<float>(J * D);
        p->timed = device->q->has_property<sycl::property::queue::enable_profiling>();
        *pool = p.release();
    });
}
MNB_EXPORT void mnb_pool_destroy_v1(mnb_pool *p) {
    if (!p) return;
    try { p->s.q().wait(); } catch (...) {}
    try { delete p; } catch (...) {}
}
MNB_EXPORT int mnb_pool_tensor_v1(mnb_pool *p, const mnb_tensor *tensor, const uint32_t *ids, uint32_t count) {
    return p ? guard(p->s.dev, [&] {
        const mnb_tensor t = read_struct(tensor);
        const mnb_segment_desc &d = p->s.d;
        const std::string name = t.name ? t.name : "";
        const bool up = name == "ffn_up_exps.weight";
        const uint32_t k = up ? d.latent : d.expert_width, n = up ? d.expert_width : d.latent;
        split::check_selection(ids, count, t.m);
        if ((!up && name != "ffn_down_exps.weight") || !t.data || t.type != MNB_MXFP4 || t.k != k || t.n != n ||
            t.bytes != uint64_t(t.m) * n * (k / B) * 17 || p->busy || p->failed)
            fail("unsupported expert tensor");
        auto &block = p->blocks[t.block];
        if (block.selection.empty()) block.selection.assign(ids, ids + count);
        else if (!std::equal(block.selection.begin(), block.selection.end(), ids, ids + count))
            fail("expert projections must use the same selection");
        experts &w = up ? block.up : block.down;
        if (w.count) fail("block %d: %s was given twice", t.block, name.c_str());
        p->failed = true;
        w = {k, n, p->s.dev->tile, count, nullptr};
        p->s.load_experts(w, (const uint8_t *) t.data, "experts", &block.selection);
        p->s.end_loading();
        p->failed = false;
    }) : -1;
}
MNB_EXPORT int mnb_pool_start_v1(mnb_pool *p, int32_t block, const mnb_pool_job *jobs, uint32_t count, const float *latent) {
    return p ? guard(p->s.dev, [&] {
        mnb_segment &s = p->s;
        const uint32_t D = s.d.latent, F = s.d.expert_width;
        const auto b = p->blocks.find(block);
        if (p->busy || p->failed || !jobs || !latent || !count || count > s.d.max_rows ||
            b == p->blocks.end() || !b->second.up.count || b->second.up.count != b->second.down.count) fail("invalid expert jobs");
        const experts &up = b->second.up, &down = b->second.down;
        for (uint32_t i = 0; i < count; ++i) {
            if (jobs[i].slot >= up.count || jobs[i].row >= std::min(split::max_rows, s.d.max_rows)) fail("invalid helper row or slot");
            p->host_slots[i] = jobs[i].slot;
            std::copy_n(latent + (size_t) jobs[i].row * D, D, p->host_in + (size_t) i * D);
        }
        // Submission can fail with earlier transfers still in flight. A
        // failed pool is drained by destruction and never reuses its buffers.
        p->failed = true;
        p->begun = s.q().memcpy(s.ids, p->host_slots, (size_t) count * 4);
        p->sent = s.q().memcpy(s.latent, p->host_in, (size_t) count * D * 4);
        acts c = row_major(s.codes, s.scales, D / B);
        base::quantize(s.q(), s.latent, count, count, D, D, c);
        s.expert_product(up, count, 1, c, s.mid);
        c = row_major(s.codes, s.scales, F / B);
        base::quantize(s.q(), s.mid, count, count, F, F, c, s.d.relu_clamp);
        s.expert_product(down, count, 1, c, s.low);
        p->done = s.q().memcpy(p->host_out, s.low, (size_t) count * D * 4);
        p->busy = true;
        p->failed = false;
    }) : -1;
}
MNB_EXPORT int mnb_pool_finish_v1(mnb_pool *p, const float **products, mnb_pool_times *t) {
    return p ? guard(p->s.dev, [&] {
        if (!p->busy || p->failed || !products) fail("no expert jobs");
        p->failed = true;
        p->busy = false;
        p->s.dev->wait();
        *products = p->host_out;
        if (t) *t = {};
        if (t && p->timed) {
            namespace ep = sycl::info::event_profiling;
            const auto from = [](const sycl::event &e) { return e.get_profiling_info<ep::command_start>(); };
            const auto to = [](const sycl::event &e) { return e.get_profiling_info<ep::command_end>(); };
            *t = {elapsed_ms(from(p->begun), to(p->sent)), elapsed_ms(to(p->sent), from(p->done)), elapsed_ms(from(p->done), to(p->done))};
        }
        p->failed = false;
    }) : -1;
}
MNB_EXPORT int mnb_pool_memory_v1(mnb_pool *p, mnb_memory *memory) { return p ? mnb_segment_memory(&p->s, memory) : -1; }
int mnb_segment_check(mnb_segment *s, const mnb_check_args *args) {
    return s ? guard(s->dev, [&] { s->check(read_struct(args)); }) : -1;
}

}  // extern "C"
