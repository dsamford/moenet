// libmoenet_cuda: the CUDA backend of moenet's native segment worker, for
// NVIDIA cards from compute capability 8.0 (Ampere). The interface and the
// arithmetic are in ../moenet_backend.h, the kernels in linear.cuh and ops.cuh.
//
// The three paths run the same kernels on the same weights. They differ only
// in the instruction that makes the exact int32 sums of the coded products:
//   matrix    int8 tensor cores (mma.sync.aligned.m16n8k32)
//   dot       dp4a, four int8 products in one instruction
//   baseline  plain integer multiplication
#include "../tensors.hpp"
#include "ops.cuh"
#include "mixer.cuh"
#include "fp4.cuh"
#define MNB_OBSERVE_CUDA 1
#include "../expert-observer.hpp"
#include "expert-pool.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>

namespace {
using namespace mnc;
thread_local std::string global_error;
void need(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
void cu(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
const char *const path_names[] = {"baseline", "dot", "matrix"}; // by SCALAR, DOT, MATRIX
// NVFP4 products for the experts; everything else runs as in "matrix". Never the default. With "-decoded" a replica of
// the FP4 instruction computes: slow, for checking only, on every card.
const char *const FP4 = "fp4", *const FP4_DECODED = "fp4-decoded";

std::vector<int> usable_devices() {
    std::vector<int> list;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return list;
    for (int i = 0; i < n; i++) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, i) == cudaSuccess && major >= 8) list.push_back(i);
    }
    return list;
}

// Device or pinned memory, counted in the segment's report.
class memory {
    void *p = nullptr;
    uint64_t *count = nullptr;
    uint64_t size = 0;
    bool host = false;
public:
    memory() = default;
    memory(uint64_t bytes, uint64_t &counter, bool pinned = false) : count(&counter), size(std::max<uint64_t>(bytes, 4)), host(pinned) {
        cu(host ? cudaMallocHost(&p, size) : cudaMalloc(&p, size), host ? "pinned host memory" : "device memory");
        *count += size;
    }
    memory(memory &&o) noexcept { *this = std::move(o); }
    memory &operator=(memory &&o) noexcept {
        std::swap(p, o.p); std::swap(count, o.count); std::swap(size, o.size); std::swap(host, o.host);
        return *this;
    }
    ~memory() {
        if (!p) return;
        if (host) cudaFreeHost(p); else cudaFree(p);
        *count -= size;
    }
    template <class T = uint8_t> T *as() const { return static_cast<T *>(p); }
    uint64_t bytes() const { return size; }
    explicit operator bool() const { return p != nullptr; }
};

struct weight {
    uint32_t type = 0;
    int k = 0, n = 0;
    uint64_t m = 0;
    int64_t wm = 0, sm = 0; // bytes a matrix
    memory w, s;
    bool fp4 = false;       // the layout of fp4.cuh
    memory factor, slot;    // fp4: [m, n]; [m] matrix in `other`, or -1
    std::vector<int> where; // the same on the host; empty when every matrix fits
    std::unique_ptr<weight> other; // matrices that take the int8 product
    bool coded() const { return type == MNB_Q8_0 || type == MNB_MXFP4; }
    bool int8() const { return coded() && !fp4; } // takes 8-bit inputs
};
struct vec_memory {
    memory x, a, d;
    operator vec() const { return {x.as<float>(), a.as<int8_t>(), d.as<float>()}; }
};
struct product { // y = W in, or act(W in) for the weight `next`
    const weight *w;
    vec in;
    float *y;
    int64_t ld;
    const weight *next = nullptr;
    vec out{};
    uint64_t matrix = 0;
    const int *slot = nullptr;
};

struct placed_experts {
    mnb_helpers calls{};
    std::vector<int32_t> slots;
    std::vector<uint32_t> local;
    memory table;
    mnc::pool_marks marks;
    uint32_t rows = 0;
};

// Shared by every placed layer, including warm-up. The dependencies between
// successive residuals order all uses of the same exchange buffers.
struct exchange_buffers {
    memory ids, latent, numbers, products; // pinned
    memory indices, incoming;              // device
    cudaEvent_t sent = nullptr;
    ~exchange_buffers() { if (sent) cudaEventDestroy(sent); }
};
}

struct mnb_device {
    std::string error;
    int index = 0, path = MATRIX;
    bool fp4 = false;       // the experts take 4-bit inputs
    int swap = 0;           // which lanes supply a scale row
    bool decoded = false;   // by the replica of the FP4 instruction
    std::string name = "matrix";
    bool display = false;
    cudaStream_t stream = nullptr;
};

struct mnb_segment {
    struct layer {
        mnb_layer l{};
        std::unique_ptr<placed_experts> placement;
        std::map<std::string, weight> w;
        std::map<std::string, memory> f; // small tensors as binary32
        memory key, value, index;        // attention caches, binary16
        memory state, ring;              // recurrent
        const float *vec(const char *name) const { return f.at(name).as<float>(); }
    };
    static constexpr uint64_t STAGE = 32u << 20;
    struct stage { memory host, device; cudaEvent_t done = nullptr; };

    mnb_device *dev = nullptr;
    mnb_segment_desc d{};
    uint64_t weights = 0, state_bytes = 0, scratch = 0, host = 0; // before the memories that count into them
    std::vector<mnb_layer> layers;
    std::vector<layer> L;
    std::unique_ptr<exchange_buffers> exchange;
    stage stages[2];
    int turn = 0;
    bool ready = false, failed = false;
    uint32_t end = 0, base = 0, floor = 0;
    int slots = 0, columns = 0, top = 0, chunks = 0, step_rows = 0, find_rows = 1;
    int U = 0, HV = 0, mix_ld = 0, jobs = 0;

    memory in, out;                        // pinned
    memory X, mix, y0, y1, y2;             // streams and product outputs
    vec_memory x, q, f, nx, latent, hidden, mixed, expert, z;
    memory rm, ro;                         // recurrent: convolved inputs, read-out
    memory iq, iw, found, pick, aw, part;  // attention
    memory router, ids, idw, order, groups, n_groups, epart, marks, starts;
    mutable mnb::ExpertObserver observer;
    int wide_recurrence_from = 17, tile_search_from = 17; // rows from which the kernels of mixer.cuh are used
    cudaStream_t expert_stream = nullptr, submission = nullptr;
    cudaEvent_t input_ready = nullptr, experts_done = nullptr;
    bool report_overlap = false;

    ~mnb_segment() {
        if (dev) cudaStreamSynchronize(dev->stream);
        if (expert_stream) {
            cudaStreamSynchronize(expert_stream); // also drain failed submissions without a join
            cudaStreamDestroy(expert_stream);
        }
        if (input_ready) cudaEventDestroy(input_ready);
        if (experts_done) cudaEventDestroy(experts_done);
        for (auto &s : stages) if (s.done) cudaEventDestroy(s.done);
    }
    layer &at(int32_t block) {
        for (auto &l : L) if (l.l.block == block) return l;
        throw std::runtime_error("unknown block");
    }
    cudaStream_t q_() const { return submission; }

    memory device(uint64_t bytes) { return memory(bytes, scratch); }
    vec_memory vectors(uint64_t rows, uint64_t k) {
        vec_memory v;
        v.x = device(rows * k * 4);
        if (k % 32 == 0) { v.a = device(rows * k); v.d = device(rows * k / 8); }
        return v;
    }

    void attention_steps(uint64_t rows) {
        aw = device(rows * d.heads * top * 4);
        part = device(rows * chunks * uint64_t(d.heads) * d.head_dim * 4);
    }
    void create(const mnb_segment_desc &desc) {
        submission = dev->stream;
        d = desc;
        layers.assign(desc.layers, desc.layers + desc.n_layers);
        d.layers = layers.data();
        const uint64_t R = d.max_rows, E = d.width;
        bool attention = false, recurrent = false, routed = false, dense = false;
        for (const auto &l : layers) {
            L.emplace_back();
            L.back().l = l;
            (l.mixer == MNB_MIXER_ATTENTION ? attention : recurrent) = true;
            routed |= l.ffn == MNB_FFN_ROUTED;
            dense |= l.ffn == MNB_FFN_DENSE;
        }
        need(d.streams <= 8, "more than 8 residual streams");
        slots = int(d.max_rollback) + 1;
        columns = int(d.max_rollback + std::min(d.max_rows, uint32_t(MNB_MAX_ROWS)) + (recurrent ? d.rnn_conv : 0));
        in = memory(R * E * d.streams * 4, host, true);
        out = memory(R * E * d.streams * 4, host, true);
        X = device(R * E * d.streams * 4);
        y0 = device(R * E * 4); y1 = device(R * E * 4); y2 = device(R * E * 4);
        x = vectors(R, E); f = vectors(R, E); q = vectors(R, E);
        uint64_t mixed_width = 0;
        if (recurrent) {
            need(d.rnn_key <= 512, "recurrent keys wider than 512");
            U = int(d.rnn_heads * (d.rnn_key + d.rnn_steps * (d.rnn_key + d.rnn_value)));
            HV = int(d.rnn_heads * d.rnn_value);
            mix_ld = U + HV + int(d.rnn_heads * (1 + d.rnn_steps));
            mixed_width = HV;
            rm = device(R * U * 4); ro = device(R * HV * 4);
        }
        if (attention) {
            need(d.heads <= uint32_t(MAX_HEADS) && d.index_heads <= uint32_t(MAX_HEADS), "more than 32 heads");
            need(d.head_dim <= 1024, "head too wide");
            const uint64_t A = uint64_t(d.heads) * d.head_dim;
            mix_ld = std::max(mix_ld, int(A + 2 * d.head_dim + d.index_dim));
            mixed_width = std::max(mixed_width, A);
            top = int(std::min(d.index_top_k, d.capacity));
            chunks = (top + CHUNK - 1) / CHUNK;
            nx = vectors(R, E);
            iq = device(R * d.index_heads * d.index_dim * 4); iw = device(R * d.index_heads * 4);
            // About 64 MB for the largest buffer of the attention steps, but never less than 16 rows.
            step_rows = int(std::min(R, std::max<uint64_t>(16, (64ull << 20) / 4 / std::max(uint64_t(d.heads) * top, chunks * A))));
            attention_steps(step_rows);
            if (d.capacity > d.index_top_k) {
                find_rows = int(std::max<uint64_t>(1, std::min<uint64_t>(R, (64ull << 20) / 4 / d.capacity)));
                found = device(uint64_t(find_rows) * d.capacity * 4);
                pick = device(R * top * 4);
            }
        }
        mix = device(R * mix_ld * 4);
        mixed = vectors(R, mixed_width);
        const uint64_t hidden_width = std::max<uint64_t>(dense ? d.dense_width : 0, routed ? d.expert_width : 0);
        if (hidden_width) hidden = vectors(R, hidden_width);
        if (routed) {
            const char *overlap = std::getenv("MOENET_EXPERT_OVERLAP");
            if (overlap && *overlap) {
                need((overlap[0] == '0' || overlap[0] == '1') && !overlap[1], "MOENET_EXPERT_OVERLAP must be 0 or 1");
                if (overlap[0] == '1') {
                    cu(cudaStreamCreateWithFlags(&expert_stream, cudaStreamNonBlocking), "expert stream");
                    cu(cudaEventCreateWithFlags(&input_ready, cudaEventDisableTiming), "expert input event");
                    cu(cudaEventCreateWithFlags(&experts_done, cudaEventDisableTiming), "expert output event");
                    const char *proof = std::getenv("MNB_CHECK_CUDA_OVERLAP");
                    report_overlap = proof && std::strcmp(proof, "1") == 0;
                }
            }
            const uint64_t N = d.experts, J = R * d.experts_used;
            jobs = int(J);
            need(N <= 4096, "too many experts");
            latent = vectors(R, d.latent); z = vectors(R, d.latent);
            expert = vectors(J, d.expert_width);
            epart = device(J * d.latent * 4);
            router = device(R * N * 4); ids = device(J * 4); idw = device(J * 4); order = device(J * 4);
            groups = device(J * sizeof(expert_group)); n_groups = device(4);
            if (R > MNB_MAX_ROWS) { marks = device(N * ((R + 31) / 32) * 4); starts = device(N * 4); }
        }
        observer.setup(d,expert_stream!=nullptr);
        // For tests: the fewest rows for which the kernels of mixer.cuh are used (1 = always, 100000 = never). Same bits either way.
        const auto fewest = [](const char *name, int &rows) { const char *v = std::getenv(name); if (v && std::atoi(v) > 0) rows = std::atoi(v); };
        fewest("MNB_CUDA_RECUR", wide_recurrence_from); fewest("MNB_CUDA_FIND", tile_search_from);
        if (attention && d.index_dim <= SEARCH_I) // more than 48 KiB must be asked for
            cu(cudaFuncSetAttribute(find_tile_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(tile_bytes(int(d.index_heads)))), "index search");
        host += observer.host_bytes();
        for (auto &l : L) {
            if (l.l.mixer == MNB_MIXER_ATTENTION) {
                l.key = memory(uint64_t(d.capacity) * d.head_dim * 2, state_bytes);
                l.value = memory(uint64_t(d.capacity) * d.head_dim * 2, state_bytes);
                l.index = memory(uint64_t(d.capacity) * d.index_dim * 2, state_bytes);
            } else {
                l.state = memory(uint64_t(slots) * HV * d.rnn_key * 4, state_bytes);
                l.ring = memory(uint64_t(columns) * U * 4, state_bytes);
            }
        }
    }

    // Small copies. They go through the stream: a plain cudaMemcpy neither waits for it nor,
    // from pageable memory, for its own transfer to finish.
    void upload(void *to, const void *from, size_t bytes) {
        cu(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, q_()), "upload");
        cu(cudaStreamSynchronize(q_()), "upload");
    }
    void download(void *to, const void *from, size_t bytes) {
        cu(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, q_()), "download");
        cu(cudaStreamSynchronize(q_()), "download");
    }

    // ---- Loading ----
    stage &next_stage(uint64_t capacity) {
        stage &s = stages[turn ^= 1];
        if (!s.host) {
            s.host = memory(capacity, host, true);
            s.device = device(capacity);
            cu(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming), "event");
        }
        cu(cudaEventSynchronize(s.done), "upload");
        return s;
    }
    void load(const mnb_tensor &t) {
        const auto shape = mnb::check_tensor(d, &t);
        layer &l = at(t.block);
        need(!l.w.count(t.name) && !l.f.count(t.name), "tensor loaded twice");
        const auto *data = static_cast<const uint8_t *>(t.data);
        if (!shape.quantized) {
            const uint64_t n = t.k * t.n * t.m;
            std::vector<float> v(n);
            for (uint64_t i = 0; i < n; i++) {
                if (t.type == MNB_F32) { std::memcpy(&v[i], data + 4 * i, 4); continue; }
                uint16_t h;
                std::memcpy(&h, data + 2 * i, 2);
                v[i] = t.type == MNB_F16 ? mnb::half_to_float(h) : mnb::bf16_to_float(h);
            }
            memory m(n * 4, weights);
            upload(m.as(), v.data(), n * 4);
            l.f[t.name] = std::move(m);
            return;
        }
        const auto *selected = l.placement && mnc::expert_projection(t.name) ? &l.placement->local : nullptr;
        load_matrix(l, t, selected, STAGE);
    }
    // Repack directly from the selected ranges of the full mapped tensor.
    // Never materialize a complete bank on the owner or the helper first.
    void load_matrix(layer &l, const mnb_tensor &full, const std::vector<uint32_t> *selected, uint64_t capacity) {
        mnb_tensor t = full;
        const auto *data = static_cast<const uint8_t *>(t.data);
        if (selected) {
            need(t.type == MNB_MXFP4 && !dev->fp4, "placed experts require MXFP4 and INT8");
            t.m = selected->size();
            if (!t.m) { l.w.emplace(t.name,weight{}); return; }
        }
        weight w;
        w.type = t.type; w.k = int(t.k); w.n = int(t.n); w.m = t.m;
        w.fp4 = dev->fp4 && t.type == MNB_MXFP4;
        need(!w.fp4 || t.k % 64 == 0, "an fp4 path needs expert widths that are multiples of 64");
        const uint64_t row = mnb::row_bytes(t.type, t.k), rows = t.n * t.m, blocks = t.k / 32;
        need(row <= capacity, "row too long");
        if (w.coded()) {
            const uint64_t tiles = (t.n + 15) / 16 * blocks;
            w.wm = int64_t(tiles * (t.type == MNB_Q8_0 ? 512 : 256));
            w.sm = int64_t(tiles * (t.type == MNB_Q8_0 ? 32 : 16));
            w.w = memory(uint64_t(w.wm) * t.m, weights);
            w.s = memory(uint64_t(w.sm) * t.m, weights);
            if (t.n % 16) { // the rows that fill the last tile
                cu(cudaMemsetAsync(w.w.as(), 0, w.w.bytes(), q_()), "clear");
                cu(cudaMemsetAsync(w.s.as(), 0, w.s.bytes(), q_()), "clear");
            }
        } else {
            w.wm = int64_t(row * t.n);
            w.w = memory(row * rows, weights);
        }
        for (uint64_t first = 0, step = capacity / row; first < rows; first += step) {
            const uint64_t n = std::min(step, rows - first), bytes = n * row;
            stage &s = next_stage(capacity);
            if (selected) {
                for (uint64_t done = 0; done < n;) {
                    const uint64_t index = first + done, offset = index % t.n;
                    const uint64_t take = std::min(n - done, uint64_t(t.n) - offset);
                    const uint64_t source = uint64_t((*selected)[index / t.n]) * t.n + offset;
                    std::memcpy(s.host.as() + done * row, data + source * row, take * row);
                    done += take;
                }
            } else std::memcpy(s.host.as(), data + first * row, bytes);
            cu(cudaMemcpyAsync(w.coded() ? s.device.as() : w.w.as() + first * row, s.host.as(), bytes, cudaMemcpyHostToDevice, q_()), "upload");
            const unsigned grid = unsigned((n * blocks + 255) / 256);
            if (t.type == MNB_Q8_0) repack_kernel<Q8><<<grid, 256, 0, q_()>>>(s.device.as(), w.w.as(), w.s.as(), int64_t(first), int64_t(n), int(blocks), w.n);
            if (w.fp4) fp4_repack_kernel<<<grid, 256, 0, q_()>>>(s.device.as(), w.w.as(), w.s.as(), int64_t(first), int64_t(n), int(blocks), w.n);
            else if (t.type == MNB_MXFP4) repack_kernel<MX4><<<grid, 256, 0, q_()>>>(s.device.as(), w.w.as(), w.s.as(), int64_t(first), int64_t(n), int(blocks), w.n);
            cu(cudaGetLastError(), "repack");
            cu(cudaEventRecord(s.done, q_()), "event");
        }
        if (w.fp4) nv_scales(w);
        l.w[t.name] = std::move(w);
    }
    // NVFP4 weights: E4M3 scales, and int8 products for matrices that do not fit them.
    void nv_scales(weight &w) {
        const int blocks = w.k / 32;
        const int64_t rows = int64_t(w.n) * int64_t(w.m);
        const unsigned grid = unsigned(std::min<int64_t>((rows + 255) / 256, 1 << 14));
        w.factor = memory(uint64_t(rows) * 4, weights);
        const memory misfit = device(w.m * 4);
        cu(cudaMemsetAsync(misfit.as(), 0, w.m * 4, q_()), "clear");
        fp4_scales_kernel<<<grid, 256, 0, q_()>>>(w.s.as(), w.factor.as<float>(), misfit.as<int>(), rows, blocks, w.n, 0);
        std::vector<int> bad(w.m), list;
        download(bad.data(), misfit.as(), w.m * 4);
        std::vector<int> where(w.m, -1);
        for (uint64_t i = 0; i < w.m; i++) if (bad[i]) { where[i] = int(list.size()); list.push_back(int(i)); }
        if (!list.empty()) {
            auto o = std::make_unique<weight>();
            const uint64_t tiles = uint64_t(w.n + 15) / 16 * blocks;
            o->type = w.type; o->k = w.k; o->n = w.n; o->m = list.size();
            o->wm = int64_t(tiles * 256); o->sm = int64_t(tiles * 16);
            o->w = memory(uint64_t(o->wm) * o->m, weights);
            o->s = memory(uint64_t(o->sm) * o->m, weights);
            cu(cudaMemsetAsync(o->w.as(), 0, o->w.bytes(), q_()), "clear");
            cu(cudaMemsetAsync(o->s.as(), 0, o->s.bytes(), q_()), "clear");
            const memory index = device(list.size() * 4);
            upload(index.as(), list.data(), list.size() * 4);
            w.slot = memory(w.m * 4, weights);
            upload(w.slot.as(), where.data(), w.m * 4);
            const int64_t units = int64_t(list.size()) * w.n * blocks;
            fp4_to_int8_kernel<<<unsigned(std::min<int64_t>((units + 255) / 256, 1 << 14)), 256, 0, q_()>>>(w.w.as(), w.s.as(), o->w.as(), o->s.as(),
                index.as<int>(), int(list.size()), blocks, w.n, w.wm, w.sm, o->wm, o->sm);
            cu(cudaGetLastError(), "repack");
            w.other = std::move(o);
            w.where = std::move(where);
        }
        fp4_scales_kernel<<<grid, 256, 0, q_()>>>(w.s.as(), w.factor.as<float>(), misfit.as<int>(), rows, blocks, w.n, 1);
        cu(cudaGetLastError(), "repack");
        cu(cudaStreamSynchronize(q_()), "repack");
    }
    void finish() {
        need(!ready, "segment already finished");
        for (auto &l : L) for (const auto &t : mnb::block_tensors(d, l.l))
            if (!l.w.count(t.name) && !l.f.count(t.name)) throw std::runtime_error("missing blk." + std::to_string(l.l.block) + "." + t.name);
        cu(cudaStreamSynchronize(q_()), "upload");
        for (auto &s : stages) { s.host = memory(); s.device = memory(); }
        ready = true;
        clear(0);
    }

    // Rows below `pos` count as zero. Cached rows are written before they are read.
    void clear(uint32_t pos) {
        need(ready, "segment not finished");
        if (failed && expert_stream) cu(cudaStreamSynchronize(expert_stream), "drain expert stream before reset");
        for (auto &l : L) {
            if (l.l.mixer == MNB_MIXER_ATTENTION) {
                if (!pos) continue;
                cu(cudaMemsetAsync(l.key.as(), 0, size_t(pos) * d.head_dim * 2, q_()), "clear");
                cu(cudaMemsetAsync(l.value.as(), 0, size_t(pos) * d.head_dim * 2, q_()), "clear");
                cu(cudaMemsetAsync(l.index.as(), 0, size_t(pos) * d.index_dim * 2, q_()), "clear");
            } else {
                const size_t one = size_t(HV) * d.rnn_key * 4;
                cu(cudaMemsetAsync(l.state.as() + (pos % slots) * one, 0, one, q_()), "clear");
            }
        }
        cu(cudaStreamSynchronize(q_()), "clear");
        end = base = floor = pos;
        failed = false;
    }

    // ---- Products ----
    // The most groups of up to 8 jobs there can be: every expert has at most one that is not full.
    int most_groups(int rows) const { return std::min(rows * int(d.experts_used), rows * int(d.experts_used) / 8 + int(d.experts)); }
    template <int FMT, int MODE> void coded_launch(const lin_args &a, int count) {
        if (a.map == MAP_DENSE && a.rows > 8) coded_kernel<FMT, MODE, 16><<<a.tiles * ((a.rows + 15) / 16), TILE_WARPS * 32, 0, q_()>>>(a);
        else coded_kernel<FMT, MODE, 8><<<a.tiles * count, TILE_WARPS * 32, 0, q_()>>>(a);
    }
    void run_fp4(const product &p, int rows, int map) {
        const weight &w = *p.w;
        const int in_rows = map == MAP_JOB ? rows * int(d.experts_used) : rows;
        product rest = p; // for the matrices that take the int8 product
        rest.w = w.other.get(); rest.slot = map == MAP_DENSE ? nullptr : w.slot.as<int>();
        if (map == MAP_DENSE && !w.where.empty() && w.where[p.matrix] >= 0) {
            rest.matrix = uint64_t(w.where[p.matrix]);
            quantize(p.in, in_rows, w.k);
            run({rest}, rows, map);
            return;
        }
        fp4_quantize_kernel<<<in_rows, 256, 0, q_()>>>(p.in.x, p.in.a, p.in.d, w.k);
        fp4_args a{};
        a.w = w.w.as() + int64_t(p.matrix) * w.wm; a.s = w.s.as() + int64_t(p.matrix) * w.sm; a.wm = w.wm; a.sm = w.sm;
        a.factor = w.factor.as<float>() + int64_t(p.matrix) * w.n;
        if (map != MAP_DENSE) {
            if (w.other) a.slot = w.slot.as<int>();
            a.groups = groups.as<expert_group>(); a.order = order.as<int>(); a.n_groups = n_groups.as<int>();
        }
        a.a = p.in.a; a.d = p.in.d; a.y = p.next ? p.out.x : p.y; a.ld = p.next ? w.n : p.ld;
        a.k = w.k; a.n = w.n; a.tiles = (w.n + TILE_ROWS - 1) / TILE_ROWS; a.rows = rows; a.map = map; a.used = int(d.experts_used);
        a.post = p.next ? POST_ACT : POST_NONE; a.swap = dev->swap; a.clamp = d.relu_clamp;
        const unsigned grid = unsigned(a.tiles * (map == MAP_DENSE ? (rows + 7) / 8 : most_groups(rows)));
        if (dev->decoded) fp4_kernel<true><<<grid, TILE_WARPS * 32, 0, q_()>>>(a);
        else fp4_kernel<false><<<grid, TILE_WARPS * 32, 0, q_()>>>(a);
        cu(cudaGetLastError(), "fp4 product");
        if (w.other && map != MAP_DENSE) {
            quantize(p.in, in_rows, w.k);
            run({rest}, rows, map);
        }
    }
    void run(const std::vector<product> &list, int rows, int map = MAP_DENSE) {
        const int out_rows = map == MAP_DENSE ? rows : rows * int(d.experts_used);
        for (int kind = 0; kind < 3; kind++) { // Q8_0 together, MXFP4 together, float matrices one by one
            lin_args a{};
            const auto launch = [&] {
                if (!a.pieces) return;
                a.rows = rows; a.map = map; a.used = int(d.experts_used); a.clamp = d.relu_clamp;
                if (map != MAP_DENSE) { a.groups = groups.as<expert_group>(); a.order = order.as<int>(); a.n_groups = n_groups.as<int>(); }
                const int count = map == MAP_DENSE ? 1 : most_groups(rows); // those that are not there return at once
                if (kind == 2) {
                    const int type = a.p[0].s ? 0 : float_type;
                    float_kernel<8><<<a.tiles * (map == MAP_DENSE ? (rows + 7) / 8 : count), 256, 0, q_()>>>(a, type);
                } else if (kind == 0) {
                    if (dev->path == MATRIX) coded_launch<Q8, MATRIX>(a, count);
                    else if (dev->path == DOT) coded_launch<Q8, DOT>(a, count);
                    else coded_launch<Q8, SCALAR>(a, count);
                } else {
                    if (dev->path == MATRIX) coded_launch<MX4, MATRIX>(a, count);
                    else if (dev->path == DOT) coded_launch<MX4, DOT>(a, count);
                    else coded_launch<MX4, SCALAR>(a, count);
                }
                cu(cudaGetLastError(), "product");
                a = lin_args{};
            };
            for (const product &p : list) {
                const weight &w = *p.w;
                if ((w.type == MNB_Q8_0 ? 0 : w.type == MNB_MXFP4 ? 1 : 2) != kind) continue;
                if (w.fp4) { run_fp4(p, rows, map); continue; }
                piece &m = a.p[a.pieces++];
                m.w = w.w.as() + int64_t(p.matrix) * w.wm; m.s = kind == 2 ? nullptr : w.s.as() + int64_t(p.matrix) * w.sm;
                m.wm = w.wm; m.sm = w.sm; m.a = p.in.a; m.d = p.in.d; m.x = p.in.x; m.k = w.k; m.n = w.n;
                m.y = p.y; m.ld = p.ld; m.first = a.tiles; m.slot = p.slot;
                a.tiles += kind == 2 ? (w.n + 7) / 8 : (w.n + TILE_ROWS - 1) / TILE_ROWS;
                if (p.next) {
                    const bool codes = p.next->int8() && kind != 2;
                    m.post = codes ? POST_ACTQ : POST_ACT;
                    m.y = p.out.x; m.ld = w.n; m.ya = p.out.a; m.yd = p.out.d;
                }
                if (kind == 2) {
                    float_type = int(w.type);
                    launch();
                    if (p.next && p.next->int8()) quantize(p.out, out_rows, w.n);
                } else if (a.pieces == MAX_PIECES) launch();
            }
            launch();
        }
    }
    int float_type = 0;
    void quantize(const vec &v, int rows, int k) {
        const int64_t blocks = int64_t(rows) * (k / 32);
        quantize_kernel<<<unsigned((blocks + 7) / 8), 256, 0, q_()>>>(v.x, v.a, v.d, blocks);
        cu(cudaGetLastError(), "quantize");
    }

    // ---- One block. Inputs are x, f and q; outputs [rows, E]. ----
    rnn_args recurrent_args(layer &l, uint32_t pos, int rows) {
        rnn_args a{};
        a.H = int(d.rnn_heads); a.D = int(d.rnn_key); a.V = int(d.rnn_value); a.R = int(d.rnn_steps); a.C = int(d.rnn_conv);
        a.U = U; a.slots = slots; a.columns = columns; a.rows = rows; a.pos = pos; a.base = base;
        a.y = mix.as<float>(); a.ld = mix_ld; a.gate = U; a.alpha = U + HV; a.beta = a.alpha + a.H;
        a.ring = l.ring.as<float>(); a.state = l.state.as<float>(); a.m = rm.as<float>(); a.o = ro.as<float>();
        a.conv = l.vec("ssm_conv1d.weight"); a.a = l.vec("ssm_a.weight"); a.bias = l.vec("ssm_dt.bias"); a.norm = l.vec("ssm_norm.weight");
        a.decay_min = d.decay_min; a.eps = d.rms_eps;
        a.out = mixed;
        return a;
    }
    void head_norm(const rnn_args &a) {
        headnorm_kernel<<<unsigned((a.rows * a.H + 7) / 8), 256, 0, q_()>>>(a);
        cu(cudaGetLastError(), "recurrent mixer");
    }
    void update(const rnn_args &a) { // from the products in `mix` to `mixed`
        conv_kernel<<<unsigned((int64_t(a.rows) * U + 255) / 256), 256, 0, q_()>>>(a);
        if (a.rows > MNB_MAX_ROWS) { // the ring is shorter than the batch: only now can its rows be replaced
            const int kept = std::min(a.rows, int(d.max_rollback + d.rnn_conv));
            ring_kernel<<<unsigned((int64_t(kept) * U + 255) / 256), 256, 0, q_()>>>(a, kept);
        }
        if (a.rows >= wide_recurrence_from && wide_recurrence(a.D, a.V, a.R)) {
            unit_kernel<<<unsigned((int64_t(a.rows) * a.H * (1 + a.R) + 7) / 8), 256, 0, q_()>>>(a);
            factor_kernel<<<unsigned((int64_t(a.rows) * a.H * (a.V + 1 + a.R) + 255) / 256), 256, 0, q_()>>>(a);
            recur_wide_kernel<3><<<unsigned(HV / WIDE_ROWS), 32 * WIDE_WARPS, 0, q_()>>>(a);
            head_norm(a);
            return;
        }
        const unsigned grid = unsigned((HV + 7) / 8);
        const int lanes = (a.D + 31) / 32;
        if (lanes <= 1) recur_kernel<1><<<grid, 256, 0, q_()>>>(a);
        else if (lanes <= 2) recur_kernel<2><<<grid, 256, 0, q_()>>>(a);
        else if (lanes <= 4) recur_kernel<4><<<grid, 256, 0, q_()>>>(a);
        else recur_kernel<16><<<grid, 256, 0, q_()>>>(a);
        head_norm(a);
    }
    void recurrent(layer &l, uint32_t pos, int rows, float *y, bool with_latent) {
        const rnn_args a = recurrent_args(l, pos, rows);
        float *m = mix.as<float>();
        std::vector<product> p = {{&l.w.at("attn_q.weight"), x, m, mix_ld}, {&l.w.at("attn_k.weight"), x, m + a.H * a.D, mix_ld},
            {&l.w.at("attn_v.weight"), x, m + a.H * a.D * (1 + a.R), mix_ld}, {&l.w.at("attn_gate.weight"), x, m + a.gate, mix_ld},
            {&l.w.at("ssm_alpha.weight"), x, m + a.alpha, mix_ld}, {&l.w.at("ssm_beta.weight"), x, m + a.beta, mix_ld}};
        if (with_latent) p.push_back({&l.w.at("ffn_latent_down.weight"), q, latent.x.as<float>(), int64_t(d.latent)});
        run(p, rows);
        update(a);
        const weight &o = l.w.at("attn_output.weight");
        if (o.coded()) quantize(mixed, rows, HV);
        run({{&o, mixed, y, int64_t(d.width)}}, rows);
    }
    attn_args attention_args(layer &l, uint32_t pos, int rows) {
        attn_args a{};
        a.H = int(d.heads); a.D = int(d.head_dim); a.G = int(d.index_heads); a.I = int(d.index_dim);
        a.top = top; a.rows = rows; a.chunks = chunks; a.pos = pos;
        a.y = mix.as<float>(); a.ld = mix_ld; a.k = a.H * a.D; a.v = a.k + a.D;
        a.iq = iq.as<float>(); a.iw = iw.as<float>();
        a.key = l.key.as<__half>(); a.value = l.value.as<__half>(); a.index = l.index.as<__half>();
        a.found = found.as<float>(); a.pick = pick.as<int>(); a.w = aw.as<float>(); a.part = part.as<float>(); a.out = mixed.x.as<float>();
        return a;
    }
    void store(const attn_args &a) { // keys and values
        cache_kernel<<<unsigned((a.rows * a.D + 255) / 256), 256, 0, q_()>>>(a);
        cu(cudaGetLastError(), "attention mixer");
    }
    void search(const attn_args &a, bool choose) {
        const int64_t held = int64_t(a.pos) + a.row0 + a.rows;
        if (a.rows >= tile_search_from && a.I <= SEARCH_I) {
            const int sets = (a.rows + SEARCH_ROWS - 1) / SEARCH_ROWS;
            int stretch = 512; // shorter while there are few blocks for the card
            while (stretch > SEARCH_KEYS && (held + stretch - 1) / stretch * sets < 256) stretch /= 2;
            find_tile_kernel<<<unsigned((held + stretch - 1) / stretch * sets), 256, tile_bytes(a.G), q_()>>>(a, stretch);
        } else if (a.G <= FIND_HEADS && a.I <= 128)
            find8_kernel<<<unsigned(((held + FIND_KEYS - 1) / FIND_KEYS * ((a.rows + FIND_ROWS - 1) / FIND_ROWS) + 7) / 8), 256, 0, q_()>>>(a);
        else find_kernel<<<unsigned((held * a.rows + 7) / 8), 256, 0, q_()>>>(a);
        if (choose) pick_kernel<<<a.rows, 1024, 0, q_()>>>(a);
        cu(cudaGetLastError(), "index search");
    }
    void attend(const attn_args &a) { // Q in `mix` to `mixed`
        const unsigned units = unsigned(a.rows) * ((a.H + 7) / 8) * ((a.top + SCORE_KEYS - 1) / SCORE_KEYS), grid = (units + 7) / 8;
        if (a.D <= 64) score_kernel<2><<<grid, 256, 0, q_()>>>(a);
        else if (a.D <= 128) score_kernel<4><<<grid, 256, 0, q_()>>>(a);
        else if (a.D <= 256) score_kernel<8><<<grid, 256, 0, q_()>>>(a);
        else score_kernel<32><<<grid, 256, 0, q_()>>>(a);
        softmax_kernel<<<a.rows * a.H, 256, 0, q_()>>>(a);
        value_kernel<<<a.rows * a.chunks, 256, 0, q_()>>>(a);
        gather_kernel<<<unsigned((a.rows * a.H * a.D + 255) / 256), 256, 0, q_()>>>(a);
        cu(cudaGetLastError(), "attention mixer");
    }
    void attention(layer &l, uint32_t pos, int rows, float *y, bool with_latent) {
        const int E = int(d.width);
        const attn_args a = attention_args(l, pos, rows);
        float *m = mix.as<float>(), *ik = m + a.v + a.D;
        std::vector<product> p = {{&l.w.at("attn_q.weight"), x, m, mix_ld}, {&l.w.at("attn_k.weight"), x, m + a.k, mix_ld},
            {&l.w.at("attn_v.weight"), x, m + a.v, mix_ld}, {&l.w.at("indexer.attn_k.weight"), x, ik, mix_ld}};
        const bool indexed = int64_t(pos) + rows > top;
        if (indexed) {
            layernorm_args n{};
            n.x = x.x.as<float>(); n.ld = E; n.n = E; n.eps = d.norm_eps; n.out = nx;
            n.w = l.vec("indexer.q_norm.weight"); n.b = l.vec("indexer.q_norm.bias");
            layernorm_kernel<<<rows, 256, 0, q_()>>>(n);
            p.push_back({&l.w.at("indexer.attn_q_b.weight"), nx, iq.as<float>(), int64_t(a.G) * a.I});
            p.push_back({&l.w.at("indexer.proj.weight"), x, iw.as<float>(), a.G});
        }
        if (with_latent) p.push_back({&l.w.at("ffn_latent_down.weight"), q, latent.x.as<float>(), int64_t(d.latent)});
        run(p, rows);
        layernorm_args n{};
        n.x = ik; n.ld = mix_ld; n.n = a.I; n.eps = d.norm_eps; n.half = a.index + int64_t(pos) * a.I;
        n.w = l.vec("indexer.k_norm.weight"); n.b = l.vec("indexer.k_norm.bias");
        layernorm_kernel<<<rows, 128, 0, q_()>>>(n);
        store(a);
        // A piece sees the rows before it in the cache, as if they were an earlier batch.
        for (int from = 0; from < rows; from += step_rows) {
            attn_args b = a;
            b.pos = pos + from; b.rows = std::min(step_rows, rows - from);
            b.y += int64_t(from) * a.ld; b.out += int64_t(from) * a.H * a.D;
            b.iq += int64_t(from) * a.G * a.I; b.iw += int64_t(from) * a.G;
            if (indexed) for (int r = 0; r < b.rows; r += find_rows) {
                attn_args s = b;
                s.row0 = r; s.rows = std::min(find_rows, b.rows - r);
                if (int64_t(b.pos) + r + s.rows > top) search(s, true);
            }
            attend(b);
        }
        const weight &o = l.w.at("attn_output.weight");
        if (o.coded()) quantize(mixed, rows, a.H * a.D);
        run({{&o, mixed, y, int64_t(E)}}, rows);
    }
    void mixer(layer &l, uint32_t pos, int rows, float *y, bool with_latent) {
        if (l.l.mixer == MNB_MIXER_ATTENTION) attention(l, pos, rows, y, with_latent);
        else recurrent(l, pos, rows, y, with_latent);
    }

    route_args route(layer &l, int rows) {
        route_args a{};
        a.z = router.as<float>(); a.bias = l.vec("exp_probs_b.bias"); a.ids = ids.as<int>(); a.w = idw.as<float>();
        a.order = order.as<int>(); a.groups = groups.as<expert_group>(); a.n_groups = n_groups.as<int>();
        a.part = epart.as<float>(); a.norm = l.vec("ffn_routed_norm.weight"); a.out = z;
        a.N = int(d.experts); a.used = int(d.experts_used); a.L = int(d.latent); a.rows = rows; a.width = 8;
        a.scale = d.expert_scale; a.eps = d.rms_eps;
        a.logit_bias = (d.parts & MNB_PART_LOGIT_ROUTER_V1) != 0;
        run({{&l.w.at("ffn_gate_inp.weight"), q, router.as<float>(), a.N}}, rows);
        route_kernel<<<rows, 512, unsigned(a.N) * 4 + 256, q_()>>>(a);
        cu(cudaGetLastError(), "router");
        return a;
    }
    route_args select_experts(layer &l, int rows, bool observe) {
        if (observe) observer.begin(l.l.block, q_());
        const route_args a = route(l, rows);
        if (observe) observer.routes(l.l.block, ids.as<int32_t>(), rows, q_());
        if (rows <= MNB_MAX_ROWS) group_kernel<<<1, 512, unsigned(rows * a.used) * 8, q_()>>>(a);
        else {
            const int words = (rows + 31) / 32;
            const unsigned grid = unsigned((rows * a.used + 255) / 256);
            unsigned *bits = marks.as<unsigned>();
            cu(cudaMemsetAsync(bits, 0, size_t(a.N) * words * 4, q_()), "router");
            mark_kernel<<<grid, 256, 0, q_()>>>(a, bits, words);
            plan_kernel<<<1, 256, unsigned(a.N) * 8, q_()>>>(a, bits, starts.as<int>(), words);
            place_jobs_kernel<<<grid, 256, 0, q_()>>>(a, bits, starts.as<int>(), words);
        }
        cu(cudaGetLastError(), "router");
        return a;
    }
    void bind_experts(int32_t block, const int32_t *slots_by_id, const mnb_helpers *h) {
        need(!ready && !dev->fp4 && h && h->start && h->finish && slots_by_id, "invalid CUDA expert placement");
        need(pool_geometry(d.latent, d.expert_width) && d.experts == 512 && d.experts_used == 10 &&
             d.max_rows <= pool_rows, "unsupported CUDA split geometry");
        layer &l = at(block);
        need(l.l.ffn == MNB_FFN_ROUTED && !l.placement && l.w.empty() && l.f.empty(), "place experts before upload");
        auto placed = std::make_unique<placed_experts>();
        placed->calls = *h;
        placed->slots.assign(slots_by_id, slots_by_id + d.experts);
        for (uint32_t i = 0; i < d.experts; ++i) if (slots_by_id[i] != -1) {
            need(slots_by_id[i] == int32_t(placed->local.size()), "invalid CUDA expert slot");
            placed->local.push_back(i);
        }
        placed->table = device(d.experts * sizeof(int32_t));
        upload(placed->table.as(), slots_by_id, placed->table.bytes());
        placed->marks.enable();
        if (!exchange) {
            const uint64_t entries = uint64_t(d.max_rows) * d.experts_used;
            auto xchg = std::make_unique<exchange_buffers>();
            xchg->ids = memory(entries * 4, host, true);
            xchg->latent = memory(uint64_t(d.max_rows) * d.latent * 4, host, true);
            xchg->numbers = memory(entries * 4, host, true);
            xchg->products = memory(entries * d.latent * 4, host, true);
            xchg->indices = device(entries * 4);
            xchg->incoming = device(entries * d.latent * 4);
            cu(cudaEventCreateWithFlags(&xchg->sent, cudaEventDisableTiming), "CUDA expert dispatch event");
            exchange = std::move(xchg);
        }
        l.placement = std::move(placed);
    }
    void local_products(layer &l, int rows, int width) {
        const weight &up = l.w.at("ffn_up_exps.weight"), &down = l.w.at("ffn_down_exps.weight");
        if (up.int8()) quantize(latent, rows, width);
        run({{&up, latent, nullptr, 0, &down, expert}}, rows, MAP_ROW);
        run({{&down, expert, epart.as<float>(), width}}, rows, MAP_JOB);
    }
    void placed_products(layer &l, int rows) {
        auto &p = *l.placement;
        auto &tx = *exchange;
        const int count = rows * int(d.experts_used), width = int(d.latent);
        const auto stream = q_();
        p.marks.record(0, stream);
        cu(cudaMemcpyAsync(tx.ids.as(), ids.as(), size_t(count) * 4, cudaMemcpyDeviceToHost, stream), "CUDA expert IDs");
        cu(cudaMemcpyAsync(tx.latent.as(), latent.x.as(), size_t(rows) * width * 4, cudaMemcpyDeviceToHost, stream), "CUDA expert rows");
        cu(cudaEventRecord(tx.sent, stream), "CUDA expert dispatch");
        p.marks.record(1, stream);
        if (!p.local.empty()) {
            local_groups_kernel<<<1, 256, 0, stream>>>(groups.as<expert_group>(), n_groups.as<int>(), p.table.as<int32_t>());
            cu(cudaGetLastError(), "CUDA local expert groups");
            local_products(l, rows, width);
        }
        p.marks.record(2, stream);
        // Only wait for IDs and latents. Local products run while the helper
        // works. The sent marker is also after the last use of the return buffers.
        cu(cudaEventSynchronize(tx.sent), "CUDA expert input");
        const auto *selected = tx.ids.as<int32_t>();
        bool remote[pool_jobs]{};
        int expected = 0;
        for (int i = 0; i < count; ++i) {
            need(uint32_t(selected[i]) < d.experts, "bad CUDA expert ID");
            remote[i] = p.slots[selected[i]] < 0;
            expected += int(remote[i]);
        }
        const auto &calls = p.calls;
        const int n = calls.start(calls.context, l.l.block, uint32_t(rows), selected, tx.latent.as<float>());
        need(n == expected, "CUDA expert dispatch failed");
        if (n) {
            auto *numbers = tx.numbers.as<int32_t>();
            need(calls.finish(calls.context, numbers, tx.products.as<float>()) == n, "CUDA expert collection failed");
            for (int i = 0; i < n; ++i) {
                const auto j = uint32_t(numbers[i]);
                need(j < uint32_t(count) && remote[j], "unexpected CUDA helper job");
                remote[j] = false;
            }
            cu(cudaMemcpyAsync(tx.indices.as(), numbers, size_t(n) * 4, cudaMemcpyHostToDevice, stream), "CUDA job indices");
            cu(cudaMemcpyAsync(tx.incoming.as(), tx.products.as(), size_t(n) * width * 4, cudaMemcpyHostToDevice, stream), "CUDA helper products");
            scatter_products_kernel<<<n, 256, 0, stream>>>(tx.indices.as<int32_t>(), tx.incoming.as<float>(), epart.as<float>(), width);
            cu(cudaGetLastError(), "CUDA helper scatter");
        }
        p.marks.record(3, stream);
        p.rows = uint32_t(rows);
    }
    void expert_products(layer &l, int rows, const route_args &a, bool observe) {
        if (l.placement) placed_products(l, rows);
        else local_products(l, rows, a.L);
        if (observe) observer.end(l.l.block, q_());
        combine_kernel<<<rows, 256, 0, q_()>>>(a);
        cu(cudaGetLastError(), "experts");
    }
    // X was read into x and q in the same residual kernel. The expert path
    // needs only q and owns latent, router/slots, expert, epart, z and y2.
    // The main stream keeps x, mixer state, f, hidden, y0 and y1. No extra
    // tensor scratch or copies. Only the host submission queue is switched.
    void begin_experts(layer &l, int rows) {
        struct restore_queue {
            cudaStream_t &active;
            cudaStream_t saved;
            ~restore_queue() { active = saved; }
        } restore{submission, submission};
        submission = expert_stream;
        const auto a = select_experts(l, rows, true);
        run({{&l.w.at("ffn_latent_down.weight"), q, latent.x.as<float>(), a.L}}, rows);
        expert_products(l, rows, a, true);
        run({{&l.w.at("ffn_latent_up.weight"), z, y2.as<float>(), int64_t(d.width)}}, rows);
        cu(cudaEventRecord(experts_done, q_()), "record expert output");
    }
    // Returns the second part of the output, or null. Standalone FFN checks
    // have no precomputed latent and always use the serial reference path.
    float *feed_forward(layer &l, int rows, float *y, float *more, bool decoding) {
        const int64_t E = d.width;
        const vec h = hidden;
        if (l.l.ffn == MNB_FFN_DENSE) {
            const weight &down = l.w.at("ffn_down.weight");
            run({{&l.w.at("ffn_up.weight"), f, nullptr, 0, &down, h}}, rows);
            run({{&down, h, y, E}}, rows);
            return nullptr;
        }
        const weight &shared = l.w.at("ffn_down_shexp.weight");
        if (decoding && expert_stream) {
            run({{&l.w.at("ffn_up_shexp.weight"), f, nullptr, 0, &shared, h}}, rows);
            run({{&shared, h, y, E}}, rows);
            // The next residual reads y2. The next block can then reuse q
            // and expert scratch without a CPU fence or a per-block allocation.
            observer.end_main(l.l.block, q_());
            // A placed layer has a host callback. Queue independent work
            // first so dispatch cannot hold up the mixer or shared expert.
            if (l.placement) begin_experts(l, rows);
            cu(cudaStreamWaitEvent(q_(), experts_done, 0), "wait for expert output");
            if (report_overlap) {
                std::fprintf(stderr, "MNB_CHECK_CUDA_OVERLAP joined %s\n", (d.parts & MNB_PART_LOGIT_ROUTER_V1) ? "flash" : "nano");
                report_overlap = false;
            }
            return more;
        }
        const auto a = select_experts(l, rows, decoding);
        std::vector<product> p = {{&l.w.at("ffn_up_shexp.weight"), f, nullptr, 0, &shared, h}};
        if (!decoding) p.push_back({&l.w.at("ffn_latent_down.weight"), q, latent.x.as<float>(), a.L});
        run(p, rows);
        expert_products(l, rows, a, decoding);
        run({{&shared, h, y, E}, {&l.w.at("ffn_latent_up.weight"), z, more, E}}, rows);
        return more;
    }

    // ---- Decoding ----
    void add_read(resid_args &a, const layer &l, const char *read, const char *norm, const vec &to) {
        a.read[a.reads] = l.vec(read); a.norm[a.reads] = l.vec(norm); a.out[a.reads++] = to;
    }
    void residual(const resid_args &a, int rows) {
        resid_kernel<<<rows, 1024, 0, q_()>>>(a);
        cu(cudaGetLastError(), "residual streams");
    }
    void decode(int rows, const float *input, float *output) {
        const size_t bytes = size_t(rows) * d.width * d.streams * 4;
        std::memcpy(in.as(), input, bytes);
        cu(cudaMemcpyAsync(X.as(), in.as(), bytes, cudaMemcpyHostToDevice, q_()), "input");
        resid_args a{};
        a.from = X.as<float>(); a.X = X.as<float>(); a.E = int(d.width); a.S = int(d.streams); a.eps = d.rms_eps;
        a.ld = a.ld2 = d.width;
        for (auto &l : L) { // `a` holds the previous block's last write, not launched yet
            add_read(a, l, "hc_attn_read.weight", "attn_norm.weight", x);
            const bool routed = l.l.ffn == MNB_FFN_ROUTED;
            if (routed) add_read(a, l, "hc_moe_read.weight", "ffn_pre_exp_norm.weight", q);
            residual(a, rows);
            if (routed && expert_stream) {
                observer.fork(l.l.block, q_());
                cu(cudaEventRecord(input_ready, q_()), "record expert input");
                cu(cudaStreamWaitEvent(expert_stream, input_ready, 0), "wait for expert input");
                if (!l.placement) begin_experts(l, rows);
                observer.begin_main(l.l.block, q_());
            }
            mixer(l, end, rows, y0.as<float>(), routed && !expert_stream);
            a.reads = 0; a.y = y0.as<float>(); a.y2 = nullptr;
            a.mix = l.vec("hc_attn_mix.weight"); a.write = l.vec("hc_attn_write.weight");
            if (l.l.ffn != MNB_FFN_NONE) {
                add_read(a, l, "hc_ffn_read.weight", "ffn_norm.weight", f);
                residual(a, rows);
                a.reads = 0;
                a.y2 = feed_forward(l, rows, y1.as<float>(), y2.as<float>(), true);
                a.y = y1.as<float>();
                a.mix = l.vec("hc_ffn_mix.weight"); a.write = l.vec("hc_ffn_write.weight");
            }
            // Hand the block to the card now: a driver that collects work could otherwise build one long submission.
            if (dev->display) { const auto e = cudaStreamQuery(q_()); if (e != cudaErrorNotReady) cu(e, "block"); }
        }
        residual(a, rows);
        cu(cudaMemcpyAsync(out.as(), X.as(), bytes, cudaMemcpyDeviceToHost, q_()), "output");
        cu(cudaStreamSynchronize(q_()), "decode");
        std::memcpy(output, out.as(), bytes);
    }
    void step(uint32_t pos, uint32_t rows, const float *input, float *output) {
        need(ready && !failed, "segment must be reset");
        need(input && output && rows >= 1 && rows <= d.max_rows, "invalid batch");
        need(pos == end && rows <= d.capacity - pos, "invalid position");
        failed = true;
        decode(int(rows), input, output);
        end = pos + rows;
        if (end > d.max_rollback) floor = std::max(floor, end - d.max_rollback);
        failed = false;
    }
    void warm() {
        need(ready, "segment not finished");
        std::vector<float> v(size_t(d.max_rows) * d.width * d.streams, 0.01f), o(v.size());
        for (const uint32_t at : {0u, uint32_t(top)}) {
            if (at && (at > d.capacity - d.max_rows || !found)) continue;
            for (uint32_t rows = 1; rows <= d.max_rows; rows = rows < 16 ? rows + 1 : rows * 2) {
                clear(at);
                step(at, rows, v.data(), o.data());
            }
        }
        clear(0);
    }

    // ---- Checks ----
    void put(const vec_memory &v, const float *data, int rows, int k, bool codes) {
        upload(v.x.as(), data, size_t(rows) * k * 4);
        if (codes) quantize(v, rows, k);
    }
    void check(const mnb_check_args &a) {
        need(ready && !failed, "segment must be reset");
        need(a.struct_size >= sizeof(a) && a.in && a.out && a.rows >= 1 && a.rows <= d.max_rows, "invalid check");
        layer &l = at(a.block);
        const int rows = int(a.rows), E = int(d.width);
        const uint64_t n = uint64_t(rows);
        const auto get = [&](const float *y, uint64_t count) { download(a.out, y, count * 4); };
        if (a.op == MNB_CHECK_LINEAR) {
            need(a.name && l.w.count(a.name), "unknown tensor");
            const weight &w = l.w.at(a.name);
            uint64_t index = a.index;
            if (l.placement && expert_projection(a.name)) {
                need(index < d.experts && l.placement->slots[index] >= 0, "expert belongs to a helper");
                index = uint64_t(l.placement->slots[index]);
            }
            need(index < w.m, "invalid matrix index");
            need(a.in_count == n * w.k && a.out_count == n * w.n, "wrong buffer size");
            const vec_memory v = vectors(n, w.k);
            const memory y = device(a.out_count * 4);
            put(v, a.in, rows, w.k, w.coded());
            product p{&w, v, y.as<float>(), w.n};
            p.matrix = index;
            run({p}, rows);
            get(y.as<float>(), a.out_count);
        } else if (a.op == MNB_CHECK_MIXER) {
            need(a.in_count == n * E && a.out_count == n * E && a.rows <= d.capacity - end, "wrong buffer size");
            put(x, a.in, rows, E, true);
            mixer(l, end, rows, y0.as<float>(), false);
            get(y0.as<float>(), a.out_count);
        } else if (a.op == MNB_CHECK_ROUTER) {
            need(l.l.ffn == MNB_FFN_ROUTED && a.in_count == n * E && a.out_count == n * 2 * d.experts_used, "wrong buffer size");
            put(q, a.in, rows, E, true);
            route(l, rows);
            const int k = int(d.experts_used);
            std::vector<int> id(n * k);
            std::vector<float> w(n * k);
            download(id.data(), ids.as(), id.size() * 4);
            download(w.data(), idw.as(), w.size() * 4);
            for (int t = 0; t < rows; t++) for (int i = 0; i < k; i++) {
                a.out[t * 2 * k + i] = float(id[t * k + i]);
                a.out[t * 2 * k + k + i] = w[t * k + i];
            }
        } else if (a.op == MNB_CHECK_FFN) {
            const int parts = l.l.ffn == MNB_FFN_ROUTED ? 2 : 1;
            need(l.l.ffn != MNB_FFN_NONE && a.in_count == n * E * parts && a.out_count == n * E, "wrong buffer size");
            std::vector<float> one(n * E), two(n * E);
            for (int t = 0; t < rows; t++) {
                std::copy_n(a.in + size_t(t) * E * parts, E, &one[size_t(t) * E]);
                if (parts == 2) std::copy_n(a.in + (size_t(t) * 2 + 1) * E, E, &two[size_t(t) * E]);
            }
            put(f, one.data(), rows, E, true);
            if (parts == 2) put(q, two.data(), rows, E, true);
            const bool more = feed_forward(l, rows, y1.as<float>(), y2.as<float>(), false) != nullptr;
            get(y1.as<float>(), a.out_count);
            if (more) {
                std::vector<float> o(n * E);
                download(o.data(), y2.as(), o.size() * 4);
                for (size_t i = 0; i < o.size(); i++) a.out[i] += o[i];
            }
        } else {
            const std::vector<float> y = step(l, a);
            need(a.out_count == y.size(), "wrong buffer size");
            std::copy(y.begin(), y.end(), a.out);
        }
    }

    // The steps between the products, by the kernels that decode uses.
    std::vector<float> step(layer &l, const mnb_check_args &a) {
        const int rows = int(a.rows), E = int(d.width), S = int(d.streams), D = int(d.head_dim), I = int(d.index_dim);
        const int G = int(d.index_heads), A = int(d.heads) * D;
        const std::string name = a.name ? a.name : "";
        const auto size = [&](uint64_t n) { need(n && a.in_count == uint64_t(rows) * n, "wrong buffer size"); return n; };
        const auto small = [&](const std::string &n) {
            const auto i = l.f.find(n);
            need(i != l.f.end(), "unknown tensor");
            return i->second.as<float>();
        };
        const auto fetch = [&](const void *from, uint64_t n) { std::vector<float> v(n); download(v.data(), from, n * 4); return v; };
        // Columns from..from+n of every input row, as rows of `width`.
        const auto columns_to = [&](const memory &to, uint64_t row, uint64_t from, uint64_t n, uint64_t width) {
            std::vector<float> v(rows * width);
            for (int t = 0; t < rows; t++) std::copy_n(a.in + t * row + from, n, &v[t * width]);
            upload(to.as(), v.data(), v.size() * 4);
        };
        const auto mixer_is = [&](uint32_t kind) { need(l.l.mixer == kind, "wrong kind of block"); };
        std::vector<float> y;
        if (a.op == MNB_CHECK_CODES) {
            const uint64_t k = size(a.index), n = k + k / 32;
            need(k % 32 == 0 && k <= 1u << 24, "width is not a multiple of 32");
            const vec_memory v = vectors(rows, k);
            put(v, a.in, rows, int(k), true);
            std::vector<int8_t> c(rows * k);
            download(c.data(), v.a.as(), c.size());
            const auto s = fetch(v.d.as(), rows * k / 32);
            y.resize(rows * n);
            for (int t = 0; t < rows; t++) {
                std::copy_n(&c[t * k], k, &y[t * n]);
                std::copy_n(&s[t * k / 32], k / 32, &y[t * n + k]);
            }
        } else if (a.op == MNB_CHECK_LINEAR_CODES) {
            need(l.w.count(name) && l.w.at(name).int8() && a.index < l.w.at(name).m, "unknown tensor");
            const weight &w = l.w.at(name);
            const uint64_t k = w.k, n = size(k + k / 32);
            const vec_memory v = vectors(rows, k);
            const memory out = device(uint64_t(rows) * w.n * 4);
            std::vector<int8_t> c(rows * k);
            for (int t = 0; t < rows; t++) for (uint64_t i = 0; i < k; i++) {
                const float f = a.in[t * n + i];
                need(std::fabs(f) <= 127 && f == std::nearbyintf(f), "invalid code");
                c[t * k + i] = int8_t(f);
            }
            upload(v.a.as(), c.data(), c.size());
            columns_to(v.d, n, k, k / 32, k / 32);
            product p{&w, v, out.as<float>(), w.n};
            p.matrix = a.index;
            run({p}, rows);
            y = fetch(out.as(), uint64_t(rows) * w.n);
        } else if (a.op == MNB_CHECK_ACT) {
            const uint64_t n = size(a.index) * rows;
            const memory v = device(n * 4);
            upload(v.as(), a.in, n * 4);
            act_kernel<<<unsigned((n + 255) / 256), 256, 0, q_()>>>(v.as<float>(), v.as<float>(), int64_t(n), d.relu_clamp);
            cu(cudaGetLastError(), "check");
            y = fetch(v.as(), n);
        } else if (a.op == MNB_CHECK_NORM) {
            const float *w = small(name);
            need(name.find("norm") != std::string::npos && name.find("bias") == std::string::npos, "unknown norm");
            const uint64_t k = size(l.f.at(name).bytes() / 4);
            const memory v = device(rows * k * 4), out = device(rows * k * 4), one = device(uint64_t(rows) * 4);
            const std::vector<float> ones(rows, 1.0f);
            upload(v.as(), a.in, rows * k * 4);
            upload(one.as(), ones.data(), ones.size() * 4);
            const vec to{out.as<float>(), nullptr, nullptr};
            if (name.compare(0, 8, "indexer.") == 0) {
                layernorm_args n{};
                n.x = v.as<float>(); n.ld = int64_t(k); n.n = int(k); n.eps = d.norm_eps; n.out = to;
                n.w = w; n.b = small(name.substr(0, name.size() - 6) + "bias");
                layernorm_kernel<<<rows, k >= 256 ? 256 : 128, 0, q_()>>>(n);
            } else if (name == "ssm_norm.weight") {
                rnn_args n = recurrent_args(l, 0, rows);
                n.o = v.as<float>(); n.out = to;
                head_norm(n);
            } else if (name == "ffn_routed_norm.weight") {
                route_args n{};
                n.part = v.as<float>(); n.w = one.as<float>(); n.norm = w; n.out = to; n.used = 1; n.L = int(k); n.rows = rows; n.eps = d.rms_eps;
                combine_kernel<<<rows, 256, 0, q_()>>>(n);
            } else {
                resid_args n{};
                n.from = v.as<float>(); n.E = int(k); n.S = 1; n.eps = d.rms_eps; n.reads = 1;
                n.read[0] = one.as<float>(); n.norm[0] = w; n.out[0] = to;
                residual(n, rows);
            }
            cu(cudaGetLastError(), "check");
            y = fetch(out.as(), rows * k);
        } else if (a.op == MNB_CHECK_READ) {
            const float *w = small(name);
            need(name.find("_read") != std::string::npos, "unknown read");
            size(uint64_t(E) * S);
            upload(X.as(), a.in, a.in_count * 4);
            read_kernel<<<unsigned((uint64_t(rows) * E + 255) / 256), 256, 0, q_()>>>(X.as<float>(), w, y0.as<float>(), int64_t(rows) * E, S);
            cu(cudaGetLastError(), "check");
            y = fetch(y0.as(), uint64_t(rows) * E);
        } else if (a.op == MNB_CHECK_WRITE) {
            need(name == "hc_attn_mix.weight" || name == "hc_ffn_mix.weight", "unknown write");
            const uint64_t n = size(uint64_t(E) * S + E);
            columns_to(X, n, 0, uint64_t(E) * S, uint64_t(E) * S);
            columns_to(y0, n, uint64_t(E) * S, E, E);
            resid_args w{};
            w.from = w.X = X.as<float>(); w.E = E; w.S = S; w.eps = d.rms_eps; w.y = y0.as<float>(); w.ld = E;
            w.mix = small(name); w.write = small(name == "hc_attn_mix.weight" ? "hc_attn_write.weight" : "hc_ffn_write.weight");
            residual(w, rows);
            y = fetch(X.as(), uint64_t(rows) * E * S);
        } else if (a.op == MNB_CHECK_CACHE) {
            mixer_is(MNB_MIXER_ATTENTION);
            const uint64_t n = size(2 * uint64_t(D) + I);
            need(a.rows <= d.capacity && a.index <= d.capacity - a.rows, "invalid position");
            attn_args c = attention_args(l, a.index, rows);
            c.ld = int64_t(n); c.k = 0; c.v = D;
            const memory v = device(rows * n * 4), keys = device(uint64_t(rows) * I * 4);
            upload(v.as(), a.in, rows * n * 4);
            c.y = v.as<float>();
            store(c);
            columns_to(keys, n, 2 * uint64_t(D), I, I);
            half_kernel<<<unsigned((rows * I + 255) / 256), 256, 0, q_()>>>(keys.as<float>(), c.index + int64_t(a.index) * I, int64_t(rows) * I);
            cu(cudaGetLastError(), "check");
            y.resize(rows * n);
            const auto back = [&](const __half *from, uint64_t width, uint64_t at) {
                std::vector<uint16_t> h(rows * width);
                download(h.data(), from + a.index * width, h.size() * 2);
                for (int t = 0; t < rows; t++) for (uint64_t i = 0; i < width; i++) y[t * n + at + i] = mnb::half_to_float(h[t * width + i]);
            };
            back(c.key, D, 0); back(c.value, D, D); back(c.index, I, 2 * uint64_t(D));
        } else if (a.op == MNB_CHECK_SELECT || a.op == MNB_CHECK_SCORES) {
            mixer_is(MNB_MIXER_ATTENTION);
            need(a.rows <= d.capacity - end, "invalid position");
            const uint64_t n = size(uint64_t(G) * (I + 1)), held = uint64_t(end) + rows, most = std::min<uint64_t>(held, d.index_top_k);
            const memory scores = device(rows * held * 4), chosen = device(uint64_t(rows) * top * 4);
            columns_to(iq, n, 0, uint64_t(G) * I, uint64_t(G) * I);
            columns_to(iw, n, uint64_t(G) * I, G, G);
            attn_args c = attention_args(l, end, rows);
            c.found = scores.as<float>(); c.pick = chosen.as<int>();
            search(c, a.op == MNB_CHECK_SELECT);
            if (a.op == MNB_CHECK_SCORES) {
                y = fetch(scores.as(), rows * held);
                for (int t = 0; t < rows; t++) for (uint64_t i = uint64_t(end) + t + 1; i < held; i++) y[t * held + i] = -INFINITY;
            } else {
                std::vector<int> v(uint64_t(rows) * top);
                download(v.data(), chosen.as(), v.size() * 4);
                y.assign(rows * most, -1.0f);
                for (int t = 0; t < rows; t++) {
                    const uint64_t count = std::min<uint64_t>(uint64_t(end) + t + 1, most);
                    for (uint64_t i = 0; i < count; i++) y[t * most + i] = float(int64_t(end) + t < top ? int(i) : v[uint64_t(t) * top + i]);
                }
            }
        } else if (a.op == MNB_CHECK_ATTEND) {
            mixer_is(MNB_MIXER_ATTENTION);
            need(a.rows <= d.capacity - end, "invalid position");
            const uint64_t most = std::min<uint64_t>(uint64_t(end) + rows, d.index_top_k), n = size(A + most);
            std::vector<int> v(uint64_t(rows) * top), count(rows);
            for (int t = 0; t < rows; t++) {
                for (uint64_t i = 0; i < most && a.in[t * n + A + i] >= 0; i++) {
                    need(a.in[t * n + A + i] <= float(end + t), "invalid position");
                    v[uint64_t(t) * top + count[t]++] = int(a.in[t * n + A + i]);
                }
                need(count[t] > 0, "no positions");
            }
            const memory chosen = device(v.size() * 4), counts = device(count.size() * 4);
            upload(chosen.as(), v.data(), v.size() * 4);
            upload(counts.as(), count.data(), count.size() * 4);
            columns_to(mix, n, 0, A, mix_ld);
            attn_args c = attention_args(l, end, rows);
            c.pick = chosen.as<int>(); c.counts = counts.as<int>();
            const uint64_t steps = std::max<uint64_t>(rows, step_rows); // decoding goes in pieces, this check doesn't
            const memory w = device(steps * d.heads * top * 4), sums = device(steps * chunks * A * 4);
            c.w = w.as<float>(); c.part = sums.as<float>();
            attend(c);
            y = fetch(mixed.x.as(), uint64_t(rows) * A);
        } else if (a.op == MNB_CHECK_UPDATE) {
            mixer_is(MNB_MIXER_RECURRENT);
            need(a.rows <= d.capacity - end, "invalid position");
            const uint64_t n = size(uint64_t(U) + HV + d.rnn_heads * (1 + d.rnn_steps));
            columns_to(mix, n, 0, n, mix_ld); // the columns have the order of `mix`
            update(recurrent_args(l, end, rows));
            y = fetch(mixed.x.as(), uint64_t(rows) * HV);
            const uint64_t one = uint64_t(HV) * d.rnn_key;
            const auto M = fetch(l.state.as<float>() + (uint64_t(end) + rows) % slots * one, one);
            y.insert(y.end(), M.begin(), M.end());
        } else throw std::runtime_error("unknown check");
        return y;
    }
};

namespace {
template <class F> int guard(mnb_device *dev, F f) {
    try { f(); return 0; }
    catch (const std::exception &e) { (dev ? dev->error : global_error) = e.what(); }
    catch (...) { (dev ? dev->error : global_error) = "unknown failure"; }
    return -1;
}
template <class F> int on(mnb_segment *s, F f) {
    return guard(s ? s->dev : nullptr, [&] {
        need(s, "no segment");
        cu(cudaSetDevice(s->dev->index), "device");
        f();
    });
}
void text(char *to, size_t size, const std::string &s) { std::snprintf(to, size, "%s", s.c_str()); }
}

namespace {
// Tests the FP4 instruction before anything uses it and sets d.swap. Returns the result as a line of text.
std::string test_fp4(mnb_device &d) {
    uint64_t counter = 0;
    const memory result(6 * 8, counter);
    unsigned long long bad[6];
    cu(cudaMemsetAsync(result.as(), 0, 6 * 8, d.stream), "fp4 test");
    const unsigned grid = (127 * 127 * 2 + 7) / 8; // pairs of scales, each with two halves of the codes
    auto *to = result.as<unsigned long long>();
    if (d.decoded) fp4_table_kernel<true><<<grid, 256, 0, d.stream>>>(to, 1);
    else fp4_table_kernel<false><<<grid, 256, 0, d.stream>>>(to, 1);
    cu(cudaGetLastError(), "fp4 test");
    cu(cudaMemcpyAsync(bad, to, sizeof(bad), cudaMemcpyDeviceToHost, d.stream), "fp4 test");
    cu(cudaStreamSynchronize(d.stream), "fp4 test");
    cudaDeviceProp card;
    cu(cudaGetDeviceProperties(&card, d.index), "device properties");
    if (!bad[5]) throw std::runtime_error(card.major == 12 && card.minor == 0 ? "this library has no FP4 code: build it for sm_120a, not sm_120" :
        "path \"" + d.name + "\" needs a card with FP4 matrix units (GeForce RTX 50, sm_120): use matrix, dot or baseline here");
    need(bad[4], "the FP4 test did not run");
    d.swap = bad[0] == 0 && bad[2] == 0 ? 0 : 1;
    const std::string what = std::to_string(bad[4]) + " products";
    if (bad[d.swap] || bad[2 + d.swap]) throw std::runtime_error("the FP4 instruction does not compute as documented: of " + what + ", " +
        std::to_string(bad[0]) + " wrong and " + std::to_string(bad[2]) + " wrong sums; with the scale rows exchanged " + std::to_string(bad[1]) + " and " + std::to_string(bad[3]));
    return "FP4 test: " + what + " of every pair of codes and scales exact, sums within 1e-6, scale rows " + (d.swap ? "exchanged" : "in order") + (d.decoded ? ", EMULATED, for checking only" : "");
}
}

extern "C" {
MNB_EXPORT uint32_t mnb_abi_version(void) { return MNB_ABI_VERSION; }
MNB_EXPORT const char *mnb_backend_name(void) { return "cuda"; }
MNB_EXPORT int mnb_device_count(void) {
    try { return int(usable_devices().size()); } catch (...) { return 0; }
}
MNB_EXPORT int mnb_device_query(int index, mnb_device_info *info) {
    return guard(nullptr, [&] {
        need(info && info->struct_size >= sizeof(*info), "invalid device query");
        const auto list = usable_devices();
        need(index >= 0 && size_t(index) < list.size(), "no such device");
        cudaDeviceProp p;
        cu(cudaGetDeviceProperties(&p, list[index]), "device properties");
        mnb_device_info i{};
        i.struct_size = info->struct_size;
        const int cc = p.major * 10 + p.minor;
        // NVIDIA's CUDA Programming Guide, "Input Data Types Supported by Tensor Core Acceleration", and PTX ISA.
        i.flags = MNB_HAS_LOGIT_ROUTER_V1 | MNB_HAS_FP16 | MNB_HAS_DOT_I8 | MNB_HAS_MATRIX_I8 | MNB_HAS_MATRIX_BF16 | MNB_HAS_MATRIX_FP16 | MNB_HAS_ATOMIC_I64 | MNB_HAS_FP64;
        if (cc >= 90) i.flags |= MNB_HAS_BF16;
        if (cc >= 89) i.flags |= MNB_HAS_MATRIX_FP8;
        if (cc >= 100) i.flags |= MNB_HAS_MATRIX_FP4;
        int timeout = 0, integrated = 0;
        cu(cudaDeviceGetAttribute(&timeout, cudaDevAttrKernelExecTimeout, list[index]), "device");
        cu(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, list[index]), "device");
        if (timeout) i.flags |= MNB_IS_DISPLAY;
        if (integrated) i.flags |= MNB_IS_INTEGRATED;
        i.memory_total = p.totalGlobalMem;
        size_t free = 0, total = 0;
        if (cudaSetDevice(list[index]) == cudaSuccess && cudaMemGetInfo(&free, &total) == cudaSuccess) i.memory_free = free;
        i.subgroup_sizes = 1u << 5;
        i.matrix_rows = 16; i.matrix_cols = 8; i.matrix_depth = 32;
        text(i.name, sizeof(i.name), p.name);
        text(i.arch, sizeof(i.arch), "sm_" + std::to_string(cc));
        int driver = 0;
        if (cudaDriverGetVersion(&driver) == cudaSuccess) text(i.driver, sizeof(i.driver), "CUDA " + std::to_string(driver / 1000) + "." + std::to_string(driver / 10 % 100));
        text(i.paths, sizeof(i.paths), cc == 120 ? "matrix,dot,baseline,fp4" : "matrix,dot,baseline");
        *info = i;
    });
}
MNB_EXPORT int mnb_device_location(int index, char *out, size_t size) {
    return guard(nullptr, [&] {
        const auto list = usable_devices();
        need(index >= 0 && size_t(index) < list.size(), "no such device");
        char id[32] = "";
        cu(cudaDeviceGetPCIBusId(id, sizeof(id), list[index]), "device location");
        unsigned domain = 0, bus = 0, device = 0, function = 0;
        need(std::sscanf(id, "%x:%x:%x.%x", &domain, &bus, &device, &function) == 4, "unexpected device location");
        need(out && size >= 13, "buffer too small for a device location");
        need(domain <= 0xffff, "device location outside dddd:bb:dd.f");
        std::snprintf(out, size, "%04x:%02x:%02x.%x", domain, bus, device, function);
    });
}
MNB_EXPORT int mnb_open(const mnb_open_options *o, mnb_device **device) {
    return guard(nullptr, [&] {
        need(o && device && o->struct_size >= sizeof(*o), "invalid open options");
        *device = nullptr;
        const auto list = usable_devices();
        need(o->index >= 0 && size_t(o->index) < list.size(), "no such device");
        need(!o->options || !*o->options, "the CUDA backend has no options");
        auto d = std::make_unique<mnb_device>();
        d->index = list[o->index];
        if (o->path && *o->path) {
            d->name = o->path;
            int path = -1;
            for (int i = 0; i < 3; i++) if (d->name == path_names[i]) path = i;
            if (d->name == FP4 || d->name == FP4_DECODED) {
                path = MATRIX;
                d->fp4 = true; d->decoded = d->name == FP4_DECODED;
            }
            need(path >= 0, "unknown path: use matrix, dot, baseline, or fp4 on a Blackwell card");
            d->path = path;
        }
        int timeout = 0;
        cu(cudaDeviceGetAttribute(&timeout, cudaDevAttrKernelExecTimeout, d->index), "device");
        d->display = timeout != 0;
        cu(cudaSetDevice(d->index), "device");
        cu(cudaStreamCreateWithFlags(&d->stream, cudaStreamNonBlocking), "stream");
        if (d->fp4) try { d->error = test_fp4(*d); } catch (...) { cudaStreamDestroy(d->stream); throw; }
        *device = d.release();
    });
}
MNB_EXPORT void mnb_close(mnb_device *device) {
    if (!device) return;
    cudaSetDevice(device->index);
    cudaStreamDestroy(device->stream);
    delete device;
}
MNB_EXPORT const char *mnb_path(mnb_device *device) { return device ? device->name.c_str() : ""; }
MNB_EXPORT const char *mnb_last_error(mnb_device *device) { return (device ? device->error : global_error).c_str(); }

MNB_EXPORT int mnb_rows_v1(mnb_device *dev, const mnb_segment_desc *desc, mnb_rows *rows) {
    return guard(dev, [&] {
        need(dev && desc && rows && rows->struct_size >= sizeof(*rows), "invalid row query");
        rows->max_rows = MNB_MAX_PROMPT_ROWS;
        rows->best_rows = 0;
        rows->flags = MNB_ROWS_EXACT;
    });
}
MNB_EXPORT int mnb_segment_create(mnb_device *dev, const mnb_segment_desc *desc, mnb_segment **segment) {
    return guard(dev, [&] {
        need(dev && segment, "invalid segment");
        *segment = nullptr;
        mnb::check_desc(desc, MNB_MAX_PROMPT_ROWS);
        cu(cudaSetDevice(dev->index), "device");
        auto s = std::make_unique<mnb_segment>();
        s->dev = dev;
        s->create(*desc);
        *segment = s.release();
    });
}
MNB_EXPORT int mnb_segment_tensor(mnb_segment *s, const mnb_tensor *t) {
    return on(s, [&] { need(!s->ready, "segment already finished"); need(t, "invalid tensor"); s->load(*t); });
}
MNB_EXPORT int mnb_segment_finish(mnb_segment *s) { return on(s, [&] { s->finish(); }); }
MNB_EXPORT void mnb_segment_destroy(mnb_segment *s) {
    if (!s) return;
    cudaSetDevice(s->dev->index);
    delete s;
}
MNB_EXPORT int mnb_segment_reset(mnb_segment *s) { return on(s, [&] { s->clear(0); }); }
MNB_EXPORT int mnb_segment_seek(mnb_segment *s, uint32_t pos) {
    return on(s, [&] { need(pos <= s->d.capacity, "invalid seek"); s->clear(pos); });
}
MNB_EXPORT int mnb_segment_rollback(mnb_segment *s, uint32_t pos) {
    return on(s, [&] {
        need(s->ready && !s->failed, "segment must be reset");
        need(pos <= s->end && s->end - pos <= s->d.max_rollback && pos >= s->floor, "rollback exceeds retained history");
        s->end = pos;
    });
}
MNB_EXPORT int mnb_segment_decode(mnb_segment *s, uint32_t pos, uint32_t rows, const float *in, float *out) {
    return on(s, [&] { s->step(pos, rows, in, out); });
}
MNB_EXPORT int mnb_segment_warm(mnb_segment *s) { return on(s, [&] { s->warm(); }); }
MNB_EXPORT int mnb_segment_memory(mnb_segment *s, mnb_memory *m) {
    return on(s, [&] {
        need(m && m->struct_size >= sizeof(*m), "invalid memory query");
        m->weights = s->weights; m->state = s->state_bytes; m->scratch = s->scratch; m->host = s->host;
    });
}
MNB_EXPORT int mnb_segment_check(mnb_segment *s, const mnb_check_args *a) {
    return on(s, [&] { need(a, "invalid check"); s->check(*a); });
}
}

MNB_EXPERT_OBSERVER_EXPORT()

#include "expert-pool.inc"
