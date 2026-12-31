// Output projection for normalized draft or target hidden states.
// Include from a single CUDA translation unit, alongside ../linear.cuh.
#pragma once
#include "../../host/gguf.hpp"
#include "../../../wan/segment-context.hpp"
#include <cmath>
#include <numeric>
#include <type_traits>
#include <math_constants.h>
// Windows SAL defines IN. linear.cuh uses it as a local constant.
#pragma push_macro("IN")
#undef IN
#include "../linear.cuh"
#pragma pop_macro("IN")

namespace mnc::draft {
constexpr int hidden_width = moenet_native::hidden_width, vocabulary = 262144;
inline std::string nextn(const char *name) {
    return "blk." + std::to_string(moenet_native::trunk_blocks) + ".nextn." + name;
}

// token == -1 is a hard error. Never feed such a token back to an embedding.
struct Choice { int token, gap; };
static_assert(sizeof(Choice) == 8);

namespace detail {
inline void check(cudaError_t e, const char *op) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(e));
}

template<typename T> struct Device {
    T *p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&p, n * sizeof(T)), "draft head allocation"); }
    ~Device() { cudaFree(p); }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
};

constexpr int groups = hidden_width / 32;
constexpr int threads = 256, chunks = 256;
static_assert(vocabulary % (threads * chunks) == 0 && groups % (threads / 32) == 0);
constexpr int max_input_rows = 256;
inline int limit(int rows, int maximum = 16) {
    if (rows < 1 || rows > maximum) throw std::runtime_error("invalid MTP row capacity");
    return rows;
}

inline const mnb::Gguf::Tensor &tensor(const mnb::Gguf &g, const char *name, uint32_t type, int k, int n) {
    const auto arch = g.strings.find("general.architecture");
    if (arch == g.strings.end() || arch->second != "nemochonk")
        throw std::runtime_error("expected NemoChonk GGUF");
    auto found = g.tensors.find(name);
    if (found == g.tensors.end()) throw std::runtime_error(std::string("missing MTP tensor ") + name);
    const auto &w = found->second;
    if (w.type != type || w.k != uint64_t(k) || w.n != uint64_t(n) || w.m != 1 ||
        w.bytes != mnb::row_bytes(type, k) * n || !w.data)
        throw std::runtime_error(std::string("unsupported MTP tensor ") + name);
    return w;
}

// Quantization normally suppresses NaNs in amax. Propagate the failure through
// the bad row's scale, so the reduction will reject it instead of proposing.
__global__ void encode(const float *x, int8_t *a, float *d) {
    const int i = blockIdx.x * threads + threadIdx.x;
    const float value = x[i];
    const bool bad = __any_sync(0xffffffffu, !isfinite(value));
    float scale;
    a[i] = static_cast<int8_t>(quantize32(bad ? 0.f : value, scale));
    if ((i & 31) == 0) d[i / 32] = bad ? CUDART_NAN_F : scale;
}

// The second score includes ties. On equal top scores the lowest token
// wins, matching Mtp::predict's increasing-order scan of the vocabulary.
struct Pair { float top, second; int id; };
__device__ inline Pair merge(Pair a, Pair b) {
    if (a.id < 0 || b.id < 0) return {0.f, 0.f, -1};
    if (b.top > a.top || (b.top == a.top && b.id < a.id))
        return {b.top, fmaxf(b.second, a.top), b.id};
    return {a.top, fmaxf(a.second, b.top), a.id};
}
__device__ inline Pair warp_pair(Pair a) {
    // XOR visits disjoint sets at every stage.
    for (int i = 1; i < 32; i <<= 1) {
        const Pair peer{__shfl_xor_sync(0xffffffffu, a.top, i),
                        __shfl_xor_sync(0xffffffffu, a.second, i),
                        __shfl_xor_sync(0xffffffffu, a.id, i)};
        a = merge(a, peer);
    }
    return a;
}
__device__ inline Pair block_pair(Pair a) {
    __shared__ Pair shared[threads / 32];
    const int i = threadIdx.x;
    a = warp_pair(a);
    if ((i & 31) == 0) shared[i / 32] = a;
    __syncthreads();
    if (i < 32) {
        a = i < threads / 32 ? shared[i] : Pair{-CUDART_INF_F, -CUDART_INF_F, vocabulary};
        a = warp_pair(a);
    }
    return a; // consumed by thread zero
}
__global__ void partial(const float *logits, Pair *out) {
    const int row = blockIdx.y;
    Pair a{-CUDART_INF_F, -CUDART_INF_F, vocabulary};
    for (int i = blockIdx.x * threads + threadIdx.x; i < vocabulary; i += threads * chunks) {
        const float x = logits[row * vocabulary + i];
        a = merge(a, {x, -CUDART_INF_F, isfinite(x) ? i : -1});
    }
    a = block_pair(a);
    if (threadIdx.x == 0) out[row * chunks + blockIdx.x] = a;
}
__global__ void finish(const Pair *in, Choice *out) {
    static_assert(threads == chunks);
    const Pair a = block_pair(in[blockIdx.x * chunks + threadIdx.x]);
    if (threadIdx.x == 0) {
        // Subtract in FP32, scale in FP64, round half away from zero.
        const int gap = int(llround(1000.0 * fminf(100.f, a.top - a.second)));
        out[blockIdx.x] = {a.id, gap};
    }
}
} // namespace detail

// Preallocate once. No default-stream work, host readback, allocator calls or
// synchronization in select/project. The caller owns stream ordering and must
// finish consuming all results before reusing this workspace on another stream.
class Selector {
    int capacity;
    detail::Device<detail::Pair> scratch;
    detail::Device<Choice> result;
protected:
    void validate(const float *p, int rows) const {
        if (!p || rows < 1 || rows > capacity) throw std::runtime_error("invalid Nano projection batch");
    }
public:
    explicit Selector(int max_rows = 16)
        : capacity(detail::limit(max_rows)), scratch(capacity * detail::chunks), result(capacity) {}
    const Choice *choices() const { return result.p; }
    void select(const float *device_logits, int rows, cudaStream_t stream, Choice *destination = nullptr) {
        validate(device_logits, rows);
        detail::partial<<<dim3(detail::chunks, rows), detail::threads, 0, stream>>>(device_logits, scratch.p);
        detail::check(cudaGetLastError(), "Nano partial top two");
        detail::finish<<<rows, detail::threads, 0, stream>>>(scratch.p, destination ? destination : result.p);
        detail::check(cudaGetLastError(), "Nano top two");
    }
};

namespace detail {
// The two fixed Q8_0 projections of MTP. Same INT8 matrix products
// as the native workers. Weights are packed during construction only.
template<int K, int N, int MaxRows = 16> class Projection {
    static constexpr size_t elements = size_t(N) * K;
    const int capacity;
    detail::Device<uint8_t> codes, scales;
    detail::Device<int8_t> inputs;
    detail::Device<float> factors, scores;
    Projection(const mnb::Gguf::Tensor &w, int rows)
        : capacity(limit(rows, MaxRows)), codes(elements), scales(elements / 16),
          inputs(capacity * K), factors(capacity * (K / 32)), scores(capacity * N) {
        // Flash's 5632 output rows do not divide evenly into 1024-row
        // transfers. Preserve Nano's step and never read a partial tile.
        constexpr int step = std::gcd(N, 2048 * hidden_width / K), blocks = K / 32;
        static_assert(step % TILE_ROWS == 0 && K % threads == 0 && step * blocks % 256 == 0);
        constexpr size_t bytes = step * blocks * 34;
        detail::Device<uint8_t> stage(bytes);
        for (int first = 0; first < N; first += step) {
            detail::check(cudaMemcpy(stage.p, w.data + size_t(first) * blocks * 34,
                                     bytes, cudaMemcpyHostToDevice), "upload Q8 projection");
            repack_kernel<Q8><<<(step * blocks) / 256, 256>>>(stage.p, codes.p, scales.p,
                                                              first, step, blocks, N);
            detail::check(cudaGetLastError(), "pack Q8 projection");
        }
        detail::check(cudaStreamSynchronize(nullptr), "finish Q8 projection");
    }
public:
    Projection(const mnb::Gguf &g, const char *name, int rows)
        : Projection(tensor(g, name, MNB_Q8_0, K, N), rows) {}
    float *output() const { return scores.p; }
    void project(const float *device_normalized, int rows, cudaStream_t stream, float *destination = nullptr) {
        if (!device_normalized || rows < 1 || rows > capacity) throw std::runtime_error("invalid Nano projection batch");
        detail::encode<<<rows * K / detail::threads, detail::threads, 0, stream>>>(
            device_normalized, inputs.p, factors.p);
        detail::check(cudaGetLastError(), "encode Nano inputs");
        lin_args a{};
        a.pieces = 1;
        a.rows = rows;
        a.tiles = N / TILE_ROWS;
        a.map = MAP_DENSE;
        piece &p = a.p[0];
        p.w = codes.p; p.s = scales.p; p.a = inputs.p; p.d = factors.p;
        p.y = destination ? destination : scores.p; p.k = K; p.n = p.ld = N;
        if (rows <= 8) coded_kernel<Q8, MATRIX, 8><<<a.tiles, TILE_WARPS * 32, 0, stream>>>(a);
        // One grid covers every dense token group. find_tokens uses a.tiles
        // as the per-group stride and masks the last group's unused rows.
        else coded_kernel<Q8, MATRIX, 16><<<a.tiles * ((rows + 15) / 16), TILE_WARPS * 32, 0, stream>>>(a);
        detail::check(cudaGetLastError(), "Nano Q8 projection");
    }
};
} // namespace detail

class Head : public Selector {
    detail::Projection<hidden_width, vocabulary> matrix;
public:
    explicit Head(const mnb::Gguf &g, int max_rows = 16)
        : Selector(max_rows), matrix(g, "output.weight", max_rows) {}
    float *logits() const { return matrix.output(); }
    void project(const float *device_normalized, int rows, cudaStream_t stream, Choice *destination = nullptr) {
        matrix.project(device_normalized, rows, stream);
        select(logits(), rows, stream, destination);
    }
};
} // namespace mnc::draft
