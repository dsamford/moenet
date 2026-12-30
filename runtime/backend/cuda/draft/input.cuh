// Nano block 40 entry. Token p pairs with the carry from position p-1.
// The caller supplies target-confirmed carries on commit and speculative
// carries to predict. This component cannot mutate either KV history.
#pragma once
#include "head.cuh"

namespace mnc::draft {
namespace detail {
// One CTA per token and source. The token embedding and hidden state have
// independent normalization denominators and affine weights. The input to
// nextn.eh_proj is contiguous [E | H] per row.
template<class Token>
__global__ void pair_norm(const Token *tokens, const float *carry, const uint8_t *embedding,
                          const float *enorm, const float *hnorm, float eps, float *paired) {
    const int row = blockIdx.x / 2, source = blockIdx.x & 1, lane = threadIdx.x;
    int id;
    if constexpr (std::is_same_v<Token, Choice>) id = tokens[row].token;
    else id = tokens[row];
    const bool valid = id >= 0 && id < vocabulary;
    float values[hidden_width / threads];
    float sum = 0;
    for (int i = 0; i < hidden_width / threads; ++i) {
        const int k = lane + i * threads;
        float value;
        if (source) value = carry[row * hidden_width + k];
        else if (!valid) value = CUDART_NAN_F;
        else {
            const uint8_t *b = embedding + (id * groups + k / 32) * 34;
            value = half_bits(b[0] | (b[1] << 8)) * float(int8_t(b[2+(k & 31)]));
        }
        values[i] = value;
        sum = __fmaf_rn(value, value, sum);
    }
    __shared__ float partial[threads / 32];
    sum = warp_sum(sum);
    if ((lane & 31) == 0) partial[lane / 32] = sum;
    __syncthreads();
    sum = 0;
    for (int i = 0; i < threads / 32; ++i) sum += partial[i];
    const float inv = 1.f / sqrtf(sum / float(hidden_width) + eps);
    for (int i = 0; i < hidden_width / threads; ++i) {
        const int k = lane + i * threads;
        paired[blockIdx.x * hidden_width + k] = (values[i] * inv) * (source ? hnorm[k] : enorm[k]);
    }
}
} // namespace detail

class InputProjection {
    const int capacity;
    const float epsilon;
    detail::Projection<2 * hidden_width, hidden_width> matrix;
    detail::Device<uint8_t> embedding;
    detail::Device<float> enorm, hnorm, pair;
    static float read_epsilon(const mnb::Gguf &g) {
        const float value = float(g.value("attention.layer_norm_rms_epsilon"));
        if (!(value > 0.f) || !std::isfinite(value)) throw std::runtime_error("invalid Nano RMS epsilon");
        return value;
    }
public:
    explicit InputProjection(const mnb::Gguf &g, int max_rows = 16)
        : capacity(detail::limit(max_rows)), epsilon(read_epsilon(g)),
          matrix(g, "blk.40.nextn.eh_proj.weight", capacity),
          embedding(size_t(vocabulary) * detail::groups * 34),
          enorm(hidden_width), hnorm(hidden_width), pair(capacity * 2 * hidden_width) {
        const auto &e = detail::tensor(g, "token_embd.weight", MNB_Q8_0, hidden_width, vocabulary);
        const auto &a = detail::tensor(g, "blk.40.nextn.enorm.weight", MNB_F32, hidden_width, 1);
        const auto &b = detail::tensor(g, "blk.40.nextn.hnorm.weight", MNB_F32, hidden_width, 1);
        detail::check(cudaMemcpy(embedding.p, e.data, e.bytes, cudaMemcpyHostToDevice), "upload MTP embeddings");
        detail::check(cudaMemcpy(enorm.p, a.data, a.bytes, cudaMemcpyHostToDevice), "upload MTP embedding norm");
        detail::check(cudaMemcpy(hnorm.p, b.data, b.bytes, cudaMemcpyHostToDevice), "upload MTP hidden norm");
        detail::check(cudaStreamSynchronize(nullptr), "finish MTP inputs");
    }
    const float *normalized() const { return pair.p; }
    const float *hidden() const { return matrix.output(); }
    // Invalid token IDs are never dereferenced and poison just their own
    // row. Check Choice::token at the final projection before committing.
    template<class Token>
    void project(const Token *device_tokens, const float *device_carry, int rows, cudaStream_t stream,
                 float *destination = nullptr) {
        static_assert(std::is_same_v<Token, Choice> || std::is_same_v<Token, int>);
        if (!device_tokens || !device_carry || rows < 1 || rows > capacity)
            throw std::runtime_error("invalid MTP input batch");
        detail::pair_norm<<<2 * rows, detail::threads, 0, stream>>>(
            device_tokens, device_carry, embedding.p, enorm.p, hnorm.p, epsilon, pair.p);
        detail::check(cudaGetLastError(), "MTP token and carry normalization");
        matrix.project(pair.p, rows, stream, destination);
    }
};
} // namespace mnc::draft
