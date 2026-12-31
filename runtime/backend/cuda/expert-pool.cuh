// Host-mediated CUDA expert pools. Device kernels consume only local device
// pointers. Each library owns its stream, device allocations and pinned memory.
#pragma once
#include "linear.cuh"
#ifdef MNB_CUDA_CHECK_WARPS
#undef MNB_WARP_FILE
#define MNB_WARP_FILE 3
#endif
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace mnc {
inline bool expert_projection(const char *name) {
    return !std::strcmp(name, "ffn_up_exps.weight") || !std::strcmp(name, "ffn_down_exps.weight");
}

inline bool pool_geometry(uint32_t latent, uint32_t width) {
    return (latent == 768 && width == 4096) || (latent == 1536 && width == 7168);
}

constexpr uint32_t pool_rows = 16, pool_jobs = 10 * pool_rows;

struct pool_marks {
    cudaEvent_t at[4]{};
    pool_marks() = default;
    pool_marks(const pool_marks &) = delete;
    ~pool_marks() { for (auto e : at) if (e) cudaEventDestroy(e); }
    void enable() {
        const char *times = std::getenv("MOENET_EXPERT_TIMES");
        if (times && *times) for (auto &e : at)
            if (cudaEventCreate(&e) != cudaSuccess) throw std::runtime_error("CUDA expert timer");
    }
    void record(int i, cudaStream_t stream) {
        if (at[i] && cudaEventRecord(at[i], stream) != cudaSuccess) throw std::runtime_error("CUDA expert timing record");
    }
    double interval(int i) const {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, at[i], at[i + 1]) != cudaSuccess) throw std::runtime_error("CUDA expert timing query");
        return ms;
    }
};

// Run after the usual group_kernel with one block of 256 threads. Preserve
// the original row indices even when a group belongs entirely to a helper.
__global__ void local_groups_kernel(expert_group *groups, int *count, const int32_t *slots) {
    __shared__ int lengths[8];
    const int i = threadIdx.x, warp = i / 32, lane = i % 32;
    expert_group g{};
    const bool valid = i < *count;
    if (valid) {
        g = groups[i];
        g.expert = slots[g.expert];
    }
    const bool local = valid && g.expert >= 0;
    const unsigned votes = __ballot_sync(0xffffffffu, local);
    if (!lane) lengths[warp] = __popc(votes);
    __syncthreads(); // finish all input reads before compacting in place
    int pos = __popc(votes & ((1u << lane) - 1));
    for (int w = 0; w < warp; ++w) pos += lengths[w];
    if (local) groups[pos] = g;
    if (i == 255) *count = pos + int(local);
}

// The original batch still owns the routing probabilities, normalization
// and reduction order. Only the selected intermediate products cross PCIe.
__global__ void scatter_products_kernel(const int32_t *numbers, const float *products, float *part, int width) {
    const int index = blockIdx.x, target = numbers[index];
    for (int k = threadIdx.x; k < width; k += blockDim.x)
        part[target * width + k] = products[index * width + k];
}
} // namespace mnc
