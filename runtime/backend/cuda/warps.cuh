// Only in a build with MNB_CUDA_CHECK_WARPS, for testers of old cards.
//
// Up to Volta's predecessors (compute capability 6.x) a warp shuffle is defined only if all threads in its mask execute it
// together. Later cards make the threads wait for each other, so a mistake there gives wrong numbers on an old card and none
// on a new one. This build looks at the active threads right before every shuffle of the real kernels. A shuffle
// without its whole warp is counted under its line, and the operation then fails.
#pragma once
#include <cuda_runtime.h>
#include <string>

namespace mnc {
constexpr int WARP_LINES = 1000, WARP_FILES = 4;             // linear.cuh, ops.cuh, fp4.cuh, expert-pool.cuh
__device__ unsigned warp_seen[WARP_FILES * WARP_LINES], warp_broken[WARP_FILES * WARP_LINES];
__device__ __forceinline__ void warp_check(int at) {
    const unsigned active = __activemask();
    if (active != 0xffffffffu) atomicAdd(&warp_broken[at], 1u);
    else if ((threadIdx.x & 31) == 0) warp_seen[at] = 1;
}
// Shows that the check itself works: half of each warp shuffles alone.
__global__ void warp_mistake(int *out) {
    const int lane = threadIdx.x & 31;
    if (lane & 1) {
        warp_check(1);
        out[lane] = __shfl_xor_sync(0xaaaaaaaau, lane * 3, 2);
    }
}
// Reads the counters and clears them. Empty if all shuffles since the last call had their whole warps.
inline std::string warp_report(bool seen, cudaStream_t q) {
    static unsigned lines[WARP_FILES * WARP_LINES];
    static const char *const files[] = {"linear.cuh", "ops.cuh", "fp4.cuh", "expert-pool.cuh"};
    std::string list;
    cudaStreamSynchronize(q);
    if (seen ? cudaMemcpyFromSymbol(lines, warp_seen, sizeof(lines)) : cudaMemcpyFromSymbol(lines, warp_broken, sizeof(lines))) return "cannot read the warp check";
    for (int i = 0; i < WARP_FILES * WARP_LINES; i++) if (lines[i])
        list += (list.empty() ? "" : ", ") + std::string(files[i / WARP_LINES]) + ":" + std::to_string(i % WARP_LINES) + (seen ? "" : " (" + std::to_string(lines[i]) + ")");
    for (unsigned &n : lines) n = 0;
    if (!seen) cudaMemcpyToSymbol(warp_broken, lines, sizeof(lines));
    return list;
}
} // namespace mnc
// A macro is not expanded again inside its own text, so these call the real functions.
#define __shfl_xor_sync(mask, v, lane) (::mnc::warp_check(MNB_WARP_FILE * ::mnc::WARP_LINES + __LINE__), __shfl_xor_sync(mask, v, lane))
#define __shfl_sync(mask, v, lane) (::mnc::warp_check(MNB_WARP_FILE * ::mnc::WARP_LINES + __LINE__), __shfl_sync(mask, v, lane))
#define __ballot_sync(mask, v) (::mnc::warp_check(MNB_WARP_FILE * ::mnc::WARP_LINES + __LINE__), __ballot_sync(mask, v))
