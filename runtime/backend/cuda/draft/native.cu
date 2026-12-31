// Two MTP nodes in ggml-cuda's own stream. The target model never uses
// these nodes. The decoder process owns exactly one MTP context.
#include "input.cuh"
#include <cstdio>
#include <memory>

namespace {
using namespace mnc::draft;
using mnc::draft::detail::check;
struct Draft {
    int device;
    InputProjection input;
    Head head;
    detail::Device<unsigned> counts{2};
    Choice *host = nullptr;
    Draft(int id, const mnb::Gguf &g, int max_rows) : device(id), input(g,max_rows), head(g,1) {
        check(cudaMallocHost(&host,sizeof(Choice)), "allocate MTP decision");
        *host = {-1,-1};
    }
    ~Draft() { cudaFreeHost(host); }
};
// Explicit close before the CUDA backend is unloaded. Never call CUDA from
// a DLL static destructor. The only graph using these buffers is serial.
Draft *draft = nullptr;
__global__ void record(unsigned *counter, int n) { *counter += unsigned(n); }
}

// GGML's support predicates and the projection kernels must agree even if
// a launcher accidentally mixes models or coordinator directories.
int moenet_draft_width() noexcept { return mnc::draft::hidden_width; }
#ifdef MOENET_FLASH
extern "C" __declspec(dllexport) int moenet_flash_draft_width() noexcept { return moenet_draft_width(); }
#endif

extern "C" __declspec(dllexport) bool moenet_draft_open_v2(int device, const char *path, int max_rows) noexcept {
    try {
        if (draft || device < 0 || !path || max_rows < 1 || max_rows > detail::max_input_rows) return false;
        check(cudaSetDevice(device), "bind MTP CUDA device");
        mnb::Gguf g(path);
        draft = new Draft(device,g,max_rows);
        return true;
    } catch (const std::exception &error) {
        std::fprintf(stderr,"CUDA MTP setup: %s\n",error.what());
        return false;
    }
}

// Keep the original two-argument ABI and its narrow scratch allocation.
extern "C" __declspec(dllexport) bool moenet_draft_open(int device, const char *path) noexcept {
    return moenet_draft_open_v2(device,path,16);
}

extern "C" __declspec(dllexport) void moenet_draft_close() noexcept {
    if (!draft) return;
    cudaSetDevice(draft->device);
    cudaDeviceSynchronize();
    delete draft;
    draft = nullptr;
}

// Called only at request boundaries, after draining the previous context.
extern "C" __declspec(dllexport) bool moenet_draft_counts(unsigned *out) noexcept {
    if (!draft || cudaSetDevice(draft->device)!=cudaSuccess) return false;
    if (out) return cudaMemcpy(out,draft->counts.p,2*sizeof(unsigned),cudaMemcpyDeviceToHost)==cudaSuccess;
    *draft->host = {-1,-1};
    const unsigned zero[2]{};
    return cudaMemcpy(draft->counts.p,zero,sizeof(zero),cudaMemcpyHostToDevice)==cudaSuccess;
}

// The decoder has synchronized the draft context. Invalidate on consumption
// so a graph that did not produce a choice cannot reuse the last prediction.
extern "C" __declspec(dllexport) bool moenet_draft_take(int *token, int *gap) noexcept {
    if (!draft || !token || !gap) return false;
    const Choice value = *draft->host;
    *draft->host = {-1,-1};
    if (value.token < 0 || value.token >= vocabulary || value.gap < 0 || value.gap > 100000) return false;
    *token = value.token;
    *gap = value.gap;
    return true;
}

// Stable scratch and pinned host addresses also work on CUDA graph replay.
// Count rows on-device, since a captured graph can run many times per launch
// callback. Only the chosen token and integer score margin leave the head.
void moenet_draft_project(int device, cudaStream_t stream, const int *tokens, const float *state,
                          void *dst, int rows) {
    if (!draft || device!=draft->device || !state || !dst)
        throw std::runtime_error("missing or mismatched native draft context");
    if (tokens) {
        draft->input.project(tokens,state,rows,stream,static_cast<float *>(dst));
        record<<<1,1,0,stream>>>(draft->counts.p,rows);
    } else {
        if (rows!=1) throw std::runtime_error("expected one draft decision");
        draft->head.project(state,1,stream,static_cast<Choice *>(dst));
        check(cudaMemcpyAsync(draft->host,dst,sizeof(Choice),cudaMemcpyDeviceToHost,stream),"read MTP decision");
        record<<<1,1,0,stream>>>(draft->counts.p+1,1);
    }
    check(cudaGetLastError(),"record MTP rows");
}
