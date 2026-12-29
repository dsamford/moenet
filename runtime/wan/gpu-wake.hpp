#pragma once
// A short load that keeps this GPU's clocks up while the worker waits for its
// next frame. It has its own backend instance, context and buffer. It never
// touches the model, the KV cache or a scheduler, and ends once stdin has data.
#ifndef _WIN32
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <poll.h>
#include <stdexcept>
#include <string_view>

namespace moenet_native {
constexpr uint32_t wake_tag=0x314b4157; // WAK1
constexpr int wake_limit_ms=60;

class GpuWake {
    struct BackendFree {void operator()(ggml_backend_t b) const {ggml_backend_free(b);}};
    struct ContextFree {void operator()(ggml_context *c) const {ggml_free(c);}};
    struct BufferFree {void operator()(ggml_backend_buffer_t b) const {ggml_backend_buffer_free(b);}};
    std::unique_ptr<ggml_backend,BackendFree> backend;
    std::unique_ptr<ggml_context,ContextFree> ctx;
    std::unique_ptr<ggml_backend_buffer,BufferFree> buffer;
    ggml_cgraph *graph=nullptr;
    bool timing=false;

    void dispatch() {
        if(ggml_backend_graph_compute(backend.get(),graph)!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("GPU wake load failed");
    }
public:
    static bool requested() {
        const char *value=std::getenv("MOENET_GPU_WAKE");
        return value && std::string_view(value)=="1";
    }
    // Allocate and compile before the worker reports ready.
    void open(const char *device) {
        constexpr int elements=16*1024*1024,repeats=4; // 64 MiB, about 1 ms on an R9700
        timing=std::getenv("MOENET_GPU_TIMING")!=nullptr;
        auto dev=ggml_backend_dev_by_name(device);
        backend.reset(dev?ggml_backend_dev_init(dev,nullptr):nullptr);
        if(!backend) throw std::runtime_error("GPU wake device unavailable");
        ctx.reset(ggml_init({ggml_tensor_overhead()*(repeats+1)+ggml_graph_overhead(),nullptr,true}));
        if(!ctx) throw std::runtime_error("GPU wake context failed");
        auto *x=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,elements);
        for(int i=0;i<repeats;i++) x=ggml_sqr_inplace(ctx.get(),x);
        graph=ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph,x);
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(),backend.get()));
        if(!buffer) throw std::runtime_error("GPU wake buffer failed");
        ggml_backend_buffer_clear(buffer.get(),0);
        dispatch();
        // A buffered stream could hide a frame from poll().
        if(std::setvbuf(stdin,nullptr,_IONBF,0)) throw std::runtime_error("GPU wake input failed");
    }
    explicit operator bool() const {return graph!=nullptr;}
    void run(uint32_t sequence,int ms) {
        using clock=std::chrono::steady_clock;
        const auto start=clock::now(),end=start+std::chrono::milliseconds(ms);
        pollfd input{0,POLLIN,0};
        int count=0;
        while(clock::now()<end && ::poll(&input,1,0)==0) {
            dispatch();
            ++count;
        }
        if(timing) std::fprintf(stderr,"MOENET_GPU_WAKE %u %d %.3f\n",sequence,count,
            std::chrono::duration<double,std::milli>(clock::now()-start).count());
    }
};
}
#endif
