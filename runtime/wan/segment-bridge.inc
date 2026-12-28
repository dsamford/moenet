// One Nano session per process, one synchronous batch in flight.
#include "segment-context.hpp"
#include "llama-ext.h"

extern "C" __declspec(dllexport) size_t moenet_cache_bytes(const llama_context *ctx) {
    size_t bytes=0;
    for(const auto &item: llama_get_memory_breakdown(ctx)) bytes+=item.second.context;
    return bytes;
}
namespace {
int worker_first=-1,worker_last=-1;
bool coordinator=false,chain=false;
int position=0,batch_rows=0,segment_capacity=0;
float *source_rows=nullptr,*result_rows=nullptr;
int feeds=0,captures=0;
int span_end(int first) {
    switch(first) {
        // In a chain the first worker also owns the dense block between
        // the first two routed spans. Its seven routed IDs stay unchanged.
        case 3: return chain?11:10;
        case 12: return 19;
        case 20: return 28;
        case 29: return 37;
        default: return -1;
    }
}
size_t stream_bytes(ggml_tensor *t) {
    if(!ggml_is_contiguous(t)||t->type!=GGML_TYPE_F32||t->ne[0]!=3||t->ne[1]!=3072*batch_rows||
       ggml_nbytes(t)!=size_t(36864)*batch_rows||!t->data) fail("invalid Nano residual streams");
    return ggml_nbytes(t);
}
void feed_streams(ggml_tensor *dst,int ith,int,void *) {
    if(ith) return;
    if(!source_rows||feeds++) fail("invalid segment entry");
    std::memcpy(dst->data,source_rows,stream_bytes(dst));
}
void capture_streams(ggml_tensor *dst,int ith,int,void *) {
    if(ith) return;
    if(!result_rows||captures++||feeds!=1) fail("invalid segment exit");
    std::memcpy(result_rows,dst->src[0]->data,stream_bytes(dst->src[0]));
    static_cast<float *>(dst->data)[0]=0.f;
}
void span_forward(ggml_tensor *dst,int ith,int,void *tag) {
    if(ith) return;
    static Link link;
    std::lock_guard<std::mutex> lock(link.mutex);
    const auto first=uint32_t(reinterpret_cast<uintptr_t>(tag));
    const auto n=stream_bytes(dst);
    if(n!=stream_bytes(dst->src[0]) || span_end(first)<0 || (chain&&first!=3) || batch_rows<1)
        fail("invalid segment");
    // Piggyback the retained position in MSG1 or MSG2 on the next request.
    uint32_t h[]={moenet_native::magic(position),++link.seq,first,
                  moenet_native::encode_window(position,batch_rows)};
    link.transfer(h,sizeof(h),true);
    link.transfer(dst->src[0]->data,int(n),true);
    uint32_t reply[4];
    link.transfer(reply,sizeof(reply),false);
    if(std::memcmp(h,reply,sizeof(h))) fail("unmatched segment reply");
    link.transfer(dst->data,int(n),false);
    const auto *ys=static_cast<const float *>(dst->data);
    for(size_t i=0;i<n/4;i++) if(!std::isfinite(ys[i])) fail("invalid segment result");
}
} // namespace

// Require both native patches at link time. An older, partially patched
// loader or scheduler cannot advertise a guard through this bridge alone.
int moenet_model_guard_version();
int moenet_context_guard_version();
extern "C" __declspec(dllexport) int moenet_gpu_guard_version() {
    return moenet_model_guard_version()==1 && moenet_context_guard_version()==1 ? 1 : 0;
}

bool moenet_is_transport(const ggml_tensor *node) {
    if(node->op!=GGML_OP_CUSTOM) return false;
    // b13735 stores the custom function pointer first in op_params.
    ggml_custom_op_t callback=nullptr;
    static_assert(sizeof(callback)<=sizeof(node->op_params), "invalid custom callback layout");
    std::memcpy(&callback,node->op_params,sizeof(callback));
    return callback==feed_streams || callback==capture_streams || callback==span_forward;
}

extern "C" __declspec(dllexport) void moenet_segments(int first) {
    segment_capacity=moenet_native::context_size();
    const auto enabled=[](const char *name) {
        const char *value=std::getenv(name);
        return value&&std::strcmp(value,"1")==0;
    };
    chain=enabled("MOENET_COMPACT")&&enabled("MOENET_CHAIN");
    if(first==0) coordinator=true;
    else {
        worker_last=span_end(first);
        if(worker_last<0) fail("unrecognized segment");
        worker_first=first;
    }
}
extern "C" __declspec(dllexport) void moenet_batch(int pos,int rows,float *input,float *output) {
    if(!moenet_native::valid_window(pos,rows,segment_capacity)) fail("invalid segment position");
    position=pos;
    batch_rows=rows;
    source_rows=input;
    result_rows=output;
    feeds=captures=0;
}
extern "C" __declspec(dllexport) bool moenet_captured() {
    source_rows=result_rows=nullptr;
    return feeds==1&&captures==1;
}
bool moenet_worker() { return worker_first>0; }
bool moenet_compact() { return (coordinator||moenet_worker()) && std::getenv("MOENET_COMPACT")!=nullptr; }
bool moenet_outside(int layer) { return moenet_worker()&&(layer<worker_first||layer>worker_last); }
int moenet_span_end(int layer) {
    if(!coordinator) return -1;
    // The loader and the graph skip the same interval. The coordinator
    // exchanges a single MSG1 frame pair with the chain at block 3.
    if(chain) return layer==3?37:-1;
    return span_end(layer);
}

ggml_tensor *moenet_segment_input(ggml_context *ctx,int rows,ggml_tensor **args,int count) {
    return ggml_custom_4d(ctx,GGML_TYPE_F32,3,3072*rows,1,1,args,count,feed_streams,1,nullptr);
}
ggml_tensor *moenet_segment_output(ggml_context *ctx,ggml_tensor *streams) {
    return ggml_custom_4d(ctx,GGML_TYPE_F32,1,1,1,1,&streams,1,capture_streams,1,nullptr);
}
ggml_tensor *moenet_remote_span(ggml_context *ctx,int first,ggml_tensor *streams) {
    return ggml_custom_4d(ctx,GGML_TYPE_F32,streams->ne[0],streams->ne[1],1,1,&streams,1,
        span_forward,1,reinterpret_cast<void *>(uintptr_t(first)));
}
