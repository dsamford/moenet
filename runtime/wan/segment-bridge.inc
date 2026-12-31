// One Nano session per process. A worker or a whole coordinator graph has one
// synchronous batch in flight. A split coordinator may have several, in order.
#include "segment-context.hpp"
#include "llama-ext.h"
#include "llama-batch.h"
#include "llama-memory.h"
#include "llama-context.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <map>
#include <vector>
#include <deque>

// llama.dll exports these to the programs. On Linux they are linked in.
#ifdef _WIN32
#define MOENET_EXPORT __declspec(dllexport)
#else
#define MOENET_EXPORT
#endif

extern "C" MOENET_EXPORT size_t moenet_cache_bytes(const llama_context *ctx) {
    size_t bytes=0;
    for(const auto &item: llama_get_memory_breakdown(ctx)) bytes+=item.second.context;
    return bytes;
}
extern "C" MOENET_EXPORT size_t moenet_compute_bytes(const llama_context *ctx) {
    // b13735 attributes shared scheduler buffers to the parent only.
    size_t bytes=0;
    for(const auto &item: llama_get_memory_breakdown(ctx)) bytes+=item.second.compute;
    return bytes;
}
// b13735's hybrid memory reserves attention, indexer and recurrent slots
// together. Apply just the metadata in bounded chunks over cleared buffers.
// No synthetic history is evaluated, sampled or used by a real request.
// An ordinary model decode immediately follows at the requested position.
// A distinct export prevents mixing the eight-row-only alpha.8 bridge
// with a decoder or worker that negotiates a larger tile.
extern "C" MOENET_EXPORT bool moenet_seed_prefix_rows(llama_context *ctx,int count,int tile) {
    auto *mem=llama_get_memory(ctx);
    const auto *vocab=llama_model_get_vocab(llama_get_model(ctx));
    if(!mem || !vocab || count<=0 || count>=int(llama_n_ctx(ctx))) return false;
    // A wide coordinator first warms the entire local graph, then the
    // usual wire tile. Workers without the option retain the original checks.
    const int capacity=int(llama_n_batch(ctx));
    if(std::getenv("MOENET_COORDINATOR_ROWS") && (capacity==64 || capacity==128 || capacity==256)) {
        if(tile!=16 && tile!=capacity) return false;
        const auto *device=std::getenv("MOENET_STRICT_GPU");
        const bool cuda=device && std::string_view(device).substr(0,4)=="CUDA";
        int expected=cuda && llama_n_rs_seq(ctx)?16:capacity;
#ifdef MOENET_FLASH
        if(!llama_n_rs_seq(ctx)) expected=moenet_native::flash_mtp_rows(llama_n_ctx(ctx),capacity);
#endif
        if(int(llama_n_ubatch(ctx))!=expected) return false;
    } else {
#ifdef MOENET_FLASH
        if(!moenet_native::flash_seed_tile(llama_n_ctx(ctx),tile,llama_n_rs_seq(ctx),llama_n_ubatch(ctx))) return false;
#else
        if(tile!=int(llama_n_ubatch(ctx))) return false;
#endif
    }
    if(mem->seq_pos_max(0)!=tile-1) return false;
    llama_synchronize(ctx);
    mem->clear(true);
    if(mem->seq_pos_max(0)!=-1) return false;
    constexpr int chunk=4096;
    llama_batch_allocr allocator(1);
    llama_batch_ext metadata(chunk,1,1,1,mem,llama_vocab_n_tokens(vocab),1);
    for(int start=0;start<count;start+=chunk) {
        metadata.clear();
        const int n=count-start<chunk?count-start:chunk;
        for(int i=0;i<n;++i) {
            const llama_pos pos=start+i;
            if(metadata.add_token(0)!=i || !metadata.set_token_id(i,0) ||
               !metadata.set_token_pos(i,&pos)) return false;
        }
        if(!allocator.init(metadata,*vocab,false)) return false;
        auto batch=mem->init_batch(allocator,chunk,false);
        if(!batch || batch->get_status()!=LLAMA_MEMORY_STATUS_SUCCESS) return false;
        do {
            if(!batch->apply()) return false;
        } while(batch->next());
        if(mem->seq_pos_max(0)!=start+n-1) return false;
    }
    return true;
}

// Exact device-side copies of one session's recurrent state, including the inputs
// that llama.cpp keeps for a rollback inside the latest batch. They live until the
// process ends: a worker keeps its contexts that long.
namespace {
struct SavedState {
    std::vector<std::pair<ggml_tensor *,ggml_tensor *>> tensors; // live, copy
    std::vector<llama_memory_recurrent::mem_cell> cells;
    std::vector<uint32_t> rs_idx;
    uint32_t head=0,used=0,n=0;
    int32_t rs_z=-1;
};
llama_memory_recurrent *recurrent(llama_context *ctx) {
    auto *hybrid=dynamic_cast<llama_memory_hybrid *>(ctx->get_memory());
    return hybrid?hybrid->get_mem_recr():nullptr;
}
SavedState *saved_state(llama_context *ctx,int slot,bool create) {
    static auto &all=*new std::map<std::pair<llama_context *,int>,SavedState>;
    const auto key=std::make_pair(ctx,slot);
    if(const auto it=all.find(key);it!=all.end()) return &it->second;
    auto *mem=recurrent(ctx);
    if(!create || !mem || slot<0 || slot>=16) return nullptr;
    std::map<ggml_backend_buffer_type_t,std::vector<ggml_tensor *>> groups;
    for(const auto *list:{&mem->r_l,&mem->s_l,&mem->p_l,&mem->spk_l,&mem->spv_l,&mem->spgb_l})
        for(ggml_tensor *t:*list) if(t && ggml_nbytes(t)) {
            if(!t->buffer || !ggml_is_contiguous(t)) return nullptr;
            groups[ggml_backend_buffer_get_type(t->buffer)].push_back(t);
        }
    SavedState state;
    for(const auto &[type,list]:groups) {
        ggml_context *meta=ggml_init({list.size()*ggml_tensor_overhead(),nullptr,true});
        if(!meta) return nullptr;
        for(ggml_tensor *t:list) state.tensors.emplace_back(t,ggml_dup_tensor(meta,t));
        if(!ggml_backend_alloc_ctx_tensors_from_buft(meta,type)) return nullptr;
    }
    return &all.emplace(key,std::move(state)).first->second;
}
bool copy_state(llama_context *ctx,const SavedState &state,bool load) {
    auto *sched=ctx->get_sched();
    std::vector<ggml_backend_t> touched;
    for(const auto &[live,copy]:state.tensors) {
        ggml_tensor *from=load?copy:live,*to=load?live:copy;
        ggml_backend_t backend=nullptr;
        for(int i=0;i<ggml_backend_sched_get_n_backends(sched) && !backend;++i) {
            auto *b=ggml_backend_sched_get_backend(sched,i);
            if(ggml_backend_supports_buft(b,ggml_backend_buffer_get_type(to->buffer)) &&
               ggml_backend_get_device(b)==ggml_backend_buft_get_device(ggml_backend_buffer_get_type(to->buffer))) backend=b;
        }
        if(!backend) {ggml_backend_tensor_copy(from,to);continue;}
        ggml_backend_tensor_copy_async(backend,backend,from,to);
        if(std::find(touched.begin(),touched.end(),backend)==touched.end()) touched.push_back(backend);
    }
    for(auto *b:touched) ggml_backend_synchronize(b);
    return true;
}
} // namespace
extern "C" MOENET_EXPORT bool moenet_state_save(llama_context *ctx,int slot) {
    llama_synchronize(ctx);
    auto *state=saved_state(ctx,slot,true);
    auto *mem=recurrent(ctx);
    if(!state || !mem) return false;
    state->cells=mem->cells;
    state->rs_idx=mem->rs_idx;
    state->head=mem->head; state->used=mem->used; state->n=mem->n; state->rs_z=mem->rs_z;
    return copy_state(ctx,*state,false);
}
extern "C" MOENET_EXPORT bool moenet_state_load(llama_context *ctx,int slot) {
    llama_synchronize(ctx);
    auto *state=saved_state(ctx,slot,false);
    auto *mem=recurrent(ctx);
    if(!state || !mem || state->cells.size()!=mem->cells.size()) return false;
    mem->cells=state->cells;
    mem->rs_idx=state->rs_idx;
    mem->head=state->head; mem->used=state->used; mem->n=state->n; mem->rs_z=state->rs_z;
    return copy_state(ctx,*state,true);
}

namespace {
int worker_first=-1,worker_last=-1;
int shard_first=-1,shard_last=-1;
bool coordinator=false,chain=false,normalized=false;
int position=0,batch_rows=0,segment_capacity=0;
float *source_rows=nullptr,*result_rows=nullptr;
int feeds=0,captures=0;
bool wide_target=false;
// 0 is the complete coordinator graph with the blocking remote call. A split
// coordinator runs blocks 0-2 (1) and 38-39 with the output head (2) in two
// contexts, so later batches can enter the chain before a reply arrives.
int phase=0;
int span_end(int first) {
#ifdef MOENET_FLASH
    // Flash admits only compact, chained, one-file-per-group sessions.
    return chain && first==3 ? moenet_native::tail_first-1 : -1;
#else
    switch(first) {
        // In a chain the first worker also owns the dense block between
        // the first two routed spans. Its seven routed IDs stay unchanged.
        case 3: return chain?11:10;
        case 12: return 19;
        case 20: return 28;
        case 29: return 37;
        default: return -1;
    }
#endif
}
size_t stream_bytes(ggml_tensor *t,bool hidden=false,int rows=0) {
    if(!rows) rows=batch_rows;
    const int width=hidden?moenet_native::hidden_width:moenet_native::stream_width;
    if(!ggml_is_contiguous(t)||t->type!=GGML_TYPE_F32||t->ne[0]!=(hidden?width:3)||
       t->ne[1]!=(hidden?rows:moenet_native::hidden_width*rows)||
       ggml_nbytes(t)!=sizeof(float)*width*rows||!t->data) fail("invalid Nano stream shape");
    return ggml_nbytes(t);
}
void feed_streams(ggml_tensor *dst,int ith,int,void *) {
    if(ith) return;
    if(!source_rows||feeds>=batch_rows) fail("invalid segment entry");
    const bool hidden=normalized && phase==2;
    const int rows=phase==2 && wide_target?16:batch_rows;
    if(rows>batch_rows-feeds) fail("invalid segment input span");
    std::memcpy(dst->data,source_rows+size_t(feeds)*(hidden?moenet_native::hidden_width:moenet_native::stream_width),
                stream_bytes(dst,hidden,rows));
    feeds+=rows;
}
void capture_streams(ggml_tensor *dst,int ith,int,void *) {
    if(ith) return;
    const int rows=phase==1 && wide_target?16:batch_rows;
    if(!result_rows||rows>batch_rows-captures||feeds!=(phase==1?0:batch_rows)) fail("invalid segment exit");
    std::memcpy(result_rows+size_t(captures)*moenet_native::stream_width,dst->src[0]->data,
                stream_bytes(dst->src[0],worker_first==moenet_native::tail_first,rows));
    captures+=rows;
    static_cast<float *>(dst->data)[0]=0.f;
}
Link &coordinator_link() {
    static Link link;
    return link;
}
struct Sent {uint32_t header[4];};
std::deque<Sent> sent;
size_t window_bytes(int pos,int rows) {
    if(!coordinator||!chain||!moenet_native::valid_window(pos,rows,segment_capacity)) fail("invalid split batch");
    return sizeof(float)*moenet_native::stream_width*rows;
}
void span_forward(ggml_tensor *dst,int ith,int,void *tag) {
    if(ith) return;
    Link &link=coordinator_link();
    std::lock_guard<std::mutex> lock(link.mutex);
    if(normalized || !sent.empty()) fail("blocking segment call during a pipelined batch");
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
#ifdef MOENET_FLASH
extern "C" MOENET_EXPORT int moenet_flash_width() {return moenet_native::hidden_width;}
// Local pipe boundary only. The resident supervisor consumes this marker
// itself, never as a remote layer request. No reply is expected.
extern "C" MOENET_EXPORT void moenet_flash_end_request() {
    Link &link=coordinator_link();
    std::lock_guard<std::mutex> lock(link.mutex);
    if(!coordinator || !chain || !normalized || phase!=2 || !link.seq ||
       !sent.empty() || source_rows || result_rows) fail("incomplete Flash request");
    char end[16]={'F','L','E','1'};
    link.transfer(end,sizeof(end),true);
    link.seq=0;
}
#endif
extern "C" MOENET_EXPORT int moenet_gpu_guard_version() {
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

extern "C" MOENET_EXPORT void moenet_segments(int first) {
    segment_capacity=moenet_native::context_size();
    phase=0;
    const auto enabled=[](const char *name) {
        const char *value=std::getenv(name);
        return value&&std::strcmp(value,"1")==0;
    };
    chain=enabled("MOENET_COMPACT")&&enabled("MOENET_CHAIN");
    normalized=moenet_native::return_head();
    if(normalized && (!chain || !std::getenv("MOENET_STRICT_GPU"))) fail("return head requires strict V4 chain");
    shard_first=shard_last=-1;
    if(first==0) {
        coordinator=true;
        if(normalized) shard_first=moenet_native::spine_without_tail;
    }
    else {
        worker_last=span_end(first);
        if(worker_last<0) fail("unrecognized segment");
        worker_first=first;
    }
}
extern "C" MOENET_EXPORT bool moenet_returns_head() {return normalized;}
// The final dense layers use a separate GGUF and memory context on the
// last worker. They consume no routed IDs and no other shard may claim them.
extern "C" MOENET_EXPORT void moenet_tail_worker() {
    if(!normalized || coordinator || worker_last!=moenet_native::tail_first-1) fail("invalid tail worker");
    shard_first=shard_last=-1;
    worker_first=moenet_native::tail_first;
    worker_last=moenet_native::trunk_blocks-1;
}
// A strict worker may own only an intersection with this V4 file. Reapply
// the same selection before building or executing each persistent context.
extern "C" MOENET_EXPORT void moenet_slice(int begin,int end) {
    const moenet_native::Slice part{begin,end};
    if(!part.one_shard()) fail("invalid V4 shard intersection");
    moenet_segments(moenet_native::routed[part.shard()*moenet_native::per_shard]);
    if(!chain || coordinator || !std::getenv("MOENET_STRICT_GPU")) fail("slice requires strict V4 worker");
    shard_first=worker_first;
    shard_last=worker_last;
    worker_first=part.first();
    worker_last=part.last();
}
// Consecutive layers from files that hold one routed layer each. The files
// contain nothing else, so the loader keeps its complete tensor check.
extern "C" MOENET_EXPORT void moenet_layers(int begin,int end) {
    if(begin<0 || begin>=end || end>moenet_native::route_count) fail("invalid layer range");
    moenet_segments(moenet_native::routed[0]);
    if(!chain || coordinator || !std::getenv("MOENET_STRICT_GPU")) fail("layer files require a strict V4 worker");
    worker_first=moenet_native::routed[begin];
    worker_last=moenet_native::routed[end]-1;
}
bool moenet_partial_shard() {
    return shard_first==moenet_native::spine_without_tail ||
           (shard_first>=0 && (worker_first!=shard_first || worker_last!=shard_last));
}
bool moenet_skip_tensor(const char *name) {
    if(shard_first==moenet_native::spine_without_tail) return moenet_native::tail_tensor(name);
    // The site verifies the complete file digest. Independently reject a
    // misplaced file instead of treating its tensors as an unassigned slice.
    const std::string_view key(name);
    if(key.size()<7 || key.substr(0,4)!="blk." || key[4]=='0') fail("expected V4 block tensor");
    int layer=0;
    const auto *end=key.data()+key.size();
    const auto parsed=std::from_chars(key.data()+4,end,layer);
    if(parsed.ec!=std::errc{} || parsed.ptr>=end-1 || *parsed.ptr!='.' ||
            layer<shard_first || layer>shard_last) fail("wrong V4 shard or block tensor");
    return layer<worker_first || layer>worker_last;
}
extern "C" MOENET_EXPORT void moenet_batch(int pos,int rows,float *input,float *output) {
    const bool local=coordinator && chain && ((phase==1 && !input && output) || (phase==2 && input && !output));
    if(!moenet_native::valid_window(pos,rows,segment_capacity) &&
       !(local && rows>64 && rows<=moenet_native::max_coordinator_rows && pos>=0 && pos<=segment_capacity-rows)) fail("invalid segment position");
    position=pos;
    batch_rows=rows;
    const auto *device=std::getenv("MOENET_STRICT_GPU");
    wide_target=local && rows>16 && device && std::string_view(device).substr(0,4)=="CUDA";
    if(wide_target && rows%16) fail("unaligned coordinator microbatch");
    source_rows=input;
    result_rows=output;
    feeds=captures=0;
}
extern "C" MOENET_EXPORT bool moenet_captured() {
    source_rows=result_rows=nullptr;
    return feeds==(phase==1?0:batch_rows)&&captures==(phase==2?0:batch_rows);
}
// Select the graph that the next context build or decode uses. The selector is
// process-global, so finish one context before switching to the other.
extern "C" MOENET_EXPORT void moenet_phase(int next) {
    if(!coordinator||!chain||next<0||next>2) fail("invalid coordinator phase");
    phase=next;
}
// Submit one batch to the chain without waiting for its result. The frame is
// identical to the one sent by the blocking graph.
extern "C" MOENET_EXPORT void moenet_submit(int pos,int rows,const float *streams) {
    const auto n=window_bytes(pos,rows);
    Link &link=coordinator_link();
    std::lock_guard<std::mutex> lock(link.mutex);
    Sent s{{moenet_native::magic(pos),++link.seq,3,moenet_native::encode_window(pos,rows)}};
    link.transfer(s.header,sizeof(s.header),true);
    link.transfer(const_cast<float *>(streams),int(n),true);
    sent.push_back(s);
}
// Replies must arrive in submission order. Any other header ends the process.
extern "C" MOENET_EXPORT void moenet_collect(int pos,int rows,float *streams) {
    const auto n=window_bytes(pos,rows)/(normalized?3:1);
    Link &link=coordinator_link();
    std::lock_guard<std::mutex> lock(link.mutex);
    if(sent.empty()||sent.front().header[3]!=moenet_native::encode_window(pos,rows)) fail("unexpected segment reply");
    uint32_t reply[4];
    link.transfer(reply,sizeof(reply),false);
    if(std::memcmp(sent.front().header,reply,sizeof(reply))) fail("unmatched segment reply");
    link.transfer(streams,int(n),false);
    for(size_t i=0;i<n/4;i++) if(!std::isfinite(streams[i])) fail("invalid segment result");
    sent.pop_front();
}
bool moenet_worker() { return worker_first>0; }
bool moenet_normalizes() { return worker_first==moenet_native::tail_first; }
bool moenet_project_only() { return normalized && coordinator; }
bool moenet_compact() { return (coordinator||moenet_worker()) && std::getenv("MOENET_COMPACT")!=nullptr; }
bool moenet_head() { return phase==1; }
bool moenet_tail() { return phase==2; }
bool moenet_fed() { return moenet_worker()||moenet_tail(); }
bool moenet_cut() { return moenet_worker()||moenet_head(); }
bool moenet_outside(int layer) {
    if(moenet_tail()) return layer<3;
    return moenet_worker()&&(layer<worker_first||layer>worker_last);
}
int moenet_span_end(int layer) {
    if(!coordinator) return -1;
    // The loader and the graph skip the same interval. The coordinator
    // exchanges a single MSG1 frame pair with the chain at block 3.
    if(chain) return layer==3?(normalized?moenet_native::trunk_blocks-1:moenet_native::tail_first-1):-1;
    return span_end(layer);
}

ggml_tensor *moenet_segment_input(ggml_context *ctx,int rows,ggml_tensor **args,int count) {
    if(moenet_project_only()) {
        if(!moenet_tail()) fail("normalized reply outside projection graph");
        return ggml_custom_4d(ctx,GGML_TYPE_F32,moenet_native::hidden_width,rows,1,1,args,count,feed_streams,1,nullptr);
    }
    return ggml_custom_4d(ctx,GGML_TYPE_F32,3,moenet_native::hidden_width*rows,1,1,args,count,feed_streams,1,nullptr);
}
ggml_tensor *moenet_segment_output(ggml_context *ctx,ggml_tensor *streams) {
    return ggml_custom_4d(ctx,GGML_TYPE_F32,1,1,1,1,&streams,1,capture_streams,1,nullptr);
}
ggml_tensor *moenet_remote_span(ggml_context *ctx,int first,ggml_tensor *streams) {
    return ggml_custom_4d(ctx,GGML_TYPE_F32,streams->ne[0],streams->ne[1],1,1,&streams,1,
        span_forward,1,reinterpret_cast<void *>(uintptr_t(first)));
}
