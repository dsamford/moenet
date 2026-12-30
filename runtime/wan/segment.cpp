// One worker, one pipe, one persistent Nano context for all layer files, or one
// per intersected V4 GGUF.
// Position zero resets both attention and recurrent state on every span.
#include "platform.hpp"
#include "llama.h"
#include "ggml-backend.h"
#include "segment-context.hpp"
#include "state-ring.hpp"
#include "native-backend.hpp"
#include "shader-log.hpp"
extern "C" MOENET_IMPORT size_t moenet_cache_bytes(const llama_context *);
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

extern "C" MOENET_IMPORT void moenet_segments(int);
extern "C" MOENET_IMPORT bool moenet_seed_prefix_rows(llama_context *,int,int);
extern "C" MOENET_IMPORT void moenet_slice(int,int);
extern "C" MOENET_IMPORT void moenet_layers(int,int);
extern "C" MOENET_IMPORT void moenet_tail_worker();
extern "C" MOENET_IMPORT void moenet_batch(int pos,int rows,float *input,float *output);
extern "C" MOENET_IMPORT bool moenet_captured();

namespace {
constexpr int batch_limit=64, row_width=moenet_native::stream_width;
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);

void require(bool ok,const char *message) {
    if(!ok) throw std::runtime_error(message);
}

void send_all(const void *data,size_t bytes) {
    require(std::fwrite(data,1,bytes,stdout)==bytes,"closed coordinator");
}

// Debug only. The correctness harness enables this on a public synthetic
// CPU fixture. Print operation fingerprints, never raw activation values.
bool trace_op(ggml_tensor *t,bool ask,void *) {
    if(ask) return t->op!=GGML_OP_NONE && ggml_is_contiguous(t) &&
                   ggml_nbytes(t)<=4*1024*1024 && !ggml_is_view(t);
    const auto *p=static_cast<const unsigned char *>(t->data);
    uint64_t checksum=14695981039346656037ULL;
    for(size_t i=0;i<ggml_nbytes(t);++i) checksum=(checksum^p[i])*1099511628211ULL;
    std::fprintf(stderr,"MOENET_OP %s %s %s %zu %016llx\n",
        ggml_op_desc(t),t->name,ggml_type_name(t->type),ggml_nbytes(t),
        static_cast<unsigned long long>(checksum));
    return true;
}

struct Span {
    // An empty route denotes the dense 38-39 context following block 37.
    std::optional<moenet_native::Slice> part;
    bool strict,layered;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model{nullptr,llama_model_free};
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx{nullptr,llama_free};

    void select() const {
        if(!part) moenet_tail_worker();
        else if(layered) moenet_layers(part->begin,part->end);
        else if(strict) moenet_slice(part->begin,part->end);
        else moenet_segments(part->first());
    }

    // Several paths form one model. The loader rejects a duplicate, missing or extra tensor.
    Span(std::optional<moenet_native::Slice> range,bool gpu,std::vector<const char *> paths,llama_model_params mp,llama_context_params cp,bool layers=false)
        :part(range),strict(gpu),layered(layers) {
        // The loader and graph use the selected span's global layer IDs.
        select();
        model.reset(paths.size()==1?llama_model_load_from_file(paths[0],mp):
                    llama_model_load_from_splits(paths.data(),paths.size(),mp));
        require(model && llama_model_n_layer(model.get())==moenet_native::trunk_blocks && llama_model_n_embd(model.get())==moenet_native::hidden_width,
                "expected Nano segment");
        ctx.reset(llama_init_from_model(model.get(),cp));
        require(ctx!=nullptr,"cannot initialize segment context");
#ifdef MOENET_FLASH
        require(llama_n_ubatch(ctx.get())>=cp.n_ubatch,"insufficient Flash worker rollback capacity");
#endif
        require(llama_n_ctx(ctx.get())==cp.n_ctx,"unexpected worker context capacity");
        require(llama_get_memory(ctx.get()) && llama_n_rs_seq(ctx.get())==cp.n_rs_seq,
                "missing segment memory or rollback support");
        if(strict) std::fprintf(stderr,"MOENET_GPU_%s %d %d WEIGHT_BYTES %llu CACHE_BYTES %llu\n",
            part?"SLICE":"TAIL",part?part->first():moenet_native::tail_first,part?part->last():moenet_native::trunk_blocks-1,
            static_cast<unsigned long long>(llama_model_size(model.get())),
            static_cast<unsigned long long>(moenet_cache_bytes(ctx.get())));
    }

    void decode(int pos,int rows,int previous_end,float *input,float *output,moenet_native::StateRing *ring=nullptr) const {
        // The selector and residual callbacks are process-global. Always finish
        // the previous context before switching the selector or reusing buffers.
        select();
        const auto memory=llama_get_memory(ctx.get());
        if(pos==0) {
            llama_memory_clear(memory,true);
        } else {
            require(llama_memory_seq_pos_max(memory,0)==previous_end-1,"stale segment state");
            if(ring) ring->prepare(ctx.get(),pos);
            else if(pos<previous_end) require(llama_memory_seq_rm(memory,0,pos,-1),"segment rollback failed");
        }
        require(llama_memory_seq_pos_max(memory,0)==pos-1,"incorrect segment start");

        // Dummy IDs and no logits. The patched graph consumes and returns
        // three residual streams, except a normalized tail returns one hidden row.
        llama_token tokens[batch_limit]={};
        int8_t logits[batch_limit]={};
        llama_batch batch{};
        batch.n_tokens=rows;
        batch.token=tokens;
        batch.logits=logits;
        moenet_batch(pos,rows,input,output);
        require(llama_decode(ctx.get(),batch)==0,"segment decode failed");
        llama_synchronize(ctx.get());
        require(moenet_captured(),"segment output was not captured");
        require(llama_memory_seq_pos_max(memory,0)==pos+rows-1,"incorrect segment end");
    }
};

void serve(const std::vector<Span> &spans,moenet_native::Slice assignment,bool cpu,bool strict) {
    const int first=assignment.first();
    const int routed_count=assignment.end-assignment.begin;
    const bool normalized=!spans.back().part;
    const int capacity=int(llama_n_ctx(spans.front().ctx.get()));
    const int limit=strict?moenet_native::gpu_rows():batch_limit;
    const int rollback_limit=int(llama_n_rs_seq(spans.front().ctx.get()));
    const int prefix=strict?moenet_native::warm_prefix(capacity):0;
    std::vector<float> input(limit*row_width),output(limit*row_width);
    uint64_t bytes=0;
    for(const auto &span:spans) {
        const auto allocated=moenet_cache_bytes(span.ctx.get());
        require(allocated && allocated<=std::numeric_limits<uint64_t>::max()-bytes,"invalid segment cache size");
        bytes+=allocated;
    }
    // RDG3 flags retain zeros for eight-row tiles and three rollback slots.
    // A stale binary cannot acknowledge a wider window by accident.
    const uint32_t larger=strict && limit!=8?uint32_t(limit)<<8:0;
    const uint32_t history=strict && rollback_limit!=3?uint32_t(rollback_limit)<<16:0;
    const uint32_t hidden=normalized?moenet_native::normalized_reply:0;
    // One ring per context: every span sees the same batches.
    const bool ahead=strict && moenet_native::send_ahead();
    std::vector<moenet_native::StateRing> rings(ahead?spans.size():0);
    if(ahead) for(const auto &span:spans) moenet_native::StateRing::reserve(span.ctx.get());
#ifdef MOENET_FLASH
    constexpr uint32_t ready_magic=0x34474452u;
#else
    const uint32_t ready_magic=strict?0x33474452u:0x32594452u;
#endif
    const uint32_t ready[]={ready_magic,uint32_t(routed_count),uint32_t(capacity),
                            uint32_t(cpu)|hidden|(ahead?moenet_native::cross_batch:0)|larger|history,uint32_t(bytes),uint32_t(bytes>>32)}; // RDG3 or RDY2
    send_all(ready,sizeof(ready));
    require(!std::fflush(stdout),"ready failed");

    uint32_t last=0;
    int previous_end=0,previous_rows=0;
    const bool timing=strict && std::getenv("MOENET_GPU_TIMING");
    using clock_type=std::chrono::steady_clock;
    for(;;) {
        uint32_t h[4];
        const size_t n=std::fread(h,1,sizeof(h),stdin);
        if(!n && std::feof(stdin) && !std::ferror(stdin)) return;
        int pos=0,rows=0;
        require(n==sizeof(h) && h[1]>last && h[2]==uint32_t(first) &&
                moenet_native::decode_window(h[0],h[3],capacity,pos,rows),
                "invalid segment header, sequence, position or batch size");
        require(rows<=limit,"strict GPU tile exceeded");
        const bool seed=moenet_native::warm_seed(prefix,last,h[1],previous_end,previous_rows,pos,rows,limit);
        const int rollback=previous_end-pos;
        require(pos==0 || seed || (previous_rows>0 && rollback>=0 && rollback<=rollback_limit &&
                (ahead?rings.front().reaches(pos):rollback<previous_rows)),
                "segment position skips or exceeds retained history");
        const size_t count=size_t(rows)*row_width;
        require(std::fread(input.data(),sizeof(float),count,stdin)==count,"truncated segment payload");
        const auto start=timing?clock_type::now():clock_type::time_point{};
        for(size_t i=0;i<count;i++) require(std::isfinite(input[i]),"nonfinite segment input");
        size_t produced=count;
        for(size_t s=0;s<spans.size();++s) {
            const auto &span=spans[s];
            auto *ring=ahead?&rings[s]:nullptr;
            if(ring && (seed || pos==0)) ring->restart(pos,pos);
            if(!span.part) produced=size_t(rows)*moenet_native::hidden_width;
            std::fill_n(output.data(),produced,std::numeric_limits<float>::quiet_NaN());
            if(seed) require(moenet_seed_prefix_rows(span.ctx.get(),pos,limit),"segment warm prefix failed");
            span.decode(pos,rows,seed?pos:previous_end,input.data(),output.data(),seed?nullptr:ring);
            if(ring) ring->decoded(pos,rows);
            for(size_t i=0;i<produced;i++) require(std::isfinite(output[i]),"invalid segment output");
            input.swap(output);
        }

        moenet_native::shader_log.batch("segment",pos,rows,true);
        if(timing) {
            const double elapsed=std::chrono::duration<double,std::milli>(clock_type::now()-start).count();
            std::fprintf(stderr,"MOENET_GPU_SEGMENT %u %d %d %.3f\n",h[1],pos,rows,elapsed);
        }
        send_all(h,sizeof(h));
        send_all(input.data(),produced*sizeof(float));
        require(!std::fflush(stdout),"reply failed");
        previous_end=pos+rows;
        previous_rows=rows;
        last=h[1];
    }
}
}

int main(int argc,char **argv) {
    try {
        moenet_native::shader_log.start();
        require(argc>=5,"usage: moenet-segment GGUF device threads blockList [moreGGUF ...]");
        const int capacity=moenet_native::context_size();
        const auto assignment=moenet_native::parse_slice(argv[4]);
        const bool layered=moenet_native::layer_files();
        const int files=layered?assignment.end-assignment.begin:assignment.files();
        require(argc-4==files,layered?"expected one file per routed layer":"expected one file per intersected V4 shard");
        const auto path=[&](int i){return argv[i==0?1:4+i];};
        for(int i=0;i<files;++i) {
            require(*path(i),"empty GGUF path");
            for(int j=0;j<i;++j) require(std::string_view(path(i))!=path(j),"expected distinct GGUF files");
        }
        const std::string_view device(argv[2]),threads_arg(argv[3]);
        const bool cpu=device=="CPU";
        const char *strict=std::getenv("MOENET_STRICT_GPU");
        require(!strict || (!cpu && device==strict),"strict worker device mismatch");
#ifdef MOENET_FLASH
        require(strict && layered && !moenet_native::send_ahead(),"expected a strict Flash layer worker");
#endif
        const bool normalized=moenet_native::return_head();
        const char *tail=std::getenv("MOENET_TAIL_GGUF");
        require(normalized ? strict && assignment.end==moenet_native::route_count && tail && *tail : !tail,
                "return head requires a strict final worker and tail GGUF");
        if(tail) for(int i=0;i<files;++i)
            require(std::string_view(tail)!=path(i),"tail requires a separate GGUF");
        if(strict) {
            const char *compact=std::getenv("MOENET_COMPACT"),*chain=std::getenv("MOENET_CHAIN");
            require(compact && std::string_view(compact)=="1" && chain && std::string_view(chain)=="1",
                    "strict segments require a compact V4 chain");
            // A shared file can be much larger than this worker's assignment.
            // Avoid prefetching every mapped page before copying selected weights.
            if(!layered && !assignment.whole_files()) {
                require(moenet_os::set_env("MOENET_DEMAND_MMAP","1"),"cannot disable full-shard prefetch");
            }
        } else {
            require(!layered && assignment.whole_files() && assignment.files()==1,"expected one complete seven-block segment");
        }
        require(cpu || (device.size()>6 && device.substr(0,6)=="Vulkan" &&
                device.find_first_not_of("0123456789",6)==std::string_view::npos),"expected CPU or Vulkan device");
        int threads=0;
        const auto end=threads_arg.data()+threads_arg.size();
        const auto parsed=std::from_chars(threads_arg.data(),end,threads);
        require(parsed.ec==std::errc{} && parsed.ptr==end && threads>0 && threads<=GGML_MAX_N_THREADS,
                "invalid thread count");
#ifdef _WIN32
        require(_setmode(_fileno(stdin),_O_BINARY)!=-1 && _setmode(_fileno(stdout),_O_BINARY)!=-1,
                "cannot configure binary transport");
#endif
        require(moenet_os::set_env("MOENET_MTP_REF","1"),"cannot configure CPU reference mode");
        moenet_native::init_backend(cpu);
        ggml_backend_dev_t devices[]={nullptr,nullptr};
        auto mp=llama_model_default_params();
        if(!cpu) {
            auto dev=strict?moenet_native::strict_device(strict):ggml_backend_dev_by_name(argv[2]);
            require(dev!=nullptr,"requested Vulkan device unavailable");
            const auto type=ggml_backend_dev_type(dev);
            require(type==GGML_BACKEND_DEVICE_TYPE_GPU || type==GGML_BACKEND_DEVICE_TYPE_IGPU,
                    "expected a Vulkan GPU");
            devices[0]=dev;
            mp.split_mode=LLAMA_SPLIT_MODE_NONE;
            mp.main_gpu=0;
        }
        mp.devices=devices;
        mp.n_gpu_layers=strict?-1:(cpu?0:40);
        mp.use_extra_bufts=false;
        mp.load_mode=LLAMA_LOAD_MODE_MMAP;
        auto cp=llama_context_default_params();
        if(cpu && std::getenv("MOENET_TRACE_OPS")) cp.cb_eval=trace_op;
        cp.n_ctx=capacity;
        cp.n_batch=cp.n_ubatch=strict?moenet_native::gpu_rows():batch_limit;
        cp.n_threads=cp.n_threads_batch=threads;
        cp.n_rs_seq=strict?moenet_native::gpu_drafts():3;
#ifdef MOENET_FLASH
        // Keep the negotiated tile in serve(), even when llama.cpp needs
        // one more row of scratch space to retain the rollback tail.
        cp.n_batch=cp.n_ubatch=moenet_native::flash_target_capacity(cp.n_batch,cp.n_rs_seq);
#endif
        require(cp.n_rs_seq<cp.n_ubatch,"rollback window exceeds worker tile");
        cp.offload_kqv=cp.op_offload=!cpu;
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        std::vector<Span> spans;
        spans.reserve(files+int(normalized));
        if(layered) {
            std::vector<const char *> paths;
            for(int i=0;i<files;++i) paths.push_back(path(i));
            spans.emplace_back(assignment,true,paths,mp,cp,true);
        }
        auto remaining=assignment;
        for(int i=0;!layered && i<files;++i) {
            const auto part=remaining.front();
            spans.emplace_back(part,strict!=nullptr,std::vector<const char *>{path(i)},mp,cp);
            remaining.begin=part.end;
        }
        if(normalized) spans.emplace_back(std::nullopt,true,std::vector<const char *>{tail},mp,cp);
        serve(spans,assignment,cpu,strict!=nullptr);
        spans.clear();
        llama_backend_free();
        return 0;
    } catch(const std::exception &e) {
        std::fprintf(stderr,"moenet-segment: %s\n",e.what());
        return 1;
    }
}
