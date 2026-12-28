// One persistent Nano trunk span. The coordinator serializes requests on this
// pipe. Position zero resets both attention and recurrent state.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "llama.h"
#include "ggml-backend.h"
#include "segment-context.hpp"
#include "native-backend.hpp"
extern "C" __declspec(dllimport) size_t moenet_cache_bytes(const llama_context *);
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <io.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

extern "C" __declspec(dllimport) void moenet_segments(int);
extern "C" __declspec(dllimport) void moenet_batch(int pos,int rows,float *input,float *output);
extern "C" __declspec(dllimport) bool moenet_captured();

namespace {
constexpr int batch_limit=64, rollback_limit=3, row_width=3072*3;
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);

void require(bool ok,const char *message) {
    if(!ok) throw std::runtime_error(message);
}

int first_block(std::string_view list) {
    if(list=="3,4,5,7,8,9,10") return 3;
    if(list=="12,13,14,15,17,18,19") return 12;
    if(list=="20,22,23,24,25,27,28") return 20;
    if(list=="29,30,32,33,34,36,37") return 29;
    throw std::runtime_error("expected one complete seven-block segment");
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

void serve(llama_context *ctx,int first,bool cpu,bool strict) {
    const int capacity=int(llama_n_ctx(ctx));
    const auto memory=llama_get_memory(ctx);
    require(memory && llama_n_rs_seq(ctx)==rollback_limit,"missing segment memory or rollback support");
    std::vector<float> input(batch_limit*row_width),output(batch_limit*row_width);
    llama_token tokens[batch_limit]={};
    int8_t logits[batch_limit]={};
    const uint64_t bytes=moenet_cache_bytes(ctx);
    const uint32_t ready[]={strict?0x33474452u:0x32594452u,7,uint32_t(capacity),uint32_t(cpu),
                            uint32_t(bytes),uint32_t(bytes>>32)}; // RDY2
    send_all(ready,sizeof(ready));
    require(!std::fflush(stdout),"ready failed");

    uint32_t last=0;
    int previous_end=0,previous_rows=0;
    for(;;) {
        uint32_t h[4];
        const size_t n=std::fread(h,1,sizeof(h),stdin);
        if(!n && std::feof(stdin) && !std::ferror(stdin)) return;
        int pos=0,rows=0;
        require(n==sizeof(h) && h[1]>last && h[2]==uint32_t(first) &&
                moenet_native::decode_window(h[0],h[3],capacity,pos,rows),
                "invalid segment header, sequence, position or batch size");
        require(!strict || rows<=moenet_native::gpu_rows,"strict GPU tile exceeded");
        const int rollback=previous_end-pos;
        require(pos==0 || (previous_rows>0 && rollback>=0 && rollback<=rollback_limit && rollback<previous_rows),
                "segment position skips or exceeds retained history");
        const size_t count=size_t(rows)*row_width;
        require(std::fread(input.data(),sizeof(float),count,stdin)==count,"truncated segment payload");
        for(size_t i=0;i<count;i++) require(std::isfinite(input[i]),"nonfinite segment input");
        std::fill_n(output.data(),count,std::numeric_limits<float>::quiet_NaN());

        if(pos==0) {
            llama_memory_clear(memory,true);
        } else {
            require(llama_memory_seq_pos_max(memory,0)==previous_end-1,"stale segment state");
            if(rollback) require(llama_memory_seq_rm(memory,0,pos,-1),"segment rollback failed");
        }
        require(llama_memory_seq_pos_max(memory,0)==pos-1,"incorrect segment start");

        // Dummy IDs and no logits. The patched graph consumes and returns
        // three residual streams for every token through the DLL hooks.
        llama_batch batch{};
        batch.n_tokens=rows;
        batch.token=tokens;
        batch.logits=logits;
        moenet_batch(pos,rows,input.data(),output.data());
        require(llama_decode(ctx,batch)==0,"segment decode failed");
        llama_synchronize(ctx);
        require(moenet_captured(),"segment output was not captured");
        require(llama_memory_seq_pos_max(memory,0)==pos+rows-1,"incorrect segment end");
        for(size_t i=0;i<count;i++) require(std::isfinite(output[i]),"invalid segment output");

        send_all(h,sizeof(h));
        send_all(output.data(),count*sizeof(float));
        require(!std::fflush(stdout),"reply failed");
        previous_end=pos+rows;
        previous_rows=rows;
        last=h[1];
    }
}
}

int main(int argc,char **argv) {
    try {
        require(argc==5,"usage: moenet-segment GGUF device threads blockList");
        const int capacity=moenet_native::context_size();
        const int first=first_block(argv[4]);
        const std::string_view device(argv[2]),threads_arg(argv[3]);
        const bool cpu=device=="CPU";
        const char *strict=std::getenv("MOENET_STRICT_GPU");
        require(!strict || (!cpu && device==strict),"strict worker device mismatch");
        require(cpu || (device.size()>6 && device.substr(0,6)=="Vulkan" &&
                device.find_first_not_of("0123456789",6)==std::string_view::npos),"expected CPU or Vulkan device");
        int threads=0;
        const auto end=threads_arg.data()+threads_arg.size();
        const auto parsed=std::from_chars(threads_arg.data(),end,threads);
        require(parsed.ec==std::errc{} && parsed.ptr==end && threads>0 && threads<=GGML_MAX_N_THREADS,
                "invalid thread count");
        require(_setmode(_fileno(stdin),_O_BINARY)!=-1 && _setmode(_fileno(stdout),_O_BINARY)!=-1,
                "cannot configure binary transport");
        require(_putenv_s("MOENET_MTP_REF","1")==0,"cannot configure CPU reference mode");
        moenet_native::init_backend(cpu);
        moenet_segments(first);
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
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1],mp),llama_model_free);
        require(model && llama_model_n_layer(model.get())==40 && llama_model_n_embd(model.get())==3072,
                "expected Nano segment");
        auto cp=llama_context_default_params();
        if(cpu && std::getenv("MOENET_TRACE_OPS")) cp.cb_eval=trace_op;
        cp.n_ctx=capacity;
        cp.n_batch=cp.n_ubatch=strict?moenet_native::gpu_rows:batch_limit;
        cp.n_threads=cp.n_threads_batch=threads;
        cp.n_rs_seq=rollback_limit;
        cp.offload_kqv=cp.op_offload=!cpu;
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
        require(ctx!=nullptr,"cannot initialize segment context");
        require(llama_n_ctx(ctx.get())==cp.n_ctx,"unexpected worker context capacity");
        serve(ctx.get(),first,cpu,strict!=nullptr);
        ctx.reset();
        model.reset();
        llama_backend_free();
        return 0;
    } catch(const std::exception &e) {
        std::fprintf(stderr,"moenet-segment: %s\n",e.what());
        return 1;
    }
}
