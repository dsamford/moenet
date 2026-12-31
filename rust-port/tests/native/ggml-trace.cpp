// Test adapter for the pinned b13735 coordinator. Keep the runtime independent.
// Build in a clean Windows x64 MSVC directory, with source S and matching build B:
//   cl /O2 /EHsc /std:c++17 /I%S%/include /I%S%/ggml/include ggml-trace.cpp
//       %B%/src/llama.lib %B%/ggml/src/ggml.lib %B%/ggml/src/ggml-base.lib
// Stage the pinned llama, ggml and ggml-base DLLs beside the executable.
// Run in an empty private directory with arguments MTP.gguf CPU.dll CUDA.dll width [CUDA_BIN].
// Little-endian stdin begins with i32 round count. Each round has i32 rows,
// depth, pending, rows i32 tokens and rows*width f32 states. Each proposal
// returns i32 token, f32 best, runner-up and width f32 hidden values on stdout.
// index.tsv addresses raw, possibly strided node data in data.bin. Graph
// evaluation callbacks may inhibit fusion, so compare stdout with a normal
// coordinator replay before interpreting any trace. Never time these dumps.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#include <io.h>
#include <fcntl.h>
#include <llama.h>
#include <ggml-backend.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <memory>
#include <vector>
#include <iostream>
#include <filesystem>
static_assert(sizeof(float)==4 && sizeof(llama_token)==4);
void check(bool ok,const char* message){if(!ok) throw std::runtime_error(message);}
int word(){int n;check(fread(&n,4,1,stdin)==1,"truncated input");return n;}
void send(const void* p,size_t n){check(fwrite(p,4,n,stdout)==n,"output error");}

struct Trace {
    int step = -1, node = -1;
    FILE *index = nullptr, *data = nullptr;
    std::vector<unsigned char> scratch;
    bool failed = false;
    ~Trace() {
        if (index) fclose(index);
        if (data) fclose(data);
    }
    void open() {
        index=fopen("index.tsv","wbx");
        data=fopen("data.bin","wbx");
        check(index && data,"trace output exists or inaccessible");
        check(fprintf(index,"step\tnode\tname\top\ttype\tne0\tne1\tne2\tne3\tnb0\tnb1\tnb2\tnb3\toffset\tbytes\tsrc0\tsrc1\tsrc2\tsrc3\n")>0,"index");
    }
    static bool tensor(ggml_tensor *t,bool ask,void *user) noexcept {
        auto &self=*static_cast<Trace*>(user);
        if (ask) {
            ++self.node;
            return self.step>=0;
        }
        try {
            auto size=ggml_nbytes(t);
            check(size <= (64u<<20),"oversized trace tensor");
            auto offset=_ftelli64(self.data);
            check(offset>=0,"trace offset");
            self.scratch.resize(size);
            if (size) ggml_backend_tensor_get(t,self.scratch.data(),0,size);
            check(fwrite(self.scratch.data(),1,size,self.data)==size,"trace write");
            auto f=self.index;
            check(fprintf(f,"%d\t%d\t%s\t%s\t%s",self.step,self.node,t->name,ggml_op_name(t->op),ggml_type_name(t->type))>0,"index");
            for(auto n:t->ne) check(fprintf(f,"\t%lld",static_cast<long long>(n))>0,"shape");
            for(auto n:t->nb) check(fprintf(f,"\t%zu",n)>0,"stride");
            check(fprintf(f,"\t%lld\t%zu",offset,size)>0,"extent");
            for(int i=0;i<4;i++) check(fprintf(f,"\t%s",t->src[i]?t->src[i]->name:"")>0,"source");
            check(fputc('\n',f)!=EOF,"index row");
            return true;
        } catch(...) {
            self.failed=true;
            return false;
        }
    }
};
int main(int argc,char** argv) try{
    check(argc==5 || argc==6,"adapter GGUF CPU_DLL CUDA_DLL width [CUDA_BIN]");
    check(SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32|LOAD_LIBRARY_SEARCH_USER_DIRS),"loader");
    std::filesystem::path runtime;
    if (argc==6) {
        runtime=argv[5];
    } else {
        const wchar_t *toolkit=_wgetenv(L"CUDA_PATH");
        check(toolkit && *toolkit,"set CUDA_PATH or pass CUDA_BIN");
        runtime=std::filesystem::path(toolkit)/L"bin";
    }
    check(runtime.is_absolute() && AddDllDirectory(runtime.c_str())!=nullptr,"CUDA runtime directory");
    _setmode(_fileno(stdin),_O_BINARY); _setmode(_fileno(stdout),_O_BINARY);
    int width=atoi(argv[4]);check(width==3072||width==5632,"wrong width");
    check(ggml_backend_load(argv[2])&&ggml_backend_load(argv[3]),"backend registration");
    llama_backend_init();
    auto dev=ggml_backend_dev_by_name("CUDA0");
    check(dev&&ggml_backend_dev_type(dev)==GGML_BACKEND_DEVICE_TYPE_GPU,"CUDA0 missing");
    ggml_backend_dev_props prop{};ggml_backend_dev_get_props(dev,&prop);
    const char* expected=getenv("MOENET_COORDINATOR_PCI");
    check(expected&&prop.device_id&&!strcmp(prop.device_id,expected)&&strstr(ggml_backend_dev_description(dev),"RTX 5090"),"wrong GPU");
    ggml_backend_dev_t devices[]={dev,nullptr};
    auto mp=llama_model_default_params();mp.devices=devices;mp.n_gpu_layers=-1;
    mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;mp.use_extra_bufts=false;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.load_mtp=true;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> m(llama_model_load_from_file(argv[1],mp),llama_model_free);
    check(m&&llama_model_n_layer_nextn(m.get())==1&&llama_model_n_embd_nextn(m.get())==width&&llama_vocab_n_tokens(llama_model_get_vocab(m.get()))==262144,"wrong MTP checkpoint");
    auto cp=llama_context_default_params();cp.ctx_type=LLAMA_CONTEXT_TYPE_MTP;cp.n_ctx=4096;
    cp.n_batch=cp.n_ubatch=16;cp.n_threads=cp.n_threads_batch=2;cp.n_rs_seq=0;cp.ctx_other=nullptr;
    cp.offload_kqv=cp.op_offload=true;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    Trace trace;
    trace.open();
    cp.cb_eval=Trace::tensor;
    cp.cb_eval_user_data=&trace;
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(m.get(),cp),llama_free);
    check(bool(ctx),"MTP context");
    llama_set_embeddings_nextn(ctx.get(),true,true);
    std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()),llama_batch_ext_free);
    check(bool(batch),"MTP batch");
    auto add=[&](int token,int pos,const float *hidden,bool logits){
        int i=llama_batch_ext_add_token(batch.get(),0,token);
        check(i>=0&&llama_batch_ext_set_pos(batch.get(),i,&pos)&&llama_batch_ext_set_output_logits(batch.get(),i,logits)
            &&llama_batch_ext_set_embd_state(batch.get(),i,{hidden,1,size_t(width)}),"MTP row");
    };
    auto run=[&](){trace.step++;trace.node=-1;check(llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get())==0,"decode");llama_synchronize(ctx.get());check(!trace.failed && !fflush(trace.index) && !fflush(trace.data),"trace failed");};
    std::vector<float> carry(width);
    const int rounds=word();check(rounds>=1&&rounds<=256,"rounds");
    int pos=0;
    for(int r=0;r<rounds;r++){
        int rows=word(),depth=word(),pending=word();check(rows>=1&&rows<=16&&depth>=1&&depth<=7&&pos+rows+depth<=4096,"range");
        std::vector<int> tokens(rows);std::vector<float> states(rows*width);
        check(fread(tokens.data(),4,tokens.size(),stdin)==tokens.size()&&fread(states.data(),4,states.size(),stdin)==states.size(),"fixture");
        llama_batch_ext_clear(batch.get());
        for(int i=0;i<rows;i++)add(tokens[i],pos+i,i?states.data()+(i-1)*width:carry.data(),false);
        run();pos+=rows;
        memcpy(carry.data(),states.data()+(rows-1)*width,width*4);
        auto mem=llama_get_memory(ctx.get());check(llama_memory_seq_pos_max(mem,0)==pos-1,"committed end");
        const float* state=carry.data();
        for(int i=0;i<depth;i++){
            llama_batch_ext_clear(batch.get());add(pending,pos+i,state,true);run();
            state=llama_get_embeddings_nextn_ith(ctx.get(),0);
            const float* logits=llama_get_logits_ith(ctx.get(),0);
            check(state&&logits,"missing outputs");
            float top=-INFINITY,second=-INFINITY;
            for(int j=0;j<262144;j++){
                float x=logits[j];check(std::isfinite(x),"invalid logit");
                if(x>top){second=top;top=x;pending=j;}else if(x>second)second=x;
            }
            send(&pending,1);send(&top,1);send(&second,1);send(state,width);
        }
        check(llama_memory_seq_rm(mem,0,pos,-1)&&llama_memory_seq_pos_max(mem,0)==pos-1,"MTP rollback");
    }
    return 0;
} catch(const std::exception &e){fprintf(stderr,"adapter error: %s\n",e.what());return 1;}
