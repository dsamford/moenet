#pragma once
// The coordinator's models (coordinator.hpp) on llama.cpp's public C ABI. Included by decode.cpp.

struct LlamaFirst final : moenet_native::FirstBlocks {
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx{nullptr,llama_free};
    // The ring takes rollback over for a whole request that sends ahead.
    bool ahead=false;
    moenet_native::StateRing ring;

    LlamaFirst(llama_model *model,const llama_context_params &cp) {
        moenet_phase(1);
        ctx.reset(llama_init_from_model(model,cp));
        require(ctx && llama_n_ctx(ctx.get())==cp.n_ctx && llama_n_rs_seq(ctx.get())==cp.n_rs_seq,
                "cannot initialize split coordinator context");
        if(moenet_native::send_ahead()) moenet_native::StateRing::reserve(ctx.get());
    }
    llama_memory_t memory() const {return llama_get_memory(ctx.get());}
    int end() const override {return llama_memory_seq_pos_max(memory(),0)+1;}
    void clear() override {llama_memory_clear(memory(),true); ahead=false;}
    bool trim(int pos) override {return llama_memory_seq_rm(memory(),0,pos,-1) && end()==pos;}
    bool seed(int count,int tile) override {return moenet_seed_prefix_rows(ctx.get(),count,tile);}
    size_t cache_bytes() const override {return moenet_cache_bytes(ctx.get());}
    size_t compute_bytes() const override {return moenet_compute_bytes(ctx.get());}
    void begin_ahead(int first,int last) override {ahead=true; ring.restart(first,last);}
    void end_ahead() override {ahead=false;}
    void run(const int32_t *xs,int pos,int rows,float *streams) override {
        if(ahead) ring.prepare(ctx.get(),pos);
        require(end()==pos,"stale coordinator head state");
        std::vector<int8_t> logits(rows,0);
        llama_batch batch{};
        batch.n_tokens=rows;
        batch.token=const_cast<llama_token *>(xs);
        batch.logits=logits.data();
        moenet_phase(1);
        moenet_batch(pos,rows,nullptr,streams);
        require(llama_decode(ctx.get(),batch)==0,"target head decode failed");
        llama_synchronize(ctx.get());
        require(moenet_captured() && end()==pos+rows,"target head incomplete");
        if(ahead) ring.decoded(pos,rows);
    }
};

// Bind to the CUDA backend already selected by the strict PCI check. The
// backend owns all buffers referenced by its captured MTP graphs.
struct NativeDraft {
    using Open=bool (*)(int,const char *);
    using OpenWide=bool (*)(int,const char *,int);
    using Take=bool (*)(int *,int *);
    using Counts=bool (*)(unsigned *);
    using Close=void (*)();
    Take take=nullptr;
    Counts counts=nullptr;
    Close close=nullptr;
    unsigned proposals=0;
    explicit NativeDraft(const char *file,int rows) {
        const char *mode=std::getenv("MOENET_CUDA_DRAFT");
        if(!mode) return;
#ifdef _WIN32
        const char *device=std::getenv("MOENET_STRICT_GPU");
        require(device && std::strncmp(device,"CUDA",4)==0 && std::getenv("MOENET_COORDINATOR_PCI")
            && std::strcmp(mode,"native-q8")==0,"native draft requires a CUDA coordinator");
        auto lib=GetModuleHandleW(L"ggml-cuda.dll");
        require(lib!=nullptr,"CUDA draft module unavailable");
        const auto open=reinterpret_cast<Open>(GetProcAddress(lib,"moenet_draft_open"));
        take=reinterpret_cast<Take>(GetProcAddress(lib,"moenet_draft_take"));
        counts=reinterpret_cast<Counts>(GetProcAddress(lib,"moenet_draft_counts"));
        close=reinterpret_cast<Close>(GetProcAddress(lib,"moenet_draft_close"));
        require(open && take && counts && close,"CUDA backend lacks native draft nodes");
        const int index=std::stoi(device+4);
        if(rows>16) {
            const auto wide=reinterpret_cast<OpenWide>(GetProcAddress(lib,"moenet_draft_open_v2"));
            require(wide && wide(index,file,rows),"wide native draft unavailable or failed to load");
        } else require(open(index,file),"native draft load failed");
#else
        throw std::runtime_error("native CUDA draft requires the Windows coordinator");
#endif
    }
    NativeDraft(const NativeDraft &)=delete;
    ~NativeDraft() {if(close) close();}
    void reset() {
        proposals=0;
        if(counts) require(counts(nullptr),"cannot reset CUDA draft evidence");
    }
    void evidence(std::ostream &out,int committed) const {
        if(!counts) return;
        unsigned n[2]{};
        require(counts(n) && n[1]==proposals && n[0]==proposals+committed,
            "CUDA projection counts disagree with committed and proposed rows");
        out<<"\"cudaDraftStats\":{\"inputRows\":"<<n[0]<<",\"outputRows\":"<<n[1]<<"},";
    }
};

struct LlamaDraft final : moenet_native::DraftModel {
    NativeDraft native;
    using Model=std::unique_ptr<llama_model,decltype(&llama_model_free)>;
    using Context=std::unique_ptr<llama_context,decltype(&llama_free)>;
    using Batch=std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)>;
    Model model{nullptr,llama_model_free};
    Context ctx{nullptr,llama_free};
    Batch batch{nullptr,llama_batch_ext_free};
    size_t width=0;
    int n_vocab=0;

    LlamaDraft(const char *file, llama_context *target, llama_model_params mp, llama_context_params cp) : native(file,int(cp.n_batch)) {
        mp.load_mtp=true;
        model.reset(llama_model_load_from_file(file,mp));
        require(model && llama_model_n_layer_nextn(model.get())==1,"expected a single Nano MTP block");
        const auto *trunk=llama_get_model(target);
        const int dim=llama_model_n_embd_nextn(trunk);
        require(dim==moenet_native::hidden_width && llama_model_n_embd_nextn(model.get())==dim,"MTP hidden width mismatch");
        const auto *a=llama_model_get_vocab(trunk), *b=llama_model_get_vocab(model.get());
        n_vocab=llama_vocab_n_tokens(a);
        require(n_vocab==llama_vocab_n_tokens(b),"MTP vocabulary size mismatch");
        for(int i=0;i<n_vocab;i++) {
            require(std::strcmp(llama_vocab_get_text(a,i),llama_vocab_get_text(b,i))==0 &&
                    llama_vocab_is_eog(a,i)==llama_vocab_is_eog(b,i),"MTP token ID mismatch");
        }
        width=dim;
        cp.ctx_type=LLAMA_CONTEXT_TYPE_MTP;
#ifdef MOENET_FLASH
        // A causal commit still receives the whole confirmed token batch.
        // llama.cpp splits its embedding states into ordered microbatches.
        cp.n_ubatch=moenet_native::flash_mtp_rows(cp.n_ctx,cp.n_ubatch);
#endif
        cp.n_rs_seq=0;
        cp.ctx_other=target;
        ctx.reset(llama_init_from_model(model.get(),cp));
        require(ctx!=nullptr,"MTP context failed");
#ifdef MOENET_FLASH
        require(llama_n_ubatch(ctx.get())==cp.n_ubatch,"unexpected Flash MTP microbatch size");
#endif
        batch.reset(llama_batch_ext_init(ctx.get()));
        require(batch!=nullptr,"MTP batch failed");
        llama_set_embeddings_nextn(ctx.get(),true,true);
    }
    llama_memory_t memory() const {return llama_get_memory(ctx.get());}
    int end() const override {return llama_memory_seq_pos_max(memory(),0)+1;}
    void clear() override {llama_memory_clear(memory(),true);}
    bool trim(int pos) override {return llama_memory_seq_rm(memory(),0,pos,-1) && end()==pos;}
    bool seed(int count,int tile) override {return moenet_seed_prefix_rows(ctx.get(),count,tile);}
    size_t cache_bytes() const override {return moenet_cache_bytes(ctx.get());}
    size_t compute_bytes() const override {return moenet_compute_bytes(ctx.get());}
    size_t weight_bytes() const override {return llama_model_size(model.get());}
    int most_rows() const override {return int(llama_n_ubatch(ctx.get()));}
    const char *kernels() const override {return native.take?"native-q8":"ggml";}
    void start_request() override {native.reset();}
    void evidence(std::ostream &out,int committed) const override {native.evidence(out,committed);}

    void add(llama_token token,llama_pos pos,const float *h,bool logits) {
        auto *b=batch.get();
        const int i=llama_batch_ext_add_token(b,0,token);
        require(i>=0 && h && llama_batch_ext_set_pos(b,i,&pos) &&
            llama_batch_ext_set_output_logits(b,i,logits) &&
            llama_batch_ext_set_embd_state(b,i,{h,1,width}),"invalid MTP input");
    }
    void run(bool wait) {
        require(llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get())==0,"MTP decode failed");
        if(wait) finish();
    }
    void finish() override {llama_synchronize(ctx.get());}
    void commit(const int32_t *xs,const float *first,const float *rest,int pos,int rows,bool wait) override {
        llama_batch_ext_clear(batch.get());
        for(int j=0;j<rows;j++) add(xs[j],pos+j,j==0?first:rest+(j-1)*width,false);
        run(wait);
    }
    // Every prediction must consume the single native projection result before
    // scheduling the next MTP row. The Q8 graph omits full logits, so there is
    // no CPU fallback after a failed take.
    Guess guess(int32_t token,int pos,const float *h) override {
        llama_batch_ext_clear(batch.get());
        add(token,pos,h,true);
        run(true);
        int pick=0,gap=0;
        if(native.take) {
            require(native.take(&pick,&gap) && pick>=0 && pick<n_vocab,"invalid CUDA MTP prediction");
            ++native.proposals;
            return {pick,gap};
        }
        const auto *logits=llama_get_logits_ith(ctx.get(),0);
        require(logits!=nullptr,"missing MTP logits");
        float top=-INFINITY,second=-INFINITY;
        for(int t=0;t<n_vocab;t++) {
            const float score=logits[t];
            require(std::isfinite(score),"nonfinite MTP prediction");
            if(score>top){second=top;top=score;pick=t;}
            else if(score>second) second=score;
        }
        gap=int(std::lround(1000.0*std::min(100.0f,top-second)));
        return {pick,gap};
    }
    void state(float *h) override {
        const auto *next=llama_get_embeddings_nextn_ith(ctx.get(),0);
        require(next!=nullptr,"missing MTP state");
        std::copy_n(next,width,h);
    }
};
