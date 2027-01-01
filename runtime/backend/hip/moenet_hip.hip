// The HIP backend for AMD cards. The arithmetic is specified in
// ../moenet_backend.h, the kernels are in kernels.h.
#include "expert-split.hpp"
#include "kernels.h"
#define MNB_OBSERVE_HIP 1
#include "../expert-observer.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <thread>

// Work memory for one attention step. Only the CPU stand-in uses less, to split the attention of small models too.
#ifndef MNB_ATTENTION_BYTES
#define MNB_ATTENTION_BYTES (64u<<20)
#endif

namespace {
thread_local std::string global_error;
void need(bool ok,const char *why) {if(!ok) throw std::runtime_error(why);}
void hip(hipError_t e,const char *what) {
    if(e!=hipSuccess) throw std::runtime_error(std::string(what)+": "+hipGetErrorString(e));
}

// Starts a kernel. The launch macro is a statement, so failures come from the last error.
template<class... P,class... A> void start(void (*kernel)(P...),dim3 grid,uint32_t threads,hipStream_t stream,const char *what,A... args) {
    (void)hipGetLastError();
    hipLaunchKernelGGL(kernel,grid,dim3(threads),0,stream,args...);
    hip(hipGetLastError(),what);
}

// Restore the owner device even when the helper throws.
struct PeerScope {
    int owner;
    PeerScope(int from,int to):owner(from) {hip(hipSetDevice(to),"cannot select HIP peer");}
    void restore() {hip(hipSetDevice(owner),"cannot restore HIP owner"); owner=-1;}
    ~PeerScope() {if(owner>=0) (void)hipSetDevice(owner);}
};

struct Memory { // device memory
    void *p=nullptr;
    uint64_t bytes=0;
    Memory()=default;
    explicit Memory(uint64_t n):bytes(n) {if(n) hip(hipMalloc(&p,n),"cannot allocate device memory");}
    ~Memory() {if(p) (void)hipFree(p);}
    Memory(Memory &&o) noexcept:p(o.p),bytes(o.bytes) {o.p=nullptr; o.bytes=0;}
    Memory &operator=(Memory &&o) noexcept {std::swap(p,o.p); std::swap(bytes,o.bytes); return *this;}
    template<class T> T *as() const {return static_cast<T *>(p);}
    float *f() const {return as<float>();}
};

// Only the general quantizer scratch is shared by the two branches of
// decode. Keep a second copy for the routed path. No KV or weights here.
struct ExpertLane {
    hipStream_t stream=nullptr;
    // A decode can enqueue all layers before waiting for the final copy.
    // Avoid re-recording an event that could still be in flight.
    struct Barrier {hipEvent_t input=nullptr,done=nullptr;};
    std::vector<Barrier> barriers;
    Memory codes,scales;
    bool issuing=false;
    void open(uint64_t bytes,const std::vector<mnb_layer> &layers) {
        codes=Memory(bytes);
        scales=Memory(bytes/32*4);
        hip(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking),"cannot create HIP expert queue");
        barriers.resize(layers.size());
        for(size_t i=0;i<layers.size();++i) if(layers[i].ffn==MNB_FFN_ROUTED) {
            hip(hipEventCreateWithFlags(&barriers[i].input,hipEventDisableTiming),"cannot create HIP expert input event");
            hip(hipEventCreateWithFlags(&barriers[i].done,hipEventDisableTiming),"cannot create HIP expert output event");
        }
    }
    ~ExpertLane() {
        if(stream) (void)hipStreamSynchronize(stream);
        for(const auto &b: barriers) {
            if(b.done) (void)hipEventDestroy(b.done);
            if(b.input) (void)hipEventDestroy(b.input);
        }
        if(stream) (void)hipStreamDestroy(stream);
    }
};
struct Pinned { // host memory the card can copy from
    void *p=nullptr;
    uint64_t bytes=0;
    // Kernels may access coherent memory themselves.
    explicit Pinned(uint64_t n,unsigned flags=hipHostMallocDefault):bytes(n) {hip(hipHostMalloc(&p,n,flags),"cannot allocate pinned memory");}
    ~Pinned() {if(p) (void)hipHostFree(p);}
    Pinned(const Pinned &)=delete;
    Pinned &operator=(const Pinned &)=delete;
};

// Points in time on a queue, for measurements only.
struct Marks {
    std::vector<hipEvent_t> e;
    void open(size_t n) {for(size_t i=0;i<n;i++) {hipEvent_t v=nullptr; hip(hipEventCreate(&v),"cannot create a time mark"); e.push_back(v);}}
    void set(size_t i,hipStream_t q) const {if(!e.empty()) hip(hipEventRecord(e[i],q),"cannot set a time mark");}
    double between(size_t a,size_t b) const {float ms=0; hip(hipEventElapsedTime(&ms,e[a],e[b]),"cannot read a time mark"); return ms;}
    Marks()=default;
    Marks(const Marks &)=delete;
    Marks &operator=(const Marks &)=delete;
    ~Marks() {for(auto v: e) (void)hipEventDestroy(v);}
};
// Waits without sleeping: the waits here are far below a millisecond.
constexpr unsigned coherent=hipHostMallocCoherent|hipHostMallocMapped,to_host=hipEventDisableTiming|hipEventReleaseToSystem;
void spin(hipEvent_t e) {
    hipError_t r;
    while((r=hipEventQuery(e))==hipErrorNotReady) {}
    hip(r,"device failure");
}

struct Weight {
    uint32_t type=0;
    uint64_t k=0,n=0,m=0,tiles=0;
    Memory data,scale;
    bool codes() const {return type==MNB_Q8_0 || type==MNB_MXFP4;}
};

template<class F> void parallel(uint64_t n,int threads,F f) {
    std::vector<std::thread> pool;
    const uint64_t parts=std::min<uint64_t>(n,uint64_t(threads));
    for(uint64_t i=1;i<parts;i++) pool.emplace_back([=]{for(uint64_t j=n*i/parts;j<n*(i+1)/parts;j++) f(j);});
    for(uint64_t j=0;j<(parts?n/parts:0);j++) f(j);
    for(auto &t: pool) t.join();
}

// By mk::Path, slowest first. dot-wave comes after dot in the list of a card, so it only runs when named.
constexpr int PATHS=4;
const char *path_name[PATHS]={"baseline","dot-wave","dot","matrix"};
struct Probe {uint32_t features=0,wave=0; std::string paths;};

// Runs a small kernel to see what this card's code object was built with.
// Fails when the library holds no code for the card.
Probe probe(int index) {
    hip(hipSetDevice(index),"cannot select the device");
    Memory out(8);
    start(mk::probe_kernel,dim3(1),1,nullptr,"no code for this card in the library",out.as<uint32_t>());
    uint32_t v[2]={0,0};
    hip(hipMemcpy(v,out.p,8,hipMemcpyDeviceToHost),"cannot read from the device");
    Probe r{v[0],v[1],""};
    for(int i=PATHS-1;i>=0;i--) if(i==mk::BASELINE || (v[0]&(i==mk::MATRIX?2u:1u))) r.paths+=std::string(r.paths.empty()?"":",")+path_name[i];
    return r;
}
}

struct mnb_device {
    std::string error;
    int index=0,path=0,threads=1;
    uint32_t units=0; // compute units
    hipStream_t stream=nullptr;
    ~mnb_device() {if(stream) {(void)hipSetDevice(index); (void)hipStreamDestroy(stream);}}
    void wait() const {hip(hipStreamSynchronize(stream),"device failure");}
};

struct mnb_segment {
    struct Layer {
        mnb_layer l{};
        std::map<std::string,Weight> w;
        Memory key,value,index;  // binary16 attention caches
        Memory state,ring;       // recurrent state after e rows is in slot e % slots
        const Weight &at(const std::string &name) const {
            const auto i=w.find(name);
            if(i==w.end()) throw std::runtime_error("missing tensor "+name);
            return i->second;
        }
        const float *f(const std::string &name) const {
            const auto &v=at(name);
            need(v.type==MNB_F32,"small tensor not converted");
            return v.data.f();
        }
    };
    mnb_device *dev=nullptr;
    mnb_segment_desc d{};
    std::vector<mnb_layer> layers;
    std::vector<Layer> L;
    uint32_t end=0,base=0,floor=0;
    bool ready=false,failed=false;
    uint32_t slots=0,columns=0,piece=0; // piece: rows of an attention step at once
    uint64_t U=0; // values of one recurrent row before the convolution

    // Scratch. Named by what they hold in a decode.
    Memory X,a,q,f,y,h,z,low,part,jobs_h,codes,scales,ids,weights,groups,order,bits,starts,given; // see allocate()
    Memory a_codes,a_scales,q_codes,q_scales,f_codes,f_scales;
    Memory u,m,gate,alpha,beta,o,keys,values,index_keys,iq,iw,score,chosen,counts,logit,share;
    std::unique_ptr<Pinned> host;
    // One optional helper on a second physical GPU in this process. Only
    // split projections and their per-batch scratch are allocated there.
    std::unique_ptr<mnb_segment> peer;
    int32_t moved_block=-1;
    uint32_t first_moved=0;
    mutable mnb::ExpertObserver observer;
    std::unique_ptr<Pinned> split_ids;
    // Experts of some blocks on other cards, see mnb_place_experts_v1.
    struct Place {
        std::vector<int32_t> slots;
        mnb_helpers helpers{}; // of this block: a border layer has others than the rest
        Memory table;
        Marks marks; // start, sent, own experts done, all products there
        uint32_t rows=0;
    };
    mutable std::map<int32_t,Place> places;
    struct Exchange {
        Pinned ids,latent,numbers,products;
        hipEvent_t sent=nullptr,back=nullptr;
        bool pending=false; // `products` may still be read
        Exchange(uint64_t J,uint64_t T,uint64_t D):ids(J*4,coherent),latent(T*D*4,coherent),numbers(J*4,coherent),products(J*D*4,coherent) {
            hip(hipEventCreateWithFlags(&sent,to_host),"cannot create an event");
            try {hip(hipEventCreateWithFlags(&back,to_host),"cannot create an event");}
            catch(...) {(void)hipEventDestroy(sent); throw;}
        }
        ~Exchange() {for(auto e: {sent,back}) if(e) (void)hipEventDestroy(e);}
    };
    std::unique_ptr<Exchange> exchange;
    // The second machine of a border layer asks the host for the router's choice, see mnb_border_choice_v1.
    struct Choice {
        mnb_choice_fn ask=nullptr;
        void *context=nullptr;
        std::unique_ptr<Pinned> ids,weights; // read by a kernel until the decode ends
    };
    mutable Choice choice; // of the first block
    // The first machine: router and input projection of the block behind the last one, see mnb_border_bind_v1.
    struct Border {
        Layer l;
        Memory frame; // residuals from the host. X keeps the exact ones.
        std::unique_ptr<Pinned> ids,weights,latent;
        hipEvent_t done=nullptr;
        uint32_t rows=0; // of the last decode, whose result is in X. 0: nothing to route
        ~Border() {if(done) (void)hipEventDestroy(done);}
    };
    std::unique_ptr<Border> border;
    std::unique_ptr<ExpertLane> lane;
    mutable bool report_overlap=false;

    // One host thread submits both branches. A queued kernel retains its
    // actual stream and scratch pointers, independent of later submissions.
    bool issuing() const {return lane && lane->issuing;}
    hipStream_t queue() const {return issuing()?lane->stream:dev->stream;}
    void fence() const {hip(hipStreamSynchronize(queue()),"device failure");}

    ~mnb_segment() {
        lane.reset(); // also drain a failed submission before freeing scratch
        if(peer) {
            (void)hipSetDevice(peer->dev->index);
            (void)hipStreamSynchronize(peer->dev->stream);
            peer.reset();
            (void)hipSetDevice(dev->index);
        }
    }

    void bind_peer(mnb_device *other,int32_t block,uint32_t first) {
        need(!ready && !peer && other && other->index!=dev->index && dev->path==other->path,"invalid HIP peer");
        need(mnb::split_geometry(d,first) && uint64_t(d.experts_used)*d.max_rows<=mk::MAX_JOBS,"unsupported HIP split geometry");
        for(const auto &l: L) need(l.w.empty(),"bind the HIP peer before uploading");
        const auto &desc=layer(block).l;
        need(desc.ffn==MNB_FFN_ROUTED,"cannot split a dense layer");
        moved_block=block;
        first_moved=first;
        peer=std::make_unique<mnb_segment>();
        peer->dev=other;
        peer->d=d;
        peer->L.emplace_back();
        peer->L.back().l=desc;
    }

    void allocate_products() {
        const uint64_t J=uint64_t(d.max_rows)*d.experts_used,K=std::max(d.expert_width,d.latent);
        part=Memory(J*d.latent*4); jobs_h=Memory(J*d.expert_width*4);
        ids=Memory(J*4); order=Memory(J*4); groups=Memory(groups_bytes(J));
        codes=Memory(J*K); scales=Memory(J*K/8);
        host=std::make_unique<Pinned>(J*d.latent*4);
        ready=true;
    }

    Layer &layer(int32_t block) {
        for(auto &l: L) if(l.l.block==block) return l;
        throw std::runtime_error("unknown block");
    }
    std::vector<Memory *> scratch() {
        return {&X,&a,&q,&f,&y,&h,&z,&low,&a_codes,&a_scales,&q_codes,&q_scales,&f_codes,&f_scales,&part,&jobs_h,&codes,&scales,&ids,&weights,&groups,&order,&bits,&starts,&given,
                &u,&m,&gate,&alpha,&beta,&o,&keys,&values,&index_keys,&iq,&iw,&score,&chosen,&counts,&logit,&share};
    }

    static uint64_t groups_bytes(uint64_t n) {return 16+n*sizeof(mk::Group);}

    void allocate() {
        const uint64_t T=d.max_rows,E=d.width;
        bool attention=false,recurrent=false,routed=false;
        uint64_t K=E; // widest quantized input of a row
        const auto wide=[&](uint64_t n) {K=std::max(K,n);};
        for(const auto &l: layers) {
            attention|=l.mixer==MNB_MIXER_ATTENTION; recurrent|=l.mixer==MNB_MIXER_RECURRENT; routed|=l.ffn==MNB_FFN_ROUTED;
            if(l.ffn==MNB_FFN_DENSE) wide(d.dense_width);
        }
        if(attention) wide(uint64_t(d.heads)*d.head_dim);
        if(recurrent) wide(uint64_t(d.rnn_heads)*d.rnn_value);
        if(routed) {wide(d.expert_width); wide(d.latent);}
        const uint64_t J=routed || border?T*d.experts_used:T,wide_rows=std::max(T*K,routed?J*d.expert_width:0);
        X=Memory(T*E*d.streams*4); a=Memory(T*E*4); q=Memory(T*E*4); f=Memory(T*E*4); y=Memory(T*E*4);
        h=Memory(T*K*4);
        codes=Memory(wide_rows); scales=Memory(wide_rows/32*4);
        a_codes=Memory(T*E); a_scales=Memory(T*E/8); f_codes=Memory(T*E); f_scales=Memory(T*E/8);
        // Groups for 1..max_rows consecutive rows, each table at rows * stride.
        const uint64_t stride=groups_bytes((T+15)/16);
        given=Memory((T+1)*stride);
        std::vector<uint8_t> tables((T+1)*stride);
        for(uint64_t rows=1;rows<=T;rows++) {
            auto *g=reinterpret_cast<mk::Groups *>(tables.data()+rows*stride);
            g->count=int32_t((rows+15)/16);
            for(int i=0;i<g->count;i++) g->g[i]={0,i*16,int32_t(std::min<uint64_t>(16,rows-uint64_t(i)*16))};
        }
        hip(hipMemcpy(given.p,tables.data(),tables.size(),hipMemcpyHostToDevice),"cannot write to the device");
        if(routed) {
            const char *mode=std::getenv("MOENET_EXPERT_OVERLAP");
            if(mode && std::strcmp(mode,"1")==0) {
                lane=std::make_unique<ExpertLane>();
                const char *proof=std::getenv("MNB_CHECK_HIP_OVERLAP");
                report_overlap=proof && std::strcmp(proof,"1")==0;
                lane->open(wide_rows,layers);
                if(peer) {
                    split_ids=std::make_unique<Pinned>(J*sizeof(int32_t));
                    PeerScope scope(dev->index,peer->dev->index);
                    peer->split_ids=std::make_unique<Pinned>(J*sizeof(int32_t));
                    scope.restore();
                }
            }
            part=Memory(J*d.latent*4); jobs_h=Memory(J*d.expert_width*4);
            order=Memory(J*4); groups=Memory(groups_bytes(J));
        }
        if(routed || border) {
            q_codes=Memory(T*E); q_scales=Memory(T*E/8); low=Memory(T*d.latent*4);
            // In parallel mode reuse the dead router logits for latent_up.
            z=Memory(T*std::max({d.latent,d.experts,lane?d.width:0u})*4);
            ids=Memory(J*4); weights=Memory(J*4);
            if(routed && J>mk::MAX_JOBS) {bits=Memory(uint64_t(d.experts)*((T+31)/32)*4); starts=Memory(uint64_t(d.experts)*4);}
        }
        if(choice.ask) {choice.ids=std::make_unique<Pinned>(J*4,coherent); choice.weights=std::make_unique<Pinned>(J*4,coherent);}
        if(border) {
            border->frame=Memory(X.bytes);
            border->ids=std::make_unique<Pinned>(J*4,coherent); border->weights=std::make_unique<Pinned>(J*4,coherent);
            border->latent=std::make_unique<Pinned>(T*d.latent*4,coherent);
            hip(hipEventCreateWithFlags(&border->done,to_host),"cannot create an event");
        }
        if(recurrent) {
            const uint64_t H=d.rnn_heads,V=d.rnn_value;
            u=Memory(T*U*4); m=Memory(T*U*4); gate=Memory(T*H*V*4); alpha=Memory(T*H*4); beta=Memory(T*H*d.rnn_steps*4); o=Memory(T*H*V*4);
        }
        if(attention) {
            const uint64_t most=std::min(d.index_top_k,d.capacity),A=uint64_t(d.heads)*d.head_dim;
            keys=Memory(T*d.head_dim*4); values=Memory(T*d.head_dim*4); index_keys=Memory(T*d.index_dim*4);
            iq=Memory(T*d.index_heads*d.index_dim*4); iw=Memory(T*d.index_heads*4);
            // MNB_ATTENTION_BYTES each for the scores and the shares, but never less than 16 rows.
            const uint64_t wide_heads=(d.heads+7)/8*8;
            piece=uint32_t(std::min(T,std::max<uint64_t>(16,MNB_ATTENTION_BYTES/4/std::max<uint64_t>(d.capacity,wide_heads*most))));
            attention_steps(piece);
            if(o.bytes<T*A*4) o=Memory(T*A*4);
        }
        host=std::make_unique<Pinned>(T*E*d.streams*4);
        if(!places.empty()) {
            exchange=std::make_unique<Exchange>(J,T,d.latent);
            const bool timed=std::getenv("MOENET_EXPERT_TIMES")!=nullptr;
            for(auto &p: places) {
                p.second.table=Memory(d.experts*4);
                hip(hipMemcpy(p.second.table.p,p.second.slots.data(),d.experts*4,hipMemcpyHostToDevice),"cannot write to the device");
                if(timed) p.second.marks.open(4);
            }
        }
    }

    void attention_steps(uint64_t rows) {
        const uint64_t most=std::min(d.index_top_k,d.capacity);
        if(d.capacity>d.index_top_k) score=Memory(rows*d.capacity*4+16);
        chosen=Memory(rows*most*4); counts=Memory(rows*4); logit=Memory(rows*d.heads*most*4); share=Memory(rows*most*((d.heads+7)/8*8)*4);
    }

    // ---- launching ----
    template<class... P,class... A> void launch(void (*kernel)(P...),dim3 grid,uint32_t threads,A... args) const {
        start(kernel,grid,threads,queue(),"cannot start a kernel",args...);
    }
    // Blocks of 256 threads for n independent elements; the kernels loop over the rest.
    dim3 blocks(uint64_t n) const {return dim3(uint32_t(std::min<uint64_t>((n+255)/256,uint64_t(dev->units)*8)));}

    const mk::Groups *consecutive(uint32_t rows) const {
        return reinterpret_cast<const mk::Groups *>(given.as<uint8_t>()+rows*groups_bytes((d.max_rows+15)/16));
    }
    // Rows as codes with their scales. a == NULL: not made yet.
    struct Codes {int8_t *a=nullptr; float *d=nullptr;};
    Codes own() const {
        if(issuing()) return {lane->codes.as<int8_t>(),lane->scales.f()};
        return {codes.as<int8_t>(),scales.f()};
    }
    Codes quantize(const float *x,uint32_t rows,uint64_t k,bool activate=false) const {
        const dim3 grid=blocks(uint64_t(rows)*(k/32));
        const Codes target=own();
        activate?launch(mk::codes_kernel<true>,grid,256,x,target.a,target.d,rows,uint32_t(k),d.relu_clamp):
                 launch(mk::codes_kernel<false>,grid,256,x,target.a,target.d,rows,uint32_t(k),d.relu_clamp);
        return target;
    }
    // y[row][ld] = W x. x is NULL when only the codes are needed.
    struct Out {const Weight *w; float *y; uint64_t ld; const float *x; Codes c;};
    // The products among them that take codes. jobs: the most groups there can be.
    void product(const std::vector<Out> &outs,const mk::Groups *g,uint64_t jobs,const int32_t *rows,uint32_t divide) const {
        for(const uint32_t type: {uint32_t(MNB_Q8_0),uint32_t(MNB_MXFP4)}) {
            mk::Product p{g,rows,divide,0,0,1,16,{}};
            const auto run=[&] {
                if(!p.parts) return;
                const dim3 grid(uint32_t(std::min<uint64_t>(jobs*p.tiles,uint64_t(dev->units)*4)));
                const bool q8=type==MNB_Q8_0;
                if(dev->path==mk::MATRIX) q8?launch(mk::matrix_kernel<8>,grid,256,p):launch(mk::matrix_kernel<4>,grid,256,p);
                else if(dev->path==mk::DOT || dev->path==mk::DOT_WAVE) {
                    if(dev->path==mk::DOT_WAVE) {
                        const dim3 more(uint32_t(std::min<uint64_t>(jobs*p.tiles,uint64_t(dev->units)*16)));
                        q8?launch(mk::few_kernel<8>,more,64,p):launch(mk::few_kernel<4>,more,64,p);
                        p.least=mk::FEW+1;
                    }
                    q8?launch(mk::product_kernel<mk::DOT,8>,grid,256,p):launch(mk::product_kernel<mk::DOT,4>,grid,256,p);
                    p.least=1;
                }
                else q8?launch(mk::product_kernel<mk::BASELINE,8>,grid,256,p):launch(mk::product_kernel<mk::BASELINE,4>,grid,256,p);
                p.parts=p.tiles=0;
            };
            for(const auto &i: outs) if(i.w->type==type) {
                p.part[p.parts++]={i.w->data.as<uint8_t>(),i.w->scale.p,i.c.a,i.c.d,i.y,uint32_t(i.w->k/32),uint32_t(i.w->tiles),uint32_t(i.w->n),uint32_t(i.ld),p.tiles};
                p.tiles+=uint32_t(i.w->tiles);
                if(p.parts==mk::MAX_PARTS) run();
            }
            run();
        }
    }
    void floats(const Weight &w,const float *x,float *to,uint64_t ld,uint32_t rows) const {
        need(w.k%16==0,"this width of a float product is not supported");
        const dim3 grid(uint32_t((w.n+15)/16),(rows+15)/16);
        const uint32_t K=uint32_t(w.k),N=uint32_t(w.n),l=uint32_t(ld);
        const void *p=w.data.p;
        if(w.type==MNB_F32) launch(mk::float_kernel<0>,grid,256,p,x,to,K,N,rows,l);
        else if(w.type==MNB_F16) launch(mk::float_kernel<1>,grid,256,p,x,to,K,N,rows,l);
        else launch(mk::float_kernel<2>,grid,256,p,x,to,K,N,rows,l);
    }
    // Consecutive rows. Inputs without codes are quantized; at most one input may need that.
    void linear(uint32_t rows,std::vector<Out> outs) const {
        const float *made=nullptr;
        for(auto &i: outs) {
            if(!i.w->codes()) floats(*i.w,i.x,i.y,i.ld,rows);
            else if(!i.c.a) {
                need(!made || made==i.x,"two inputs to quantize");
                i.c=made?own():quantize(i.x,rows,i.w->k);
                made=i.x;
            }
        }
        product(outs,consecutive(rows),(rows+15)/16,nullptr,1);
    }
    void norm(const float *x,const float *w,const float *bias,float *to,uint32_t rows,uint64_t n) const {
        launch(mk::norm_kernel,dim3(rows),256,x,w,bias,to,uint32_t(n),bias?d.norm_eps:d.rms_eps);
    }
    void act(const float *x,float *to,uint64_t n) const {launch(mk::act_kernel,blocks(n),256,x,to,n,d.relu_clamp);}

    // ---- the parts of a block ----
    void read(const Layer &l,const char *w,const char *n,const Memory &to,const Memory &a,const Memory &s,uint32_t rows,const float *from=nullptr) const {
        const float *x=from?from:X.f();
        if(d.width>mk::MAX_ROW) launch(mk::row_kernel<false,mk::FLASH_ROW>,dim3(rows),256,x,l.f(w),l.f(n),to.f(),a.as<int8_t>(),s.f(),d.width,d.streams,d.rms_eps);
        else launch(mk::row_kernel<false>,dim3(rows),256,x,l.f(w),l.f(n),to.f(),a.as<int8_t>(),s.f(),d.width,d.streams,d.rms_eps);
    }
    void write(const Layer &l,const char *mix,const char *w,const float *from,const float *more,uint32_t rows) const {
        const uint64_t v=uint64_t(rows)*d.width;
        launch(mk::write_kernel,blocks(v),256,X.f(),l.f(mix),l.f(w),from,more,v,d.streams);
    }
    void cache(const Layer &l,uint32_t pos,uint32_t rows) const {
        const auto put=[&](const Memory &x,const Memory &to,uint32_t n) {
            launch(mk::cache_kernel,blocks(uint64_t(rows)*n),256,x.f(),to.as<uint16_t>(),pos,rows,n);
        };
        put(keys,l.key,d.head_dim); put(values,l.value,d.head_dim); put(index_keys,l.index,d.index_dim);
    }
    // Steps for `rows` rows from the batch's row `from` on, which is at position `pos`.
    void scores(const Layer &l,uint32_t pos,uint32_t rows,uint32_t from=0) const {
        const float *q=iq.f()+uint64_t(from)*d.index_heads*d.index_dim,*w=iw.f()+uint64_t(from)*d.index_heads;
        const uint32_t tile=d.index_heads>4?2:4;
        if(d.index_heads>4) launch(mk::score_kernel<8>,dim3((pos+rows+255)/256,(rows+tile-1)/tile),256,l.index.as<uint16_t>(),q,w,score.f(),pos,rows,d.index_heads,d.index_dim);
        else launch(mk::score_kernel<4>,dim3((pos+rows+255)/256,(rows+tile-1)/tile),256,l.index.as<uint16_t>(),q,w,score.f(),pos,rows,d.index_heads,d.index_dim);
    }
    void select(const Layer &l,uint32_t pos,uint32_t rows,uint32_t from=0) const {
        if(pos+rows>d.index_top_k) scores(l,pos,rows,from);
        launch(mk::select_kernel,dim3(rows),256,score.f(),chosen.as<int32_t>(),counts.as<int32_t>(),pos,rows,d.index_top_k);
    }
    // Q holds the queries of these rows; their value sums go to `to`
    void attend(const Layer &l,const float *Q,float *to,uint32_t pos,uint32_t rows) const {
        const uint32_t most=std::min(pos+rows,d.index_top_k);
        launch(mk::logit_kernel,dim3((most+255)/256,rows,(d.heads+mk::DOTS-1)/mk::DOTS),256,Q,l.key.as<uint16_t>(),chosen.as<int32_t>(),counts.as<int32_t>(),logit.f(),d.heads,d.head_dim,most);
        launch(mk::softmax_kernel,dim3(d.heads,rows),256,logit.f(),counts.as<int32_t>(),share.f(),d.heads,most);
        launch(mk::sums_kernel,dim3((d.head_dim+31)/32,(d.heads+7)/8,rows),256,share.f(),l.value.as<uint16_t>(),chosen.as<int32_t>(),counts.as<int32_t>(),to,d.heads,d.head_dim,most);
    }
    // also: a product for the same launch
    void attention(const Layer &l,const float *x,Codes c,float *to,uint32_t pos,uint32_t rows,const Out *also) const {
        const auto &Q=l.at("attn_q.weight"),&K=l.at("attn_k.weight"),&V=l.at("attn_v.weight"),&W=l.at("indexer.proj.weight"),
                   &I=l.at("indexer.attn_k.weight"),&P=l.at("indexer.attn_q_b.weight");
        std::vector<Out> outs{{&Q,h.f(),Q.n,x,c},{&K,keys.f(),K.n,x,c},{&V,values.f(),V.n,x,c},{&W,iw.f(),W.n,x,c},{&I,index_keys.f(),I.n,x,c}};
        if(also) outs.push_back(*also);
        linear(rows,outs);
        norm(index_keys.f(),l.f("indexer.k_norm.weight"),l.f("indexer.k_norm.bias"),index_keys.f(),rows,d.index_dim);
        cache(l,pos,rows);
        if(pos+rows>d.index_top_k) {
            norm(x,l.f("indexer.q_norm.weight"),l.f("indexer.q_norm.bias"),f.f(),rows,d.width);
            linear(rows,{{&P,iq.f(),P.n,f.f(),{}}});
        }
        // A piece sees the rows before it in the cache, as if they were an earlier batch.
        const uint64_t A=uint64_t(d.heads)*d.head_dim;
        for(uint32_t from=0;from<rows;from+=piece) {
            const uint32_t n=std::min(piece,rows-from);
            select(l,pos+from,n,from);
            attend(l,h.f()+from*A,o.f()+from*A,pos+from,n);
        }
        const auto &O=l.at("attn_output.weight");
        linear(rows,{{&O,to,O.n,o.f(),{}}});
    }
    // MOENET_HIP_RECURRENT=old keeps the kernels from before the read-ahead, for comparisons. Both give the same bits.
    static bool reads_ahead() {
        const char *v=std::getenv("MOENET_HIP_RECURRENT");
        if(!v || std::strcmp(v,"new")==0) return true;
        need(std::strcmp(v,"old")==0,"MOENET_HIP_RECURRENT must be old or new");
        return false;
    }
    const bool ahead=reads_ahead();
    // Leaves the codes of its result in own(), if the heads are whole blocks of 32.
    void update(const Layer &l,uint32_t pos,uint32_t rows) const {
        const mk::Rnn r{d.rnn_heads,d.rnn_key,d.rnn_value,d.rnn_steps,d.rnn_conv,uint32_t(U),rows,pos,base,columns,slots,d.max_rollback};
        const uint64_t n=uint64_t(rows)*U;
        launch(mk::conv_kernel,blocks(n),256,u.f(),l.ring.f(),l.f("ssm_conv1d.weight"),m.f(),r);
        if(rows>MNB_MAX_ROWS) { // the ring is shorter than the batch: only now can its rows be replaced
            const uint32_t kept=std::min(rows,d.max_rollback+d.rnn_conv);
            launch(mk::ring_kernel,blocks(uint64_t(kept)*U),256,u.f(),l.ring.f(),r,kept);
        }
        launch(mk::unit_kernel,blocks(uint64_t(rows)*r.H*(1+r.R)),256,m.f(),r,ahead);
        if(ahead && mk::ahead_fits(r.D,r.V,r.R)) launch(mk::state_ahead_kernel,dim3(r.H*(r.V/mk::AHEAD_ROWS)),mk::AHEAD_THREADS,m.f(),gate.f(),alpha.f(),beta.f(),
               l.f("ssm_a.weight"),l.f("ssm_dt.bias"),l.state.f(),o.f(),r,d.decay_min);
        else launch(mk::state_kernel,dim3((r.H*r.V*(r.D/mk::PART)+mk::STATE_THREADS-1)/mk::STATE_THREADS),mk::STATE_THREADS,m.f(),gate.f(),alpha.f(),beta.f(),
               l.f("ssm_a.weight"),l.f("ssm_dt.bias"),l.state.f(),o.f(),r,d.decay_min);
        launch(mk::head_norm_kernel,blocks(uint64_t(rows)*r.H),256,o.f(),l.f("ssm_norm.weight"),codes.as<int8_t>(),scales.f(),rows,r.H,r.V,d.rms_eps);
    }
    void recurrent(const Layer &l,const float *x,Codes c,float *to,uint32_t pos,uint32_t rows,const Out *also) const {
        const auto &Q=l.at("attn_q.weight"),&K=l.at("attn_k.weight"),&V=l.at("attn_v.weight"),&G=l.at("attn_gate.weight"),
                   &A=l.at("ssm_alpha.weight"),&B=l.at("ssm_beta.weight");
        std::vector<Out> outs{{&Q,u.f(),U,x,c},{&K,u.f()+Q.n,U,x,c},{&V,u.f()+Q.n+K.n,U,x,c},{&G,gate.f(),G.n,x,c},{&A,alpha.f(),A.n,x,c},{&B,beta.f(),B.n,x,c}};
        if(also) outs.push_back(*also);
        linear(rows,outs);
        update(l,pos,rows);
        const auto &O=l.at("attn_output.weight");
        linear(rows,{{&O,to,O.n,o.f(),d.rnn_value%32==0?own():Codes{}}});
    }
    void mixer(const Layer &l,const float *x,Codes c,float *to,uint32_t pos,uint32_t rows,const Out *also=nullptr) const {
        l.l.mixer==MNB_MIXER_ATTENTION?attention(l,x,c,to,pos,rows,also):recurrent(l,x,c,to,pos,rows,also);
    }
    void router(const Layer &l,const float *x,uint32_t rows) const {
        const auto &w=l.at("ffn_gate_inp.weight");
        linear(rows,{{&w,z.f(),w.n,x,{}}});
        choose(l,rows);
    }
    // From the scores in z
    void choose(const Layer &l,uint32_t rows) const {
        launch(mk::router_kernel,dim3(rows),256,z.f(),l.f("exp_probs_b.bias"),ids.as<int32_t>(),weights.f(),d.experts,d.experts_used,d.expert_scale,(d.parts & MNB_PART_LOGIT_ROUTER_V1)!=0);
    }
    // Jobs sorted by expert, for products that read each expert's weights once per group.
    void group(uint32_t jobs,uint32_t N) const {
        if(jobs<=mk::MAX_JOBS) {
            launch(mk::group_kernel,dim3(1),256,ids.as<int32_t>(),groups.as<mk::Groups>(),order.as<int32_t>(),jobs);
            return;
        }
        const uint32_t words=(jobs/N+31)/32;
        hip(hipMemsetAsync(bits.p,0,uint64_t(d.experts)*words*4,queue()),"cannot clear expert marks");
        launch(mk::mark_kernel,blocks(jobs),256,ids.as<int32_t>(),bits.as<uint32_t>(),jobs,N,words);
        launch(mk::plan_kernel,dim3(1),256,bits.as<uint32_t>(),starts.as<int32_t>(),groups.as<mk::Groups>(),d.experts,words);
        launch(mk::place_jobs_kernel,blocks(jobs),256,ids.as<int32_t>(),bits.as<uint32_t>(),starts.as<int32_t>(),order.as<int32_t>(),jobs,N,words);
    }
    // Instead of router(): the choice that the first machine of this border layer sent
    void take_choice(const Layer &l,uint32_t rows) const {
        const uint32_t N=d.experts_used,jobs=rows*N;
        auto *id=static_cast<int32_t *>(choice.ids->p);
        auto *w=static_cast<float *>(choice.weights->p);
        std::fill_n(id,jobs,-1);
        need(choice.ask(choice.context,l.l.block,rows,id,w)==0,"no router choice from the machine before this one");
        for(uint32_t j=0;j<jobs;j++)
            need(id[j]>=0 && uint32_t(id[j])<d.experts && (j%N==0 || id[j]>id[j-1]) && std::isfinite(w[j]) && w[j]>=0,"invalid router choice");
        launch(mk::exchange_kernel,blocks(jobs),256,static_cast<const int32_t *>(id),ids.as<int32_t>(),jobs,static_cast<const float *>(w),weights.f(),jobs);
    }
    bool asks(const Layer &l) const {return choice.ask && &l==&L.front();}
    // What the first machine of a border layer computes behind its last block
    void route(uint32_t rows,const float *frame,int32_t *to_ids,float *to_weights,float *to_latent) const {
        const auto &b=*border;
        const uint32_t jobs=rows*d.experts_used,n=rows*d.latent;
        if(frame) put(frame,b.frame.p,uint64_t(rows)*d.width*d.streams);
        const Codes c{q_codes.as<int8_t>(),q_scales.f()};
        read(b.l,"hc_moe_read.weight","ffn_pre_exp_norm.weight",q,q_codes,q_scales,rows,frame?b.frame.f():nullptr);
        const auto &scores=b.l.at("ffn_gate_inp.weight");
        linear(rows,{{&scores,z.f(),scores.n,q.f(),c},latent_down(b.l,q.f(),c)});
        choose(b.l,rows);
        launch(mk::exchange_kernel,blocks(n),256,ids.as<int32_t>(),static_cast<int32_t *>(b.ids->p),jobs,low.f(),static_cast<float *>(b.latent->p),n);
        launch(mk::exchange_kernel,blocks(jobs),256,ids.as<int32_t>(),static_cast<int32_t *>(b.ids->p),0u,weights.f(),static_cast<float *>(b.weights->p),jobs);
        hip(hipEventRecord(b.done,queue()),"cannot record an event");
        spin(b.done);
        std::memcpy(to_ids,b.ids->p,jobs*4);
        std::memcpy(to_weights,b.weights->p,jobs*4);
        std::memcpy(to_latent,b.latent->p,uint64_t(n)*4);
    }
    // to = down act(h)
    void act_down(const Weight &down,float *to,uint32_t rows) const {
        if(down.codes()) linear(rows,{{&down,to,down.n,nullptr,quantize(h.f(),rows,down.k,true)}});
        else {
            act(h.f(),h.f(),uint64_t(rows)*down.k);
            linear(rows,{{&down,to,down.n,h.f(),{}}});
        }
    }
    Out latent_down(const Layer &l,const float *x,Codes c) const {
        const auto &w=l.at("ffn_latent_down.weight");
        return {&w,low.f(),w.n,x,c};
    }
    // Both GPUs use the original HIP product kernels on compact selected
    // jobs. The owner retains all routing weights and the final reduction.
    void selected(const Layer &l,const std::vector<int32_t> &matrices,std::vector<float> &batch,bool concurrent) const {
        const uint32_t jobs=uint32_t(matrices.size());
        const auto &up=l.at("ffn_up_exps.weight"),&down=l.at("ffn_down_exps.weight");
        need(jobs && jobs<=d.max_rows*d.experts_used && batch.size()==uint64_t(jobs)*d.latent &&
             up.m==down.m && up.codes() && down.codes(),"invalid selected projections");
        for(const auto id: matrices) need(uint32_t(id)<up.m,"invalid local expert id");
        if(concurrent) {
            std::memcpy(split_ids->p,matrices.data(),jobs*sizeof(int32_t));
            hip(hipMemcpyAsync(ids.p,split_ids->p,jobs*sizeof(int32_t),hipMemcpyHostToDevice,queue()),"cannot send expert slots");
        } else hip(hipMemcpy(ids.p,matrices.data(),jobs*sizeof(int32_t),hipMemcpyHostToDevice),"cannot send expert slots");
        put(batch.data(),part.p,batch.size());
        launch(mk::group_kernel,dim3(1),256,ids.as<int32_t>(),groups.as<mk::Groups>(),order.as<int32_t>(),jobs);
        const auto *g=groups.as<mk::Groups>();
        const auto *rank=order.as<int32_t>();
        product({{&up,jobs_h.f(),up.n,nullptr,quantize(part.f(),jobs,d.latent)}},g,jobs,rank,1);
        product({{&down,part.f(),down.n,nullptr,quantize(jobs_h.f(),jobs,d.expert_width,true)}},g,jobs,rank,1);
        if(!concurrent) get(part.p,batch.data(),batch.size());
    }

    void split_routed(const Layer &l,uint32_t rows) const {
        std::vector<float> latent(uint64_t(rows)*d.latent);
        std::vector<int32_t> slots(uint64_t(rows)*d.experts_used);
        const bool concurrent=issuing();
        if(concurrent)
            hip(hipMemcpyAsync(split_ids->p,ids.p,slots.size()*sizeof(int32_t),hipMemcpyDeviceToHost,queue()),"cannot read expert slots");
        get(low.p,latent.data(),latent.size()); // also fences router writes to ids
        if(concurrent) std::memcpy(slots.data(),split_ids->p,slots.size()*sizeof(int32_t));
        else hip(hipMemcpy(slots.data(),ids.p,slots.size()*sizeof(int32_t),hipMemcpyDeviceToHost),"cannot read expert slots");
        const auto merged=mnb::split_products(latent,slots,d.latent,d.experts_used,d.experts,first_moved,
            [&](bool moved,const std::vector<int32_t> &matrix,std::vector<float> &batch) {
                if(!moved) {selected(l,matrix,batch,concurrent);return;}
                PeerScope scope(dev->index,peer->dev->index);
                peer->selected(peer->L.front(),matrix,batch,concurrent);
                scope.restore();
            },
            [&](bool moved,std::vector<float> &batch) {
                if(!concurrent) return;
                if(!moved) {get(part.p,batch.data(),batch.size());return;}
                PeerScope scope(dev->index,peer->dev->index);
                peer->get(peer->part.p,batch.data(),batch.size());
                scope.restore();
            });
        put(merged.data(),part.p,merged.size());
        fence(); // permit reusing the same pinned staging area
    }

    // `part` gets the products of all jobs: the local ones from this card, the others through
    // host memory from the helpers, which work at the same time.
    void placed_products(const Layer &l,Place &p,uint32_t rows) const {
        const uint32_t N=d.experts_used,jobs=rows*N;
        auto &x=*exchange;
        const auto q=queue();
        p.marks.set(0,q);
        launch(mk::exchange_kernel,blocks(uint64_t(rows)*d.latent),256,ids.as<int32_t>(),static_cast<int32_t *>(x.ids.p),jobs,
               low.f(),static_cast<float *>(x.latent.p),rows*d.latent);
        hip(hipEventRecord(x.sent,q),"cannot record an event");
        p.marks.set(1,q);
        const auto &up=l.at("ffn_up_exps.weight"),&down=l.at("ffn_down_exps.weight");
        if(up.m) {
            const auto *g=groups.as<mk::Groups>();
            const auto *rank=order.as<int32_t>();
            launch(mk::group_local_kernel,dim3(1),256,ids.as<int32_t>(),p.table.as<int32_t>(),groups.as<mk::Groups>(),order.as<int32_t>(),jobs);
            product({{&up,jobs_h.f(),up.n,nullptr,quantize(low.f(),rows,d.latent)}},g,jobs,rank,N);
            product({{&down,part.f(),down.n,nullptr,quantize(jobs_h.f(),jobs,d.expert_width,true)}},g,jobs,rank,1);
        }
        p.marks.set(2,q);
        spin(x.sent);
        if(x.pending) {spin(x.back); x.pending=false;} // of the block before; `sent` comes after it
        const auto *selected=static_cast<const int32_t *>(x.ids.p);
        bool delegated[mk::MAX_JOBS]{};
        int expected=0;
        for(uint32_t i=0;i<jobs;i++) {
            need(uint32_t(selected[i])<d.experts,"invalid placed expert");
            delegated[i]=p.slots[selected[i]]<0;
            expected+=int(delegated[i]);
        }
        const int n=p.helpers.start(p.helpers.context,l.l.block,rows,selected,static_cast<const float *>(x.latent.p));
        need(n==expected,"unexpected number of expert helper jobs");
        if(n) {
            auto *numbers=static_cast<int32_t *>(x.numbers.p);
            need(p.helpers.finish(p.helpers.context,numbers,static_cast<float *>(x.products.p))==n,"an expert helper failed");
            for(int i=0;i<n;i++) {
                const auto index=uint32_t(numbers[i]);
                need(index<jobs && delegated[index],"unexpected expert helper product");
                delegated[index]=false;
            }
            const uint64_t v=uint64_t(n)*d.latent;
            launch(mk::place_kernel,blocks(v),256,static_cast<const float *>(x.products.p),static_cast<const int32_t *>(x.numbers.p),part.f(),uint32_t(n),d.latent);
            hip(hipEventRecord(x.back,q),"cannot record an event");
            x.pending=true;
        }
        p.marks.set(3,q);
        p.rows=rows;
    }

    // Return the last projection, so serial decode may still fuse it with
    // the shared expert. ready: `low` holds the latent rows already.
    Out expert_products(const Layer &l,const float *x,Codes xc,float *out,uint32_t rows,bool ready,bool observe) const {
        const uint32_t N=d.experts_used,jobs=rows*N;
        const auto &up=l.at("ffn_up_exps.weight"),&down=l.at("ffn_down_exps.weight"),&wide=l.at("ffn_latent_up.weight");
        const auto *g=groups.as<mk::Groups>();
        const auto *rank=order.as<int32_t>();
        if(observe) observer.begin(l.l.block,queue());
        asks(l)?take_choice(l,rows):router(l,x,rows);
        if(observe) observer.routes(l.l.block,ids.as<int32_t>(),rows,queue());
        if(peer && l.l.block==moved_block) {
            if(!ready) linear(rows,{latent_down(l,x,xc)});
            split_routed(l,rows);
        } else if(const auto place=places.find(l.l.block);place!=places.end()) {
            if(!ready) linear(rows,{latent_down(l,x,xc)});
            placed_products(l,place->second,rows);
        } else {
            group(jobs,N);
            if(!ready) linear(rows,{latent_down(l,x,xc)});
            product({{&up,jobs_h.f(),up.n,nullptr,quantize(low.f(),rows,d.latent)}},g,jobs,rank,N);
            product({{&down,part.f(),down.n,nullptr,quantize(jobs_h.f(),jobs,d.expert_width,true)}},g,jobs,rank,1);
        }
        if(observe) observer.end(l.l.block,queue());
        const Codes tmp=own();
        launch(mk::row_kernel<true>,dim3(rows),256,part.f(),weights.f(),l.f("ffn_routed_norm.weight"),low.f(),tmp.a,tmp.d,d.latent,N,d.rms_eps);
        return {&wide,out,wide.n,low.f(),tmp};
    }
    void routed(const Layer &l,const float *shared,Codes sc,const float *x,Codes xc,float *to,uint32_t rows,bool ready) const {
        const auto &both=l.at("ffn_up_shexp.weight");
        // Only normal decode supplies precomputed latent rows. Standalone
        // FFN checks run the original serial code and emit no observations.
        const Out first=expert_products(l,x,xc,a.f(),rows,ready,ready),second{&both,h.f(),both.n,shared,sc};
        if(sc.a) linear(rows,{first,second}); // one launch
        else {linear(rows,{first}); linear(rows,{second});}
        act_down(l.at("ffn_down_shexp.weight"),to,rows);
    }

    // Both reads of the same residual have been submitted on the main
    // stream. The routed path may now consume q while the mixer updates X.
    // Leave the stateful path on the main stream, and enqueue that work
    // before the split path can wait for a host-side routing decision.
    void overlap_ffn(const Layer &l,Codes ac,Codes qc,Codes fc,uint32_t rows) const {
        const auto &barrier=lane->barriers[size_t(&l-L.data())];
        const auto main_path=[&] {
            observer.begin_main(l.l.block,dev->stream);
            mixer(l,a.f(),ac,y.f(),end,rows);
            write(l,"hc_attn_mix.weight","hc_attn_write.weight",y.f(),nullptr,rows);
            read(l,"hc_ffn_read.weight","ffn_norm.weight",f,f_codes,f_scales,rows);
            const auto &both=l.at("ffn_up_shexp.weight");
            linear(rows,{{&both,h.f(),both.n,f.f(),fc}});
            act_down(l.at("ffn_down_shexp.weight"),y.f(),rows);
            observer.end_main(l.l.block,dev->stream);
        };
        const bool split=(peer && l.l.block==moved_block) || places.count(l.l.block) || asks(l);
        observer.fork(l.l.block,dev->stream);
        hip(hipEventRecord(barrier.input,dev->stream),"cannot record HIP expert input");
        mnb::enqueue_experts(split,lane->issuing,main_path,[&] {
            hip(hipStreamWaitEvent(lane->stream,barrier.input,0),"cannot wait for HIP expert input");
            const Out out=expert_products(l,q.f(),qc,z.f(),rows,false,true);
            linear(rows,{out});
            hip(hipEventRecord(barrier.done,lane->stream),"cannot record HIP expert output");
        },[&] {
            hip(hipStreamWaitEvent(dev->stream,barrier.done,0),"cannot join HIP expert output");
            if(report_overlap) {
                std::fprintf(stderr,"MNB_CHECK_HIP_OVERLAP joined %s\n",(d.parts & MNB_PART_LOGIT_ROUTER_V1)?"flash":"nano");
                report_overlap=false;
            }
        },[&] {
            // A lost submission may leave writes outstanding on an unjoined
            // stream. Drain before reset, cleanup or reuse of pinned memory.
            (void)hipStreamSynchronize(lane->stream);
            if(peer) {
                if(hipSetDevice(peer->dev->index)==hipSuccess) (void)hipStreamSynchronize(peer->dev->stream);
                (void)hipSetDevice(dev->index);
            }
            (void)hipStreamSynchronize(dev->stream);
        });
        write(l,"hc_ffn_mix.weight","hc_ffn_write.weight",y.f(),z.f(),rows);
    }
    // Returns the second part of the result, if there is one.
    const float *feed_forward(const Layer &l,const float *shared,Codes sc,const float *x,Codes xc,float *to,uint32_t rows,bool ready=false) const {
        if(l.l.ffn==MNB_FFN_ROUTED) {routed(l,shared,sc,x,xc,to,rows,ready); return a.f();}
        const auto &up=l.at("ffn_up.weight");
        linear(rows,{{&up,h.f(),up.n,shared,sc}});
        act_down(l.at("ffn_down.weight"),to,rows);
        return nullptr;
    }

    void put(const float *from,void *to,uint64_t n) const { // host floats to the device
        for(uint64_t at=0;at<n;) {
            const uint64_t c=std::min(n-at,host->bytes/4);
            std::memcpy(host->p,from+at,c*4);
            hip(hipMemcpyAsync(static_cast<float *>(to)+at,host->p,c*4,hipMemcpyHostToDevice,queue()),"cannot write to the device");
            at+=c;
            if(at<n) fence();
        }
    }
    void get(const void *from,float *to,uint64_t n) const {
        for(uint64_t at=0;at<n;) {
            const uint64_t c=std::min(n-at,host->bytes/4);
            hip(hipMemcpyAsync(host->p,static_cast<const float *>(from)+at,c*4,hipMemcpyDeviceToHost,queue()),"cannot read from the device");
            fence();
            std::memcpy(to+at,host->p,c*4);
            at+=c;
        }
    }

    void decode(uint32_t rows,const float *in,float *out) const {
        const uint64_t n=uint64_t(rows)*d.width*d.streams;
        put(in,X.p,n);
        for(const auto &l: L) {
            const bool routes=l.l.ffn==MNB_FFN_ROUTED;
            const Codes ac{a_codes.as<int8_t>(),a_scales.f()},qc{q_codes.as<int8_t>(),q_scales.f()},fc{f_codes.as<int8_t>(),f_scales.f()};
            read(l,"hc_attn_read.weight","attn_norm.weight",a,a_codes,a_scales,rows);
            Out also{};
            if(routes) {
                read(l,"hc_moe_read.weight","ffn_pre_exp_norm.weight",q,q_codes,q_scales,rows);
                if(lane) {
                    overlap_ffn(l,ac,qc,fc,rows);
                    continue;
                }
                also=latent_down(l,q.f(),qc);
            }
            mixer(l,a.f(),ac,y.f(),end,rows,routes?&also:nullptr);
            write(l,"hc_attn_mix.weight","hc_attn_write.weight",y.f(),nullptr,rows);
            if(l.l.ffn==MNB_FFN_NONE) continue;
            read(l,"hc_ffn_read.weight","ffn_norm.weight",f,f_codes,f_scales,rows);
            const float *more=feed_forward(l,f.f(),fc,q.f(),qc,y.f(),rows,routes);
            write(l,"hc_ffn_mix.weight","hc_ffn_write.weight",y.f(),more,rows);
        }
        get(X.p,out,n);
    }

    void clear(uint32_t pos) {
        const auto zero=[&](const Memory &m,uint64_t at,uint64_t n) {
            if(n) hip(hipMemsetAsync(m.as<uint8_t>()+at,0,n,dev->stream),"cannot clear device memory");
        };
        for(auto &l: L) {
            if(l.l.mixer==MNB_MIXER_ATTENTION) {
                zero(l.key,0,uint64_t(pos)*d.head_dim*2);
                zero(l.value,0,uint64_t(pos)*d.head_dim*2);
                zero(l.index,0,uint64_t(pos)*d.index_dim*2);
            } else zero(l.state,(pos%slots)*(l.state.bytes/slots),l.state.bytes/slots);
        }
        dev->wait();
        end=base=floor=pos;
        failed=false;
        if(border) border->rows=0;
    }

    // ---- loading ----
    // Fills `bytes` of device memory in pinned pieces of whole units; fill(i, p) writes unit i.
    template<class F> void upload(const Memory &to,uint64_t unit,F fill) const {
        const uint64_t total=to.bytes/unit,most=std::max<uint64_t>(1,(64u<<20)/unit);
        Pinned piece(std::min(total,most)*unit);
        for(uint64_t at=0;at<total;at+=most) {
            const uint64_t n=std::min(most,total-at);
            parallel(n,dev->threads,[&](uint64_t i) {fill(at+i,static_cast<uint8_t *>(piece.p)+i*unit);});
            hip(hipMemcpy(to.as<uint8_t>()+at*unit,piece.p,n*unit,hipMemcpyHostToDevice),"cannot write to the device");
        }
    }
    // ids: only these matrices of the tensor, in this order.
    Weight load(const mnb_tensor &full,bool quantized,const std::vector<uint32_t> *ids=nullptr) const {
        Weight w;
        mnb_tensor t=full;
        if(ids) {
            need(mnb::projection(t.name) && t.type==MNB_MXFP4,"only MXFP4 experts can be placed");
            t.m=uint32_t(ids->size());
            t.bytes=full.bytes/full.m*t.m;
        }
        w.k=t.k; w.n=t.n; w.m=t.m; w.type=t.type;
        const uint8_t *src=static_cast<const uint8_t *>(t.data);
        const uint64_t row=mnb::row_bytes(t.type,t.k);
        if(!quantized && t.type!=MNB_F32) { // small tensors are kept as binary32, which holds every value
            w.type=MNB_F32;
            w.data=Memory(t.k*t.n*t.m*4);
            upload(w.data,4,[&](uint64_t i,uint8_t *p) {
                uint16_t h; std::memcpy(&h,src+2*i,2);
                const float v=t.type==MNB_F16?mnb::half_to_float(h):mnb::bf16_to_float(h);
                std::memcpy(p,&v,4);
            });
            return w;
        }
        if(!w.codes()) {
            w.data=Memory(t.bytes);
            const uint64_t unit=row;
            upload(w.data,unit,[&](uint64_t i,uint8_t *p) {std::memcpy(p,src+i*unit,unit);});
            return w;
        }
        w.tiles=(t.n+15)/16;
        const bool q8=t.type==MNB_Q8_0;
        const uint64_t kb=t.k/32,lane=q8?16:8,size=q8?34:17,s=q8?2:1;
        const auto block=[&](uint64_t tile,uint64_t c,uint64_t b) -> const uint8_t * {
            const uint64_t at=tile/w.tiles,matrix=ids?(*ids)[at]:at,n=(tile%w.tiles)*16+c;
            return n<t.n?src+(matrix*t.n+n)*row+b*size:nullptr;
        };
        if(!t.m) return w; // no expert of this block here
        std::vector<char> bad(1,0);
        w.data=Memory(t.m*w.tiles*kb*lane*32);
        upload(w.data,kb*lane*32,[&](uint64_t tile,uint8_t *p) {
            for(uint64_t b=0;b<kb;b++,p+=lane*32) for(uint64_t c=0;c<16;c++) {
                const uint8_t *v=block(tile,c,b);
                for(uint64_t h=0;h<2;h++) {
                    uint8_t *to=p+(c+16*h)*lane;
                    if(!v) std::memset(to,0,lane);
                    else if(q8) {std::memcpy(to,v+2+h*8,8); std::memcpy(to+8,v+18+h*8,8);}
                    else for(uint64_t j=0;j<8;j++) { // minus zero becomes zero, the same value in every sum
                        const uint8_t x=v[1+h*8+j];
                        to[j]=uint8_t(((x&15)==8?0:x&15)|((x>>4)==8?0:x&0xf0));
                    }
                }
            }
        });
        w.scale=Memory(t.m*w.tiles*kb*16*s);
        upload(w.scale,kb*16*s,[&](uint64_t tile,uint8_t *p) {
            for(uint64_t b=0;b<kb;b++) for(uint64_t c=0;c<16;c++,p+=s) {
                const uint8_t *v=block(tile,c,b);
                if(q8) {if(v) std::memcpy(p,v,2); else std::memset(p,0,2);}
                else if(!v) *p=0;
                else if(v[0]>=2) *p=uint8_t(v[0]-1); // the exponent bits of 2^(e-128)
                else { // a subnormal scale has no such form; harmless when the codes are all zero
                    *p=0;
                    for(int j=1;j<17;j++) if(v[j]&0x77) bad[0]=1;
                }
            }
        });
        need(!bad[0],"MXFP4 scale below 2^-126 is not supported");
        return w;
    }
};

namespace {
template<class F> int guard(mnb_device *dev,F f) {
    try {f(); return 0;}
    catch(const std::exception &e) {(dev?dev->error:global_error)=e.what();}
    catch(...) {(dev?dev->error:global_error)="unknown failure";}
    return -1;
}
template<class F> int on(mnb_segment *s,F f) {
    return guard(s?s->dev:nullptr,[&]{
        need(s,"no segment");
        hip(hipSetDevice(s->dev->index),"cannot select the device");
        f();
    });
}
// Usable cards only: those the library has code for, by their HIP index.
const std::vector<std::pair<int,Probe>> &cards() {
    static const auto list=[]{
        std::vector<std::pair<int,Probe>> v;
        int n=0;
        if(hipGetDeviceCount(&n)!=hipSuccess) n=0;
        for(int i=0;i<n;i++) try {v.push_back({i,probe(i)});} catch(const std::exception &) {}
        return v;
    }();
    return list;
}
template<size_t N> void text(char (&to)[N],const std::string &s) {
    std::memset(to,0,N);
    std::memcpy(to,s.data(),std::min(s.size(),N-1));
}
}

extern "C" {
uint32_t mnb_abi_version(void) {return MNB_ABI_VERSION;}
const char *mnb_backend_name(void) {return "hip";}
int mnb_device_count(void) {
    try {return int(cards().size());} catch(...) {return 0;}
}
int mnb_device_query(int index,mnb_device_info *info) {
    return guard(nullptr,[&]{
        need(info && info->struct_size>=sizeof(*info) && index>=0 && size_t(index)<cards().size(),"invalid device query");
        const auto &c=cards()[size_t(index)];
        hipDeviceProp_t p;
        hip(hipGetDeviceProperties(&p,c.first),"cannot query the device");
        mnb_device_info i{};
        i.struct_size=info->struct_size;
        i.flags=MNB_HAS_LOGIT_ROUTER_V1|MNB_HAS_NANO_EXPERT_SPLIT_V1|MNB_HAS_FP16|MNB_HAS_FP64|MNB_HAS_ATOMIC_I64;
        if(c.second.features&1) i.flags|=MNB_HAS_DOT_I8;
        if(c.second.features&2) {
            i.flags|=MNB_HAS_MATRIX_I8;
            i.matrix_rows=i.matrix_cols=i.matrix_depth=16;
        }
        if(p.integrated) i.flags|=MNB_IS_INTEGRATED;
        i.subgroup_sizes=c.second.wave; // 2^n is bit n
        i.memory_total=p.totalGlobalMem;
        size_t free=0,total=0;
        if(hipSetDevice(c.first)==hipSuccess && hipMemGetInfo(&free,&total)==hipSuccess) i.memory_free=free;
        text(i.name,p.name);
        text(i.arch,std::string(p.gcnArchName).substr(0,std::string(p.gcnArchName).find(':')));
        int version=0;
        if(hipRuntimeGetVersion(&version)==hipSuccess) text(i.driver,"HIP "+std::to_string(version/10000000)+"."+std::to_string(version/100000%100));
        text(i.paths,c.second.paths);
        *info=i;
    });
}
int mnb_device_location(int index,char *out,size_t size) {
    return guard(nullptr,[&]{
        need(out && size>=16 && index>=0 && size_t(index)<cards().size(),"invalid device query");
        hip(hipDeviceGetPCIBusId(out,int(size),cards()[size_t(index)].first),"cannot query the device");
        for(char *c=out;*c;c++) if(*c>='A' && *c<='F') *c=char(*c-'A'+'a');
    });
}
int mnb_open(const mnb_open_options *o,mnb_device **device) {
    return guard(nullptr,[&]{
        need(o && device && o->struct_size>=sizeof(*o) && o->index>=0 && size_t(o->index)<cards().size(),"invalid open options");
        *device=nullptr;
        const auto &c=cards()[size_t(o->index)];
        auto d=std::make_unique<mnb_device>();
        d->index=c.first;
        const std::string want=o->path?o->path:"",best=c.second.paths.substr(0,c.second.paths.find(','));
        d->path=-1;
        for(int i=0;i<PATHS;i++) if((want.empty()?best:want)==path_name[i]) d->path=i;
        need(d->path>=0 && (","+c.second.paths+",").find(std::string(",")+path_name[d->path]+",")!=std::string::npos,"this card cannot run the requested path");
        d->threads=o->threads>0?o->threads:int(std::min(8u,std::max(1u,std::thread::hardware_concurrency()/2)));
        hip(hipSetDevice(d->index),"cannot select the device");
        hipDeviceProp_t p;
        hip(hipGetDeviceProperties(&p,d->index),"cannot query the device");
        d->units=uint32_t(std::max(1,p.multiProcessorCount));
        hip(hipStreamCreate(&d->stream),"cannot create a queue");
        *device=d.release();
    });
}
void mnb_close(mnb_device *device) {delete device;}
const char *mnb_path(mnb_device *device) {return device?path_name[device->path]:"";}
const char *mnb_last_error(mnb_device *device) {return (device?device->error:global_error).c_str();}

MNB_EXPORT int mnb_rows_v1(mnb_device *dev,const mnb_segment_desc *desc,mnb_rows *rows) {
    return guard(dev,[&]{
        need(dev && desc && rows && rows->struct_size>=sizeof(*rows),"invalid row query");
        rows->max_rows=MNB_MAX_PROMPT_ROWS;
        rows->best_rows=0;
        rows->flags=MNB_ROWS_EXACT;
    });
}
int mnb_segment_create(mnb_device *dev,const mnb_segment_desc *desc,mnb_segment **segment) {
    return guard(dev,[&]{
        need(dev && segment,"invalid segment");
        *segment=nullptr;
        mnb::check_desc(desc,MNB_MAX_PROMPT_ROWS);
        const auto &d=*desc;
        need(d.streams<=mk::MAX_STREAMS,"too many residual streams");
        need(d.width<=mk::FLASH_ROW,"residual rows are too wide");
        bool recurrent=false;
        for(uint32_t i=0;i<d.n_layers;i++) {
            recurrent|=d.layers[i].mixer==MNB_MIXER_RECURRENT;
            if(d.layers[i].mixer==MNB_MIXER_ATTENTION)
                need(d.head_dim%32==0 && d.head_dim<=mk::KEY && d.index_dim%32==0 && d.index_dim<=mk::KEY && d.index_heads<=8,"unsupported attention sizes");
            if(d.layers[i].ffn==MNB_FFN_ROUTED) {
                need(d.experts<=mk::MAX_EXPERTS,"too many experts");
                need(d.latent%32==0 && d.latent<=mk::MAX_ROW,"unsupported latent width");
            }
        }
        if(recurrent) need(mk::state_fits(d.rnn_key),"this width of recurrent keys is not supported");
        auto s=std::make_unique<mnb_segment>();
        s->dev=dev;
        s->d=d;
        s->layers.assign(d.layers,d.layers+d.n_layers);
        s->d.layers=s->layers.data();
        s->slots=d.max_rollback+2;
        s->columns=d.max_rollback+std::min(d.max_rows,uint32_t(MNB_MAX_ROWS))+d.rnn_conv;
        s->U=uint64_t(d.rnn_heads)*(d.rnn_key+uint64_t(d.rnn_steps)*(d.rnn_key+d.rnn_value));
        for(const auto &l: s->layers) {s->L.emplace_back(); s->L.back().l=l;}
        *segment=s.release();
    });
}
MNB_EXPORT int mnb_bind_experts_v1(mnb_segment *s,mnb_device *peer,int32_t block,uint32_t first) {
    return on(s,[&]{
        need(peer && peer->index!=s->dev->index,"missing or duplicate HIP peer");
        hipDeviceProp_t a{},b{};
        hip(hipGetDeviceProperties(&a,s->dev->index),"cannot query owner device");
        hip(hipGetDeviceProperties(&b,peer->index),"cannot query peer device");
        need(!std::strcmp(a.gcnArchName,b.gcnArchName),"HIP peer architecture mismatch");
        s->bind_peer(peer,block,first);
    });
}
MNB_EXPORT int mnb_expert_memory_v1(mnb_segment *s,mnb_memory *m) {
    return on(s,[&]{
        need(s->ready && s->peer && s->peer->ready,"missing HIP expert peer");
        PeerScope scope(s->dev->index,s->peer->dev->index);
        need(mnb_segment_memory(s->peer.get(),m)==0,"cannot read HIP peer memory usage");
        scope.restore();
    });
}
MNB_EXPORT int mnb_place_experts_v1(mnb_segment *s,int32_t block,const int32_t *slots,const mnb_helpers *h) {
    return on(s,[&]{
        need(!s->ready && !s->peer && slots && h && h->start && h->finish,"invalid expert placement");
        need(uint64_t(s->d.experts_used)*s->d.max_rows<=mk::MAX_JOBS,"too many rows for experts on another card");
        const auto &l=s->layer(block);
        need(l.l.ffn==MNB_FFN_ROUTED && l.w.empty() && !s->places.count(block),"place experts of a routed block once, before uploading");
        int32_t next=0;
        for(uint32_t i=0;i<s->d.experts;i++) if(slots[i]!=-1) need(slots[i]==next++,"slots must ascend without gaps");
        auto &p=s->places[block];
        p.slots.assign(slots,slots+s->d.experts);
        p.helpers=*h;
    });
}
MNB_EXPORT int mnb_border_choice_v1(mnb_segment *s,int32_t block,mnb_choice_fn ask,void *context) {
    return on(s,[&]{
        need(!s->ready && !s->peer && ask && !s->choice.ask,"invalid border layer");
        const auto &l=s->L.front();
        need(l.l.block==block && l.l.ffn==MNB_FFN_ROUTED && l.w.empty(),"only a segment's first block can take another router's choice");
        s->choice.ask=ask;
        s->choice.context=context;
    });
}
MNB_EXPORT int mnb_border_bind_v1(mnb_segment *s,int32_t block) {
    return on(s,[&]{
        const auto &d=s->d;
        need(!s->ready && !s->border && block==s->layers.back().block+1,"a border layer has to follow the last block");
        for(const auto &l: s->L) need(l.w.empty(),"bind the border layer before uploading");
        need(d.experts_used && d.experts_used<=d.experts && d.experts<=mk::MAX_EXPERTS && uint64_t(d.experts_used)*d.max_rows<=mk::MAX_JOBS &&
             d.latent && d.latent%32==0 && d.latent<=mk::MAX_ROW,"unsupported expert sizes");
        s->border=std::make_unique<mnb_segment::Border>();
        s->border->l.l={block,0,MNB_FFN_ROUTED,0};
    });
}
MNB_EXPORT int mnb_border_route_v1(mnb_segment *s,uint32_t rows,const float *frame,int32_t *ids,float *weights,float *latent) {
    return on(s,[&]{
        need(s->ready && !s->failed && s->border,"no border layer");
        need(rows && rows==s->border->rows && ids && weights && latent,"the border layer needs the rows of the last decode");
        s->route(rows,frame,ids,weights,latent);
    });
}
MNB_EXPORT int mnb_place_times_v1(mnb_segment *s,mnb_place_times *t,uint32_t count) {
    return on(s,[&]{
        need(s->ready && t && count==s->places.size(),"invalid time query");
        for(const auto &p: s->places) {
            const auto &m=p.second.marks;
            need(!m.e.empty(),"times are not measured");
            *t++={p.first,p.second.rows,m.between(0,1),m.between(1,2),m.between(2,3)};
        }
    });
}
}
// Experts of other segments' blocks on this card. Uses the products of a segment, nothing else of it.
struct mnb_pool {
    mnb_segment s;
    std::unique_ptr<Pinned> in,slots,out;
    Marks marks; // start, rows there, products done, copied
    hipEvent_t done=nullptr;
    std::map<int32_t,std::vector<uint32_t>> selected;
    bool busy=false,failed=false;
    ~mnb_pool() {
        (void)hipSetDevice(s.dev->index);
        (void)hipStreamSynchronize(s.dev->stream);
        if(done) (void)hipEventDestroy(done);
    }
};
namespace {
// The caller may be in the middle of its own card's work.
template<class F> int elsewhere(mnb_device *dev,F f) {
    return guard(dev,[&]{
        need(dev,"no expert pool");
        int before=0;
        hip(hipGetDevice(&before),"cannot read the device");
        PeerScope scope(before,dev->index);
        f();
        scope.restore();
    });
}
template<class F> int on_pool(mnb_pool *p,F f) {return elsewhere(p?p->s.dev:nullptr,[&]{f(p->s);});}
}
extern "C" {
MNB_EXPORT int mnb_pool_create_v1(mnb_device *dev,const mnb_pool_desc *desc,mnb_pool **pool) {
    return elsewhere(dev,[&]{
        need(desc && pool && desc->struct_size>=sizeof(*desc),"invalid expert pool");
        *pool=nullptr;
        need(desc->latent && desc->latent%32==0 && desc->latent<=mk::MAX_ROW && desc->expert_width && desc->expert_width%32==0 &&
             desc->expert_width<=7168 && desc->max_jobs && desc->max_jobs<=mk::MAX_JOBS &&
             std::isfinite(desc->relu_clamp) && desc->relu_clamp>=0,"unsupported expert pool");
        auto p=std::make_unique<mnb_pool>();
        p->s.dev=dev;
        auto &d=p->s.d;
        d.latent=desc->latent; d.expert_width=desc->expert_width; d.relu_clamp=desc->relu_clamp;
        d.max_rows=desc->max_jobs; d.experts_used=1;
        p->s.allocate_products();
        const uint64_t J=desc->max_jobs;
        p->in=std::make_unique<Pinned>(J*d.latent*4,coherent); p->slots=std::make_unique<Pinned>(J*4,coherent); p->out=std::make_unique<Pinned>(J*d.latent*4,coherent);
        hip(hipEventCreateWithFlags(&p->done,to_host),"cannot create an event");
        if(std::getenv("MOENET_EXPERT_TIMES")) p->marks.open(4);
        *pool=p.release();
    });
}
MNB_EXPORT void mnb_pool_destroy_v1(mnb_pool *p) {
    if(!p) return;
    int before=0;
    const bool known=hipGetDevice(&before)==hipSuccess;
    delete p;
    if(known) (void)hipSetDevice(before);
}
MNB_EXPORT int mnb_pool_tensor_v1(mnb_pool *p,const mnb_tensor *t,const uint32_t *ids,uint32_t count) {
    return on_pool(p,[&](mnb_segment &s) {
        need(t && t->struct_size>=sizeof(*t) && t->name && t->data && ids && count && count<=t->m &&
             t->m<=mk::MAX_EXPERTS && !p->busy && !p->failed,"invalid expert tensor");
        const bool up=!std::strcmp(t->name,"ffn_up_exps.weight");
        need((up || !std::strcmp(t->name,"ffn_down_exps.weight")) && t->type==MNB_MXFP4 && t->k==(up?s.d.latent:s.d.expert_width) &&
             t->n==(up?s.d.expert_width:s.d.latent) && t->bytes==mnb::row_bytes(t->type,t->k)*t->n*t->m,"unsupported expert tensor");
        bool seen[mk::MAX_EXPERTS]{};
        for(uint32_t i=0;i<count;i++) {
            need(ids[i]<t->m && !seen[ids[i]],"invalid expert list");
            seen[ids[i]]=true;
        }
        mnb_segment::Layer *l=nullptr;
        for(auto &k: s.L) if(k.l.block==t->block) l=&k;
        if(!l) {s.L.emplace_back(); l=&s.L.back(); l->l.block=t->block;}
        need(!l->w.count(t->name),"tensor loaded twice");
        auto &list=p->selected[t->block];
        if(list.empty()) list.assign(ids,ids+count);
        else need(list.size()==count && std::equal(list.begin(),list.end(),ids),"helper projections differ");
        p->failed=true;
        l->w.emplace(t->name,s.load(*t,true,&list));
        p->failed=false;
    });
}
MNB_EXPORT int mnb_pool_start_v1(mnb_pool *p,int32_t block,const mnb_pool_job *jobs,uint32_t count,const float *latent) {
    return on_pool(p,[&](mnb_segment &s) {
        const auto &d=s.d;
        need(jobs && latent && count && count<=d.max_rows && !p->busy && !p->failed,"invalid expert jobs");
        const auto &l=s.layer(block);
        const auto &up=l.at("ffn_up_exps.weight"),&down=l.at("ffn_down_exps.weight");
        need(up.m==down.m,"expert projections differ");
        auto *slot=static_cast<int32_t *>(p->slots->p);
        auto *in=static_cast<float *>(p->in->p);
        for(uint32_t i=0;i<count;i++) {
            need(jobs[i].slot<up.m && jobs[i].row<16,"invalid expert slot or row");
            slot[i]=int32_t(jobs[i].slot);
            std::copy_n(latent+uint64_t(jobs[i].row)*d.latent,d.latent,in+uint64_t(i)*d.latent);
        }
        // A partially submitted operation may still reference the pinned buffers.
        // Only allow another batch after successful submission and completion.
        p->failed=true;
        const auto q=s.dev->stream;
        p->marks.set(0,q);
        s.launch(mk::exchange_kernel,s.blocks(uint64_t(count)*d.latent),256,static_cast<const int32_t *>(slot),s.ids.as<int32_t>(),count,
                 static_cast<const float *>(in),s.part.f(),count*d.latent);
        p->marks.set(1,q);
        s.launch(mk::group_kernel,dim3(1),256,s.ids.as<int32_t>(),s.groups.as<mk::Groups>(),s.order.as<int32_t>(),count);
        const auto *g=s.groups.as<mk::Groups>();
        const auto *rank=s.order.as<int32_t>();
        s.product({{&up,s.jobs_h.f(),up.n,nullptr,s.quantize(s.part.f(),count,d.latent)}},g,count,rank,1);
        s.product({{&down,s.part.f(),down.n,nullptr,s.quantize(s.jobs_h.f(),count,d.expert_width,true)}},g,count,rank,1);
        p->marks.set(2,q);
        s.launch(mk::exchange_kernel,s.blocks(uint64_t(count)*d.latent),256,s.ids.as<int32_t>(),s.ids.as<int32_t>(),0u,s.part.f(),static_cast<float *>(p->out->p),count*d.latent);
        p->marks.set(3,q);
        hip(hipEventRecord(p->done,q),"cannot record an event");
        p->busy=true;
        p->failed=false;
    });
}
MNB_EXPORT int mnb_pool_finish_v1(mnb_pool *p,const float **products,mnb_pool_times *t) {
    return on_pool(p,[&](mnb_segment &) {
        need(p->busy && products && !p->failed,"no expert jobs");
        p->failed=true;
        spin(p->done);
        p->busy=false;
        *products=static_cast<const float *>(p->out->p);
        if(t) *t={};
        if(t && !p->marks.e.empty()) *t={p->marks.between(0,1),p->marks.between(1,2),p->marks.between(2,3)};
        p->failed=false;
    });
}
MNB_EXPORT int mnb_pool_memory_v1(mnb_pool *p,mnb_memory *m) {
    return on_pool(p,[&](mnb_segment &s) {
        need(mnb_segment_memory(&s,m)==0,"cannot read the memory of an expert pool");
        m->host+=p->in->bytes+p->slots->bytes+p->out->bytes;
    });
}
int mnb_segment_tensor(mnb_segment *s,const mnb_tensor *t) {
    return on(s,[&]{
        need(!s->ready,"segment already finished");
        const bool border=s->border && t->block==s->border->l.l.block;
        const auto shape=mnb::check_tensor(s->d,t,s->border?s->border->l.l.block:-1);
        auto &l=border?s->border->l:s->layer(t->block);
        need(!l.w.count(t->name),"tensor loaded twice");
        if(s->peer && t->block==s->moved_block && mnb::projection(t->name)) {
            // Split the mapped file before packing. No GPU ever allocates
            // the full pair, even temporarily during model loading.
            const auto a=mnb::expert_range(*t,0,s->first_moved);
            const auto b=mnb::expert_range(*t,s->first_moved,s->d.experts-s->first_moved);
            l.w.emplace(t->name,s->load(a,shape.quantized));
            PeerScope scope(s->dev->index,s->peer->dev->index);
            s->peer->L.front().w.emplace(t->name,s->peer->load(b,shape.quantized));
            scope.restore();
        } else if(s->places.count(t->block) && mnb::projection(t->name)) {
            std::vector<uint32_t> ids;
            const auto &slots=s->places.at(t->block).slots;
            for(uint32_t i=0;i<slots.size();i++) if(slots[i]>=0) ids.push_back(i);
            l.w.emplace(t->name,s->load(*t,shape.quantized,&ids));
        } else l.w.emplace(t->name,s->load(*t,shape.quantized));
    });
}
int mnb_segment_finish(mnb_segment *s) {
    return on(s,[&]{
        need(!s->ready,"segment already finished");
        const auto &d=s->d;
        for(auto &l: s->L) {
            for(const auto &t: mnb::block_tensors(d,l.l))
                if(!l.w.count(t.name)) throw std::runtime_error("missing blk."+std::to_string(l.l.block)+"."+t.name);
            if(l.l.ffn==MNB_FFN_ROUTED) need(l.at("ffn_up_exps.weight").codes() && l.at("ffn_down_exps.weight").codes(),"experts must be MXFP4 or Q8_0");
            if(l.l.mixer==MNB_MIXER_ATTENTION) {
                l.key=Memory(uint64_t(d.capacity)*d.head_dim*2);
                l.value=Memory(uint64_t(d.capacity)*d.head_dim*2);
                l.index=Memory(uint64_t(d.capacity)*d.index_dim*2);
            } else {
                l.state=Memory(uint64_t(s->slots)*d.rnn_heads*d.rnn_value*d.rnn_key*4);
                l.ring=Memory(s->columns*s->U*4);
            }
        }
        if(s->border) for(const auto &t: mnb::border_tensors(d))
            if(!s->border->l.w.count(t.name)) throw std::runtime_error("missing blk."+std::to_string(s->border->l.l.block)+"."+t.name);
        if(s->peer) {
            const auto &owner=s->layer(s->moved_block),&helper=s->peer->L.front();
            for(const char *name: {"ffn_up_exps.weight","ffn_down_exps.weight"})
                need(owner.at(name).m==s->first_moved && helper.at(name).m==d.experts-s->first_moved,"missing expert suffix");
            PeerScope scope(s->dev->index,s->peer->dev->index);
            s->peer->allocate_products();
            scope.restore();
        }
        s->allocate();
        // on() has selected the owning device and allocate() has now created
        // its optional routed stream. Never create events on the helper.
        s->observer.setup(s->d,s->lane!=nullptr);
        s->ready=true;
        s->clear(0);
    });
}
void mnb_segment_destroy(mnb_segment *s) {
    if(!s) return;
    (void)hipSetDevice(s->dev->index);
    (void)hipStreamSynchronize(s->dev->stream);
    delete s;
}
int mnb_segment_reset(mnb_segment *s) {return on(s,[&]{need(s->ready,"segment not finished"); s->clear(0);});}
int mnb_segment_seek(mnb_segment *s,uint32_t pos) {
    return on(s,[&]{need(s->ready && pos<=s->d.capacity,"invalid seek"); s->clear(pos);});
}
int mnb_segment_rollback(mnb_segment *s,uint32_t pos) {
    return on(s,[&]{
        need(s->ready && !s->failed,"segment must be reset");
        need(pos<=s->end && s->end-pos<=s->d.max_rollback && pos>=s->floor,"rollback exceeds retained history");
        s->end=pos;
        if(s->border) s->border->rows=0;
    });
}
int mnb_segment_decode(mnb_segment *s,uint32_t pos,uint32_t rows,const float *in,float *out) {
    return on(s,[&]{
        need(s->ready && !s->failed,"segment must be reset");
        need(in && out && rows>=1 && rows<=s->d.max_rows,"invalid batch");
        need(pos==s->end && rows<=s->d.capacity-pos,"invalid position");
        s->failed=true;
        if(s->border) s->border->rows=0;
        s->decode(rows,in,out);
        if(s->border) s->border->rows=rows;
        s->end=pos+rows;
        if(s->end>s->d.max_rollback) s->floor=std::max(s->floor,s->end-s->d.max_rollback);
        s->failed=false;
    });
}
int mnb_segment_warm(mnb_segment *s) {
    return on(s,[&]{
        need(s->ready,"segment not finished");
        std::vector<float> x(size_t(s->d.max_rows)*s->d.width*s->d.streams,1.f);
        for(const uint32_t at: {0u,s->d.index_top_k}) for(uint32_t rows=1;rows<=s->d.max_rows;rows=rows<16?rows+1:rows*2) {
            if(uint64_t(at)+rows>s->d.capacity) continue;
            s->clear(at);
            s->decode(rows,x.data(),x.data());
            std::fill(x.begin(),x.end(),1.f);
        }
        s->clear(0);
    });
}
int mnb_segment_memory(mnb_segment *s,mnb_memory *m) {
    return on(s,[&]{
        need(m && m->struct_size>=sizeof(*m),"invalid memory query");
        m->weights=m->state=m->scratch=0;
        for(const auto &l: s->L) {
            for(const auto &w: l.w) m->weights+=w.second.data.bytes+w.second.scale.bytes;
            m->state+=l.key.bytes+l.value.bytes+l.index.bytes+l.state.bytes+l.ring.bytes;
        }
        for(const auto *b: s->scratch()) m->scratch+=b->bytes;
        for(const auto &p: s->places) m->scratch+=p.second.table.bytes;
        if(s->lane) m->scratch+=s->lane->codes.bytes+s->lane->scales.bytes;
        if(s->border) {
            for(const auto &w: s->border->l.w) m->weights+=w.second.data.bytes+w.second.scale.bytes;
            m->scratch+=s->border->frame.bytes;
        }
        m->host=(s->host?s->host->bytes:0)+(s->split_ids?s->split_ids->bytes:0)+s->observer.host_bytes();
        if(s->exchange) {
            const auto &x=*s->exchange;
            m->host+=x.ids.bytes+x.latent.bytes+x.numbers.bytes+x.products.bytes;
        }
        if(s->border && s->border->ids) m->host+=s->border->ids->bytes+s->border->weights->bytes+s->border->latent->bytes;
        if(s->choice.ids) m->host+=s->choice.ids->bytes+s->choice.weights->bytes;
    });
}
int mnb_segment_check(mnb_segment *s,const mnb_check_args *a) {
    return on(s,[&]{
        need(s->ready && !s->failed,"segment must be reset");
        need(a && a->struct_size>=sizeof(*a) && a->in && a->out && a->rows>=1 && a->rows<=s->d.max_rows,"invalid check");
        auto &l=s->layer(a->block);
        if(s->border) s->border->rows=0; // some checks write into X
        const auto &d=s->d;
        const uint32_t rows=a->rows,end=s->end;
        const uint64_t R=rows,E=d.width,S=d.streams,D=d.head_dim,G=d.index_heads,I=d.index_dim,A=uint64_t(d.heads)*D;
        const std::string name=a->name?a->name:"";
        const auto sizes=[&](uint64_t in,uint64_t out) {need(in && a->in_count==R*in && a->out_count==R*out,"wrong buffer size");};
        const auto kind=[&](uint32_t k) {need(l.l.mixer==k,"wrong kind of block"); need(rows<=d.capacity-end,"invalid position");};
        // Splits each input row into parts and sends every part to its buffer.
        struct Part {const Memory *to; uint64_t n;};
        const auto split=[&](std::vector<Part> parts) {
            uint64_t n=0,at=0;
            for(const auto &p: parts) n+=p.n;
            for(const auto &p: parts) {
                std::vector<float> v;
                for(uint64_t t=0;t<R;t++) v.insert(v.end(),a->in+t*n+at,a->in+t*n+at+p.n);
                s->put(v.data(),p.to->p,v.size());
                s->dev->wait(); // the pinned buffer is reused
                at+=p.n;
            }
        };
        const auto bytes=[&](const Memory &from,uint64_t n,void *to) {
            s->dev->wait();
            hip(hipMemcpy(to,from.p,n,hipMemcpyDeviceToHost),"cannot read from the device");
        };
        // Decoding runs large batches through the attention steps in pieces. A check of one step needs room for all its rows.
        const auto whole_batch=[&](auto step) {
            if(rows>s->piece) s->attention_steps(rows);
            try {
                step();
                s->dev->wait();
            } catch(...) {
                (void)hipStreamSynchronize(s->dev->stream);
                if(rows>s->piece) s->attention_steps(s->piece);
                throw;
            }
            if(rows>s->piece) s->attention_steps(s->piece);
        };
        const auto rows_out=[&](const Memory &from,uint64_t n) {s->get(from.p,a->out,R*n);};

        if(a->op==MNB_CHECK_LINEAR || a->op==MNB_CHECK_LINEAR_CODES) {
            if(s->peer && a->block==s->moved_block && mnb::projection(name.c_str()) && a->index>=s->first_moved) {
                auto local=*a;
                local.index-=s->first_moved;
                PeerScope scope(s->dev->index,s->peer->dev->index);
                need(mnb_segment_check(s->peer.get(),&local)==0,"HIP peer matrix check failed");
                scope.restore();
                return;
            }
            const Weight &w=l.at(name);
            const bool given=a->op==MNB_CHECK_LINEAR_CODES;
            const auto place=mnb::projection(name.c_str())?s->places.find(a->block):s->places.end();
            uint64_t index=a->index;
            if(place!=s->places.end()) {
                need(index<d.experts && place->second.slots[index]>=0,"this expert is on a helper");
                index=uint64_t(place->second.slots[index]);
            }
            need(index<w.m && (!given || w.codes()),"invalid matrix");
            sizes(given?w.k+w.k/32:w.k,w.n);
            Memory in(R*w.k*4),out(R*w.n*4),big,scale;
            if(!given) {s->put(a->in,in.p,R*w.k); s->dev->wait();}
            if(!w.codes()) s->floats(w,in.f(),out.f(),w.n,rows);
            else {
                // Any tensor may be asked for, so the shared buffers can be too small.
                std::swap(s->codes,big=Memory(R*w.k)); std::swap(s->scales,scale=Memory(R*w.k/32*4));
                mk::Groups *g=nullptr;
                std::vector<uint8_t> table(s->groups_bytes((R+15)/16));
                g=reinterpret_cast<mk::Groups *>(table.data());
                g->count=int32_t((R+15)/16);
                for(int i=0;i<g->count;i++) g->g[i]={int32_t(index),i*16,int32_t(std::min<uint64_t>(16,R-uint64_t(i)*16))};
                Memory groups(table.size());
                try {
                    hip(hipMemcpy(groups.p,table.data(),table.size(),hipMemcpyHostToDevice),"cannot write to the device");
                    if(given) {
                        std::vector<int8_t> c;
                        std::vector<float> v;
                        const uint64_t n=w.k+w.k/32;
                        for(uint64_t t=0;t<R;t++) {
                            for(uint64_t i=0;i<w.k;i++) c.push_back(int8_t(a->in[t*n+i]));
                            v.insert(v.end(),a->in+t*n+w.k,a->in+(t+1)*n);
                        }
                        hip(hipMemcpy(s->codes.p,c.data(),c.size(),hipMemcpyHostToDevice),"cannot write to the device");
                        hip(hipMemcpy(s->scales.p,v.data(),v.size()*4,hipMemcpyHostToDevice),"cannot write to the device");
                    } else s->quantize(in.f(),rows,w.k);
                    s->product({{&w,out.f(),w.n,nullptr,s->own()}},groups.as<mk::Groups>(),(R+15)/16,nullptr,1);
                    s->dev->wait();
                } catch(...) {std::swap(s->codes,big); std::swap(s->scales,scale); throw;}
                std::swap(s->codes,big); std::swap(s->scales,scale);
            }
            rows_out(out,w.n);
        } else if(a->op==MNB_CHECK_MIXER) {
            sizes(E,E);
            need(rows<=d.capacity-end,"invalid position");
            s->put(a->in,s->a.p,R*E);
            s->mixer(l,s->a.f(),{},s->y.f(),end,rows);
            rows_out(s->y,E);
        } else if(a->op==MNB_CHECK_ROUTER) {
            const uint64_t N=d.experts_used;
            need(l.l.ffn==MNB_FFN_ROUTED,"block has no experts");
            sizes(E,2*N);
            s->put(a->in,s->q.p,R*E);
            s->router(l,s->q.f(),rows);
            std::vector<int32_t> id(R*N);
            std::vector<float> w(R*N);
            bytes(s->ids,R*N*4,id.data());
            bytes(s->weights,R*N*4,w.data());
            for(uint64_t t=0;t<R;t++) for(uint64_t i=0;i<N;i++) {
                a->out[t*2*N+i]=float(id[t*N+i]);
                a->out[t*2*N+N+i]=w[t*N+i];
            }
        } else if(a->op==MNB_CHECK_FFN) {
            need(l.l.ffn!=MNB_FFN_NONE,"block has no feed-forward part");
            const bool routes=l.l.ffn==MNB_FFN_ROUTED;
            sizes(routes?2*E:E,E);
            if(routes) split({{&s->f,E},{&s->q,E}}); else split({{&s->f,E}});
            if(const float *more=s->feed_forward(l,s->f.f(),{},s->q.f(),{},s->y.f(),rows)) s->launch(mk::add_kernel,s->blocks(R*E),256,s->y.f(),more,R*E);
            rows_out(s->y,E);
        } else if(a->op==MNB_CHECK_CODES) {
            const uint64_t K=a->index;
            need(K && K%32==0 && R*K<=s->codes.bytes,"unsupported width");
            sizes(K,K+K/32);
            Memory in(R*K*4);
            s->put(a->in,in.p,R*K);
            s->quantize(in.f(),rows,K);
            std::vector<int8_t> c(R*K);
            std::vector<float> v(R*K/32);
            bytes(s->codes,c.size(),c.data());
            bytes(s->scales,v.size()*4,v.data());
            for(uint64_t t=0;t<R;t++) {
                std::copy_n(&c[t*K],K,a->out+t*(K+K/32));
                std::copy_n(&v[t*K/32],K/32,a->out+t*(K+K/32)+K);
            }
        } else if(a->op==MNB_CHECK_ACT || a->op==MNB_CHECK_NORM) {
            const bool activation=a->op==MNB_CHECK_ACT;
            const uint64_t n=activation?a->index:l.at(name).k*l.at(name).n;
            sizes(n,n);
            Memory b(R*n*4);
            s->put(a->in,b.p,R*n);
            if(activation) s->act(b.f(),b.f(),R*n);
            else if(name=="ssm_norm.weight") s->launch(mk::head_norm_kernel,s->blocks(R*d.rnn_heads),256,b.f(),l.f(name),s->codes.as<int8_t>(),s->scales.f(),rows,d.rnn_heads,d.rnn_value,d.rms_eps);
            else {
                need(name.size()>11 && name.compare(name.size()-11,11,"norm.weight")==0,"unknown norm");
                const bool index=name.compare(0,8,"indexer.")==0;
                s->norm(b.f(),l.f(name),index?l.f(name.substr(0,name.size()-6)+"bias"):nullptr,b.f(),rows,n);
            }
            rows_out(b,n);
        } else if(a->op==MNB_CHECK_READ) {
            need(name.find("_read.weight")!=std::string::npos,"unknown read");
            sizes(E*S,E);
            s->put(a->in,s->X.p,R*E*S);
            s->launch(mk::read_kernel,s->blocks(R*E),256,s->X.f(),l.f(name),s->y.f(),R*E,d.streams);
            rows_out(s->y,E);
        } else if(a->op==MNB_CHECK_WRITE) {
            need(name=="hc_attn_mix.weight" || name=="hc_ffn_mix.weight","unknown write");
            sizes(E*S+E,E*S);
            split({{&s->X,E*S},{&s->y,E}});
            s->write(l,name.c_str(),name=="hc_attn_mix.weight"?"hc_attn_write.weight":"hc_ffn_write.weight",s->y.f(),nullptr,rows);
            rows_out(s->X,E*S);
        } else if(a->op==MNB_CHECK_CACHE) {
            need(l.l.mixer==MNB_MIXER_ATTENTION,"wrong kind of block");
            need(a->index<=d.capacity-rows,"invalid position");
            sizes(2*D+I,2*D+I);
            split({{&s->keys,D},{&s->values,D},{&s->index_keys,I}});
            s->cache(l,a->index,rows);
            s->dev->wait();
            uint64_t at=0;
            for(const auto &p: std::vector<Part>{{&l.key,D},{&l.value,D},{&l.index,I}}) {
                std::vector<uint16_t> v(R*p.n);
                hip(hipMemcpy(v.data(),p.to->as<uint16_t>()+a->index*p.n,v.size()*2,hipMemcpyDeviceToHost),"cannot read from the device");
                for(uint64_t t=0;t<R;t++) for(uint64_t e=0;e<p.n;e++) a->out[t*(2*D+I)+at+e]=mnb::half_to_float(v[t*p.n+e]);
                at+=p.n;
            }
        } else if(a->op==MNB_CHECK_SCORES) {
            kind(MNB_MIXER_ATTENTION);
            const uint64_t held=end+rows;
            sizes(G*(I+1),held);
            split({{&s->iq,G*I},{&s->iw,G}});
            // Decode has no score buffer when the index covers the whole
            // context. The diagnostic still needs every score in these rows.
            Memory scratch(R*held*4);
            std::swap(scratch,s->score);
            try {s->scores(l,end,rows); s->get(s->score.p,a->out,R*held);}
            catch(...) {
                (void)hipStreamSynchronize(s->dev->stream);
                std::swap(scratch,s->score);
                throw;
            }
            std::swap(scratch,s->score);
        } else if(a->op==MNB_CHECK_SELECT) {
            kind(MNB_MIXER_ATTENTION);
            const uint64_t most=std::min(end+rows,d.index_top_k);
            sizes(G*(I+1),most);
            split({{&s->iq,G*I},{&s->iw,G}});
            std::vector<int32_t> c(R*most);
            whole_batch([&]{s->select(l,end,rows); bytes(s->chosen,c.size()*4,c.data());});
            for(size_t i=0;i<c.size();i++) a->out[i]=float(c[i]);
        } else if(a->op==MNB_CHECK_ATTEND) {
            kind(MNB_MIXER_ATTENTION);
            const uint64_t most=std::min(end+rows,d.index_top_k);
            sizes(A+most,A);
            std::vector<int32_t> c(R*most,-1),n(R);
            for(uint64_t t=0;t<R;t++) {
                const float *x=a->in+t*(A+most)+A;
                for(uint64_t i=0;i<most && x[i]>=0;i++) {
                    need(x[i]<=float(end+t),"invalid position");
                    c[t*most+i]=int32_t(x[i]);
                    n[t]++;
                }
                need(n[t]>0,"no positions");
            }
            Memory both(R*most*4);
            split({{&s->h,A},{&both,most}});
            whole_batch([&]{
                hip(hipMemcpy(s->chosen.p,c.data(),c.size()*4,hipMemcpyHostToDevice),"cannot write to the device");
                hip(hipMemcpy(s->counts.p,n.data(),n.size()*4,hipMemcpyHostToDevice),"cannot write to the device");
                s->attend(l,s->h.f(),s->o.f(),end,rows);
                rows_out(s->o,A);
            });
        } else if(a->op==MNB_CHECK_UPDATE) {
            kind(MNB_MIXER_RECURRENT);
            const uint64_t H=d.rnn_heads,V=d.rnn_value,size=H*V*d.rnn_key,n=s->U+H*V+H+H*d.rnn_steps;
            need(a->in_count==R*n && a->out_count==R*H*V+size,"wrong buffer size");
            split({{&s->u,s->U},{&s->gate,H*V},{&s->alpha,H},{&s->beta,H*d.rnn_steps}});
            s->update(l,end,rows);
            s->get(s->o.p,a->out,R*H*V);
            s->get(l.state.f()+((end+rows)%s->slots)*size,a->out+R*H*V,size);
        } else throw std::runtime_error("unknown check");
    });
}
}

MNB_EXPERT_OBSERVER_EXPORT()
