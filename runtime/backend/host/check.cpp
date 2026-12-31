// moenet-native-check: compares a backend with the CPU reference.
// Without a model it generates one: codes and scales are drawn directly, so no
// weight is ever rounded. The report names the card, but no serial number,
// address, host name or path.
#include "gguf.hpp"
#include "library.hpp"
#include "expert-stats.hpp"
#include "expert-pool.hpp"
#include "border-check.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <thread>

namespace {
using Row=std::vector<float>;
void require(bool ok,const std::string &why) {if(!ok) throw std::runtime_error(why);}

struct Random {
    uint64_t s;
    uint64_t next() {
        uint64_t z=s+=0x9e3779b97f4a7c15ull;
        z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;
        z=(z^(z>>27))*0x94d049bb133111ebull;
        return z^(z>>31);
    }
    double unit() {return double(next()>>11)*0x1p-53;}
    double normal() {const double r=std::sqrt(-2*std::log(1-unit())); return r*std::cos(6.283185307179586*unit());}
};

// ---- generated weights ----------------------------------------------------
std::vector<uint8_t> generate(const mnb::Shape &s,uint32_t type,uint64_t seed) {
    Random r{seed};
    std::vector<uint8_t> v(mnb::row_bytes(type,s.k)*s.n*s.m);
    const std::string name(s.name);
    const auto has=[&](const char *part) {return name.find(part)!=std::string::npos;};
    const double sd=1/std::sqrt(double(s.k));
    uint8_t *p=v.data();
    if(type==MNB_Q8_0) for(uint64_t b=0;b<s.n*s.m*(s.k/32);b++,p+=34) {
        const uint16_t h=mnb::float_to_half(float(sd/73*(0.5+r.unit())));
        std::memcpy(p,&h,2);
        for(int j=0;j<32;j++) p[2+j]=uint8_t(int8_t(int(r.next()%255)-127));
    } else if(type==MNB_MXFP4) for(uint64_t b=0;b<s.n*s.m*(s.k/32);b++,p+=17) {
        p[0]=uint8_t(127+int(std::lround(std::log2(sd/5.85)))+int(r.next()%3));
        for(int j=0;j<2;j++) {const uint64_t x=r.next(); std::memcpy(p+1+8*j,&x,8);}
        // One expert has a row whose scales span more than NVFP4 can hold, the last one a
        // block of zeros with a large scale, which must not matter.
        const uint64_t row=b/(s.k/32),at=b%(s.k/32);
        if(s.m>2 && row==s.m/2*s.n+s.n/2 && at==1) p[0]=uint8_t(p[0]-20);
        if(s.m>2 && row==(s.m-1)*s.n+1 && at==1) {p[0]=uint8_t(p[0]+30); std::memset(p+1,0x80,16);}
    } else for(uint64_t i=0;i<s.k*s.n*s.m;i++) {
        double x=r.normal();
        if(has("norm")) x=has("bias")?0.1*x:1+0.2*x;
        else if(has("_mix")) x=(i%(s.k+1)?0:0.9)+0.05*x;
        else if(has("hc_")) x=0.5+0.2*x;
        else if(name=="ssm_a.weight") x=-0.02-0.3*r.unit();
        else if(name=="ssm_dt.bias") x=-2+x;
        else if(name=="ssm_conv1d.weight") x*=0.5;
        else if(name=="exp_probs_b.bias") x*=0.02;
        else x*=sd;
        const float f=float(x);
        if(type==MNB_F32) std::memcpy(p+4*i,&f,4);
        else {
            uint32_t u; std::memcpy(&u,&f,4);
            const uint16_t h=type==MNB_F16?mnb::float_to_half(f):uint16_t(u>>16);
            std::memcpy(p+2*i,&h,2);
        }
    }
    // Experts 3i, 3i+1 and 3i+2 get equal router scores, so the cut always falls into a tie.
    // Every row picks experts 0 to 2, so there are groups of as many rows as a batch has.
    if(name=="exp_probs_b.bias" && type==MNB_F32) {
        float f; std::memcpy(&f,&v[0],4);
        f+=2; std::memcpy(&v[0],&f,4);
    }
    if(name=="ffn_gate_inp.weight" || name=="exp_probs_b.bias") {
        const bool gate=name[0]=='f';
        const size_t row=gate?mnb::row_bytes(type,s.k):mnb::row_bytes(type,1);
        for(uint64_t i=0;i<(gate?s.n:s.k);i++) std::memcpy(&v[i*row],&v[i/3*3*row],row);
    }
    return v;
}

// A type for each generated tensor, so that every supported one is covered.
uint32_t generated_type(const mnb::Shape &s,int32_t block) {
    const std::string n(s.name);
    if(n.find("_exps")!=std::string::npos) return MNB_MXFP4;
    if(n.find("_mix")!=std::string::npos || n=="indexer.proj.weight") return MNB_BF16;
    if(n=="ffn_gate_inp.weight") return block%2?MNB_F16:MNB_F32;
    if(!s.quantized) return MNB_F32;
    if((n=="attn_output.weight" || n=="ssm_beta.weight") && block%2) return MNB_BF16;
    return MNB_Q8_0;
}

mnb_segment_desc generated_model(bool full,std::vector<mnb_layer> &layers) {
    mnb_segment_desc d{};
    d.struct_size=sizeof(d); d.parts=MNB_PART_LAYERS;
    layers={{0,MNB_MIXER_ATTENTION,MNB_FFN_ROUTED,0},{1,MNB_MIXER_RECURRENT,MNB_FFN_ROUTED,0},
            {2,MNB_MIXER_RECURRENT,MNB_FFN_NONE,0},{3,MNB_MIXER_RECURRENT,MNB_FFN_DENSE,0}};
    d.layers=layers.data(); d.n_layers=uint32_t(layers.size());
    d.max_rows=16; d.max_rollback=7;
    d.streams=3; d.index_heads=full?4:2; d.rnn_steps=3; d.rnn_conv=4;
    d.width=full?3072:512; d.heads=full?16:4; d.head_dim=full?256:64; d.index_dim=full?128:32;
    d.index_top_k=full?2048:24; d.capacity=full?32768:256;
    d.rnn_heads=full?24:4; d.rnn_key=128; d.rnn_value=full?64:32;
    d.dense_width=full?12288:1024; d.experts=full?24:96; d.experts_used=full?10:4;
    d.expert_width=full?4096:512; d.latent=full?768:128;
    d.rms_eps=1e-5f; d.norm_eps=1e-6f; d.expert_scale=3.16f; d.relu_clamp=16; d.decay_min=0;
    return d;
}

// ---- measuring ------------------------------------------------------------
double error(const float *a,const float *ref,size_t n) {
    double d=0,r=0;
    for(size_t i=0;i<n;i++) {
        if(!std::isfinite(a[i])) return INFINITY;
        d+=(double(a[i])-ref[i])*(double(a[i])-ref[i]);
        r+=double(ref[i])*ref[i];
    }
    return r?std::sqrt(d/r):d?INFINITY:0;
}
double cosine(const float *a,const float *b,size_t n) {
    double x=0,y=0,z=0;
    for(size_t i=0;i<n;i++) {x+=double(a[i])*b[i]; y+=double(a[i])*a[i]; z+=double(b[i])*b[i];}
    return y&&z?x/std::sqrt(y*z):0;
}
double quantile(std::vector<double> v,double q) {
    std::sort(v.begin(),v.end());
    return v.empty()?0:v[size_t(q*double(v.size()-1))];
}

struct Options {
    std::string backend="cpu",path,input,dump,options;
    std::vector<std::string> gguf;
    int device=0,first=-1,last=-1,rows=16,total=256,threads=0;
    bool full=true,speed=true,long_attention=true,segment_only=false,layer_time=false,flash=false,check_stats=false,check_pool=false,check_border=false;
};

struct Check {
    Options o;
    mnb::Library cpu{"cpu"};
    std::unique_ptr<mnb::Library> lib;
    std::vector<mnb_layer> layers;
    mnb_segment_desc d{};
    std::vector<std::unique_ptr<mnb::Gguf>> files;
    std::vector<const mnb::Gguf *> views;
    Row recorded; // residual rows
    Row next;     // the reference's output of the last block: the real input of the next
    size_t failures=0,checks=0;
    struct Times {std::string path; std::vector<double> busy,idle,late; bool failed;};
    mutable std::vector<Times> times;
    std::string name;   // the path under test
    bool many=false;    // several paths: each writes its own dump
    bool fp4=false; // 4-bit expert inputs: compared with a reference of their own

    void report(const std::string &what,double worst,double limit) {
        const bool bad=!(worst<=limit);
        checks++;
        failures+=bad;
        std::printf("  %-34s error %.2e  limit %.1e  %s\n",what.c_str(),worst,limit,bad?"FAIL":"ok");
        if(tiny.rows) std::printf("    %zu small rows counted as a tenth of the typical row, worst error against their own size %.2e\n",tiny.rows,tiny.error);
        tiny={};
    }
    // Composite results. Correct code can exceed 1e-3: a last-bit difference may flip an
    // 8-bit input code of a later product, and one flip costs nearly 1e-3 of a row. Above
    // 1e-3 the result therefore passes only with proof from `chain`: the same operation,
    // done step by step on the device, where every step agrees with the reference on the
    // inputs that really occurred, and the last step gives the device's own result. The
    // proof is checked below 1e-3 too: small mistakes in the wiring show up only there.
    static constexpr double plain=1e-3,highest=1e-2,gross=0.1;
    double usual=0; // 90% of the errors that last-bit changes make in the judged segment
    struct Proof {double step=INFINITY,end=INFINITY;};
    template<class F> void composite(const std::string &what,double error,F chain) {
        const Proof p=chain();
        const bool proven=p.step<=1e-5 && p.end<=1e-5;
        report(what,error,error>plain && proven?highest:plain);
        std::printf("    its steps: worst error %.2e, together against the result %.2e, %s\n",p.step,p.end,proven?"ok":"FAIL");
        checks++;
        failures+=!proven;
    }
    void same(const std::string &what,const Row &a,const Row &b) {
        const bool bad=a.size()!=b.size() || std::memcmp(a.data(),b.data(),a.size()*4);
        checks++;
        failures+=bad;
        std::printf("  %-34s %s\n",what.c_str(),bad?"FAIL, results differ":"bit-identical");
    }

    size_t width() const {return size_t(d.width)*d.streams;}
    static Row slice(const Row &x,size_t from,size_t n) {return Row(x.begin()+ptrdiff_t(from),x.begin()+ptrdiff_t(from+n));}

    // Residual rows from `at`, recorded or generated.
    Row residuals(size_t at,size_t rows) const {
        if(!recorded.empty()) {
            require((at+rows)*width()<=recorded.size(),"not enough recorded rows");
            return slice(recorded,at*width(),rows*width());
        }
        Row x(rows*width());
        for(size_t t=0;t<rows;t++) {
            Random r{0x5eed+at+t};
            for(size_t i=0;i<width();i++) x[t*width()+i]=float(r.normal()*(i%97==0?8:1));
        }
        return x;
    }

    template<class F> void tensors(const mnb_segment_desc &part,F add) const {
        if(!views.empty()) mnb::each_tensor(views,part,add);
        else for(uint32_t i=0;i<part.n_layers;i++) {
            const int32_t block=part.layers[i].block;
            uint64_t seed=uint64_t(block)*1000;
            for(const auto &t: mnb::block_tensors(part,part.layers[i])) {
                const uint32_t type=generated_type(t,block);
                const auto bytes=generate(t,type,++seed);
                add(mnb::upload(t.name,block,{type,t.k,t.n,t.m,bytes.data(),bytes.size()}));
            }
        }
    }
    void load(mnb::Session &s,const mnb_segment_desc &part,mnb::ResidentPool *pool=nullptr) {
        s.create(part);
        if(pool) pool->install(s,part,part.layers[0].block,256,"synthetic");
        tensors(part,[&](const mnb_tensor &t) {
            if(pool) pool->upload(t);
            s.ok(s.lib.segment_tensor(s.seg,&t));
        });
        s.ok(s.lib.segment_finish(s.seg));
    }

    Row check(const mnb::Session &s,uint32_t op,int32_t block,const char *name,uint32_t index,uint32_t rows,const Row &in,size_t out) const {
        Row y(out,NAN);
        mnb_check_args a{};
        a.struct_size=sizeof(a); a.op=op; a.block=block; a.index=index; a.name=name; a.rows=rows;
        a.in=in.data(); a.in_count=in.size(); a.out=y.data(); a.out_count=y.size();
        s.ok(s.lib.segment_check(s.seg,&a));
        return y;
    }

    // The device's result for `in`, after another input went through the same
    // operation: an operation that writes nothing cannot pass with old contents.
    Row fresh(const mnb::Session &s,uint32_t op,int32_t block,const char *name,uint32_t index,uint32_t rows,const Row &in,size_t out) const {
        Row other(in.rbegin(),in.rend());
        for(float &v: other) v*=-0.75f;
        check(s,op,block,name,index,rows,other,out);
        return check(s,op,block,name,index,rows,in,out);
    }

    // The error of a row counts against the size of that row. Among many rows are some whose terms nearly
    // cancel: their ordinary absolute error is then large beside almost nothing, in batches of any size.
    // So above 16 rows a row counts as at least a tenth of the typical row. report() says how often.
    static constexpr double least_row=0.1;
    static constexpr uint32_t round_rows=16; // up to this many rows every row counts as it is
    struct Small {size_t rows=0; double error=0;};
    mutable Small tiny;
    double rows_error(const Row &a,const Row &b,uint32_t rows) const {
        double worst=0;
        const size_t n=a.size()/rows;
        std::vector<double> size;
        if(rows>round_rows) for(uint32_t t=0;t<rows;t++) {
            double sum=0;
            for(size_t i=0;i<n;i++) sum+=double(b[t*n+i])*b[t*n+i];
            size.push_back(std::sqrt(sum));
        }
        const double least=size.empty()?0:least_row*quantile(size,0.5);
        for(uint32_t t=0;t<rows;t++) {
            double e=error(&a[t*n],&b[t*n],n);
            if(e && !size.empty() && size[t]<least && std::isfinite(e)) {
                tiny.rows++;
                tiny.error=std::max(tiny.error,e);
                e*=size[t]/least;
            }
            worst=std::max(worst,e);
        }
        return worst;
    }

    // Normalised rows, as the operations inside a block receive them.
    Row normalised(size_t at,uint32_t rows,uint64_t n) const {
        Row x(rows*n);
        for(uint32_t t=0;t<rows;t++) {
            if(!recorded.empty() && n<=d.width) {
                for(uint64_t i=0;i<n;i++) x[t*n+i]=recorded[(at+t)*width()+i*d.streams];
            } else {
                Random r{at*7919+t};
                for(uint64_t i=0;i<n;i++) x[t*n+i]=float(r.normal()*(i%61==0?6:1)*(i/32%11==3?0.01:1));
            }
            double s=0;
            for(uint64_t i=0;i<n;i++) s+=double(x[t*n+i])*x[t*n+i];
            s=std::sqrt(double(n)/std::max(s,1e-30));
            for(uint64_t i=0;i<n;i++) x[t*n+i]=float(x[t*n+i]*s);
        }
        if(n>=64) std::fill_n(x.begin(),32,0.f);                     // an empty block in the first row
        if(rows>1 && n>=64) for(int i=0;i<32;i++) x[n+i]*=1e-37f;    // and a vanishing one in the second
        return x;
    }

    Row router_bias(int32_t block) const {
        Row v(d.experts);
        if(!views.empty()) {
            const std::string id="blk."+std::to_string(block)+".exp_probs_b.bias";
            for(const auto *g: views) if(g->tensors.count(id)) {
                require(g->tensors.at(id).type==MNB_F32,"router bias must be F32");
                std::memcpy(v.data(),g->tensors.at(id).data,v.size()*4);
            }
            return v;
        }
        uint64_t seed=uint64_t(block)*1000;
        for(const auto &l: layers) if(l.block==block) for(const auto &t: mnb::block_tensors(d,l)) {
            ++seed;
            if(!std::strcmp(t.name,"exp_probs_b.bias")) {
                const auto b=generate(t,MNB_F32,seed);
                std::memcpy(v.data(),b.data(),b.size());
            }
        }
        return v;
    }

    void router(const mnb::Session &ref,const mnb::Session &dev,int32_t block,uint32_t rows,const Row &x) {
        const uint32_t U=d.experts_used,N=d.experts;
        const Row a=check(dev,MNB_CHECK_ROUTER,block,nullptr,0,rows,x,rows*2*U),b=check(ref,MNB_CHECK_ROUTER,block,nullptr,0,rows,x,rows*2*U);
        const Row z=check(ref,MNB_CHECK_LINEAR,block,"ffn_gate_inp.weight",0,rows,x,rows*N),bias=router_bias(block);
        double worst=0;
        int ties=0;
        for(uint32_t t=0;t<rows;t++) {
            const float *p=&a[t*2*U],*q=&b[t*2*U];
            if(std::equal(p,p+U,q)) {worst=std::max(worst,error(p+U,q+U,U)); continue;}
            // Different experts are acceptable only for a near tie at the cut, and the
            // generated model's equal scores must go to the lowest number.
            if(views.empty()) for(uint32_t i=0;i<U;i++) {
                const int e=int(p[i]);
                if(e%3 && !std::count(p,p+U,float(e-1))) worst=INFINITY;
            }
            std::vector<double> s(N);
            for(uint32_t i=0;i<N;i++) {
                const double logit=z[t*N+i];
                s[i]=((d.parts & MNB_PART_LOGIT_ROUTER_V1)?logit:1/(1+std::exp(-logit)))+bias[i];
            }
            std::sort(s.rbegin(),s.rend());
            if(U<N && s[U-1]-s[U]<1e-6) ties++; else worst=INFINITY;
        }
        report("router"+(ties?", "+std::to_string(ties)+" near ties":std::string()),worst,1e-5);
    }

    void one_block(mnb::Session &ref,mnb::Session &dev,const mnb_layer &l) {
        auto part=d;
        part.layers=&l; part.n_layers=1;
        load(ref,part);
        load(dev,part);
        const uint32_t rows=d.max_rows;
        const uint64_t E=d.width;
        std::printf("block %d: %s, %s\n",l.block,l.mixer==MNB_MIXER_ATTENTION?"attention":"recurrent",
            l.ffn==MNB_FFN_ROUTED?"routed experts":l.ffn==MNB_FFN_DENSE?"dense":"no feed-forward");
        const auto compare=[&](uint32_t op,const char *name,uint32_t index,uint32_t n,const Row &in,size_t out) {
            return rows_error(fresh(dev,op,l.block,name,index,n,in,out),check(ref,op,l.block,name,index,n,in,out),n);
        };
        for(const auto &t: mnb::block_tensors(part,l)) if(t.quantized) {
            const Row x=normalised(17,rows,t.k);
            double worst=compare(MNB_CHECK_LINEAR,t.name,0,rows,x,rows*t.n);
            if(t.m>1) for(const uint64_t i: {t.m/2,t.m-1})
                worst=std::max(worst,compare(MNB_CHECK_LINEAR,t.name,uint32_t(i),rows,x,rows*t.n));
            report(t.name,worst,1e-5);
            if(fp4 && std::string(t.name).find("_exps")!=std::string::npos) {
                // Values halfway between two 4-bit codes, and blocks at the largest scale and at none.
                Row h(rows*t.k);
                const float tie[]={.25f,-.75f,1.25f,-1.75f,2.5f,-3.5f,5,-6,7,0,-.25f,.75f,-1.25f,1.75f,-2.5f,3.5f};
                for(size_t i=0;i<h.size();i++) h[i]=tie[i%t.k%16]*std::ldexp(1.f,int(i%t.k/32%5)-2*int(i/t.k%4))*(i%t.k/16%7==3?0.f:1.f);
                // They are exact ties only if the row's step is a power of two. Its largest value decides
                // that: 6*448 in the odd rows. 6.375/6 is a tie between two E4M3 scales.
                for(uint64_t r=1;r<rows;r+=2) for(uint64_t i=0;i<t.k;i++) {
                    float &v=h[r*t.k+i];
                    const float unit=std::ldexp(1.f,int(i/32%5)-2*int(r%4));
                    if(v==7*unit) v=(i/16%3==1?6.375f:6.f)*unit;
                    if(i==0) v=std::ldexp(2688.f,-2*int(r%4));
                }
                report(std::string(t.name)+", ties",compare(MNB_CHECK_LINEAR,t.name,0,rows,h,rows*t.n),1e-5);
                // Every expert: NVFP4 weights are converted at load, and a few may need the int8 product.
                double all=0;
                const Row one=slice(x,0,t.k);
                for(uint64_t i=0;i<t.m;i++) all=std::max(all,compare(MNB_CHECK_LINEAR,t.name,uint32_t(i),1,one,t.n));
                report(std::string(t.name)+", all "+std::to_string(t.m),all,1e-5);
            }
        }
        steps(ref,dev,l);
        const Row x=normalised(31,rows,E);
        // A mixer check changes the state, so every one starts from an empty state at `at`.
        const auto both=[&](const std::string &what,uint32_t op,uint32_t n,const Row &in,uint32_t at=0) {
            const auto from=[&](const mnb::Session &s,const Row &q) {
                s.ok(s.lib.segment_reset(s.seg));
                if(at) s.ok(s.lib.segment_seek(s.seg,at));
                return check(s,op,l.block,nullptr,0,n,q,n*E);
            };
            const Row a=from(dev,in);
            composite(what,rows_error(a,from(ref,in),n),[&] {
                for(const auto *s: {&ref,&dev}) {
                    s->ok(s->lib.segment_reset(s->seg));
                    if(at) s->ok(s->lib.segment_seek(s->seg,at));
                }
                return op==MNB_CHECK_MIXER?mixer_chain(ref,dev,l,n,in,at,a):ffn_chain(ref,dev,l,n,in,a);
            });
        };
        both("mixer, from the start",MNB_CHECK_MIXER,rows,x);
        if(l.mixer==MNB_MIXER_ATTENTION && d.index_top_k+3+rows<=d.capacity) {
            // Beyond top_k the index chooses the keys, here among many equal scores.
            both("mixer, indexed keys",MNB_CHECK_MIXER,rows,x,d.index_top_k+3);
        }
        if(l.ffn==MNB_FFN_ROUTED) router(ref,dev,l.block,rows,x);
        if(l.ffn!=MNB_FFN_NONE) for(const uint32_t n: {1u,rows}) {
            const Row q=normalised(77,n,E);
            Row in;
            for(uint32_t t=0;t<n;t++) {
                in.insert(in.end(),&x[t*E],&x[t*E]+E);
                if(l.ffn==MNB_FFN_ROUTED) in.insert(in.end(),&q[t*E],&q[t*E]+E);
            }
            both("feed-forward, "+std::to_string(n)+" rows",MNB_CHECK_FFN,n,in);
        }
        const uint32_t total=std::min(std::max(64u,2*rows),d.capacity);
        const Row in=recorded.empty() || next.empty()?residuals(0,total):next,a=run(dev,in,rows),b=run(ref,in,rows);
        next=b;
        std::vector<double> e;
        for(uint32_t t=0;t<total;t++) e.push_back(error(&a[t*width()],&b[t*width()],width()));
        composite("whole block, 99% of rows",quantile(e,0.99),[&] {return block_chain(ref,dev,l,in,a);});
        std::printf("    median %.2e, worst row %.2e\n",quantile(e,0.5),quantile(e,1));
    }

    // Runs one step on the device, compares it with the reference on the same input and
    // returns the device's result, which is the input of the next step.
    struct Steps {
        const Check &c;
        const mnb::Session &ref,&dev;
        int32_t block;
        double worst=0;
        Row operator()(uint32_t op,const char *name,uint32_t index,uint32_t rows,const Row &in,size_t out) {
            const Row a=c.check(dev,op,block,name,index,rows,in,rows*out),b=c.check(ref,op,block,name,index,rows,in,rows*out);
            worst=std::max(worst,op==MNB_CHECK_SELECT || op==MNB_CHECK_CACHE?(a==b?0:INFINITY):c.rows_error(a,b,rows));
            return a;
        }
        Row linear(const char *name,uint32_t rows,const Row &in,size_t out) {return (*this)(MNB_CHECK_LINEAR,name,0,rows,in,out);}
        // Any number of vectors, in calls of at most max_rows.
        Row act(const Row &x,size_t n) {
            Row y;
            for(size_t at=0;at<x.size();at+=n*c.d.max_rows) {
                const uint32_t rows=uint32_t(std::min<size_t>(c.d.max_rows,(x.size()-at)/n));
                const Row z=(*this)(MNB_CHECK_ACT,nullptr,uint32_t(n),rows,slice(x,at,rows*n),n);
                y.insert(y.end(),z.begin(),z.end());
            }
            return y;
        }
    };

    // A block put together from the device's own steps in the order the header prescribes.
    // First the first batch, every step against the reference. Then the last batch, which
    // starts from the state that earlier batches left, on the device only.
    Proof block_chain(const mnb::Session &ref,const mnb::Session &dev,const mnb_layer &l,const Row &in,const Row &result) const {
        const uint32_t rows=d.max_rows,total=uint32_t(in.size()/width());
        const size_t E=d.width,S=d.streams;
        Proof p{0,0};
        for(const uint32_t at: {0u,total-rows}) {
            Steps s{*this,ref,dev,l.block};
            const Row X=slice(in,at*width(),rows*width());
            const auto begin=[&] {
                for(const auto *q: {&ref,&dev}) {
                    q->ok(q->lib.segment_reset(q->seg));
                    Row y(rows*width());
                    if(q==&dev) for(uint32_t b=0;b<at;b+=rows) q->decode(b,std::min(rows,at-b),&in[b*width()],y.data());
                }
            };
            const auto read=[&](const char *w,const char *norm,const Row &x) {
                return s(MNB_CHECK_NORM,norm,0,rows,s(MNB_CHECK_READ,w,0,rows,x,E),E);
            };
            const auto write=[&](const char *mix,const Row &x,const Row &update) {
                Row y;
                for(uint32_t t=0;t<rows;t++) {
                    y.insert(y.end(),&x[t*E*S],&x[t*E*S]+E*S);
                    y.insert(y.end(),&update[t*E],&update[t*E]+E);
                }
                return s(MNB_CHECK_WRITE,mix,0,rows,y,E*S);
            };
            const auto add=[&](const Proof &q) {p.step=std::max({p.step,q.step,q.end});};
            const Row a=read("hc_attn_read.weight","attn_norm.weight",X);
            begin();
            const Row m=check(dev,MNB_CHECK_MIXER,l.block,nullptr,0,rows,a,rows*E);
            if(!at) {begin(); add(mixer_chain(ref,dev,l,rows,a,0,m));}
            Row Y=write("hc_attn_mix.weight",X,m);
            if(l.ffn!=MNB_FFN_NONE) {
                Row f=read("hc_ffn_read.weight","ffn_norm.weight",Y);
                if(l.ffn==MNB_FFN_ROUTED) {
                    const Row q=read("hc_moe_read.weight","ffn_pre_exp_norm.weight",X);
                    Row both;
                    for(uint32_t t=0;t<rows;t++) {
                        both.insert(both.end(),&f[t*E],&f[t*E]+E);
                        both.insert(both.end(),&q[t*E],&q[t*E]+E);
                    }
                    f=both;
                }
                const Row y=check(dev,MNB_CHECK_FFN,l.block,nullptr,0,rows,f,rows*E);
                if(!at) add(ffn_chain(ref,dev,l,rows,f,y));
                Y=write("hc_ffn_mix.weight",Y,y);
            }
            p.step=std::max(p.step,s.worst);
            p.end=std::max(p.end,rows_error(Y,slice(result,at*width(),rows*width()),rows));
        }
        return p;
    }

    Proof mixer_chain(const mnb::Session &ref,const mnb::Session &dev,const mnb_layer &l,uint32_t rows,const Row &x,uint32_t at,const Row &result) const {
        Steps s{*this,ref,dev,l.block};
        const auto join=[&](std::initializer_list<std::pair<const Row *,size_t>> parts) {
            Row y;
            for(uint32_t t=0;t<rows;t++) for(const auto &p: parts)
                y.insert(y.end(),p.first->begin()+ptrdiff_t(t*p.second),p.first->begin()+ptrdiff_t((t+1)*p.second));
            return y;
        };
        const size_t E=d.width;
        Row out;
        if(l.mixer==MNB_MIXER_ATTENTION) {
            const size_t A=size_t(d.heads)*d.head_dim,D=d.head_dim,G=d.index_heads,I=d.index_dim;
            const size_t most=std::min(at+rows,d.index_top_k);
            const Row q=s.linear("attn_q.weight",rows,x,A),k=s.linear("attn_k.weight",rows,x,D),v=s.linear("attn_v.weight",rows,x,D),
                iw=s.linear("indexer.proj.weight",rows,x,G),
                ik=s(MNB_CHECK_NORM,"indexer.k_norm.weight",0,rows,s.linear("indexer.attn_k.weight",rows,x,I),I),
                iq=s.linear("indexer.attn_q_b.weight",rows,s(MNB_CHECK_NORM,"indexer.q_norm.weight",0,rows,x,E),G*I);
            s(MNB_CHECK_CACHE,nullptr,at,rows,join({{&k,D},{&v,D},{&ik,I}}),2*D+I);
            const Row chosen=s(MNB_CHECK_SELECT,nullptr,0,rows,join({{&iq,G*I},{&iw,G}}),most);
            out=s(MNB_CHECK_ATTEND,nullptr,0,rows,join({{&q,A},{&chosen,most}}),A);
        } else {
            const size_t H=d.rnn_heads,V=d.rnn_value,D=d.rnn_key,R=d.rnn_steps;
            const Row q=s.linear("attn_q.weight",rows,x,H*D),k=s.linear("attn_k.weight",rows,x,H*D*R),v=s.linear("attn_v.weight",rows,x,H*V*R),
                gate=s.linear("attn_gate.weight",rows,x,H*V),alpha=s.linear("ssm_alpha.weight",rows,x,H),beta=s.linear("ssm_beta.weight",rows,x,H*R),
                in=join({{&q,H*D},{&k,H*D*R},{&v,H*V*R},{&gate,H*V},{&alpha,H},{&beta,H*R}});
            const size_t n=H*V,all=rows*n+H*V*D;
            const Row a=check(dev,MNB_CHECK_UPDATE,l.block,nullptr,0,rows,in,all),b=check(ref,MNB_CHECK_UPDATE,l.block,nullptr,0,rows,in,all);
            out=slice(a,0,rows*n);
            s.worst=std::max({s.worst,rows_error(out,slice(b,0,rows*n),rows),error(&a[rows*n],&b[rows*n],H*V*D)});
        }
        const Row y=s.linear("attn_output.weight",rows,out,E);
        return {s.worst,rows_error(y,result,rows)};
    }

    Proof ffn_chain(const mnb::Session &ref,const mnb::Session &dev,const mnb_layer &l,uint32_t rows,const Row &in,const Row &result) const {
        Steps s{*this,ref,dev,l.block};
        const size_t E=d.width,U=d.experts_used,Z=d.latent,F=d.expert_width;
        if(l.ffn==MNB_FFN_DENSE) {
            const Row y=s.linear("ffn_down.weight",rows,s.act(s.linear("ffn_up.weight",rows,in,d.dense_width),d.dense_width),E);
            return {s.worst,rows_error(y,result,rows)};
        }
        Row f,q;
        for(uint32_t t=0;t<rows;t++) {
            const float *p=&in[t*2*E];
            f.insert(f.end(),p,p+E);
            q.insert(q.end(),p+E,p+2*E);
        }
        const Row pick=s(MNB_CHECK_ROUTER,nullptr,0,rows,q,2*U),latent=s.linear("ffn_latent_down.weight",rows,q,Z);
        Row up,part;
        // All rows of an expert in one call. Job j is choice j % U of row j / U.
        std::map<uint32_t,std::vector<size_t>> jobs;
        for(size_t j=0;j<rows*U;j++) jobs[uint32_t(pick[j/U*2*U+j%U])].push_back(j);
        const auto experts=[&](const char *name,size_t k,size_t n,const std::function<const float *(size_t)> &from) {
            Row to(rows*U*n);
            for(const auto &e: jobs) for(size_t at=0;at<e.second.size();at+=rows) {
                const size_t count=std::min<size_t>(rows,e.second.size()-at);
                Row x;
                for(size_t i=0;i<count;i++) {const float *v=from(e.second[at+i]); x.insert(x.end(),v,v+k);}
                const Row y=s(MNB_CHECK_LINEAR,name,e.first,uint32_t(count),x,n);
                for(size_t i=0;i<count;i++) std::copy_n(&y[i*n],n,&to[e.second[at+i]*n]);
            }
            return to;
        };
        up=s.act(experts("ffn_up_exps.weight",Z,F,[&](size_t j) {return &latent[j/U*Z];}),F);
        part=experts("ffn_down_exps.weight",F,Z,[&](size_t j) {return &up[j*F];});
        const Row shared=s.linear("ffn_down_shexp.weight",rows,s.act(s.linear("ffn_up_shexp.weight",rows,f,F),F),E);
        // The weighted sum over the experts is no step of its own. Devices may fuse it in
        // binary32 or use a wider type, and the last bit matters for the next product.
        double best=INFINITY;
        for(const int wide: {0,1,2}) {
            Row z(rows*Z);
            for(uint32_t t=0;t<rows;t++) for(size_t n=0;n<Z;n++) {
                double w=0;
                float a=0;
                for(size_t i=0;i<U;i++) {
                    const float g=pick[t*2*U+U+i],p=part[(t*U+i)*Z+n];
                    w+=double(g)*p;
                    a=wide==1?std::fma(g,p,a):a+g*p;
                }
                z[t*Z+n]=wide==2?float(w):a;
            }
            Row y=s.linear("ffn_latent_up.weight",rows,s(MNB_CHECK_NORM,"ffn_routed_norm.weight",0,rows,z,Z),E);
            for(size_t i=0;i<y.size();i++) y[i]+=shared[i];
            best=std::min(best,rows_error(y,result,rows));
        }
        return {s.worst,best};
    }

    // One operation between the products at a time, from the same inputs.
    void steps(const mnb::Session &ref,const mnb::Session &dev,const mnb_layer &l) {
        const uint32_t rows=d.max_rows;
        const size_t E=d.width,S=d.streams;
        uint64_t seed=uint64_t(l.block)*77+5;
        const auto normal=[&](size_t n,double scale) {
            Random r{seed++};
            Row x(n);
            for(float &v: x) v=float(scale*r.normal());
            return x;
        };
        const auto step=[&](uint32_t op,const char *name,size_t index,const Row &in,size_t out,uint32_t n,Row &a,Row &b) {
            b=check(ref,op,l.block,name,uint32_t(index),n,in,out);
            try {a=check(dev,op,l.block,name,uint32_t(index),n,in,out);}
            catch(const std::exception &e) {
                if(std::string(e.what()).find("unknown check")==std::string::npos) throw;
                checks++; failures++;
                std::printf("  step %-29s not provided, FAIL\n",name?name:"");
                return false;
            }
            return true;
        };
        Row a,b;
        const auto close=[&](const std::string &what,uint32_t op,const char *name,size_t index,const Row &in,size_t out) {
            if(step(op,name,index,in,rows*out,rows,a,b)) report("step "+what,rows_error(a,b,rows),1e-5);
        };
        const auto exact=[&](const std::string &what,uint32_t op,size_t index,const Row &in,size_t out) {
            if(step(op,nullptr,index,in,rows*out,rows,a,b)) same("step "+what,a,b);
        };
        const Row x=normalised(5,rows,E);
        Row halves=x; // with exact halves in one block, to test rounding to even
        for(int i=0;i<31;i++) halves[E+64+size_t(i)]=float(i)-15.5f;
        halves[E+95]=127;
        exact("input codes",MNB_CHECK_CODES,E,halves,E+E/32);
        const Row codes=b;
        for(const auto &t: mnb::block_tensors(d,l)) {
            const std::string n=t.name;
            const auto has=[&](const char *part) {return n.find(part)!=std::string::npos;};
            if(n=="attn_q.weight") {
                Row y;
                try {y=check(ref,MNB_CHECK_LINEAR_CODES,l.block,t.name,0,rows,codes,rows*t.n);} catch(const std::exception &) {} // BF16 file
                if(!y.empty()) close("product from codes",MNB_CHECK_LINEAR_CODES,t.name,0,codes,t.n);
            } else if(has("norm") && !has("bias")) {
                Row v=normal(rows*t.k,3); // every other row is small, so that the epsilon matters
                for(size_t i=0;i<v.size();i++) if(i/t.k%2) v[i]*=1e-3f;
                close(n,MNB_CHECK_NORM,t.name,0,v,t.k);
            }
            else if(has("_read")) close(n,MNB_CHECK_READ,t.name,0,normal(rows*E*S,1),E);
            else if(has("_mix")) close(n,MNB_CHECK_WRITE,t.name,0,normal(rows*E*(S+1),1),E*S);
        }
        if(l.ffn!=MNB_FFN_NONE) close("activation",MNB_CHECK_ACT,nullptr,E,normal(rows*E,8),E);
        if(l.mixer==MNB_MIXER_RECURRENT) {
            const size_t H=d.rnn_heads,V=d.rnn_value,D=d.rnn_key,R=d.rnn_steps,n=H*(D+R*(D+V))+H*V+H+H*R;
            if(step(MNB_CHECK_UPDATE,nullptr,0,normal(rows*n,1),rows*H*V+H*V*D,rows,a,b)) {
                const size_t cut=rows*H*V;
                report("step update, read-out",rows_error(slice(a,0,cut),slice(b,0,cut),rows),1e-5);
                {
                    double worst=0; // by head, not by row
                    for(size_t h=0;h<H;h++) worst=std::max(worst,error(&a[cut+h*V*D],&b[cut+h*V*D],V*D));
                    report("step update, state",worst,1e-5);
                }
            }
            return;
        }
        const size_t D=d.head_dim,G=d.index_heads,I=d.index_dim,A=d.heads*D;
        // The last case is a long context: every position but one.
        for(const uint32_t held: {rows,d.index_top_k+3+rows,d.capacity-1}) {
            if(held>d.capacity) continue;
            const bool all=held<=d.index_top_k;
            const std::string which=all?", all positions":held==d.capacity-1?", long":", selected";
            for(const auto *s: {&ref,&dev}) s->ok(s->lib.segment_seek(s->seg,held-rows));
            // Every index key appears twice, so equal scores test the tie rule.
            const uint32_t half=held/2;
            bool filled=true;
            Row got,want;
            for(uint32_t p=0;p<held && filled;) {
                const uint32_t n=std::min(rows,held-p);
                Row in=normal(n*(2*D+I),1);
                for(uint32_t t=0;t<n;t++) {
                    Random r{9000+(p+t)%half};
                    for(size_t i=0;i<I;i++) in[t*(2*D+I)+2*D+i]=float(r.normal());
                }
                filled=step(MNB_CHECK_CACHE,"cache",p,in,in.size(),n,a,b);
                got.insert(got.end(),a.begin(),a.end());
                want.insert(want.end(),b.begin(),b.end());
                p+=n;
            }
            if(!filled) continue;
            same("step cache"+which,got,want);
            const Row iq=normal(rows*G*(I+1),1);
            if(step(MNB_CHECK_SCORES,"scores",0,iq,rows*held,rows,a,b)) {
                double worst=0;
                for(uint32_t t=0;t<rows;t++) {
                    const size_t n=held-rows+t+1;
                    worst=std::max(worst,error(&a[t*held],&b[t*held],n));
                    for(size_t i=n;i<held;i++) if(a[t*held+i]!=-INFINITY) worst=INFINITY;
                }
                report("step scores"+which,worst,1e-5);
            }
            const Row score=b;
            const size_t most=std::min(held,d.index_top_k);
            const bool have=step(MNB_CHECK_SELECT,"select",0,iq,rows*most,rows,a,b);
            const Row chosen=b;
            if(have) report("step select"+which,selection(a,b,score,held,uint32_t(most),half),1e-6);
            Row q;
            const Row query=normal(rows*A,1);
            for(uint32_t t=0;t<rows;t++) {
                q.insert(q.end(),&query[t*A],&query[t*A]+A);
                q.insert(q.end(),&chosen[t*most],&chosen[t*most]+most);
            }
            close("attention sums"+which,MNB_CHECK_ATTEND,nullptr,0,q,A);
        }
    }

    // 0 for the same positions. Others count by how far their scores are from the
    // cut, relative to the largest score. Breaking the tie rule is never accepted.
    double selection(const Row &a,const Row &b,const Row &score,uint32_t held,uint32_t most,uint32_t half) const {
        double worst=0;
        for(uint32_t t=0;t<d.max_rows;t++) {
            const float *p=&a[t*most],*q=&b[t*most],*s=&score[t*held];
            if(std::equal(p,p+most,q)) continue;
            const uint32_t limit=held-d.max_rows+t;
            std::vector<char> in(held),should(held);
            double cut=INFINITY,top=0;
            for(uint32_t i=0;i<most;i++) {
                if(p[i]<0) return INFINITY; // selection always fills the list, except in the equal case above
                if(p[i]>float(limit) || p[i]!=std::floor(p[i]) || (i && p[i]<=p[i-1])) return INFINITY;
                in[size_t(p[i])]=1;
                if(q[i]>=0) {should[size_t(q[i])]=1; cut=std::min(cut,double(s[size_t(q[i])]));}
            }
            for(uint32_t i=0;i<=limit;i++) top=std::max(top,std::fabs(double(s[i])));
            for(uint32_t i=0;i<=limit;i++) {
                if(in[i]!=should[i]) worst=std::max(worst,std::fabs(s[i]-cut)/top);
                if(i>=half && in[i] && !in[i-half] && s[i]==s[i-half]) return INFINITY;
            }
        }
        return worst;
    }

    // Decodes the given rows from position 0.
    Row run(const mnb::Session &s,const Row &in,uint32_t rows) const {
        s.ok(s.lib.segment_reset(s.seg));
        Row out(in.size());
        const uint32_t total=uint32_t(in.size()/width());
        for(uint32_t p=0;p<total;p+=rows)
            s.decode(p,std::min(rows,total-p),&in[p*width()],&out[p*width()]);
        return out;
    }

    // Decodes rows [from, to) of the input at the same positions, after a reset if from is 0.
    Row run(const mnb::Session &s,uint32_t from,uint32_t to,uint32_t rows) const {
        if(!from) s.ok(s.lib.segment_reset(s.seg));
        Row out((to-from)*width());
        for(uint32_t p=from;p<to;) {
            const uint32_t n=std::min(rows,to-p);
            const Row x=residuals(p,n);
            s.decode(p,n,x.data(),&out[(p-from)*width()]);
            p+=n;
        }
        return out;
    }

    void rollback(const mnb::Session &dev) {
        std::printf("state and rollback\n");
        const uint32_t batch=std::min(d.max_rows,16u),base=std::min<uint32_t>(48,d.capacity/2),R=d.max_rollback,stop=base+16;
        const Row plain=run(dev,0,stop,batch);
        same("repeated run",run(dev,0,stop,batch),plain);
        same("one row at a time",run(dev,0,stop,1),plain);
        // Decode wrong rows after `kept` right ones, roll them back and continue.
        Row got,want;
        for(uint32_t back=1;back<=R;back++) for(const uint32_t kept: {0u,R+1-back}) {
            run(dev,0,base,batch);
            Row x=kept?residuals(base,kept):Row();
            const Row wrong=residuals(base+40,back);
            x.insert(x.end(),wrong.begin(),wrong.end());
            Row y(x.size());
            dev.decode(base,kept+back,x.data(),y.data());
            dev.ok(dev.lib.segment_rollback(dev.seg,base+kept));
            const Row next=run(dev,base+kept,stop,batch);
            got.insert(got.end(),next.begin(),next.end());
            want.insert(want.end(),plain.begin()+ptrdiff_t((base+kept)*width()),plain.end());
        }
        same("rollback by 1 to "+std::to_string(R)+" rows",got,want);
        // Repeated rollbacks share one window. Beyond it they must be refused.
        run(dev,0,stop,batch);
        dev.ok(dev.lib.segment_rollback(dev.seg,stop-R+2));
        const bool refused=dev.lib.segment_rollback(dev.seg,stop-R-1)!=0;
        const bool kept=dev.lib.segment_rollback(dev.seg,stop-R)==0;
        checks++;
        failures+=!(refused && kept);
        std::printf("  %-34s %s\n","rollback beyond the window",refused&&kept?"refused":"FAIL");
        if(kept) same("continue after two rollbacks",run(dev,stop-R,stop,batch),slice(plain,(stop-R)*width(),R*width()));
    }

    // The same rows in batches of another size
    void other_size(const std::string &what,const Row &a,const Row &b,bool exact) {
        if(exact || !std::memcmp(a.data(),b.data(),a.size()*4)) {same(what,a,b); return;}
        std::vector<double> e;
        for(size_t t=0;t<a.size();t+=width()) e.push_back(error(&a[t],&b[t],width()));
        // Twice what last-bit changes do to the reference. Without a judged segment only gross errors count.
        report(what+", 90%",quantile(e,0.9),usual>0?std::max(1e-5,2*usual):gross);
        std::printf("    not bit-identical, median %.2e, worst row %.2e\n",quantile(e,0.5),quantile(e,1));
    }

    // Backends may split the attention of a large batch to save memory. The test models are too small for that,
    // or too short for the index to leave out any row. So this is one block of full size, past its top 2,048.
    // Batches of 16 rows are never split, and they were compared with the reference before.
    void split_attention(const std::string &path,bool exact) {
        const auto kept=d;
        const auto kept_layers=layers;
        d=generated_model(true,layers);
        d.n_layers=1; d.max_rows=1024;
        const uint32_t total=4*d.max_rows;
        {
            mnb::Session dev(*lib,o.device,path.c_str(),0,o.options);
            load(dev,d);
            const Row plain=run(dev,0,total,16);
            other_size("long attention, 1024 rows against 16",run(dev,0,total,d.max_rows),plain,exact);
        }
        layers=kept_layers;
        d=kept;
        d.layers=layers.data();
    }

    // Batches of more than 16 rows: any size, an odd rest, and rollbacks after and into one.
    // Bit for bit where the backend promises it for every size. Elsewhere the last bits may
    // differ from small batches, but repeats and rollbacks still leave no difference.
    void large_batches(const mnb::Session &dev,bool exact) {
        const uint32_t most=d.max_rows,total=std::min(2*most,d.capacity-16),R=d.max_rollback;
        std::printf("batches of up to %u rows%s\n",most,exact?", bit-identical at every size":"");
        const Row plain=run(dev,0,total,16);
        const auto compare=[&](const std::string &what,const Row &a,const Row &b) {other_size(what,a,b,exact);};
        std::vector<uint32_t> sizes{17,most-1};
        for(uint32_t n=32;n<most;n*=2) sizes.push_back(n);
        sizes.push_back(most);
        Row out;
        for(const uint32_t n: sizes) if(n>16) compare(std::to_string(n)+" rows against 16",out=run(dev,0,total,n),plain);
        same("the largest batches again",run(dev,0,total,most),out);
        // Two batches, the second one odd, then short ones as in generation.
        const uint32_t base=total-3;
        // Other rows go through all positions first. Rows that a batch forgot to keep
        // would else still be there, unchanged from the prompt before.
        const auto prompt=[&](uint32_t wrong,uint32_t end) {
            dev.ok(dev.lib.segment_reset(dev.seg));
            for(uint32_t p=0;p<total;p+=16) { // small batches keep every row
                Row x=residuals(p,std::min(16u,total-p));
                for(auto &v: x) v=-v;
                Row y(x.size());
                dev.decode(p,std::min(16u,total-p),x.data(),y.data());
            }
            dev.ok(dev.lib.segment_reset(dev.seg));
            Row y;
            for(uint32_t p=0;p<end;) {
                const uint32_t n=std::min(most,end-p);
                Row x=residuals(p,n);
                if(p+n==end && wrong) {const Row z=residuals(base+40,wrong); std::copy(z.begin(),z.end(),x.end()-ptrdiff_t(z.size()));}
                y.resize(x.size());
                dev.decode(p,n,x.data(),y.data());
                p+=n;
            }
        };
        prompt(0,base);
        const Row tail=run(dev,base,base+12,4);
        Row after,into,shorter,want;
        for(uint32_t back=1;back<=R;back++) {
            prompt(0,base);
            const Row x=residuals(base+40,back);
            Row y(x.size());
            dev.decode(base,back,x.data(),y.data());
            dev.ok(dev.lib.segment_rollback(dev.seg,base));
            y=run(dev,base,base+12,4);
            after.insert(after.end(),y.begin(),y.end());
            // Wrong rows at the end of the large batch itself: as if it had been shorter.
            prompt(back,base);
            dev.ok(dev.lib.segment_rollback(dev.seg,base-back));
            y=run(dev,base-back,base+12,4);
            into.insert(into.end(),y.begin(),y.end());
            prompt(0,base-back);
            y=run(dev,base-back,base+12,4);
            shorter.insert(shorter.end(),y.begin(),y.end());
            want.insert(want.end(),tail.begin(),tail.end());
        }
        same("rollback after a large batch",after,want);
        same("rollback into a large batch",into,shorter);
        checks++;
        prompt(0,base);
        const bool refused=dev.lib.segment_rollback(dev.seg,base-R-1)!=0;
        failures+=!refused;
        std::printf("  %-34s %s\n","more rows than the window",refused?"refused":"FAIL");
    }

    // The Metal worker takes the fastest path for each row count, so paths change between batches. That must not show in any
    // bit, or the text would depend on timing. Here every batch takes the next path. This also covers the kernels of the
    // paths that the launcher doesn't test by name.
    void changing(const mnb::Session &fixed) {
        mnb::Session dev(*lib,o.device,name.c_str(),0,"kernels=change");
        load(dev,d);
        const uint32_t base=std::min<uint32_t>(48,d.capacity/2),R=d.max_rollback,stop=base+16;
        const Row plain=run(fixed,0,stop,d.max_rows);
        for(const uint32_t rows: {1u,2u,3u,4u,5u,8u,16u}) if(rows<=d.max_rows) {
            const Row out=run(dev,0,stop,rows);
            if(std::strcmp(lib->path(dev.dev),"change")) {
                std::puts("  skipping path rotation: fixed Metal path");
                return;
            }
            same("another path in every batch of "+std::to_string(rows),out,plain);
        }
        Row got,want;
        for(uint32_t back=1;back<=R;back++) {
            run(dev,0,stop,d.max_rows);
            dev.ok(dev.lib.segment_rollback(dev.seg,stop-back));
            const Row z=run(dev,stop-back,stop,back%3+1);
            got.insert(got.end(),z.begin(),z.end());
            want.insert(want.end(),plain.begin()+ptrdiff_t((stop-back)*width()),plain.end());
        }
        same("rollbacks with other paths",got,want);
    }

    // From an empty segment, or on from `late` positions, which it moves on.
    double timed(const mnb::Session &s,uint32_t rows,int gap,uint32_t *late=nullptr) const {
        using clock=std::chrono::steady_clock;
        const Row x=residuals(0,rows);
        Row y(x.size());
        if(!late) s.ok(s.lib.segment_reset(s.seg));
        std::vector<double> ms;
        const auto begin=clock::now();
        for(uint32_t p=late?*late:0;p+rows<=d.capacity && ms.size()<(!late?200u:rows>16?2u:40u);p+=rows) {
            if(gap) std::this_thread::sleep_for(std::chrono::milliseconds(gap));
            const auto t=clock::now();
            s.decode(p,rows,x.data(),y.data());
            if(late) *late=p+rows;
            ms.push_back(std::chrono::duration<double,std::milli>(clock::now()-t).count());
            if(clock::now()-begin>std::chrono::seconds(3) && ms.size()>=3) break;
        }
        return quantile(ms,0.5);
    }
    void speed(const mnb::Session &s) const {
        std::printf("speed, %u blocks, median ms per batch\n  rows  back to back  after 40 ms idle\n",d.n_layers);
        Times x{name,{},{},{},false};
        for(const uint32_t rows: speed_rows) if(rows<=d.max_rows) {
            x.busy.push_back(timed(s,rows,0));
            x.idle.push_back(timed(s,rows,40));
            std::printf("  %4u  %12.2f  %16.2f\n",rows,x.busy.back(),x.idle.back());
        }
        // Attention searches every position held, so a long text costs more. The positions
        // are really decoded: cleared ones would all score the same.
        if(const uint32_t held=d.capacity/8*7;held>=8192) {
            const Row in=residuals(0,8*d.max_rows);
            Row y(d.max_rows*width());
            s.ok(s.lib.segment_reset(s.seg));
            const auto begin=std::chrono::steady_clock::now();
            const auto quick=[&] {return std::chrono::steady_clock::now()-begin<std::chrono::seconds(60);};
            uint32_t at=0;
            for(;at+d.max_rows<=held && quick();at+=d.max_rows)
                s.decode(at,d.max_rows,&in[at/d.max_rows%8*d.max_rows*width()],y.data());
            const bool full=at+d.max_rows>held;
            std::printf(full?"  the same back to back, %u positions held\n":"  late positions not timed: only %u reached in a minute\n",at);
            if(full) for(const uint32_t rows: speed_rows) if(rows<=std::min(d.max_rows,512u)) {
                x.late.push_back(timed(s,rows,0,&at));
                std::printf("  %4u  %12.2f\n",rows,x.late.back());
            }
        }
        times.push_back(x);
    }
    static constexpr uint32_t speed_rows[]={1,2,4,8,16,32,64,128,256,512,1024,2048,4096};
    void table() const {
        const char *const kinds[]={"back to back","after 40 ms idle","back to back, late in a long text"};
        for(int kind=0;kind<3;kind++) {
            if(kind==2 && std::all_of(times.begin(),times.end(),[](const Times &x) {return x.late.empty();})) continue;
            std::printf("all paths, %u blocks, median ms per batch %s\n  %-20s",d.n_layers,kinds[kind],"rows");
            for(const uint32_t rows: speed_rows) if(rows<=d.max_rows) std::printf(" %8u",rows);
            std::puts("");
            for(const auto &x: times) {
                std::printf("  %-20s",x.path.c_str());
                const auto &v=kind==0?x.busy:kind==1?x.idle:x.late;
                for(const double ms: v) std::printf(" %8.2f",ms);
                if(v.empty()) std::printf(" not timed");
                std::puts(x.failed?"  FAILED ITS CHECKS":x.path.find("-decoded")!=std::string::npos?"  emulated, no speed figure":"");
            }
        }
    }

    // All blocks together, in two ways.
    // Wiring: the device has already run the blocks one at a time, each on the output of
    // the one before. The whole segment must give the same bits.
    // Size of the error: tiny differences grow from block to block, by an amount that
    // depends on the blocks, so the reference shows how much is normal: it runs again on
    // inputs whose values are each moved by one binary32 step. The device runs on the
    // same inputs, each compared with the reference on that input. Judged for the small
    // model only. With large blocks a few rows make big jumps, and correct code would
    // fail too often, so there the figures are for information.
    // Never judged: the median, which jumps when about half of the rows hold a flipped code.
    static constexpr int spread_runs=8;
    // Large batches of full-size blocks take the reference minutes per run, for information only.
    int spreads() const {return d.max_rows>16 && (o.full || !views.empty())?1:spread_runs;}
    static constexpr double spread_factor=1.5,cosine_factor=2;
    std::map<std::string,std::vector<Row>> spread; // the reference's outputs, by its path
    Row chain; // the device's output of the last block it ran alone
    Row changed(const Row &in,int i) const {
        Random r{0xc0d0+uint64_t(i)};
        Row x=in;
        for(float &v: x) v=std::nextafter(v,r.next()&1?INFINITY:-INFINITY);
        return x;
    }
    uint32_t segment_rows() const {return views.empty()?std::min(std::max(128u,2*d.max_rows),d.capacity):uint32_t(o.total);}
    // ---- the experts that the router chose, as the counters get them ----
    using Ids=std::vector<int32_t>;
    std::map<int32_t,Ids> seen_ids; // by block, from the whole observed segment
    void verdict(const std::string &what,bool ok,const std::string &how) {
        checks++;
        failures+=!ok;
        std::printf("  %-34s %s\n",what.c_str(),ok?how.c_str():"FAIL");
    }
    // Each routed block alone, on the input that it had in the segment. Its list must equal
    // the one from the whole segment, and the router check on that input. The check starts
    // from separately computed inputs, whose last bits can differ, so a rare near tie may
    // fall the other way. Lists of another block or row share far fewer ids.
    void observed_choices(mnb::Session &dev) {
        const size_t U=d.experts_used;
        const uint32_t total=segment_rows();
        Row in=residuals(0,total);
        std::printf("chosen experts\n");
        for(const auto &l: layers) {
            auto part=d;
            part.layers=&l; part.n_layers=1;
            load(dev,part);
            const Row out=run(dev,in,d.max_rows);
            if(l.ffn==MNB_FFN_ROUTED) {
                struct List {Ids ids; int32_t block; uint32_t rows,k;} list{{},l.block,0,d.experts_used};
                const auto sink=[](void *context,int32_t block,uint32_t n,uint32_t k,const int32_t *ids,float,float,float) noexcept {
                    auto &to=*static_cast<List *>(context);
                    if(!ids || block!=to.block || n!=to.rows || k!=to.k) return -1;
                    try {to.ids.insert(to.ids.end(),ids,ids+size_t(n)*k);} catch(...) {return -1;}
                    return 0;
                };
                size_t other=0;
                for(uint32_t p=0;p<total;p+=d.max_rows) {
                    const uint32_t n=std::min(d.max_rows,total-p);
                    const Row q=check(dev,MNB_CHECK_NORM,l.block,"ffn_pre_exp_norm.weight",0,n,
                        check(dev,MNB_CHECK_READ,l.block,"hc_moe_read.weight",0,n,slice(in,p*width(),n*width()),n*d.width),n*d.width);
                    const Row pick=check(dev,MNB_CHECK_ROUTER,l.block,nullptr,0,n,q,n*2*U);
                    const auto &from=seen_ids[l.block];
                    require(from.size()>=(p+n)*U,"the observed segment returned too few experts");
                    for(uint32_t t=0;t<n;t++) for(size_t i=0;i<U;i++) {
                        const auto row=from.begin()+ptrdiff_t((p+t)*U);
                        other+=std::find(row,row+ptrdiff_t(U),int32_t(pick[t*2*U+i]))==row+ptrdiff_t(U);
                    }
                }
                dev.ok(lib->segment_reset(dev.seg));
                require(!lib->expert_read_v2(dev.seg,nullptr,nullptr),"expert observer did not arm");
                Row y(in.size());
                for(uint32_t p=0;p<total;p+=d.max_rows) {
                    list.rows=std::min(d.max_rows,total-p);
                    dev.decode(p,list.rows,&in[p*width()],&y[p*width()]);
                    require(!lib->expert_read_v2(dev.seg,sink,&list),"expert observer did not return a full batch");
                    require(list.ids.size()==(p+list.rows)*U,"missing or duplicated single-block expert list");
                }
                std::printf("  block %d\n",l.block);
                same("block alone, observed",y,out);
                // The segment has four extra rows from the rollback replay.
                const auto &all=seen_ids.at(l.block);
                require(all.size()==(total+4)*U && list.ids.size()==total*U,"wrong observed expert count");
                verdict("same ids as in the segment",std::equal(list.ids.begin(),list.ids.end(),all.begin()),std::to_string(list.ids.size())+" identical");
                report("ids against the router check",double(other)/double(total*U),0.01);
            }
            in=out;
        }
    }
    // Replay only generated data, after all unobserved checks. The observer
    // remains armed afterwards, so this must be the final use of this segment.
    void observed_segment(const mnb::Session &dev,const Row &in,const Row &plain) {
        const auto read=lib->expert_read_v2;
        const char *file=std::getenv("MNB_EXPERT_FILE"),*flag=std::getenv("MOENET_EXPERT_OVERLAP");
        require(file && *file && read,"expert stats require MNB_EXPERT_FILE and a supporting backend");
        const auto info=mnb::query(*lib,o.device);
        const char *pairs=std::getenv("MNB_EXPERT_PAIRS");
        mnb::ExpertStats stats(file,o.flash?"synthetic-flash":"synthetic-nano",lib->backend_name(),
            info.arch,lib->path(dev.dev),o.device,flag && !std::strcmp(flag,"1"),
            -1,0,-1,int(d.max_rollback),false,!pairs || std::strcmp(pairs,"0"));
        seen_ids.clear();
        for(const auto &l:layers) if(l.ffn==MNB_FFN_ROUTED) seen_ids.emplace(l.block,Ids{});
        require(!seen_ids.empty(),"no routed blocks to check");
        struct Batch {mnb::ExpertStats *stats; std::map<int32_t,Ids> *ids; uint32_t rows,k; const char *phase;};
        const auto sink=[](void *context,int32_t block,uint32_t n,uint32_t k,const int32_t *ids,float ms,float main_ms,float overlap_ms) noexcept {
            const auto &b=*static_cast<Batch *>(context);
            if(!ids || n!=b.rows || k!=b.k || !b.ids->count(block)) return -1;
            try {
                b.stats->record(block,int(n),int(k),ids,ms,b.phase,main_ms,overlap_ms);
                auto &to=(*b.ids)[block];
                to.insert(to.end(),ids,ids+size_t(n)*k);
            }
            catch(...) {return -1;}
            return 0;
        };
        dev.ok(lib->segment_reset(dev.seg));
        require(!read(dev.seg,nullptr,nullptr),"expert observer did not arm");
        Row output(in.size());
        const auto decode=[&](uint32_t pos,uint32_t rows,int back,const char *phase) {
            Batch b{&stats,&seen_ids,rows,d.experts_used,phase};
            const auto start=std::chrono::steady_clock::now();
            dev.decode(pos,rows,&in[pos*width()],&output[pos*width()]);
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            require(!read(dev.seg,sink,&b),"expert observer did not return a full batch");
            for(const auto &entry:seen_ids)
                require(entry.second.size()==size_t(pos+rows+back)*d.experts_used,"missing or duplicated routed block");
            stats.batch(int(rows),ms,back,phase);
        };
        const auto total=segment_rows();
        for(uint32_t pos=0;pos<total;pos+=d.max_rows)
            decode(pos,std::min(d.max_rows,total-pos),0,"prefill");
        same("observed segment",output,plain);
        dev.ok(lib->segment_rollback(dev.seg,total-4));
        decode(total-4,4,4,"verify");
        same("observed rollback replay",output,plain);
        require(stats.flush(),"expert profile incomplete or not written");
    }
    void segment(mnb::Session &ref,const mnb::Session &dev) {
        const uint32_t total=segment_rows(),rows=d.max_rows;
        const Row in=residuals(0,total);
        auto &y=spread[ref.lib.path(ref.dev)];
        if(y.empty()) {
            load(ref,d);
            y.push_back(run(ref,in,rows));
            for(int i=0;i<spreads();i++) y.push_back(run(ref,changed(in,i),rows));
        }
        const Row &b=y[0];
        Row a;
        struct Rows {std::vector<double> error,cosine;} device,normal;
        const auto add=[&](Rows &to,const Row &x,const Row &from) {
            for(uint32_t t=0;t<total;t++) {
                to.error.push_back(error(&x[t*width()],&from[t*width()],width()));
                to.cosine.push_back(1-cosine(&x[t*width()],&from[t*width()],width()));
            }
        };
        double single=0;
        for(int i=0;i<=spreads();i++) {
            const Row z=run(dev,i?changed(in,i-1):in,rows);
            add(device,z,y[size_t(i)]);
            if(i) add(normal,y[size_t(i)],b);
            else {a=z; single=quantile(device.error,0.5);}
        }
        const bool judged=views.empty() && !o.full;
        usual=judged?quantile(normal.error,0.9):0;
        std::printf("whole segment, %u blocks, %u rows%s\n",d.n_layers,total,judged?"":", sizes of errors for information only");
        if(!o.segment_only) same("same as its blocks one by one",a,chain);
        const auto judge=[&](const char *what,double got,double usual,double factor,double least) {
            if(judged) report(what,got,std::max(least,factor*usual));
            else std::printf("  %-34s error %.2e\n",what,got);
            std::printf("    the reference with last-bit changes %.2e\n",usual);
        };
        judge("75% of rows",quantile(device.error,0.75),quantile(normal.error,0.75),spread_factor,1e-5);
        judge("90% of rows",quantile(device.error,0.9),quantile(normal.error,0.9),spread_factor,1e-5);
        judge("1 - cosine, 99% of rows",quantile(device.cosine,0.99),quantile(normal.cosine,0.99),cosine_factor,1e-9);
        std::printf("    not judged: median %.2e, reference %.2e, first run alone %.2e; worst row %.2e\n",
            quantile(device.error,0.5),quantile(normal.error,0.5),single,quantile(device.error,1));
        if(o.check_stats) observed_segment(dev,in,a);
        if(!o.dump.empty()) for(const auto &x: {std::make_pair(".cpu",&b),std::make_pair(".device",static_cast<const Row *>(&a))}) {
            FILE *f=std::fopen((o.dump+(many?"-"+name:"")+x.first).c_str(),"wb");
            require(f && std::fwrite(x.second->data(),4,x.second->size(),f)==x.second->size() && !std::fclose(f),"cannot write the outputs");
        }
    }

    // One line for the launcher, which shares layers out by speed: the generated full-size
    // blocks, back to back, per routed layer. Nothing is checked here.
    int layer_time() {
        lib=std::make_unique<mnb::Library>(o.backend);
        require(bool(*lib),o.backend+" backend: "+lib->why);
        require(!o.path.empty(),"--layer-time needs --path");
        d=generated_model(true,layers);
        size_t routed=0;
        for(const auto &l: layers) routed+=l.ffn==MNB_FFN_ROUTED;
        mnb::Session dev(*lib,o.device,o.path.c_str(),0,o.options);
        load(dev,d);
        dev.ok(lib->segment_warm(dev.seg));
        const double ms8=timed(dev,8,0)/double(routed),ms16=timed(dev,16,0)/double(routed);
        std::printf("{\"kind\":\"moenet-layer-time-v1\",\"ms8\":%.3f,\"ms16\":%.3f}\n",ms8,ms16);
        return 0;
    }

    // Exercise both halves of the actual pool ABI on a single card.
    // This is a kernel check, not evidence of cross-device performance.
    void pool_check() {
        require(mnb::pool_capable(*lib),"missing expert pool ABI");
        d.layers=&layers.at(1); d.n_layers=1; d.experts=512; d.capacity=256;
        std::printf("single-device pool check: two sessions, 512 experts, first helper ID 256, %u x %u, top %u\n",
                    d.latent,d.expert_width,d.experts_used);
        mnb::ResidentPool pool;
        mnb::Session dev(*lib,o.device,o.path.c_str(),o.threads);
        load(dev,d);
        const auto whole=dev.memory();
        const auto expected=run(dev,0,64,16);
        require(std::all_of(expected.begin(),expected.end(),[](float x){return std::isfinite(x);}),"non-finite unsplit output");
        dev.drop();
        pool.session=std::make_unique<mnb::Session>(*lib,o.device,o.path.c_str(),o.threads);
        load(dev,d,&pool);
        mnb_memory moved{}; moved.struct_size=sizeof(moved);
        pool.memory(moved);
        require(moved.weights==2ull*256*d.latent*d.expert_width/32*17 && !moved.state &&
                moved.scratch>0 && moved.scratch<=16*1024*1024 && dev.memory().weights+moved.weights==whole.weights,
                "pool accounting mismatch");
        std::printf("helper weights %llu bytes, scratch %llu bytes\n",
                    static_cast<unsigned long long>(moved.weights),static_cast<unsigned long long>(moved.scratch));
        dev.ok(lib->segment_warm(dev.seg));
        pool.helpers.measure=true;
        for(const auto n:{16u,8u,5u,4u,1u})
            same("whole vs split, rows "+std::to_string(n),run(dev,0,64,n),expected);
        uint64_t jobs=0,total=0;
        for(const auto &b:pool.helpers.batches) {jobs+=b.jobs; total+=b.rows*d.experts_used;}
        require(total==5*64*d.experts_used && jobs>0 && jobs<total,"did not exercise both partitions");
        std::printf("helper jobs %llu of %llu\n",static_cast<unsigned long long>(jobs),static_cast<unsigned long long>(total));
        pool.helpers.measure=false;
        rollback(dev);
    }

    int main() {
        // Bound the signed inputs before casting or doubling a capacity.
        // In particular, --rows -1 must fail before opening a GPU.
        require(o.rows>=8 && o.rows<=MNB_MAX_PROMPT_ROWS,"--rows must be 8 to 4096");
        if(!o.gguf.empty()) require(o.total<=(1<<20)-64,"--total is too large");
        if(o.check_pool) require(o.full && !o.layer_time && !o.check_stats && !o.segment_only && o.gguf.empty() &&
            o.input.empty() && o.dump.empty() && o.options.empty() && mnb::pool_path(o.backend,o.path),
            "--check-expert-pool needs one native int8 backend/path and generated full-sized tensors");
        if(o.check_stats) require(!o.layer_time && !o.speed && !o.segment_only && o.gguf.empty() &&
            (o.backend=="cuda" || o.backend=="hip" || o.backend=="sycl" || o.backend=="metal" || o.backend=="cpu") && ((o.backend!="cpu" && o.path=="matrix") ||
            (o.backend=="metal" && o.path=="simd") ||
            (o.backend=="hip" && (o.path=="dot" || o.path=="dot-wave")) || (o.backend!="cuda" && o.path=="baseline")),
            "--check-expert-stats requires generated layers, a native backend, one explicit int8 path and --no-speed");
        require(!o.flash || !o.layer_time,"Flash timing cannot be substituted for Nano calibration");
        if(o.layer_time) return layer_time();
        require(bool(cpu),"CPU reference: "+cpu.why);
        lib=std::make_unique<mnb::Library>(o.backend);
        require(bool(*lib),o.backend+" backend: "+lib->why);
        if(o.check_stats) {
            const char *overlap=std::getenv("MOENET_EXPERT_OVERLAP");
            require(!overlap || std::strcmp(overlap,"1") || o.backend=="cuda" || o.backend=="hip",
                    "concurrent experts need CUDA or HIP");
            const char *file=std::getenv("MNB_EXPERT_FILE");
            require(file && *file && lib->expert_read_v2,"expert stats require MNB_EXPERT_FILE and a supporting backend");
        }
        const int count=lib->device_count();
        require(count>0,"no supported device");
        for(int i=0;i<count;i++) {
            const auto f=mnb::query(*lib,i);
            std::printf("%s device %d%s: %s, %s, driver %s, %.1f GB, paths %s\n",o.backend.c_str(),i,i==o.device?" (used)":"",
                f.name,f.arch,*f.driver?f.driver:"unknown",double(f.memory_total)/1e9,f.paths);
            for(const auto &m: mnb::missing(*lib,i,f.paths)) std::printf("  path %s is NOT offered: %s\n",m.path.c_str(),m.why.c_str());
        }
        const auto info=mnb::query(*lib,o.device);
        if(o.flash) {
            require((info.flags & MNB_HAS_LOGIT_ROUTER_V1) && (mnb::query(cpu,0).flags & MNB_HAS_LOGIT_ROUTER_V1),
                    "Flash requires logit routing in both backends");
            std::printf("Flash logit router v1, %s\n",o.gguf.empty()?"synthetic layers":"GGUF layers");
        }
        std::printf("features 0x%llx, subgroup sizes 0x%x, int8 tile %ux%ux%u\n",static_cast<unsigned long long>(info.flags),
            info.subgroup_sizes,info.matrix_rows,info.matrix_cols,info.matrix_depth);
        if(!o.gguf.empty()) {
            for(const auto &f: o.gguf) {
                files.push_back(std::make_unique<mnb::Gguf>(f.c_str()));
                views.push_back(files.back().get());
            }
            require(o.first>=0 && o.last>=o.first,"--gguf needs --blocks A-B");
            require(o.total>=64 && o.total>=(o.rows>16?2*o.rows:0),"--total must be at least 64, and two batches of more than 16 rows");
            d=mnb::describe(*views[0],o.first,o.last,layers,o.flash);
            d.max_rows=uint32_t(o.rows); d.max_rollback=7;
            for(d.capacity=32768;d.capacity<uint32_t(o.total)+64;) d.capacity*=2;
        } else {
            d=generated_model(o.full,layers);
            require((!o.check_stats && !o.check_pool) || o.rows==16,"--rows is not available for this check");
            d.max_rows=uint32_t(o.rows);
            while(d.capacity<4*d.max_rows) d.capacity*=2;
            if(o.flash) {
                // Exercise the Flash mixer and router even in the small test.
                // Retain a reduced expert count and context for synthetic data.
                d.parts|=MNB_PART_LOGIT_ROUTER_V1;
                d.heads=32; d.index_heads=8; d.decay_min=-20;
                if(o.full) {
                    d.width=5632; d.rnn_heads=40; d.dense_width=22528;
                    d.latent=1536; d.expert_width=7168;
                }
            }
        }
        if(o.check_pool) {
            pool_check();
            std::printf("%s: %zu of %zu checks failed\n",failures?"FAILED":"PASSED",failures,checks);
            return failures?2:0;
        }
        if(o.check_border) {
            require(!o.path.empty() && o.gguf.empty() && o.path.rfind("fp4",0),"--check-border needs one int8 --path and generated layers");
            mnb::border::run_check(*this);
            std::printf("%s: %zu of %zu checks failed\n",failures?"FAILED":"PASSED",failures,checks);
            return failures?2:0;
        }
        require(o.rows>int(d.max_rollback),"--rows must exceed the rollback window");
        if(!o.input.empty()) {
            require(!views.empty(),"--input needs --gguf");
            FILE *f=std::fopen(o.input.c_str(),"rb");
            require(f!=nullptr,"cannot open the input rows");
            recorded.resize(size_t(o.total+128)*width());
            const size_t got=std::fread(recorded.data(),4,recorded.size(),f);
            std::fclose(f);
            require(got==recorded.size(),"not enough recorded rows");
        }
        // Every path the device offers, unless one is named. The "fp4" paths use other
        // arithmetic, so they are never automatic and must be named.
        std::vector<std::string> paths;
        const std::string all=o.path.empty()?info.paths:o.path;
        bool any=false;
        for(size_t i=0;i<=all.size();) {
            const size_t j=std::min(all.find(',',i),all.size());
            const std::string name=all.substr(i,j-i);
            i=j+1;
            if(name.empty()) continue;
            const bool four=name.rfind("fp4",0)==0;
            if(four && o.path.empty()) std::printf("path %s skipped, name it with --path\n",name.c_str());
            else {paths.push_back(name); any=any || four;}
        }
        require(!paths.empty(),"the device offers no path");
        // The int8 path as a control on the same card.
        if(any && std::find(paths.begin(),paths.end(),"matrix")==paths.end()) paths.push_back("matrix");
        many=paths.size()>1;
        for(const auto &path: paths) {
            const size_t before=failures;
            std::printf("path %s\n",path.c_str());
            try {one_path(path);}
            catch(const std::exception &e) {
                if(paths.size()==1) throw;
                checks++; failures++;
                std::printf("  stopped, FAIL: %s\n",e.what());
            }
            if(paths.size()>1) std::printf("path %s: %s\n",path.c_str(),failures==before?"passed":"FAILED");
            if(failures!=before) for(auto &x: times) if(x.path==path) x.failed=true;
        }
        if(times.size()>1) table();
        // a segment proves nothing unless its blocks passed one by one
        std::printf("%s: %zu of %zu checks failed\n",failures?"FAILED":o.segment_only?"INCOMPLETE, blocks not checked":"PASSED",failures,checks);
        return failures?2:o.segment_only?3:0;
    }

    void one_path(const std::string &path) {
        const std::string decoded="-decoded";
        name=path;
        fp4=path.rfind("fp4",0)==0;
        const bool emulated=fp4 && path.size()>decoded.size() && !path.compare(path.size()-decoded.size(),decoded.size(),decoded);
        const std::string reference=!fp4?"":emulated?path:path+decoded;
        mnb::Session dev(*lib,o.device,path.c_str(),0,o.options);
        const std::string note=fp4 || o.backend=="metal"?lib->last_error(dev.dev):"";
        if(!note.empty()) std::printf("  %s\n",note.c_str());
        if(fp4) {
            if(emulated) std::printf("  FP4 IS EMULATED HERE, FOR CHECKING ONLY. The speed means nothing.\n");
            std::printf("  reference: 4-bit expert inputs decoded on the CPU (%s), NOT the int8 reference\n",reference.c_str());
        }
        mnb::Session ref(cpu,0,reference.c_str(),o.threads);
        const auto most=mnb::most_rows(*lib,dev.dev,d);
        require(d.max_rows<=most.max_rows,"this backend takes at most "+std::to_string(most.max_rows)+" rows per batch");
        require(path==lib->path(dev.dev),"path "+path+" was asked for, but "+lib->path(dev.dev)+" opened");
        next.clear();
        if(!o.segment_only) {
            chain=residuals(0,segment_rows());
            for(const auto &l: layers) {
                one_block(ref,dev,l);
                chain=run(dev,chain,d.max_rows); // this block is still loaded
            }
        }
        ref.drop();
        load(dev,d);
        if(o.backend=="metal" && o.options.find("kernels=measure")!=std::string::npos)
            dev.ok(lib->segment_warm(dev.seg));
        if(!o.segment_only) rollback(dev);
        // The rotation diagnostic holds a second segment. Never double the
        // allocation of a real model to check synthetic path switching.
        if(!o.segment_only && o.backend=="metal" && views.empty()) changing(dev);
        segment(ref,dev);
        if(!o.segment_only && d.max_rows>16) large_batches(dev,(most.flags & MNB_ROWS_EXACT)!=0);
        if(o.long_attention && !o.segment_only && d.max_rows>16 && views.empty() && !o.flash && o.backend!="cpu" && most.max_rows>=1024)
            split_attention(path,(most.flags & MNB_ROWS_EXACT)!=0);
        if(o.speed) {dev.ok(lib->segment_warm(dev.seg)); speed(dev);}
        const auto m=dev.memory();
        // The per-block check replaces the full segment with one layer at a time.
        if(o.check_stats) observed_choices(dev);
        std::printf("memory: weights %.2f GB, state %.2f GB, scratch %.2f GB\n",double(m.weights)/1e9,double(m.state)/1e9,double(m.scratch)/1e9);
    }
};
}

int main(int argc,char **argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,1<<12);
    try {
        Check c;
        auto &o=c.o;
        for(int i=1;i<argc;i++) {
            const std::string a=argv[i];
            const auto next=[&]{require(i+1<argc,a+" needs a value"); return std::string(argv[++i]);};
            if(a=="--backend") o.backend=next();
            else if(a=="--path") o.path=next();
            else if(a=="--device") o.device=std::stoi(next());
            else if(a=="--small") o.full=false;
            else if(a=="--flash") o.flash=true;
            else if(a=="--no-speed") o.speed=false;
            else if(a=="--no-long") o.long_attention=false; // for the CPU stand-ins, which split small models too
            else if(a=="--check-expert-stats") o.check_stats=true;
            else if(a=="--check-expert-pool") o.check_pool=true;
            else if(a=="--check-border") o.check_border=true;
            else if(a=="--segment-only") o.segment_only=true;
            else if(a=="--layer-time") o.layer_time=true;
            else if(a=="--gguf") o.gguf.push_back(next());
            else if(a=="--blocks") {const auto v=next(); o.first=std::stoi(v); o.last=std::stoi(v.substr(v.find('-')+1));}
            else if(a=="--input") o.input=next();
            else if(a=="--rows") o.rows=std::stoi(next());
            else if(a=="--total") o.total=std::stoi(next());
            else if(a=="--threads") o.threads=std::stoi(next());
            else if(a=="--options") o.options=next();
            else if(a=="--dump") o.dump=next();
            else {
#ifdef __APPLE__
#define MNB_CHOICES "cpu|metal"
#else
#define MNB_CHOICES "cpu|hip|cuda|sycl"
#endif
                std::puts("moenet-native-check --backend " MNB_CHOICES " [--path NAME[,NAME]] [--device N] [--small] [--rows N] [--flash] [--no-speed] [--threads N]\n"
                          "  with a model: --gguf FILE (repeatable) --blocks A-B [--input ROWS.bin] [--total N] [--dump PREFIX]\n"
                          "  --rows N also checks batches of N rows, up to what the backend takes\n"
                          "  --segment-only repeats just the last check, which never counts as a pass\n"
                          "  --check-expert-stats checks generated layers with one native int8 --path, --no-speed and MNB_EXPERT_FILE\n"
                          "  --check-expert-pool compares whole and split 512-expert synthetic layers on one GPU with one int8 --path\n"
                          "  --check-border shares routed layers between machines, all on one device with one --path, against uncut ones\n"
                          "  --layer-time only measures the time per routed layer, for the launcher\n"
                          "  --options KEY=VALUE[;KEY=VALUE] goes to the backend, such as kernels=measure on a Mac");
                return a=="--help"?0:1;
            }
        }
        return c.main();
    } catch(const std::exception &e) {
        std::printf("FAILED: %s\n",e.what());
        return 1;
    }
}
