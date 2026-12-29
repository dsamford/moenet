// moenet-native-check: compares a backend with the CPU reference.
// Without a model it generates one: codes and scales are drawn directly, so no
// weight is ever rounded. The report names the card, but no serial number,
// address, host name or path.
#include "gguf.hpp"
#include "library.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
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
    d.index_top_k=full?2048:24; d.capacity=full?4096:256;
    d.rnn_heads=full?24:4; d.rnn_key=full?128:64; d.rnn_value=full?64:32;
    d.dense_width=full?12288:1024; d.experts=full?24:16; d.experts_used=full?10:4;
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
    std::string backend="cpu",path,input,dump;
    std::vector<std::string> gguf;
    int device=0,first=-1,last=-1,rows=16,total=256,threads=0;
    bool full=true,speed=true,spread=false;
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
    size_t failures=0,checks=0;

    void report(const std::string &what,double worst,double limit) {
        const bool bad=!(worst<=limit);
        checks++;
        failures+=bad;
        std::printf("  %-34s error %.2e  limit %.0e  %s\n",what.c_str(),worst,limit,bad?"FAIL":"ok");
    }
    // Composite results: one flipped 8-bit input code already costs about 1e-3, so with
    // --spread the limit also follows the reference's own reaction to inputs that differ
    // by one binary32 rounding. Seeds, count and factor are fixed here.
    static constexpr int samples=3;
    static constexpr double factor=3,highest=1e-2;
    template<class F> void composite(const std::string &what,double error,const Row &in,F reference) {
        if(!o.spread) return report(what,error,1e-3);
        double widest=0;
        for(int i=0;i<samples;i++) {
            Random r{0xc0d0+uint64_t(i)};
            Row x=in;
            for(float &v: x) v=std::nextafter(v,r.next()&1?INFINITY:-INFINITY);
            widest=std::max(widest,reference(x));
        }
        // A wide spread would switch the check off, so the limit itself has a limit.
        report(what,error,std::min(highest,std::max(1e-3,factor*widest)));
        std::printf("    reference spread %.2e%s\n",widest,error>1e-3?", above the original limit 1e-3":"");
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

    void load(mnb::Session &s,const mnb_segment_desc &part) {
        s.create(part);
        const auto add=[&](const mnb_tensor &t) {s.ok(s.lib.segment_tensor(s.seg,&t));};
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

    static double rows_error(const Row &a,const Row &b,uint32_t rows) {
        double worst=0;
        const size_t n=a.size()/rows;
        for(uint32_t t=0;t<rows;t++) worst=std::max(worst,error(&a[t*n],&b[t*n],n));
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
            for(uint32_t i=0;i<N;i++) s[i]=1/(1+std::exp(-double(z[t*N+i])))+bias[i];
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
            const Row b=from(ref,in);
            composite(what,rows_error(from(dev,in),b,n),in,[&](const Row &q) {return rows_error(from(ref,q),b,n);});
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
        const uint32_t total=std::min<uint32_t>(64,d.capacity);
        const Row in=residuals(0,total),a=run(dev,in,rows),b=run(ref,in,rows);
        const auto errors=[&](const Row &y) {
            std::vector<double> e;
            for(uint32_t t=0;t<total;t++) e.push_back(error(&y[t*width()],&b[t*width()],width()));
            return e;
        };
        const auto e=errors(a);
        composite("whole block, 99% of rows",quantile(e,0.99),in,[&](const Row &q) {return quantile(errors(run(ref,q,rows)),0.99);});
        std::printf("    median %.2e, worst row %.2e\n",quantile(e,0.5),quantile(e,1));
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
                report("step update, state",rows_error(slice(a,cut,H*V*D),slice(b,cut,H*V*D),uint32_t(H)),1e-5);
            }
            return;
        }
        const size_t D=d.head_dim,G=d.index_heads,I=d.index_dim,A=d.heads*D;
        for(const uint32_t held: {rows,d.index_top_k+3+rows}) {
            if(held>d.capacity) continue;
            const bool all=held<=d.index_top_k;
            const std::string which=all?", all positions":", selected";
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
        const uint32_t base=std::min<uint32_t>(48,d.capacity/2),R=d.max_rollback,stop=base+16;
        const Row plain=run(dev,0,stop,d.max_rows);
        same("repeated run",run(dev,0,stop,d.max_rows),plain);
        same("one row at a time",run(dev,0,stop,1),plain);
        // Decode wrong rows after `kept` right ones, roll them back and continue.
        Row got,want;
        for(uint32_t back=1;back<=R;back++) for(const uint32_t kept: {0u,R+1-back}) {
            run(dev,0,base,d.max_rows);
            Row x=kept?residuals(base,kept):Row();
            const Row wrong=residuals(base+40,back);
            x.insert(x.end(),wrong.begin(),wrong.end());
            Row y(x.size());
            dev.decode(base,kept+back,x.data(),y.data());
            dev.ok(dev.lib.segment_rollback(dev.seg,base+kept));
            const Row next=run(dev,base+kept,stop,d.max_rows);
            got.insert(got.end(),next.begin(),next.end());
            want.insert(want.end(),plain.begin()+ptrdiff_t((base+kept)*width()),plain.end());
        }
        same("rollback by 1 to "+std::to_string(R)+" rows",got,want);
        // Repeated rollbacks share one window. Beyond it they must be refused.
        run(dev,0,stop,d.max_rows);
        dev.ok(dev.lib.segment_rollback(dev.seg,stop-R+2));
        const bool refused=dev.lib.segment_rollback(dev.seg,stop-R-1)!=0;
        const bool kept=dev.lib.segment_rollback(dev.seg,stop-R)==0;
        checks++;
        failures+=!(refused && kept);
        std::printf("  %-34s %s\n","rollback beyond the window",refused&&kept?"refused":"FAIL");
        if(kept) same("continue after two rollbacks",run(dev,stop-R,stop,d.max_rows),slice(plain,(stop-R)*width(),R*width()));
    }

    double timed(const mnb::Session &s,uint32_t rows,int gap) const {
        using clock=std::chrono::steady_clock;
        const Row x=residuals(0,rows);
        Row y(x.size());
        s.ok(s.lib.segment_reset(s.seg));
        std::vector<double> ms;
        const auto begin=clock::now();
        for(uint32_t p=0;p+rows<=d.capacity && ms.size()<200;p+=rows) {
            if(gap) std::this_thread::sleep_for(std::chrono::milliseconds(gap));
            const auto t=clock::now();
            s.decode(p,rows,x.data(),y.data());
            ms.push_back(std::chrono::duration<double,std::milli>(clock::now()-t).count());
            if(clock::now()-begin>std::chrono::seconds(3) && ms.size()>=3) break;
        }
        return quantile(ms,0.5);
    }
    void speed(const mnb::Session &s) const {
        std::printf("speed, %u blocks, median ms per batch\n  rows  back to back  after 40 ms idle\n",d.n_layers);
        for(const uint32_t rows: {1u,4u,8u,16u}) if(rows<=d.max_rows)
            std::printf("  %4u  %12.2f  %16.2f\n",rows,timed(s,rows,0),timed(s,rows,40));
    }

    // The whole segment on real inputs.
    void segment(const mnb::Session &ref,const mnb::Session &dev) {
        const uint32_t total=uint32_t(o.total),rows=d.max_rows;
        const Row a=run(dev,0,total,rows),b=run(ref,0,total,rows);
        std::vector<double> e,c;
        for(uint32_t t=0;t<total;t++) {
            e.push_back(error(&a[t*width()],&b[t*width()],width()));
            c.push_back(1-cosine(&a[t*width()],&b[t*width()],width()));
        }
        std::printf("whole segment, %u rows\n",total);
        report("median row",quantile(e,0.5),1e-2);
        report("1 - cosine, 99% of rows",quantile(c,0.99),1e-2);
        std::printf("    99%% error %.2e, worst %.2e\n",quantile(e,0.99),quantile(e,1));
        if(!o.dump.empty()) for(const auto &x: {std::make_pair(".cpu",&b),std::make_pair(".device",&a)}) {
            FILE *f=std::fopen((o.dump+x.first).c_str(),"wb");
            require(f && std::fwrite(x.second->data(),4,x.second->size(),f)==x.second->size() && !std::fclose(f),"cannot write the outputs");
        }
    }

    int main() {
        require(bool(cpu),"CPU reference: "+cpu.why);
        lib=std::make_unique<mnb::Library>(o.backend);
        require(bool(*lib),o.backend+" backend: "+lib->why);
        const int count=lib->device_count();
        require(count>0,"no supported device");
        for(int i=0;i<count;i++) {
            const auto f=mnb::query(*lib,i);
            std::printf("%s device %d%s: %s, %s, driver %s, %.1f GB, paths %s\n",o.backend.c_str(),i,i==o.device?" (used)":"",
                f.name,f.arch,*f.driver?f.driver:"unknown",double(f.memory_total)/1e9,f.paths);
        }
        const auto info=mnb::query(*lib,o.device);
        std::printf("features 0x%llx, subgroup sizes 0x%x, int8 tile %ux%ux%u\n",static_cast<unsigned long long>(info.flags),
            info.subgroup_sizes,info.matrix_rows,info.matrix_cols,info.matrix_depth);
        if(!o.gguf.empty()) {
            for(const auto &f: o.gguf) {
                files.push_back(std::make_unique<mnb::Gguf>(f.c_str()));
                views.push_back(files.back().get());
            }
            require(o.first>=0 && o.last>=o.first,"--gguf needs --blocks A-B");
            require(o.total>=64,"--total must be at least 64");
            d=mnb::describe(*views[0],o.first,o.last,layers);
            d.max_rows=uint32_t(o.rows); d.max_rollback=7;
            for(d.capacity=4096;d.capacity<uint32_t(o.total)+64;) d.capacity*=2;
        } else d=generated_model(o.full,layers);
        require(d.max_rows>d.max_rollback,"--rows must be at least 8");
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
        if(!o.path.empty()) paths={o.path};
        else {
            const std::string all=info.paths;
            for(size_t i=0;i<=all.size();) {
                const size_t j=std::min(all.find(',',i),all.size());
                const std::string name=all.substr(i,j-i);
                if(name.rfind("fp4",0)==0) std::printf("path %s skipped, name it with --path\n",name.c_str());
                else if(!name.empty()) paths.push_back(name);
                i=j+1;
            }
            require(!paths.empty(),"the device offers no path");
        }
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
        }
        std::printf("%s: %zu of %zu checks failed\n",failures?"FAILED":"PASSED",failures,checks);
        return failures?2:0;
    }

    void one_path(const std::string &path) {
        mnb::Session ref(cpu,0,nullptr,o.threads),dev(*lib,o.device,path.c_str(),0);
        require(path==lib->path(dev.dev),"path "+path+" was asked for, but "+lib->path(dev.dev)+" opened");
        for(const auto &l: layers) one_block(ref,dev,l);
        ref.drop();
        load(dev,d);
        rollback(dev);
        if(!views.empty()) {
            load(ref,d);
            segment(ref,dev);
        }
        if(o.speed) {dev.ok(lib->segment_warm(dev.seg)); speed(dev);}
        const auto m=dev.memory();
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
            else if(a=="--no-speed") o.speed=false;
            else if(a=="--spread") o.spread=true;
            else if(a=="--gguf") o.gguf.push_back(next());
            else if(a=="--blocks") {const auto v=next(); o.first=std::stoi(v); o.last=std::stoi(v.substr(v.find('-')+1));}
            else if(a=="--input") o.input=next();
            else if(a=="--rows") o.rows=std::stoi(next());
            else if(a=="--total") o.total=std::stoi(next());
            else if(a=="--threads") o.threads=std::stoi(next());
            else if(a=="--dump") o.dump=next();
            else {
                std::puts("moenet-native-check --backend cpu|hip|cuda|sycl [--path NAME] [--device N] [--small] [--no-speed] [--spread] [--threads N]\n"
                          "  with a model: --gguf FILE (repeatable) --blocks A-B [--input ROWS.bin] [--total N] [--rows N] [--dump PREFIX]");
                return a=="--help"?0:1;
            }
        }
        return c.main();
    } catch(const std::exception &e) {
        std::printf("FAILED: %s\n",e.what());
        return 1;
    }
}
