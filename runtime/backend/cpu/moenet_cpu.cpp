// The CPU reference backend: plain arithmetic, written to be read next to the
// specification in moenet_backend.h. Float sums use binary64, so a device
// kernel is compared with something more exact than itself.
#include "../tensors.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <thread>
#ifdef _OPENMP
#include <omp.h>
#define MNB_EACH(i,n) _Pragma("omp parallel for schedule(static)") for(int64_t i=0;i<int64_t(n);i++)
#define MNB_EACH_DYNAMIC(i,n) _Pragma("omp parallel for schedule(dynamic)") for(int64_t i=0;i<int64_t(n);i++)
#define MNB_NEXT continue
#else
// Apple's compiler has no OpenMP runtime. Every loop writes its own elements only, so
// the number of threads and the order never change a result.
#include "pool.hpp"
#define MNB_EACH(i,n) mnb::Each{int64_t(n)}=[&](int64_t i)
#define MNB_EACH_DYNAMIC(i,n) MNB_EACH(i,n)
#define MNB_NEXT return
#endif

namespace {
thread_local std::string global_error;
using Row=std::vector<float>;

struct Weight {
    uint32_t type=0;
    uint64_t k=0,n=0,m=0,row=0;
    std::unique_ptr<uint8_t[]> data; // not cleared first: experts are large
    const uint8_t *at(uint64_t matrix,uint64_t i) const {return data.get()+(matrix*n+i)*row;}
    bool codes() const {return type==MNB_Q8_0 || type==MNB_MXFP4;}
    Row floats() const { // small unquantized tensors
        Row v(k*n);
        for(uint64_t i=0;i<k*n;i++) {
            if(type==MNB_F32) std::memcpy(&v[i],data.get()+4*i,4);
            else {
                uint16_t h; std::memcpy(&h,data.get()+2*i,2);
                v[i]=type==MNB_F16?mnb::half_to_float(h):mnb::bf16_to_float(h);
            }
        }
        return v;
    }
};

struct Codes { // one quantized input row
    std::vector<int8_t> a;
    Row d;
    Codes(uint64_t k):a(k),d(k/32) {}
    Codes(const float *x,uint64_t k):a(k),d(k/32) {
        for(uint64_t b=0;b<k/32;b++) {
            float amax=0;
            for(int j=0;j<32;j++) amax=std::max(amax,std::fabs(x[b*32+j]));
            float s=amax/127.f;
            if(s<0x1p-126f) s=0; // its reciprocal could overflow
            const float r=s?1.f/s:0.f;
            d[b]=s;
            for(int j=0;j<32;j++) a[b*32+j]=int8_t(std::nearbyintf(x[b*32+j]*r));
        }
    }
};

float dot_row(const Weight &w,uint64_t matrix,uint64_t n,const float *x,const Codes *c) {
    const uint8_t *p=w.at(matrix,n);
    double y=0;
    if(w.type==MNB_Q8_0) {
        for(uint64_t b=0;b<w.k/32;b++,p+=34) {
            uint16_t h; std::memcpy(&h,p,2);
            const int8_t *q=reinterpret_cast<const int8_t *>(p+2),*a=&c->a[b*32];
            int32_t s=0;
            for(int j=0;j<32;j++) s+=int32_t(q[j])*a[j];
            y+=double(s)*(double(mnb::half_to_float(h))*c->d[b]);
        }
    } else if(w.type==MNB_MXFP4) {
        for(uint64_t b=0;b<w.k/32;b++,p+=17) {
            const int8_t *a=&c->a[b*32];
            int32_t s=0;
            for(int j=0;j<16;j++) s+=mnb::mxfp4_code[p[1+j]&15]*a[j]+mnb::mxfp4_code[p[1+j]>>4]*a[16+j];
            y+=double(s)*(double(mnb::scale_mxfp4(p[0]))*c->d[b]);
        }
    } else for(uint64_t j=0;j<w.k;j++) {
        float v;
        if(w.type==MNB_F32) std::memcpy(&v,p+4*j,4);
        else {
            uint16_t h; std::memcpy(&h,p+2*j,2);
            v=w.type==MNB_F16?mnb::half_to_float(h):mnb::bf16_to_float(h);
        }
        y+=double(v)*x[j];
    }
    return float(y);
}

// ---- NVFP4 inputs, for checking the "fp4" path of a device -------------------
// MXFP4 weights with inputs rounded to E2M1 (0 .5 1 1.5 2 3 4 6), an E4M3 scale for 16
// inputs and one binary32 step for the row. Written from the definition of the formats
// and with values, not codes, unlike the device kernels. The product adds the sums of 16
// inputs, each exact, one after another in binary32.
double nearest(double x,const std::vector<double> &grid) { // ties to the even index; above the last: the last
    const auto i=std::lower_bound(grid.begin(),grid.end(),x);
    if(i==grid.end()) return grid.back();
    if(*i==x || i==grid.begin()) return *i;
    const double low=i[-1],high=*i;
    if(x-low!=high-x) return x-low<high-x?low:high;
    return (i-grid.begin())%2?low:high;
}
struct Rounded { // one input row: value of input j = v[j]*step
    std::vector<double> v;
    float step=0;
    Rounded(const float *x,uint64_t k):v(k) {
        static const std::vector<double> e2m1={0,.5,1,1.5,2,3,4,6},e4m3=[] {
            std::vector<double> g;
            for(int i=0;i<127;i++) g.push_back(i<8?i*0x1p-9:(1+(i%8)/8.)*std::ldexp(1.,i/8-7));
            return g;
        }();
        float row=0;
        for(uint64_t i=0;i<k;i++) row=std::max(row,std::fabs(x[i]));
        if(!(row>=0x1p-100f)) return;
        step=row/(6.f*448.f);
        for(uint64_t b=0;b<k;b+=16) {
            float top=0;
            for(uint64_t i=b;i<b+16;i++) top=std::max(top,std::fabs(x[i]));
            if(top==0) continue;
            const double scale=std::max(nearest(double(top/(6.f*step)),e4m3),0x1p-9);
            const float inverse=1.f/(float(scale)*step);
            for(uint64_t i=b;i<b+16;i++) v[i]=std::copysign(nearest(double(std::fabs(x[i])*inverse),e2m1),double(x[i]))*scale;
        }
    }
};
// NVFP4 weights have E4M3 scales, powers of two from 2^-9 to 2^8 here, and one factor an
// output row. A matrix with a wider row stays with the int8 product.
bool fits_nvfp4(const Weight &w,uint64_t matrix) {
    for(uint64_t n=0;n<w.n;n++) {
        int low=999,top=-1;
        const uint8_t *p=w.at(matrix,n);
        for(uint64_t b=0;b<w.k/32;b++,p+=17) {
            bool any=false;
            for(int j=1;j<17;j++) any=any || (p[j]&0x77);
            if(any) {low=std::min(low,int(p[0])); top=std::max(top,int(p[0]));}
        }
        if(top>=0 && top-low>17) return false;
    }
    return true;
}
float dot_row(const Weight &w,uint64_t matrix,uint64_t n,const Rounded &x) {
    const uint8_t *p=w.at(matrix,n);
    float y=0;
    for(uint64_t b=0;b<w.k/32;b++,p+=17) for(int half=0;half<2;half++) {
        double s=0;
        for(int j=0;j<16;j++) s+=mnb::mxfp4_code[half?p[1+j]>>4:p[1+j]&15]*x.v[b*32+uint64_t(half*16+j)];
        y=float(y+s*mnb::scale_mxfp4(p[0]));
    }
    return y*x.step;
}

void products(const Weight &w,const float *x,uint64_t rows,uint64_t matrix,const std::vector<Codes> &c,Row &y) {
    MNB_EACH(n,w.n) {
        for(uint64_t t=0;t<rows;t++) y[t*w.n+n]=dot_row(w,matrix,n,x+t*w.k,c.empty()?nullptr:&c[t]);
    };
}

Row linear(const Weight &w,const float *x,uint64_t rows,uint64_t matrix=0) {
    Row y(rows*w.n);
    std::vector<Codes> c;
    if(w.codes()) for(uint64_t t=0;t<rows;t++) c.emplace_back(x+t*w.k,w.k);
    products(w,x,rows,matrix,c,y);
    return y;
}

double sigmoid(double x) {return 1/(1+std::exp(-x));}
double silu(double x) {return x*sigmoid(x);}

void rms_norm(float *x,uint64_t n,const float *w,double eps) {
    double s=0;
    for(uint64_t i=0;i<n;i++) s+=double(x[i])*x[i];
    s=1/std::sqrt(s/n+eps);
    for(uint64_t i=0;i<n;i++) x[i]=float(x[i]*s*w[i]);
}
void layer_norm(float *x,uint64_t n,const float *w,const float *b,double eps) {
    double mean=0,var=0;
    for(uint64_t i=0;i<n;i++) mean+=x[i];
    mean/=n;
    for(uint64_t i=0;i<n;i++) var+=(x[i]-mean)*(x[i]-mean);
    const double s=1/std::sqrt(var/n+eps);
    for(uint64_t i=0;i<n;i++) x[i]=float((x[i]-mean)*s*w[i]+b[i]);
}
void need(bool ok,const char *why) {if(!ok) throw std::runtime_error(why);}
void clamp_square(Row &x,float clamp) {
    for(float &v: x) {
        const float y=float(std::max(0.,clamp*std::tanh(double(v)/clamp)));
        v=y*y;
    }
}
}

struct mnb_device {
    std::string error;
    int threads=1;
    bool fp4=false;
    // Whether products of this matrix take 4-bit inputs
    bool four(const Weight &w,uint64_t matrix) const {return fp4 && w.type==MNB_MXFP4 && fits_nvfp4(w,matrix);}
    // The product of one expert, matrix `m` of both projections
    void expert(const Weight &up,const Weight &down,uint64_t m,const float *x,float clamp,float *to) const {
        const auto product=[&](const Weight &w,const float *in,float *y) {
            const bool f=four(w,m);
            const Codes c(in,w.codes() && !f?w.k:0);
            const Rounded r(in,f?w.k:0);
            for(uint64_t n=0;n<w.n;n++) y[n]=f?dot_row(w,m,n,r):dot_row(w,m,n,in,&c);
        };
        Row h(up.n);
        product(up,x,h.data());
        clamp_square(h,clamp);
        product(down,h.data(),to);
    }
};

// Copies the matrices of the experts `ids`, in this order, out of a tensor with all of them.
namespace {
Weight take(const mnb_tensor &t,const uint32_t *ids,uint64_t count) {
    Weight w;
    w.type=t.type; w.k=t.k; w.n=t.n; w.m=count;
    w.row=mnb::row_bytes(t.type,t.k);
    const uint64_t one=w.row*w.n;
    w.data.reset(new uint8_t[std::max<uint64_t>(one*count,1)]);
    for(uint64_t i=0;i<count;i++) std::memcpy(w.data.get()+i*one,static_cast<const uint8_t *>(t.data)+ids[i]*one,one);
    return w;
}
}

// Experts of other segments, on this device. The reference computes them in start().
struct mnb_pool {
    mnb_device *dev;
    mnb_pool_desc d;
    struct Bank {std::vector<uint32_t> ids; Weight up,down;};
    std::map<int32_t,Bank> banks;
    Row products;
    bool started=false;
};

struct mnb_segment {
    struct Layer {
        #ifdef _MSC_VER
        // Weight owns its storage. MSVC may otherwise try to copy the map
        // when vector grows because a map move can allocate on Windows.
        Layer()=default;
        Layer(Layer &&)=default;
        Layer &operator=(Layer &&)=default;
        Layer(const Layer &)=delete;
        Layer &operator=(const Layer &)=delete;
        #endif
        mnb_layer l{};
        std::map<std::string,Weight> w;
        std::map<std::string,Row> f; // small float tensors
        std::vector<uint16_t> key,value,index; // attention caches, binary16
        std::vector<Row> state;                // recurrent state after e rows is in slot e % slots
        Row inputs;                            // convolution inputs of row p are in column p % columns
        // Experts on a helper have slot -1. Without helpers there are no slots.
        std::vector<int32_t> slots;
        mnb_helpers helpers{};
        mnb_choice_fn choice=nullptr; // the second machine of a border layer asks for the router's choice
        void *choice_context=nullptr;
        uint64_t slot(uint64_t expert) const {
            if(slots.empty()) return expert;
            if(expert>=slots.size() || slots[expert]<0) throw std::runtime_error("this expert is on a helper");
            return uint64_t(slots[expert]);
        }
    };
    mnb_device *dev=nullptr;
    mnb_segment_desc d{};
    std::vector<mnb_layer> layers;
    std::vector<Layer> L;
    uint32_t end=0,base=0,floor=0; // held, first real row, lowest rollback target
    bool ready=false,failed=false;
    uint32_t slots=0,columns=0;
    // Private expert counts, like the devices': the choices of the last decode, block by block.
    std::vector<int32_t> chosen;
    uint32_t chosen_rows=0;
    bool listing=false,in_decode=false;
    // The first machine of a border layer: router and input projection of the block behind the last one
    std::unique_ptr<Layer> border;
    Row last;             // the last decode's result
    uint32_t last_rows=0; // 0: nothing to route

    Layer &layer(int32_t block) {
        for(auto &l: L) if(l.l.block==block) return l;
        throw std::runtime_error("unknown block");
    }

    // Rows below `pos` count as zero. Cached rows are always written before
    // they are read, so a plain reset need not clear the attention caches.
    void clear(uint32_t pos) {
        chosen.clear();
        chosen_rows=0;
        in_decode=false;
        last_rows=0;
        for(auto &l: L) {
            if(l.l.mixer==MNB_MIXER_ATTENTION) {
                std::fill_n(l.key.begin(),size_t(pos)*d.head_dim,uint16_t(0));
                std::fill_n(l.value.begin(),size_t(pos)*d.head_dim,uint16_t(0));
                std::fill_n(l.index.begin(),size_t(pos)*d.index_dim,uint16_t(0));
            } else std::fill(l.state[pos%slots].begin(),l.state[pos%slots].end(),0.f);
        }
        end=base=floor=pos;
        failed=false;
    }

    // K, V and I of rows pos.., I after its norm
    void cache(Layer &l,uint32_t pos,uint32_t rows,const float *k,const float *v,const float *i) const {
        const auto put=[](std::vector<uint16_t> &to,size_t p,const float *x,size_t n) {
            for(size_t e=0;e<n;e++) to[p*n+e]=mnb::float_to_half(x[e]);
        };
        for(uint32_t t=0;t<rows;t++) {
            put(l.key,pos+t,k+t*d.head_dim,d.head_dim);
            put(l.value,pos+t,v+t*d.head_dim,d.head_dim);
            put(l.index,pos+t,i+t*d.index_dim,d.index_dim);
        }
    }
    // Scores of positions 0..p for one row; iw is the unscaled output of indexer.proj.
    Row scores(const Layer &l,const float *iq,const float *iw,uint32_t p) const {
        const uint64_t G=d.index_heads,I=d.index_dim;
        Row score(p+1);
        MNB_EACH(i,int64_t(p)+1) {
            double s=0;
            for(uint64_t g=0;g<G;g++) {
                double z=0;
                for(uint64_t e=0;e<I;e++) z+=double(iq[g*I+e])*mnb::half_to_float(l.index[i*I+e]);
                s+=std::max(z,0.)*iw[g];
            }
            score[i]=float(s/std::sqrt(double(G*I)));
        };
        return score;
    }
    // The positions row p attends to, ascending.
    std::vector<uint32_t> select(const Layer &l,const float *iq,const float *iw,uint32_t p) const {
        std::vector<uint32_t> c(p+1);
        for(uint32_t i=0;i<=p;i++) c[i]=i;
        if(p<d.index_top_k) return c;
        const Row score=scores(l,iq,iw,p);
        std::nth_element(c.begin(),c.begin()+(d.index_top_k-1),c.end(),[&](uint32_t a,uint32_t b) {
            return score[a]>score[b] || (score[a]==score[b] && a<b);
        });
        c.resize(d.index_top_k);
        std::sort(c.begin(),c.end());
        return c;
    }
    void attend(const Layer &l,const float *q,const std::vector<uint32_t> &c,float *out) const {
        const uint64_t D=d.head_dim;
        MNB_EACH(h,d.heads) {
            const float *query=q+h*D;
            std::vector<double> s(c.size()),o(D);
            double top=-INFINITY,sum=0;
            for(size_t i=0;i<c.size();i++) {
                double z=0;
                for(uint64_t e=0;e<D;e++) z+=double(query[e])*mnb::half_to_float(l.key[c[i]*D+e]);
                s[i]=z/std::sqrt(double(D));
                top=std::max(top,s[i]);
            }
            for(auto &z: s) sum+=z=std::exp(z-top);
            for(size_t i=0;i<c.size();i++)
                for(uint64_t e=0;e<D;e++) o[e]+=s[i]/sum*mnb::half_to_float(l.value[c[i]*D+e]);
            for(uint64_t e=0;e<D;e++) out[h*D+e]=float(o[e]);
        };
    }

    Row attention(Layer &l,const Row &x,uint32_t pos,uint32_t rows) {
        const uint64_t E=d.width,A=uint64_t(d.heads)*d.head_dim,G=d.index_heads,I=d.index_dim;
        const Row q=linear(l.w["attn_q.weight"],x.data(),rows),k=linear(l.w["attn_k.weight"],x.data(),rows),
                  v=linear(l.w["attn_v.weight"],x.data(),rows),iw=linear(l.w["indexer.proj.weight"],x.data(),rows);
        Row ik=linear(l.w["indexer.attn_k.weight"],x.data(),rows),nx=x;
        for(uint32_t t=0;t<rows;t++) {
            layer_norm(&ik[t*I],I,l.f["indexer.k_norm.weight"].data(),l.f["indexer.k_norm.bias"].data(),d.norm_eps);
            layer_norm(&nx[t*E],E,l.f["indexer.q_norm.weight"].data(),l.f["indexer.q_norm.bias"].data(),d.norm_eps);
        }
        cache(l,pos,rows,k.data(),v.data(),ik.data());
        const Row iq=linear(l.w["indexer.attn_q_b.weight"],nx.data(),rows);
        Row out(rows*A);
        for(uint32_t t=0;t<rows;t++) attend(l,&q[t*A],select(l,&iq[t*G*I],&iw[t*G],pos+t),&out[t*A]);
        return linear(l.w["attn_output.weight"],out.data(),rows);
    }

    Row recurrent(Layer &l,const Row &x,uint32_t pos,uint32_t rows) {
        const uint64_t H=d.rnn_heads,D=d.rnn_key,V=d.rnn_value,R=d.rnn_steps,U=H*(D+R*(D+V));
        const Row q=linear(l.w["attn_q.weight"],x.data(),rows),k=linear(l.w["attn_k.weight"],x.data(),rows),
                  v=linear(l.w["attn_v.weight"],x.data(),rows),gate=linear(l.w["attn_gate.weight"],x.data(),rows),
                  alpha=linear(l.w["ssm_alpha.weight"],x.data(),rows),beta=linear(l.w["ssm_beta.weight"],x.data(),rows);
        Row u(rows*U);
        for(uint32_t t=0;t<rows;t++) {
            std::copy_n(&q[t*H*D],H*D,&u[t*U]);
            std::copy_n(&k[t*H*D*R],H*D*R,&u[t*U+H*D]);
            std::copy_n(&v[t*H*V*R],H*V*R,&u[t*U+H*D*(1+R)]);
        }
        const Row out=update(l,u.data(),gate.data(),alpha.data(),beta.data(),pos,rows);
        return linear(l.w["attn_output.weight"],out.data(),rows);
    }

    // The part between the products: convolution, state updates, read-out and its norm.
    Row update(Layer &l,const float *given,const float *gate,const float *alpha,const float *beta,uint32_t pos,uint32_t rows) {
        const uint64_t H=d.rnn_heads,D=d.rnn_key,V=d.rnn_value,R=d.rnn_steps,C=d.rnn_conv,U=H*(D+R*(D+V));
        const Row &conv=l.f["ssm_conv1d.weight"],&a=l.f["ssm_a.weight"],&bias=l.f["ssm_dt.bias"],&scale=l.f["ssm_norm.weight"];
        Row out(rows*H*V);
        for(uint32_t t=0;t<rows;t++) {
            const uint32_t p=pos+t;
            std::copy_n(given+t*U,U,&l.inputs[(p%columns)*U]);
            Row m(U);
            for(uint64_t c=0;c<U;c++) {
                double s=0;
                for(uint64_t i=0;i<C;i++) {
                    const int64_t from=int64_t(p)-int64_t(C)+1+int64_t(i);
                    if(from>=int64_t(base)) s+=double(conv[c*C+i])*l.inputs[(from%columns)*U+c];
                }
                m[c]=float(silu(s));
            }
            const Row &before=l.state[p%slots];
            Row &after=l.state[(p+1)%slots];
            MNB_EACH(h,H) {
                const auto unit=[&](const float *z) {
                    std::vector<double> y(z,z+D);
                    double s=1e-6;
                    for(double e: y) s+=e*e;
                    for(double &e: y) e/=std::sqrt(s);
                    return y;
                };
                const double z=double(alpha[t*H+h])+bias[h];
                double g=(z>20?z:std::log1p(std::exp(z)))*a[h];
                if(d.decay_min<0) g=std::min(std::max(g,double(d.decay_min)),0.);
                const double decay=std::exp(g);
                const float *in=&before[h*V*D];
                float *M=&after[h*V*D];
                for(uint64_t i=0;i<V*D;i++) M[i]=float(in[i]*decay);
                for(uint64_t r=0;r<R;r++) {
                    const auto key=unit(&m[H*D*(1+r)+h*D]);
                    const float *value=&m[H*D*(1+R)+r*H*V+h*V];
                    const double b=sigmoid(beta[t*H*R+r*H+h]);
                    for(uint64_t i=0;i<V;i++) {
                        double s=0;
                        for(uint64_t e=0;e<D;e++) s+=M[i*D+e]*key[e];
                        const double delta=b*(value[i]-s);
                        for(uint64_t e=0;e<D;e++) M[i*D+e]=float(M[i*D+e]+delta*key[e]);
                    }
                }
                const auto query=unit(&m[h*D]);
                float *o=&out[(t*H+h)*V];
                for(uint64_t i=0;i<V;i++) {
                    double s=0;
                    for(uint64_t e=0;e<D;e++) s+=M[i*D+e]*query[e];
                    o[i]=float(s/std::sqrt(double(D))*silu(gate[(t*H+h)*V+i]));
                }
                rms_norm(o,V,&scale[h*V],d.rms_eps);
            };
        }
        return out;
    }

    void clamp_square(Row &x) const {::clamp_square(x,d.relu_clamp);}

    // [ids ascending | weights] per row
    Row router(Layer &l,const float *x,uint32_t rows) {
        const uint64_t N=d.experts,U=d.experts_used;
        const Row z=linear(l.w["ffn_gate_inp.weight"],x,rows);
        const Row &bias=l.f["exp_probs_b.bias"];
        Row out(rows*2*U);
        for(uint32_t t=0;t<rows;t++) {
            Row p(N),s(N);
            std::vector<uint32_t> id(N);
            for(uint64_t i=0;i<N;i++) {
                const float logit=z[t*N+i];
                p[i]=float(sigmoid(logit));
                s[i]=((d.parts & MNB_PART_LOGIT_ROUTER_V1)?logit:p[i])+bias[i];
                id[i]=uint32_t(i);
            }
            std::partial_sort(id.begin(),id.begin()+U,id.end(),[&](uint32_t a,uint32_t b) {
                return s[a]>s[b] || (s[a]==s[b] && a<b);
            });
            std::sort(id.begin(),id.begin()+U);
            double sum=0;
            for(uint64_t i=0;i<U;i++) sum+=p[id[i]];
            sum=std::max(sum,6.103515625e-5);
            for(uint64_t i=0;i<U;i++) {
                out[t*2*U+i]=float(id[i]);
                out[t*2*U+U+i]=float(p[id[i]]/sum*d.expert_scale);
            }
        }
        return out;
    }

    // The router's choice of the first machine, in the form router() returns
    Row given(const Layer &l,uint32_t rows) const {
        const uint64_t U=d.experts_used;
        std::vector<int32_t> ids(rows*U,-1);
        Row w(rows*U,NAN),out(rows*2*U);
        need(!l.choice(l.choice_context,l.l.block,rows,ids.data(),w.data()),"no router choice from the machine before this one");
        for(uint64_t j=0;j<rows*U;j++) {
            need(ids[j]>=0 && uint32_t(ids[j])<d.experts && (j%U==0 || ids[j]>ids[j-1]) && std::isfinite(w[j]) && w[j]>=0,"invalid router choice");
            out[j/U*2*U+j%U]=float(ids[j]);
            out[j/U*2*U+U+j%U]=w[j];
        }
        return out;
    }

    // What the first machine of a border layer computes from the residuals X behind its last block
    void route(uint32_t rows,const Row &X,int32_t *ids,float *weights,float *latent) {
        const uint64_t U=d.experts_used;
        const Row q=read(X,border->f["hc_moe_read.weight"],border->f["ffn_pre_exp_norm.weight"],rows);
        const Row pick=router(*border,q.data(),rows),l=linear(border->w["ffn_latent_down.weight"],q.data(),rows);
        for(uint64_t j=0;j<rows*U;j++) {
            ids[j]=int32_t(pick[j/U*2*U+j%U]);
            weights[j]=pick[j/U*2*U+U+j%U];
        }
        std::copy(l.begin(),l.end(),latent);
    }

    Row routed(Layer &l,const float *f,const float *q,uint32_t rows) {
        const uint64_t U=d.experts_used,Z=d.latent;
        const Row pick=l.choice?given(l,rows):router(l,q,rows),latent=linear(l.w["ffn_latent_down.weight"],q,rows);
        if(listing && in_decode) for(uint64_t j=0;j<rows*U;j++) chosen.push_back(int32_t(pick[j/U*2*U+j%U]));
        const Weight &up=l.w["ffn_up_exps.weight"],&down=l.w["ffn_down_exps.weight"];
        Row part(rows*U*Z);
        const auto expert=[&](uint64_t j) {return uint64_t(pick[j/U*2*U+j%U]);};
        const auto here=[&](uint64_t j) {return l.slots.empty() || l.slots[expert(j)]>=0;};
        std::vector<int32_t> ids(l.slots.empty()?0:rows*U);
        for(uint64_t j=0;j<ids.size();j++) ids[j]=int32_t(expert(j));
        int away=0;
        if(!l.slots.empty()) {
            away=l.helpers.start(l.helpers.context,l.l.block,rows,ids.data(),latent.data());
            need(away>=0,"an expert helper failed");
        }
        MNB_EACH_DYNAMIC(j,rows*U) {
            if(!here(uint64_t(j))) MNB_NEXT;
            dev->expert(up,down,l.slot(expert(uint64_t(j))),&latent[uint64_t(j)/U*Z],d.relu_clamp,&part[uint64_t(j)*Z]);
        };
        if(!l.slots.empty()) {
            std::vector<int32_t> jobs(rows*U,-1);
            Row to(rows*U*Z);
            need(l.helpers.finish(l.helpers.context,jobs.data(),to.data())==away,"an expert helper failed");
            std::vector<char> there(rows*U);
            for(int i=0;i<away;i++) {
                need(jobs[i]>=0 && uint64_t(jobs[i])<rows*U && !here(uint64_t(jobs[i])) && !there[size_t(jobs[i])],"unexpected expert product");
                there[size_t(jobs[i])]=1;
                std::copy_n(&to[size_t(i)*Z],Z,&part[size_t(jobs[i])*Z]);
            }
            for(uint64_t j=0;j<rows*U;j++) need(here(j) || there[j],"missing expert product");
        }
        Row z(rows*Z);
        for(uint32_t t=0;t<rows;t++) {
            for(uint64_t n=0;n<Z;n++) {
                double s=0;
                for(uint64_t i=0;i<U;i++) s+=double(pick[t*2*U+U+i])*part[(t*U+i)*Z+n];
                z[t*Z+n]=float(s);
            }
            rms_norm(&z[t*Z],Z,l.f["ffn_routed_norm.weight"].data(),d.rms_eps);
        }
        Row h=linear(l.w["ffn_up_shexp.weight"],f,rows);
        clamp_square(h);
        Row y=linear(l.w["ffn_down_shexp.weight"],h.data(),rows);
        const Row o=linear(l.w["ffn_latent_up.weight"],z.data(),rows);
        for(size_t i=0;i<y.size();i++) y[i]+=o[i];
        return y;
    }

    // Whether products of this matrix take 4-bit inputs
    bool fp4(const Weight &w,uint64_t matrix) const {return dev->four(w,matrix);}
    Row expert(const Weight &w,uint64_t matrix,const float *x) const {
        Row y(w.n);
        const bool four=fp4(w,matrix);
        const Codes c(x,w.codes() && !four?w.k:0);
        const Rounded r(x,four?w.k:0);
        MNB_EACH(n,w.n) {y[n]=four?dot_row(w,matrix,n,r):dot_row(w,matrix,n,x,&c);};
        return y;
    }

    Row feed_forward(Layer &l,const float *f,const float *q,uint32_t rows) {
        if(l.l.ffn==MNB_FFN_ROUTED) return routed(l,f,q,rows);
        Row h=linear(l.w["ffn_up.weight"],f,rows);
        clamp_square(h);
        return linear(l.w["ffn_down.weight"],h.data(),rows);
    }

    Row mixer(Layer &l,const Row &x,uint32_t pos,uint32_t rows) {
        return l.l.mixer==MNB_MIXER_ATTENTION?attention(l,x,pos,rows):recurrent(l,x,pos,rows);
    }

    Row read(const Row &X,const Row &w) const {
        const uint64_t S=d.streams;
        Row y(X.size()/S);
        for(size_t e=0;e<y.size();e++) {
            double s=0;
            for(uint64_t i=0;i<S;i++) s+=double(X[e*S+i])*w[i];
            y[e]=float(s);
        }
        return y;
    }
    Row read(const Row &X,const Row &w,const Row &norm,uint32_t rows) const {
        Row y=read(X,w);
        for(uint32_t t=0;t<rows;t++) rms_norm(&y[size_t(t)*d.width],d.width,norm.data(),d.rms_eps);
        return y;
    }
    void write(Row &X,const Row &mix,const Row &w,const Row &y) const {
        const uint64_t S=d.streams;
        std::vector<double> n(S);
        for(size_t e=0;e<y.size();e++) {
            for(uint64_t s=0;s<S;s++) {
                n[s]=double(w[s])*y[e];
                for(uint64_t i=0;i<S;i++) n[s]+=double(mix[s*S+i])*X[e*S+i];
            }
            for(uint64_t s=0;s<S;s++) X[e*S+s]=float(n[s]);
        }
    }

    Row step(Layer &l,const mnb_check_args &a) {
        const uint64_t rows=a.rows,E=d.width,S=d.streams,G=d.index_heads,I=d.index_dim,D=d.head_dim,A=d.heads*D;
        const float *in=a.in;
        const std::string name=a.name?a.name:"";
        const auto size=[&](uint64_t n) {need(n && a.in_count==rows*n,"wrong buffer size"); return n;};
        const auto small=[&](const std::string &n) -> const Row & {
            need(l.f.count(n),"unknown tensor");
            return l.f[n];
        };
        const auto mixer=[&](uint32_t kind) {need(l.l.mixer==kind,"wrong kind of block");};
        Row y;
        if(a.op==MNB_CHECK_CODES) {
            const uint64_t k=size(a.index);
            need(k%32==0,"width is not a multiple of 32");
            for(uint64_t t=0;t<rows;t++) {
                const Codes c(in+t*k,k);
                y.insert(y.end(),c.a.begin(),c.a.end());
                y.insert(y.end(),c.d.begin(),c.d.end());
            }
        } else if(a.op==MNB_CHECK_LINEAR_CODES) {
            const bool experts=name.find("_exps")!=std::string::npos;
            need(l.w.count(name) && l.w[name].codes() && a.index<(experts?d.experts:l.w[name].m),"unknown tensor");
            const Weight &w=l.w[name];
            const uint64_t n=size(w.k+w.k/32);
            std::vector<Codes> c;
            for(uint64_t t=0;t<rows;t++) {
                c.emplace_back(w.k);
                for(uint64_t i=0;i<w.k;i++) {
                    need(std::fabs(in[t*n+i])<=127 && in[t*n+i]==std::nearbyintf(in[t*n+i]),"invalid code");
                    c[t].a[i]=int8_t(in[t*n+i]);
                }
                std::copy_n(in+t*n+w.k,w.k/32,c[t].d.begin());
            }
            y.resize(rows*w.n);
            products(w,nullptr,rows,experts?l.slot(a.index):a.index,c,y);
        } else if(a.op==MNB_CHECK_ACT) {
            y.assign(in,in+rows*size(a.index));
            clamp_square(y);
        } else if(a.op==MNB_CHECK_NORM) {
            const Row &w=small(name);
            need(name.find("norm")!=std::string::npos && name.find("bias")==std::string::npos,"unknown norm");
            y.assign(in,in+rows*size(w.size()));
            const bool index=name.compare(0,8,"indexer.")==0;
            const uint64_t part=name=="ssm_norm.weight"?d.rnn_value:w.size();
            for(uint64_t i=0;i<y.size();i+=part)
                if(index) layer_norm(&y[i],part,w.data(),small(name.substr(0,name.size()-6)+"bias").data(),d.norm_eps);
                else rms_norm(&y[i],part,&w[i%w.size()],d.rms_eps);
        } else if(a.op==MNB_CHECK_READ) {
            const Row &w=small(name);
            need(name.find("_read")!=std::string::npos,"unknown read");
            y=read(Row(in,in+rows*size(E*S)),w);
        } else if(a.op==MNB_CHECK_WRITE) {
            need(name=="hc_attn_mix.weight" || name=="hc_ffn_mix.weight","unknown write");
            const Row &mix=small(name),&w=small(name=="hc_attn_mix.weight"?"hc_attn_write.weight":"hc_ffn_write.weight");
            const uint64_t n=size(E*S+E);
            Row u;
            for(uint64_t t=0;t<rows;t++) {
                y.insert(y.end(),in+t*n,in+t*n+E*S);
                u.insert(u.end(),in+t*n+E*S,in+(t+1)*n);
            }
            write(y,mix,w,u);
        } else if(a.op==MNB_CHECK_CACHE) {
            mixer(MNB_MIXER_ATTENTION);
            const uint64_t n=size(2*D+I);
            need(rows<=d.capacity && a.index<=d.capacity-rows,"invalid position");
            for(uint32_t t=0;t<rows;t++) {
                const size_t p=a.index+t;
                cache(l,uint32_t(p),1,in+t*n,in+t*n+D,in+t*n+2*D);
                for(uint64_t e=0;e<D;e++) y.push_back(mnb::half_to_float(l.key[p*D+e]));
                for(uint64_t e=0;e<D;e++) y.push_back(mnb::half_to_float(l.value[p*D+e]));
                for(uint64_t e=0;e<I;e++) y.push_back(mnb::half_to_float(l.index[p*I+e]));
            }
        } else if(a.op==MNB_CHECK_SELECT || a.op==MNB_CHECK_SCORES || a.op==MNB_CHECK_ATTEND) {
            mixer(MNB_MIXER_ATTENTION);
            need(rows<=d.capacity-end,"invalid position");
            const uint64_t held=end+rows,most=std::min<uint64_t>(held,d.index_top_k);
            const uint64_t n=size(a.op==MNB_CHECK_ATTEND?A+most:G*(I+1));
            if(a.op==MNB_CHECK_ATTEND) y.resize(rows*A);
            for(uint32_t t=0;t<rows;t++) {
                const float *x=in+t*n;
                if(a.op==MNB_CHECK_SCORES) {
                    Row c=scores(l,x,x+G*I,end+t);
                    c.resize(held,-INFINITY);
                    y.insert(y.end(),c.begin(),c.end());
                } else if(a.op==MNB_CHECK_SELECT) {
                    const auto c=select(l,x,x+G*I,end+t);
                    #ifdef _MSC_VER
                    // Spell out the diagnostic ID conversion to avoid MSVC C4244.
                    for(auto id:c) y.push_back(static_cast<float>(id));
                    #else
                    y.insert(y.end(),c.begin(),c.end());
                    #endif
                    y.resize((t+1)*most,-1);
                } else {
                    std::vector<uint32_t> c;
                    for(uint64_t i=0;i<most && x[A+i]>=0;i++) {
                        need(x[A+i]<=float(end+t),"invalid position");
                        c.push_back(uint32_t(x[A+i]));
                    }
                    need(!c.empty(),"no positions");
                    attend(l,x,c,&y[t*A]);
                }
            }
        } else if(a.op==MNB_CHECK_UPDATE) {
            mixer(MNB_MIXER_RECURRENT);
            need(rows<=d.capacity-end,"invalid position");
            const uint64_t H=d.rnn_heads,V=d.rnn_value,R=d.rnn_steps,U=H*(d.rnn_key+R*(d.rnn_key+V)),n=size(U+H*V+H+H*R);
            Row part[4];
            const uint64_t width[4]={U,H*V,H,H*R};
            for(uint64_t t=0;t<rows;t++) for(uint64_t i=0,at=t*n;i<4;at+=width[i++]) part[i].insert(part[i].end(),in+at,in+at+width[i]);
            y=update(l,part[0].data(),part[1].data(),part[2].data(),part[3].data(),end,uint32_t(rows));
            const Row &M=l.state[(end+rows)%slots];
            y.insert(y.end(),M.begin(),M.end());
        } else throw std::runtime_error("unknown check");
        return y;
    }

    void decode(uint32_t rows,const float *in,float *out) {
        Row X(in,in+size_t(rows)*d.width*d.streams);
        for(auto &l: L) {
            const Row a=read(X,l.f["hc_attn_read.weight"],l.f["attn_norm.weight"],rows);
            Row q;
            if(l.l.ffn==MNB_FFN_ROUTED) q=read(X,l.f["hc_moe_read.weight"],l.f["ffn_pre_exp_norm.weight"],rows);
            write(X,l.f["hc_attn_mix.weight"],l.f["hc_attn_write.weight"],mixer(l,a,end,rows));
            if(l.l.ffn==MNB_FFN_NONE) continue;
            const Row f=read(X,l.f["hc_ffn_read.weight"],l.f["ffn_norm.weight"],rows);
            write(X,l.f["hc_ffn_mix.weight"],l.f["hc_ffn_write.weight"],feed_forward(l,f.data(),q.data(),rows));
        }
        std::copy(X.begin(),X.end(),out);
        if(border) {last=std::move(X); last_rows=rows;}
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
#ifdef _OPENMP
        omp_set_num_threads(s->dev->threads);
#else
        mnb::Pool::get().threads=s->dev->threads;
#endif
        f();
    });
}
}

extern "C" {
uint32_t mnb_abi_version(void) {return MNB_ABI_VERSION;}
const char *mnb_backend_name(void) {return "cpu";}
int mnb_device_count(void) {return 1;}
int mnb_device_query(int index,mnb_device_info *info) {
    return guard(nullptr,[&]{
        need(index==0 && info && info->struct_size>=sizeof(*info),"invalid device query");
        mnb_device_info i{};
        i.struct_size=info->struct_size;
        i.flags=MNB_HAS_LOGIT_ROUTER_V1|MNB_HAS_FP64|MNB_IS_REFERENCE|MNB_IS_INTEGRATED;
        i.subgroup_sizes=1;
        std::strcpy(i.name,"CPU reference");
        std::strcpy(i.arch,"cpu");
        std::strcpy(i.paths,"baseline");
        *info=i;
    });
}
int mnb_open(const mnb_open_options *o,mnb_device **device) {
    return guard(nullptr,[&]{
        need(o && device && o->struct_size>=sizeof(*o) && o->index==0,"invalid open options");
        *device=nullptr;
        auto d=std::make_unique<mnb_device>();
        const std::string path=o->path && *o->path?o->path:"baseline";
        d->fp4=path=="fp4-decoded";
        need(d->fp4 || path=="baseline","the CPU backend has only the paths baseline and, for checking, fp4-decoded");
        d->threads=o->threads>0?o->threads:int(std::max(1u,std::thread::hardware_concurrency()/2));
        *device=d.release();
    });
}
void mnb_close(mnb_device *device) {delete device;}
const char *mnb_path(mnb_device *d) {return !d?"":d->fp4?"fp4-decoded":"baseline";}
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
        auto s=std::make_unique<mnb_segment>();
        s->dev=dev;
        s->d=*desc;
        s->layers.assign(desc->layers,desc->layers+desc->n_layers);
        s->d.layers=s->layers.data();
        s->slots=desc->max_rollback+2;
        s->columns=desc->max_rollback+desc->max_rows+desc->rnn_conv;
        for(const auto &l: s->layers) {s->L.emplace_back(); s->L.back().l=l;}
        *segment=s.release();
    });
}
int mnb_segment_tensor(mnb_segment *s,const mnb_tensor *t) {
    return on(s,[&]{
        need(!s->ready,"segment already finished");
        const bool border=s->border && t->block==s->border->l.block;
        const auto shape=mnb::check_tensor(s->d,t,s->border?s->border->l.block:-1);
        auto &l=border?*s->border:s->layer(t->block);
        need(!l.w.count(t->name),"tensor loaded twice");
        std::vector<uint32_t> stay;
        for(uint32_t i=0;i<t->m;i++) if(t->m==1 || l.slots.empty() || l.slots[i]>=0) stay.push_back(i);
        Weight w=take(*t,stay.data(),stay.size());
        if(!shape.quantized) l.f[t->name]=w.floats();
        l.w[t->name]=std::move(w);
    });
}
int mnb_segment_finish(mnb_segment *s) {
    return on(s,[&]{
        need(!s->ready,"segment already finished");
        const auto &d=s->d;
        for(auto &l: s->L) {
            for(const auto &t: mnb::block_tensors(d,l.l))
                if(!l.w.count(t.name)) throw std::runtime_error("missing blk."+std::to_string(l.l.block)+"."+t.name);
            if(l.l.mixer==MNB_MIXER_ATTENTION) {
                l.key.resize(size_t(d.capacity)*d.head_dim);
                l.value.resize(size_t(d.capacity)*d.head_dim);
                l.index.resize(size_t(d.capacity)*d.index_dim);
            } else {
                const size_t H=d.rnn_heads;
                l.state.assign(s->slots,Row(H*d.rnn_value*d.rnn_key));
                l.inputs.resize(s->columns*H*(d.rnn_key+d.rnn_steps*(d.rnn_key+d.rnn_value)));
            }
        }
        if(s->border) for(const auto &t: mnb::border_tensors(d))
            if(!s->border->w.count(t.name)) throw std::runtime_error("missing blk."+std::to_string(s->border->l.block)+"."+t.name);
        s->ready=true;
        s->clear(0);
    });
}
void mnb_segment_destroy(mnb_segment *s) {delete s;}
int mnb_segment_reset(mnb_segment *s) {return on(s,[&]{need(s->ready,"segment not finished"); s->clear(0);});}
int mnb_segment_seek(mnb_segment *s,uint32_t pos) {
    return on(s,[&]{need(s->ready && pos<=s->d.capacity,"invalid seek"); s->clear(pos);});
}
int mnb_segment_rollback(mnb_segment *s,uint32_t pos) {
    return on(s,[&]{
        need(s->ready && !s->failed,"segment must be reset");
        need(pos<=s->end && s->end-pos<=s->d.max_rollback && pos>=s->floor,"rollback exceeds retained history");
        s->end=pos;
        s->last_rows=0;
    });
}
int mnb_segment_decode(mnb_segment *s,uint32_t pos,uint32_t rows,const float *in,float *out) {
    return on(s,[&]{
        need(s->ready && !s->failed,"segment must be reset");
        need(in && out && rows>=1 && rows<=s->d.max_rows,"invalid batch");
        need(pos==s->end && rows<=s->d.capacity-pos,"invalid position");
        s->failed=true;
        s->last_rows=0;
        s->chosen.clear();
        s->chosen_rows=0;
        s->in_decode=true;
        try {s->decode(rows,in,out);}
        catch(...) {s->in_decode=false;throw;}
        s->in_decode=false;
        if(s->listing) s->chosen_rows=rows;
        s->end=pos+rows;
        // Older states have been overwritten.
        if(s->end>s->d.max_rollback) s->floor=std::max(s->floor,s->end-s->d.max_rollback);
        s->failed=false;
    });
}
int mnb_segment_warm(mnb_segment *s) {return mnb_segment_reset(s);}
MNB_EXPORT int mnb_expert_read_v2(mnb_segment *s,mnb_expert_sink_v2_fn sink,void *context) {
    return on(s,[&]{
        if(!sink) {
            need(!s->listing,"the expert list is on already");
            s->listing=true;
            return;
        }
        need(s->chosen_rows,"no expert list to read");
        const uint32_t rows=s->chosen_rows;
        s->chosen_rows=0;
        const int32_t *at=s->chosen.data();
        for(const auto &l: s->L) if(l.l.ffn==MNB_FFN_ROUTED) {
            need(!sink(context,l.l.block,rows,s->d.experts_used,at,-1,-1,-1),"expert list refused");
            at+=size_t(rows)*s->d.experts_used;
        }
    });
}
// Helpers, pools and border layers. Only the self-test uses them here: they show what the devices have to do.
MNB_EXPORT int mnb_place_experts_v1(mnb_segment *s,int32_t block,const int32_t *slots,const mnb_helpers *helpers) {
    return on(s,[&]{
        auto &l=s->layer(block);
        need(!s->ready && l.w.empty() && l.slots.empty() && l.l.ffn==MNB_FFN_ROUTED && slots && helpers && helpers->start && helpers->finish,"invalid expert placement");
        int32_t next=0;
        for(uint32_t i=0;i<s->d.experts;i++) if(slots[i]!=-1) need(slots[i]==next++,"invalid expert slots");
        l.slots.assign(slots,slots+s->d.experts);
        l.helpers=*helpers;
    });
}
MNB_EXPORT int mnb_border_choice_v1(mnb_segment *s,int32_t block,mnb_choice_fn choice,void *context) {
    return on(s,[&]{
        need(s && !s->ready && choice,"invalid border layer");
        auto &l=s->L.front();
        need(l.l.block==block && l.l.ffn==MNB_FFN_ROUTED && l.w.empty() && !l.choice,"only a segment's first block can take another router's choice");
        l.choice=choice;
        l.choice_context=context;
    });
}
MNB_EXPORT int mnb_border_bind_v1(mnb_segment *s,int32_t block) {
    return on(s,[&]{
        const auto &d=s->d;
        need(!s->ready && !s->border && block==s->layers.back().block+1,"a border layer has to follow the last block");
        need(d.experts_used && d.experts_used<=d.experts && d.latent,"invalid expert sizes");
        s->border=std::make_unique<mnb_segment::Layer>();
        s->border->l={block,0,MNB_FFN_ROUTED,0};
    });
}
MNB_EXPORT int mnb_border_route_v1(mnb_segment *s,uint32_t rows,const float *frame,int32_t *ids,float *weights,float *latent) {
    return on(s,[&]{
        need(s->ready && !s->failed && s->border,"no border layer");
        need(rows && rows==s->last_rows && ids && weights && latent,"the border layer needs the rows of the last decode");
        s->route(rows,frame?Row(frame,frame+size_t(rows)*s->d.width*s->d.streams):s->last,ids,weights,latent);
    });
}
MNB_EXPORT int mnb_pool_create_v1(mnb_device *dev,const mnb_pool_desc *d,mnb_pool **pool) {
    return guard(dev,[&]{
        need(dev && pool && d && d->struct_size>=sizeof(*d) && d->latent && d->latent%32==0 && d->expert_width && d->expert_width%32==0 && d->max_jobs,"invalid expert pool");
        *pool=new mnb_pool{dev,*d,{},{},false};
    });
}
MNB_EXPORT void mnb_pool_destroy_v1(mnb_pool *p) {delete p;}
MNB_EXPORT int mnb_pool_tensor_v1(mnb_pool *p,const mnb_tensor *t,const uint32_t *ids,uint32_t count) {
    return guard(p?p->dev:nullptr,[&]{
        need(p && t && t->struct_size>=sizeof(*t) && t->name && t->data && ids && count,"invalid expert tensor");
        const bool up=!std::strcmp(t->name,"ffn_up_exps.weight");
        need(up || !std::strcmp(t->name,"ffn_down_exps.weight"),"unknown expert tensor");
        need(t->type==MNB_MXFP4 && t->k==(up?p->d.latent:p->d.expert_width) && t->n==(up?p->d.expert_width:p->d.latent) &&
             t->bytes==mnb::row_bytes(t->type,t->k)*t->n*t->m,"wrong expert tensor");
        for(uint32_t i=0;i<count;i++) need(ids[i]<t->m && (!i || ids[i]>ids[i-1]),"invalid expert numbers");
        auto &b=p->banks[t->block];
        const std::vector<uint32_t> list(ids,ids+count);
        need(b.ids.empty() || b.ids==list,"both projections need the same experts");
        auto &w=up?b.up:b.down;
        need(!w.data,"tensor loaded twice");
        b.ids=list;
        w=take(*t,ids,count);
    });
}
MNB_EXPORT int mnb_pool_start_v1(mnb_pool *p,int32_t block,const mnb_pool_job *jobs,uint32_t count,const float *latent) {
    return guard(p?p->dev:nullptr,[&]{
        need(p && !p->started && jobs && latent && count && count<=p->d.max_jobs,"invalid expert jobs");
        const auto b=p->banks.find(block);
        need(b!=p->banks.end() && b->second.up.data && b->second.down.data,"no experts of this block");
        // The helper ABI uses 8- or 16-row frames, even when a segment can
        // join more prompt rows. Check the whole job list before computing.
        for(uint32_t i=0;i<count;i++)
            need(jobs[i].slot<b->second.ids.size() && jobs[i].row<16,"invalid expert slot or row");
#ifdef _OPENMP
        omp_set_num_threads(p->dev->threads);
#else
        mnb::Pool::get().threads=p->dev->threads;
#endif
        p->products.resize(size_t(count)*p->d.latent);
        MNB_EACH_DYNAMIC(j,count) {
            p->dev->expert(b->second.up,b->second.down,jobs[j].slot,latent+size_t(jobs[j].row)*p->d.latent,p->d.relu_clamp,&p->products[size_t(j)*p->d.latent]);
        };
        p->started=true;
    });
}
MNB_EXPORT int mnb_pool_finish_v1(mnb_pool *p,const float **products,mnb_pool_times *times) {
    return guard(p?p->dev:nullptr,[&]{
        need(p && p->started && products,"no expert jobs were started");
        p->started=false;
        *products=p->products.data();
        if(times) *times={};
    });
}
MNB_EXPORT int mnb_pool_memory_v1(mnb_pool *p,mnb_memory *m) {
    return guard(p?p->dev:nullptr,[&]{
        need(p && m && m->struct_size>=sizeof(*m),"invalid memory query");
        m->weights=m->state=m->scratch=0;
        for(const auto &b: p->banks) for(const auto *w: {&b.second.up,&b.second.down}) m->weights+=w->row*w->n*w->m;
        m->host=4*p->products.size();
    });
}
int mnb_segment_memory(mnb_segment *s,mnb_memory *m) {
    return on(s,[&]{
        need(m && m->struct_size>=sizeof(*m),"invalid memory query");
        m->weights=m->state=m->scratch=m->host=0;
        for(const auto &l: s->L) {
            for(const auto &w: l.w) m->weights+=w.second.row*w.second.n*w.second.m;
            m->state+=2*(l.key.size()+l.value.size()+l.index.size())+4*l.inputs.size();
            for(const auto &r: l.state) m->state+=4*r.size();
        }
        if(s->border) for(const auto &w: s->border->w) m->weights+=w.second.row*w.second.n*w.second.m;
    });
}
int mnb_segment_check(mnb_segment *s,const mnb_check_args *a) {
    return on(s,[&]{
        need(s->ready && !s->failed,"segment must be reset");
        need(a && a->struct_size>=sizeof(*a) && a->in && a->out && a->rows>=1 && a->rows<=s->d.max_rows,"invalid check");
        auto &l=s->layer(a->block);
        const uint64_t rows=a->rows,E=s->d.width;
        Row y;
        if(a->op==MNB_CHECK_LINEAR) {
            need(a->name && l.w.count(a->name),"unknown tensor");
            const Weight &w=l.w[a->name];
            const bool experts=std::string(a->name).find("_exps")!=std::string::npos;
            need(a->index<(experts?s->d.experts:w.m),"invalid matrix index");
            const uint64_t matrix=experts?l.slot(a->index):a->index;
            need(a->in_count==rows*w.k && a->out_count==rows*w.n,"wrong buffer size");
            if(s->fp4(w,matrix)) for(uint64_t t=0;t<rows;t++) {
                const Row z=s->expert(w,matrix,a->in+t*w.k);
                y.insert(y.end(),z.begin(),z.end());
            } else y=linear(w,a->in,rows,matrix);
        } else if(a->op==MNB_CHECK_MIXER) {
            need(a->in_count==rows*E && a->out_count==rows*E && rows<=s->d.capacity-s->end,"wrong buffer size");
            y=s->mixer(l,Row(a->in,a->in+rows*E),s->end,a->rows);
        } else if(a->op==MNB_CHECK_ROUTER) {
            need(l.l.ffn==MNB_FFN_ROUTED && a->in_count==rows*E && a->out_count==rows*2*s->d.experts_used,"wrong buffer size");
            y=s->router(l,a->in,a->rows);
        } else if(a->op==MNB_CHECK_FFN) {
            const uint64_t parts=l.l.ffn==MNB_FFN_ROUTED?2:1;
            need(l.l.ffn!=MNB_FFN_NONE && a->in_count==rows*E*parts && a->out_count==rows*E,"wrong buffer size");
            Row f,q;
            for(uint64_t t=0;t<rows;t++) {
                const float *x=a->in+t*E*parts;
                f.insert(f.end(),x,x+E);
                if(parts==2) q.insert(q.end(),x+E,x+2*E);
            }
            y=s->feed_forward(l,f.data(),q.data(),a->rows);
        } else y=s->step(l,*a);
        need(a->out_count==y.size(),"wrong buffer size");
        std::copy(y.begin(),y.end(),a->out);
    });
}
}
