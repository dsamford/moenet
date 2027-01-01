// The device kernels of the HIP backend. Each is one step of the arithmetic in
// ../moenet_backend.h, so every step can be compared with the CPU reference.
//
// Weights with codes are stored the same way for all paths. A tile is 16 rows
// (outputs), a unit is one tile times 32 inputs. Within a unit, row c and half h
// form lane c + 16 h, which owns the inputs h*8..h*8+7 and 16+h*8..16+h*8+7:
//   Q8_0   16 bytes a lane, the two groups of 8 codes one after the other
//   MXFP4  8 bytes a lane: byte j has input h*8+j in its low nibble and input
//          16+h*8+j in its high one, exactly as in the file
// That is the operand order of RDNA4's 16x16x16 int8 matrix instruction, whose
// first operand holds rows and second operand columns, lane by lane (the fragment
// map is documented in Radiance's libr4d and Glint's ghk_gemm.h). The code here was
// written for this backend; none of theirs is copied.
//
// Sums run in an order that depends on the shapes only, never on the number of
// rows decoded together: a row's bits are the same in every batch.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

// What the compiled code object can use. Taken from the target the compiler was
// given and reported by probe_kernel, never derived from a product name.
// MNB_NO_MATRIX is for tests: a build with 64-lane waves on a card that also has 32.
#if (defined(__gfx1200__) || defined(__gfx1201__)) && !defined(MNB_NO_MATRIX)
#define MNB_WMMA 1
#else
#define MNB_WMMA 0
#endif
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
#define MNB_DOT(a,b,c) __builtin_amdgcn_sudot4(true,a,true,b,c,false)
#elif defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__) || \
    defined(__gfx1011__) || defined(__gfx1012__) || defined(__gfx1030__) || defined(__gfx1031__) || \
    defined(__gfx1032__) || defined(__gfx1034__)
#define MNB_DOT(a,b,c) __builtin_amdgcn_sdot4(a,b,c,false)
#endif

namespace mk {
enum Path {BASELINE=0,DOT_WAVE=1,DOT=2,MATRIX=3};
constexpr uint32_t TILE=16;

struct Group {int32_t matrix,start,rows;};   // up to 16 rows that use the same matrix
struct Groups {int32_t count; int32_t pad[3]; Group g[1];};

__global__ void probe_kernel(uint32_t *out) {
    uint32_t f=0;
#ifdef MNB_DOT
    f|=1;
#endif
    if(MNB_WMMA && warpSize==32) f|=2;
    out[0]=f;
    out[1]=uint32_t(warpSize);
}

__device__ __forceinline__ float half(uint16_t h) {return float(__builtin_bit_cast(_Float16,h));}
__device__ __forceinline__ uint16_t to_half(float x) {return __builtin_bit_cast(uint16_t,_Float16(x));}
__device__ __forceinline__ float bf16(uint16_t h) {return __uint_as_float(uint32_t(h)<<16);}
__device__ __forceinline__ float sigmoid(float x) {return 1.f/(1.f+expf(-x));}
__device__ __forceinline__ float silu(float x) {return x*sigmoid(x);}

// MXFP4 nibbles, one in the low half of every byte, to int8 codes. Code 8
// (minus zero) never occurs here: the loader stores it as zero.
__device__ __forceinline__ uint32_t widen4(uint32_t x) {
    const uint32_t sign=(x>>3)&0x01010101u,mask=(sign<<8)-sign;
    // magnitudes 0 1 2 3 4 6 8 12, picked per byte
    const uint32_t mag=__builtin_amdgcn_perm(0x0c080604u,0x03020100u,x&0x07070707u);
    return (mag^mask)+sign;
}

// ---- input codes ----------------------------------------------------------
// 32 values to codes; returns the scale.
__device__ __forceinline__ float codes_of(const float (&v)[32],int8_t *a) {
    float amax=0;
#pragma unroll
    for(int j=0;j<32;j++) amax=fmaxf(amax,fabsf(v[j]));
    float s=amax/127.f;
    if(s<0x1p-126f) s=0;
    const float r=s!=0?1.f/s:0.f;
    uint32_t *o=reinterpret_cast<uint32_t *>(a);
#pragma unroll
    for(int j=0;j<8;j++) {
        uint32_t w=0;
#pragma unroll
        for(int b=0;b<4;b++) w|=(uint32_t(int32_t(rintf(v[j*4+b]*r)))&255u)<<(8*b);
        o[j]=w;
    }
    return s;
}
__device__ __forceinline__ float activation(float x,float clamp) {
    const float v=fmaxf(0.f,clamp*tanhf(x/clamp));
    return v*v;
}
// x [rows][K] -> a [rows][K] int8, d [rows][K/32]. One thread per block of 32.
// ACT: codes of the activation of x.
template<bool ACT> __global__ __launch_bounds__(256) void codes_kernel(const float *__restrict__ x,int8_t *__restrict__ a,float *__restrict__ d,uint32_t rows,uint32_t K,float clamp) {
    const uint32_t kb=K/32;
    for(uint64_t i=blockIdx.x*256ull+threadIdx.x;i<uint64_t(rows)*kb;i+=gridDim.x*256ull) {
        const float *p=x+i*32;
        float v[32];
#pragma unroll
        for(int j=0;j<32;j++) v[j]=ACT?activation(p[j],clamp):p[j];
        d[i]=codes_of(v,a+i*32);
    }
}

// ---- products of codes ----------------------------------------------------
// One launch does up to MAX_PARTS weights of one type, all for the same groups of rows.
constexpr uint32_t MAX_PARTS=8;
struct Part {
    const uint8_t *codes;  // [matrices][tiles][K/32][512 or 256]
    const void *scale;     // [matrices][tiles][K/32][16], binary16 or exponent bits
    const int8_t *a;       // input codes [row][K]
    const float *d;        // input scales [row][K/32]
    float *y;              // [row][ld]
    uint32_t kb,tiles,n,ld;
    uint32_t first;        // tiles of the parts before
};
struct Product {
    const Groups *groups;
    const int32_t *order;  // rows of the groups; NULL: consecutive
    uint32_t divide;       // input row = order / divide
    uint32_t tiles,parts;  // tiles of all parts
    int32_t least,most;    // rows of the groups to do; the others are left to another launch
    Part part[MAX_PARTS];
};
struct Work {const uint8_t *codes; const void *scale; const int8_t *a; const float *d; float *y; uint64_t unit; int32_t start,rows; uint32_t n0,n,ld,kb;};
__device__ __forceinline__ bool next_work(const Product &p,uint32_t item,uint32_t total,Work &w) {
    if(item>=total) return false;
    const Group g=p.groups->g[item/p.tiles];
    uint32_t tile=item%p.tiles,i=0;
    while(i+1<p.parts && tile>=p.part[i+1].first) i++;
    const Part &q=p.part[i];
    tile-=q.first;
    w={q.codes,q.scale,q.a,q.d,q.y,(uint64_t(g.matrix)*q.tiles+tile)*q.kb,g.start,g.rows,tile*TILE,q.n,q.ld,q.kb};
    return true;
}
__device__ __forceinline__ int32_t row_of(const Product &p,int32_t i) {return p.order?p.order[i]:i;}

template<int BITS> __device__ __forceinline__ float scale_of(const void *s,uint64_t i) {
    if(BITS==8) return half(static_cast<const uint16_t *>(s)[i]);
    return __uint_as_float(uint32_t(static_cast<const uint8_t *>(s)[i])<<23);
}

template<int PATH> __device__ __forceinline__ int32_t dot32(const uint32_t (&w)[8],const uint32_t (&a)[8]) {
    int32_t s=0;
#ifdef MNB_DOT
    if(PATH==DOT) {
#pragma unroll
        for(int j=0;j<8;j++) s=MNB_DOT(int32_t(w[j]),int32_t(a[j]),s);
        return s;
    }
#endif
#pragma unroll
    for(int j=0;j<8;j++)
#pragma unroll
        for(int b=0;b<4;b++) s+=int32_t(int8_t(w[j]>>(8*b)))*int32_t(int8_t(a[j]>>(8*b)));
    return s;
}

// 256 threads: 16 outputs times 16 shares of the input blocks.
template<int PATH,int BITS> __global__ __launch_bounds__(256) void product_kernel(Product p) {
    __shared__ float part[16][16][16]; // share, row, output
    const uint32_t c=threadIdx.x&15,share=threadIdx.x>>4;
    const uint32_t total=uint32_t(p.groups->count)*p.tiles;
    Work w;
    for(uint32_t item=blockIdx.x;next_work(p,item,total,w);item+=gridDim.x) {
        if(w.rows<p.least || w.rows>p.most) continue;
        float acc[16];
        int32_t in[16];
        for(int t=0;t<w.rows;t++) {acc[t]=0; in[t]=row_of(p,w.start+t)/int32_t(p.divide);}
        for(uint32_t b=share;b<w.kb;b+=16) {
            uint32_t v[8];
            if(BITS==8) {
                const uint32_t *q=reinterpret_cast<const uint32_t *>(w.codes+(w.unit+b)*512+c*16),*r=q+64;
                v[0]=q[0]; v[1]=q[1]; v[2]=r[0]; v[3]=r[1]; v[4]=q[2]; v[5]=q[3]; v[6]=r[2]; v[7]=r[3];
            } else {
                const uint32_t *q=reinterpret_cast<const uint32_t *>(w.codes+(w.unit+b)*256+c*8),*r=q+32;
                const uint32_t x[4]={q[0],q[1],r[0],r[1]};
#pragma unroll
                for(int j=0;j<4;j++) {v[j]=widen4(x[j]&0x0f0f0f0fu); v[4+j]=widen4((x[j]>>4)&0x0f0f0f0fu);}
            }
            const float s=scale_of<BITS>(w.scale,(w.unit+b)*16+c);
            for(int t=0;t<w.rows;t++) {
                const uint32_t *q=reinterpret_cast<const uint32_t *>(w.a+(uint64_t(in[t])*w.kb+b)*32);
                uint32_t u[8];
#pragma unroll
                for(int j=0;j<8;j++) u[j]=q[j];
                acc[t]=fmaf(float(dot32<PATH>(v,u)),s*w.d[uint64_t(in[t])*w.kb+b],acc[t]);
            }
        }
        for(int t=0;t<w.rows;t++) part[share][t][c]=acc[t];
        __syncthreads();
        if(int32_t(share)<w.rows && w.n0+c<w.n) {
            float s=0;
#pragma unroll
            for(int i=0;i<16;i++) s+=part[i][share][c];
            w.y[uint64_t(row_of(p,w.start+int32_t(share)))*w.ld+w.n0+c]=s;
        }
        __syncthreads();
    }
}

// Path dot-wave: the same sums for groups of up to FEW rows with 64 threads. A thread takes
// 4 of the 16 shares at once, so all their loads are on the way together, and on chips
// with 64 lanes the block is one wave that never waits for another. The 16 partial sums
// and the order they are added in are those of product_kernel, and so are the bits.
constexpr int FEW=4;
template<int BITS,int ROWS> __device__ __forceinline__ void few_rows(const Product &p,const Work &w,float (&part)[16][FEW][16]) {
    const uint32_t c=threadIdx.x&15,quarter=threadIdx.x>>4;
    float acc[4][ROWS];
    uint64_t in[ROWS];
#pragma unroll
    for(int t=0;t<ROWS;t++) {
        in[t]=uint64_t(row_of(p,w.start+t)/int32_t(p.divide))*w.kb;
#pragma unroll
        for(int i=0;i<4;i++) acc[i][t]=0;
    }
    // Four shares on the way at a time, two with more than two rows: that keeps a thread
    // within 128 registers, so gfx906 can hold two of these waves in each SIMD unit.
    constexpr int AHEAD=ROWS>2?2:4;
    uint4 v[AHEAD],r[AHEAD],a[AHEAD][ROWS][2];
    float s[AHEAD],d[AHEAD][ROWS];
    const auto load=[&](int i,uint32_t b) {
        if(BITS==8) {
            const uint4 *q=reinterpret_cast<const uint4 *>(w.codes+(w.unit+b)*512+c*16);
            v[i]=q[0]; r[i]=q[16];
        } else {
            const uint2 *q=reinterpret_cast<const uint2 *>(w.codes+(w.unit+b)*256+c*8);
            const uint2 lo=q[0],hi=q[16];
            v[i]=make_uint4(lo.x,lo.y,hi.x,hi.y);
        }
        s[i]=scale_of<BITS>(w.scale,(w.unit+b)*16+c);
#pragma unroll
        for(int t=0;t<ROWS;t++) {
            const uint4 *q=reinterpret_cast<const uint4 *>(w.a+(in[t]+b)*32);
            a[i][t][0]=q[0]; a[i][t][1]=q[1];
            d[i][t]=w.d[in[t]+b];
        }
    };
    const auto add=[&](int i,float (&to)[ROWS]) {
        uint32_t x[8];
        if(BITS==8) {x[0]=v[i].x; x[1]=v[i].y; x[2]=r[i].x; x[3]=r[i].y; x[4]=v[i].z; x[5]=v[i].w; x[6]=r[i].z; x[7]=r[i].w;}
        else {
            const uint32_t q[4]={v[i].x,v[i].y,v[i].z,v[i].w};
#pragma unroll
            for(int j=0;j<4;j++) {x[j]=widen4(q[j]&0x0f0f0f0fu); x[4+j]=widen4((q[j]>>4)&0x0f0f0f0fu);}
        }
#pragma unroll
        for(int t=0;t<ROWS;t++) {
            const uint4 e=a[i][t][0],f=a[i][t][1];
            const uint32_t u[8]={e.x,e.y,e.z,e.w,f.x,f.y,f.z,f.w};
            to[t]=fmaf(float(dot32<DOT>(x,u)),s[i]*d[i][t],to[t]);
        }
    };
#pragma unroll
    for(int n=0;n<4;n+=AHEAD) {
        uint32_t b=quarter+4*n;
#pragma clang loop unroll(disable)
        for(;b+4*(AHEAD-1)<w.kb;b+=16) {
#pragma unroll
            for(int i=0;i<AHEAD;i++) load(i,b+4*i);
#pragma unroll
            for(int i=0;i<AHEAD;i++) add(i,acc[n+i]);
        }
#pragma unroll
        for(int i=0;i<AHEAD-1;i++) if(b+4*i<w.kb) {load(0,b+4*i); add(0,acc[n+i]);}
    }
#pragma unroll
    for(int i=0;i<4;i++)
#pragma unroll
        for(int t=0;t<ROWS;t++) part[quarter+4*i][t][c]=acc[i][t];
    __syncthreads();
    if(int32_t(quarter)<ROWS && w.n0+c<w.n) {
        float sum=0;
#pragma unroll
        for(int i=0;i<16;i++) sum+=part[i][quarter][c];
        w.y[uint64_t(row_of(p,w.start+int32_t(quarter)))*w.ld+w.n0+c]=sum;
    }
    __syncthreads();
}
template<int BITS> __global__ __launch_bounds__(64) void few_kernel(Product p) {
    __shared__ float part[16][FEW][16]; // share, row, output
    const uint32_t total=uint32_t(p.groups->count)*p.tiles;
    Work w;
    for(uint32_t item=blockIdx.x;next_work(p,item,total,w);item+=gridDim.x) {
        if(w.rows==1) few_rows<BITS,1>(p,w,part);
        else if(w.rows==2) few_rows<BITS,2>(p,w,part);
        else if(w.rows==3) few_rows<BITS,3>(p,w,part);
        else if(w.rows==4) few_rows<BITS,4>(p,w,part);
    }
}

#if MNB_WMMA
typedef int32_t i2 __attribute__((ext_vector_type(2)));
typedef int32_t i8 __attribute__((ext_vector_type(8)));
#endif
// RDNA4: 8 waves share the input blocks. The weight is the first operand (16
// outputs), the input the second (16 rows); a lane gets 8 outputs of one row.
template<int BITS> __global__ __launch_bounds__(256) void matrix_kernel(Product p) {
#if MNB_WMMA
    __shared__ float part[2][8][16][16]; // two in turn, so that one barrier per item is enough
    const uint32_t lane=threadIdx.x&31,c=lane&15,h=lane>>4;
    const uint32_t wave=__builtin_amdgcn_readfirstlane(threadIdx.x>>5);
    const uint32_t total=uint32_t(p.groups->count)*p.tiles;
    Work w;
    uint32_t turn=0;
    for(uint32_t item=blockIdx.x;next_work(p,item,total,w);item+=gridDim.x,turn^=1) {
        const bool live=int32_t(c)<w.rows;
        const uint64_t in=uint64_t(row_of(p,w.start+(live?int32_t(c):0))/int32_t(p.divide))*w.kb;
        float acc[8]={0,0,0,0,0,0,0,0};
        uint4 wv,sc,na;
        float nd=0;
        const auto load=[&](uint32_t b) {
            if(BITS==8) {
                wv=*reinterpret_cast<const uint4 *>(w.codes+(w.unit+b)*512+lane*16);
                sc=*reinterpret_cast<const uint4 *>(static_cast<const uint8_t *>(w.scale)+((w.unit+b)*16+h*8)*2);
            } else {
                const uint2 q=*reinterpret_cast<const uint2 *>(w.codes+(w.unit+b)*256+lane*8);
                const uint2 e=*reinterpret_cast<const uint2 *>(static_cast<const uint8_t *>(w.scale)+(w.unit+b)*16+h*8);
                wv=make_uint4(q.x,q.y,0,0);
                sc=make_uint4(e.x,e.y,0,0);
            }
            const uint8_t *a=reinterpret_cast<const uint8_t *>(w.a)+(in+b)*32+h*8;
            const uint2 a0=*reinterpret_cast<const uint2 *>(a),a1=*reinterpret_cast<const uint2 *>(a+16);
            na=make_uint4(a0.x,a0.y,a1.x,a1.y);
            nd=w.d[in+b];
        };
        if(wave<w.kb) load(wave);
        for(uint32_t b=wave;b<w.kb;b+=8) {
            const uint4 cw=wv,cs=sc,ca=na;
            const float cd=nd;
            if(b+8<w.kb) load(b+8); // the next block travels while this one is computed
            i2 w0,w1;
            if(BITS==8) {w0={int32_t(cw.x),int32_t(cw.y)}; w1={int32_t(cw.z),int32_t(cw.w)};}
            else {
                w0={int32_t(widen4(cw.x&0x0f0f0f0fu)),int32_t(widen4(cw.y&0x0f0f0f0fu))};
                w1={int32_t(widen4((cw.x>>4)&0x0f0f0f0fu)),int32_t(widen4((cw.y>>4)&0x0f0f0f0fu))};
            }
            const int32_t keep=live?-1:0;
            const i2 a0={int32_t(ca.x)&keep,int32_t(ca.y)&keep},a1={int32_t(ca.z)&keep,int32_t(ca.w)&keep};
            i8 s={0,0,0,0,0,0,0,0};
            s=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true,w0,true,a0,s,false);
            s=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true,w1,true,a1,s,false);
            const uint32_t sw[4]={cs.x,cs.y,cs.z,cs.w};
#pragma unroll
            for(int j=0;j<8;j++) {
                const float f=BITS==8?half(uint16_t(sw[j>>1]>>(16*(j&1)))):__uint_as_float(((sw[j>>2]>>(8*(j&3)))&255u)<<23);
                acc[j]=fmaf(float(s[j]),f*cd,acc[j]);
            }
        }
#pragma unroll
        for(int j=0;j<8;j++) part[turn][wave][c][h*8+j]=acc[j];
        __syncthreads();
        const int32_t t=int32_t(threadIdx.x>>4);
        if(t<w.rows && w.n0+c<w.n) {
            float s=0;
#pragma unroll
            for(int i=0;i<8;i++) s+=part[turn][i][t][c];
            w.y[uint64_t(row_of(p,w.start+t))*w.ld+w.n0+c]=s;
        }
    }
#endif
}

// ---- products of floats ---------------------------------------------------
// w [N][K] of F32, F16 or BF16. A block does 16 outputs of up to 16 rows: a thread takes
// one row, 8 outputs and an eighth of K, four values at a time.
__device__ __forceinline__ float4 four(const float *w) {return *reinterpret_cast<const float4 *>(w);}
template<int TYPE> __device__ __forceinline__ float4 four(const void *w,uint64_t i) {
    if constexpr(TYPE==0) return four(static_cast<const float *>(w)+i);
    else {
        const uint16_t *v=static_cast<const uint16_t *>(w)+i;
        const uint2 b=*reinterpret_cast<const uint2 *>(v);
        const uint16_t x=uint16_t(b.x),y=uint16_t(b.x>>16),z=uint16_t(b.y),u=uint16_t(b.y>>16);
        return TYPE==1?make_float4(half(x),half(y),half(z),half(u)):make_float4(bf16(x),bf16(y),bf16(z),bf16(u));
    }
}
template<int TYPE> __global__ __launch_bounds__(256) void float_kernel(const void *__restrict__ w,const float *__restrict__ x,float *__restrict__ y,
        uint32_t K,uint32_t N,uint32_t rows,uint32_t ld) {
    __shared__ float part[8][16][16];
    const uint32_t r=threadIdx.x&15,side=(threadIdx.x>>4&1)*8,eighth=threadIdx.x>>5,n0=blockIdx.x*16,t0=blockIdx.y*16,T=min(16u,rows-t0);
    const uint32_t from=uint32_t(uint64_t(K/16)*eighth/8)*16,to=uint32_t(uint64_t(K/16)*(eighth+1)/8)*16; // K is a multiple of 32
    const uint32_t t=r<T?r:0;
    float4 acc[8];
#pragma unroll
    for(int j=0;j<8;j++) acc[j]=make_float4(0,0,0,0);
    const uint32_t many=n0+side<N?min(8u,N-n0-side):0;
    const float *in=x+uint64_t(t0+t)*K;
    if(many) for(uint32_t k=from;k<to;k+=16) { // all loads of 16 values first, so that they wait together
        float4 a[4],v[8][4];
#pragma unroll
        for(uint32_t i=0;i<4;i++) a[i]=four(in+k+4*i);
#pragma unroll
        for(uint32_t j=0;j<8;j++)
#pragma unroll
            for(uint32_t i=0;i<4;i++) v[j][i]=four<TYPE>(w,uint64_t(n0+side+(j<many?j:0))*K+k+4*i);
#pragma unroll
        for(uint32_t j=0;j<8;j++)
#pragma unroll
            for(uint32_t i=0;i<4;i++) {
                acc[j].x=fmaf(v[j][i].x,a[i].x,acc[j].x); acc[j].y=fmaf(v[j][i].y,a[i].y,acc[j].y);
                acc[j].z=fmaf(v[j][i].z,a[i].z,acc[j].z); acc[j].w=fmaf(v[j][i].w,a[i].w,acc[j].w);
            }
    }
#pragma unroll
    for(int j=0;j<8;j++) part[eighth][side+j][r]=(acc[j].x+acc[j].y)+(acc[j].z+acc[j].w);
    __syncthreads();
    const uint32_t c=threadIdx.x>>4,n=n0+c;
    if(r<T && n<N) {
        float s=0;
#pragma unroll
        for(int i=0;i<8;i++) s+=part[i][c][r];
        y[uint64_t(t0+r)*ld+n]=s;
    }
}

// ---- small steps ----------------------------------------------------------
__device__ __forceinline__ float sum256(float (&v)[256],float mine) { // fixed order
    v[threadIdx.x]=mine;
    __syncthreads();
    if(threadIdx.x<16) {
        float s=0;
#pragma unroll
        for(int i=0;i<16;i++) s+=v[threadIdx.x+16*i];
        mine=s;
    }
    __syncthreads();
    if(threadIdx.x<16) v[threadIdx.x]=mine;
    __syncthreads();
    float s=0;
#pragma unroll
    for(int i=0;i<16;i++) s+=v[i];
    __syncthreads();
    return s;
}
// READ: y[e] = sum_s X[e][s] w[s]
__global__ __launch_bounds__(256) void read_kernel(const float *__restrict__ X,const float *__restrict__ w,float *__restrict__ y,uint64_t values,uint32_t S) {
    for(uint64_t i=blockIdx.x*256ull+threadIdx.x;i<values;i+=gridDim.x*256ull) {
        float s=0;
        for(uint32_t k=0;k<S;k++) s=fmaf(X[i*S+k],w[k],s);
        y[i]=s;
    }
}
constexpr uint32_t MAX_STREAMS=8;
// WRITE: X[e][s] = sum_t mix[s][t] X[e][t] + w[s] (u[e] + more[e])
__global__ __launch_bounds__(256) void write_kernel(float *__restrict__ X,const float *__restrict__ mix,const float *__restrict__ w,const float *__restrict__ u,const float *__restrict__ more,uint64_t values,uint32_t S) {
    for(uint64_t i=blockIdx.x*256ull+threadIdx.x;i<values;i+=gridDim.x*256ull) {
        float old[MAX_STREAMS];
        for(uint32_t k=0;k<S;k++) old[k]=X[i*S+k];
        const float in=more?u[i]+more[i]:u[i];
        for(uint32_t s=0;s<S;s++) {
            float v=w[s]*in;
            for(uint32_t k=0;k<S;k++) v=fmaf(mix[s*S+k],old[k],v);
            X[i*S+s]=v;
        }
    }
}
// One row per block: a weighted sum, its rms norm times w, and the codes of that.
// GATHER false: READ, x [rows][n][S], v [S]. true: x [rows][S][n], v [rows][S], the
// weighted sum over the experts. Same arithmetic as the single steps.
constexpr uint32_t MAX_ROW=4096,FLASH_ROW=5632;
template<bool GATHER,uint32_t LIMIT=MAX_ROW> __global__ __launch_bounds__(256) void row_kernel(const float *__restrict__ x,const float *__restrict__ v,const float *__restrict__ w,float *__restrict__ y,
        int8_t *__restrict__ a,float *__restrict__ d,uint32_t n,uint32_t S,float eps) {
    __shared__ float value[LIMIT],part[256];
    const uint32_t t=blockIdx.x;
    x+=uint64_t(t)*n*S; y+=uint64_t(t)*n; a+=uint64_t(t)*n; d+=uint64_t(t)*(n/32);
    if(GATHER) v+=uint64_t(t)*S;
    float s=0;
    for(uint32_t i=threadIdx.x;i<n;i+=256) {
        float u=0;
        for(uint32_t k=0;k<S;k++) u=GATHER?fmaf(v[k],x[uint64_t(k)*n+i],u):fmaf(x[uint64_t(i)*S+k],v[k],u);
        value[i]=u;
        s=fmaf(u,u,s);
    }
    s=1.f/sqrtf(sum256(part,s)/float(n)+eps); // its barriers also order the writes to value
    for(uint32_t i=threadIdx.x;i<n;i+=256) y[i]=value[i]=value[i]*s*w[i];
    __syncthreads();
    for(uint32_t b=threadIdx.x;b<n/32;b+=256) {
        float u[32];
#pragma unroll
        for(int j=0;j<32;j++) u[j]=value[b*32+j];
        d[b]=codes_of(u,a+b*32);
    }
}
// rms norm (bias == NULL) or norm of each row, one block per row. y may be x.
__global__ __launch_bounds__(256) void norm_kernel(const float *x,const float *w,const float *bias,float *y,uint32_t n,float eps) {
    __shared__ float v[256];
    x+=uint64_t(blockIdx.x)*n; y+=uint64_t(blockIdx.x)*n;
    float mean=0;
    if(bias) {
        float s=0;
        for(uint32_t i=threadIdx.x;i<n;i+=256) s+=x[i];
        mean=sum256(v,s)/float(n);
    }
    float s=0;
    for(uint32_t i=threadIdx.x;i<n;i+=256) s=fmaf(x[i]-mean,x[i]-mean,s);
    s=1.f/sqrtf(sum256(v,s)/float(n)+eps);
    for(uint32_t i=threadIdx.x;i<n;i+=256) y[i]=(x[i]-mean)*s*w[i]+(bias?bias[i]:0.f);
}
__global__ __launch_bounds__(256) void act_kernel(const float *x,float *y,uint64_t values,float clamp) {
    for(uint64_t i=blockIdx.x*256ull+threadIdx.x;i<values;i+=gridDim.x*256ull) y[i]=activation(x[i],clamp);
}
__global__ __launch_bounds__(256) void add_kernel(float *__restrict__ y,const float *__restrict__ x,uint64_t values) {
    for(uint64_t i=blockIdx.x*256ull+threadIdx.x;i<values;i+=gridDim.x*256ull) y[i]+=x[i];
}

// ---- routing --------------------------------------------------------------
constexpr uint32_t MAX_EXPERTS=1024,MAX_JOBS=1024;
// z [rows][N] -> ids ascending and weights, [rows][U]. One block per row.
__global__ __launch_bounds__(256) void router_kernel(const float *__restrict__ z,const float *__restrict__ bias,int32_t *__restrict__ ids,float *__restrict__ weights,
        uint32_t N,uint32_t U,float scale,bool logit_bias) {
    __shared__ float p[MAX_EXPERTS],s[MAX_EXPERTS];
    __shared__ uint32_t chosen[MAX_EXPERTS/32];
    const uint32_t t=blockIdx.x,me=threadIdx.x;
    if(me<MAX_EXPERTS/32) chosen[me]=0;
    for(uint32_t i=me;i<N;i+=256) {
        const float logit=z[uint64_t(t)*N+i];
        p[i]=sigmoid(logit); s[i]=(logit_bias?logit:p[i])+bias[i];
    }
    __syncthreads();
    for(uint32_t i=me;i<N;i+=256) {
        uint32_t rank=0;
        for(uint32_t j=0;j<N;j++) rank+=s[j]>s[i] || (s[j]==s[i] && j<i);
        if(rank<U) atomicOr(&chosen[i/32],1u<<(i%32));
    }
    __syncthreads();
    if(me) return;
    float sum=0;
    uint32_t k=0;
    for(uint32_t i=0;i<N && k<U;i++) if(chosen[i/32]>>(i%32)&1) {ids[t*U+k++]=int32_t(i); sum+=p[i];}
    sum=fmaxf(sum,0x1p-14f);
    for(uint32_t i=0;i<k;i++) weights[t*U+i]=p[ids[t*U+i]]/sum*scale;
}
// Sorts the jobs (row * U + i) by expert and cuts them into groups of at most 16.
__global__ __launch_bounds__(256) void group_kernel(const int32_t *__restrict__ ids,Groups *__restrict__ groups,int32_t *__restrict__ order,uint32_t jobs) {
    __shared__ int32_t sorted[MAX_JOBS],first[MAX_JOBS];
    const uint32_t me=threadIdx.x;
    for(uint32_t i=me;i<jobs;i+=256) {
        uint32_t less=0,same=0;
        for(uint32_t j=0;j<jobs;j++) {less+=ids[j]<ids[i]; same+=ids[j]==ids[i] && j<i;}
        sorted[less+same]=int32_t(i);
        first[less+same]=int32_t(less);
    }
    __syncthreads();
    for(uint32_t k=me;k<jobs;k+=256) {
        order[k]=sorted[k];
        if((k-uint32_t(first[k]))%TILE) continue;
        int32_t at=0,rows=0;
        for(uint32_t j=0;j<k;j++) at+=(j-uint32_t(first[j]))%TILE==0;
        for(uint32_t j=k;j<jobs && j<k+TILE && first[j]==first[k];j++) rows++;
        groups->g[at]={ids[sorted[k]],int32_t(k),rows};
    }
    if(me==0) {
        int32_t count=0;
        for(uint32_t j=0;j<jobs;j++) count+=(j-uint32_t(first[j]))%TILE==0;
        groups->count=count;
    }
}
// Large batches: the same order and groups as group_kernel for any number of rows, in time
// proportional to the jobs. An expert occurs at most once per row, so one bit per expert and
// row holds a batch, and the bits before a job's row give its place among its expert's jobs.
__global__ __launch_bounds__(256) void mark_kernel(const int32_t *__restrict__ ids,uint32_t *__restrict__ bits,uint32_t jobs,uint32_t U,uint32_t words) {
    for(uint32_t i=blockIdx.x*256+threadIdx.x;i<jobs;i+=gridDim.x*256) atomicOr(&bits[uint32_t(ids[i])*words+i/U/32],1u<<(i/U%32));
}
__global__ __launch_bounds__(256) void plan_kernel(const uint32_t *__restrict__ bits,int32_t *__restrict__ start,Groups *__restrict__ groups,uint32_t N,uint32_t words) {
    __shared__ int32_t count[MAX_EXPERTS],job[MAX_EXPERTS],group[MAX_EXPERTS];
    const uint32_t me=threadIdx.x;
    for(uint32_t e=me;e<N;e+=256) {
        int32_t c=0;
        for(uint32_t w=0;w<words;w++) c+=__popc(bits[e*words+w]);
        count[e]=c;
    }
    __syncthreads();
    if(me==0) {
        int32_t j=0,g=0;
        for(uint32_t e=0;e<N;e++) {job[e]=j; group[e]=g; j+=count[e]; g+=(count[e]+int32_t(TILE)-1)/int32_t(TILE);}
        groups->count=g;
    }
    __syncthreads();
    for(uint32_t e=me;e<N;e+=256) {
        start[e]=job[e];
        for(int32_t k=0,g=group[e];k<count[e];k+=int32_t(TILE),g++) {
            const int32_t left=count[e]-k;
            groups->g[g]={int32_t(e),job[e]+k,left<int32_t(TILE)?left:int32_t(TILE)};
        }
    }
}
__global__ __launch_bounds__(256) void place_jobs_kernel(const int32_t *__restrict__ ids,const uint32_t *__restrict__ bits,const int32_t *__restrict__ start,int32_t *__restrict__ order,
        uint32_t jobs,uint32_t U,uint32_t words) {
    for(uint32_t i=blockIdx.x*256+threadIdx.x;i<jobs;i+=gridDim.x*256) {
        const uint32_t e=uint32_t(ids[i]),row=i/U;
        const uint32_t *b=bits+e*words;
        uint32_t rank=__popc(b[row/32] & ((1u<<(row%32))-1));
        for(uint32_t w=0;w<row/32;w++) rank+=__popc(b[w]);
        order[uint32_t(start[e])+rank]=int32_t(i);
    }
}
// The same for a block with experts on other cards: only jobs with a slot >= 0 here.
__global__ __launch_bounds__(256) void group_local_kernel(const int32_t *__restrict__ ids,const int32_t *__restrict__ slots,Groups *__restrict__ groups,int32_t *__restrict__ order,uint32_t jobs) {
    __shared__ int32_t slot[MAX_JOBS],sorted[MAX_JOBS],first[MAX_JOBS];
    const uint32_t me=threadIdx.x;
    for(uint32_t i=me;i<jobs;i+=256) slot[i]=slots[ids[i]];
    __syncthreads();
    uint32_t local=0;
    for(uint32_t j=0;j<jobs;j++) local+=slot[j]>=0;
    for(uint32_t i=me;i<jobs;i+=256) {
        if(slot[i]<0) continue;
        uint32_t less=0,same=0;
        for(uint32_t j=0;j<jobs;j++) if(slot[j]>=0) {less+=slot[j]<slot[i]; same+=slot[j]==slot[i] && j<i;}
        sorted[less+same]=int32_t(i);
        first[less+same]=int32_t(less);
    }
    __syncthreads();
    for(uint32_t k=me;k<local;k+=256) {
        order[k]=sorted[k];
        if((k-uint32_t(first[k]))%TILE) continue;
        int32_t at=0,rows=0;
        for(uint32_t j=0;j<k;j++) at+=(j-uint32_t(first[j]))%TILE==0;
        for(uint32_t j=k;j<local && j<k+TILE && first[j]==first[k];j++) rows++;
        groups->g[at]={slot[sorted[k]],int32_t(k),rows};
    }
    if(me==0) {
        int32_t count=0;
        for(uint32_t j=0;j<local;j++) count+=(j-uint32_t(first[j]))%TILE==0;
        groups->count=count;
    }
}
// Small arrays to or from coherent host memory. One launch costs less than two copy commands.
__global__ __launch_bounds__(256) void exchange_kernel(const int32_t *__restrict__ numbers,int32_t *__restrict__ to_numbers,uint32_t count,
                                                       const float *__restrict__ x,float *__restrict__ to,uint32_t n) {
    const uint32_t me=blockIdx.x*256+threadIdx.x,step=gridDim.x*256;
    for(uint32_t i=me;i<count;i+=step) to_numbers[i]=numbers[i];
    for(uint32_t i=me;i<n;i+=step) to[i]=x[i];
}
// Rows that came back from other cards to their places. `from` and `numbers` are host memory.
__global__ __launch_bounds__(256) void place_kernel(const float *__restrict__ from,const int32_t *__restrict__ numbers,float *__restrict__ to,uint32_t rows,uint32_t n) {
    for(uint64_t i=blockIdx.x*256ull+threadIdx.x;i<uint64_t(rows)*n;i+=gridDim.x*256ull) to[uint64_t(numbers[i/n])*n+i%n]=from[i];
}
// ---- attention ------------------------------------------------------------
// Rows [rows][n] to binary16 at position pos.. of a cache.
__global__ __launch_bounds__(256) void cache_kernel(const float *__restrict__ x,uint16_t *__restrict__ cache,uint32_t pos,uint32_t rows,uint32_t n) {
    for(uint64_t i=blockIdx.x*256ull+threadIdx.x;i<uint64_t(rows)*n;i+=gridDim.x*256ull) cache[uint64_t(pos)*n+i]=to_half(x[i]);
}
// Dot products of one cached vector of D halves with DOTS vectors q in shared memory. The
// vector is loaded once, 32 halves at a time, so that the loads wait together. D is a
// multiple of 32, at most KEY.
constexpr uint32_t DOTS=16,KEY=256;
__device__ __forceinline__ void dots(const float4 *q,const uint16_t *k,uint32_t D,float (&out)[DOTS]) {
    float4 acc[DOTS];
#pragma unroll
    for(uint32_t j=0;j<DOTS;j++) acc[j]=make_float4(0,0,0,0);
    const auto low=[](uint32_t u) {return half(uint16_t(u));};
    const auto high=[](uint32_t u) {return half(uint16_t(u>>16));};
    for(uint32_t e=0;e<D;e+=32) {
        uint4 a[4];
#pragma unroll
        for(uint32_t i=0;i<4;i++) a[i]=reinterpret_cast<const uint4 *>(k+e)[i];
#pragma unroll
        for(uint32_t i=0;i<4;i++) {
            const float4 v=make_float4(low(a[i].x),high(a[i].x),low(a[i].y),high(a[i].y)),w=make_float4(low(a[i].z),high(a[i].z),low(a[i].w),high(a[i].w));
#pragma unroll
            for(uint32_t j=0;j<DOTS;j++) {
                const float4 b=q[(j*D+e)/4+2*i],c=q[(j*D+e)/4+2*i+1];
                acc[j].x=fmaf(b.x,v.x,acc[j].x); acc[j].y=fmaf(b.y,v.y,acc[j].y); acc[j].z=fmaf(b.z,v.z,acc[j].z); acc[j].w=fmaf(b.w,v.w,acc[j].w);
                acc[j].x=fmaf(c.x,w.x,acc[j].x); acc[j].y=fmaf(c.y,w.y,acc[j].y); acc[j].z=fmaf(c.z,w.z,acc[j].z); acc[j].w=fmaf(c.w,w.w,acc[j].w);
            }
        }
    }
#pragma unroll
    for(uint32_t j=0;j<DOTS;j++) out[j]=(acc[j].x+acc[j].y)+(acc[j].z+acc[j].w);
}
// A block scores 256 positions for four rows of four heads (Nano) or
// two rows of eight heads (Flash), retaining the same register tile.
template<uint32_t HEADS> __global__ __launch_bounds__(256) void score_kernel(const uint16_t *__restrict__ index,const float *__restrict__ iq,const float *__restrict__ iw,float *__restrict__ score,
        uint32_t end,uint32_t rows,uint32_t G,uint32_t I) {
    __shared__ float4 q[DOTS*KEY/4];
    __shared__ float weight[DOTS];
    static_assert(DOTS%HEADS==0);
    constexpr uint32_t ROWS=DOTS/HEADS;
    const uint32_t held=end+rows,me=threadIdx.x,c=blockIdx.x*256+me,t0=blockIdx.y*ROWS;
    for(uint32_t i=me;i<DOTS*I/4;i+=256) {
        const uint32_t j=i/(I/4),t=t0+j/HEADS,g=j%HEADS;
        q[i]=t<rows && g<G?reinterpret_cast<const float4 *>(iq+(uint64_t(t)*G+g)*I)[i%(I/4)]:make_float4(0,0,0,0);
    }
    if(me<DOTS) weight[me]=t0+me/HEADS<rows && me%HEADS<G?iw[uint64_t(t0+me/HEADS)*G+me%HEADS]:0.f;
    __syncthreads();
    if(c>=held) return;
    const float scale=1.f/sqrtf(float(G*I));
    float z[DOTS];
    dots(q,index+uint64_t(c)*I,I,z);
#pragma unroll
    for(uint32_t r=0;r<ROWS;r++) {
        const uint32_t t=t0+r;
        if(t>=rows) break;
        float s=0;
#pragma unroll
        for(uint32_t g=0;g<HEADS;g++) s=fmaf(fmaxf(z[r*HEADS+g],0.f),weight[r*HEADS+g],s);
        score[uint64_t(t)*held+c]=c>end+t?-INFINITY:s*scale;
    }
}
// chosen[t]: the topk largest scores in ascending order of position, ties to the lowest
// position. One block per row. The 4 passes find the smallest score that is still taken.
// `score` needs 4 more values after its end: the loads take 4 at a time.
struct __attribute__((packed,aligned(4))) Four {float v[4];};
__global__ __launch_bounds__(256) void select_kernel(const float *__restrict__ score,int32_t *__restrict__ chosen,int32_t *__restrict__ counts,uint32_t end,uint32_t rows,uint32_t topk) {
    __shared__ uint32_t bins[256],count[256],total[8];
    const uint32_t t=blockIdx.x,me=threadIdx.x,n=end+t+1,held=end+rows,most=min(held,topk);
    int32_t *out=chosen+uint64_t(t)*most;
    if(n<=topk) {
        for(uint32_t i=me;i<most;i+=256) out[i]=i<n?int32_t(i):-1;
        if(me==0) counts[t]=int32_t(n);
        return;
    }
    const float *s=score+uint64_t(t)*held;
    const auto key=[](float v) {
        const uint32_t u=__float_as_uint(v+0.f); // -0 counts as 0
        return u>>31?~u:u|0x80000000u;
    };
    // This thread holds positions base + 1024 b + 4 me + 0..3, for b = 0..3.
    const auto load=[&](uint32_t base,Four (&f)[4]) {
#pragma unroll
        for(uint32_t b=0;b<4;b++) {
            const uint32_t i=base+1024*b+4*me;
            if(i<n) f[b]=*reinterpret_cast<const Four *>(s+i);
        }
    };
    uint32_t cut=0,left=topk; // still to be taken among the keys that share the prefix
    for(int shift=24;shift>=0;shift-=8) {
        bins[me]=0;
        __syncthreads();
        for(uint32_t base=0;base<n;base+=4096) {
            Four f[4]={};
            load(base,f);
#pragma unroll
            for(uint32_t b=0;b<4;b++)
#pragma unroll
                for(uint32_t e=0;e<4;e++) if(base+1024*b+4*me+e<n) {
                    const uint32_t k=key(f[b].v[e]);
                    if(shift==24 || k>>(shift+8)==cut>>(shift+8)) atomicAdd(&bins[(k>>shift)&255],1u);
                }
        }
        __syncthreads();
        uint32_t b=255,taken=0; // every thread finds the same bin
        while(b && taken+bins[b]<left) taken+=bins[b--];
        cut|=b<<shift;
        left-=taken;
        __syncthreads();
    }
    // Counts of 1,024 positions. Low half: larger than the cut. High half: equal to it.
    uint32_t before=0,same=0;
    const uint32_t team=me/32;
    for(uint32_t base=0;base<n;base+=4096) {
        Four f[4]={};
        load(base,f);
        for(uint32_t b=0;b<4;b++) {
            uint32_t mine=0,kind[4];
#pragma unroll
            for(uint32_t e=0;e<4;e++) {
                const uint32_t i=base+1024*b+4*me+e,k=key(f[b].v[e]);
                kind[e]=i>=n?0u:k>cut?1u:k==cut?1u<<16:0u;
                mine+=kind[e];
            }
            count[me]=mine;
            __syncthreads();
            uint32_t at=0;
            for(uint32_t i=team*32;i<me;i++) at+=count[i];
            if(me%32==31) total[team]=at+mine;
            __syncthreads();
            uint32_t all=0;
#pragma unroll
            for(uint32_t i=0;i<8;i++) {if(i==team) at+=all; all+=total[i];}
            uint32_t A=before+(at&0xffff),Q=same+(at>>16);
#pragma unroll
            for(uint32_t e=0;e<4;e++) {
                if(kind[e]==1 || (kind[e] && Q<left)) out[A+min(Q,left)]=int32_t(base+1024*b+4*me+e);
                A+=kind[e]&0xffff; Q+=kind[e]>>16;
            }
            before+=all&0xffff; same+=all>>16;
            __syncthreads();
        }
    }
    if(me==0) counts[t]=int32_t(topk);
}
// logit[t][h][i] = Q . K[chosen i] / sqrt(D). A block does 256 positions for 16 heads.
__global__ __launch_bounds__(256) void logit_kernel(const float *__restrict__ q,const uint16_t *__restrict__ key,const int32_t *__restrict__ chosen,const int32_t *__restrict__ counts,
        float *__restrict__ logit,uint32_t H,uint32_t D,uint32_t most) {
    __shared__ float4 v[DOTS*KEY/4];
    const uint32_t me=threadIdx.x,t=blockIdx.y,i=blockIdx.x*256+me,h0=blockIdx.z*DOTS;
    for(uint32_t j=me;j<DOTS*D/4;j+=256) {
        const uint32_t h=h0+j/(D/4);
        v[j]=h<H?reinterpret_cast<const float4 *>(q+(uint64_t(t)*H+h)*D)[j%(D/4)]:make_float4(0,0,0,0);
    }
    __syncthreads();
    if(i>=uint32_t(counts[t])) return;
    float z[DOTS];
    dots(v,key+uint64_t(chosen[uint64_t(t)*most+i])*D,D,z);
    const float scale=1.f/sqrtf(float(D));
#pragma unroll
    for(uint32_t j=0;j<DOTS;j++) if(h0+j<H) logit[(uint64_t(t)*H+h0+j)*most+i]=z[j]*scale;
}
// Softmax over the chosen positions. One block per row and head. share [t][i][heads
// rounded up to 8]: all heads of a position side by side, as sums_kernel reads them.
__global__ __launch_bounds__(256) void softmax_kernel(const float *__restrict__ logit,const int32_t *__restrict__ counts,float *__restrict__ share,uint32_t H,uint32_t most) {
    __shared__ float v[256];
    const uint32_t h=blockIdx.x,t=blockIdx.y,me=threadIdx.x,n=uint32_t(counts[t]),stride=(H+7)/8*8;
    const float *l=logit+(uint64_t(t)*H+h)*most;
    float top=-INFINITY;
    for(uint32_t i=me;i<n;i+=256) top=fmaxf(top,l[i]);
    v[me]=top;
    __syncthreads();
    for(int i=0;i<256;i++) top=fmaxf(top,v[i]);
    __syncthreads();
    float s=0;
    for(uint32_t i=me;i<n;i+=256) s+=expf(l[i]-top);
    s=1.f/sum256(v,s);
    float *to=share+uint64_t(t)*most*stride+h;
    for(uint32_t i=me;i<n;i+=256) to[uint64_t(i)*stride]=expf(l[i]-top)*s;
}
// The value sums. A block does 32 values of 8 heads for one row; each eighth of its
// threads takes an eighth of the positions.
__global__ __launch_bounds__(256) void sums_kernel(const float *__restrict__ share,const uint16_t *__restrict__ value,const int32_t *__restrict__ chosen,const int32_t *__restrict__ counts,
        float *__restrict__ out,uint32_t H,uint32_t D,uint32_t most) {
    __shared__ float part[8][8][32];
    const uint32_t lane=threadIdx.x&31,eighth=threadIdx.x>>5,e=blockIdx.x*32+lane,h0=blockIdx.y*8,t=blockIdx.z,n=uint32_t(counts[t]);
    const int32_t *c=chosen+uint64_t(t)*most;
    const float4 *s=reinterpret_cast<const float4 *>(share+uint64_t(t)*most*((H+7)/8*8)+h0);
    const uint32_t step=(H+7)/8*2,end=n*(eighth+1)/8; // step: float4 per position
    float acc[8]={0,0,0,0,0,0,0,0};
    const auto add=[&](float v,float4 a,float4 b) {
        acc[0]=fmaf(v,a.x,acc[0]); acc[1]=fmaf(v,a.y,acc[1]); acc[2]=fmaf(v,a.z,acc[2]); acc[3]=fmaf(v,a.w,acc[3]);
        acc[4]=fmaf(v,b.x,acc[4]); acc[5]=fmaf(v,b.y,acc[5]); acc[6]=fmaf(v,b.z,acc[6]); acc[7]=fmaf(v,b.w,acc[7]);
    };
    if(e<D) {
        uint32_t i=n*eighth/8;
        for(;i+8<=end;i+=8) { // all loads of 8 positions first, so that they wait together
            uint16_t v[8]; float4 a[8],b[8];
#pragma unroll
            for(uint32_t j=0;j<8;j++) {v[j]=value[uint64_t(c[i+j])*D+e]; a[j]=s[uint64_t(i+j)*step]; b[j]=s[uint64_t(i+j)*step+1];}
#pragma unroll
            for(uint32_t j=0;j<8;j++) add(half(v[j]),a[j],b[j]);
        }
        for(;i<end;i++) add(half(value[uint64_t(c[i])*D+e]),s[uint64_t(i)*step],s[uint64_t(i)*step+1]);
    }
#pragma unroll
    for(int j=0;j<8;j++) part[eighth][j][lane]=acc[j];
    __syncthreads();
    const uint32_t h=h0+eighth;
    if(h<H && e<D) {
        float r=0;
#pragma unroll
        for(int i=0;i<8;i++) r+=part[i][eighth][lane];
        out[(uint64_t(t)*H+h)*D+e]=r;
    }
}

// ---- recurrent ------------------------------------------------------------
struct Rnn {uint32_t H,D,V,R,C,U,rows,pos,base,columns,slots,keep;}; // U = H*(D+R*(D+V))
// m[t][c]: convolution and silu. A batch of up to MNB_MAX_ROWS rows then keeps u in the
// ring of earlier inputs, whose entries for these rows nobody reads here.
__global__ __launch_bounds__(256) void conv_kernel(const float *__restrict__ u,float *ring,const float *__restrict__ w,float *__restrict__ m,Rnn r) {
    for(uint64_t i=blockIdx.x*256ull+threadIdx.x;i<uint64_t(r.rows)*r.U;i+=gridDim.x*256ull) {
        const uint32_t t=uint32_t(i/r.U),c=uint32_t(i%r.U);
        float s=0;
        for(uint32_t k=0;k<r.C;k++) {
            const int64_t back=int64_t(r.C)-1-k,from=int64_t(r.pos)+t-back;
            if(from<int64_t(r.base)) continue;
            const float v=from>=int64_t(r.pos)?u[uint64_t(from-r.pos)*r.U+c]:ring[uint64_t(from%r.columns)*r.U+c];
            s=fmaf(w[uint64_t(c)*r.C+k],v,s);
        }
        m[i]=silu(s);
        if(r.rows<=MNB_MAX_ROWS) ring[uint64_t((r.pos+t)%r.columns)*r.U+c]=u[i];
    }
}
// Keeps the last `kept` rows of a larger batch in the ring. Runs after conv_kernel, because
// the ring is shorter than the batch and these rows replace some that it reads.
__global__ __launch_bounds__(256) void ring_kernel(const float *__restrict__ u,float *__restrict__ ring,Rnn r,uint32_t kept) {
    for(uint64_t i=blockIdx.x*256ull+threadIdx.x;i<uint64_t(kept)*r.U;i+=gridDim.x*256ull) {
        const uint32_t t=r.rows-kept+uint32_t(i/r.U),c=uint32_t(i%r.U);
        ring[uint64_t((r.pos+t)%r.columns)*r.U+c]=u[uint64_t(t)*r.U+c];
    }
}
// Scales q and the keys (the first H*(1+R) vectors of D) to unit length. One thread per vector. `once` gives the same bits.
__global__ __launch_bounds__(256) void unit_kernel(float *m,Rnn r,bool once) {
    const uint32_t vectors=r.H*(1+r.R);
    for(uint64_t i=blockIdx.x*256ull+threadIdx.x;i<uint64_t(r.rows)*vectors;i+=gridDim.x*256ull) {
        float *v=m+(i/vectors)*r.U+(i%vectors)*r.D,part[4]={0,0,0,0};
        if(once && r.D==128) { // read once, sixteen bytes at a time: the threads of a block share too little cache for two passes
            float4 *f=reinterpret_cast<float4 *>(v),x[32];
#pragma unroll
            for(int e=0;e<32;e++) x[e]=f[e];
#pragma unroll
            for(int e=0;e<32;e++) {
                part[0]=fmaf(x[e].x,x[e].x,part[0]); part[1]=fmaf(x[e].y,x[e].y,part[1]); part[2]=fmaf(x[e].z,x[e].z,part[2]); part[3]=fmaf(x[e].w,x[e].w,part[3]);
            }
            const float s=1.f/sqrtf(((part[0]+part[1])+(part[2]+part[3]))+1e-6f);
#pragma unroll
            for(int e=0;e<32;e++) f[e]=make_float4(x[e].x*s,x[e].y*s,x[e].z*s,x[e].w*s);
            continue;
        }
        for(uint32_t e=0;e<r.D;e++) part[e&3]=fmaf(v[e],v[e],part[e&3]);
        const float s=1.f/sqrtf(((part[0]+part[1])+(part[2]+part[3]))+1e-6f);
        for(uint32_t e=0;e<r.D;e++) v[e]*=s;
    }
}
// All rows of the batch in order. M stays in registers: a thread holds PART values of
// a row of M, and the D/PART threads of that row add up their parts. o[t][h*V+i] is
// the read-out before the per-head norm.
constexpr uint32_t STATE_THREADS=32,PART=32;
__host__ __device__ inline bool state_fits(uint32_t D) {return D%PART==0 && D/PART<=STATE_THREADS && ((D/PART)&(D/PART-1))==0;}
__global__ __launch_bounds__(STATE_THREADS) void state_kernel(const float *__restrict__ m,const float *__restrict__ gate,const float *__restrict__ alpha,const float *__restrict__ beta,
        const float *__restrict__ a,const float *__restrict__ bias,float *state,float *__restrict__ o,Rnn r,float decay_min) {
    const uint32_t D=r.D,P=D/PART,me=blockIdx.x*STATE_THREADS+threadIdx.x,row=me/P,off=me%P*PART,h=row/r.V,i=row%r.V;
    if(row>=r.H*r.V) return; // whole rows only, so the sums below stay complete
    float M[PART];
    const auto load=[&](const float *from,float (&to)[PART]) {
#pragma unroll
        for(uint32_t e=0;e<PART;e+=4) {
            const float4 v=*reinterpret_cast<const float4 *>(from+off+e);
            to[e]=v.x; to[e+1]=v.y; to[e+2]=v.z; to[e+3]=v.w;
        }
    };
    const auto dot=[&](const float (&k)[PART]) {
        float part[4]={0,0,0,0};
#pragma unroll
        for(uint32_t e=0;e<PART;e++) part[e&3]=fmaf(M[e],k[e],part[e&3]);
        float s=(part[0]+part[1])+(part[2]+part[3]);
        for(uint32_t x=1;x<P;x*=2) s+=__shfl_xor(s,int(x));
        return s;
    };
    const uint64_t size=uint64_t(r.H)*r.V*D,at=uint64_t(row)*D;
    float k[PART];
    load(state+(r.pos%r.slots)*size+at,M);
    for(uint32_t t=0;t<r.rows;t++) {
        const float *mt=m+uint64_t(t)*r.U;
        const float z=alpha[t*r.H+h]+bias[h];
        float g=(z>20.f?z:log1pf(expf(z)))*a[h];
        if(decay_min<0) g=fminf(fmaxf(g,decay_min),0.f);
        const float decay=expf(g);
#pragma unroll
        for(uint32_t e=0;e<PART;e++) M[e]*=decay;
        for(uint32_t s=0;s<r.R;s++) {
            load(mt+r.H*D*(1+s)+h*D,k);
            const float v=mt[r.H*D*(1+r.R)+s*r.H*r.V+row],b=sigmoid(beta[(t*r.R+s)*r.H+h]);
            const float delta=b*(v-dot(k));
#pragma unroll
            for(uint32_t e=0;e<PART;e++) M[e]=fmaf(delta,k[e],M[e]);
        }
        load(mt+h*D,k);
        const float out=dot(k)/sqrtf(float(D))*silu(gate[(uint64_t(t)*r.H+h)*r.V+i]);
        if(off==0) o[(uint64_t(t)*r.H+h)*r.V+i]=out;
        if(r.rows-1-t<=r.keep) { // only states a rollback can still reach
            float *to=state+uint64_t((r.pos+t+1)%r.slots)*size+at+off;
#pragma unroll
            for(uint32_t e=0;e<PART;e+=4) *reinterpret_cast<float4 *>(to+e)=make_float4(M[e],M[e+1],M[e+2],M[e+3]);
        }
    }
}
// The value of another lane in the same four: 0xB1 swaps neighbours, 0x4E the pairs. Like __shfl_xor with 1 and 2,
// which goes through the shared memory unit and takes far longer.
template<int ORDER> __device__ __forceinline__ float quad_swap(float x) {return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),ORDER,0xf,0xf,true));}
// state_kernel for D = 128 and three steps, with the same bits. A block has 32 state rows of one head and reads each key
// once into shared memory, AHEAD rows at a time and while it calculates the rows before.
// Written for moenet, no code taken over. The layout of a block (32 state rows, a wave per vector, keys in shared memory,
// sums over four lanes with DPP) follows gdp_update in libr4d/r4d_gdp.hip of Radiance v2.12.0 (45bdf760b626). Reading rows
// ahead may go back to gdp_scan.cuh of Basalt (62b401a). See THIRD_PARTY_NOTICES.md.
constexpr uint32_t AHEAD=8,AHEAD_THREADS=128,AHEAD_ROWS=32;
__host__ __device__ inline bool ahead_fits(uint32_t D,uint32_t V,uint32_t R) {return D==128 && R==3 && V && V%AHEAD_ROWS==0;}
__global__ __launch_bounds__(AHEAD_THREADS) void state_ahead_kernel(const float *__restrict__ m,const float *__restrict__ gate,const float *__restrict__ alpha,const float *__restrict__ beta,
        const float *__restrict__ a,const float *__restrict__ bias,float *state,float *__restrict__ o,Rnn r,float decay_min) {
    constexpr uint32_t D=128,R=3;
    __shared__ float4 keys[AHEAD][R+1][D/4]; // q first
    __shared__ float value[AHEAD][R+1][AHEAD_ROWS],factor[AHEAD][R+1]; // of q: silu(gate) and the decay
    const uint32_t me=threadIdx.x,wave=me/32,lane=me%32,per=r.V/AHEAD_ROWS;
    const uint32_t h=blockIdx.x/per,first=blockIdx.x%per*AHEAD_ROWS,mine=me/4,row=h*r.V+first+mine,off=me%4*PART;
    float M[PART];
    const auto dot=[&](const float4 *k) {
        float part[4]={0,0,0,0};
#pragma unroll
        for(uint32_t e=0;e<PART;e+=4) {
            const float4 v=k[e/4];
            part[0]=fmaf(M[e],v.x,part[0]); part[1]=fmaf(M[e+1],v.y,part[1]); part[2]=fmaf(M[e+2],v.z,part[2]); part[3]=fmaf(M[e+3],v.w,part[3]);
        }
        float s=(part[0]+part[1])+(part[2]+part[3]);
        s+=quad_swap<0xB1>(s);
        s+=quad_swap<0x4E>(s);
        return s;
    };
    const uint64_t size=uint64_t(r.H)*r.V*D,at=uint64_t(row)*D+off;
    const float *from=state+(r.pos%r.slots)*size+at;
#pragma unroll
    for(uint32_t e=0;e<PART;e+=4) {
        const float4 v=*reinterpret_cast<const float4 *>(from+e);
        M[e]=v.x; M[e+1]=v.y; M[e+2]=v.z; M[e+3]=v.w;
    }
    float k[4*AHEAD],v[AHEAD],f=0;
    // This thread's share of the rows from t0 on: a wave has one of the four vectors.
    const auto read=[&](uint32_t t0) {
#pragma unroll
        for(uint32_t j=0;j<AHEAD;j++) { // no branch, so that all of it is on its way at once; rows past the end are not used
            const uint64_t t=min(t0+j,r.rows-1);
            const float *mt=m+t*r.U;
            const float4 x=reinterpret_cast<const float4 *>(mt+(r.H*wave+h)*D)[lane];
            k[4*j]=x.x; k[4*j+1]=x.y; k[4*j+2]=x.z; k[4*j+3]=x.w;
            v[j]=*(wave?mt+r.H*D*(1+R)+((wave-1)*r.H+h)*r.V+first+lane:gate+(t*r.H+h)*r.V+first+lane);
        }
        const uint64_t t=t0+lane;
        if(lane<AHEAD && t<r.rows) f=wave?beta[(t*R+wave-1)*r.H+h]:alpha[t*r.H+h];
    };
    read(0);
    for(uint32_t t0=0;t0<r.rows;t0+=AHEAD) {
#pragma unroll
        for(uint32_t j=0;j<AHEAD;j++) {keys[j][wave][lane]=make_float4(k[4*j],k[4*j+1],k[4*j+2],k[4*j+3]); value[j][wave][lane]=wave?v[j]:silu(v[j]);}
        if(lane<AHEAD) {
            if(wave) factor[lane][wave]=sigmoid(f);
            else {
                const float z=f+bias[h];
                float g=(z>20.f?z:log1pf(expf(z)))*a[h];
                if(decay_min<0) g=fminf(fmaxf(g,decay_min),0.f);
                factor[lane][0]=expf(g);
            }
        }
        __syncthreads();
        if(t0+AHEAD<r.rows) read(t0+AHEAD);
        for(uint32_t j=0;j<AHEAD && t0+j<r.rows;j++) {
            const uint32_t t=t0+j;
            const float decay=factor[j][0];
#pragma unroll
            for(uint32_t e=0;e<PART;e++) M[e]*=decay;
#pragma unroll
            for(uint32_t s=1;s<=R;s++) {
                float4 key[PART/4]; // once for both uses
#pragma unroll
                for(uint32_t e=0;e<PART/4;e++) key[e]=keys[j][s][off/4+e];
                const float delta=factor[j][s]*(value[j][s][mine]-dot(key));
#pragma unroll
                for(uint32_t e=0;e<PART;e+=4) {
                    const float4 x=key[e/4];
                    M[e]=fmaf(delta,x.x,M[e]); M[e+1]=fmaf(delta,x.y,M[e+1]); M[e+2]=fmaf(delta,x.z,M[e+2]); M[e+3]=fmaf(delta,x.w,M[e+3]);
                }
            }
            const float out=dot(keys[j][0]+off/4)/sqrtf(float(D))*value[j][0][mine];
            if(off==0) o[uint64_t(t)*r.H*r.V+row]=out;
            if(r.rows-1-t<=r.keep) { // only states a rollback can still reach
                float *to=state+uint64_t((r.pos+t+1)%r.slots)*size+at;
#pragma unroll
                for(uint32_t e=0;e<PART;e+=4) *reinterpret_cast<float4 *>(to+e)=make_float4(M[e],M[e+1],M[e+2],M[e+3]);
            }
        }
        __syncthreads();
    }
}
// Per-head rms norm and its codes, if V is a multiple of 32. One thread per head and row.
__global__ __launch_bounds__(256) void head_norm_kernel(float *o,const float *__restrict__ w,int8_t *__restrict__ a,float *__restrict__ d,uint32_t rows,uint32_t H,uint32_t V,float eps) {
    for(uint64_t i=blockIdx.x*256ull+threadIdx.x;i<uint64_t(rows)*H;i+=gridDim.x*256ull) {
        float *v=o+i*V,s=0;
        const float *g=w+(i%H)*V;
        for(uint32_t e=0;e<V;e++) s=fmaf(v[e],v[e],s);
        s=1.f/sqrtf(s/float(V)+eps);
        for(uint32_t e=0;e<V;e++) v[e]=v[e]*s*g[e];
        if(V%32==0) for(uint32_t b=0;b<V/32;b++) {
            float u[32];
#pragma unroll
            for(int j=0;j<32;j++) u[j]=v[b*32+j];
            d[i*(V/32)+b]=codes_of(u,a+i*V+b*32);
        }
    }
}
} // namespace mk
