// Test only, see ../../check-stand-in.sh: a HIP runtime that runs every kernel on the CPU, before a changed kernel ever
// runs on a card. Every device and pinned buffer lies next to an unreadable page, so an access outside of it ends the
// program. On a card the same access is a page fault, and a card that hangs can stop all the others.
// Each lane of a block is a fiber. A barrier or a step across a wave ends the program unless all lanes reach it.
// New buffers are filled with 0x7f bytes, so entries that nobody wrote turn into huge numbers.
// Not covered: the compiler's GPU code, the order of queues and cards (every call finishes at once), and accesses that
// stay inside another valid buffer.
// SPDX-License-Identifier: MIT
#pragma once
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static thread_local

struct dim3 {uint32_t x,y,z; constexpr dim3(uint32_t a=1,uint32_t b=1,uint32_t c=1):x(a),y(b),z(c) {}};
struct uint2 {uint32_t x,y;};
struct alignas(16) uint4 {uint32_t x,y,z,w;};
struct alignas(16) float4 {float x,y,z,w;};
inline uint4 make_uint4(uint32_t x,uint32_t y,uint32_t z,uint32_t w) {return {x,y,z,w};}
inline float4 make_float4(float x,float y,float z,float w) {return {x,y,z,w};}
using std::min; using std::max;

namespace stand_in {
[[noreturn]] inline void stop(const char *why) {std::fprintf(stderr,"stand-in: %s\n",why); std::fflush(nullptr); std::abort();}

// ---- buffers
struct Buffers {std::mutex lock; std::map<void *,std::pair<void *,size_t>> all;};
inline Buffers &buffers() {static Buffers b; return b;}
// STAND_IN_SIDE=start puts the buffer right behind an unreadable page, otherwise it ends at one.
inline void *get(size_t size) {
    static const bool start=[]{const char *s=std::getenv("STAND_IN_SIDE"); return s && !std::strcmp(s,"start");}();
    const size_t P=4096,body=(size+15)/16*16,pages=(body+P-1)/P*P,whole=pages+2*P;
    char *p=static_cast<char *>(mmap(nullptr,whole,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0));
    if(p==MAP_FAILED || mprotect(p+P,pages,PROT_READ|PROT_WRITE)) return nullptr;
    void *at=start?p+P:p+P+pages-body;
    std::memset(at,0x7f,body);
    std::lock_guard<std::mutex> l(buffers().lock);
    buffers().all[at]={p,whole};
    return at;
}
inline void drop(void *at) {
    std::lock_guard<std::mutex> l(buffers().lock);
    const auto i=buffers().all.find(at);
    if(i==buffers().all.end()) stop("a buffer was freed that does not exist");
    munmap(i->second.first,i->second.second);
    buffers().all.erase(i);
}

// ---- lanes
constexpr uint32_t WAVE=32,LANES=1024,STACK=256<<10;
extern "C" void stand_in_switch(void **from,void *to);
__asm__(".text\n.weak stand_in_switch\n.type stand_in_switch,@function\nstand_in_switch:\n"
    "push %rbp\npush %rbx\npush %r12\npush %r13\npush %r14\npush %r15\n"
    "mov %rsp,(%rdi)\nmov %rsi,%rsp\n"
    "pop %r15\npop %r14\npop %r13\npop %r12\npop %rbx\npop %rbp\nret\n.size stand_in_switch,.-stand_in_switch\n");
enum State {READY,BARRIER,ACROSS,ENDED};
struct Said {const void *where; uint32_t v[4]; int from;};
struct Block { // one per host thread
    void *home=nullptr,*at[LANES];
    State state[LANES];
    Said said[LANES],heard[LANES];
    uint32_t lane=0,lanes=0;
    void (*body)(void *)=nullptr;
    void *what=nullptr;
    char *stacks=static_cast<char *>(mmap(nullptr,size_t(LANES)*STACK,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0));
    Block() {for(size_t i=0;i<LANES;i++) mprotect(stacks+i*STACK,4096,PROT_NONE);} // too deep a stack ends the program
    ~Block() {munmap(stacks,size_t(LANES)*STACK);}
};
inline Block &block() {static thread_local Block b; return b;}
}
inline thread_local dim3 threadIdx,blockIdx,gridDim,blockDim;
constexpr uint32_t warpSize=stand_in::WAVE;

namespace stand_in {
__attribute__((noinline)) inline void leave(State s) {
    Block &b=block();
    const uint32_t me=b.lane;
    b.state[me]=s;
    stand_in_switch(&b.at[me],b.home);
    threadIdx=dim3(me,0,0);
}
inline void enter() {
    Block &b=block();
    b.body(b.what);
    leave(ENDED);
    stop("a lane went on after its end");
}
inline void run_block(Block &b,uint32_t lanes) {
    b.lanes=lanes;
    for(uint32_t i=0;i<lanes;i++) {
        void **top=reinterpret_cast<void **>(b.stacks+size_t(i+1)*STACK-64);
        *--top=nullptr;
        *--top=reinterpret_cast<void *>(&enter);
        for(int r=0;r<6;r++) *--top=nullptr;
        b.at[i]=top;
        b.state[i]=READY;
    }
    for(;;) {
        for(uint32_t i=0;i<lanes;i++) if(b.state[i]==READY) {
            b.lane=i;
            threadIdx=dim3(i,0,0);
            stand_in_switch(&b.home,b.at[i]);
        }
        bool again=false;
        for(uint32_t w=0;w<lanes;w+=WAVE) {
            uint32_t n=0;
            for(uint32_t i=w;i<w+WAVE && i<lanes;i++) n+=b.state[i]==ACROSS;
            if(!n) continue;
            if(n!=WAVE) stop("not every lane reached a step across the wave");
            for(uint32_t i=w;i<w+WAVE;i++) {
                if(b.said[i].where!=b.said[w].where) stop("the lanes of a wave are at different steps");
                b.heard[i]=b.said[i];
                b.state[i]=READY;
            }
            again=true;
        }
        if(again) continue;
        uint32_t ended=0;
        for(uint32_t i=0;i<lanes;i++) ended+=b.state[i]==ENDED;
        if(ended==lanes) return;
        if(ended) stop("not every lane reached a barrier");
        for(uint32_t i=0;i<lanes;i++) b.state[i]=READY;
    }
}
// What the lanes of my wave passed to the same step
inline const Said *across(const void *where,const uint32_t (&v)[4],int from=0) {
    Block &b=block();
    const uint32_t me=b.lane;
    b.said[me]={where,{v[0],v[1],v[2],v[3]},from};
    leave(ACROSS);
    return b.heard+me/WAVE*WAVE;
}
inline uint32_t bits_of(float x) {uint32_t u; std::memcpy(&u,&x,4); return u;}
inline float float_of(uint32_t u) {float x; std::memcpy(&x,&u,4); return x;}
inline float shuffle(const void *where,float x,int mask) {
    const uint32_t me=block().lane%WAVE;
    return float_of(across(where,{bits_of(x),0,0,0})[me^uint32_t(mask)].v[0]);
}
struct Pool {
    std::mutex one,lock;
    std::condition_variable begin,done;
    const std::function<void()> *work=nullptr;
    uint64_t turn=0;
    uint32_t busy=0,size;
    explicit Pool(uint32_t n):size(n) {
        for(uint32_t i=0;i<n;i++) std::thread([this] {
            for(uint64_t seen=0;;) {
                std::unique_lock<std::mutex> l(lock);
                begin.wait(l,[&]{return turn!=seen;});
                seen=turn;
                const auto *f=work;
                l.unlock();
                (*f)();
                l.lock();
                if(!--busy) done.notify_one();
            }
        }).detach();
    }
    void run(const std::function<void()> &f) {
        std::lock_guard<std::mutex> only(one);
        {std::lock_guard<std::mutex> l(lock); work=&f; busy=size; turn++;}
        begin.notify_all();
        f();
        std::unique_lock<std::mutex> l(lock);
        done.wait(l,[&]{return !busy;});
    }
};
template<class F> void launch(dim3 grid,dim3 lanes,F f) {
    if(!grid.x || !grid.y || !grid.z) stop("a launch without blocks");
    if(lanes.x>LANES || lanes.y!=1 || lanes.z!=1) stop("a launch with too many lanes");
    static const uint32_t workers=[]{const char *s=std::getenv("STAND_IN_THREADS"); return s?uint32_t(std::atoi(s)):std::max(1u,std::thread::hardware_concurrency());}();
    const uint64_t total=uint64_t(grid.x)*grid.y*grid.z;
    std::atomic<uint64_t> next{0};
    const std::function<void()> work=[&] {
        Block &b=block();
        b.body=[](void *p) {(*static_cast<F *>(p))();};
        b.what=&f;
        gridDim=grid; blockDim=lanes;
        for(uint64_t i;(i=next++)<total;) {
            blockIdx=dim3(uint32_t(i%grid.x),uint32_t(i/grid.x%grid.y),uint32_t(i/grid.x/grid.y));
            run_block(b,lanes.x);
        }
    };
    if(total*lanes.x<=1024) {work(); return;}
    static Pool *pool=new Pool(workers-1); // its threads end with the program
    pool->run(work);
}
}
#define __syncthreads() stand_in::leave(stand_in::BARRIER)
#define __shfl_xor(x,mask) stand_in::shuffle(__func__,x,mask)

inline float __uint_as_float(uint32_t u) {return stand_in::float_of(u);}
inline uint32_t __float_as_uint(float x) {return stand_in::bits_of(x);}
inline float __int_as_float(int32_t i) {return stand_in::float_of(uint32_t(i));}
inline int32_t __float_as_int(float x) {return int32_t(stand_in::bits_of(x));}
inline int __popc(uint32_t x) {return __builtin_popcount(x);}
template<class T> T atomicOr(T *p,T v) {return __atomic_fetch_or(p,v,__ATOMIC_RELAXED);}
template<class T> T atomicAdd(T *p,T v) {return __atomic_fetch_add(p,v,__ATOMIC_RELAXED);}

// ---- instructions of gfx1201
#define __gfx1201__ 1
#define __builtin_amdgcn_sudot4(sa,a,sb,b,c,clamp) stand_in::dot4(a,b,c)
#define __builtin_amdgcn_perm(a,b,s) stand_in::perm(a,b,s)
#define __builtin_amdgcn_readfirstlane(x) (x)
#define __builtin_amdgcn_mov_dpp(x,order,rows,banks,bound) stand_in::quad(x,order)
#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(sa,a,sb,b,c,clamp) stand_in::wmma(a,b,c)
namespace stand_in {
inline int32_t dot4(int32_t a,int32_t b,int32_t c) {
    for(int i=0;i<4;i++) c+=int32_t(int8_t(uint32_t(a)>>(8*i)))*int32_t(int8_t(uint32_t(b)>>(8*i)));
    return c;
}
// DPP with a quad order: two bits per lane name the lane of the same four that the value comes from.
inline int32_t quad(int32_t x,uint32_t order) {
    if(order>255) stop("not a quad order");
    const uint32_t me=block().lane%WAVE;
    return int32_t(across("quad",{uint32_t(x),order,0,0})[me/4*4+(order>>(2*(me%4))&3)].v[0]);
}
// V_PERM_B32 for selectors 0 to 7: 0 to 3 pick a byte of b, 4 to 7 one of a.
inline uint32_t perm(uint32_t a,uint32_t b,uint32_t s) {
    const uint64_t both=uint64_t(a)<<32|b;
    uint32_t r=0;
    for(int i=0;i<4;i++) {
        const uint32_t k=s>>(8*i)&255;
        if(k>7) stop("unknown selector");
        r|=uint32_t(both>>(8*k)&255)<<(8*i);
    }
    return r;
}
// Lane c+16h holds bytes 8h to 8h+7 of row c of a and of column c of b, and gets results 8h to 8h+7 of column c.
template<class I2,class I8> I8 wmma(I2 a,I2 b,I8 c) {
    const uint32_t me=block().lane%WAVE,col=me%16,h=me/16;
    const Said *all=across("wmma",{uint32_t(a[0]),uint32_t(a[1]),uint32_t(b[0]),uint32_t(b[1])});
    for(uint32_t j=0;j<8;j++) for(uint32_t k=0;k<2;k++) {
        const Said &w=all[h*8+j+16*k],&x=all[col+16*k];
        c[j]=dot4(int32_t(w.v[1]),int32_t(x.v[3]),dot4(int32_t(w.v[0]),int32_t(x.v[2]),c[j]));
    }
    return c;
}
}

// ---- the runtime: every call has finished when it returns
enum hipError_t {hipSuccess=0,hipErrorOutOfMemory=2,hipErrorInvalidDevice=101,hipErrorNotReady=600};
enum hipMemcpyKind {hipMemcpyHostToDevice=1,hipMemcpyDeviceToHost=2};
struct StandInQueue {int device;};
struct StandInEvent {bool set=false;};
typedef StandInQueue *hipStream_t;
typedef StandInEvent *hipEvent_t;
constexpr unsigned hipHostMallocDefault=0,hipHostMallocMapped=2,hipHostMallocCoherent=0x40000000;
constexpr unsigned hipEventDisableTiming=2,hipEventReleaseToSystem=0x40000000,hipStreamNonBlocking=1;
struct hipDeviceProp_t {
    char name[256]="CPU stand-in",gcnArchName[256]="gfx1201";
    size_t totalGlobalMem=32ull<<30;
    int multiProcessorCount=64,pciDomainID=0,pciBusID=0,pciDeviceID=0,integrated=0;
};
inline thread_local int stand_in_device=0;
constexpr int stand_in_devices=2;
#define SI_API inline hipError_t
SI_API hipGetDeviceCount(int *n) {*n=stand_in_devices; return hipSuccess;}
SI_API hipSetDevice(int i) {if(i<0 || i>=stand_in_devices) return hipErrorInvalidDevice; stand_in_device=i; return hipSuccess;}
SI_API hipGetDevice(int *i) {*i=stand_in_device; return hipSuccess;}
SI_API hipGetDeviceProperties(hipDeviceProp_t *p,int i) {*p={}; p->pciBusID=i+1; return hipSuccess;}
SI_API hipDeviceGetPCIBusId(char *s,int n,int i) {std::snprintf(s,size_t(n),"0000:%02x:00.0",i+1); return hipSuccess;}
SI_API hipRuntimeGetVersion(int *v) {*v=0; return hipSuccess;}
SI_API hipGetLastError() {return hipSuccess;}
inline const char *hipGetErrorString(hipError_t e) {return e==hipErrorOutOfMemory?"out of memory":"error";}
SI_API hipMalloc(void **p,size_t n) {*p=stand_in::get(n); return *p?hipSuccess:hipErrorOutOfMemory;}
SI_API hipFree(void *p) {stand_in::drop(p); return hipSuccess;}
SI_API hipHostMalloc(void **p,size_t n,unsigned) {return hipMalloc(p,n);}
SI_API hipHostFree(void *p) {return hipFree(p);}
SI_API hipMemGetInfo(size_t *free,size_t *total) {*total=32ull<<30; *free=30ull<<30; return hipSuccess;}
SI_API hipMemcpy(void *to,const void *from,size_t n,hipMemcpyKind) {std::memcpy(to,from,n); return hipSuccess;}
SI_API hipMemcpyAsync(void *to,const void *from,size_t n,hipMemcpyKind,hipStream_t) {std::memcpy(to,from,n); return hipSuccess;}
SI_API hipMemsetAsync(void *p,int v,size_t n,hipStream_t) {std::memset(p,v,n); return hipSuccess;}
SI_API hipStreamCreateWithFlags(hipStream_t *q,unsigned) {*q=new StandInQueue{stand_in_device}; return hipSuccess;}
SI_API hipStreamCreate(hipStream_t *q) {return hipStreamCreateWithFlags(q,0);}
SI_API hipStreamDestroy(hipStream_t q) {delete q; return hipSuccess;}
SI_API hipStreamSynchronize(hipStream_t) {return hipSuccess;}
SI_API hipStreamWaitEvent(hipStream_t,hipEvent_t e,unsigned) {if(!e->set) stand_in::stop("a queue waits for an event that was never recorded"); return hipSuccess;}
SI_API hipEventCreateWithFlags(hipEvent_t *e,unsigned) {*e=new StandInEvent; return hipSuccess;}
SI_API hipEventCreate(hipEvent_t *e) {return hipEventCreateWithFlags(e,0);}
SI_API hipEventDestroy(hipEvent_t e) {delete e; return hipSuccess;}
SI_API hipEventRecord(hipEvent_t e,hipStream_t) {e->set=true; return hipSuccess;}
SI_API hipEventQuery(hipEvent_t) {return hipSuccess;}
SI_API hipEventElapsedTime(float *ms,hipEvent_t,hipEvent_t) {*ms=1; return hipSuccess;}
#define hipLaunchKernelGGL(kernel,grid,lanes,shared,stream,...) stand_in::launch(grid,lanes,[=]{kernel(__VA_ARGS__);})
