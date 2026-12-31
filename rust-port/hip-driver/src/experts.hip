// Device-only HIP. The corresponding by-value argument layout is checked in hip.rs.
#include <hip/hip_runtime.h>
#if !defined(__gfx1201__) && !defined(__gfx950__)
#error "Only gfx1201 and gfx950 are admitted"
#endif

using u8 = unsigned char;
using u16 = unsigned short;
using u32 = unsigned;
using u64 = unsigned long long;
struct Group { u32 expert, count, slots[16]; };
struct Plan {
    const u8 *weights;
    const float *input;
    u32 *codes;
    float *scales;
    float *output;
    const Group *groups;
    u32 k, n, used, format, down, count;
};
static_assert(sizeof(Plan) == 72 && sizeof(Group) == 72);
constexpr u32 MX = 17;
constexpr u32 Q8 = 34;

extern "C" __global__ void identify(Plan p) {
    if (threadIdx.x == 0) {
        auto *result = reinterpret_cast<u32 *>(p.output);
#ifdef __gfx1201__
        result[0] = 1201;
#else
        result[0] = 950;
#endif
        result[1] = warpSize;
    }
}

// [expert][up,down][output tile][K-block]. Each tile holds two 8-code
// halves per output followed by 16 scales. MX nibbles keep the original
// 16-column separation. Input stays on the device until retile completes.
extern "C" __global__ void retile(Plan p) {
    u32 id = blockIdx.x * 256 + threadIdx.x;
    const u32 blocks = p.k / 32;
    if (id >= blocks * p.n) return;
    const u32 row = id / blocks, lane = row % 16;
    const u32 tile = (row / 16) * blocks + id % blocks;
    const u8 *src = p.weights + u64(id) * p.format;
    u8 *dst = reinterpret_cast<u8 *>(p.output) +
        (u64(p.count) * blocks * p.n + tile * 16) * p.format;
    if (p.format == MX) {
        dst[256 + lane] = src[0] < 2 ? 0 : src[0] - 1;
#pragma unroll
        for (u32 j = 0; j < 16; ++j) {
            const u8 x = src[1+j];
            dst[(lane + (j / 8) * 16) * 8 + j % 8] =
                ((x & 15) == 8 ? 0 : x & 15) | ((x & 240) == 128 ? 0 : x & 240);
        }
    } else {
        dst[512 + lane*2] = src[0];
        dst[513 + lane*2] = src[1];
#pragma unroll
        for (u32 j = 0; j < 32; ++j)
            dst[(lane + (j / 8 % 2) * 16) * 16 + j / 16 * 8 + j % 8] = src[2+j];
    }
}

__device__ __forceinline__ float activate(float v) {
    const float c = fmaxf(0.f, 16.f * tanhf(v * 0.0625f));
    return c*c;
}

// Do the same two correctly rounded divisions for latent and hidden inputs.
// One thread owns a 32-column activation block in both wave modes.
extern "C" __global__ void pack(Plan p) {
    const u32 b = blockIdx.x * 256 + threadIdx.x;
    if (b >= p.count * p.k / 32) return;
    float v[32], peak = 0.f;
#pragma unroll
    for (u32 i = 0; i < 32; ++i) {
        const float x = p.input[b*32+i];
        v[i] = p.down ? activate(x) : x;
        peak = fmaxf(peak, fabsf(v[i]));
    }
    float scale = peak / 127.f;
    if (scale < 0x1p-126f) scale = 0.f;
    p.scales[b] = scale;
    const float r = scale == 0.f ? 0.f : 1.f / scale;
#pragma unroll
    for (u32 j = 0; j < 8; ++j) {
        u32 word = 0;
#pragma unroll
        for (u32 i = 0; i < 4; ++i)
            word |= (u32(int(rintf(v[j*4+i] * r))) & 255u) << (i*8);
        p.codes[b*8+j] = word;
    }
}

__device__ __forceinline__ u32 widen(u32 x) {
    // Negative zero has been canonicalized, so negation cannot carry
    // between adjacent signed bytes.
    const u32 signs = (x >> 3) & 0x01010101u;
    const u32 values = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, x & 0x07070707u);
    return (values ^ (signs * 255u)) + signs;
}

__device__ __forceinline__ u32 source(Plan p, u32 slot) {
    return p.down ? slot : slot / p.used;
}
__device__ __forceinline__ u64 start(Plan p, Group const& g) {
    return (u64(g.expert) * 2 + p.down) * p.k * p.n;
}
__device__ __forceinline__ float half_value(u16 bits) {
    return float(__builtin_bit_cast(_Float16, bits));
}
template<u32 F> __device__ __forceinline__ float factor(const u8 *tile, u32 out) {
    if constexpr (F == MX) return __uint_as_float(u32(tile[256+out]) << 23);
    else return half_value(reinterpret_cast<const u16 *>(tile+512)[out]);
}
template<u32 F> __device__ __forceinline__ const u8 *unit(Plan p, Group const& g, u32 b) {
    return p.weights + (start(p,g)/32 + (blockIdx.x * (p.k / 32) + b)*16) * F;
}

// Four int32 words make one 8-column lane of each 16-column sub-block.
// The halves (0 and 1) are also the two halves of the WMMA wave.
template<u32 F> __device__ __forceinline__ void fragment(const u8 *tile, u32 lane, u32 *out) {
    const auto *q = reinterpret_cast<const u32 *>(tile);
    if constexpr (F == MX) {
        q += 2 * lane;
        out[0] = widen(q[0]);
        out[1] = widen(q[1]);
        out[2] = widen(q[0] >> 4);
        out[3] = widen(q[1] >> 4);
    } else {
#pragma unroll
        for (u32 j = 0; j < 4; ++j) out[j] = q[4*lane+j];
    }
}

template<int Shares>
__device__ __forceinline__ void reduce(Plan p, Group const& g, float (&part)[Shares][16][16]) {
    __syncthreads();
    const u32 i = threadIdx.x / 16, out = threadIdx.x % 16;
    if (i < g.count) {
        float sum = 0;
#pragma unroll
        for (int t = 0; t < Shares; ++t) sum += part[t][i][out];
        p.output[g.slots[i]*p.n + blockIdx.x*16 + out] = sum;
    }
}

// One CTA per (expert, 16 outputs). The 16 K shares are independent of
// wave size. In particular, gfx950 executes full hardware wave64.
template<u32 F> __device__ __forceinline__ void dot(Plan p) {
    __shared__ float part[16][16][16];
    auto const& g = p.groups[blockIdx.y];
    const u32 c = threadIdx.x % 16, share = threadIdx.x / 16;
    float acc[16] = {};
    for (u32 b = share; b < p.k / 32; b += 16) {
        const u8 *tile = unit<F>(p,g,b);
        u32 w[8];
        fragment<F>(tile, c, w);
        fragment<F>(tile, c+16, w+4);
        float s = factor<F>(tile, c);
        for (u32 i = 0; i < g.count; ++i) {
            const u32 a = source(p,g.slots[i]) * (p.k/32) + b;
            int sum = 0;
#pragma unroll
            for (u32 j = 0; j < 8; ++j) {
                const u32 q = p.codes[8*a + (j%4)/2*4 + (j/4)*2 + j%2];
#ifdef __gfx1201__
                sum = __builtin_amdgcn_sudot4(true, int(w[j]), true, int(q), sum, false);
#else
                sum = __builtin_amdgcn_sdot4(int(w[j]), int(q), sum, false);
#endif
            }
            acc[i] = fmaf(float(sum), s * p.scales[a], acc[i]);
        }
    }
    for (u32 i = 0; i < g.count; ++i) part[share][i][c] = acc[i];
    reduce(p,g,part);
}
extern "C" __global__ void dot_mx(Plan p) { dot<MX>(p); }
extern "C" __global__ void dot_q8(Plan p) { dot<Q8>(p); }

#if defined(__gfx1201__)
using Pair = int __attribute__((ext_vector_type(2)));
using Fragment = int __attribute__((ext_vector_type(8)));
template<u32 F> __device__ __forceinline__ void matrix(Plan p) {
    __shared__ float part[8][16][16];
    auto const& g = p.groups[blockIdx.y];
    const u32 wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const u32 row = lane % 16, side = lane / 16;
    // Every lane participates. Inactive columns use a valid source and
    // are discarded at the ordered reduction.
    const u32 src = source(p,g.slots[row < g.count ? row : 0]);
    float accum[8] = {};
    for (u32 b = wave; b < p.k / 32; b += 8) {
        const u8 *tile = unit<F>(p,g,b);
        u32 w[4];
        fragment<F>(tile, lane, w);
        const u32 a = src * (p.k/32) + b;
        const auto *q = p.codes + 8*a + side*2;
        Fragment v = {};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Pair x = {int(w[2*i]), int(w[2*i+1])};
            const Pair y = {int(q[4*i]), int(q[4*i+1])};
            v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true,x,true,y,v,false);
        }
#pragma unroll
        for (u32 j = 0; j < 8; ++j) {
            const float s = factor<F>(tile, side*8+j) * p.scales[a];
            accum[j] = fmaf(float(v[j]), s, accum[j]);
        }
    }
#pragma unroll
    for (u32 j = 0; j < 8; ++j) part[wave][row][side*8+j] = accum[j];
    reduce(p,g,part);
}
extern "C" __global__ void matrix_mx(Plan p) { matrix<MX>(p); }
extern "C" __global__ void matrix_q8(Plan p) { matrix<Q8>(p); }
#endif

// FP16 weights, FP32 inputs and accumulation. Four FMA lanes per eighth
// of K and an ordered reduction follow the HIP floating-point profile.
extern "C" __global__ void floating(Plan p) {
    __shared__ float part[8][16][16];
    auto const& g = p.groups[blockIdx.y];
    const u32 c = threadIdx.x % 16, out = blockIdx.x * 16 + c;
    const auto *w = reinterpret_cast<const u16 *>(p.weights) + start(p,g) + out*p.k;
    const u32 share = threadIdx.x / 16;
    if (share < 8) {
        for (u32 i = 0; i < g.count; ++i) {
            const float *x = p.input + source(p,g.slots[i]) * p.k;
            float a[4] = {};
            for (u32 j = share * (p.k/8); j < (share+1)*(p.k/8); j += 4) {
#pragma unroll
                for (u32 t = 0; t < 4; ++t)
                    a[t] = fmaf(half_value(w[j+t]), x[j+t], a[t]);
            }
            part[share][i][c] = (a[0]+a[1]) + (a[2]+a[3]);
        }
    }
    reduce(p,g,part);
}

extern "C" __global__ void activation(Plan p) {
    const u32 i = blockIdx.x * 256 + threadIdx.x;
    if (i < p.k*p.count) p.output[i] = activate(p.output[i]);
}
