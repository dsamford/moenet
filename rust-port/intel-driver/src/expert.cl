// Intel Xe2. All kernels use SIMD16. XMX additionally requires that
// 16 be the minimum supported size, checked before compilation.
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
#pragma OPENCL FP_CONTRACT OFF
#define SG16 __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16,1,1)))

#if BYTES == 64
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#else
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#if M == 1
#define A short
#define C int
#define AT(v,r) (v)
#elif M == 2
#define A short2
#define C int2
#define AT(v,r) ((v)[r])
#elif M == 4
#define A short4
#define C int4
#define AT(v,r) ((v)[r])
#elif M == 8
#define A short8
#define C int8
#define AT(v,r) ((v)[r])
#else
#error Invalid XMX repeat count
#endif
#if BYTES != 17 && BYTES != 34
#error Unknown block format
#endif

// One group writes sixteen columns for one block. Each column holds
// four packed MXFP4 words or eight signed Q8_0 words, followed by a
// separate scale plane. Adjacent lanes read adjacent words in project.
SG16 __kernel void tile(__global const uchar *raw, __global uchar *bank,
                        uint slot, uint k, uint n) {
    uint lane = get_sub_group_local_id();
    uint t = get_group_id(0);
    uint half_tiles = k * n / (32 * 16);
    uint down = t >= half_tiles;
    uint blocks = (down ? n : k) / 32;
    uint index = t - down * half_tiles;
    uint row = 16 * (index / blocks) + lane;
    uint at = down * half_tiles * 16 + row * blocks + index % blocks;
    __global const uchar *src = raw + at * BYTES;
    __global uchar *dst = bank + ((size_t)slot * 2 * half_tiles + t) * 16 * BYTES;
    const uint scales = BYTES / 17;
    for (uint i = 0; i < 4 * scales; ++i)
        vstore4(vload4(i, src + scales), 16 * i + lane, dst);
    for (uint i = 0; i < scales; ++i)
        dst[16 * (BYTES - scales) + lane * scales + i] = src[i];
}

// One subgroup quantizes a block. Each lane contributes two adjacent
// signed bytes of a row of A. All participating lanes take every reduction.
SG16 __kernel void pack(__global const float *x, __global short *codes,
                        __global float *steps) {
    uint lane = get_sub_group_local_id();
    uint block = get_group_id(0);
    uint i = block * 16 + lane;
    float2 pair = vload2(i,x);
    float d = sub_group_reduce_max(fmax(fabs(pair.x),fabs(pair.y))) / 127.0f;
    if (d < 0x1p-126f) d = 0.0f;
    float inv = d == 0.0f ? 0.0f : 1.0f / d;
    codes[i] = as_short(convert_char2_rte(pair * inv));
    if (lane == 0) steps[block] = d;
}
#endif

// Map binary16 bits into binary32, including signed zero and subnormals.
inline float widen_half(uint h) {
    uint m = h & 32767u;
    uint bits = m < 1024u ? as_uint((float)m * 0x1p-24f) :
                m >= 31744u ? 0x7f800000u | ((m & 1023u) << 13) :
                (m << 13) + (112u << 23);
    return as_float(((h & 32768u) << 16) | bits);
}

#if BYTES == 17
// Each of four uints contains four nibbles in separate bytes. The sign
// mask chooses positive or two's-complement codes for signed DPAS.
inline int4 widen(uint4 digit) {
    uint4 lo = digit & 0x03030303u;
    uint4 large = ((digit >> 2) & 0x01010101u) * 255u;
    uint4 neg = ((digit >> 3) & 0x01010101u) * 255u;
    uint4 mag = lo + (large & (lo + 0x04040404u + ((lo & (lo >> 1) & 0x01010101u) << 1)));
    uint4 minus = (0x80808080u - mag) ^ 0x80808080u;
    return as_int4((mag & ~neg) | (minus & neg));
}
#endif

inline float activate(float sum) {
    float x = fmax(sum,0.0f) * 0.0625f;
    float z;
    if (x < 0.6f) {
        float b = x*x;
        float p = fma(b, as_float(0x3c80f082u), as_float(0xbd563caeu));
        p = fma(p,b,as_float(0x3e085941u));
        p = fma(p,b,as_float(0xbeaaa9edu));
        z = fma(p*b,x,x);
    } else if (x >= as_float(0x41102cb4u)) {
        z = 1.0f;
    } else {
        // Intel exp2 and reciprocal can differ from NVIDIA approximate ops.
        float e = exp2(x * as_float(0x4038aa3bu));
        z = fma(1.0f / (e + 1.0f), -2.0f, 1.0f);
    }
    z *= 16.0f;
    return z*z;
}

#if BYTES == 64
// One SIMD16 subgroup per output. Work item l carries CUDA lanes l
// and l+16 in independent FP32 chains, each striding by 32 columns.
// Only the final XOR stage connects the two halves of the warp.
SG16 __kernel void project_f16(__global const ushort *bank, __global const uint *records,
                               __global const float *x, __global float *out,
                               volatile __global uint *bad, uint k, uint n,
                               uint fan, uint up, uint first) {
    const uint lane = get_sub_group_local_id();
    const uint feature = get_group_id(0);
    __global const uint *rec = records + 10 * (first + get_group_id(1));
    const size_t row = (size_t)(2u * rec[0] + (1u-up)) * n + feature;
    __global const ushort *w = bank + row * k;
    uint src[M];
    float2 acc[M];
    for (uint r = 0; r < M; ++r) {
        uint slot = rec[r+2];
        src[r] = (up ? slot / fan : slot) * k;
        acc[r] = (float2)(0.0f);
    }
    for (uint c = lane; c < k; c += 32) {
        float2 weight = (float2)(widen_half(w[c]), widen_half(w[c+16]));
        for (uint r = 0; r < M; ++r) {
            uint at = src[r] + c;
            float2 value = (float2)(x[at], x[at+16]);
            acc[r] = fma(weight, value, acc[r]);
        }
    }
    for (uint r = 0; r < M; ++r) {
        float lo = acc[r].x, hi = acc[r].y;
        for (uint mask = 1; mask < 16; mask <<= 1) {
            lo += intel_sub_group_shuffle_xor(lo, mask);
            hi += intel_sub_group_shuffle_xor(hi, mask);
        }
        // CUDA's offset-16 source for lane 0 is the high half in this lane.
        if (lane == 0 && r < rec[1]) {
            float value = lo + hi;
            if (!isfinite(value)) {
                atomic_or(bad,1u);
                value = 0.0f;
            }
            uint offset = up ? 0 : 16;
            out[offset + rec[r+2]*n + feature] = up ? activate(value) : value;
        }
    }
}
#else
// Each subgroup computes an M x 16 output tile. Every 32-column block
// starts a fresh integer accumulator, then gets its own binary32 scale.
// All lanes participate in DPAS even when a final group is partly padded.
SG16 __kernel void project(__global const uchar *bank, __global const uint *records,
                           __global const short *codes, __global const float *steps,
                           __global float *out, volatile __global uint *bad,
                           uint k, uint n, uint fan, uint up, uint first) {
    const uint lane = get_sub_group_local_id();
    const uint t = get_group_id(0);
    const uint blocks = k / 32;
    __global const uint *rec = records + 10 * (first + get_group_id(1));
    size_t row = (size_t)(2u * rec[0] + (1u-up)) * n + t * 16;
    __global const uchar *w = bank + row * blocks * BYTES;
    float sum[M];
    uint src[M];
    for (uint r = 0; r < M; ++r) {
        uint slot = rec[r+2];
        src[r] = (up ? slot / fan : slot) * blocks;
        sum[r] = 0.0f;
    }
    for (uint j = 0; j < blocks; ++j, w += 16*BYTES) {
        __global const uint *p = (__global const uint *)w;
        int8 b;
        float scale;
#if BYTES == 17
        uint4 raw = (uint4)(p[lane],p[16+lane],p[32+lane],p[48+lane]);
        b.lo = widen(raw & 0x0f0f0f0fu);
        b.hi = widen(raw >> 4);
        uint e = w[256 + lane];
        scale = as_float(e < 2u ? 0x00200000u << e : (e - 1u) << 23);
#else
        for (uint i = 0; i < 8; ++i) b[i] = as_int(p[16*i + lane]);
        scale = widen_half((uint)w[512+2*lane] | ((uint)w[513+2*lane] << 8));
#endif
        A a;
        for (uint r = 0; r < M; ++r)
            AT(a,r) = codes[(src[r]+j)*16+lane];
        C dots = intel_sub_group_i8_i8_matrix_mad_k32(a,b,(C)(0));
        for (uint r = 0; r < M; ++r)
            sum[r] = fma(convert_float(AT(dots,r)), scale * steps[src[r]+j], sum[r]);
    }
    for (uint r = 0; r < rec[1]; ++r) {
        float v = sum[r];
        if (!isfinite(v)) {
            atomic_or(bad,1u);
            v = 0.0f;
        }
        uint offset = up ? 0 : 16;
        out[offset + rec[r+2]*n + t*16 + lane] = up ? activate(v) : v;
    }
}
#endif
