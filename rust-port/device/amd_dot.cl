// Exact int8 products with packed dot instructions, for AMD GPUs without
// matrix units. A group is 64 lanes, one per output column. Nothing crosses
// lanes, so it runs as one wave64 or as two wave32 with the same bits.
//
// Every lane reads the same activations. They come from addresses that are
// uniform in the group, which the compiler turns into scalar loads. Weights
// are packed in tiles of 64 columns: per K32 block two halves with four words
// for each lane, then the scales. Up to eight rows share one weight read.
#if defined(__gfx906__) || defined(MN_AMD_RDNA_DOT)
#define DOT_ROWS 8u
#define DOT_AHEAD 8u
#define DOT_Q8 544u
#define DOT_MX 272u

static inline __attribute__((always_inline)) int dot_add(int sum, uint a, uint b) {
    return __builtin_amdgcn_sdot4(as_int(a), as_int(b), sum, false);
}

// Four E2M1 codes in the low nibbles as signed bytes in half units. Byte
// permutes look up 0,1,2,3,4,6,8,12 and the negative values. Selector 12
// gives a zero byte and 13 a byte of ones.
static inline __attribute__((always_inline)) uint dot_codes(uint v) {
    uint at = v & 0x07070707u;
    uint plus = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, at);
    uint minus = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, at);
    uint sign = __builtin_amdgcn_perm(0u, 0u, ((v >> 3) & 0x01010101u) | 0x0c0c0c0cu);
    return (sign & minus) | (~sign & plus);
}

typedef struct { uint4 low, high; uint scale; } dot_block;

static inline __attribute__((always_inline)) dot_block dot_load(
    __global const uint *w, uint at, uint mx) {
    uint lane = MN_LANE;
    dot_block v;
    v.low = vload4(lane, w + at);
    if (mx) {
        v.high = (uint4)(0u);
        v.scale = (w[at + 256u + lane / 4u] >> (8u * (lane & 3u))) & 255u;
    } else {
        v.high = vload4(lane, w + at + 256u);
        v.scale = (w[at + 512u + lane / 2u] >> (16u * (lane & 1u))) & 65535u;
    }
    return v;
}

// The products of `many` rows with one tile. q[r] is the first activation
// block of row r. Integer sums are exact. Scales and additions follow the
// order of quant_project, with one rounding per FMA.
static inline __attribute__((always_inline)) void dot_run(
    __global uint *a, __global const uint *w, __private const uint *p, uint tile,
    __private const uint *q, __private const uint *dst, uint count,
    const uint mx, const uint bf, const uint many) {
    uint blocks = p[4] / 32u, words = mx ? DOT_MX : DOT_Q8;
    float acc[DOT_ROWS] = {0.0f};
    // The kernel does not write its inputs. As constant memory they are
    // scalar loads.
    __constant const uint *codes = (__constant const uint *)(ulong)(a + p[2]);
    __constant const uint *scales = (__constant const uint *)(ulong)(a + p[3]);
    for (uint b = 0u; b < blocks; b += DOT_AHEAD) {
        // Weights for all rows first, then one row after the other. This
        // keeps few activations in scalar registers at a time.
        dot_block v[DOT_AHEAD];
#pragma unroll
        for (uint j = 0u; j < DOT_AHEAD; ++j)
            v[j] = dot_load(w, (tile * blocks + b + j) * words, mx);
#pragma unroll
        for (uint j = 0u; mx && j < DOT_AHEAD; ++j) {
            uint4 low = v[j].low;
            v[j].high = (uint4)(dot_codes(low.x >> 4), dot_codes(low.y >> 4),
                                dot_codes(low.z >> 4), dot_codes(low.w >> 4));
            v[j].low = (uint4)(dot_codes(low.x), dot_codes(low.y),
                               dot_codes(low.z), dot_codes(low.w));
        }
        float d[DOT_AHEAD];
#pragma unroll
        for (uint j = 0u; j < DOT_AHEAD; ++j) {
            uint e = v[j].scale;
            d[j] = mx ? as_float(e < 2u ? 2097152u << e : (e - 1u) << 23)
                      : bf ? as_float(e << 16) : mn_widen(e);
        }
#pragma unroll
        for (uint r = 0u; r < many; ++r) {
            uint at = q[r] + b;
            uint8 dx = vload8(0u, scales + at);
#pragma unroll
            for (uint j = 0u; j < DOT_AHEAD; ++j) {
                uint4 low = v[j].low, high = v[j].high;
                // One scalar load of eight words.
                uint8 x = vload8(at + j, codes);
                int sum = dot_add(0, low.x, x.s0);
                sum = dot_add(sum, low.y, x.s1);
                sum = dot_add(sum, low.z, x.s2);
                sum = dot_add(sum, low.w, x.s3);
                sum = dot_add(sum, high.x, x.s4);
                sum = dot_add(sum, high.y, x.s5);
                sum = dot_add(sum, high.z, x.s6);
                sum = dot_add(sum, high.w, x.s7);
                acc[r] = fma(convert_float(sum), d[j] * as_float(dx[j]), acc[r]);
                // Otherwise the compiler loads the inputs of all rows first
                // and runs out of scalar registers.
                if (j % 4u == 3u) __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
#pragma unroll
    for (uint r = 0u; r < many; ++r) {
        if (r < count) {
            float value = p[12] == 0u ? acc[r] : mn_act(acc[r]);
            a[p[1] + dst[r] * p[6] + (tile % (p[5] / 64u)) * 64u + MN_LANE] = as_uint(value);
        }
    }
}

// Rows beyond the last repeat row 0 and are not stored. The branches are
// uniform in the group.
#define DOT_RUN(mx, bf)                                                      \
    if (count > 4u) dot_run(a, w, p, tile, q, dst, count, mx, bf, 8u);       \
    else if (count > 2u) dot_run(a, w, p, tile, q, dst, count, mx, bf, 4u);  \
    else if (count > 1u) dot_run(a, w, p, tile, q, dst, count, mx, bf, 2u);  \
    else dot_run(a, w, p, tile, q, dst, count, mx, bf, 1u);

// Int8 rows, one input row per output row. Groups of the same tile follow
// each other, so that their weights are still in the cache. p[16] is the
// number of row batches.
MN_ENTRY void dot_dense(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint gid = (uint)get_group_id(0);
    uint tile = gid / p[16], first = (gid % p[16]) * DOT_ROWS;
    if (first >= p[13] || tile * 64u >= p[5]) return;
    uint count = min(p[13] - first, DOT_ROWS), q[DOT_ROWS], dst[DOT_ROWS];
#pragma unroll
    for (uint r = 0u; r < DOT_ROWS; ++r) {
        dst[r] = first + (r < count ? r : 0u);
        q[r] = dst[r] * (p[4] / 32u);
    }
    if (p[7] >= 40u) {
        DOT_RUN(0u, 1u)
    } else {
        DOT_RUN(0u, 0u)
    }
}

// MXFP4 experts. A record names an expert and up to eight jobs that use it,
// see group.rs. The groups of one record and tile are never split.
MN_ENTRY void dot_expert(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint gid = (uint)get_group_id(0), tiles = p[5] / 64u;
    uint record = p[14] + (gid / tiles) * 10u;
    uint expert = a[record], count = a[record + 1u];
    if (count == 0u || count > DOT_ROWS || expert < p[10] || expert >= p[11]) return;
    uint tile = (expert - p[10]) * tiles + gid % tiles, q[DOT_ROWS], dst[DOT_ROWS];
#pragma unroll
    for (uint r = 0u; r < DOT_ROWS; ++r) {
        dst[r] = a[record + 2u + (r < count ? r : 0u)];
        q[r] = (p[8] == 1u ? dst[r] / 10u : dst[r]) * (p[4] / 32u);
    }
    DOT_RUN(1u, 0u)
}

// FP32 rows, for the router. 32 lanes keep the partial sums of one column, as
// in float_project, and up to eight rows share one weight read. The weights
// stay in the file's order.
MN_ENTRY void dot_float(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    __local float s[MN_LOCAL_WORDS];
    uint gid = (uint)get_group_id(0), tid = MN_LANE;
    uint col = gid / p[16] * 8u + tid / 32u, first = (gid % p[16]) * DOT_ROWS;
    if (first >= p[13] || col >= p[5]) return;
    uint k = p[4], count = min(p[13] - first, DOT_ROWS);
    float acc[DOT_ROWS] = {0.0f};
    for (uint j = tid & 31u; j < k; j += 32u) {
        float v = as_float(w[col * k + j]);
#pragma unroll
        for (uint r = 0u; r < DOT_ROWS; ++r) {
            uint row = first + (r < count ? r : 0u);
            acc[r] = fma(v, as_float(a[p[0] + row * k + j]), acc[r]);
        }
    }
#pragma unroll
    for (uint r = 0u; r < DOT_ROWS; ++r) {
        float x = mn_sum(acc[r], tid, s);
        if (r < count && (tid & 31u) == 0u) a[p[1] + (first + r) * p[6] + col] = as_uint(x);
    }
}

// Lossless permutation of GGUF rows into the tiles above. One group per tile
// and K32 block. p[1] blocks per row, p[2] first destination block, p[5] the
// source in the arena, which starts at a whole tile.
MN_ENTRY void dot_pack(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint gid = (uint)get_group_id(0), blocks = p[1];
    if (gid >= p[0]) return;
    uint mx = p[3] == 39u, words = mx ? DOT_MX : DOT_Q8, bytes = mx ? 17u : 34u;
    uint codes = mx ? 256u : 512u, tile = gid / blocks, block = gid % blocks;
#define DOT_AT(col) (p[5] * 4u + ((tile * 64u + (col)) * blocks + block) * bytes)
#define DOT_HALF(at) ((w[(at) >> 2] >> (((at) & 3u) * 8u)) & 65535u)
#define DOT_BYTE(at) ((w[(at) >> 2] >> (((at) & 3u) * 8u)) & 255u)
    for (uint j = MN_LANE; j < words; j += 256u) {
        uint value = 0u;
        if (j < codes) {
            uint at = DOT_AT((j % 256u) / 4u) + (mx ? 1u : 2u) + (j / 256u) * 16u + (j % 4u) * 4u;
            uint shift = (at & 3u) * 8u;
            value = w[at >> 2] >> shift;
            if (shift != 0u) value |= w[(at >> 2) + 1u] << (32u - shift);
        } else if (mx) {
            uint col = (j - codes) * 4u;
#pragma unroll
            for (uint i = 0u; i < 4u; ++i) value |= DOT_BYTE(DOT_AT(col + i)) << (8u * i);
        } else {
            // A binary16 scale starts at an even byte.
            uint col = (j - codes) * 2u;
            value = DOT_HALF(DOT_AT(col)) | (DOT_HALF(DOT_AT(col + 1u)) << 16);
        }
        a[(p[2] + gid) * words + j] = value;
    }
#undef DOT_BYTE
#undef DOT_HALF
#undef DOT_AT
}
#endif
