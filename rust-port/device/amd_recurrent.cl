#if defined(__gfx1201__)
// R9700 ordered FP32 recurrent scan. Use the rnn_update parameter record
// and dispatch 4 groups of 256 threads per head, after rnn_prepare at every
// tile width. Each logical wave owns two adjacent value channels. They share
// the query and keys but have independent dot products and state rows.
//
// This is a two-row matrix-vector product followed by a rank-one update.
// Three updates are serial. WMMA would change operand precision and the
// reduction tree. Keep each lane's four FP32 FMAs and five XOR additions.
static inline float2 amd_rnn_sum(float2 x, uint tid) {
    // Quad permutations exchange lanes 1 and 2 bits away. Rotate the
    // 16-lane row by 8 for XOR 8. Fixed bitmask swizzles compute exactly
    // (lane & 31) ^ mask for masks 4 and 16, including the low lane bits.
#define RNN_DPP(v, ctrl) as_float(__builtin_amdgcn_update_dpp(0, as_int(v), ctrl, 15, 15, true))
#define RNN_SWAP(v, mask) as_float(__builtin_amdgcn_ds_swizzle(as_int(v), 31 | ((mask) << 10)))
    x += (float2)(RNN_DPP(x.s0, 0x0b1), RNN_DPP(x.s1, 0x0b1));
    x += (float2)(RNN_DPP(x.s0, 0x04e), RNN_DPP(x.s1, 0x04e));
    x += (float2)(RNN_SWAP(x.s0, 4), RNN_SWAP(x.s1, 4));
    x += (float2)(RNN_DPP(x.s0, 0x128), RNN_DPP(x.s1, 0x128));
    x += (float2)(RNN_SWAP(x.s0, 16), RNN_SWAP(x.s1, 16));
#undef RNN_SWAP
#undef RNN_DPP
    return x;

}

static inline float2 amd_rnn_dot(float2 a0, float2 a1, float2 a2, float2 a3,
                                 float4 z, uint tid) {
    float2 dot = fma(a0, (float2)z.s0, (float2)0.0f);
    dot = fma(a1, (float2)z.s1, dot);
    dot = fma(a2, (float2)z.s2, dot);
    dot = fma(a3, (float2)z.s3, dot);
    return amd_rnn_sum(dot, tid);
}

static inline float4 amd_rnn_vector(__global const uint *a, uint src) {
    return (float4)(as_float(a[src]), as_float(a[src + 32u]),
                    as_float(a[src + 64u]), as_float(a[src + 96u]));
}

static inline float2 amd_rnn_load(__global const uint *a, uint src) {
    return (float2)(as_float(a[src]), as_float(a[src + 128u]));
}

static inline void amd_rnn_store(__global uint *a, uint dst, float2 x) {
    a[dst] = as_uint(x.s0);
    a[dst + 128u] = as_uint(x.s1);
}

MN_ENTRY void amd_rnn_update(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint tid = MN_LANE, gid = (uint)get_group_id(0);
    uint lane = tid & 31u, head = gid / 4u;
    uint unit = gid * 16u + (tid / 32u) * 2u;
#if MN_WAVE_MASK == 31u
    // Values and gates are uniform across the physical wave.
    unit = (uint)__builtin_amdgcn_readfirstlane((int)unit);
#endif
    uint heads = p[10], rows = p[11], slots = p[14];
    uint values = heads * 64u, keys = heads * 128u;
    uint snapshot = values * 128u, slot = p[12] % slots;
    uint state = p[2] + unit * 128u + lane;
    uint initial = state + slot * snapshot;
    float2 a0 = amd_rnn_load(a, initial);
    float2 a1 = amd_rnn_load(a, initial + 32u);
    float2 a2 = amd_rnn_load(a, initial + 64u);
    float2 a3 = amd_rnn_load(a, initial + 96u);

    for (uint row = 0; row < rows; ++row) {
        uint coeff = p[5] + row * heads * 4u + head;
        uint m = p[3] + row * heads * 704u;
        uint query = m + head * 128u + lane;
        uint first_value = m + 4u * keys + unit;
        float decay = as_float(a[coeff]);
        a0 *= decay;
        a1 *= decay;
        a2 *= decay;
        a3 *= decay;

        // rnn_prepare already normalized all four vectors with the same
        // FP32 operations. Do not repeat the normalization per value row.
#pragma unroll
        for (uint step = 0; step < 3u; ++step) {
            float4 z = amd_rnn_vector(a, query + (step + 1u) * keys);
            float2 value = as_float2(vload2(0, a + first_value + step * values));
            float gain = as_float(a[coeff + (step + 1u) * heads]);
            float2 product = amd_rnn_dot(a0, a1, a2, a3, z, tid);
            float2 delta = gain * (value - product);
            a0 = fma(delta, (float2)z.s0, a0);
            a1 = fma(delta, (float2)z.s1, a1);
            a2 = fma(delta, (float2)z.s2, a2);
            a3 = fma(delta, (float2)z.s3, a3);
        }

        float4 q = amd_rnn_vector(a, query);
        float2 readout = amd_rnn_dot(a0, a1, a2, a3, q, tid);
        if (lane == 0u) {
            uint src = p[0] + row * p[15] + heads * 704u + unit;
            float2 gate = as_float2(vload2(0, a + src));
            float g0 = rnn_silu(a, w, p, 0, tid, gid, MN_WIDTH, gate.s0);
            float g1 = rnn_silu(a, w, p, 0, tid, gid, MN_WIDTH, gate.s1);
            float2 out = (readout / sqrt(128.0f)) * (float2)(g0, g1);
            vstore2(as_uint2(out), 0, a + p[4] + row * values + unit);
        }

        // Advance on every row, including the prefix outside the retained
        // suffix. One initial modulo suffices even when slots == 1.
        slot = slot + 1u == slots ? 0u : slot + 1u;
        if (row + slots >= rows) {
            uint dst = state + slot * snapshot;
            amd_rnn_store(a, dst, a0);
            amd_rnn_store(a, dst + 32u, a1);
            amd_rnn_store(a, dst + 64u, a2);
            amd_rnn_store(a, dst + 96u, a3);
        }
    }
}

// The same scan for prompts, with the same sums and so the same bits. A group
// owns one head and each of its eight waves 8 value channels. Lane l keeps
// the columns l + 32 * r of all 8 channels. The 8 sums over the lanes share
// their additions: every exchange merges two sums, so that in the end lane l
// holds the sum of channel l & 7.
//
// The group also does the work of rnn_conv and rnn_prepare for its head, with
// the same operations. Nobody else reads their results. Of the convolution
// ring it writes only the rows that a rollback to one of the kept states can
// need. Each wave prepares one of the four vectors for half of the next rows,
// and the lanes of one value channel share out the rows of that channel.
#define RNN_AHEAD 8u
#ifndef MN_KEEP
// The compiler must not move the read behind this point.
#define MN_KEEP(x) __asm__ volatile("" : "+v"(x))
#endif
#define RNN_CHANNELS 8
#define RNN_HALF (RNN_AHEAD / 2u)
#define RNN_PAIR (RNN_AHEAD / 4u)
typedef struct {
    float vector[(RNN_HALF + 3u) * 4u];
    float value[(RNN_PAIR + 3u) * 3u];
    float gate[RNN_PAIR];
    float factor;
} amd_rnn_block;

// Where a row of the projections starts. The three rows before the batch are
// in the ring, `past` holds their places.
static inline __attribute__((always_inline)) uint amd_rnn_place(
    __private const uint *p, __private const uint *past, int row) {
    return row < 0 ? past[row + 3] : p[0] + min((uint)row, p[11] - 1u) * p[15];
}

static inline __attribute__((always_inline)) void amd_rnn_read(
    __global const uint *a, __private const uint *p, __private const uint *past, amd_rnn_block *b,
    uint from, uint tid, uint head) {
    uint heads = p[10], lane = tid & 31u, wave = tid >> 5;
    uint keys = heads * 128u, channel = head * 64u + wave * 8u + (tid & 7u);
    uint vector = (wave & 3u) * keys + head * 128u + lane;
    // Waves 0..3 read the first half of the rows and waves 4..7 the second.
    int first = (int)(from + (wave >> 2) * RNN_HALF) - 3;
#pragma unroll
    for (uint j = 0u; j < RNN_HALF + 3u; ++j) {
        uint src = amd_rnn_place(p, past, first + (int)j) + vector;
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) b->vector[j * 4u + r] = as_float(a[src + r * 32u]);
    }
    // Lanes 8 * n to 8 * n + 7 read for the rows 2 * n and 2 * n + 1.
    int own = (int)(from + (lane >> 3) * RNN_PAIR);
#pragma unroll
    for (uint j = 0u; j < RNN_PAIR + 3u; ++j) {
        uint src = amd_rnn_place(p, past, own + (int)j - 3) + channel;
#pragma unroll
        for (uint step = 0u; step < 3u; ++step)
            b->value[j * 3u + step] = as_float(a[src + 4u * keys + step * heads * 64u]);
        if (j >= 3u) b->gate[j - 3u] = as_float(a[src + heads * 704u]);
    }
    b->factor = as_float(a[amd_rnn_place(p, past, (int)(from + ((tid >> 2) & (RNN_AHEAD - 1u))))
        + heads * 768u + (tid & 3u) * heads + head]);
}

// The decay or a gain, as in rnn_conv.
static inline __attribute__((always_inline)) float amd_rnn_factor(
    __global uint *a, __global const uint *w, __private const uint *p, uint tid, uint head, float raw) {
    uint heads = p[10];
    if ((tid & 3u) != 0u) return rnn_sigmoid(a, w, p, 0, tid, head, MN_WIDTH, raw);
    float x = raw + as_float(a[p[8] + head]);
    float positive = x;
    if (x <= 20.0f) positive = MN_LOG1P(MN_EXP(x));
    float decay = positive * as_float(a[p[7] + head]);
    if (heads == 40u) decay = fmin(fmax(decay, -20.0f), 0.0f);
    return MN_EXP(decay);
}

// The correction of channel i, for all lanes with the same lane & ~7.
#define RNN_SHARE(v, i) as_float(__builtin_amdgcn_mov_dpp8(as_uint(v), (i) * 0x249249u))
#define RNN_EACH(OP, r) \
    OP(0, r) OP(1, r) OP(2, r) OP(3, r) OP(4, r) OP(5, r) OP(6, r) OP(7, r)

// The value of the lane `step` (1, 2, 4 or 8) away.
static inline __attribute__((always_inline)) float amd_rnn_other(float x, uint step) {
    if (step == 1u) return as_float(__builtin_amdgcn_update_dpp(0, as_int(x), 0x0b1, 15, 15, true));
    if (step == 2u) return as_float(__builtin_amdgcn_update_dpp(0, as_int(x), 0x04e, 15, 15, true));
    // Three bits a lane: 4, 5, 6, 7, 0, 1, 2, 3.
    if (step == 4u) return as_float(__builtin_amdgcn_mov_dpp8(as_uint(x), 0x688fac));
    return as_float(__builtin_amdgcn_update_dpp(0, as_int(x), 0x128, 15, 15, true));
}

static inline __attribute__((always_inline)) float amd_rnn_scan_dot(
    __private const float *s, __private const float *z, uint lane) {
    float sum[RNN_CHANNELS];
#pragma unroll
    for (uint i = 0u; i < RNN_CHANNELS; ++i) {
        sum[i] = fma(s[i], z[0], 0.0f);
#pragma unroll
        for (uint r = 1u; r < 4u; ++r) sum[i] = fma(s[r * RNN_CHANNELS + i], z[r], sum[i]);
    }
    // The order of amd_rnn_sum: lanes 1, 2, 4, 8 and then 16 apart.
#pragma unroll
    for (uint step = 1u; step < RNN_CHANNELS; step <<= 1) {
        bool upper = (lane & step) != 0u;
#pragma unroll
        for (uint i = 0u; i < RNN_CHANNELS / (2u * step); ++i) {
            float x = sum[2u * i], y = sum[2u * i + 1u];
            sum[i] = (upper ? y : x) + amd_rnn_other(upper ? x : y, step);
        }
    }
    sum[0] += amd_rnn_other(sum[0], 8u);
    return sum[0] + as_float(__builtin_amdgcn_permlanex16(
        0u, as_uint(sum[0]), 0x76543210u, 0xfedcba98u, true, false));
}

MN_ENTRY void amd_rnn_scan(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint tid = MN_LANE, head = (uint)get_group_id(0), lane = tid & 31u, wave = tid >> 5;
    uint heads = p[10], rows = p[11], slots = p[14];
    uint unit = head * 64u + wave * 8u + (tid & 7u);
    uint values = heads * 64u, snapshot = values * 128u, slot = p[12] % slots;
    // Four rows of the query and three keys, and of the decay and three gains.
    __local float vector[RNN_AHEAD * 4 * 128];
    __local float factor[RNN_AHEAD * 4];
    // The three values and the gate of every channel, for each row.
    __local float value[RNN_AHEAD * 4 * 64];
    uint state = p[2] + (head * 64u + wave * 8u) * 128u + lane, initial = state + slot * snapshot;
    float s[4 * RNN_CHANNELS];
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
#pragma unroll
        for (uint i = 0u; i < RNN_CHANNELS; ++i) s[r * RNN_CHANNELS + i] = as_float(a[initial + i * 128u + r * 32u]);
    }
    uint position = p[12], cols = p[13], width = heads * 704u, keys = heads * 128u;
    uint start = position % cols;
    uint past[3];
    // Rows before the start of the sequence count as zero. Zeros leave the
    // bits of a sum that begins with zero as they are.
    bool held[3];
#pragma unroll
    for (uint j = 0u; j < 3u; ++j) {
        held[j] = position + j >= p[16] + 3u;
        uint at = held[j] ? start + cols + j - 3u : 0u;
        past[j] = p[1] + (at >= cols ? at - cols : at) * width;
    }
    uint vector_at = (wave & 3u) * keys + head * 128u + lane, half_at = (wave >> 2) * RNN_HALF;
    uint value_at = 4u * keys + unit;
    // Four weights for each of the seven channels of a thread.
    float taps[28];
#pragma unroll
    for (uint t = 0u; t < 4u; ++t) {
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) taps[r * 4u + t] = as_float(a[p[6] + (vector_at + r * 32u) * 4u + t]);
#pragma unroll
        for (uint r = 0u; r < 3u; ++r) taps[16u + r * 4u + t] = as_float(a[p[6] + (value_at + r * values) * 4u + t]);
    }
    amd_rnn_block next;
    amd_rnn_read(a, p, past, &next, 0u, tid, head);
    if (half_at == 0u) {
#pragma unroll
        for (uint j = 0u; j < 12u; ++j) next.vector[j] = held[j / 4u] ? next.vector[j] : 0.0f;
    }
    // Lanes 0..7 have the three rows before the batch, 8..15 the last of them.
    uint before = lane < 8u ? 0u : lane < 16u ? 2u : 3u;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) {
        uint at = j / 3u + before;
        bool keep = at >= 3u || (at == 0u ? held[0] : at == 1u ? held[1] : held[2]);
        next.value[j] = keep ? next.value[j] : 0.0f;
    }
    for (uint from = 0u; from < rows; from += RNN_AHEAD) {
        // Keep what the next batch may read.
        if (from + RNN_AHEAD + slots + 3u > rows) {
#pragma unroll
            for (uint j = 0u; j < RNN_AHEAD; ++j) {
                uint row = from + j, at = start + row;
                if (row >= rows || row + slots + 3u < rows) continue;
                uint dst = p[1] + (at >= cols ? at - cols : at) * width;
                if (j - half_at < RNN_HALF) {
#pragma unroll
                    for (uint r = 0u; r < 4u; ++r)
                        a[dst + vector_at + r * 32u] = as_uint(next.vector[((j & (RNN_HALF - 1u)) + 3u) * 4u + r]);
                }
                if (j / RNN_PAIR == lane >> 3) {
#pragma unroll
                    for (uint r = 0u; r < 3u; ++r)
                        a[dst + value_at + r * values] = as_uint(next.value[(j % RNN_PAIR + 3u) * 3u + r]);
                }
            }
        }
#pragma unroll
        for (uint j = 0u; j < RNN_PAIR; ++j) {
            __local float *to = value + ((lane >> 3) * RNN_PAIR + j) * 256u + wave * 8u + (lane & 7u);
#pragma unroll
            for (uint r = 0u; r < 3u; ++r) {
                __private const float *t = taps + 16u + r * 4u, *y = next.value + j * 3u + r;
                float sum = fma(t[0], y[0], 0.0f);
                sum = fma(t[1], y[3], sum);
                sum = fma(t[2], y[6], sum);
                sum = fma(t[3], y[9], sum);
                to[r * 64u] = rnn_silu(a, w, p, 0, tid, head, MN_WIDTH, sum);
            }
            to[192] = rnn_silu(a, w, p, 0, tid, head, MN_WIDTH, next.gate[j]);
        }
#pragma unroll
        for (uint j = 0u; j < RNN_HALF; ++j) {
            float x[4];
#pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                __private const float *t = taps + r * 4u, *y = next.vector + j * 4u + r;
                float sum = fma(t[0], y[0], 0.0f);
                sum = fma(t[1], y[4], sum);
                sum = fma(t[2], y[8], sum);
                sum = fma(t[3], y[12], sum);
                x[r] = rnn_silu(a, w, p, 0, tid, head, MN_WIDTH, sum);
            }
            float sq = fma(x[0], x[0], 0.0f);
            sq = fma(x[1], x[1], sq);
            sq = fma(x[2], x[2], sq);
            sq = fma(x[3], x[3], sq);
            float inv = 1.0f / sqrt(amd_rnn_sum((float2)(sq, sq), tid).s0 + 1.0e-6f);
            uint dst = (half_at + j) * 512u + (wave & 3u) * 128u + lane;
#pragma unroll
            for (uint r = 0u; r < 4u; ++r) vector[dst + r * 32u] = x[r] * inv;
        }
        if (tid < RNN_AHEAD * 4u) factor[tid] = amd_rnn_factor(a, w, p, tid, head, next.factor);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (from + RNN_AHEAD < rows) amd_rnn_read(a, p, past, &next, from + RNN_AHEAD, tid, head);
        for (uint j = 0u; j < RNN_AHEAD && from + j < rows; ++j) {
            uint row = from + j;
            __local const float *k = vector + j * 512u + lane;
            __local const float *v = value + j * 256u + wave * 8u + (lane & 7u);
            // All reads of the row before any arithmetic.
            float z[16], factors[4], own[3];
#pragma unroll
            for (uint r = 0u; r < 16u; ++r) z[r] = k[r * 32u];
#pragma unroll
            for (uint r = 0u; r < 4u; ++r) factors[r] = factor[j * 4u + r];
#pragma unroll
            for (uint r = 0u; r < 3u; ++r) own[r] = v[r * 64u];
#pragma unroll
            for (uint r = 0u; r < 16u; ++r) MN_KEEP(z[r]);
#pragma unroll
            for (uint i = 0u; i < 4u * RNN_CHANNELS; ++i) s[i] *= factors[0];
#pragma unroll
            for (uint step = 1u; step < 4u; ++step) {
                __private const float *x = z + step * 4u;
                float delta = factors[step] * (own[step - 1u] - amd_rnn_scan_dot(s, x, lane));
#define RNN_ADD(i, r) { \
                    float part = RNN_SHARE(delta, i); \
                    s[i] = fma(part, x[0], s[i]); \
                    s[RNN_CHANNELS + i] = fma(part, x[1], s[RNN_CHANNELS + i]); \
                    s[2 * RNN_CHANNELS + i] = fma(part, x[2], s[2 * RNN_CHANNELS + i]); \
                    s[3 * RNN_CHANNELS + i] = fma(part, x[3], s[3 * RNN_CHANNELS + i]); \
                }
                RNN_EACH(RNN_ADD, 0)
#undef RNN_ADD
            }
            float readout = amd_rnn_scan_dot(s, z, lane);
            if (lane < 8u) {
                a[p[4] + row * values + unit] = as_uint((readout / sqrt(128.0f)) * v[192]);
            }
            slot = slot + 1u == slots ? 0u : slot + 1u;
            if (row + slots >= rows) {
                uint dst = state + slot * snapshot;
#pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
#pragma unroll
                    for (uint i = 0u; i < RNN_CHANNELS; ++i) a[dst + i * 128u + r * 32u] = as_uint(s[r * RNN_CHANNELS + i]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

#endif
