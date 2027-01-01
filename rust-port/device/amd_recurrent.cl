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

// The same scan for wide prompts, with the same sums and so the same bits.
// A group owns 16 value channels of one head. It reads each vector once into
// shared memory, eight rows at a time and while it scans the rows before.
#define RNN_AHEAD 8u
typedef struct {
    uint2 key[RNN_AHEAD];
    uint value[RNN_AHEAD];
    uint factor;
} amd_rnn_block;

static inline __attribute__((always_inline)) void amd_rnn_read(
    __global const uint *a, __private const uint *p, amd_rnn_block *b, uint from, uint tid, uint gid) {
    uint heads = p[10], last = p[11] - 1u, head = gid / 4u, channel = gid * 16u + (tid & 15u);
    uint keys = heads * 128u, values = heads * 64u, kind = (tid >> 4) & 3u;
    // Threads 64..255 repeat the 64 values. No branch separates the reads.
#pragma unroll
    for (uint j = 0u; j < RNN_AHEAD; ++j) {
        uint row = min(from + j, last), m = p[3] + row * heads * 704u;
        b->key[j] = vload2(0, a + m + (tid >> 6) * keys + head * 128u + (tid & 63u) * 2u);
        b->value[j] = a[kind == 0u ? p[0] + row * p[15] + heads * 704u + channel
                                   : m + 4u * keys + (kind - 1u) * values + channel];
    }
    uint row = min(from + ((tid >> 2) & 7u), last);
    b->factor = a[p[5] + row * heads * 4u + (tid & 3u) * heads + head];
}

static inline float4 amd_rnn_shared(__local const float *k) {
    return (float4)(k[0], k[32], k[64], k[96]);
}

MN_ENTRY void amd_rnn_ahead(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint tid = MN_LANE, gid = (uint)get_group_id(0);
    uint lane = tid & 31u, pair = (tid >> 5) * 2u, unit = gid * 16u + pair;
    uint heads = p[10], rows = p[11], slots = p[14];
    uint values = heads * 64u, snapshot = values * 128u, slot = p[12] % slots;
    // The query and three keys, the gate and three values, the decay and three gains of each row.
    __local float keys[RNN_AHEAD * 4 * 128];
    __local float value[RNN_AHEAD * 4 * 16];
    __local float factor[RNN_AHEAD * 4];
    uint state = p[2] + unit * 128u + lane, initial = state + slot * snapshot;
    float2 a0 = amd_rnn_load(a, initial);
    float2 a1 = amd_rnn_load(a, initial + 32u);
    float2 a2 = amd_rnn_load(a, initial + 64u);
    float2 a3 = amd_rnn_load(a, initial + 96u);
    amd_rnn_block next;
    amd_rnn_read(a, p, &next, 0u, tid, gid);
    for (uint from = 0u; from < rows; from += RNN_AHEAD) {
#pragma unroll
        for (uint j = 0u; j < RNN_AHEAD; ++j) vstore2(as_float2(next.key[j]), tid, keys + j * 512u);
        if (tid < 64u) {
#pragma unroll
            for (uint j = 0u; j < RNN_AHEAD; ++j) value[j * 64u + tid] = as_float(next.value[j]);
        }
        if (tid < 32u) factor[tid] = as_float(next.factor);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (from + RNN_AHEAD < rows) amd_rnn_read(a, p, &next, from + RNN_AHEAD, tid, gid);
        for (uint j = 0u; j < RNN_AHEAD && from + j < rows; ++j) {
            uint row = from + j;
            __local const float *k = keys + j * 512u + lane, *v = value + j * 64u + pair;
            float decay = factor[j * 4u];
            a0 *= decay;
            a1 *= decay;
            a2 *= decay;
            a3 *= decay;
#pragma unroll
            for (uint step = 1u; step < 4u; ++step) {
                float4 z = amd_rnn_shared(k + step * 128u);
                float2 x = (float2)(v[step * 16u], v[step * 16u + 1u]);
                float2 product = amd_rnn_dot(a0, a1, a2, a3, z, tid);
                float2 delta = factor[j * 4u + step] * (x - product);
                a0 = fma(delta, (float2)z.s0, a0);
                a1 = fma(delta, (float2)z.s1, a1);
                a2 = fma(delta, (float2)z.s2, a2);
                a3 = fma(delta, (float2)z.s3, a3);
            }
            float2 readout = amd_rnn_dot(a0, a1, a2, a3, amd_rnn_shared(k), tid);
            if (lane == 0u) {
                float g0 = rnn_silu(a, w, p, 0, tid, gid, MN_WIDTH, v[0]);
                float g1 = rnn_silu(a, w, p, 0, tid, gid, MN_WIDTH, v[1]);
                float2 out = (readout / sqrt(128.0f)) * (float2)(g0, g1);
                vstore2(as_uint2(out), 0, a + p[4] + row * values + unit);
            }
            slot = slot + 1u == slots ? 0u : slot + 1u;
            if (row + slots >= rows) {
                uint dst = state + slot * snapshot;
                amd_rnn_store(a, dst, a0);
                amd_rnn_store(a, dst + 32u, a1);
                amd_rnn_store(a, dst + 64u, a2);
                amd_rnn_store(a, dst + 96u, a3);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

#endif
