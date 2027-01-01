// The recurrence of a prompt for Apple GPUs in one launch: one group of 256
// threads per head, with the parameters of rnn_update. It also does the work
// of rnn_conv and rnn_prepare for its head, whose results nobody else reads.
// Every sum is taken in the same order, so the bits are the same. Of the
// convolution ring it writes only the rows that a rollback to one of the kept
// states can need.
//
// Each SIMD group owns 8 of the 64 value channels. Thread l holds the columns
// l + 32 * r of their states. It prepares eight rows at a time: one of the
// four vectors for half of them, and the values of one channel for two.
constant uint AP_AHEAD = 8u;

struct ap_rows_ahead {
    float vector[28];
    float value[15];
    float gate[2];
    float factor;
};

static inline float ap_silu(float x) { return x * (1.0f / (1.0f + MN_EXP(-x))); }

// Where a row of the projections starts. The three rows before the batch are
// in the ring, at the places in `past`.
static inline uint ap_place(constant const uint *p, thread const uint *past, int row) {
    return row < 0 ? past[row + 3] : p[0] + min(uint(row), p[11] - 1u) * p[15];
}

static inline void ap_ahead(device const uint *a, constant const uint *p, thread const uint *past,
                            thread ap_rows_ahead &b, uint from, uint tid, uint head) {
    uint heads = p[10], lane = tid & 31u, part = tid >> 5u, keys = heads * 128u;
    uint vector = (part & 3u) * keys + head * 128u + lane, channel = head * 64u + part * 8u + (lane & 7u);
    int first = int(from + (part >> 2u) * 4u) - 3;
    #pragma unroll
    for (uint j = 0; j < 7u; ++j) {
        uint at = ap_place(p, past, first + int(j)) + vector;
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) b.vector[j * 4u + r] = as_type<float>(a[at + r * 32u]);
    }
    int own = int(from + (lane >> 3u) * 2u) - 3;
    #pragma unroll
    for (uint j = 0; j < 5u; ++j) {
        uint at = ap_place(p, past, own + int(j)) + channel;
        #pragma unroll
        for (uint i = 0; i < 3u; ++i) b.value[j * 3u + i] = as_type<float>(a[at + 4u * keys + i * heads * 64u]);
        if (j >= 3u) b.gate[j - 3u] = as_type<float>(a[at + heads * 704u]);
    }
    b.factor = as_type<float>(a[ap_place(p, past, int(from + (tid >> 2u & 7u))) + heads * 768u + (tid & 3u) * heads + head]);
}

// The decay or one of the three gains, as in rnn_conv.
static inline float ap_factor(device const uint *a, constant const uint *p, uint tid, uint head, float raw) {
    if ((tid & 3u) != 0u) return 1.0f / (1.0f + MN_EXP(-raw));
    float x = raw + as_type<float>(a[p[8] + head]), positive = x;
    if (x <= 20.0f) positive = MN_LOG1P(MN_EXP(x));
    float decay = positive * as_type<float>(a[p[7] + head]);
    if (p[10] == 40u) decay = fmin(fmax(decay, -20.0f), 0.0f);
    return MN_EXP(decay);
}

static inline float ap_read_out(thread const float4 *s, float4 z, uint lane) {
    float sum[8];
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        float x = fma(s[i].x, z.x, 0.0f);
        x = fma(s[i].y, z.y, x);
        x = fma(s[i].z, z.z, x);
        sum[i] = fma(s[i].w, z.w, x);
    }
    return ap_eight(sum, lane);
}

AP_MANY(apple_rnn) {
    uint head = grid.x, part = tid / 32u, heads = p[10], rows = p[11], slots = p[14];
    threadgroup float vector[4096];
    threadgroup float value[2048];
    threadgroup float factor[32];
    uint unit = head * 64u + part * 8u + lane % 8u;
    uint values = heads * 64u, keys = heads * 128u, snapshot = values * 128u, slot = p[12] % slots;
    uint state = p[2] + (head * 64u + part * 8u) * 128u + lane;
    float4 s[8];
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        uint at = state + slot * snapshot + i * 128u;
        s[i] = as_type<float4>(uint4(a[at], a[at + 32u], a[at + 64u], a[at + 96u]));
    }
    uint cols = p[13], width = heads * 704u, start = p[12] % cols, past[3];
    // Rows before the start of the sequence count as zero, which leaves the
    // bits of a sum that begins with zero as they are.
    bool held[4];
    held[3] = true;
    for (uint j = 0; j < 3u; ++j) {
        held[j] = p[12] + j >= p[16] + 3u;
        uint at = held[j] ? start + cols + j - 3u : 0u;
        past[j] = p[1] + (at >= cols ? at - cols : at) * width;
    }
    uint vector_at = (part & 3u) * keys + head * 128u + lane, half_at = (part >> 2u) * 4u;
    uint value_at = 4u * keys + unit;
    float taps[28];
    #pragma unroll
    for (uint t = 0; t < 4u; ++t) {
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) taps[r * 4u + t] = as_type<float>(a[p[6] + (vector_at + r * 32u) * 4u + t]);
        #pragma unroll
        for (uint r = 0; r < 3u; ++r) taps[16u + r * 4u + t] = as_type<float>(a[p[6] + (value_at + r * values) * 4u + t]);
    }
    ap_rows_ahead next;
    ap_ahead(a, p, past, next, 0u, tid, head);
    for (uint j = 0; j < 12u; ++j)
        if (half_at == 0u && !held[j / 4u]) next.vector[j] = 0.0f;
    uint before = lane < 8u ? 0u : lane < 16u ? 2u : 3u;
    for (uint j = 0; j < 9u; ++j)
        if (!held[min(j / 3u + before, 3u)]) next.value[j] = 0.0f;
    for (uint from = 0; from < rows; from += AP_AHEAD) {
        if (from + AP_AHEAD + slots + 3u > rows) {
            for (uint j = 0; j < AP_AHEAD; ++j) {
                uint row = from + j, at = start + row;
                if (row >= rows || row + slots + 3u < rows) continue;
                uint to = p[1] + (at >= cols ? at - cols : at) * width;
                if (j / 4u == half_at / 4u)
                    for (uint r = 0; r < 4u; ++r) a[to + vector_at + r * 32u] = as_type<uint>(next.vector[(j % 4u + 3u) * 4u + r]);
                if (j / 2u == lane / 8u)
                    for (uint r = 0; r < 3u; ++r) a[to + value_at + r * values] = as_type<uint>(next.value[(j % 2u + 3u) * 3u + r]);
            }
        }
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            uint to = (lane / 8u * 2u + j) * 256u + part * 8u + lane % 8u;
            #pragma unroll
            for (uint r = 0; r < 3u; ++r) {
                float sum = 0.0f;
                #pragma unroll
                for (uint t = 0; t < 4u; ++t) sum = fma(taps[16u + r * 4u + t], next.value[(j + t) * 3u + r], sum);
                value[to + r * 64u] = ap_silu(sum);
            }
            value[to + 192u] = ap_silu(next.gate[j]);
        }
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            float x[4], sq = 0.0f;
            #pragma unroll
            for (uint r = 0; r < 4u; ++r) {
                float sum = 0.0f;
                #pragma unroll
                for (uint t = 0; t < 4u; ++t) sum = fma(taps[r * 4u + t], next.vector[(j + t) * 4u + r], sum);
                x[r] = ap_silu(sum);
                sq = fma(x[r], x[r], sq);
            }
            #pragma unroll
            for (ushort step = 1; step < 32; step *= 2) sq += simd_shuffle_xor(sq, step);
            float inv = 1.0f / MN_SQRT(sq + 1.0e-6f);
            uint to = (half_at + j) * 512u + (part & 3u) * 128u + lane;
            #pragma unroll
            for (uint r = 0; r < 4u; ++r) vector[to + r * 32u] = x[r] * inv;
        }
        if (tid < 32u) factor[tid] = ap_factor(a, p, tid, head, next.factor);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (from + AP_AHEAD < rows) ap_ahead(a, p, past, next, from + AP_AHEAD, tid, head);
        for (uint j = 0; j < AP_AHEAD && from + j < rows; ++j) {
            uint row = from + j, mine = j * 256u + part * 8u + lane % 8u;
            float4 z[4];
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                uint at = j * 512u + i * 128u + lane;
                z[i] = float4(vector[at], vector[at + 32u], vector[at + 64u], vector[at + 96u]);
            }
            float decay = factor[j * 4u];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) s[i] *= decay;
            #pragma unroll
            for (uint step = 1; step < 4u; ++step) {
                // Thread i has the correction of channel i for all others.
                float delta = factor[j * 4u + step] * (value[mine + (step - 1u) * 64u] - ap_read_out(s, z[step], lane));
                #pragma unroll
                for (uint i = 0; i < 8u; ++i) s[i] = fma(float4(simd_broadcast(delta, ushort(i))), z[step], s[i]);
            }
            float readout = ap_read_out(s, z[0], lane) / MN_SQRT(128.0f);
            if (lane < 8u) a[p[4] + row * values + unit] = as_type<uint>(readout * value[mine + 192u]);
            slot = slot + 1u == slots ? 0u : slot + 1u;
            if (row + slots >= rows) {
                #pragma unroll
                for (uint i = 0; i < 8u; ++i) {
                    uint to = state + slot * snapshot + i * 128u;
                    uint4 x = as_type<uint4>(s[i]);
                    a[to] = x.x; a[to + 32u] = x.y; a[to + 64u] = x.z; a[to + 96u] = x.w;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
