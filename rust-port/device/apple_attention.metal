// Attention and the index search for Apple GPUs, 256 threads. The parameters
// and the scratch layout are those of attention.rs, and every sum is taken in
// the same order, so any of these kernels may replace its general one.

#define AP_MANY(name)                                                        \
    kernel void name(device uint *a [[buffer(0)]],                           \
                     device const uint *w [[buffer(1)]],                     \
                     constant const uint *p [[buffer(2)]],                   \
                     uint3 grid [[threadgroup_position_in_grid]],            \
                     uint tid [[thread_index_in_threadgroup]],               \
                     uint lane [[thread_index_in_simdgroup]])

static inline uint ap_position(device const uint *a, constant const uint *p, uint row, uint col) {
    return p[16] + row < p[19] ? col : a[p[10] + row * p[19] + col];
}

static inline float ap_cached(device const uint *a, uint base, uint index) {
    return mn_widen(a[base + index / 2u] >> (index % 2u * 16u) & 65535u);
}

// Sums of eight values over the 32 threads of a SIMD group. Every exchange
// merges two sums into one, adding the same pairs as mn_sum. Thread t returns
// the sum of value t % 8.
static inline float ap_eight(thread float *v, uint lane) {
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        bool upper = (lane & 1u) != 0u;
        float x = v[2u * i], y = v[2u * i + 1u];
        v[i] = (upper ? y : x) + simd_shuffle_xor(upper ? x : y, ushort(1));
    }
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) {
        bool upper = (lane & 2u) != 0u;
        float x = v[2u * i], y = v[2u * i + 1u];
        v[i] = (upper ? y : x) + simd_shuffle_xor(upper ? x : y, ushort(2));
    }
    bool upper = (lane & 4u) != 0u;
    float x = (upper ? v[1] : v[0]) + simd_shuffle_xor(upper ? v[0] : v[1], ushort(4));
    x += simd_shuffle_xor(x, ushort(8));
    return x + simd_shuffle_xor(x, ushort(16));
}

// Each SIMD group scores eight query heads against 64 keys and reads every
// key once. Eight of them make a group.
AP_MANY(apple_score) {
    uint top = p[19], heads = p[14], spans = (min(p[16] + p[17], top) + 63u) / 64u;
    uint unit = grid.x * 8u + tid / 32u, set = unit / spans, row = set * 8u / heads;
    if (row >= p[17]) return;
    uint count = min(p[16] + row + 1u, top), col = unit % spans * 64u, end = min(col + 64u, count);
    uint from = p[0] + set * 2048u + lane, to = p[11] + (set * 8u + lane % 8u) * top;
    float4 q[8][2];
    for (uint h = 0; h < 8u; ++h)
        for (uint i = 0; i < 2u; ++i) {
            uint at = from + h * 256u + i * 128u;
            q[h][i] = as_type<float4>(uint4(a[at], a[at + 32u], a[at + 64u], a[at + 96u]));
        }
    for (; col < end; ++col) {
        uint key = ap_position(a, p, row, col) * 256u + lane;
        float4 k[2];
        #pragma unroll
        for (uint i = 0; i < 2u; ++i)
            k[i] = float4(ap_cached(a, p[6], key + i * 128u), ap_cached(a, p[6], key + i * 128u + 32u),
                          ap_cached(a, p[6], key + i * 128u + 64u), ap_cached(a, p[6], key + i * 128u + 96u));
        float sum[8];
        #pragma unroll
        for (uint h = 0; h < 8u; ++h) {
            float x = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) x = fma(q[h][i / 4u][i % 4u], k[i / 4u][i % 4u], x);
            sum[h] = x;
        }
        float score = ap_eight(sum, lane) * 0.0625f;
        if (lane < 8u) a[to + col] = as_type<uint>(score);
    }
}

// One head per group. The eight weights of a thread stay in registers.
AP_MANY(apple_softmax) {
    uint top = p[19], row = grid.x / p[14], count = min(p[16] + row + 1u, top);
    device uint *x = a + p[11] + grid.x * top;
    threadgroup float s[8];
    float held[8], peak = -INFINITY;
    for (uint i = 0; i < 8u; ++i) {
        held[i] = tid + i * 256u < count ? as_type<float>(x[tid + i * 256u]) : -INFINITY;
        peak = fmax(peak, held[i]);
    }
    peak = simd_max(peak);
    if (lane == 0u) s[tid / 32u] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 8u; ++i) peak = fmax(peak, s[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint i = 0; i < 8u; ++i) {
        if (tid + i * 256u >= count) break;
        held[i] = MN_EXP(held[i] - peak);
        sum += held[i];
    }
    #pragma unroll
    for (ushort step = 1; step < 32; step *= 2) sum += simd_shuffle_xor(sum, step);
    if (lane == 0u) s[tid / 32u] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8u; ++i) total += s[i];
    float scale = 1.0f / total;
    for (uint i = 0; i < 8u && tid + i * 256u < count; ++i) x[tid + i * 256u] = as_type<uint>(held[i] * scale);
}

// 16 heads share every value. p[21] chunks of 64 positions per group: one,
// whose sums `attn_gather` adds up, or all p[20] of them, added up here. The
// SIMD group holds the weights of eight positions and passes them on.
AP_MANY(apple_value) {
    uint top = p[19], chunks = p[20], span = p[21], each = (chunks + span - 1u) / span;
    uint set = grid.x / each, from = grid.x % each * span, row = set * 16u / p[14];
    if (row >= p[17]) return;
    uint count = min(p[16] + row + 1u, top), weights = p[11] + (set * 16u + lane % 4u * 4u) * top;
    float4 total[4], sum[4];
    for (uint i = 0; i < 4u; ++i) total[i] = sum[i] = float4(0.0f);
    for (uint chunk = from; chunk < min(from + span, chunks); ++chunk) {
        for (uint i = 0; i < 4u; ++i) sum[i] = float4(0.0f);
        uint end = min(count, chunk * 64u + 64u);
        for (uint col = chunk * 64u; col < end; col += 8u) {
            uint at = weights + min(col + lane / 4u, end - 1u);
            float4 mine = as_type<float4>(uint4(a[at], a[at + top], a[at + 2u * top], a[at + 3u * top]));
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                if (col + i >= end) break;
                float4 x = float4(ap_cached(a, p[7], ap_position(a, p, row, col + i) * 256u + tid));
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) sum[j] = fma(simd_broadcast(mine, ushort(i * 4u + j)), x, sum[j]);
            }
        }
        for (uint i = 0; i < 4u; ++i) total[i] += sum[i];
    }
    bool whole = span >= chunks;
    uint to = (whole ? p[13] + set * 4096u : p[12] + (set * 16u * chunks + from) * 256u) + tid;
    uint step = whole ? 256u : chunks * 256u;
    for (uint h = 0; h < 16u; ++h) a[to + h * step] = as_type<uint>(whole ? total[h / 4u][h % 4u] : sum[h / 4u][h % 4u]);
}

// Each SIMD group scores 16 index heads, which are four rows of Nano or two
// of Flash, against 64 keys. Eight of them make a group.
template <int HEADS>
static inline void ap_find(device uint *a, constant const uint *p, uint gid, uint tid, uint lane) {
    const uint most = 16u / uint(HEADS);
    uint sets = (p[17] + most - 1u) / most, first = gid % sets * most;
    uint live = min(p[17] - first, most), limit = p[16] + first + live;
    uint col = (gid / sets * 8u + tid / 32u) * 64u, end = min(col + 64u, limit);
    if (col >= limit || limit <= p[19]) return;
    float4 q[16];
    float weight[16];
    for (uint h = 0; h < live * uint(HEADS); ++h) {
        uint at = p[4] + (first * uint(HEADS) + h) * 128u + lane;
        q[h] = as_type<float4>(uint4(a[at], a[at + 32u], a[at + 64u], a[at + 96u]));
        weight[h] = as_type<float>(a[p[5] + first * uint(HEADS) + h]);
    }
    float norm = MN_SQRT(float(uint(HEADS) * 128u));
    for (; col < end; col += 8u) {
        float4 k[8];
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            uint key = min(col + i, limit - 1u) * 128u + lane;
            k[i] = float4(ap_cached(a, p[8], key), ap_cached(a, p[8], key + 32u), ap_cached(a, p[8], key + 64u), ap_cached(a, p[8], key + 96u));
        }
        uint mine = col + lane % 8u;
        for (uint r = 0; r < live; ++r) {
            float sum = 0.0f;
            #pragma unroll
            for (uint h = 0; h < uint(HEADS); ++h) {
                float4 ask = q[r * uint(HEADS) + h];
                float z[8];
                #pragma unroll
                for (uint i = 0; i < 8u; ++i) {
                    float x = fma(ask.x, k[i].x, 0.0f);
                    x = fma(ask.y, k[i].y, x);
                    x = fma(ask.z, k[i].z, x);
                    z[i] = fma(ask.w, k[i].w, x);
                }
                sum = fma(weight[r * uint(HEADS) + h], fmax(ap_eight(z, lane), 0.0f), sum);
            }
            uint row = first + r, held = p[16] + row + 1u;
            if (lane < 8u && mine < held && held > p[19]) a[p[9] + row * p[18] + mine] = as_type<uint>(sum / norm + 0.0f);
        }
    }
}

AP_MANY(apple_find) {
    if (p[15] == 4u) ap_find<4>(a, p, grid.x, tid, lane);
    else if (p[15] == 8u) ap_find<8>(a, p, grid.x, tid, lane);
}

static inline uint ap_order(uint bits) { return bits >> 31u ? ~bits : bits | 0x80000000u; }

// The p[19] best positions of one row in ascending order, the earlier ones
// of equal scores. Each SIMD group counts the next byte of the scores of its
// own stretch. A pass also counts the scores that are above the cutoff for
// the first time, so that one more pass can store the positions.
AP_MANY(apple_pick) {
    uint row = grid.x, held = p[16] + row + 1u, top = p[19];
    if (held <= top) return;
    uint part = tid / 32u, span = (held + 255u) / 256u * 32u;
    uint start = part * span, end = min(start + span, held);
    device const uint *score = a + p[9] + row * p[18];
    device uint *out = a + p[10] + row * top;
    threadgroup atomic_uint bins[2048];
    threadgroup uint totals[16];
    threadgroup uint chosen[2];
    uint cutoff = 0u, mask = 0u, needed = top, above = 0u;
    for (uint pass = 0; pass < 4u; ++pass) {
        uint shift = 24u - pass * 8u;
        for (uint i = 0; i < 8u; ++i) atomic_store_explicit(&bins[i * 256u + tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint base = start; base < end; base += 32u) {
            uint col = base + lane, key = ap_order(score[min(col, end - 1u)]);
            uint digit = col < end && (key & mask) == cutoff ? key >> shift & 255u : 256u;
            // Most scores share a few values of the first byte. Thread 0
            // counts for all that agree with it.
            uint lead = simd_broadcast_first(digit), same = simd_sum(uint(digit == lead));
            if (digit < 256u && (lane == 0u || digit != lead))
                atomic_fetch_add_explicit(&bins[part * 256u + digit], lane == 0u ? same : 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The value that holds the wanted rank, counted from above.
        uint bin = 255u - tid, count = 0u;
        for (uint i = 0; i < 8u; ++i) count += atomic_load_explicit(&bins[i * 256u + bin], memory_order_relaxed);
        uint before = simd_prefix_exclusive_sum(count), all = simd_sum(count);
        if (lane == 0u) totals[part] = all;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < part; ++i) before += totals[i];
        if (before < needed && needed <= before + count) {
            chosen[0] = bin;
            chosen[1] = needed - before;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint digit = chosen[0];
        needed = chosen[1];
        cutoff |= digit << shift;
        mask |= 255u << shift;
        for (uint i = digit + 1u + lane; i < 256u; i += 32u)
            above += atomic_load_explicit(&bins[part * 256u + i], memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    above = simd_sum(above);
    if (lane == 0u) {
        totals[part] = above;
        totals[8u + part] = atomic_load_explicit(&bins[part * 256u + (cutoff & 255u)], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint greater = 0u, equal = 0u;
    for (uint i = 0; i < part; ++i) {
        greater += totals[i];
        equal += totals[8u + i];
    }
    for (uint base = start; base < end; base += 32u) {
        uint col = base + lane, key = ap_order(score[min(col, end - 1u)]);
        uint high = uint(col < end && key > cutoff), tied = uint(col < end && key == cutoff);
        uint rank = greater + simd_prefix_exclusive_sum(high), prior = equal + simd_prefix_exclusive_sum(tied);
        if (high != 0u || (tied != 0u && prior < needed)) out[rank + min(prior, needed)] = col;
        greater += simd_sum(high);
        equal += simd_sum(tied);
    }
}
