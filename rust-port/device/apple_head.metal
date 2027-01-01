// Products with FP32, FP16 and BF16 weights, and the draft head from a 2-bit
// matrix, for Apple GPUs. Every lane adds the same products in the same order
// as in float_project, rough_head and rough_exact, so all bits are the same.

static inline float ap_half_word(device const uint *w, uint kind, uint at) {
    if (kind == 0u) return as_type<float>(w[at]);
    uint x = (w[at / 2u] >> (at % 2u * 16u)) & 65535u;
    return kind == 1u ? mn_widen(x) : as_type<float>(x << 16u);
}

// One SIMD group computes one output for up to eight rows. It reads the
// weights once for all of them.
AP_KERNEL(apple_float) {
    uint k = p[4], n = p[5], tiles = (n + 7u) / 8u;
    uint first = grid.x / tiles * 8u, col = grid.x % tiles * 8u + tid / 32u;
    if (first >= p[13] || col >= n) return;
    uint live = min(p[13] - first, 8u), from = p[0] + first * k;
    float sum[8];
    for (uint r = 0; r < 8u; ++r) sum[r] = 0.0f;
    for (uint j = lane; j < k; j += 32u) {
        float v = ap_half_word(w, p[7], col * k + j);
        for (uint r = 0; r < live; ++r)
            sum[r] = fma(v, as_type<float>(a[from + r * k + j]), sum[r]);
    }
    for (uint r = 0; r < live; ++r) {
        float x = sum[r];
        #pragma unroll
        for (ushort step = 1; step < 32; step *= 2) x += simd_shuffle_xor(x, step);
        if (lane == 0u) a[p[1] + (first + r) * p[6] + col] = as_type<uint>(p[12] != 0u ? mn_act(x) : x);
    }
}

// The input words of 128 codes are loaded once by the SIMD group and passed
// on by broadcast, for two columns per thread.
static inline float2 ap_rough(device uint *a, device const uint *w, constant const uint *p,
                              threadgroup float *s, uint2 column, uint tid, uint lane) {
    uint n = p[3];
    float2 acc = float2(0.0f);
    for (uint g = 0; g < n; ++g) {
        uint at0 = (column.x / 256u * n + g) * 2304u + tid, at1 = (column.y / 256u * n + g) * 2304u + tid;
        float4 mine = ap_float(a[p[0] + g * 32u + lane]);
        float2 dots = float2(0.0f);
        for (uint i = 0; i < 8u; ++i) {
            uint v0 = w[at0 + i * 256u], v1 = w[at1 + i * 256u];
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                float4 x = simd_broadcast(mine, ushort(i * 4u + j));
                dots += float2(dot(ap_float(v0 >> (j * 2u) & 0x03030303u), x), dot(ap_float(v1 >> (j * 2u) & 0x03030303u), x));
            }
        }
        uint e0 = w[at0 + 2048u], e1 = w[at1 + 2048u];
        float step = as_type<float>(a[p[1] + g * 4u]);
        float all = s[g];
        dots -= float2(float(e0 >> 16u), float(e1 >> 16u)) * all;
        acc = fma(dots, float2(mn_widen(e0 & 65535u), mn_widen(e1 & 65535u)) * step, acc);
    }
    return acc;
}

kernel void apple_rough_head(device uint *a [[buffer(0)]],
                             device const uint *w [[buffer(1)]],
                             constant const uint *p [[buffer(2)]],
                             uint3 grid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint3 size [[threads_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s[1024];
    uint gid = grid.x, dim = size.x, n = p[3];
    for (uint i = tid / 32u; i < n; i += 8u) {
        float x = mn_dot(a[p[0] + i * 32u + lane], 0x01010101u);
        #pragma unroll
        for (ushort step = 1; step < 32; step *= 2) x += simd_shuffle_xor(x, step);
        if (lane == 0u) s[i] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 c = gid * 512u + uint2(tid, tid + 256u);
    float2 score = ap_rough(a, w, p, s, c, tid, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = INFINITY;
    uint last = 0u;
    for (uint r = 0; r < 10u; ++r) {
        float best = -INFINITY;
        uint token = 262144u;
        if (rough_after(a, w, p, s, tid, gid, dim, score.x, c.x, top, last) != 0u) {
            best = score.x;
            token = c.x;
        }
        if (rough_after(a, w, p, s, tid, gid, dim, score.y, c.y, top, last) != 0u && score.y > best) {
            best = score.y;
            token = c.y;
        }
        last = rough_reduce(a, w, p, s, tid, gid, dim, best, token);
        top = rough_top(a, w, p, s, tid, gid, dim);
        if (tid == 0u) {
            a[p[2] + (gid * 10u + r) * 2u] = last;
            a[p[2] + (gid * 10u + r) * 2u + 1u] = as_type<uint>(top);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The exact score of one candidate from tiles of apple_packed.metal. A SIMD
// group of 32 threads is enough: the sum runs over the blocks in order.
AP_KERNEL(apple_rough_exact) {
    uint column = a[p[2] + grid.x], blocks = p[4];
    if (column >= 262144u) {
        if (tid == 0u) a[p[3] + grid.x] = 0x7fc00000u;
        return;
    }
    float sum = 0.0f;
    for (uint b = 0; b < blocks; b += 4u) {
        uint mine = b + lane / 8u;
        float x = 0.0f;
        device const uint *panel = w + (column / 64u * blocks + min(mine, blocks - 1u)) * AP_Q8;
        uint col = column % 64u;
        if (mine < blocks) x = mn_dot(panel[col * 8u + lane % 8u], a[p[0] + mine * 8u + lane % 8u]);
        #pragma unroll
        for (ushort step = 1; step < 8; step *= 2) x += simd_shuffle_xor(x, step);
        float scale = mn_scale(p[7], panel[512u + col / 2u] >> (col % 2u * 16u) & 65535u) * as_type<float>(a[p[1] + min(mine, blocks - 1u)]);
        #pragma unroll
        for (uint i = 0; i < 4u && b + i < blocks; ++i)
            sum = fma(simd_broadcast(x, ushort(i * 8u)), simd_broadcast(scale, ushort(i * 8u)), sum);
    }
    if (tid == 0u) a[p[3] + grid.x] = as_type<uint>(sum);
}

// [logits, bias, ids, probabilities, flash]. The ten best of 512 experts for
// one row, in one SIMD group. Lower experts win ties. The weights are added
// in the order of the experts, as in `route`.
kernel void apple_route(device uint *a [[buffer(0)]],
                        device const uint *w [[buffer(1)]],
                        constant const uint *p [[buffer(2)]],
                        uint3 grid [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint3 size [[threads_per_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s[1];
    uint gid = grid.x, dim = size.x, logits = p[0] + gid * 512u;
    float score[16];
    for (uint i = 0; i < 16u; ++i) score[i] = resid_score(a, w, p, s, tid, gid, dim, logits, lane + i * 32u);
    uint chosen[10];
    for (uint rank = 0; rank < 10u; ++rank) {
        float best = score[0];
        uint mine = 0u;
        for (uint i = 1; i < 16u; ++i) {
            if (score[i] > best) {
                best = score[i];
                mine = i;
            }
        }
        float top = simd_max(best);
        uint expert = simd_min(best == top ? lane + mine * 32u : 512u);
        // Real scores are finite.
        if (expert == lane + mine * 32u) score[mine] = -INFINITY;
        uint at = rank;
        for (; at > 0u && chosen[at - 1u] > expert; --at) chosen[at] = chosen[at - 1u];
        chosen[at] = expert;
    }
    float x = 0.0f;
    if (lane < 10u) x = resid_sigmoid(a, w, p, s, tid, gid, dim, as_type<float>(a[logits + chosen[lane]]));
    float total = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 10u; ++i) total += simd_broadcast(x, ushort(i));
    float scale = 3.16f / fmax(total, 6.103515625e-5f);
    if (lane < 10u) {
        a[p[2] + gid * 10u + lane] = chosen[lane];
        a[p[3] + gid * 10u + lane] = as_type<uint>(x * scale);
    }
}
