// Products with BF16 weights and the choice of the experts.
#if defined(__gfx1201__)
// The weights are K consecutive BF16 values per column. Every sum below that
// is written has the operations of float_project in the same order: lane l adds
// K = l + 32 * i in increasing i, then mn_sum adds the lanes.
static inline float gate_wide(uint word, uint k) {
    return as_float((word >> (16u * (k & 1u))) << 16u);
}

// Up to 32 rows. Four waves per group, each with one column of four rows, so
// that a few columns still spread over the card.
MN_ENTRY void amd_float_rows(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint tid = MN_LANE, gid = (uint)get_group_id(0), lane = tid & 31u;
    uint k = p[4], tiles = p[5] / 4u, rows = p[13];
    uint col = gid % tiles * 4u + (tid >> 5), row = gid / tiles * 4u;
    if (row >= rows) return; // the launch may have idle groups
    uint src = p[0] + lane;
    uint x0 = src + row * k;
    uint x1 = src + min(row + 1u, rows - 1u) * k;
    uint x2 = src + min(row + 2u, rows - 1u) * k;
    uint x3 = src + min(row + 3u, rows - 1u) * k;
    uint gate = (col * k + lane) / 2u;
    float4 acc = (float4)(0.0f);
    for (uint base = 0u; base < k; base += 128u) {
#pragma unroll
        for (uint stripe = 0u; stripe < 4u; ++stripe) {
            uint j = base + stripe * 32u;
            float value = gate_wide(w[gate + j / 2u], lane);
            float4 input = as_float4((uint4)(a[x0 + j], a[x1 + j], a[x2 + j], a[x3 + j]));
            acc = fma((float4)(value), input, acc);
        }
    }
    // mn_sum exchanges inside a wave. All lanes must reach every sum.
    __local float *s = 0;
    float y0 = mn_sum(acc.s0, tid, s);
    float y1 = mn_sum(acc.s1, tid, s);
    float y2 = mn_sum(acc.s2, tid, s);
    float y3 = mn_sum(acc.s3, tid, s);
    if (lane == 0u) {
        uint dst = p[1] + row * p[6] + col;
        a[dst] = as_uint(y0);
        if (row + 1u < rows) a[dst + p[6]] = as_uint(y1);
        if (row + 2u < rows) a[dst + p[6] * 2u] = as_uint(y2);
        if (row + 3u < rows) a[dst + p[6] * 3u] = as_uint(y3);
    }
}

// More rows: 16 columns by 32 rows per group, 8 by 8 per wave, as in
// amd_router_wide.
MN_ENTRY void amd_float_wide(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    __local float input[2][1024]; // [step][row][32]
    uint tid = MN_LANE, lane = tid & 31u, wave = tid >> 5, gid = (uint)get_group_id(0);
    uint k = p[4], rows = p[13], tiles = p[5] / 16u, steps = k / 32u;
    uint first = gid / tiles * 32u, left = gid % tiles * 16u;
    if (first >= rows) return; // the launch may have idle groups
    uint from = p[0] + min(first + (tid >> 3), rows - 1u) * k + (tid & 7u) * 4u;
    uint column = left + (wave & 1u) * 8u, band = (wave >> 1) * 8u;
    uint gate = (column * k + lane) / 2u;
    float8 acc[8]; // [row][column]
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) acc[i] = (float8)(0.0f);
    vstore4(as_float4(vload4(0, a + from)), tid, input[0]);
    uint4 ahead = vload4(0, a + from + min(1u, steps - 1u) * 32u);
#pragma clang loop unroll(disable)
    for (uint s = 0u; s < steps; ++s) {
        uint t = s & 1u;
        uint weight[8];
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) weight[i] = w[gate + i * (k / 2u) + s * 16u];
        barrier(CLK_LOCAL_MEM_FENCE);
        vstore4(as_float4(ahead), tid, input[t ^ 1u]);
        ahead = vload4(0, a + from + min(s + 2u, steps - 1u) * 32u);
        float value[8];
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) value[i] = gate_wide(weight[i], lane);
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            float x = input[t][(band + r) * 32u + lane];
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) acc[r][i] = fma(value[i], x, acc[r][i]);
        }
    }
    __local float *s = 0;
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        uint row = first + band + r;
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float y = mn_sum(acc[r][i], tid, s);
            if (lane == 0u && row < rows) a[p[1] + row * p[6] + column + i] = as_uint(y);
        }
    }
}

// The choice of ten experts needs few of the 512 sums exactly. The first
// launch gives all of them from inputs rounded to BF16, 64 rows by 64 columns
// per group. amd_gate_pick bounds their error, finds every expert that could
// belong to the ten, and computes those as float_project does. The first two
// of a row's ten words for the IDs carry the sums for that bound.
static inline uint gate_narrow(float x) {
    uint v = as_uint(x);
    return (v + 0x7fffu + ((v >> 16) & 1u)) >> 16;
}
static inline uint gate_pair(float x, float y) {
    return gate_narrow(x) | (gate_narrow(y) << 16);
}
#define GATE_WMMA(x, y, z) \
    __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(as_short8(x), as_short8(y), (z))
#define GATE_PITCH 18u // words, not a power of two: spreads rows over banks

MN_ENTRY void amd_gate_near(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    __local uint input[2][64u * GATE_PITCH]; // [step][row][32 BF16]
    uint tid = MN_LANE, lane = tid & 31u, c = lane & 15u, h = lane >> 4, gid = (uint)get_group_id(0);
    uint k = p[4], rows = p[13], steps = k / 32u;
    uint first = gid / 8u * 64u, column = gid % 8u * 64u + ((tid >> 5) & 3u) * 16u, band = (tid >> 7) * 32u;
    if (first >= rows) return; // the launch may have idle groups
    uint own = tid >> 2, part = tid & 3u;
    uint from = p[0] + min(first + own, rows - 1u) * k + part * 8u;
    uint gate = (column + c) * (k / 2u) + h * 4u;
#define GATE_FETCH(s) as_float8(vload8(0, a + from + (s) * 32u))
#define GATE_PUT(t, x) \
    vstore4((uint4)(gate_pair(x[0], x[1]), gate_pair(x[2], x[3]), gate_pair(x[4], x[5]), gate_pair(x[6], x[7])), \
        0, input[t] + own * GATE_PITCH + part * 4u)
    float8 acc[2];
#pragma unroll
    for (uint j = 0u; j < 2u; ++j) acc[j] = (float8)(0.0f);
    // The first column group also measures the rounding of its inputs.
    float8 lost8 = (float8)(0.0f), size8 = (float8)(0.0f);
#define GATE_MEASURE(x) \
    if (gid % 8u == 0u) { \
        _Pragma("unroll") for (uint i = 0u; i < 8u; ++i) { \
            float d = x[i] - as_float(gate_narrow(x[i]) << 16); \
            lost8[i] = fma(d, d, lost8[i]); \
            size8[i] = fma(x[i], x[i], size8[i]); \
        } \
    }
    float8 x = GATE_FETCH(0u);
    GATE_MEASURE(x)
    GATE_PUT(0u, x);
    x = GATE_FETCH(min(1u, steps - 1u));
    uint4 now[2], next[2];
#pragma unroll
    for (uint b = 0u; b < 2u; ++b) {
        now[b] = vload4(0, w + gate + b * 8u);
        next[b] = vload4(0, w + gate + b * 8u + min(1u, steps - 1u) * 16u);
    }
#pragma clang loop unroll(disable)
    for (uint s = 0u; s < steps; ++s) {
        uint t = s & 1u, after = min(s + 2u, steps - 1u);
        barrier(CLK_LOCAL_MEM_FENCE);
        GATE_PUT(t ^ 1u, x);
        if (s + 1u < steps) GATE_MEASURE(x)
        x = GATE_FETCH(after);
#pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            __local const uint *row = input[t] + (band + j * 16u + c) * GATE_PITCH + h * 4u;
#pragma unroll
            for (uint b = 0u; b < 2u; ++b) acc[j] = GATE_WMMA(now[b], vload4(0, row + b * 8u), acc[j]);
        }
#pragma unroll
        for (uint b = 0u; b < 2u; ++b) {
            now[b] = next[b];
            next[b] = vload4(0, w + gate + b * 8u + after * 16u);
        }
    }
#undef GATE_FETCH
#undef GATE_PUT
#undef GATE_MEASURE
    if (gid % 8u == 0u) {
        // Lanes 4r to 4r + 3 of a wave hold parts of one row.
        __local float *l = 0;
        float2 sum = (float2)(0.0f);
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) sum += (float2)(lost8[i], size8[i]);
#pragma unroll
        for (uint mask = 1u; mask < 4u; mask <<= 1)
            sum += (float2)(mn_xor(sum.s0, mask, tid, l), mn_xor(sum.s1, mask, tid, l));
        if (part == 0u && first + own < rows) {
            a[p[2] + (first + own) * 10u] = as_uint(sum.s0);
            a[p[2] + (first + own) * 10u + 1u] = as_uint(sum.s1);
        }
    }
#pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
        uint row = first + band + j * 16u + c;
        if (row < rows) vstore8(as_uint8(acc[j]), 0, a + p[1] + row * 512u + column + h * 8u);
    }
}

// The best of a lane's scores over the wave, the lower ID on a tie.
static inline __attribute__((always_inline)) float gate_best(
    __private const float *scores, uint tid, __private uint *winner) {
    float score = scores[0];
    uint expert = tid;
#pragma unroll
    for (uint i = 1u; i < 16u; ++i) {
        if (scores[i] > score) {
            score = scores[i];
            expert = tid + i * 32u;
        }
    }
    __local float *s = 0;
#pragma unroll
    for (uint mask = 1u; mask < 32u; mask <<= 1) {
        float other = mn_xor(score, mask, tid, s);
        uint peer = as_uint(__builtin_amdgcn_ds_bpermute((tid ^ mask) * 4u, as_int(expert)));
        if (other > score || (other == score && peer < expert)) {
            score = other;
            expert = peer;
        }
    }
    *winner = expert;
    return score;
}

// The sums of up to four experts as float_project computes them, 16 steps of K
// per round trip to memory.
static inline __attribute__((always_inline)) float4 gate_exact(
    __global const uint *a, __global const uint *w, uint src, uint4 expert, uint k, uint tid) {
    uint lane = tid & 31u;
    uint4 gate = (expert * k + lane) / 2u;
    float4 acc = (float4)(0.0f);
#pragma clang loop unroll(disable)
    for (uint base = 0u; base < k; base += 512u) {
        uint4 v[16];
        float x[16];
#pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            x[i] = as_float(a[src + lane + base + i * 32u]);
            uint at = base / 2u + i * 16u;
            v[i] = (uint4)(w[gate.s0 + at], w[gate.s1 + at], w[gate.s2 + at], w[gate.s3 + at]);
        }
#pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            float4 value = (float4)(gate_wide(v[i].s0, lane), gate_wide(v[i].s1, lane), gate_wide(v[i].s2, lane), gate_wide(v[i].s3, lane));
            acc = fma(value, (float4)(x[i]), acc);
        }
    }
    __local float *s = 0;
    return (float4)(mn_sum(acc.s0, tid, s), mn_sum(acc.s1, tid, s), mn_sum(acc.s2, tid, s), mn_sum(acc.s3, tid, s));
}

// [input, logits, ids, probabilities, K, bias, flash]. The norms of the 512
// columns follow their weights.
// Four waves per row. The first one chooses, and there a lane holds experts
// lane + 32 * i. All four compute the exact sums.
MN_ENTRY void amd_gate_pick(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint tid = MN_LANE, gid = (uint)get_group_id(0), dim = MN_WIDTH, k = p[4];
    uint src = p[0] + gid * k, logits = p[1] + gid * 512u, ids = p[2] + gid * 10u, weights = p[3] + gid * 10u;
    uint q[5]; // the parameters of resid_score
    q[0] = logits;
    q[1] = p[5];
    q[2] = ids;
    q[3] = weights;
    q[4] = p[6];
    __local float ordered[10];
    __local uint list[512];
    __local float exact[512];
    __local uint found[1];
    __local float *s = 0;
    const float least = -as_float(0x7f800000u);

    if (tid < 32u) {
        // |w * dx| <= |w| * |dx| for the rounded input. The second part allows
        // every addition of both sums an error of 2^-23 of the largest sum.
        float lost = as_float(a[ids]), size = as_float(a[ids + 1u]);
        float error = 1.001f * (MN_SQRT(lost) + ((float)(k) * 0x1p-23f + 0x1p-17f) * MN_SQRT(size));

        // Ten experts score at least `limit`, so the ten best do as well.
        float low[16], high[16];
#pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            float y = as_float(a[logits + tid + i * 32u]), e = error * as_float(w[256u * k + tid + i * 32u]), lo = y - e, hi = y + e;
            float add = as_float(a[q[1] + tid + i * 32u]);
            if (q[4] == 0u) {
                lo = resid_sigmoid(a, w, q, ordered, tid, gid, dim, lo) - 0x1p-20f;
                hi = resid_sigmoid(a, w, q, ordered, tid, gid, dim, hi) + 0x1p-20f;
            }
            low[i] = fmax(lo + add, -0x1.fffffep127f);
            high[i] = hi + add;
        }
        float limit = 0.0f;
#pragma clang loop unroll(disable)
        for (uint rank = 0u; rank < 10u; ++rank) {
            uint expert;
            limit = gate_best(low, tid, &expert);
#pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                if (expert == tid + i * 32u) low[i] = least;
            }
        }
        // The sum with the bias rounds as well. Keep a score that is not a number.
        limit -= fabs(limit) * 0x1p-20f;
        uint mine = 0u;
#pragma unroll
        for (uint i = 0u; i < 16u; ++i) mine |= (uint)(!(high[i] < limit)) << i;

        uint before = 0u, total = popcount(mine);
#pragma unroll
        for (uint mask = 1u; mask < 32u; mask <<= 1) {
            uint other = as_uint(__builtin_amdgcn_ds_bpermute((tid ^ mask) * 4u, as_int(total)));
            if ((tid & mask) != 0u) before += other;
            total += other;
        }
#pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            exact[tid + i * 32u] = least;
            if (((mine >> i) & 1u) != 0u) list[before++] = tid + i * 32u;
        }
        if (tid == 0u) found[0] = total;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint total = found[0];
    for (uint at = (tid >> 5) * 4u; at < total; at += 16u) {
        uint4 expert = (uint4)(list[at], list[min(at + 1u, total - 1u)], list[min(at + 2u, total - 1u)], list[min(at + 3u, total - 1u)]);
        float4 y = gate_exact(a, w, src, expert, k, tid);
        if ((tid & 31u) < 4u && at + (tid & 31u) < total) exact[expert[tid & 31u]] = y[tid & 31u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid >= 32u) return;
    float scores[16];
#pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        float y = exact[tid + i * 32u];
        float z = q[4] == 0u ? resid_sigmoid(a, w, q, ordered, tid, gid, dim, y) : y;
        z = fmax(z + as_float(a[q[1] + tid + i * 32u]), -0x1.fffffep127f);
        scores[i] = y == least ? least : z;
    }

    // From here on as amd_route.
    uint winner = 0u;
#pragma clang loop unroll(disable)
    for (uint rank = 0u; rank < 10u; ++rank) {
        uint expert;
        gate_best(scores, tid, &expert);
        if (tid == rank) winner = expert;
#pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            if (expert == tid + i * 32u) scores[i] = least;
        }
    }
    uint slot = 0u;
#pragma unroll
    for (uint i = 0u; i < 10u; ++i) {
        uint other = as_uint(__builtin_amdgcn_ds_bpermute(i * 4u, as_int(winner)));
        slot += other < winner;
    }
    if (tid < 10u) {
        a[ids + slot] = winner;
        ordered[slot] = resid_sigmoid(a, w, q, ordered, tid, gid, dim, exact[winner]);
    }
    // Only this wave is left and only it uses `ordered`.
    atomic_work_item_fence(CLK_LOCAL_MEM_FENCE, memory_order_acq_rel, memory_scope_sub_group);
    if (tid < 10u) {
        float sum = 0.0f;
#pragma unroll
        for (uint i = 0u; i < 10u; ++i) sum += ordered[i];
        float scale = 3.16f / fmax(sum, 0x1p-14f);
        a[weights + tid] = as_uint(ordered[tid] * scale);
    }
}
#undef GATE_WMMA
#undef GATE_PITCH
#endif
