#if defined(__gfx1201__)
// Attention of 16 heads over up to p[19] chosen positions in one launch, for
// the parameters of attn_score, without its scratch buffers. heads/16 groups
// per row. 16 heads by 16 positions is one matrix instruction, and so is the
// product of their 16 by 16 shares with 16 columns of the values.
//
// The softmax runs along: a wave keeps the largest score so far per head and
// rescales its sums when that grows. Wave i takes tiles i, i + 8, ... of 16
// positions, so a row gives the same bits in a batch of any size.
//
// Two roundings that attn_score and attn_value do not have: the query and the
// shares are binary16. K and V are binary16 in the cache already. With p[21]
// set, each is a sum of two binary16 numbers and keeps about 22 bits.
// Running softmax: a known technique, also used by Radiance. Own code.
#define ONLINE_ORDER() atomic_work_item_fence(CLK_LOCAL_MEM_FENCE, memory_order_acq_rel, memory_scope_sub_group)
#define ONLINE_WMMA(x, y, z) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12((x), (y), (z))

// Maximum or sum over the 16 lanes of a wave half, in increasing XOR order.
static inline __attribute__((always_inline)) float online_lane(float x, uint step) {
    if (step == 0u) return as_float(__builtin_amdgcn_update_dpp(0, as_int(x), 0x0b1, 15, 15, true));
    if (step == 1u) return as_float(__builtin_amdgcn_update_dpp(0, as_int(x), 0x04e, 15, 15, true));
    if (step == 2u) return as_float(__builtin_amdgcn_ds_swizzle(as_int(x), 0x101f));
    return as_float(__builtin_amdgcn_update_dpp(0, as_int(x), 0x128, 15, 15, true));
}

static inline __attribute__((always_inline)) bool online_any(bool x, uint lane) {
#if __has_builtin(__builtin_amdgcn_ballot_w32)
    return __builtin_amdgcn_ballot_w32(x) != 0u;
#else
    uint v = x ? 1u : 0u;
#pragma unroll
    for (uint d = 1u; d < 32u; d <<= 1) v |= as_uint(__builtin_amdgcn_ds_bpermute((lane ^ d) * 4u, as_int(v)));
    return v != 0u;
#endif
}

// The local memory holds four pairs of 16 heads or positions side by side, then
// the next four pairs. With the pairs of one head or position side by side, all
// lanes that read a matrix operand would wait for the same memory bank. The
// values are also read across, so each of four lines swaps its places with
// another constant.
static inline __attribute__((always_inline)) uint online_swap(uint line, uint item) { return item ^ ((line & 3u) * 2u); }

// The low halves of x and y, or the high ones.
#define ONLINE_LOW(x, y) __builtin_amdgcn_perm((y), (x), 0x05040100u)
#define ONLINE_HIGH(x, y) __builtin_amdgcn_perm((y), (x), 0x07060302u)

static inline uint online_pair(float x, float y) {
    return (uint)as_ushort(convert_half_rte(x)) | ((uint)as_ushort(convert_half_rte(y)) << 16);
}

MN_ENTRY void amd_attn_online(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint tid = MN_LANE, lane = tid & 31u, wave = tid >> 5, c = lane & 15u, half_ = lane >> 4;
    uint unit = (uint)get_group_id(0) * 16u, row = unit / p[14];
    if (row >= p[17]) return; // the launch may have idle groups
    uint held = p[16] + row + 1u, top = p[19], count = min(held, top);
    __local uint query[4096] __attribute__((aligned(16))); // [rest][32][head][4], pairs of binary16
    __local float back[16];    // undoes the query's scale
    __local ushort share[4096]; // [rest][wave][head][position]
    uint parts = p[21] != 0u ? 2u : 1u;
    __local uint area[4096] __attribute__((aligned(16)));  // values [wave][8][position][4] pairs, later sums [wave][head][32]
    __local float peaks[128];  // [wave][head]
    __local float sums[128];

    // A power of two per head brings its largest value just below 2^15, so
    // that no value overflows and small ones keep all bits of binary16.
    {
        uint from = p[0] + (unit + (tid >> 4)) * 256u + c * 16u;
        float4 x[4];
        float most = 0.0f;
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            x[i] = as_float4(vload4(i, a + from));
            most = fmax(most, fmax(fmax(fabs(x[i].s0), fabs(x[i].s1)), fmax(fabs(x[i].s2), fabs(x[i].s3))));
        }
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) most = fmax(most, online_lane(most, i));
        uint e = clamp(as_uint(most) >> 23, 15u, 254u);
        float scale = as_float((268u - e) << 23);
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            float4 y = x[i] * scale;
            uint2 near = (uint2)(online_pair(y.s0, y.s1), online_pair(y.s2, y.s3));
            uint to = ((c * 2u + (i >> 1)) * 16u + (tid >> 4)) * 4u + (i & 1u) * 2u;
            vstore2(near, 0, query + to);
            if (parts == 2u) {
                y -= (float4)(mn_widen(near.x & 65535u), mn_widen(near.x >> 16), mn_widen(near.y & 65535u), mn_widen(near.y >> 16));
                vstore2((uint2)(online_pair(y.s0, y.s1), online_pair(y.s2, y.s3)), 0, query + 2048u + to);
            }
        }
        if (c == 0u) back[tid >> 4] = as_float((e - 14u) << 23) * 0.0625f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // A lane has heads 8*half_ .. +7. In the scores its column is a position,
    // in the sums 16 pairs of value columns.
    float peak[8], total[8];
    float8 acc[16];
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        peak[i] = -INFINITY;
        total[i] = 0.0f;
    }
#pragma unroll
    for (uint i = 0u; i < 16u; ++i) acc[i] = (float8)(0.0f);

    for (uint first = wave * 16u; first < count; first += 128u) {
        // Past the end a lane repeats the last position with a share of zero.
        uint at = first + c, near = min(at, count - 1u);
        uint position = held <= top ? near : a[p[10] + row * top + near];
        uint word = position * 128u + half_ * 4u;
        __local const uint4 *ask = (__local const uint4 *)query + half_ * 16u + c;
        uint4 k[16], v[16];
#pragma unroll
        for (uint j = 0u; j < 16u; ++j) k[j] = vload4(0, a + p[6] + word + j * 8u);
        // Four sums of four steps each: one long chain of additions loses more.
        float8 score = (float8)(0.0f);
#pragma unroll
        for (uint g = 0u; g < 16u; g += 4u) {
            float8 sum = (float8)(0.0f);
#pragma unroll
            for (uint j = g; j < g + 4u; ++j) {
                sum = ONLINE_WMMA(as_half8(ask[j * 32u]), as_half8(k[j]), sum);
            }
            score += sum;
        }
        if (parts == 2u) {
            float8 sum = (float8)(0.0f);
#pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                sum = ONLINE_WMMA(as_half8(ask[512u + j * 32u]), as_half8(k[j]), sum);
            }
            score += sum;
        }

        float most[8];
        bool grew = false;
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            score[i] = at < count ? score[i] * back[half_ * 8u + i] : -INFINITY;
            most[i] = score[i];
#pragma unroll
            for (uint s = 0u; s < 4u; ++s) most[i] = fmax(most[i], online_lane(most[i], s));
            grew |= most[i] > peak[i];
        }
        if (online_any(grew, lane)) {
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                float next = fmax(peak[i], most[i]), r = exp(peak[i] - next);
                peak[i] = next;
                total[i] *= r;
#pragma unroll
                for (uint j = 0u; j < 16u; ++j) acc[j][i] *= r;
            }
        }
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float x = exp(score[i] - peak[i]);
            total[i] += x;
            // The rest counts 2^10 times, so that it keeps its bits.
            uint to = wave * 256u + (half_ * 8u + i) * 16u + c;
            ushort near = as_ushort(convert_half_rte(x));
            share[to] = near;
            if (parts == 2u) share[2048u + to] = as_ushort(convert_half_rte((x - mn_widen(near)) * 1024.0f));
        }
#pragma unroll
        for (uint j = 0u; j < 16u; ++j) v[j] = vload4(0, a + p[7] + word + j * 8u);
        ONLINE_ORDER();
        half8 part = as_half8(vload8(0, share + wave * 256u + c * 16u + half_ * 8u));
        half8 rest = part;
        if (parts == 2u) rest = as_half8(vload8(0, share + 2048u + wave * 256u + c * 16u + half_ * 8u));
#pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            __local uint *mine = area + wave * 512u;
            __local uint4 *to = (__local uint4 *)mine + half_ * 16u;
            __local const uint *from = mine + (c >> 2) * 64u + half_ * 32u + (c & 3u);
#pragma unroll
            for (uint j = 0u; j < 4u; ++j) to[j * 32u + online_swap(j * 2u + half_, c)] = v[b * 4u + j];
            ONLINE_ORDER();
#pragma unroll
            for (uint g = 0u; g < 2u; ++g) {
                uint u[8];
#pragma unroll
                for (uint j = 0u; j < 8u; ++j) u[j] = from[g * 256u + online_swap(c >> 2, j & 6u) * 4u + (j & 1u) * 4u];
                uint4 even = (uint4)(ONLINE_LOW(u[0], u[1]), ONLINE_LOW(u[2], u[3]), ONLINE_LOW(u[4], u[5]), ONLINE_LOW(u[6], u[7]));
                uint4 odd = (uint4)(ONLINE_HIGH(u[0], u[1]), ONLINE_HIGH(u[2], u[3]), ONLINE_HIGH(u[4], u[5]), ONLINE_HIGH(u[6], u[7]));
                acc[b * 4u + g * 2u] = ONLINE_WMMA(part, as_half8(even), acc[b * 4u + g * 2u]);
                acc[b * 4u + g * 2u + 1u] = ONLINE_WMMA(part, as_half8(odd), acc[b * 4u + g * 2u + 1u]);
                if (parts == 2u) {
                    acc[b * 4u + g * 2u] += ONLINE_WMMA(rest, as_half8(even), (float8)(0.0f)) * 0x1p-10f;
                    acc[b * 4u + g * 2u + 1u] += ONLINE_WMMA(rest, as_half8(odd), (float8)(0.0f)) * 0x1p-10f;
                }
            }
            ONLINE_ORDER();
        }
    }

    // Put the waves together in order, each with the weight of its peak.
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
#pragma unroll
        for (uint s = 0u; s < 4u; ++s) total[i] += online_lane(total[i], s);
        if (c == 0u) {
            peaks[wave * 16u + half_ * 8u + i] = peak[i];
            sums[wave * 16u + half_ * 8u + i] = total[i];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float weight[8];
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        float most = -INFINITY;
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) most = fmax(most, peaks[j * 16u + half_ * 8u + i]);
        weight[i] = exp(peak[i] - most);
    }
    float most = -INFINITY, divide = 0.0f;
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) most = fmax(most, peaks[j * 16u + (tid >> 4)]);
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) divide += sums[j * 16u + (tid >> 4)] * exp(peaks[j * 16u + (tid >> 4)] - most);
    divide = 1.0f / divide;
#pragma unroll
    for (uint b = 0u; b < 8u; ++b) { // 32 value columns each
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float2 x = (float2)(acc[b * 2u][i], acc[b * 2u + 1u][i]) * weight[i];
            vstore2(as_uint2(x), 0, area + wave * 512u + (half_ * 8u + i) * 32u + c * 2u);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float2 y = (float2)(0.0f);
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) y += as_float2(vload2(0, area + j * 512u + tid * 2u));
        vstore2(as_uint2(y * divide), 0, a + p[13] + (unit + (tid >> 4)) * 256u + b * 32u + c * 2u);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// The same for a card that holds 8 of the 16 heads, one group per row. Slots
// 0..7 hold the heads' large parts and slots 8..15 their small parts. So one
// matrix instruction takes both, and the halves of a wave add their results.
// Always with both parts of every number. The sums start from zero in every
// tile, and the largest share is 2^15 instead of 1.
#define ONLINE_SHARE(x, i) as_float(__builtin_amdgcn_update_dpp(0, as_int(x), 0x150 + (i), 15, 15, true))
#define ONLINE_ACROSS(x) as_float(__builtin_amdgcn_permlanex16(0, as_uint(x), 0x76543210u, 0xfedcba98u, false, false))
// Keeps the additions in this order. Without it the compiler holds all sixteen
// products at once and runs out of registers.
#ifndef ONLINE_KEEP
#define ONLINE_KEEP(x) __asm__ volatile("" : "+v"(x))
#endif

MN_ENTRY void amd_attn_half(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    __local uint query[2048] __attribute__((aligned(16)));   // [32][slot][4], pairs of binary16
    __local float back[16];                                  // undoes the query's scale
    __local ushort share[2048] __attribute__((aligned(16))); // [wave][slot][position]
    __local uint area[4096] __attribute__((aligned(16)));    // values [wave][8][position][4] pairs, later sums [wave][slot][32]
    __local float peaks[128];                                // [wave][slot]
    __local float sums[128];
    uint tid = MN_LANE, lane = tid & 31u, wave = tid >> 5, c = lane & 15u, half_ = lane >> 4;
    uint unit = (uint)get_group_id(0) * 8u, row = unit / p[14];
    if (row >= p[17]) return; // the launch may have idle groups
    uint held = p[16] + row + 1u, top = p[19], count = min(held, top);

    // A power of two per head brings its largest value just below 2^15, so
    // that no value overflows and small ones keep all bits of binary16.
    {
        uint slot = tid >> 4, from = p[0] + (unit + (slot & 7u)) * 256u + c * 16u;
        float4 x[4];
        float most = 0.0f;
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            x[i] = as_float4(vload4(i, a + from));
            most = fmax(most, fmax(fmax(fabs(x[i].s0), fabs(x[i].s1)), fmax(fabs(x[i].s2), fabs(x[i].s3))));
        }
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) most = fmax(most, online_lane(most, i));
        uint e = clamp(as_uint(most) >> 23, 15u, 254u);
        float scale = as_float((268u - e) << 23);
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            float4 y = x[i] * scale;
            uint2 near = (uint2)(online_pair(y.s0, y.s1), online_pair(y.s2, y.s3));
            if (slot >= 8u) {
                y -= (float4)(mn_widen(near.x & 65535u), mn_widen(near.x >> 16), mn_widen(near.y & 65535u), mn_widen(near.y >> 16));
                near = (uint2)(online_pair(y.s0, y.s1), online_pair(y.s2, y.s3));
            }
            uint to = ((c * 2u + (i >> 1)) * 16u + slot) * 4u + (i & 1u) * 2u;
            vstore2(near, 0, query + to);
        }
        if (c == 0u) back[tid >> 4] = as_float((e - 14u) << 23) * 0.0625f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // A lane has heads 8*half_ .. +7. In the scores its column is a position,
    // in the sums 16 pairs of value columns.
    float peak[8], total[8], crest = -INFINITY; // crest: the peak of slot c % 8
    float8 acc[16];
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        peak[i] = -INFINITY;
        total[i] = 0.0f;
    }
#pragma unroll
    for (uint i = 0u; i < 16u; ++i) acc[i] = (float8)(0.0f);

    for (uint first = wave * 16u; first < count; first += 128u) {
        // Past the end a lane repeats the last position with a share of zero.
        uint at = first + c, near = min(at, count - 1u);
        uint position = held <= top ? near : a[p[10] + row * top + near];
        uint word = position * 128u + half_ * 4u;
        __global const uint *keys = a + (p[6] + word), *values = a + (p[7] + word);
        __local const uint4 *ask = (__local const uint4 *)query + half_ * 16u + c;
        uint4 k[16], v[16];
#pragma unroll
        for (uint j = 0u; j < 16u; ++j) k[j] = vload4(0, keys + j * 8);
        // Four sums of four steps each: one long chain of additions loses more.
        float8 score = (float8)(0.0f);
#pragma unroll
        for (uint g = 0u; g < 16u; g += 4u) {
            float8 sum = (float8)(0.0f);
#pragma unroll
            for (uint j = g; j < g + 4u; ++j) {
                sum = ONLINE_WMMA(as_half8(ask[j * 32u]), as_half8(k[j]), sum);
            }
            score += sum;
        }
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) score[i] += ONLINE_ACROSS(score[i]);
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) score[i] = at < count ? score[i] * back[half_ * 8u + i] : -INFINITY;
        // The largest score of all 8 heads in one tree. Each step halves the
        // heads that a lane works on, and lane c ends with head c % 8.
        float four[4], two[2];
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            bool odd = (c & 1u) != 0u;
            four[i] = fmax(odd ? score[i * 2u + 1u] : score[i * 2u], online_lane(odd ? score[i * 2u] : score[i * 2u + 1u], 0u));
        }
#pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            bool odd = (c & 2u) != 0u;
            two[i] = fmax(odd ? four[i * 2u + 1u] : four[i * 2u], online_lane(odd ? four[i * 2u] : four[i * 2u + 1u], 1u));
        }
        bool odd = (c & 4u) != 0u;
        float high = fmax(odd ? two[1] : two[0], online_lane(odd ? two[0] : two[1], 2u));
        high = fmax(high, online_lane(high, 3u));
        if (online_any(high > crest, lane)) {
            crest = fmax(crest, high);
            float most[8] = {ONLINE_SHARE(crest, 0), ONLINE_SHARE(crest, 1), ONLINE_SHARE(crest, 2), ONLINE_SHARE(crest, 3),
                             ONLINE_SHARE(crest, 4), ONLINE_SHARE(crest, 5), ONLINE_SHARE(crest, 6), ONLINE_SHARE(crest, 7)};
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                float next = most[i], r = native_exp(peak[i] - next);
                peak[i] = next;
                total[i] *= r;
#pragma unroll
                for (uint j = 0u; j < 16u; ++j) acc[j][i] *= r;
            }
        }
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            // The largest share is 2^15, so that the rest keeps its bits.
            float x = native_exp(score[i] - peak[i]) * 0x1p15f;
            total[i] += x;
            uint to = wave * 256u + (half_ * 8u + i) * 16u + c;
            ushort near = as_ushort(convert_half_rte(x));
            if (half_ != 0u) near = as_ushort(convert_half_rte(x - mn_widen(near)));
            share[to] = near;
        }
#pragma unroll
        for (uint j = 0u; j < 16u; ++j) v[j] = vload4(0, values + j * 8u);
        ONLINE_ORDER();
        half8 part = as_half8(vload8(0, share + wave * 256u + c * 16u + half_ * 8u));
#pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            __local uint *mine = area + wave * 512u;
            __local uint4 *to = (__local uint4 *)mine + half_ * 16u;
            __local const uint *from = mine + (c >> 2) * 64u + half_ * 32u + (c & 3u);
#pragma unroll
            for (uint j = 0u; j < 4u; ++j) to[j * 32u + online_swap(j * 2u + half_, c)] = v[b * 4u + j];
            ONLINE_ORDER();
#pragma unroll
            for (uint g = 0u; g < 2u; ++g) {
                uint u[8];
#pragma unroll
                for (uint j = 0u; j < 8u; ++j) u[j] = from[g * 256u + online_swap(c >> 2, j & 6u) * 4u + (j & 1u) * 4u];
                uint4 even = (uint4)(ONLINE_LOW(u[0], u[1]), ONLINE_LOW(u[2], u[3]), ONLINE_LOW(u[4], u[5]), ONLINE_LOW(u[6], u[7]));
                uint4 odd = (uint4)(ONLINE_HIGH(u[0], u[1]), ONLINE_HIGH(u[2], u[3]), ONLINE_HIGH(u[4], u[5]), ONLINE_HIGH(u[6], u[7]));
                // From zero, small shares first: only one rounding per tile at
                // the size of the whole sum.
                float8 x = (float8)(0.0f);
                x = ONLINE_WMMA(part, as_half8(even), x);
                acc[b * 4u + g * 2u] += x;
                ONLINE_KEEP(acc[b * 4u + g * 2u]);
                ONLINE_KEEP(odd);
                x = (float8)(0.0f);
                x = ONLINE_WMMA(part, as_half8(odd), x);
                acc[b * 4u + g * 2u + 1u] += x;
                ONLINE_KEEP(acc[b * 4u + g * 2u + 1u]);
            }
            ONLINE_ORDER();
        }
    }

    // Put the waves together in order, each with the weight of its peak.
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
#pragma unroll
        for (uint s = 0u; s < 4u; ++s) total[i] += online_lane(total[i], s);
        if (c == 0u) {
            peaks[wave * 16u + half_ * 8u + i] = peak[i];
            sums[wave * 16u + half_ * 8u + i] = total[i];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float weight[8];
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        float most = -INFINITY;
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) most = fmax(most, peaks[j * 16u + half_ * 8u + i]);
        weight[i] = exp(peak[i] - most);
    }
    float most = -INFINITY, divide = 0.0f;
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) most = fmax(most, peaks[j * 16u + (tid >> 4)]);
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) divide += sums[j * 16u + (tid >> 4)] * exp(peaks[j * 16u + (tid >> 4)] - most);
    divide = 1.0f / divide;
#pragma unroll
    for (uint b = 0u; b < 8u; ++b) { // 32 value columns each
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float2 x = (float2)(acc[b * 2u][i], acc[b * 2u + 1u][i]) * weight[i];
            vstore2(as_uint2(x), 0, area + wave * 512u + (half_ * 8u + i) * 32u + c * 2u);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float2 y = (float2)(0.0f);
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) y += as_float2(vload2(0, area + j * 512u + tid * 2u));
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) y += as_float2(vload2(0, area + j * 512u + (tid & 127u) * 2u + 256u));
        if (tid < 128u) vstore2(as_uint2(y * divide), 0, a + p[13] + (unit + (tid >> 4)) * 256u + b * 32u + c * 2u);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
#undef ONLINE_ORDER
#undef ONLINE_SHARE
#undef ONLINE_ACROSS
#undef ONLINE_WMMA
#endif
