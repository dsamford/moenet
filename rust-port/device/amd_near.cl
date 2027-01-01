#if defined(__gfx1201__)
// Index scores and selection for long contexts, same picks as attn_find and
// attn_pick. amd_idx_near scores every key with FP16 queries, one matrix
// instruction for 16 queries by 16 keys. amd_idx_take finds the cutoff among
// these scores and calculates only those again, in the order of attn_find,
// whose rounding could put them on the other side of it.
// Own code. p[4..20] as for attn_find, p[21] and p[22] are the weight and bias
// of the key's layer norm. They bound the length of every key.
#define NEAR_WMMA(x, y, z) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12((x), (y), (z))

// ceil(rows / (128 / heads)) * ceil((position + rows) / 512) groups of 256.
// 4 or 8 heads, so 16 queries are 4 or 2 rows.
MN_ENTRY void amd_idx_near(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint tid = MN_LANE, lane = tid & 31u, wave = tid >> 5, c = lane & 15u, half_ = lane >> 4;
    uint heads = p[15], deep = 16u / heads, block = 8u * deep;
    uint blocks = (p[17] + block - 1u) / block, gid = (uint)get_group_id(0);
    uint first = gid % blocks * block, base = gid / blocks * 512u;
    uint rows = min(block, p[17] - first), limit = p[16] + first + rows, top = p[19];
    if (base >= limit || limit <= top) return;
    uint tiles = (rows + deep - 1u) / deep;
    __local uint query[8192];  // [query][128] as pairs of binary16
    __local float factor[128]; // weight and norm, undoes the query's scale

    // A power of two per query brings its largest value just below 2^15.
    for (uint t = 0u; t < tiles; ++t) {
        uint v = t * 16u + (tid >> 4);
        bool live = v < rows * heads;
        uint from = p[4] + ((first * heads) + v) * 128u + c * 8u;
        float4 x[2];
        float most = 0.0f;
#pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            x[i] = live ? as_float4(vload4(i, a + (live ? from : p[4]))) : (float4)(0.0f);
            most = fmax(most, fmax(fmax(fabs(x[i].s0), fabs(x[i].s1)), fmax(fabs(x[i].s2), fabs(x[i].s3))));
        }
        most = fmax(most, as_float(__builtin_amdgcn_update_dpp(0, as_int(most), 0x0b1, 15, 15, true)));
        most = fmax(most, as_float(__builtin_amdgcn_update_dpp(0, as_int(most), 0x04e, 15, 15, true)));
        most = fmax(most, as_float(__builtin_amdgcn_ds_swizzle(as_int(most), 0x101f)));
        most = fmax(most, as_float(__builtin_amdgcn_update_dpp(0, as_int(most), 0x128, 15, 15, true)));
        uint e = clamp(as_uint(most) >> 23, 15u, 254u);
        float scale = as_float((268u - e) << 23);
#pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            float4 y = x[i] * scale;
            uint2 pair = (uint2)((uint)as_ushort(convert_half_rte(y.s0)) | ((uint)as_ushort(convert_half_rte(y.s1)) << 16),
                                 (uint)as_ushort(convert_half_rte(y.s2)) | ((uint)as_ushort(convert_half_rte(y.s3)) << 16));
            vstore2(pair, i, query + v * 64u + c * 4u);
        }
        if (c == 0u) {
            float weight = live ? as_float(a[p[5] + (live ? first * heads + v : 0u)]) : 0.0f;
            factor[v] = weight * as_float((e - 14u) << 23) / sqrt(convert_float(heads * 128u));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint at = base + wave * 16u; at < min(base + 512u, limit); at += 128u) {
        uint col = at + c, word = p[8] + min(col, limit - 1u) * 64u + half_ * 4u;
        uint4 k[8];
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) k[j] = vload4(0, a + word + j * 8u);
        for (uint t = 0u; t < tiles; ++t) {
            float8 z = (float8)(0.0f);
#pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint4 q = vload4(0, query + (t * 16u + c) * 64u + half_ * 4u + j * 8u);
                z = NEAR_WMMA(as_half8(q), as_half8(k[j]), z);
            }
            // A lane has the eight queries 8*half_ .. +7 for its key.
            float sum[2] = {0.0f, 0.0f};
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                uint r = heads == 4u ? i >> 2 : 0u;
                sum[r] = fma(factor[t * 16u + half_ * 8u + i], fmax(z[i], 0.0f), sum[r]);
            }
            uint count = heads == 4u ? 2u : 1u;
            for (uint i = 0u; i < count; ++i) {
                uint r = t * deep + half_ * count + i, row = first + r, held = p[16] + row + 1u;
                if (r < rows && held > top && col < held) a[p[9] + row * p[18] + col] = as_uint(sum[i] + 0.0f);
            }
        }
    }
}
#undef NEAR_WMMA

// The exact score of one key, as attn_find calculates it.
static inline float near_exact(__global const uint *a, __private const uint *p, __local const float *panel, __local const float *weight,
                               uint col, uint lane) {
    float4 k;
    uint word = p[8] + col * 64u + lane / 2u, shift = 16u * (lane & 1u);
    k.s0 = mn_widen((a[word] >> shift) & 65535u);
    k.s1 = mn_widen((a[word + 16u] >> shift) & 65535u);
    k.s2 = mn_widen((a[word + 32u] >> shift) & 65535u);
    k.s3 = mn_widen((a[word + 48u] >> shift) & 65535u);
    float sum = 0.0f;
    for (uint h = 0u; h < p[15]; ++h) sum = fma(weight[h], amd_idx_dot(panel + h * 128u + lane, k), sum);
    return sum / sqrt(convert_float(p[15] * 128u)) + 0.0f;
}

static inline float near_sum(float x) {
    x += as_float(__builtin_amdgcn_update_dpp(0, as_int(x), 0x0b1, 15, 15, true));
    x += as_float(__builtin_amdgcn_update_dpp(0, as_int(x), 0x04e, 15, 15, true));
    x += as_float(__builtin_amdgcn_ds_swizzle(as_int(x), 0x101f));
    x += as_float(__builtin_amdgcn_update_dpp(0, as_int(x), 0x128, 15, 15, true));
    x += as_float(__builtin_amdgcn_ds_swizzle(as_int(x), 0x401f));
    return x;
}

#define NEAR_UNSURE 1024u

// One group per row, like amd_attn_pick.
MN_ENTRY void amd_idx_take(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint row = (uint)get_group_id(0), held = p[16] + row + 1u, top = p[19], heads = p[15];
    if (row >= p[17] || held <= top) return;
    uint tid = MN_LANE, lane = tid & 31u, wave = tid >> 5;
    uint span = ((held + 255u) / 256u) * 32u;
    uint start = wave * span, end = min(start + span, held);
    uint src = p[9] + row * p[18], dst = p[10] + row * top;
    __local uint bins[8][256];
    __local uint totals[16];
    __local uint chosen[2];
    __local float panel[1024]; // [head][128]
    __local float weight[8];
    __local float parts[64];   // [wave][head] twice, squares of error and value
    __local uint unsure[1024]; // positions near the cutoff
    __local uint exact[1024];  // and their exact scores as ordered keys
    __local uint count[1];

    // How far a score of amd_idx_near can be from the exact one: the rounding
    // of the query times the longest possible key, and 3e-5 of the product of
    // the lengths for all additions in both, several times the worst case.
    if (tid < heads) weight[tid] = as_float(a[p[5] + row * heads + tid]);
    if (tid == 0u) count[0] = 0u;
    float wide = tid < 128u ? fabs(as_float(a[p[21] + (tid & 127u)])) : 0.0f;
    float shift_ = tid < 128u ? as_float(a[p[22] + (tid & 127u)]) : 0.0f;
    for (uint h = 0u; h < heads; ++h) {
        float x = 0.0f, d = 0.0f;
        if (tid < 128u) {
            x = as_float(a[p[4] + (row * heads + h) * 128u + tid]);
            panel[h * 128u + tid] = x;
            d = fabs(x) < 65504.0f ? x - mn_widen(as_ushort(convert_half_rte(x))) : x * 0x1p-11f;
        }
        d = near_sum(d * d);
        x = near_sum(x * x);
        if (lane == 0u && wave < 4u) {
            parts[wave * 8u + h] = d;
            parts[32u + wave * 8u + h] = x;
        }
    }
    shift_ = near_sum(shift_ * shift_);
#pragma unroll
    for (uint d = 1u; d < 32u; d <<= 1) wide = fmax(wide, as_float(__builtin_amdgcn_ds_bpermute((lane ^ d) * 4u, as_int(wide))));
    if (lane == 0u) {
        totals[wave] = as_uint(wide);
        totals[8u + wave] = as_uint(shift_);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float longest = 0.0f, square = 0.0f, slack = 0.0f;
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        longest = fmax(longest, as_float(totals[i]));
        square += as_float(totals[8u + i]);
    }
    longest = (longest * 11.314f + sqrt(square)) * 1.01f;
    for (uint h = 0u; h < heads; ++h) {
        float d = parts[h] + parts[8u + h] + parts[16u + h] + parts[24u + h];
        float x = parts[32u + h] + parts[40u + h] + parts[48u + h] + parts[56u + h];
        slack += fabs(weight[h]) * (sqrt(d) * 1.01f + sqrt(x) * 3e-5f + 1e-6f);
    }
    slack *= longest * 2.0f / sqrt(convert_float(heads * 128u));
    barrier(CLK_LOCAL_MEM_FENCE);

    // The second round runs only if too many scores lie near the cutoff, for
    // example equal ones. It selects among exact scores of all keys.
    for (uint full = 0u; full < 2u; ++full) {
        if (full != 0u) {
            for (uint col = start; col < end; ++col) {
                float s = near_exact(a, p, panel, weight, col, lane);
                if (lane == 0u) a[src + col] = as_uint(s);
            }
            barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        }
        uint cutoff = 0u, mask = 0u, needed = top, above = 0u;
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint shift = 24u - pass * 8u;
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) bins[i][tid] = 0u;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint base = start; base < end; base += 32u) {
                uint col = base + lane;
                uint key = amd_idx_key(a[src + min(col, end - 1u)]);
                uint digit = col < end && (key & mask) == cutoff ? (key >> shift) & 255u : 256u;
                uint lead = (uint)__builtin_amdgcn_readfirstlane((int)digit);
                uint peers = amd_idx_vote(digit == lead, lane);
                if (digit < 256u && (lane == 0u || digit != lead)) atomic_add(&bins[wave][digit], lane == 0u ? popcount(peers) : 1u);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            uint bin = 255u - tid, number = 0u;
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) number += bins[i][bin];
            uint prefix = number;
#pragma unroll
            for (uint d = 1u; d < 32u; d <<= 1) {
                uint prev = as_uint(__builtin_amdgcn_ds_bpermute(((lane - d) & 31u) * 4u, as_int(prefix)));
                if (lane >= d) prefix += prev;
            }
            if (lane == 31u) totals[wave] = prefix;
            barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
            for (uint i = 0u; i < 8u; ++i)
                if (i < wave) prefix += totals[i];
            if (prefix - number < needed && needed <= prefix) {
                chosen[0] = bin;
                chosen[1] = needed - (prefix - number);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            uint digit = chosen[0];
            needed = chosen[1];
            cutoff |= digit << shift;
            mask |= 255u << shift;
            for (uint b = digit + 1u + lane; b < 256u; b += 32u) above += bins[wave][b];
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        uint greater = 0u, equal = 0u, earlier = (1u << lane) - 1u;
        if (full != 0u) {
            // Exact scores: ties go to the earlier positions.
#pragma unroll
            for (uint d = 1u; d < 32u; d <<= 1) above += as_uint(__builtin_amdgcn_ds_bpermute((lane ^ d) * 4u, as_int(above)));
            if (lane == 0u) {
                totals[wave] = above;
                totals[8u + wave] = bins[wave][cutoff & 255u];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                if (i < wave) {
                    greater += totals[i];
                    equal += totals[8u + i];
                }
            }
            for (uint base = start; base < end; base += 32u) {
                uint col = base + lane;
                uint key = amd_idx_key(a[src + min(col, end - 1u)]);
                uint high = amd_idx_vote(col < end && key > cutoff, lane);
                uint tied = amd_idx_vote(col < end && key == cutoff, lane);
                uint prior = equal + popcount(tied & earlier);
                if (col < end && (key > cutoff || (key == cutoff && prior < needed)))
                    a[dst + greater + popcount(high & earlier) + min(prior, needed)] = col;
                greater += popcount(high);
                equal += popcount(tied);
            }
            return;
        }

        float middle = as_float(cutoff >> 31 ? cutoff ^ 0x80000000u : ~cutoff);
        float high = middle + slack, low = middle - slack;
        uint sure = 0u;
        for (uint base = start; base < end; base += 32u) {
            uint col = base + lane;
            float s = as_float(a[src + min(col, end - 1u)]);
            sure += popcount(amd_idx_vote(col < end && s > high, lane));
            // Negated so that a slack that is not a number keeps every key.
            uint near = amd_idx_vote(col < end && !(s > high) && !(s < low), lane);
            if (near != 0u) {
                uint n = 0u;
                if (lane == 0u) n = atomic_add(&count[0], (uint)popcount(near));
                n = (uint)__builtin_amdgcn_readfirstlane((int)n) + popcount(near & earlier);
                if ((near >> lane & 1u) != 0u && n < NEAR_UNSURE) unsure[n] = col;
            }
        }
        if (lane == 0u) {
            totals[wave] = sure;
            totals[8u + wave] = 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint n = count[0];
        if (n > NEAR_UNSURE) continue;
        for (uint i = wave; i < n; i += 8u) {
            float s = near_exact(a, p, panel, weight, unsure[i], lane);
            if (lane == 0u) exact[i] = amd_idx_key(as_uint(s));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        needed = top;
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) needed -= totals[i];
        // Few enough to compare every pair. The result replaces the score.
        for (uint i = tid; i < n; i += 256u) {
            uint rank = 0u, key = exact[i], col = unsure[i];
            for (uint j = 0u; j < n; ++j) rank += (uint)(exact[j] > key || (exact[j] == key && unsure[j] < col));
            a[src + col] = rank < needed ? 0x7f800000u : 0xff800000u;
            if (rank < needed) atomic_add(&totals[8u + col / span], 1u);
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
#pragma unroll
        for (uint i = 0u; i < 8u; ++i)
            if (i < wave) greater += totals[i] + totals[8u + i];
        for (uint base = start; base < end; base += 32u) {
            uint col = base + lane;
            bool take = col < end && as_float(a[src + min(col, end - 1u)]) > high;
            uint votes = amd_idx_vote(take, lane);
            if (take) a[dst + greater + popcount(votes & earlier)] = col;
            greater += popcount(votes);
        }
        return;
    }
}
#undef NEAR_UNSURE
#endif
