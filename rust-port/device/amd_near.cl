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
// 4 or 8 heads, so 16 queries are 4 or 2 rows. Each half of a group takes 256
// keys, and each of its four waves 32 queries. They stay in registers: reading
// them from local memory for every 16 keys took most of the time.
MN_ENTRY void amd_idx_near(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint tid = MN_LANE, lane = tid & 31u, wave = tid >> 5, c = lane & 15u, half_ = lane >> 4;
    uint heads = p[15], deep = 16u / heads, block = 8u * deep;
    uint blocks = (p[17] + block - 1u) / block, gid = (uint)get_group_id(0);
    uint first = gid % blocks * block + (wave & 3u) * 2u * deep, top = p[19];
    uint base = gid / blocks * 512u + (wave >> 2) * 256u;
    if (first >= p[17]) return;
    uint rows = min(2u * deep, p[17] - first), limit = p[16] + first + rows;
    if (base >= limit || limit <= top) return;
    // A power of two per query brings its largest value just below 2^15.
    uint4 q[2][8];
    float factor[2][8]; // weight and norm, undoes the query's scale
#pragma unroll
    for (uint t = 0u; t < 2u; ++t) {
        uint v = t * 16u + c;
        bool live = v < rows * heads;
        uint from = p[4] + (live ? (first * heads + v) * 128u : 0u) + half_ * 8u;
        float8 x[8];
        float most = 0.0f;
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            x[j] = live ? as_float8(vload8(0, a + from + j * 16u)) : (float8)(0.0f);
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) most = fmax(most, fabs(x[j][i]));
        }
        most = fmax(most, as_float(__builtin_amdgcn_ds_bpermute((lane ^ 16u) * 4u, as_int(most))));
        uint e = clamp(as_uint(most) >> 23, 15u, 254u);
        float scale = as_float((268u - e) << 23);
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            float8 y = x[j] * scale;
            uint4 z;
#pragma unroll
            for (uint i = 0u; i < 4u; ++i)
                z[i] = (uint)as_ushort(convert_half_rte(y[i * 2u])) | ((uint)as_ushort(convert_half_rte(y[i * 2u + 1u])) << 16);
            q[t][j] = z;
        }
        float weight = live ? as_float(a[p[5] + (live ? first * heads + v : 0u)]) : 0.0f;
        float f = weight * as_float((e - 14u) << 23) / sqrt(convert_float(heads * 128u));
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) factor[t][i] = as_float(__builtin_amdgcn_ds_bpermute((half_ * 8u + i) * 4u, as_int(f)));
    }
    uint end = min(base + 256u, limit);
    for (uint at = base; at < end; at += 16u) {
        uint col = at + c, word = p[8] + min(col, limit - 1u) * 64u + half_ * 4u;
        uint4 k[8];
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) k[j] = vload4(0, a + word + j * 8u);
#pragma unroll
        for (uint t = 0u; t < 2u; ++t) {
            float8 z = (float8)(0.0f);
#pragma unroll
            for (uint j = 0u; j < 8u; ++j) z = NEAR_WMMA(as_half8(q[t][j]), as_half8(k[j]), z);
            float sum[2] = {0.0f, 0.0f};
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                uint r = heads == 4u ? i >> 2 : 0u;
                sum[r] = fma(factor[t][i], fmax(z[i], 0.0f), sum[r]);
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

static inline float amd_idx_value(uint key) { return as_float(key >> 31 ? key ^ 0x80000000u : ~key); }

// Digit that holds the given rank from above in a shared histogram. chosen[1]
// is the rank left inside it. Call with the counts complete.
static inline uint amd_idx_digit(__local uint *few, __local uint *totals, __local uint *chosen, uint rank, uint tid) {
    uint lane = tid & 31u, wave = tid >> 5, bin = 255u - tid, number = few[bin], prefix = number;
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
    if (prefix - number < rank && rank <= prefix) {
        chosen[0] = bin;
        chosen[1] = rank - (prefix - number);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return chosen[0];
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
    // One array serves two steps, which never overlap. More local memory would
    // let fewer groups run at the same time.
    __local uint bins[8][256];  // also the positions of the candidates
    __local uint totals[16];
    __local uint chosen[2];
    __local float panel[1024]; // [head][128]
    __local float weight[8];
    __local float parts[64];   // [wave][head] twice, squares of error and value
    __local uint unsure[1024]; // positions near the cutoff
    __local uint exact[1024];  // and their exact scores as ordered keys,
                               // before that the counts of one digit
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

    // Two ranks of an even sample enclose the cutoff. One pass over all scores
    // then counts those above and keeps those between. Nothing here decides a
    // pick: if the cutoff or its slack could lie outside, the full search runs.
    // Measured on an R9700: pays from 32,768 keys. Past 262,144 the sample is
    // too thin for the room in local memory. For tests p[23] forces the full
    // search (1) or this way from 8,192 keys (2).
    bool fast = false;
    uint kept = 0u, limit_ = 0u;
    if (held >= 8192u && (p[23] == 2u || (p[23] == 0u && held >= 32768u && held <= 262144u))) {
        float middle_ = convert_float(top) * 8192.0f / convert_float(held);
        uint margin = (uint)(3.5f * sqrt(middle_)) + 2u, at_ = (uint)middle_;
        uint bound[2] = {0xffffffffu, 0u};
        uint some[32], own = tid * (held / 8192u) + tid * (held % 8192u) / 8192u;
#pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            __global const uint *from = a + (src + i * 256u * (held / 8192u) + i * (held % 8192u) / 32u);
            some[i] = amd_idx_key(from[own]);
        }
        // Unrolled, these two loops would keep every shifted copy of the sample:
        // 196 registers instead of 97, and only half as many groups at once.
#pragma nounroll
        for (uint side = 0u; side < 2u; ++side) {
            uint rank = side == 0u ? (at_ > margin ? at_ - margin : 0u) : at_ + margin;
            if (rank == 0u || rank > 8192u) continue;
            uint value = 0u, mask = 0u;
#pragma nounroll
            for (uint pass = 0u; pass < 3u; ++pass) {
                uint shift = 24u - pass * 8u;
                exact[tid] = 0u;
                barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
                for (uint i = 0u; i < 32u; ++i)
                    if ((some[i] & mask) == value) atomic_add(&exact[(some[i] >> shift) & 255u], 1u);
                barrier(CLK_LOCAL_MEM_FENCE);
                value |= amd_idx_digit(exact, totals, chosen, rank, tid) << shift;
                rank = chosen[1];
                mask |= 255u << shift;
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            bound[side] = side == 0u ? value | 255u : value;
        }
        // The pass below must also see every score within the slack. Without a
        // bound the value is not a number, and every comparison with it is false.
        float most = amd_idx_value(bound[0]) + 2.0f * slack, least = amd_idx_value(bound[1]) - 2.0f * slack;
        uint over = 0u;
        for (uint base = start; base < end; base += 32u) {
            uint col = base + lane;
            float s = as_float(a[src + min(col, end - 1u)]);
            // Scores that are not numbers are kept, as in the full search.
            over += popcount(amd_idx_vote(col < end && s > most, lane));
            uint keep = amd_idx_vote(col < end && !(s > most) && !(s < least), lane);
            if (keep != 0u) {
                uint n = 0u;
                if (lane == 0u) n = atomic_add(&count[0], (uint)popcount(keep));
                n = (uint)__builtin_amdgcn_readfirstlane((int)n) + popcount(keep & ((1u << lane) - 1u));
                if ((keep >> lane & 1u) != 0u && n < 2048u) bins[n >> 8][n & 255u] = col;
            }
        }
        if (lane == 0u) totals[8u + wave] = over;
        barrier(CLK_LOCAL_MEM_FENCE);
        uint past = 0u;
        kept = count[0];
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) past += totals[8u + i];
        fast = kept <= 2048u && past < top && past + kept >= top;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (fast) {
            uint rank = top - past, mask = 0u;
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint shift = 24u - pass * 8u;
                exact[tid] = 0u;
                barrier(CLK_LOCAL_MEM_FENCE);
                for (uint i = tid; i < kept; i += 256u) {
                    uint key = amd_idx_key(a[src + bins[i >> 8][tid]]);
                    if ((key & mask) == limit_) atomic_add(&exact[(key >> shift) & 255u], 1u);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                limit_ |= amd_idx_digit(exact, totals, chosen, rank, tid) << shift;
                rank = chosen[1];
                mask |= 255u << shift;
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            float s = amd_idx_value(limit_);
            fast = (bound[0] == 0xffffffffu || s + slack < most) && (bound[1] == 0u || s - slack > least);
        }
    }
    if (tid == 0u) count[0] = 0u;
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
        bool quick = fast && full == 0u;
        if (quick) cutoff = limit_;
        for (uint pass = quick ? 4u : 0u; pass < 4u; ++pass) {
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
        if (quick) {
            // Every score past the bounds is settled; the kept ones are here.
            if (lane == 0u) totals[wave] = totals[8u + wave];
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint i = tid; i < kept; i += 256u) {
                uint col = bins[i >> 8][tid];
                float s = as_float(a[src + col]);
                if (s > high) atomic_add(&totals[col / span], 1u);
                else if (!(s < low)) {
                    uint n = atomic_add(&count[0], 1u);
                    if (n < NEAR_UNSURE) unsure[n] = col;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lane == 0u) sure = totals[wave];
            barrier(CLK_LOCAL_MEM_FENCE);
        } else for (uint base = start; base < end; base += 32u) {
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
