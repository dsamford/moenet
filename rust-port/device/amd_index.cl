#if defined(__gfx1201__)
// R9700, wave32, 256 threads. The parameter record and scratch layout match
// attn_find and attn_pick. Keep the four lane FMAs and XOR 1,2,4,8,16 in
// their original order, then accumulate the index heads in ascending order.
static inline float amd_idx_dot(__local const float *q, float4 k) {
    float z = fma(q[0], k.s0, 0.0f);
    z = fma(q[32], k.s1, z);
    z = fma(q[64], k.s2, z);
    z = fma(q[96], k.s3, z);
    z += as_float(__builtin_amdgcn_update_dpp(0, as_int(z), 0x0b1, 15, 15, true));
    z += as_float(__builtin_amdgcn_update_dpp(0, as_int(z), 0x04e, 15, 15, true));
    z += as_float(__builtin_amdgcn_ds_swizzle(as_int(z), 0x101f));
    z += as_float(__builtin_amdgcn_update_dpp(0, as_int(z), 0x128, 15, 15, true));
    z += as_float(__builtin_amdgcn_ds_swizzle(as_int(z), 0x401f));
    return fmax(z, 0.0f);
}

// ceil(rows/8) * ceil((position + rows)/8) groups. Each wave holds a key
// for eight queries and loads one of their FP32 vectors for all eight waves.
// Two LDS panels let a wave begin the next head while its peers finish this
// one. The next barrier retires all readers before that panel is reused.
MN_ENTRY void amd_attn_find(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint tid = MN_LANE, lane = tid & 31u, wave = tid >> 5;
    uint gid = (uint)get_group_id(0), tiles = (p[17] + 7u) / 8u;
    uint first = gid % tiles * 8u, stop = min(first + 8u, p[17]);
    uint base = gid / tiles * 8u, limit = p[16] + stop;
    if (base >= limit || limit <= p[19]) return;

    // Tail waves still participate in panel loads and all barriers.
    uint col = base + wave;
    uint key = min(col, limit - 1u) * 128u + lane;
#define AMD_IDX_K(off) attn_load(a, w, p, 0, tid, gid, MN_WIDTH, p[8], key + (off))
    float4 k = (float4)(AMD_IDX_K(0u), AMD_IDX_K(32u), AMD_IDX_K(64u), AMD_IDX_K(96u));
#undef AMD_IDX_K
    uint heads = p[15], query = min(first + wave, stop - 1u) * heads;
    __local float panel[2][1024];
    __local float weight[2][8];
    float8 acc = (float8)0.0f;
    for (uint h = 0; h < heads; ++h) {
        uint turn = h & 1u;
        uint src = p[4] + (query + h) * 128u;
        vstore4(as_float4(vload4(lane, a + src)), tid, panel[turn]);
        if (lane == 0u) weight[turn][wave] = as_float(a[p[5] + query + h]);
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (uint r = 0; r < 8u; ++r) {
            float z = amd_idx_dot(panel[turn] + r * 128u + lane, k);
            acc[r] = fma(weight[turn][r], z, acc[r]);
        }
    }
    if (lane == 0u) {
        float norm = sqrt(convert_float(heads * 128u));
#pragma unroll
        for (uint r = 0; r < 8u; ++r) {
            uint row = first + r, held = p[16] + row + 1u;
            if (row < stop && held > p[19] && col < held)
                a[p[9] + row * p[18] + col] = as_uint(acc[r] / norm + 0.0f);
        }
    }
}

// The score writer has already added +0. Preserve the portable ordered-bit
// mapping, including negative scores, without converting a score to integer.
static inline uint amd_idx_key(uint bits) {
    return bits >> 31 ? ~bits : bits | 0x80000000u;
}

static inline uint amd_idx_vote(bool bit, uint lane) {
#if __has_builtin(__builtin_amdgcn_ballot_w32)
    return __builtin_amdgcn_ballot_w32(bit);
#else
    uint votes = bit ? 1u << lane : 0u;
#pragma unroll
    for (uint d = 1u; d < 32u; d <<= 1)
        votes |= as_uint(__builtin_amdgcn_ds_bpermute((lane ^ d) * 4u, as_int(votes)));
    return votes;
#endif
}

// One group per row. Each wave owns a contiguous, 32-aligned interval and
// a private LDS histogram. At each byte, count the positions whose first
// difference from the cutoff is a larger byte. These disjoint counts give
// each wave's strict winners without an extra global scan after selection.
MN_ENTRY void amd_attn_pick(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint row = (uint)get_group_id(0), held = p[16] + row + 1u, top = p[19];
    if (held <= top) return;
    uint tid = MN_LANE, lane = tid & 31u, wave = tid >> 5;
    uint span = ((held + 255u) / 256u) * 32u;
    uint start = wave * span, end = min(start + span, held);
    uint src = p[9] + row * p[18], dst = p[10] + row * top;
    __local uint bins[8][256];
    __local uint totals[16];
    __local uint chosen[2];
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
            // Coalesce all votes for the first lane's bin. An all-equal
            // group of 32 keys issues just one LDS atomic, even on ties.
            uint lead = (uint)__builtin_amdgcn_readfirstlane((int)digit);
            uint peers = amd_idx_vote(digit == lead, lane);
            if (digit < 256u && (lane == 0u || digit != lead))
                atomic_add(&bins[wave][digit], lane == 0u ? popcount(peers) : 1u);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Inclusive descending prefix of all 256 digit counts. Exactly one
        // nonempty bin contains the current one-based rank.
        uint bin = 255u - tid, count = 0u;
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) count += bins[i][bin];
        uint prefix = count;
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
        if (prefix - count < needed && needed <= prefix) {
            chosen[0] = bin;
            chosen[1] = needed - (prefix - count);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint digit = chosen[0];
        needed = chosen[1];
        cutoff |= digit << shift;
        mask |= 255u << shift;
        for (uint b = digit + 1u + lane; b < 256u; b += 32u)
            above += bins[wave][b];
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // The final histogram contains only keys sharing the first three
    // cutoff bytes. Its selected bin counts exact ties in this interval.
#pragma unroll
    for (uint d = 1u; d < 32u; d <<= 1)
        above += as_uint(__builtin_amdgcn_ds_bpermute((lane ^ d) * 4u, as_int(above)));
    if (lane == 0u) {
        totals[wave] = above;
        totals[8u + wave] = bins[wave][cutoff & 255u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint greater = 0u, equal = 0u;
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        if (i < wave) {
            greater += totals[i];
            equal += totals[8u + i];
        }
    }
    if (above == 0u && (equal >= needed || totals[8u + wave] == 0u)) return;

    // Count only earlier positions. Exactly 'needed' ties survive, even if
    // every score in the context is equal. Store in causal position order.
    uint earlier = (1u << lane) - 1u;
    for (uint base = start; base < end; base += 32u) {
        uint col = base + lane;
        uint key = amd_idx_key(a[src + min(col, end - 1u)]);
        uint high = amd_idx_vote(col < end && key > cutoff, lane);
        uint tied = amd_idx_vote(col < end && key == cutoff, lane);
        uint prior = equal + popcount(tied & earlier);
        if (col < end && (key > cutoff || (key == cutoff && prior < needed))) {
            uint rank = greater + popcount(high & earlier) + min(prior, needed);
            a[dst + rank] = col;
        }
        greater += popcount(high);
        equal += popcount(tied);
    }
}
#endif
