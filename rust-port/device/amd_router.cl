// Native RDNA4 router kernels for the independent arithmetic profile.
#if defined(__gfx1201__)

// Four wave32s per group. A wave owns one of the 512 FP32 gate columns
// and updates four rows from each weight. Both K widths are multiples of
// 128. Preserve float_project's increasing lane + 32*k FMA chain and
// its ascending XOR reduction. The short tail repeats the last valid row.
MN_ENTRY void amd_router_project(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint tid = MN_LANE, gid = (uint)get_group_id(0);
    uint lane = tid & 31u;
    uint col = (gid % 128u) * 4u + (tid >> 5);
    uint row = (gid / 128u) * 4u;
    uint k = p[4], rows = p[13];
    if (row >= rows) return;
    uint src = p[0] + lane;
    uint x0 = src + row * k;
    uint x1 = src + min(row + 1u, rows - 1u) * k;
    uint x2 = src + min(row + 2u, rows - 1u) * k;
    uint x3 = src + min(row + 3u, rows - 1u) * k;
    uint gate = col * k + lane;
    float4 acc = (float4)(0.0f);
    for (uint base = 0u; base < k; base += 128u) {
#pragma unroll
        for (uint stripe = 0u; stripe < 4u; ++stripe) {
            uint j = base + stripe * 32u;
            float value = as_float(w[gate + j]);
            float4 input = as_float4((uint4)(a[x0 + j], a[x1 + j], a[x2 + j], a[x3 + j]));
            acc = fma((float4)(value), input, acc);
        }
    }
    // HIP mn_sum uses only wave shuffles. All lanes must reach every sum.
    __local float *s = 0;
    float y0 = mn_sum(acc.s0, tid, s);
    float y1 = mn_sum(acc.s1, tid, s);
    float y2 = mn_sum(acc.s2, tid, s);
    float y3 = mn_sum(acc.s3, tid, s);
    if (lane == 0u) {
        uint dst = p[1] + row * 512u + col;
        a[dst] = as_uint(y0);
        if (row + 1u < rows) a[dst + 512u] = as_uint(y1);
        if (row + 2u < rows) a[dst + 1024u] = as_uint(y2);
        if (row + 3u < rows) a[dst + 1536u] = as_uint(y3);
    }
}

// One wave per row. A lane holds experts lane + 32*i in ascending order.
// Reuse the generated scoring and sigmoid functions for Nano and Flash.
// A single LDS exchange replaces the cross-wave barriers at each rank.
MN_ENTRY void amd_route(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint tid = MN_LANE, gid = (uint)get_group_id(0), dim = MN_WIDTH;
    uint logits = p[0] + gid * 512u;
    uint ids = p[2] + gid * 10u;
    uint weights = p[3] + gid * 10u;
    __local float ordered[10];
    float scores[16];
#pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        scores[i] = resid_score(a, w, p, ordered, tid, gid, dim, logits, tid + i * 32u);
    }
    uint winner = 0u;
#pragma clang loop unroll(disable)
    for (uint rank = 0u; rank < 10u; ++rank) {
        float score = scores[0];
        uint expert = tid;
#pragma unroll
        for (uint i = 1u; i < 16u; ++i) {
            if (scores[i] > score) {
                score = scores[i];
                expert = tid + i * 32u;
            }
        }
#pragma unroll
        for (uint mask = 1u; mask < 32u; mask <<= 1) {
            float other = mn_xor(score, mask, tid, ordered);
            uint peer = as_uint(__builtin_amdgcn_ds_bpermute((tid ^ mask) * 4u, as_int(expert)));
            if (other > score || (other == score && peer < expert)) {
                score = other;
                expert = peer;
            }
        }
        // All lanes agree on the winner. Only its owner removes it. A
        // real score is clamped above -infinity by resid_score.
        if (tid == rank) winner = expert;
#pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            if (expert == tid + i * 32u) scores[i] = -as_float(0x7f800000u);
        }
    }

    // The ten winners are distinct. Their ranks by original ID determine
    // both the output positions and the exact order of the denominator.
    uint slot = 0u;
#pragma unroll
    for (uint i = 0u; i < 10u; ++i) {
        uint other = as_uint(__builtin_amdgcn_ds_bpermute(i * 4u, as_int(winner)));
        slot += other < winner;
    }
    if (tid < 10u) {
        a[ids + slot] = winner;
        ordered[slot] = resid_sigmoid(a, w, p, ordered, tid, gid, dim, as_float(a[logits + winner]));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 10u) {
        float total = 0.0f;
#pragma unroll
        for (uint i = 0u; i < 10u; ++i) total += ordered[i];
        float scale = 3.16f / fmax(total, 0x1p-14f);
        a[weights + tid] = as_uint(ordered[tid] * scale);
    }
}
#endif
