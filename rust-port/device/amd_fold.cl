#if defined(__gfx1201__)
// Producers that also pack their result as the input of the next product.
// A Q8 block needs the largest of its own 32 values only, so a group can pack
// the columns it has computed. Same codes and scales as with pack_codes.
// p[20] codes, p[21] scales, p[22] number of blocks. N is a multiple of 64.

// s holds [row][64 columns]. One wave per block.
static inline __attribute__((always_inline)) void amd_fold_blocks(
    __global uint *a, __global const uint *w, __private const uint *p,
    __local const float *values, __private const uint *dst, uint count, uint first) {
    uint tid = MN_LANE, gid = (uint)get_group_id(0), dim = MN_WIDTH;
    __local float *none = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint i = tid >> 5; i < count * 2u; i += 4u) {
        uint block = dst[i >> 1] * (p[5] / 32u) + first / 32u + (i & 1u);
        pack_epilogue(a, w, p, none, tid, gid, dim, values[i * 32u + (tid & 31u)],
                      block, p[20], p[21], p[22]);
    }
}

MN_ENTRY void amd_dense_fold(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    __local float values[16 * 64];
    uint tid = MN_LANE, rows = p[13], first = (uint)get_group_id(0) * 64u;
    if (first >= p[5]) return;
    float8 acc = amd_dense_ahead_sum(a, w, p);
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint row = ((tid >> 4) & 1u) * 8u + i;
        values[row * 64u + (tid >> 5) * 16u + (tid & 15u)] = mn_act(acc[i]);
    }
    uint dst[16];
#pragma unroll
    for (uint i = 0u; i < 16u; ++i) dst[i] = i;
    amd_fold_blocks(a, w, p, values, dst, rows, first);
}

MN_ENTRY void amd_expert_fold(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    __local float values[8 * 64];
    uint tid = MN_LANE, slot, count;
    float8 acc;
    if (!amd_expert_ahead_sum(a, w, p, &acc, &slot, &count)) return;
    uint dst[8];
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        dst[i] = as_uint(__builtin_amdgcn_ds_bpermute(i * 4u, as_int(slot)));
        if ((tid & 16u) == 0u)
            values[i * 64u + (tid >> 5) * 16u + (tid & 15u)] = mn_act(acc[i]);
    }
    uint first = ((uint)get_group_id(0) % (p[5] / 64u)) * 64u;
    amd_fold_blocks(a, w, p, values, dst, count, first);
}

// The row of `width` values at `from`, packed. Every lane wrote its own.
static inline __attribute__((always_inline)) void amd_fold_row(
    __global uint *a, __global const uint *w, __private const uint *p,
    uint row, uint from, uint width, uint codes, uint scales) {
    uint tid = MN_LANE, gid = (uint)get_group_id(0), dim = MN_WIDTH;
    __local float *none = 0;
    for (uint at = 0u; at < width; at += dim) {
        uint col = at + tid;
        float x = col < width ? as_float(a[from + row * width + col]) : 0.0f;
        pack_epilogue(a, w, p, none, tid, gid, dim, x, (row * width + col) / 32u,
                      codes, scales, (row + 1u) * width / 32u);
    }
}

// resid_pair with both results packed as well: p[9], p[10] the codes and
// scales of the mixer's input, p[11], p[12] those of the routed branch.
// Zero scales mean that this input has no use for codes.
MN_ENTRY void amd_fold_pair(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    __local float s[MN_LOCAL_WORDS];
    uint tid = MN_LANE, gid = (uint)get_group_id(0), dim = MN_WIDTH;
    uint side = gid >= p[5] ? 1u : 0u, row = gid - side * p[5];
    uint out = side ? p[8] : p[3], codes = p[9u + side * 2u], scales = p[10u + side * 2u];
    resid_row(a, w, p, s, tid, gid, dim, row, side ? p[6] : p[1], side ? p[7] : p[2],
              out, p[4], 0u);
    if (scales != 0u) amd_fold_row(a, w, p, row, out, p[4], codes, scales);
}

// half_write followed by the packed read of resid_ffn_pack.
// [residual, mix, write, first half, second half, width, 0, read, norm,
//  output, codes, scales]
MN_ENTRY void half_write_read(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    __local float s[MN_LOCAL_WORDS];
    uint tid = MN_LANE, gid = (uint)get_group_id(0), dim = MN_WIDTH;
    half_commit(a, w, p);
    resid_row(a, w, p, s, tid, gid, dim, gid, p[7], p[8], p[9], p[5], 1u);
}

// half_norm, and its result packed: p[5] codes, p[6] scales.
MN_ENTRY void half_norm_pack(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    __local float s[MN_LOCAL_WORDS];
    half_normalize(a, w, p, s);
    amd_fold_row(a, w, p, (uint)get_group_id(0), p[3], p[4], p[5], p[6]);
}
#endif
