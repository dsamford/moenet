// HIP-only private kernel. The destination card independently reads the
// producer's still-live allocation after peer DMA. Compare raw bytes,
// including arbitrary source and destination offsets and a partial tail.
// The host only accepts a fresh nonzero per-copy stamp from every group.
MN_ENTRY void peer_verify(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    const ulong address = ((ulong)p[1] << 32) | p[0];
    const ulong offset = ((ulong)p[3] << 32) | p[2];
    const ulong length = ((ulong)p[5] << 32) | p[4];
    const uint groups = p[6];
    const uint tid = MN_LANE, gid = (uint)get_group_id(0);
    const __global uchar *src = (const __global uchar *)w + offset;
    const __global uchar *dst = (const __global uchar *)address;
    const ulong stride = (ulong)groups * 256u * 16u;
    uint bad = 0u;
    for (ulong i = ((ulong)gid * 256u + tid) * 16u; i < length; i += stride) {
        if (length - i >= 16u) {
            uint4 diff = as_uint4(vload16(0, src + i) ^ vload16(0, dst + i));
            bad |= diff.s0 | diff.s1 | diff.s2 | diff.s3;
        } else {
            for (ulong j = i; j < length; ++j) bad |= (uint)(src[j] ^ dst[j]);
        }
    }
    __local uint failures[256];
    failures[tid] = bad;
    #pragma unroll
    for (uint step = 128u; step > 0u; step >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < step) failures[tid] |= failures[tid + step];
    }
    if (tid == 0u) {
        a[gid * 2u] = failures[0] ? 0u : p[7];
        a[gid * 2u + 1u] = failures[0] ? 0u : p[8];
    }
}

// Hardware test only. One step of a chain across two devices: read words
// in place from `w`, change every one and write them to `a`.
MN_ENTRY void peer_step(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    const uint i = (uint)get_group_id(0) * 256u + MN_LANE;
    if (i < p[2]) a[p[0] + i] = w[p[1] + i] * 0x9e3779b1u + p[3];
}
