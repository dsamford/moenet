#if defined(__gfx1201__)
// Lossless Q8_0 permutation. Each group transposes 16 columns by two runs
// of eight blocks, which may belong to different rows of panels. The source is a complete multiple of 16 columns in the arena
// prefix. p[2] is the first destination panel, in units of 544 bytes.
// Each panel has two 256-byte K16 fragments and 16 binary16 scales.
MN_ENTRY void amd_pack_q8(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint tid = MN_LANE, gid = (uint)get_group_id(0);
    uint tile = gid * 16u, blocks = p[1];
    uint first[2];
    first[0] = (tile / blocks) * 16u * blocks + tile % blocks;
    first[1] = ((tile + 8u) / blocks) * 16u * blocks + (tile + 8u) % blocks;
    __local ushort src[16 * 16 * 17];
    for (uint j = tid; j < 2176u; j += 256u) {
        // Each column contributes eight contiguous 34-byte blocks per run.
        uint from = (first[j / 68u & 1u] + (j / 136u) * blocks) * 17u / 2u + j % 68u;
        vstore2(as_ushort2(w[from]), j, src);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint j = tid; j < 2176u; j += 256u) {
        uint block = j / 136u, word = j % 136u;
        ushort2 pair;
        if (word < 128u) {
            uint lane = (word / 2u) & 31u;
            uint col = lane & 15u;
            uint halfword = 1u + (word / 64u) * 8u + (lane / 16u) * 4u + (word & 1u) * 2u;
            uint i = (col * 16u + block) * 17u + halfword;
            pair = (ushort2)(src[i], src[i + 1u]);
        } else {
            uint i = ((word - 128u) * 32u + block) * 17u;
            pair = (ushort2)(src[i], src[i + 16u * 17u]);
        }
        a[(p[2] + tile) * 136u + j] = as_uint(pair);
    }
}

// MXFP4. Eight K32 blocks of 16 columns. Keep each pair of nibbles
// together, then write 16 E8M0 exponents. p[5] selects dedicated dead
// attention scratch on a paging miss, or the arena prefix at load time.
MN_ENTRY void amd_pack_mx(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint tid = MN_LANE, tile = (uint)get_group_id(0) * 8u, blocks = p[1];
    uint first = (tile / blocks) * 16u * blocks + tile % blocks;
    __local uchar src[16 * 8 * 17];
    for (uint j = tid; j < 544u; j += 256u) {
        uint from = (first + (j / 34u) * blocks) * 17u / 4u + j % 34u;
        vstore4(as_uchar4(w[p[5] + from]), j, src);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint j = tid; j < 544u; j += 256u) {
        uint block = j / 68u, word = j % 68u;
        uchar4 payload;
        if (word < 64u) {
            uint column = (word / 2u) & 15u;
            uint within = (word / 32u) * 8u + (word & 1u) * 4u;
            payload = vload4(0, src + (column * 8u + block) * 17u + 1u + within);
        } else {
            uint i = ((word - 64u) * 32u + block) * 17u;
            payload = (uchar4)(src[i], src[i + 136u], src[i + 272u], src[i + 408u]);
        }
        a[(p[2] + tile) * 68u + j] = as_uint(payload);
    }
}
#endif
