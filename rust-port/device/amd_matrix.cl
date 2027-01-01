// Native signed INT8 matrix instructions. Each CTA runs four waves, each
// producing sixteen output columns. On gfx1201 p[19] == 16 enables both
// eight-row halves of the WMMA result. All other plans keep eight jobs.
#if !defined(__gfx906__) && !defined(MN_AMD_RDNA_DOT)
#if defined(__gfx1200__) || defined(__gfx1201__)
#define AMD_WMMA4
#define AMD_M_ROWS 8u
#elif defined(__gfx908__) || defined(__gfx90a__)
#define AMD_MFMA16
#define AMD_M_ROWS 4u
#elif defined(__gfx942__) || defined(__gfx950__)
#define AMD_MFMA32
#define AMD_M_ROWS 4u
#elif MN_WAVE_MASK == 31u
// RDNA3 replicates the full K16 panel in both lane groups. Its
// accumulator assigns even rows to group 0 and odd rows to group 1.
#define AMD_WMMA3
#define AMD_M_ROWS 8u
#else
#error Missing native AMD matrix implementation
#endif
#if defined(AMD_WMMA3)
#define AMD_OUTPUT(i) (2u * (i) + part)
#else
#define AMD_OUTPUT(i) (part * AMD_M_ROWS + (i))
#endif

static inline uint amd_job(__global const uint *a, uint mode, uint first_job,
                           uint record, uint count, uint i) {
    // Every lane must participate in the matrix instruction. Short batches
    // repeat a valid activation. Only original slots are ever stored.
    uint slot = i < count ? i : 0u;
    if (mode == 0u) return first_job + slot;
#if defined(__gfx1201__)
    // The second group of eight starts after another (expert,count) pair.
    // Apply the tail substitution above before deciding which group to read.
    return a[record + 2u + slot + (slot >= 8u ? 2u : 0u)];
#else
    return a[record + 2u + slot];
#endif
}

// Specialize at compile time. Ordinary matrix_project keeps its original
// stores and does not allocate the expert epilogue's local memory.
static inline __attribute__((always_inline)) void amd_project_body(
    __global uint *a, __global const uint *w, __private const uint *p,
    uint pack, __local float *tile_values) {
    uint tid = MN_LANE, gid = (uint)get_group_id(0), dim = MN_WIDTH;
    uint lane = tid & MN_WAVE_MASK, part = lane >> 4, col = lane & 15u;
    uint n = p[5], tiles = (n + 63u) / 64u, batch = gid / tiles, mode = p[8];
#if defined(__gfx1201__)
    uint live = p[19] == 16u ? 16u : 8u;
#else
    const uint live = 8u;
#endif
    uint first_job = batch * live;
    if (mode == 0u && first_job >= p[13]) return;
    uint record = p[14] + batch * 10u;
    uint count = mode == 0u ? min(p[13] - first_job, live) : a[record + 1u];
    if (count == 0u) return;
    uint expert = mode == 0u ? 0u : a[record];
    if (expert < p[10] || expert >= p[11]) return;
#if defined(__gfx1201__)
    // Only group_prefix/group_scatter produce consecutive same-expert
    // records. Keep their existing grid, including the zero-count suffix.
    // Leaders are even relative to the expert, never the global grid.
    if (mode != 0u && live == 16u) {
        uint start = a[p[17] + expert];
        uint rank = batch - start;
        if (batch < start || (rank & 1u) != 0u) return;
        uint total = a[p[17] + 512u + expert];
        uint used = rank * 8u;
        if (used >= total) return;
        count = min(16u, total - used);
    }
#endif
    uint first = (gid % tiles) * 64u + (tid / (MN_WAVE_MASK + 1u)) * 16u;
    if (first >= n) return;

    // A is activation[job,k], B is weight[k,column]. K16 targets use
    // two exact signed integer operations per scale. CDNA3/4 use one K32.
    uint slot = amd_job(a, mode, first_job, record, count, col);
    uint row = mode == 1u ? slot / 10u : slot;
    uint blocks = p[4] / 32u;
    uint index = (expert - p[10]) * n + min(first + col, n - 1u);
    // proj_word and proj_mx come from the shared Rust projection code.
    // Both are pure loads/arithmetic and do not reference the scratch.
    __local float *s = 0;
#define AMD_WORD(off) proj_word(a,w,p,s,tid,gid,dim,(off))
#define AMD_MX(code) proj_mx(a,w,p,s,tid,gid,dim,(code))
    float accum[AMD_M_ROWS] = {0};
    for (uint b = 0; b < blocks; ++b) {
        uint q = row * blocks + b;
        uint base = p[2] + q * 8u;
        uint addr = index * blocks + b;
#if defined(AMD_MFMA16)
        // CDNA and CDNA2. Each lane provides four consecutive bytes per
        // K16 panel. One GGUF word provides both panels for MXFP4.
        int weights, upper;
        uint sub = part * 4u;
#elif defined(AMD_WMMA3)
        int4 weights, upper;
        uint sub = 0u;
#else
        int2 weights;
#if defined(AMD_WMMA4)
        int2 upper;
#endif
        uint sub = (part & 1u) * 8u;
#endif
        float d;
#if defined(__gfx1201__)
        if (p[16] != 0u) {
            // Contiguous wave reads. One 272-byte panel supplies every
            // K32 code and exponent without widening the stored weights.
            uint tile = ((index / 16u) * blocks + b) * 68u;
            uint e = (w[tile + 64u + col / 4u] >> (8u * (col & 3u))) & 255u;
            d = as_float(e < 2u ? 2097152u << e : (e - 1u) << 23);
            uint2 pair = vload2(lane, w + tile);
            weights = as_int2((uint2)(AMD_MX(pair.x), AMD_MX(pair.y)));
            upper = as_int2((uint2)(AMD_MX(pair.x >> 4), AMD_MX(pair.y >> 4)));
        } else
#endif
        if (p[7] == 39u) {
            uint off = addr * 17u;
            uint e = AMD_WORD(off) & 255u;
            d = as_float(e < 2u ? 2097152u << e : (e - 1u) << 23);
            uint bytes = off + 1u + sub;
#if defined(AMD_MFMA16)
            uint x = AMD_WORD(bytes);
            weights = as_int(AMD_MX(x));
            upper = as_int(AMD_MX(x >> 4));
#elif defined(AMD_WMMA3)
#pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                uint x = AMD_WORD(bytes + j * 4u);
                weights[j] = as_int(AMD_MX(x));
                upper[j] = as_int(AMD_MX(x >> 4));
            }
#else
            uint x = AMD_WORD(bytes), y = AMD_WORD(bytes + 4u);
            uint shift = (part >> 1) * 4u;
            weights = as_int2((uint2)(AMD_MX(x >> shift), AMD_MX(y >> shift)));
#if defined(AMD_WMMA4)
            upper = as_int2((uint2)(AMD_MX(x >> 4), AMD_MX(y >> 4)));
#endif
#endif
        } else {
            uint off = addr * 34u;
            d = mn_scale(p[7], AMD_WORD(off) & 65535u);
#if defined(AMD_MFMA16)
            uint bytes = off + 2u + sub;
            weights = as_int(AMD_WORD(bytes));
            upper = as_int(AMD_WORD(bytes + 16u));
#elif defined(AMD_WMMA3)
#pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                uint bytes = off + 2u + j * 4u;
                weights[j] = as_int(AMD_WORD(bytes));
                upper[j] = as_int(AMD_WORD(bytes + 16u));
            }
#else
            uint bytes = off + 2u + part * 8u;
            weights = as_int2((uint2)(AMD_WORD(bytes), AMD_WORD(bytes + 4u)));
#if defined(AMD_WMMA4)
            upper = as_int2((uint2)(AMD_WORD(bytes + 16u), AMD_WORD(bytes + 20u)));
#endif
#endif
        }
#if defined(AMD_MFMA16)
        int4 dot = __builtin_amdgcn_mfma_i32_16x16x16i8(
            as_int(a[base + part]), weights, (int4)0, 0, 0, 0);
        dot = __builtin_amdgcn_mfma_i32_16x16x16i8(
            as_int(a[base + part + 4u]), upper, dot, 0, 0, 0);
#elif defined(AMD_WMMA3)
        int4 x0 = as_int4(vload4(0, a + base));
        int4 x1 = as_int4(vload4(0, a + base + 4u));
        int8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, x0, true, weights, (int8)0, false);
        dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, x1, true, upper, dot, false);
#else
        base += part * 2u;
        int2 x0 = as_int2(vload2(0, a + base));
#if defined(AMD_WMMA4)
        int2 x1 = as_int2(vload2(0, a + base + 4u));
        int8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
            true, x0, true, weights, (int8)0, false);
        dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
            true, x1, true, upper, dot, false);
#else
        int4 dot = __builtin_amdgcn_mfma_i32_16x16x32_i8(
            as_long(x0), as_long(weights), (int4)0, 0, 0, 0);
#endif
#endif
        // D[AMD_OUTPUT(i), col] belongs to register i. Broadcast
        // the corresponding activation scale from that job's first lane.
        // Do not split K across waves. Each 32-term integer dot resets,
        // then one rounded scale product and one FMA extend the result.
        int scale = as_int(a[p[3] + q]);
#pragma unroll
        for (uint i = 0; i < AMD_M_ROWS; ++i) {
            uint job = AMD_OUTPUT(i);
            float dx = as_float(__builtin_amdgcn_ds_bpermute(job * 4u, scale));
            accum[i] = fma(convert_float(dot[i]), d * dx, accum[i]);
        }
    }
#undef AMD_MX
#undef AMD_WORD
#if defined(__gfx1201__)
    if (pack) {
        // The host admits only complete 64-column tiles for this entry.
        // The early record/bank exits above are uniform across all four
        // waves. Every live value has exactly one writer in [16][64].
#pragma unroll
        for (uint i = 0; i < AMD_M_ROWS; ++i) {
            uint job = AMD_OUTPUT(i);
            if (job < count)
                tile_values[job * 64u + (first & 63u) + col] = mn_act(accum[i]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // Each wave now owns all 32 values of one scale. Use the original
        // flattened job, never the sorted record or the repeated tail slot.
        for (uint half_row = tid >> 5; half_row < count * 2u; half_row += 4u) {
            uint dst = amd_job(a, 1u, first_job, record, count, half_row >> 1);
            uint block = dst * (n / 32u) + (gid % tiles) * 2u + (half_row & 1u);
            pack_epilogue(a,w,p,s,tid,gid,dim, tile_values[half_row * 32u + lane],
                          block, p[20], p[21], p[22]);
        }
        return;
    }
#endif
#pragma unroll
    for (uint i = 0; i < AMD_M_ROWS; ++i) {
        uint job = AMD_OUTPUT(i);
#if defined(__gfx1201__)
        // Lanes 0..15 already hold the original flattened jobs. Reuse them
        // instead of reading eight record entries per lane after the dot.
        // Shuffle before the store mask so edge columns still participate.
        uint reuse = mode != 0u && live == 16u;
        uint shuffled = reuse ?
            as_uint(__builtin_amdgcn_ds_bpermute(job * 4u, as_int(slot))) : 0u;
#endif
        if (job < count && first + col < n) {
#if defined(__gfx1201__)
            uint dst = reuse ? shuffled : amd_job(a, mode, first_job, record, count, job);
#else
            uint dst = amd_job(a, mode, first_job, record, count, job);
#endif
            float value = p[12] == 0u ? accum[i] : mn_act(accum[i]);
            a[p[1] + dst * p[6] + first + col] = as_uint(value);
        }
    }
}
MN_ENTRY void matrix_project(__global uint *a, __global const uint *w, mn_parameters params) {
    amd_project_body(a, w, params.words, 0u, 0);
}
#if defined(__gfx1201__)
MN_ENTRY void amd_expert_pack(__global uint *a, __global const uint *w, mn_parameters params) {
    __local float tile_values[16 * 64];
    __private const uint *p = params.words;
    // No wave may leave before the barrier on a partial tile.
    if (!p[5] || (p[5] & 63u) || p[8] != 1u || !p[12] || !p[16] || MN_WIDTH != 128u) return;
    amd_project_body(a, w, p, 1u, tile_values);
}
#endif
#undef AMD_M_ROWS
#undef AMD_OUTPUT
#endif
