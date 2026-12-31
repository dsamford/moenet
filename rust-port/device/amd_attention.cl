// RDNA4 shared-KV attention. Reuse each half key across eight FP32
// queries. Keep the reference lane order and the same 32-lane sum tree.
#if defined(__gfx1201__)
MN_ENTRY void amd_attn_score(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint tid = MN_LANE, gid = (uint)get_group_id(0), lane = tid & 31u;
    uint stride = (min(p[16] + p[17], p[19]) + 7u) / 8u;
    uint unit = (gid / stride) * 8u, row = unit / p[14];
    uint col = (gid % stride) * 8u + tid / 32u;
    uint held = p[16] + row + 1u;
    if (col >= min(held, p[19])) return; // uniform within each wave
    uint key = held <= p[19] ? col : a[p[10] + row * p[19] + col];
    uint query = p[0] + unit * 256u + lane;
    float sums[8] = {0};
#pragma unroll
    for (uint j = 0; j < 8u; ++j) {
        uint packed = a[p[6] + key * 128u + j * 16u + lane / 2u];
        float k = mn_widen(packed >> (16u * (lane & 1u)));
#pragma unroll
        for (uint head = 0; head < 8u; ++head) {
            float q = as_float(a[query + head * 256u + j * 32u]);
            sums[head] = fma(q, k, sums[head]);
        }
    }
#pragma unroll
    for (uint head = 0; head < 8u; ++head) {
        float score = mn_sum(sums[head], tid, 0) * 0.0625f;
        if (lane == 0u) a[p[11] + (unit + head) * p[19] + col] = as_uint(score);
    }
}

// Fuse the four-head value tile and the ordered chunk gather. Each lane
// owns one output coordinate. Load up to 256 weights per head into LDS,
// then perform independent 64-term FMA chains. Each addition starts with
// the previous chunk total, including the initial positive zero. Short
// causal rows still add the trailing zero chunks from the reference.
MN_ENTRY void amd_attn_value(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    uint tid = MN_LANE, unit = (uint)get_group_id(0) * 4u;
    uint row = unit / p[14], held = p[16] + row + 1u, top = p[19];
    uint count = min(held, top);
    __local uint keys[256];
    __local float coeff[4][256];
    float4 total = (float4)(0.0f);
    for (uint base = 0u; base < p[20] * 64u; base += 256u) {
        uint col = base + tid;
        if (col < count) {
            keys[tid] = held <= top ? col : a[p[10] + row * top + col];
#pragma unroll
            for (uint h = 0; h < 4u; ++h) {
                coeff[h][tid] = as_float(a[p[11] + (unit + h) * top + col]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint off = 0u; off < 256u && base + off < p[20] * 64u; off += 64u) {
            float4 part = (float4)(0.0f);
            for (uint j = off; j < off + 64u && base + j < count; ++j) {
                uint packed = a[p[7] + keys[j] * 128u + tid / 2u];
                float value = mn_widen(packed >> (16u * (tid & 1u)));
                float4 weight = (float4)(coeff[0][j], coeff[1][j], coeff[2][j], coeff[3][j]);
                part = fma(weight, (float4)value, part);
            }
            total += part;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#pragma unroll
    for (uint h = 0; h < 4u; ++h) a[p[13] + (unit + h) * 256u + tid] = as_uint(total[h]);
}
#endif
