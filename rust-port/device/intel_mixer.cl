#if defined(MN_INTEL_XMX) && !defined(MN_INTEL_DPAS8)
// Attention of one row at a time. All heads of a row use the same keys, so
// 16 heads run in the 16 lanes and a key is read once for them. Every sum
// keeps the order of attn_score and attn_value, results are bit-identical.
#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable
#define MN_KEYS 2u

// The reduction of mn_sum over 32 lanes that each hold 16 sums.
static inline __attribute__((always_inline)) float mn_tree(__private const float *x) {
    float y[16];
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) y[i] = x[i * 2u] + x[i * 2u + 1u];
    #pragma unroll
    for (uint n = 8u; n > 0u; n >>= 1u)
        #pragma unroll
        for (uint i = 0; i < n; ++i) y[i] = y[i * 2u] + y[i * 2u + 1u];
    return y[0];
}

// 16 heads by 256 keys of one row: eight subgroups with 32 keys each.
__attribute__((reqd_work_group_size(128,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(16)))
void intel_score(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    __local float q[4096];
    const uint lane = (uint)get_sub_group_local_id(), sub = (uint)get_sub_group_id();
    const uint top = p[19], sets = p[14] / 16u, spans = (min(p[16] + p[17], top) + 255u) / 256u;
    const uint gid = (uint)get_group_id(0), unit = gid / spans, span = gid % spans;
    const uint row = unit / sets, head = unit * 16u + lane;
    const uint held = p[16] + row + 1u, count = min(held, top), first = span * 256u;
    if (first >= count) return;
    // Transpose the queries: 32 elements per subgroup.
    for (uint i = sub * 32u; i < sub * 32u + 32u; ++i)
        intel_sub_group_block_write_ui(((__local uint *)q) + i * 16u, a[p[0] + head * 256u + i]);
    barrier(CLK_LOCAL_MEM_FENCE);
    const bool picked = held > top;
    for (uint c = first + sub * 32u; c < min(first + sub * 32u + 32u, count); c += MN_KEYS) {
        __global const ushort *key[MN_KEYS];
        #pragma unroll
        for (uint n = 0; n < MN_KEYS; ++n) {
            const uint col = min(c + n, count - 1u);
            key[n] = (__global const ushort *)(a + p[6]) + (picked ? a[p[10] + row * top + col] : col) * 256u;
        }
        float acc[MN_KEYS][32];
        #pragma unroll
        for (uint n = 0; n < MN_KEYS; ++n)
            #pragma unroll
            for (uint i = 0; i < 32u; ++i) acc[n][i] = 0.0f;
        for (uint t = 0; t < 8u; ++t) {
            float k[MN_KEYS][2];
            #pragma unroll
            for (uint n = 0; n < MN_KEYS; ++n) {
                const ushort2 half2 = intel_sub_group_block_read_us2(key[n] + t * 32u);
                k[n][0] = convert_float(as_half(half2.s0));
                k[n][1] = convert_float(as_half(half2.s1));
            }
            #pragma unroll
            for (uint i = 0; i < 32u; ++i) {
                const float x = as_float(intel_sub_group_block_read_ui(((__local const uint *)q) + (t * 32u + i) * 16u));
                #pragma unroll
                for (uint n = 0; n < MN_KEYS; ++n) acc[n][i] = fma(x, sub_group_broadcast(k[n][i / 16u], i % 16u), acc[n][i]);
            }
        }
        #pragma unroll
        for (uint n = 0; n < MN_KEYS; ++n) {
            const float s = mn_tree(acc[n]) * 0.0625f;
            if (c + n < count) a[p[11] + head * top + c + n] = as_uint(s);
        }
    }
}

// 16 elements of 16 heads per subgroup, over all keys. Chains of 64 keys are
// added in order, as attn_gather does.
__attribute__((reqd_work_group_size(256,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(16)))
void intel_value(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    const uint sub = (uint)get_sub_group_id(), top = p[19], sets = p[14] / 16u;
    const uint unit = (uint)get_group_id(0), row = unit / sets;
    const uint held = p[16] + row + 1u, count = min(held, top);
    const bool picked = held > top;
    __global const uint *score = a + p[11] + unit * 16u * top, *pick = a + p[10] + row * top;
    __global const ushort *values = (__global const ushort *)(a + p[7]) + sub * 16u;
    float sum[16];
    #pragma unroll
    for (uint h = 0; h < 16u; ++h) sum[h] = 0.0f;
    // p[20] chains: a short row still adds the zeros of its absent ones.
    for (uint c = 0; c < p[20] * 64u; c += 64u) {
        float acc[16];
        #pragma unroll
        for (uint h = 0; h < 16u; ++h) acc[h] = 0.0f;
        for (uint i = c; i < min(c + 64u, count); i += 16u) {
            uint s[16], id[1];
            #pragma unroll
            for (uint h = 0; h < 16u; ++h) s[h] = intel_sub_group_block_read_ui(score + h * top + i);
            id[0] = picked ? intel_sub_group_block_read_ui(pick + i) : i + (uint)get_sub_group_local_id();
            #pragma unroll
            for (uint n = 0; n < 16u; ++n) {
                if (i + n < count) {
                    const float v = convert_float(as_half(intel_sub_group_block_read_us(values + sub_group_broadcast(id[0], n) * 256u)));
                    #pragma unroll
                    for (uint h = 0; h < 16u; ++h) acc[h] = fma(as_float(sub_group_broadcast(s[h], n)), v, acc[h]);
                }
            }
        }
        #pragma unroll
        for (uint h = 0; h < 16u; ++h) sum[h] += acc[h];
    }
    #pragma unroll
    for (uint h = 0; h < 16u; ++h) intel_sub_group_block_write_ui(a + p[13] + (unit * 16u + h) * 256u + sub * 16u, as_uint(sum[h]));
}

// Lane l gets the sum of vector l over its 16 lanes, added in the order of
// mn_sum. `n` is a power of two; lanes from n repeat.
static inline __attribute__((always_inline)) float mn_gather(__private float *v, const uint n) {
    const uint lane = (uint)get_sub_group_local_id();
    uint left = n;
    #pragma unroll
    for (uint mask = 1u; mask < 16u; mask <<= 1u) {
        if (left > 1u) {
            left >>= 1u;
            #pragma unroll
            for (uint i = 0; i < left; ++i) {
                const float x = v[i * 2u], y = v[i * 2u + 1u];
                const bool odd = (lane & mask) != 0u;
                v[i] = (odd ? y : x) + intel_sub_group_shuffle(odd ? x : y, lane ^ mask);
            }
        } else {
            v[0] += intel_sub_group_shuffle(v[0], lane ^ mask);
        }
    }
    return v[0];
}

static inline __attribute__((always_inline)) float2 mn_float_pair(__global const uint *w, const ulong at, const uint kind) {
    if (kind == 0u) return as_float2(intel_sub_group_block_read_ui2(w + at));
    const ushort2 x = intel_sub_group_block_read_us2((__global const ushort *)w + at);
    return kind == 1u ? convert_float2(as_half2(x)) : as_float2(convert_uint2(x) << 16u);
}

// m rows by 4 outputs per subgroup. Both operands stay in registers.
static inline __attribute__((always_inline))
void mn_float(__global uint *a, __global const uint *w, __private const uint *p, const uint m, const uint kind) {
    const uint lane = (uint)get_sub_group_local_id(), k = p[4], n = p[5], cols = (n + 3u) / 4u;
    const uint at = (uint)get_group_id(0) * 2u + (uint)get_sub_group_id();
    const uint first = at / cols * 8u, col = at % cols * 4u;
    if (first >= p[13]) return;
    uint row[8];
    #pragma unroll
    for (uint r = 0; r < m; ++r) row[r] = p[0] + min(first + r, p[13] - 1u) * k;
    float lo[32], hi[32];
    #pragma unroll
    for (uint i = 0; i < 4u * m; ++i) lo[i] = hi[i] = 0.0f;
    for (uint j = 0; j < k; j += 32u) {
        // Few rows wait for the weights of every step. Fetch them early.
        // A FP32 fetch covers four steps, so the last ones need none.
        if (j + 64u + (kind == 0u ? 128u : 32u) <= k) {
            #pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                const ulong far = (ulong)min(col + c, n - 1u) * k + j + 64u;
                if (kind == 0u) MN_FETCH_Q8(w + far);
                else MN_FETCH_LINE((__global const ushort *)w + far);
            }
        }
        float2 x[8];
        #pragma unroll
        for (uint r = 0; r < m; ++r) x[r] = as_float2(intel_sub_group_block_read_ui2(a + row[r] + j));
        #pragma unroll
        for (uint c = 0; c < 4u; ++c) {
            const float2 y = mn_float_pair(w, (ulong)min(col + c, n - 1u) * k + j, kind);
            #pragma unroll
            for (uint r = 0; r < m; ++r) {
                lo[r * 4u + c] = fma(y.s0, x[r].s0, lo[r * 4u + c]);
                hi[r * 4u + c] = fma(y.s1, x[r].s1, hi[r * 4u + c]);
            }
        }
    }
    #pragma unroll
    for (uint s = 0; s < 4u * m; s += 16u) {
        const uint have = min(16u, 4u * m);
        float v = mn_gather(lo + s, have) + mn_gather(hi + s, have);
        if (p[12] != 0u) v = mn_act(v);
        const uint r = (s + lane) / 4u, c = col + lane % 4u;
        if (lane < have && first + r < p[13] && c < n) a[p[1] + (first + r) * p[6] + c] = as_uint(v);
    }
}

__attribute__((reqd_work_group_size(32,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(16)))
void intel_float(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    // Launch-uniform: every kind and row count has its own loop.
    #define MN_FLOAT_ROWS(kind) \
        if (p[13] > 4u) mn_float(a, w, p, 8u, kind); \
        else if (p[13] > 2u) mn_float(a, w, p, 4u, kind); \
        else mn_float(a, w, p, p[13] > 1u ? 2u : 1u, kind)
    if (p[7] == 0u) { MN_FLOAT_ROWS(0u); }
    else if (p[7] == 1u) { MN_FLOAT_ROWS(1u); }
    else { MN_FLOAT_ROWS(2u); }
    #undef MN_FLOAT_ROWS
}

// Four value units of one head per subgroup. They share the four keys of a
// row, and no sum leaves the subgroup. Same formulas as rnn_update.
// The launch grid in recurrent() counts on this number.
#define MN_UNITS 4u
__attribute__((reqd_work_group_size(32,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(16)))
void intel_rnn_update(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    const uint lane = (uint)get_sub_group_local_id(), heads = p[10], rows = p[11], slots = p[14];
    const uint unit = ((uint)get_group_id(0) * 2u + (uint)get_sub_group_id()) * MN_UNITS, head = unit / 64u;
    const uint values = heads * 64u, keys = heads * 128u, snapshot = values * 128u;
    const uint mine = unit + lane % MN_UNITS;
    __global uint *state = a + p[2] + unit * 128u;
    float8 z[MN_UNITS];
    #pragma unroll
    for (uint u = 0; u < MN_UNITS; ++u) z[u] = as_float8(intel_sub_group_block_read_ui8(state + p[12] % slots * snapshot + u * 128u));
    for (uint row = 0; row < rows; ++row) {
        const uint coeff = p[5] + row * heads * 4u + head, mix = p[3] + row * heads * 704u;
        const float decay = as_float(a[coeff]);
        #pragma unroll
        for (uint u = 0; u < MN_UNITS; ++u) z[u] *= decay;
        #pragma unroll
        for (uint step = 0; step < 4u; ++step) {
            const uint src = mix + head * 128u + (step < 3u ? (step + 1u) * keys : 0u);
            float8 x = as_float8(intel_sub_group_block_read_ui8(a + src));
            if (rows <= 16u) {
                float sq[2];
                #pragma unroll
                for (uint i = 0; i < 2u; ++i) {
                    sq[i] = fma(x[i], x[i], 0.0f);
                    #pragma unroll
                    for (uint n = 1; n < 4u; ++n) sq[i] = fma(x[i + 2u * n], x[i + 2u * n], sq[i]);
                }
                x *= 1.0f / sqrt(mn_gather(sq, 1u) + mn_gather(sq + 1, 1u) + 1e-6f);
            }
            float lo[MN_UNITS], hi[MN_UNITS];
            #pragma unroll
            for (uint u = 0; u < MN_UNITS; ++u) {
                lo[u] = fma(z[u].s0, x.s0, 0.0f);
                hi[u] = fma(z[u].s1, x.s1, 0.0f);
                lo[u] = fma(z[u].s2, x.s2, lo[u]);
                hi[u] = fma(z[u].s3, x.s3, hi[u]);
                lo[u] = fma(z[u].s4, x.s4, lo[u]);
                hi[u] = fma(z[u].s5, x.s5, hi[u]);
                lo[u] = fma(z[u].s6, x.s6, lo[u]);
                hi[u] = fma(z[u].s7, x.s7, hi[u]);
            }
            const float product = mn_gather(lo, MN_UNITS) + mn_gather(hi, MN_UNITS);
            if (step < 3u) {
                const float value = as_float(a[mix + keys * 4u + step * values + mine]);
                const float delta = as_float(a[coeff + (step + 1u) * heads]) * (value - product);
                #pragma unroll
                for (uint u = 0; u < MN_UNITS; ++u) z[u] = fma((float8)(sub_group_broadcast(delta, u)), x, z[u]);
            } else if (lane < MN_UNITS) {
                const float gate = as_float(a[p[0] + row * p[15] + heads * 704u + mine]);
                const float readout = product / sqrt(128.0f);
                const float sigmoid = 1.0f / (1.0f + exp(-gate));
                a[p[4] + row * values + mine] = as_uint(readout * (gate * sigmoid));
            }
        }
        if (row + slots >= rows) {
            __global uint *slot = state + (p[12] + row + 1u) % slots * snapshot;
            #pragma unroll
            for (uint u = 0; u < MN_UNITS; ++u) intel_sub_group_block_write_ui8(slot + u * 128u, as_uint8(z[u]));
        }
    }
}

// Index scores of one row by 64 keys per subgroup, the sums of attn_find.
// Eight rows of a group read the same keys.
static inline __attribute__((always_inline))
void mn_find(__global uint *a, __private const uint *p, const uint heads) {
    const uint lane = (uint)get_sub_group_local_id(), keys = 16u / heads, mine = lane / heads;
    const uint spans = (p[16] + p[17] + 63u) / 64u, gid = (uint)get_group_id(0);
    const uint row = gid / spans * 8u + (uint)get_sub_group_id(), first = gid % spans * 64u;
    const uint held = p[16] + row + 1u;
    if (row >= p[17] || held <= p[19]) return;
    float8 q[8];
    float weight[8];
    #pragma unroll
    for (uint h = 0; h < heads; ++h) {
        q[h] = as_float8(intel_sub_group_block_read_ui8(a + p[4] + (row * heads + h) * 128u));
        weight[h] = as_float(a[p[5] + row * heads + h]);
    }
    const float norm = sqrt((float)(heads * 128u));
    for (uint c = first; c < min(first + 64u, held); c += keys) {
        float lo[16], hi[16];
        #pragma unroll
        for (uint n = 0; n < keys; ++n) {
            const float8 k = convert_float8(as_half8(intel_sub_group_block_read_us8((__global const ushort *)(a + p[8]) + min(c + n, held - 1u) * 128u)));
            #pragma unroll
            for (uint h = 0; h < heads; ++h) {
                float x = fma(q[h].s0, k.s0, 0.0f), y = fma(q[h].s1, k.s1, 0.0f);
                x = fma(q[h].s2, k.s2, x);
                y = fma(q[h].s3, k.s3, y);
                x = fma(q[h].s4, k.s4, x);
                y = fma(q[h].s5, k.s5, y);
                lo[n * heads + h] = fma(q[h].s6, k.s6, x);
                hi[n * heads + h] = fma(q[h].s7, k.s7, y);
            }
        }
        const float sum = fmax(mn_gather(lo, 16u) + mn_gather(hi, 16u), 0.0f);
        float acc = 0.0f;
        #pragma unroll
        for (uint h = 0; h < heads; ++h) acc = fma(weight[h], intel_sub_group_shuffle(sum, mine * heads + h), acc);
        if (lane % heads == 0u && c + mine < held) a[p[9] + row * p[18] + c + mine] = as_uint(acc / norm + 0.0f);
    }
}

__attribute__((reqd_work_group_size(128,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(16)))
void intel_find(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    if (p[15] == 4u) mn_find(a, p, 4u);
    else if (p[15] == 8u) mn_find(a, p, 8u);
}

// A score as an integer that orders like it, as attn_ordered.
static inline uint mn_order(uint x) { return x >> 31 ? ~x : x | 0x80000000u; }

// The picks of attn_pick, one group per row, from eight bits of the scores per
// pass instead of one. Sixteen subgroups with their own counts and a
// contiguous range of positions each, so equal scores keep the earliest ones.
__attribute__((reqd_work_group_size(256,1,1)))
__kernel __attribute__((intel_reqd_sub_group_size(16)))
void intel_pick(__global uint *a, __global const uint *w, mn_parameters params) {
    __private const uint *p = params.words;
    const uint row = (uint)get_group_id(0), held = p[16] + row + 1u, top = p[19];
    if (held <= top) return;
    const uint lane = (uint)get_sub_group_local_id(), sub = (uint)get_sub_group_id(), tid = sub * 16u + lane;
    const uint span = (held + 255u) / 256u * 16u, start = min(sub * span, held), end = min(start + span, held);
    __global const uint *from = a + p[9] + row * p[18];
    __local uint bins[16][256];
    __local uint totals[32];
    __local uint chosen[2];
    uint cutoff = 0u, mask = 0u, needed = top, above = 0u;
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) bins[i][tid] = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint base = start; base < end; base += 16u) {
            const uint col = base + lane, key = mn_order(from[min(col, end - 1u)]);
            const uint digit = col < end && (key & mask) == cutoff ? key >> shift & 255u : 256u;
            // Most scores share a few digits: one vote for all lanes with the first lane's.
            const uint lead = sub_group_broadcast_first(digit);
            const uint peers = (uint)sub_group_reduce_add(digit == lead ? 1 : 0);
            if (digit < 256u && (lane == 0u || digit != lead))
                atomic_add(&bins[sub][digit], lane == 0u ? peers : 1u);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // Exactly one digit, counted from the highest, contains the wanted rank.
        const uint bin = 255u - tid;
        uint count = 0u;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) count += bins[i][bin];
        uint prefix = sub_group_scan_inclusive_add(count);
        if (lane == 15u) totals[sub] = prefix;
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i)
            if (i < sub) prefix += totals[i];
        if (prefix - count < needed && needed <= prefix) {
            chosen[0] = bin;
            chosen[1] = needed - (prefix - count);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint digit = chosen[0];
        needed = chosen[1];
        cutoff |= digit << shift;
        mask |= 255u << shift;
        for (uint b = digit + 1u + lane; b < 256u; b += 16u) above += bins[sub][b];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    // The last counts hold the scores equal to the cutoff in this range.
    above = sub_group_reduce_add(above);
    if (lane == 0u) {
        totals[sub] = above;
        totals[16u + sub] = bins[sub][cutoff & 255u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint greater = 0u, equal = 0u;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i)
        if (i < sub) {
            greater += totals[i];
            equal += totals[16u + i];
        }
    __global uint *to = a + p[10] + row * top;
    for (uint base = start; base < end; base += 16u) {
        const uint col = base + lane, key = mn_order(from[min(col, end - 1u)]);
        const uint high = col < end && key > cutoff ? 1u : 0u, tied = col < end && key == cutoff ? 1u : 0u;
        const uint prior = equal + sub_group_scan_exclusive_add(tied);
        const uint keep = high | (tied != 0u && prior < needed ? 1u : 0u);
        const uint at = greater + min(equal, needed) + sub_group_scan_exclusive_add(keep);
        if (keep != 0u) to[at] = col;
        const uint ties = sub_group_reduce_add(tied), kept = sub_group_reduce_add(keep);
        greater += kept - (min(equal + ties, needed) - min(equal, needed));
        equal += ties;
    }
}
#endif
