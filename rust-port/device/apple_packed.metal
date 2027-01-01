// Products for Apple GPUs from weights rearranged once at loading. A tile
// holds one K32 block of 64 outputs: the eight code words of output 0, those
// of output 1 and so on, then the 64 scales. MXFP4 has four words per output
// and one exponent byte. Codes and scales are those of the file, only their
// places change. Integer sums and the order of the rounded sums are those of
// quant_project, so the outputs have the same bits.
#define AP_Q8 544u
#define AP_MX 272u

// Every thread computes one output. The 32 threads of a SIMD group load the
// input codes of a block together and pass them on by broadcast, so nothing
// is loaded twice and nothing goes through threadgroup memory.
struct ap_rows {
    uint codes[8]; // first word of the row's codes
    uint steps[8]; // first scale
    uint out[8];   // first output word
};

static inline float4 ap_float(uint x) { return float4(as_type<char4>(x)); }

static inline float ap_exponent(uint e) {
    return as_type<float>(e < 2u ? 2097152u << e : (e - 1u) << 23u);
}

static inline uint ap_at(device const uint *w, uint offset) {
    uint i = offset >> 2u, bit = (offset & 3u) * 8u;
    uint x = w[i];
    return bit == 0u ? x : (x >> bit) | (w[i + 1u] << (32u - bit));
}

static inline uint ap_expand(uint x) {
    uint low = x & 0x03030303u, big = (x >> 2u) & 0x01010101u, sign = (x >> 3u) & 0x01010101u;
    uint both = low & (low >> 1u) & 0x01010101u;
    uint size = low + ((big * 255u) & (0x04040404u + low + (both << 1u)));
    uint mask = sign * 255u;
    return (size & ~mask) | (((0x80808080u - size) ^ 0x80808080u) & mask);
}

// FORM 0 is a Q8_0 tile, 1 an MXFP4 tile, 2 a row of the file in either kind.
// `base` is the tile's first word, or the row's first byte.
template <int FORM>
static inline float ap_block(device const uint *w, uint base, uint at, uint kind, uint b, thread float4 *c) {
    if (FORM == 0) {
        uint i = base + b * AP_Q8;
        for (uint j = 0; j < 8u; ++j) c[j] = ap_float(w[i + at * 8u + j]);
        uint bits = w[i + 512u + at / 2u] >> (at % 2u * 16u);
        return mn_scale(kind, bits & 65535u);
    }
    if (FORM == 1 || kind == 39u) {
        uint i = FORM == 1 ? base + b * AP_MX : base + b * 17u;
        for (uint j = 0; j < 4u; ++j) {
            uint x = FORM == 1 ? w[i + at * 4u + j] : ap_at(w, i + 1u + j * 4u);
            c[j] = ap_float(ap_expand(x & 0x0f0f0f0fu));
            c[j + 4u] = ap_float(ap_expand((x >> 4u) & 0x0f0f0f0fu));
        }
        uint e = FORM == 1 ? w[i + 256u + at / 4u] >> (at % 4u * 8u) : ap_at(w, i);
        return ap_exponent(e & 255u);
    }
    uint i = base + b * 34u;
    for (uint j = 0; j < 8u; ++j) c[j] = ap_float(ap_at(w, i + 2u + j * 4u));
    return mn_scale(kind, ap_at(w, i) & 65535u);
}

template <int FORM, int R>
static inline void ap_product(device uint *a, device const uint *w, constant const uint *p,
                              thread const ap_rows &rows, uint live, uint base, uint at, uint col, uint lane) {
    uint blocks = p[4] / 32u, word = lane % 8u;
    float sum[R];
    for (int r = 0; r < R; ++r) sum[r] = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        float4 c[8];
        float scale = ap_block<FORM>(w, base, at, p[7], b, c);
        for (uint first = 0; first < uint(R); first += 4u) {
            uint most = min(uint(R) - first, 4u);
            float4 mine = ap_float(a[rows.codes[first + lane / 8u % most] + b * 8u + word]);
            for (uint r = 0; r < most; ++r) {
                float s = 0.0f;
                for (uint j = 0; j < 8u; ++j) s += dot(c[j], simd_broadcast(mine, ushort(r * 8u + j)));
                float step = as_type<float>(a[rows.steps[first + r] + b]);
                sum[first + r] = fma(s, scale * step, sum[first + r]);
            }
        }
    }
    if (col < p[5]) {
        for (uint r = 0; r < live; ++r)
            a[rows.out[r] + col] = as_type<uint>(p[12] != 0u ? mn_act(sum[r]) : sum[r]);
    }
}

// Absent rows repeat the first one and are not stored.
template <int FORM>
static inline void ap_products(device uint *a, device const uint *w, constant const uint *p,
                               thread const ap_rows &rows, uint live, uint base, uint at, uint col, uint lane) {
    if (live == 1u) ap_product<FORM, 1>(a, w, p, rows, live, base, at, col, lane);
    else if (live == 2u) ap_product<FORM, 2>(a, w, p, rows, live, base, at, col, lane);
    else if (live <= 4u) ap_product<FORM, 4>(a, w, p, rows, live, base, at, col, lane);
    else if (live == 5u) ap_product<FORM, 5>(a, w, p, rows, live, base, at, col, lane);
    else ap_product<FORM, 8>(a, w, p, rows, live, base, at, col, lane);
}

// Where a row's outputs start, so that adding the column gives the place. In
// a joined product, p[20..24] are the ends of up to four matrices and p[24..28]
// their outputs, each without gaps between its rows. Every end is a whole tile.
static inline uint ap_out(constant const uint *p, uint row, uint tile) {
    if (p[20] == 0u) return p[1] + row * p[6];
    uint i = 0;
    while (i < 3u && tile * 64u >= p[20u + i]) ++i;
    uint start = i == 0u ? 0u : p[19u + i];
    return p[24u + i] + row * (p[20u + i] - start) - start;
}

// Up to eight rows by 64 outputs.
template <bool PACKED>
static inline void ap_dense(device uint *a, device const uint *w, constant const uint *p, uint gid, uint tid, uint lane) {
    uint n = p[5], blocks = p[4] / 32u, tiles = (n + 63u) / 64u;
    uint first = gid / tiles * 8u, tile = gid % tiles, col = tile * 64u + tid;
    if (first >= p[13]) return;
    uint live = min(p[13] - first, 8u);
    ap_rows rows;
    for (uint r = 0; r < 8u; ++r) {
        uint row = first + (r < live ? r : 0u);
        rows.codes[r] = p[2] + row * blocks * 8u;
        rows.steps[r] = p[3] + row * blocks;
        rows.out[r] = ap_out(p, row, tile);
    }
    if (PACKED) ap_products<0>(a, w, p, rows, live, tile * blocks * AP_Q8, tid, col, lane);
    else ap_products<2>(a, w, p, rows, live, min(col, n - 1u) * blocks * (p[7] == 39u ? 17u : 34u), 0u, col, lane);
}

#define AP_KERNEL(name)                                                      \
    kernel void name(device uint *a [[buffer(0)]],                           \
                     device const uint *w [[buffer(1)]],                     \
                     constant const uint *p [[buffer(2)]],                   \
                     uint3 grid [[threadgroup_position_in_grid]],            \
                     uint tid [[thread_index_in_threadgroup]],               \
                     uint lane [[thread_index_in_simdgroup]])

// Two SIMD groups of 32 outputs each.
AP_KERNEL(apple_dense) { ap_dense<true>(a, w, p, grid.x, tid, lane); }

// The same from the file's layout, for widths that fill no whole tile.
AP_KERNEL(apple_thin) { ap_dense<false>(a, w, p, grid.x, tid, lane); }

// 64 outputs of one expert for the jobs of one record. Records of wide
// batches have the same form. Places without a job hold a count of zero.
AP_KERNEL(apple_expert) {
    uint blocks = p[4] / 32u, tiles = p[5] / 64u;
    uint record = p[14] + grid.x / tiles * 10u, tile = grid.x % tiles;
    uint live = a[record + 1u];
    if (live == 0u) return;
    uint expert = a[record];
    if (expert < p[10] || expert >= p[11]) return;
    ap_rows rows;
    for (uint r = 0; r < 8u; ++r) {
        uint job = a[record + 2u + (r < live ? r : 0u)];
        uint row = (p[8] == 1u ? job / 10u : job) * blocks;
        rows.codes[r] = p[2] + row * 8u;
        rows.steps[r] = p[3] + row;
        rows.out[r] = p[1] + job * p[6];
    }
    uint base = ((expert - p[10]) * tiles + tile) * blocks * AP_MX;
    ap_products<1>(a, w, p, rows, live, base, tid, tile * 64u + tid, lane);
}

// Loading. p[0] tiles from p[2] on, p[1] blocks per row, the file's rows at
// word p[5] of the source. One group of 64 threads per tile, one output each.
AP_KERNEL(apple_pack_q8) {
    uint blocks = p[1], tile = grid.x;
    if (tile >= p[0]) return;
    uint from = ((tile / blocks * 64u + tid) * blocks + tile % blocks) * 34u + p[5] * 4u;
    uint to = (p[2] + tile) * AP_Q8;
    for (uint j = 0; j < 8u; ++j) a[to + tid * 8u + j] = ap_at(w, from + 2u + j * 4u);
    // Pairs of threads share a word: the even one writes both scales.
    if (lane % 2u == 0u) {
        uint low = ap_at(w, from) & 65535u, high = ap_at(w, from + blocks * 34u) & 65535u;
        a[to + 512u + tid / 2u] = low | (high << 16u);
    }
}

AP_KERNEL(apple_pack_mx) {
    uint blocks = p[1], tile = grid.x;
    if (tile >= p[0]) return;
    uint from = ((tile / blocks * 64u + tid) * blocks + tile % blocks) * 17u + p[5] * 4u;
    uint to = (p[2] + tile) * AP_MX;
    for (uint j = 0; j < 4u; ++j) a[to + tid * 4u + j] = ap_at(w, from + 1u + j * 4u);
    if (lane % 4u == 0u) {
        uint word = 0u;
        for (uint j = 0; j < 4u; ++j) word |= (ap_at(w, from + j * blocks * 17u) & 255u) << (j * 8u);
        a[to + 256u + tid / 4u] = word;
    }
}

// Up to 32 rows from one pass over the weights, for wide batches. `place`
// gives each row's first code word, first scale and first output word.
template <int FORM>
static inline void ap_wide(device uint *a, device const uint *w, constant const uint *p,
                           thread const uint3 *place, uint live, uint base, uint tid, uint col, uint lane) {
    uint blocks = p[4] / 32u, word = lane % 8u;
    float sum[32];
    for (uint r = 0; r < 32u; ++r) sum[r] = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        float4 c[8];
        float scale = ap_block<FORM>(w, base, tid, p[7], b, c);
        for (uint first = 0; first < live; first += 4u) {
            uint most = min(live - first, 4u);
            float4 mine = ap_float(a[place[first + lane / 8u % most].x + b * 8u + word]);
            #pragma unroll
            for (uint r = 0; r < 4u; ++r) {
                if (r >= most) break;
                float s = 0.0f;
                for (uint j = 0; j < 8u; ++j) s += dot(c[j], simd_broadcast(mine, ushort(r * 8u + j)));
                sum[first + r] = fma(s, scale * as_type<float>(a[place[first + r].y + b]), sum[first + r]);
            }
        }
    }
    for (uint r = 0; r < live; ++r)
        a[place[r].z + col] = as_type<uint>(p[12] != 0u ? mn_act(sum[r]) : sum[r]);
}

// 32 rows of a dense product by 64 outputs.
AP_KERNEL(apple_dense_wide) {
    uint blocks = p[4] / 32u, tiles = p[5] / 64u;
    uint first = grid.x / tiles * 32u, tile = grid.x % tiles;
    if (first >= p[13]) return;
    uint live = min(p[13] - first, 32u);
    uint3 place[32];
    for (uint r = 0; r < live; ++r) {
        uint row = first + r;
        place[r] = uint3(p[2] + row * blocks * 8u, p[3] + row * blocks, ap_out(p, row, tile));
    }
    ap_wide<0>(a, w, p, place, live, tile * blocks * AP_Q8, tid, tile * 64u + tid, lane);
}

// Jobs of one expert lie in consecutive records of eight. p[17] has each
// expert's first record and, 512 words on, its jobs. Every fourth record
// answers for four, the others return at once.
struct ap_jobs {
    uint expert, live, first; // no jobs: nothing to do for this group
};

static inline ap_jobs ap_find(device const uint *a, constant const uint *p, uint record) {
    ap_jobs j = {0u, 0u, p[14] + record * 10u};
    if (a[j.first + 1u] == 0u) return j;
    j.expert = a[j.first];
    if (j.expert < p[10] || j.expert >= p[11]) return j;
    uint rank = record - a[p[17] + j.expert];
    if (rank % 4u == 0u) j.live = min(a[p[17] + 512u + j.expert] - rank * 8u, 32u);
    return j;
}

static inline uint3 ap_place(device const uint *a, constant const uint *p, ap_jobs j, uint r) {
    uint job = a[j.first + r / 8u * 10u + 2u + r % 8u], blocks = p[4] / 32u;
    uint row = (p[8] == 1u ? job / 10u : job) * blocks;
    return uint3(p[2] + row * 8u, p[3] + row, p[1] + job * p[6]);
}

// Up to 32 jobs of one expert by 64 outputs.
AP_KERNEL(apple_expert_wide) {
    uint blocks = p[4] / 32u, tiles = p[5] / 64u, tile = grid.x % tiles;
    ap_jobs j = ap_find(a, p, grid.x / tiles);
    if (j.live == 0u) return;
    uint3 place[32];
    for (uint r = 0; r < j.live; ++r) place[r] = ap_place(a, p, j, r);
    uint base = ((j.expert - p[10]) * tiles + tile) * blocks * AP_MX;
    ap_wide<1>(a, w, p, place, j.live, base, tid, tile * 64u + tid, lane);
}
