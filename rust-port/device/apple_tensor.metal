// The products of apple_packed.metal with Metal 4 tensor operations, which
// GPUs of family 10 and later run on the matrix units of their cores. One
// operation covers one K32 block, so every integer sum gets its own scales.
// Compiled only with the tensor library, see apple_matrix.metal.
#if defined(MOENET_APPLE_MATRIX) && MOENET_APPLE_MATRIX == 10

// Apple's header takes int8_t and refuses char, which is another type.
typedef tensor<device int8_t, dextents<int, 2>, tensor_inline> ap_device;
typedef tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> ap_group;

// The system deals the elements of a result to the threads. The capacity may
// exceed the 16 to 64 elements that a thread gets, with invalid ones among
// them. The loops run to a constant, so that they can be unrolled.
#define AP_HELD 64

// M rows by 64 outputs for one SIMD group. Codes of whole rows are read in
// place. Rows from `live` on are computed from whatever is there and are not
// stored: the host only chooses this kernel if they end inside the arena.
template <int M>
static inline void ap_dense_tensor(device uint *a, device uint *w, constant const uint *p, uint first, uint tile) {
    constexpr int HELD = M > 16 ? 128 : AP_HELD;
    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(M, 64, 32, false, true, false);
    mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
    uint blocks = p[4] / 32u, live = min(p[13] - first, uint(M));
    auto s = multiply.template get_destination_cooperative_tensor<ap_device, ap_device, int>();
    float sum[HELD];
    for (int i = 0; i < HELD; ++i) sum[i] = 0.0f;
    int held = int(min(uint(s.get_capacity()), uint(HELD)));
    device uint *codes = a + (p[2] + first * blocks * 8u);
    for (uint b = 0; b < blocks; ++b) {
        device uint *panel = w + (tile * blocks + b) * AP_Q8;
        #pragma unroll
        for (int i = 0; i < HELD; ++i)
            if (i < held && s.is_valid_element(i)) s[i] = 0;
        ap_device x((device int8_t *)(codes + b * 8u), dextents<int, 2>(32, M), array<int, 2>{1, int(blocks * 32u)});
        ap_device y((device int8_t *)panel, dextents<int, 2>(32, 64), array<int, 2>{1, 32});
        multiply.run(x, y, s);
        #pragma unroll
        for (int i = 0; i < HELD; ++i) {
            if (i >= held || !s.is_valid_element(i)) continue;
            auto at = s.get_multidimensional_index(i); // the output, then the row
            uint col = uint(at[0]), row = uint(at[1]);
            if (row >= live) continue;
            uint bits = panel[512u + col / 2u] >> (col % 2u * 16u);
            float step = as_type<float>(a[p[3] + (first + row) * blocks + b]);
            sum[i] = fma(float(s[i]), mn_scale(p[7], bits & 65535u) * step, sum[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < HELD; ++i) {
        if (i >= held || !s.is_valid_element(i)) continue;
        auto at = s.get_multidimensional_index(i);
        uint row = uint(at[1]);
        if (row < live)
            a[ap_out(p, first + row, tile) + tile * 64u + uint(at[0])] = as_type<uint>(p[12] != 0u ? mn_act(sum[i]) : sum[i]);
    }
}

// Groups of 16 rows. A last group of at most eight takes the small operation.
kernel void apple_dense_tensor(device uint *a [[buffer(0)]],
                               device uint *w [[buffer(1)]],
                               constant const uint *p [[buffer(2)]],
                               uint3 grid [[threadgroup_position_in_grid]]) {
    uint tiles = p[5] / 64u, first = grid.x / tiles * 16u, tile = grid.x % tiles;
    if (first >= p[13]) return;
#if MOENET_MPP_ROWS == 8
    if (p[13] - first <= 8u) {
        ap_dense_tensor<8>(a, w, p, first, tile);
        return;
    }
#endif
    ap_dense_tensor<16>(a, w, p, first, tile);
}

// Groups of 32 rows for wide batches: one pass over the weights serves twice
// as many rows.
kernel void apple_dense_wide_tensor(device uint *a [[buffer(0)]],
                                    device uint *w [[buffer(1)]],
                                    constant const uint *p [[buffer(2)]],
                                    uint3 grid [[threadgroup_position_in_grid]]) {
    uint tiles = p[5] / 64u, first = grid.x / tiles * 32u, tile = grid.x % tiles;
    if (first >= p[13]) return;
    if (p[13] - first <= 16u) ap_dense_tensor<16>(a, w, p, first, tile);
    else ap_dense_tensor<32>(a, w, p, first, tile);
}

// One record of up to eight jobs by 64 outputs. The jobs' codes lie apart
// and the weights have to be widened, so both go through threadgroup memory.
kernel void apple_expert_tensor(device uint *a [[buffer(0)]],
                                device const uint *w [[buffer(1)]],
                                constant const uint *p [[buffer(2)]],
                                uint3 grid [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(MOENET_MPP_ROWS, 64, 32, false, true, false);
    mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
    threadgroup uint x[MOENET_MPP_ROWS * 8], y[512];
    uint blocks = p[4] / 32u, tiles = p[5] / 64u;
    uint record = p[14] + grid.x / tiles * 10u, tile = grid.x % tiles;
    uint live = a[record + 1u];
    if (live == 0u) return;
    uint expert = a[record];
    if (expert < p[10] || expert >= p[11]) return;
    uint out[8], row[8];
    for (uint r = 0; r < 8u; ++r) {
        uint job = a[record + 2u + (r < live ? r : 0u)];
        row[r] = (p[8] == 1u ? job / 10u : job) * blocks;
        out[r] = p[1] + job * p[6] + tile * 64u;
    }
    uint base = ((expert - p[10]) * tiles + tile) * blocks * AP_MX;
    auto s = multiply.template get_destination_cooperative_tensor<ap_group, ap_group, int>();
    float sum[AP_HELD];
    for (int i = 0; i < AP_HELD; ++i) sum[i] = 0.0f;
    int held = int(min(uint(s.get_capacity()), uint(AP_HELD)));
    ap_group left((threadgroup int8_t *)x, dextents<int, 2>(32, MOENET_MPP_ROWS), array<int, 2>{1, 32});
    ap_group right((threadgroup int8_t *)y, dextents<int, 2>(32, 64), array<int, 2>{1, 32});
    for (uint i = lane; i < uint(MOENET_MPP_ROWS) * 8u; i += 32u) x[i] = 0u;
    for (uint b = 0; b < blocks; ++b) {
        device const uint *panel = w + (base + b * AP_MX);
        for (uint i = lane; i < 64u; i += 32u) x[i] = a[p[2] + (row[i / 8u] + b) * 8u + i % 8u];
        for (uint i = lane; i < 256u; i += 32u) {
            uint v = panel[i], to = i / 4u * 8u + i % 4u;
            y[to] = ap_expand(v & 0x0f0f0f0fu);
            y[to + 4u] = ap_expand((v >> 4u) & 0x0f0f0f0fu);
        }
        #pragma unroll
        for (int i = 0; i < AP_HELD; ++i)
            if (i < held && s.is_valid_element(i)) s[i] = 0;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(left, right, s);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int i = 0; i < AP_HELD; ++i) {
            if (i >= held || !s.is_valid_element(i)) continue;
            auto at = s.get_multidimensional_index(i);
            uint col = uint(at[0]), r = uint(at[1]);
            if (r >= live) continue;
            uint e = panel[256u + col / 4u] >> (col % 4u * 8u);
            sum[i] = fma(float(s[i]), ap_exponent(e & 255u) * as_type<float>(a[p[3] + row[r] + b]), sum[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < AP_HELD; ++i) {
        if (i >= held || !s.is_valid_element(i)) continue;
        auto at = s.get_multidimensional_index(i);
        uint r = uint(at[1]);
        if (r < live) a[out[r] + uint(at[0])] = as_type<uint>(p[12] != 0u ? mn_act(sum[i]) : sum[i]);
    }
}

// Up to 32 jobs of one expert by 64 outputs, in two operations of 16 rows
// that share the widened weights.
kernel void apple_expert_wide_tensor(device uint *a [[buffer(0)]],
                                     device const uint *w [[buffer(1)]],
                                     constant const uint *p [[buffer(2)]],
                                     uint3 grid [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true, false);
    mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
    threadgroup uint x[256], y[512];
    uint blocks = p[4] / 32u, tiles = p[5] / 64u, tile = grid.x % tiles;
    ap_jobs j = ap_find(a, p, grid.x / tiles);
    if (j.live == 0u) return;
    uint3 place[32];
    for (uint r = 0; r < j.live; ++r) place[r] = ap_place(a, p, j, r);
    uint base = ((j.expert - p[10]) * tiles + tile) * blocks * AP_MX;
    auto s = multiply.template get_destination_cooperative_tensor<ap_group, ap_group, int>();
    float sum[2][AP_HELD];
    for (int i = 0; i < AP_HELD; ++i) sum[0][i] = sum[1][i] = 0.0f;
    int held = int(min(uint(s.get_capacity()), uint(AP_HELD)));
    ap_group right((threadgroup int8_t *)y, dextents<int, 2>(32, 64), array<int, 2>{1, 32});
    for (uint i = lane; i < 256u; i += 32u) x[i] = 0u; // absent jobs
    for (uint b = 0; b < blocks; ++b) {
        device const uint *panel = w + (base + b * AP_MX);
        for (uint i = lane; i < j.live * 8u; i += 32u) x[i] = a[place[i / 8u].x + b * 8u + i % 8u];
        for (uint i = lane; i < 256u; i += 32u) {
            uint v = panel[i], to = i / 4u * 8u + i % 4u;
            y[to] = ap_expand(v & 0x0f0f0f0fu);
            y[to + 4u] = ap_expand((v >> 4u) & 0x0f0f0f0fu);
        }
        for (uint part = 0; part * 16u < j.live; ++part) {
            #pragma unroll
            for (int i = 0; i < AP_HELD; ++i)
                if (i < held && s.is_valid_element(i)) s[i] = 0;
            ap_group left((threadgroup int8_t *)(x + part * 128u), dextents<int, 2>(32, 16), array<int, 2>{1, 32});
            simdgroup_barrier(mem_flags::mem_threadgroup);
            multiply.run(left, right, s);
            #pragma unroll
            for (int i = 0; i < AP_HELD; ++i) {
                if (i >= held || !s.is_valid_element(i)) continue;
                auto at = s.get_multidimensional_index(i);
                uint col = uint(at[0]), r = part * 16u + uint(at[1]);
                if (r >= j.live) continue;
                uint e = panel[256u + col / 4u] >> (col % 4u * 8u);
                sum[part][i] = fma(float(s[i]), ap_exponent(e & 255u) * as_type<float>(a[place[r].y + b]), sum[part][i]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint part = 0; part * 16u < j.live; ++part) {
        #pragma unroll
        for (int i = 0; i < AP_HELD; ++i) {
            if (i >= held || !s.is_valid_element(i)) continue;
            auto at = s.get_multidimensional_index(i);
            uint r = part * 16u + uint(at[1]);
            if (r < j.live)
                a[place[r].z + tile * 64u + uint(at[0])] = as_type<uint>(p[12] != 0u ? mn_act(sum[part][i]) : sum[part][i]);
        }
    }
}
#endif
