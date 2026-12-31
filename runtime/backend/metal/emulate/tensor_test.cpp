// Runs the products of tensor.metal alone, emulated, for 1, 2 and 4 and all multiples of 8 and 16 rows up to 32 and several ways to deal a result to the threads:
// every sum must be exact, and nothing outside the rows of one operation may be written. SPDX-License-Identifier: MIT
#include "../engine.hpp"
#include "../params.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

typedef unsigned int uint;
namespace msl { extern uint tensor_slots; }

int main() {
    // Refusals appear in device inventory and in the shareable Mac check archive.
    if (mmt::first_error("note\n/Users/test/a.metal:3: error: bad type\nmore") != "a.metal:3: error: bad type" ||
        mmt::first_error("error: failed to read /Users/Private Data/x").find("Private") != std::string::npos ||
        mmt::first_error("cannot read C:\\Private\\x").find("Private") != std::string::npos ||
        mmt::first_error("a\rb") != "a b" ||
        mmt::first_error(std::string(236, 'a') + "\xe2\x82\xac more") != std::string(236, 'a') + "...") {
        std::fprintf(stderr, "unsafe Metal diagnostic\n");
        return 1;
    }
    const uint K = 96, N = 128, B = 32, T = 64, most = 32, stride = N + 5, guard = 64;
    const auto gpu = mmt::open(0);
    auto *code = (int8_t *) gpu->alloc(K * N, "test"), *in = (int8_t *) gpu->alloc(K * most, "test");
    auto *scale = (uint16_t *) gpu->alloc(K / B * N * 2, "test");
    auto *d = (float *) gpu->alloc(K / B * most * 4, "test"), *y = (float *) gpu->alloc((2 * guard + stride * most) * 4, "test");
    uint seed = 7, failed = 0, tests = 0;
    const auto next = [&] { seed = seed * 1664525u + 1013904223u; return seed ^ seed >> 15; };
    for (uint i = 0; i < K * N; ++i) code[i] = i / B % 5 ? (int8_t) (next() >> 9) : -128;
    for (uint i = 0; i < K * most; ++i) in[i] = i / B % 3 ? (int8_t) (next() >> 9) : -128;
    static const uint16_t halves[] = {0x3c00, 0x4000, 0xc000, 0x3800};  // 1, 2, -2, 0.5: all sums stay exact
    static const float values[] = {1.0f, 2.0f, -2.0f, 0.5f};
    uint pick[K / B * N];
    for (uint i = 0; i < K / B * N; ++i) scale[i] = halves[pick[i] = next() >> 8 & 3];
    for (uint i = 0; i < K / B * most; ++i) d[i] = values[next() >> 8 & 3];
    const std::vector<int8_t> all_in(in, in + K * most);
    const std::vector<float> all_d(d, d + K / B * most);
    for (const uint slots : {0u, 16u, 32u, 48u, 64u, 80u}) {
        msl::tensor_slots = slots;
        for (const uint M : {8u, 16u}) for (uint used = 1; used <= most; used = used < 4 ? 2 * used : used < M ? M : used + M) {
            // As in the backend, fewer rows are filled up to M with rows of zeros, whose sums must be zero.
            const uint rows = (used + M - 1) / M * M;
            for (uint i = 0; i < K * most; ++i) in[i] = i < K * used ? all_in[i] : 0;
            for (uint i = 0; i < K / B * most; ++i) d[i] = i < K / B * used ? all_d[i] : 0.0f;
            // Every element of the whole buffer starts as a mark; only [rows, N] may change.
            const uint32_t mark = 0x7fc0beefu;
            for (uint i = 0; i < 2 * guard + stride * most; ++i) std::memcpy(y + i, &mark, 4);
            const product_args p{K, B / 4, K / 4, 1, K / B, stride};
            const std::string name = "product_tensor_" + std::to_string(M);
            gpu->run(name.c_str(), &p, sizeof p, {code, scale, in, d, y + guard}, N / T * 32, rows / M, 32);
            gpu->wait();
            uint wrong = 0, outside = 0;
            for (uint i = 0; i < 2 * guard + stride * most; ++i) {
                const uint at = i - guard, r = at / stride, n = at % stride;
                if (i < guard || r >= rows || n >= N) { outside += std::memcmp(y + i, &mark, 4) != 0; continue; }
                float want = 0;
                for (uint b = 0; b < K / B; ++b) {
                    int s = 0;
                    for (uint k = 0; k < B; ++k) s += code[(n / T * (K / B) * T + b * T + n % T) * B + k] * in[r * K + b * B + k];
                    want += (float) s * values[pick[(n / T * (K / B) + b) * T + n % T]] * d[r * (K / B) + b];
                }
                wrong += !(y[i] == want);
            }
            // More than 64 slots don't fit: outputs must then be missing, which the backend's test at opening finds.
            const bool ok = !outside && (slots <= 64 ? !wrong : wrong > 0);
            ++tests;
            failed += !ok;
            if (!ok) std::printf("%u slots, %u rows by %u: %u wrong, %u outside\n", slots, used, M, wrong, outside);
        }
    }
    std::printf("%s: %u of %u tests failed\n", failed ? "FAILED" : "PASSED", failed, tests);
    return failed ? 1 : 0;
}
