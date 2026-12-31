// SPDX-License-Identifier: MIT
// Host checks for the v1 expert exchange. No device code or oneAPI dependency.
#pragma once
#include "../moenet_backend.h"
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace msy::split {
constexpr uint32_t max_experts = 512, max_rows = 16, max_used = 10, max_jobs = max_rows * max_used;

inline void check_shape(uint32_t latent, uint32_t width, uint32_t jobs, float clamp) {
    if (!latent || latent % 32 || latent > 1536 || !width || width % 32 || width > 7168 ||
        !jobs || jobs > max_jobs || !std::isfinite(clamp) || clamp < 0)
        throw std::runtime_error("unsupported SYCL expert pool geometry");
}

struct placement {
    std::vector<uint32_t> kept;
    std::vector<int32_t> slots;

    // Keep the router's original numbering. A helper has no local weight address.
    placement(const int32_t *map, uint32_t count) {
        if (!map || !count || count > max_experts) throw std::runtime_error("invalid SYCL expert map");
        slots.assign(map, map + count);
        for (uint32_t i = 0; i < count; ++i) {
            if (slots[i] == -1) continue;
            if (slots[i] != int32_t(kept.size())) throw std::runtime_error("local expert slots must ascend without gaps");
            kept.push_back(i);
        }
    }
    // Returned products can arrive in any order. Require each delegated job
    // exactly once, even for repeated selections of the same expert.
    void check_results(const int32_t *ids, uint32_t jobs, const int32_t *positions, uint32_t returned) const {
        if (jobs > max_jobs || returned > jobs) throw std::runtime_error("invalid SYCL expert job count");
        std::array<bool, max_jobs> seen{};
        for (uint32_t i = 0; i < returned; ++i) {
            const uint32_t pos = uint32_t(positions[i]);
            if (pos >= jobs || seen[pos]) throw std::runtime_error("invalid SYCL expert job number");
            seen[pos] = true;
        }
        for (uint32_t i = 0; i < jobs; ++i)
            if (uint32_t(ids[i]) >= slots.size() || (slots[ids[i]] < 0) != seen[i])
                throw std::runtime_error("SYCL expert products do not match placement");
    }
};

inline void check_selection(const uint32_t *ids, uint32_t count, uint64_t matrices) {
    if (!ids || !count || count > matrices || matrices > max_experts) throw std::runtime_error("invalid helper expert list");
    std::array<bool, max_experts> seen{};
    for (uint32_t i = 0; i < count; ++i) {
        if (ids[i] >= matrices || seen[ids[i]]) throw std::runtime_error("invalid helper expert number");
        seen[ids[i]] = true;
    }
}
} // namespace msy::split
