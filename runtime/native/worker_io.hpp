// Both GPU backends use a binary local pipe. All fields are little-endian.
// Phase 0 experts accept unpacked FP32 matrices in row-major order.
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace nano {
using U32 = std::uint32_t;
constexpr U32 latent = 768;
constexpr U32 hidden = 4096;
constexpr U32 maxExperts = 16;
using Row = std::array<float, latent>;
static_assert(sizeof(float) == 4 && sizeof(double) == 8);

inline bool readBytes(void* dst, size_t bytes, bool eofAllowed = false) {
    const auto received = std::fread(dst, 1, bytes, stdin);
    if (eofAllowed && received == 0 && std::feof(stdin)) return false;
    if (received != bytes) throw std::runtime_error("Incomplete input frame");
    return true;
}

inline void writeBytes(const void* src, size_t bytes) {
    if (std::fwrite(src, 1, bytes, stdout) != bytes)
        throw std::runtime_error("Output pipe failed");
}

template<class Executor> void serve(Executor& executor) {
    const U32 one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
        throw std::runtime_error("Little-endian worker required");
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 ||
        _setmode(_fileno(stdout), _O_BINARY) == -1)
        throw std::runtime_error("Binary mode unavailable");
#endif
    U32 count{};
    readBytes(&count, sizeof(count));
    if (count == 0 || count > maxExperts) throw std::runtime_error("Expected 1..16 experts");
    using Weight = decltype(executor.weight(static_cast<const float*>(nullptr)));
    struct Expert { Weight w1, w2; };
    std::vector<Expert> slots;
    slots.reserve(count);
    {
        std::vector<float> matrix(latent * hidden);
        for (U32 i = 0; i < count; ++i) {
            readBytes(matrix.data(), matrix.size() * sizeof(float));
            auto w1 = executor.weight(matrix.data());
            readBytes(matrix.data(), matrix.size() * sizeof(float));
            slots.push_back({std::move(w1), executor.weight(matrix.data())});
        }
    }
    writeBytes(&one, sizeof(one));
    if (std::fflush(stdout)) throw std::runtime_error("Ready signal failed");

    U32 slot{};
    while (readBytes(&slot, sizeof(slot), true)) {
        if (slot >= count) throw std::runtime_error("Invalid expert slot");
        Row row;
        readBytes(row.data(), sizeof(row));
        const double ms = executor.run(slots[slot].w1, slots[slot].w2, row);
        writeBytes(&ms, sizeof(ms));
        writeBytes(row.data(), sizeof(row));
        if (std::fflush(stdout)) throw std::runtime_error("Response failed");
    }
}
} // namespace nano
