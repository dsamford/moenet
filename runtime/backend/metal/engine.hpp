// What the backend needs from a GPU with unified memory: buffers that the host can read and write, and an ordered list of
// kernel runs. engine_metal.mm implements it with Metal, emulate/engine.cpp with threads of the host, for tests.
// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>

namespace mmt {

// What matters in a compiler's message: the first error, on one line, without folders. It may end up in public reports.
inline std::string first_error(const std::string &text) {
    size_t at = text.find("error:");
    if (at == std::string::npos) at = 0;
    const size_t from = at ? text.rfind('\n', at) + 1 : 0;  // 0 if there is no line before
    std::string line = text.substr(from, text.find('\n', from) - from);
    at = line.find("error:");
    const size_t folder = at == std::string::npos ? at : line.find_last_of("/\\", at);
    if (folder != std::string::npos) line.erase(0, folder + 1);
    // Framework diagnostics can also quote a private file name in the message,
    // including paths with spaces. Don't try to guess where the name ends.
    if (line.find_first_of("/\\") != std::string::npos) return "Metal diagnostic omitted (contains a path)";
    for (char &c : line) if ((unsigned char)c < 32 || c == 127) c = ' ';
    if (line.size() <= 240) return line;
    size_t end = 237;
    while (end && (line[end] & 0xc0) == 0x80) --end;
    return line.substr(0, end) + "...";
}

struct facts {
    std::string name, arch, driver;
    uint64_t memory_total = 0, memory_free = 0, max_allocation = 0;
    bool matrix_unit = false;  // the GPU family is known to have int8 matrix units
};

struct engine {
    virtual ~engine() = default;
    // Host address of a buffer, valid for both sides. Throws when there is no memory left.
    virtual void *alloc(size_t bytes, const char *what) = 0;
    virtual void free(void *p) = 0;
    // Buffer 0 holds `params`, the pointers follow. They may point into buffers. x by y threads in groups of `group` by 1.
    virtual void run(const char *kernel, const void *params, size_t bytes, std::initializer_list<const void *> buffers, uint32_t x, uint32_t y, uint32_t group) = 0;
    virtual void flush() = 0;  // start what was recorded
    virtual void wait() = 0;   // until everything is done; throws if anything failed. Only then may the host touch buffers in use.
    // Ask the system to keep all buffers resident, again and again for a while after every wait(). Also keep the
    // GPU's clock up in short pauses: never, unless the Mac runs on its battery, or on battery too.
    enum class awake { never, mains, always };
    virtual void keep(awake when) = 0;
    // Compiles the kernels that use tensor operations, for `fewest` (8 or 16) to 16 rows. False, with the reason, if
    // this system cannot.
    virtual bool tensors(uint32_t fewest, std::string &why) = 0;
};

int count();                         // usable devices
facts query(int index);
std::unique_ptr<engine> open(int index);

}  // namespace mmt
