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
    virtual void keep() = 0;   // ask the system to keep all buffers resident
    // Compiles the kernels that use tensor operations, for `fewest` (4, 8 or 16) to 16 rows. False, with the reason, if
    // this system cannot.
    virtual bool tensors(uint32_t fewest, std::string &why) = 0;
};

int count();                         // usable devices
facts query(int index);
std::unique_ptr<engine> open(int index);

}  // namespace mmt
