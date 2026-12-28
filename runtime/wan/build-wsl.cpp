// Linux segment worker. No coordinator, no recursive offloading. Hook symbols
// from the shared graph must still link. Fail closed on a wrong graph.
#include "ggml.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {
[[noreturn]] void fail(const char *reason) {
    std::fprintf(stderr, "moenet worker: %s\n", reason);
    std::fflush(stderr);
    std::_Exit(74);
}

// The shared bridge includes the coordinator send callback. It must be
// unreachable on a worker even if the caller supplies a mask.
struct Link {
    uint32_t seq = 0;
    std::mutex mutex;
    [[noreturn]] void transfer(void *, int, bool) {
        fail("unexpected coordinator call from a Linux worker");
    }
};
}

#include "segment-bridge.inc"

bool moenet_enabled(int) { return false; }
bool moenet_verifying() { return false; }
bool moenet_omitted(int layer) { return moenet_outside(layer); }
ggml_tensor *moenet_verify(ggml_context *, int, ggml_tensor *, ggml_tensor *) {
    fail("unexpected verify callback");
}
ggml_tensor *moenet_build(ggml_context *, int, ggml_tensor *, ggml_tensor *, ggml_tensor *) {
    fail("unexpected expert callback");
}
