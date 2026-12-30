#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>

// Defined in segment-bridge.inc. Identify transport by its native callback,
// never by an operator-controlled name or the generic CUSTOM operation type.
bool moenet_is_transport(const ggml_tensor *node);

namespace moenet_gpu {
// One process owns one model role. Bind once, after backend registration,
// so a later environment change cannot silently disable the guard.
inline ggml_backend_dev_t requested_device() {
    static const auto device = []() -> ggml_backend_dev_t {
        const char *name = std::getenv("MOENET_STRICT_GPU");
        if (!name) return nullptr;
        size_t prefix=std::strncmp(name,"Vulkan",6)==0?6:0;
#ifdef _WIN32
        if(std::strncmp(name,"CUDA",4)==0 && std::getenv("MOENET_COORDINATOR_PCI")) prefix=4;
#endif
        if (!prefix || !name[prefix] || (name[prefix]=='0' && name[prefix+1]) ||
            name[prefix + std::strspn(name + prefix, "0123456789")] != '\0') {
            throw std::runtime_error("MOENET_STRICT_GPU requires an exact GPU device name");
        }
        auto *dev = ggml_backend_dev_by_name(name);
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU ||
            std::strcmp(ggml_backend_dev_name(dev), name) != 0) {
            throw std::runtime_error("requested discrete GPU device unavailable");
        }
        return dev;
    }();
    return device;
}

// Keep a prepared graph per row count, unless MOENET_ROW_GRAPHS=0. Only a
// strict GPU context uses this. CPU references keep the original scheduler.
inline bool row_graphs() {
    static const bool enabled = [] {
        const char *value = std::getenv("MOENET_ROW_GRAPHS");
        if (value && std::strcmp(value, "0") != 0 && std::strcmp(value, "1") != 0)
            throw std::runtime_error("MOENET_ROW_GRAPHS must be 0 or 1");
        return requested_device() && !(value && *value == '0');
    }();
    return enabled;
}

inline std::set<ggml_backend_sched_t> &announced_schedulers() {
    static thread_local std::set<ggml_backend_sched_t> announced;
    return announced;
}

// The context's first scheduler already announced the guard. Every graph is
// still checked. Report additions only together with the shader log.
inline void row_graph_added(ggml_backend_sched_t sched, unsigned rows, int outputs, size_t count) {
    announced_schedulers().insert(sched);
    const char *log = std::getenv("MOENET_GPU_SHADERS");
    if (log && std::strcmp(log, "1") == 0)
        std::fprintf(stderr, "MOENET_GPU_GRAPH rows %u outputs %d, %zu in this context\n", rows, outputs, count);
}

// Decode and KV-shift allocate their graphs before graph_compute. Inspect
// actual assignments on every invocation, including a reused graph. This
// checks scheduling without copying tensor values or timing GPU execution.
inline void check_graph(ggml_backend_sched_t sched, ggml_cgraph *graph) {
    auto *target = requested_device();
    if (!target) return;
    if (!sched || !graph) throw std::runtime_error("missing strict GPU graph");
    int math = 0, transport = 0;
    const int count = ggml_graph_n_nodes(graph);
    for (int i = 0; i < count; ++i) {
        auto *node = ggml_graph_node(graph, i);
        if (!node) throw std::runtime_error("missing strict GPU graph node");
        // Mirror GGML's metadata-only operations and inactive nodes.
        if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_is_empty(node)) continue;
        switch (node->op) {
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
                continue;
            default:
                break;
        }
        auto *backend = ggml_backend_sched_get_tensor_backend(sched, node);
        auto *device = backend ? ggml_backend_get_device(backend) : nullptr;
        if (!device) throw std::runtime_error("strict GPU graph has an unassigned operation");
        if (moenet_is_transport(node)) {
            if (ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU)
                throw std::runtime_error("host residual callback assigned to non-CPU backend");
            ++transport;
        } else {
            if (device != target) {
                throw std::runtime_error(std::string("strict GPU rejected ") + ggml_op_desc(node) +
                    " on " + ggml_backend_dev_name(device) + ", expected " + ggml_backend_dev_name(target));
            }
            ++math;
        }
    }
    if (!math) throw std::runtime_error("strict GPU graph has no active GPU operations");
    // Report only the first successfully checked graph for each scheduler.
    if (announced_schedulers().insert(sched).second) {
        std::fprintf(stderr, "MOENET_GPU_GUARD 1 %s %d %d\n", ggml_backend_dev_name(target), math, transport);
        std::fflush(stderr);
    }
}
} // namespace moenet_gpu
