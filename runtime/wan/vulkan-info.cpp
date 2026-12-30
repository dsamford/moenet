// Report the worker's GGML Vulkan enumeration without loading any weights.
// Build beside the worker and invoke with the same driver environment.
#include "ggml-backend.h"
#ifndef _WIN32
#include "ggml-vulkan.h"
#endif
#include <exception>
#include <iostream>
#include <sstream>
#include <string_view>

namespace {
void json_string(std::ostream &out, const char *value) {
    if (!value) {
        out << "null";
        return;
    }
    constexpr char hex[] = "0123456789abcdef";
    out << '"';
    for (const unsigned char c : std::string_view(value)) {
        if (c < 32) out << "\\u00" << hex[c >> 4] << hex[c & 15];
        else {
            if (c == '"' || c == '\\') out << '\\';
            out << c;
        }
    }
    out << '"';
}
} // namespace

int main(int argc, char **) {
    if (argc != 1) {
        std::cerr << "Usage: moenet-vulkan-info\n";
        return 1;
    }
    try {
#ifdef _WIN32
        ggml_backend_load_all();
        const size_t count = ggml_backend_dev_count();
        const auto device = [](size_t i) { return ggml_backend_dev_get(i); };
#else
        // Linked statically here. Asking the registry would also start the CPU
        // backend, which needs AVX2. A native worker's host may not have it.
        // NULL without a working Vulkan driver.
        const ggml_backend_reg_t vulkan = ggml_backend_vk_reg();
        const size_t count = vulkan ? ggml_backend_reg_dev_count(vulkan) : 0;
        const auto device = [&](size_t i) { return ggml_backend_reg_dev_get(vulkan, i); };
#endif
        std::ostringstream out;
        out << "{\"kind\":\"moenet-vulkan-info-v1\",\"devices\":[";
        bool first = true, discrete = false;
        for (size_t i = 0; i < count; ++i) {
            auto *dev = device(i);
            auto *reg = ggml_backend_dev_backend_reg(dev);
            if (std::string_view(ggml_backend_reg_name(reg)) != "Vulkan") continue;
            ggml_backend_dev_props p{};
            ggml_backend_dev_get_props(dev, &p);
            const bool gpu = p.type == GGML_BACKEND_DEVICE_TYPE_GPU;
            if (!gpu && p.type != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
            discrete |= gpu;
            if (!first) out << ',';
            first = false;
            out << "{\"id\":";
            json_string(out, p.name);
            out << ",\"name\":";
            json_string(out, p.description);
            out << ",\"deviceId\":";
            json_string(out, p.device_id);
            out << ",\"type\":\"" << (gpu ? "GPU" : "IGPU") << "\""
                << ",\"freeBytes\":" << p.memory_free
                << ",\"totalBytes\":" << p.memory_total << '}';
        }
        std::cout << out.str() << "]}\n";
        return discrete ? 0 : 2;
    } catch (const std::exception &e) {
        std::cerr << "moenet-vulkan-info: " << e.what() << '\n';
        return 1;
    }
}
