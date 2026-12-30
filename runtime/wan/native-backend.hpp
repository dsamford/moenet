#pragma once
#include "llama.h"
#include "ggml-backend.h"
#include "segment-context.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <stdexcept>
#include "platform.hpp"
#ifdef _WIN32
#include <filesystem>
#endif

// Loading the CPU module before llama_backend_init prevents CPU auto-dispatch
// from substituting a release DLL with a different reduction tree.
extern "C" MOENET_IMPORT int moenet_gpu_guard_version();

namespace moenet_native {
// Bound graph scratch as well as prefill. With 16 heads at 1M keys,
// a single 64-row FP32 attention score tensor would be 4 GiB. 16 rows are
// allowed only where they need no more than 8 rows do there.
inline int gpu_rows() {
    const char *value=std::getenv("MOENET_GPU_ROWS");
    if(!value || std::string_view(value)=="8") return 8;
    if(std::string_view(value)!="16" || context_size()>max_context/2)
        throw std::runtime_error("MOENET_GPU_ROWS must be 8 or 16 and fit the context");
    return 16;
}
inline ggml_backend_dev_t strict_device(const char *name) {
    const std::string_view id(name);
    size_t prefix=id.substr(0,6)=="Vulkan"?6:0;
#ifdef _WIN32
    if(id.substr(0,4)=="CUDA") prefix=4;
#endif
    if (moenet_gpu_guard_version()!=1 || !prefix || id.size()<=prefix ||
        (id[prefix]=='0' && id.size()>prefix+1) ||
        id.find_first_not_of("0123456789",prefix)!=std::string_view::npos)
        throw std::runtime_error("invalid strict GPU runtime or device identifier");
    auto dev=ggml_backend_dev_by_name(name);
    if (!dev || ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_GPU ||
        id!=ggml_backend_dev_name(dev))
        throw std::runtime_error("requested discrete GPU device unavailable");
    const char *description=ggml_backend_dev_description(dev);
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev,&props);
#ifdef _WIN32
    if(prefix==4) {
        const char *expected=std::getenv("MOENET_COORDINATOR_PCI");
        if(!expected || !props.device_id || std::strlen(expected)!=12 ||
           std::strcmp(expected,props.device_id)!=0 || std::getenv("GGML_CUDA_DEVICES"))
            throw std::runtime_error("CUDA coordinator does not match the selected worker PCI address");
    }
#endif
    // The launcher checked one card and names it here. Device numbers may have
    // changed since then, so refuse any other card. CUDA compared the address above.
    if(prefix==6) {
        const char *name_wanted=std::getenv("MOENET_GPU_NAME"),*pci_wanted=std::getenv("MOENET_GPU_PCI");
        if(!name_wanted || !description || std::strcmp(description,name_wanted)!=0 ||
           (pci_wanted && (!props.device_id || std::strcmp(props.device_id,pci_wanted)!=0)))
            throw std::runtime_error("strict GPU device is not the card that the launcher checked");
    }
    std::fprintf(stderr,"MOENET_GPU_DEVICE %s %s\n",name,description);
    return dev;
}
inline const char *init_backend(bool reference_cpu) {
    const char *profile = "automatic";
#ifdef _WIN32
    if (reference_cpu) {
        wchar_t exe[32768];
        const auto n = GetModuleFileNameW(nullptr, exe, 32768);
        if (!n || n >= 32768) throw std::runtime_error("cannot locate CPU module");
        auto file = std::filesystem::path(exe).parent_path() / L"moenet-cpu.dll";
        if (!ggml_backend_load(file.u8string().c_str()))
            throw std::runtime_error("missing or unsupported Moenet AVX2 CPU module");
        profile = "nano-avx2-v1";
    }
#else
    // The WSL binary links the pinned GGML CPU backend statically.
    if (reference_cpu) profile = "nano-avx2-v1";
#endif
    llama_backend_init();
    if (!reference_cpu) ggml_backend_load_all();
    return profile;
}
}
