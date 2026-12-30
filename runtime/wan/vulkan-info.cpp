// Report the worker's GGML Vulkan enumeration without loading any weights.
// Build beside the worker and invoke with the same driver environment.
#include "ggml-backend.h"
#ifndef _WIN32
#include "ggml-vulkan.h"
#include <vulkan/vulkan.h>
#endif
#include <cstdio>
#include <exception>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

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

// Driver name and version by PCI address. A new driver means a new self-test.
// Best effort: GGML decides which devices exist.
std::map<std::string,std::string> drivers() {
    std::map<std::string,std::string> result;
#ifndef _WIN32
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion=VK_API_VERSION_1_2;
    VkInstanceCreateInfo create{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    create.pApplicationInfo=&app;
    VkInstance instance;
    if(vkCreateInstance(&create,nullptr,&instance)!=VK_SUCCESS) return result;
    uint32_t count=0;
    vkEnumeratePhysicalDevices(instance,&count,nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance,&count,devices.data());
    devices.resize(count);
    for(const VkPhysicalDevice d: devices) {
        VkPhysicalDevicePCIBusInfoPropertiesEXT bus{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
        VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,&bus};
        VkPhysicalDeviceProperties2 all{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,&driver};
        vkGetPhysicalDeviceProperties(d,&all.properties);
        if(all.properties.apiVersion<VK_API_VERSION_1_2) continue;
        vkGetPhysicalDeviceProperties2(d,&all);
        char id[32];
        std::snprintf(id,sizeof id,"%04x:%02x:%02x.%x",bus.pciDomain,bus.pciBus,bus.pciDevice,bus.pciFunction);
        result[id]=std::string(driver.driverName)+" "+driver.driverInfo+" "+std::to_string(all.properties.driverVersion);
    }
    vkDestroyInstance(instance,nullptr);
#endif
    return result;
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
        const auto versions = drivers();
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
            if (const auto v = versions.find(p.device_id ? p.device_id : ""); v != versions.end()) {
                out << ",\"vulkanDriver\":";
                json_string(out, v->second.c_str());
            }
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
