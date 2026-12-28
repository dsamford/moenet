// One source, two executables. Each process loads just its own GPU runtime.
#ifdef MOENET_AMD
#include <hip/hip_runtime.h>
#if !defined(__HIP_PLATFORM_AMD__)
#error "Build nano-hip with ROCm targeting AMD"
#endif
#define GPU(name) hip##name
using DeviceProperties = hipDeviceProp_t;
constexpr unsigned vendor = 0x1002;
#else
#include <cuda_runtime.h>
#define GPU(name) cuda##name
using DeviceProperties = cudaDeviceProp;
constexpr unsigned vendor = 0x10de;
#endif
#include "worker_io.hpp"
#include <charconv>
#include <cmath>
#include <iomanip>
#include <string>

namespace {
using namespace nano;
void check(GPU(Error_t) status, const char* operation) {
    if (status != GPU(Success))
        throw std::runtime_error(std::string(operation) + ": " + GPU(GetErrorString)(status));
}
#define TRY_GPU(name, ...) check(GPU(name)(__VA_ARGS__), #name)

// One block per matrix row. Avoid device-specific assumptions about wave size.
// This is a reference FP32 implementation, not an MXFP4 tensor-core kernel.
constexpr int lanes = 64;
template<int columns, bool expand>
__global__ void project(const float* w, const float* x, float* y) {
    __shared__ float partial[lanes];
    const int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < columns; i += lanes) acc += w[blockIdx.x * columns + i] * x[i];
    partial[tid] = acc;
    __syncthreads();
    #pragma unroll
    for (int stride = lanes / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        float result = partial[0];
        if (expand) {
            const float clipped = fmaxf(16.0f * tanhf(result / 16.0f), 0.0f);
            result = clipped * clipped;
        }
        y[blockIdx.x] = result;
    }
}

struct Buffer {
    float* ptr = nullptr;
    explicit Buffer(size_t elements) {
        TRY_GPU(Malloc, reinterpret_cast<void**>(&ptr), elements * sizeof(float));
    }
    Buffer(Buffer&& b) noexcept : ptr(std::exchange(b.ptr, nullptr)) {}
    ~Buffer() { if (ptr) (void)GPU(Free)(ptr); }
};

struct Event {
    GPU(Event_t) value{};
    Event() { TRY_GPU(EventCreate, &value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { (void)GPU(EventDestroy)(value); }
};

struct Executor {
    Buffer input{latent}, expanded{hidden}, output{latent};
    Event start, stop;

    Buffer weight(const float* host) const {
        Buffer w(latent * hidden);
        TRY_GPU(Memcpy, w.ptr, host, latent * hidden * sizeof(float), GPU(MemcpyHostToDevice));
        return w;
    }

    double run(const Buffer& w1, const Buffer& w2, Row& row) {
        TRY_GPU(Memcpy, input.ptr, row.data(), sizeof(row), GPU(MemcpyHostToDevice));
        TRY_GPU(EventRecord, start.value, nullptr);
        project<latent,true><<<hidden, lanes>>>(w1.ptr, input.ptr, expanded.ptr);
        TRY_GPU(GetLastError);
        project<hidden,false><<<latent, lanes>>>(w2.ptr, expanded.ptr, output.ptr);
        TRY_GPU(GetLastError);
        TRY_GPU(EventRecord, stop.value, nullptr);
        TRY_GPU(EventSynchronize, stop.value);
        float ms = 0;
        TRY_GPU(EventElapsedTime, &ms, start.value, stop.value);
        TRY_GPU(Memcpy, row.data(), output.ptr, sizeof(row), GPU(MemcpyDeviceToHost));
        return ms;
    }
};

void list() {
    int n = 0;
    auto status = GPU(GetDeviceCount)(&n);
    if (status != GPU(ErrorNoDevice)) check(status, "GetDeviceCount");
    std::cout << '[';
    for (int i = 0; i < n; ++i) {
        DeviceProperties prop{};
        TRY_GPU(GetDeviceProperties, &prop, i);
        char bus[32]{};
        TRY_GPU(DeviceGetPCIBusId, bus, int(sizeof(bus)), i);
        if (i) std::cout << ',';
        std::cout << "{\"index\":" << i << ",\"vendorId\":" << vendor
                  << ",\"name\":" << std::quoted(prop.name)
                  << ",\"dedicatedBytes\":" << prop.totalGlobalMem
                  << ",\"sharedBytes\":0,\"pciBusId\":" << std::quoted(bus) << '}';
    }
    std::cout << "]\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--list") {
            list();
            return 0;
        }
        if (argc == 3 && std::string_view(argv[1]) == "--adapter") {
            std::string_view value(argv[2]);
            int index{};
            auto parsed = std::from_chars(value.data(), value.data() + value.size(), index);
            if (parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size() && index >= 0) {
                TRY_GPU(SetDevice, index);
                Executor executor;
                nano::serve(executor);
                return 0;
            }
        }
        std::cerr << "Usage: worker --list | --adapter INDEX\n";
        return 2;
    } catch (const std::exception& err) {
        std::cerr << "GPU worker: " << err.what() << '\n';
        return 1;
    }
}
