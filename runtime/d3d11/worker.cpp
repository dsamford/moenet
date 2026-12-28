// Local, persistent FP32 Nano expert worker. The host performs routing and
// unpacks the checkpoint. Both GEMVs and the activation run on one adapter.
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi.h>
#include <wrl/client.h>
#include "../native/worker_io.hpp"

#include <charconv>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using Microsoft::WRL::ComPtr;
using nano::latent;
using nano::hidden;
using nano::Row;

// One group per output element. Parallel reduction across a full weight row
// avoids atomic adds and preserves a fixed reduction tree for every request.
constexpr char shader[] = R"hlsl(
StructuredBuffer<float> weight : register(t0);
StructuredBuffer<float> inputRow : register(t1);
RWStructuredBuffer<float> outputRow : register(u0);
groupshared float partial[64];

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    float acc = 0;
    for (uint col = lane; col < COLS; col += 64) {
        acc += inputRow[col] * weight[group.x * COLS + col];
    }
    partial[lane] = acc;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint n = 32; n > 0; n >>= 1) {
        if (lane < n) partial[lane] += partial[lane + n];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0) {
        float result = partial[0];
#ifdef EXPAND
        // Use exp(-2x) to avoid overflow for large positive logits.
        float e = exp(-2.0 * max(result, 0.0) / 16.0);
        float clipped = 16.0 * (1.0 - e) / (1.0 + e);
        result = clipped * clipped;
#endif
        outputRow[group.x] = result;
    }
}
)hlsl";

void check(HRESULT hr, const char* operation) {
    if (FAILED(hr)) {
        std::ostringstream message;
        message << operation << " failed (HRESULT 0x" << std::hex << unsigned(hr) << ')';
        throw std::runtime_error(message.str());
    }
}

std::string jsonName(const wchar_t* chars) {
    std::ostringstream text;
    text << '"' << std::hex << std::setfill('0');
    for (; *chars; ++chars) {
        if (*chars < 32 || *chars > 126 || *chars == L'\\' || *chars == L'"')
            text << "\\u" << std::setw(4) << unsigned(*chars);
        else
            text << char(*chars);
    }
    return text.str() + '"';
}

// Enumerating adapters doesn't create devices. Preserve DXGI indices even
// when filtering software adapters, and never fall back to WARP.
ComPtr<IDXGIAdapter1> enumerate(bool list, UINT wanted) {
    ComPtr<IDXGIFactory1> factory;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
    bool first = true;
    if (list) std::cout << '[';
    for (UINT index = 0; ; ++index) {
        ComPtr<IDXGIAdapter1> adapter;
        HRESULT status = factory->EnumAdapters1(index, &adapter);
        if (status == DXGI_ERROR_NOT_FOUND) break;
        check(status, "EnumAdapters1");
        DXGI_ADAPTER_DESC1 desc{};
        check(adapter->GetDesc1(&desc), "GetDesc1");
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
        if (!list) {
            if (index == wanted) return adapter;
            continue;
        }
        if (!first) std::cout << ',';
        first = false;
        std::cout << "{\"index\":" << index
                  << ",\"vendorId\":" << desc.VendorId
                  << ",\"name\":" << jsonName(desc.Description)
                  << ",\"dedicatedBytes\":" << desc.DedicatedVideoMemory
                  << ",\"sharedBytes\":" << desc.SharedSystemMemory << '}';
    }
    if (!list) throw std::runtime_error("No hardware adapter at requested DXGI index");
    std::cout << "]\n";
    return {};
}

struct Buffer {
    ComPtr<ID3D11Buffer> data;
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
};

class Executor {
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<ID3D11ComputeShader> expand, contract;
    ComPtr<ID3D11Query> start, stop, disjoint;
    Buffer input, temporary, output, staging;
    bool timed = false;

    Buffer allocate(UINT elements, UINT bindings, const float* contents = nullptr) {
        Buffer buffer;
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = elements * sizeof(float);
        desc.BindFlags = bindings;
        if (bindings) {
            desc.Usage = contents ? D3D11_USAGE_IMMUTABLE : D3D11_USAGE_DEFAULT;
            desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            desc.StructureByteStride = sizeof(float);
        } else {
            desc.Usage = D3D11_USAGE_STAGING;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        }
        D3D11_SUBRESOURCE_DATA initial{};
        initial.pSysMem = contents;
        check(device->CreateBuffer(&desc, contents ? &initial : nullptr, &buffer.data),
              "CreateBuffer");
        if (bindings & D3D11_BIND_SHADER_RESOURCE)
            check(device->CreateShaderResourceView(buffer.data.Get(), nullptr, &buffer.srv),
                  "CreateShaderResourceView");
        if (bindings & D3D11_BIND_UNORDERED_ACCESS)
            check(device->CreateUnorderedAccessView(buffer.data.Get(), nullptr, &buffer.uav),
                  "CreateUnorderedAccessView");
        return buffer;
    }

    ComPtr<ID3D11ComputeShader> compile(bool first) {
        const auto cols = std::to_string(first ? latent : hidden);
        const D3D_SHADER_MACRO macros[] = {
            {"COLS", cols.c_str()}, {first ? "EXPAND" : nullptr, "1"}, {nullptr, nullptr}
        };
        ComPtr<ID3DBlob> code, errors;
        HRESULT hr = D3DCompile(shader, sizeof(shader) - 1, "nano.hlsl", macros, nullptr,
            "main", "cs_5_0", D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0, &code, &errors);
        if (FAILED(hr) && errors)
            throw std::runtime_error(static_cast<const char*>(errors->GetBufferPointer()));
        check(hr, "D3DCompile");
        ComPtr<ID3D11ComputeShader> result;
        check(device->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(),
              nullptr, &result), "CreateComputeShader");
        return result;
    }

    void dispatch(ID3D11ComputeShader* kernel, const Buffer& w, const Buffer& src,
                  const Buffer& dst, UINT rows) {
        ID3D11ShaderResourceView* reads[]{w.srv.Get(), src.srv.Get()};
        ID3D11UnorderedAccessView* write = dst.uav.Get();
        context->CSSetShader(kernel, nullptr, 0);
        context->CSSetShaderResources(0, 2, reads);
        context->CSSetUnorderedAccessViews(0, 1, &write, nullptr);
        context->Dispatch(rows, 1, 1);
        // The first dispatch's UAV becomes the second dispatch's input.
        write = nullptr;
        reads[0] = reads[1] = nullptr;
        context->CSSetUnorderedAccessViews(0, 1, &write, nullptr);
        context->CSSetShaderResources(0, 2, reads);
    }

    template<class T>
    T query(ID3D11Query* q) {
        T result{};
        const auto deadline = GetTickCount64() + 5000;
        for (;;) {
            const auto hr = context->GetData(q, &result, sizeof(result), 0);
            if (hr == S_OK) return result;
            check(hr, "GetData");
            if (GetTickCount64() >= deadline) throw std::runtime_error("GPU timestamp timeout");
            SwitchToThread();
        }
    }

public:
    explicit Executor(IDXGIAdapter1* adapter) {
        D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
        check(D3D11CreateDevice(adapter, D3D_DRIVER_TYPE_UNKNOWN, nullptr,
              D3D11_CREATE_DEVICE_SINGLETHREADED, &level, 1, D3D11_SDK_VERSION,
              &device, nullptr, &context), "D3D11CreateDevice");
        expand = compile(true);
        contract = compile(false);
        input = allocate(latent, D3D11_BIND_SHADER_RESOURCE);
        temporary = allocate(hidden, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS);
        output = allocate(latent, D3D11_BIND_UNORDERED_ACCESS);
        staging = allocate(latent, 0);
        D3D11_QUERY_DESC tick{D3D11_QUERY_TIMESTAMP, 0};
        D3D11_QUERY_DESC interval{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
        timed = SUCCEEDED(device->CreateQuery(&tick, &start))
             && SUCCEEDED(device->CreateQuery(&tick, &stop))
             && SUCCEEDED(device->CreateQuery(&interval, &disjoint));
    }

    Buffer weight(const float* values) {
        return allocate(latent * hidden, D3D11_BIND_SHADER_RESOURCE, values);
    }

    double run(const Buffer& w1, const Buffer& w2, Row& row) {
        context->UpdateSubresource(input.data.Get(), 0, nullptr, row.data(), 0, 0);
        if (timed) { context->Begin(disjoint.Get()); context->End(start.Get()); }
        dispatch(expand.Get(), w1, input, temporary, hidden);
        dispatch(contract.Get(), w2, temporary, output, latent);
        if (timed) { context->End(stop.Get()); context->End(disjoint.Get()); }
        context->CopyResource(staging.data.Get(), output.data.Get());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        check(context->Map(staging.data.Get(), 0, D3D11_MAP_READ, 0, &mapped), "Readback");
        std::memcpy(row.data(), mapped.pData, sizeof(row));
        context->Unmap(staging.data.Get(), 0);
        if (!timed) return 0;
        const auto clock = query<D3D11_QUERY_DATA_TIMESTAMP_DISJOINT>(disjoint.Get());
        if (clock.Disjoint || clock.Frequency == 0) return 0;
        const auto begin = query<UINT64>(start.Get());
        const auto end = query<UINT64>(stop.Get());
        if (end <= begin) return 0;
        return double(end - begin) * 1000.0 / double(clock.Frequency);
    }
};

void serve(UINT index) {
    auto adapter = enumerate(false, index);
    Executor executor(adapter.Get());
    nano::serve(executor);
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--list") {
            enumerate(true, 0);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[1]) == "--adapter") {
            std::string_view value(argv[2]);
            UINT index{};
            auto parsed = std::from_chars(value.data(), value.data() + value.size(), index);
            if (parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size()) {
                serve(index);
                return 0;
            }
        }
        std::cerr << "Usage: nano-d3d11 --list | --adapter INDEX\n";
        return 2;
    } catch (const std::exception& err) {
        std::cerr << "nano-d3d11: " << err.what() << '\n';
        return 1;
    }
}
