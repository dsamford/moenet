#pragma once

// A single, synchronous worker for Nano's routed branch. The caller owns
// routing, normalization of gate weights, the shared expert and the residual.
// Built against the ggml ABI in llama.cpp b13735. No CPU or GPU-specific
// symbols are linked, including when the requested accelerator is unavailable.
#include "ggml-cpp.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

class NanoBank {
    static constexpr int width = 768, hidden = 4096, count = 512, selected = 10;
    static constexpr int graph_size = 96;

    // One read-only virtual mapping, no full weight copy. CPU tensors point
    // directly at their assigned file offsets. Other backends take a copy of
    // only the requested matrices, keeping the checkpoint's quantization.
    struct Mapping {
        unsigned char * data = nullptr;
        size_t length = 0;

        explicit Mapping(const std::string & path) {
            std::unique_ptr<FILE, decltype(&std::fclose)> fp(ggml_fopen(path.c_str(), "rb"), std::fclose);
            if (!fp) throw std::runtime_error("Cannot open expert GGUF: " + path);
#ifdef _WIN32
            HANDLE file = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(fp.get())));
            LARGE_INTEGER size{};
            if (!GetFileSizeEx(file, &size) || size.QuadPart <= 0 || uint64_t(size.QuadPart) > SIZE_MAX)
                throw std::runtime_error("Invalid expert GGUF size");
            length = size_t(size.QuadPart);
            HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (!mapping) throw std::runtime_error("CreateFileMapping failed for expert GGUF");
            data = static_cast<unsigned char *>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
            CloseHandle(mapping);
            if (!data) throw std::runtime_error("MapViewOfFile failed for expert GGUF");
#else
            struct stat st{};
            if (fstat(fileno(fp.get()), &st) != 0 || st.st_size <= 0 || uint64_t(st.st_size) > SIZE_MAX)
                throw std::runtime_error("Invalid expert GGUF size");
            length = size_t(st.st_size);
            void * address = mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fileno(fp.get()), 0);
            if (address == MAP_FAILED) throw std::runtime_error("mmap failed for expert GGUF");
            data = static_cast<unsigned char *>(address);
#endif
        }
        Mapping(const Mapping &) = delete;
        Mapping & operator=(const Mapping &) = delete;
        ~Mapping() {
#ifdef _WIN32
            UnmapViewOfFile(data);
#else
            munmap(data, length);
#endif
        }
    };

    struct Layer {
        ggml_tensor * up = nullptr;
        ggml_tensor * down = nullptr;
    };

    ggml_backend_ptr backend;
    std::unique_ptr<Mapping> file;
    ggml_context_ptr params;
    std::vector<ggml_backend_buffer_ptr> storage;
    std::array<Layer, 40> layers_{};
    ggml_context_ptr scratch;
    ggml_gallocr_ptr allocator;
    bool cpu = false;

    static void validate(gguf_context * meta) {
        if (!meta) throw std::runtime_error("Invalid expert GGUF header");
        const auto arch = gguf_find_key(meta, "general.architecture");
        if (arch < 0 || gguf_get_kv_type(meta, arch) != GGUF_TYPE_STRING ||
            std::strcmp(gguf_get_val_str(meta, arch), "nemochonk") != 0)
            throw std::runtime_error("Expected a NemoChonk GGUF");
        const auto require = [meta](const char * name, uint32_t value) {
            const auto key = gguf_find_key(meta, name);
            if (key < 0 || gguf_get_kv_type(meta, key) != GGUF_TYPE_UINT32 ||
                gguf_get_val_u32(meta, key) != value)
                throw std::runtime_error(std::string("Unexpected Nano metadata: ") + name);
        };
        require("nemochonk.embedding_length", 3072);
        require("nemochonk.moe_latent_size", width);
        require("nemochonk.expert_count", count);
        require("nemochonk.expert_used_count", selected);
        require("nemochonk.expert_shared_count", 1);
        if (gguf_find_key(meta, "prism.hadamard.version") >= 0)
            throw std::runtime_error("Transformed expert inputs are not supported");
    }

    ggml_tensor * load(gguf_context * meta, const std::string & prefix, int n_in, int n_out) {
        const std::string name = prefix + ".weight";
        const auto key = gguf_find_tensor(meta, name.c_str());
        if (key < 0) throw std::runtime_error("Missing expert tensor: " + name);
        const auto * dims = gguf_get_tensor_ne(meta, key);
        const auto type = gguf_get_tensor_type(meta, key);
        // Reject storage-only encodings before ggml constructs an MM_ID.
        // In particular, Q8_K and Q8_1 are activation scratch formats.
        if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16 &&
            type != GGML_TYPE_MXFP4 && type != GGML_TYPE_IQ1_M &&
            !(type >= GGML_TYPE_IQ2_XXS && type <= GGML_TYPE_IQ4_XS) &&
            !(type >= GGML_TYPE_Q2_K && type <= GGML_TYPE_Q6_K) &&
            !(type >= GGML_TYPE_Q5_0 && type <= GGML_TYPE_Q8_0) &&
            type != GGML_TYPE_Q4_0 && type != GGML_TYPE_Q4_1)
            throw std::runtime_error("Unsupported expert storage type: " + name);
        if (dims[0] != n_in || dims[1] != n_out || dims[2] != count || dims[3] != 1 ||
            n_in % ggml_blck_size(type) != 0)
            throw std::runtime_error("Unexpected expert shape: " + name);
        if (ggml_needs_scale(type) || gguf_find_tensor(meta, (prefix + ".scale").c_str()) >= 0 ||
            gguf_find_tensor(meta, (prefix + ".input_scale").c_str()) >= 0 ||
            gguf_find_tensor(meta, (prefix + ".bias").c_str()) >= 0)
            throw std::runtime_error("Unsupported auxiliary scaling or bias: " + name);

        const size_t base = gguf_get_data_offset(meta);
        const size_t offset = gguf_get_tensor_offset(meta, key);
        const size_t bytes = gguf_get_tensor_size(meta, key);
        if (base > file->length || offset > file->length - base ||
            !bytes || bytes > file->length - base - offset)
            throw std::runtime_error("Truncated expert tensor: " + name);

        auto * tensor = ggml_new_tensor_3d(params.get(), type, n_in, n_out, count);
        ggml_set_name(tensor, name.c_str());
        if (!ggml_is_contiguous(tensor) || ggml_nbytes(tensor) != bytes)
            throw std::runtime_error("Inconsistent expert layout: " + name);

        auto * source = file->data + base + offset;
        ggml_backend_buffer_ptr buffer;
        if (cpu) {
            if (reinterpret_cast<uintptr_t>(source) % 32 != 0)
                throw std::runtime_error("Unaligned expert data: " + name);
            buffer.reset(ggml_backend_dev_buffer_from_host_ptr(
                ggml_backend_get_device(backend.get()), source, bytes, bytes));
        } else {
            const auto type_buffer = ggml_backend_get_default_buffer_type(backend.get());
            buffer.reset(ggml_backend_alloc_buffer(backend.get(),
                ggml_backend_buft_get_alloc_size(type_buffer, tensor)));
        }
        if (!buffer) throw std::runtime_error("Unable to allocate expert tensor: " + name);
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto * ptr = ggml_backend_buffer_get_base(buffer.get());
        if (!ptr || ggml_backend_tensor_alloc(buffer.get(), tensor, ptr) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Cannot bind expert tensor: " + name);
        if (!cpu) ggml_backend_tensor_set(tensor, source, 0, bytes);
        storage.emplace_back(std::move(buffer));
        return tensor;
    }

public:
    NanoBank(const std::string & model_path, const std::string & device, int threads,
             const std::vector<int> & layers) {
        if (threads < 1 || threads > GGML_MAX_N_THREADS || layers.empty() || layers.size() > layers_.size())
            throw std::runtime_error("Invalid expert bank thread or layer count");
        static std::once_flag once;
        std::call_once(once, [] { ggml_backend_load_all(); });
        auto * dev = ggml_backend_dev_by_name(device.c_str());
        if (!dev) throw std::runtime_error("Requested ggml device unavailable: " + device);
        const auto kind = ggml_backend_dev_type(dev);
        cpu = kind == GGML_BACKEND_DEVICE_TYPE_CPU;
        if (!cpu && kind != GGML_BACKEND_DEVICE_TYPE_GPU && kind != GGML_BACKEND_DEVICE_TYPE_IGPU)
            throw std::runtime_error("Unsupported expert device: " + device);
        backend.reset(ggml_backend_dev_init(dev, nullptr));
        if (!backend) throw std::runtime_error("Cannot start ggml device: " + device);
        if (cpu) {
            ggml_backend_dev_props properties{};
            ggml_backend_dev_get_props(dev, &properties);
            if (!properties.caps.buffer_from_host_ptr)
                throw std::runtime_error("CPU backend does not support mapped GGUF data");
            auto * reg = ggml_backend_dev_backend_reg(dev);
            auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
            if (!set_threads) throw std::runtime_error("CPU backend lacks thread settings");
            set_threads(backend.get(), threads);
        }

        file = std::make_unique<Mapping>(model_path);
        gguf_context_ptr meta(gguf_init_from_buffer(file->data, file->length, {true, nullptr}));
        validate(meta.get());
        if (cpu && gguf_get_n_tensors(meta.get()) == int64_t(2*layers.size())) {
            // Compact banks consume both single-row and verification batches.
            auto reg = ggml_backend_dev_backend_reg(dev);
            auto set_ref = reinterpret_cast<void (*)(ggml_backend_t, bool)>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_use_ref"));
            if (!set_ref) throw std::runtime_error("missing CPU reference arithmetic");
            set_ref(backend.get(), true);
        }
        params.reset(ggml_init({2 * layers.size() * ggml_tensor_overhead(), nullptr, true}));
        if (!params) throw std::runtime_error("Cannot allocate expert metadata");
        for (int i : layers) {
            if (i < 0 || size_t(i) >= layers_.size() || layers_[i].up)
                throw std::runtime_error("Invalid or duplicate Nano block: " + std::to_string(i));
            const auto prefix = "blk." + std::to_string(i) + ".ffn_";
            layers_[i].up   = load(meta.get(), prefix + "up_exps", width, hidden);
            layers_[i].down = load(meta.get(), prefix + "down_exps", hidden, width);
        }
        meta.reset();
        if (!cpu) file.reset();
        scratch.reset(ggml_init({graph_size * ggml_tensor_overhead()
                                + ggml_graph_overhead_custom(graph_size, false), nullptr, true}));
        allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        if (!allocator || !scratch) throw std::runtime_error("Expert graph initialization failed");
    }

    // Inputs are row-major [rows,768], [rows,10], [rows,10]. Weights
    // already include the caller's normalized sigmoid and routed_scale.
    void compute(int layer, int rows, const float * latent, const int32_t * ids,
                 const float * weights, float * out) {
        if (layer < 0 || size_t(layer) >= layers_.size() || !layers_[layer].up)
            throw std::runtime_error("Nano block not assigned to this worker");
        if (rows < 1 || rows > 64 || !latent || !ids || !weights || !out)
            throw std::runtime_error("Invalid Nano bank batch");
        for (int j = 0; j < rows * width; ++j) {
            if (!std::isfinite(latent[j])) throw std::runtime_error("Non-finite Nano latent");
        }
        for (int j = 0; j < rows * selected; ++j) {
            if (ids[j] < 0 || ids[j] >= count || !std::isfinite(weights[j]))
                throw std::runtime_error("Invalid Nano selection or weight");
        }

        ggml_context * ctx = scratch.get();
        ggml_reset(ctx);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        auto * graph = ggml_new_graph_custom(ctx, graph_size, false);
        auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, 1, rows);
        auto * route = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, selected, rows);
        auto * scales = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, selected, rows);
        ggml_set_input(x);
        ggml_set_input(route);
        ggml_set_input(scales);

        // Match build_relu_clamp and the view/add sequence in build_moe_ffn.
        const auto & block = layers_[layer];
        auto * up = ggml_mul_mat_id(ctx, block.up, x, route);
        auto * clipped = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up, 1.0f / 16.0f)), 16.0f);
        auto * activated = ggml_sqr(ctx, ggml_relu(ctx, clipped));
        auto * down = ggml_mul_mat_id(ctx, block.down, activated, route);
        auto * weighted = ggml_mul(ctx, down, scales);
        ggml_build_forward_expand(graph, weighted);
        ggml_tensor * parts[selected]{};
        for (int j = 0; j < selected; ++j) {
            parts[j] = ggml_view_2d(ctx, weighted, width, rows, weighted->nb[2], j * weighted->nb[1]);
            ggml_build_forward_expand(graph, parts[j]);
        }
        auto * result = parts[0];
        for (int j = 1; j < selected; ++j) {
            result = ggml_add(ctx, result, parts[j]);
            ggml_build_forward_expand(graph, result);
        }
        ggml_set_output(result);
        if (!ggml_is_contiguous(result) || result->type != GGML_TYPE_F32)
            throw std::runtime_error("Unexpected expert reduction layout");
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto * node = ggml_graph_node(graph, i);
            if (!ggml_backend_supports_op(backend.get(), node))
                throw std::runtime_error(std::string("Unsupported expert operation: ") + ggml_op_desc(node));
        }
        if (!ggml_gallocr_alloc_graph(allocator.get(), graph))
            throw std::runtime_error("Insufficient expert graph memory");
        ggml_backend_tensor_set(x, latent, 0, ggml_nbytes(x));
        ggml_backend_tensor_set(route, ids, 0, ggml_nbytes(route));
        ggml_backend_tensor_set(scales, weights, 0, ggml_nbytes(scales));
        if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Expert graph computation failed");
        ggml_backend_tensor_get(result, out, 0, ggml_nbytes(result));
        for (int j = 0; j < rows * width; ++j) {
            if (!std::isfinite(out[j])) throw std::runtime_error("Non-finite expert result");
        }
    }
};
