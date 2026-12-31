// Standalone, CPU-only comparison with the existing patched llama.cpp DLL.
// This file is never part of the Rust build. Use trusted local fixture files.
#include "llama.h"
#include "ggml-backend.h"
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
void ensure(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}

uint32_t read_u32(std::istream &in) {
    uint32_t word;
    ensure(bool(in.read(reinterpret_cast<char *>(&word), 4)), "short input");
    return word;
}
bool read_flag(std::istream &in) {
    const auto f = read_u32(in);
    ensure(f <= 1, "expected 0 or 1");
    return f != 0;
}
void write_u32(std::ostream &out, uint32_t n) {
    out.write(reinterpret_cast<const char *>(&n), 4);
}

// Both vocabulary APIs return a negative required length on short buffers.
template <class T, class Fn>
std::vector<T> collect(Fn call) {
    std::vector<T> data(256);
    int32_t n = call(data.data(), int32_t(data.size()));
    if (n < 0) {
        ensure(n != std::numeric_limits<int32_t>::min(), "vocabulary API overflow");
        data.resize(size_t(-n));
        n = call(data.data(), int32_t(data.size()));
    }
    ensure(n >= 0 && size_t(n) <= data.size(), "vocabulary conversion failed");
    data.resize(size_t(n));
    return data;
}

void vocabulary(const llama_vocab *vocab, const char *src, std::ostream &out) {
    std::ifstream in(src, std::ios::binary);
    ensure(bool(in), "cannot open vocabulary fixture");
    const uint32_t count = read_u32(in);
    write_u32(out, count);
    for (uint32_t i = 0; i < count; ++i) {
        const bool add = read_flag(in);
        const bool parse = read_flag(in);
        const uint32_t size = read_u32(in);
        ensure(size <= uint32_t(std::numeric_limits<int32_t>::max()), "text too long");
        std::string text(size, '\0');
        ensure(bool(in.read(text.data(), size)), "short text");
        const auto ids = collect<llama_token>([&](llama_token *p, int32_t n) {
            return llama_tokenize(vocab, text.data(), int32_t(size), p, n, add, parse);
        });
        write_u32(out, uint32_t(ids.size()));
        for (auto id : ids) {
            ensure(id >= 0 && id < llama_vocab_n_tokens(vocab), "invalid token");
            write_u32(out, uint32_t(id));
        }
        for (bool render : {true, false}) {
            const auto bytes = collect<char>([&](char *p, int32_t n) {
                return llama_detokenize(vocab, ids.data(), int32_t(ids.size()), p, n, false, render);
            });
            write_u32(out, uint32_t(bytes.size()));
            if (!bytes.empty())
                out.write(bytes.data(), std::streamsize(bytes.size()));
        }
        ensure(bool(out), "vocabulary write failed");
    }
    ensure(in.peek() == EOF, "trailing input");
}

int32_t number(std::string_view s) {
    int32_t value = 0;
    const auto end = s.data() + s.size();
    const auto result = std::from_chars(s.data(), end, value);
    ensure(result.ec == std::errc{} && result.ptr == end && value >= 0, "invalid decimal integer");
    return value;
}

// Local diagnostics only. Hooks change scheduling. Never time a diagnostic
// pass or publish its intermediate activations.
struct Capture {
    uint32_t pos = 0, selected = 0;
    std::ofstream index, data;
    static bool eval(ggml_tensor *t, bool ask, void *ptr) {
        auto &c = *static_cast<Capture *>(ptr);
        if (ask)
            return c.pos == c.selected && ggml_is_contiguous(t) && ggml_nbytes(t) <= (2u << 20) &&
                (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_I32);
        c.index << c.data.tellp() << ',' << ggml_nelements(t) << ',' << t->name << ','
                << ggml_op_name(t->op) << ',' << ggml_type_name(t->type);
        for (int i = 0; i < 4; ++i) c.index << ',' << t->ne[i];
        for (int i = 0; i < 2; ++i) c.index << ',' << (t->src[i] ? t->src[i]->name : "");
        c.index << '\n';
        std::vector<char> values(ggml_nbytes(t));
        ggml_backend_tensor_get(t, values.data(), 0, values.size());
        c.data.write(values.data(), values.size());
        return c.index.good() && c.data.good();
    }
};

void logits(llama_model *model, std::string_view ids, std::ostream &out, int32_t threads, bool flash) {
    constexpr int32_t width = 262144;
    ensure(llama_model_n_layer(model) == (flash ? 52 : 40) &&
               llama_model_n_embd(model) == (flash ? 5632 : 3072) &&
               llama_vocab_n_tokens(llama_model_get_vocab(model)) == width,
           "unexpected model dimensions or vocabulary");
    ensure(threads > 0, "invalid CPU thread count");
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.offload_kqv = cp.op_offload = false;
    Capture capture;
    if (const char *prefix = std::getenv("MOENET_ORACLE_CAPTURE")) {
        if (const char *pos = std::getenv("MOENET_ORACLE_POSITION")) capture.selected = number(pos);
        capture.index.open(std::string(prefix) + ".csv");
        capture.data.open(std::string(prefix) + ".bin", std::ios::binary);
        ensure(capture.index.good() && capture.data.good(), "cannot create graph capture");
        cp.cb_eval = Capture::eval;
        cp.cb_eval_user_data = &capture;
    }
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model, cp), llama_free);
    ensure(bool(ctx), "context initialization failed");
    const bool profile = std::getenv("MOENET_PROFILE_TRACE") != nullptr;
    const auto *repeat = std::getenv("MOENET_TRACE_PASSES");
    const int passes = repeat ? number(repeat) : 1;
    ensure(passes >= 1 && passes <= 16 && (passes == 1 || !cp.cb_eval), "invalid trace pass count");
    const auto original = ids;
    for (int pass = 0; pass < passes; ++pass) {
        if (profile) std::cerr << "pass," << pass << '\n';
        if (pass) llama_memory_clear(llama_get_memory(ctx.get()), true);
        ids = original;
        for (uint32_t pos = 0;; ++pos) {
            capture.pos = pos;
            const auto end = ids.find(',');
            llama_token token = number(ids.substr(0, end));
            ensure(token < width && pos < cp.n_ctx, "invalid token or position");
            llama_batch batch{};
            batch.n_tokens = 1;
            batch.token = &token;
            int8_t want_logits = 1;
            batch.logits = &want_logits;
            const auto start = std::chrono::steady_clock::now();
            ensure(llama_decode(ctx.get(), batch) == 0, "single-token decode failed");
            ensure(!cp.cb_eval || (capture.index.good() && capture.data.good()), "capture failed");
            const float *scores = llama_get_logits_ith(ctx.get(), 0);
            ensure(scores != nullptr, "missing logits");
            if (profile) {
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - start).count();
                std::cerr << "decode_ns," << pos << ',' << ns << '\n';
            }
            out.write(reinterpret_cast<const char *>(scores), width * sizeof(float));
            ensure(bool(out), "logits write failed");
            if (end == std::string_view::npos)
                break;
            ids.remove_prefix(end + 1);
        }
    }
}
} // namespace

int main(int argc, char **argv) try {
    const bool tokens = argc == 5 && std::string_view(argv[1]) == "vocab";
    const bool flash = (argc == 8 || argc == 9) && std::string_view(argv[1]) == "flash-logits";
    ensure(tokens || flash || ((argc == 6 || argc == 7) && std::string_view(argv[1]) == "logits"),
           "expected vocab MODEL INPUT OUTPUT, logits MODEL CSV_IDS OUTPUT CPU_DLL [THREADS] "
           "or flash-logits PART1 PART2 PART3 CSV_IDS OUTPUT CPU_DLL [THREADS]");
    const int input = flash ? 5 : 3;
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    if (!tokens) {
        // Match runtime/wan/native-backend.hpp. Avoid backend discovery and GPU plugins.
        const auto reg = ggml_backend_load(argv[input + 2]);
        ensure(reg && ggml_backend_reg_dev_count(reg) == 1 &&
                   ggml_backend_dev_type(ggml_backend_reg_dev_get(reg, 0)) == GGML_BACKEND_DEVICE_TYPE_CPU,
               "expected pinned single-device CPU backend");
        llama_backend_init();
    }
    {
        auto mp = llama_model_default_params();
        ggml_backend_dev_t devices[] = {nullptr};
        mp.devices = devices;
        mp.vocab_only = tokens;
        mp.n_gpu_layers = 0;
        mp.use_extra_bufts = false;
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        // Pass the exact paths hashed by the runner, including nonstandard
        // filenames and shards on separate volumes.
        const char *parts[] = {argv[2], argv[3], argv[4]};
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            flash ? llama_model_load_from_splits(parts, 3, mp) : llama_model_load_from_file(argv[2], mp),
            llama_model_free);
        ensure(bool(model), "model load failed");
        std::ofstream out(argv[input + 1], std::ios::binary);
        ensure(bool(out), "cannot open output");
        if (tokens)
            vocabulary(llama_model_get_vocab(model.get()), argv[input], out);
        else
            logits(model.get(), argv[input], out, argc == input + 4 ? number(argv[input + 3]) : 1, flash);
        out.close();
        ensure(bool(out), "output write failed");
    }
    if (!tokens)
        llama_backend_free();
    return 0;
} catch (const std::exception &error) {
    std::cerr << "llama oracle: " << error.what() << '\n';
    return 1;
}
