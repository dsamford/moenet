// Test-only adapter for the unmodified native CPU backend in a pinned Git archive.
// The little-endian fixture format and invocation are documented in README.md.
#include "runtime/backend/host/gguf.hpp"
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>
#include <string>
#ifdef MNB_PART_LOGIT_ROUTER_V1
extern "C" int mnb_expert_read_v2(mnb_segment *, mnb_expert_sink_v2_fn, void *);
#endif

void check(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
struct Input {
    std::ifstream in;
    explicit Input(const char *file) : in(file, std::ios::binary) {
        check(bool(in), "cannot open input");
    }
    void bytes(void *p, size_t count) {
        check(bool(in.read(static_cast<char *>(p), std::streamsize(count))), "short input");
    }
    uint32_t word() {
        uint32_t v;
        bytes(&v, 4);
        return v;
    }
    uint32_t bounded(uint32_t min, uint32_t max) {
        auto v = word();
        check(v >= min && v <= max, "field out of range");
        return v;
    }
};
struct Tensor {
    int32_t block;
    std::string name;
    uint32_t type, k, n, m;
    std::vector<uint8_t> data;
    mnb_tensor view() const {
        return {sizeof(mnb_tensor), type, block, 0, name.c_str(), k, n, m, data.data(), data.size()};
    }
};
struct Session {
    mnb_device *dev = nullptr;
    mnb_segment *seg = nullptr;
    ~Session() {
        if (seg)
            mnb_segment_destroy(seg);
        if (dev)
            mnb_close(dev);
    }
    void require(int rc) {
        if (rc)
            throw std::runtime_error(mnb_last_error(dev));
    }
};
int sink(void *ctx, int32_t, uint32_t rows, uint32_t k, const int32_t *ids, float, float, float) {
    auto &out = *static_cast<std::ofstream *>(ctx);
    out.write(reinterpret_cast<const char *>(ids), std::streamsize(rows) * k * 4);
    return out ? 0 : -1;
}
bool benchmark_requested() {
#ifdef _MSC_VER
    size_t len = 0;
    char value[2]{};
    return getenv_s(&len, value, sizeof(value), "MOENET_BENCH_TAIL") == 0 && len == 2 && value[0] == '1';
#else
    const char *value = std::getenv("MOENET_BENCH_TAIL");
    return value && std::strcmp(value, "1") == 0;
#endif
}
void benchmark_tail(Session &session, const std::vector<float> &x, std::vector<float> &y) {
    using namespace std::chrono;
    std::vector<float> expected(y.size());
    std::array<nanoseconds, 9> samples{};
    auto verify = [&] {
        check(std::memcmp(expected.data(), y.data(), y.size() * sizeof(float)) == 0,
              "Nano tail residuals changed between decodes");
    };
    // Two warmups. Keep the first result for bitwise comparison on every repeat.
    session.require(mnb_segment_reset(session.seg));
    session.require(mnb_segment_decode(session.seg, 0, 1, x.data(), expected.data()));
    session.require(mnb_segment_reset(session.seg));
    session.require(mnb_segment_decode(session.seg, 0, 1, x.data(), y.data()));
    verify();
    for (auto &sample : samples) {
        session.require(mnb_segment_reset(session.seg));
        const auto start = steady_clock::now();
        const int rc = mnb_segment_decode(session.seg, 0, 1, x.data(), y.data());
        const auto end = steady_clock::now();
        session.require(rc);
        verify();
        sample = duration_cast<nanoseconds>(end - start);
    }
    std::cerr << "native nano-tail decode ns";
    for (auto sample : samples)
        std::cerr << ' ' << sample.count();
    std::cerr << '\n';
}
int main(int argc, char **argv) try {
    check(argc == 3 || argc == 4, "usage: oracle INPUT OUTPUT [NANO_TAIL_GGUF]");
    Input input(argv[1]);
    std::vector<mnb_layer> layers;
    std::vector<Tensor> tensors;
    std::unique_ptr<mnb::Gguf> tail;
    mnb_segment_desc d{};
    bool fp4 = false;
    if (argc == 4) {
        // Only blocks 38 and 39. The final stream read, norm and head are separate.
        tail = std::make_unique<mnb::Gguf>(argv[3]);
        d = mnb::describe(*tail, 38, 39, layers);
        check(d.width == 3072 && d.streams == 3, "wrong Nano tail");
    } else {
        // Synthetic rows preserve the real expert count while scaling down widths.
        bool flash = input.bounded(0, 1) != 0;
        fp4 = input.bounded(0, 1) != 0;
        const auto count = input.bounded(1, 52);
        for (uint32_t b = 0; b < count; b++) {
            const auto block = int32_t(input.bounded(0, 51));
            layers.push_back({block, input.bounded(1, 2), input.bounded(0, 2), 0});
            const auto nt = input.bounded(1, 128);
            for (uint32_t i = 0; i < nt; i++) {
                Tensor t{};
                t.block = block;
                t.name.resize(input.bounded(1, 128));
                input.bytes(t.name.data(), t.name.size());
                t.type = input.word();
                t.k = input.word();
                t.n = input.word();
                t.m = input.word();
                t.data.resize(input.bounded(1, 64u << 20));
                input.bytes(t.data.data(), t.data.size());
                tensors.push_back(std::move(t));
            }
        }
        d.struct_size = sizeof(d);
        d.parts = MNB_PART_LAYERS;
#ifdef MNB_PART_LOGIT_ROUTER_V1
        if (flash) d.parts |= MNB_PART_LOGIT_ROUTER_V1;
#else
        check(!flash, "the active Nano baseline cannot perform Flash routing");
#endif
        d.layers = layers.data();
        d.n_layers = count;
        d.width = 32;
        d.streams = 3;
        d.heads = 2;
        d.head_dim = 16;
        d.index_heads = 2;
        d.index_dim = 8;
        d.index_top_k = 3;
        d.rnn_heads = 2;
        d.rnn_key = 8;
        d.rnn_value = 16;
        d.rnn_steps = 3;
        d.rnn_conv = 4;
        d.dense_width = 64;
        d.experts = 512;
        d.experts_used = 10;
        d.latent = 32;
        d.expert_width = 64;
        d.rms_eps = 1e-5f;
        d.norm_eps = 1e-6f;
        d.expert_scale = 3.16f;
        d.relu_clamp = 16;
        d.decay_min = flash ? -20.f : 0.f;
    }
    d.capacity = 32;
    d.max_rows = 16;
    d.max_rollback = 7;
    const auto rows = input.bounded(1, 16);
    std::vector<float> x(size_t(rows) * d.width * d.streams), y(x.size());
    input.bytes(x.data(), x.size() * sizeof(float));
    check(input.in.peek() == EOF, "trailing input");
    Session session;
    mnb_open_options opts{};
    opts.struct_size = sizeof(opts);
    opts.threads = 1;
    opts.path = fp4 ? "fp4-decoded" : "baseline";
    session.require(mnb_open(&opts, &session.dev));
    session.require(mnb_segment_create(session.dev, &d, &session.seg));
    auto load = [&](const mnb_tensor &t) { session.require(mnb_segment_tensor(session.seg, &t)); };
    if (tail)
        mnb::each_tensor({tail.get()}, d, load);
    else
        for (const auto &t : tensors)
            load(t.view());
    session.require(mnb_segment_finish(session.seg));
#ifdef MNB_PART_LOGIT_ROUTER_V1
    session.require(mnb_expert_read_v2(session.seg, nullptr, nullptr));
#endif
    if (tail && benchmark_requested()) {
        check(rows == 1, "MOENET_BENCH_TAIL=1 requires a single row");
        benchmark_tail(session, x, y);
    } else {
        session.require(mnb_segment_decode(session.seg, 0, rows, x.data(), y.data()));
    }
    std::ofstream out(argv[2], std::ios::binary);
    check(bool(out), "cannot open output");
    out.write(reinterpret_cast<const char *>(y.data()), std::streamsize(y.size()) * 4);
#ifdef MNB_PART_LOGIT_ROUTER_V1
    session.require(mnb_expert_read_v2(session.seg, sink, &out));
#endif
    out.close();
    check(bool(out), "cannot write output");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
