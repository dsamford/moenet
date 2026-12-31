// Test-only oracle for paired MXFP4, Q8_0 or F16 expert products at b29265e. Never
// linked to the Rust port. There is no public unweighted expert-pair ABI.
// Compile the original implementation directly, with its production flags.
#include "../../../runtime/backend/cuda/moenet_cuda.cu"
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>

namespace {
using timer = std::chrono::steady_clock;
using ns = std::chrono::nanoseconds;

int number(const char *s, int lo, int hi) {
    int n = 0;
    need(*s != 0, "empty argument");
    for (; *s; ++s) {
        need(*s >= '0' && *s <= '9', "expected decimal argument");
        n = n * 10 + *s - '0';
        need(n <= hi, "argument too large");
    }
    need(n >= lo, "argument too small");
    return n;
}

void checked(int status, mnb_device *dev) {
    if (status != 0) throw std::runtime_error(mnb_last_error(dev));
}

long long elapsed(timer::time_point t) {
    return std::chrono::duration_cast<ns>(timer::now() - t).count();
}

// This site is the same slice of feed_forward() in the fork, from an
// already selected set of IDs and one unquantized latent row per token.
// Keep transfer in both directions inside the measured interval. The
// final download synchronizes the stream before the timer stops.
void evaluate(mnb_segment &s, const weight &up, const weight &down,
              const float *x, const int *ids, int rows, float *out) {
    route_args a{};
    a.rows = rows;
    a.N = int(s.d.experts);
    a.used = int(s.d.experts_used);
    a.L = int(s.d.latent);
    a.width = 8;
    a.ids = s.ids.as<int>();
    a.order = s.order.as<int>();
    a.groups = s.groups.as<expert_group>();
    a.n_groups = s.n_groups.as<int>();
    const int jobs = rows * a.used;
    cu(cudaMemcpyAsync(s.latent.x.as(), x, size_t(rows) * a.L * 4, cudaMemcpyHostToDevice, s.q_()), "latent");
    cu(cudaMemcpyAsync(a.ids, ids, size_t(jobs) * 4, cudaMemcpyHostToDevice, s.q_()), "expert IDs");
    group_kernel<<<1, 512, unsigned(jobs) * 8, s.q_()>>>(a);
    cu(cudaGetLastError(), "group");
    if (up.int8()) s.quantize(s.latent, rows, a.L);
    s.run({{&up, s.latent, nullptr, 0, &down, s.expert}}, rows, MAP_ROW);
    s.run({{&down, s.expert, s.epart.as<float>(), a.L}}, rows, MAP_JOB);
    s.download(out, s.epart.as<float>(), size_t(jobs) * a.L * 4);
}
}

int main(int argc, char **argv) try {
    static_assert(sizeof(int) == 4 && sizeof(float) == 4);
    need(argc >= 9 && argc <= 11,
         "usage: cuda_experts nano|flash matrix|dot|baseline rows used experts warm_runs fixture.bin output.f32 [device [mxfp4|q8_0|f16]]");
    const bool flash = !std::strcmp(argv[1], "flash");
    need(flash || !std::strcmp(argv[1], "nano"), "unknown family");
    const std::string path(argv[2]);
    need(path == "matrix" || path == "dot" || path == "baseline", "expected a native INT8 path");
    const int rows = number(argv[3], 1, 16), used = number(argv[4], 1, 10);
    const int experts = number(argv[5], used, 512), repeats = number(argv[6], 1, 100000);
    const int index = argc >= 10 ? number(argv[9], 0, 65535) : 0;
    const std::string format = argc == 11 ? argv[10] : "mxfp4";
    need(format == "mxfp4" || format == "q8_0" || format == "f16", "unknown weight format");
    const uint32_t type = format == "q8_0" ? MNB_Q8_0 : format == "f16" ? MNB_F16 : MNB_MXFP4;
    const int L = flash ? 1536 : 768, F = flash ? 7168 : 4096;
    const size_t bytes = size_t(mnb::row_bytes(type, L)) * F;
    need(bytes && bytes == size_t(mnb::row_bytes(type, F)) * L, "invalid matrix size");
    const size_t jobs = size_t(rows) * used;

    // Little-endian, headerless. Each local ID occupies one pair of raw
    // GGUF matrices [F,L] and [L,F]. Then [rows,L] f32 and [rows,used] u32.
    // Reject malformed fixtures before creating a CUDA context.
    std::ifstream file(argv[7], std::ios::binary | std::ios::ate);
    const size_t length = bytes * experts * 2 + (size_t(rows) * L + jobs) * 4;
    need(file && file.tellg() == std::streampos(std::streamoff(length)), "wrong fixture size");
    file.seekg(0);
    std::vector<uint8_t> raw_up(bytes * experts), raw_down(bytes * experts);
    for (int e = 0; e < experts; ++e) {
        file.read(reinterpret_cast<char *>(raw_up.data() + e * bytes), bytes);
        file.read(reinterpret_cast<char *>(raw_down.data() + e * bytes), bytes);
    }
    std::vector<float> x(size_t(rows) * L);
    std::vector<int> ids(jobs);
    file.read(reinterpret_cast<char *>(x.data()), x.size() * 4);
    file.read(reinterpret_cast<char *>(ids.data()), jobs * 4);
    need(bool(file), "truncated fixture");
    file.close();
    for (float v : x) need(std::isfinite(v), "nonfinite latent");
    for (int i = 0; i < rows; ++i) {
        bool seen[512]{};
        for (int j = 0; j < used; ++j) {
            const int id = ids[i * used + j];
            need(id >= 0 && id < experts && !seen[id], "bad expert assignment");
            seen[id] = true;
        }
    }

    const auto begin = timer::now();
    mnb_open_options options{};
    options.struct_size = sizeof(options);
    options.index = index;
    options.path = path.c_str();
    mnb_device *device = nullptr;
    checked(mnb_open(&options, &device), nullptr);
    std::unique_ptr<mnb_device, decltype(&mnb_close)> close(device, mnb_close);
    need(path == mnb_path(device), "wrong kernel path");

    const mnb_layer block{0, MNB_MIXER_ATTENTION, MNB_FFN_ROUTED, 0};
    mnb_segment_desc d{};
    d.struct_size = sizeof(d);
    d.parts = MNB_PART_LAYERS;
    d.layers = &block;
    d.n_layers = 1;
    d.capacity = d.max_rows = rows;
    d.width = flash ? 5632 : 3072;
    d.streams = 3;
    d.heads = flash ? 32 : 16;
    d.head_dim = 256;
    d.index_heads = flash ? 8 : 4;
    d.index_dim = 128;
    d.index_top_k = 2048;
    d.experts = experts;
    d.experts_used = used;
    d.expert_width = F;
    d.latent = L;
    d.relu_clamp = 16.f;
    mnb_segment *segment = nullptr;
    checked(mnb_segment_create(device, &d, &segment), device);
    std::unique_ptr<mnb_segment, decltype(&mnb_segment_destroy)> destroy(segment, mnb_segment_destroy);
    const auto load = [&](const char *name, int k, int n, const std::vector<uint8_t> &data) -> const weight & {
        mnb_tensor t{};
        t.struct_size = sizeof(t);
        t.type = type;
        t.block = block.block;
        t.name = name;
        t.k = k;
        t.n = n;
        t.m = experts;
        t.data = data.data();
        t.bytes = data.size();
        checked(mnb_segment_tensor(segment, &t), device);
        return segment->at(block.block).w.at(name);
    };
    const auto &up = load("ffn_up_exps.weight", L, F, raw_up);
    const auto &down = load("ffn_down_exps.weight", F, L, raw_down);
    cu(cudaStreamSynchronize(segment->q_()), "weights");
    const auto load_time = elapsed(begin);

    std::vector<float> first(jobs * L), again(jobs * L);
    std::vector<long long> timings(repeats);
    const auto run = [&](float *out) {
        const auto t = timer::now();
        evaluate(*segment, up, down, x.data(), ids.data(), rows, out);
        return elapsed(t);
    };
    const auto first_time = run(first.data());
    for (float v : first) need(std::isfinite(v), "nonfinite output");
    for (auto &t : timings) {
        t = run(again.data());
        need(!std::memcmp(first.data(), again.data(), first.size() * 4), "warm replay changed bits");
    }
    std::ofstream out(argv[8], std::ios::binary);
    out.write(reinterpret_cast<const char *>(first.data()), first.size() * 4);
    out.close();
    need(bool(out), "failed to write result");
    std::printf("load_ns,%lld\nfirst_ns,%lld\n", load_time, first_time);
    for (int i = 0; i < repeats; ++i) std::printf("warm_ns,%d,%lld\n", i, timings[i]);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "CUDA expert oracle failed: %s\n", e.what());
    return 1;
}
