// Speed of a segment for 1 to 16 rows, back to back and with idle gaps. Works with any backend library that sits next to
// this program. SPDX-License-Identifier: MIT
//   bench --backend sycl [--path NAME] [--options K=V;K=V] --gguf FILE --blocks A-B [--pos P] [--batches N] [--rows LIST] [--gaps LIST]
#include "../../host/gguf.hpp"
#include "../../host/library.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <sstream>
#include <thread>

using clock_type = std::chrono::steady_clock;
static double since(clock_type::time_point t) { return std::chrono::duration<double, std::milli>(clock_type::now() - t).count(); }
static std::vector<int> list_of(const std::string &s) {
    std::vector<int> v;
    std::stringstream in(s);
    for (std::string x; std::getline(in, x, ',');) v.push_back(std::stoi(x));
    return v;
}

int main(int argc, char **argv) try {
    std::string backend = "sycl", path, options, rows_text = "1,2,4,8,16", gaps_text = "0,10,40";
    std::vector<std::string> names;
    int first = -1, last = -1, batches = 60;
    uint32_t pos = 4096;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--backend") backend = v;
        else if (a == "--path") path = v;
        else if (a == "--options") options = v;
        else if (a == "--gguf") names.push_back(v);
        else if (a == "--blocks") { first = std::stoi(v); last = std::stoi(v.substr(v.find('-') + 1)); }
        else if (a == "--pos") pos = (uint32_t) std::stoul(v);
        else if (a == "--batches") batches = std::stoi(v);
        else if (a == "--rows") rows_text = v;
        else if (a == "--gaps") gaps_text = v;
        else throw std::runtime_error("unknown argument " + a);
    }
    if (names.empty() || first < 0 || batches < 3) throw std::runtime_error("--gguf and --blocks are required");
    const mnb::Library lib(backend);
    if (!lib) throw std::runtime_error(lib.why);
    std::vector<std::unique_ptr<mnb::Gguf>> files;
    std::vector<const mnb::Gguf *> views;
    for (const auto &n : names) { files.push_back(std::make_unique<mnb::Gguf>(n.c_str())); views.push_back(files.back().get()); }
    std::vector<mnb_layer> layers;
    mnb_segment_desc d = mnb::describe(*views[0], first, last, layers);
    const auto counts = list_of(rows_text), gaps = list_of(gaps_text);
    const int most = *std::max_element(counts.begin(), counts.end());
    d.max_rows = (uint32_t) most;
    d.max_rollback = 7;
    d.capacity = pos + (uint32_t) (most * (batches + 1));
    int routed = 0;
    for (const auto &l : layers) routed += l.ffn == MNB_FFN_ROUTED;

    mnb_open_options o{};
    o.struct_size = sizeof o;
    o.path = path.c_str();
    o.options = options.c_str();
    mnb_device *dev = nullptr;
    if (lib.open(&o, &dev)) throw std::runtime_error(lib.last_error(nullptr));
    mnb_segment *seg = nullptr;
    const auto ok = [&](int status) { if (status) throw std::runtime_error(lib.last_error(dev)); };
    const auto info = mnb::query(lib, 0);
    std::printf("%s, %s, driver %s, path %s\n", info.name, info.arch, info.driver, lib.path(dev));
    auto t = clock_type::now();
    ok(lib.segment_create(dev, &d, &seg));
    mnb::each_tensor(views, d, [&](const mnb_tensor &x) { ok(lib.segment_tensor(seg, &x)); });
    ok(lib.segment_finish(seg));
    const double load = since(t);
    t = clock_type::now();
    ok(lib.segment_warm(seg));
    mnb_memory m{};
    m.struct_size = sizeof m;
    ok(lib.segment_memory(seg, &m));
    std::printf("blocks %d-%d (%d routed), load %.1f s, warm-up %.1f s, weights %.2f GB, state %.2f GB, scratch %.2f GB\n", first, last, routed,
                load / 1e3, since(t) / 1e3, (double) m.weights / 1e9, (double) m.state / 1e9, (double) m.scratch / 1e9);

    const size_t width = (size_t) d.width * d.streams;
    std::mt19937 random(1);
    std::normal_distribution<float> normal;
    std::vector<float> in(width * (size_t) most * 8), out(width * (size_t) most);
    for (float &x : in) x = normal(random);
    std::printf("rows  gap ms  median ms  10%% ms  90%% ms  ms per routed layer  rows/s  output digest\n");
    for (const int gap : gaps)
        for (const int rows : counts) {
            ok(lib.segment_seek(seg, pos));
            std::vector<double> ms;
            uint64_t digest = 14695981039346656037u;  // FNV-1a over the bits of every output
            for (int b = 0; b < batches; ++b) {
                if (gap) std::this_thread::sleep_for(std::chrono::milliseconds(gap));
                const auto begin = clock_type::now();
                ok(lib.segment_decode(seg, pos + (uint32_t) (b * rows), (uint32_t) rows, &in[width * (size_t) most * (size_t) (b % 8)], out.data()));
                ms.push_back(since(begin));
                for (size_t i = 0; i < width * (size_t) rows; ++i) {
                    uint32_t u;
                    std::memcpy(&u, &out[i], 4);
                    digest = (digest ^ u) * 1099511628211u;
                }
            }
            std::sort(ms.begin(), ms.end());
            const double mid = ms[ms.size() / 2];
            std::printf("%4d  %6d  %9.2f  %6.2f  %6.2f  %19.3f  %6.0f  %016llx\n", rows, gap, mid, ms[ms.size() / 10], ms[ms.size() * 9 / 10], routed ? mid / routed : 0.0, rows * 1000.0 / mid, (unsigned long long) digest);
        }
    lib.segment_destroy(seg);
    lib.close(dev);
    return 0;
} catch (const std::exception &e) {
    std::printf("FAILED: %s\n", e.what());
    return 1;
}
