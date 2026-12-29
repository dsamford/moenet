// Decodes recorded residual rows and writes the output rows. SPDX-License-Identifier: MIT
//   replay BACKEND PATH GGUF A-B INPUT TOTAL BATCH OUTPUT [REFERENCE ...]
// Files are 32-bit floats, one row of width * streams after the other, from position 0. For each reference it prints the
// relative error and the cosine per row.
#include "../../host/gguf.hpp"
#include "../../host/library.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>

static std::vector<float> read_rows(const std::string &name, size_t most) {
    FILE *f = std::fopen(name.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open a recording");
    std::vector<float> v(most);
    v.resize(std::fread(v.data(), 4, most, f));
    std::fclose(f);
    return v;
}
static double at(std::vector<double> v, double q) { std::sort(v.begin(), v.end()); return v[(size_t) (q * (double) (v.size() - 1))]; }

int main(int argc, char **argv) try {
    if (argc < 9) throw std::runtime_error("replay BACKEND PATH GGUF A-B INPUT TOTAL BATCH OUTPUT [REFERENCE ...]");
    const mnb::Library lib(argv[1]);
    if (!lib) throw std::runtime_error(lib.why);
    const std::string blocks = argv[4];
    const uint32_t total = (uint32_t) std::stoul(argv[6]), batch = (uint32_t) std::stoul(argv[7]);
    mnb::Gguf file(argv[3]);
    std::vector<mnb_layer> layers;
    mnb_segment_desc d = mnb::describe(file, std::stoi(blocks), std::stoi(blocks.substr(blocks.find('-') + 1)), layers);
    d.max_rows = batch;
    d.max_rollback = 7;
    d.capacity = total;
    const size_t width = (size_t) d.width * d.streams;
    const std::vector<float> in = read_rows(argv[5], total * width);
    if (in.size() != total * width) throw std::runtime_error("the recording is too short");
    std::vector<float> out(in.size());
    mnb::Session s(lib, 0, argv[2], 8);
    s.create(d);
    mnb::each_tensor({&file}, d, [&](const mnb_tensor &t) { s.ok(lib.segment_tensor(s.seg, &t)); });
    s.ok(lib.segment_finish(s.seg));
    for (uint32_t p = 0; p < total; p += batch) s.decode(p, std::min(batch, total - p), &in[p * width], &out[p * width]);
    FILE *f = std::fopen(argv[8], "wb");
    if (!f || std::fwrite(out.data(), 4, out.size(), f) != out.size() || std::fclose(f)) throw std::runtime_error("cannot write the output");
    std::printf("%s, path %s, blocks %s, %u rows in batches of %u\n", lib.backend_name(), lib.path(s.dev), blocks.c_str(), total, batch);
    for (int i = 9; i < argc; ++i) {
        const std::vector<float> r = read_rows(argv[i], out.size());
        const size_t rows = r.size() / width;
        std::vector<double> err, cosine;
        for (size_t t = 0; t < rows; ++t) {
            double dd = 0, rr = 0, oo = 0, ro = 0;
            for (size_t j = t * width; j < (t + 1) * width; ++j) {
                dd += ((double) out[j] - r[j]) * ((double) out[j] - r[j]);
                rr += (double) r[j] * r[j]; oo += (double) out[j] * out[j]; ro += (double) out[j] * r[j];
            }
            err.push_back(std::sqrt(dd / rr));
            cosine.push_back(ro / std::sqrt(rr * oo));
        }
        std::printf("  reference %d: %zu rows, error median %.3e, 90%% %.3e, 99%% %.3e; cosine median %.6f, 1%% %.6f\n", i - 8, rows, at(err, 0.5), at(err, 0.9),
                    at(err, 0.99), at(cosine, 0.5), at(cosine, 0.01));
    }
    return 0;
} catch (const std::exception &e) {
    std::printf("FAILED: %s\n", e.what());
    return 1;
}
