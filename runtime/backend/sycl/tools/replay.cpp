// Decodes recorded residual rows and writes the output rows. SPDX-License-Identifier: MIT
//   replay BACKEND PATH GGUF A-B INPUT TOTAL BATCH OUTPUT [REFERENCE ...]
// Files are 32-bit floats, one row of width * streams after the other, from position 0. For each reference it prints the
// relative error and the cosine per row.
#include "../../host/gguf.hpp"
#include "../../host/library.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>

static uint32_t number(const std::string &s, uint32_t lo, uint32_t hi) {
    uint32_t n = 0;
    const auto end = s.data() + s.size();
    const auto result = std::from_chars(s.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end || n < lo || n > hi)
        throw std::runtime_error("invalid block range, total or batch size");
    return n;
}
static void check_length(const char *name, size_t width, uint32_t total) {
    const auto bytes = std::filesystem::file_size(name);
    const size_t stride = width * sizeof(float);
    if (bytes % stride || bytes / stride < total)
        throw std::runtime_error("recording must contain at least TOTAL rows and no partial rows");
}
static void check_finite(const float *v, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(v[i])) throw std::runtime_error("non-finite residual");
}
static void read_rows(std::ifstream &f, float *v, size_t n) {
    if (!f.read(reinterpret_cast<char *>(v), n * sizeof(float))) throw std::runtime_error("cannot read recording");
    check_finite(v, n);
}
static double at(const std::vector<double> &v, double q) {
    return v.at((size_t) (q * (double) (v.size() - 1)));
}

int main(int argc, char **argv) try {
    if (argc < 9) throw std::runtime_error("replay BACKEND PATH GGUF A-B INPUT TOTAL BATCH OUTPUT [REFERENCE ...]");
    const std::string blocks = argv[4];
    const auto dash = blocks.find('-');
    if (dash == std::string::npos) throw std::runtime_error("expected block range A-B");
    const auto first = number(blocks.substr(0, dash), 0, 39), last = number(blocks.substr(dash + 1), first, 39);
    const auto total = number(argv[6], 1, 1u << 20), batch = number(argv[7], 1, MNB_MAX_PROMPT_ROWS);
    if (std::filesystem::exists(argv[8])) throw std::runtime_error("choose a new output file");
    const mnb::Library lib(argv[1]);
    if (!lib) throw std::runtime_error(lib.why);
    mnb::Gguf file(argv[3]);
    std::vector<mnb_layer> layers;
    mnb_segment_desc d = mnb::describe(file, first, last, layers);
    d.max_rows = std::min(batch, total);
    d.max_rollback = 7;
    d.capacity = total;
    mnb::check_desc(&d, MNB_MAX_PROMPT_ROWS);
    if (d.width > 3072 || d.streams > 4) throw std::runtime_error("unsupported residual shape");
    const size_t width = (size_t) d.width * d.streams;
    check_length(argv[5], width, total);
    for (int i = 9; i < argc; ++i) check_length(argv[i], width, total);
    std::ifstream input(argv[5], std::ios::binary);
    if (!input) throw std::runtime_error("cannot open input");
    // Keep one batch in memory even when replaying a full-context recording.
    std::vector<float> in(width * d.max_rows), out(in.size());
    mnb::Session s(lib, 0, argv[2], 8);
    s.create(d);
    mnb::each_tensor({&file}, d, [&](const mnb_tensor &t) { s.ok(lib.segment_tensor(s.seg, &t)); });
    s.ok(lib.segment_finish(s.seg));
    const auto close_file = [](FILE *file) { std::fclose(file); };
    std::unique_ptr<FILE, decltype(close_file)> f(std::fopen(argv[8], "wbx"), close_file);
    if (!f) throw std::runtime_error("cannot create a new output file");
    for (uint32_t p = 0; p < total; p += batch) {
        const uint32_t rows = std::min(batch, total - p);
        const size_t n = rows * width;
        read_rows(input, in.data(), n);
        s.decode(p, rows, in.data(), out.data());
        check_finite(out.data(), n);
        if (std::fwrite(out.data(), sizeof(float), n, f.get()) != n) throw std::runtime_error("cannot write the output");
    }
    if (std::fclose(f.release())) throw std::runtime_error("cannot close the output");
    std::printf("%s, path %s, blocks %s, %u rows in batches of %u\n", lib.backend_name(), lib.path(s.dev), blocks.c_str(), total, batch);
    for (int i = 9; i < argc; ++i) {
        std::ifstream reference(argv[i], std::ios::binary), actual(argv[8], std::ios::binary);
        const size_t rows = total;
        std::vector<double> err, cosine;
        for (size_t t = 0; t < rows; ++t) {
            read_rows(reference, in.data(), width);
            read_rows(actual, out.data(), width);
            double dd = 0, rr = 0, oo = 0, ro = 0;
            for (size_t j = 0; j < width; ++j) {
                dd += ((double) out[j] - in[j]) * ((double) out[j] - in[j]);
                rr += (double) in[j] * in[j]; oo += (double) out[j] * out[j]; ro += (double) out[j] * in[j];
            }
            if (!rr || !oo) throw std::runtime_error("undefined cosine for a zero-norm row");
            err.push_back(std::sqrt(dd / rr));
            cosine.push_back(ro / std::sqrt(rr * oo));
        }
        std::sort(err.begin(), err.end());
        std::sort(cosine.begin(), cosine.end());
        std::printf("  reference %d: %zu rows, error median %.3e, 90%% %.3e, 99%% %.3e; cosine median %.6f, 1%% %.6f\n", i - 8, rows, at(err, 0.5), at(err, 0.9),
                    at(err, 0.99), at(cosine, 0.5), at(cosine, 0.01));
    }
    return 0;
} catch (const std::exception &e) {
    std::printf("FAILED: %s\n", e.what());
    return 1;
}
