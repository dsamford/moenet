// External CPU oracle for a single-file Nano MXFP4 trunk. Build against the
// unmodified native sources from 50d270ec45b25e01216de6d4a13b82fd837dc066.
// The Rust fixture supplies the embedded residuals. Each output block is the
// next input, so a difference propagates forward just as in a single segment.
#include "runtime/backend/host/gguf.hpp"
#include <charconv>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

extern "C" int mnb_expert_read_v2(mnb_segment *, mnb_expert_sink_v2_fn, void *);

namespace {
void check(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}

struct Choices {
    std::ofstream file;
    int32_t block;
    uint32_t rows;
    uint32_t records = 0;
};

int record(void *ctx, int32_t block, uint32_t rows, uint32_t k, const int32_t *ids, float, float, float) {
    auto &list = *static_cast<Choices *>(ctx);
    if (list.block != block || rows != list.rows || k != 10 || !ids)
        return -1;
    // Keep the backend's row and slot order. Never rerank by score here.
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t slot = 0; slot < k; ++slot) {
            const auto id = ids[r * k + slot];
            if (id < 0 || id >= 512 || (slot && ids[r * k + slot - 1] >= id))
                return -1;
        }
    list.file.write(reinterpret_cast<const char *>(&block), 4);
    list.file.write(reinterpret_cast<const char *>(ids), std::streamsize(rows) * k * 4);
    ++list.records;
    return list.file ? 0 : -1;
}

uint32_t threads(std::string_view s) {
    uint32_t n = 0;
    const auto end = s.data() + s.size();
    const auto parsed = std::from_chars(s.data(), end, n);
    check(parsed.ec == std::errc{} && parsed.ptr == end && n > 0, "invalid thread count");
    return n;
}
} // namespace

int main(int argc, char **argv) try {
    check(argc >= 4 && argc <= 6, "expected nano_blocks INPUT OUTPUT MODEL.gguf [IDS] [THREADS]");
    // LE u32 row count followed by LE f32 [rows][3072][3].
    std::ifstream in(argv[1], std::ios::binary);
    uint32_t rows;
    check(bool(in.read(reinterpret_cast<char *>(&rows), 4)) && rows >= 1 && rows <= 16, "expected 1-16 rows");
    std::vector<float> x(size_t(rows) * 3072 * 3), y(x.size());
    const auto bytes = std::streamsize(x.size() * sizeof(float));
    check(bool(in.read(reinterpret_cast<char *>(x.data()), bytes)) && in.peek() == EOF, "invalid input length");

    mnb_open_options opts{};
    opts.struct_size = sizeof(opts);
    opts.threads = argc == 6 ? threads(argv[5]) : 1;
    opts.path = "baseline";
    mnb_device *device = nullptr;
    check(mnb_open(&opts, &device) == 0, "cannot open native CPU backend");
    std::unique_ptr<mnb_device, decltype(&mnb_close)> dev(device, mnb_close);
    auto require = [&](int rc) {
        if (rc)
            throw std::runtime_error(mnb_last_error(device));
    };

    std::ofstream out(argv[2], std::ios::binary);
    check(bool(out), "cannot create residual file");
    Choices ids{};
    ids.rows = rows;
    const bool observe = argc >= 5;
    if (observe) {
        ids.file.open(argv[4], std::ios::binary);
        check(bool(ids.file), "cannot create selection file");
    }
    for (int32_t block = 0; block < 40; ++block) {
        // On Windows Gguf::release is a no-op. Close the mapping as well as
        // the segment after each block to bound the resident working set.
        mnb::Gguf file(argv[3]);
        std::vector<mnb_layer> layers;
        auto d = mnb::describe(file, block, block, layers);
        check(d.width == 3072 && d.streams == 3 && d.experts == 512 && d.experts_used == 10 &&
                  file.value("block_count") == 40, "expected a Nano trunk");
        d.capacity = 32;
        d.max_rows = 16;
        d.max_rollback = 7;
        mnb_segment *raw = nullptr;
        require(mnb_segment_create(device, &d, &raw));
        std::unique_ptr<mnb_segment, decltype(&mnb_segment_destroy)> seg(raw, mnb_segment_destroy);
        mnb::each_tensor({&file}, d, [&](const mnb_tensor &t) { require(mnb_segment_tensor(raw, &t)); });
        require(mnb_segment_finish(raw));
        if (observe)
            require(mnb_expert_read_v2(raw, nullptr, nullptr));
        require(mnb_segment_decode(raw, 0, rows, x.data(), y.data()));
        if (observe) {
            ids.block = block;
            require(mnb_expert_read_v2(raw, record, &ids));
        }
        // Headerless LE f32 [40][rows][3072][3]. Optional selection records
        // each contain a LE u32 block number then LE u32 IDs [rows][10].
        out.write(reinterpret_cast<const char *>(y.data()), bytes);
        check(bool(out), "residual write failed");
        x.swap(y);
    }
    out.close();
    check(bool(out), "residual output failed");
    if (observe) {
        ids.file.close();
        check(bool(ids.file) && ids.records == 28, "expected exactly 28 routed blocks");
    }
    return 0;
} catch (const std::exception &error) {
    std::cerr << "Nano block oracle: " << error.what() << '\n';
    return 1;
}
