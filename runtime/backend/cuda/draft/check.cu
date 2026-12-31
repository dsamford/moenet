// Standalone smoke test. Requires the matching local MTP GGUF.
// Compile from a VS x64 shell with the CUDA 13 toolkit on PATH:
// nvcc -std=c++17 -O3 -arch=sm_120a --prec-div=true --ftz=false -Xcompiler /EHsc,/O2,/MT,/arch:AVX2 check.cu -o check.exe
#include "input.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
using namespace mnc::draft;
using detail::check;
using detail::Device;
constexpr float infinity = std::numeric_limits<float>::infinity();

void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}
struct Stream {
    cudaStream_t handle{};
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), "stream"); }
    ~Stream() { cudaStreamDestroy(handle); }
};
struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    ~Graph() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }
};

template<class T> void copy_to_host(T *h, const T *d, size_t n, cudaStream_t stream) {
    check(cudaMemcpyAsync(h, d, n * sizeof(T), cudaMemcpyDeviceToHost, stream), "read test result");
    check(cudaStreamSynchronize(stream), "read test result");
}
void upload(float *d, const float *h, size_t n, cudaStream_t stream) {
    check(cudaMemcpyAsync(d, h, n * sizeof(float), cudaMemcpyHostToDevice, stream), "upload test data");
}

Choice scan(const float *logits) {
    int id = -1;
    float top = -infinity, second = -infinity;
    for (int i = 0; i < vocabulary; ++i) {
        const float x = logits[i];
        if (!std::isfinite(x)) return {-1, 0};
        if (x > top) { second = top; top = x; id = i; }
        else if (x > second) second = x;
    }
    return {id, int(std::lround(1000.0 * std::min(100.f, top - second)))};
}

// Raw GGUF row-major bytes, no device packing or CUDA arithmetic routines.
// Match the CUDA FMA accumulation order after each exact 32-code dot product.
template<int width> struct Oracle {
    int8_t code[width];
    float scale[width / 32];
    explicit Oracle(const float *x) {
        for (int i = 0; i < width; i += 32) {
            float amax = 0;
            for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(x[i+k]));
            float d = amax / 127.f;
            if (d < std::numeric_limits<float>::min()) d = 0;
            scale[i/32] = d;
            const float inv = d ? 1.f / d : 0.f;
            for (int k = 0; k < 32; ++k) code[i+k] = int8_t(std::nearbyintf(x[i+k] * inv));
        }
    }
    float dot(const mnb::Gguf::Tensor &w, int token) const {
        const uint8_t *p = w.data + size_t(token) * (width / 32 * 34);
        float sum = 0;
        for (int i = 0; i < width; i += 32, p += 34) {
            int dot = 0;
            for (int k = 0; k < 32; ++k) dot += int(code[i+k]) * int(int8_t(p[k+2]));
            const float d = mnb::half_to_float(uint16_t(p[0] | (p[1]<<8))) * scale[i/32];
            sum = std::fma(float(dot), d, sum);
        }
        return sum;
    }
};

void check_inputs(const mnb::Gguf &g, cudaStream_t stream) {
    constexpr int rows = 256, width = hidden_width;
    InputProjection stage(g, rows);
    const auto &embedding = g.tensors.at("token_embd.weight");
    const auto &project = g.tensors.at(nextn("eh_proj.weight"));
    const auto &enorm = g.tensors.at(nextn("enorm.weight"));
    const auto &hnorm = g.tensors.at(nextn("hnorm.weight"));
    const double eps = g.values.at("nemochonk.attention.layer_norm_rms_epsilon").at(0);
    require(eps == double(1.e-5f), "unexpected public MTP RMS epsilon");
    Choice ids[rows]{};
    int tokens[rows]{};
    std::vector<float> carry(rows * width), inputs(rows * width * 2), output(rows * width), saved;
    for (int row = 0; row < rows; ++row) {
        tokens[row] = ids[row].token = row == rows-1 ? vocabulary-1 : (row * 73421) % vocabulary;
        for (int k = 0; k < width; ++k)
            carry[row*width+k] = ((k * 43 + row * 71) % 257 - 128) * (row == 0 ? 0.f : row == 1 ? 1.e-8f : 0.01f);
    }
    Device<Choice> choices(rows);
    Device<int> token_ids(rows);
    Device<float> hidden(carry.size());
    Device<float> destination(output.size());
    upload(hidden.p, carry.data(), carry.size(), stream);
    check(cudaMemcpyAsync(choices.p, ids, sizeof(ids), cudaMemcpyHostToDevice, stream), "upload IDs");
    check(cudaMemcpyAsync(token_ids.p, tokens, sizeof(tokens), cudaMemcpyHostToDevice, stream), "upload token IDs");
    // Compare every wide teacher-forced row to the original 16-row path.
    // The native graph receives int tokens and an external destination.
    saved.resize(output.size());
    for (int first = 0; first < rows; first += 16) {
        stage.project(choices.p + first, hidden.p + first*width, 16, stream);
        copy_to_host(saved.data() + first*width, stage.hidden(), 16*width, stream);
    }
    for (int n : {1, 4, 5, 8, 16, 17, 127, 128, 129, 255, 256}) {
        Graph capture;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture MTP input");
        stage.project(token_ids.p, hidden.p, n, stream, destination.p);
        check(cudaStreamEndCapture(stream, &capture.graph), "finish MTP input capture");
        check(cudaGraphInstantiate(&capture.exec, capture.graph, 0), "build MTP input graph");
        check(cudaGraphLaunch(capture.exec, stream), "run MTP input graph");
        check(cudaMemsetAsync(destination.p, 0xff, output.size()*sizeof(float), stream), "poison input projection");
        check(cudaGraphLaunch(capture.exec, stream), "replay MTP input graph");
        copy_to_host(output.data(), destination.p, output.size(), stream);
        require(std::equal(saved.begin(), saved.begin() + n*width, output.begin()), "MTP input depended on batch width");
        for (int i = n*width; i < rows*width; ++i)
            require(std::isnan(output[i]), "MTP input projection wrote past the batch");
    }
    copy_to_host(inputs.data(), stage.normalized(), inputs.size(), stream);
    double worst = 0;
    unsigned verified = 0;
    for (int row = 0; row < rows; ++row) {
        // Independent CPU norm uses the original GGUF row and a binary64
        // sum, without warp reductions. Row 0 has zero carry, row 1 is tiny.
        for (int source = 0; source < 2; ++source) {
            const auto *norm = source ? hnorm.data : enorm.data;
            double v[width], sum = 0;
            for (int k = 0; k < width; ++k) {
                if (source) v[k] = carry[row*width+k];
                else if (embedding.type == MNB_BF16) {
                    uint16_t word;
                    std::memcpy(&word, embedding.data + (size_t(tokens[row])*width + k)*2, sizeof(word));
                    v[k] = mnb::bf16_to_float(word);
                } else {
                    const auto *b = embedding.data + (size_t(ids[row].token)*width + k)/32*34;
                    uint16_t h;
                    std::memcpy(&h, b, sizeof(h));
                    v[k] = double(mnb::half_to_float(h)) * int(int8_t(b[2 + k%32]));
                }
                sum += v[k]*v[k];
            }
            const double rms = std::sqrt(sum/width + eps);
            for (int k = 0; k < width; ++k) {
                float w;
                std::memcpy(&w, norm + 4*k, 4);
                const double expected = v[k] / rms * w;
                const float actual = inputs[(2*row+source)*width+k];
                const double error = std::fabs(actual - expected) / std::max(1.e-10, std::fabs(expected));
                require(error < 2.e-6, "MTP normalization or E|H ordering mismatch");
                worst = std::max(worst, error);
            }
        }
        // Quantization can move at a half-integer with a different RMS
        // reduction. Test the following projection exactly at its boundary.
        Oracle<2*width> oracle(&inputs[row*2*width]);
        const int stride = row < 16 || row == 127 || row == rows-1 ? 1 : 128;
        for (int k = 0; k < width; k += stride) {
            require(oracle.dot(project, k) == output[row*width+k], "MTP input Q8_0 projection mismatch");
            ++verified;
        }
    }
    for (int bad : {0, rows+1}) {
        bool caught = false;
        try { stage.project(token_ids.p, hidden.p, bad, stream); } catch (const std::runtime_error &) { caught = true; }
        require(caught, "invalid MTP input size accepted");
    }
    ids[1].token = -1;
    ids[2].token = vocabulary;
    check(cudaMemcpyAsync(choices.p, ids, sizeof(ids), cudaMemcpyHostToDevice, stream), "upload bad IDs");
    stage.project(choices.p, hidden.p, 4, stream);
    copy_to_host(output.data(), stage.hidden(), 4*width, stream);
    for (int i = 0; i < 4*width; ++i)
        require(std::isfinite(output[i]) == (i < width || i >= 3*width), "bad token isolation failed");
    std::printf("input graphs rows=1,4,5,8,16,17,127,128,129,255,256: %s embedding, F32 E|H norms eps=%.8g max relative error %.3g, "
                "%u CPU Q8_0 scores, all %d projected values vs 16-row batches, replay and invalid ID isolation passed\n",
                embedding.type == MNB_BF16 ? "BF16" : "Q8_0", eps, worst, verified, rows*width);
}

void check_selection(Head &head, cudaStream_t stream) {
    constexpr int rows = 9;
    std::vector<float> scores(rows * vocabulary, -12.f);
    auto at = [&](int row, int id) -> float & { return scores[row*vocabulary+id]; };
    // Entire row tied, across chunks, in the same lane, one last winner,
    // non-finites away from the maximum, half round-up, clipped difference.
    at(1, 8193) = at(1, 255) = 8.f;
    at(2, 7) = at(2, 65543) = 9.f;
    at(3, vocabulary-1) = -11.5f;
    at(4, 0) = 5.f; at(4, 10000) = NAN;
    at(5, 7689) = infinity;
    at(6, vocabulary-1) = -infinity;
    at(7, 4) = 0.f; at(7, 15) = 0.0625f;
    at(8, 1) = 1000.f;
    upload(head.logits(), scores.data(), scores.size(), stream);
    head.select(head.logits(), rows, stream);
    Choice result[rows];
    copy_to_host(result, head.choices(), rows, stream);
    for (int row = 0; row < rows; ++row) {
        auto expected = scan(&scores[row*vocabulary]);
        require(result[row].token == expected.token && result[row].gap == expected.gap, "direct top-two mismatch");
    }
    std::printf("top-two passed: ties, half-away rounding, clipping, NaN and infinities\n");
}

void run(const char *path, int device) {
    check(cudaSetDevice(device), "select CUDA device");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, device), "query CUDA device");
    require(prop.major >= 8, "INT8 matrix test requires Ampere or newer");
    mnb::Gguf g(path);
    require(g.tensors.count(nextn("shared_head_norm.weight")), "expected matching MTP head");
    const auto &w = g.tensors.at("output.weight");
    std::printf("MTP output.weight Q8_0 [%d,%d] %llu bytes, sm_%d%d, INT8 matrix, synthetic states\n",
        hidden_width, vocabulary, (unsigned long long)w.bytes, prop.major, prop.minor);

    Stream owner;
    const auto stream = owner.handle;
    check_inputs(g, stream);
    Head head(g);
    check_selection(head, stream);
    constexpr int rows = 16;
    std::vector<float> states(rows * hidden_width);
    uint32_t seed = 12345;
    for (float &v : states) {
        seed = 1664525u * seed + 1013904223u;
        v = (int(seed >> 16) - 32768) / 16384.f;
    }
    // Include zero and denormal blocks plus an exact half-integer code.
    std::fill_n(states.data(), 32, 0.f);
    std::fill_n(states.data()+32, 32, std::numeric_limits<float>::min());
    states[64] = 127.f; states[65] = 0.5f;
    Device<float> input(states.size());
    upload(input.p, states.data(), states.size(), stream);
    std::vector<float> scores(rows * vocabulary), saved;
    Choice picks[rows];
    for (int n : {1, 4, 5, 8, 16}) {
        Graph captured;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin graph");
        head.project(input.p, n, stream);
        check(cudaStreamEndCapture(stream, &captured.graph), "end graph");
        check(cudaGraphInstantiate(&captured.exec, captured.graph, 0), "instantiate graph");
        // Graph replay must refresh all outputs, including any stale error markers.
        check(cudaGraphLaunch(captured.exec, stream), "launch graph");
        check(cudaMemsetAsync(head.logits(), 0xff, n*vocabulary*sizeof(float), stream), "poison scores");
        check(cudaGraphLaunch(captured.exec, stream), "replay graph");
        copy_to_host(picks, head.choices(), n, stream);
        copy_to_host(scores.data(), head.logits(), n*vocabulary, stream);
        require(std::equal(saved.begin(), saved.end(), scores.begin()), "changed scores at a wider batch");
        saved.assign(scores.begin(), scores.begin()+n*vocabulary);
        for (int row = 0; row < n; ++row) {
            const Choice expected = scan(&scores[row*vocabulary]);
            require(expected.token >= 0 && picks[row].token == expected.token && picks[row].gap == expected.gap,
                    "projected token or confidence gap mismatch");
        }
        std::printf("graph rows=%d, first token=%d, gap=%d, CPU scans and shared rows passed\n", n, picks[0].token, picks[0].gap);
    }

    // Full real MTP shape on row zero. For additional rows check every
    // 1024th token, the last score and the winning token.
    unsigned verified = 0;
    for (int row = 0; row < rows; ++row) {
        Oracle<hidden_width> reference(&states[row*hidden_width]);
        const auto compare = [&](int id) {
            const auto expected = reference.dot(w, id), got = scores[row*vocabulary+id];
            if (got != expected) {
                std::fprintf(stderr, "row %d token %d: got %.9g, expected %.9g\n", row, id, got, expected);
                throw std::runtime_error("raw Q8_0 oracle mismatch");
            }
            ++verified;
        };
        for (int i = 0; i < vocabulary; i += row ? 1024 : 1) compare(i);
        if (row) { compare(vocabulary-1); compare(picks[row].token); }
    }
    std::printf("raw Q8_0 CPU oracle passed: %u scores including all %d in row one\n", verified, vocabulary);

    states[hidden_width + 100] = NAN;
    states[2*hidden_width + 10] = infinity;
    upload(input.p, states.data(), states.size(), stream);
    head.project(input.p, 4, stream);
    copy_to_host(picks, head.choices(), 4, stream);
    require(picks[0].token >= 0 && picks[1].token < 0 && picks[2].token < 0 && picks[3].token >= 0,
            "nonfinite hidden states should reject exactly the affected rows");
    for (int bad : {0,17}) {
        bool caught = false;
        try { head.project(input.p, bad, stream); } catch (const std::runtime_error &) { caught = true; }
        require(caught, "invalid projection size accepted");
    }
    std::printf("PASSED: 0 checks failed\n");
}
} // namespace

int main(int argc, char **argv) try {
    require(argc == 2 || argc == 3, "usage: check.exe MTP_GGUF [device]");
    int device = 0;
    if (argc == 3) {
        size_t n = 0;
        device = std::stoi(argv[2], &n);
        require(n == std::strlen(argv[2]) && device >= 0, "bad CUDA device");
    }
    run(argv[1], device);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAILED: %s\n", e.what());
    return 1;
}
