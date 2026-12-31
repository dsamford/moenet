// Test adapter only. Both projections, packing, and selection come directly
// from the current fork. Neither graph replay nor I/O is in the timed loop.
// Windows: see draft-reference.ps1. Linux: nvcc -std=c++17 -O3 -arch=sm_120a
//   --prec-div=true --prec-sqrt=true --ftz=false draft-reference.cu -lcrypto
// All files are headerless little-endian arrays, concatenated in this order:
// input:  i32 token[R], f32 carry[R][3072], f32 normalized_head[R][3072]
// output: f32 pair[R][6144], f32 hidden[R][3072], f32 logits[R][262144],
//         i32 choice[R][2] (token then gap). EXPECTED has the same layout.
#include "../../../runtime/backend/cuda/draft/input.cuh"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <vector>
#ifdef _WIN32
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#else
#include <openssl/sha.h>
#endif

namespace {
using namespace mnc::draft;
using detail::check;
using detail::Device;
static_assert(sizeof(float) == 4 && sizeof(int) == 4 && sizeof(Choice) == 8);

void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

int number(const char *s, int lo, int hi) {
    require(*s != 0, "empty numeric argument");
    int n = 0;
    for (; *s; ++s) {
        require(*s >= '0' && *s <= '9', "expected decimal argument");
        n = 10 * n + (*s - '0');
        require(n <= hi, "argument too large");
    }
    require(n >= lo, "argument too small");
    return n;
}

// Pin the full public Nano MXFP4 MTP file before CUDA initialization. Use a
// read-only, stable local checkpoint for the lifetime of both mappings.
std::unique_ptr<mnb::Gguf> checkpoint(const char *path) {
    constexpr size_t bytes = 3530462432ull;
    constexpr unsigned char pin[] = {
        0x36,0xce,0x09,0x3d,0x08,0x8d,0xd2,0x28,0x95,0xb6,0x33,0x23,0x1b,0x15,0xa1,0x26,
        0xde,0x62,0x1e,0xbe,0x18,0xb4,0xb9,0xd6,0x8d,0x5d,0x22,0x27,0x34,0xb5,0x1b,0x19,
    };
    unsigned char digest[32];
#ifdef _WIN32
    using File = std::unique_ptr<void, decltype(&CloseHandle)>;
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    require(h != INVALID_HANDLE_VALUE, "cannot open Nano MTP GGUF");
    File file(h, CloseHandle);
    LARGE_INTEGER n{};
    require(GetFileSizeEx(h, &n) && n.QuadPart == bytes, "wrong Nano MTP size");
    File map(CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr), CloseHandle);
    require(map != nullptr, "cannot map Nano MTP GGUF");
    std::unique_ptr<void, decltype(&UnmapViewOfFile)> view(
        MapViewOfFile(map.get(), FILE_MAP_READ, 0, 0, bytes), UnmapViewOfFile);
    require(view && BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0,
        static_cast<PUCHAR>(view.get()), ULONG(bytes), digest, sizeof(digest)) >= 0, "SHA-256 failed");
#else
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    struct stat st{};
    const bool valid = fd >= 0 && !fstat(fd, &st) && st.st_size == bytes;
    void *view = valid ? mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    if (fd >= 0) close(fd);
    require(view != MAP_FAILED, "cannot map Nano MTP GGUF or wrong size");
    const bool hashed = SHA256(static_cast<const unsigned char *>(view), bytes, digest) != nullptr;
    munmap(view, bytes);
    require(hashed, "SHA-256 failed");
#endif
    require(!std::memcmp(pin, digest, sizeof(pin)), "wrong Nano MTP SHA-256");
    return std::make_unique<mnb::Gguf>(path);
}

struct Stream {
    cudaStream_t handle{};
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), "stream"); }
    ~Stream() { cudaStreamDestroy(handle); }
};
struct Event {
    cudaEvent_t handle{};
    Event() { check(cudaEventCreate(&handle), "event"); }
    ~Event() { cudaEventDestroy(handle); }
};

template<class F>
void measure(const char *name, int repeats, cudaStream_t stream, F run) {
    Event first, last;
    for (int i = 0; i < 8; ++i) run();
    check(cudaStreamSynchronize(stream), "warm-up");
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    check(cudaEventRecord(first.handle, stream), "start");
    for (int i = 0; i < repeats; ++i) run();
    check(cudaEventRecord(last.handle, stream), "stop");
    check(cudaEventSynchronize(last.handle), "finish");
    const double wall = std::chrono::duration<double, std::micro>(clock::now() - start).count();
    float ms = 0;
    check(cudaEventElapsedTime(&ms, first.handle, last.handle), "event timing");
    std::printf("draft_reference,%s,repeats=%d,event_us=%.6f,wall_us=%.6f\n",
                name, repeats, double(ms) * 1000. / repeats, wall / repeats);
}

template<class T>
void read(std::ifstream &in, std::vector<T> &values) {
    require(bool(in.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(T))),
            "missing or truncated fixture");
}

template<class T>
void append(std::vector<uint32_t> &out, const T *gpu, size_t n) {
    const auto at = out.size();
    out.resize(at + n * sizeof(T) / 4);
    check(cudaMemcpy(out.data() + at, gpu, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
}
} // namespace

int main(int argc, char **argv) try {
    require(argc >= 5 && argc <= 8,
        "usage: draft-reference MTP_GGUF ROWS INPUT.bin NEW_OUTPUT.bin [REPEATS [GPU [EXPECTED.bin]]]");
    const int rows = number(argv[2], 1, 16);
    const int repeats = argc > 5 ? number(argv[5], 1, 100000) : 64;
    const int gpu = argc > 6 ? number(argv[6], 0, 65535) : 0;
    const size_t width = rows * hidden_width;
    const size_t words = 3 * width + rows * (vocabulary + 2);
    std::vector<int> ids(rows);
    std::vector<float> carry(width), states(width);
    std::ifstream in(argv[3], std::ios::binary);
    read(in, ids);
    read(in, carry);
    read(in, states);
    require(in.peek() == EOF, "trailing input bytes");
    for (int id : ids) require(id >= 0 && id < vocabulary, "bad token");
    for (float x : carry) require(std::isfinite(x), "bad carry");
    for (float x : states) require(std::isfinite(x), "bad head input");
    std::vector<uint32_t> expected;
    if (argc == 8) {
        std::ifstream ref(argv[7], std::ios::binary);
        expected.resize(words);
        read(ref, expected);
        require(ref.peek() == EOF, "trailing expected bytes");
    }

    const auto model = checkpoint(argv[1]);
    check(cudaSetDevice(gpu), "select CUDA device");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, gpu), "CUDA properties");
    require(prop.major >= 8, "Nano INT8 matrix requires Ampere or newer");
    std::printf("draft_reference,nano,device=%d,name=%s,sm=%d%d,rows=%d,warmups=8,graph=0\n",
                gpu, prop.name, prop.major, prop.minor, rows);
    InputProjection input(*model, rows);
    Head head(*model, rows);
    Device<int> tokens(rows);
    Device<float> hidden(width), normalized(width);
    Stream q;
    const auto stream = q.handle;
    auto upload = [&](auto *dst, const auto &v) {
        check(cudaMemcpyAsync(dst, v.data(), v.size() * sizeof(*dst),
                              cudaMemcpyHostToDevice, stream), "upload");
    };
    upload(tokens.p, ids);
    upload(hidden.p, carry);
    upload(normalized.p, states);
    measure("input", repeats, stream, [&] { input.project(tokens.p, hidden.p, rows, stream); });
    measure("head", repeats, stream, [&] { head.project(normalized.p, rows, stream); });

    std::vector<uint32_t> out;
    out.reserve(words);
    append(out, input.normalized(), 2 * width);
    append(out, input.hidden(), width);
    append(out, head.logits(), rows * vocabulary);
    append(out, head.choices(), rows);
    require(out.size() == words, "internal output size mismatch");
    for (size_t i = 0; i < words - 2 * rows; ++i)
        require((out[i] & 0x7f800000u) != 0x7f800000u, "nonfinite output");
    for (size_t i = words - 2 * rows; i < words; i += 2)
        require(out[i] < vocabulary && out[i + 1] <= 100000, "invalid decision");
    FILE *file = std::fopen(argv[4], "wbx");
    require(file != nullptr, "cannot create NEW output file");
    const size_t written = std::fwrite(out.data(), 4, words, file);
    require(std::fclose(file) == 0 && written == words, "write failed");
    if (!expected.empty()) {
        for (size_t i = 0; i < words; ++i) {
            if (out[i] == expected[i]) continue;
            std::fprintf(stderr, "first mismatch at word %zu: fork=%08x expected=%08x\n",
                         i, unsigned(out[i]), unsigned(expected[i]));
            throw std::runtime_error("draft output mismatch");
        }
        std::printf("draft_reference,bit_exact_words=%zu\n", words);
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "draft-reference: %s\n", e.what());
    return 1;
}
