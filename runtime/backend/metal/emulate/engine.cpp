// The engine of engine.hpp on host threads, with the shaders compiled as C++. For tests only.
// SPDX-License-Identifier: MIT
#include "shim.hpp"

#include <cstdio>
#include <cstdlib>

namespace msl {
thread_local uint tensor_lane = 0;
// MNB_EMULATE_SLOTS changes how elements are dealt to the threads, for tests.
uint tensor_slots = std::getenv("MNB_EMULATE_SLOTS") ? std::min(128, std::max(0, std::atoi(std::getenv("MNB_EMULATE_SLOTS")))) : 32;
void invalid_element() {
    std::fprintf(stderr, "an invalid element of a cooperative tensor was used\n");
    std::abort();
}
#include "../params.h"
#include "../common.metal"
#include "../baseline.metal"
#include "../simd.metal"
#include "../tensor.metal"
}  // namespace msl

#undef device
#undef constant
#undef threadgroup
#undef kernel

#ifndef MNB_SPACES
#include "../engine.hpp"

#include <atomic>
#include <functional>
#include <map>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

// ---- threads of one group, as fibers of one system thread ----

extern "C" void mnb_switch(void **from, void *to);
#if defined(__x86_64__)
__asm__(".text\n.globl mnb_switch\nmnb_switch:\n"
        "push %rbp\npush %rbx\npush %r12\npush %r13\npush %r14\npush %r15\n"
        "mov %rsp,(%rdi)\nmov %rsi,%rsp\n"
        "pop %r15\npop %r14\npop %r13\npop %r12\npop %rbx\npop %rbp\nret\n");
#else
#error "the emulation needs x86-64"
#endif

namespace emu {

constexpr uint32_t MOST = 256;
constexpr size_t STACK = 64u << 10;

struct group_state {
    std::vector<char> stacks = std::vector<char>(MOST * STACK);
    void *own = nullptr, *at[MOST];
    bool done[MOST];
    uint32_t threads = 0, now = 0, turn[MOST], barriers[MOST];
    float slot[2][MOST], wide[2][MOST][4];
    const std::function<void(uint32_t)> *body = nullptr;
};
static thread_local group_state *g = nullptr;

void barrier() {
    if (!g) throw std::logic_error("a barrier in a kernel that is not marked for it");
    ++g->barriers[g->now];
    mnb_switch(&g->at[g->now], g->own);
}
float simd_reduce(float v, bool largest) {
    const uint32_t me = g->now, first = me / 32 * 32, last = std::min(first + 32, g->threads), t = g->turn[me]++ & 1;
    g->slot[t][me] = v;
    barrier();
    float s = g->slot[t][first];
    for (uint32_t i = first + 1; i < last; ++i) s = largest ? std::fmax(s, g->slot[t][i]) : s + g->slot[t][i];
    return s;
}
// At most 16 bytes from thread `from` of this simdgroup.
void simd_share(void *v, size_t bytes, uint32_t from) {
    const uint32_t me = g->now, t = g->turn[me]++ & 1;
    std::memcpy(g->wide[t][me], v, bytes);
    barrier();
    if (me / 32 * 32 + from >= g->threads) { std::fprintf(stderr, "a broadcast from a thread that does not exist\n"); std::abort(); }
    std::memcpy(v, g->wide[t][me / 32 * 32 + from], bytes);
}
static void enter() {
    const uint32_t me = g->now;
    (*g->body)(me);
    g->done[me] = true;
    mnb_switch(&g->at[me], g->own);
    std::abort();
}
static void run_group(uint32_t threads, const std::function<void(uint32_t)> &body) {
    static thread_local group_state state;
    g = &state;
    g->threads = threads;
    g->body = &body;
    for (uint32_t i = 0; i < threads; ++i) {
        void **top = (void **) ((uintptr_t) (g->stacks.data() + (i + 1) * STACK) & ~(uintptr_t) 63);
        *--top = nullptr;
        *--top = (void *) &enter;
        top -= 6;
        g->at[i] = top;
        g->done[i] = false;
        g->turn[i] = g->barriers[i] = 0;
    }
    for (uint32_t left = threads; left;) {
        for (uint32_t i = 0; i < threads; ++i) {
            if (g->done[i]) continue;
            g->now = i;
            msl::tensor_lane = i % 32;
            mnb_switch(&g->own, g->at[i]);
            if (g->done[i]) --left;
        }
        // All threads of a group must meet the same barriers.
        for (uint32_t i = 1; i < threads; ++i)
            if (g->barriers[i] != g->barriers[0] || g->done[i] != g->done[0]) { std::fprintf(stderr, "threads of one group met different barriers\n"); std::abort(); }
    }
    g = nullptr;
}

typedef std::function<void(const void *, const void *const *, msl::uint2, msl::uint2, uint32_t, uint32_t)> call;
struct entry { call f; size_t params; uint32_t buffers; bool fibers; };

template <class T> T *as_pointer(const void *p) {
    if ((uintptr_t) p % alignof(T)) throw std::runtime_error("misaligned buffer");
    return (T *) const_cast<void *>(p);
}
template <class F> struct signature;
template <class P, class... A> struct signature<void(const P &, A...)> {
    template <size_t... I> static entry build(void (*f)(const P &, A...), bool fibers, std::index_sequence<I...>) {
        typedef std::tuple<A...> all;
        return {[f](const void *p, const void *const *b, msl::uint2 gid, msl::uint2 group, uint32_t lid, uint32_t lane) {
                    f(*(const P *) p, as_pointer<std::remove_pointer_t<std::tuple_element_t<I, all>>>(b[I])..., gid, group, lid, lane);
                }, sizeof(P), sizeof...(I), fibers};
    }
};
template <class P, class... A> entry kernel_of(void (*f)(const P &, A...), bool fibers) {
    return signature<void(const P &, A...)>::build(f, fibers, std::make_index_sequence<sizeof...(A) - 4>());
}

const std::map<std::string, entry> &kernels() {
    using namespace msl;
#define K(name) {#name, kernel_of(&name, false)}
#define G(name) {#name, kernel_of(&name, true)}
    static const std::map<std::string, entry> all = {
        K(quantize), K(product_int_1), K(product_int_2), K(product_int_4), K(product_int_8), G(product_simd_1), G(product_simd_2), G(product_simd_4),
        G(product_simd_8), K(expert_int), G(expert_simd), K(dense_1), K(dense_2), K(dense_8), K(dense_sum), K(copy_act), G(rms), G(norm), K(residual),
        K(route_score), K(route_rank), K(route_list), K(mix_experts), K(add), K(store_half), K(scores_1_2), K(scores_4_2), K(scores_1_4), K(scores_4_4),
        K(scores_1_8), K(scores_4_8), G(select_top), K(attend_dot_4), G(attend_softmax_4), K(attend_sum_4), K(attend_dot_16), G(attend_softmax_16),
        K(attend_sum_16), K(attend_dot_32), G(attend_softmax_32), K(attend_sum_32), K(head_norm), K(recur_conv), K(recur_keep), K(recur_length),
        G(recur_update), G(product_tensor_8), G(product_tensor_16)};
    return all;
}

}  // namespace emu

namespace mmt {

struct emulated : engine {
    std::map<uintptr_t, size_t> buffers;
    ~emulated() override { for (auto &b : buffers) std::free((void *) b.first); }

    void *alloc(size_t bytes, const char *what) override {
        bytes = (bytes + 63) / 64 * 64;
        void *p = std::aligned_alloc(64, bytes);
        if (!p) throw std::runtime_error(std::string("out of memory for ") + what);
        if (bytes < 1u << 26) std::memset(p, 0xA5, bytes);  // anything that is used before it is written shows
        buffers[(uintptr_t) p] = bytes;
        return p;
    }
    void free(void *p) override { if (buffers.erase((uintptr_t) p)) std::free(p); }

    void run(const char *name, const void *params, size_t bytes, std::initializer_list<const void *> list, uint32_t x, uint32_t y, uint32_t group) override {
        const auto it = emu::kernels().find(name);
        if (it == emu::kernels().end()) throw std::runtime_error(std::string("no kernel ") + name);
        const emu::entry &k = it->second;
        if (k.params != bytes || k.buffers != list.size()) throw std::runtime_error(std::string("wrong arguments for ") + name);
        if (!x || !y || group > emu::MOST || (k.fibers && x % group)) throw std::runtime_error(std::string("wrong grid for ") + name);
        for (const void *p : list) {
            auto b = buffers.upper_bound((uintptr_t) p);
            if (b == buffers.begin() || (uintptr_t) p >= (--b)->first + b->second) throw std::runtime_error(std::string("not a buffer in ") + name);
        }
        const uint32_t groups = (x + group - 1) / group;
        const uint64_t total = (uint64_t) groups * y;
        std::atomic<uint64_t> next{0};
        auto work = [&] {
            for (uint64_t i; (i = next.fetch_add(1)) < total;) {
                const uint32_t gx = (uint32_t) (i % groups), gy = (uint32_t) (i / groups), n = std::min(group, x - gx * group);
                const std::function<void(uint32_t)> one = [&](uint32_t l) { k.f(params, list.begin(), {gx * group + l, gy}, {gx, gy}, l, l % 32); };
                if (k.fibers) emu::run_group(n, one);
                else for (uint32_t l = 0; l < n; ++l) one(l);
            }
        };
        static const int threads = std::getenv("MNB_EMULATE_THREADS") ? std::atoi(std::getenv("MNB_EMULATE_THREADS")) : 4;
        std::vector<std::thread> pool;
        for (int t = 1; t < threads && total > 1 && (uint64_t) x * y > 4096; ++t) pool.emplace_back(work);
        work();
        for (auto &t : pool) t.join();
    }
    void flush() override {}
    void wait() override {}
    void keep(awake) override {}
    // For tests: MNB_EMULATE_NO_TENSORS=ROWS[:TEXT] refuses to compile tensor operations of fewer than ROWS rows.
    bool tensors(uint32_t fewest, std::string &why) override {
        const char *refuse = std::getenv("MNB_EMULATE_NO_TENSORS");
        if (!refuse || fewest >= (uint32_t) std::atoi(refuse)) return true;
        const char *text = std::strchr(refuse, ':');
        why = "Metal could not compile the shaders: " + first_error(text ? text + 1 : "refused by the test");
        return false;
    }
};

int count() { return 1; }
facts query(int) { return {"Emulated Metal GPU (tests only)", "emulated", "", 1ull << 36, 1ull << 36, 1ull << 34, true}; }
std::unique_ptr<engine> open(int) { return std::make_unique<emulated>(); }

}  // namespace mmt
#endif
