// Test only (-DMSY_STAND_IN, see check-stand-in.sh): runs the matrix kernels on a CPU device before they ever run on a card.
// The ESIMD operations that matrix.hpp uses are plain C++ here, and every buffer lies between two unreadable pages, so an
// access outside of it ends the program. On a card the same access resets the engine.
// Not covered: the compiler's ESIMD code, the matrix unit itself, and accesses that stay inside another valid buffer.
// SPDX-License-Identifier: MIT
#pragma once
#include <sycl/sycl.hpp>

#include <map>
#include <mutex>
#include <sys/mman.h>
#include <utility>

#undef SYCL_ESIMD_KERNEL
#undef SYCL_ESIMD_FUNCTION
#undef ESIMD_INLINE
#define SYCL_ESIMD_KERNEL
#define SYCL_ESIMD_FUNCTION
#define ESIMD_INLINE inline
namespace esimd_stand_in {
template <unsigned A> struct overaligned_tag {};
template <class T, int N> struct simd {
    T v[N];
    simd() = default;
    template <class S, class = std::enable_if_t<std::is_arithmetic_v<S>>> simd(S s) { for (int i = 0; i < N; ++i) v[i] = (T) s; }
    void copy_from(const T *p) { for (int i = 0; i < N; ++i) v[i] = p[i]; }
    template <unsigned A> void copy_from(const T *p, overaligned_tag<A>) {
        if ((size_t) p % A) *(volatile int *) 8 = 1;  // the card would read somewhere else
        copy_from(p);
    }
    void copy_to(T *p) const { for (int i = 0; i < N; ++i) p[i] = v[i]; }
    T &operator[](int i) { return v[i]; }
    template <int M> struct view {
        T *p;
        operator simd<T, M>() const { simd<T, M> r; r.copy_from(p); return r; }
        view &operator=(const simd<T, M> &s) { s.copy_to(p); return *this; }
    };
    template <int M, int> view<M> select(int at) { return {v + at}; }
    template <class U> simd<U, N * sizeof(T) / sizeof(U)> bit_cast_view() const { return sycl::bit_cast<simd<U, N * sizeof(T) / sizeof(U)>>(*this); }
    void merge(const simd &o, const simd<uint16_t, N> &m) { for (int i = 0; i < N; ++i) if (m.v[i]) v[i] = o.v[i]; }
#define OP(o) friend simd operator o(const simd &a, const simd &b) { simd r; for (int i = 0; i < N; ++i) r.v[i] = (T) (a.v[i] o b.v[i]); return r; }
    OP(+) OP(-) OP(*) OP(&) OP(|) OP(^) OP(<<) OP(>>)
#undef OP
    friend simd<uint16_t, N> operator<(const simd &a, const simd &b) { simd<uint16_t, N> r; for (int i = 0; i < N; ++i) r.v[i] = a.v[i] < b.v[i]; return r; }
    simd operator~() const { simd r; for (int i = 0; i < N; ++i) r.v[i] = ~v[i]; return r; }
};
template <class U, class T, int N> simd<U, N> convert(const simd<T, N> &a) { simd<U, N> r; for (int i = 0; i < N; ++i) r.v[i] = (U) a.v[i]; return r; }
template <class T, int N> simd<T, N> fma(const simd<T, N> &a, const simd<T, N> &b, const simd<T, N> &c) { simd<T, N> r; for (int i = 0; i < N; ++i) r.v[i] = sycl::fma(a.v[i], b.v[i], c.v[i]); return r; }
namespace xmx {
template <int D, int RC, class R, class T1, class T2, int A, int C> simd<R, A / 32 * RC> dpas(const simd<T1, A> &w, const simd<T2, C> &a) {
    constexpr int N = A / 32; static_assert(D == 8 && C == RC * 32);
    simd<R, N * RC> out;
    for (int r = 0; r < RC; ++r) for (int n = 0; n < N; ++n) {
        int s = 0;
        for (int d = 0; d < 8; ++d) for (int k = 0; k < 4; ++k) s += w.v[(d * N + n) * 4 + k] * a.v[r * 32 + d * 4 + k];
        out.v[r * N + n] = s;
    }
    return out;
}
}  // namespace xmx
}  // namespace esimd_stand_in

namespace esimd_stand_in {
inline std::map<void *, std::pair<void *, size_t>> &guarded() { static std::map<void *, std::pair<void *, size_t>> m; return m; }
inline std::mutex &guard_lock() { static std::mutex m; return m; }
// The buffer ends at the unreadable page behind it, up to `align`.
inline void *guard_get(size_t size, size_t align) {
    const size_t P = 4096, body = (size + align - 1) / align * align, pages = (body + P - 1) / P * P, whole = pages + 2 * P;
    char *p = (char *) mmap(nullptr, whole, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED || mprotect(p + P, pages, PROT_READ | PROT_WRITE)) return nullptr;
    void *at = p + P + pages - body;
    std::lock_guard<std::mutex> l(guard_lock()); guarded()[at] = {p, whole}; return at;
}
inline void guard_free(void *at) { std::lock_guard<std::mutex> l(guard_lock()); auto i = guarded().find(at); munmap(i->second.first, i->second.second); guarded().erase(i); }
}  // namespace esimd_stand_in
