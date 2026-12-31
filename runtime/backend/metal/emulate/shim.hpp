// Just enough of the Metal shading language to compile the shaders as C++ (clang). For tests only: it checks the arithmetic
// and the logic, not Metal's compiler, its math library or memory ordering. SPDX-License-Identifier: MIT
//
// With MNB_SPACES the address spaces are real, so that a pointer with the wrong one is an error (-fsyntax-only).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#define MNB_EMULATE 1
#define MNB_FEWEST_ROWS 8

namespace emu {
// Called by every thread of a group at the same places; see engine.cpp.
void barrier();
float simd_reduce(float v, bool largest);
}  // namespace emu

namespace msl {

typedef uint32_t uint;
typedef uint16_t ushort;
typedef uint8_t uchar;
typedef uint64_t ulong;

struct uint2 { uint x, y; };
struct ulong2 { ulong x, y; ulong2(ulong a, ulong b) : x(a), y(b) {} };
struct char4 { int8_t v[4]; };
struct float4 {
    float v[4];
    explicit float4(char4 c) { for (int i = 0; i < 4; ++i) v[i] = c.v[i]; }
    float operator[](uint i) const { return v[i]; }
};
inline float dot(float4 a, float4 b) {
    float s = 0;
    for (int i = 0; i < 4; ++i) s += a.v[i] * b.v[i];
    return s;
}
template <class T, class U> inline T as_type(U u) {
    static_assert(sizeof(T) == sizeof(U), "sizes");
    T t;
    std::memcpy(&t, &u, sizeof t);
    return t;
}

using std::fabs;
using std::fma;
using std::rint;
using std::sqrt;
inline float fmax(float a, float b) { return std::fmax(a, b); }
inline uint min(uint a, uint b) { return a < b ? a : b; }
inline float clamp(float x, float a, float b) { return std::fmin(std::fmax(x, a), b); }
namespace precise {
inline float exp(float x) { return std::exp(x); }
inline float log(float x) { return std::log(x); }
inline float tanh(float x) { return std::tanh(x); }
}  // namespace precise

enum class mem_flags { mem_none, mem_device, mem_threadgroup };
enum memory_order { memory_order_relaxed };
inline void threadgroup_barrier(mem_flags) { emu::barrier(); }
inline void simdgroup_barrier(mem_flags) { emu::barrier(); }
inline float simd_sum(float v) { return emu::simd_reduce(v, false); }
inline float simd_max(float v) { return emu::simd_reduce(v, true); }

#ifdef MNB_SPACES
#define device __attribute__((address_space(1)))
#define constant const __attribute__((address_space(2)))
#define threadgroup __attribute__((address_space(3)))
#define GROUP_ARRAY(type, name, size) static threadgroup type name[size]
#else
#define device
#define constant const
#define threadgroup
#define GROUP_ARRAY(type, name, size) static thread_local type name[size]
#endif
#define kernel

enum atomic_uint : uint {};
inline void atomic_store_explicit(threadgroup atomic_uint *a, uint v, memory_order) { *a = (atomic_uint) v; }
inline uint atomic_load_explicit(const threadgroup atomic_uint *a, memory_order) { return *a; }
inline uint atomic_fetch_add_explicit(threadgroup atomic_uint *a, uint v, memory_order) { const uint old = *a; *a = (atomic_uint) (old + v); return old; }

// Every thread keeps the whole matrix: all of them execute the same operations.
struct simdgroup_float8x8 {
    float v[8][8];
    simdgroup_float8x8() { for (auto &r : v) for (float &x : r) x = std::numeric_limits<float>::quiet_NaN(); }
};
inline void simdgroup_load(simdgroup_float8x8 &m, const threadgroup float *p, ulong row = 8, ulong2 at = ulong2(0, 0), bool transpose = false) {
    p += at.y * row + at.x;
    for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) (transpose ? m.v[j][i] : m.v[i][j]) = p[i * row + j];
}
inline void simdgroup_store(simdgroup_float8x8 m, threadgroup float *p, ulong row = 8) {
    for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) p[i * row + j] = m.v[i][j];
}
inline void simdgroup_multiply_accumulate(simdgroup_float8x8 &r, simdgroup_float8x8 a, simdgroup_float8x8 b, simdgroup_float8x8 c) {
    for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) {
        float s = c.v[i][j];
        for (int k = 0; k < 8; ++k) s += a.v[i][k] * b.v[k][j];
        r.v[i][j] = s;
    }
}
inline void simdgroup_multiply(simdgroup_float8x8 &r, simdgroup_float8x8 a, simdgroup_float8x8 b) {
    simdgroup_float8x8 zero;
    for (auto &q : zero.v) for (float &x : q) x = 0;
    simdgroup_multiply_accumulate(r, a, b, zero);
}

// ---- tensor operations ----

template <class T, int N> struct array { T v[N]; T operator[](uint i) const { return v[i]; } };
template <class T, int N> struct dextents { T v[N]; dextents(T a, T b) : v{a, b} {} };
struct tensor_inline {};
struct execution_simdgroup {};
template <class P, class X, class D> struct tensor;
template <class X> struct tensor<device int8_t, X, tensor_inline> {  // no `char`, as in Apple's header
    device int8_t *p;
    X size;
    array<int, 2> stride;
    tensor(device int8_t *q, X x, array<int, 2> s) : p(q), size(x), stride(s) {}
    int at(int column, int row) const { return p[(size_t) row * stride[1] + (size_t) column * stride[0]]; }
};
extern thread_local uint tensor_lane;  // the running thread's number in its simdgroup
extern uint tensor_slots;               // least capacity of a cooperative tensor per thread: 32 as on an M5, or another for tests
[[noreturn]] void invalid_element();

}  // namespace msl

namespace mpp::tensor_ops {
struct matmul2d_descriptor {
    int m, n, k;
    bool ta, tb, relaxed;
    constexpr matmul2d_descriptor(int m_, int n_, int k_ = 0, bool ta_ = false, bool tb_ = false, bool r = false) : m(m_), n(n_), k(k_), ta(ta_), tb(tb_), relaxed(r) {}
};
// Row-major elements, dealt to the threads in turn. The real distribution is up to the system. A thread may have more slots
// than elements: then the first ones are invalid, and any use of them ends the test.
template <class T, int M, int N> struct result {
    static constexpr uint32_t share = M * N / 32;
    T v[128];
    static uint32_t get_capacity() { return msl::tensor_slots > share ? msl::tensor_slots : share; }
    static bool is_valid_element(uint32_t i) { return i < get_capacity() && i >= get_capacity() - share; }
    static uint32_t valid(uint32_t i) { if (!is_valid_element(i)) msl::invalid_element(); return i; }
    msl::array<int, 2> get_multidimensional_index(uint32_t i) const {
        const int e = (int) ((valid(i) - (get_capacity() - share)) * 32 + msl::tensor_lane);
        return {{e % N, e / N}};
    }
    T operator[](uint32_t i) const { return v[valid(i)]; }
    T &operator[](uint32_t i) { return v[valid(i)]; }
};
template <matmul2d_descriptor D, class S> struct matmul2d {  // C++20
    static_assert(D.tb && !D.ta && D.k > 0, "only the form used here");
    static_assert(D.m % 8 == 0 && D.n % 16 == 0 && D.k % 16 == 0, "as in Apple's header");
    template <class A, class B, class T> result<T, D.m, D.n> get_destination_cooperative_tensor() const { return {}; }
    template <class A, class B, class C> void run(A &a, B &b, C &c) const {
        for (uint32_t i = 0; i < c.get_capacity(); ++i) {
            if (!c.is_valid_element(i)) continue;
            const auto at = c.get_multidimensional_index(i);
            int s = 0;
            for (int k = 0; k < D.k; ++k) s += a.at(k, at[1]) * b.at(k, at[0]);
            c.v[i] += s;  // on purpose: finds a result that was not cleared before
        }
    }
};
}  // namespace mpp::tensor_ops
