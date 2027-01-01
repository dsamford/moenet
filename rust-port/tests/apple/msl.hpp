// Enough of the Metal shading language to run our .metal files as C++ on
// Linux. For tests only. It checks arithmetic, logic, barriers and memory
// bounds, never Apple's compiler, its math library, memory order or speed.
// apple.cpp rewrites the kernels' heads and threadgroup variables.
#pragma once
#include <type_traits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <source_location>

namespace emulated {
typedef std::source_location Site;
constexpr size_t SAID = 64;
// What the lanes of this lane's SIMD group passed at the same place.
const unsigned char *gather(const void *value, size_t bytes, Site site);
void barrier(Site site);
uint32_t lane();
void *shared(uint32_t id, size_t bytes);
[[noreturn]] void stop(const char *why);
struct Place { uint32_t x, y, z; };
struct Call {
    void *buffer[31];
    Place lane, group, threads, groups;
};
}
#ifndef MN_RUNTIME  // apple.cpp needs only the part above

namespace msl {
typedef uint32_t uint;
typedef uint16_t ushort;
typedef uint8_t uchar;
typedef uint64_t ulong;
typedef _Float16 half;
typedef __bf16 bfloat;

template <class T, int N> struct vec;
template <class T> struct vec<T, 2> { T x, y; };
template <class T> struct vec<T, 3> { T x, y, z; };
template <class T> struct vec<T, 4> { T x, y, z, w; };
template <class T, int N> struct Vec : vec<T, N> {
    Vec() { std::memset((void *) this, 0x7f, sizeof *this); }
    Vec(T v) { for (int i = 0; i < N; ++i) (*this)[i] = v; }
    template <class... A> requires(sizeof...(A) == N && N > 1) Vec(A... a) {
        T v[] = {T(a)...};
        std::memcpy((void *) this, v, sizeof v);
    }
    template <class U> explicit Vec(const Vec<U, N> &o) { for (int i = 0; i < N; ++i) (*this)[i] = T(o[i]); }
    Vec(emulated::Place p) requires(N == 3) { this->x = p.x; this->y = p.y; this->z = p.z; }
    T &operator[](uint i) { check(i); return reinterpret_cast<T *>(this)[i]; }
    T operator[](uint i) const { check(i); return reinterpret_cast<const T *>(this)[i]; }
    static void check(uint i) { if (i >= N) emulated::stop("a vector element that does not exist"); }
#define MN_OP(op) \
    friend Vec operator op(Vec a, const Vec &b) { for (int i = 0; i < N; ++i) a[i] = T(a[i] op b[i]); return a; } \
    Vec &operator op##=(const Vec &b) { return *this = *this op b; }
    MN_OP(+) MN_OP(-) MN_OP(*) MN_OP(/)
#undef MN_OP
#define MN_OP(op) \
    friend Vec operator op(Vec a, const Vec &b) requires(!std::is_floating_point_v<T>) { for (int i = 0; i < N; ++i) a[i] = T(a[i] op b[i]); return a; }
    MN_OP(>>) MN_OP(<<) MN_OP(&) MN_OP(|) MN_OP(^)
#undef MN_OP
};
typedef Vec<float, 2> float2; typedef Vec<float, 3> float3; typedef Vec<float, 4> float4;
typedef Vec<half, 2> half2; typedef Vec<half, 4> half4;
typedef Vec<int, 2> int2; typedef Vec<int, 3> int3; typedef Vec<int, 4> int4;
typedef Vec<uint, 2> uint2; typedef Vec<uint, 3> uint3; typedef Vec<uint, 4> uint4;
typedef Vec<ushort, 2> ushort2; typedef Vec<ushort, 4> ushort4;
typedef Vec<short, 2> short2; typedef Vec<short, 4> short4;
typedef Vec<int8_t, 2> char2; typedef Vec<int8_t, 4> char4;
typedef Vec<uchar, 2> uchar2; typedef Vec<uchar, 4> uchar4;
typedef char4 packed_char4; typedef uchar4 packed_uchar4; typedef float4 packed_float4;

template <class T, class U> inline T as_type(U u) {
    static_assert(sizeof(T) == sizeof(U), "as_type needs equal sizes");
    T t;
    std::memcpy((void *) &t, (const void *) &u, sizeof t);
    return t;
}
template <class T, int N> inline T dot(Vec<T, N> a, Vec<T, N> b) {
    T s = 0;
    for (int i = 0; i < N; ++i) s += a[i] * b[i];
    return s;
}

using std::ceil; using std::fabs; using std::floor; using std::fma; using std::isfinite; using std::isinf; using std::isnan; using std::rint;
inline float fmax(float a, float b) { return std::fmax(a, b); }
inline float fmin(float a, float b) { return std::fmin(a, b); }
inline float abs(float a) { return std::fabs(a); }
inline uint abs(int a) { return a < 0 ? 0u - uint(a) : uint(a); }
template <class T> inline T min(T a, T b) { return b < a ? b : a; }
template <class T> inline T max(T a, T b) { return a < b ? b : a; }
inline float clamp(float x, float a, float b) { return std::fmin(std::fmax(x, a), b); }
template <class T> inline T clamp(T x, T a, T b) { return min(max(x, a), b); }
template <class T> inline T select(T a, T b, bool c) { return c ? b : a; }
template <int N> inline Vec<float, N> fma(Vec<float, N> a, Vec<float, N> b, Vec<float, N> c) {
    for (int i = 0; i < N; ++i) a[i] = std::fma(a[i], b[i], c[i]);
    return a;
}
inline uint popcount(uint x) { return uint(__builtin_popcount(x)); }
inline uint clz(uint x) { return x ? uint(__builtin_clz(x)) : 32; }
inline uint ctz(uint x) { return x ? uint(__builtin_ctz(x)) : 32; }
inline uint mulhi(uint a, uint b) { return uint(ulong(a) * b >> 32); }
inline uint extract_bits(uint x, uint at, uint n) { return n ? x >> at & (~0u >> (32 - n)) : 0; }
#define MN_MATH \
    inline float exp(float x) { return std::exp(x); } \
    inline float exp2(float x) { return std::exp2(x); } \
    inline float log(float x) { return std::log(x); } \
    inline float log2(float x) { return std::log2(x); } \
    inline float tanh(float x) { return std::tanh(x); } \
    inline float sqrt(float x) { return std::sqrt(x); } \
    inline float rsqrt(float x) { return 1.0f / std::sqrt(x); }
namespace precise { MN_MATH }
namespace fast { MN_MATH }
MN_MATH
#undef MN_MATH

enum class mem_flags { mem_none = 0, mem_device = 1, mem_threadgroup = 2 };
inline mem_flags operator|(mem_flags a, mem_flags b) { return mem_flags(int(a) | int(b)); }
#define MN_SITE emulated::Site s = emulated::Site::current()
inline void threadgroup_barrier(mem_flags, MN_SITE) { emulated::barrier(s); }
inline void simdgroup_barrier(mem_flags, MN_SITE) { const char none = 0; emulated::gather(&none, 1, s); }

// ---- SIMD groups
template <class T> inline T said(const unsigned char *all, uint lane) {
    if (lane >= 32) emulated::stop("a SIMD lane that does not exist");
    T t;
    std::memcpy((void *) &t, all + lane * emulated::SAID, sizeof t);
    return t;
}
template <class T> inline T simd_shuffle(T x, ushort from, MN_SITE) { return said<T>(emulated::gather(&x, sizeof x, s), from); }
template <class T> inline T simd_shuffle_xor(T x, ushort mask, MN_SITE) { return simd_shuffle(x, ushort((emulated::lane() % 32) ^ mask), s); }
template <class T> inline T simd_broadcast(T x, ushort from, MN_SITE) { return simd_shuffle(x, from, s); }
template <class T> inline T simd_broadcast_first(T x, MN_SITE) { return simd_shuffle(x, 0, s); }
#define MN_REDUCE(name, type, op) \
    template <class T> inline type name(T x, MN_SITE) { \
        const auto *all = emulated::gather(&x, sizeof x, s); \
        T r = said<T>(all, 0); \
        for (uint i = 1; i < 32; ++i) { const T y = said<T>(all, i); r = T(op); } \
        return r; \
    }
MN_REDUCE(simd_sum, T, r + y)
MN_REDUCE(simd_max, T, max(r, y))
MN_REDUCE(simd_min, T, min(r, y))
MN_REDUCE(simd_or, T, r | y)
MN_REDUCE(simd_and, T, r & y)
MN_REDUCE(simd_any, bool, r || y)
MN_REDUCE(simd_all, bool, r && y)
#undef MN_REDUCE
template <class T> inline T simd_prefix_exclusive_sum(T x, MN_SITE) {
    const auto *all = emulated::gather(&x, sizeof x, s);
    T r = 0;
    for (uint i = 0; i < emulated::lane() % 32; ++i) r += said<T>(all, i);
    return r;
}
template <class T> inline T simd_prefix_inclusive_sum(T x, MN_SITE) { return simd_prefix_exclusive_sum(x, s) + x; }
inline bool first_lane(emulated::Site s) { const char none = 0; emulated::gather(&none, 1, s); return emulated::lane() % 32 == 0; }
}

#ifdef MN_SPACES
#define device __attribute__((address_space(1)))
#define constant const __attribute__((address_space(2)))
#define threadgroup __attribute__((address_space(3)))
#else
#define device
#define constant const
#define threadgroup
#endif
#define thread

namespace msl {
enum memory_order { memory_order_relaxed };
// Enums, as clang allows no variables of a class in an address space.
enum atomic_uint : uint {};
enum atomic_int : int {};
template <class A> using Atomic = std::enable_if_t<std::is_enum_v<A>, std::underlying_type_t<A>>;
#define MN_ATOMIC(space) \
    template <class A, class T = Atomic<A>> inline T atomic_load_explicit(const space A *a, memory_order) { return __atomic_load_n((const T *) a, 0); } \
    template <class A, class U, class T = Atomic<A>> inline void atomic_store_explicit(space A *a, U v, memory_order) { __atomic_store_n((T *) a, T(v), 0); } \
    template <class A, class U, class T = Atomic<A>> inline T atomic_fetch_add_explicit(space A *a, U v, memory_order) { return __atomic_fetch_add((T *) a, T(v), 0); } \
    template <class A, class U, class T = Atomic<A>> inline T atomic_fetch_or_explicit(space A *a, U v, memory_order) { return __atomic_fetch_or((T *) a, T(v), 0); }
MN_ATOMIC(device)
#ifdef MN_SPACES
MN_ATOMIC(threadgroup)
#endif
#undef MN_ATOMIC

// ---- SIMD-group matrices. The first lane holds all of it.
template <class T, int C, int R> struct simdgroup_matrix {
    T v[R][C];
    simdgroup_matrix() { std::memset(v, 0x7f, sizeof v); }
    explicit simdgroup_matrix(T d) { for (int r = 0; r < R; ++r) for (int c = 0; c < C; ++c) v[r][c] = r == c ? d : T(0); }
};
typedef simdgroup_matrix<float, 8, 8> simdgroup_float8x8;
typedef simdgroup_matrix<half, 8, 8> simdgroup_half8x8;
template <class M, class P> inline void simdgroup_load(M &m, P p, ulong row, MN_SITE) {
    if (first_lane(s)) for (int r = 0; r < 8; ++r) for (int c = 0; c < 8; ++c) m.v[r][c] = p[r * row + c];
}
template <class M, class P> inline void simdgroup_store(const M &m, P p, ulong row, MN_SITE) {
    if (first_lane(s)) for (int r = 0; r < 8; ++r) for (int c = 0; c < 8; ++c) p[r * row + c] = m.v[r][c];
}
template <class M> inline void simdgroup_multiply_accumulate(M &d, const M &a, const M &b, const M &c) {
    if (emulated::lane() % 32) return;
    M t = c;
    for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) for (int k = 0; k < 8; ++k) t.v[i][j] = std::fma(a.v[i][k], b.v[k][j], t.v[i][j]);
    d = t;
}
template <class M> inline void simdgroup_multiply(M &d, const M &a, const M &b) { simdgroup_multiply_accumulate(d, a, b, M(0)); }

// ---- tensor operations
template <class T, int N> struct array { T v[N]; T operator[](uint i) const { return v[i]; } };
template <class T, int N> struct dextents { T v[N]; template <class... A> dextents(A... a) : v{T(a)...} {} };
struct tensor_inline {};
struct execution_simdgroup {};
template <class E, class X, class D> struct tensor {
    static_assert(!__is_same(E, char), "Apple's header has no char tensors, only int8_t");
    E *p;
    X size;
    array<int, 2> stride;
    tensor(E *q, X x, array<int, 2> s) : p(q), size(x), stride(s) {}
    E &at(int column, int row) const {
        if (column < 0 || row < 0 || column >= size.v[0] || row >= size.v[1]) emulated::stop("outside a tensor");
        return p[(long) row * stride[1] + (long) column * stride[0]];
    }
};
}
namespace mpp::tensor_ops {
struct matmul2d_descriptor {
    int m, n, k;
    bool ta, tb, relaxed;
    constexpr matmul2d_descriptor(int m_, int n_, int k_ = 0, bool ta_ = false, bool tb_ = false, bool r = false) : m(m_), n(n_), k(k_), ta(ta_), tb(tb_), relaxed(r) {}
};
// Every lane may have more slots than elements: 32 as measured on an M5.
// The first ones are invalid then, and using one ends the test.
template <class T, int M, int N> struct result {
    static constexpr uint32_t share = M * N / 32;
    T v[128];
    static uint32_t get_capacity() { return share > 32 ? share : 32; }
    static bool is_valid_element(uint32_t i) { return i < get_capacity() && i >= get_capacity() - share; }
    static uint32_t valid(uint32_t i) { if (!is_valid_element(i)) emulated::stop("an invalid element of a cooperative tensor was used"); return i; }
    msl::array<int, 2> get_multidimensional_index(uint32_t i) const {
        const int e = int((valid(i) - (get_capacity() - share)) * 32 + emulated::lane() % 32);
        return {{e % N, e / N}};
    }
    T operator[](uint32_t i) const { return v[valid(i)]; }
    T &operator[](uint32_t i) { return v[valid(i)]; }
};
template <matmul2d_descriptor D, class S> struct matmul2d {
    static_assert(D.tb && !D.ta && D.k > 0, "only the form used here");
    static_assert(D.m % 8 == 0 && D.n % 16 == 0 && D.k % 16 == 0, "as in Apple's header");
    template <class A, class B, class T> result<T, D.m, D.n> get_destination_cooperative_tensor() const { return {}; }
    template <class A, class B> static int cell(A &a, B &b, int row, int column) {
        int s = 0;
        for (int k = 0; k < D.k; ++k) s += int(a.at(k, row)) * int(b.at(k, column));
        return s;
    }
    template <class A, class B, class T> void run(A &a, B &b, result<T, D.m, D.n> &c, MN_SITE) const {
        msl::first_lane(s);
        for (uint32_t i = 0; i < c.get_capacity(); ++i) {
            if (!c.is_valid_element(i)) continue;
            const auto at = c.get_multidimensional_index(i);
            c.v[i] += cell(a, b, at[1], at[0]);  // finds a result that was not cleared
        }
    }
    template <class A, class B, class E, class X, class I> void run(A &a, B &b, msl::tensor<E, X, I> &c, MN_SITE) const {
        msl::first_lane(s);
        for (int e = int(emulated::lane() % 32); e < D.m * D.n; e += 32) c.at(e % D.n, e / D.n) = E(cell(a, b, e / D.n, e % D.n));
    }
};
}
#undef MN_SITE
namespace metal = msl;
using namespace msl;
#endif
