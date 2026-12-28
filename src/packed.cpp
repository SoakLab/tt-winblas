// SPDX-License-Identifier: Apache-2.0
// Products of a matrix that is used many times, as Intel MKL has them: xGEMM_PACK brings op(a) or op(b) into an order of the
// library's own, and xGEMM_COMPUTE multiplies such matrices.
//
// The order here: the numbers of a row of op(a), or of a column of op(b), lie side by side, `k` of them, and then those of the next
// one. They are ordinary matrices, and the products are those of the functions without packing, just as exact.
#include <algorithm>
#include <cstdint>
#include <string>

#include "host.h"
#include "integers.h"
#include "library.h"
#include "products.h"
#include "tt_winblas.h"

namespace winblas {
namespace {

enum { ROWS = 101, COLUMNS = 102, PACKED = 151, MATRIX_A = 161, MATRIX_B = 162 };

template <typename T>
size_t size_of(bool a, bool b, Int m, Int n, Int k) {
    return (a || b) && m >= 0 && n >= 0 && k >= 0 ? std::max<size_t>(1, size_t(a ? m : n) * k) * sizeof(T) : 0;
}

// to = alpha times `lines` lines of k numbers, which lie side by side or, if `across`, `ld` numbers apart
template <typename T>
void pack(bool across, Int lines, Int k, T alpha, const T* from, Int ld, T* to) {
    constexpr Int BLOCK = 32;
    host::Work(parts(lines, BLOCK), [=](size_t part) {
        const Int first = Int(part) * BLOCK, end = std::min(lines, first + BLOCK);
        for (Int begin = 0; begin < k; begin += BLOCK) {  // so that the lines of the cache are used up before they are gone
            const Int stop = std::min(k, begin + BLOCK);
            for (Int line = first; line < end; ++line) {
                T* target = to + size_t(line) * k;
                for (Int i = begin; i < stop; ++i) {
                    const T x = across ? from[line + size_t(i) * ld] : from[i + size_t(line) * ld];
                    target[i] = alpha == T(1) ? x : static_cast<T>(alpha * x);
                }
            }
        }
    }).wait();
}

template <typename T>
void pack_for_fortran(
    const char* name, const char* identifier, const char* trans, Int m, Int n, Int k, T alpha, const T* from, Int ld, T* to) {
    constexpr Int MORE = std::is_floating_point_v<T>;  // they have an argument alpha
    const char which = up(identifier), how = up(trans);
    const bool a = which == 'A', turned = how == 'T' || how == 'C', across = a != turned;
    const Int lines = a ? m : n;
    const Int argument = !a && which != 'B'                          ? 1
                         : !turned && how != 'N'                     ? 2
                         : m < 0                                     ? 3
                         : n < 0                                     ? 4
                         : k < 0                                     ? 5
                         : ld < std::max(1, across ? lines : k)      ? 7 + MORE
                                                                     : 0;
    if (argument) {
        report(name, argument);
        return;
    }
    pack(across, lines, k, alpha, from, ld, to);
}

template <typename T>
void pack_for_c(const char* name, int layout, int identifier, int trans, Int m, Int n, Int k, T alpha, const T* from, Int ld, T* to) {
    constexpr Int MORE = std::is_floating_point_v<T>;
    const bool a = identifier == MATRIX_A, turned = trans == 112 || trans == 113;
    const bool across = (layout == ROWS) == (a == turned);  // by rows, op(a) = a has its rows side by side
    const Int lines = a ? m : n;
    const Int argument = layout != ROWS && layout != COLUMNS         ? 1
                         : !a && identifier != MATRIX_B              ? 2
                         : !turned && trans != 111                   ? 3
                         : m < 0                                     ? 4
                         : n < 0                                     ? 5
                         : k < 0                                     ? 6
                         : ld < std::max(1, across ? lines : k)      ? 8 + MORE
                                                                     : 0;
    if (argument) {
        report(name, argument);
        return;
    }
    pack(across, lines, k, alpha, from, ld, to);
}

// How xGEMM takes a matrix that can be packed: the letter for it and the distance of its lines
struct Way {
    char trans;
    Int ld;
    Way(const char* letter, bool a, const Int* distance, const Int* k) : trans(*letter), ld(*distance) {
        if (up(letter) == 'P') {
            trans = a ? 'T' : 'N', ld = std::max(1, *k);
        }
    }
};
struct WayOfC {
    int trans;
    Int ld;
    WayOfC(int layout, int how, bool a, Int distance, Int k) : trans(how), ld(distance) {
        if (how == PACKED) {
            trans = (layout == ROWS) == a ? 111 : 112, ld = std::max(1, k);
        }
    }
};

}  // namespace
}  // namespace winblas

using namespace winblas;

extern "C" {

// The functions that multiply
#define REAL(T, name)                                                                                                             \
    void name##_(                                                                                                                 \
        const char*, const char*, const Int*, const Int*, const Int*, const T*, const T*, const Int*, const T*, const Int*,       \
        const T*, T*, const Int*);                                                                                                \
    void cblas_##name(int, int, int, int, int, int, T, const T*, int, const T*, int, T, T*, int);
  REAL(float, sgemm)
  REAL(double, dgemm)
#define INTEGERS(A, B, ZERO, name)                                                                                                \
    void name##_(                                                                                                                 \
        const char*, const char*, const char*, const Int*, const Int*, const Int*, const float*, const A*, const Int*,            \
        const ZERO*, const B*, const Int*, const ZERO*, const float*, int32_t*, const Int*, const int32_t*);
  INTEGERS(int8_t, uint8_t, int8_t, gemm_s8u8s32)
  INTEGERS(int16_t, int16_t, int16_t, gemm_s16s16s32)

// In bytes
#define SIZE(name, T)                                                                              \
    size_t name(const char* identifier, const Int* m, const Int* n, const Int* k) {                \
        return size_of<T>(up(identifier) == 'A', up(identifier) == 'B', *m, *n, *k);               \
    }
SIZE(sgemm_pack_get_size_, float)
SIZE(dgemm_pack_get_size_, double)
SIZE(gemm_s8u8s32_pack_get_size_, int8_t)
SIZE(gemm_s16s16s32_pack_get_size_, int16_t)
#define SIZE_C(name, T)                                                                            \
    size_t name(int identifier, int m, int n, int k) {                                             \
        return size_of<T>(identifier == MATRIX_A, identifier == MATRIX_B, m, n, k);                \
    }
SIZE_C(cblas_sgemm_pack_get_size, float)
SIZE_C(cblas_dgemm_pack_get_size, double)
SIZE_C(cblas_gemm_s8u8s32_pack_get_size, int8_t)
SIZE_C(cblas_gemm_s16s16s32_pack_get_size, int16_t)

#define PACK(name, T)                                                                                                            \
    void name(                                                                                                                   \
        const char* identifier, const char* trans, const Int* m, const Int* n, const Int* k, const T* alpha, const T* src,       \
        const Int* ld, T* dest) {                                                                                                \
        pack_for_fortran(#name, identifier, trans, *m, *n, *k, *alpha, src, *ld, dest);                                          \
    }
PACK(sgemm_pack_, float)
PACK(dgemm_pack_, double)
#define PACK_C(name, T)                                                                                                          \
    void name(int layout, int identifier, int trans, int m, int n, int k, T alpha, const T* src, int ld, T* dest) {              \
        pack_for_c(#name, layout, identifier, trans, m, n, k, alpha, src, ld, dest);                                             \
    }
PACK_C(cblas_sgemm_pack, float)
PACK_C(cblas_dgemm_pack, double)

// Whether the numbers have a sign doesn't matter here. ANY: how the interface has them
#define PACK_INTEGERS(name, T, ANY)                                                                                              \
    void name(                                                                                                                   \
        const char* identifier, const char* trans, const Int* m, const Int* n, const Int* k, const ANY* src, const Int* ld,      \
        ANY* dest) {                                                                                                             \
        pack_for_fortran<T>(#name, identifier, trans, *m, *n, *k, 1, static_cast<const T*>(src), *ld, static_cast<T*>(dest));    \
    }
PACK_INTEGERS(gemm_s8u8s32_pack_, int8_t, void)
PACK_INTEGERS(gemm_s16s16s32_pack_, int16_t, short)
#define PACK_INTEGERS_C(name, T, ANY)                                                                                            \
    void name(int layout, int identifier, int trans, int m, int n, int k, const ANY* src, int ld, ANY* dest) {                   \
        pack_for_c<T>(#name, layout, identifier, trans, m, n, k, 1, static_cast<const T*>(src), ld, static_cast<T*>(dest));      \
    }
PACK_INTEGERS_C(cblas_gemm_s8u8s32_pack, int8_t, void)
PACK_INTEGERS_C(cblas_gemm_s16s16s32_pack, int16_t, short)

#define COMPUTE(name, gemm, T)                                                                                                   \
    void name(                                                                                                                   \
        const char* transa, const char* transb, const Int* m, const Int* n, const Int* k, const T* a, const Int* lda,            \
        const T* b, const Int* ldb, const T* beta, T* c, const Int* ldc) {                                                       \
        const Way x(transa, true, lda, k), y(transb, false, ldb, k);                                                             \
        const T one = 1;                                                                                                         \
        gemm(&x.trans, &y.trans, m, n, k, &one, a, &x.ld, b, &y.ld, beta, c, ldc);                                               \
    }
COMPUTE(sgemm_compute_, sgemm_, float)
COMPUTE(dgemm_compute_, dgemm_, double)
#define COMPUTE_C(name, gemm, T)                                                                                                 \
    void name(                                                                                                                   \
        int layout, int transa, int transb, int m, int n, int k, const T* a, int lda, const T* b, int ldb, T beta, T* c,         \
        int ldc) {                                                                                                               \
        const WayOfC x(layout, transa, true, lda, k), y(layout, transb, false, ldb, k);                                          \
        gemm(layout, x.trans, y.trans, m, n, k, 1, a, x.ld, b, y.ld, beta, c, ldc);                                              \
    }
COMPUTE_C(cblas_sgemm_compute, cblas_sgemm, float)
COMPUTE_C(cblas_dgemm_compute, cblas_dgemm, double)

#define COMPUTE_INTEGERS(name, gemm, A, B, ZERO)                                                                                 \
    void name(                                                                                                                   \
        const char* transa, const char* transb, const char* offsetc, const Int* m, const Int* n, const Int* k,                   \
        const float* alpha, const A* a, const Int* lda, const ZERO* ao, const B* b, const Int* ldb, const ZERO* bo,              \
        const float* beta, int32_t* c, const Int* ldc, const int32_t* oc) {                                                      \
        const Way x(transa, true, lda, k), y(transb, false, ldb, k);                                                             \
        gemm(&x.trans, &y.trans, offsetc, m, n, k, alpha, a, &x.ld, ao, b, &y.ld, bo, beta, c, ldc, oc);                         \
    }
COMPUTE_INTEGERS(gemm_s8u8s32_compute_, gemm_s8u8s32_, int8_t, uint8_t, int8_t)
COMPUTE_INTEGERS(gemm_s16s16s32_compute_, gemm_s16s16s32_, int16_t, int16_t, int16_t)
#define COMPUTE_INTEGERS_C(name, gemm, ANY, ZERO)                                                                                \
    void name(                                                                                                                   \
        int layout, int transa, int transb, int offsetc, int m, int n, int k, float alpha, const ANY* a, int lda, ZERO ao,       \
        const ANY* b, int ldb, ZERO bo, float beta, int* c, int ldc, const int* oc) {                                            \
        const WayOfC x(layout, transa, true, lda, k), y(layout, transb, false, ldb, k);                                          \
        gemm(layout, x.trans, y.trans, offsetc, m, n, k, alpha, a, x.ld, ao, b, y.ld, bo, beta, c, ldc, oc);                     \
    }
COMPUTE_INTEGERS_C(cblas_gemm_s8u8s32_compute, cblas_gemm_s8u8s32, void, signed char)
COMPUTE_INTEGERS_C(cblas_gemm_s16s16s32_compute, cblas_gemm_s16s16s32, short, short)
}
