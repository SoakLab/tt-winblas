// SPDX-License-Identifier: Apache-2.0
// All of these are done with products: a matrix is halved again and again, and what lies beside the diagonal is a product of
// general matrices. So each result is as exact as those, a matrix can be as large as the memory of the PC, and what is too
// small for the card goes to the library on the PC.
#include "blas.h"

#include <algorithm>
#include <cctype>

#include "host.h"

namespace winblas {
namespace {

char up(Char c) { return char(std::toupper(static_cast<unsigned char>(*c))); }
bool one_of(char c, Char some) {
    for (; *some; ++some) {
        if (c == *some) return true;
    }
    return false;
}

constexpr Int LEAF = 512;    // of triangular systems and products: up to this size the PC does them
constexpr Int WHOLE = 2048;  // a symmetric result of this size is computed as if it were not

// Calls each(row, column) for the numbers of one triangle of an n by n matrix, on several threads
template <typename Each>
void over_triangle(Int n, bool lower, Each each) {
    constexpr Int WIDE = 32;
    host::Work(size_t((n + WIDE - 1) / WIDE), [&](size_t block) {
        const Int begin = Int(block) * WIDE, end = std::min(n, begin + WIDE);
        // By blocks of rows too: `each` may read or write the other triangle
        for (Int top = lower ? begin : 0; top < (lower ? n : end); top += WIDE) {
            for (Int j = begin; j < end; ++j) {
                const Int first = lower ? std::max(j, top) : top, last = std::min(top + WIDE, lower ? n : j + 1);
                for (Int i = first; i < last; ++i) {
                    each(i, j);
                }
            }
        }
    }).wait();
}

// Hosts

template <typename T>
using Symm = void(Char, Char, Size, Size, const T*, const T*, Size, const T*, Size, const T*, T*, Size);
template <typename T, bool H>
Symm<T>* host_symm() {
    static Symm<T>* const function = host_of<T, Symm<T>>(H ? "hemm_" : "symm_");
    return function;
}
template <typename T, bool H>
using Syrk = void(Char, Char, Size, Size, const Factor1<T, H>*, const T*, Size, const Factor1<T, H>*, T*, Size);
template <typename T, bool H>
Syrk<T, H>* host_syrk() {
    static Syrk<T, H>* const function = host_of<T, Syrk<T, H>>(H ? "herk_" : "syrk_");
    return function;
}
template <typename T, bool H>
using Syr2k = void(Char, Char, Size, Size, const T*, const T*, Size, const T*, Size, const Factor1<T, H>*, T*, Size);
template <typename T, bool H>
Syr2k<T, H>* host_syr2k() {
    static Syr2k<T, H>* const function = host_of<T, Syr2k<T, H>>(H ? "her2k_" : "syr2k_");
    return function;
}
template <typename T>
using Trxm = void(Char, Char, Char, Char, Size, Size, const T*, const T*, Size, T*, Size);
template <typename T>
Trxm<T>* host_trmm() {
    static Trxm<T>* const function = host_of<T, Trxm<T>>("trmm_");
    return function;
}
template <typename T>
Trxm<T>* host_trsm() {
    static Trxm<T>* const function = host_of<T, Trxm<T>>("trsm_");
    return function;
}

// c = alpha a b + beta c with a symmetric (Hermitian) a, or alpha b a + beta c if it is on the right
template <typename T, bool H>
bool symm_blocks(bool left, bool lower, Int m, Int n, T alpha, const T* a, Int lda, const T* b, Int ldb, T beta, T* c, Int ldc) {
    const Int size = left ? m : n;
    constexpr char TURN = H ? 'C' : 'T';
    if (!worth<T>(m, n, size)) {
        host_symm<T, H>()(left ? "L" : "R", lower ? "L" : "U", &m, &n, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
        return false;
    }
    if (const auto full = size_t(size) * size * sizeof(T) <= size_t{2} << 30 ? room_for<T>(size, size) : nullptr) {
        T* const to = full.get();
        over_triangle(size, lower, [=](Int i, Int j) {
            const T x = i == j && H ? T(std::real(*at(a, lda, i, j))) : *at(a, lda, i, j);
            *at(to, size, i, j) = x;
            if (i != j) {
                *at(to, size, j, i) = H ? conjugate(x) : x;
            }
        });
        return left ? multiply<T>('N', 'N', m, n, m, alpha, to, m, b, ldb, beta, c, ldc)
                    : multiply<T>('N', 'N', m, n, n, alpha, b, ldb, to, n, beta, c, ldc);
    }
    const Int h = half(size), rest = size - h;
    const T* const beside = lower ? at(a, lda, h, 0) : at(a, lda, 0, h);  // the block that is stored
    const char below = lower ? 'N' : TURN, above = lower ? TURN : 'N';
    const T* const last = at(a, lda, h, h);
    bool used = false;
    if (left) {
        const T* const b2 = b + h;
        T* const c2 = c + h;
        used |= symm_blocks<T, H>(left, lower, h, n, alpha, a, lda, b, ldb, beta, c, ldc);
        used |= multiply<T>(above, 'N', h, n, rest, alpha, beside, lda, b2, ldb, T(1), c, ldc);
        used |= symm_blocks<T, H>(left, lower, rest, n, alpha, last, lda, b2, ldb, beta, c2, ldc);
        used |= multiply<T>(below, 'N', rest, n, h, alpha, beside, lda, b, ldb, T(1), c2, ldc);
    } else {
        const T* const b2 = at(b, ldb, 0, h);
        T* const c2 = at(c, ldc, 0, h);
        used |= symm_blocks<T, H>(left, lower, m, h, alpha, a, lda, b, ldb, beta, c, ldc);
        used |= multiply<T>('N', below, m, h, rest, alpha, b2, ldb, beside, lda, T(1), c, ldc);
        used |= symm_blocks<T, H>(left, lower, m, rest, alpha, last, lda, b2, ldb, beta, c2, ldc);
        used |= multiply<T>('N', above, m, rest, h, alpha, b, ldb, beside, lda, T(1), c2, ldc);
    }
    return used;
}

// One triangle of c = x + beta c; for Hermitian matrices with a real diagonal
template <typename T, bool H, typename Get>
void put_triangle(Int n, bool lower, Factor1<T, H> beta, T* c, Int ldc, Get x) {
    over_triangle(n, lower, [=](Int i, Int j) {
        T& to = *at(c, ldc, i, j);
        const T y = beta == Factor1<T, H>(0) ? x(i, j) : x(i, j) + beta * to;
        to = H && i == j ? T(std::real(y)) : y;
    });
}

// One triangle of c = alpha a a^T + beta c, or alpha a^T a + beta c if `turned`; ^H for Hermitian ones
template <typename T, bool H>
bool syrk_blocks(bool lower, bool turned, Int n, Int k, Factor1<T, H> alpha, const T* a, Int lda, Factor1<T, H> beta, T* c, Int ldc) {
    constexpr char TURN = H ? 'C' : 'T';
    const char first = turned ? TURN : 'N', second = turned ? 'N' : TURN;
    if (!worth<T>(n, n, k, 0.5)) {
        host_syrk<T, H>()(lower ? "L" : "U", turned ? &TURN : "N", &n, &k, &alpha, a, &lda, &beta, c, &ldc);
        return false;
    }
    if (const auto product = n <= WHOLE ? room_for<T>(n, n) : nullptr) {
        const T* const x = product.get();
        const bool used = multiply<T>(first, second, n, n, k, T(alpha), a, lda, a, lda, T(0), product.get(), n);
        put_triangle<T, H>(n, lower, beta, c, ldc, [=](Int i, Int j) { return *at(x, n, i, j); });
        return used;
    }
    const Int h = half(n), rest = n - h;
    const T* const a2 = turned ? at(a, lda, 0, h) : a + h;
    bool used = syrk_blocks<T, H>(lower, turned, h, k, alpha, a, lda, beta, c, ldc);
    used |= syrk_blocks<T, H>(lower, turned, rest, k, alpha, a2, lda, beta, at(c, ldc, h, h), ldc);
    used |= lower ? multiply<T>(first, second, rest, h, k, T(alpha), a2, lda, a, lda, T(beta), at(c, ldc, h, 0), ldc)
                  : multiply<T>(first, second, h, rest, k, T(alpha), a, lda, a2, lda, T(beta), at(c, ldc, 0, h), ldc);
    return used;
}

// One triangle of c = alpha a b^T + alpha b a^T + beta c, or with the transposes first if `turned`. For Hermitian ones ^H, and
// the second alpha is the conjugate.
template <typename T, bool H>
bool syr2k_blocks(
    bool lower, bool turned, Int n, Int k, T alpha, const T* a, Int lda, const T* b, Int ldb, Factor1<T, H> beta, T* c, Int ldc) {
    constexpr char TURN = H ? 'C' : 'T';
    const char first = turned ? TURN : 'N', second = turned ? 'N' : TURN;
    if (!worth<T>(n, n, k)) {
        host_syr2k<T, H>()(lower ? "L" : "U", turned ? &TURN : "N", &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
        return false;
    }
    if (const auto product = n <= WHOLE ? room_for<T>(n, n) : nullptr) {
        const T* const x = product.get();
        const bool used = multiply<T>(first, second, n, n, k, alpha, a, lda, b, ldb, T(0), product.get(), n);
        put_triangle<T, H>(n, lower, beta, c, ldc, [=](Int i, Int j) {
            const T other = *at(x, n, j, i);
            return *at(x, n, i, j) + (H ? conjugate(other) : other);
        });
        return used;
    }
    const Int h = half(n), rest = n - h;
    const T* const a2 = turned ? at(a, lda, 0, h) : a + h;
    const T* const b2 = turned ? at(b, ldb, 0, h) : b + h;
    const T again = H ? conjugate(alpha) : alpha;
    bool used = syr2k_blocks<T, H>(lower, turned, h, k, alpha, a, lda, b, ldb, beta, c, ldc);
    used |= syr2k_blocks<T, H>(lower, turned, rest, k, alpha, a2, lda, b2, ldb, beta, at(c, ldc, h, h), ldc);
    if (lower) {
        T* const to = at(c, ldc, h, 0);
        used |= multiply<T>(first, second, rest, h, k, alpha, a2, lda, b, ldb, T(beta), to, ldc);
        used |= multiply<T>(first, second, rest, h, k, again, b2, ldb, a, lda, T(1), to, ldc);
    } else {
        T* const to = at(c, ldc, 0, h);
        used |= multiply<T>(first, second, h, rest, k, alpha, a, lda, b2, ldb, T(beta), to, ldc);
        used |= multiply<T>(first, second, h, rest, k, again, b, ldb, a2, lda, T(1), to, ldc);
    }
    return used;
}

// A triangular matrix as an argument
struct Triangular {
    bool left, lower, unit;
    char trans;
    bool below() const { return lower == (trans == 'N'); }  // if op(a) is a lower triangle
};

// b = alpha op(a) b, or alpha b op(a) if a is on the right
template <typename T>
bool trmm_blocks(const Triangular& s, Int m, Int n, T alpha, const T* a, Int lda, T* b, Int ldb) {
    const Int size = s.left ? m : n, h = half(size), rest = size - h;
    if (size <= LEAF || !(s.left ? worth<T>(rest, n, h) : worth<T>(m, rest, h))) {
        host_trmm<T>()(s.left ? "L" : "R", s.lower ? "L" : "U", &s.trans, s.unit ? "U" : "N", &m, &n, &alpha, a, &lda, b, &ldb);
        return false;
    }
    const T* const beside = s.lower ? at(a, lda, h, 0) : at(a, lda, 0, h);
    const T* const last = at(a, lda, h, h);
    T* const b2 = s.left ? b + h : at(b, ldb, 0, h);
    bool used = false;
    const auto first_half = [&] {
        used |= s.left ? trmm_blocks<T>(s, h, n, alpha, a, lda, b, ldb) : trmm_blocks<T>(s, m, h, alpha, a, lda, b, ldb);
    };
    const auto second_half = [&] {
        used |= s.left ? trmm_blocks<T>(s, rest, n, alpha, last, lda, b2, ldb) : trmm_blocks<T>(s, m, rest, alpha, last, lda, b2, ldb);
    };
    // The half that the other one still needs comes last.
    if (s.left == s.below()) {
        second_half();
        used |= s.left ? multiply<T>(s.trans, 'N', rest, n, h, alpha, beside, lda, b, ldb, T(1), b2, ldb)
                       : multiply<T>('N', s.trans, m, rest, h, alpha, b, ldb, beside, lda, T(1), b2, ldb);
        first_half();
    } else {
        first_half();
        used |= s.left ? multiply<T>(s.trans, 'N', h, n, rest, alpha, beside, lda, b2, ldb, T(1), b, ldb)
                       : multiply<T>('N', s.trans, m, h, rest, alpha, b2, ldb, beside, lda, T(1), b, ldb);
        second_half();
    }
    return used;
}

// x with op(a) x = alpha b, or x op(a) = alpha b if a is on the right, in the place of b
template <typename T>
bool trsm_blocks(const Triangular& s, Int m, Int n, T alpha, const T* a, Int lda, T* b, Int ldb) {
    const Int size = s.left ? m : n, h = half(size), rest = size - h;
    if (size <= LEAF || !(s.left ? worth<T>(rest, n, h) : worth<T>(m, rest, h))) {
        host_trsm<T>()(s.left ? "L" : "R", s.lower ? "L" : "U", &s.trans, s.unit ? "U" : "N", &m, &n, &alpha, a, &lda, b, &ldb);
        return false;
    }
    const T* const beside = s.lower ? at(a, lda, h, 0) : at(a, lda, 0, h);
    const T* const last = at(a, lda, h, h);
    T* const b2 = s.left ? b + h : at(b, ldb, 0, h);
    bool used = false;
    const auto first_half = [&](T by) {
        used |= s.left ? trsm_blocks<T>(s, h, n, by, a, lda, b, ldb) : trsm_blocks<T>(s, m, h, by, a, lda, b, ldb);
    };
    const auto second_half = [&](T by) {
        used |= s.left ? trsm_blocks<T>(s, rest, n, by, last, lda, b2, ldb) : trsm_blocks<T>(s, m, rest, by, last, lda, b2, ldb);
    };
    if (s.left == s.below()) {
        first_half(alpha);
        used |= s.left ? multiply<T>(s.trans, 'N', rest, n, h, T(-1), beside, lda, b, ldb, alpha, b2, ldb)
                       : multiply<T>('N', s.trans, m, rest, h, T(-1), b, ldb, beside, lda, alpha, b2, ldb);
        second_half(T(1));
    } else {
        second_half(alpha);
        used |= s.left ? multiply<T>(s.trans, 'N', h, n, rest, T(-1), beside, lda, b2, ldb, alpha, b, ldb)
                       : multiply<T>('N', s.trans, m, h, rest, T(-1), b2, ldb, beside, lda, alpha, b, ldb);
        first_half(T(1));
    }
    return used;
}

template <typename T, typename Blocks, typename Host>
void triangular(
    const char* name, Blocks blocks, Host host, Char side, Char uplo, Char trans, Char diag, Size m, Size n, const T* alpha,
    const T* a, Size lda, T* b, Size ldb) {
    Report report(TYPE<T>, name, *m, *n, 0);
    const Triangular s{up(side) == 'L', up(uplo) == 'L', up(diag) == 'U', up(trans)};
    if (one_of(up(side), "LR") && one_of(up(uplo), "LU") && one_of(up(trans), "NTC") && one_of(up(diag), "NU") && *m > 0 && *n > 0 &&
        *lda >= (s.left ? *m : *n) && *ldb >= *m && *alpha != T(0)) {
        if (blocks(s, *m, *n, *alpha, a, *lda, b, *ldb)) {
            report.on_card();
        }
        return;
    }
    host(side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb);
}

}  // namespace

template <typename T>
void gemm(Char transa, Char transb, Size m, Size n, Size k, const T* alpha, const T* a, Size lda, const T* b, Size ldb, const T* beta, T* c, Size ldc) {
    Report report(TYPE<T>, "gemm", *m, *n, *k);
    const char ta = up(transa), tb = up(transb);
    if (one_of(ta, "NTC") && one_of(tb, "NTC") && *m > 0 && *n > 0 && *k > 0 && *lda >= (ta == 'N' ? *m : *k) &&
        *ldb >= (tb == 'N' ? *k : *n) && *ldc >= *m) {
        if (multiply<T>(ta, tb, *m, *n, *k, *alpha, a, *lda, b, *ldb, *beta, c, *ldc)) {
            report.on_card();
        }
        return;
    }
    static auto* const host = host_of<T, void(Char, Char, Size, Size, Size, const T*, const T*, Size, const T*, Size, const T*, T*, Size)>("gemm_");
    host(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <typename T, bool H>
void symm(Char side, Char uplo, Size m, Size n, const T* alpha, const T* a, Size lda, const T* b, Size ldb, const T* beta, T* c, Size ldc) {
    Report report(TYPE<T>, H ? "hemm" : "symm", *m, *n, 0);
    const bool left = up(side) == 'L';
    if (one_of(up(side), "LR") && one_of(up(uplo), "LU") && *m > 0 && *n > 0 && *lda >= (left ? *m : *n) && *ldb >= *m && *ldc >= *m &&
        *alpha != T(0)) {
        if (symm_blocks<T, H>(left, up(uplo) == 'L', *m, *n, *alpha, a, *lda, b, *ldb, *beta, c, *ldc)) {
            report.on_card();
        }
        return;
    }
    host_symm<T, H>()(side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <typename T, bool H>
void syrk(
    Char uplo, Char trans, Size n, Size k, const Factor1<T, H>* alpha, const T* a, Size lda, const Factor1<T, H>* beta, T* c, Size ldc) {
    Report report(TYPE<T>, H ? "herk" : "syrk", *n, *k, 0);
    const bool turned = up(trans) != 'N';
    if (one_of(up(uplo), "LU") && one_of(up(trans), !IS_COMPLEX<T> ? "NTC" : H ? "NC" : "NT") && *n > 0 && *k > 0 &&
        *lda >= (turned ? *k : *n) && *ldc >= *n && *alpha != Factor1<T, H>(0)) {
        if (syrk_blocks<T, H>(up(uplo) == 'L', turned, *n, *k, *alpha, a, *lda, *beta, c, *ldc)) {
            report.on_card();
        }
        return;
    }
    host_syrk<T, H>()(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
}

template <typename T, bool H>
void syr2k(
    Char uplo, Char trans, Size n, Size k, const T* alpha, const T* a, Size lda, const T* b, Size ldb, const Factor1<T, H>* beta,
    T* c, Size ldc) {
    Report report(TYPE<T>, H ? "her2k" : "syr2k", *n, *k, 0);
    const bool turned = up(trans) != 'N';
    const Int rows = turned ? *k : *n;
    if (one_of(up(uplo), "LU") && one_of(up(trans), !IS_COMPLEX<T> ? "NTC" : H ? "NC" : "NT") && *n > 0 && *k > 0 && *lda >= rows &&
        *ldb >= rows && *ldc >= *n && *alpha != T(0)) {
        if (syr2k_blocks<T, H>(up(uplo) == 'L', turned, *n, *k, *alpha, a, *lda, b, *ldb, *beta, c, *ldc)) {
            report.on_card();
        }
        return;
    }
    host_syr2k<T, H>()(uplo, trans, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <typename T>
void trmm(Char side, Char uplo, Char trans, Char diag, Size m, Size n, const T* alpha, const T* a, Size lda, T* b, Size ldb) {
    triangular<T>("trmm", trmm_blocks<T>, host_trmm<T>(), side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb);
}
template <typename T>
void trsm(Char side, Char uplo, Char trans, Char diag, Size m, Size n, const T* alpha, const T* a, Size lda, T* b, Size ldb) {
    triangular<T>("trsm", trsm_blocks<T>, host_trsm<T>(), side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb);
}

}  // namespace winblas

using winblas::Char;
using winblas::Int;
using winblas::Size;
using CFloat = std::complex<float>;
using CDouble = std::complex<double>;

// The names of these functions come first in a line of their own: build.py looks for them.
#define GEMM(name, T)                                                                                                       \
    void name(Char ta, Char tb, Size m, Size n, Size k, const T* alpha, const T* a, Size lda, const T* b, Size ldb,         \
              const T* beta, T* c, Size ldc) {                                                                              \
        winblas::gemm<T>(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);                                             \
    }
#define SYMM(name, T, H)                                                                                                    \
    void name(Char side, Char uplo, Size m, Size n, const T* alpha, const T* a, Size lda, const T* b, Size ldb,             \
              const T* beta, T* c, Size ldc) {                                                                              \
        winblas::symm<T, H>(side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc);                                         \
    }
#define SYRK(name, T, H, R)                                                                                                 \
    void name(Char uplo, Char trans, Size n, Size k, const R* alpha, const T* a, Size lda, const R* beta, T* c, Size ldc) { \
        winblas::syrk<T, H>(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);                                                \
    }
#define SYR2K(name, T, H, R)                                                                                                \
    void name(Char uplo, Char trans, Size n, Size k, const T* alpha, const T* a, Size lda, const T* b, Size ldb,            \
              const R* beta, T* c, Size ldc) {                                                                              \
        winblas::syr2k<T, H>(uplo, trans, n, k, alpha, a, lda, b, ldb, beta, c, ldc);                                       \
    }
#define TRIANGULAR(name, function, T)                                                                                       \
    void name(Char side, Char uplo, Char trans, Char diag, Size m, Size n, const T* alpha, const T* a, Size lda, T* b,      \
              Size ldb) {                                                                                                   \
        winblas::function<T>(side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb);                                         \
    }

extern "C" {
GEMM(sgemm_, float)
GEMM(dgemm_, double)
GEMM(cgemm_, CFloat)
GEMM(zgemm_, CDouble)
SYMM(ssymm_, float, false)
SYMM(dsymm_, double, false)
SYMM(csymm_, CFloat, false)
SYMM(zsymm_, CDouble, false)
SYMM(chemm_, CFloat, true)
SYMM(zhemm_, CDouble, true)
SYRK(ssyrk_, float, false, float)
SYRK(dsyrk_, double, false, double)
SYRK(csyrk_, CFloat, false, CFloat)
SYRK(zsyrk_, CDouble, false, CDouble)
SYRK(cherk_, CFloat, true, float)
SYRK(zherk_, CDouble, true, double)
SYR2K(ssyr2k_, float, false, float)
SYR2K(dsyr2k_, double, false, double)
SYR2K(csyr2k_, CFloat, false, CFloat)
SYR2K(zsyr2k_, CDouble, false, CDouble)
SYR2K(cher2k_, CFloat, true, float)
SYR2K(zher2k_, CDouble, true, double)
TRIANGULAR(strmm_, trmm, float)
TRIANGULAR(dtrmm_, trmm, double)
TRIANGULAR(ctrmm_, trmm, CFloat)
TRIANGULAR(ztrmm_, trmm, CDouble)
TRIANGULAR(strsm_, trsm, float)
TRIANGULAR(dtrsm_, trsm, double)
TRIANGULAR(ctrsm_, trsm, CFloat)
TRIANGULAR(ztrsm_, trsm, CDouble)
}
