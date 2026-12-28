// SPDX-License-Identifier: Apache-2.0
// All of these halve their matrices, as the functions for triangles in blas.cpp do: nearly all of the work are products then,
// and blocks for which the card is not worth it go to LAPACK on the PC.
#include "lapack.h"

#include "reflections.h"

namespace winblas {
namespace {

// If products can be most of the work in a system of n equations
bool many(Int n, Int nrhs) { return n > SMALL && nrhs >= 32; }

// The smallest blocks
constexpr Int LEAF = 256;     // of triangles
constexpr Int COLUMNS = 64;   // columns of an LU factorization

// Cholesky

template <typename T>
Int potrf_blocks(bool lower, Int n, T* a, Int lda) {
    const Int h = half(n), rest = n - h;
    Int info = 0;
    if (n <= LEAF) {
        const OneThread one;
        HOST("potrf_", Char(lower ? "L" : "U"), Size(&n), a, Size(&lda), &info, Length(1));
        return info;
    }
    if (info = potrf_blocks<T>(lower, h, a, lda)) {
        return info;
    }
    T* const beside = lower ? at(a, lda, h, 0) : at(a, lda, 0, h);
    T* const last = at(a, lda, h, h);
    if (lower) {
        solve<T>('R', true, 'C', false, rest, h, T(1), a, lda, beside, lda);
    } else {
        solve<T>('L', false, 'C', false, h, rest, T(1), a, lda, beside, lda);
    }
    square<T>(lower, lower ? 'N' : 'C', rest, h, -1, beside, lda, last, lda);
    info = potrf_blocks<T>(lower, rest, last, lda);
    return info ? info + h : 0;
}

template <typename T>
void potrs_blocks(bool lower, Int n, Int nrhs, const T* a, Int lda, T* b, Int ldb) {
    solve<T>('L', lower, lower ? 'N' : 'C', false, n, nrhs, T(1), a, lda, b, ldb);
    solve<T>('L', lower, lower ? 'C' : 'N', false, n, nrhs, T(1), a, lda, b, ldb);
}

// l^H l for a lower triangle, u u^H for an upper one
template <typename T>
void lauum_blocks(bool lower, Int n, T* a, Int lda) {
    const Int h = half(n), rest = n - h;
    if (n <= LEAF) {
        const OneThread one;
        Int info;
        HOST("lauum_", Char(lower ? "L" : "U"), Size(&n), a, Size(&lda), &info, Length(1));
        return;
    }
    T* const beside = lower ? at(a, lda, h, 0) : at(a, lda, 0, h);
    T* const last = at(a, lda, h, h);
    lauum_blocks<T>(lower, h, a, lda);
    square<T>(lower, lower ? 'C' : 'N', h, rest, 1, beside, lda, a, lda);
    if (lower) {
        triangle_times<T>('L', true, 'C', rest, h, T(1), last, lda, beside, lda);
    } else {
        triangle_times<T>('R', false, 'C', h, rest, T(1), last, lda, beside, lda);
    }
    lauum_blocks<T>(lower, rest, last, lda);
}

// Triangles

// The first zero on the diagonal, counted from 1, or 0
template <typename T>
Int zero_on_diagonal(Int n, const T* a, Int lda) {
    for (Int i = 0; i < n; ++i) {
        if (*at(a, lda, i, i) == T(0)) return i + 1;
    }
    return 0;
}

template <typename T>
void trtri_blocks(bool lower, bool unit, Int n, T* a, Int lda) {
    const Int h = half(n), rest = n - h;
    if (n <= LEAF) {
        const OneThread one;
        Int info;
        HOST("trtri_", Char(lower ? "L" : "U"), Char(unit ? "U" : "N"), Size(&n), a, Size(&lda), &info, Length(1), Length(1));
        return;
    }
    T* const last = at(a, lda, h, h);
    if (lower) {
        T* const under = at(a, lda, h, 0);
        solve<T>('R', true, 'N', unit, rest, h, T(-1), a, lda, under, lda);
        solve<T>('L', true, 'N', unit, rest, h, T(1), last, lda, under, lda);
    } else {
        T* const above = at(a, lda, 0, h);
        solve<T>('L', false, 'N', unit, h, rest, T(-1), a, lda, above, lda);
        solve<T>('R', false, 'N', unit, h, rest, T(1), last, lda, above, lda);
    }
    trtri_blocks<T>(lower, unit, h, a, lda);
    trtri_blocks<T>(lower, unit, rest, last, lda);
}

// LU

template <typename T>
void swap_rows(Int n, T* a, Int lda, Int first, Int last, const Int* ipiv, Int step = 1) {
    if (n > 0) {
        ++first;
        HOST("laswp_", Size(&n), a, Size(&lda), Size(&first), Size(&last), ipiv, Size(&step));
    }
}

template <typename T>
Int getrf_blocks(Int m, Int n, T* a, Int lda, Int* ipiv) {
    const Int k = std::min(m, n), h = half(k);
    Int info = 0;
    if (k <= COLUMNS && (n <= m || n <= 2 * COLUMNS)) {
        const OneThread one;
        HOST("getrf_", Size(&m), Size(&n), a, Size(&lda), ipiv, &info);
        return info;
    }
    if (n > m) {
        info = getrf_blocks<T>(m, m, a, lda, ipiv);
        T* const right = at(a, lda, 0, m);
        swap_rows<T>(n - m, right, lda, 0, m, ipiv);
        solve<T>('L', true, 'N', true, m, n - m, T(1), a, lda, right, lda);
        return info;
    }
    info = getrf_blocks<T>(m, h, a, lda, ipiv);
    T* const right = at(a, lda, 0, h);
    T* const last = at(a, lda, h, h);
    swap_rows<T>(n - h, right, lda, 0, h, ipiv);
    solve<T>('L', true, 'N', true, h, n - h, T(1), a, lda, right, lda);
    product<T>('N', 'N', m - h, n - h, h, T(-1), a + h, lda, right, lda, T(1), last, lda);
    const Int second = getrf_blocks<T>(m - h, n - h, last, lda, ipiv + h);
    for (Int i = h; i < n; ++i) {
        ipiv[i] += h;
    }
    swap_rows<T>(h, a, lda, h, n, ipiv);
    return info ? info : second ? second + h : 0;
}

template <typename T>
void getrs_blocks(char trans, Int n, Int nrhs, const T* a, Int lda, const Int* ipiv, T* b, Int ldb) {
    if (trans == 'N') {
        swap_rows<T>(nrhs, b, ldb, 0, n, ipiv);
        solve<T>('L', true, 'N', true, n, nrhs, T(1), a, lda, b, ldb);
        solve<T>('L', false, 'N', false, n, nrhs, T(1), a, lda, b, ldb);
    } else {
        solve<T>('L', false, trans, false, n, nrhs, T(1), a, lda, b, ldb);
        solve<T>('L', true, trans, true, n, nrhs, T(1), a, lda, b, ldb);
        swap_rows<T>(nrhs, b, ldb, 0, n, ipiv, -1);
    }
}

}  // namespace

template <typename T>
void potrf(Char uplo, Size n, T* a, Size lda, Int* info) {
    Report report(TYPE<T>, "potrf", *n, 0, 0);
    if (lower_or_upper(uplo) && *n > SMALL && *lda >= *n) {
        *info = potrf_blocks<T>(up(uplo) == 'L', *n, a, *lda);
        return;
    }
    HOST("potrf_", uplo, n, a, lda, info, Length(1));
}

template <typename T>
void potrs(Char uplo, Size n, Size nrhs, const T* a, Size lda, T* b, Size ldb, Int* info) {
    Report report(TYPE<T>, "potrs", *n, *nrhs, 0);
    if (lower_or_upper(uplo) && many(*n, *nrhs) && *lda >= *n && *ldb >= *n) {
        *info = 0;
        potrs_blocks<T>(up(uplo) == 'L', *n, *nrhs, a, *lda, b, *ldb);
        return;
    }
    HOST("potrs_", uplo, n, nrhs, a, lda, b, ldb, info, Length(1));
}

template <typename T>
void posv(Char uplo, Size n, Size nrhs, T* a, Size lda, T* b, Size ldb, Int* info) {
    Report report(TYPE<T>, "posv", *n, *nrhs, 0);
    if (lower_or_upper(uplo) && *n > SMALL && *nrhs > 0 && *lda >= *n && *ldb >= *n) {
        const bool lower = up(uplo) == 'L';
        *info = potrf_blocks<T>(lower, *n, a, *lda);
        if (*info == 0) {
            potrs_blocks<T>(lower, *n, *nrhs, a, *lda, b, *ldb);
        }
        return;
    }
    HOST("posv_", uplo, n, nrhs, a, lda, b, ldb, info, Length(1));
}

template <typename T>
void lauum(Char uplo, Size n, T* a, Size lda, Int* info) {
    Report report(TYPE<T>, "lauum", *n, 0, 0);
    if (lower_or_upper(uplo) && *n > SMALL && *lda >= *n) {
        *info = 0;
        lauum_blocks<T>(up(uplo) == 'L', *n, a, *lda);
        return;
    }
    HOST("lauum_", uplo, n, a, lda, info, Length(1));
}

template <typename T>
void potri(Char uplo, Size n, T* a, Size lda, Int* info) {
    Report report(TYPE<T>, "potri", *n, 0, 0);
    if (lower_or_upper(uplo) && *n > SMALL && *lda >= *n) {
        *info = zero_on_diagonal<T>(*n, a, *lda);
        if (*info == 0) {
            trtri_blocks<T>(up(uplo) == 'L', false, *n, a, *lda);
            lauum_blocks<T>(up(uplo) == 'L', *n, a, *lda);
        }
        return;
    }
    HOST("potri_", uplo, n, a, lda, info, Length(1));
}

template <typename T>
void trtri(Char uplo, Char diag, Size n, T* a, Size lda, Int* info) {
    Report report(TYPE<T>, "trtri", *n, 0, 0);
    const bool unit = up(diag) == 'U';
    if (lower_or_upper(uplo) && (unit || up(diag) == 'N') && *n > SMALL && *lda >= *n) {
        *info = unit ? 0 : zero_on_diagonal<T>(*n, a, *lda);
        if (*info == 0) {
            trtri_blocks<T>(up(uplo) == 'L', unit, *n, a, *lda);
        }
        return;
    }
    HOST("trtri_", uplo, diag, n, a, lda, info, Length(1), Length(1));
}

template <typename T>
void trtrs(Char uplo, Char trans, Char diag, Size n, Size nrhs, const T* a, Size lda, T* b, Size ldb, Int* info) {
    Report report(TYPE<T>, "trtrs", *n, *nrhs, 0);
    const bool unit = up(diag) == 'U';
    const char t = up(trans);
    if (lower_or_upper(uplo) && (unit || up(diag) == 'N') && (t == 'N' || t == 'T' || t == 'C') && many(*n, *nrhs) &&
        *lda >= *n && *ldb >= *n) {
        *info = unit ? 0 : zero_on_diagonal<T>(*n, a, *lda);
        if (*info == 0) {
            solve<T>('L', up(uplo) == 'L', t, unit, *n, *nrhs, T(1), a, *lda, b, *ldb);
        }
        return;
    }
    HOST("trtrs_", uplo, trans, diag, n, nrhs, a, lda, b, ldb, info, Length(1), Length(1), Length(1));
}

template <typename T>
void getrf(Size m, Size n, T* a, Size lda, Int* ipiv, Int* info) {
    Report report(TYPE<T>, "getrf", *m, *n, 0);
    // Also without the card: OpenBLAS takes up to ten times as long now and then if there are more threads than cores.
    if (std::min(*m, *n) > COLUMNS && *lda >= *m) {
        *info = getrf_blocks<T>(*m, *n, a, *lda, ipiv);
        return;
    }
    HOST("getrf_", m, n, a, lda, ipiv, info);
}

template <typename T>
void getrs(Char trans, Size n, Size nrhs, const T* a, Size lda, const Int* ipiv, T* b, Size ldb, Int* info) {
    Report report(TYPE<T>, "getrs", *n, *nrhs, 0);
    const char t = up(trans);
    if ((t == 'N' || t == 'T' || t == 'C') && many(*n, *nrhs) && *lda >= *n && *ldb >= *n) {
        *info = 0;
        getrs_blocks<T>(t, *n, *nrhs, a, *lda, ipiv, b, *ldb);
        return;
    }
    HOST("getrs_", trans, n, nrhs, a, lda, ipiv, b, ldb, info, Length(1));
}

template <typename T>
void gesv(Size n, Size nrhs, T* a, Size lda, Int* ipiv, T* b, Size ldb, Int* info) {
    Report report(TYPE<T>, "gesv", *n, *nrhs, 0);
    if (*n > COLUMNS && *nrhs > 0 && *lda >= *n && *ldb >= *n) {
        *info = getrf_blocks<T>(*n, *n, a, *lda, ipiv);
        if (*info == 0) {
            getrs<T>("N", n, nrhs, a, lda, ipiv, b, ldb, info);
        }
        return;
    }
    HOST("gesv_", n, nrhs, a, lda, ipiv, b, ldb, info);
}

template <typename T>
void getri(Size n, T* a, Size lda, const Int* ipiv, T* work, Size lwork, Int* info) {
    Report report(TYPE<T>, "getri", *n, 0, 0);
    const Int size = *n, ld = *lda;
    if (size > SMALL && ld >= size && *lwork >= size) {
        if (const auto lower = room_for<T>(size, size)) {
            *info = zero_on_diagonal<T>(size, a, ld);
            if (*info) {
                return;
            }
            // inv(a) l = inv(u), and then the columns are exchanged.
            T* const l = lower.get();
            trtri_blocks<T>(false, false, size, a, ld);
            over_columns(size, [=](Int j) {
                std::copy(at(a, ld, j + 1, j), at(a, ld, size, j), at(l, size, j + 1, j));
                std::fill(at(a, ld, j + 1, j), at(a, ld, size, j), T(0));
            });
            solve<T>('R', true, 'N', true, size, size, T(1), l, size, a, ld);
            constexpr Int ROWS = 256;
            host::Work(size_t((size + ROWS - 1) / ROWS), [=](size_t block) {
                const Int first = Int(block) * ROWS, count = std::min(ROWS, size - first);
                for (Int j = size - 1; j >= 0; --j) {
                    if (const Int other = ipiv[j] - 1; other != j) {
                        std::swap_ranges(at(a, ld, first, j), at(a, ld, first, j) + count, at(a, ld, first, other));
                    }
                }
            }).wait();
            report_work<T>(work, size);
            return;
        }
    }
    HOST("getri_", n, a, lda, ipiv, work, lwork, info);
}

template <typename T>
void geqrf(Size m, Size n, T* a, Size lda, T* tau, T* work, Size lwork, Int* info) {
    Report report(TYPE<T>, "geqrf", *m, *n, 0);
    const Int k = std::min(*m, *n);
    if (k > SMALL && *lda >= *m && *lwork >= *n) {
        const auto t = room_for<T>(k, k), space = room_for<T>(k, std::max(*n - k, k));
        if (t && space) {
            *info = 0;
            geqrf_blocks<T>(*m, k, a, *lda, tau, t.get(), k, space.get(), *n > k);
            if (*n > k) {
                apply<T>(true, 'C', *m, *n - k, k, a, *lda, t.get(), k, at(a, *lda, 0, k), *lda, space.get());
            }
            report_work<T>(work, *n);
            return;
        }
    }
    HOST("geqrf_", m, n, a, lda, tau, work, lwork, info);
}

template <typename T>
void orgqr(Size m, Size n, Size k, T* a, Size lda, const T* tau, T* work, Size lwork, Int* info) {
    Report report(TYPE<T>, IS_COMPLEX<T> ? "ungqr" : "orgqr", *m, *n, *k);
    if (*k > SMALL && *n >= *k && *m >= *n && *lda >= *m && *lwork >= *n &&
        orgqr_blocks<T>(*m, *n, *k, a, *lda, tau)) {
        *info = 0;
        report_work<T>(work, *n);
        return;
    }
    HOST(ORGQR<T>, m, n, k, a, lda, tau, work, lwork, info);
}

template <typename T>
void ormqr(
    Char side, Char trans, Size m, Size n, Size k, const T* a, Size lda, const T* tau, T* c, Size ldc, T* work, Size lwork,
    Int* info) {
    Report report(TYPE<T>, IS_COMPLEX<T> ? "unmqr" : "ormqr", *m, *n, *k);
    const bool left = up(side) == 'L';
    const Int size = left ? *m : *n, other = left ? *n : *m;
    const char t = up(trans);
    if ((left || up(side) == 'R') && (t == 'N' || t == (IS_COMPLEX<T> ? 'C' : 'T')) && *k > SMALL && size >= *k && other > 0 &&
        *lda >= size && *ldc >= *m && *lwork >= other && other >= 32 &&
        ormqr_blocks<T>(left, t == 'N' ? 'N' : 'C', *m, *n, *k, a, *lda, tau, c, *ldc)) {
        *info = 0;
        report_work<T>(work, other);
        return;
    }
    HOST(ORMQR<T>, side, trans, m, n, k, a, lda, tau, c, ldc, work, lwork, info, Length(1), Length(1));
}

template <typename T>
void gels(Char trans, Size m, Size n, Size nrhs, T* a, Size lda, T* b, Size ldb, T* work, Size lwork, Int* info) {
    Report report(TYPE<T>, "gels", *m, *n, *nrhs);
    const char t = up(trans);
    const bool plain = t == 'N';
    // More equations than unknowns, or as many; those with fewer, which need the LQ factorization, are for the PC.
    if ((plain || t == (IS_COMPLEX<T> ? 'C' : 'T')) && *n > SMALL && *m >= *n && *nrhs > 0 && *lda >= *m && *ldb >= *m &&
        *lwork >= *n + std::max(*n, *nrhs) && all_of_normal_size<T>(*m, *n, a, *lda) &&
        all_of_normal_size<T>(plain ? *m : *n, *nrhs, b, *ldb)) {
        T* const tau = work;
        T* const space = work + *n;
        const Int left = *lwork - *n;
        Int failure;
        geqrf<T>(m, n, a, lda, tau, space, &left, &failure);
        *info = zero_on_diagonal<T>(*n, a, *lda);
        if (*info == 0) {
            const char turn = IS_COMPLEX<T> ? 'C' : 'T';
            if (plain) {
                ormqr<T>("L", &turn, m, nrhs, n, a, lda, tau, b, ldb, space, &left, &failure);
                solve<T>('L', false, 'N', false, *n, *nrhs, T(1), a, *lda, b, *ldb);
            } else {
                solve<T>('L', false, 'C', false, *n, *nrhs, T(1), a, *lda, b, *ldb);
                over_columns(*nrhs, [&](Int j) { std::fill(at(b, *ldb, *n, j), at(b, *ldb, *m, j), T(0)); });
                ormqr<T>("L", "N", m, nrhs, n, a, lda, tau, b, ldb, space, &left, &failure);
            }
        }
        report_work<T>(work, *n + std::max(*n, *nrhs));
        return;
    }
    HOST("gels_", trans, m, n, nrhs, a, lda, b, ldb, work, lwork, info, Length(1));
}

}  // namespace winblas

using winblas::Char;
using winblas::Int;
using winblas::Size;
using CFloat = std::complex<float>;
using CDouble = std::complex<double>;

// The names of these functions come first in a line of their own: build.py looks for them.
#define POTRF(name, T) \
    void name(Char uplo, Size n, T* a, Size lda, Int* info) { winblas::potrf<T>(uplo, n, a, lda, info); }
#define POTRS(name, T)                                                                                     \
    void name(Char uplo, Size n, Size nrhs, const T* a, Size lda, T* b, Size ldb, Int* info) {             \
        winblas::potrs<T>(uplo, n, nrhs, a, lda, b, ldb, info);                                            \
    }
#define POSV(name, T)                                                                                      \
    void name(Char uplo, Size n, Size nrhs, T* a, Size lda, T* b, Size ldb, Int* info) {                   \
        winblas::posv<T>(uplo, n, nrhs, a, lda, b, ldb, info);                                             \
    }
#define POTRI(name, T) \
    void name(Char uplo, Size n, T* a, Size lda, Int* info) { winblas::potri<T>(uplo, n, a, lda, info); }
#define LAUUM(name, T) \
    void name(Char uplo, Size n, T* a, Size lda, Int* info) { winblas::lauum<T>(uplo, n, a, lda, info); }
#define TRTRI(name, T) \
    void name(Char uplo, Char diag, Size n, T* a, Size lda, Int* info) { winblas::trtri<T>(uplo, diag, n, a, lda, info); }
#define TRTRS(name, T)                                                                                                    \
    void name(Char uplo, Char trans, Char diag, Size n, Size nrhs, const T* a, Size lda, T* b, Size ldb, Int* info) {     \
        winblas::trtrs<T>(uplo, trans, diag, n, nrhs, a, lda, b, ldb, info);                                              \
    }
#define GETRF(name, T) \
    void name(Size m, Size n, T* a, Size lda, Int* ipiv, Int* info) { winblas::getrf<T>(m, n, a, lda, ipiv, info); }
#define GETRS(name, T)                                                                                                    \
    void name(Char trans, Size n, Size nrhs, const T* a, Size lda, const Int* ipiv, T* b, Size ldb, Int* info) {          \
        winblas::getrs<T>(trans, n, nrhs, a, lda, ipiv, b, ldb, info);                                                    \
    }
#define GESV(name, T)                                                                                                     \
    void name(Size n, Size nrhs, T* a, Size lda, Int* ipiv, T* b, Size ldb, Int* info) {                                  \
        winblas::gesv<T>(n, nrhs, a, lda, ipiv, b, ldb, info);                                                            \
    }
#define GETRI(name, T)                                                                                                    \
    void name(Size n, T* a, Size lda, const Int* ipiv, T* work, Size lwork, Int* info) {                                  \
        winblas::getri<T>(n, a, lda, ipiv, work, lwork, info);                                                            \
    }
#define GEQRF(name, T)                                                                                                    \
    void name(Size m, Size n, T* a, Size lda, T* tau, T* work, Size lwork, Int* info) {                                   \
        winblas::geqrf<T>(m, n, a, lda, tau, work, lwork, info);                                                          \
    }
#define ORGQR(name, T)                                                                                                    \
    void name(Size m, Size n, Size k, T* a, Size lda, const T* tau, T* work, Size lwork, Int* info) {                     \
        winblas::orgqr<T>(m, n, k, a, lda, tau, work, lwork, info);                                                       \
    }
#define ORMQR(name, T)                                                                                                    \
    void name(Char side, Char trans, Size m, Size n, Size k, const T* a, Size lda, const T* tau, T* c, Size ldc, T* work, \
              Size lwork, Int* info) {                                                                                    \
        winblas::ormqr<T>(side, trans, m, n, k, a, lda, tau, c, ldc, work, lwork, info);                                  \
    }
#define GELS(name, T)                                                                                                     \
    void name(Char trans, Size m, Size n, Size nrhs, T* a, Size lda, T* b, Size ldb, T* work, Size lwork, Int* info) {    \
        winblas::gels<T>(trans, m, n, nrhs, a, lda, b, ldb, work, lwork, info);                                           \
    }

extern "C" {
POTRF(spotrf_, float)
POTRF(dpotrf_, double)
POTRF(cpotrf_, CFloat)
POTRF(zpotrf_, CDouble)
POTRS(spotrs_, float)
POTRS(dpotrs_, double)
POTRS(cpotrs_, CFloat)
POTRS(zpotrs_, CDouble)
POSV(sposv_, float)
POSV(dposv_, double)
POSV(cposv_, CFloat)
POSV(zposv_, CDouble)
POTRI(spotri_, float)
POTRI(dpotri_, double)
POTRI(cpotri_, CFloat)
POTRI(zpotri_, CDouble)
LAUUM(slauum_, float)
LAUUM(dlauum_, double)
LAUUM(clauum_, CFloat)
LAUUM(zlauum_, CDouble)
TRTRI(strtri_, float)
TRTRI(dtrtri_, double)
TRTRI(ctrtri_, CFloat)
TRTRI(ztrtri_, CDouble)
TRTRS(strtrs_, float)
TRTRS(dtrtrs_, double)
TRTRS(ctrtrs_, CFloat)
TRTRS(ztrtrs_, CDouble)
GETRF(sgetrf_, float)
GETRF(dgetrf_, double)
GETRF(cgetrf_, CFloat)
GETRF(zgetrf_, CDouble)
GETRS(sgetrs_, float)
GETRS(dgetrs_, double)
GETRS(cgetrs_, CFloat)
GETRS(zgetrs_, CDouble)
GESV(sgesv_, float)
GESV(dgesv_, double)
GESV(cgesv_, CFloat)
GESV(zgesv_, CDouble)
GETRI(sgetri_, float)
GETRI(dgetri_, double)
GETRI(cgetri_, CFloat)
GETRI(zgetri_, CDouble)
GEQRF(sgeqrf_, float)
GEQRF(dgeqrf_, double)
GEQRF(cgeqrf_, CFloat)
GEQRF(zgeqrf_, CDouble)
ORGQR(sorgqr_, float)
ORGQR(dorgqr_, double)
ORGQR(cungqr_, CFloat)
ORGQR(zungqr_, CDouble)
ORMQR(sormqr_, float)
ORMQR(dormqr_, double)
ORMQR(cunmqr_, CFloat)
ORMQR(zunmqr_, CDouble)
GELS(sgels_, float)
GELS(dgels_, double)
GELS(cgels_, CFloat)
GELS(zgels_, CDouble)
}
