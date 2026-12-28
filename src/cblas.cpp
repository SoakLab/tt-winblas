// SPDX-License-Identifier: Apache-2.0
// The names that C programs use. A matrix stored by rows is the transpose of one stored by columns: so for them the sides, the
// triangles and the factors of products are exchanged. All other cblas_ functions are those of the library on the PC.
#include "blas.h"

namespace winblas {
namespace {

enum { ROWS = 101, COLUMNS = 102, PLAIN = 111, TRANSPOSED = 112, CONJUGATED = 113, UPPER = 121, LOWER = 122, LEFT = 141, RIGHT = 142 };

template <typename T>
using Scalar = std::conditional_t<IS_COMPLEX<T>, const void*, T>;
template <typename T>
using Numbers = std::conditional_t<IS_COMPLEX<T>, const void*, const T*>;
template <typename T>
using Result = std::conditional_t<IS_COMPLEX<T>, void*, T*>;

template <typename T>
T value(Scalar<T> x) {
    if constexpr (IS_COMPLEX<T>) {
        return *static_cast<const T*>(x);
    } else {
        return x;
    }
}
template <typename T>
const T* in(Numbers<T> x) { return static_cast<const T*>(x); }
template <typename T>
T* out(Result<T> x) { return static_cast<T*>(x); }

bool known(int order) { return order == ROWS || order == COLUMNS; }
bool plain(int trans) { return trans >= PLAIN && trans <= CONJUGATED; }  // OpenBLAS knows one more
// Anything that is not in the standard becomes a letter that the functions of Fortran report.
Char trans_of(int t) { return t == PLAIN ? "N" : t == TRANSPOSED ? "T" : t == CONJUGATED ? "C" : "?"; }
Char uplo_of(int u, bool rows) { return u != UPPER && u != LOWER ? "?" : (u == UPPER) != rows ? "U" : "L"; }
Char side_of(int s, bool rows) { return s != LEFT && s != RIGHT ? "?" : (s == LEFT) != rows ? "L" : "R"; }
// For a a^T, the other way round if the matrix is stored by rows
Char turned_of(int t, bool rows, bool hermitian) {
    return !rows ? trans_of(t) : t == PLAIN ? (hermitian ? "C" : "T") : plain(t) ? "N" : "?";
}

}  // namespace
}  // namespace winblas

using namespace winblas;
using CFloat = std::complex<float>;
using CDouble = std::complex<double>;

// The names of these functions come first in a line of their own: build.py looks for them.
#define GEMM(name, T)                                                                                                     \
    void name(int order, int ta, int tb, Int m, Int n, Int k, Scalar<T> alpha, Numbers<T> a, Int lda, Numbers<T> b,       \
              Int ldb, Scalar<T> beta, Result<T> c, Int ldc) {                                                            \
        if (!known(order) || !plain(ta) || !plain(tb)) {                                                                  \
            static auto* const host = on_host<decltype(name)>(#name);                                                     \
            host(order, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);                                            \
            return;                                                                                                       \
        }                                                                                                                 \
        const T x = value<T>(alpha), y = value<T>(beta);                                                                  \
        if (order == COLUMNS) {                                                                                           \
            gemm<T>(trans_of(ta), trans_of(tb), &m, &n, &k, &x, in<T>(a), &lda, in<T>(b), &ldb, &y, out<T>(c), &ldc);     \
        } else {                                                                                                          \
            gemm<T>(trans_of(tb), trans_of(ta), &n, &m, &k, &x, in<T>(b), &ldb, in<T>(a), &lda, &y, out<T>(c), &ldc);     \
        }                                                                                                                 \
    }
#define SYMM(name, T, H)                                                                                                  \
    void name(int order, int side, int uplo, Int m, Int n, Scalar<T> alpha, Numbers<T> a, Int lda, Numbers<T> b, Int ldb, \
              Scalar<T> beta, Result<T> c, Int ldc) {                                                                     \
        if (!known(order)) {                                                                                              \
            static auto* const host = on_host<decltype(name)>(#name);                                                     \
            host(order, side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc);                                           \
            return;                                                                                                       \
        }                                                                                                                 \
        const bool rows = order == ROWS;                                                                                  \
        const T x = value<T>(alpha), y = value<T>(beta);                                                                  \
        symm<T, H>(side_of(side, rows), uplo_of(uplo, rows), rows ? &n : &m, rows ? &m : &n, &x, in<T>(a), &lda,          \
                   in<T>(b), &ldb, &y, out<T>(c), &ldc);                                                                  \
    }
#define SYRK(name, T, H, S)                                                                                               \
    void name(int order, int uplo, int trans, Int n, Int k, S alpha, Numbers<T> a, Int lda, S beta, Result<T> c, Int ldc) { \
        if (!known(order)) {                                                                                              \
            static auto* const host = on_host<decltype(name)>(#name);                                                     \
            host(order, uplo, trans, n, k, alpha, a, lda, beta, c, ldc);                                                  \
            return;                                                                                                       \
        }                                                                                                                 \
        const bool rows = order == ROWS;                                                                                  \
        const Factor1<T, H> x = value<Factor1<T, H>>(alpha), y = value<Factor1<T, H>>(beta);                              \
        syrk<T, H>(uplo_of(uplo, rows), turned_of(trans, rows, H), &n, &k, &x, in<T>(a), &lda, &y, out<T>(c), &ldc);      \
    }
#define SYR2K(name, T, H, S)                                                                                              \
    void name(int order, int uplo, int trans, Int n, Int k, Scalar<T> alpha, Numbers<T> a, Int lda, Numbers<T> b,         \
              Int ldb, S beta, Result<T> c, Int ldc) {                                                                    \
        if (!known(order)) {                                                                                              \
            static auto* const host = on_host<decltype(name)>(#name);                                                     \
            host(order, uplo, trans, n, k, alpha, a, lda, b, ldb, beta, c, ldc);                                          \
            return;                                                                                                       \
        }                                                                                                                 \
        const bool rows = order == ROWS;                                                                                  \
        const T x = rows && H ? conjugate(value<T>(alpha)) : value<T>(alpha);                                             \
        const Factor1<T, H> y = value<Factor1<T, H>>(beta);                                                               \
        syr2k<T, H>(uplo_of(uplo, rows), turned_of(trans, rows, H), &n, &k, &x, in<T>(a), &lda, in<T>(b), &ldb, &y,       \
                    out<T>(c), &ldc);                                                                                     \
    }
#define TRIANGULAR(name, function, T)                                                                                     \
    void name(int order, int side, int uplo, int trans, int diag, Int m, Int n, Scalar<T> alpha, Numbers<T> a, Int lda,   \
              Result<T> b, Int ldb) {                                                                                     \
        if (!known(order) || !plain(trans)) {                                                                             \
            static auto* const host = on_host<decltype(name)>(#name);                                                     \
            host(order, side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb);                                            \
            return;                                                                                                       \
        }                                                                                                                 \
        const bool rows = order == ROWS;                                                                                  \
        const T x = value<T>(alpha);                                                                                      \
        function<T>(side_of(side, rows), uplo_of(uplo, rows), trans_of(trans), diag == 132 ? "U" : diag == 131 ? "N" : "?", \
                    rows ? &n : &m, rows ? &m : &n, &x, in<T>(a), &lda, out<T>(b), &ldb);                                 \
    }

extern "C" {
GEMM(cblas_sgemm, float)
GEMM(cblas_dgemm, double)
GEMM(cblas_cgemm, CFloat)
GEMM(cblas_zgemm, CDouble)
SYMM(cblas_ssymm, float, false)
SYMM(cblas_dsymm, double, false)
SYMM(cblas_csymm, CFloat, false)
SYMM(cblas_zsymm, CDouble, false)
SYMM(cblas_chemm, CFloat, true)
SYMM(cblas_zhemm, CDouble, true)
SYRK(cblas_ssyrk, float, false, float)
SYRK(cblas_dsyrk, double, false, double)
SYRK(cblas_csyrk, CFloat, false, const void*)
SYRK(cblas_zsyrk, CDouble, false, const void*)
SYRK(cblas_cherk, CFloat, true, float)
SYRK(cblas_zherk, CDouble, true, double)
SYR2K(cblas_ssyr2k, float, false, float)
SYR2K(cblas_dsyr2k, double, false, double)
SYR2K(cblas_csyr2k, CFloat, false, const void*)
SYR2K(cblas_zsyr2k, CDouble, false, const void*)
SYR2K(cblas_cher2k, CFloat, true, float)
SYR2K(cblas_zher2k, CDouble, true, double)
TRIANGULAR(cblas_strmm, trmm, float)
TRIANGULAR(cblas_dtrmm, trmm, double)
TRIANGULAR(cblas_ctrmm, trmm, CFloat)
TRIANGULAR(cblas_ztrmm, trmm, CDouble)
TRIANGULAR(cblas_strsm, trsm, float)
TRIANGULAR(cblas_dtrsm, trsm, double)
TRIANGULAR(cblas_ctrsm, trsm, CFloat)
TRIANGULAR(cblas_ztrsm, trsm, CDouble)
}
