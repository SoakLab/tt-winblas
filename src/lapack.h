// SPDX-License-Identifier: Apache-2.0
// The functions of LAPACK that use the card, with the arguments of Fortran, for the four types of numbers. What is wrong in the
// arguments is left to the library on the PC, which reports it as usual.
#pragma once

#include <cmath>
#include <limits>

#include "blas.h"

namespace winblas {

template <typename T>
void potrf(Char uplo, Size n, T* a, Size lda, Int* info);
template <typename T>
void potrs(Char uplo, Size n, Size nrhs, const T* a, Size lda, T* b, Size ldb, Int* info);
template <typename T>
void posv(Char uplo, Size n, Size nrhs, T* a, Size lda, T* b, Size ldb, Int* info);
template <typename T>
void potri(Char uplo, Size n, T* a, Size lda, Int* info);
template <typename T>
void lauum(Char uplo, Size n, T* a, Size lda, Int* info);
template <typename T>
void trtri(Char uplo, Char diag, Size n, T* a, Size lda, Int* info);
template <typename T>
void trtrs(Char uplo, Char trans, Char diag, Size n, Size nrhs, const T* a, Size lda, T* b, Size ldb, Int* info);
template <typename T>
void getrf(Size m, Size n, T* a, Size lda, Int* ipiv, Int* info);
template <typename T>
void getrs(Char trans, Size n, Size nrhs, const T* a, Size lda, const Int* ipiv, T* b, Size ldb, Int* info);
template <typename T>
void gesv(Size n, Size nrhs, T* a, Size lda, Int* ipiv, T* b, Size ldb, Int* info);
template <typename T>
void getri(Size n, T* a, Size lda, const Int* ipiv, T* work, Size lwork, Int* info);
template <typename T>
void geqrf(Size m, Size n, T* a, Size lda, T* tau, T* work, Size lwork, Int* info);
template <typename T>
void orgqr(Size m, Size n, Size k, T* a, Size lda, const T* tau, T* work, Size lwork, Int* info);  // xUNGQR
template <typename T>
void ormqr(  // xUNMQR
    Char side, Char trans, Size m, Size n, Size k, const T* a, Size lda, const T* tau, T* c, Size ldc, T* work, Size lwork,
    Int* info);
template <typename T>
void gels(Char trans, Size m, Size n, Size nrhs, T* a, Size lda, T* b, Size ldb, T* work, Size lwork, Int* info);

// xHEEV, xHEEVD and xHEEVR for complex numbers, which have rwork, too
template <typename T>
void syev(Char jobz, Char uplo, Size n, T* a, Size lda, RealOf<T>* w, T* work, Size lwork, RealOf<T>* rwork, Int* info);
template <typename T>
void syevd(Char jobz, Char uplo, Size n, T* a, Size lda, RealOf<T>* w, T* work, Size lwork, RealOf<T>* rwork, Size lrwork, Int* iwork,
           Size liwork, Int* info);
template <typename T>
void syevr(Char jobz, Char range, Char uplo, Size n, T* a, Size lda, const RealOf<T>* vl, const RealOf<T>* vu, Size il, Size iu,
           const RealOf<T>* abstol, Int* m, RealOf<T>* w, T* z, Size ldz, Int* isuppz, T* work, Size lwork, RealOf<T>* rwork, Size lrwork,
           Int* iwork, Size liwork, Int* info);
template <typename T>
void gesdd(Char jobz, Size m, Size n, T* a, Size lda, RealOf<T>* s, T* u, Size ldu, T* vt, Size ldvt, T* work, Size lwork,
           RealOf<T>* rwork, Int* iwork, Int* info);
template <typename T>
void gesvd(Char jobu, Char jobvt, Size m, Size n, T* a, Size lda, RealOf<T>* s, T* u, Size ldu, T* vt, Size ldvt, T* work, Size lwork,
           RealOf<T>* rwork, Int* info);

// A size of a workspace as the functions report it: a number of type T that is not below it
template <typename T>
T as_size(int64_t size) {
    using R = RealOf<T>;
    const R x = R(size);
    return T(int64_t(x) < size ? std::nextafter(x, std::numeric_limits<R>::max()) : x);
}

}  // namespace winblas
