// SPDX-License-Identifier: Apache-2.0
// The functions of LAPACK that use the card, with the arguments of Fortran, for the four types of numbers. What is wrong in the
// arguments is left to the library on the PC, which reports it as usual.
#pragma once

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

}  // namespace winblas
