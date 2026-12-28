// SPDX-License-Identifier: Apache-2.0
// The functions of BLAS for matrices, with the arguments of Fortran, for the four types of numbers. What is wrong in the
// arguments is left to the library on the PC, which reports it as usual.
#pragma once

#include "products.h"

namespace winblas {

using Char = const char*;
using Size = const Int*;

template <typename T>
void gemm(Char transa, Char transb, Size m, Size n, Size k, const T* alpha, const T* a, Size lda, const T* b, Size ldb, const T* beta, T* c, Size ldc);
// HERMITIAN: xHEMM, xHERK and xHER2K
template <typename T, bool HERMITIAN>
void symm(Char side, Char uplo, Size m, Size n, const T* alpha, const T* a, Size lda, const T* b, Size ldb, const T* beta, T* c, Size ldc);
template <typename T, bool HERMITIAN>
using Factor1 = std::conditional_t<HERMITIAN, RealOf<T>, T>;  // real for Hermitian results
template <typename T, bool HERMITIAN>
void syrk(
    Char uplo, Char trans, Size n, Size k, const Factor1<T, HERMITIAN>* alpha, const T* a, Size lda,
    const Factor1<T, HERMITIAN>* beta, T* c, Size ldc);
template <typename T, bool HERMITIAN>
void syr2k(
    Char uplo, Char trans, Size n, Size k, const T* alpha, const T* a, Size lda, const T* b, Size ldb,
    const Factor1<T, HERMITIAN>* beta, T* c, Size ldc);
template <typename T>
void trmm(Char side, Char uplo, Char trans, Char diag, Size m, Size n, const T* alpha, const T* a, Size lda, T* b, Size ldb);
template <typename T>
void trsm(Char side, Char uplo, Char trans, Char diag, Size m, Size n, const T* alpha, const T* a, Size lda, T* b, Size ldb);

}  // namespace winblas
