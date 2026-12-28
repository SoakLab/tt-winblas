/* SPDX-License-Identifier: Apache-2.0
 *
 * tt_winblas.dll has the functions of BLAS and LAPACK under their standard names: dgemm_ and so on for Fortran, cblas_dgemm
 * and LAPACKE_dgesv for C. Take the declarations from cblas.h and lapacke.h. None of the functions here has to be called: the
 * card is opened when it is first needed. Products of whole numbers are declared here, because no standard has them. */
#ifndef TT_WINBLAS_H
#define TT_WINBLAS_H

#ifdef __cplusplus
extern "C" {
#endif

/* Which card to use, 0 for the first one */
void tt_winblas_use_device(int device);
/* Opens the card now, which takes some seconds. 1 if that worked, 0 if the PC will do all the work */
int tt_winblas_open(void);
/* Makes the programs for the card now that large products and factorizations need, and keeps them on the disk. That takes about
 * a minute the first time. Without this call each of them is made when it is first needed. 1 if that worked, 0 if not */
int tt_winblas_prepare(void);
/* Closes the card, so that other programs can use it. The next large calculation opens it again. */
void tt_winblas_close(void);

/* Products of matrices of 8-bit or 16-bit whole numbers with 32-bit ones as the result, which BLAS does not have. The products are exact;
 * only alpha times the product plus beta times c is rounded, to the nearest whole number that fits into 32 bits.
 *
 * Under the names and with the arguments of Intel MKL: c = alpha (op(a) + ao) (op(b) + bo) + beta c + oc, where the numbers
 * of a have a sign and those of b have none. With CblasRowMajor it is the other way round. offsetc: CblasFixOffset (173) for one
 * number oc, CblasColOffset (172) for one for each of the m rows, CblasRowOffset (171) for one for each of the n columns.
 * For Fortran there is GEMM_S8U8S32. */
#ifndef __MKL_CBLAS_H__
void cblas_gemm_s8u8s32(int layout, int transa, int transb, int offsetc, int m, int n, int k, float alpha, const void *a, int lda,
                        signed char ao, const void *b, int ldb, signed char bo, float beta, int *c, int ldc, const int *oc);
#endif
/* The same for two matrices of 16-bit numbers with a sign, also from Intel MKL. For Fortran there is GEMM_S16S16S32. */
#ifndef __MKL_CBLAS_H__
void cblas_gemm_s16s16s32(int layout, int transa, int transb, int offsetc, int m, int n, int k, float alpha, const short *a, int lda,
                          short ao, const short *b, int ldb, short bo, float beta, int *c, int ldc, const int *oc);
#endif
/* Under the names and with the arguments of oneDNN: c = alpha (op(a) - ao) (op(b) - bo) + beta c + co for matrices by rows.
 * offsetc: 'F' for one number co, 'C' for one for each of the m rows, 'R' for one for each of the n columns. They return 0, or 2
 * if an argument is wrong. */
#ifndef ONEAPI_DNNL_DNNL_H
int dnnl_gemm_u8s8s32(char transa, char transb, char offsetc, long long m, long long n, long long k, float alpha,
                      const unsigned char *a, long long lda, unsigned char ao, const signed char *b, long long ldb,
                      signed char bo, float beta, int *c, long long ldc, const int *co);
int dnnl_gemm_s8s8s32(char transa, char transb, char offsetc, long long m, long long n, long long k, float alpha,
                      const signed char *a, long long lda, signed char ao, const signed char *b, long long ldb,
                      signed char bo, float beta, int *c, long long ldc, const int *co);
#endif

#ifdef __cplusplus
}
#endif
#endif
