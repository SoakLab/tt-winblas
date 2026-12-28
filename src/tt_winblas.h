/* SPDX-License-Identifier: Apache-2.0
 *
 * tt_winblas.dll has the functions of BLAS and LAPACK under their standard names: dgemm_ and so on for Fortran, cblas_dgemm
 * and LAPACKE_dgesv for C. Take the declarations from cblas.h and lapacke.h. None of the functions here has to be called:
 * the card is opened when it is first needed. */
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

#ifdef __cplusplus
}
#endif
#endif
