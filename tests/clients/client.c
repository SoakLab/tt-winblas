/* SPDX-License-Identifier: Apache-2.0
 * A C program that knows nothing of a card: it uses the standard names of BLAS and LAPACK. It solves a x = b, and checks
 * a x with a product. Its exit code is 0 if the answer is right.
 * cl client.c tt_winblas.lib */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef HAVE_HEADERS
#include <cblas.h>
#include <lapacke.h>
#else
enum { CblasRowMajor = 101, CblasColMajor = 102, CblasNoTrans = 111 };
void cblas_dgemm(int order, int transa, int transb, int m, int n, int k, double alpha, const double* a, int lda,
                 const double* b, int ldb, double beta, double* c, int ldc);
int LAPACKE_dgesv(int layout, int n, int nrhs, double* a, int lda, int* ipiv, double* b, int ldb);
#endif

int main(int argc, char** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 2000, nrhs = 100;
    double *a = malloc(8ull * n * n), *lu = malloc(8ull * n * n), *b = malloc(8ull * n * nrhs), *x = malloc(8ull * n * nrhs);
    int* ipiv = malloc(4ull * n);
    double largest = 0;
    int i, info;
    srand(1);
    for (i = 0; i < n * n; ++i) lu[i] = a[i] = rand() / (double)RAND_MAX - 0.5;
    for (i = 0; i < n * nrhs; ++i) x[i] = b[i] = rand() / (double)RAND_MAX - 0.5;
    info = LAPACKE_dgesv(CblasRowMajor, n, nrhs, lu, n, ipiv, x, nrhs);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, nrhs, n, 1, a, n, x, nrhs, -1, b, nrhs);
    for (i = 0; i < n * nrhs; ++i) largest = fmax(largest, fabs(b[i]));
    printf("C: info %d, largest residual %.1e\n", info, largest);
    if (info || !(largest < 1e-6)) return 1;
    puts("Test Passed");
    return 0;
}
