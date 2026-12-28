/* SPDX-License-Identifier: Apache-2.0
 * tt_winblas_check.exe: run once after unpacking. It makes the programs for the card, so that no calculation has to wait for
 * them, and solves a system of equations. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "tt_winblas.h"

enum { ROWS = 101, NO = 111 };
void cblas_dgemm(int order, int transa, int transb, int m, int n, int k, double alpha, const double* a, int lda,
                 const double* b, int ldb, double beta, double* c, int ldc);
int LAPACKE_dgesv(int layout, int n, int nrhs, double* a, int lda, int* ipiv, double* b, int ldb);

static double seconds(void) {
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return (double)t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(void) {
    enum { N = 4000, NRHS = 100 };
    double *a = malloc(8ull * N * N), *lu = malloc(8ull * N * N), *b = malloc(8ull * N * NRHS), *x = malloc(8ull * N * NRHS);
    int* ipiv = malloc(4ull * N);
    double largest = 0, start = seconds();
    int i, info, card;
    if (!a || !lu || !b || !x || !ipiv) {
        puts("There is not enough memory for this test.");
        return 1;
    }
    puts("tt-winblas for Windows. Making the programs for the card. The first time this takes about a minute.");
    fflush(stdout);
    card = tt_winblas_prepare();
    if (card) {
        printf("The card is ready after %.0f seconds.\n", seconds() - start);
    } else {
        puts("There is no card, or it does not work, or another program is using it. The PC computes everything.");
    }
    srand(1);
    for (i = 0; i < N * N; ++i) lu[i] = a[i] = rand() / (double)RAND_MAX - 0.5;
    for (i = 0; i < N * NRHS; ++i) x[i] = b[i] = rand() / (double)RAND_MAX - 0.5;
    start = seconds();
    info = LAPACKE_dgesv(ROWS, N, NRHS, lu, N, ipiv, x, NRHS);
    printf("%d equations with %d right sides: %.2f seconds.\n", N, NRHS, seconds() - start);
    cblas_dgemm(ROWS, NO, NO, N, NRHS, N, 1, a, N, x, NRHS, -1, b, NRHS);
    for (i = 0; i < N * NRHS; ++i) largest = fmax(largest, fabs(b[i]));
    printf("Largest difference between both sides: %.1e\n", largest);
    if (info || !(largest < 1e-6)) {
        puts("WRONG RESULT. Please report this at https://github.com/SoakLab/tt-winblas/issues");
        return 1;
    }
    puts("Test Passed");
    return 0;
}
