// SPDX-License-Identifier: Apache-2.0
// The headers in C and in C++, with complex numbers too. It is so small that everything is computed on the PC.
// cl /TC headers.c /I C:\tt-winblas\include /link C:\tt-winblas\lib\tt_winblas.lib       and the same with /TP for C++
#include <cblas.h>
#include <lapacke.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    const double a[8] = {1, 1, 2, 0, 0, 3, 4, -1};  // two by two, by rows: 1+i, 2; 3i, 4-i
    const double b[4] = {5, 1, 2, 7}, one[2] = {1, 0}, minus[2] = {-1, 0};
    double error = 0, rest[4];
    lapack_complex_double lu[4], x[2];
    lapack_int pivots[2], info;

    memcpy(lu, a, sizeof a);
    memcpy(x, b, sizeof b);
    info = LAPACKE_zgesv(LAPACK_ROW_MAJOR, 2, 1, lu, 2, pivots, x, 1);
    memcpy(rest, b, sizeof b);
    cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 2, 1, 2, one, a, 2, x, 1, minus, rest, 1);
    for (int i = 0; i < 4; ++i) {
        error += rest[i] < 0 ? -rest[i] : rest[i];
    }
    printf("info %d, error %.1e\n", (int)info, error);
    if (info != 0 || !(error < 1e-13)) {
        return 1;
    }
    puts("Test Passed");
    return 0;
}
