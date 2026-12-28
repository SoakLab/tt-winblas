// SPDX-License-Identifier: Apache-2.0
// The headers in C and in C++, with complex and with 8-bit whole numbers too. It is so small that everything is computed on the PC.
// cl /TC headers.c /I C:\tt-winblas\include /link C:\tt-winblas\lib\tt_winblas.lib       and the same with /TP for C++
#include <cblas.h>
#include <lapacke.h>
#include <stdio.h>
#include <string.h>
#include <tt_winblas.h>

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

    const unsigned char left[4] = {255, 0, 1, 2};  // by rows, as all of these
    const signed char right[2] = {-128, 127};
    const int zero = 0, offsets[2] = {7, -7};
    int products[2] = {1, 1};
    cblas_gemm_s8u8s32(CblasRowMajor, CblasNoTrans, CblasNoTrans, 173, 2, 1, 2, 1, left, 2, 0, right, 1, 0, 0, products, 1, &zero);
    printf("%d %d\n", products[0], products[1]);  // -32640 126
    if (products[0] != -32640 || products[1] != 126 ||
        dnnl_gemm_u8s8s32('N', 'N', 'C', 2, 1, 2, 1, left, 2, 1, right, 1, 0, 1, products, 1, offsets) != 0) {
        return 1;
    }
    printf("%d %d\n", products[0], products[1]);  // products[0] + 254 * -128 - 127 + 7, products[1] + 127 - 7
    if (products[0] != -65272 || products[1] != 246) {
        return 1;
    }
    const short long_left[4] = {32767, 0, 1, 2}, long_right[2] = {-32768, 32767};
    cblas_gemm_s16s16s32(CblasRowMajor, CblasNoTrans, CblasNoTrans, 173, 2, 1, 2, 1, long_left, 2, 1, long_right, 1, 0, 0, products, 1, &zero);
    printf("%d %d\n", products[0], products[1]);  // 32768 * -32768 + 32767, 2 * -32768 + 3 * 32767
    if (products[0] != -1073709057 || products[1] != 32765) {
        return 1;
    }
    const int wide_left[4] = {2147483647, -2147483647 - 1, 1, 2}, wide_right[2] = {-2147483647 - 1, 2147483647};
    long long wide[2] = {1, 1};
    cblas_gemm_s32s32s64(CblasRowMajor, CblasNoTrans, CblasNoTrans, 2, 1, 2, 1, wide_left, 2, wide_right, 1, 3, wide, 1);
    printf("%lld %lld\n", wide[0], wide[1]);  // -2^63 + 2^32 + 3, -2^31 + 2 * (2^31 - 1) + 3
    if (wide[0] != -9223372032559808509LL || wide[1] != 2147483649LL) {
        return 1;
    }
    signed char packed[2];
    if (cblas_gemm_s8u8s32_pack_get_size(162, 2, 1, 2) != sizeof packed) {
        return 1;
    }
    cblas_gemm_s8u8s32_pack(CblasRowMajor, 162, CblasNoTrans, 2, 1, 2, right, 1, packed);
    cblas_gemm_s8u8s32_compute(CblasRowMajor, CblasNoTrans, 151, 173, 2, 1, 2, 1, left, 2, 0, packed, 1, 0, 0, products, 1, &zero);
    printf("%d %d\n", products[0], products[1]);  // -32640 126
    if (products[0] != -32640 || products[1] != 126) {
        return 1;
    }
    puts("Test Passed");
    return 0;
}
