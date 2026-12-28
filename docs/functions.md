# Functions and settings

## Which functions use the card

| Functions | Types | Where |
|---|---|---|
| `gemm`, `symm`, `hemm`, `syrk`, `herk`, `syr2k`, `her2k`, `trmm`, `trsm` | s, d, c, z | card |
| `potrf`, `potrs`, `posv`, `potri`, `lauum` (Cholesky) | s, d, c, z | products on the card, small blocks on the PC |
| `getrf`, `getrs`, `gesv`, `getri` (LU) | s, d, c, z | products on the card, small blocks on the PC |
| `geqrf`, `orgqr`, `ormqr`, `ungqr`, `unmqr`, `gels` (QR, least squares) | s, d, c, z | products on the card, small blocks on the PC |
| `trtri`, `trtrs` (triangles) | s, d, c, z | products on the card, small blocks on the PC |
| `syev`, `syevd`, `syevr`, `heev`, `heevd`, `heevr` (eigenvalues of symmetric and Hermitian matrices) | s, d, c, z | products on the card, the narrow matrices in between on the PC |
| `gesdd`, `gesvd` (singular values) | s, d, c, z | products on the card, the narrow matrices in between on the PC |
| `gemm_s8u8s32`, `dnnl_gemm_u8s8s32`, `dnnl_gemm_s8s8s32` (products of 8-bit whole numbers, under the names of Intel MKL and oneDNN) | int8, uint8, result int32 | card |
| `gemm_s16s16s32` (products of 16-bit whole numbers, under the name of Intel MKL) | int16, result int32 | card |
| `gemm_s32s32s64` (products of 32-bit whole numbers; the name follows those of Intel MKL, which has no such function) | int32, result int64 | card |
| `gemm_pack_get_size`, `gemm_pack`, `gemm_compute` for s, d, `gemm_s8u8s32` and `gemm_s16s16s32` (products with a matrix that is used many times, under the names of Intel MKL) | FP32, FP64, int8, uint8, int16 | card |
| all other functions of BLAS and LAPACK, among them eigenvalues of matrices that are not symmetric (`geev`) and those for two matrices (`sygvd`) | all | PC |

s is FP32, d FP64, c and z are complex numbers of these. Each function is there for Fortran (`dgemm_`) and for C (`cblas_dgemm`, `LAPACKE_dgetrf`). Sizes are whole numbers of 32 bits, as in the LP64 version of MKL.

BLAS itself has no products of whole numbers. The first four functions for them take what those of [MKL](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/cblas-gemm-integer.html) and [oneDNN](https://uxlfoundation.github.io/oneDNN/group_dnnl_api_blas.html) take. `gemm_s32s32s64` takes what `dgemm` takes. All results are exact, for 16-bit numbers up to an inner size of a million, for the others at any size. Only where `alpha` or `beta` is not a whole number, the result is rounded to the nearest one, and a result that does not fit into its 32 or 64 bits becomes the nearest number that does. How to call them: [8 bits](usage.md#products-of-8-bit-whole-numbers), [16 bits](usage.md#products-of-16-bit-whole-numbers), [32 bits](usage.md#products-of-32-bit-whole-numbers).

The functions with `pack` and `compute` are there so that programs written for MKL run. A packed matrix is one whose numbers lie in a fixed order in the memory of the PC. Multiplying it takes as long as `gemm` does, and it is sent to the card each time.

For every call the library estimates whether the card is faster, with the time for sending the matrices and fetching the result. Small calculations therefore stay on the PC. So do matrices that do not suit the card: with many infinite numbers or NaN, or with numbers that differ so much in size that the card would be less exact than the PC. Matrices with a pattern of zeros, such as triangular or banded ones, are among these when they are passed to `gemm`.

## Settings

| Environment variable | |
|---|---|
| `TT_WINBLAS_CARD` | `auto`: large calculations on the card (default); `never`: all on the PC; `always`: also small ones on the card |
| `TT_WINBLAS_VERBOSE` | `1`: a line on standard error for every call, with its time and where it was computed; `2`: also for the calls that the library makes itself |
| `TT_WINBLAS_ROOT` | the folder of the installation, for copies of the DLL elsewhere |
| `OPENBLAS_NUM_THREADS` | threads on the PC |

`tt_winblas.h` has four functions of its own, which nobody has to call: `tt_winblas_prepare()` makes the programs for the card, as `tt_winblas_check.exe` does, `tt_winblas_open()` opens the card at once, `tt_winblas_close()` sets it free for other programs, and `tt_winblas_use_device(1)` chooses the second card.

## Good to know

- Only one program at a time can use the card. This library opens it at the first large calculation and closes it at the end of the program, or with `tt_winblas_close()`. TT-NN in the same program is another user of the card: close one before the other opens it.
- Several threads may call the functions at the same time. The card does their work one after the other.
- The results are about as exact as those of a PC, but not the same to the last bit. For eigenvalues and singular values there are [measured errors](details.md#eigenvalues-and-singular-values).
- `syevr` computes all eigenvectors also when a few are wanted, because the first steps are the same for any number of them.
- Do not set `OPENBLAS_CORETYPE` to `Haswell` or `Zen` on a processor of the Zen 4 or Zen 5 kind. OpenBLAS 0.3.34 has an [error](https://github.com/OpenMathLib/OpenBLAS/issues/6013) there that ends the program. Without this variable OpenBLAS chooses the right one itself.
- If the card has an error, the library says so on standard error, leaves the card alone from then on, and the PC computes everything. If that happens while a result is being written over numbers that are still needed (`beta` is not 0), the result is NaN, never a wrong number. Of a product of whole numbers the PC computes the part that is missing.
