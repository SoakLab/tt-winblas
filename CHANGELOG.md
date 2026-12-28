# Changes

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [0.5.0] - 2026-12-28

### Added

- Products of 32-bit whole numbers with 64-bit results that have no error: `cblas_gemm_s32s32s64`, and `gemm_s32s32s64` for Fortran, with the arguments of `dgemm`. In Python `tt_winblas.blas.matmul_integer` takes all types of whole numbers whose values fit into 32 bits. [How to call them](docs/usage.md#products-of-32-bit-whole-numbers), [how it works](docs/details.md#products-of-32-bit-whole-numbers).
- The functions of Intel MKL for matrices that are used many times: `pack_get_size`, `pack` and `compute` for `sgemm`, `dgemm`, `gemm_s8u8s32` and `gemm_s16s16s32`, so that programs that call them find them here.

## [0.4.0] - 2026-12-28

### Added

- Products of 16-bit whole numbers with 32-bit results that have no error, under the name and with the arguments of Intel MKL (`cblas_gemm_s16s16s32`, and `gemm_s16s16s32` for Fortran). In Python `tt_winblas.blas.matmul_integer` takes `int16` too. [How to call them](docs/usage.md#products-of-16-bit-whole-numbers), [how it works](docs/details.md#products-of-16-bit-whole-numbers).

## [0.3.0] - 2026-12-28

### Added

- Products of 8-bit whole numbers with 32-bit results that have no error, on the card or, for small matrices, on the PC. They have the names and the arguments of Intel MKL (`cblas_gemm_s8u8s32`, and `gemm_s8u8s32` for Fortran) and of oneDNN (`dnnl_gemm_u8s8s32`, `dnnl_gemm_s8s8s32`). In Python it is `tt_winblas.blas.matmul_integer`. [How to call them](docs/usage.md#products-of-8-bit-whole-numbers).
- The method for them, with its variations, in [The method in detail](docs/details.md#products-of-8-bit-whole-numbers).

## [0.2.0] - 2026-12-28

### Added

- Eigenvalues and eigenvectors of symmetric and Hermitian matrices (`syev`, `syevd`, `syevr`, `heev`, `heevd`, `heevr`) and singular values (`gesdd`, `gesvd`) use the card, under the names of Fortran (with 32-bit and 64-bit integers) and LAPACKE, and in Python. `numpy.linalg.eigh`, `numpy.linalg.svd` and what is built on them get it without a change.
- [The method in detail](docs/details.md): all rules, formulas and choices, how TT-NN and TT-Metalium are used, and many variations.
- `tests/variations.py`, which checks the method and its variations with NumPy, for the multipliers of the p150a and seven others. It needs no card.

### Changed

- The README warns that the card once stopped answering and the PC restarted.

## [0.1.0] - 2026-12-28

The first version, for Windows 11 and the Tenstorrent Blackhole p150a.

### Added

- `tt_winblas.dll` with all functions of BLAS, CBLAS, LAPACK and LAPACKE under their standard names. Products, triangular solvers and the Cholesky, LU and QR factorizations use the card for large matrices, in FP32 and FP64, real and complex.
- The functions that use the card also under the names for 64-bit integers, such as `dgemm_64_`.
- `python -m tt_winblas` and `python -m tt_winblas.glob patch_numpy`, with which NumPy and SciPy use the card in programs that were not changed.
- The package `tt_winblas` for Python, also with matrices that stay on the card and with FP16.
- `tt_winblas_check.exe`, which prepares the card and says whether the library works.
- Examples in ten languages.

[0.4.0]: https://github.com/luxlith/tt-winblas/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/luxlith/tt-winblas/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/luxlith/tt-winblas/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/luxlith/tt-winblas/releases/tag/v0.1.0
