# Changes

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [0.6.0] - 2026-12-29

### Changed

- Products of FP32 matrices on the card take less time: 1.4 times as fast at 1024 x 1024, 1.3 times at 2048 x 2048, 1.2 times at 4096 x 4096 and 1.1 times at 8192 x 8192. Products of FP16 matrices with `exact=True` are 1.1 to 2 times as fast ([all sizes](docs/benchmarks.md#what-version-060-made-faster)). In one program teams of cores cut both matrices into slices, each number is read from the memory of the card once for that, and the check that finds out if a result is exact enough runs in the same program as the product. [How it works](docs/details.md#10-moving-the-data).
- All programs start faster, because no core gets arguments of its own any more. This helps small matrices the most, of all types.
- The sizes of the blocks in which a core works are chosen with new measurements.

The results are as exact as before, but their last bits can differ from those of 0.5.0. All functions have the same names and arguments.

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

[0.6.0]: https://github.com/SoakLab/tt-winblas/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/SoakLab/tt-winblas/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/SoakLab/tt-winblas/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/SoakLab/tt-winblas/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/SoakLab/tt-winblas/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/SoakLab/tt-winblas/releases/tag/v0.1.0
