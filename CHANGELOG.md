# Changes

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-28

The first version, for Windows 11 and the Tenstorrent Blackhole p150a.

### Added

- `tt_winblas.dll` with all functions of BLAS, CBLAS, LAPACK and LAPACKE under their standard names. Products, triangular solvers and the Cholesky, LU and QR factorizations use the card for large matrices, in FP32 and FP64, real and complex.
- The functions that use the card also under the names for 64-bit integers, such as `dgemm_64_`.
- `python -m tt_winblas` and `python -m tt_winblas.glob patch_numpy`, with which NumPy and SciPy use the card in programs that were not changed.
- The package `tt_winblas` for Python, also with matrices that stay on the card and with FP16.
- `tt_winblas_check.exe`, which prepares the card and says whether the library works.
- Examples in ten languages.

[0.1.0]: https://github.com/luxlith/tt-winblas/releases/tag/v0.1.0
