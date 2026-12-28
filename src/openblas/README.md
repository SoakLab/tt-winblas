# The library for the PC

`bin\tt_winblas_host.dll` is `libopenblas.dll` of [OpenBLAS 0.3.34 for Windows, x64](https://github.com/OpenMathLib/OpenBLAS/releases/tag/v0.3.34), unchanged but for its name. The headers of BLAS, CBLAS, LAPACK and LAPACKE in `include` come from the same package. Only `lapack.h` was changed: it has a few lines more, without which the C and C++ compiler of Visual Studio cannot read it. The package has no license texts in it, so they are here.

| Part | License | Text |
|---|---|---|
| OpenBLAS | BSD-3-Clause | `LICENSE` |
| LAPACK, compiled into it | BSD-3-Clause | `LICENSE-LAPACK` |
| The runtime libraries of GCC (libgfortran, libgcc), linked into it | GPL-3.0-or-later with the GCC Runtime Library Exception 3.1 | `COPYING3`, `COPYING.RUNTIME` |
| winpthreads of mingw-w64, linked into it | MIT and BSD-3-Clause | `LICENSE-winpthreads` |

The source is at [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS), [GCC](https://gcc.gnu.org/git/?p=gcc.git) and [mingw-w64](https://github.com/mingw-w64/mingw-w64).
