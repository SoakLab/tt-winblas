<div align="center">

# tt-winblas

**BLAS and LAPACK for Tenstorrent cards, for Windows**

[![Release](https://img.shields.io/github/v/release/SoakLab/tt-winblas?include_prereleases)](https://github.com/SoakLab/tt-winblas/releases)
[![Platform](https://img.shields.io/badge/platform-Windows%2011%20x64-0078D4)](https://github.com/SoakLab/tt-wind)
[![Card](https://img.shields.io/badge/card-Tenstorrent%20Blackhole%20p150a-6a4ce2)](https://github.com/SoakLab/tt-wind)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[Installation](#installation) | [Quick start](#quick-start) | [Benchmarks](docs/benchmarks.md) | [Documentation](#documentation) | [Releases](https://github.com/SoakLab/tt-winblas/releases) | [한국어](README.ko.md)

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmark-dark.svg">
    <img alt="How many times faster than the PC: FP64 calculations with matrices of 8192 x 8192" src="docs/images/benchmark-light.svg" width="700">
  </picture>
</p>

tt-winblas is a library like OpenBLAS or Intel MKL for **Windows 11**. `tt_winblas.dll` has the functions of BLAS and LAPACK under their standard names. It computes large matrices on a Tenstorrent Blackhole card (p150a) and everything else with OpenBLAS on the PC, which is included.

We developed it ourselves for Tenstorrent cards. [How it works](docs/method.md) explains the method, and [The method in detail](docs/details.md) has everything to build it again, with its variations.

- **Existing programs stay as they are.** Programs with NumPy and SciPy need no change, all others are linked with this library in place of theirs.
- **All standard functions** of BLAS, CBLAS, LAPACK and LAPACKE, for real and complex numbers.
- **As exact as a processor** in FP32 and FP64, although the multipliers of the card take only a few bits at a time.
- **Products of 8-bit, 16-bit and 32-bit whole numbers** without any error, for 8 and 16 bits under the names of Intel MKL and oneDNN.
- **It always gives an answer.** Small calculations, or all of them if there is no card, run on the PC.

> [!NOTE]
> This is not an official Tenstorrent product. It needs the Windows driver [tt-wind](https://github.com/SoakLab/tt-wind) and has not been tried on Linux. For AI models or your own programs on the card, see [which parts you need](https://github.com/SoakLab/tt-wind/blob/p100-p150/docs/which.md).

> [!WARNING]
> Once during development, on 2026-12-28, the card stopped answering and the PC restarted by itself. The likely cause was fixed before the release and it has not happened since, but the cause is not proven. Save your work before you run calculations. If the card stops answering, do not reset it: switch the PC fully off and on again.

## Benchmarks

One p150a on PCIe 4.0 x4 next to OpenBLAS on a PC with 6 cores, from memory to memory, so with the time for sending the matrices to the card and back:

| 8192 x 8192 | FP32: card / PC | FP64: card / PC |
|---|---|---|
| Matrix product (`gemm`) | 0.15 s / 1.42 s, **9.7x** | 0.37 s / 2.90 s, **7.9x** |
| Singular values and vectors (`gesdd`) | 5.10 s / 56.35 s, **11.1x** | 9.49 s / 102.97 s, **10.9x** |
| Eigenvalues and eigenvectors, symmetric (`syevd`) | 2.55 s / 17.53 s, **6.9x** | 4.67 s / 29.79 s, **6.4x** |
| Inverse, from the LU factors (`getri`) | 0.62 s / 3.12 s, **5.0x** | 1.30 s / 3.99 s, **3.1x** |
| QR factorization (`geqrf`) | 1.28 s / 4.81 s, **3.8x** | 2.20 s / 6.57 s, **3.0x** |
| LU factorization (`getrf`) | 0.52 s / 0.86 s, **1.7x** | 0.71 s / 1.64 s, **2.3x** |
| System of equations (`gesv`) | 1.10 s / 2.35 s, **2.1x** | 2.50 s / 5.20 s, **2.1x** |
| Cholesky factorization (`potrf`) | 0.20 s / 0.40 s, **2.0x** | 0.41 s / 0.70 s, **1.7x** |

**PCIe holds these numbers back.** The card supports PCIe 5.0 x16, but this PC connects it with PCIe 4.0 x4. Of the time for the matrix product, 78% in FP32 and 62% in FP64 is sending and fetching. With PCIe 5.0 x16 we **estimate** about 0.06 s in FP32 and 0.21 s in FP64; this was not measured. [How we estimate it](docs/benchmarks.md#what-pcie-does-to-these-numbers).

With matrices that are already on the card, a product of 8192 x 8192 reaches 103 TFLOPS in FP16, 34 TFLOPS in FP32 and 7.6 TFLOPS in FP64. A product of 8-bit whole numbers of this size takes 0.066 s from memory to memory, and 0.43 s on the PC; one of 16-bit numbers takes 0.15 s, and 1.0 to 2.1 s on the PC; one of 32-bit numbers takes 0.33 s, and 8.4 s on the PC. [All functions and sizes](docs/benchmarks.md), [errors of the products](docs/benchmarks.md#products-of-matrices-on-the-card).

## Installation

1. Install the driver, [tt-wind for Windows](https://github.com/SoakLab/tt-wind/releases).
2. Unpack `tt-winblas-0.5.0-windows-x64.zip` from the [releases](https://github.com/SoakLab/tt-winblas/releases) into a folder of your choice, for example `C:\tt-winblas`. Neither Python nor a compiler is needed.
3. Run `C:\tt-winblas\bin\tt_winblas_check.exe` once. It makes the programs for the card, which takes about a minute, solves a system of equations, and ends with `Test Passed`.

| Folder | What is in it |
|---|---|
| `bin` | `tt_winblas.dll`, and `tt_winblas_host.dll`, which is OpenBLAS. Both belong together |
| `lib`, `include` | the import library `tt_winblas.lib`, a package for CMake, and `cblas.h`, `lapacke.h` and the others |
| `tt_winblas_runtime` | what makes the programs for the card |
| `python` | the package for Python |
| `examples` | the same small program in many languages |

A program finds the library if the two DLLs are beside it, or if `C:\tt-winblas\bin` is in `PATH`. If you copy the DLLs elsewhere, set the environment variable `TT_WINBLAS_ROOT` to `C:\tt-winblas`, so that they find `tt_winblas_runtime`.

The programs for the card are kept in `%LOCALAPPDATA%\tt_winblas`. Without step 3 each of them is made when a calculation first needs it, which then takes some seconds longer.

## Quick start

**Python**: a program with NumPy or SciPy, without a change

```bat
pip install C:\tt-winblas\python\tt_winblas-0.5.0-py3-none-win_amd64.whl
setx TT_WINBLAS_ROOT C:\tt-winblas
python -m tt_winblas my_program.py
```

`setx` takes effect in windows of the command prompt that are opened after it.

**C and C++**

```c
#include <cblas.h>

cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0, a, k, b, n, 0.0, c, n);
```

```bat
cl program.c /I C:\tt-winblas\include C:\tt-winblas\lib\tt_winblas.lib
```

C#, Rust, CMake and other languages: [Using tt-winblas from your language](docs/usage.md).

## Documentation

| | |
|---|---|
| [Using it from your language](docs/usage.md) | C, C++, C#, Python, Rust and others |
| [Functions and settings](docs/functions.md) | which functions use the card, environment variables, things to know |
| [Benchmarks](docs/benchmarks.md) | all functions and sizes, errors, matrices of 48 GiB |
| [Matrices that stay on the card](docs/matrices.md) | products in Python without sending the matrices each time, also in FP16 |
| [How it works](docs/method.md) | the method step by step, and what did not work |
| [The method in detail](docs/details.md) | all rules, formulas and choices, how TT-NN and TT-Metalium are used, and many variations |
| [Changes](CHANGELOG.md) | what is new in each version |

## Contributing

Improvements, ports to other cards and reports of mistakes are all welcome. [CONTRIBUTING.md](CONTRIBUTING.md) says how to build and test the library.

## Open mathematics, open computing

Faster and more exact numerical computing should be free for everyone to use. Everyone may freely use the parts that we developed ourselves and publish in this repository, and we do not seek a patent monopoly on them.

We hope that this technology helps people. Please do not use it

- to make weapons of mass destruction, nuclear, biological or chemical
- to research or build artificial intelligence that is meant to attack or harm people
- to harm people in any other way

This is a request and no condition of the license: a license that restricts the use of a program is not an open source license. Laws and export rules are for you to follow.

The program was neither designed nor tested for places where a failure can injure people, such as nuclear facilities, aircraft or medical devices.

## License

[Apache License 2.0](LICENSE). Everyone may use, change, share and sell it.

We will not apply for patents on the methods that we developed ourselves and publish in this repository, and should we hold any rights to them, we will not assert them against anyone. This is a promise about our own rights. It is no warranty about the rights of others.
