# Contributing

Thank you for helping. Reports of mistakes, measurements with other cards and PCs, corrections of these texts and code are all welcome.

## Reporting a mistake

Open an [issue](https://github.com/SoakLab/tt-winblas/issues/new/choose). A wrong or inexact result is the most important thing to know about. What helps most is a small program that shows it, and what the library prints with `TT_WINBLAS_VERBOSE=2`.

If the card has stopped answering, save your work first. A card in this state can take the PC down with it when it is reset; switching the PC off and on again is the safe way.

## Building the library

You need Windows 11, Visual Studio 2022 Build Tools with C++, Python 3.11 or later, and a build of [TT-Metalium for Windows](https://github.com/SoakLab/tt-metal/tree/p150-windows/windows) that was made as its instructions say. OpenBLAS comes as `OpenBLAS-VERSION-x64.zip` from its [releases](https://github.com/OpenMathLib/OpenBLAS/releases).

```bat
python src\build.py C:\tt-metal\.build\ttnn C:\openblas\bin\libopenblas.dll
python src\package.py C:\tt-metal C:\openblas C:\tt-winblas
```

The first command makes `build\tt_winblas.dll`, the second the folder that users unpack. The comments at the beginning of both files say more.

## Testing

The programs in `tests` compare every function with the library on the PC. They need NumPy and SciPy, and end with `Test Passed`.

| Program | What it checks |
|---|---|
| `dll_products.py`, `dll_blas.py`, `dll_cblas.py` | products, and all options of the BLAS functions |
| `dll_integers.py` | products of 8-bit whole numbers |
| `dll_lapack.py`, `dll_lapacke.py` | the LAPACK functions |
| `dll_ilp64.py`, `stand_ins.py` | the names for 64-bit integers, and the DLLs with other names |
| `dll_errors.py` | errors of the card in the middle of a calculation. It needs a library built with `test` |
| `python_blas.py`, `python_lapack.py`, `on_card.py`, `edges.py`, `hard_inputs.py` | the package for Python |
| `dll_speed.py`, `dll_lapack_speed.py`, `speed.py` | speed |

Only one program at a time can use the card. When you give a speed, say how many cores your card has and which firmware, because both change it.

## Changes to the code

- Keep a change to one subject, and say in the request what you tested and on which card.
- Take numbers such as core counts from the card and not from a table: they differ between cards and versions of the firmware.
- By sending a change you agree that it is published under the [Apache License 2.0](LICENSE), as section 5 of the license says.
