# Using tt-winblas from your language

You call the functions that you know, and nothing about them is special to a card.

## C and C++

```c
#include <cblas.h>
#include <lapacke.h>

LAPACKE_dgesv(LAPACK_ROW_MAJOR, n, nrhs, a, n, ipiv, b, nrhs);
cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0, a, k, b, n, 0.0, c, n);
```

```bat
cl program.c /I C:\tt-winblas\include C:\tt-winblas\lib\tt_winblas.lib
```

Complex numbers are `_Fcomplex` and `_Dcomplex` in C and `std::complex` in C++. In C++ the compiler warns (C4190) about `lapack_make_complex_float` and `lapack_make_complex_double`: do not call these two there.

With CMake: `find_package(tt_winblas REQUIRED)` and `target_link_libraries(program tt_winblas::tt_winblas)`, and `-DCMAKE_PREFIX_PATH=C:\tt-winblas` when it is configured.

## C#

```csharp
[DllImport("tt_winblas", CallingConvention = CallingConvention.Cdecl)]
static extern int LAPACKE_dgesv(int layout, int n, int nrhs, double[] a, int lda, int[] ipiv, double[] b, int ldb);
```

## Python

```bat
pip install C:\tt-winblas\python\tt_winblas-0.5.0-py3-none-win_amd64.whl
setx TT_WINBLAS_ROOT C:\tt-winblas
```

Programs that use NumPy and SciPy need no change. `a @ b`, `numpy.linalg.solve`, `inv`, `cholesky`, `qr`, `eigh` and `svd`, and the same in SciPy, then use the card for large matrices:

```bat
python -m tt_winblas my_program.py
```

To have this in all programs of this Python or environment, and to end it:

```bat
python -m tt_winblas.glob patch_numpy
python -m tt_winblas.glob unpatch_numpy
```

In a program or a notebook it is `from tt_winblas import patch_numpy; patch_numpy()`, before NumPy is imported. No file of NumPy or SciPy is changed: Windows is given a DLL with the name that they look for. This works with NumPy and SciPy from pip and from conda-forge.

`tt_winblas.blas` and `tt_winblas.lapack` have the functions of `scipy.linalg.blas` and `scipy.linalg.lapack`, with the same names, arguments and results:

```python
from tt_winblas.blas import dgemm
from tt_winblas.lapack import dgesv

c = dgemm(1.0, a, b)
lu, piv, x, info = dgesv(a, b)
```

In an environment of conda you can also exchange the DLLs, as conda-forge itself does to change the BLAS. This way needs no package and no patch. Copy the four DLLs of `C:\tt-winblas\stand-ins\conda` and the two of `C:\tt-winblas\bin` to `Library\bin` of the environment, and set `TT_WINBLAS_ROOT`. Keep the files that you replace; an update of the packages may bring them back. On processors of the Zen 4 and Zen 5 kind the OpenBLAS 0.3.34 of conda-forge for Windows ends programs at present, also without tt-winblas ([issue 196](https://github.com/conda-forge/openblas-feedstock/issues/196)). The one in `C:\tt-winblas\bin` is another build and does not have this error.

## Fortran

```bat
gfortran program.f90 -o program.exe -L C:\tt-winblas\bin -ltt_winblas
```

`dgemm`, `dgesv` and the others are called as always. Integers have 32 bits, the default of the compiler. This was tested with GCC 16.2 from [WinLibs](https://winlibs.com/).

## R

R keeps its BLAS and LAPACK in two DLLs that [can be replaced](https://cran.r-project.org/bin/windows/base/rw-FAQ.html). In `bin\x64` in the folder of R, keep copies of `Rblas.dll` and `Rlapack.dll`, and put those of `C:\tt-winblas\stand-ins\R` in their place. They have no code of their own: Windows takes each function from `tt_winblas.dll`, so `C:\tt-winblas\bin` has to be in `PATH`.

After that `%*%`, `crossprod`, `solve` and `chol` use the card for large matrices, in your scripts and in packages, for example those of Bioconductor. This was tested with R 4.6.2.

## Rust

```rust
extern "C" {
    fn dgesv_(n: *const i32, nrhs: *const i32, a: *mut f64, lda: *const i32, ipiv: *mut i32, b: *mut f64, ldb: *const i32,
              info: *mut i32);
}
```

```bat
rustc -O program.rs -L C:\tt-winblas\lib -l tt_winblas
```

## Products of 8-bit whole numbers

For matrices of `int8` and `uint8`, with a result of `int32` that has no error, for example tables of genotypes, images or counts. In Python it is one function, the same as `MatMulInteger` of ONNX for two matrices:

```python
from tt_winblas.blas import matmul_integer

c = matmul_integer(a, b)          # a @ b
c = matmul_integer(a, b, 128, 0)  # (a - 128) @ b
```

In C it is that of Intel MKL, c = alpha (a + ao) (b + bo) + beta c + oc. With `CblasRowMajor` the numbers of a are `unsigned char` and those of b `signed char`, with `CblasColMajor` the other way round, as in MKL:

```c
#include <cblas.h>
#include <tt_winblas.h>

const int oc = 0;  /* 173 is CblasFixOffset: one number that is added to all of c */
cblas_gemm_s8u8s32(CblasRowMajor, CblasNoTrans, CblasNoTrans, 173, m, n, k, 1, a, k, 0, b, n, 0, 0, c, n, &oc);
```

Fortran has the same as `gemm_s8u8s32`. `dnnl_gemm_u8s8s32` and `dnnl_gemm_s8s8s32` are those of oneDNN, the second one for two matrices of `int8`.

## Products of 16-bit whole numbers

`matmul_integer` also takes matrices of `int16`, for example measurements of sound, of sensors or of medical scanners. The result is `int32` too. What does not fit into it becomes the nearest number that does, so for large numbers choose `alpha` in the C function so that the results get smaller:

```c
short ao = 0, bo = 0;
cblas_gemm_s16s16s32(CblasRowMajor, CblasNoTrans, CblasNoTrans, 173, m, n, k, 1.0f / 65536, a, k, ao, b, n, bo, 0, c, n, &oc);
```

This is the function of Intel MKL. Fortran has it as `gemm_s16s16s32`.

## Products of 32-bit whole numbers

If one of the matrices has another type than `int8`, `uint8` and `int16`, `matmul_integer` returns `int64`. It takes `int64` too, which is what NumPy makes of whole numbers by itself, as long as the values fit into 32 bits. NumPy's own `@` does not use a BLAS library for whole numbers: for two matrices of 1024 x 1024 it takes 3.3 s here, and this function a few milliseconds.

```python
a = np.random.default_rng().integers(-10**6, 10**6, (4000, 4000))
c = matmul_integer(a, a)  # the same as a @ a
```

In C the arguments are those of `cblas_dgemm`: c = alpha a b + beta c, where `alpha` and `beta` are whole numbers, too.

```c
cblas_gemm_s32s32s64(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1, a, k, b, n, 0, c, n);  /* int *a, *b; long long *c; */
```

Fortran has it as `gemm_s32s32s64`. The smaller the numbers, the faster it is: what counts is how many bytes the numbers from the least to the largest one take.

## Other languages

Any language that can call a C function in a DLL can use it. Those that can only pass pointers take the Fortran names, such as `dgemm_`, where every argument is a pointer. Programs with whole numbers of 64 bits find the functions that use the card under names such as `dgemm_64_`.

[`examples`](../tests/clients) has the same small program in C, C#, Visual Basic, Fortran, R, Rust and Python, which were tested on the card, and in Java, Go and Julia, which were not tried yet. Scala and Kotlin call a DLL in the way of Java.
