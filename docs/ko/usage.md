# 언어별로 쓰는 법

알고 있는 함수를 그대로 부르면 됩니다. 카드 때문에 달라지는 것은 없습니다.

## C와 C++

```c
#include <cblas.h>
#include <lapacke.h>

LAPACKE_dgesv(LAPACK_ROW_MAJOR, n, nrhs, a, n, ipiv, b, nrhs);
cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0, a, k, b, n, 0.0, c, n);
```

```bat
cl program.c /I C:\tt-winblas\include C:\tt-winblas\lib\tt_winblas.lib
```

복소수는 C에서는 `_Fcomplex`와 `_Dcomplex`, C++에서는 `std::complex`입니다. C++에서는 `lapack_make_complex_float`와 `lapack_make_complex_double`에 대해 C4190 경고가 나옵니다. C++에서는 이 두 함수를 부르지 마세요.

CMake에서는 `find_package(tt_winblas REQUIRED)`와 `target_link_libraries(program tt_winblas::tt_winblas)`를 쓰고, 설정할 때 `-DCMAKE_PREFIX_PATH=C:\tt-winblas`를 줍니다.

## C#

```csharp
[DllImport("tt_winblas", CallingConvention = CallingConvention.Cdecl)]
static extern int LAPACKE_dgesv(int layout, int n, int nrhs, double[] a, int lda, int[] ipiv, double[] b, int ldb);
```

## 파이썬

```bat
pip install C:\tt-winblas\python\tt_winblas-0.5.0-py3-none-win_amd64.whl
setx TT_WINBLAS_ROOT C:\tt-winblas
```

NumPy와 SciPy를 쓰는 프로그램은 고칠 필요가 없습니다. 아래처럼 실행하면 큰 행렬의 `a @ b`, `numpy.linalg.solve`, `inv`, `cholesky`, `qr`, `eigh`, `svd`와 SciPy의 같은 함수들이 카드를 씁니다.

```bat
python -m tt_winblas my_program.py
```

이 파이썬(또는 이 환경)의 모든 프로그램에서 늘 쓰려면 첫째 줄을, 그만두려면 둘째 줄을 한 번 실행합니다.

```bat
python -m tt_winblas.glob patch_numpy
python -m tt_winblas.glob unpatch_numpy
```

프로그램이나 노트북 안에서는 NumPy를 불러오기 전에 `from tt_winblas import patch_numpy; patch_numpy()`라고 씁니다. NumPy와 SciPy의 파일은 바꾸지 않습니다. 이들이 찾는 이름의 DLL을 윈도우에 먼저 알려 줄 뿐입니다. pip로 설치한 것과 conda-forge에서 설치한 것 모두 됩니다.

`tt_winblas.blas`와 `tt_winblas.lapack`에 `scipy.linalg.blas`, `scipy.linalg.lapack`의 함수가 있습니다. 이름, 인자, 답이 모두 같습니다.

```python
from tt_winblas.blas import dgemm
from tt_winblas.lapack import dgesv

c = dgemm(1.0, a, b)
lu, piv, x, info = dgesv(a, b)
```

conda 환경에서는 DLL을 바꿔 넣어도 됩니다. conda-forge가 계산 라이브러리를 바꿀 때 쓰는 방법이고, 꾸러미도 위의 명령도 필요 없습니다. `C:\tt-winblas\stand-ins\conda`의 DLL 네 개와 `C:\tt-winblas\bin`의 DLL 두 개를 그 환경의 `Library\bin`에 복사하고 `TT_WINBLAS_ROOT`를 정해 둡니다. 원래 파일은 따로 보관하세요. 꾸러미를 업데이트하면 원래 것으로 돌아갈 수 있습니다. Zen 4나 Zen 5 계열 프로세서에서는 지금 conda-forge의 윈도우용 OpenBLAS 0.3.34가 tt-winblas 없이도 프로그램을 죽입니다([196번 글](https://github.com/conda-forge/openblas-feedstock/issues/196)). `C:\tt-winblas\bin`에 든 것은 다르게 만든 파일이라 이 오류가 없습니다.

## 포트란

```bat
gfortran program.f90 -o program.exe -L C:\tt-winblas\bin -ltt_winblas
```

`dgemm`, `dgesv` 같은 함수를 평소처럼 부릅니다. 정수는 컴파일러의 기본인 32비트입니다. [WinLibs](https://winlibs.com/)의 GCC 16.2로 시험했습니다.

## R

R은 BLAS와 LAPACK을 DLL 두 개에 따로 두고 있고, 이것은 [바꿔 넣을 수 있습니다](https://cran.r-project.org/bin/windows/base/rw-FAQ.html). R 폴더의 `bin\x64`에 있는 `Rblas.dll`과 `Rlapack.dll`을 따로 보관하고, 그 자리에 `C:\tt-winblas\stand-ins\R`의 두 파일을 넣습니다. 이 파일들에는 계산 코드가 없고, 윈도우가 `tt_winblas.dll`의 함수로 이어 줍니다. 그래서 `C:\tt-winblas\bin`이 `PATH`에 있어야 합니다.

그다음부터 큰 행렬의 `%*%`, `crossprod`, `solve`, `chol`이 카드를 씁니다. 직접 쓴 스크립트에서도, 바이오컨덕터(생물학용 R 꾸러미 모음) 같은 꾸러미 안에서도 같습니다. R 4.6.2로 시험했습니다.

## 러스트(Rust)

```rust
extern "C" {
    fn dgesv_(n: *const i32, nrhs: *const i32, a: *mut f64, lda: *const i32, ipiv: *mut i32, b: *mut f64, ldb: *const i32,
              info: *mut i32);
}
```

```bat
rustc -O program.rs -L C:\tt-winblas\lib -l tt_winblas
```

## 8비트 정수끼리의 곱

`int8`과 `uint8` 행렬을 곱해 오차가 없는 `int32` 답을 냅니다. 유전자형 표, 이미지, 개수를 센 표 같은 것에 맞습니다. 파이썬에서는 함수 하나이고, ONNX의 `MatMulInteger`를 행렬 두 개에 쓴 것과 같습니다.

```python
from tt_winblas.blas import matmul_integer

c = matmul_integer(a, b)          # a @ b
c = matmul_integer(a, b, 128, 0)  # (a - 128) @ b
```

C에서는 Intel MKL의 함수와 같고, c = alpha (a + ao) (b + bo) + beta c + oc를 계산합니다. MKL처럼 `CblasRowMajor`에서는 a의 숫자가 `unsigned char`, b의 숫자가 `signed char`이고, `CblasColMajor`에서는 그 반대입니다.

```c
#include <cblas.h>
#include <tt_winblas.h>

const int oc = 0;  /* 173은 CblasFixOffset: c 전체에 숫자 하나를 더함 */
cblas_gemm_s8u8s32(CblasRowMajor, CblasNoTrans, CblasNoTrans, 173, m, n, k, 1, a, k, 0, b, n, 0, 0, c, n, &oc);
```

포트란에서는 `gemm_s8u8s32`로 부릅니다. `dnnl_gemm_u8s8s32`와 `dnnl_gemm_s8s8s32`는 oneDNN의 함수이고, 뒤의 것은 두 행렬이 모두 `int8`일 때 씁니다.

## 16비트 정수끼리의 곱

`matmul_integer`에는 `int16` 행렬도 넣을 수 있습니다. 소리, 센서, 의료 촬영 장치에서 잰 값 같은 것에 맞습니다. 답은 여기서도 `int32`입니다. 들어가지 않는 답은 들어가는 수 가운데 가장 가까운 수가 되므로, 숫자가 크면 C 함수의 `alpha`로 답을 작게 만드세요.

```c
short ao = 0, bo = 0;
cblas_gemm_s16s16s32(CblasRowMajor, CblasNoTrans, CblasNoTrans, 173, m, n, k, 1.0f / 65536, a, k, ao, b, n, bo, 0, c, n, &oc);
```

Intel MKL에 있는 함수입니다. 포트란에서는 `gemm_s16s16s32`로 부릅니다.

## 32비트 정수끼리의 곱

두 행렬 가운데 하나라도 `int8`, `uint8`, `int16`이 아니면 `matmul_integer`는 `int64`로 답합니다. 값이 32비트에 들어가기만 하면 `int64` 행렬도 받습니다. NumPy에서 정수 행렬을 그냥 만들면 `int64`가 됩니다. NumPy의 `@`는 정수를 곱할 때 BLAS 라이브러리를 쓰지 않습니다. 그래서 1024 x 1024 행렬 두 개를 곱하는 데 이 PC에서 3.3초가 걸리고, 이 함수는 몇 밀리초면 됩니다.

```python
a = np.random.default_rng().integers(-10**6, 10**6, (4000, 4000))
c = matmul_integer(a, a)  # a @ a와 같은 답
```

C에서는 인자가 `cblas_dgemm`과 같습니다. c = alpha a b + beta c를 계산하고, `alpha`와 `beta`도 정수입니다.

```c
cblas_gemm_s32s32s64(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1, a, k, b, n, 0, c, n);  /* int *a, *b; long long *c; */
```

포트란에서는 `gemm_s32s32s64`로 부릅니다. 숫자가 작을수록 빠릅니다. 가장 작은 숫자부터 가장 큰 숫자까지를 나타내는 데 몇 바이트가 드는지로 정해집니다.

## 다른 언어

DLL 안의 C 함수를 부를 수 있는 언어라면 모두 쓸 수 있습니다. 주소만 넘길 수 있는 언어는 `dgemm_` 같은 포트란 이름을 부르면 됩니다. 이 이름들은 모든 인자를 주소로 받습니다. 64비트 정수를 쓰는 프로그램은 카드를 쓰는 함수들을 `dgemm_64_` 같은 이름으로 부릅니다.

[`examples`](../../tests/clients)에 같은 작은 프로그램이 여러 언어로 있습니다. C, C#, 비주얼 베이식, 포트란, R, 러스트, 파이썬은 카드에서 시험했습니다. 자바, Go, 줄리아는 아직 돌려 보지 않았습니다. 스칼라와 코틀린은 자바와 같은 방식으로 부릅니다.
