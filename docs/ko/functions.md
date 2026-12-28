# 함수와 설정

## 어떤 함수가 카드를 쓰나

| 함수 | 형식 | 계산하는 곳 |
|---|---|---|
| `gemm`, `symm`, `hemm`, `syrk`, `herk`, `syr2k`, `her2k`, `trmm`, `trsm` | s, d, c, z | 카드 |
| `potrf`, `potrs`, `posv`, `potri`, `lauum` (촐레스키 분해) | s, d, c, z | 곱하기는 카드, 작은 조각은 PC |
| `getrf`, `getrs`, `gesv`, `getri` (LU 분해) | s, d, c, z | 곱하기는 카드, 작은 조각은 PC |
| `geqrf`, `orgqr`, `ormqr`, `ungqr`, `unmqr`, `gels` (QR 분해, 최소제곱) | s, d, c, z | 곱하기는 카드, 작은 조각은 PC |
| `trtri`, `trtrs` (삼각 행렬) | s, d, c, z | 곱하기는 카드, 작은 조각은 PC |
| `syev`, `syevd`, `syevr`, `heev`, `heevd`, `heevr` (대칭·에르미트 행렬의 고윳값) | s, d, c, z | 곱하기는 카드, 중간의 폭이 좁은 행렬은 PC |
| `gesdd`, `gesvd` (특잇값) | s, d, c, z | 곱하기는 카드, 중간의 폭이 좁은 행렬은 PC |
| `gemm_s8u8s32`, `dnnl_gemm_u8s8s32`, `dnnl_gemm_s8s8s32` (8비트 정수끼리의 곱. Intel MKL과 oneDNN에서 쓰는 이름) | int8, uint8, 결과는 int32 | 카드 |
| `gemm_s16s16s32` (16비트 정수끼리의 곱. Intel MKL에서 쓰는 이름) | int16, 결과는 int32 | 카드 |
| `gemm_s32s32s64` (32비트 정수끼리의 곱. MKL에는 없는 함수이고, 이름은 MKL의 방식을 따랐습니다) | int32, 결과는 int64 | 카드 |
| s, d, `gemm_s8u8s32`, `gemm_s16s16s32`의 `gemm_pack_get_size`, `gemm_pack`, `gemm_compute` (여러 번 쓸 행렬을 미리 정리해 두고 곱하기. Intel MKL에서 쓰는 이름) | FP32, FP64, int8, uint8, int16 | 카드 |
| BLAS와 LAPACK의 나머지 함수 모두. 대칭이 아닌 행렬의 고윳값(`geev`)과 행렬 두 개로 푸는 고윳값(`sygvd`)도 여기 | 모두 | PC |

s는 FP32, d는 FP64이고 c와 z는 그 복소수입니다. 함수마다 포트란용 이름(`dgemm_`)과 C용 이름(`cblas_dgemm`, `LAPACKE_dgetrf`)이 있습니다. 행렬의 크기는 32비트 정수로 넘기고, MKL의 LP64와 같습니다.

BLAS에는 정수끼리 곱하는 함수가 없습니다. 그래서 앞의 네 함수는 [MKL](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/cblas-gemm-integer.html)과 [oneDNN](https://uxlfoundation.github.io/oneDNN/group_dnnl_api_blas.html)에 있는 것과 이름도 인자도 같습니다. `gemm_s32s32s64`의 인자는 `dgemm`과 같습니다. 답에는 오차가 없습니다(16비트는 안쪽 길이 100만까지, 나머지는 길이와 상관없이). `alpha`나 `beta`가 정수가 아닐 때만 결과를 가장 가까운 정수로 반올림하고, 정해진 32비트나 64비트에 들어가지 않는 결과는 들어가는 수 가운데 가장 가까운 수가 됩니다. 부르는 법: [8비트](usage.md#8비트-정수끼리의-곱), [16비트](usage.md#16비트-정수끼리의-곱), [32비트](usage.md#32비트-정수끼리의-곱).

이름에 `pack`과 `compute`가 있는 함수는 MKL에 맞춰 만든 프로그램이 그대로 돌도록 넣은 것입니다. 정리된 행렬은 PC 메모리에 정해진 순서로 놓인 행렬입니다. 곱하는 시간은 `gemm`과 같고, 곱할 때마다 카드로 보냅니다.

라이브러리는 부를 때마다 행렬을 보내고 답을 받는 시간까지 넣어 카드가 더 빠를지 어림합니다. 그래서 작은 계산은 PC가 합니다. 카드에 맞지 않는 행렬도 PC가 합니다. 무한대나 NaN이 많은 행렬, 숫자들의 크기가 너무 달라서 카드가 PC보다 덜 정확해질 행렬이 그렇습니다. 삼각 행렬이나 띠 행렬처럼 0이 무늬를 이룬 행렬을 `gemm`에 넣을 때도 여기에 듭니다.

## 설정

| 환경 변수 | |
|---|---|
| `TT_WINBLAS_CARD` | `auto`: 큰 계산은 카드에서(기본). `never`: 모두 PC에서. `always`: 작은 계산도 카드에서 |
| `TT_WINBLAS_VERBOSE` | `1`: 부를 때마다 걸린 시간과 계산한 곳을 표준 오류로 한 줄씩 알림. `2`: 라이브러리가 안에서 스스로 부른 것까지 알림 |
| `TT_WINBLAS_ROOT` | 설치한 폴더. DLL을 다른 곳에 복사해 쓸 때 정합니다 |
| `OPENBLAS_NUM_THREADS` | PC에서 쓸 스레드 수 |

`tt_winblas.h`에는 이 라이브러리만의 함수가 네 개 있습니다. 부르지 않아도 됩니다. `tt_winblas_prepare()`는 `tt_winblas_check.exe`처럼 카드에서 돌 프로그램을 미리 만들고, `tt_winblas_open()`은 카드를 바로 열고, `tt_winblas_close()`는 다른 프로그램이 쓸 수 있게 카드를 놓아주고, `tt_winblas_use_device(1)`은 두 번째 카드를 고릅니다.

## 알아 둘 것

- 카드는 한 번에 한 프로그램만 쓸 수 있습니다. 이 라이브러리는 첫 번째 큰 계산 때 카드를 열고, 프로그램이 끝날 때나 `tt_winblas_close()`를 부를 때 닫습니다. 한 프로그램 안에서 TT-NN도 쓴다면 한쪽을 닫은 뒤에 다른 쪽을 여세요.
- 여러 스레드가 동시에 불러도 됩니다. 카드는 그 일을 하나씩 차례로 합니다.
- 답은 PC와 비슷하게 정확하지만 마지막 비트까지 같지는 않습니다. 고윳값과 특잇값은 [오차를 잰 표](details.md#고윳값과-특잇값)가 있습니다.
- `syevr`은 고유 벡터를 몇 개만 원해도 모두 계산합니다. 앞 단계의 일이 몇 개를 원하든 같기 때문입니다.
- Zen 4나 Zen 5 계열 프로세서에서 `OPENBLAS_CORETYPE`을 `Haswell`이나 `Zen`으로 정하지 마세요. OpenBLAS 0.3.34에는 이때 프로그램이 죽는 [오류](https://github.com/OpenMathLib/OpenBLAS/issues/6013)가 있습니다. 이 변수를 정하지 않으면 OpenBLAS가 알맞은 것을 스스로 고릅니다.
- 카드가 오류를 내면 표준 오류로 알리고, 그 뒤로는 카드를 건드리지 않고 모두 PC가 계산합니다. 아직 필요한 숫자 위에 답을 쓰던 중이었다면(`beta`가 0이 아닐 때) 답은 NaN이 됩니다. 틀린 숫자가 답으로 나오지는 않습니다. 정수끼리의 곱은 빠진 부분을 PC가 마저 계산합니다.
