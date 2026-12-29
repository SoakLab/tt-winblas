<div align="center">

# tt-winblas

**윈도우용 Tenstorrent 카드 BLAS, LAPACK**

[![Release](https://img.shields.io/github/v/release/SoakLab/tt-winblas?include_prereleases)](https://github.com/SoakLab/tt-winblas/releases)
[![Platform](https://img.shields.io/badge/platform-Windows%2011%20x64-0078D4)](https://github.com/SoakLab/tt-wind)
[![Card](https://img.shields.io/badge/card-Tenstorrent%20Blackhole%20p150a-6a4ce2)](https://github.com/SoakLab/tt-wind)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[설치](#설치) | [바로 써 보기](#바로-써-보기) | [벤치마크](docs/ko/benchmarks.md) | [문서](#문서) | [배포 파일](https://github.com/SoakLab/tt-winblas/releases) | [English](README.md)

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmark-ko-dark.svg">
    <img alt="8192 x 8192 FP64 계산이 PC보다 몇 배 빠른가" src="docs/images/benchmark-ko-light.svg" width="700">
  </picture>
</p>

tt-winblas는 OpenBLAS나 Intel MKL 같은 **윈도우 11용** 행렬 계산 라이브러리입니다. `tt_winblas.dll` 안에 BLAS와 LAPACK의 함수가 표준 이름으로 들어 있습니다. 큰 행렬은 Tenstorrent Blackhole 카드(p150a)에서, 나머지는 함께 들어 있는 OpenBLAS가 PC에서 계산합니다.

텐스토렌트(Tenstorrent) 카드에 맞게 자체 개발한 라이브러리입니다. 계산하는 방법은 [정확하게 곱하는 방법](docs/ko/method.md)에 적었고, 그대로 다시 만들 수 있을 만큼 자세한 내용과 여러 변형은 [자세한 방법](docs/ko/details.md)에 있습니다.

- **쓰던 프로그램을 그대로 씁니다.** NumPy와 SciPy를 쓰는 프로그램은 고칠 것이 없고, 다른 프로그램은 쓰던 라이브러리 대신 이것을 연결하면 됩니다.
- **표준 함수가 모두 있습니다.** BLAS, CBLAS, LAPACK, LAPACKE의 함수이고, 실수와 복소수가 됩니다.
- **PC만큼 정확합니다.** 카드의 곱셈기는 한 번에 몇 비트만 곱하지만, 답은 FP32와 FP64에 맞게 나옵니다.
- **8비트, 16비트, 32비트 정수끼리도 곱합니다.** 답에 오차가 없고, 8비트와 16비트는 Intel MKL과 oneDNN에서 쓰는 이름 그대로 부릅니다.
- **언제나 답이 나옵니다.** 작은 계산은 PC가 하고, 카드가 없으면 모두 PC가 합니다.

> [!NOTE]
> Tenstorrent의 공식 제품이 아닙니다. 윈도우 드라이버 [tt-wind](https://github.com/SoakLab/tt-wind)가 필요하고, 리눅스에서는 돌려 보지 않았습니다. AI 모델을 돌리거나 카드용 프로그램을 직접 짜려면 [무엇이 필요한가요](https://github.com/SoakLab/tt-wind/blob/p100-p150/docs/which.ko.md)를 보세요.

> [!WARNING]
> 개발 중이던 2026년 12월 28일에 카드가 응답을 멈춘 뒤 PC가 갑자기 다시 켜진 일이 한 번 있었습니다. 유력한 원인은 공개하기 전에 고쳤고 그 뒤로는 같은 일이 없었지만, 원인이 확정된 것은 아닙니다. 계산을 돌리기 전에 하던 작업을 저장해 두세요. 카드가 응답을 멈추면 카드를 초기화하지 말고 PC 전원을 완전히 껐다 켜세요.

## 벤치마크

p150a 한 장(PCIe 4.0 x4)과 코어 6개인 PC의 OpenBLAS를 견준 값입니다. PC 메모리에서 시작해 PC 메모리에 답이 놓일 때까지라서, 행렬을 카드로 보내고 받는 시간이 들어 있습니다.

| 8192 x 8192 | FP32: 카드 / PC | FP64: 카드 / PC |
|---|---|---|
| 행렬 곱 (`gemm`) | 0.15초 / 1.42초, **9.7배** | 0.37초 / 2.90초, **7.9배** |
| 특잇값과 그 벡터 (`gesdd`) | 5.10초 / 56.35초, **11.1배** | 9.49초 / 102.97초, **10.9배** |
| 고윳값과 고유 벡터(대칭 행렬) (`syevd`) | 2.55초 / 17.53초, **6.9배** | 4.67초 / 29.79초, **6.4배** |
| 역행렬(LU 분해한 뒤) (`getri`) | 0.62초 / 3.12초, **5.0배** | 1.30초 / 3.99초, **3.1배** |
| QR 분해 (`geqrf`) | 1.28초 / 4.81초, **3.8배** | 2.20초 / 6.57초, **3.0배** |
| LU 분해 (`getrf`) | 0.52초 / 0.86초, **1.7배** | 0.71초 / 1.64초, **2.3배** |
| 연립방정식 (`gesv`) | 1.10초 / 2.35초, **2.1배** | 2.50초 / 5.20초, **2.1배** |
| 촐레스키 분해 (`potrf`) | 0.20초 / 0.40초, **2.0배** | 0.41초 / 0.70초, **1.7배** |

**PCIe 때문에 느려진 값입니다.** 카드는 PCIe 5.0 x16을 지원하지만 이 PC에는 PCIe 4.0 x4로 연결되어 있습니다. 행렬 곱에 걸린 시간 가운데 FP32는 78%, FP64는 62%가 보내고 받는 시간입니다. PCIe 5.0 x16이라면 FP32는 0.06초, FP64는 0.21초쯤으로 **추정**합니다. 잰 값이 아닙니다. [추정한 방법](docs/ko/benchmarks.md#pcie가-이-숫자들에-주는-영향).

행렬을 카드에 미리 올려 두면 8192 x 8192 곱하기가 FP16은 104 TFLOPS, FP32는 37 TFLOPS, FP64는 8.3 TFLOPS입니다. 같은 크기의 8비트 정수 행렬은 PC 메모리에서 시작해 답을 받을 때까지 0.066초 걸리고, PC만 쓰면 0.43초입니다. 16비트 정수 행렬은 0.15초이고, PC만 쓰면 1.0~2.1초입니다. 32비트 정수 행렬은 0.33초이고, PC만 쓰면 8.4초입니다. [모든 함수와 크기](docs/ko/benchmarks.md), [곱하기의 오차](docs/ko/benchmarks.md#카드-위의-행렬끼리-곱하기).

## 설치

1. 드라이버를 설치합니다: [윈도우용 tt-wind](https://github.com/SoakLab/tt-wind/releases).
2. [배포 페이지](https://github.com/SoakLab/tt-winblas/releases)의 `tt-winblas-0.6.0-windows-x64.zip`을 원하는 폴더에 풉니다. 예: `C:\tt-winblas`. 파이썬도 컴파일러도 필요 없습니다.
3. `C:\tt-winblas\bin\tt_winblas_check.exe`를 한 번 실행합니다. 카드에서 돌 프로그램들을 만들고(1분쯤) 연립방정식을 하나 풀어 봅니다. `Test Passed`로 끝나면 됩니다.

| 폴더 | 들어 있는 것 |
|---|---|
| `bin` | `tt_winblas.dll`과 `tt_winblas_host.dll`(OpenBLAS). 둘은 늘 같이 있어야 합니다 |
| `lib`, `include` | 연결용 `tt_winblas.lib`, CMake용 파일, `cblas.h`, `lapacke.h` 같은 헤더 |
| `tt_winblas_runtime` | 카드에서 돌 프로그램을 만드는 데 필요한 파일 |
| `python` | 파이썬용 꾸러미 |
| `examples` | 같은 작은 프로그램을 여러 언어로 쓴 예제 |

두 DLL이 프로그램 옆에 있거나 `C:\tt-winblas\bin`이 `PATH`에 있으면 프로그램이 라이브러리를 찾습니다. DLL을 다른 곳에 복사해 쓸 때는 환경 변수 `TT_WINBLAS_ROOT`를 `C:\tt-winblas`로 정해 주세요. 그래야 `tt_winblas_runtime`을 찾습니다.

카드에서 돌 프로그램은 `%LOCALAPPDATA%\tt_winblas`에 저장됩니다. 3번을 건너뛰면 어떤 계산이 처음 필요로 할 때 그때그때 만들기 때문에, 그 계산이 몇 초 더 걸립니다.

## 바로 써 보기

**파이썬**: NumPy나 SciPy를 쓰는 프로그램을 고치지 않고 돌립니다.

```bat
pip install C:\tt-winblas\python\tt_winblas-0.6.0-py3-none-win_amd64.whl
setx TT_WINBLAS_ROOT C:\tt-winblas
python -m tt_winblas my_program.py
```

`setx`로 정한 것은 그 뒤에 새로 연 명령 창부터 적용됩니다.

**C와 C++**

```c
#include <cblas.h>

cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0, a, k, b, n, 0.0, c, n);
```

```bat
cl program.c /I C:\tt-winblas\include C:\tt-winblas\lib\tt_winblas.lib
```

C#, 러스트, CMake와 다른 언어는 [언어별로 쓰는 법](docs/ko/usage.md)에 있습니다.

## 문서

| | |
|---|---|
| [언어별로 쓰는 법](docs/ko/usage.md) | C, C++, C#, 파이썬, 러스트와 다른 언어 |
| [함수와 설정](docs/ko/functions.md) | 카드를 쓰는 함수, 환경 변수, 알아 둘 것 |
| [벤치마크](docs/ko/benchmarks.md) | 모든 함수와 크기의 속도, 오차, 48 GiB 행렬 |
| [카드에 올려 둔 행렬](docs/ko/matrices.md) | 매번 보내지 않고 파이썬에서 곱하기, FP16 |
| [정확하게 곱하는 방법](docs/ko/method.md) | 원리와 [더 긴 설명(영어)](docs/method.md) |
| [자세한 방법](docs/ko/details.md) | 모든 규칙과 식, TT-NN과 TT-Metalium에서 쓰는 방식, 여러 변형 |
| [바뀐 점](CHANGELOG.md) | 판마다 새로워진 것(영어) |

## 참여하기

고친 점, 다른 카드로 옮긴 것, 잘못을 찾은 것 모두 환영합니다. 빌드하고 시험하는 법은 [CONTRIBUTING.md](CONTRIBUTING.md)(영어)에 있습니다.

## 열린 수학, 열린 계산

더 빠르고 정확한 수치 연산 기술은 누구나 자유롭게 사용할 수 있어야 합니다. 이 저장소에 공개한 자체 개발 부분은 누구나 자유롭게 쓸 수 있으며, 이에 대한 특허 독점권을 추구하지 않습니다.

이 기술이 사람을 살리고 돕는 데 쓰이기를 바랍니다. 다음 일에는 쓰지 말아 주세요.

- 핵무기, 생물 무기, 화학 무기 같은 대량 살상 무기를 만드는 일
- 사람을 공격하거나 해치기 위한 인공지능을 연구하고 만드는 일
- 그 밖에 사람을 해치는 일

이것은 부탁이며 라이선스의 조건이 아닙니다. 쓰임을 제한하는 조건을 넣으면 오픈소스가 아니게 되기 때문입니다. 나라마다 정한 법과 수출 규제는 쓰는 사람이 지켜야 합니다.

이 프로그램은 핵 시설, 항공, 의료 장비처럼 고장이 나면 사람이 다칠 수 있는 곳에 쓰도록 만들거나 시험하지 않았습니다.

## 라이선스

[Apache License 2.0](LICENSE)입니다. 누구나 쓰고, 고치고, 나눠 주고, 팔 수 있습니다.

이 저장소에 공개한 자체 개발 방법에 특허를 내지 않으며, 권리가 생기더라도 누구에게도 행사하지 않습니다. 이 약속은 우리 권리에 관한 것이고, 다른 사람의 권리까지 보증하지는 않습니다.
