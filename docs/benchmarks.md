# Benchmarks

## BLAS and LAPACK, from memory to memory

Measured on 2026-12-28, before version 0.6.0, with one p150a (firmware 19.18, 110 cores that compute, PCIe 4.0 x4), from matrices in the memory of the PC to the result there, so with all transfers. "PC" is OpenBLAS on the same PC (6 cores, 12 threads): version 0.3.34, and the one in SciPy 1.18.1, each with 6 and with 12 threads. Of all runs the fastest is given, for the card and for the PC. Milliseconds, card / PC.

| | FP32 1024 | FP32 2048 | FP32 4096 | FP32 8192 | FP64 1024 | FP64 2048 | FP64 4096 | FP64 8192 |
|---|---|---|---|---|---|---|---|---|
| `gemm` | 2.5 / 3.1 | 8.8 / 26 | 34 / 188 | 146 / 1420 | 5.8 / 6.7 | 18 / 57 | 77 / 392 | 368 / 2896 |
| `symm` | 3.5 / 4.2 | 16 / 23 | 60 / 185 | 240 / 1429 | 8.4 / 5.8 | 30 / 60 | 112 / 360 | 501 / 3172 |
| `syrk` | 3.5 / 2.0 | 13 / 13 | 51 / 126 | 224 / 765 | 7.4 / 3.4 | 26 / 25 | 101 / 185 | 494 / 1548 |
| `syr2k` | 3.5 / 4.8 | 13 / 31 | 66 / 202 | 332 / 1574 | 6.9 / 7.7 | 24 / 49 | 131 / 369 | 748 / 3001 |
| `trmm` | 2.8 / 2.4 | 14 / 14 | 63 / 96 | 265 / 781 | 5.5 / 3.8 | 27 / 24 | 123 / 175 | 594 / 1563 |
| `trsm` | 3.8 / 2.4 | 18 / 15 | 81 / 113 | 341 / 768 | 6.5 / 4.9 | 30 / 29 | 136 / 206 | 686 / 1680 |
| `potrf` | 2 / 4 | 9 / 17 | 40 / 64 | 202 / 401 | 3 / 9 | 16 / 33 | 81 / 115 | 412 / 698 |
| `potrs` | 6 / 6 | 32 / 32 | 119 / 220 | 650 / 2149 | 9 / 9 | 58 / 68 | 267 / 393 | 1526 / 3133 |
| `potri` | 6 / 11 | 23 / 40 | 92 / 155 | 607 / 822 | 9 / 17 | 41 / 66 | 156 / 268 | 829 / 1381 |
| `getrf` | 8 / 8 | 31 / 28 | 115 / 135 | 520 / 862 | 10 / 11 | 32 / 39 | 141 / 233 | 711 / 1642 |
| `getrs` | 6 / 6 | 29 / 30 | 148 / 209 | 680 / 1596 | 8 / 8 | 52 / 54 | 315 / 464 | 1517 / 3311 |
| `gesv` | 13 / 16 | 56 / 69 | 259 / 490 | 1096 / 2354 | 17 / 26 | 102 / 127 | 563 / 840 | 2498 / 5198 |
| `getri` | 8 / 9 | 32 / 50 | 148 / 345 | 619 / 3121 | 10 / 11 | 60 / 88 | 267 / 576 | 1297 / 3987 |
| `geqrf` | 27 / 34 | 93 / 145 | 290 / 783 | 1280 / 4812 | 32 / 38 | 125 / 175 | 568 / 1032 | 2197 / 6566 |
| `orgqr` | 16 / 32 | 55 / 150 | 185 / 783 | 1055 / 6178 | 20 / 36 | 88 / 152 | 414 / 1017 | 2084 / 6577 |
| `ormqr` | 16 / 41 | 55 / 207 | 234 / 1110 | 1170 / 7863 | 20 / 43 | 92 / 243 | 464 / 1400 | 2571 / 11449 |
| `syevd` | 76 / 101 | 243 / 409 | 763 / 2225 | 2554 / 17534 | 114 / 102 | 327 / 520 | 1158 / 3572 | 4669 / 29790 |
| `gesdd` | 142 / 220 | 434 / 1126 | 1410 / 7154 | 5100 / 56355 | 213 / 275 | 658 / 1375 | 2508 / 12002 | 9489 / 102974 |

The BLAS functions were made to use the card at every size here. In normal use the library leaves a call to the PC where that is faster. `syevd` (eigenvalues of a symmetric matrix) and `gesdd` (singular values, job `S`) were measured in normal use and with all vectors.

### Products of 8-bit whole numbers

`gemm_s8u8s32`, measured in the same way. OpenBLAS has no such function, so "PC" is the code of this library for the PC, which uses AVX-512 VNNI on this processor.

| Result, inner size | Card | PC |
|---|---|---|
| 1024 x 1024, 1024 | 1.2 ms | 1.0 ms |
| 2048 x 2048, 2048 | 4.2 ms | 6.9 ms |
| 4096 x 4096, 4096 | 16 ms | 49 ms |
| 8192 x 8192, 8192 | 66 ms | 431 ms |
| 1000 x 1000, 500000 | 176 ms | 436 ms |

Most of the 66 ms is PCIe: the multiplication on the card takes 8.2 ms, which is 135 TOPS (10^12 operations a second). All results are exact.

### Products of 16-bit whole numbers

`gemm_s16s16s32`, measured in the same way. How long the PC takes depends on the numbers: the first time is for numbers up to 400, whose sums fit into 32 bits, the second one for numbers of any size. The card always takes the same time.

| Result, inner size | Card | PC |
|---|---|---|
| 1024 x 1024, 1024 | 2.1 ms | 2.3 / 4.1 ms |
| 2048 x 2048, 2048 | 8.1 ms | 15 / 30 ms |
| 4096 x 4096, 4096 | 33 ms | 129 / 261 ms |
| 8192 x 8192, 8192 | 147 ms | 1035 / 2087 ms |
| 1000 x 1000, 200000 | 158 ms | 386 / 771 ms |

The multiplication on the card takes 32 of the 147 ms, which is 34 TOPS.

### Products of 32-bit whole numbers

`gemm_s32s32s64`, measured in the same way. How long the card takes depends on how many bytes the numbers from the least to the largest one of a matrix take; here both matrices have numbers of the same size. On the PC the first time is for numbers of up to 23 bits, the second one for larger ones.

| Result, inner size | Card, 1 byte | 2 bytes | 3 bytes | 4 bytes | PC |
|---|---|---|---|---|---|
| 1024 x 1024, 1024 | 1.4 ms | 2.2 ms | 2.6 ms | 3.6 ms | 8.2 / 18 ms |
| 2048 x 2048, 2048 | 5.4 ms | 8.9 ms | 11 ms | 16 ms | 67 / 127 ms |
| 4096 x 4096, 4096 | 19 ms | 36 ms | 46 ms | 68 ms | 529 / 1030 ms |
| 8192 x 8192, 8192 | 81 ms | 158 ms | 217 ms | 330 ms | 4346 / 8383 ms |
| 1000 x 1000, 100000 | 59 ms | 141 ms | 176 ms | 204 ms | 846 / 1634 ms |

"PC" is again the code of this library. Without a library for it, products of whole numbers often take much longer: `a @ b` in NumPy 2 takes 3.3 s for 1024 x 1024 numbers of `int64`.

## What PCIe does to these numbers

The p150a supports [PCI Express 5.0 x16](https://docs.tenstorrent.com/aibs/blackhole/specifications.html). In the PC of these measurements it has only PCIe 4.0 x4, because of the slot it is in. This link carries 7.15 GB/s in each direction (measured; 7.88 GB/s in theory), and everything that a function sends and fetches has to go through it. For a product with `gemm`:

| | Measured, PCIe 4.0 x4 | of this, sending and fetching | **Estimate** for PCIe 5.0 x16 |
|---|---|---|---|
| FP32 4096 | 34 ms | 29 ms | about 12 ms |
| FP32 8192 | 146 ms | 114 ms | about 60 ms |
| FP64 4096 | 77 ms | 58 ms | about 35 ms |
| FP64 8192 | 368 ms | 228 ms | about 210 ms |

The last column was calculated and not measured. It assumes that the faster link reaches the same share of its speed in theory, which would be 57 GB/s, and that the driver, TT-Metalium and the card can keep up with it; nobody has tried this here. The time of the calculation on the card stays the same. So does the time in which the PC brings the matrices into the order of the card. It is hidden behind the slow link today and would be the longer part then, so a PC with faster memory would gain more. The factorizations send blocks back and forth many times and would gain too, but we have no estimate for them.

For products of matrices that stay on the card, PCIe makes no difference.

## Products of matrices on the card

Measured on 2026-12-29 with version 0.6.0 and one p150a (firmware 19.18, 110 cores that compute, PCIe 4.0 x4). The numbers are random with a normal distribution. The errors are the largest of 8 rows of the result, compared with a more exact calculation and relative to |A||B|. "PC alone" is NumPy on the same PC (12 logical cores); NumPy has no fast product for FP16, so there it multiplies in FP32 and rounds the result to FP16.

"On the card" is everything from two matrices in the memory of the card to their product there: cutting, multiplying and adding up. Sending and fetching are measured apart, as is usual for graphics cards.

| Size | Type | On the card | Sending one matrix | Fetching the product | From NumPy to NumPy | PC alone | Error, card | Error, PC |
|---|---|---|---|---|---|---|---|---|
| 1024 | FP16 | 0.23 ms, 9.3 TFLOPS | 1.1 ms | 0.9 ms | 2.2 ms | 12.1 ms | 1.1e-4 | 4.9e-5 |
| 2048 | FP16 | 0.48 ms, 35.8 TFLOPS | 2.8 ms | 2.9 ms | 7.1 ms | 59 ms | 6.5e-5 | 4.7e-5 |
| 4096 | FP16 | 1.79 ms, 76.9 TFLOPS | 9.9 ms | 9.6 ms | 29 ms | 378 ms | 4.5e-5 | 2.4e-5 |
| 8192 | FP16 | 10.6 ms, 104 TFLOPS | 42.5 ms | 35.8 ms | 114 ms | 2332 ms | 3.5e-5 | 2.4e-5 |
| 1024 | FP32 | 0.39 ms, 5.5 TFLOPS | 0.7 ms | 1.5 ms | 2.8 ms | 5.2 ms | 1.0e-7 | 1.1e-7 |
| 2048 | FP32 | 1.01 ms, 17.0 TFLOPS | 2.5 ms | 5.2 ms | 9.2 ms | 34 ms | 6.6e-8 | 8.2e-8 |
| 4096 | FP32 | 4.59 ms, 29.9 TFLOPS | 9.8 ms | 16.6 ms | 36 ms | 228 ms | 5.4e-8 | 6.4e-8 |
| 8192 | FP32 | 29.7 ms, 37.0 TFLOPS | 38.8 ms | 69.2 ms | 153 ms | 1777 ms | 4.0e-8 | 3.4e-8 |
| 1024 | FP64 | 2.07 ms, 1.0 TFLOPS | 1.4 ms | 2.7 ms | 6.0 ms | 10.2 ms | 1.2e-17 | 2.1e-16 |
| 2048 | FP64 | 4.45 ms, 3.9 TFLOPS | 5.0 ms | 9.7 ms | 20 ms | 62 ms | 1.0e-16 | 1.7e-16 |
| 4096 | FP64 | 21.5 ms, 6.4 TFLOPS | 19.4 ms | 35.6 ms | 85 ms | 511 ms | 9.8e-17 | 1.1e-16 |
| 8192 | FP64 | 132 ms, 8.3 TFLOPS | 77.6 ms | 149 ms | 385 ms | 3903 ms | 6.5e-17 | 6.8e-17 |

FP16 with `exact=True`:

| Size | On the card | Error, card | Error, PC |
|---|---|---|---|
| 1024 | 0.33 ms, 6.4 TFLOPS | 4.9e-5 | 4.9e-5 |
| 2048 | 0.90 ms, 19.0 TFLOPS | 4.9e-5 | 4.7e-5 |
| 4096 | 3.71 ms, 37.1 TFLOPS | 2.5e-5 | 2.4e-5 |
| 8192 | 22.1 ms, 49.7 TFLOPS | 2.4e-5 | 2.4e-5 |

### What version 0.6.0 made faster

Version 0.5.0 and version 0.6.0 by turns on the same card (110 cores that compute, firmware 19.18), on the card as above, the shorter time of two runs:

| Type | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|
| FP32 | 0.53 → 0.39 ms, **1.4x** | 1.28 → 1.01 ms, **1.3x** | 5.46 → 4.59 ms, **1.2x** | 32.1 → 29.7 ms, **1.1x** |
| FP16, `exact=True` | 0.65 → 0.33 ms, **2.0x** | 1.15 → 0.90 ms, **1.3x** | 4.34 → 3.71 ms, **1.2x** | 24.4 → 22.1 ms, **1.1x** |
| FP16 | 0.27 → 0.23 ms, **1.2x** | 0.55 → 0.48 ms, **1.1x** | 1.81 → 1.79 ms | 10.5 → 10.6 ms |
| FP64 | 1.85 → 2.07 ms | 4.65 → 4.45 ms | 21.4 → 21.5 ms | 144 → 132 ms, **1.1x** |

At 512 x 512 an FP32 product takes 0.24 instead of 0.44 ms, **1.8x**. FP64 at 1024 differs more from run to run than between the versions: in three more runs of 200 products each, the median was between 1.8 and 2.7 ms with 0.5.0, and between 2.0 and 2.1 ms with 0.6.0.

From memory to memory the calls of the DLL take about the same time as before, because most of it is PCIe: an FP32 product of 8192 x 8192 took 144 ms with 0.6.0 and 146 ms with 0.5.0. [What was changed](details.md#10-moving-the-data).

### Inputs that are hard to multiply exactly

The card first measures how the sizes of the numbers are spread. From that it chooses how many slices to use, and brings columns of the left and rows of the right matrix to one size where that helps. Errors at 1024, measured as above:

| Matrices | FP32, card | FP32, PC | FP64, card | FP64, PC |
|---|---|---|---|---|
| sizes from 2^-8 to 2^8 within a row | 3.7e-8 | 6.2e-7 | 6.8e-17 | 1.3e-15 |
| sizes from 2^-40 to 2^40 within a row | 5.7e-8 | 4.2e-7 | 1.1e-16 | 1.6e-15 |
| columns from 2^-90 to 2^90, rows of the other matrix the other way round | 8.9e-9 | 1.5e-7 | 2.1e-17 | 2.4e-16 |
| 3% of the numbers are not 0 | 5.9e-8 | 1.0e-7 | 1.1e-16 | 2.1e-16 |
| a matrix times its transpose | 1.4e-7 | 6.6e-7 | 6.9e-17 | 1.0e-15 |
| Hilbert matrix | 5.9e-8 | 1.2e-6 | 1.1e-16 | 3.3e-15 |

### Fewer products where the numbers allow it

An FP64 product takes 45 products of slices when that is exact enough, otherwise 55, and 78 for numbers that differ much in size within a row. Slices that are zero in the whole matrix are left out, which makes matrices of small integers much faster. At 4096, multiplying and adding up without the cutting:

| FP64 numbers | Products of slices | Time |
|---|---|---|
| all 53 bits in use | 55 | 17.2 ms |
| integers of 32 bits | 35 | 11.7 ms |
| integers from -1000 to 1000 | 4 | 2.9 ms |
| integers from -9 to 9 | 1 | 2.0 ms |

### Matrices larger than the memory of the card: 48 GiB

The product of two FP32 matrices of 65536 x 65536. Each takes 16 GiB, so the two and the result are 48 GiB, and the card has 30.3 GiB to use. The matrices are divided and sent one piece after the other, so that what is on the card at a time fits.

| | |
|---|---|
| Time | 45.4 s, from inputs in files until all of the result is in the memory of the PC |
| Speed | 12.4 TFLOPS, with all transfers and the cutting into slices |
| Error of 8 rows | 3.4e-8 at most, median 2.6e-9 |
| All 4.3 billion numbers | pass a check that compares C x with A (B x) |

"Exact" here means as exact as a product in FP32 on a PC, not the same to the last bit. The check of all numbers finds one that is off by more than the rounding errors of its whole row together (about 0.3 here, where a typical number of the result is 255).

To run it yourself you need 32 GiB on a disk and about 30 GiB of free memory:

```bat
python tests\huge.py make C:\big 65536
python tests\huge.py run C:\big 65536
```
