# SPDX-License-Identifier: Apache-2.0
"""The same as client.c in Python: python client.py [equations]. It needs the package tt_winblas and TT_WINBLAS_ROOT."""

import sys

import numpy as np

from tt_winblas.blas import dgemm, matmul_integer
from tt_winblas.lapack import dgesv

n, nrhs = int(sys.argv[1]) if len(sys.argv) > 1 else 2000, 100
rng = np.random.default_rng(1)
a, b = rng.random((n, n)) - 0.5, rng.random((n, nrhs)) - 0.5
_, _, x, info = dgesv(a, b)
largest = abs(dgemm(1.0, a, x) - b).max()
print(f"Python: info {info}, largest residual {largest:.1e}")
if info or not largest < 1e-6:
    sys.exit(1)
a, b = rng.integers(0, 256, (n, n), np.uint8), rng.integers(-128, 128, (n, nrhs), np.int8)
if not np.array_equal(matmul_integer(a, b, 128), (a - 128.0) @ b):
    print("WRONG: a product of 8-bit whole numbers")
    sys.exit(1)
a = rng.integers(-400, 400, (n, n), np.int16)
if not np.array_equal(matmul_integer(a, a), a.astype(float) @ a):
    print("WRONG: a product of 16-bit whole numbers")
    sys.exit(1)
a = rng.integers(-(2**20), 2**20, (n, n))
if not np.array_equal(matmul_integer(a, a), a.astype(float) @ a):
    print("WRONG: a product of 32-bit whole numbers")
    sys.exit(1)
print("Test Passed")
