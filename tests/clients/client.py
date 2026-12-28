# SPDX-License-Identifier: Apache-2.0
"""The same as client.c in Python: python client.py [equations]. It needs the package tt_winblas and TT_WINBLAS_ROOT."""

import sys

import numpy as np

from tt_winblas.blas import dgemm
from tt_winblas.lapack import dgesv

n, nrhs = int(sys.argv[1]) if len(sys.argv) > 1 else 2000, 100
rng = np.random.default_rng(1)
a, b = rng.random((n, n)) - 0.5, rng.random((n, nrhs)) - 0.5
_, _, x, info = dgesv(a, b)
largest = abs(dgemm(1.0, a, x) - b).max()
print(f"Python: info {info}, largest residual {largest:.1e}")
if info or not largest < 1e-6:
    sys.exit(1)
print("Test Passed")
