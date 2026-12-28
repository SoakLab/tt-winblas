# SPDX-License-Identifier: Apache-2.0
"""The first steps of tt_winblas.dll on a card, each of them small: dll_steps.py open | (s|d) M N K

Meant to be run with TT_METAL_WATCHER, which stops a core before it reads or writes a wrong place."""

import sys
import time

import numpy as np

from dll_products import LIMITS, gemm, host, matrix, ours

start = time.perf_counter()
if not ours.tt_winblas_open():
    sys.exit("the card could not be opened")
print(f"opened in {time.perf_counter() - start:.1f} s", flush=True)
if sys.argv[1] != "open":
    kind, (m, n, k) = sys.argv[1], map(int, sys.argv[2:5])
    rng = np.random.default_rng(1)
    a, b, c = matrix(rng, m, k, kind), matrix(rng, k, n, kind), matrix(rng, m, n, kind)
    right = c.copy(order="F")
    gemm(ours, kind, b"N", b"N", m, n, k, 1.0, a, b, 0.0, c)
    if not ours.tt_winblas_open():
        sys.exit("the card had an error during the product")
    exact = a.astype(np.longdouble) @ b.astype(np.longdouble)
    error = float(np.max(np.abs(c - exact)) / (np.linalg.norm(a, 2) * np.linalg.norm(b, 2)))
    print(f"{kind}gemm {m}x{k}x{n}: error {error:.1e}", flush=True)
    if not error < LIMITS[kind]:
        sys.exit("WRONG")
ours.tt_winblas_close()
print("closed\nTest Passed", flush=True)
