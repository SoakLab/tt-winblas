# SPDX-License-Identifier: Apache-2.0
"""How long the first call for a size takes, once other sizes have been there: dll_first.py [s] [d]"""

import os
import sys
import time

import numpy as np

os.environ.setdefault("TT_WINBLAS_VERBOSE", "0")
os.environ.setdefault("TT_WINBLAS_CARD", "auto")
from dll_blas import TYPES, call  # noqa: E402
from dll_lapack import card, pc  # noqa: E402
from dll_lapack_speed import matrix  # noqa: E402
from dll_products import ours  # noqa: E402
from dll_speed import on_host  # noqa: E402

for t in [x for x in sys.argv[1:] if x in TYPES] or ["s", "d"]:
    one, zero = np.array(1, TYPES[t]), np.array(0, TYPES[t])
    for name, sizes in (("gemm", (2048, 2000, 2100, 2200, 3000, 4000)), ("getrf", (2048, 2000, 3000, 3100, 4000))):
        row = []
        for n in sizes:
            a, times = matrix(t, n), []
            b, c, pivots = a[::-1].copy(order="F"), np.zeros_like(a), np.zeros(n, np.int32)
            for f, g in ((call, card), (call, card), (call, card), (on_host, pc)):
                c[...] = a
                start = time.perf_counter()
                if name == "gemm":
                    f(t + "gemm", b"N", b"N", n, n, n, one, a, n, b, n, zero, c, n)
                else:
                    g(t + "getrf", n, n, c, n, pivots)
                times.append((time.perf_counter() - start) * 1e3)
            row.append(f"{n}: {times[0]:.0f} {times[1]:.0f} {times[2]:.0f} / {times[3]:.0f}")
        print(f"{t}{name}, ms for the 1st 2nd 3rd call / PC:  " + " | ".join(row), flush=True)
if not ours.tt_winblas_open():
    sys.exit("the card had an error")
ours.tt_winblas_close()
print("Test Passed")
