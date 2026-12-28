# SPDX-License-Identifier: Apache-2.0
"""An ordinary program that knows nothing of tt-winblas: python -m tt_winblas numpy_unchanged.py [size]"""

import sys

import numpy as np
import scipy.linalg

n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
rng = np.random.default_rng(1)
a, b = rng.standard_normal((n, n)), rng.standard_normal((n, 50))
s = a @ a.T + n * np.eye(n)
x, l = np.linalg.solve(a, b), np.linalg.cholesky(s)
q, r = np.linalg.qr(a[:, : n // 2])
errors = {
    "numpy.linalg.solve": abs(a @ x - b).max(),
    "numpy.linalg.cholesky": abs(l @ l.T - s).max() / n,
    "numpy.linalg.qr": abs(q @ r - a[:, : n // 2]).max(),
    "scipy.linalg.solve": abs(a @ scipy.linalg.solve(a, b) - b).max(),
    "scipy.linalg.eigvalsh": abs(scipy.linalg.eigvalsh(s[:300, :300]).sum() - np.trace(s[:300, :300])) / n,
}
for name, error in errors.items():
    print(f"{name}: {error:.1e}")
if not max(errors.values()) < 1e-6:
    sys.exit("something is wrong")
print("Test Passed")
