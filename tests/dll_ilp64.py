# SPDX-License-Identifier: Apache-2.0
"""What libblastrampoline, through which Julia calls BLAS, asks a library with whole numbers of 64 bits: dll_ilp64.py
https://github.com/JuliaLinearAlgebra/libblastrampoline/blob/main/src/autodetection.c"""

import ctypes
import os
import sys

import numpy as np

os.environ.setdefault("TT_WINBLAS_CARD", "never")
from dll_products import ours  # noqa: E402

Big = ctypes.c_int64


class Single(ctypes.Structure):
    _fields_ = [("real", ctypes.c_float), ("imaginary", ctypes.c_float)]


class Double(ctypes.Structure):
    _fields_ = [("real", ctypes.c_double), ("imaginary", ctypes.c_double)]


at = lambda x: ctypes.c_void_p(x.ctypes.data)
number = lambda x: ctypes.byref(Big(x))
results = {}

ours.isamax_64_.restype = Big
x = np.array([1, 2, 1], np.float32)
results["a length that is negative with 64 bits and 3 with 32"] = ours.isamax_64_(number(-0x100000000 + 3), at(x), number(1)) == 0
results["isamax"] = ours.isamax_64_(number(3), at(x), number(1)) == 2
info, a = Big(0), np.zeros(4)
ours.dpotrf_64_(ctypes.c_char_p(b"U"), number(2), at(a), number(0), ctypes.byref(info))
results["info has 64 bits"] = info.value == -4

rng = np.random.default_rng(1)
for t, name, kind in ((np.complex64, "cdotc_64_", Single), (np.complex128, "zdotc_64_", Double)):
    u, v = ((rng.random(200) + 1j * rng.random(200)).astype(t) for _ in range(2))
    function = getattr(ours, name)
    function.restype = kind
    got = function(number(100), at(u), number(2), at(v), number(-1))
    results[name] = abs(complex(got.real, got.imaginary) - np.vdot(u[::2], v[99::-1])) < 1e-4
ours.sdot_64_.restype = ctypes.c_float
u, v = rng.random(100).astype(np.float32), rng.random(100).astype(np.float32)
results["sdot"] = abs(ours.sdot_64_(number(100), at(u), number(1), at(v), number(1)) - u @ v) < 1e-4
# A step that does not fit into 32 bits, so that the library takes its own way
results["sdot, long"] = ours.sdot_64_(number(1), at(u), number(1 << 40), at(v), number(1)) == u[0] * v[0]
results["isamax, long"] = ours.isamax_64_(number(1), at(u), number(1 << 40)) == 1
for name, right in results.items():
    print("ok   " if right else "WRONG", name)
if not all(results.values()):
    sys.exit("something is wrong")
print("Test Passed")
