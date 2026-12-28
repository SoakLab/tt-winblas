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


alive = []  # arrays that are made only for a call


def at(x):
    alive.append(x)
    return ctypes.c_void_p(x.ctypes.data)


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
# Eigenvalues and singular values: what these write besides them has 64 bits, too.
n, k = 300, 200
x = np.asfortranarray(rng.standard_normal((n, k)))
square = np.asfortranarray(x @ x.T + np.diag(np.arange(n) / 10))
want, values = np.linalg.eigvalsh(square), np.linalg.svd(x, compute_uv=False)
for real, t, kind in ((np.float32, np.float32, "ssy"), (np.float64, np.float64, "dsy"), (np.float32, np.complex64, "che"), (np.float64, np.complex128, "zhe")):
    c = kind[0]
    close = lambda got, right: np.max(abs(got - right)) < 1e-4 * right.max()
    more = lambda size: (at(np.zeros(size, real)),) if c in "cz" else ()
    count = lambda size: (number(size),) if c in "cz" else ()
    a, w, work = np.array(square, t, order="F"), np.zeros(n, real), np.zeros(3 * n * n + 64 * n, t)
    char = ctypes.c_char_p
    getattr(ours, kind + "ev_64_")(char(b"V"), char(b"L"), number(n), at(a), number(n), at(w), at(work), number(work.size), *more(3 * n), ctypes.byref(info))
    results[kind + "ev"] = info.value == 0 and close(w, want) and abs(a.conj().T @ a - np.eye(n)).max() < 1e-4
    # How much memory evd wants, and then the same again
    a, big, size = np.array(square, t, order="F"), np.zeros(5 * n + 3, np.int64), np.zeros(1, t)
    first = lambda work, length: (char(b"V"), char(b"L"), number(n), at(a), number(n), at(w), at(work), number(length))
    getattr(ours, kind + "evd_64_")(*first(size, -1), *more(1), *count(-1), at(big), number(-1), ctypes.byref(info))
    results[kind + "evd, size"] = info.value == 0 and big[0] == 5 * n + 3 and size[0].real >= n * n
    length = 2 * n * n + 5 * n + 1
    getattr(ours, kind + "evd_64_")(*first(work, work.size), *more(length), *count(length), at(big), number(big.size), ctypes.byref(info))
    results[kind + "evd"] = info.value == 0 and close(w, want) and abs(a.conj().T @ a - np.eye(n)).max() < 1e-4
    a, z, found, support = np.array(square, t, order="F"), np.zeros((n, n), t, order="F"), Big(0), np.zeros(2 * n, np.int64)
    zero = at(np.zeros(1, real))
    getattr(ours, kind + "evr_64_")(
        char(b"V"), char(b"I"), char(b"U"), number(n), at(a), number(n), zero, zero, number(11), number(50), zero, ctypes.byref(found), at(w), at(z), number(n),
        at(support), at(work), number(work.size), *more(24 * n), *count(24 * n), at(np.zeros(10 * n, np.int64)), number(10 * n), ctypes.byref(info),
    )  # fmt: skip
    results[kind + "evr"] = info.value == 0 and found.value == 40 and close(w[:40], want[10:50]) and abs(z[:, :40].conj().T @ z[:, :40] - np.eye(40)).max() < 1e-4
    for name, jobs in (("gesdd", (b"S",)), ("gesvd", (b"S", b"S"))):
        a, s, u, vt = np.array(x, t, order="F"), np.zeros(k, real), np.zeros((n, k), t, order="F"), np.zeros((k, k), t, order="F")
        after = more(5 * k * k + 7 * k + 2 * n * k) + ((at(np.zeros(8 * k, np.int64)),) if name == "gesdd" else ())
        getattr(ours, f"{c}{name}_64_")(
            *map(char, jobs), number(n), number(k), at(a), number(n), at(s), at(u), number(n), at(vt), number(k), at(work), number(work.size), *after, ctypes.byref(info)
        )
        results[c + name] = info.value == 0 and close(s, values) and abs((u * s) @ vt - x).max() < 1e-3
for name, right in results.items():
    print("ok   " if right else "WRONG", name)
if not all(results.values()):
    sys.exit("something is wrong")
print("Test Passed")
