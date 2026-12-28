# SPDX-License-Identifier: Apache-2.0
"""The products of tt_winblas.dll next to those of the library on the PC: dll_products.py [s] [d] [SIZE...]

The DLL is called as any program would do it, by its Fortran names. An error is relative to |a||b| + |c|."""

import ctypes
import itertools
import os
import pathlib
import sys
import time

import numpy as np

os.environ.setdefault("TT_WINBLAS_CARD", "always")
os.environ.setdefault("TT_WINBLAS_VERBOSE", "1")
FOLDER = pathlib.Path(os.environ.get("TT_WINBLAS_FOLDER") or pathlib.Path(__file__).resolve().parent.parent / "build")
ours = ctypes.CDLL(str(FOLDER / "tt_winblas.dll"))
host = ctypes.CDLL(str(FOLDER / "tt_winblas_host.dll"))
PREFIX = "scipy_" if hasattr(host, "scipy_openblas_get_config") else ""  # of the names in an OpenBLAS made for SciPy
TYPES = {"s": np.float32, "d": np.float64}
LIMITS = {"s": 5e-7, "d": 1e-15}  # FP32: a third of the limit of its first mode, see fp32.cpp


def gemm(library, kind, ta, tb, m, n, k, alpha, a, b, beta, c, prefix=""):
    real = ctypes.c_float if kind == "s" else ctypes.c_double
    number = lambda x: ctypes.byref(ctypes.c_int(x))
    at = lambda x: ctypes.c_void_p(x.ctypes.data)
    lead = lambda x: number(max(1, x.strides[1] // x.itemsize))
    getattr(library, f"{prefix}{kind}gemm_")(
        ctypes.c_char_p(ta), ctypes.c_char_p(tb), number(m), number(n), number(k), ctypes.byref(real(alpha)), at(a), lead(a),
        at(b), lead(b), ctypes.byref(real(beta)), at(c), lead(c))


def matrix(rng, rows, columns, kind, more=0):
    """In Fortran's order, with `more` numbers between the columns"""
    return np.asfortranarray(rng.standard_normal((rows + more, columns)).astype(TYPES[kind]))[:rows]


def check(kind, m, n, k, ta, tb, alpha, beta, more, change=None, limit=None):
    rng = np.random.default_rng(m + 7 * n + 13 * k)
    a = matrix(rng, *((m, k) if ta in b"Nn" else (k, m)), kind, more)
    b = matrix(rng, *((k, n) if tb in b"Nn" else (n, k)), kind, more)
    c = matrix(rng, m, n, kind, more)
    if change:
        change(a, b, c)
    c0, around = c.copy(), c.base[m:].copy() if more else None
    start = time.perf_counter()
    gemm(ours, kind, ta, tb, m, n, k, alpha, a, b, beta, c)
    took = time.perf_counter() - start
    x, y = (z.T if t not in b"Nn" else z for z, t in ((a, ta), (b, tb)))
    x, y = x.astype(np.longdouble if m * n * k < 3e5 else np.float64), y.astype(np.longdouble if m * n * k < 3e5 else np.float64)
    with np.errstate(all="ignore"):
        right = alpha * (x @ y) + (beta * c0.astype(np.float64) if beta else 0)
        size = abs(alpha) * (abs(x) @ abs(y)) + (abs(beta * c0.astype(np.float64)) if beta else 0)
        good = np.isfinite(right)
        error = np.max(np.where(good, abs(c - right) / np.where(size > 0, size, 1), 0))
        same = np.array_equal(np.isnan(right), np.isnan(c)) and np.array_equal(np.isinf(right), np.isinf(c))
    untouched = around is None or np.array_equal(around, c.base[m:])
    ok = error < (limit or LIMITS[kind]) and same and untouched
    print(f"{'ok   ' if ok else 'WRONG'} {kind}gemm {m}x{k}x{n} {ta.decode()}{tb.decode()} alpha {alpha} beta {beta} +{more}:"
          f" error {error:.1e}, {took * 1e3:.1f} ms{'' if same else ', infinite numbers differ'}{'' if untouched else ', wrote outside'}", flush=True)
    return ok


def odd(a, b, c):
    a[1, 2], b[3, 4], c[0, 0] = np.inf, np.nan, np.nan


def main():
    kinds = [x for x in sys.argv[1:] if x in TYPES] or list(TYPES)
    sizes = [int(x) for x in sys.argv[1:] if x.isdigit()] or [100]
    results = []
    for kind, n in itertools.product(kinds, sizes):
        for ta, tb in itertools.product((b"N", b"T"), repeat=2):
            results.append(check(kind, n, n + 5, max(1, n - 9), ta, tb, 1.0, 0.0, 0))
        results.append(check(kind, n, n // 2 + 1, n + 40, b"N", b"C", -0.5, 1.0, 3))
        results.append(check(kind, n // 3 + 1, n, n, b"c", b"n", 2.0, -1.5, 1))
        results.append(check(kind, n, n, n, b"N", b"N", 1.0, 0.0, 0, odd))
        results.append(check(kind, n, n, n, b"T", b"N", 1.5, 0.5, 2, odd))
    if not all(results):
        sys.exit(f"{results.count(False)} of {len(results)} wrong")
    print("Test Passed")


if __name__ == "__main__":
    main()
