# SPDX-License-Identifier: Apache-2.0
"""Every function of tt_winblas.blas that is not SciPy's, with all of its options, against SciPy's: python_blas.py"""

import itertools
import os
import pathlib
import sys
import time

import numpy as np
import scipy.linalg.blas as host

os.environ.setdefault("TT_WINBLAS_CARD", "always")
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from tt_winblas import _library, blas  # noqa: E402

rng = np.random.default_rng(5)
DTYPES = {"s": np.float32, "d": np.float64, "c": np.complex64, "z": np.complex128}
WIDE = {"s": "d", "d": "d", "c": "z", "z": "z"}
bad = done = 0


def numbers(t, *shape, order="C"):
    x = rng.standard_normal(shape)
    if t in "cz":
        x = x + 1j * rng.standard_normal(shape)
    return np.array(x, DTYPES[t], order=order)


def check(name, got, want, scale, where=True):
    global bad, done
    t = name[0]
    done += 1
    limit = 40 * np.finfo(DTYPES[t]).eps * scale
    fine = got.shape == want.shape and got.dtype == DTYPES[t] and got.flags.f_contiguous
    error = float(np.abs(got - want).max()) if fine else np.inf
    if not error <= limit:
        bad += 1
        print(f"WRONG {name} {got.shape} {got.dtype} error {error:.1e}, allowed {limit:.1e}", flush=True)


def both(name, args, options, scale):
    """Calls ours and SciPy's in the larger precision"""
    before = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
    got = getattr(blas, name)(*args, **options)
    if not all(np.array_equal(a, b) for a, b in zip(args, before)):
        check(name + " changed its input", np.zeros(1), np.zeros(2), 1)
    t = WIDE[name[0]]
    wide = lambda x: x.astype(DTYPES[t]) if isinstance(x, np.ndarray) else x
    want = getattr(host, t + name[1:])(*map(wide, args), **{k: wide(v) for k, v in options.items()})
    label = name + " " + ", ".join(f"{k}={v}" for k, v in options.items() if not isinstance(v, np.ndarray))
    check(label, got, want, scale)


m, n, k = 150, 130, 97
for t in "sdcz":
    start = time.time()
    alphas = (1.0, -0.5 if t in "sd" else 0.5 - 2j)
    for ta, tb, alpha, order in itertools.product((0, 1, 2), (0, 1, 2), alphas, "CF"):
        a, b = numbers(t, *((m, k) if ta == 0 else (k, m)), order=order), numbers(t, *((k, n) if tb == 0 else (n, k)), order=order)
        c = {"beta": 0.7, "c": numbers(t, m, n, order=order)} if alpha != 1 else {}
        both(t + "gemm", (alpha, a, b), {"trans_a": ta, "trans_b": tb, **c}, 100)
    kinds = [("symm", "syrk", "syr2k", 1)] + ([("hemm", "herk", "her2k", 2)] if t in "cz" else [])
    for symm, syrk, syr2k, other in kinds:
        for side, lower, alpha in itertools.product((0, 1), (0, 1), alphas):
            a, b = numbers(t, *((n, n) if side else (m, m))), numbers(t, m, n)
            c = {"beta": 0.7, "c": numbers(t, m, n)} if alpha != 1 else {}
            both(t + symm, (alpha, a, b), {"side": side, "lower": lower, **c}, 100)
        for trans, lower, alpha in itertools.product((0, other), (0, 1), alphas):
            a, b = (numbers(t, *((k, n) if trans else (n, k))) for _ in range(2))
            c = {"beta": 0.7, "c": numbers(t, n, n)} if alpha != 1 else {}
            real = alpha.real if other == 2 else alpha
            if other == 2 and c:
                c["c"] = np.asfortranarray(c["c"])
            both(t + syrk, (real, a), {"trans": trans, "lower": lower, **c}, 200)
            if trans == 0 or other == 2 or t in "sd":
                both(t + syr2k, (real if other == 2 else alpha, a, b), {"trans": trans, "lower": lower, **c}, 400)
    for side, lower, trans, diag, alpha in itertools.product((0, 1), (0, 1), (0, 1, 2), (0, 1), alphas):
        size = n if side else m
        a, b = numbers(t, size, size), numbers(t, m, n)
        options = {"side": side, "lower": lower, "trans_a": trans, "diag": diag}
        both(t + "trmm", (alpha, a, b), options, 200)
        a = a / DTYPES[t](2 * size) + np.eye(size, dtype=DTYPES[t])
        both(t + "trsm", (alpha, a, b), options, 40)
    print(f"{t}: {time.time() - start:.1f} s, {done} calls so far, {bad} wrong", flush=True)
c = numbers("d", m, n, order="F")
a, b = numbers("d", m, k), numbers("d", k, n)
if blas.dgemm(1.0, a, b, c=c, overwrite_c=1) is not c or np.abs(c - a @ b).max() > 1e-12:
    bad += 1
    print("WRONG overwrite_c")
f = blas.get_blas_funcs(("gemm", "axpy"), (a, b))
if f[0] is not blas.dgemm or f[1] is not host.daxpy and f[1].typecode != "d":
    bad += 1
    print("WRONG get_blas_funcs")
if blas.dnrm2(a[0]) != host.dnrm2(a[0]) or any(not callable(getattr(blas, name)) for name in dir(host) if name[0] in "sdcz"):
    bad += 1
    print("WRONG a function that SciPy has")
kinds, before = (np.int8, np.uint8, np.int16), bad
for kind_a, kind_b, order_a, order_b, (m, n, k) in itertools.product(kinds, kinds, "CF", "CF", ((150, 130, 97), (1, 7, 300), (5, 1, 0))):
    a, b = (np.array(rng.integers(np.iinfo(x).min, np.iinfo(x).max, s, x, endpoint=True), order=o)
            for x, s, o in ((kind_a, (m, k), order_a), (kind_b, (k, n), order_b)))  # fmt: skip
    for x, y in ((0, 0), (np.iinfo(kind_a).max, np.iinfo(kind_b).min), (np.iinfo(kind_a).min, 5)):
        want = np.clip((a.astype(np.int64) - x) @ (b.astype(np.int64) - y), -(2**31), 2**31 - 1)
        got = blas.matmul_integer(a, b, x, y)
        got_part, want_part = blas.matmul_integer(a[::2], b[:, 1:], x, y), want[::2, 1:]
        done += 1
        if got.dtype != np.int32 or not np.array_equal(got, want) or not np.array_equal(got_part, want_part):
            bad += 1
            print(f"WRONG matmul_integer {kind_a.__name__} {kind_b.__name__} {m}x{k}x{n} {order_a}{order_b} {x} {y}")
kinds = (np.int32, np.int64, np.uint32, np.uint16, np.uint64, np.uint8)
for kind_a, kind_b, order_a, order_b, (m, n, k) in itertools.product(kinds, kinds, "CF", "CF", ((150, 130, 97), (1, 7, 300), (5, 1, 0))):
    if kind_a == kind_b == np.uint8:
        continue
    least = [max(-(2**31), int(np.iinfo(x).min)) for x in (kind_a, kind_b)]
    a, b = (np.array(rng.integers(low, min(2**31 - 1, int(np.iinfo(x).max)), s, x, endpoint=True), order=o)
            for x, s, o, low in ((kind_a, (m, k), order_a, least[0]), (kind_b, (k, n), order_b, least[1])))  # fmt: skip
    for x, y in ((0, 0), (0, 100)):
        b = np.maximum(b, np.array(least[1] + y, kind_b))
        exact = (a.astype(object) @ (b.astype(object) - y)) if k else np.zeros((m, n), object)
        want = np.clip(exact, -(2**63), 2**63 - 1).astype(np.int64)
        got = blas.matmul_integer(a, b, x, y)
        done += 1
        if got.dtype != np.int64 or not np.array_equal(got, want) or not np.array_equal(blas.matmul_integer(a[::2], b[:, 1:], x, y), want[::2, 1:]):
            bad += 1
            print(f"WRONG matmul_integer {kind_a.__name__} {kind_b.__name__} {m}x{k}x{n} {order_a}{order_b} {x} {y}")
for zero, t in ((2**40, np.int64), (-(2**63), np.int64), (2**63 + 9, np.uint64), (2**32 - 1, np.uint32)):
    a = np.array([[zero, zero - 2 if t != np.int64 else zero + 2], [zero, zero]], t)
    if not np.array_equal(blas.matmul_integer(a, np.eye(2, dtype=np.int8), zero), [[0, 2 if t == np.int64 else -2], [0, 0]]):
        bad += 1
        print("WRONG matmul_integer with a large zero point", zero)
a = np.ones((3, 4), np.int8)
for wrong in ((np.ones((4, 4)), a), (a, a), (a, a.T, 300), (a[0], a.T), (np.full((2, 3), 2**31), a), (a * 1j, a.T), (a > 0, a.T)):
    try:
        blas.matmul_integer(*wrong)
        bad += 1
        print("WRONG matmul_integer takes wrong arguments")
    except (TypeError, ValueError):
        pass
print(f"matmul_integer: {bad - before} wrong", flush=True)
_library.close()
print("Test Passed" if not bad else f"{bad} of {done} wrong")
