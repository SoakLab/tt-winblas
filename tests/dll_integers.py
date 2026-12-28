# SPDX-License-Identifier: Apache-2.0
"""Products of whole numbers of 8 and 16 bits with tt_winblas.dll, where every result has to be exactly right:
dll_integers.py [SIZE...], with BITS=8 or BITS=16 for one of them

All kinds of arguments for small sizes, the numbers for which something could overflow, and then products of these sizes. What is
right comes from FP64 products of NumPy, which are exact up to 2^53."""

import ctypes
import itertools
import os
import pathlib
import sys
import time

import numpy as np

os.environ.setdefault("TT_WINBLAS_CARD", "always")
FOLDER = pathlib.Path(os.environ.get("TT_WINBLAS_FOLDER") or pathlib.Path(__file__).resolve().parent.parent / "build")
ours = ctypes.CDLL(str(FOLDER / "tt_winblas.dll"))
F, I, B, U, L, P = ctypes.c_float, ctypes.c_int, ctypes.c_int8, ctypes.c_uint8, ctypes.c_int64, ctypes.c_void_p
for name, kind in (("s8u8s32", B), ("s16s16s32", ctypes.c_int16)):
    getattr(ours, f"cblas_gemm_{name}").argtypes = [I] * 7 + [F, P, I, kind, P, I, kind, F, P, I, P]
    getattr(ours, f"cblas_gemm_{name}").restype = None
for name, kind in (("dnnl_gemm_u8s8s32", U), ("dnnl_gemm_s8s8s32", B)):
    getattr(ours, name).argtypes = [ctypes.c_char] * 3 + [L] * 3 + [F, P, L, kind, P, L, B, F, P, L, P]
    getattr(ours, name).restype = I
TYPES = {"s": np.int8, "u": np.uint8, "w": np.int16}


def call(way, ta, tb, kind, m, n, k, alpha, a, lda, ao, b, ldb, bo, beta, c, ldc, co):
    at = lambda x: x.ctypes.data
    name, zero = ("s16s16s32", ctypes.c_int16) if way.endswith("16") else ("s8u8s32", B)
    way = way.removesuffix("16")
    if way == "fortran":
        ref = lambda t, x: ctypes.byref(t(x))
        getattr(ours, f"gemm_{name}_")(
            ta, tb, kind, ref(I, m), ref(I, n), ref(I, k), ref(F, alpha), P(at(a)), ref(I, lda), ref(zero, ao), P(at(b)), ref(I, ldb),
            ref(zero, bo), ref(F, beta), P(at(c)), ref(I, ldc), P(at(co)))
    elif way in ("columns", "rows"):
        trans, offset = {b"N": 111, b"T": 112}, {b"R": 171, b"C": 172, b"F": 173}
        getattr(ours, f"cblas_gemm_{name}")(
            {"rows": 101, "columns": 102}[way], trans[ta], trans[tb], offset[kind], m, n, k, alpha, at(a), lda, ao, at(b), ldb, bo, beta,
            at(c), ldc, at(co))
    else:
        assert getattr(ours, f"dnnl_gemm_{way}s8s32")(ta, tb, kind, m, n, k, alpha, at(a), lda, ao, at(b), ldb, bo, beta, at(c), ldc, at(co)) == 0


WAYS = {"fortran": ("s", "u", False), "columns": ("s", "u", False), "rows": ("u", "s", True), "u8": ("u", "s", True), "s8": ("s", "s", True)}
WAYS |= {"fortran16": ("w", "w", False), "columns16": ("w", "w", False), "rows16": ("w", "w", True)}
WAYS = {way: x for way, x in WAYS.items() if way.endswith("16") != (os.environ.get("BITS") == "8") or not os.environ.get("BITS")}


def check(way, m, n, k, ta=b"N", tb=b"N", kind=b"F", alpha=1.0, beta=0.0, ao=0, bo=0, more=0, fill=None, quiet=False, zero=True):
    """One product; True if it is right and nothing beside the result has changed. fill: only the largest or smallest numbers, both of
    them, or numbers up to this size"""
    rng = np.random.default_rng(m + 7 * n + 13 * k)
    left, right, by_rows = WAYS[way]

    def matrix(rows, columns, dtype):
        """The matrix, and what the function gets, whose lines are `more` numbers longer"""
        limits = np.iinfo(dtype)
        lines, length = (rows, columns) if by_rows else (columns, rows)
        whole = rng.integers(limits.min, limits.max, (lines, length + more), dtype, endpoint=True)
        if fill and dtype != np.int32:
            if isinstance(fill, int):
                whole[:] = rng.integers(-fill, fill, whole.shape, dtype, endpoint=True)
            else:
                whole[:] = getattr(limits, fill) if fill in ("min", "max") else rng.choice([limits.min, limits.max], whole.shape)
        return (whole[:, :length] if by_rows else whole[:, :length].T), whole, max(1, length + more)

    a, a_all, lda = matrix(*((m, k) if ta == b"N" else (k, m)), TYPES[left])
    b, b_all, ldb = matrix(*((k, n) if tb == b"N" else (n, k)), TYPES[right])
    c, c_all, ldc = matrix(m, n, np.int32)
    if beta and (not fill or isinstance(fill, int)):
        c_all //= 8
    co = np.zeros(1, np.int32) if zero else rng.integers(-(10**6), 10**6, {b"F": 1, b"C": m, b"R": n}[kind], np.int32)
    before = c_all.copy()
    x, y = (z.astype(np.float64) if t == b"N" else z.T.astype(np.float64) for z, t in ((a, ta), (b, tb)))
    sign = -1 if way in ("u8", "s8") else 1  # oneDNN takes offsets off
    start = time.perf_counter()
    exact = (x + sign * ao) @ (y + sign * bo)
    host = time.perf_counter() - start
    offset = co.reshape(-1, 1) if kind == b"C" else co
    want = float(np.float32(alpha)) * exact + (float(np.float32(beta)) * c.astype(np.float64) if beta else 0) + offset
    want = np.clip(np.rint(want), -(2**31), 2**31 - 1).astype(np.int32)
    start = time.perf_counter()
    call(way, ta, tb, kind, m, n, k, alpha, a_all, lda, ao, b_all, ldb, bo, beta, c_all, ldc, co)
    took = time.perf_counter() - start
    wrong = np.count_nonzero(c != want)
    untouched = np.array_equal(c_all[:, c_all.shape[1] - more :], before[:, c_all.shape[1] - more :])
    good = wrong == 0 and untouched
    if not quiet or not good:
        print(f"{'ok   ' if good else 'WRONG'} {way:7} {m}x{k}x{n} {(ta + tb + kind).decode()} alpha {alpha} beta {beta} offsets {ao} {bo} +{more}"
              f" {fill or 'any'}: {wrong} of {c.size} differ{'' if untouched else ', wrote outside'}, {took * 1e3:.1f} ms"
              f" (FP64 of NumPy {host * 1e3:.0f} ms)", flush=True)
        if wrong:
            i, j = np.argwhere(c != want)[0]
            print(f"      first at {i}, {j}: {c[i, j]} instead of {want[i, j]}", flush=True)
    return good


def small():
    """Every kind of argument"""
    good = []
    for way, ta, tb, kind in itertools.product(WAYS, (b"N", b"T"), (b"N", b"T"), (b"F", b"C", b"R")):
        for m, n, k, alpha, beta, ao, bo, more in (
            (33, 70, 45, 1.0, 0.0, 0, 0, 0), (64, 32, 96, 1.0, 1.0, 3, 7, 5), (100, 17, 3, 0.5, -0.25, 127, 100, 1), (1, 1, 1, -3.0, 2.0, 1, 1, 0)):
            good.append(check(way, m, n, k, ta, tb, kind, alpha, beta, ao, bo, more, quiet=True, zero=False))
        good.append(check(way, 47, 300, 1000, ta, tb, kind, 1.0, 1.0, -128 if way != "u8" else 200, 127, 9, quiet=True, zero=False))
        if way.endswith("16"):  # sums that fit into 32 bits, and offsets of 16 bits
            for size, k in ((40, 1000), (1000, 300), (2896, 500), (2897, 500), (20000, 700)):
                good.append(check(way, 61, 130, k, ta, tb, kind, 0.25, 0.5, 0, 0, 2, size, quiet=True, zero=False))
            good.append(check(way, 90, 35, 64, ta, tb, kind, 1.0, 1.0, -32768, 32767, 1, 100, quiet=True, zero=False))
    print(f"{'ok   ' if all(good) else 'WRONG'} {len(good)} small products with all kinds of arguments, {good.count(False)} wrong", flush=True)
    return all(good)


def limits():
    """The largest numbers, sums close to 2^31 and beyond, and inner sizes that need several steps"""
    good = []
    for way, fill in itertools.product(WAYS, ("min", "max", "ends")):
        for k in (1024, 16384, 32768, 40000, 70000):
            good.append(check(way, 40, 50, k, fill=fill, quiet=True))
        least = np.iinfo(TYPES[WAYS[way][1]]).min if way.endswith("16") else -128
        good.append(check(way, 40, 50, 33000, ao=least if way != "u8" else 255, bo=least, beta=1.0, fill=fill, quiet=True))
    print(f"{'ok   ' if all(good) else 'WRONG'} {len(good)} products of the largest numbers, {good.count(False)} wrong", flush=True)
    return all(good)


def main():
    sizes = [int(x) for x in sys.argv[1:]]
    good = [small(), limits()]
    for n in sizes:
        for way, other in (("columns", "s8"), ("columns16", "rows16")):
            if way in WAYS:
                good.append(check(way, n, n, n, fill=400 if way == "columns16" else None))
                alpha = 1.0 if other == "s8" else 2.0**-8  # so that most results fit into 32 bits
                good.append(check(other, n, n + 40, n - 100, b"T", b"T", b"R", alpha, 1.0, ao=5, more=8, zero=False))
    print("Test Passed" if all(good) else "wrong results", flush=True)


if __name__ == "__main__":
    main()
