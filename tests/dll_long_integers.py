# SPDX-License-Identifier: Apache-2.0
"""Products of 32-bit whole numbers with tt_winblas.dll, where every result has to be exactly right: dll_long_integers.py [SIZE...]

All kinds of arguments for small sizes, numbers that need 1 to 4 bytes, the largest ones, and then products of these sizes. What is right
comes from FP64 products of the high and the low 16 bits with NumPy, which are exact, added up as whole numbers of Python where 64
bits are too few."""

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
I, P = ctypes.c_int, ctypes.c_void_p
ours.cblas_gemm_s32s32s64.argtypes = [I] * 7 + [P, I, P, I, I, P, I]
ours.cblas_gemm_s32s32s64.restype = None
LEAST, MOST = -(2**63), 2**63 - 1


def call(way, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc):
    at = lambda x: x.ctypes.data
    if way == "fortran":
        ref = lambda x: ctypes.byref(I(x))
        ours.gemm_s32s32s64_(
            ta, tb, ref(m), ref(n), ref(k), ref(alpha), P(at(a)), ref(lda), P(at(b)), ref(ldb), ref(beta), P(at(c)), ref(ldc))
        return
    trans = {b"N": 111, b"T": 112}
    ours.cblas_gemm_s32s32s64(
        {"rows": 101, "columns": 102}[way], trans[ta], trans[tb], m, n, k, alpha, at(a), lda, at(b), ldb, beta, at(c), ldc)


def right(x, y, alpha, beta, c):
    """alpha x y + beta c, or the nearest number of 64 bits"""
    (xh, xl), (yh, yl) = (((z >> 16).astype(np.float64), (z & 0xFFFF).astype(np.float64)) for z in (x, y))
    high, middle, low = xh @ yh, xh @ yl + xl @ yh, xl @ yl
    about = alpha * (high * 2.0**32 + middle * 2.0**16 + low) + beta * c.astype(np.float64)
    with np.errstate(over="ignore"):
        parts = [z.astype(np.int64) for z in (high, middle, low)]
        out = alpha * ((parts[0] << 32) + (parts[1] << 16) + parts[2]) + beta * c  # right if it fits, even if a part of it doesn't
    near = np.abs(about) > 2.0**62
    out[about > 2.0**63 * 1.01] = MOST
    out[about < -(2.0**63) * 1.01] = LEAST
    near &= np.abs(about) <= 2.0**63 * 1.01
    for i, j in np.argwhere(near):
        exact = alpha * ((int(high[i, j]) << 32) + (int(middle[i, j]) << 16) + int(low[i, j])) + beta * int(c[i, j])
        out[i, j] = min(MOST, max(LEAST, exact))
    return out


def check(way, m, n, k, ta=b"N", tb=b"N", alpha=1, beta=0, more=0, a_from=(-1000, 1000), b_from=None, quiet=False):
    """One product; True if it is right and nothing beside the result has changed. The numbers of a are from a_from[0] to a_from[1]
    or, if that is a list, some of these."""
    rng = np.random.default_rng(m + 7 * n + 13 * k)
    b_from = b_from or a_from

    def matrix(rows, columns, dtype, numbers):
        """The matrix, and what the function gets, whose lines are `more` numbers longer"""
        lines, length = (rows, columns) if way == "rows" else (columns, rows)
        shape = (lines, length + more)
        whole = rng.choice(np.array(numbers, dtype), shape) if isinstance(numbers, list) else rng.integers(*numbers, shape, dtype, endpoint=True)
        return (whole[:, :length] if way == "rows" else whole[:, :length].T), whole, max(1, length + more)

    a, a_all, lda = matrix(*((m, k) if ta == b"N" else (k, m)), np.int32, a_from)
    b, b_all, ldb = matrix(*((k, n) if tb == b"N" else (n, k)), np.int32, b_from)
    c, c_all, ldc = matrix(m, n, np.int64, (-(2**62), 2**62))
    before = c_all.copy()
    want = right(a if ta == b"N" else a.T, b if tb == b"N" else b.T, alpha, beta, c)
    start = time.perf_counter()
    call(way, ta, tb, m, n, k, alpha, a_all, lda, b_all, ldb, beta, c_all, ldc)
    took = time.perf_counter() - start
    wrong = np.count_nonzero(c != want)
    untouched = np.array_equal(c_all[:, c_all.shape[1] - more :], before[:, c_all.shape[1] - more :])
    good = wrong == 0 and untouched
    if not quiet or not good:
        print(f"{'ok   ' if good else 'WRONG'} {way:7} {m}x{k}x{n} {(ta + tb).decode()} alpha {alpha} beta {beta} +{more} {a_from} {b_from}: "
              f"{wrong} of {c.size} differ{'' if untouched else ', wrote outside'}, {took * 1e3:.1f} ms", flush=True)
        if wrong:
            i, j = np.argwhere(c != want)[0]
            print(f"      first at {i}, {j}: {c[i, j]} instead of {want[i, j]}", flush=True)
    return good


ALL = (-(2**31), 2**31 - 1)
NUMBERS = {1: (0, 255), 2: (-1000, 50000), 3: (-(2**23), 2**23 - 1), 4: ALL}


def small():
    """Every kind of argument, and every number of bytes for each matrix"""
    good = []
    for way, ta, tb in itertools.product(("fortran", "columns", "rows"), (b"N", b"T"), (b"N", b"T")):
        for m, n, k, alpha, beta, more in ((33, 70, 45, 1, 0, 0), (64, 32, 96, 1, 1, 5), (100, 17, 3, 5, -3, 1), (1, 1, 1, -3, 2, 0), (47, 300, 600, -1, 1, 9)):
            for numbers in ((-1000, 1000), ALL):
                good.append(check(way, m, n, k, ta, tb, alpha, beta, more, numbers, quiet=True))
        good.append(check(way, 5, 7, 0, ta, tb, 1, 3, 2, quiet=True))
        good.append(check(way, 5, 7, 9, ta, tb, 0, -1, 2, quiet=True))
        good.append(check(way, 50, 40, 300, ta, tb, 2**31 - 1, -(2**31), 2, ALL, quiet=True))
    for x, y in itertools.product(NUMBERS, NUMBERS):
        good.append(check("columns", 90, 75, 333, a_from=NUMBERS[x], b_from=NUMBERS[y], quiet=True))
    print(f"{'ok   ' if all(good) else 'WRONG'} {len(good)} small products with all kinds of arguments, {good.count(False)} wrong", flush=True)
    return all(good)


def limits():
    """The largest numbers, sums close to 2^63 and beyond, and inner sizes that need several steps"""
    good = []
    low, high = ALL
    for numbers in ([low], [high], [low, high], [0, 255], [-1, 2**24 - 2], [7]):
        for k in (1, 2, 3, 1000, 8192, 11000, 40000):
            good.append(check("columns", 40, 50, k, a_from=numbers, quiet=True))
    good.append(check("columns", 40, 50, 33000, a_from=[low, high], b_from=[0, 255], quiet=True))
    good.append(check("rows", 40, 50, 33000, a_from=[5, 260], b_from=[low, high], beta=1, quiet=True))
    print(f"{'ok   ' if all(good) else 'WRONG'} {len(good)} products of the largest numbers, {good.count(False)} wrong", flush=True)
    return all(good)


def main():
    good = [small(), limits()]
    for n in (int(x) for x in sys.argv[1:]):
        good.append(check("columns", n, n, n, a_from=(-1000, 1000)))
        good.append(check("columns", n, n, n, a_from=(-(2**23), 2**23 - 1)))
        good.append(check("rows", n, n + 40, n - 100, b"T", b"T", 1, 1, 8, a_from=ALL))
    print("Test Passed" if all(good) else "wrong results", flush=True)


if __name__ == "__main__":
    main()
