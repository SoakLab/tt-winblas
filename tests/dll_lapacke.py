# SPDX-License-Identifier: Apache-2.0
"""The LAPACKE_ functions of tt_winblas.dll next to those of the library on the PC, with matrices stored by rows and by columns:
dll_lapacke.py [s] [d] [c] [z]"""

import ctypes
import itertools
import os
import sys

import numpy as np

os.environ.setdefault("TT_WINBLAS_CARD", "always")
from dll_blas import TYPES  # noqa: E402
from dll_cblas import COLUMNS, ROWS, lead, numbers  # noqa: E402
from dll_products import PREFIX, host, ours  # noqa: E402

done = bad = 0


def compare(t, name, arguments, options, tolerance=2e4, close=True):
    """Calls both libraries with the same arguments and compares info and all arrays, as they are afterwards"""
    global done, bad
    done += 1
    answers = []
    for library, prefix in ((ours, ""), (host, PREFIX)):
        arrays = [x.copy(order="K") if isinstance(x, np.ndarray) else x for x in arguments]
        values = [ctypes.c_void_p(x.ctypes.data) if isinstance(x, np.ndarray) else ctypes.c_char(x) if isinstance(x, bytes) else x for x in arrays]
        function = getattr(library, f"{prefix}LAPACKE_{t}{name}")
        function.restype = ctypes.c_int
        answers.append((function(*values), arrays))
    (info, got), (info2, want) = answers
    error, eps = 0.0, np.finfo(TYPES[t]).eps
    for g, w, x in zip(got, want, arguments):
        if isinstance(x, np.ndarray) and x.size and close:
            error = max(error, float(np.max(abs(g - w)) / max(np.max(abs(w)), 1e-30) / eps))
    if info != info2 or not error < tolerance:
        bad += 1
        print(f"WRONG {t}{name} {options}: info {info} and {info2}, difference {error:.1f} eps", flush=True)
    return got


def everything(t):
    n, nrhs, turn = 330, 21, b"C" if t in "cz" else b"T"
    orgqr, ormqr = ("ungqr", "unmqr") if t in "cz" else ("orgqr", "ormqr")
    for order in (ROWS, COLUMNS):
        where = "rows" if order == ROWS else "columns"
        a, b = numbers(t, n, n, order) * 0.1, numbers(t, n, nrhs, order)
        a = a.astype(TYPES[t], order="K")
        inner = a[:n, :n]
        inner[...] = inner + inner.conj().T
        np.fill_diagonal(inner, n**0.5)  # positive definite, and good to solve in any way
        for uplo in (b"L", b"U"):
            for end in ("", "_work"):
                chol = compare(t, "potrf" + end, (order, uplo, n, a, lead(a, order)), (where, uplo))[3]
                compare(t, "potrs" + end, (order, uplo, n, nrhs, chol, lead(a, order), b, lead(b, order)), (where, uplo))
                compare(t, "posv" + end, (order, uplo, n, nrhs, a, lead(a, order), b, lead(b, order)), (where, uplo))
                compare(t, "potri" + end, (order, uplo, n, chol, lead(a, order)), (where, uplo))
                compare(t, "lauum" + end, (order, uplo, n, chol, lead(a, order)), (where, uplo))
                compare(t, "trtri" + end, (order, uplo, b"N", n, chol, lead(a, order)), (where, uplo))
                compare(t, "trtrs" + end, (order, uplo, turn, b"N", n, nrhs, chol, lead(a, order), b, lead(b, order)), (where, uplo))
            wrong = a.copy(order="K")
            wrong[n // 2, n // 2] = -1
            compare(t, "potrf", (order, uplo, n, wrong, lead(a, order)), (where, uplo, "not positive"), close=False)
        pivots = np.zeros(n, np.int32)
        for end in ("", "_work"):
            _, _, _, lu, _, pivoted = compare(t, "getrf" + end, (order, n, n, a, lead(a, order), pivots), where)
            compare(t, "getrs" + end, (order, turn, n, nrhs, lu, lead(a, order), pivoted, b, lead(b, order)), where)
            compare(t, "gesv" + end, (order, n, nrhs, a, lead(a, order), pivots, b, lead(b, order)), where)
        tall = numbers(t, n + 90, n, order)
        tau = np.zeros(n, TYPES[t])
        compare(t, "getri", (order, n, lu, lead(a, order), pivoted), where)
        qr = compare(t, "geqrf", (order, n + 90, n, tall, lead(tall, order), tau), where)
        qr, tau = qr[3], qr[5]
        compare(t, orgqr, (order, n + 90, n, n, qr, lead(tall, order), tau), where)
        for side, trans in itertools.product((b"L", b"R"), (b"N", turn)):
            c = numbers(t, *((n + 90, nrhs) if side == b"L" else (nrhs, n + 90)), order)
            sizes = (n + 90, nrhs) if side == b"L" else (nrhs, n + 90)
            compare(t, ormqr, (order, side, trans, *sizes, n, qr, lead(tall, order), tau, c, lead(c, order)), (where, side, trans))
        long = numbers(t, n + 90, nrhs, order)
        for trans in (b"N", turn):
            compare(t, "gels", (order, trans, n + 90, n, nrhs, tall, lead(tall, order), long, lead(long, order)), (where, trans))
        # With memory for the work: how much that is, and then the same again
        for name, given in (("getri", (order, n, lu, lead(a, order), pivoted)), ("geqrf", (order, n + 90, n, tall, lead(tall, order), tau)),
                            (orgqr, (order, n + 90, n, n, qr, lead(tall, order), tau)),
                            (ormqr, (order, b"L", b"N", n + 90, nrhs, n, qr, lead(tall, order), tau, long, lead(long, order))),
                            ("gels", (order, b"N", n + 90, n, nrhs, tall, lead(tall, order), long, lead(long, order)))):
            size = compare(t, name + "_work", (*given, np.zeros(1, TYPES[t]), -1), (where, "size"))[-2]
            work = np.zeros(int(size[0].real), TYPES[t])
            global done, bad
            done += 1
            out = [x.copy(order="K") if isinstance(x, np.ndarray) else x for x in given]
            values = [ctypes.c_void_p(x.ctypes.data) if isinstance(x, np.ndarray) else ctypes.c_char(x) if isinstance(x, bytes) else x for x in out]
            info = getattr(ours, f"LAPACKE_{t}{name}_work")(*values, ctypes.c_void_p(work.ctypes.data), work.size)
            if info:
                bad += 1
                print("WRONG", t + name, "_work: info", info)
        # What is wrong in the arguments has the codes of LAPACKE.
        nan = a.copy(order="K")
        nan[5, 5] = np.nan
        compare(t, "potrf", (order, b"L", n, nan, lead(a, order)), (where, "NaN"), close=False)
        compare(t, "gesv", (order, n, nrhs, nan, lead(a, order), pivots, b, lead(b, order)), (where, "NaN"), close=False)
        compare(t, "potrf", (order, b"x", n, a, lead(a, order)), (where, "uplo"), close=False)
        compare(t, "getrf", (order, n, n, a, 5, pivots), (where, "lda"), close=False)
        compare(t, "getrf", (99, n, n, a, lead(a, order), pivots), (where, "layout"), close=False)
        beside = a.copy(order="K")  # NaN in the triangle that doesn't count
        beside[(3, 9) if True else (9, 3)] = np.nan
        compare(t, "potrf", (order, b"L", n, beside, lead(a, order)), (where, "NaN beside it"), close=False)


if __name__ == "__main__":
    for t in [x for x in sys.argv[1:] if x in TYPES] or TYPES:
        everything(t)
    if not ours.tt_winblas_open():
        sys.exit("the card had an error")
    ours.tt_winblas_close()
    print(f"{done} checks, {bad} wrong" + ("" if bad else "\nTest Passed"))
