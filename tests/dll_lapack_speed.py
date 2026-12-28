# SPDX-License-Identifier: Apache-2.0
"""How long the LAPACK functions of tt_winblas.dll take next to those of the library on the PC: dll_lapack_speed.py [s] [d] [c]
[z] [NAME...] SIZE...

The library on the PC gets the memory for its work that it asks for, and the better number of threads (see dll_speed.py)."""

import itertools
import os
import sys
import time

import numpy as np

os.environ.setdefault("TT_WINBLAS_VERBOSE", "0")
os.environ.setdefault("TT_WINBLAS_CARD", "auto")  # before the others set it to `always`
from dll_blas import TYPES  # noqa: E402
from dll_lapack import card, pc  # noqa: E402
from dll_products import ours  # noqa: E402
from dll_speed import best_of_pc  # noqa: E402


def matrix(t, n):
    rng = np.random.default_rng(n)
    real = np.float32 if t in "sc" else np.float64
    x = rng.standard_normal((n, n), real)
    x = x + 1j * rng.standard_normal((n, n), real) if t in "cz" else x
    return np.asfortranarray(x.astype(TYPES[t]))


def space(f, t, name, *arguments):
    """The memory that this library wants for its work"""
    one = np.zeros(1, TYPES[t])
    f(t + name, *arguments, one, -1)
    return np.zeros(int(one[0].real), TYPES[t])


def eigen(t, n):
    """The same as functions(), for eigenvalues and singular values with all vectors"""
    real = np.zeros(0, TYPES[t]).real.dtype
    a = matrix(t, n)
    h = np.asfortranarray(a + a.conj().T)
    w, whole = np.zeros(n, real), np.zeros(8 * n, np.int32)
    more = (np.zeros(5 * n * n + 7 * n, real),) if t in "cz" else ()
    name = "heevd" if t in "cz" else "syevd"
    s = np.zeros(2 * n * n + 64 * n, TYPES[t])
    sizes = tuple(y for x in more for y in (x, x.size))
    yield name, (h,), lambda f, x: f(t + name, b"V", b"L", n, x, n, w, s, s.size, *sizes, whole, whole.size)
    u, vt = np.zeros((n, n), TYPES[t], order="F"), np.zeros((n, n), TYPES[t], order="F")
    s4 = {f: np.zeros(1, TYPES[t]) for f in (card, pc)}
    for f in s4:
        f(t + "gesdd", b"S", n, n, a, n, w, u, n, vt, n, s4[f], -1, *more, whole)
        s4[f] = np.zeros(int(s4[f][0].real), TYPES[t])
    yield "gesdd", (a,), lambda f, x: f(t + "gesdd", b"S", n, n, x, n, w, u, n, vt, n, s4[f], s4[f].size, *more, whole)


def functions(t, n):
    """name, the matrices that it changes, and the call"""
    a = matrix(t, n)
    b = matrix(t, n + 1)[:n, :n].copy(order="F")  # with a itself the results would be zeros nearly everywhere
    q, o = ("ungqr", "unmqr") if t in "cz" else ("orgqr", "ormqr")
    turn = b"C" if t in "cz" else b"T"
    spd = a * 0.1
    spd = np.asfortranarray((spd + spd.conj().T).astype(TYPES[t]))
    spd[np.arange(n), np.arange(n)] = n**0.5
    chol, lu, qr, tau, ipiv = spd.copy(order="F"), a.copy(order="F"), a.copy(order="F"), np.zeros(n, TYPES[t]), np.zeros(n, np.int32)
    pc(t + "potrf", b"L", n, chol, n)
    pc(t + "getrf", n, n, lu, n, ipiv)
    pc(t + "geqrf", n, n, qr, n, tau, w := space(pc, t, "geqrf", n, n, qr, n, tau), w.size)
    pivots = np.zeros(n, np.int32)
    yield "potrf", (spd,), lambda f, x: f(t + "potrf", b"L", n, x, n)
    yield "potrs", (b,), lambda f, x: f(t + "potrs", b"L", n, n, chol, n, x, n)
    yield "potri", (chol,), lambda f, x: f(t + "potri", b"L", n, x, n)
    yield "getrf", (a,), lambda f, x: f(t + "getrf", n, n, x, n, pivots)
    yield "getrs", (b,), lambda f, x: f(t + "getrs", b"N", n, n, lu, n, ipiv, x, n)
    yield "gesv", (a, b), lambda f, x, y: f(t + "gesv", n, n, x, n, pivots, y, n)
    s = {f: space(f, t, "getri", n, lu, n, ipiv) for f in (card, pc)}
    yield "getri", (lu,), lambda f, x: f(t + "getri", n, x, n, ipiv, s[f], s[f].size)
    s1 = {f: space(f, t, "geqrf", n, n, a, n, tau) for f in (card, pc)}
    yield "geqrf", (a,), lambda f, x: f(t + "geqrf", n, n, x, n, tau.copy(), s1[f], s1[f].size)
    s2 = {f: space(f, t, q, n, n, n, qr, n, tau) for f in (card, pc)}
    yield q, (qr,), lambda f, x: f(t + q, n, n, n, x, n, tau, s2[f], s2[f].size)
    s3 = {f: space(f, t, o, b"L", turn, n, n, n, qr, n, tau, b, n) for f in (card, pc)}
    yield o, (b,), lambda f, x: f(t + o, b"L", turn, n, n, n, qr, n, tau, x, n, s3[f], s3[f].size)


EIGEN = {"syevd", "heevd", "gesdd"}


def fastest(f, given, run):
    best, copies = np.inf, [x.copy(order="F") for x in given]
    for i in range(3):
        for x, y in zip(copies, given):
            x[...] = y
        start = time.perf_counter()
        info = run(f, *copies)
        took = time.perf_counter() - start
        if info:
            sys.exit(f"info {info}")
        best = min(best, took) if i or took > 2 else best  # the first call compiles kernels
        if took > 2:
            break
    return best * 1e3


if __name__ == "__main__":
    types = [x for x in sys.argv[1:] if x in TYPES] or ["s", "d"]
    names = [x for x in sys.argv[1:] if not x.isdigit() and x not in TYPES]
    for t in types:
        for n in (int(x) for x in sys.argv[1:] if x.isdigit()):
            row = []
            both = [functions(t, n)] if not names or set(names) - EIGEN else []
            both += [eigen(t, n)] if not names or set(names) & EIGEN else []
            for name, given, run in itertools.chain(*both):
                if not names or name in names:
                    mine, theirs = fastest(card, given, run), best_of_pc(lambda: fastest(pc, given, run))
                    row.append(f"{name} {mine:.0f}/{theirs:.0f}{'*' if mine < theirs else ''}")
            print(f"{t} {n}: ms card/PC: " + ", ".join(row), flush=True)
    if not ours.tt_winblas_open():
        sys.exit("the card had an error")
    ours.tt_winblas_close()
    print("Test Passed")
