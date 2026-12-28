# SPDX-License-Identifier: Apache-2.0
"""The functions of tt_winblas.dll for matrices, with all of their options: dll_blas.py [s] [d] [c] [z] [gemm symm syrk syr2k trmm trsm]

An error is relative to what the sizes of the numbers allow, |alpha||a||b| + |beta||c| for each number of the result; for
systems it is the residual. Numbers that a function has to leave alone are compared too.

With the environment variable ILP64=1 this program and dll_lapack.py call the functions for whole numbers of 64 bits, dgemm_64_
instead of dgemm_."""

import ctypes
import itertools
import os
import sys

import numpy as np

os.environ.setdefault("TT_WINBLAS_CARD", "always")
from dll_products import ours  # noqa: E402

TYPES = {"s": np.float32, "d": np.float64, "c": np.complex64, "z": np.complex128}
ILP64 = os.environ.get("ILP64") == "1"
INTEGER, SUFFIX = (ctypes.c_int64, "_64_") if ILP64 else (ctypes.c_int, "_")
WIDE = {"s": np.float64, "d": np.float64, "c": np.complex128, "z": np.complex128}
rng = np.random.default_rng(11)
done = bad = 0
worst = {}


def numbers(t, rows, columns, more=0):
    x = rng.standard_normal((rows + more, columns)) + (1j * rng.standard_normal((rows + more, columns)) if t in "cz" else 0)
    return np.asfortranarray(x.astype(TYPES[t]))[:rows]


def call(name, *arguments):
    def one(x):
        if isinstance(x, bytes):
            return ctypes.c_char_p(x)
        if isinstance(x, int):
            return ctypes.byref(INTEGER(x))
        return ctypes.c_void_p(x.ctypes.data)

    getattr(ours, name + SUFFIX)(*(one(x) for x in arguments))


def lead(x):
    return x.strides[1] // x.itemsize


def op(x, how):
    return x if how == b"N" else x.T if how == b"T" else x.conj().T


def check(name, t, got, want, size, before, options, where=True):
    """`before`: the whole array that `got` is a part of, as it was; `where` the function may write"""
    global done, bad
    done += 1
    eps = np.finfo(TYPES[t]).eps
    error = float(np.max(np.where(where, abs(got - want) / np.where(size > 0, size, 1), 0))) / eps
    worst[name] = max(worst.get(name, 0), error)
    whole = got if got.base is None else got.base
    changed = whole != before
    changed[: len(got)] &= ~np.broadcast_to(where, got.shape)
    if not error < 12 or changed.any():
        bad += 1
        print(f"WRONG {name} {options} {got.shape}: error {error:.1f} eps{', wrote where it must not' if changed.any() else ''}", flush=True)


def scalars(t):
    pairs = [(1, 0), (-0.75, 1), (1.5, -0.5)] + ([(0.5 - 1j, 0.25 + 2j)] if t in "cz" else [])
    return [tuple(np.array(x, TYPES[t]) for x in pair) for pair in pairs]


def full(a, lower, hermitian):
    x = np.tril(a, -1) if lower else np.triu(a, 1)
    d = np.diagonal(a)
    return x + (x.conj().T if hermitian else x.T) + np.diag(d.real if hermitian else d)


def gemm(t):
    ops = [b"N", b"T"] + ([b"C"] if t in "cz" else [])
    turns = itertools.cycle(scalars(t))
    for ta, tb in itertools.product(ops, ops):
        for m, n, k, more in ((130, 97, 165, 0), (33, 300, 64, 5)):
            alpha, beta = next(turns)
            a = numbers(t, *((m, k) if ta == b"N" else (k, m)), more)
            b, c = numbers(t, *((k, n) if tb == b"N" else (n, k)), more), numbers(t, m, n, more)
            before, x, y = c.base.copy() if more else c.copy(), op(a, ta).astype(WIDE[t]), op(b, tb).astype(WIDE[t])
            want, size = alpha * (x @ y) + beta * before[:m], abs(alpha) * (abs(x) @ abs(y)) + abs(beta * before[:m])
            call(t + "gemm", ta, tb, m, n, k, alpha, a, lead(a), b, lead(b), beta, c, lead(c))
            check(t + "gemm", t, c, want, size, before, (ta, tb, alpha, beta))


def symm(t):
    for hermitian in (False, True) if t in "cz" else (False,):
        name = t + ("hemm" if hermitian else "symm")
        turns = itertools.cycle(scalars(t))
        for side, uplo in itertools.product((b"L", b"R"), (b"L", b"U")):
            alpha, beta = next(turns)
            m, n = (200, 133) if side == b"L" else (133, 200)
            a, b, c = numbers(t, 200, 200, 3), numbers(t, m, n, 1), numbers(t, m, n, 2)
            before, x, y = c.base.copy(), full(a, uplo == b"L", hermitian).astype(WIDE[t]), b.astype(WIDE[t])
            x, y = (x, y) if side == b"L" else (y, x)
            want, size = alpha * (x @ y) + beta * before[:m], abs(alpha) * (abs(x) @ abs(y)) + abs(beta * before[:m])
            call(name, side, uplo, m, n, alpha, a, lead(a), b, lead(b), beta, c, lead(c))
            check(name, t, c, want, size, before, (side, uplo, alpha, beta))


def syrk(t, twice=False):
    for hermitian in (False, True) if t in "cz" else (False,):
        name = t + ("her" if hermitian else "syr") + ("2k" if twice else "k")
        turns = itertools.cycle(scalars(t))
        for (n, k), uplo, trans in itertools.product(((190, 77), (2100, 40)), (b"L", b"U"), (b"N", b"C" if hermitian else b"T")):
            alpha, beta = next(turns)
            if hermitian:
                beta = np.array(beta.real, TYPES["s" if t == "c" else "d"])
                alpha = alpha if twice else np.array(alpha.real, beta.dtype)
            shape = (n, k) if trans == b"N" else (k, n)
            a, b, c = numbers(t, *shape, 1), numbers(t, *shape, 2), numbers(t, n, n, 3)
            if hermitian:
                c[np.arange(n), np.arange(n)] = c.diagonal().real
            before = c.base.copy()
            x, y = op(a, trans).astype(WIDE[t]), op(b if twice else a, trans).astype(WIDE[t])
            if hermitian and trans == b"C":
                x, y = op(a, b"C").astype(WIDE[t]), op(b if twice else a, b"C").astype(WIDE[t])
            turn = (lambda z: z.conj().T) if hermitian else (lambda z: z.T)
            want, size = alpha * (x @ turn(y)), abs(alpha) * (abs(x) @ abs(y).T)
            if twice:
                want, size = want + turn(want), size + size.T
            want, size = want + beta * before[:n], size + abs(beta * before[:n])
            more = (b, lead(b)) if twice else ()
            call(name, uplo, trans, n, k, alpha, a, lead(a), *more, beta, c, lead(c))
            where = np.tri(n, dtype=bool) if uplo == b"L" else np.tri(n, dtype=bool).T
            check(name, t, c, want, size, before, (uplo, trans, alpha, beta), where)
            if hermitian and c.diagonal().imag.any():
                print("WRONG", name, "the diagonal is not real")


def triangular(t, function):
    turns = itertools.cycle([s[0] for s in scalars(t)])
    for side, uplo, trans, diag in itertools.product((b"L", b"R"), (b"L", b"U"), (b"N", b"T", b"C"), (b"N", b"U")):
        alpha = next(turns)
        size, other = 1100, 70
        m, n = (size, other) if side == b"L" else (other, size)
        a, b = numbers(t, size, size, 1), numbers(t, m, n, 2)
        a /= size**0.5
        a[np.arange(size), np.arange(size)] = 2 + a.diagonal()
        before = b.base.copy()
        x = (np.tril if uplo == b"L" else np.triu)(a).astype(WIDE[t])
        if diag == b"U":
            np.fill_diagonal(x, 1)
        x, y = op(x, trans), before[:m].astype(WIDE[t])
        call(t + function, side, uplo, trans, diag, m, n, alpha, a, lead(a), b, lead(b))
        z = b.astype(WIDE[t]) if function == "trsm" else y
        product, bound = (x @ z, abs(x) @ abs(z)) if side == b"L" else (z @ x, abs(z) @ abs(x))
        options = (side, uplo, trans, diag, alpha)
        if function == "trmm":
            check(t + function, t, b, alpha * product, abs(alpha) * bound, before, options)
        else:
            b[...] = b.dtype.type(0)  # only what is around it counts from here on
            residual = np.asfortranarray(product - alpha * y)
            check(t + function, t, residual, 0, bound + abs(alpha * y), residual.copy(), options)
            if not np.array_equal(b.base[m:], before[m:]):
                print("WRONG", t + function, options, "wrote where it must not")


FUNCTIONS = {"gemm": gemm, "symm": symm, "syrk": syrk, "syr2k": lambda t: syrk(t, True),
             "trmm": lambda t: triangular(t, "trmm"), "trsm": lambda t: triangular(t, "trsm")}
if __name__ == "__main__":
    types = [x for x in sys.argv[1:] if x in TYPES] or list(TYPES)
    for t, name in itertools.product(types, [x for x in sys.argv[1:] if x in FUNCTIONS] or FUNCTIONS):
        FUNCTIONS[name](t)
        if not ours.tt_winblas_open():
            sys.exit("the card had an error")
    ours.tt_winblas_close()
    print("largest errors in eps:", ", ".join(f"{k} {v:.1f}" for k, v in worst.items()))
    print(f"{done} checks, {bad} wrong" + ("" if bad else "\nTest Passed"))
