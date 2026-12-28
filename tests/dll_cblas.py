# SPDX-License-Identifier: Apache-2.0
"""The cblas_ functions of tt_winblas.dll next to those of the library on the PC, with matrices stored by rows and by columns:
dll_cblas.py [s] [d] [c] [z]"""

import ctypes
import itertools
import os
import sys

import numpy as np

os.environ.setdefault("TT_WINBLAS_CARD", "always")
from dll_blas import TYPES  # noqa: E402
from dll_products import PREFIX, host, ours  # noqa: E402

ROWS, COLUMNS, N, T, C, UPPER, LOWER, NONUNIT, UNIT, LEFT, RIGHT = 101, 102, 111, 112, 113, 121, 122, 131, 132, 141, 142
SCALAR = {"s": ctypes.c_float, "d": ctypes.c_double}
rng = np.random.default_rng(5)
done = bad = 0


def numbers(t, rows, columns, order, more=3):
    """An array of the shape, with some numbers more between its rows or columns"""
    shape = (rows, columns + more) if order == ROWS else (rows + more, columns)
    x = rng.standard_normal(shape) + (1j * rng.standard_normal(shape) if t in "cz" else 0)
    return x.astype(TYPES[t], order="C" if order == ROWS else "F")


def lead(x, order):
    return x.shape[1] if order == ROWS else x.shape[0]


def compare(name, arguments, result, options):
    """Calls both libraries with the same arguments; `result` is one of them and is overwritten"""
    global done, bad
    done += 1
    answers = []
    for library, prefix in ((ours, ""), (host, PREFIX)):
        mine = result.copy(order="K")
        values = [ctypes.c_void_p((mine if x is result else x).ctypes.data) if isinstance(x, np.ndarray) else x for x in arguments]
        function = getattr(library, prefix + "cblas_" + name)
        function.restype = None
        function(*values)
        answers.append(mine)
    got, want = answers
    error = float(np.max(abs(got - want)) / np.max(abs(want))) / np.finfo(result.dtype).eps
    # Numbers that neither may write are the same bits, also outside of a triangle
    if not error < 100 or ((want == result) != (got == result)).mean() > 1e-3:
        bad += 1
        print(f"WRONG {name} {options}: error {error:.1f} eps", flush=True)


def scalar(t, x, real=False):
    if t in "cz" and not real:
        return np.array(x, TYPES[t])  # by its address
    return SCALAR[{"c": "s", "z": "d"}.get(t, t)](np.real(x))


def everything(t):
    m, n, k = 150, 97, 121
    a1, b1 = (0.5 - 1j, 0.25 + 2j) if t in "cz" else (-0.75, 0.5)
    hermitian = (False, True) if t in "cz" else (False,)
    for order in (ROWS, COLUMNS):
        name = "rows" if order == ROWS else "columns"
        for ta, tb in itertools.product((N, T, C), (N, T, C)):
            a, b = numbers(t, *((m, k) if ta == N else (k, m)), order), numbers(t, *((k, n) if tb == N else (n, k)), order)
            c = numbers(t, m, n, order)
            compare(t + "gemm", (order, ta, tb, m, n, k, scalar(t, a1), a, lead(a, order), b, lead(b, order), scalar(t, b1), c,
                                 lead(c, order)), c, (name, ta, tb))
        for h, side, uplo in itertools.product(hermitian, (LEFT, RIGHT), (UPPER, LOWER)):
            a, b, c = numbers(t, *(2 * (m if side == LEFT else n,)), order), numbers(t, m, n, order), numbers(t, m, n, order)
            compare(t + ("hemm" if h else "symm"), (order, side, uplo, m, n, scalar(t, a1), a, lead(a, order), b, lead(b, order),
                                                    scalar(t, b1), c, lead(c, order)), c, (name, side, uplo))
        for h, uplo, trans in itertools.product(hermitian, (UPPER, LOWER), (N, T)):
            trans = C if h and trans == T else trans
            shape = (n, k) if trans == N else (k, n)
            a, b, c = numbers(t, *shape, order), numbers(t, *shape, order), numbers(t, n, n, order)
            if h:
                np.fill_diagonal(c[:n, :n], c[:n, :n].diagonal().real)
            compare(t + ("herk" if h else "syrk"), (order, uplo, trans, n, k, scalar(t, a1, h), a, lead(a, order),
                                                    scalar(t, b1, h), c, lead(c, order)), c, (name, uplo, trans))
            compare(t + ("her2k" if h else "syr2k"), (order, uplo, trans, n, k, scalar(t, a1), a, lead(a, order), b,
                                                      lead(b, order), scalar(t, b1, h), c, lead(c, order)), c, (name, uplo, trans))
        size, other = 1056, 65
        a = numbers(t, size, size, order) / size**0.5
        a = a.astype(TYPES[t], order="K")
        np.fill_diagonal(a[:size, :size], 2)
        for function, side, uplo, trans, diag in itertools.product(("trmm", "trsm"), (LEFT, RIGHT), (UPPER, LOWER), (N, T, C),
                                                                   (NONUNIT, UNIT)):
            shape = (size, other) if side == LEFT else (other, size)
            b = numbers(t, *shape, order)
            compare(t + function, (order, side, uplo, trans, diag, *shape, scalar(t, a1), a, lead(a, order), b, lead(b, order)),
                    b, (name, side, uplo, trans, diag))


if __name__ == "__main__":
    for t in [x for x in sys.argv[1:] if x in TYPES] or TYPES:
        everything(t)
    if not ours.tt_winblas_open():
        sys.exit("the card had an error")
    ours.tt_winblas_close()
    print(f"{done} checks, {bad} wrong" + ("" if bad else "\nTest Passed"))
