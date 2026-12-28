# SPDX-License-Identifier: Apache-2.0
"""Products of packed matrices with tt_winblas.dll (xGEMM_PACK_GET_SIZE, _PACK and _COMPUTE): dll_packed.py [SIZE]

Each result has to be the same as that of the function without packing, for all kinds of arguments and with one or both matrices
packed. Those of float and double may differ by rounding."""

import ctypes
import itertools
import os
import pathlib
import sys

import numpy as np

os.environ.setdefault("TT_WINBLAS_CARD", "always")
FOLDER = pathlib.Path(os.environ.get("TT_WINBLAS_FOLDER") or pathlib.Path(__file__).resolve().parent.parent / "build")
ours = ctypes.CDLL(str(FOLDER / "tt_winblas.dll"))
I, P = ctypes.c_int, ctypes.c_void_p
N, T, PACKED, A, B = 111, 112, 151, 161, 162
#        type in C, types of a and b by columns, type of the result, the type of the offsets
KINDS = {
    "sgemm": (ctypes.c_float, np.float32, np.float32, np.float32, None),
    "dgemm": (ctypes.c_double, np.float64, np.float64, np.float64, None),
    "gemm_s8u8s32": (ctypes.c_float, np.int8, np.uint8, np.int32, ctypes.c_int8),
    "gemm_s16s16s32": (ctypes.c_float, np.int16, np.int16, np.int32, ctypes.c_int16),
}
at = lambda x: P(x.ctypes.data)


def numbers(rng, shape, dtype):
    if dtype in (np.float32, np.float64):
        return rng.standard_normal(shape).astype(dtype)
    low, high = max(-1000, np.iinfo(dtype).min), min(1000, np.iinfo(dtype).max)
    return rng.integers(low, high, shape, dtype, endpoint=True)


def check(name, layout, ta, tb, pack_a, pack_b, m, n, k, alpha, beta, more, fortran):
    real, type_a, type_b, type_c, zero = KINDS[name]
    rng, rows = np.random.default_rng(m + 3 * n + 5 * k), layout == 101
    if rows and name == "gemm_s8u8s32":
        type_a, type_b = type_b, type_a

    def matrix(high, wide, dtype):
        lines, length = (high, wide) if rows else (wide, high)
        return numbers(rng, (max(1, lines), length + more), dtype), max(1, length + more)

    a, lda = matrix(*((m, k) if ta == N else (k, m)), type_a)
    b, ldb = matrix(*((k, n) if tb == N else (n, k)), type_b)
    c, ldc = matrix(m, n, type_c)
    want = c.copy()
    offsets = [] if zero is None else [zero(3), zero(-5)]
    oc = np.array([11], np.int32)
    letter = {N: b"N", T: b"T", PACKED: b"P"}
    ref = lambda t, x: ctypes.byref(t(x))

    def gemm(function, how_a, how_b, x, ldx, y, ldy, to, with_alpha):
        if fortran:
            f, last = getattr(ours, function + "_"), [ref(real, beta), at(to), ref(I, ldc)]
            sizes = [ref(I, m), ref(I, n), ref(I, k)] + ([ref(real, alpha)] if with_alpha else [])
            if zero is None:
                f(letter[how_a], letter[how_b], *sizes, at(x), ref(I, ldx), at(y), ref(I, ldy), *last)
            else:
                f(letter[how_a], letter[how_b], b"F", *sizes, at(x), ref(I, ldx), ctypes.byref(offsets[0]), at(y), ref(I, ldy),
                  ctypes.byref(offsets[1]), *last, at(oc))  # fmt: skip
            return
        f = getattr(ours, "cblas_" + function)
        sizes = [m, n, k] + ([real(alpha)] if with_alpha else [])
        if zero is None:
            f(layout, how_a, how_b, *sizes, at(x), ldx, at(y), ldy, real(beta), at(to), ldc)
        else:
            f(layout, how_a, how_b, 173, *sizes, at(x), ldx, offsets[0], at(y), ldy, offsets[1], real(beta), at(to), ldc, at(oc))

    def packed(which, trans, x, ld):
        size = getattr(ours, name + "_pack_get_size_" if fortran else f"cblas_{name}_pack_get_size")
        size.restype = ctypes.c_size_t
        # The other size of the result can be another one than that of the product.
        sizes = (m, 1, k) if which == A else (1, n, k)
        many = size(b"A" if which == A else b"B", *(ref(I, s) for s in sizes)) if fortran else size(which, *sizes)
        to = np.full(many + 64, 77, np.uint8)
        # Of a real product, one of the matrices gets alpha.
        factor = [] if zero is not None else [alpha if which == (A if pack_a else B) else 1.0]
        if fortran:
            getattr(ours, name + "_pack_")(
                b"A" if which == A else b"B", letter[trans], *(ref(I, s) for s in sizes), *(ref(real, s) for s in factor), at(x), ref(I, ld), at(to))
        else:
            getattr(ours, f"cblas_{name}_pack")(layout, which, trans, *sizes, *(real(s) for s in factor), at(x), ld, at(to))
        assert np.all(to[many:] == 77), "wrote outside"
        return to

    gemm(name, ta, tb, a, lda, b, ldb, want, True)
    x, how_a, ldx = (packed(A, ta, a, lda), PACKED, 0) if pack_a else (a, ta, lda)
    y, how_b, ldy = (packed(B, tb, b, ldb), PACKED, 0) if pack_b else (b, tb, ldb)
    gemm(name + "_compute", how_a, how_b, x, ldx, y, ldy, c, zero is not None)
    if zero is not None:
        good = np.array_equal(c, want)
    else:  # the PC adds in another order if a matrix is transposed
        good = np.abs(c - want).max(initial=0) <= 4 * np.finfo(type_c).eps * max(1, k) ** 0.5 * (1 + np.abs(want).max(initial=0))
    if not good:
        print("WRONG", name, layout, ta, tb, pack_a, pack_b, m, n, k, alpha, beta, more, fortran, flush=True)
    return good


def main():
    large = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for name in KINDS:
        good = []
        for layout, ta, tb, (pack_a, pack_b) in itertools.product((101, 102), (N, T), (N, T), ((1, 0), (0, 1), (1, 1))):
            for m, n, k, alpha, beta, more in ((70, 33, 45, 1.0, 0.0, 0), (31, 64, 100, 0.5, 1.0, 7), (1, 1, 1, 1.0, 1.0, 0), (5, 6, 0, 1.0, 1.0, 1)):
                good.append(check(name, layout, ta, tb, pack_a, pack_b, m, n, k, alpha, beta, more, False))
                if layout == 102:
                    good.append(check(name, layout, ta, tb, pack_a, pack_b, m, n, k, alpha, beta, more, True))
        if large:
            for layout, how in itertools.product((101, 102), ((1, 0), (0, 1), (1, 1))):
                good.append(check(name, layout, N, T, *how, large, large + 5, large - 3, 1.0, 1.0, 2, False))
        print(f"{'ok   ' if all(good) else 'WRONG'} {name}: {len(good)} products, {good.count(False)} wrong", flush=True)
        if not all(good):
            sys.exit("wrong results")
    print("Test Passed", flush=True)


if __name__ == "__main__":
    main()
