# SPDX-License-Identifier: Apache-2.0
"""BLAS under the names, with the arguments and with the results it has in SciPy (scipy.linalg.blas):

    from tt_winblas.blas import dgemm

    c = dgemm(1.0, a, b)

gemm, symm, hemm, syrk, herk, syr2k, her2k, trmm and trsm for FP32 (s), FP64 (d) and their complex numbers (c, z) are those
of tt_winblas.dll, which computes on the card where that is faster. Everything else in scipy.linalg.blas can be called here
too, and is what SciPy has. `CARD` names the functions of the first kind.

matmul_integer() is for whole numbers, which SciPy has no function for. NumPy multiplies them without BLAS, which takes long.

Results are stored by columns, as BLAS has them."""

import ctypes as _c

import numpy as np
import scipy.linalg.blas as _host

from ._library import TYPES, _dll, by_columns, call, is_large, lead, scalar


def _general(x, t, trans=0):
    """x as BLAS takes it, and the letter for what to do with it. An array by rows is the transpose of one by columns."""
    x, trans = np.asarray(x, TYPES[t]), int(trans)
    if t in "sd":
        trans = min(trans, 1)
    if not x.flags.f_contiguous:
        x, trans = (x.T, 1 - trans) if x.flags.c_contiguous and trans < 2 else (np.asfortranarray(x), trans)
    return x, b"NTC"[trans : trans + 1]


def _half(x, t, lower, conjugate=False):
    """The same for a matrix of which one triangle counts: the array, if that is the lower one, and if it is the transpose"""
    x = np.asarray(x, TYPES[t])
    if x.flags.f_contiguous:
        return x, bool(lower), False
    if x.flags.c_contiguous and not conjugate:
        return x.T, not lower, True
    return np.asfortranarray(x), bool(lower), False


def _uplo(lower):
    return b"L" if lower else b"U"


def _result(c, shape, t, beta, overwrite):
    """The array for the result, with what is in c, and beta"""
    if c is None:
        return np.zeros(shape, TYPES[t], order="F"), 0
    return by_columns(c, t, overwrite), beta


def _fit(c, shape):
    return c is None or np.shape(c) == shape


def _gemm(t, name):
    def gemm(alpha, a, b, beta=0.0, c=None, trans_a=0, trans_b=0, overwrite_c=0):
        s, u = np.shape(a), np.shape(b)
        if is_large(s, u) and trans_a in (0, 1, 2) and trans_b in (0, 1, 2):
            (m, k), (l, n) = s[::-1] if trans_a else s, u[::-1] if trans_b else u
            if k == l and _fit(c, (m, n)):
                (x, how_a), (y, how_b) = _general(a, t, trans_a), _general(b, t, trans_b)
                out, beta = _result(c, (m, n), t, beta, overwrite_c)
                call(name, how_a, how_b, m, n, k, scalar(alpha, t), x, lead(x), y, lead(y), scalar(beta, t), out, lead(out))
                return out
        return getattr(_host, name)(alpha, a, b, beta, c, trans_a, trans_b, overwrite_c)

    return gemm


def _symm(t, name):
    def symm(alpha, a, b, beta=0.0, c=None, side=0, lower=0, overwrite_c=0):
        s, u = np.shape(a), np.shape(b)
        if is_large(s, u) and s[0] == s[1] == u[1 if side else 0] and _fit(c, u):
            x, low, _ = _half(a, t, lower, name[1:] == "hemm")
            y, (out, beta) = np.asfortranarray(b, TYPES[t]), _result(c, u, t, beta, overwrite_c)
            sizes = scalar(alpha, t), x, lead(x), y, lead(y), scalar(beta, t), out, lead(out)
            call(name, b"R" if side else b"L", _uplo(low), *u, *sizes)
            return out
        return getattr(_host, name)(alpha, a, b, beta, c, side, lower, overwrite_c)

    return symm


def _syrk(t, name):
    hermitian = name[1:4] == "her"
    real = {"c": "s", "z": "d"}[t] if hermitian else t

    def syrk(alpha, a, beta=0.0, c=None, trans=0, lower=0, overwrite_c=0):
        s = np.shape(a)
        if is_large(s):
            n, k = s[::-1] if trans else s
            if _fit(c, (n, n)):
                x, (out, beta) = np.asfortranarray(a, TYPES[t]), _result(c, (n, n), t, beta, overwrite_c)
                how = b"N" if not trans else b"C" if hermitian else b"T"
                # Some callers have complex numbers for these, though they have to be real.
                alpha, beta = (np.real(z) for z in (alpha, beta)) if hermitian else (alpha, beta)
                call(name, _uplo(lower), how, n, k, scalar(alpha, real), x, lead(x), scalar(beta, real), out, lead(out))
                return out
        return getattr(_host, name)(alpha, a, beta, c, trans, lower, overwrite_c)

    return syrk


def _syr2k(t, name):
    hermitian = name[1:4] == "her"
    real = {"c": "s", "z": "d"}[t] if hermitian else t

    def syr2k(alpha, a, b, beta=0.0, c=None, trans=0, lower=0, overwrite_c=0):
        s = np.shape(a)
        if is_large(s) and np.shape(b) == s:
            n, k = s[::-1] if trans else s
            if _fit(c, (n, n)):
                x, y = np.asfortranarray(a, TYPES[t]), np.asfortranarray(b, TYPES[t])
                out, beta = _result(c, (n, n), t, beta, overwrite_c)
                how, beta = b"N" if not trans else b"C" if hermitian else b"T", np.real(beta) if hermitian else beta
                sizes = scalar(alpha, t), x, lead(x), y, lead(y), scalar(beta, real), out, lead(out)
                call(name, _uplo(lower), how, n, k, *sizes)
                return out
        return getattr(_host, name)(alpha, a, b, beta, c, trans, lower, overwrite_c)

    return syr2k


def _sided(t, name):
    """trmm and trsm"""

    def sided(alpha, a, b, side=0, lower=0, trans_a=0, diag=0, overwrite_b=0):
        s, u = np.shape(a), np.shape(b)
        if is_large(s, u) and s[0] == s[1] == u[1 if side else 0] and trans_a in (0, 1, 2):
            how = min(trans_a, 1) if t in "sd" else trans_a
            x, low, turned = _half(a, t, lower, how == 2)
            how, out = 1 - how if turned else how, by_columns(b, t, overwrite_b)
            sizes = scalar(alpha, t), x, lead(x), out, lead(out)
            call(name, b"R" if side else b"L", _uplo(low), b"NTC"[how : how + 1], b"U" if diag else b"N", *u, *sizes)
            return out
        return getattr(_host, name)(alpha, a, b, side, lower, trans_a, diag, overwrite_b)

    return sided


CARD = []
for _make, _types, _names in (
    (_gemm, "sdcz", ["gemm"]), (_symm, "sdcz", ["symm"]), (_symm, "cz", ["hemm"]), (_syrk, "sdcz", ["syrk"]),
    (_syrk, "cz", ["herk"]), (_syr2k, "sdcz", ["syr2k"]), (_syr2k, "cz", ["her2k"]), (_sided, "sdcz", ["trmm", "trsm"]),
):  # fmt: skip
    for _name in (t + n for n in _names for t in _types):
        _function = _make(_name[0], _name)
        _function.__name__ = _function.__qualname__ = _name
        _function.__doc__ = getattr(_host, _name).__doc__
        globals()[_name] = _function
        CARD.append(_name)


def _narrow(x, zero):
    """x - zero as int32"""
    info = np.iinfo(np.int32)
    if x.dtype == np.int32 and not zero:
        return x
    if x.size:
        least, most = int(x.min()) - zero, int(x.max()) - zero
        if least < info.min or most > info.max:
            raise ValueError(f"numbers from {least} to {most} do not fit into 32 bits")
    if not zero:
        return x.astype(np.int32)
    # Only the lowest 64 bits count for differences that are this small, also of numbers above 2^63.
    return (x.astype(np.uint64) - np.uint64(zero & 2**64 - 1)).astype(np.int32)


def _matmul_long(a, b):
    """a @ b as int64 for matrices of int32"""
    c = np.empty((a.shape[0], b.shape[1]), np.int64)

    def by_rows(x):
        turned = x.flags.f_contiguous and not x.flags.c_contiguous
        x = x if turned else np.ascontiguousarray(x)
        return 112 if turned else 111, x, max(1, x.shape[0 if turned else 1])

    (how_a, x, lda), (how_b, y, ldb) = by_rows(a), by_rows(b)
    at = lambda z: _c.c_void_p(z.ctypes.data)
    _dll.cblas_gemm_s32s32s64(101, how_a, how_b, *c.shape, a.shape[1], 1, at(x), lda, at(y), ldb, 0, at(c), max(1, c.shape[1]))
    return c


def matmul_integer(a, b, a_zero_point=0, b_zero_point=0):
    """(a - a_zero_point) @ (b - b_zero_point) for matrices of whole numbers, exactly

    The result is int32 for matrices of int8, uint8 and int16, and int64 if one of them has another type. Numbers of more than 32
    bits are taken if their values, less the zero point, fit into int32. For int8 and uint8 this is MatMulInteger of ONNX for two
    matrices. A result that does not fit is the nearest number that does."""
    a, b = np.asarray(a), np.asarray(b)
    for x, zero in ((a, a_zero_point), (b, b_zero_point)):
        if x.dtype.kind not in "iu":
            raise TypeError(f"the matrices have to be whole numbers, not {x.dtype}")
        if not np.iinfo(x.dtype).min <= zero <= np.iinfo(x.dtype).max:
            raise ValueError(f"the zero point {zero} is no {x.dtype}")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"no product of matrices of the shapes {a.shape} and {b.shape}")
    a, b = (x if x.dtype.isnative else x.astype(x.dtype.newbyteorder("=")) for x in (a, b))
    if any(x.dtype not in (np.int8, np.uint8, np.int16) for x in (a, b)):
        return _matmul_long(_narrow(a, int(a_zero_point)), _narrow(b, int(b_zero_point)))
    words = np.int16 in (a.dtype, b.dtype)
    if words:
        sign, offsets = 1, []
        matrices = [a.astype(np.int16, copy=False), b.astype(np.int16, copy=False)]
        for i, zero in enumerate((int(a_zero_point), int(b_zero_point))):
            if zero == -(2**15):  # 32768 is no int16, but x - zero is -(~x + 1 + zero)
                matrices[i], sign, zero = ~matrices[i], -sign, -1 - zero
            offsets.append(_c.c_int16(-zero))
        a, b = matrices
    if b.dtype == np.uint8 and a.dtype == np.int8:
        return matmul_integer(b.T, a.T, b_zero_point, a_zero_point).T
    if b.dtype == np.uint8:
        b, b_zero_point = (b ^ 128).view(np.int8), b_zero_point - 128
    kind, zero = ("s8", _c.c_int8) if a.dtype == np.int8 else ("u8", _c.c_uint8)
    c = np.empty((a.shape[0], b.shape[1]), np.int32)

    def by_rows(x):
        turned = x.flags.f_contiguous and not x.flags.c_contiguous
        x = x if turned else np.ascontiguousarray(x)
        return (112 if turned else 111) if words else _c.c_char(b"T" if turned else b"N"), x, max(1, x.shape[0 if turned else 1])

    (how_a, x, lda), (how_b, y, ldb) = by_rows(a), by_rows(b)
    at = lambda z: _c.c_void_p(z.ctypes.data)
    if words:
        _dll.cblas_gemm_s16s16s32(
            101, how_a, how_b, 173, *c.shape, a.shape[1], _c.c_float(sign), at(x), lda, offsets[0], at(y), ldb, offsets[1], _c.c_float(0),
            at(c), max(1, c.shape[1]), at(np.zeros(1, np.int32)))  # fmt: skip
        return c
    error = getattr(_dll, f"dnnl_gemm_{kind}s8s32")(
        how_a, how_b, _c.c_char(b"F"), *map(_c.c_int64, (*c.shape, a.shape[1])), _c.c_float(1), at(x), _c.c_int64(lda),
        zero(a_zero_point), at(y), _c.c_int64(ldb), _c.c_int8(b_zero_point), _c.c_float(0), at(c), _c.c_int64(max(1, c.shape[1])),
        at(np.zeros(1, np.int32)))  # fmt: skip
    if error:
        raise ValueError(f"dnnl_gemm_{kind}s8s32 returned {error}")
    return c


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return getattr(_host, name)


def __dir__():
    return sorted({*globals(), *dir(_host)})


def get_blas_funcs(names, arrays=(), dtype=None, ilp64=False):
    """scipy.linalg.blas.get_blas_funcs(), with the functions of this module where it has them"""
    found = _host.get_blas_funcs(names, arrays, dtype, ilp64)

    def ours(function):
        name = getattr(function, "__name__", "").split()[-1:]  # "function dgemm"
        return globals()[name[0]] if name and name[0] in CARD else function

    return ours(found) if isinstance(names, str) else [ours(f) for f in found]
