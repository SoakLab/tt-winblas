# SPDX-License-Identifier: Apache-2.0
"""LAPACK under the names, with the arguments and with the results it has in SciPy (scipy.linalg.lapack):

    from tt_winblas.lapack import dgetrf, dposv

    lu, piv, info = dgetrf(a)
    c, x, info = dposv(a, b, lower=1)

potrf, potrs, posv, potri, lauum, trtri, trtrs, getrf, getrs, gesv, getri, geqrf, orgqr, ormqr and gels (ungqr and unmqr for
complex numbers) for FP32 (s), FP64 (d), c and z are those of tt_winblas.dll, which has the products in them computed on the
card where that is faster. Everything else in scipy.linalg.lapack can be called here too, and is what SciPy has. `CARD` names
the functions of the first kind.

Results are stored by columns, as LAPACK has them."""

import numpy as np
import scipy.linalg.lapack as _host

from ._library import TYPES, by_columns, call, is_large, lead

CARD = []


def _library(names, types="sdcz"):
    """Makes a function for each name and type from maker(t, name, host): host is SciPy's function"""

    def add(maker):
        for name in names.split():
            for t in types:
                host = getattr(_host, t + name)
                function = maker(t, t + name, host)
                function.__name__ = function.__qualname__ = t + name
                function.__doc__ = host.__doc__
                globals()[t + name] = function
                CARD.append(t + name)
        return maker

    return add


def _uplo(lower):
    return b"L" if lower else b"U"


def _square(a):
    s = np.shape(a)
    return is_large(s) and s[0] == s[1]


def _fit(a, b):
    """If b has right-hand sides for a: a matrix, or one of them as a vector"""
    s = np.shape(b)
    return _square(a) and len(s) in (1, 2) and s[0] == len(a) and s[-1] > 0


def _sides(b, t, overwrite):
    """The right-hand sides, the matrix that LAPACK writes to, and the way back to the shape of b"""
    x = by_columns(b, t, overwrite)
    return x, x.reshape(len(x), -1, order="F")


def _run(name, *arguments):
    info = np.zeros(1, np.int32)
    call(name, *arguments, info)
    return int(info[0])


def _with_work(name, t, lwork, *arguments):
    """The same for a function that wants memory for its work: (work, info)"""
    if lwork is None:
        work = np.zeros(1, TYPES[t])
        _run(name, *arguments, work, -1)
        lwork = int(work[0].real)
    work = np.zeros(max(lwork, 1), TYPES[t])
    return work, _run(name, *arguments, work, lwork)


def _options(lwork):
    return {} if lwork is None else {"lwork": lwork}


# Cholesky


@_library("potrf")
def _potrf(t, name, host):
    def potrf(a, lower=0, clean=1, overwrite_a=0):
        if not _square(a):
            return host(a, lower, clean, overwrite_a)
        c = by_columns(a, t, overwrite_a)
        n = len(c)
        info = _run(name, _uplo(lower), n, c, lead(c))
        for j in range(n if clean else 0):
            c[slice(0, j) if lower else slice(j + 1, None), j] = 0
        return c, info

    return potrf


@_library("potrs")
def _potrs(t, name, host):
    def potrs(c, b, lower=0, overwrite_b=0):
        if not _fit(c, b):
            return host(c, b, lower, overwrite_b)
        a, (x, y) = np.asfortranarray(c, TYPES[t]), _sides(b, t, overwrite_b)
        return x, _run(name, _uplo(lower), len(a), y.shape[1], a, lead(a), y, lead(y))

    return potrs


@_library("posv")
def _posv(t, name, host):
    def posv(a, b, lower=0, overwrite_a=0, overwrite_b=0):
        if not _fit(a, b):
            return host(a, b, lower, overwrite_a, overwrite_b)
        c, (x, y) = by_columns(a, t, overwrite_a), _sides(b, t, overwrite_b)
        return c, x, _run(name, _uplo(lower), len(c), y.shape[1], c, lead(c), y, lead(y))

    return posv


@_library("potri lauum")
def _potri(t, name, host):
    def potri(c, lower=0, overwrite_c=0):
        if not _square(c):
            return host(c, lower, overwrite_c)
        a = by_columns(c, t, overwrite_c)
        return a, _run(name, _uplo(lower), len(a), a, lead(a))

    return potri


# Triangles


@_library("trtri")
def _trtri(t, name, host):
    def trtri(c, lower=0, unitdiag=0, overwrite_c=0):
        if not _square(c):
            return host(c, lower, unitdiag, overwrite_c)
        a = by_columns(c, t, overwrite_c)
        return a, _run(name, _uplo(lower), b"U" if unitdiag else b"N", len(a), a, lead(a))

    return trtri


@_library("trtrs")
def _trtrs(t, name, host):
    def trtrs(a, b, lower=0, trans=0, unitdiag=0, lda=None, overwrite_b=0):
        if not _fit(a, b) or lda not in (None, len(a)) or trans not in (0, 1, 2):
            more = {} if lda is None else {"lda": lda}
            return host(a, b, lower=lower, trans=trans, unitdiag=unitdiag, overwrite_b=overwrite_b, **more)
        c, (x, y) = np.asfortranarray(a, TYPES[t]), _sides(b, t, overwrite_b)
        how = _uplo(lower), b"NTC"[trans : trans + 1], b"U" if unitdiag else b"N"
        return x, _run(name, *how, len(c), y.shape[1], c, lead(c), y, lead(y))

    return trtrs


# LU. The rows are counted from 0 in Python.


@_library("getrf")
def _getrf(t, name, host):
    def getrf(a, overwrite_a=0):
        if not is_large(np.shape(a)):
            return host(a, overwrite_a)
        lu = by_columns(a, t, overwrite_a)
        piv = np.zeros(min(lu.shape), np.int32)
        info = _run(name, *lu.shape, lu, lead(lu), piv)
        return lu, piv - 1, info

    return getrf


@_library("getrs")
def _getrs(t, name, host):
    def getrs(lu, piv, b, trans=0, overwrite_b=0):
        if not _fit(lu, b) or np.shape(piv) != (len(lu),) or trans not in (0, 1, 2):
            return host(lu, piv, b, trans, overwrite_b)
        a, (x, y), rows = np.asfortranarray(lu, TYPES[t]), _sides(b, t, overwrite_b), np.asarray(piv, np.int32) + 1
        return x, _run(name, b"NTC"[trans : trans + 1], len(a), y.shape[1], a, lead(a), rows, y, lead(y))

    return getrs


@_library("gesv")
def _gesv(t, name, host):
    def gesv(a, b, overwrite_a=0, overwrite_b=0):
        if not _fit(a, b):
            return host(a, b, overwrite_a, overwrite_b)
        lu, (x, y) = by_columns(a, t, overwrite_a), _sides(b, t, overwrite_b)
        piv = np.zeros(len(lu), np.int32)
        info = _run(name, len(lu), y.shape[1], lu, lead(lu), piv, y, lead(y))
        return lu, piv - 1, x, info

    return gesv


@_library("getri")
def _getri(t, name, host):
    def getri(lu, piv, lwork=None, overwrite_lu=0):
        if not _square(lu) or np.shape(piv) != (len(lu),) or lwork is not None and lwork < len(lu):
            return host(lu, piv, overwrite_lu=overwrite_lu, **_options(lwork))
        a = by_columns(lu, t, overwrite_lu)
        return a, _with_work(name, t, lwork, len(a), a, lead(a), np.asarray(piv, np.int32) + 1)[1]

    return getri


# QR


@_library("geqrf")
def _geqrf(t, name, host):
    def geqrf(a, lwork=None, overwrite_a=0):
        if not is_large(np.shape(a)) or lwork is not None and lwork < np.shape(a)[1]:
            return host(a, overwrite_a=overwrite_a, **_options(lwork))
        qr = by_columns(a, t, overwrite_a)
        tau = np.zeros(min(qr.shape), TYPES[t])
        work, info = _with_work(name, t, lwork, *qr.shape, qr, lead(qr), tau)
        return qr, tau, work, info

    return geqrf


def _orgqr(t, name, host):
    def orgqr(a, tau, lwork=None, overwrite_a=0):
        s, k = np.shape(a), np.size(tau)
        if not is_large(s) or not s[0] >= s[1] >= k > 0 or np.ndim(tau) != 1 or lwork is not None and lwork < s[1]:
            return host(a, tau, overwrite_a=overwrite_a, **_options(lwork))
        q, tau = by_columns(a, t, overwrite_a), np.ascontiguousarray(tau, TYPES[t])
        work, info = _with_work(name, t, lwork, *s, k, q, lead(q), tau)
        return q, work, info

    return orgqr


def _ormqr(t, name, host):
    def ormqr(side, trans, a, tau, c, lwork, overwrite_c=0):
        s, u, k = np.shape(a), np.shape(c), np.size(tau)
        how = [x.encode() if isinstance(x, str) else x for x in (side, trans)]
        left = how[0] == b"L"
        if (
            not is_large(s, u) or how[0] not in (b"L", b"R") or how[1] not in (b"N", b"C" if t in "cz" else b"T")
            or np.ndim(tau) != 1 or not 0 < k <= s[1] or s[0] != u[0 if left else 1] or k > s[0] or lwork < u[1 if left else 0]
        ):  # fmt: skip
            return host(side, trans, a, tau, c, lwork, overwrite_c)
        x, tau, out = np.asfortranarray(a, TYPES[t]), np.ascontiguousarray(tau, TYPES[t]), by_columns(c, t, overwrite_c)
        work, info = _with_work(name, t, lwork, *how, *u, k, x, lead(x), tau, out, lead(out))
        return out, work, info

    return ormqr


_library("orgqr", "sd")(_orgqr)
_library("ungqr", "cz")(_orgqr)
_library("ormqr", "sd")(_ormqr)
_library("unmqr", "cz")(_ormqr)


@_library("gels")
def _gels(t, name, host):
    def gels(a, b, trans="N", lwork=None, overwrite_a=0, overwrite_b=0):
        s, u, how = np.shape(a), np.shape(b), trans.encode() if isinstance(trans, str) else trans
        if (
            not is_large(s) or len(u) not in (1, 2) or u[0] != max(s) or u[-1] == 0 or how not in (b"N", b"C" if t in "cz" else b"T")
            or lwork is not None and lwork < 2 * min(s) + max(max(s), u[1] if len(u) == 2 else 1)
        ):  # fmt: skip
            return host(a, b, trans=trans, overwrite_a=overwrite_a, overwrite_b=overwrite_b, **_options(lwork))
        lqr, (x, y) = by_columns(a, t, overwrite_a), _sides(b, t, overwrite_b)
        _, info = _with_work(name, t, lwork, how, *s, y.shape[1], lqr, lead(lqr), y, lead(y))
        return lqr, x, info

    return gels


# FP64 solutions with a factorization in FP32, which SciPy doesn't have


def _refined(name, a, b, *before):
    x, y, rows = np.asfortranarray(a, np.float64).copy(order="F"), np.array(b, np.float64, order="F"), np.shape(b)
    if x.ndim != 2 or x.shape[0] != x.shape[1] or y.ndim not in (1, 2) or len(y) != len(x):
        raise ValueError(f"{name}: matrices of shapes {x.shape} and {rows} do not fit")
    n, sides = len(x), y.reshape(len(y), -1, order="F")
    count, out, steps = sides.shape[1], np.zeros(rows, order="F"), np.zeros(1, np.int32)
    piv, work = np.zeros(n, np.int32), np.zeros((n, max(count, 1)), order="F")
    small, to = np.zeros(n * (n + count), np.float32), out.reshape(n, -1, order="F")
    pivots = (piv,) if name == "dsgesv" else ()
    info = _run(name, *before, n, count, x, max(n, 1), *pivots, sides, max(n, 1), to, max(n, 1), work, small, steps)
    return piv - 1, out, int(steps[0]), info


def dsgesv(a, b):
    """Solves a x = b in FP64 with an LU factorization in FP32: (piv, x, iter, info). iter is the number of times that the
    solution was refined, or negative if LAPACK had to factorize in FP64 after all."""
    return _refined("dsgesv", a, b)


def dsposv(a, b, lower=0):
    """The same for a symmetric positive definite matrix, with a Cholesky factorization: (x, iter, info)"""
    return _refined("dsposv", a, b, _uplo(lower))[1:]


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return getattr(_host, name)


def __dir__():
    return sorted({*globals(), *dir(_host)})


def get_lapack_funcs(names, arrays=(), dtype=None, ilp64=False):
    """scipy.linalg.lapack.get_lapack_funcs(), with the functions of this module where it has them"""
    found = _host.get_lapack_funcs(names, arrays, dtype, ilp64)

    def ours(function):
        name = getattr(function, "__name__", "").split()[-1:]  # "function dgetrf"
        return globals()[name[0]] if name and name[0] in CARD else function

    return ours(found) if isinstance(names, str) else [ours(f) for f in found]
