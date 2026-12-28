# SPDX-License-Identifier: Apache-2.0
"""Every function of tt_winblas.lapack that is not SciPy's, by what its results have to be: python_lapack.py [s] [d] [c] [z] [SIZE ...]"""

import os
import pathlib
import sys
import time

import numpy as np
import scipy.linalg.lapack as host

os.environ.setdefault("TT_WINBLAS_CARD", "always")
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from tt_winblas import _library, lapack  # noqa: E402

types = [t for t in "sdcz" if t in sys.argv] or list("sdcz")
sizes = [int(a) for a in sys.argv[1:] if a.isdigit()] or [33, 300, 700]
DTYPES = _library.TYPES
rng = np.random.default_rng(9)
bad = done = 0


def norm(x):
    return np.linalg.norm(np.asarray(x, np.complex128))


def check(name, error, t, factor=1.0):
    """error: relative; allowed are `factor` times 100 units of the last place"""
    global bad, done
    done += 1
    if not error < factor * 100 * np.finfo(DTYPES[t]).eps:
        bad += 1
        print(f"WRONG {name}: {error:.1e}", flush=True)


def numbers(t, m, n):
    x = rng.standard_normal((m, n))
    return x + 1j * rng.standard_normal((m, n)) if t in "cz" else x


def adjoint(x):
    return x.conj().T


def general(t, m, n):
    return np.asfortranarray(numbers(t, m, n), DTYPES[t])


def positive(t, n):
    a = numbers(t, n, n + 8)
    return np.asfortranarray(a @ adjoint(a) / n + np.eye(n), DTYPES[t])


def rows_in_order(piv, m):
    order = np.arange(m)
    for i, p in enumerate(piv):
        order[[i, p]] = order[[p, i]]
    return order


def call(t, name, *args, **options):
    before = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
    out = getattr(lapack, t + name)(*args, **options)
    if out[-1] != 0:
        check(f"{t}{name} {args[0].shape}: info {out[-1]}", np.inf, t)
    for x in out[:-1]:
        kinds = (DTYPES[t], DTYPES[t]().real.dtype) if name[2:] in ("ev", "evd", "evr") or name in ("gesdd", "gesvd") else (DTYPES[t],)
        if isinstance(x, np.ndarray) and x.dtype.kind in "fc" and (x.dtype not in kinds or not x.flags.f_contiguous):
            check(f"{t}{name}: {x.dtype}, by columns: {x.flags.f_contiguous}", np.inf, t)
    if not all(np.array_equal(a, b) for a, b in zip(args, before)):
        check(f"{t}{name} changed its input", np.inf, t)
    return out


def eigen(t, n):
    """Eigenvalues and singular values: what comes back has the shapes that SciPy's functions give"""
    wide = lambda x: np.asarray(x, np.complex128 if t in "cz" else np.float64)
    kind, x = "he" if t in "cz" else "sy", numbers(t, n, n)
    a = np.asfortranarray(x + adjoint(x), DTYPES[t])
    want = np.linalg.eigvalsh(wide(a))
    size = np.max(abs(want))

    def shapes(name, got, *args, **options):
        real = [y.shape if isinstance(y, np.ndarray) else type(y) for y in getattr(host, t + name)(*args, **options)]
        if [y.shape if isinstance(y, np.ndarray) else type(y) for y in got] != real:
            check(f"{t}{name} {options}: other shapes than {real}", np.inf, t)

    def look(name, w, v, values=want):
        check(f"{t}{name} {n} values", np.max(abs(w - values)) / size, t)
        if v is not None:
            check(f"{t}{name} {n} vectors", norm(wide(a) @ v - wide(v) * w) / size, t, 10)
            check(f"{t}{name} {n} orthogonal", norm(adjoint(wide(v)) @ v - np.eye(v.shape[1])), t, 10)

    for lower in (0, 1):
        half = (np.tril if lower else np.triu)(a)
        for name, more in (("ev", {}), ("evd", {}), ("ev", {"lwork": 40 * n}), ("evd", {"lwork": 3 * n * n + 6 * n + 1, "liwork": 5 * n + 3})):
            out = call(t, kind + name, half, lower=lower, **more)
            shapes(kind + name, out, half, lower=lower, **more)
            look(kind + name, *out[:2])
        out = call(t, kind + "evd", half, compute_v=0, lower=lower)
        shapes(kind + "evd", out, half, compute_v=0, lower=lower)
        look(kind + "evd", out[0], None)
        first, last = n // 5, n // 2
        for more, part in (
            ({}, slice(None)), ({"range": "I", "il": first + 1, "iu": last}, slice(first, last)),
            ({"range": "V", "vl": (want[first - 1] + want[first]) / 2, "vu": (want[last - 1] + want[last]) / 2}, slice(first, last)),
            ({"compute_v": 0}, slice(None)),
        ):  # fmt: skip
            out = w, z, m, *_ = call(t, kind + "evr", half, lower=lower, **more)
            shapes(kind + "evr", out, half, lower=lower, **more)
            count = len(want[part])
            check(f"{t}{kind}evr {n} {more}: {m} values", abs(m - count), t)
            look(kind + "evr", w[:count], z[:, :count] if z.size else None, want[part])
    for shape in ((n, n), (n + 70, n), (n, n + 70), (3 * n, n)):
        x, k = general(t, *shape), min(shape)
        want = np.linalg.svd(wide(x), compute_uv=False)
        for name, options in (("gesdd", {}), ("gesdd", {"full_matrices": 0}), ("gesdd", {"compute_uv": 0}), ("gesvd", {}), ("gesvd", {"full_matrices": 0})):
            out = u, s, vt, _ = call(t, name, x, **options)
            shapes(name, out, x, **options)
            check(f"{t}{name} {shape} {options} values", np.max(abs(s - want)) / want[0], t)
            if "compute_uv" not in options:
                check(f"{t}{name} {shape} {options} product", norm((wide(u[:, :k]) * s) @ vt[:k] - x) / want[0], t, 10)
                for y in (wide(u), adjoint(wide(vt))):
                    check(f"{t}{name} {shape} {options} orthogonal", norm(adjoint(y) @ y - np.eye(y.shape[1])), t, 10)


def everything(t, n):
    wide = lambda x: np.asarray(x, np.complex128 if t in "cz" else np.float64)
    q_name, by_q, back = ("ungqr", "unmqr", "C") if t in "cz" else ("orgqr", "ormqr", "T")
    exact = "z" if t in "cz" else "d"
    a, b, g = positive(t, n), general(t, n, 45), general(t, n, n)
    for lower in (0, 1):
        half = np.tril if lower else np.triu
        for order in (np.asfortranarray, np.ascontiguousarray):
            c, _ = call(t, "potrf", order(a), lower=lower)
        w = wide(c)
        check(f"{t}potrf {n} {lower}", norm((w @ adjoint(w) if lower else adjoint(w) @ w) - a) / norm(a), t)
        check(f"{t}potrf {n} {lower} clean", norm(w - half(w)), t)
        d, _ = call(t, "potrf", a, lower=lower, clean=0)
        check(f"{t}potrf {n} {lower} not clean", norm(d - half(d) - (a - half(a))) + norm(half(d) - c), t)
        x, _ = call(t, "potrs", c, b, lower=lower)
        check(f"{t}potrs {n} {lower}", norm(wide(a) @ x - b) / norm(b), t, 10)
        _, x, _ = call(t, "posv", a, b, lower=lower)
        check(f"{t}posv {n} {lower}", norm(wide(a) @ x - b) / norm(b), t, 10)
        i, _ = call(t, "potri", c, lower=lower)
        full = half(wide(i)) + adjoint(half(wide(i), -1 if lower else 1))
        check(f"{t}potri {n} {lower}", norm(full @ a - np.eye(n)) / np.sqrt(n), t, 10)
        i, _ = call(t, "lauum", c, lower=lower)
        check(f"{t}lauum {n} {lower}", norm(half(wide(i) - (adjoint(w) @ w if lower else w @ adjoint(w)))) / norm(a), t)
        tri = half(general(t, n, n) / DTYPES[t](n) + np.eye(n, dtype=DTYPES[t]))
        for unit in (0, 1):
            u = wide(tri).copy()
            if unit:
                np.fill_diagonal(u, 1)
            for trans in (0, 1, 2):
                x, _ = call(t, "trtrs", tri, b, lower=lower, trans=trans, unitdiag=unit)
                check(f"{t}trtrs {n} {lower}{trans}{unit}", norm((u, u.T, adjoint(u))[trans] @ x - b) / norm(b), t, 10)
            i, _ = call(t, "trtri", tri, lower=lower, unitdiag=unit)
            i = wide(half(i))
            if unit:
                np.fill_diagonal(i, 1)
            check(f"{t}trtri {n} {lower}{unit}", norm(i @ u - np.eye(n)) / np.sqrt(n), t, 10)
    for shape in ((n, n), (n + 70, n), (n, n + 70)):
        x, k = general(t, *shape), min(shape)
        lu, piv, _ = call(t, "getrf", x)
        l, u = np.tril(wide(lu[:, :k]), -1) + np.eye(shape[0], k), np.triu(wide(lu[:k]))
        check(f"{t}getrf {shape}", norm(l @ u - x[rows_in_order(piv, shape[0])]) / norm(x), t, 20)
        qr, tau, _, _ = call(t, "geqrf", x)
        q, _, _ = call(t, q_name, qr[:, :k], tau)
        check(f"{t}geqrf {shape}", norm(wide(q) @ np.triu(wide(qr[:k])) - x) / norm(x), t, 5)
        check(f"{t}orgqr {shape}", norm(adjoint(wide(q)) @ q - np.eye(k)) / np.sqrt(k), t, 5)
        for side, trans in (("L", "N"), ("L", back), ("R", "N"), ("R", back)):
            c = general(t, shape[0], 50) if side == "L" else general(t, 50, shape[0])
            got = call(t, by_q, side, trans, qr[:, :k], tau, c, 10000)[0]
            want = getattr(host, exact + by_q)(side, trans, wide(qr[:, :k]), wide(tau), wide(c), 10000)[0]
            check(f"{t}ormqr {shape} {side}{trans}", norm(got - want) / norm(want), t, 5)
        for trans in ("N", back):
            y = general(t, max(shape), 30)
            got, want = call(t, "gels", x, y, trans)[1], getattr(host, exact + "gels")(wide(x), wide(y), trans)[1]
            r = shape[1] if trans == "N" else shape[0]
            check(f"{t}gels {shape} {trans}", norm(got[:r] - want[:r]) / norm(want[:r]), t, 2000)
    lu, piv, _ = call(t, "getrf", g)
    size = np.linalg.cond(wide(g))
    for trans in (0, 1, 2):
        x, _ = call(t, "getrs", lu, piv, b, trans=trans)
        m = (wide(g), wide(g).T, adjoint(wide(g)))[trans]
        check(f"{t}getrs {n} {trans}", norm(m @ x - b) / (norm(g) * norm(x)), t, 10)
    lu, piv, x, _ = call(t, "gesv", g, b)
    check(f"{t}gesv {n}", norm(wide(g) @ x - b) / (norm(g) * norm(x)), t, 10)
    i, _ = call(t, "getri", lu, piv)
    check(f"{t}getri {n}", norm(wide(i) @ g - np.eye(n)) / np.sqrt(n), t, 10 * size)
    a[n - 1, n - 1] = -1
    if getattr(lapack, t + "potrf")(a, lower=1)[1] != n:
        check(f"{t}potrf {n} not positive", np.inf, t)
    g[0, 0] = np.nan
    if np.isfinite(getattr(lapack, t + "getrf")(g)[0]).all():
        check(f"{t}getrf {n} with NaN", np.inf, t)


for t in types:
    for n in sizes:
        start = time.time()
        everything(t, n)
        eigen(t, n)
        print(f"{t} {n}: {time.time() - start:.1f} s, {done} checks so far, {bad} wrong", flush=True)
n = 500
a, b = positive("d", n), general("d", n, 3)
for name, more in (("dsgesv", {}), ("dsposv", {"lower": 1}), ("dsposv", {})):
    *_, x, steps, info = getattr(lapack, name)(a, b[:, 0] if more else b, **more)
    check(f"{name}: info {info}, {steps} steps", norm(a @ x - (b[:, 0] if more else b)) / norm(b) + abs(info), "d")
_library.close()
print("Test Passed" if not bad else f"{bad} of {done} wrong")
