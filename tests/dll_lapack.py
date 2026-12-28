# SPDX-License-Identifier: Apache-2.0
"""The LAPACK functions of tt_winblas.dll that use the card, with all of their options: dll_lapack.py [s] [d] [c] [z] [NAME...] [SIZE...]

What is checked are residuals, as the tests of LAPACK itself do: |A - L L^H| / (n |A| eps) and so on, which should be small numbers.
Those of the library on the PC are printed next to them."""

import ctypes
import itertools
import os
import sys
import time

import numpy as np

os.environ.setdefault("TT_WINBLAS_CARD", "always")
from dll_blas import INTEGER, SUFFIX, TYPES, WIDE, lead, numbers, op  # noqa: E402
from dll_products import PREFIX, host, ours  # noqa: E402

done = bad = 0
worst = {}
rng = np.random.default_rng(3)
norm = np.linalg.norm


class Library:
    def __init__(self, library, prefix, integer=ctypes.c_int, suffix="_"):
        self.library, self.prefix, self.integer, self.suffix = library, prefix, integer, suffix

    def __call__(self, name, *arguments, chars=0):
        """info of a LAPACK function"""
        info = self.integer(-99)
        given = arguments
        if self.integer is not ctypes.c_int:  # the rows that were exchanged
            arguments = [x.astype(np.int64) if isinstance(x, np.ndarray) and x.dtype == np.int32 else x for x in given]
        values = [ctypes.c_char_p(x) if isinstance(x, bytes) else ctypes.byref(self.integer(x)) if isinstance(x, int)
                  else ctypes.c_void_p(x.ctypes.data) for x in arguments]
        lengths = [ctypes.c_size_t(1) for x in arguments if isinstance(x, bytes)]
        getattr(self.library, self.prefix + name + self.suffix)(*values, ctypes.byref(info), *lengths)
        for x, y in zip(given, arguments):
            if x is not y:
                x[...] = y
        return info.value


card, pc = Library(ours, "", INTEGER, SUFFIX), Library(host, PREFIX)


def check(name, t, residuals, options, untouched=True):
    """`residuals` of the card and of the PC, as norms that are already relative"""
    global done, bad
    done += 1
    eps = np.finfo(TYPES[t]).eps
    mine, theirs = (float(r) / eps for r in residuals)
    old = worst.get(name, (0, 0))
    worst[name] = max(old[0], mine), max(old[1], theirs)
    if not mine < max(30, 3 * theirs) or not untouched:
        bad += 1
        print(f"WRONG {name} {options}: residual {mine:.2f}, that of the PC {theirs:.2f}{'' if untouched else ', wrote where it must not'}", flush=True)


def both(x):
    """Two copies with the same numbers around them"""
    whole = x if x.base is None else x.base
    return [whole.copy(order="F")[: len(x)] for _ in range(2)]


def same_around(got, before, where=None):
    """If nothing changed but the numbers at `where`"""
    changed = (got if got.base is None else got.base) != (before if before.base is None else before.base)
    changed[: len(got)] &= True if where is None else ~where
    if where is None:
        changed[: len(got)] = False
    return not changed.any()


def wide(t, x):
    return x.astype(WIDE[t])


def work(t, n):
    return np.zeros(max(1, n), TYPES[t])


def positive(t, n):
    x = numbers(t, n, n)
    a = numbers(t, n, n, 3)
    a[...] = x @ x.conj().T / n + np.eye(n)
    a[np.arange(n), np.arange(n)] = a.diagonal().real
    return a


def triangle(a, lower):
    return np.tril(a) if lower else np.triu(a)


def mask(n, lower):
    x = np.tri(n, dtype=bool)
    return x if lower else x.T


def cholesky(t, n):
    a, b = positive(t, n), numbers(t, n, 40, 2)
    x = wide(t, a)
    for uplo in (b"L", b"U"):
        lower = uplo == b"L"
        out = {}
        for i, f in enumerate((card, pc)):
            c, r, s, inv, g = both(a)[0], both(b)[0], both(b)[0], both(a)[0], both(a)[0]
            info = [f(t + "potrf", uplo, n, c, lead(c)), f(t + "potrs", uplo, n, 40, c, lead(c), r, lead(r)),
                    f(t + "posv", uplo, n, 40, inv, lead(inv), s, lead(s)), f(t + "potri", uplo, n, inv, lead(inv))]
            g[...] = c
            info.append(f(t + "lauum", uplo, n, g, lead(g)))
            z = wide(t, triangle(c, lower))
            product = z @ z.conj().T if lower else z.conj().T @ z
            whole = triangle(wide(t, inv), lower)
            whole = whole + whole.conj().T - np.diag(whole.diagonal())
            other = z.conj().T @ z if lower else z @ z.conj().T
            out[i] = [norm(product - x) / norm(x) / n, *(norm(x @ wide(t, y) - wide(t, b)) / norm(x) / norm(y) / n for y in (r, s)),
                      norm(x @ whole - np.eye(n)) / norm(x) / norm(whole) / n,
                      norm(triangle(wide(t, g) - other, lower)) / norm(other) / n]
            if any(info):
                check(t + "potrf", t, (np.inf, 0), (uplo, "info", info))
            if i == 0:
                fine = [same_around(c, a, mask(n, lower)), same_around(r, b), same_around(s, b), same_around(inv, a, mask(n, lower)),
                        same_around(g, c, mask(n, lower))]
        for name, mine, theirs, ok in zip(("potrf", "potrs", "posv", "potri", "lauum"), out[0], out[1], fine):
            check(t + name, t, (mine, theirs), (uplo, n), ok)
        # Not positive: the same order as the PC finds
        c, d = both(a)
        for y in (c, d):
            y[n * 2 // 3, n * 2 // 3] = -1
        found = card(t + "potrf", uplo, n, c, lead(c)), pc(t + "potrf", uplo, n, d, lead(d))
        check(t + "potrf", t, (0 if found[0] == found[1] > 0 else np.inf, 0), (uplo, "not positive", found))


def triangles(t, n):
    a = numbers(t, n, n, 1) / n**0.5
    a = np.asfortranarray(a)
    a[np.arange(n), np.arange(n)] = 2
    b = numbers(t, n, 50, 2)
    for uplo, diag in itertools.product((b"L", b"U"), (b"N", b"U")):
        x = wide(t, triangle(a, uplo == b"L"))
        if diag == b"U":
            np.fill_diagonal(x, 1)
        out = []
        for f in (card, pc):
            c = a.copy(order="F")
            info = f(t + "trtri", uplo, diag, n, c, n)
            y = wide(t, triangle(c, uplo == b"L"))
            if diag == b"U":
                np.fill_diagonal(y, 1)
            out.append(norm(x @ y - np.eye(n)) / norm(x) / norm(y) / n if info == 0 else np.inf)
            if f is card:
                fine = same_around(c, a, mask(n, uplo == b"L") if diag == b"N" else mask(n, uplo == b"L") & ~np.eye(n, dtype=bool))
        check(t + "trtri", t, out, (uplo, diag, n), fine)
        for trans in (b"N", b"T", b"C"):
            out = []
            for f, c in zip((card, pc), both(b)):
                info = f(t + "trtrs", uplo, trans, diag, n, 50, a, n, c, lead(c))
                out.append(norm(op(x, trans) @ wide(t, c) - wide(t, b)) / norm(x) / norm(c) / n if info == 0 else np.inf)
                fine = same_around(c, b) if f is card else fine
            check(t + "trtrs", t, out, (uplo, trans, diag, n), fine)
    c = a.copy(order="F")
    c[n // 2, n // 2] = 0
    found = [f(t + "trtrs", b"L", b"N", b"N", n, 50, c, n, both(b)[0], lead(b)) for f in (card, pc)]
    check(t + "trtrs", t, (0 if found[0] == found[1] == n // 2 + 1 else np.inf, 0), ("singular", found))


def lu(t, n):
    for m, k in ((n, n), (n + 170, n), (n, n + 170)):
        a = numbers(t, m, k, 3)
        out = []
        for f, c in zip((card, pc), both(a)):
            pivots = np.zeros(min(m, k), np.int32)
            info = f(t + "getrf", m, k, c, lead(c), pivots)
            order = np.arange(m)
            for i, p in enumerate(pivots - 1):
                order[[i, p]] = order[[p, i]]
            s = min(m, k)
            low, high = np.tril(wide(t, c)[:, :s], -1) + np.eye(m, s), np.triu(wide(t, c)[:s])
            out.append(norm(low @ high - wide(t, a)[order]) / norm(a) / max(m, k) if info == 0 and abs(low).max() <= 1.0001 * 2**0.5 else np.inf)
            fine = same_around(c, a) if f is card else fine
            if m == k:
                (mine, order1) = (c, pivots) if f is card else (mine, order1)
        check(t + "getrf", t, out, (m, k), fine)
    a, b = numbers(t, n, n, 3), numbers(t, n, 40, 1)
    x = wide(t, a)
    for f in (card, pc):
        c, pivots = both(a)[0], np.zeros(n, np.int32)
        r = both(b)[0]
        info = f(t + "gesv", n, 40, c, lead(c), pivots, r, lead(r))
        residuals = {"gesv": norm(x @ wide(t, r) - wide(t, b)) / norm(x) / norm(r) / n if info == 0 else np.inf}
        fine = {"gesv": same_around(r, b)}
        for trans in (b"N", b"T", b"C"):
            r = both(b)[0]
            info = f(t + "getrs", trans, n, 40, c, lead(c), pivots, r, lead(r))
            name = "getrs " + trans.decode()
            residuals[name] = norm(op(x, trans) @ wide(t, r) - wide(t, b)) / norm(x) / norm(r) / n if info == 0 else np.inf
            fine[name] = same_around(r, b)
        info = f(t + "getri", n, c, lead(c), pivots, work(t, 64 * n), 64 * n)
        y = wide(t, c)
        residuals["getri"] = norm(x @ y - np.eye(n)) / norm(x) / norm(y) / n if info == 0 else np.inf
        fine["getri"] = same_around(c, a)
        if f is card:
            mine, ok = residuals, fine
    for name in mine:
        check(t + name.split()[0], t, (mine[name], residuals[name]), (name, n), ok[name])
    # A column of zeros
    c, d = both(a)
    found = []
    for f, y in ((card, c), (pc, d)):
        y[:, n * 2 // 3] = 0
        found.append(f(t + "getrf", n, n, y, lead(y), np.zeros(n, np.int32)))
    check(t + "getrf", t, (0 if found[0] == found[1] > 0 else np.inf, 0), ("singular", found))


def qr(t, n):
    orgqr, ormqr = ("ungqr", "unmqr") if t in "cz" else ("orgqr", "ormqr")
    turn = b"C" if t in "cz" else b"T"
    for m, k in ((n, n), (2 * n, n), (n, n + 170)):
        a, s = numbers(t, m, k, 3), min(m, k)
        out, fine = {}, {}
        for i, (f, c) in enumerate(zip((card, pc), both(a))):
            tau, space = np.zeros(s, TYPES[t]), work(t, 64 * (m + k))
            info = [f(t + "geqrf", m, k, c, lead(c), tau, space, space.size)]
            r = np.triu(wide(t, c)[:s])
            out[i], fine[i] = [], [same_around(c, a)]
            for columns in {s, m}:  # the first columns of Q, and all of them
                q = np.zeros((m, columns), TYPES[t], order="F")
                q[:, :s] = c[:, :s]
                info.append(f(t + orgqr, m, columns, s, q, m, tau, space, space.size))
                z = wide(t, q)
                out[i] += [norm(z[:, :s] @ r - wide(t, a)) / norm(a) / m, norm(z.conj().T @ z - np.eye(columns)) / m]
                fine[i] += [True, True]
            if m == columns:
                whole = z
            else:
                q = np.zeros((m, m), TYPES[t], order="F")
                q[:, :s] = c[:, :s]
                pc(t + orgqr, m, m, s, q, m, tau, space, space.size)
                whole = wide(t, q)
            for side, trans in itertools.product((b"L", b"R"), (b"N", turn)):
                y = numbers(t, *((m, 70) if side == b"L" else (70, m)), 2) if i == 0 else kept[side, trans]
                if i == 0:
                    kept = {} if (side, trans) == (b"L", b"N") else kept
                    kept[side, trans] = y
                d = both(y)[0]
                info.append(f(t + ormqr, side, trans, *y.shape, s, c, lead(c), tau, d, lead(d), space, space.size))
                want = op(whole, b"C" if trans == turn else b"N")
                want = want @ wide(t, y) if side == b"L" else wide(t, y) @ want
                out[i].append(norm(wide(t, d) - want) / norm(y) / m)
                fine[i].append(same_around(d, y))
            if any(info):
                check(t + "geqrf", t, (np.inf, 0), ("info", info, m, k))
        names = ["geqrf"] + [orgqr] * (len(out[0]) - 5) + [ormqr] * 4
        for j, name in enumerate(names):
            check(t + name, t, (out[0][j], out[1][j]), (m, k, j), fine[0][j] if j < len(fine[0]) else True)
    # Least squares
    for m, k in ((n, n), (2 * n, n), (n, n + 60)):
        a = numbers(t, m, k, 1)
        for trans in (b"N", turn):
            x = op(wide(t, a), b"C" if trans == turn else b"N")
            rows, columns = x.shape
            b, out = numbers(t, max(m, k), 20, 1), []
            for f, r in zip((card, pc), both(b)):
                c, space = both(a)[0], work(t, 64 * (m + k))
                info = f(t + "gels", trans, m, k, 20, c, lead(c), r, lead(r), space, space.size)
                y = wide(t, r)[:columns]
                rest = x @ y - wide(t, b)[:rows]
                # The rest is orthogonal to all columns; there is none if there are as many unknowns.
                left = x.conj().T @ rest if rows > columns else rest
                size = (norm(x) if rows > columns else 1) * norm(x) * norm(y) * rows
                out.append(norm(left) / size if info == 0 else np.inf)
                fine = same_around(r, b) if f is card else fine
            check(t + "gels", t, out, (trans, m, k), fine)


def hermitian(t, n):
    """Matrices with eigenvalues of many kinds"""
    x = numbers(t, n, n)
    yield "any", (x + x.conj().T) / 2
    q = np.linalg.qr(wide(t, x))[0]
    alone = np.arange(1, n + 1) / n
    for name, w in (("few values", np.round(4 * alone)), ("one value but for one", np.where(alone < 1, 1, 2)), ("rank 5", np.where(alone * n <= 5, alone, 0)),
                    ("many sizes", 10.0 ** (-(6 if t in "sc" else 14) * alone))):
        a = (q * w) @ q.conj().T
        yield name, (a + a.conj().T) / 2
    yield "diagonal", np.diag(np.cos(np.arange(n)))
    half = np.diag(abs(np.arange(n) - n // 2) % 21 - 10.0)  # copies of a matrix with pairs of eigenvalues that are nearly the same
    off = np.where(np.arange(1, n) % 21, 1.0, 1e-7)
    yield "nearly the same pairs", half + np.diag(off, 1) + np.diag(off, -1)
    yield "zeros", np.zeros((n, n))


def values_and_vectors(t, x, w, z):
    """The residual of a z = z w, and how far z^H z is from I"""
    z, size = wide(t, z), max(norm(x), np.finfo(TYPES[t]).tiny)
    return [norm(x @ z - z * w.astype(WIDE[t])) / size / len(x) ** 0.5, norm(z.conj().T @ z - np.eye(z.shape[1])) / len(x)]


def eigen(t, n):
    real, c = np.zeros(0, TYPES[t]).real.dtype, t in "cz"
    he = "he" if c else "sy"
    eps = np.finfo(real).eps
    cases = [(kind, x, 1.0) for kind, x in hermitian(t, n)]
    for size in (1e-15, 1e-8, 1e15) if t in "sc" else (1e-150, 1e-20, 1e150):
        cases.append((f"all times {size}", cases[0][1], size))
    for number, (kind, x, scale) in enumerate(cases):
        a = numbers(t, n, n, 2)
        a[...] = x * scale
        x = wide(t, a)
        for uplo in (b"L", b"U") if number < 2 else (b"L",):
            given = a.copy(order="F") if a.base is None else both(a)[0]
            given[~mask(n, uplo == b"L")] = np.nan  # the other triangle isn't read
            space, whole, rspace = work(t, 1 + 6 * n + 2 * n * n), np.zeros(10 * n + 3, np.int32), np.zeros(24 * n + 2 * n * n + 1, real)
            extra = [rspace] if c else []
            sized = [rspace, rspace.size] if c else []
            limits = np.zeros(1, real), np.zeros(1, real), np.zeros(1, real)
            exact = None
            for name, jobz, which in (("evd", b"V", b"A"), ("evd", b"N", b"A"), ("ev", b"V", b"A"), ("ev", b"N", b"A"), ("evr", b"V", b"A"),
                                      ("evr", b"N", b"A"), ("evr", b"V", b"I"), ("evr", b"V", b"V")):
                if number >= 2 and name != "evd" or number and which != b"A":
                    continue
                out, fine = [], True
                for f in (card, pc):
                    y, w, z, m = both(given)[0], np.zeros(n + 1, real), numbers(t, n, n + 1, 3), n
                    before = z.base.copy()
                    il, iu = 5, n // 3
                    if name == "evr":
                        if which == b"V":  # the same ones as with "I"
                            limits[0][:], limits[1][:] = (exact[3] + exact[4]) / 2, (exact[iu - 1] + exact[iu]) / 2
                        count, support = np.zeros(1, np.int32), np.zeros(2 * n, np.int32)
                        info = f(t + he + name, jobz, which, uplo, n, y, lead(y), limits[0], limits[1], il, iu, limits[2], count, w, z, lead(z),
                                 support, space, space.size, *sized, whole, whole.size)
                        m = int(count[0]) if f.integer is ctypes.c_int else int(count.view(np.int32)[0])
                        fine &= m == (n if which == b"A" else iu - il + 1)
                        changed = before != z.base
                        changed[:n, : m if jobz == b"V" else 0] = False
                        fine &= not changed.any()
                        z = z[:, :m]
                    elif name == "ev":
                        info = f(t + he + name, jobz, uplo, n, y, lead(y), w, space, space.size, *extra)
                        z = y
                    else:
                        info = f(t + he + name, jobz, uplo, n, y, lead(y), w, space, space.size, *sized, whole, whole.size)
                        z = y
                    if name != "evr" or f is card:
                        fine &= same_around(y, given)
                    fine &= w[n] == 0 and bool((np.diff(w[:m]) >= 0).all())
                    if exact is None:
                        exact = np.linalg.eigvalsh(x).astype(np.float64)
                    first = 0 if which == b"A" else il - 1
                    got = [abs(w[:m].astype(np.float64) - exact[first : first + m]).max() / max(abs(exact).max(), np.finfo(real).tiny) / n**0.5]
                    if jobz == b"V":
                        got += values_and_vectors(t, x, w[:m], z)
                    out.append(got if info == 0 else [np.inf] * 3)
                for part, mine, theirs in zip(("values", "vectors", "orthogonal"), *out):
                    check(f"{t}{he}{name} {part}", t, (mine, theirs), (kind, jobz, which, uplo, n), fine)


def any_shape(t, m, n):
    """Matrices with singular values of many kinds"""
    x, k = numbers(t, m, n), min(m, n)
    yield "any", x
    u, v = (np.linalg.qr(wide(t, numbers(t, size, k)))[0] for size in (m, n))
    alone = np.arange(1, k + 1) / k
    for name, s in (("few values", np.round(4 * alone)), ("one value but for one", np.where(alone < 1, 1, 2)), ("rank 5", np.where(alone * k <= 5, alone, 0)),
                    ("many sizes", 10.0 ** (-(6 if t in "sc" else 14) * alone))):
        yield name, (u * s) @ v.conj().T
    yield "diagonal", np.eye(m, n) * np.cos(np.arange(n))
    yield "two diagonals", np.eye(m, n) + np.eye(m, n, 1)
    yield "zeros", np.zeros((m, n))


def singular(t, n):
    real, c = np.zeros(0, TYPES[t]).real.dtype, t in "cz"
    least = np.finfo(real).tiny
    for number, (m, k) in enumerate(((n, n), (n + 70, n), (n, n + 70), (3 * n, n), (n, 3 * n))):
        start = time.time()
        cases = [(kind, x, 1.0) for kind, x in any_shape(t, m, k)][: None if number == 0 else 2]
        if number == 0:
            for size in (1e-12, 1e-8, 1e12) if t in "sc" else (1e-130, 1e-20, 1e130):
                cases.append((f"all times {size}", cases[0][1], size))
        for which, (kind, x, scale) in enumerate(cases):
            a = numbers(t, m, k, 2)
            a[...] = x * scale
            x, small = wide(t, a), min(m, k)
            exact = np.linalg.svd(x, compute_uv=False).astype(np.float64)
            size = max(exact[0], least)
            jobs = [("gesdd", job, job) for job in "SNAO"]
            jobs += [("gesvd", u, v) for u, v in ("SS", "NN", "AA", "OS", "SO", "NS", "SN", "AN", "NO", "ON")]
            if which:
                jobs = jobs[:2] + (jobs[4:5] if which < 3 else [])
            if n > 1000:  # gesvd takes long on the PC
                jobs = [x for x in jobs if x[0] == "gesdd" or x[1:] == ("O", "S")]
            for name, left, right in jobs:
                out, fine = [], True
                for f in (card, pc):
                    y, s = both(a)[0], np.zeros(small + 1, real)
                    wide_u, high_v = {"A": m, "N": 0}.get(left, small), {"A": k, "N": 0}.get(right, small)
                    u, vt = numbers(t, m, max(wide_u, 1) + 1, 2), numbers(t, max(high_v, 1), k + 1, 2)
                    before = u.base.copy(), vt.base.copy()
                    rspace, whole = np.zeros(5 * small * small + 7 * small + 2 * max(m, k) * small if c else 1, real), np.zeros(8 * small, np.int32)
                    best = work(t, 1)
                    for space in (best, None):
                        lwork = -1 if space is best else int(best[0].real)
                        space = best if space is best else work(t, lwork)
                        given = [m, k, y, lead(y), s, u, lead(u), vt, lead(vt), space, lwork, *([rspace] if c else [])]
                        if name == "gesdd":
                            info = f(t + name, left.encode(), *given, whole)
                        else:
                            info = f(t + name, left.encode(), right.encode(), *given)
                    # The places of u and of v^H, which may be a itself
                    u_in_a = left == "O" and (name == "gesvd" or m >= k)
                    v_in_a = right == "O" and (name == "gesvd" or m < k)
                    if name == "gesdd" and left == "O":
                        wide_u, high_v = (small if u_in_a else m), (small if v_in_a else k)
                    got_u, got_v = (y if u_in_a else u)[:, :wide_u], (y if v_in_a else vt)[:high_v, :k]
                    for z, old, inside, shape in ((u, before[0], u_in_a, (m, wide_u)), (vt, before[1], v_in_a, (high_v, k))):
                        changed = z.base != old
                        if not inside:
                            changed[: shape[0], : shape[1]] = False
                        fine &= f is pc or not changed.any()
                    fine &= f is pc or same_around(y, a)
                    s, extra = s[:small].astype(np.float64), s[small]
                    fine &= extra == 0 and bool((np.diff(s) <= 0).all() and (s >= 0).all())
                    got = [abs(s - exact).max() / size / small**0.5]
                    z, w = wide(t, got_u), wide(t, got_v)
                    if wide_u and high_v:
                        got.append(norm((z[:, :small] * s.astype(real)) @ w[:small] - x) / size / small)
                    elif wide_u:  # the columns of u^H a are as long as the singular values
                        got.append(norm(np.linalg.norm(z[:, :small].conj().T @ x, axis=1) - s) / size / small)
                    elif high_v:
                        got.append(norm(np.linalg.norm(x @ w[:small].conj().T, axis=0) - s) / size / small)
                    if wide_u:
                        got.append(norm(z.conj().T @ z - np.eye(wide_u)) / m)
                    if high_v:
                        got.append(norm(w @ w.conj().T - np.eye(high_v)) / k)
                    out.append(got if info == 0 else [np.inf] * 4)
                parts = ["values", "product"][: 1 + (wide_u + high_v > 0)] + ["orthogonal"] * 2
                for part, mine, theirs in zip(parts, *out):
                    check(f"{t}{name} {part}", t, (mine, theirs), (kind, left + right, m, k), fine)
        if n > 1000:
            print(f"{t} {m} x {k}: {time.time() - start:.0f} s", flush=True)


GROUPS = {"cholesky": cholesky, "triangles": triangles, "lu": lu, "qr": qr, "eigen": eigen, "singular": singular}
if __name__ == "__main__":
    types = [x for x in sys.argv[1:] if x in TYPES] or list(TYPES)
    groups = [x for x in sys.argv[1:] if x in GROUPS] or list(GROUPS)
    for t, name, n in itertools.product(types, groups, [int(x) for x in sys.argv[1:] if x.isdigit()] or [300, 700]):
        GROUPS[name](t, n)
        if os.environ["TT_WINBLAS_CARD"] != "never" and not ours.tt_winblas_open():
            sys.exit("the card had an error")
    ours.tt_winblas_close()
    print("largest residuals, card/PC:", ", ".join(f"{k} {a:.2f}/{b:.2f}" for k, (a, b) in worst.items()))
    print(f"{done} checks, {bad} wrong" + ("" if bad else "\nTest Passed"))
