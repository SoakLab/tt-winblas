# SPDX-License-Identifier: Apache-2.0
"""The LAPACKE_ functions of tt_winblas.dll next to those of the library on the PC, with matrices stored by rows and by columns:
dll_lapacke.py [solve] [eigen] [singular] [s] [d] [c] [z]"""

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


def call(library, t, name, *arguments):
    """Calls the function and returns info. The arrays are changed in place."""
    values = [ctypes.c_void_p(x.ctypes.data) if isinstance(x, np.ndarray) else ctypes.c_char(x) if isinstance(x, bytes) else x for x in arguments]
    function = getattr(library, f"{'' if library is ours else PREFIX}LAPACKE_{t}{name}")
    function.restype = ctypes.c_int
    return function(*values)


def check(what, error, tolerance=60):
    global done, bad
    done += 1
    if not error < tolerance:
        bad += 1
        print("WRONG", *what, f"error {error:.1f}", flush=True)


def eigen(t):
    """Vectors are only determined up to a factor, so these look at what they have to fulfil."""
    n, real = 330, TYPES[t]().real.dtype
    wide = np.complex128 if t in "cz" else np.float64
    number = ctypes.c_float if t in "sc" else ctypes.c_double
    unit = np.finfo(TYPES[t]).eps * n
    kind = "he" if t in "cz" else "sy"
    for order, uplo in itertools.product((ROWS, COLUMNS), (b"L", b"U")):
        where = ("rows" if order == ROWS else "columns", uplo)
        a = numbers(t, n, n, order)
        inner = a[:n, :n]
        inner[...] = inner + inner.conj().T
        full, step = inner.astype(wide), lead(a, order)
        beside = a.copy(order="K")  # NaN in the triangle that doesn't count
        beside[:n, :n][np.triu_indices(n, 1) if uplo == b"L" else np.tril_indices(n, -1)] = np.nan
        want = np.linalg.eigvalsh(full)
        size = np.max(abs(want))

        def look(name, w, z, first=0):
            check((t + name, *where, "values"), np.max(abs(w - want[first : first + len(w)])) / size / unit)
            if z is not None:
                v = z.astype(wide)
                check((t + name, *where, "vectors"), np.linalg.norm(full @ v - v * w) / size / unit)
                check((t + name, *where, "orthogonal"), np.linalg.norm(v.conj().T @ v - np.eye(v.shape[1])) / unit)

        for name, job in itertools.product(("ev", "evd"), (b"V", b"N")):
            x, w = beside.copy(order="K"), np.zeros(n, real)
            info = call(ours, t, kind + name, order, job, uplo, n, x, step, w)
            check((t + kind + name, *where, job, "info", info), abs(info), 1)
            look(kind + name, w, x[:n, :n] if job == b"V" else None)
            # With memory for the work: how much that is, and then the same again
            sizes = [np.zeros(1, TYPES[t])], [np.zeros(1, real)], [np.zeros(1, np.int32)]
            query = (*sizes[0], -1) + ((*sizes[1],) if t in "cz" else ()) + ((-1,) if t in "cz" and name == "evd" else ())
            query += (*sizes[2], -1) if name == "evd" else ()
            info = call(ours, t, kind + name + "_work", order, job, uplo, n, x, step, w, *query)
            check((t + kind + name + "_work", *where, job, "size: info", info), abs(info), 1)
            work = np.zeros(int(sizes[0][0][0].real), TYPES[t])
            rwork = np.zeros(max(int(sizes[1][0][0]), 3 * n), real)
            iwork = np.zeros(max(int(sizes[2][0][0]), 1), np.int32)
            given = (work, work.size) + ((rwork,) if t in "cz" else ()) + ((rwork.size,) if t in "cz" and name == "evd" else ())
            given += (iwork, iwork.size) if name == "evd" else ()
            x, w = beside.copy(order="K"), np.zeros(n, real)
            info = call(ours, t, kind + name + "_work", order, job, uplo, n, x, step, w, *given)
            check((t + kind + name + "_work", *where, job, "info", info), abs(info), 1)
            look(kind + name + "_work", w, x[:n, :n] if job == b"V" else None)
        low, high = (want[19] + want[20]) / 2, (want[99] + want[100]) / 2
        for some, first, count in ((b"A", 0, n), (b"I", 10, 41), (b"V", 20, 80)):
            x, w, m, support = beside.copy(order="K"), np.zeros(n, real), np.zeros(1, np.int32), np.zeros(2 * n, np.int32)
            columns = 41 if some == b"I" else n
            z = numbers(t, n, columns, order)
            before = z.copy(order="K")
            info = call(ours, t, kind + "evr", order, b"V", some, uplo, n, x, step, number(low), number(high), 11, 51, number(0), m, w, z,
                        lead(z, order), support)  # fmt: skip
            check((t + kind + "evr", *where, some, "info", info, "count", m[0]), abs(info) + abs(m[0] - count), 1)
            look(kind + "evr", w[:count], z[:n, :count], first)
            z[:n, :columns] = before[:n, :columns]
            check((t + kind + "evr", *where, some, "wrote beside the matrix"), 0 if np.array_equal(z, before) else np.inf)
        nan = a.copy(order="K")
        nan[:n, :n][(9, 3) if uplo == b"L" else (3, 9)] = np.nan
        for name in ("ev", "evd"):
            got = [call(library, t, kind + name, order, b"V", uplo, n, nan.copy(order="K"), step, np.zeros(n, real)) for library in (ours, host)]
            check((t + kind + name, *where, "NaN: info", *got), abs(got[0] - got[1]), 1)


def singular(t):
    real, wide = TYPES[t]().real.dtype, np.complex128 if t in "cz" else np.float64
    for order, (m, n) in itertools.product((ROWS, COLUMNS), ((330, 330), (400, 290), (290, 400), (900, 270))):
        where = ("rows" if order == ROWS else "columns", (m, n))
        a, small = numbers(t, m, n, order), min(m, n)
        full, step = a[:m, :n].astype(wide), lead(a, order)
        want = np.linalg.svd(full, compute_uv=False)
        unit = np.finfo(TYPES[t]).eps * max(m, n)
        for name, jobs in [("gesdd", (x,)) for x in (b"A", b"S", b"O", b"N")] + [("gesvd", x) for x in itertools.product((b"A", b"S", b"O", b"N"), repeat=2) if x != (b"O", b"O")]:  # fmt: skip
            # What of u and v^H is written, and where
            left, right = jobs * 2 if len(jobs) == 1 else jobs
            if jobs == (b"O",):
                left, right = (b"O", b"A") if m >= n else (b"A", b"O")
            columns, rows = {b"A": m, b"S": small}.get(left, 0), {b"A": n, b"S": small}.get(right, 0)
            for end in ("", "_work"):
                x, s = a.copy(order="K"), np.zeros(small, real)
                u, vt = numbers(t, m, max(columns, 1), order), numbers(t, max(rows, 1), n, order)
                before = u.copy(order="K"), vt.copy(order="K")
                arguments = (order, *jobs, m, n, x, step, s, u, lead(u, order), vt, lead(vt, order))
                if end:
                    size, more = np.zeros(1, TYPES[t]), (np.zeros(max(5 * small * small + 7 * small, 2 * max(m, n) * small + 2 * small * small + small), real),) if t in "cz" else ()  # fmt: skip
                    more += (np.zeros(8 * small, np.int32),) if name == "gesdd" else ()
                    info = call(ours, t, name + end, *arguments, size, -1, *more)
                    check((t + name + end, *where, *jobs, "size: info", info), abs(info), 1)
                    work = np.zeros(int(size[0].real), TYPES[t])
                    info = call(ours, t, name + end, *arguments, work, work.size, *more)
                else:
                    info = call(ours, t, name, *arguments, *((np.zeros(small, real),) if name == "gesvd" else ()))
                check((t + name + end, *where, *jobs, "info", info), abs(info), 1)
                check((t + name + end, *where, *jobs, "values"), np.max(abs(s - want)) / want[0] / unit)
                p = {b"O": x[:m, :small], b"N": None}.get(left, u[:m, :columns])
                q = {b"O": x[:small, :n], b"N": None}.get(right, vt[:rows, :n])
                for y in (None if p is None else p, None if q is None else q.conj().T):
                    if y is not None:
                        y = y.astype(wide)
                        check((t + name + end, *where, *jobs, "orthogonal"), np.linalg.norm(y.conj().T @ y - np.eye(y.shape[1])) / unit)
                if p is not None and q is not None:
                    made = (p[:, :small].astype(wide) * s) @ q[:small]
                    check((t + name + end, *where, *jobs, "product"), np.linalg.norm(made - full) / want[0] / unit)
                if columns:
                    u[:m, :columns] = before[0][:m, :columns]
                if rows:
                    vt[:rows, :n] = before[1][:rows, :n]
                same = np.array_equal(u, before[0]) and np.array_equal(vt, before[1])
                check((t + name + end, *where, *jobs, "wrote beside the matrices"), 0 if same else np.inf)
        nan = a.copy(order="K")
        nan[9, 3] = np.nan
        u, vt = numbers(t, m, m, order), numbers(t, n, n, order)
        got = [call(library, t, "gesdd", order, b"A", m, n, nan.copy(order="K"), step, np.zeros(small, real), u, lead(u, order), vt, lead(vt, order)) for library in (ours, host)]  # fmt: skip
        check((t + "gesdd", *where, "NaN: info", *got), abs(got[0] - got[1]), 1)


if __name__ == "__main__":
    groups = {"solve": everything, "eigen": eigen, "singular": singular}
    for t in [x for x in sys.argv[1:] if x in TYPES] or TYPES:
        for group in [x for x in sys.argv[1:] if x in groups] or groups:
            groups[group](t)
    if os.environ["TT_WINBLAS_CARD"] != "never" and not ours.tt_winblas_open():
        sys.exit("the card had an error")
    ours.tt_winblas_close()
    print(f"{done} checks, {bad} wrong" + ("" if bad else "\nTest Passed"))
