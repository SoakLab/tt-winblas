# SPDX-License-Identifier: Apache-2.0
"""What happens when the card has too little memory, or an error in the middle: dll_errors.py

It needs a library that can pretend both: python src/build.py METAL OPENBLAS build/test test

PARTS (environment): only the parts whose names begin with this. Each part is a program of its own, because the library leaves a card alone for good once that had an error. So each of them
also shows that the next program can use the card again, though the one before never closed it."""

import ctypes
import os
import pathlib
import subprocess
import sys
import threading

import numpy as np

os.environ.setdefault("TT_WINBLAS_FOLDER", str(pathlib.Path(__file__).resolve().parent.parent / "build" / "test"))
os.environ.setdefault("TT_WINBLAS_VERBOSE", "1")
os.environ.setdefault("TT_WINBLAS_CARD", "always")


def memory():
    """Products in pieces, of which the PC has to do some"""
    def pretend(megabytes):
        ours.tt_winblas_test(ctypes.c_uint64(megabytes << 20), 0)

    def spread(a, b, c):  # the first third of the rows of a is not for the card
        rows = len(a) // 3
        most = 30 if a.dtype == np.float32 else 300
        a[:rows] *= np.ldexp(np.ones(1, a.dtype), np.random.default_rng(3).integers(-most, most, (rows, a.shape[1])))

    good = []
    for kind in "sd":
        for m, n, k in ((1000, 1100, 900), (300, 200, 5000), (3000, 100, 200)):
            for alpha, beta in ((1.0, 0.0), (-2.0, 0.5)):
                pretend(20)
                good.append(check(kind, m, n, k, b"N", b"T", alpha, beta, 3))
                # The PC computes these rows. Its own error reaches 4 units there, and so does that of what it is compared with.
                good.append(check(kind, m, n, k, b"N", b"N", alpha, beta, 0, spread, 12 * np.finfo(TYPES[kind]).eps))
        pretend(1)  # not even for the smallest piece
        good.append(check(kind, 200, 200, 200, b"N", b"N", 1.5, -1.0, 0))
        pretend(0)
    return all(good)


def problem(kind, seed=1):
    rng = np.random.default_rng(seed)
    a, b, c = (np.asfortranarray(rng.standard_normal((2048, 2048)).astype(TYPES[kind])) for _ in range(3))
    return a, b, c


def product(kind, beta, a, b, c):
    gemm(ours, kind, b"N", b"N", 2048, 2048, 2048, 1.0, a, b, beta, c)
    return c


def right(kind, beta, a, b, before, c):
    want = a.astype(np.float64) @ b + beta * before.astype(np.float64)
    return float(np.max(abs(c - want) / (abs(a).astype(np.float64) @ abs(b) + abs(beta * before)))) < 2e-6 / (1 if kind == "s" else 1e8)


def error(kind, beta):
    """The card stops in the middle of the result: it is right all the same, or NaN if what was there before is lost"""
    a, b, c = problem(kind)
    before = c.copy()
    ours.tt_winblas_test(ctypes.c_uint64(0), 3)
    product(kind, beta, a, b, c)
    first = right(kind, beta, a, b, before, c) if beta == 0 else bool(np.isnan(c).all())
    c[...] = before
    return first and right(kind, beta, a, b, before, product(kind, beta, a, b, c)) and not ours.tt_winblas_open()


def decomposition(name, kind, share=0.0, megabytes=0):
    """The card stops after this share of the large reads for eigenvalues or singular values, or has no room: the PC does the rest"""
    n, t = 2100, TYPES[kind]
    a = np.random.default_rng(5).standard_normal((n, n)).astype(t)
    a = np.asfortranarray(a + a.T if name == "syevd" else a)
    w, whole = np.zeros(n, t), np.zeros(8 * n, np.int32)
    s, u, vt, info = np.zeros(5 * n * n, t), np.zeros((n, n), t, order="F"), np.zeros((n, n), t, order="F"), ctypes.c_int(-1)
    at = lambda y: ctypes.c_void_p(y.ctypes.data)
    i = lambda y: ctypes.byref(ctypes.c_int(y))
    ours.tt_winblas_open()
    many = 1 << 20
    for error in (many, 0) if share else (0,):  # first to count the reads
        when = max(1, int(share * (many - ours.tt_winblas_test(ctypes.c_uint64(megabytes << 20), 0)))) if share and not error else error
        ours.tt_winblas_test(ctypes.c_uint64(megabytes << 20), when)
        x = a.copy(order="F")
        if name == "syevd":
            ours[f"{kind}syevd_"](b"V", b"L", i(n), at(x), i(n), at(w), at(s), i(s.size), at(whole), i(whole.size), ctypes.byref(info))
            u, vt = x, x.T
        else:
            ours[f"{kind}gesdd_"](b"S", i(n), i(n), at(x), i(n), at(w), at(u), i(n), at(vt), i(n), at(s), i(s.size), at(whole), ctypes.byref(info))
    off = [np.linalg.norm((u * w) @ vt - a) / np.linalg.norm(a), np.linalg.norm(u.T @ u - np.eye(n)) / n**0.5, np.linalg.norm(vt @ vt.T - np.eye(n)) / n**0.5]
    print(f"Error at read {when}: {[f'{x:.1e}' for x in off]}", file=sys.stderr)
    # After an error the card is left alone.
    return info.value == 0 and max(off) < 60 * np.finfo(t).eps and bool(ours.tt_winblas_open()) == (not share)


def integers(what, way="columns"):
    """Products of whole numbers in pieces, with an error in the middle of the result, or as on a processor without AVX-512"""
    from dll_integers import check

    sizes = ((1000, 1100, 900), (300, 200, 40000), (3000, 100, 200), (31, 33, 70))
    if what == "avx2":
        ours.tt_winblas_test_avx2(1)
        return all([check(way, m, n, k, b"T", b"N", b"C", 0.5, 1.0, 5, 9, 3, fill, zero=False)
                    for m, n, k in sizes for way in ("columns", "s8", "rows16") for fill in (None, "min", "max")])
    if what == "memory":
        good = []
        for megabytes in (8, 2, 1, 0):
            ours.tt_winblas_test(ctypes.c_uint64(megabytes << 20 if megabytes else 1000), 0)
            good += [check(way, m, n, k, b"N", b"T", b"R", 1.0, 1.0, 3, 4, 2, zero=False) for m, n, k in sizes for way in ("rows", "s8", "columns16")]
        return all(good)
    ours.tt_winblas_open()
    ours.tt_winblas_test(ctypes.c_uint64(0), what)
    first = check(way, 4100, 3900, 1000 if what < 9 else 33000, b"N", b"N", b"C", 0.5, 1.0, 1, 2, 3, zero=False)
    return first and not ours.tt_winblas_open() and check(way, 500, 500, 500)


def long_integers(what):
    """The same for whole numbers of 32 bits"""
    from dll_long_integers import ALL, check

    sizes = ((1000, 1100, 900), (300, 200, 40000), (3000, 100, 200), (31, 33, 70))
    if what == "avx2":
        ours.tt_winblas_test_avx2(1)
        return all([check(way, m, n, k, b"T", b"N", alpha, 1, 5, x) for m, n, k in sizes for way in ("columns", "rows")
                    for alpha, x in ((1, ALL), (-3, (-1000, 1000)), (1, [2**31 - 1]))])  # fmt: skip
    if what == "memory":
        good = []
        for megabytes in (16, 4, 1, 0):
            ours.tt_winblas_test(ctypes.c_uint64(megabytes << 20 if megabytes else 1000), 0)
            good += [check(way, m, n, k, b"N", b"T", 1, 1, 3, ALL) for m, n, k in sizes for way in ("rows", "columns")]
        return all(good)
    ours.tt_winblas_open()
    ours.tt_winblas_test(ctypes.c_uint64(0), what)
    first = check("columns", 4100, 3900, 1000 if what < 9 else 20000, alpha=-1, beta=2, more=1, a_from=ALL if what < 9 else (-30000, 30000))
    return first and not ours.tt_winblas_open() and check("columns", 500, 500, 500)


def threads():
    """Several threads at once"""
    good = [False] * 8

    def one(i):
        kind = "sd"[i % 2]
        a, b, c = problem(kind, i)
        before = c.copy()
        good[i] = right(kind, 0.5, a, b, before, product(kind, 0.5, a, b, c))

    all_of_them = [threading.Thread(target=one, args=(i,)) for i in range(len(good))]
    for x in all_of_them:
        x.start()
    for x in all_of_them:
        x.join()
    print(good)
    return all(good)


PARTS = {
    "memory": memory, "error s 0": lambda: error("s", 0.0), "error s 1": lambda: error("s", 1.0),
    "error d 0": lambda: error("d", 0.0), "error d 1": lambda: error("d", 0.5), "threads": threads}
PARTS |= {f"integers {x}": lambda x=x: integers(x) for x in ("avx2", "memory", 1, 2, 4, 11)}
PARTS |= {f"integers16 {x}": lambda x=x: integers(x, "columns16") for x in (1, 3, 7, 14)}
PARTS |= {f"integers32 {x}": lambda x=x: long_integers(x) for x in ("avx2", "memory", 1, 3, 7, 14)}
PARTS |= {
    f"{name} {kind} {share} {room}": lambda x=(name, kind, share, room): decomposition(*x)
    for name in ("syevd", "gesdd")
    for kind, share, room in (("s", 0.3, 0), ("d", 0.01, 0), ("d", 0.5, 0), ("d", 0.8, 0), ("d", 0.95, 0), ("d", 1, 0), ("d", 0, 60), ("s", 0, 200))
}

if __name__ == "__main__":
    if len(sys.argv) > 1:
        from dll_products import TYPES, check, gemm, ours

        sys.exit(42 if PARTS[sys.argv[1]]() else 1)  # 42: also to see that the program's own exit code comes through
    codes = {}
    for name in [x for x in PARTS if x.startswith(os.environ.get("PARTS", ""))]:
        environment = os.environ | ({"TT_WINBLAS_CARD": "never"} if name.endswith("avx2") else {})
        done = subprocess.run([sys.executable, __file__, name], env=environment, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=100)
        lines = [x for x in (done.stdout + done.stderr).splitlines() if "WRONG" in x or "Error" in x or "had an error" in x or "NaN" in x]
        codes[name] = done.returncode
        print(f"{'ok   ' if done.returncode == 42 else 'WRONG'} {name}: exit code {done.returncode}", *lines[:4], sep="\n      ", flush=True)
        if name == "memory":
            print("      pieces for the PC:", done.stderr.count("this one is for the PC"))
    print("Test Passed" if all(c == 42 for c in codes.values()) else "Test Failed")
