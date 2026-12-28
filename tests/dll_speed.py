# SPDX-License-Identifier: Apache-2.0
"""How long the functions of tt_winblas.dll take next to those of the library on the PC: dll_speed.py [s] [d] [c] [z] [NAME...] SIZE...

From memory to memory, the shortest of a few calls. TT_WINBLAS_CARD is `always` here if it is not set: to see from which size on
the card is worth it. With `auto` the library decides. The PC may choose: it gets a thread for each logical processor, then for
each core, and the faster one counts."""

import ctypes
import os
import sys
import time

import numpy as np

os.environ.setdefault("TT_WINBLAS_CARD", "always")
os.environ.setdefault("TT_WINBLAS_VERBOSE", "0")
from dll_blas import TYPES, call, lead  # noqa: E402
from dll_products import PREFIX, host, ours  # noqa: E402


def matrices(t, n):
    rng = np.random.default_rng(n)

    def one():
        real = np.float32 if t in "sc" else np.float64  # FP32 numbers as FP64 would have slices of zeros, which cost nothing
        x = rng.standard_normal((n, n), real)
        x = x + 1j * rng.standard_normal((n, n), real) if t in "cz" else x
        return np.asfortranarray(x.astype(TYPES[t]))

    a, b = one(), one()
    triangle = a / n**0.5
    triangle[np.arange(n), np.arange(n)] = 2
    return a, b, triangle


def calls(t, n):
    a, b, triangle = matrices(t, n)
    one, zero = np.array(1, TYPES[t]), np.array(0, TYPES[t])
    x, y, z = (a, lead(a)), (b, lead(b)), (triangle, lead(triangle))
    c = np.zeros((n, n), TYPES[t], order="F")
    to = (c, lead(c))
    yield "gemm", c, lambda f: f(t + "gemm", b"N", b"N", n, n, n, one, *x, *y, zero, *to)
    yield "symm", c, lambda f: f(t + "symm", b"L", b"L", n, n, one, *x, *y, zero, *to)
    yield "syrk", c, lambda f: f(t + "syrk", b"L", b"N", n, n, one, *x, zero, *to)
    yield "syr2k", c, lambda f: f(t + "syr2k", b"L", b"N", n, n, one, *x, *y, zero, *to)
    yield "trmm", c, lambda f: f(t + "trmm", b"L", b"L", b"N", b"N", n, n, one, *z, *to)
    yield "trsm", c, lambda f: f(t + "trsm", b"L", b"L", b"N", b"N", n, n, one, *z, *to)


def on_host(name, *arguments):
    """call() for the library on the PC"""
    function = getattr(host, PREFIX + name + "_")
    function(*(ctypes.c_char_p(x) if isinstance(x, bytes) else ctypes.byref(ctypes.c_int(x)) if isinstance(x, int)
               else ctypes.c_void_p(x.ctypes.data) for x in arguments))


def best_of_pc(measure):
    """The shortest time with either number of threads"""
    times = []
    for threads in dict.fromkeys((os.cpu_count(), os.cpu_count() // 2)):
        getattr(host, PREFIX + "openblas_set_num_threads")(threads)
        times.append(measure())
    getattr(host, PREFIX + "openblas_set_num_threads")(os.cpu_count())
    return min(times)


def fastest(function, run, c, fill):
    best = np.inf
    for i in range(4):
        c[...] = fill
        start = time.perf_counter()
        run(function)
        took = time.perf_counter() - start
        best = min(best, took if i else best)  # the first call compiles kernels, and wakes threads up
        if i and took > 1.5:
            break
    return best * 1e3


if __name__ == "__main__":
    types = [x for x in sys.argv[1:] if x in TYPES] or ["s", "d"]
    names = [x for x in sys.argv[1:] if not x.isdigit() and x not in TYPES]
    for t in types:
        for n in (int(x) for x in sys.argv[1:] if x.isdigit()):
            row = []
            fill = np.asfortranarray(matrices(t, n)[1])
            for name, c, run in calls(t, n):
                if names and name not in names:
                    continue
                card, pc = fastest(call, run, c, fill), best_of_pc(lambda: fastest(on_host, run, c, fill))
                row.append(f"{name} {card:.1f}/{pc:.1f}{'*' if card < pc else ''}")
            print(f"{t} {n}: ms card/PC: " + ", ".join(row), flush=True)
    if not ours.tt_winblas_open():
        sys.exit("the card had an error")
    ours.tt_winblas_close()
    print("Test Passed")
