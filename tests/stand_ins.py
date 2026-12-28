# SPDX-License-Identifier: Apache-2.0
"""The DLLs with other names, which only point to tt_winblas.dll: stand_ins.py
Through each of them a function that it is there for is called, and the names are compared with those that programs need."""

import ctypes
import os
import pathlib
import sys

import numpy as np
import scipy.linalg.cython_blas
import scipy.linalg.cython_lapack

os.environ.setdefault("TT_WINBLAS_CARD", "always")
FOLDER = pathlib.Path(os.environ.get("TT_WINBLAS_FOLDER") or pathlib.Path(__file__).resolve().parent.parent / "build")
os.add_dll_directory(str(FOLDER))
main = ctypes.CDLL(str(FOLDER / "tt_winblas.dll"))
dlls = {p.stem: ctypes.CDLL(str(p)) for kind in ("R", "conda") for p in (FOLDER / "stand-ins" / kind).glob("*.dll")}
pip = sorted(p.stem for p in (FOLDER / "stand-ins/pip").glob("*.dll"))  # clients/numpy_unchanged.py tests these
bad = 0


def note(right, name):
    global bad
    bad += not right
    print("ok   " if right else "WRONG", name, flush=True)


note(sorted(dlls) == ["Rblas", "Rlapack", "libblas", "libcblas", "liblapack", "liblapacke"] and pip == ["numpy", "scipy"], "all are there")
for names, places in ((scipy.linalg.cython_blas.__pyx_capi__, ("Rblas", "libblas")), (scipy.linalg.cython_lapack.__pyx_capi__, ("Rlapack", "liblapack"))):
    for place in places:
        missing = [n for n in names if not hasattr(dlls[place], n + "_")]
        note(not missing, f"{place} has all {len(names)} functions that SciPy knows {missing[:5]}")

n = 1200
rng = np.random.default_rng(1)
a, b = (np.asfortranarray(rng.standard_normal((n, n))) for _ in range(2))
at, number, one = (lambda x: ctypes.c_void_p(x.ctypes.data)), (lambda x: ctypes.byref(ctypes.c_int(x))), ctypes.byref(ctypes.c_double(1))
zero = ctypes.byref(ctypes.c_double(0))
for place in ("Rblas", "libblas"):
    c = np.zeros((n, n), order="F")
    dlls[place].dgemm_(b"N", b"N", number(n), number(n), number(n), one, at(a), number(n), at(b), number(n), zero, at(c), number(n))
    note(np.abs(c - a @ b).max() < 1e-10, f"dgemm_ of {place}")
c = np.zeros((n, n))
real = ctypes.c_double
dlls["libcblas"].cblas_dgemm(102, 111, 111, n, n, n, real(1), at(a), n, at(b), n, real(0), at(c), n)
note(np.abs(c.T - a @ b).max() < 1e-10, "cblas_dgemm of libcblas")
for place in ("Rlapack", "liblapack", "liblapacke"):
    lu, x, pivots, info = a.copy("F"), b.copy("F"), np.zeros(n, np.int32), ctypes.c_int(-1)
    if place == "liblapacke":
        info.value = dlls[place].LAPACKE_dgesv(102, n, n, at(lu), n, at(pivots), at(x), n)
    else:
        dlls[place].dgesv_(number(n), number(n), at(lu), number(n), at(pivots), at(x), number(n), ctypes.byref(info))
    note(info.value == 0 and np.abs(a @ x - b).max() < 1e-7, f"dgesv of {place}")
note(bool(main.tt_winblas_open()), "the card is all right")
main.tt_winblas_close()
sys.exit("something is wrong") if bad else print("Test Passed")
