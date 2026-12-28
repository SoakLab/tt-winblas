# SPDX-License-Identifier: Apache-2.0
"""tt_winblas.matmul() with unusual shapes and numbers, in one go and in pieces, against the PC: edges.py

The error of a number of the product is relative to |a||b| plus the largest number of its row in a times the largest one of its
column in b."""

import pathlib
import sys

import numpy as np

import ttnn

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from tt_winblas import _double, _single, _split, matmul  # noqa: E402

rng = np.random.default_rng(1)
LIMITS = {np.float64: 4e-15, np.float32: 2e-6}
bad = done = 0


def note(right, name, more=""):
    global bad, done
    done += 1
    bad += not right
    if not right:
        print("WRONG", name, more, flush=True)


def check(name, a, b, product):
    """product(a, b) against a @ b: the error, and infinite numbers and NaN in the same places"""
    got = product(a, b)
    with np.errstate(all="ignore"):
        want = a @ b
        fine = np.isfinite(want)
        size = np.abs(a) @ np.abs(b)
        size += np.abs(a).max(axis=1, initial=0)[:, None] * np.abs(b).max(axis=0, initial=0)
        size = np.where(np.isfinite(size) & (size > 0), size, 1)
        error = float(np.max(np.abs(got - want)[fine] / size[fine], initial=0))
    others = np.array_equal(got[~fine], want[~fine], equal_nan=True)
    right = got.shape == want.shape and got.dtype == want.dtype and others and error < LIMITS[a.dtype.type]
    note(right, f"{a.dtype} {name} {a.shape} {b.shape}", f"error {error:.1e}{'' if others else ', infinite numbers or NaN differ'}")


def shapes(t):
    normal = lambda *shape: rng.standard_normal(shape).astype(t)
    for m, k, n in ((1, 1, 1), (3, 40, 5), (33, 65, 17), (100, 300, 50), (1, 2000, 1), (700, 1, 900), (64, 2048, 1000)):
        yield "normal", normal(m, k), normal(k, n)
    yield "turned views", normal(80, 70).T, normal(80, 60)[::-1]


def numbers(t):
    normal = lambda *shape: rng.standard_normal(shape).astype(t)
    big, most, tiny = t(1e150 if t is np.float64 else 1e15), np.finfo(t).max, np.nextafter(t(0), t(1))
    yield "zeros", np.zeros((50, 50), t), normal(50, 50)
    yield "identity", np.eye(90, dtype=t), normal(90, 90)
    a, b = normal(60, 60), normal(60, 60)
    a[5], b[:, 7] = 0, 0
    yield "a row and a column of zeros", a, b
    yield "large", normal(50, 50) * big, normal(50, 50) * big
    yield "small", normal(50, 50) / big, normal(50, 50) / big
    powers = lambda n: (10.0 ** rng.integers(-9, 9, n)).astype(t)
    yield "rows and columns of many sizes", normal(64, 64) * powers(64)[:, None], normal(64, 64) * powers(64)
    a, b = normal(70, 70), normal(70, 70)
    a[3, 4], b[9, 11], b[1, 2] = np.inf, np.nan, -np.inf
    yield "infinite numbers and NaN", a, b
    a = normal(40, 40)
    a[2, 2] = most
    yield "the largest number", a, normal(40, 40) * t(1e-3)
    if t is np.float64:
        a, b = normal(50, 40), normal(40, 50)
        a[7], b[:, 20] = 0, 0
        a[7, 3], b[5, 20], b[3, 9], a[6, 5] = tiny, -tiny, most / 64, most / 64
        yield "the smallest number and huge ones", a, b
    # Where the slices only just fit into the numbers of the card
    for low, high in ((-12, 12), (-13, 12), (-12, 13), (-20, 20)):
        e = np.linspace(low, high, 70).round().astype(int)
        x = rng.standard_normal((70, 90))
        x = (x / np.abs(x).max(axis=1, keepdims=True) * np.ldexp(1.0, e)[:, None]).astype(t)
        yield f"largest numbers from 2^{low} to 2^{high}", x, x[::-1].T.copy()
        x = x * t(2 - 2.0**-19)
        yield "nearly twice that", x, x.T.copy()


def pieces(t):
    """With so little memory, in GB, that the product has to be divided"""
    normal = lambda *shape: rng.standard_normal(shape, dtype=t)
    yield "in pieces", normal(1001, 333), normal(333, 777), 0.01
    yield "in pieces, tall", normal(5000, 100), normal(100, 40), 0.008
    yield "in pieces, wide", normal(40, 100), normal(100, 5000), 0.008
    yield "in pieces, long inside", normal(400, 5000), normal(5000, 300), 0.06
    a, b = normal(1500, 200), normal(200, 1200)
    powers = lambda n: (2.0 ** rng.integers(-30, 31, n)).astype(t)
    yield "in pieces, rows and columns of many sizes", a * powers(1500)[:, None], b * powers(1200), 0.01
    a[700, 3], b[5, 1100] = np.inf, np.nan
    yield "in pieces, infinite numbers and NaN", a, b, 0.01
    yield "in pieces, turned views", normal(300, 900).T, normal(800, 300).T, 0.01
    a, b = normal(300, 9000), normal(9000, 200)
    yield "in pieces inside too", a, b, 0.012
    a = a.copy()
    a[7, 8000] = np.inf
    yield "in pieces inside too, with an infinite number", a, b, 0.012
    yield "17000 inside", normal(70, 17000), normal(17000, 90), 1.0


device = ttnn.open_device(device_id=0)
try:
    whole = lambda a, b: matmul(a, b, device=device)
    for t, kind in ((np.float64, _double), (np.float32, _single)):
        for case in (*shapes(t), *numbers(t)):
            check(*case, whole)
        for name, a, b, memory in pieces(t):
            free = min(int(memory * 2**30 * (3 if kind is _double else 1)), _split.whole(kind, *a.shape, b.shape[1]) - 1)
            check(name, a, b, lambda a, b: _split.matmul(kind, a, b, device=device, free=free))
        empty = whole(np.empty((4, 0), t), np.empty((0, 5), t))
        note(empty.shape == (4, 5) and not empty.any(), "empty matrices")
        x = rng.integers(-250, 251, (200, 200)).astype(t)
        note(np.array_equal(whole(x, x), x @ x), "whole numbers have to be exact")
        a, b, out = np.ones((70, 60), t), np.ones((60, 50), t), np.empty((70, 50), t)
        note(matmul(a, b, device=device, out=out) is out and (out == 60).all(), "out")
        try:
            matmul(a, b, device=device, out=np.empty((70, 50), np.float32 if t is np.float64 else np.float64))
            note(False, "out of another type was taken")
        except ValueError:
            note(True, "out of another type")
    print(f"{done} checks, {bad} wrong")
    print("Test Passed" if not bad else "FAILED")
finally:
    ttnn.close_device(device)
