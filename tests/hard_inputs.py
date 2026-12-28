# SPDX-License-Identifier: Apache-2.0
"""Products of inputs that are hard in different ways, next to NumPy: python hard_inputs.py f64|f32 SIZE [GB]

With GB, that is all the memory of the card there is to use, so that the matrices are divided.

The error is the largest over all numbers of 16 rows, relative to |A||B|, against a sum in twice the precision."""

import pathlib
import sys

import numpy as np

import ttnn

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from tt_winblas import _double, _grid, _single, _split  # noqa: E402


def inputs(n, rng, small):
    def normal():
        return rng.standard_normal((n, n))

    yield "normal", normal(), normal()
    yield "uniform", rng.uniform(-1, 1, (n, n)), rng.uniform(-1, 1, (n, n))
    yield "sizes 2^-8 to 2^8", *(np.ldexp(normal(), rng.integers(-8, 9, (n, n))) for _ in range(2))
    yield "sizes 2^-40 to 2^40", *(np.ldexp(normal(), rng.integers(-40, 41, (n, n))) for _ in range(2))
    a, b = normal(), normal()
    a[:, 0], b[0] = 2.0**35, 2.0**-35
    yield "one column 2^35, its row 2^-35", a, b
    d = rng.integers(-30, 31, n)
    yield "columns and rows of very different sizes", np.ldexp(normal(), d), np.ldexp(normal(), -d[:, None])
    a, b = normal(), normal()
    a[:, n // 2 :] = a[:, : n // 2]
    b[n // 2 :] = -b[: n // 2] + 2.0**-25 * b[n // 2 :]
    yield "products that cancel", a, b
    yield "all ones", np.ones((n, n)), np.ones((n, n))
    a, b = normal(), normal()
    a[n // 5, n // 7], b[n // 3, n // 9] = 2.0**60, 2.0**60
    yield "one very large number in each", a, b
    a, b = normal(), normal()
    a[:, ::2], b[1::2] = np.ldexp(a[:, ::2], 60), 0
    a[:, 1::2], b[::2] = np.ldexp(a[:, 1::2], -40), np.ldexp(b[::2], -60)
    yield "large columns next to rows of zeros", a, b
    d = np.linspace(-90, 90, n).round().astype(int)
    yield "columns 2^-90 to 2^90, rows the other way round", np.ldexp(normal(), d // small), np.ldexp(normal(), -d[:, None] // small)
    a, b = normal(), normal()
    a[rng.random((n, n)) > 0.03], b[rng.random((n, n)) > 0.03] = 0, 0
    yield "3% of the numbers are not 0", a, b
    yield "triangles", np.tril(normal()), np.triu(normal())
    a = normal()
    yield "a matrix times its transpose", a, a.T.copy()
    i = np.arange(n)
    yield "Hilbert matrix", 1 / (i + i[:, None] + 1.0), 1 / (i + i[:, None] + 1.0)
    a, b = normal(), normal()
    a[:, n // 2 :], b[n // 2 :] = a[:, : n // 2], -b[: n // 2]
    yield "every number of the product is 0", a, b


def reference(a, b):
    """a @ b as a sum of two numbers: Dekker's product and Knuth's sum"""
    high, low = np.zeros((len(a), b.shape[1])), np.zeros((len(a), b.shape[1]))
    for k in range(b.shape[0]):
        x, y = a[:, k : k + 1], b[k : k + 1]
        p, t, u = x * y, x * 134217729.0, y * 134217729.0
        x1, y1 = t - (t - x), u - (u - y)
        x2, y2 = x - x1, y - y1
        total = high + p
        back = total - high
        low += (high - (total - back)) + (p - back) + (((x1 * y1 - p) + x1 * y2 + x2 * y1) + x2 * y2)
        high = total
    return high, low


def main():
    kind, n, rng, bad = {"f64": np.float64, "f32": np.float32}[sys.argv[1]], int(sys.argv[2]), np.random.default_rng(3), 0
    free = float(sys.argv[3]) * 1e9 if len(sys.argv) > 3 else None
    few, module = (1e-15, _double) if kind == np.float64 else (5e-7, _single)
    device, multiply, pairs = ttnn.open_device(device_id=0), _grid.multiply, 0

    def counted(*args, **more):
        nonlocal pairs
        pairs = sum(map(len, args[4]))  # of slices, the last time that is the product
        return multiply(*args, **more)

    _grid.multiply = counted
    try:
        for name, *both in inputs(n, rng, 1 if kind == np.float64 else 3):
            a, b = (x.astype(kind) for x in both)
            rows = rng.choice(n, 16, replace=False)
            (high, low), size = reference(*(x.astype(np.float64) for x in (a[rows], b))), np.abs(a[rows]) @ np.abs(b)
            size[size == 0] = 1
            card, pc = (
                float((np.abs((c - high) - low) / size).max())
                for c in (_split.matmul(module, a, b, device=device, free=free)[rows], a[rows] @ b)
            )
            bad += not card <= max(3 * pc, few)
            print(f"{name}: card {card:.1e}, PC {pc:.1e}, {pairs} products", flush=True)
    finally:
        ttnn.close_device(device)
    print("Test Passed" if not bad else f"{bad} inputs are much less exact than on the PC")


if __name__ == "__main__":
    main()
