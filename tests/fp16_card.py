# SPDX-License-Identifier: Apache-2.0
"""FP16 on the card: python fp16_card.py [size ...]. All of its 65536 numbers there and back, rounding from FP32 and FP64,
products of mixed types and in pieces, and products next to those of the PC, which adds up in FP32 and rounds at the end."""

import pathlib
import sys
import time

import numpy as np

import ttnn

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import tt_winblas  # noqa: E402
from tt_winblas import _half, _split  # noqa: E402

device = ttnn.open_device(device_id=0)
rng = np.random.default_rng(5)
bad = 0


def say(name, fine, more=""):
    global bad
    bad += not fine
    print("ok   " if fine else "WRONG", name, more, flush=True)


def same(x, y):
    return x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y, equal_nan=True) and (
        np.array_equal(np.signbit(x), np.signbit(y)) or np.isnan(y).any()
    )


def on_card(f, times=6):
    spent = []
    for _ in range(times):
        ttnn.synchronize_device(device)
        start = time.perf_counter()
        out = f()
        ttnn.synchronize_device(device)
        spent.append(time.perf_counter() - start)
    return out, sorted(spent[1:])[(times - 1) // 2] * 1e3


def matrices(n):
    normal = lambda: rng.standard_normal((n, n)).astype(np.float16)
    yield "normal", normal(), normal()
    yield "from 0 to 1", rng.random((n, n)).astype(np.float16), rng.random((n, n)).astype(np.float16)
    sizes = lambda: np.ldexp(rng.standard_normal((n, n)), rng.integers(-8, 5, (n, n))).astype(np.float16)
    yield "sizes from 2^-8 to 2^4", sizes(), sizes()
    yield "very small", (normal() * np.float16(1e-6)), normal()
    yield "whole numbers", rng.integers(-9, 10, (n, n)).astype(np.float16), rng.integers(-9, 10, (n, n)).astype(np.float16)
    strange = normal()
    strange[3, 4], strange[9, 8] = np.inf, np.nan
    yield "infinite numbers and NaN", strange, normal()


try:
    every = np.arange(2**16, dtype=np.uint16).view(np.float16).reshape(256, 256)
    x = tt_winblas.to_device(every, device)
    say("every FP16 number there and back", same(x.numpy(), every))
    with np.errstate(all="ignore"):
        say("to FP32", same(x.astype(np.float32).numpy(), every.astype(np.float32)))
        close = every.astype(np.float64)[np.isfinite(every)][: 63488 // 32 * 32].reshape(-1, 32)
        for kind, step in ((np.float32, 2.0**-23), (np.float64, 2.0**-52)):
            for half in (0.0, 0.5):  # near the numbers themselves, and near the middle between two of them
                y = close + half * np.spacing(np.abs(close).astype(np.float16)).astype(np.float64) * np.sign(close)
                y = (y * (1 + step * rng.integers(-1, 2, y.shape))).astype(kind)
                got, want = tt_winblas.to_device(y, device).astype(np.float16).numpy(), y.astype(np.float16)
                say(f"rounding {np.dtype(kind)} + {half}", same(got, want), f"{(got != want).sum()} differ")
    for m, k, n in ((1, 1, 1), (33, 70, 5), (100, 300, 257)):
        a, b = rng.standard_normal((m, k)).astype(np.float16), rng.standard_normal((k, n)).astype(np.float16)
        got, want = tt_winblas.matmul(a, b, device=device), a.astype(np.float64) @ b.astype(np.float64)
        far = np.abs(got - want).max() / np.abs(want).max()
        say(f"{m} x {k} x {n}", got.dtype == np.float16 and got.shape == want.shape and far < 2.0**-11, f"{far:.1e}")
    a, b = rng.standard_normal((90, 130)).astype(np.float16), rng.standard_normal((130, 70)).astype(np.float16)
    x, y = tt_winblas.to_device(a, device), tt_winblas.to_device(b, device)
    for left, right in ((np.float16, np.float32), (np.float64, np.float16), (np.float16, np.float16)):
        z = x.astype(left) @ y.astype(right)
        want = a.astype(np.float64) @ b.astype(np.float64)
        far, kind = np.abs(z.numpy() - want).max() / np.abs(want).max(), np.result_type(left, right)
        say(f"{np.dtype(left)} x {np.dtype(right)}", z.dtype == kind and far < np.finfo(kind).eps, f"{z.dtype}, {far:.1e}")
    # Infinite numbers and NaN of both signs: a processor's own NaN, as 0 / 0 makes it, is a negative one.
    for kind in (np.float16, np.float32, np.float64):
        for strange in (None, np.inf, -np.inf, np.nan, -np.nan):
            for place in ((0, 0), (31, 17), (89, 129)):
                c, e = a.astype(np.float32), b.astype(np.float32)
                if strange is not None:
                    c[place] = strange
                # From FP32, so that for FP16 the card itself has to find out if all numbers are finite
                z = tt_winblas.to_device(c, device).astype(kind)
                with np.errstate(all="ignore"):
                    want = (c @ e).astype(kind)
                for left, right, w in ((z, y.astype(kind), want), (y.astype(kind), z, None)):
                    if w is None:
                        left, right = tt_winblas.to_device(e.T, device).astype(kind), tt_winblas.to_device(c.T, device).astype(kind)
                        w = want.T
                    got = (left @ right).numpy()
                    rest = ~np.isfinite(w)
                    fine = np.array_equal(~np.isfinite(got), rest) and np.array_equal(got[rest], w[rest], equal_nan=True)
                    if not fine or place == (0, 0):
                        side = "left" if w is want else "right"
                        say(f"{np.dtype(kind)} with {'a negative NaN' if strange is not None and np.signbit(strange) and np.isnan(strange) else strange} on the {side}", fine)
    room = np.zeros((70, 90), np.float16).T  # not in the order the card writes in
    tt_winblas.matmul(a[::-1], b[:, ::-1], device=device, out=room)
    say("out, and views", same(room, tt_winblas.matmul(a[::-1].copy(), b[:, ::-1].copy(), device=device)))
    with np.errstate(all="ignore"):
        for (m, k, n), free, more in (
            ((700, 500, 900), 6e6, "in pieces"),
            ((200, 9000, 160), 6e6, "in pieces, the inner size too"),
            ((700, 500, 900), 6e6, "in pieces, with an infinite number"),
        ):
            a, b = rng.standard_normal((m, k)).astype(np.float16), rng.standard_normal((k, n)).astype(np.float16)
            if "infinite" in more:
                a[650, 3] = np.inf
            for careful in (False, True):
                got = _split.matmul(_half, a, b, device=device, free=int(free), exact=careful)
                want = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float16)
                fine = np.isfinite(want)
                far = np.abs(got.astype(np.float64) - want)[fine].max() / np.abs(want[fine]).max()
                rest = np.array_equal(got[~fine], want[~fine], equal_nan=True)
                say(f"{m} x {k} x {n} {more}{', exact' if careful else ''}", got.dtype == np.float16 and rest and far < 2.0**-10, f"{far:.1e}")
    for size in map(int, sys.argv[1:] or ["1024"]):
        for name, a, b in matrices(size):
            rows = np.sort(rng.choice(size, 8, replace=False))
            rows[0] = 3
            with np.errstate(all="ignore"):
                left, right = a[rows].astype(np.float64), b.astype(np.float64)
                exact, scale = left @ right, np.abs(left) @ np.abs(right)
                best = exact.astype(np.float16)
                pc = (left.astype(np.float32) @ b.astype(np.float32)).astype(np.float16)
                x, y = tt_winblas.to_device(a, device), tt_winblas.to_device(b, device)
                line, errors = [], []
                for careful in (False, True):
                    z, ms = on_card(lambda: tt_winblas.matmul(x, y, exact=careful))
                    got, fine = z.numpy()[rows], np.isfinite(best)
                    error = np.abs(got.astype(np.float64) - exact)[fine] / np.where(scale == 0, 1, scale)[fine]
                    right_ones = float(((got == best) | (np.isnan(got) & np.isnan(best))).mean())
                    line.append(
                        f"{'exact ' if careful else ''}{ms:.2f} ms, {2e-9 * size**3 / ms:.1f} TFLOPS, error {error.max():.1e}, "
                        f"{100 * right_ones:.1f}% as the exact result rounded"
                    )
                    errors.append((float(error.max()), right_ones))
                error = float((np.abs(pc.astype(np.float64) - exact)[fine] / np.where(scale == 0, 1, scale)[fine]).max())
                also = float(((pc == best) | (np.isnan(pc) & np.isnan(best))).mean())
            say(f"{size} {name}: {' | '.join(line)} | PC", errors[0][0] <= 3.5 * error + 1e-12 and errors[1][0] <= 1.1 * error + 1e-12, f"{error:.1e}, {100 * also:.1f}%")
        a = rng.standard_normal((size, size)).astype(np.float16)
        for _ in range(2):
            start = time.perf_counter()
            tt_winblas.matmul(a, a, device=device)
            spent = time.perf_counter() - start
        print(f"{size}: from NumPy to NumPy {1e3 * spent:.1f} ms")
    print("Test Passed" if not bad else f"{bad} wrong")
finally:
    ttnn.close_device(device)
