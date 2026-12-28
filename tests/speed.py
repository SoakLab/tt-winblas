# SPDX-License-Identifier: Apache-2.0
"""How long products take: python speed.py [f16] [f32] [f64] SIZE ...

"on the card": from two matrices in the memory of the card to their product there, with everything that takes: cutting
them into slices, multiplying, checking and joining. Sending the matrices and fetching the product are listed on their
own. "from NumPy to NumPy" is all of it, with sending and fetching. The error is the largest over all numbers of 8 rows,
relative to |A||B|, against a sum in twice the precision. The PC multiplies FP16 matrices as FP32 and rounds the product:
NumPy itself takes about a thousand times as long. "f16exact" is matmul(..., exact=True)."""

import pathlib
import statistics
import sys
import time

import numpy as np

import ttnn

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import tt_winblas  # noqa: E402
from tt_winblas import _grid  # noqa: E402
from hard_inputs import reference  # noqa: E402


def main():
    types = {"f16": np.float16, "f16exact": np.float16, "f32": np.float32, "f64": np.float64}
    kinds = [k for k in sys.argv[1:] if k[0] == "f"] or list(types)
    device = ttnn.open_device(device_id=0)
    grid, rng, bad, pairs = device.compute_with_storage_grid_size(), np.random.default_rng(7), 0, 0
    print(f"cores {grid.x}x{grid.y}")

    def timed(f, times=5):
        """What f() returns, and how many ms it takes"""
        taken = []
        for i in range(times + 1):
            ttnn.synchronize_device(device)
            start = time.perf_counter()
            result = f()
            ttnn.synchronize_device(device)
            taken.append(1e3 * (time.perf_counter() - start))
            if i < times and isinstance(result, tt_winblas.Matrix):
                result.deallocate()
        return result, statistics.median(taken[1:])

    multiply = _grid.multiply

    def counted(*args, **more):
        nonlocal pairs
        pairs = sum(map(len, args[4]))
        return multiply(*args, **more)

    _grid.multiply = counted
    try:
        for n in (int(k) for k in sys.argv[1:] if k[0] != "f"):
            normal = rng.standard_normal((n, n)), rng.standard_normal((n, n))
            for name in kinds:
                kind, exact = types[name], "exact" in name
                a, b = (x.astype(kind) for x in normal)
                x, sending = timed(lambda: tt_winblas.to_device(a, device))
                y = tt_winblas.to_device(b, device)
                z, card = timed(lambda: tt_winblas.matmul(x, y, exact=exact))
                c, fetching = timed(z.numpy)
                for t in (x, y, z):
                    t.deallocate()
                _, whole = timed(lambda: tt_winblas.matmul(a, b, device=device, exact=exact), 3)
                if kind == np.float16:
                    d, pc = timed(lambda: (a.astype(np.float32) @ b.astype(np.float32)).astype(kind), 1 if n > 4096 else 3)
                else:
                    d, pc = timed(lambda: a @ b, 1 if n > 4096 else 3)
                rows = rng.choice(n, 8, replace=False)
                high, low = reference(a[rows].astype(np.float64), b.astype(np.float64))
                size = np.abs(a[rows]).astype(np.float64) @ np.abs(b).astype(np.float64)
                ours, theirs = (float((np.abs((t[rows] - high) - low) / size).max()) for t in (c, d))
                bad += not ours < 100 * np.finfo(kind).eps
                tflops = 2 * n**3 / 1e9
                print(
                    f"{n:5d} {name}: on the card {card:7.2f} ms, {tflops / card:5.1f} TFLOPS {'' if name == 'f16' else f' ({pairs} products of slices)'}"
                    f" | sending one matrix {sending:6.2f} ms, fetching the product {fetching:6.2f} ms"
                    f" | from NumPy to NumPy {whole:7.1f} ms, the PC alone {pc:7.1f} ms"
                    f" | error {ours:.1e}, of the PC {theirs:.1e}",
                    flush=True,
                )
        print("Test Passed" if not bad else f"{bad} are much less exact")
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
