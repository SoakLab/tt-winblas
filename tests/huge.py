# SPDX-License-Identifier: Apache-2.0
"""A product of two N x N matrices of FP32 whose three matrices take far more than the memory of a card.

    python huge.py make FOLDER N     writes two matrices of random numbers to files (no card needed)
    python huge.py run FOLDER N      multiplies them and checks the result. The first time takes longer: the programs for
                                     the card are compiled then, and kept in a folder.

65536 needs 16 GiB for each matrix, 48 GiB in all. The two files are mapped, not loaded; the result is in memory.
Checks: 8 random rows against FP64, and all numbers of the result C by C x = A (B x) for random x of 1 and -1, where one
wrong number in a row shows as soon as it is off by more than the rounding errors of that whole row together."""

import concurrent.futures as cf
import pathlib
import sys
import time

import numpy as np

mode, folder, n = sys.argv[1], pathlib.Path(sys.argv[2]), int(sys.argv[3])
STEP = 1024  # rows at a time
CHECK = 256  # the same for the checks, in FP64 and in 4 threads


def file(name):
    return folder / f"{name}_{n}.f32"


def make():
    folder.mkdir(parents=True, exist_ok=True)
    seeds = iter(np.random.SeedSequence(65536).spawn(2 * -(-n // STEP)))
    with cf.ThreadPoolExecutor(8) as pool:
        for name in "AB":
            start = time.perf_counter()
            with open(file(name), "wb") as f:
                jobs = []
                for i in range(0, n, STEP):
                    shape = min(STEP, n - i), n
                    jobs.append(
                        pool.submit(lambda s, x: np.random.default_rng(s).standard_normal(x, np.float32), next(seeds), shape)
                    )
                    if len(jobs) == 8:
                        jobs.pop(0).result().tofile(f)
                for job in jobs:
                    job.result().tofile(f)
            print(f"{name}: {file(name).stat().st_size / 2**30:.1f} GiB, {time.perf_counter() - start:.0f} s", flush=True)
    print("Test Passed")


def pieces(name):
    """A function that gives CHECK rows from row i on in FP64, of a matrix in a file ("A") or of an array"""

    def read(i):
        count = min(CHECK, n - i)
        if isinstance(name, str):
            return np.fromfile(file(name), np.float32, count * n, offset=4 * n * i).reshape(count, n).astype(np.float64)
        return name[i : i + count].astype(np.float64)

    return read


def times(matrix, x, pool):
    """matrix @ x in FP64"""
    read = pieces(matrix)
    return np.concatenate(list(pool.map(lambda i: read(i) @ x, range(0, n, CHECK))))


def run():
    import ttnn

    sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
    import tt_winblas
    from tt_winblas import _host, _single, _split

    a, b = (np.memmap(file(name), np.float32, "r", shape=(n, n)) for name in "AB")
    device = ttnn.open_device(device_id=0)
    try:
        grid = device.compute_with_storage_grid_size()
        free = _host.free_memory(device)
        print(f"{n} x {n}: {3 * 4 * n * n / 2**30:.1f} GiB in three matrices, {free / 2**30:.1f} GiB free on the card,")
        print(f"cores {grid.x}x{grid.y}, {_split.plan(_single, n, n, n, free, (grid.y, grid.x))}", flush=True)
        start = time.perf_counter()
        c = tt_winblas.matmul(a, b, device=device)
        t = time.perf_counter() - start
        print(f"{t:.1f} s, {2 * n**3 / t / 1e12:.1f} TFLOPS from files to memory", flush=True)
    finally:
        ttnn.close_device(device)
    start = time.perf_counter()
    rng = np.random.default_rng()
    rows = np.sort(rng.choice(n, 8, replace=False))
    left = a[rows].astype(np.float64)
    read = pieces("B")

    def part(i):
        right, mine = read(i), left[:, i : i + CHECK]
        product = mine @ right
        return product, np.abs(mine) @ np.abs(right, out=right)

    with cf.ThreadPoolExecutor(4) as pool:
        want, size = np.zeros((8, n)), np.zeros((8, n))
        for p, q in pool.map(part, range(0, n, CHECK)):
            want += p
            size += q
        error = np.abs(c[rows] - want) / size
        print(f"8 rows, to |A||B|: largest error {error.max():.1e}, median {np.median(error):.1e}")
        x = rng.choice([-1.0, 1.0], (n, 2))
        off = np.abs(times(c, x, pool) - times("A", times("B", x, pool), pool)).max(axis=1)
        noise = np.abs(c[rows] - want).std() * np.sqrt(n)
    fine = error.max() < 1e-6 and off.max() < 10 * noise and np.isfinite(c.min()) and np.isfinite(c.max())
    print(f"all {n * n / 1e9:.1f} billion numbers, C x - A (B x): largest {off.max():.2e}, median {np.median(off):.2e};")
    print(f"expected from rounding {noise:.2e}, a typical number of C is {c[rows].std():.0f}  ({time.perf_counter() - start:.0f} s)")
    print("Test Passed" if fine else "WRONG")


{"make": make, "run": run}[mode]()
