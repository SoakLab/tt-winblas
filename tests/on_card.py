"""Matrices that stay on the card: on_card.py. Sending and fetching, FP32 to FP64 and back, powers of two, products of many shapes and types, chains, sizes that differ much, infinite numbers and NaN."""
import pathlib, sys
import numpy as np, ttnn
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import tt_winblas as w
from tt_winblas import _double as d
dev = ttnn.open_device(device_id=0); rng = np.random.default_rng(3); bad = 0
def say(name, right, more=""):
    global bad; bad += not right; print(f"{'ok ' if right else 'BAD'} {name} {more}", flush=True)
def same(a, b): return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
def put(x): return w.to_device(x, dev)
def error(c, a, b):
    """Next to |A||B|, against the PC, whose own error is part of it"""
    with np.errstate(all="ignore"):
        size = np.abs(a) @ np.abs(b); return float((np.abs(c - a @ b) / np.where(size == 0, 1, size)).max(initial=0))
try:
    for t in (np.float32, np.float64):
        for shape in ((1, 1), (33, 65), (96, 64)):
            x = rng.standard_normal(shape).astype(t); say(f"there and back {t.__name__} {shape}", same(put(x).numpy(), np.ascontiguousarray(x)))
    x = np.ldexp(rng.uniform(1, 2, (100, 200)), rng.integers(-160, 160, (100, 200))) * rng.choice([-1, 1], (100, 200))
    x[0, :8] = 0, np.inf, -np.inf, np.nan, 1 + 2.0**-24, 1 + 3 * 2.0**-24, 1 + 2.0**-24 + 2.0**-50, 2 - 2.0**-30
    with np.errstate(over="ignore"): y = x.astype(np.float32)
    y[np.abs(y) < 2.0**-126] = 0; got = put(x).astype(np.float32).numpy(); say("FP64 to FP32", np.array_equal(got, y, equal_nan=True), f"{(~((got == y) | np.isnan(y))).sum()} differ")
    got = put(y).astype(np.float64).numpy(); say("FP32 to FP64", np.array_equal(got, y.astype(np.float64), equal_nan=True), f"{(~((got == y) | np.isnan(y))).sum()} differ")
    x = np.ldexp(rng.uniform(1, 2, (70, 90)), rng.integers(-900, 900, (70, 90)))
    for side, n in (("row", 70), ("column", 90)):
        p = rng.integers(-1500, 1500, n); m = put(x); got = d.receive(d.shift(m.tensor, p, side), x.shape)
        with np.errstate(over="ignore", under="ignore"): y = np.ldexp(x, p[:, None] if side == "row" else p)
        y[np.abs(y) < 2.0**-1022] = 0; say(f"powers of two for each {side}", np.array_equal(got, y), f"{(got != y).sum()} differ")
    for m, k, n in ((1, 1, 1), (31, 33, 65), (100, 64, 7), (5, 500, 3), (256, 256, 256), (640, 96, 352)):
        for t, u in ((np.float32, np.float32), (np.float64, np.float64), (np.float32, np.float64)):
            a, b = rng.standard_normal((m, k)).astype(t), rng.standard_normal((k, n)).astype(u); c = put(a) @ put(b); r = np.result_type(t, u); e = error(c.numpy(), a, b)
            say(f"{m}x{k}x{n} {t.__name__} {u.__name__}", c.shape == (m, n) and c.dtype == r and e < 8 * np.finfo(r).eps, f"{e:.1e}")
    for t in (np.float32, np.float64):
        a, b, c, e = (rng.standard_normal((200, 200)).astype(t) for _ in range(4)); got = (put(a) @ put(b) @ (put(c) @ put(e))).numpy(); size = np.abs(a) @ np.abs(b) @ np.abs(c) @ np.abs(e)
        far = float((np.abs(got - a.astype(np.float64) @ b @ c @ e) / size).max()); say(f"chain {t.__name__}", far < 4 * np.finfo(t).eps, f"{far:.1e}")
    for t, top in ((np.float64, 400), (np.float32, 30)):
        a, b = rng.standard_normal((130, 150)).astype(t), rng.standard_normal((150, 170)).astype(t); rows, columns, inside = (rng.integers(-top, top, n) for n in (130, 170, 150))
        for name, x, y in (("rows and columns of very different sizes", np.ldexp(a, rows[:, None]), np.ldexp(b, columns)), ("large columns, small rows", np.ldexp(a, inside), np.ldexp(b, -inside[:, None])), ("one large column", np.ldexp(a, np.where(np.arange(150) == 7, 35, 0)), np.ldexp(b, np.where(np.arange(150) == 7, -35, 0)[:, None]))):
            before = put(x), put(y); e = error((before[0] @ before[1]).numpy(), x, y); say(f"{name} {t.__name__}", e < 16 * np.finfo(t).eps, f"{e:.1e}"); say("   the matrices are as before", same(before[0].numpy(), np.ascontiguousarray(x)) and same(before[1].numpy(), np.ascontiguousarray(y)))
        x, y = a.copy(), b.copy(); x[3, 5], x[50, 0], y[2, 9] = np.inf, np.nan, -np.inf; c = (put(x) @ put(y)).numpy()
        with np.errstate(all="ignore"): want = x @ y
        good = np.isfinite(want); say(f"infinite numbers and NaN {t.__name__}", np.array_equal(np.isnan(c), np.isnan(want)) and np.array_equal(c[np.isinf(want)], want[np.isinf(want)]) and np.abs(c - want)[good].max() < 1e3 * np.finfo(t).eps)
        zero = put(np.zeros((40, 50), t)) @ put(np.ones((50, 60), t)); say(f"zeros {t.__name__}", not zero.numpy().any())
    a = put(rng.standard_normal((40, 50)))
    for name, f, kind in (("shapes that don't fit", lambda: a @ a, ValueError), ("one on the card, one not", lambda: w.matmul(a, np.ones((50, 3))), TypeError), ("whole numbers", lambda: put(np.ones((3, 3), int)), TypeError), ("no numbers", lambda: put(np.ones((0, 3))), ValueError)):
        try: f(); say(name, False)
        except kind as error_: say(name, True, str(error_)[:80])
    print("Test Passed" if not bad else f"{bad} are wrong")
finally: ttnn.close_device(dev)
