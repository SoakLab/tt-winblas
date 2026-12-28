# SPDX-License-Identifier: Apache-2.0
"""The method of docs/details.md and its variations in NumPy, for multipliers of many kinds. It needs no card:

    python variations.py

A multiplier is simulated number by number, and every result is compared with one from whole numbers of any length. The
names and the numbers of the sections are those of docs/details.md."""

import dataclasses
import itertools
import math
from fractions import Fraction

import numpy as np

failed = []


def check(section, what, right):
    print(f"{'ok   ' if right else 'WRONG'} {section:4} {what}")
    if not right:
        failed.append(what)


# Section 1: the multiplier


@dataclasses.dataclass(frozen=True)
class Device:
    left: int  # bits of a number of the left matrix that it multiplies, without the sign; it ignores the others
    right: int
    together: int  # products that it adds at a time
    keeps: int  # bits that it keeps of those, from the first bit of the largest one on
    sums: str = "FP32"  # what it adds them up in: FP32, or INT32

    def longest(self, ta, tb):
        """The longest inner size for which a sum of products of slices with these bits is exact"""
        return 2 ** ((24 if self.sums == "FP32" else 31) - (ta + tb - 2)) - (self.sums == "INT32")

    def suits(self, ta, tb):
        """The rule of section 3"""
        return ta - 1 <= self.left and tb - 1 <= self.right and ta + tb - 2 <= self.keeps - (self.together > 1)

    def multiply(self, a, b):
        """a @ b as the device computes it, and if no bit was lost before the sums"""
        a, b = leading(a, self.left), leading(b, self.right)
        k = -(-a.shape[1] // self.together) * self.together
        p = np.zeros((a.shape[0], b.shape[1], k))
        p[..., : a.shape[1]] = a[:, None, :] * b.T[None]
        p = p.reshape(*p.shape[:2], -1, self.together)
        unit = np.ldexp(1.0, np.frexp(np.abs(p).max(axis=-1, keepdims=True))[1] - self.keeps)
        kept = np.trunc(p / unit) * unit
        total = np.zeros(p.shape[:2], np.float32 if self.sums == "FP32" else np.float64)
        for i in range(p.shape[2]):
            total = (total + kept[:, :, i].sum(axis=-1)).astype(total.dtype)
        return total.astype(np.float64), bool((kept == p).all())


def leading(x, bits):
    m, e = np.frexp(x)
    return np.ldexp(np.trunc(np.ldexp(m, bits)), e - bits)


P150A = Device(7, 5, 16, 11)
DEVICES = {
    "7 x 5 bits, 16 products, 11 bits kept (p150a)": P150A,
    "8 x 8 bits (BF16), sums in FP32": Device(8, 8, 32, 53),
    "11 x 11 bits (FP16), sums in FP32": Device(11, 11, 64, 53),
    "24 x 24 bits (FP32), one product at a time": Device(24, 24, 1, 53),
    "INT8, sums in INT32": Device(7, 7, 64, 53, "INT32"),
    "INT4, sums in INT32": Device(3, 3, 64, 53, "INT32"),
    "11 x 11 bits, 4 products, 14 bits kept": Device(11, 11, 4, 14),
    "11 x 11 bits, one product, 14 bits kept": Device(11, 11, 1, 14),
}


# Section 2: cutting


def units(x, scope):
    """For each number the power of two that is at most the largest magnitude of the numbers that share a unit. `scope`: how
    many in a row do, or "row" or "matrix" """
    size = np.abs(x)
    if scope == "matrix":
        top = np.full(x.shape, size.max())
    elif scope == "row":
        top = np.broadcast_to(size.max(axis=1, keepdims=True), x.shape)
    else:
        k = -(-x.shape[1] // scope) * scope
        wide = np.zeros((x.shape[0], k))
        wide[:, : x.shape[1]] = size
        top = np.repeat(wide.reshape(x.shape[0], -1, scope).max(axis=2), scope, axis=1)[:, : x.shape[1]]
    return np.ldexp(1.0, np.frexp(np.where(top == 0, 1, top))[1] - 1)


def cut(x, widths, scope="row", how="add"):
    """Slices of the rows of x with these numbers of bits, and what is left"""
    unit = units(x, scope) * 2.0 ** (2 - widths[0])
    out = []
    if how == "digits":  # as whole numbers: the digits of two's complement, from the last one on
        last = unit * 2.0 ** -sum(widths[1:])
        whole = np.vectorize(int, otypes=[object])(np.rint(x / last))  # more than 64 bits
        left = x - whole.astype(float) * last
        for w in widths[:0:-1]:
            digit = ((whole + 2 ** (w - 1)) & (2**w - 1)) - 2 ** (w - 1)
            out.append(digit.astype(float) * last)
            whole, last = (whole - digit) >> w, last * 2.0**w
        return [whole.astype(float) * last, *out[::-1]], left
    for i, w in enumerate(widths):
        if i:
            unit = unit * 2.0 ** -(w if how != "truncate" else w - 1)
        if how == "add":  # an addition that has no room for less than a unit
            c = 1.5 * 2.0**52 * unit
            s = (x + c) - c
        elif how == "round":
            s = np.rint(x / unit) * unit
        else:
            s = np.trunc(x / unit) * unit
        out.append(s)
        x = x - s
    return out, x


def three_parts(x):
    """An FP64 number as three FP32 numbers with 24, 23 and 6 of its bits, by its bits alone"""
    bits = x.view(np.uint64)
    sign, e = np.where(bits >> np.uint64(63), -1.0, 1.0), ((bits >> np.uint64(52)) & np.uint64(0x7FF)).astype(int) - 1023
    f = bits & np.uint64(2**52 - 1) | np.uint64(2**52)
    parts = (f >> np.uint64(29), (f >> np.uint64(6)) & np.uint64(2**23 - 1), f & np.uint64(63))
    return [(sign * np.ldexp(p.astype(np.float64), e - s)).astype(np.float32) for p, s in zip(parts, (23, 46, 52))]


def cut_in_fp32(x, count):
    """As the card cuts FP64: with nothing but FP32 additions, in two numbers after the first steps"""
    a, b, c = three_parts(x)
    unit = (units(x, "row") * 2.0**-4).astype(np.float32)
    out = []
    for i in range(count):
        grid = np.float32(1.5 * 2**23) * unit
        s = (a + grid) - grid
        out.append(s.astype(np.float64))
        a = a - s
        if i == 2:
            b = b + c
        total = a + b
        b = b - (total - a)
        a = total
        unit = unit * np.float32(2**-6)
    return out


# Section 6: adding up


def two_sum(a, b):
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)


def total(sums, how):
    """The sums, from large to small ones, as one FP64 number each"""
    if how == "FP64":
        return sum(sums[::-1])
    if how == "whole":  # one whole number with the last unit of all
        out = [math.fsum(x) for x in zip(*(s.ravel() for s in sums))]
        return np.array(out).reshape(sums[0].shape)
    parts = [np.zeros(sums[0].shape, np.float32) for _ in range(3 if how == "three" else 2)]
    for x in sums:
        x = x.astype(np.float32)
        for i, p in enumerate(parts[:-1]):
            parts[i], x = two_sum(p, x)
        parts[-1] = parts[-1] + x
    return total([p.astype(np.float64) for p in parts], "whole")


# The product


def exact(a, b):
    """a @ b as fractions"""

    def whole(x):
        low = int(np.frexp(np.where(x == 0, 1, x))[1].min()) - 53
        return np.vectorize(lambda v: int(Fraction(v) / Fraction(2) ** low), otypes=[object])(x), low

    (x, i), (y, j) = whole(a), whole(b)
    return np.vectorize(lambda v: v * Fraction(2) ** (i + j), otypes=[object])(x.dot(y))


def error(c, a, b, truth=None):
    truth = exact(a, b) if truth is None else truth
    size = np.abs(a) @ np.abs(b)
    return max(float(abs(Fraction(float(x)) - t)) / s for x, t, s in zip(c.ravel(), truth.ravel(), size.ravel()) if s)


def product(a, b, device, ta, tb, bits, how="add", scope="row", adding="three", scope_right=None, skip=False):
    """a @ b without the pairs of slices that are 2^-bits of the largest ones. ta, tb: bits of a slice, or of each"""
    step = lambda t: t - (how == "truncate")
    many = lambda t: [t] * (bits // step(t) + 1) if isinstance(t, int) else list(t)
    ta, tb = many(ta), many(tb)
    left, right = cut(a, ta, scope, how)[0], cut(b.T, tb, scope_right or scope, how)[0]
    place = lambda widths: [sum(map(step, widths[1 : i + 1])) for i in range(len(widths))]
    pairs = sorted((p + q, i, j) for (i, p), (j, q) in itertools.product(enumerate(place(ta)), enumerate(place(tb))) if p + q < bits)
    if skip:
        pairs = [p for p in pairs if left[p[1]].any() and right[p[2]].any()]
    most = device.longest(max(ta), max(tb))
    sums, clean = [], True
    for _, i, j in pairs:
        for k in range(0, a.shape[1], most):  # the inner size in parts
            s, ok = device.multiply(left[i][:, k : k + most], right[j].T[k : k + most])
            sums.append(s)
            clean &= ok
    return total(sums, adding), clean, len(pairs)


def wide_product(a, b, device, order):
    """The pairs of slices of 6 bits with i + j < order. In the last sum the slices of a take along all that is left of a, with 8
    bits. Also how many bits of the products were lost at most, in units of the last sum"""
    right = cut(b.T, [6] * order)[0]
    left, wide, unit = [], [], units(a, "row") / 16
    for _ in range(order):
        wide.append(np.rint(a / unit * 4) * unit / 4)
        left.append(np.rint(a / unit) * unit)
        a, unit = a - left[-1], unit / 64
    pairs = [(i, s - i) for s in range(order) for i in range(s + 1)]
    return total([device.multiply((wide if i + j == order - 1 else left)[i], right[j].T)[0] for i, j in pairs], "three"), len(pairs)


rng = np.random.default_rng(1)
A, B = rng.standard_normal((10, 300)), rng.standard_normal((300, 10))
TRUTH = exact(A, B)

print("The rule for slices without an error (section 3)")
for name, d in DEVICES.items():
    right = True
    for ta, tb in itertools.product(range(3, 13), repeat=2):
        if d.longest(ta, tb) < d.together:
            continue
        x = rng.integers(-(2 ** (ta - 1)), 2 ** (ta - 1) + 1, (12, 256)).astype(float)
        y = rng.integers(-(2 ** (tb - 1)), 2 ** (tb - 1) + 1, (256, 12)).astype(float)
        x[:, ::7], y[::5] = 2 ** (ta - 1), 2 ** (tb - 1)  # the largest ones are the difficult ones
        x[:, 1::7], y[1::5] = 2 ** (ta - 1) - 1, 2 ** (tb - 1) - 1
        n = min(256, d.longest(ta, tb))
        same = bool((d.multiply(x[:, :n], y[:n])[0] == x[:, :n] @ y[:n]).all())
        right &= same == d.suits(ta, tb)
    check("3", f"{name}: exact if the rule holds, and only then", right)
for t, n in ((6, 16384), (6, 8192), (7, 1024)):
    d = Device(24, 24, 16, 53)
    x = np.full((1, n), 2.0 ** (t - 1))
    x[0, 0] -= 1
    exactly = d.multiply(x, np.full((n, 1), 2.0 ** (t - 1)))[0][0, 0] == (2 ** (t - 1)) ** 2 * n - 2 ** (t - 1)
    check("3", f"slices of {t} bits, inner size {n}: a sum of the largest products is exact in FP32", exactly and n <= d.longest(t, t))

print("FP64 products on other multipliers (sections 1 to 6)")
for name, d in DEVICES.items():
    fitting = [(ta, tb) for ta, tb in itertools.product(range(2, 13), repeat=2) if d.suits(ta, tb) and d.longest(ta, tb) >= 256]
    ta, tb = max(fitting, key=lambda t: (sum(t), min(t)))
    c, clean, count = product(A, B, d, ta, tb, 60, how="digits" if d.sums == "INT32" else "add")
    e = error(c, A, B, TRUTH)
    check("3", f"{name}: slices of {ta} and {tb} bits, {count} products, error {e:.0e}", clean and e < 1e-15)

print("Ways to cut (section 2)")
for how in ("add", "round", "truncate", "digits"):
    c, clean, count = product(A, B, P150A, 6, 6, 60, how=how)
    check("2", f"{how}: {count} products, error {error(c, A, B, TRUTH):.0e}", clean and error(c, A, B, TRUTH) < 1e-15)
parts = three_parts(A)
check("2", "an FP64 number is the sum of three FP32 numbers", bool((sum(p.astype(np.float64) for p in parts) == A).all()))
plain, card = cut(A, [6] * 10)[0], cut_in_fp32(A, 10)
check("2", "FP64 cut with FP32 additions alone: what is left is as small", float(np.abs(A - sum(card)).max()) <= 1.01 * 2.0**-58 * np.abs(A).max())
check("2", "and every slice is a whole number of units from -32 to 32", all(
    bool((np.rint(s / (u := units(A, "row") * 2.0 ** (-4 - 6 * i))) * u == s).all() and (np.abs(s) <= 32 * u).all()) for i, s in enumerate(card)))
for scope, other in (("row", "row"), ("matrix", "matrix"), (16, 16), (16, "row"), (32, 16), (32, 32), (8, "row"), (1, "row"), (1, 1)):
    small = P150A if scope != 1 else Device(7, 5, 1, 53)
    a, b = A.astype(np.float32).astype(float), B.astype(np.float32).astype(float)
    c, clean, count = product(a, b, small, 6, 6, 30, scope=scope, scope_right=other, adding="FP64")
    text = f"FP32, a unit for {scope} on the left and {other} on the right: {count} products, error {error(c, a, b):.0e}"
    if scope == 8:  # fewer numbers than the device adds at a time: they have to be lined up, and bits are lost
        check("2", text + ", which is too few", not clean and error(c, a, b) > 1e-7)
    else:
        check("2", text, clean and error(c, a, b) < 1e-7)

print("Slices of different widths (section 5)")
for ta, tb in ((7, 5), (7, 4), (5, 6), ([5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6], 6), ([6] * 8 + [4] * 4, [6] * 8 + [4] * 4), (3, 3)):
    c, clean, count = product(A, B, P150A, ta, tb, 60)
    text = [t if isinstance(t, int) else "/".join(map(str, dict.fromkeys(t))) for t in (ta, tb)]
    check("5", f"{text[0]} and {text[1]} bits: {count} products, error {error(c, A, B, TRUTH):.0e}", clean and error(c, A, B, TRUTH) < 1e-15)

c, count = wide_product(A, B, P150A, 9)
errors = [error(x, A, B, TRUTH) for x in (c, *(product(A, B, P150A, 6, 6, bits)[0] for bits in (54, 60)))]
check("5", f"wide slices: {count} products, error {errors[0]:.1e}; without them {errors[1]:.1e}, and {errors[2]:.1e} with 55", errors[0] < 0.7 * errors[1])

print("Ways to add up (section 6)")
for adding, limit in (("three", 1e-15), ("two", 1e-13), ("FP64", 1e-15), ("whole", 1e-15)):
    c, _, _ = product(A, B, P150A, 6, 6, 60, adding=adding)
    check("6", f"{adding}: error {error(c, A, B, TRUTH):.0e}", error(c, A, B, TRUTH) < limit)

print("How many slices are enough (section 7)")
sizes = lambda x: leading(np.abs(x) / units(x, "row"), 5)
least, _ = Device(7, 5, 16, 11).multiply(sizes(A), sizes(B.T).T)
real = np.abs(A) @ np.abs(B) / units(A, "row")[:, :1] / units(B.T, "row")[:, :1].T
check("7", "|A||B| from a few bits of each number is between 0.85 and 1 times the real one", bool(((least <= real) & (least >= 0.85 * real)).all()))
spread = np.ldexp(A, rng.integers(-20, 21, A.shape))
few, many = (error(product(spread, B, P150A, 6, 6, bits)[0], spread, B) for bits in (48, 78))
check("7", f"sizes from 2^-20 to 2^20 in a row: error {few:.0e} with 8 slices, {many:.0e} with 13", many < 1e-15 < few)

print("Sizes that differ inside a product (section 8)")
d = rng.integers(-60, 61, A.shape[1])
x, y = np.ldexp(A, d), np.ldexp(B, -d[:, None])
top = lambda z, axis: np.frexp(np.abs(z).max(axis=axis))[1]
half = (top(y, 1) - top(x, 0)) // 2
truth = exact(x, y)
before, after = error(product(x, y, P150A, 6, 6, 60)[0], x, y, truth), error(product(np.ldexp(x, half), np.ldexp(y, -half[:, None]), P150A, 6, 6, 60)[0], x, y, truth)
check("8", f"columns of 2^-60 to 2^60: error {before:.0e}, and {after:.0e} after evening them out", after < 1e-15 < before)

print("Whole numbers without cutting them (section 9)")
half_a, half_b = rng.standard_normal((40, 64)).astype(np.float16).astype(float), rng.standard_normal((64, 40)).astype(np.float16).astype(float)
for pa, pb, na, nb in ((7, 5, 11, 11), (8, 8, 11, 11), (5, 5, 8, 8), (8, 8, 16, 16)):
    x, y = (half_a, half_b) if na == 11 else (leading(half_a * (1 + 2**-9), na), leading(half_b * (1 - 2**-9), nb))
    a1, b1 = leading(x, pa), leading(y, pb)
    a2, b2 = x - a1, leading(y - b1, pb)
    b3 = y - b1 - b2
    c = a1 @ b1 + a1 @ b2 + a2 @ b1 + a1 @ b3  # the last one: the bits that the device would have ignored
    bound = 2.0 ** (1 - pa) * 2.0 ** (1 - pb) + 2.0 ** (1 - pa) * 2.0 ** (1 - 2 * pb)
    check("9", f"{na} x {nb} bits on {pa} x {pb}: all but the smallest pair, error {error(c, x, y):.0e}", error(c, x, y) <= bound)
x, y = (rng.standard_normal(s).astype(np.float16).astype(float) for s in ((8, 1024), (1024, 8)))
a1, b1 = leading(x, 7), leading(y, 5)
b2 = leading(y - b1, 5)
c = sum(P150A.multiply(p, q)[0] for p, q in ((a1, b1), (a1, b2), (x - a1, b1), (x, y - b1 - b2)))
e = error(c.astype(np.float16).astype(float), x, y)
check("9", f"FP16 on the p150a, with 11 bits kept of 16 products: error {e:.1e}, less than half a unit of FP16", e < 2**-11)

print("Slices of zeros (section 5)")
for name, high in (("-9 to 9", 9), ("-1000 to 1000", 1000)):
    x, y = (rng.integers(-high, high + 1, s).astype(float) for s in ((10, 300), (300, 10)))
    c, clean, count = product(x, y, P150A, 6, 6, 60, scope="matrix", skip=True)
    check("5", f"whole numbers from {name}: {count} products instead of 55, and no error", clean and count < 20 and bool((c == x @ y).all()))

print("Parts of the inner size, and complex numbers (sections 6 and 12)")
x, y = rng.standard_normal((4, 2000)), rng.standard_normal((2000, 4))
c, clean, _ = product(x, y, Device(11, 11, 64, 53), 8, 8, 60)
check("6", f"an inner size of 2000 in parts of at most 1024: error {error(c, x, y):.0e}", clean and error(c, x, y) < 1e-15)
z, w = rng.standard_normal((6, 40)) + 1j * rng.standard_normal((6, 40)), rng.standard_normal((40, 6)) + 1j * rng.standard_normal((40, 6))
big = np.block([[z.real, -z.imag], [z.imag, z.real]])
c = product(big, np.vstack([w.real, w.imag]), P150A, 6, 6, 60)[0]
check("12", "a complex product is one of real matrices", float(np.abs(c[:6] + 1j * c[6:] - z @ w).max()) < 1e-13)

print("Products of 8-bit whole numbers (section 12)")
whole = lambda low, high, *s: rng.choice([low, high], s) if ends else rng.integers(low, high, s, endpoint=True)


def joined(sums):
    """The sums for the places 0, 1, 2 and so on as numbers of 32 bits, and whether nothing on the way needs more than 31 bits"""
    words, rest, small = [0 * sums[0], 0 * sums[0], 0 * sums[0], 0 * sums[0]], 0, True
    for i, x in enumerate(sums):
        x = x + rest
        small = small and x.max() < 2**31
        last = i == len(sums) - 1
        bits, rest = (x, 0) if last else (x & 255, x >> 8)
        words[i // 4] = words[i // 4] + ((bits << 8 * (i % 4)) & (2**32 - 1))
        words[i // 4 + 1] = words[i // 4 + 1] + (bits >> 32 - 8 * (i % 4))
    while len(words) > 1 and not words[-1].any():
        words.pop()
    return words + [0 * words[0]] * (2 - len(words)), bool(small) and all(w.max() < 2**32 for w in words)


for ends in (False, True):
    kind = "only the smallest and the largest numbers" if ends else "any numbers"
    x, y, x0, y0 = whole(-128, 127, 9, 1000), whole(0, 255, 1000, 8), -128, 127
    p = (x + 128) @ y  # what the card adds up
    c = p + y0 * (x + 128).sum(axis=1)[:, None] + (x0 - 128) * y.sum(axis=0) + 1000 * (x0 - 128) * y0
    check("12", f"{kind}: 128 added, and taken off with the sums of rows and columns", p.max() < 2**31 and bool((c == (x + x0) @ (y + y0)).all()))
    x, y = whole(-128, 127, 9, 1000), whole(-128, 127, 1000, 8)
    low = (y + 8) % 16 - 8
    (high, fine), (rest, too) = (P150A.multiply(x.astype(float), z.astype(float)) for z in ((y - low) // 16, low))
    check("12", f"{kind}: two products of 8 and 4 bits on the p150a", fine and too and bool((16 * high + rest == x @ y).all()))
    x, y = whole(-(2**15), 2**15 - 1, 9, 1000), whole(-(2**15), 2**15 - 1, 1000, 8)
    bytes_of = lambda z: (z >> 8, z & 255)
    c = sum((p @ q) << (8 * (2 - i - j)) for i, p in enumerate(bytes_of(x)) for j, q in enumerate(bytes_of(y)))
    check("12", f"{kind}: 16-bit numbers as four products of bytes", bool((c == x @ y).all()))
    x, y = whole(-(2**15), 2**15 - 1, 9, 16384), whole(-(2**15), 2**15 - 1, 16384, 8)
    (p1, p0), (q1, q0) = bytes_of(x + 2**15), bytes_of(y + 2**15)
    top, middle, last = p1 @ q1, p1 @ q0 + p0 @ q1, p0 @ q0  # what the card adds up
    words, small = joined([last, middle, top])
    c = (words[1] << 32) + words[0] - 2**15 * (x.sum(axis=1)[:, None] + y.sum(axis=0)) - 16384 * 2**30
    check("12", f"{kind}: 16-bit numbers with 32768 added, three sums and two 32-bit numbers", small and bool((c == x @ y).all()))
    high = x[:, :256] @ (y[:256] >> 8), x[:, :256] @ (y[:256] & 255)
    small = max(np.abs(z).max() for z in high) < 2**31
    check("12", f"{kind}: 256 products with halves of 16-bit numbers for the PC", small and bool((256 * high[0] + high[1] == x[:, :256] @ y[:256]).all()))
    good = []
    for p, q in itertools.product(range(1, 5), range(1, 5)):
        k = 32768 // min(p, q) // 32 * 32
        x, y = whole(-5, 2 ** (8 * p) - 6, 3, k), whole(-(2 ** (8 * q - 1)), 2 ** (8 * q - 1) - 1, k, 2)
        x[0, :2], y[:2, 0] = (-5, 2 ** (8 * p) - 6), (-(2 ** (8 * q - 1)), 2 ** (8 * q - 1) - 1)
        u, v = int(x.min()), int(y.min())
        cut = lambda z, many: [z >> 8 * i & 255 for i in range(many)]
        places = [sum(r @ s for i, r in enumerate(cut(x - u, p)) for j, s in enumerate(cut(y - v, q)) if i + j == place) for place in range(p + q - 1)]
        words, small = joined(places)
        c = sum(w.astype(object) << 32 * i for i, w in enumerate(words))
        c = c + v * x.sum(axis=1).astype(object)[:, None] + u * y.sum(axis=0).astype(object) - k * u * v
        good.append(small and len(words) <= 3 and bool((c == x.astype(object) @ y.astype(object)).all()))
    check("12", f"{kind}: numbers of 1 to 4 bytes without the least one, a sum for each place, one long number", all(good))
    x, y = whole(-(2**31), 2**31 - 1, 9, 128), whole(-(2**31), 2**31 - 1, 128, 8)
    n = (y + 2**15) % 2**16 - 2**15
    parts = [x.astype(float) @ z.astype(float) for z in ((y - n) >> 16, n)]
    small = max(np.abs(x).max() * np.abs(z).max() * 128 for z in ((y - n) >> 16, n)) <= 2**53
    c = parts[0].astype(np.int64).astype(object) * 65536 + parts[1].astype(np.int64)
    check("12", f"{kind}: 128 products with halves of 32-bit numbers in FP64 for the PC", small and bool((c == x.astype(object) @ y.astype(object)).all()))

print(f"\n{len(failed)} wrong" if failed else "\nTest Passed")
raise SystemExit(bool(failed))
