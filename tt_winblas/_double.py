# SPDX-License-Identifier: Apache-2.0
"""FP64 matrix products on a card without FP64: the 64 bits go there as they are, the card cuts each number into slices of 6
bits with FP32 additions, multiplies the slices with its low-precision multiplier, and adds the products up exactly.

Splitting matrices to get exact products from an ordinary matrix product: K. Ozaki, T. Ogita, S. Oishi, S. M. Rump,
"Error-free transformations of matrix multiplication by using fast routines of matrix multiplication and its
applications", Numerical Algorithms 59 (2012), 95-118.
"""

import dataclasses

import numpy as np

import ttnn

from . import _grid, _host
from ._card import empty, run
from ._modes import WIDTH, Mode, Unsuitable, enough, guess, sample, smallest

# The multiplier adds 16 products at a time and keeps 11 bits below the largest exponent among them. With slices from
# -32 to 32 units on both sides no product is above 2^10, so all are exact. Only in the wide slices a bit can be lost.
#
# From fast to exact: 45, 55 and 78 products. The first one is as exact as a processor if the numbers of a row (column) do
# not differ much in size. The last one is for matrices in which they differ by any factor up to about 2^40.
FAST, FULL, MOST = MODES = Mode(9, 2, 4e-16, wide=True), Mode(10, 11, 1e-15), Mode(12, 13, 1e-15)
# The inner size is taken in parts of this length. The longer they are, the more sums are needed to keep them exact, and
# the less room the SRAM of a core has for slices. The limit is 16384: a sum of that many products reaches 2^24.
PART = 8192
# FP16 slices have room for largest magnitudes of rows and columns from 2^LOW to below 2^HIGH; SHIFT puts 1 in the middle.
SHIFT = 2
LOW, HIGH = -10 - SHIFT, 15 - SHIFT

# For _split.py
DTYPE = np.float64
WORDS = 2  # of 32 bits in a number
RESULT = 6 * 4096  # bytes that 32 by 32 numbers of a product take at most: the FP32 matrices of two parts


@dataclasses.dataclass
class Slices:
    """A matrix as cut() makes it"""

    tensor: ttnn.Tensor  # its slices, one below the other, then the sizes of its numbers, then the wide slices
    shape: tuple
    mode: Mode
    count: int  # of the slices
    used: int  # the slices after these are 0
    side: str
    powers: np.ndarray | None = None  # what _even_out() did to it
    wrong: np.ndarray | None = None

    @property
    def turned(self):
        """If columns are rows in its tiles"""
        return self.side == "column"

    def deallocate(self):
        self.tensor.deallocate()


def send(x, device):
    """The bits of an FP64 matrix, a tensor of twice as many columns with 32 bits each"""
    return _host.send(_host.padded(x, np.float64), device)


def room(shape, device):
    """Memory for receive()"""
    return _host.Room((-(-shape[0] // 32) * 32, -(-shape[1] // 32) * 64), device)


def receive(t, shape, to=None):
    return (to or room(shape, t.device())).fetch(t).view(np.float64)[: shape[0], : shape[1]]


def plan(inner, mode=FULL, used=(99, 99)):
    """The pairs of slices in groups: the products of a group are added up in one FP32 number. All pairs of a group have the
    same i + j, so their products are multiples of the same unit. As many as fit below 2^24 units make an exact sum.
    `used`: how many slices of the left and the right matrix there are"""
    fit = max(1, 2**24 // (2**10 * inner))
    groups = []
    for place in range(mode.order):
        pairs = [(i, place - i) for i in range(place + 1) if i < used[0] and place - i < used[1]]
        step = fit if place < mode.order - 4 else max(1, len(pairs))
        groups += [pairs[k : k + step] for k in range(0, len(pairs), step)]
    return groups


def largest(bits, side):
    """The largest magnitude in each row ("row") or column ("column") of a matrix from send(), as cut() needs it"""
    device, left = bits.device(), side == "row"
    rows, columns = bits.padded_shape[-2] // 32, bits.padded_shape[-1] // 64
    lines, length = (rows, 2 * columns) if left else (columns, 2 * rows)
    out = empty((32 * rows, 32) if left else (32, 32 * columns), ttnn.float32, device)
    defines = {"WB_READ": 0, "WB_LINES": 1} if left else {"WB_READ": 1, "WB_LINES": 1, "WB_COLUMNS": 1}
    run("largest", defines, ([bits], []), [out], (columns, rows), lines, length=length)
    return out


def on_host(tops, shape, side):
    """The numbers from largest() for a matrix of this shape. They are rounded down to 21 bits, but not to 0."""
    words = ttnn.to_layout(tops, ttnn.ROW_MAJOR_LAYOUT).to_numpy().view(np.uint32)
    if side == "row":
        words = words[: shape[0], 0]
    else:
        c = np.arange(shape[1])
        words = words[c % 32 // 16 * 16 + c % 8 * 2 + c % 16 // 8, c // 32 * 32]  # where kernels/bits.h puts column c
    return (words.astype(np.uint64) << np.uint64(32)).view(np.float64)


def fits(tops):
    """If the slices of a matrix with these largest magnitudes, from on_host(), fit into FP16"""
    return bool(np.all((tops == 0) | (tops >= 2.0**LOW) & (tops < 2.0**HIGH)))


def shift(bits, powers, side):
    """A matrix from send() with each row ("row") or column ("column") times 2 to one of these powers. What gets smaller
    than 2^-1022 becomes 0."""
    rows, columns = bits.padded_shape[-2] // 32, bits.padded_shape[-1] // 64
    p = np.zeros(32 * (rows if side == "row" else columns), np.int32)
    p[: len(powers)] = powers
    if side == "row":
        lines, defines = np.broadcast_to(p[:, None], (len(p), 32)), {"WB_READ": 2}
    else:  # as kernels/shift.cpp says
        lines = p.reshape(columns, 2, 16).transpose(1, 0, 2).repeat(2, axis=2).reshape(2, -1).repeat(16, axis=0)
        defines = {"WB_READ": 3, "WB_COLUMNS": 1}
    lines = _host.send(lines, bits.device())
    out = empty((32 * rows, 64 * columns), ttnn.float32, bits.device())
    run("shift", defines, ([bits], [lines]), [out], (columns, rows), rows * columns, each=(2, 1, 2))
    lines.deallocate()
    return out


def widen(x):
    """An FP32 tensor as send() would make it from the same numbers in FP64"""
    rows, columns = (n // 32 for n in list(x.padded_shape)[-2:])
    out = empty((32 * rows, 64 * columns), ttnn.float32, x.device())
    defines = {"WB_READ": 5, "WB_TILES": 1}
    return run("convert", defines, ([x], []), [out], (columns, rows), rows * columns, each=(1, 0, 2))[0]


def narrow(bits, half=False):
    """A matrix from send() as an FP32 tensor, or with `half` as one with numbers that FP16 has"""
    rows, columns = bits.padded_shape[-2] // 32, bits.padded_shape[-1] // 64
    out = empty((32 * rows, 32 * columns), ttnn.float32, bits.device())
    defines = {"WB_READ": 5, "WB_NARROW": 1} | ({"WB_HALF": 1} if half else {})
    return run("convert", defines, ([bits], []), [out], (columns, rows), rows * columns, each=(2, 0, 1))[0]


def cut(bits, tops, side, shape, mode=FULL):
    """The slices of a matrix from send(), the left ("row") or the right ("column") one of a product"""
    device, left = bits.device(), side == "row"
    rows, columns = bits.padded_shape[-2] // 32, bits.padded_shape[-1] // 64
    (count, wide), total = mode.cut(side), mode.tiles(side)
    out = empty((32 * rows * total, 32 * columns), _grid.BFP8, device)
    defines = {"WB_READ": 2 if left else 3, "WB_BELOW": 1, "WB_SHIFT": SHIFT, "WB_SLICES": count, "WB_WIDE": wide}
    defines["WB_UNSHUFFLE" if left else "WB_TURN"] = 1
    scratch = [(2, ttnn.float32, 3), (5, ttnn.float32, 2)]
    if left:
        scratch += [(3, _grid.BFP8, 1), (4, _grid.BFP8, total)]
    run("cut", defines, ([bits], [tops]), [out], (columns, rows), rows * columns, each=(2, 1, total), scratch=scratch)
    return Slices(out, shape, mode, count, count, side)


def _bits(x, tops):
    """How many slices numbers x need; `tops`: the largest magnitudes of their rows or columns"""
    fraction, exponents = np.frexp(x)
    whole = np.ldexp(fraction, 53).astype(np.int64)
    # The place of the last bit of each number that is 1
    last = exponents - 54 + np.frexp((whole & -whole).astype(np.float64))[1]
    places = np.where(whole == 0, 0, np.frexp(tops)[1] - 5 - last)  # below the unit of the first slice (kernels/cut.cpp)
    return 1 + max(0, -(-int(places.max(initial=0)) // WIDTH))


def count(slices, least):
    """How many slices of a matrix are needed: the last ones are 0 for whole numbers and others with few bits. `least`: how
    many some of its numbers need; if these are not all, the card looks at all numbers."""
    rows, columns = slices.tensor.padded_shape[-2] // slices.mode.tiles(slices.side), slices.tensor.padded_shape[-1]
    used = slices.count
    while used > least:
        # Declared as BFP8, the bits of BFP8a are other numbers, but 0 is 0.
        last = ttnn.slice(slices.tensor, [(used - 1) * rows, 0], [used * rows, columns])
        if ttnn.typecast(ttnn.max(ttnn.abs(last)), ttnn.float32).to_numpy().any():
            break
        used -= 1
    return used


def _few(x):
    """How many slices some of the numbers in rows x of a matrix need"""
    return _bits(x[:, :64], np.abs(x).max(axis=1, keepdims=True))


def choose(modes, inner, left, right):
    """The modes for a product, from the one to begin with. `left`, `right`: some rows and columns, both as rows"""
    if modes[0] is FAST and any(_few(x) < FAST.order for x in (left, right)):
        modes = modes[1:]  # Slices that are 0 save more than FAST does.
    return guess(modes, inner, left, right)


def decide(a, b, d=None):
    """The modes for the product of two NumPy matrices; `d` from _host.look()"""
    return choose(MODES, a.shape[1], *sample(a, b, d))


def multiply(a, b, *, part=PART, **choice):
    """The product of two matrices from cut(), as three FP32 matrices to be added, and the smallest number of |A||B| for enough()"""
    mode = a.mode
    rows, inner = (d // 32 for d in list(a.tensor.padded_shape)[-2:])
    rows, columns = rows // mode.tiles("row"), b.tensor.padded_shape[-1] // 32
    # Parts of the same length, as far as that goes
    step = -(-inner // -(-32 * inner // part))
    total = least = None
    check = None if step < inner else mode.sizes()
    if not check:
        least = smallest(a, b, (rows, inner, columns))
    for start in range(0, inner, step):
        shape = rows, min(step, inner - start), columns
        # Slice `order - 1` of the left matrix is only there as a wide one.
        groups = plan(32 * shape[1], mode, (a.used + mode.wide, b.used))
        places = [-WIDTH * sum(pairs[0]) - 2 * SHIFT for pairs in groups]
        if mode.wide:
            last = mode.order - 1
            groups = [[(a.count + 1 + i, j) if i + j == last else (i, j) for i, j in pairs] for pairs in groups]
        sums = _grid.multiply(a.tensor, b.tensor, (), shape, groups, places, start=start, turned=True, check=check, **choice)
        if check:
            sums, least = sums
        if total is None:
            total = sums
        else:
            defines = {"WB_READ": 4, "WB_COUNT": 6, "WB_MERGE": 1, "WB_BELOW": 1}
            run("join", defines, ([total, sums], []), [total], (columns, rows), rows * columns, each=(6, 0, 3))
            sums.deallocate()
    return total, least


def join(sums):
    """The bits of the sum of the three FP32 matrices from multiply(), as FP64"""
    rows, columns = sums.padded_shape[-2] // 96, sums.padded_shape[-1] // 32
    bits = empty((32 * rows, 64 * columns), ttnn.float32, sums.device())
    defines = {"WB_READ": 4, "WB_COUNT": 3}
    run("join", defines, ([sums], []), [bits], (columns, rows), rows * columns, each=(3, 0, 2))
    return bits


def _even_out(x, side):
    """x with each row or column multiplied with a power of two that brings its largest magnitude to between 1/2 and 1; the
    powers to undo that with; and which rows (columns) have an infinite number or NaN: they become 0"""
    tops = np.abs(x).max(axis=1 if side == "row" else 0)
    wrong = ~np.isfinite(tops)
    powers = np.frexp(np.where(wrong, 1.0, tops))[1]
    if side == "row":
        out = np.ldexp(x, -powers[:, None])
        out[wrong] = 0
    else:
        out = np.ldexp(x, -powers)
        out[:, wrong] = 0
    return out, powers, wrong


def prepare(x, side, device, mode=FULL):
    """The slices of a NumPy matrix, the left ("row") or the right ("column") one of a product. If its rows (columns) are
    too large or too small for FP16, the matrix is evened out on the host first."""
    powers = wrong = None
    while True:
        bits = send(x, device)
        tops = largest(bits, side)
        known = on_host(tops, x.shape, side)
        if powers is not None or fits(known):
            break
        bits.deallocate()
        tops.deallocate()
        x, powers, wrong = _even_out(x, side)
    slices = cut(bits, tops, side, x.shape, mode)
    bits.deallocate()
    tops.deallocate()
    places = np.unravel_index(np.random.default_rng(0).integers(0, x.size, 4096), x.shape)
    sizes = known[places[0 if side == "row" else 1]]
    slices.used = count(slices, _bits(x[places], sizes))
    slices.powers, slices.wrong = powers, wrong
    return slices


def product(a, b):
    """The product of two matrices from prepare(), but for their powers, as receive() takes it, and what enough() needs"""
    sums, least = multiply(a, b)
    bits = join(sums)
    sums.deallocate()
    return bits, least


def undo(x, left, right, rows=slice(None), columns=slice(None)):
    """What prepare() did to the sizes, taken back in x, those rows and columns of a product"""
    if left.powers is None and right.powers is None:
        return x
    ups = 0 if left.powers is None else left.powers[rows, None]
    acrosses = 0 if right.powers is None else right.powers[columns]
    return np.ldexp(x, ups + acrosses)


class _Operand:
    """One of the matrices of a product on the card, and the sizes of its rows if it is the left one (`side` is "row"), or
    of its columns"""

    def __init__(self, bits, shape, side, own):
        self.bits, self.shape, self.side = bits, shape, side
        self.powers = self.wrong = self._known = self.tops = None
        self._own = own  # if the bits are not needed by anyone else
        self._measure()

    def _measure(self):
        if self.tops is not None:
            self.tops.deallocate()
        self.tops, self._known = largest(self.bits, self.side), None

    @property
    def known(self):
        if self._known is None:
            self._known = on_host(self.tops, self.shape, self.side)
        return self._known

    def inside(self):
        """The exponents of its columns if it is the left matrix, or of its rows"""
        side = "column" if self.side == "row" else "row"
        tops = largest(self.bits, side)
        found = _host.exponents(on_host(tops, self.shape, side))
        tops.deallocate()
        return found

    def scale(self, powers, side):
        bits = shift(self.bits, powers, side)
        self.release()
        self.bits, self._own = bits, True

    def even_out(self):
        """What _even_out() does on the host. The card takes numbers below 2^-1022 for 0, so rows (columns) in which these
        would count are `wrong` too."""
        wrong = ~((self.known == 0) | (self.known > 2.0**-950) & np.isfinite(self.known))
        powers = np.frexp(np.where(wrong, 1.0, self.known))[1]
        self.scale(np.where(wrong, -(2**12), -powers), self.side)
        self.powers = powers if self.powers is None else self.powers + powers
        self.wrong = wrong if self.wrong is None else self.wrong | wrong
        self._measure()

    def scale_inside(self, powers):
        self.scale(powers, "column" if self.side == "row" else "row")
        self._measure()
        if not fits(self.known):
            self.even_out()

    def release(self):
        if self._own:
            self.bits.deallocate()


def _some(x, y):
    """Some rows of the left matrix and columns of the right one, both as rows, and of these only a part. The card begins to
    send them; the result is a function that waits for them."""
    (m, k), n = x.shape, y.shape[1]
    rng = np.random.default_rng(0)
    tiles = [-(-size // 32) for size in (m, k, n)]
    long = min(tiles[1], 16)
    row, column, start = (int(rng.integers(0, size)) for size in (tiles[0], tiles[2], tiles[1] - long + 1))
    left = ttnn.slice(x.bits, [32 * row, 64 * start], [32 * row + 32, 64 * (start + long)])
    right = ttnn.slice(y.bits, [32 * start, 64 * column], [32 * (start + long), 64 * column + 64])
    left, right = (ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT).cpu(blocking=False) for t in (left, right))

    def wait():
        ttnn.synchronize_device(x.bits.device())
        inner = min(32 * long, k - 32 * start)
        a, b = (t.to_numpy().view(np.float64) for t in (left, right))
        a, b = a[: m - 32 * row : 2, :inner], b[:inner, : n - 32 * column : 2].T
        return [t[np.isfinite(t).all(axis=1)] for t in (a, b)]

    return wait


def _balance(x, y):
    """Does what _host.look() says, on the card. If that changed anything"""
    if not _host.uneven(x.inside(), y.inside()):
        return False
    x.even_out()
    y.even_out()
    left, right = x.inside(), y.inside()
    if not _host.uneven(left, right):
        return False
    d = _host.inside(left, right)
    x.scale_inside(d)
    y.scale_inside(-d)
    return True


def _attempt(x, y, few, mode):
    """The product in this mode, or None if it is not exact enough. `few`: from _few()"""
    left, right = (cut(s.bits, s.tops, s.side, s.shape, mode) for s in (x, y))
    for slices, bits in zip((left, right), few):
        slices.used = count(slices, bits)
    bits, least = product(left, right)
    left.deallocate()
    right.deallocate()
    if enough(least, mode, x.shape[1]):
        return bits
    bits.deallocate()
    return None


def _put_back(bits, rows, columns):
    """The product with its rows and columns times 2 to these powers, or None for one of them"""
    both = [(p, side) for p, side in ((rows, "row"), (columns, "column")) if p is not None and p.any()]
    # Large powers that cancel each other must not lead out of FP64 between the steps.
    halves = 2 if any(np.abs(p).max() > 900 for p, _ in both) else 1
    for half in range(halves):
        for p, side in both:
            moved = shift(bits, p // halves if half == 0 else p - p // 2, side)
            bits.deallocate()
            bits = moved
    return bits


def needed(m, k, n):
    """Bytes on_card() may need besides the two matrices"""
    a, b, c = (-(-x // 32) * -(-y // 32) for x, y in ((m, k), (k, n), (m, n)))
    return (a + b) * (8192 + 1088 * MOST.tiles("row")) + c * (RESULT + 8192)


def on_card(a, b, shape, modes=MODES, own=False):
    """The product of two matrices from send() with `shape` rows, inner size and columns, in the same form; then which of
    its rows and which of its columns are 0 instead of what _host.mend() has to find, or None.
    `own`: if a and b are not needed any more. Raises Unsuitable."""
    m, k, n = shape
    x, y = _Operand(a, (m, k), "row", own), _Operand(b, (k, n), "column", own)
    try:
        some = _some(x, y)
        fine = [fits(s.known) for s in (x, y)]
        for s, right in zip((x, y), fine):
            if not right:
                s.even_out()
        if not all(fine):
            some = _some(x, y)
        some = some()
        left_to_try, looked = choose(modes, k, *some), False
        while True:
            # Sizes that differ much inside the product are the usual reason if a mode is not enough.
            if not looked and left_to_try[0] is modes[-1]:
                looked = True
                if _balance(x, y):
                    some = _some(x, y)()
                    left_to_try = choose(modes, k, *some)
            bits = _attempt(x, y, [_few(rows) for rows in some], left_to_try[0])
            if bits is not None:
                break
            left_to_try = left_to_try[1:]
            if not looked:
                looked = True
                if _balance(x, y):
                    some = _some(x, y)()
                    left_to_try = choose(modes, k, *some)
            if not left_to_try:
                raise Unsuitable
    finally:
        for s in (x, y):
            s.release()
            s.tops.deallocate()
    return _put_back(bits, x.powers, y.powers), x.wrong, y.wrong
