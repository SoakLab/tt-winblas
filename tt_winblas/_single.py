# SPDX-License-Identifier: Apache-2.0
"""FP32 matrix products as exact as a processor's from a multiplier of 7 by 5 bits: both matrices are cut into slices of
6 bits, and the products of the slices that matter are added up in FP32.

After K. Ozaki, T. Ogita, S. Oishi, S. M. Rump, "Error-free transformations of matrix multiplication by using fast
routines of matrix multiplication and its applications", Numerical Algorithms 59 (2012), 95-118.
"""

import dataclasses

import numpy as np

import ttnn

from . import _double, _grid, _host
from ._card import empty, run
from ._modes import Mode, enough, guess, sample, smallest

# 10 products. If these are not enough, _double takes over, with 28 or 78: numbers of this kernel have room for 4 slices.
# The limit is an estimate for units that a whole row shares. Here 16 numbers do, and the error stays below a third of it.
MODE = Mode(4, 5, 1.5e-6, double=False)
MODES = MODE, Mode(7, 8, 3e-7), Mode(12, 13, 3e-7)

# For _split.py
DTYPE = np.float32
WORDS = 1  # of 32 bits in a number
RESULT = 2 * 4096  # bytes that 32 by 32 numbers of a product take at most: in tiles and in lines


def plan(order=MODE.order):
    """The pairs of slices to multiply, those with the smallest products first"""
    pairs = ((i, j) for i in range(order) for j in range(order))
    return sorted((p for p in pairs if sum(p) < order), key=sum, reverse=True)


@dataclasses.dataclass
class Slices:
    """A matrix as cut() makes it"""

    tensor: ttnn.Tensor  # its slices, one below the other, and then the sizes of its numbers
    powers: ttnn.Tensor  # what the rows (or columns) of a product with it have to be multiplied with
    mode: Mode = MODE
    turned: bool = False  # if columns are rows in its tiles

    def deallocate(self):
        self.tensor.deallocate()
        self.powers.deallocate()


def cut(x, side, mode=MODE):
    """The slices of an FP32 tensor on the card, the left ("row") or the right ("column") matrix of a product"""
    device, left = x.device(), side == "row"
    rows, columns = x.padded_shape[-2] // 32, x.padded_shape[-1] // 32
    right = {} if left else {"WB_RIGHT": 1}
    lines, length = (rows, columns) if left else (columns, rows)
    up, down = (empty((32 * rows, 32) if left else (32, 32 * columns), ttnn.float32, device) for _ in range(2))
    defines = {"WB_READ": 0 if left else 1, "WB_TILES": 1, **right}
    run("scales", defines, ([x], []), [up, down], (columns, rows), lines, each=(1, 0, 2), length=length)
    count = mode.tiles(side)
    out = empty((32 * rows * count, 32 * columns), _grid.BFP8, device)
    defines = {"WB_READ": 2 if left else 3, "WB_TILES": 1, "WB_SLICES": mode.order, "WB_BELOW": 1, **right}
    run("slices", defines, ([x], [up]), [out], (columns, rows), rows * columns, each=(1, 1, count))
    up.deallocate()
    return Slices(out, down, mode)


def multiply(a, b, **sizes):
    """The FP32 product of two matrices from cut()"""
    rows, inner = (d // 32 for d in list(a.tensor.padded_shape)[-2:])
    shape = rows // a.mode.tiles("row"), inner, b.tensor.padded_shape[-1] // 32
    return _grid.multiply(a.tensor, b.tensor, (a.powers, b.powers), shape, [plan(a.mode.order)], **sizes)


def send(x, device):
    return _host.send(_host.padded(x, np.float32), device)


def room(shape, device):
    """Memory for receive()"""
    return _host.Room([-(-n // 32) * 32 for n in shape], device)


def receive(t, shape, to=None):
    return (to or room(shape, t.device())).fetch(t)[: shape[0], : shape[1]]


def decide(a, b, d=None):
    """The modes for the product of two NumPy matrices, from the one to begin with; `d` from _host.look()"""
    return guess(MODES, a.shape[1], *sample(a, b, d))


def prepare(x, side, device, mode=MODE):
    """The slices of a NumPy matrix, the left ("row") or the right ("column") one of a product"""
    t = send(x, device)
    slices = cut(t, side, mode)
    t.deallocate()
    return slices


def product(a, b):
    """The product of two matrices from prepare(), as receive() takes it"""
    return multiply(a, b)


def undo(x, left, right, rows=slice(None), columns=slice(None)):
    """x: the card has put everything back"""
    return x


def needed(m, k, n, mode=MODE):
    """Bytes on_card() may need besides the two matrices, if `mode` is enough"""
    a, b, c = (-(-x // 32) * -(-y // 32) for x, y in ((m, k), (k, n), (m, n)))
    return (a + b) * 1088 * mode.tiles("row") + c * RESULT


def on_card(a, b, shape, own=False, modes=MODES, half=False):
    """The product of two FP32 tensors with `shape` rows, inner size and columns; then which of its rows and which of its
    columns are 0 instead of what _host.mend() has to find, or None. `own`: if a and b are not needed any more. `half`: if
    the result is to be rounded to FP16. Raises Unsuitable."""
    inner, mode = shape[1], modes[0]
    while mode:
        x, y = cut(a, "row", mode), cut(b, "column", mode)
        least = smallest(x, y)
        numbers = multiply(x, y, half=half)
        x.deallocate()
        y.deallocate()
        # An infinite number or NaN has size 0, and so this is not enough for it either.
        if enough(least, mode, inner):
            if own:
                a.deallocate()
                b.deallocate()
            return numbers, None, None
        numbers.deallocate()
        better = modes[modes.index(mode) + 1 :]
        mode = next((m for m in better if not m.double and enough(least, m, inner)), None)
    if _double.needed(*shape) + 8192 * (a.volume() + b.volume()) // 1024 > _host.free_memory(a.device()):
        raise MemoryError("the card has too little memory left")
    a, b, c, d = _double.widen(a), _double.widen(b), a, b
    if own:
        c.deallocate()
        d.deallocate()
    bits, rows, columns = _double.on_card(a, b, shape, tuple(m for m in modes if m.double), own=True)
    numbers = _double.narrow(bits, half)
    bits.deallocate()
    return numbers, rows, columns
