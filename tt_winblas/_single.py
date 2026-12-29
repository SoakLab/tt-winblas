# SPDX-License-Identifier: Apache-2.0
"""FP32 matrix products as exact as a processor's from a multiplier of 7 by 5 bits: both matrices are cut into slices of
6 bits, and the products of the slices that matter are added up in FP32.

After K. Ozaki, T. Ogita, S. Oishi, S. M. Rump, "Error-free transformations of matrix multiplication by using fast
routines of matrix multiplication and its applications", Numerical Algorithms 59 (2012), 95-118.
"""

import dataclasses

import numpy as np

import ttnn

from . import _cuts, _double, _grid, _host
from ._modes import Mode, enough, guess, sample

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


def cut(*matrices, mode=MODE):
    """The slices of FP32 tensors on the card: each of `matrices` is a tensor and "row", if it is the left matrix of a product, or
    "column". The two matrices of a product are cut at the same time."""
    return [Slices(*parts, mode) for parts in _cuts.cut(matrices, mode.order)]


def multiply(a, b, *, check=True, **more):
    """The FP32 product of two matrices from cut(), and with `check` the smallest number of |A||B| for enough()"""
    rows, inner = (d // 32 for d in list(a.tensor.padded_shape)[-2:])
    shape = rows // a.mode.tiles("row"), inner, b.tensor.padded_shape[-1] // 32
    check = a.mode.sizes() if check else None
    return _grid.multiply(a.tensor, b.tensor, (a.powers, b.powers), shape, [plan(a.mode.order)], check=check, **more)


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
    (slices,) = cut((t, side), mode=mode)
    t.deallocate()
    return slices


def product(a, b):
    """The product of two matrices from prepare(), as receive() takes it, and what enough() needs"""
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
        x, y = cut((a, "row"), (b, "column"), mode=mode)
        numbers, least = multiply(x, y, half=half)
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
