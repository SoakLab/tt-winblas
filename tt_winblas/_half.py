# SPDX-License-Identifier: Apache-2.0
"""FP16 matrix products. The multiplier can take these numbers whole, but for the last of their 11 bits in the right matrix
(kernels/direct.cpp). So nothing is cut into slices: the matrices are multiplied as they are, and those last bits, as a
matrix of their own, right after them. The error is mostly one to two times that of rounding the exact product to
FP16, and up to three times in small matrices with numbers of very different sizes. _half_exact.py stays next to it.

On the card the matrices are FP32 tensors with numbers that FP16 has too; only on the way there and back do they take two
bytes each."""

import dataclasses

import numpy as np

import ttnn

from . import _grid, _half_exact, _host
from ._card import empty, run


@dataclasses.dataclass(frozen=True)
class Direct:
    """In the place of a Mode (_modes.py)"""

    def bytes(self, side):
        return 4096 if side == "row" else 4096 + 2048


DIRECT = Direct()

# For _split.py
DTYPE = np.float16
WORDS = 1
RESULT = 2 * 4096


def _change(x, dtype, how):
    out = empty(list(x.padded_shape)[-2:], dtype, x.device())
    rows, columns = (n // 32 for n in list(out.padded_shape)[-2:])
    defines = {"WB_READ": 5, "WB_TILES": 1, "WB_HALF": how}
    return run("half", defines, ([x], []), [out], (columns, rows), rows * columns)[0]


def rounded(x):
    """An FP32 tensor with its numbers rounded to ones that FP16 has"""
    return _change(x, ttnn.float32, 3)


def send(x, device):
    bits = _host.padded(x, np.float16).view(np.uint16)
    lines = ttnn.Tensor(bits, ttnn.uint16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT)
    return _change(ttnn.to_layout(lines, ttnn.TILE_LAYOUT), ttnn.float32, 1)


def room(shape, device):
    """Memory for receive()"""
    return _host.Room([-(-n // 32) * 32 for n in shape], device, np.float16)


def receive(t, shape, to=None):
    return (to or room(shape, t.device())).fetch(_change(t, ttnn.uint16, 2))[: shape[0], : shape[1]]


def finite(t):
    """If a tensor has neither infinite numbers nor NaN"""
    return bool(np.isfinite([f(t).cpu().to_numpy().reshape(-1)[0] for f in (ttnn.max, ttnn.min)]).all())


@dataclasses.dataclass
class Whole:
    """A matrix as prepare() makes it"""

    tensor: ttnn.Tensor
    last: ttnn.Tensor | None = None  # of the right matrix: the last bits of its numbers

    def deallocate(self):
        self.tensor.deallocate()
        if self.last is not None:
            self.last.deallocate()


def _right(t):
    return Whole(t, _change(t, ttnn.bfloat16, 4))


def _multiply(a, b):
    shape = a.tensor.padded_shape[-2] // 32, a.tensor.padded_shape[-1] // 32, b.tensor.padded_shape[-1] // 32
    return _grid.multiply(a.tensor, b.tensor, (), shape, [[(0, 0)]], last=b.last)


def decide(a, b, d=None):
    return (DIRECT,)


def prepare(x, side, device, mode=DIRECT):
    t = send(x, device)
    return Whole(t) if side == "row" else _right(t)


def product(a, b):
    """The product of two matrices from prepare(), as _split.py fetches it; it needs no check"""
    t = _multiply(a, b)
    bits = _change(t, ttnn.uint16, 2)
    t.deallocate()
    return bits, None


def undo(x, left, right, rows=slice(None), columns=slice(None)):
    return x


def needed(m, k, n):
    """Bytes on_card() needs besides the two matrices"""
    return 2048 * -(-k // 32) * -(-n // 32) + RESULT * -(-m // 32) * -(-n // 32)


def on_card(a, b, shape, own=False):
    """The product of two tensors with finite numbers, `shape` rows, inner size and columns; then what _single.on_card()
    returns. `own`: if a and b are not needed any more"""
    right = _right(b)
    out = _multiply(Whole(a), right)
    right.last.deallocate()
    if own:
        a.deallocate()
        b.deallocate()
    return out, None, None
