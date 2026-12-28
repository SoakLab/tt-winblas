# SPDX-License-Identifier: Apache-2.0
"""How many slices a product needs. What the card leaves out is small next to the largest number of a row of A times the
largest one of a column of B. If the numbers of a row differ much in size, a number of the product can be small next to
that as well, and more slices are needed. |A||B| shows it: a guess comes from a few rows and columns, and when the slices
are there, the card multiplies the sizes of all numbers, to a few bits, and looks for the smallest result."""

import dataclasses

import numpy as np

import ttnn

from . import _grid

WIDTH = 6  # bits of a slice


@dataclasses.dataclass(frozen=True)
class Mode:
    """Slice i times slice j is about 2^(-6 (i + j)) of the largest products: only i + j < order is multiplied"""

    order: int
    dropped: float  # what is left out is as large as that many products of slices with i + j = order
    limit: float  # the largest error, relative to |A||B|, for which this mode is used
    wide: bool = False  # if the last slice of the left matrix in each sum has 2 bits more
    double: bool = True  # if _double multiplies, and not _single

    def cut(self, side):
        """How many slices and how many wide ones"""
        return (self.order - 1, self.order) if self.wide and side == "row" else (self.order, 0)

    def tiles(self, side):
        """How many tiles the slices of 32 by 32 numbers are, with the one for their sizes"""
        return 1 + sum(self.cut(side))

    def bytes(self, side):
        """What 32 by 32 numbers take on the card"""
        return 1088 * self.tiles(side)

    def least(self, inner):
        """An error of the result is about `limit` where |A||B| is that small. |A||B| is in units of the powers of two of
        the largest magnitudes of the row in A and the column in B.

        Slices of ordinary numbers are spread evenly from -32 to 32 units of 1/16: 18.5 on average (the root of the mean
        square). `inner` of their products add up like steps in random directions, and 5 times the average step is not
        passed by one in a million numbers."""
        return 5 * 18.5**2 / 2**8 * (self.dropped * inner) ** 0.5 * 2.0 ** (-WIDTH * self.order) / self.limit


class Again(Exception):
    """The product has to be made again, in the first of `modes`"""

    def __init__(self, modes):
        super().__init__(modes)
        self.modes = modes


class Unsuitable(Exception):
    """Not even the last mode is exact enough: the numbers differ too much in size, or the zeros make a pattern, so that a
    number of |A||B| is 0 or nearly. The PC has to do the work."""


def sample(a, b, d=None):
    """16 rows of a and 16 columns of b, as rows of FP64, without those with infinite numbers and NaN; of long ones only
    a part"""
    rng = np.random.default_rng(0)
    inside = np.sort(rng.choice(a.shape[1], min(a.shape[1], 2048), replace=False))
    left = a[np.sort(rng.integers(0, a.shape[0], 16))[:, None], inside]
    right = b[inside[:, None], np.sort(rng.integers(0, b.shape[1], 16))].T
    left, right = left.astype(np.float64), right.astype(np.float64)
    if d is not None:
        left, right = np.ldexp(left, d[inside]), np.ldexp(right, -d[inside])
    return left[np.isfinite(left).all(axis=1)], right[np.isfinite(right).all(axis=1)]


def guess(modes, inner, left, right):
    """The modes from the first one on that is enough for rows and columns from sample()"""
    left, right = (x[x.any(axis=1)] for x in (left, right))
    left, right = (np.abs(np.ldexp(x, 1 - np.frexp(np.abs(x).max(axis=1, keepdims=True))[1])) for x in (left, right))
    least = (left @ right.T).min(initial=np.inf) * inner / left.shape[1]
    first = next((i for i, mode in enumerate(modes[:-1]) if least > 2 * mode.least(inner)), len(modes) - 1)
    return modes[first:]


def smallest(a, b):
    """The smallest number of |A||B|, for enough(), from two matrices from cut(); still on the card"""
    rows, inner = (d // 32 for d in list(a.tensor.padded_shape)[-2:])
    shape = rows // a.mode.tiles("row"), inner, b.tensor.padded_shape[-1] // 32
    pair = a.mode.cut("row")[0], b.mode.cut("column")[0]
    sizes = _grid.multiply(a.tensor, b.tensor, (), shape, [[pair]], turned=b.turned)
    least = ttnn.min(sizes)
    sizes.deallocate()
    return least


def enough(least, mode, inner):
    """If the mode was right, with what smallest() found"""
    return float(least.cpu().to_numpy().reshape(-1)[0]) >= mode.least(inner)
