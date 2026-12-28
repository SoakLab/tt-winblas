# SPDX-License-Identifier: Apache-2.0
"""FP16 matrix products with slices, as FP32 ones are made (_single.py). Their numbers have 11 bits, so 3 slices and 6
products are enough where FP32 needs 4 and 10: what is left out is small next to the rounding of the result to FP16. For
all numbers, infinite ones and NaN too."""

import numpy as np

from . import _single
from ._modes import Mode, guess, sample

# The limit is an estimate, as for _single.MODE, and the error stays below a third of it.
_LIMIT = 1e-4
MODE = Mode(3, 4, _LIMIT, double=False)
MODES = MODE, Mode(4, 5, _LIMIT, double=False), Mode(7, 8, _LIMIT), Mode(12, 13, _LIMIT)

# For _split.py
DTYPE = np.float16
WORDS = _single.WORDS
RESULT = _single.RESULT


def decide(a, b, d=None):
    return guess(MODES, a.shape[1], *sample(a, b, d))


def needed(m, k, n):
    return _single.needed(m, k, n, MODE)


def on_card(a, b, shape, own=False):
    """As _single.on_card()"""
    return _single.on_card(a, b, shape, own, MODES, half=True)
