# SPDX-License-Identifier: Apache-2.0
"""Matrix products of NumPy arrays and of matrices on the card"""

import numpy as np

from . import _matrix, _split
from ._matrix import Matrix, to_device

__all__ = ["Matrix", "matmul", "to_device"]


def matmul(a, b, *, device=None, out=None, exact=False):
    """a @ b, in the type NumPy would give it: FP16, FP32 or FP64.

    Two matrices from to_device(): the product is computed on their card and stays there, as another Matrix.

    Two NumPy arrays: they go to `device`, and the result comes back. `out`: an array for it, of its shape and type. The
    arrays may be larger than the memory of the card, and as numpy.memmap, with one for `out`, larger than the memory of
    the computer.

    `exact` is for FP16: the error is then that of a processor, instead of up to three times as large, but it takes more
    than twice the time."""
    on_card = isinstance(a, Matrix), isinstance(b, Matrix)
    if all(on_card):
        if device is not None or out is not None:
            raise TypeError("the product of two matrices on a card stays there: it takes no device and no out")
        return _matrix.matmul(a, b, exact)
    if any(on_card):
        raise TypeError("both matrices have to be on the card, or both NumPy arrays")
    if device is None:
        raise TypeError("the product of NumPy arrays needs a device")
    a, b = np.asarray(a), np.asarray(b)
    kind = np.result_type(a, b)
    if kind not in _matrix.KINDS:
        raise TypeError(f"matmul takes FP16, FP32 and FP64 matrices, not {kind}")
    if out is not None:
        wanted = a.shape[:1] + b.shape[1:], kind
        if (out.shape, out.dtype) != wanted:
            raise ValueError(f"out has to be an array of shape {wanted[0]} and type {wanted[1]}")
    return _split.matmul(_matrix.KINDS[kind], a, b, device=device, out=out, exact=exact)
