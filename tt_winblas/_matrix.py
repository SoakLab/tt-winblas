# SPDX-License-Identifier: Apache-2.0
"""Matrices that stay on the card between products"""

import numpy as np

import ttnn

from . import _double, _half, _half_exact, _host, _single
from ._modes import Unsuitable

KINDS = {np.dtype(kind.DTYPE): kind for kind in (_double, _single, _half)}


def _change(tensor, old, new):
    """The tensor of a matrix of type `old` as one of type `new`; the same one if there is nothing to do"""
    if old == new or (old, new) == (np.float16, np.float32):
        return tensor
    if new == np.float64:
        return _double.widen(tensor)
    return _double.narrow(tensor, new == np.float16) if old == np.float64 else _half.rounded(tensor)


class Matrix:
    """An FP16, FP32 or FP64 matrix in the memory of a card, from to_device() or a product. `x @ y` is matmul(x, y)."""

    def __init__(self, tensor, shape, dtype, finite=None):
        # FP32: an ordinary tensor of ttnn, with zeros up to whole tiles. FP16: the same, with numbers that FP16 has.
        # FP64: the words of the numbers (_double.send)
        self.tensor = tensor
        self._finite = finite  # for FP16: if all numbers are, or None if that isn't known
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)

    @property
    def device(self):
        return self.tensor.device()

    @property
    def finite(self):
        if self._finite is None:
            self._finite = _half.finite(self.tensor)
        return self._finite

    def numpy(self):
        """The matrix as a NumPy array"""
        return KINDS[self.dtype].receive(self.tensor, self.shape)

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("a matrix on a card can't become an array without a copy")
        out = self.numpy()
        return out if dtype is None else out.astype(dtype, copy=False)

    def astype(self, dtype):
        """The matrix in FP16, FP32 or FP64, a new one unless it already is"""
        dtype = np.dtype(dtype)
        if dtype == self.dtype:
            return self
        if dtype not in KINDS:
            raise TypeError(f"matrices on the card are FP16, FP32 or FP64, not {dtype}")
        tensor = _change(self.tensor, self.dtype, dtype)
        return Matrix(ttnn.clone(tensor) if tensor is self.tensor else tensor, self.shape, dtype)

    def __matmul__(self, other):
        return matmul(self, other) if isinstance(other, Matrix) else NotImplemented

    def deallocate(self):
        """Gives the memory back now. Otherwise that happens when nothing refers to the matrix any more."""
        self.tensor.deallocate()

    def __repr__(self):
        return f"Matrix(shape={self.shape}, dtype={self.dtype})"


def to_device(x, device):
    """A NumPy matrix, or what NumPy can make one of, on the card, in the same type: FP16, FP32 or FP64"""
    x = np.asarray(x)
    if x.dtype not in KINDS:
        raise TypeError(f"to_device takes FP16, FP32 and FP64 matrices, not {x.dtype}")
    if x.ndim != 2 or 0 in x.shape:
        raise ValueError(f"to_device takes matrices with at least one number, not an array of shape {x.shape}")
    finite = _host.finite(x) if x.dtype == np.float16 else None
    tensor = KINDS[x.dtype].send(x, device)
    return Matrix(tensor, x.shape, x.dtype, finite and finite())


def matmul(a, b, exact=False):
    """The product of two matrices on the same card, which stays there"""
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"cannot multiply matrices of shapes {a.shape} and {b.shape}")
    dtype = np.result_type(a.dtype, b.dtype)
    kind, shape = KINDS[dtype], (*a.shape, b.shape[1])
    if kind is _half and (exact or not (a.finite and b.finite)):
        kind = _half_exact
    x, y = (Matrix(_change(m.tensor, m.dtype, dtype), m.shape, dtype) for m in (a, b))
    if (most := kind.needed(*shape)) > (free := _host.free_memory(x.device)):
        raise MemoryError(
            f"this product may need {most / 2**30:.1f} GiB of the card's memory besides the two matrices, and "
            f"{free / 2**30:.1f} GiB are free. matmul() of NumPy arrays divides matrices that are too large."
        )
    try:
        tensor, rows, columns = kind.on_card(x.tensor, y.tensor, shape)
    except Unsuitable:
        return to_device(_host.product(x.numpy(), y.numpy()), x.device)
    out = Matrix(tensor, (shape[0], shape[2]), dtype)
    if any(wrong is not None and wrong.any() for wrong in (rows, columns)):
        right = _host.mend(out.numpy(), x.numpy(), y.numpy(), rows, columns)
        out.deallocate()
        out = to_device(right, x.device)
    return out
