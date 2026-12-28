# SPDX-License-Identifier: Apache-2.0
"""Calling the functions of tt_winblas.dll from Python"""

import ctypes

import numpy as np

from . import _dlls

TYPES = {"s": np.float32, "d": np.float64, "c": np.complex64, "z": np.complex128}


_dll = _dlls.load()


def _argument(x):
    if isinstance(x, np.ndarray):
        return ctypes.c_void_p(x.ctypes.data)
    if isinstance(x, bytes):
        return ctypes.c_char_p(x)
    return ctypes.byref(ctypes.c_int(x))


def call(name, *arguments):
    """A function by its Fortran name. Letters are bytes, whole numbers int, and all others NumPy arrays, which it may write to"""
    getattr(_dll, name + "_")(*map(_argument, arguments))


def scalar(x, t):
    return np.array(x, TYPES[t])


def lead(x):
    """From one column of an array to the next, in numbers"""
    return max(1, x.shape[0], x.strides[1] // x.itemsize if x.ndim > 1 and x.shape[1] > 1 else 1)


def by_columns(x, t, overwrite=False):
    """x as an array that LAPACK may write to: x itself only with `overwrite`, and if it is stored by columns"""
    if overwrite and isinstance(x, np.ndarray) and x.dtype == TYPES[t] and x.flags.f_contiguous and x.flags.writeable:
        return x
    return np.array(x, TYPES[t], order="F")


def is_large(*shapes):
    """If these are matrices so large that the library may use the card. SciPy's own functions take care of all others."""
    return all(len(s) == 2 and min(s) > 0 for s in shapes) and max(max(s) for s in shapes) > 128


def use_device(index):
    """Which card to use, 0 for the first one"""
    _dll.tt_winblas_use_device(ctypes.c_int(index))


def close():
    """Closes the card, so that other programs can use it. The next large calculation opens it again."""
    _dll.tt_winblas_close()
