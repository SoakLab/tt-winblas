# SPDX-License-Identifier: Apache-2.0
"""BLAS and LAPACK on a Tenstorrent Blackhole card, for Windows.

tt_winblas.blas and tt_winblas.lapack have the functions of BLAS and LAPACK for NumPy arrays, as SciPy has them. matmul,
Matrix and to_device are for matrix products in FP16, FP32 and FP64 with matrices that can stay on the card. These three need
TT-NN for Windows, the package ttnn. patch_numpy gives the card to NumPy and SciPy themselves."""

__all__ = ["Matrix", "matmul", "patch_numpy", "to_device"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name == "patch_numpy":
        from ._patch import patch_numpy

        return patch_numpy
    from . import _products

    return getattr(_products, name)
