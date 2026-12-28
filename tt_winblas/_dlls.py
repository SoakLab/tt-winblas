# SPDX-License-Identifier: Apache-2.0
"""Where tt_winblas.dll is. This file does not import NumPy, because it may run before NumPy is there."""

import ctypes
import functools
import importlib.util
import os
import pathlib


def _places():
    here = pathlib.Path(__file__).resolve().parent
    yield here / "bin"  # of the package
    if root := os.environ.get("TT_WINBLAS_ROOT"):
        yield pathlib.Path(root) / "bin"
    yield here.parent / "build"  # of the source tree


def folder():
    for place in _places():
        if (place / "tt_winblas.dll").is_file():
            return place
    raise ImportError("There is no tt_winblas.dll. Set TT_WINBLAS_ROOT to the folder where tt-winblas for Windows is.")


@functools.cache
def load():
    # The library needs the files of TT-Metalium. Without those of an installation of its own it takes the ones in ttnn.
    ttnn = importlib.util.find_spec("ttnn")
    if ttnn and ttnn.origin:
        os.environ.setdefault("TT_METAL_RUNTIME_ROOT", str(pathlib.Path(ttnn.origin).parent))
    # Windows looks for the second DLL only when a function of it is needed, and then no longer in this folder.
    ctypes.CDLL(str(folder() / "tt_winblas_host.dll"))
    return ctypes.CDLL(str(folder() / "tt_winblas.dll"))
