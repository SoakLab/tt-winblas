# SPDX-License-Identifier: Apache-2.0
"""python -m tt_winblas program.py [arguments]    or    python -m tt_winblas -m module [arguments]

Runs a program so that its NumPy and SciPy use the card for large matrices. The program needs no change. To have this in all
programs: python -m tt_winblas.glob patch_numpy"""

import os
import runpy
import sys

from ._patch import patch_numpy

if __name__ == "__main__":
    arguments = sys.argv[1:]
    module = arguments[:1] == ["-m"]
    if not arguments[module:] or arguments[0] in ("-h", "--help"):
        sys.exit(__doc__)
    patch_numpy()
    sys.argv = arguments[module:]
    if module:
        runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
    else:
        sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0]))
        runpy.run_path(sys.argv[0], run_name="__main__")
