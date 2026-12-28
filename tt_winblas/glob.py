# SPDX-License-Identifier: Apache-2.0
"""python -m tt_winblas.glob patch_numpy      NumPy and SciPy use the card in all programs of this Python or this environment
python -m tt_winblas.glob unpatch_numpy    they no longer do"""

import pathlib
import sys
import sysconfig

from . import _dlls


def _files():
    """What Python reads whenever it starts: up to version 3.14 only the first, later versions prefer the second (PEP 829)"""
    folder = pathlib.Path(sysconfig.get_path("purelib"))
    return {
        folder / "tt_winblas_patch.pth": "import tt_winblas._patch; tt_winblas._patch.patch_numpy()\n",
        folder / "tt_winblas_patch.start": "tt_winblas._patch:patch_numpy\n",
    }


def patch_numpy():
    _dlls.folder()  # an error if there is no library
    for path, text in _files().items():
        path.write_text(text, "utf-8")


def unpatch_numpy():
    for path in _files():
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["patch_numpy"]:
        patch_numpy()
        print(f"NumPy and SciPy in {sys.prefix} now use the card for large matrices.")
    elif sys.argv[1:] == ["unpatch_numpy"]:
        unpatch_numpy()
        print(f"NumPy and SciPy in {sys.prefix} are as they were before.")
    else:
        sys.exit(__doc__)
