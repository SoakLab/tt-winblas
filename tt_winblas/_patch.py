# SPDX-License-Identifier: Apache-2.0
"""Programs that use NumPy and SciPy get the card without a change.

NumPy and SciPy take their BLAS and LAPACK from DLLs with names that they know. If a program has already loaded a DLL with such a
name, Windows takes this one and does not look for another. So just before NumPy or SciPy is imported, DLLs of ours with the same
names are loaded. They have no code: they point to tt_winblas.dll for the functions that use the card, and for all others to the
library that NumPy or SciPy came with. No file of NumPy or SciPy is changed.

https://learn.microsoft.com/windows/win32/dlls/dynamic-link-library-search-order"""

import ctypes
import hashlib
import importlib.util
import os
import pathlib
import shutil
import struct
import sys
import warnings

from . import _dlls

_loaded = []


class _File:
    """The tables of a DLL in which the names of functions are"""

    def __init__(self, path):
        self.data = path.read_bytes()
        pe = self.numbers("<I", 60)[0]
        count, optional = self.numbers("<H", pe + 6)[0], self.numbers("<H", pe + 20)[0]
        self.sections = [self.numbers("<4I", pe + 32 + optional + 40 * i) for i in range(count)]
        self.tables = [self.numbers("<I", pe + 136 + 8 * i)[0] for i in range(2)]

    def numbers(self, kind, place):
        return struct.unpack_from(kind, self.data, place)

    def at(self, address):
        return next(address - v + raw for size, v, length, raw in self.sections if v <= address < v + max(size, length))

    def text(self, address):
        start = self.at(address)
        return self.data[start : self.data.index(b"\0", start)].decode("latin-1")

    def exports(self):
        table = self.at(self.tables[0])
        names = self.at(self.numbers("<I", table + 32)[0])
        return {self.text(self.numbers("<I", names + 4 * i)[0]) for i in range(self.numbers("<I", table + 24)[0])}

    def imports(self, dll):
        """The functions that this file takes from `dll`"""
        out, entry = set(), self.at(self.tables[1]) if self.tables[1] else None
        while entry:
            names, _, _, name, addresses = self.numbers("<5I", entry)
            if not name:
                break
            if self.text(name).lower() == dll.lower():
                place = self.at(names or addresses)
                while value := self.numbers("<Q", place)[0]:
                    if not value >> 63:  # otherwise it is a number and not a name
                        out.add(self.text(value + 2))
                    place += 8
            entry += 20
        return out


def _stand_ins(kind):
    folder = _dlls.folder()
    for place in (folder / "stand-ins" / kind, folder.parent / "stand-ins" / kind):
        if place.is_dir():
            return place
    raise ImportError(f"There is no folder stand-ins\\{kind} beside {folder}")


def _copy(source, target):
    part = target.with_name(f"{target.name}.{os.getpid()}")
    shutil.copyfile(source, part)
    try:
        part.replace(target)
    except PermissionError:  # another program was faster, and uses the file already
        part.unlink()


def _from_pip(name, package, theirs):
    """The DLLs to load for a NumPy or SciPy from pip. `theirs`: the OpenBLAS that came with it, whose name has a part that is
    different in each version. So ours gets its name only here, in a folder for copies."""
    ours = _stand_ins("pip") / f"{name}.dll"
    key = hashlib.sha256(ours.read_bytes() + theirs.name.encode()).hexdigest()[:16]
    folder = pathlib.Path(os.environ.get("LOCALAPPDATA") or pathlib.Path.home()) / "tt_winblas" / "python" / key
    others, stand_in = folder / f"tt_winblas_{name}.dll", folder / theirs.name
    if not stand_in.exists():
        needed = set().union(*(_File(p).imports(theirs.name) for p in package.rglob("*.pyd")))
        if missing := needed - _File(ours).exports():
            raise ImportError(f"this version of {name} needs functions that tt-winblas does not know: {', '.join(sorted(missing)[:5])}")
        folder.mkdir(parents=True, exist_ok=True)
        _copy(theirs, others)
        _copy(ours, stand_in)
    return [others, stand_in]


def _dlls_for(name):
    package = pathlib.Path(importlib.util.find_spec(name).origin).parent
    if theirs := sorted((package.parent / f"{name}.libs").glob("libscipy_openblas*.dll")):
        return _from_pip(name, package, theirs[0])
    if (pathlib.Path(sys.prefix) / "Library/bin/libcblas.dll").is_file():  # conda-forge, the same names in all versions
        return sorted(_stand_ins("conda").glob("*.dll"))
    raise ImportError(f"this {name} is neither from pip nor from conda-forge, and has a BLAS that cannot be exchanged")


class _Watch:
    """Python asks this first where a module is. It never knows, but it sees that NumPy or SciPy is about to be imported."""

    def __init__(self):
        self.waiting = {"numpy", "scipy"}

    def find_spec(self, name, path=None, target=None):
        if name in self.waiting:
            self.waiting.remove(name)
            try:
                dlls = _dlls_for(name)
                _loaded.append(_dlls.load())
                _loaded.extend(ctypes.CDLL(str(p)) for p in dlls)
            except Exception as error:  # a program must run without the card, too
                warnings.warn(f"{name} does not use tt-winblas: {error}", RuntimeWarning, stacklevel=2)
        return None


def patch_numpy():
    """NumPy and SciPy use the card for large matrices in this program. To be called before they are imported."""
    if early := {"numpy", "scipy"} & set(sys.modules):
        raise RuntimeError(f"{' and '.join(sorted(early))} is already imported. Call patch_numpy() before that.")
    if not any(isinstance(f, _Watch) for f in sys.meta_path):
        sys.meta_path.insert(0, _Watch())
