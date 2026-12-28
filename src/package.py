# SPDX-License-Identifier: Apache-2.0
"""Puts together the folder that users unpack: python package.py METAL OPENBLAS OUT

METAL     the source tree of TT-Metalium for Windows that the DLL was built with, with its compiler in runtime\\sfpi
OPENBLAS  the unpacked package of OpenBLAS for Windows (OpenBLAS-VERSION-x64.zip), whose DLL the DLL was built for
OUT       the folder to make, which must not be there yet

    bin                  tt_winblas.dll and tt_winblas_host.dll, which is OpenBLAS; both belong together
    include, lib         for C and C++; lib\\cmake for CMake
    tt_winblas_runtime   what TT-Metalium needs to make programs for the card
    python               the package tt_winblas for Python, with the DLLs in it too
    stand-ins            for R, conda-forge, and NumPy and SciPy from pip: DLLs with the names they look for
    examples, licenses

bin\\tt_winblas_check.exe makes the programs for the card and says whether the library works."""

import importlib.util
import pathlib
import re
import shutil
import sys
import tomllib

SOURCE = pathlib.Path(__file__).resolve().parent
ROOT = SOURCE.parent
HEADERS = ["cblas.h", "f77blas.h", "openblas_config.h", "lapack.h", "lapacke.h", "lapacke_config.h", "lapacke_mangling.h", "lapacke_utils.h"]


MICROSOFT = """
/* Added for tt-winblas: the compiler of Visual Studio has no _Complex, so lapacke_config.h has to choose the types there.
 * In C they are _Fcomplex and _Dcomplex, in C++ std::complex. Types that a program has chosen itself stay. */
#if defined(_MSC_VER) && !defined(__clang__) && !defined(HAVE_LAPACK_CONFIG_H) && !defined(LAPACK_COMPLEX_CUSTOM)
#if !defined(lapack_complex_float) && !defined(lapack_complex_double)
#define HAVE_LAPACK_CONFIG_H
#if defined(__cplusplus) && !defined(LAPACK_COMPLEX_CPP)
#define LAPACK_COMPLEX_CPP
#endif
#endif
#endif
"""


def for_microsoft(header):
    """lapack.h of OpenBLAS, which this compiler cannot read as it is"""
    text, start = header.read_text("utf-8"), "#define LAPACK_H\n"
    if text.count(start) != 1:
        sys.exit(f"{header} does not begin as expected")
    out = ROOT / "build/lapack.h"
    out.write_text(text.replace(start, start + MICROSOFT), "utf-8", newline="\n")
    return out


def make_package(wheel, out, bin_files, licenses):
    """The package for Python. `wheel`: make_wheel.py of TT-NN"""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    name = f"tt_winblas-{project['version']}"
    files = {p.relative_to(ROOT).as_posix(): p for p in (ROOT / "tt_winblas").rglob("*") if p.suffix in (".py", ".cpp", ".h")}
    files |= {f"tt_winblas/{path}": p for path, p in bin_files.items()}
    files |= {f"{name}.dist-info/{path}": p for path, p in licenses.items()}
    headers = [f"Summary: {project['description']}", f"License-Expression: {project['license']}"]
    headers += [f"Requires-Python: {project['requires-python']}", *(f"Requires-Dist: {d}" for d in project["dependencies"])]
    wheel.SOURCE = "https://github.com/SoakLab/tt-winblas"
    wheel.write_wheel(out, "tt-winblas", project["version"], "py3-none-win_amd64", headers, (ROOT / "README.md").read_text("utf-8"), files)


def main():
    metal, openblas, out = (pathlib.Path(a).resolve() for a in sys.argv[1:4])
    if out.exists():
        sys.exit(f"{out} is there already")
    files = {}
    library = ROOT / "build/tt_winblas.dll"
    host = next(iter([*openblas.glob("bin/*openblas*.dll"), *openblas.glob("*openblas*.dll")]))
    files["bin/tt_winblas.dll"], files["bin/tt_winblas_host.dll"] = library, host
    files["lib/tt_winblas.lib"] = ROOT / "build/tt_winblas.lib"
    files["lib/cmake/tt_winblas/tt_winblas-config.cmake"] = SOURCE / "tt_winblas-config.cmake"
    files["include/tt_winblas.h"] = SOURCE / "tt_winblas.h"
    for name in HEADERS:
        found = next(iter(openblas.glob(f"include/**/{name}")), None)
        if found:
            files[f"include/{name}"] = for_microsoft(found) if name == "lapack.h" else found
        else:
            print(f"There is no {name} in {openblas}")
    # The files are those of the package ttnn, chosen by the same script.
    spec = importlib.util.spec_from_file_location("make_wheel", metal / "windows/make_wheel.py")
    wheel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wheel)
    runtime = wheel.matches("tt_metal", wheel.upstream_patterns()["tt_metal_patterns"], "tt_metal")
    runtime |= wheel.matches("runtime", ["hw/**/*", "sfpi/**/*"], "runtime")
    unneeded = ("tt_metal/tt-llk/tests/", "tt_metal/tt-llk/docs/", "tt_metal/tools/profiler/")
    files |= {f"tt_winblas_runtime/{p}": f for p, f in runtime.items() if not p.startswith(unneeded)}
    files |= {p.replace("x/licenses/", "licenses/"): f for p, f in wheel.licences("x").items()}
    files["licenses/tt-winblas/LICENSE"] = ROOT / "LICENSE"
    # The compiler for the card in the runtime folder is GCC. PACKAGE.md says where its source is.
    compiler = metal / "windows/sfpi"
    files |= {f"licenses/sfpi/{p.name}": p for p in [*sorted((compiler / "licences").iterdir()), compiler / "PACKAGE.md"]}
    files |= {f"licenses/sfpi/build/{p.name}": p for p in [*compiler.glob("*.sh"), compiler / "windows-host.patch"]}
    # The package of OpenBLAS has no license texts, and its DLL has parts of others in it.
    texts = [*(SOURCE / "openblas").iterdir(), compiler / "licences/COPYING3", compiler / "licences/COPYING.RUNTIME"]
    files |= {f"licenses/OpenBLAS/{p.name}": p for p in texts}
    files |= {f"examples/{p.name}": p for p in (ROOT / "tests/clients").glob("*") if p.is_file()}
    files |= {p.relative_to(ROOT / "build").as_posix(): p for p in (ROOT / "build/stand-ins").glob("*/*.dll")}
    files["bin/tt_winblas_check.exe"] = ROOT / "build/tt_winblas_check.exe"
    files |= {n: ROOT / n for n in ("README.md", "README.ko.md", "CHANGELOG.md", "CONTRIBUTING.md", "LICENSE")}
    files |= {p.relative_to(ROOT).as_posix(): p for p in (ROOT / "docs").rglob("*") if p.is_file()}
    make_package(
        wheel,
        out / "python",
        {p if p.startswith("bin/") else f"bin/{p}": f for p, f in files.items() if re.match(r"(bin|stand-ins/(pip|conda))/.*\.dll$", p)},
        {p: f for p, f in files.items() if p.startswith("licenses/")},
    )
    for path, source in files.items():
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    built_in = [str(p).lower().encode() for p in (metal, ROOT)]
    data = library.read_bytes().lower()
    if any(p in data or p.replace(b"\\", b"/") in data for p in built_in):
        print("WARNING: tt_winblas.dll names the folder that it was built in")
    print(f"{out}: {len(files)} files, {sum(f.stat().st_size for f in files.values()) / 1e6:.0f} MB, longest path {max(map(len, files))}")


main()
