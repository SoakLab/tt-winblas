# SPDX-License-Identifier: Apache-2.0
"""Builds tt_winblas.dll: build.py METAL HOST [OUT [test]]

METAL: the build folder of TT-Metalium for Windows (tt-metal/.build/ttnn), whose settings and libraries are used. HOST: the
OpenBLAS DLL that does what the card is not for; it is copied to OUT as tt_winblas_host.dll, and all of its functions that
tt_winblas.dll doesn't have itself can be called by way of it. OUT: the folder for the result, build by default. With test it
is a library for tests/dll_errors.py, which can pretend that the card has an error. JOBS (environment): how many files to
compile at the same time, 4 by default; each takes about 1 GB of memory."""

import concurrent.futures
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys

SOURCE = pathlib.Path(__file__).resolve().parent
VCVARS = r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"


def environment():
    """What the compiler needs"""
    if "VCToolsInstallDir" in os.environ:
        return dict(os.environ)
    text = subprocess.run(f'cmd /d /s /c ""{VCVARS}" >nul && set"', capture_output=True, encoding="mbcs", errors="replace", check=True).stdout
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def settings(metal):
    """The compiler's flags of a program that uses TT-Metalium, and the libraries it is linked with"""
    text = (metal / "build.ninja").read_text("utf-8")
    program = r"tools\\precompile_fw"
    flags = re.search(r"^build [^\n:]*precompile_fw[^\n:]*\.obj: [^\n]*\n((?:  [^\n]*\n)+)", text, re.M)[1]
    link = re.search(rf"^build {program}\.exe[^\n]*\n((?:  [^\n]*\n)+)", text, re.M)[1]
    value = lambda block, name: re.search(rf"^  {name} = (.*)$", block, re.M)[1].replace("$:", ":").replace("$ ", " ")
    return " ".join(value(flags, n) for n in ("DEFINES", "FLAGS", "INCLUDES")), value(link, "LINK_LIBRARIES")


def exports(path):
    """The names of the functions in a DLL"""
    data = path.read_bytes()
    pe = struct.unpack_from("<I", data, 60)[0]
    count, optional = struct.unpack_from("<H", data, pe + 6)[0], struct.unpack_from("<H", data, pe + 20)[0]
    sections = [struct.unpack_from("<8sIIII", data, pe + 24 + optional + 40 * i) for i in range(count)]

    def at(rva):
        return next(rva - v + raw for _, size, v, length, raw in sections if v <= rva < v + max(size, length))

    table = at(struct.unpack_from("<I", data, pe + 24 + 112)[0])
    names = at(struct.unpack_from("<I", data, table + 32)[0])
    out = []
    for i in range(struct.unpack_from("<I", data, table + 24)[0]):
        start = at(struct.unpack_from("<I", data, names + 4 * i)[0])
        out.append(data[start : data.index(b"\0", start)].decode())
    return out


def kernels(to):
    """The kernels as a C++ file: pieces, because the compiler has a limit for one string"""
    lines = ['#include "kernels.h"', "namespace winblas {", "std::string kernel_text(const std::string& name) {"]
    for path in sorted((SOURCE.parent / "tt_winblas/kernels").iterdir()):
        text = path.read_text("utf-8").replace("#pragma once\n", "")
        pieces = [text[i : i + 8000] for i in range(0, len(text), 8000)]
        lines.append(f'if (name == "{path.name}") {{ std::string out;')
        lines += [f'out += R"kernel({p})kernel";' for p in pieces]
        lines.append("return out; }")
    lines += ["return {};", "}", "}"]
    to.write_text("\n".join(lines) + "\n", "utf-8")


def definitions(own, host, work):
    """The names that the DLL has: its own functions and those of the host library, both also as other Fortran compilers
    write them: DGEMM and dgemm. The linker asks for an import library of the host library, too."""
    names, theirs = {}, exports(host)
    text = "LIBRARY tt_winblas_host\nEXPORTS\n" + "\n".join(f"  {n}" for n in theirs)
    (work / "tt_winblas_host.def").write_text(text + "\n", "utf-8")
    for name in theirs:
        plain = name.removeprefix("scipy_")
        if re.fullmatch(r"[a-z][a-z0-9_]*_|cblas_\w+|LAPACKE_\w+|openblas_\w+", plain) and not plain.endswith("64_"):
            names[plain] = f"tt_winblas_host.{name}"
    names |= {n: None for n in own}
    fortran = [n for n in names if n.endswith("_")]
    for name in fortran:
        for alias in (name[:-1], name[:-1].upper()):
            names.setdefault(alias, names[name] or name)
    lines = [f"  {n}" + (f"={target}" if target else "") for n, target in sorted(names.items())]
    (work / "tt_winblas.def").write_text("LIBRARY tt_winblas\nEXPORTS\n" + "\n".join(lines) + "\n", "utf-8")
    return sorted(names)


def stand_ins(names, own, host, work, out):
    """DLLs with the names under which other programs look for BLAS and LAPACK. They have no code: Windows takes each function
    from tt_winblas.dll. Rblas and Rlapack belong to R; the others are what conda-forge has in each environment. numpy and scipy
    are for these packages from pip, whose names are those of the OpenBLAS in them. There the functions that do not use the card
    stay with this OpenBLAS; tt_winblas/_patch.py loads it as tt_winblas_numpy.dll or tt_winblas_scipy.dll."""

    def make(name, folder, lines, *libraries):
        (work / f"{name}.def").write_text(f"LIBRARY {name}\nEXPORTS\n" + "\n".join(lines) + "\n", "utf-8")
        folder.mkdir(parents=True, exist_ok=True)
        return ["link", "/nologo", "/DLL", "/NOENTRY", "/machine:x64", f"/DEF:{work / name}.def", f"/OUT:{folder / name}.dll",
                f"/IMPLIB:{work / name}.lib", str(out / "tt_winblas.lib"), *map(str, libraries)]

    kinds = {
        "Rblas": r"[a-z]\w*_", "Rlapack": r"[a-z]\w*_", "libblas": r"[a-z]\w*_", "liblapack": r"[a-z]\w*_",
        "libcblas": r"cblas_\w+", "liblapacke": r"LAPACKE_\w+"}
    for name, kind in kinds.items():
        lines = [f"  {n}=tt_winblas.{n}" for n in names if re.fullmatch(kind, n)]
        yield make(name, out / "stand-ins" / ("R" if name[0] == "R" else "conda"), lines)
    known = {n.removeprefix("scipy_") for n in exports(host)}
    known = sorted(n for n in known if re.fullmatch(r"[a-z][a-z0-9_]*_|cblas_\w+|LAPACKE_\w+|openblas_\w+", n) and not n.endswith("64_"))
    for name, big in (("numpy", "64_"), ("scipy", "")):
        there = {f"scipy_{n}{big}": n + big for n in known}
        others = [f"  {n}" for n, plain in there.items() if plain not in own]
        (work / f"tt_winblas_{name}.def").write_text(f"LIBRARY tt_winblas_{name}\nEXPORTS\n" + "\n".join(others) + "\n", "utf-8")
        yield ["lib", "/nologo", "/machine:x64", f"/def:{work / f'tt_winblas_{name}.def'}", f"/out:{work / f'tt_winblas_{name}.lib'}"]
        lines = [f"  {n}=" + (f"tt_winblas.{plain}" if plain in own else f"tt_winblas_{name}.{n}") for n, plain in there.items()]
        yield make(name, out / "stand-ins/pip", lines, work / f"tt_winblas_{name}.lib")


def main():
    metal, host = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    out = pathlib.Path(sys.argv[3] if len(sys.argv) > 3 else SOURCE.parent / "build").resolve()
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    env, (flags, libraries) = environment(), settings(metal)
    kernels(work / "kernels.cpp")
    sources = [*SOURCE.glob("*.cpp"), work / "kernels.cpp"]
    newest = max(p.stat().st_mtime for p in SOURCE.glob("*.h"))
    # Newer versions of TT-Metalium warn about the old places of its headers with #warning, which MSVC refuses.
    flags += "\n/DTT_METALIUM_SUPPRESS_DEPRECATED_HEADER_WARNINGS"
    if "test" in sys.argv[4:]:
        flags += "\n/DTT_WINBLAS_TEST"
    (work / "flags.rsp").write_text(flags, "utf-8")

    def compile_one(path):
        target = work / (path.stem + ".obj")
        if target.exists() and target.stat().st_mtime > max(path.stat().st_mtime, newest):
            return target, 0, ""
        command = ["cl", "/nologo", "/c", f"@{work / 'flags.rsp'}", f"/I{SOURCE}", f"/d1trimfile:{SOURCE}\\", f"/Fo{target}", str(path)]
        done = subprocess.run(command, cwd=metal, env=env, capture_output=True, encoding="mbcs", errors="replace", shell=True)
        return target, done.returncode, done.stdout + done.stderr

    with concurrent.futures.ThreadPoolExecutor(int(os.environ.get("JOBS", 4))) as pool:
        results = list(pool.map(compile_one, sources))
    for target, code, text in results:
        if code:
            print(text[:6000])
    if any(code for _, code, _ in results):
        sys.exit("the compiler found errors")

    own = {m for p in SOURCE.glob("*.cpp") for m in re.findall(r"^(?:(?:void|int|int64_t|float|double|\w+Pair) |[A-Z][A-Z0-9_]*\()(\w+)[(,]", p.read_text("utf-8").split('extern "C" {', 1)[-1], re.M) if 'extern "C" {' in p.read_text("utf-8")}
    names = definitions(own, host, work)
    arguments = ["/nologo", "/DLL", "/machine:x64", "/INCREMENTAL:NO", "/LTCG", "/OPT:REF", "/OPT:ICF", f"/DEF:{work / 'tt_winblas.def'}"]
    arguments += [f"/OUT:{out / 'tt_winblas.dll'}", f"/IMPLIB:{out / 'tt_winblas.lib'}", str(work / "tt_winblas_host.lib"), *(str(t) for t, _, _ in results)]
    (work / "link.rsp").write_text("\n".join(f'"{a}"' for a in arguments) + "\n" + libraries, "utf-8")
    stub = ["lib", "/nologo", "/machine:x64", f"/def:{work / 'tt_winblas_host.def'}", f"/out:{work / 'tt_winblas_host.lib'}"]
    check = ["cl", "/nologo", "/O2", "/MT", f"/Fo{work / 'check.obj'}", f"/Fe{out / 'tt_winblas_check.exe'}", str(SOURCE / "check.c")]
    for command in (stub, ["link", f"@{work / 'link.rsp'}"], [*check, str(out / "tt_winblas.lib")], *stand_ins(names, own, host, work, out)):
        done = subprocess.run(command, cwd=metal, env=env, capture_output=True, encoding="mbcs", errors="replace", shell=True)
        if done.returncode:
            sys.exit((done.stdout + done.stderr)[:3000])
    shutil.copyfile(host, out / "tt_winblas_host.dll")
    shutil.copyfile(SOURCE / "tt_winblas.h", out / "tt_winblas.h")
    print(f"{out / 'tt_winblas.dll'}: {(out / 'tt_winblas.dll').stat().st_size / 1e6:.0f} MB, {len(names)} functions, {len(own)} of them its own")


main()
