"""Build script for `pipeline/fast_chem/fast_chem_native.cpp` -> `_fast_chem_native.so`.

Compiles a pure `extern "C"` C++20 + OpenMP shared library (zero `libpython` dependency)
linking directly against the installed `rdkit==2026.3.3` shared libraries (`rdkit.libs/`).
Note: auditwheel SONAME hashes in `rdkit.libs/` and `libstdc++` symbol versions are tied to
the build environment's wheel/toolchain ABI; on mismatched environments (e.g., Kaggle Python
3.13 unless rebuilt against Kaggle's Python/RDKit ABI), `fast_chem.is_available()` safely
returns `False` and callers fall back to the Python/RDKit path.
"""
from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CPP_SRC = Path(__file__).resolve().parent / "fast_chem_native.cpp"
DEFAULT_OUT = REPO_ROOT / "build" / "fast_chem" / "_fast_chem_native.so"
RDKIT_FORK = REPO_ROOT / "build" / "rdkit_fork"


def resolve_rdkit_fork(requested: Path | None = None) -> Path:
    candidates: list[Path] = []
    if requested is not None:
        candidates.append(Path(requested))
    env_p = os.environ.get("RDKIT_FORK", "").strip()
    if env_p:
        candidates.append(Path(env_p).expanduser())
    candidates.extend([
        RDKIT_FORK,
        REPO_ROOT.parent / "mass-spec" / "build" / "rdkit_fork",
        REPO_ROOT.parent / "mass-spec-w16-rdkit-fast-feat" / "build" / "rdkit_fork",
    ])
    for cand in candidates:
        if (cand / "Code" / "GraphMol" / "GraphMol.h").is_file():
            return cand
    return candidates[0]


def find_rdkit_libs_dir() -> Path:
    import rdkit

    site_packages = Path(rdkit.__file__).resolve().parent.parent
    rdkit_libs = site_packages / "rdkit.libs"
    if not rdkit_libs.is_dir():
        raise FileNotFoundError(f"Could not locate rdkit.libs under {site_packages}")
    return rdkit_libs


def ensure_export_header(rdkit_fork: Path, gen_inc: Path | None = None) -> Path:
    """Generate `RDGeneral/export.h` strictly inside this worktree's build directory (never mutates external headers)."""
    local_gen_inc = gen_inc if gen_inc is not None else (REPO_ROOT / "build" / "fast_chem" / "gen_inc")
    export_h = local_gen_inc / "RDGeneral" / "export.h"
    if export_h.is_file():
        return local_gen_inc
    export_h.parent.mkdir(parents=True, exist_ok=True)
    exports: set[str] = set()
    pat = re.compile(r"\b(RDKIT_[A-Z0-9_]+_EXPORT)\b")
    for sub in ("Code", "External"):
        for p in glob.glob(str(rdkit_fork / sub / "**" / "*.h"), recursive=True):
            try:
                txt = Path(p).read_text(errors="ignore")
            except OSError:
                continue
            exports.update(pat.findall(txt))
    lines = ["#pragma once", "#define RDKIT_EXPORT_API", "#define RDKIT_IMPORT_API"]
    lines.extend(f"#define {e}" for e in sorted(exports))
    export_h.write_text("\n".join(lines) + "\n")
    return local_gen_inc


def build(out_path: Path = DEFAULT_OUT, rdkit_fork: Path | None = None) -> Path:
    rdkit_fork = resolve_rdkit_fork(rdkit_fork)
    if not (rdkit_fork / "Code" / "GraphMol" / "GraphMol.h").is_file():
        raise FileNotFoundError(
            f"RDKit headers not found at {rdkit_fork}/Code. "
            "Clone Release_2026_03_3 into build/rdkit_fork first."
        )
    boost_inc = rdkit_fork / "boost_1_85_0"
    if not (boost_inc / "boost" / "dynamic_bitset.hpp").is_file():
        raise FileNotFoundError(f"Boost 1.85.0 headers not found at {boost_inc}")

    gen_inc = ensure_export_header(rdkit_fork)
    rdkit_libs = find_rdkit_libs_dir()

    needed_libs = [
        "GraphMol",
        "SmilesParse",
        "Fingerprints",
        "PartialCharges",
        "MolStandardize",
        "Inchi",
        "RDInchiLib",
        "SubstructMatch",
        "ChemTransforms",
        "Descriptors",
        "DataStructs",
        "RDGeneral",
    ]
    lib_paths: list[str] = []
    for name in needed_libs:
        matches = sorted(glob.glob(str(rdkit_libs / f"libRDKit{name}-*.so.1")))
        if not matches:
            raise FileNotFoundError(f"Missing libRDKit{name}-*.so.1 in {rdkit_libs}")
        lib_paths.append(matches[0])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        os.environ.get("CXX", "g++"),
        "-O3",
        "-ffp-contract=off",
        "-std=c++20",
        "-fopenmp",
        "-shared",
        "-fPIC",
        "-march=x86-64-v3",
        "-DRDK_BUILD_THREADSAFE_SSS",
        "-DRDK_TEST_MULTITHREADED",
        f"-I{gen_inc}",
        f"-I{rdkit_fork / 'Code'}",
        f"-I{rdkit_fork / 'External'}",
        f"-I{boost_inc}",
        str(CPP_SRC),
        "-o",
        str(out_path),
        "-Wl,--no-as-needed",
        *lib_paths,
        f"-Wl,-rpath,{rdkit_libs.resolve()}",
        "-Wl,-rpath,$ORIGIN",
        "-Wl,-rpath,$ORIGIN/../rdkit.libs",
    ]
    print("Building", out_path)
    subprocess.run(cmd, check=True)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Built {out_path} ({size_kb:.1f} KB)")
    return out_path


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    build(out)
