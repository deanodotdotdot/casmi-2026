"""The spectra step, the pipeline's first (pipeline/spectra/README.md): a raw spectra file in test.parquet's schema
cleaned once with clean/peaks.py, exactly as every reference spectrum of the cleaned table was, and the one cleaned
file every later stage reads. A file that is already cleaned (the dev tiers' query files, rows of the cleaned table) is
passed through untouched: cleaning is not idempotent.

Modules: stage (the step: the cleaning of one spectrum, run, the CLI). This module holds `resolve`, which every later
stage calls on its --spectra argument: the step's output directory gives the file it names (checked against its
SHA-256); a file is taken as it is, as an already-cleaned file. Imports clean/ and nothing from the legacy pipeline;
needs numpy and pyarrow only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

CONTRACT = "spectra/v1"
RECORD_FILE = "record.json"
SPECTRA_FILE = "spectra.parquet"


def sha256(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve(spectra) -> Path:
    """The cleaned spectra file a stage reads. `spectra` is the spectra step's output directory (its record names the
    file: its own spectra.parquet when it cleaned a raw file, the input itself when it passed a cleaned one through;
    the file's SHA-256 must be the recorded one), or a file, taken as already cleaned."""
    p = Path(spectra)
    if not p.is_dir():
        return p
    rec_path = p / RECORD_FILE
    if not rec_path.exists():
        raise FileNotFoundError(f"{p} holds no complete spectra step output (no {RECORD_FILE}); run pipeline/spectra/stage.py")
    rec = json.loads(rec_path.read_text())
    if rec.get("contract") != CONTRACT:
        raise ValueError(f"{p} is not the spectra step's output (contract {rec.get('contract')}, not {CONTRACT})")
    out = rec["output"]
    f = p / SPECTRA_FILE if out["written"] else Path(out["spectra"])
    if sha256(f) != out["sha256"]:
        raise ValueError(f"{f} is not the file the spectra step recorded in {rec_path} (its SHA-256 differs); re-run the step")
    return f
