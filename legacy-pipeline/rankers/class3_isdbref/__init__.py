"""ISDB simulated spectra as extra analogue references for the class-3 channel (assignment c3-isdbref;
results/rankers/class3_isdbref/).

The channel (predict/class3/) edits the analogue search's 20 best measured relatives. This package adds the best K
structures of ISDB's CFM-ID 4 energy-summed spectra of the LOTUS natural products (data/isdb/) as extra relatives, hidden
exactly as library and pool rows are under each condition, and compares the refitted channel with and without them.

Modules:
  references  ISDB parsed with clean.readers, keyed by the metric key, written as an analogue-searchable table (build/isdbref/)
  hiding      the hidden ISDB rows under the class-3 condition and the radius condition (pure functions, tested)
  search      the ISDB search (predict.scorers.analogue's kernels) under per-molecule masks, and the measured tier-2 dump
  tables      the candidate tables of both arms (the channel's own functions, extra relatives appended)
  fit         both arms' refits by rankers/class3/fit.py's procedure
  oracle      the oracle reach with ISDB structures added
  read        the pre-registered readings on tier 1's dev set

Shared inputs are read through MASS_SPEC_INPUT_ROOT (predict.paths.input_path); everything is written under this
worktree's build/isdbref/ and results/rankers/class3_isdbref/.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BUILD = ROOT / "build" / "isdbref"
RESULTS = ROOT / "results" / "rankers" / "class3_isdbref"
K_ISDB = 10  # ISDB relatives per molecule (arm 1)
ISDB_RANK0 = 100  # an ISDB relative's provenance rank is ISDB_RANK0 + j (after the measured search's full depth)
ISDB_DEPTH = 200  # ISDB analogues kept per molecule before the measured keys are removed


def input_root() -> Path:
    return Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT))


def inp(relative: str) -> Path:
    """A shared input under the input root (the primary checkout)."""
    return input_root() / relative


def cpus() -> int:
    return len(os.sched_getaffinity(0))
