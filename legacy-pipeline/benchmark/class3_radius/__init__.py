"""A novelty-radius class-3 condition and its calibration (assignment c3-radius; results/evaluation/class3-radius/).

The standard class-3 condition (benchmark/conditions.py) hides the tier's molecules and their pool aliases: the
answer's exact identity. Its close analogues stay visible. The radius condition at t also hides, per molecule, every
library structure and pool row whose Morgan Tanimoto (radius 2, 2,048 bits) to the answer is >= t; the scaffold variant
hides every structure with the answer's generic Murcko scaffold instead. The exact radius is the standard condition.

Modules:
  core       the per-molecule hidden sets, the analogue post-filter and the pool-row check (pure functions, tested)
  structures the fingerprint and scaffold tables of the library and the tier-A pool (build/radius/)
  dump       the served analogue search once under the standard class-3 mask, DEPTH deep (loads the library)
  tables     the class-3 channel's candidate tables per condition (rankers/class3/table.py's workers)
  read1      experiment 1: reach, rank given reach, the channel's class-3 MRR and the novelty diagnostics per condition
  oracle     the generator's reach with perfect retrieval in the radius-visible library (rankers/class3/oracle.py)
  novelty    the shared novelty diagnostics (nn_lib, nn_poolA, scaffold_seen)
  calibrate  experiment 2: the reference novelty distributions, post-stratification and power

Every script reads the shared inputs through MASS_SPEC_INPUT_ROOT (predict.paths.input_path) and writes only under this
worktree's build/radius/ and results/evaluation/class3-radius/.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BUILD = ROOT / "build" / "radius"
RESULTS = ROOT / "results" / "evaluation" / "class3-radius"


def input_root() -> Path:
    return Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT))


def inp(relative: str) -> Path:
    """A shared input under the input root (the primary checkout)."""
    return input_root() / relative
