"""A PubChem time-split class-3 panel (results/evaluation/class3-temporal/README.md; experiments/c3-temporal.md).

PubChem assigns CIDs in (nearly) increasing order of first deposition. Library molecules whose PubChem CID is above a
cutoff T, and which are not in COCONUT, were not in PubChem before T. Viewing the data "as of T" hides every post-T pool
row and the post-T library molecules (the panel's same-era siblings), which gives class-3 queries of real measured
molecules whose analogue neighbourhood resembles that of an unpublished molecule.

Modules:
  cid_dates   the time proxy: a polite PUG REST sample of CID creation dates, its monotonicity, and T by bisection
  panel       the frozen panel (rule.json -> panel.json with its sha256): query molecules, strata, query spectra, split
  views       the as-of-T and "exact" views: the visible library rows, the hidden pool rows, the forbidden keys
  novelty     the shared novelty diagnostics (nn_lib, nn_poolA, scaffold_seen) under a view
  oracle      the generator's reach with perfect retrieval (rankers/class3/oracle.py's rule) under a view
  read        experiment 2: the class-3 channel read on the panel's dev part

Inputs are read from MASS_SPEC_INPUT_ROOT (default /home/dean/mass-spec, the primary checkout); outputs go to this
worktree's build/class3_temporal/ (private) and results/evaluation/class3-temporal/ (committed records).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
INPUT_ROOT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", "/home/dean/mass-spec"))
BUILD = ROOT / "build" / "class3_temporal"
RESULTS = ROOT / "results" / "evaluation" / "class3-temporal"
EXP1 = RESULTS / "exp1"
EXP2 = RESULTS / "exp2"

POOL = INPUT_ROOT / "build" / "pool" / "pool.parquet"
LIBRARY = INPUT_ROOT / "build" / "clean" / "combined.parquet"
BENCH = INPUT_ROOT / "build" / "benchmark"
MULTIPLEX = INPUT_ROOT / "data" / "gnps_multiplex"

MASS_LO, MASS_HI = 157.0, 1159.0  # the hidden test's range (other_data.md, section 3)
