"""The class-3 channel with GLACIER features (A) and ISDB relatives (B), made servable (assignment c3-submit;
results/rankers/class3_ab/README.md).

The serving implementation is predict/class3/ (glacier.py, isdb.py and channel.py's shared functions); this package only
drives it:
  asset    the ISDB references as the Kaggle dataset mass-spec-isdbref (build/rankers/class3_ab/kaggle_dataset/), from
           rankers/class3_isdbref/references.py's table
  tables   tier 2's GLACIER-clean training table through predict/class3's functions (measured analogues, ISDB relatives,
           the generator, the features, the ranker's columns, GLACIER's columns)
  fit      the combined model by rankers/class3/fit.py's procedure on those features; exported as
           predict/class3/channel_ab.json
  subset   the 40-molecule placeholder subset: P on main and on this branch, and the new variant
  register the submitted variant into predict/merge_params.json, in a private worktree only (not registered on main:
           public 0.399 against P's 0.404, results/kaggle/v19/)

Shared inputs are read through MASS_SPEC_INPUT_ROOT; outputs go under this checkout's build/rankers/class3_ab/ and
results/rankers/class3_ab/.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BUILD = ROOT / "build" / "rankers" / "class3_ab"
RESULTS = ROOT / "results" / "rankers" / "class3_ab"
GLACIER_LAYOUT = "6x4"  # GLACIER_WORKERS for the table build: 6 processes of 4 torch threads (each the kernel's 4-thread run)
TORCH_THREADS = 4  # the ranker's structure encoder (rankers/class3/table.py's)
VARIANT = "merge_rerank_combined3_regroup_top300_poolstruct_class3_ab"


def cpus() -> int:
    return len(os.sched_getaffinity(0))
