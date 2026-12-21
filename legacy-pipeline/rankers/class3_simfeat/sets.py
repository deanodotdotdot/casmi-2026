"""The molecule sets of the experiment.

  tier 2 clean      tier 2's molecules in build/rankers/glacier/clean_ids.txt (rankers/glacier/leakage.py: the answer's
                    metric key and InChIKey first block absent from MassSpecGym's train, val and test folds): 699
  tier 1 clean dev  tier 1's dev molecules (rankers.realistic.dev_mask; the final slice is never read) in the same file
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from rankers.class3_simfeat import inp

CLEAN_IDS = "build/rankers/glacier/clean_ids.txt"


def clean_lines() -> set:
    """The ids of the clean file (comment lines skipped)."""
    out = set()
    for line in inp(CLEAN_IDS).read_text().splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            out.add(s)
    return out


def tier_ids(tier: int) -> np.ndarray:
    a = pd.read_parquet(inp(f"build/benchmark/tier{tier}_answers.parquet"), columns=["molecule_id"])
    return a["molecule_id"].astype(str).to_numpy()


def tier2_clean() -> list[str]:
    clean = clean_lines()
    return sorted(m for m in tier_ids(2) if m in clean)


def tier1_clean_dev() -> list[str]:
    from rankers.realistic import dev_mask
    ids = tier_ids(1)
    dev = ids[dev_mask(ids)]
    clean = clean_lines()
    return sorted(m for m in dev if m in clean)
