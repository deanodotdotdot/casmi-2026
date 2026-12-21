"""GLACIER simulated-spectrum features for the class-3 channel (assignment c3-simfeat; results/rankers/class3_simfeat/).

The class-3 channel (predict/class3/) ranks its generated candidates with 34 features that read no pool row. This
package adds independent evidence for each candidate: GLACIER's simulated spectrum of the candidate (the glacier
scorer's model, adduct, energy and cosine, predict/scorers/glacier/), compared with the molecule's measured spectra.
It refits the channel's tree model with and without those features on the GLACIER-clean tier-2 molecules and reads both
on the GLACIER-clean tier-1 dev molecules under the exact class-3 condition and the radius condition at t = 0.7.

Modules:
  features   the per-candidate GLACIER columns (pure functions over measured spectra and simulations; tested)
  sets       the molecule sets: GLACIER-clean tier 2, GLACIER-clean tier-1 dev
  dump       the analogue search for the sets (tier 2 under the class-3 mask, tier 1 under the class-1 mask)
  tables     the channel's candidate tables of the sets (rankers/class3/table.py's workers)
  simulate   GLACIER on every candidate of the tables, a private simulation cache, the feature columns
  fit        the two arms: rankers/class3/fit.py's procedure with a feature list
  read       the reproduction check and the pre-registered readings

Every script reads the shared inputs through MASS_SPEC_INPUT_ROOT (symlinked individually into this worktree's build/
where shared code hard-codes ROOT/build) and writes only under build/simfeat/ and results/rankers/class3_simfeat/.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BUILD = ROOT / "build" / "simfeat"
RESULTS = ROOT / "results" / "rankers" / "class3_simfeat"


def input_root() -> Path:
    return Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT))


def inp(relative: str) -> Path:
    """A shared input under the input root (the primary checkout)."""
    return input_root() / relative
