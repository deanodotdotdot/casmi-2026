"""The candidate-intrinsic structure priors alone (predict/scorers/poolprior.py's STRUCTURE columns, 22): NP-likeness
with its rank, z and gap within the list, the synthetic-accessibility score, the counts and ratios of the structure.
One of the three candidates of results/rankers/poolprior/README.md; its score tables are the poolprior tables' columns
renamed (rankers/poolprior/derive.py), which equals scoring with this module (tests/test_poolprior.py). It needs no
dataset and reads no tier."""
from __future__ import annotations

from predict.scorers.poolprior import STRUCTURE, PoolPriorScorer


class PoolStructureScorer(PoolPriorScorer):
    name = "poolstruct"
    version = "1"
    evidence = False
    structure = True
    columns = tuple(f"poolstruct_{c}" for c in STRUCTURE)


SCORER = PoolStructureScorer()
