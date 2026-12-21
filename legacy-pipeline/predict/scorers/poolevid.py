"""The pool evidence alone (predict/scorers/poolprior.py's EVIDENCE columns, 30): the link flags beyond the tier,
PubChemLite's annotation categories and the taxonomy lineage of the candidate's tier-A pool row; 0 for a row the list
holds as tier B. One of the three candidates of results/rankers/poolprior/README.md; its score tables are the poolprior
tables' columns renamed (rankers/poolprior/derive.py), which equals scoring with this module (tests/test_poolprior.py)."""
from __future__ import annotations

from predict.scorers.poolprior import EVIDENCE, PoolPriorScorer


class PoolEvidenceScorer(PoolPriorScorer):
    name = "poolevid"
    version = "1"
    evidence = True
    structure = False
    columns = tuple(f"poolevid_{c}" for c in EVIDENCE)


SCORER = PoolEvidenceScorer()
