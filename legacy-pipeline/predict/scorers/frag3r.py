"""frag3r: frag3's fragment and loss columns, to stand in place of frag2's 22 (results/rankers/frag3/README.md, "Second
iteration", candidate R): frag3's 17 shipped columns plus its loss_nb with the rank and gap, the whole-group table over
frag2's 15 losses (the loss part the pairwise score was kept beside, equal to frag2's loss_nb). Computed by
predict/scorers/frag3.py (the same settings, loss tables and per-fold tables); only the selection and the prefix differ."""
from __future__ import annotations

from predict.scorers import frag3 as F3

LOSS_OVERRIDE = F3.LOSS_OVERRIDE  # frag3's per-fold loss tables (rankers/folds.py)
SELECT = F3.COLUMNS + ("frag3_loss_nb", "frag3_loss_nb_rank", "frag3_loss_nb_gap")


class Frag3RScorer(F3.Frag3Scorer):
    name = "frag3r"
    prefix = "frag3r_"

    @property
    def select(self) -> tuple:
        return SELECT


SCORER = Frag3RScorer()
