"""frag3a: frag3's evidence that no frag2 column carries, for stacking beside frag2 (results/rankers/frag3/README.md,
"Second iteration", candidate A): the retro-Diels-Alder columns (the share of peaks only the candidate's RDA fragments
explain, with its rank and gap in the formula group, the RDA fragments' precision and the RDA ring cleavages' weighted
coverage) and the pairwise-loss columns (pair_nb with its rank and gap, pair_loss). Computed by predict/scorers/frag3.py
(the same settings, loss tables and per-fold tables); only the selection and the prefix differ."""
from __future__ import annotations

from predict.scorers import frag3 as F3

LOSS_OVERRIDE = F3.LOSS_OVERRIDE  # frag3's per-fold loss tables (rankers/folds.py)
SELECT = ("frag3_rda_explained", "frag3_rda_explained_rank", "frag3_rda_explained_gap", "frag3_rda_precision", "frag3_rda_cover",
          "frag3_pair_nb", "frag3_pair_nb_rank", "frag3_pair_nb_gap", "frag3_pair_loss")


class Frag3AScorer(F3.Frag3Scorer):
    name = "frag3a"
    prefix = "frag3a_"

    @property
    def select(self) -> tuple:
        return SELECT


SCORER = Frag3AScorer()
