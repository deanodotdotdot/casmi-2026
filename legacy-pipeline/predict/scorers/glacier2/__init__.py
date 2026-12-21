"""glacier2: GLACIER's simulated spectra at the spectrum's measured conditions and for the adducts the glacier scorer
skips (results/rankers/glacier2/README.md). The vendored model, its loader and `simulate` are predict.scorers.glacier's,
unchanged; _sim.py adds simulations at the vocabulary's other adducts, _scorer.py the scorer (SCORER)."""
from ._scorer import SCORER  # noqa: F401  (predict.scorers.load("glacier2"))
