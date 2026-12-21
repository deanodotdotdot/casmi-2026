"""The fitted weights of the ranking stage, shipped with the code. Each named set is one file,
pipeline/isomer_rank/weight_sets/<name>.json, written by pipeline/isomer_rank/fit.py, not by hand; weight_sets/_stage.json
holds DEFAULT and ORGANISM. One file per set, so that two branches that fit or add different sets never edit the same
file. This module reads them: COMBINER, DEFAULT and ORGANISM are what the rest of the pipeline imports.

COMBINER holds the named sets of weights the stage runs (stage.py --weights NAME), each named by the scorers it weighs
(pipeline/isomer_rank/README.md): `formula-only`, the prior and the formula fit (a, and lambda on the literature
counts); `ranker`, and the ranker's cosine (b), with the adduct weights, the pooling of a molecule's spectra (`pooling`:
pipeline/isomer_rank/scorers.py) and the checkpoint its weights were fitted with; `ranker-glacier`, the ranker's set and
GLACIER's cosine on each molecule's first candidates (c); `ranker-fragments`, the ranker's set and the fragment and loss
terms (f, l); `ranker-fragments-analogues`, those and the analogue term (an); `ranker-glacier-fragments-analogues`,
GLACIER's term and the fragment, loss and analogue terms together (c as ranker-glacier's; f, l and an fitted around
GLACIER's term: the candidate "refit" of the rule in pipeline/docs/ranking-stage-decoupled.md, section 7a), written from
its fit's record by fit.py --refit-set, submitted for the public board's comparison on the user's decision of 15
November 2026 (0.409) and the default from the user's decisions of 16 to 17 November 2026 (ranker-glacier until
then) to the user's decision of 18 November 2026, which made
ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable the default (public board 0.420; the sets
of 17 November 2026 are in pipeline/isomer_rank/README.md). The user's decision of 21 November 2026 made
ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable the default (public board 0.425): that
set with the checkpoint final30B in place of final30 and the fragment term's water rule on, nothing fitted. A set that `extends` another adds its weights to that
set's, names the weights (and the pooling) of it it was fitted on (`fitted_on`) and is refused once they change; a weight a set does not name is 0, and a
scorer of weight 0 is not computed. A set with the fragment, loss or analogue terms names the centring of those terms its
weights were fitted with (`centring`: pipeline/isomer_rank/shortlist.py) and runs only with it. Each set carries its
constants and its provenance. DEFAULT names the set the stage runs by default. GLACIER's weight is fitted by
pipeline/results/simulated_feature/scripts/glacier_feature.py, and fit.py keeps that set as it is.
pipeline/results/isomer_rank/fit.json, fit_tier1*.json, fit_evidence_evaluation.json and fit_evidence_with_glacier.json
hold the fits in full.

COMBINER's order: the sets that extend none first, then the others, each group by name. Standard library only: the
Kaggle notebook imports it, and kaggle_upload.py reads the same files.
"""
from __future__ import annotations

import json
from pathlib import Path

SETS_DIR = Path(__file__).resolve().parent / "weight_sets"
STAGE_FILE = SETS_DIR / "_stage.json"  # {"default": the set the stage runs by default, "organism": the organism prior's exponent}


def set_file(name: str, directory: Path = SETS_DIR) -> Path:
    return Path(directory) / f"{name}.json"


def read_sets(directory: Path = SETS_DIR) -> dict:
    """{name: its block} of every set file in `directory` (a file whose name starts with `_` is not a set)."""
    sets = {p.stem: json.loads(p.read_text()) for p in Path(directory).glob("*.json") if not p.stem.startswith("_")}
    return dict(sorted(sets.items(), key=lambda kv: ("extends" in kv[1], kv[0])))


def read_stage(directory: Path = SETS_DIR) -> dict:
    return json.loads((Path(directory) / STAGE_FILE.name).read_text())


COMBINER = read_sets()
_STAGE = read_stage()
DEFAULT = _STAGE["default"]  # the set of weights the stage runs by default (stage.py --weights)
ORGANISM = float(_STAGE.get("organism", 0.0))  # the organism prior's exponent (score.py; pipeline/docs/ranking-evidence-model.md, section 10): 0, off
