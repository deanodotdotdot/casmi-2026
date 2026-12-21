"""The formula -> isomer stage (pipeline/formula_to_isomer/README.md; design: pipeline/docs/formula-to-isomers.md): the
known isomers of each molecule's best-scored formulas, read from an index of known structures filed by molecular
formula.

Modules: structures (what one known structure becomes in the index: the formula of its neutral form, its stored
SMILES, the competition's identity key), index (the index builder, run once offline), lookup (the index opened for
reading: the entries of a formula key), posterior (the probability of each of a molecule's formulas, the molecule's
confidence and the cut by share; its fitted values), stage (the scorer's table in; the cut over the formulas with a
known structure; the known isomers of each out, with each formula's posterior and the molecule's confidence), recall
(the acceptance reading on the dev sets; with pipeline/results/formula_to_isomer/scripts/posterior_cut.py, the only
readers of answers).
The package imports pipeline.formula and pipeline.formula_rank and nothing from the legacy pipeline.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
from pipeline.paths import INPUTS, OUT  # noqa: E402 (pipeline/paths.py: the shared inputs, this checkout's outputs)

BUILD = OUT / "formula_to_isomer"  # this checkout's runs
INDEX_DIR = INPUTS / "formula_to_isomer" / "index"  # the index the stage reads (shared)
INDEX_OUT = OUT / "formula_to_isomer" / "index"  # where index.py builds one
RESULTS = ROOT / "pipeline" / "results" / "formula_to_isomer"
KNOWN_STRUCTURES = INPUTS / "pool" / "pool.parquet"  # the list of known structures the legacy pipeline assembled
FINAL_SLICE = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"  # the held-out tier-1 molecules
