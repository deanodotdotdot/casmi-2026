"""The isomer re-ranking stage (pipeline/isomer_rank/README.md; designs: pipeline/docs/isomer-reranking.md and
pipeline/docs/ranking-stage-decoupled.md): one score per known isomer the isomer stage hands on, one sort per molecule
with library hits first, and the ranked list the submission is written from. The score is the prior plus one weighted
sum of scorers: the formula fit, the contrastive ranker's cosine, GLACIER's simulated-spectrum cosine over each
molecule's first candidates, and the fragment, loss and analogue terms (how well each candidate's own bond-cut fragments
explain the peaks, and how much it resembles the library molecules whose spectra match the query under a mass shift,
each against the other likely isomers of its formula). Which scorers run, and with which weights, is a named set of
weights (weights.py's COMBINER: formula-only, ranker, ranker-glacier, ranker-fragments, ranker-fragments-analogues,
ranker-glacier-fragments-analogues and the sets of 17, 20 and 21 November 2026; the default, weights.DEFAULT, is since 21
November 2026 ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable, and from 18 November
until then it was ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable);
a scorer of weight 0 is not computed.

The stage runs in four steps (pipeline/docs/ranking-stage-decoupled.md, change A): a shortlist (shortlist.py), the
scorers (scorers.py), the prior (score.py) and the combiner (combiner.py, which reads the sets of weights).

Modules: cosine (the library cosine, the legacy pipeline's cosine_exact compiled with numba), reference (the reference
spectra filed by competition key and adduct: the builder, run once offline, and the memory-mapped reader), score (the
prior, the ranker's score and the order: the class prior, the literature counts, the formula term, the library rule),
shortlist (each molecule's first candidates by the ranker's score, and the centring weights), scorers (one function per
scorer, no weight), combiner (the sets of weights read from weights.py, the combined score and the order's rule),
weights (the fitted sets of weights the stage ships with, written by fit.py), stage (candidates/v1 in, ranked/v4
out), fit (the offline
fit of the weights; scipy), recall (the dev readings of the legacy dev sets, the only module that opens their answer
files); the ranker's contrastive (the scorer: the checkpoint, the embeddings, the adduct-weighted cosine), model,
dreams_layers, featurise and fingerprint (the archive's ranker code, copied for inference) and cosine_cache (the dev
cosines, computed once, of the legacy dev sets or of any candidate list); GLACIER's simulated (its stores, its
simulations and the cosine); the fragment terms' fragments (the archive's frag2 machinery, ported: bond-cut fragments,
their match to the peaks, the diagnostic losses) and fragment_term (the two terms, and the dev tables the fit reads);
the analogue term's analogue (the archive's analogue search, ported: the index over the reference file, the modified
cosine and entropy similarity, the analogues of a molecule, the library molecules' fingerprints) and analogue_term.
The formula-only set's run-time modules (cosine, reference's reader, score, shortlist, scorers, combiner, weights,
stage) need numpy, pyarrow and numba only; the ranker adds torch and, in fingerprint.py alone, RDKit; GLACIER's term
(pipeline/glacier) adds RDKit and scipy; the fragment terms add RDKit in fragments.py, the analogue term RDKit in
analogue.py, and it reads the reference file and the structures table. RDKit is otherwise imported by reference.py's
builder alone, scipy by fit.py and GLACIER alone. The package imports pipeline.formula_to_isomer (paths, the held-out
list), pipeline.formula_rank (sha256, quantiles) and clean/, and nothing from the legacy pipeline.
"""
from pathlib import Path

from pipeline.paths import INPUTS, OUT  # noqa: E402 (pipeline/paths.py: the shared inputs, this checkout's outputs)

ROOT = Path(__file__).resolve().parents[2]
BUILD = OUT / "isomer_rank"  # this checkout's outputs
SHARED = INPUTS / "isomer_rank"  # the built inputs the stage reads
REFERENCE_DIR = SHARED / "reference"  # read; reference.py builds into BUILD / "reference"
DEV = BUILD / "dev"
DEV_SHARED = SHARED / "dev"  # the main checkout's dev tables, which isomer_rank/fit.py reads by default (it writes to DEV)  # the dev readings' hide files, cross-fitted weights and cosine caches (recall.py, fit.py, cosine_cache.py)
RANKER_DIR = SHARED / "ranker"  # the ranker's checkpoints, copied there by contrastive.py install
RESULTS = ROOT / "pipeline" / "results" / "isomer_rank"
CLEANED_TABLE = INPUTS / "clean" / "combined.parquet"  # the cleaned reference table (clean/)
FINAL30 = "final30.pt"  # the archived checkpoint's file name in RANKER_DIR


def shipped_ranker_file() -> str:
    """The file name in RANKER_DIR of the checkpoint the shipped `ranker` set was fitted with (its ranker_file);
    final30.pt when it names none (every fit before 12 November 2026)."""
    from pipeline.isomer_rank import weights
    return (weights.COMBINER.get("ranker") or {}).get("ranker_file") or FINAL30
