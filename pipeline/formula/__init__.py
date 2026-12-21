"""The mass -> formula stage of the refactored pipeline (pipeline/docs/per-query-formula-enumeration.md): from a
query molecule's spectra to every molecular formula their neutral masses allow, enumerated per query and complete by
construction inside its windows.

Modules: elements (masses, valences and the fragment ratio bounds), rules (the ten elements, the physical validity
rules, Hill strings), decompose (the
enumerator: every formula in a mass window, a numba kernel with a Python fallback), stage (the per-molecule windows
from the competition's adduct labels, their union, the table, the CLI), recall (the acceptance reading on the dev
sets). enum.c is the reference counter behind the design note's tables (README.md). The scorer of the enumerated
formulas is its own package, pipeline.formula_rank. This package imports clean.adducts and nothing from the legacy
pipeline or from pipeline.formula_rank.

Decisions of 9 November 2026: the first consumer is the recall reading; +-10 ppm around each spectrum's neutral mass,
widened by half of the recorded precursor's last decimal (a label written to two decimals is only known to +-0.005 Da;
the competition's four-decimal files get 0.05 mDa, nothing; the precision is read per molecule, as the most decimals
any of its spectra shows, since a float keeps no trailing zeros, or declared with --precision-decimals), and the union
over spectra; the adduct
labels trusted as given, no calibration; the ten elements C, H, N, O, P, S, F, Cl,
Br, I; the physical rules as the only filters; no cap, no prior, no spectrum evidence, no pool lookup; filters are
designed later on the validation sets. Nothing here is wired into serving: predictions are unchanged.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
from pipeline.paths import OUT  # noqa: E402 (pipeline/paths.py: this checkout's outputs)

BUILD = OUT / "formula"
RESULTS = ROOT / "pipeline" / "results" / "formula"
LEGACY = ROOT / "legacy-pipeline"  # the old pipeline: nothing here imports it; the dev tiers' held-out list lives there
FINAL_SLICE = LEGACY / "benchmark" / "frozen" / "final_slice_t1.txt"
MASS_RANGE = (150.0, 1200.0)  # the hidden test spans 157 to 1,159 Da; a margin on both sides (the legacy pool's range)
