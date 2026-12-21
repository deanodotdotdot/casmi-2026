# Vendored unchanged from rex-swarm/4-045659/w16-big1c-c3-placer@53716688 pipeline/c3_placer/schema.py (SHA-256 069a1d761c22...).
"""Episode and candidate schema of the Class 3 novel-versus-in-database placer (`c3_placer_episode/v1`).

One *episode* is one query molecule under one evaluation condition. Its candidate set is
  * the top-`N_KNOWN` in-database candidates of the current pipeline (index rows, base order), and
  * up to `M_NOVEL` generated candidates from every isolated generator (one-hop Reach, two-hop beam, and the
    plug-in generators: neural editor, derivative pre-ranker, de novo).

The condition decides which in-database rows exist (the answer or its whole congener cluster is deleted for the
Class 3 conditions) and which library is visible. The condition itself is NEVER a model input: on the hidden board
the class of a query is unknown. Only observable quantities (scores, library similarity, promotion) are features.

Every numeric candidate feature has a mask bit. A missing score is 0.0 with mask 0, so a plug-in generator that does
not emit `log_p_editor` (or a candidate that has no AnaCross potential) needs no change to the model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import math

import numpy as np

SCHEMA_VERSION = "c3_placer_episode/v1"
N_KNOWN = 5
M_NOVEL = 24

# Conditions and the boardsim stratum each one replays. The condition is a label for bookkeeping and evaluation
# weighting only; schema.validate_features() refuses it as a model input.
CONDITIONS: tuple[str, ...] = ("A_twins", "A_noref", "A_unannot", "B_tier3a", "B_tier3b")
COND_TO_STRATUM: dict[str, str] = {
    "A_twins": "Class1_twins",
    "A_noref": "Class2A_coconut",
    "A_unannot": "Class2B_unannot",
    "B_tier3a": "Class3A_1hop",
    "B_tier3b": "Class3B_cluster",
}
IN_DB_CONDITIONS: tuple[str, ...] = ("A_twins", "A_noref", "A_unannot")
CLASS3_CONDITIONS: tuple[str, ...] = ("B_tier3a", "B_tier3b")

# Candidate sources. `known` is an index row. Every other source is an isolated generator (graveyard #117: none of
# them ever enters the live one-hop specialist pool).
SOURCES: tuple[str, ...] = ("known", "reach1hop", "twohop", "editor", "deriv", "denovo", "other")
NOVEL_SOURCES: tuple[str, ...] = SOURCES[1:]
PLUGIN_SOURCES: tuple[str, ...] = ("editor", "deriv", "denovo")

# Raw per-candidate scores (same name and same scale for known and generated rows; graveyard #122).
SCORE_FEATURES: tuple[str, ...] = (
    "glacier_v2",        # GLACIER v2 hybrid (pos/neg routed)
    "flare_v1",          # FLARE v1 combined (kept intact: part of the 0.494 stack)
    "flare_v2",          # FLARE v2 combined, formate_equal
    "iceberg_bf",        # ICEBERG backfill (only where GLACIER is missing)
    "ranker_z",          # contrastive ens4 z-score on the molecule's known statistics
    "sp_neural",         # combiner_v2 spectral sum (wave_d_s4 offsets), no prior
    "w13c1_h2",          # W13-C1 v2 H2 (T07 flags)
    "w13c1_h1_bce",      # W13-C1 v2 H1 BCE
    "anacross_pot",      # F7-AnaCross 2-seed potential (strict cross-set exclusion; Tier 3B T>=0.72 for B_tier3b)
    "formula_llr",       # formula LLR (fix3), identical term for known and generated rows of one formula
    "lib_sim",           # library similarity of the row under the condition's visible library (0 for generated)
)
# Scores whose higher value is positive spectral evidence (the monotone `weight >= 0` family).
POSITIVE_EVIDENCE: tuple[str, ...] = ("glacier_v2", "flare_v1", "flare_v2", "iceberg_bf", "ranker_z", "sp_neural",
                                      "w13c1_h2", "anacross_pot", "lib_sim")
# Differences to the known rank-1 row (same scale on both sides, so the difference is like-for-like).
DELTA_FEATURES: tuple[str, ...] = ("glacier_v2", "flare_v2", "w13c1_h2", "anacross_pot", "sp_neural", "formula_llr")
# Generator provenance (0 / mask 0 for known rows).
PROVENANCE_FEATURES: tuple[str, ...] = (
    "parent_modcos",     # modified cosine of the query to the best retrieved parent
    "parent_n_matched",
    "n_routes",
    "min_parent_rank",   # best retrieval rank of a parent that produced the candidate
    "edit_hops",         # 1 or 2
    "gen_h1_z",          # generator's own H1 z (two-hop)
    "gen_h2",            # generator's own MA-1A H2 (two-hop)
)
# Stored on Reach rows but NEVER a model input: the live specialist was fitted in-sample on folds 0-4 (pre-GPU audit
# #157, blocker 3c), so it would carry training-label information into the cluster-disjoint OOF.
EXCLUDED_STORED: tuple[str, ...] = ("specialist_prob",)
# Plug-in generator outputs: masked when absent, so new generators plug in without a model change.
PLUGIN_FEATURES: tuple[str, ...] = ("log_p_editor", "editor_beam_rank", "editor_n_parents", "deriv_prerank_score")
# Known-row context (0 / mask 0 for generated rows).
KNOWN_FEATURES: tuple[str, ...] = ("prior", "known_rank", "promoted_row")

CAND_FEATURES: tuple[str, ...] = (
    SCORE_FEATURES
    + tuple(f"z_{f}" for f in SCORE_FEATURES[:-2])
    + tuple(f"delta_{f}" for f in DELTA_FEATURES)
    + PROVENANCE_FEATURES
    + PLUGIN_FEATURES
    + KNOWN_FEATURES
)

QUERY_FEATURES: tuple[str, ...] = (
    "promoted",                    # any library promotion in the known list
    "known_spectral_margin",       # sp_plus_f(rank 1) - sp_plus_f(rank 2) of the known rows
    "top1_spectral_vs_prior_gap",  # rank of the known top-1 by spectral score alone, minus 1 (log1p)
    "top1_formula_prob",           # softmax over formula LLRs of the shortlist, at the top-1 formula
    "n_known_isomers",             # log1p(# shortlisted rows sharing the top-1 formula)
    "max_parent_modcos",           # best one-hop parent modified cosine (0 when none)
    "n_novel",                     # log1p(# generated candidates in the set)
    "log_neutral_mass",
    "n_spectra",                   # log1p
    "has_pos",
    "has_neg",
    "max_lib_sim",                 # best library similarity of the visible library
)
# Query features derived from spectra (masked in the spectrum-blind ablation).
SPECTRAL_QUERY_FEATURES: tuple[str, ...] = ("promoted", "known_spectral_margin", "top1_spectral_vs_prior_gap",
                                            "max_parent_modcos", "max_lib_sim")

ADDUCTS: tuple[str, ...] = ("<unk>", "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+CH2O2-H]-",
                            "[M-H2O+H]+", "[M+Cl]-", "[M-2H2O+H]+", "[M+C2H3O2]-", "other")
INSTRUMENTS: tuple[str, ...] = ("<unk>", "timsTOF", "other")
CE_BINS: tuple[float, ...] = (10.0, 20.0, 30.0, 40.0, 60.0)  # bucket index 0 = unknown, then <=10, <=20, ..., >60
N_CE_BUCKETS = len(CE_BINS) + 2

FORBIDDEN_INPUTS: frozenset[str] = frozenset({
    "condition", "stratum", "is_truth", "truth_in_set", "truth_in_known", "truth_in_novel", "tanimoto_to_truth",
    "tanimoto_to_truth_eval_only", "cluster_id", "fold", "molecule_id", "dataset", "is_answer", "board_split",
})


def adduct_index(adduct: Any) -> int:
    a = str(adduct or "").strip()
    if not a:
        return 0
    return ADDUCTS.index(a) if a in ADDUCTS else ADDUCTS.index("other")


def instrument_index(inst: Any) -> int:
    s = str(inst or "").strip()
    if not s:
        return 0
    return 1 if s.lower() == "timstof" else 2


def ce_bucket(ce: Any) -> int:
    """0 = unknown; 1..len(CE_BINS)+1 by upper bin edge."""
    try:
        v = float(ce[0] if isinstance(ce, (list, tuple, np.ndarray)) and len(ce) else ce)
    except (TypeError, ValueError, IndexError):
        return 0
    if not math.isfinite(v) or v <= 0:
        return 0
    for i, edge in enumerate(CE_BINS):
        if v <= edge:
            return i + 1
    return len(CE_BINS) + 1


def validate_features(names: Iterable[str]) -> None:
    """Refuse any label, identity or condition column as a model input."""
    bad = sorted(set(names) & FORBIDDEN_INPUTS)
    if bad:
        raise ValueError(f"forbidden model inputs (labels, identities or the evaluation condition): {bad}")


validate_features(CAND_FEATURES)
validate_features(QUERY_FEATURES)


# Generator-specific source names mapped to the placer's source classes (a new generator adds one line here).
SOURCE_ALIASES: dict[str, str] = {"w16_deriv_preranker": "deriv", "neural_editor": "editor"}
# Generator field names mapped to the placer's provenance features.
FIELD_ALIASES: dict[str, str] = {"hops": "edit_hops"}


@dataclass(frozen=True)
class PluginCandidate:
    """One generated candidate from any isolated generator, normalized for the placer.

    Required: key (competition key), smiles, formula_key, source (one of NOVEL_SOURCES). Every score is optional.
    """

    key: str
    smiles: str
    formula_key: int
    source: str
    scores: Mapping[str, float]

    @staticmethod
    def from_mapping(row: Mapping[str, Any]) -> "PluginCandidate":
        src = str(row.get("source", "other"))
        src = SOURCE_ALIASES.get(src, src)
        if src not in NOVEL_SOURCES:
            raise ValueError(f"unknown generator source {src!r}; expected one of {NOVEL_SOURCES}")
        key = str(row.get("key") or "").strip()
        smi = str(row.get("smiles") or "").strip()
        if not key or not smi:
            raise ValueError("a generated candidate needs a key and SMILES")
        known = set(SCORE_FEATURES) | set(PROVENANCE_FEATURES) | set(PLUGIN_FEATURES)
        unknown = sorted(k for k in row if k not in known and k not in ("key", "smiles", "formula_key", "source"))
        bad = sorted(set(unknown) & FORBIDDEN_INPUTS)
        if bad:
            raise ValueError(f"a generator row carries label/identity fields: {bad}")
        row = {**{FIELD_ALIASES[k]: v for k, v in row.items() if k in FIELD_ALIASES and FIELD_ALIASES[k] not in row}, **row}
        scores = {k: float(row[k]) for k in known if k in row and row[k] is not None and _finite(row[k])}
        return PluginCandidate(key=key, smiles=smi, formula_key=int(row.get("formula_key") or 0), source=src,
                               scores=scores)


def _finite(v: Any) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def feature_vector(values: Mapping[str, Any], names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """(values, mask) float32 arrays; a missing or non-finite entry is 0.0 with mask 0."""
    x = np.zeros(len(names), np.float32)
    m = np.zeros(len(names), np.float32)
    for i, n in enumerate(names):
        v = values.get(n)
        if v is not None and _finite(v):
            x[i] = float(v)
            m[i] = 1.0
    return x, m
