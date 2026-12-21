"""The ranking stage's first step (pipeline/docs/ranking-stage-decoupled.md, sections 2 and 6): each molecule's
shortlist, the first SIZE candidates by the ranker's score (the prior, a times the formula fit and b times the
ranker's cosine, on the run's own a, lambda and b: the `ranker` set's for every shipped set, a dev weights file's own
per molecule), with the library rule off; and the centring weights of the fragment, loss and analogue scorers.

The shortlist decides which candidates the scorers of the later steps read. Each of those three scorers is measured
against the shortlisted candidates of the candidate's own formula, and the centring weights say how much each of them
counts in that baseline. A set of weights names its centring (CENTRINGS), the one its weights were fitted with:

  probability  each candidate's probability under the ranker's score, a softmax over the molecule's shortlist. The
               shortlist's score reaches the scorers here. The shipped sets ranker-fragments and
               ranker-fragments-analogues use it (they were fitted and scored with it).
  equal        every shortlisted candidate counts the same: the baseline is the plain mean over the shortlisted
               candidates of the formula. The scorers then read only the spectrum, the structure and which candidates
               are shortlisted (the design's section 3).

Over the shortlisted candidates of one formula the two differ by a constant per scorer, so no order among them
changes. The order can change between formulas, and between a shortlisted candidate and one of the same formula
beyond the shortlist, whose terms are 0. A set without such a scorer (formula-only, ranker, ranker-glacier) needs no
centring, and one without a shortlist scorer no shortlist.
"""
from __future__ import annotations

import numpy as np

from pipeline.isomer_rank import score as S

SIZE = 100  # candidates per molecule; the shipped sets name theirs (weights.COMBINER[name]["shortlist"])
TOP, STRATIFIED = "top", "stratified"
STRATEGIES = {TOP: "each molecule's first n candidates by the ranker's score",
              STRATIFIED: "all annotated candidates (up to max_annotated if set) plus the top n_pubchem PubChem-only candidates per molecule"}
DEFAULT_PUBCHEM = 250
PROBABILITY, EQUAL = "probability", "equal"
CENTRINGS = {PROBABILITY: "each shortlisted candidate weighs its probability under the ranker's score (a softmax over the molecule's shortlist)",
             EQUAL: "each shortlisted candidate weighs the same (a plain mean over the shortlisted candidates of the formula)"}
BEFORE = PROBABILITY  # the centring of every fit and run made before the centring was named (14 November 2026)


def check_strategy(strategy: str) -> str:
    if strategy not in STRATEGIES:
        raise ValueError(f"the shortlist strategy {strategy!r} is not one of {list(STRATEGIES)} (pipeline/isomer_rank/shortlist.py)")
    return strategy


def _parse_int(val, name: str, minimum: int) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} {val!r}: must be an integer >= {minimum}")
    out = int(val)
    if out < minimum:
        raise ValueError(f"{name} {val!r}: must be >= {minimum}")
    return out


def rows(mol: np.ndarray, score: np.ndarray, formula_rank: np.ndarray, n: int = SIZE, first: np.ndarray | None = None,
         adaptive_threshold: int | None = None, large_n: int | None = None,
         annotated: np.ndarray | None = None, annotated_quota: int | None = None) -> np.ndarray:
    """The rows (sorted) of each molecule's first `n` candidates by `score`, ties by the formula's rank and then the
    candidates' order: score.order with the library off. `first` (bool per row, the annotated candidates: stage.py
    --annotated-first) sets those rows before the others whatever their scores (score.ANNOTATED_FIRST_RULE).
    When `adaptive_threshold` and `large_n` are both given, molecules with strictly more than `adaptive_threshold`
    candidates keep `large_n` shortlisted rows instead of `n`.
    When `annotated_quota` (`M >= 1`, requires `annotated` bool array) is given, selects the UNION of each molecule's
    top `cap` overall candidates AND its top `M` annotated candidates (guaranteeing annotated coverage with zero
    PubChem-only eviction)."""
    n = _parse_int(n, "n", 1)
    if (adaptive_threshold is None) != (large_n is None):
        raise ValueError("adaptive_threshold and large_n must be passed together")
    if adaptive_threshold is not None:
        thr = _parse_int(adaptive_threshold, "adaptive_threshold", 1)
        ln = _parse_int(large_n, "large_n", n)
    if annotated_quota is not None:
        aq = _parse_int(annotated_quota, "annotated_quota", 1)
        if annotated is None:
            raise ValueError("annotated_quota requires the annotated boolean array")
    mol_arr = np.asarray(mol, np.int64)
    perm, _ = S.order(mol_arr, score, formula_rank, None, first=first)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, pm)  # pm is sorted by molecule: the first position of each row's molecule
    rank = np.arange(len(perm)) - starts
    if adaptive_threshold is None:
        sel = perm[rank < n]
    elif len(perm) == 0:
        return np.zeros(0, np.int64)
    else:
        n_mol = int(mol_arr.max()) + 1
        cnt = np.bincount(mol_arr, minlength=n_mol)
        cap = np.where(cnt > thr, ln, n)
        sel = perm[rank < cap[pm]]
    if annotated_quota is None or len(perm) == 0:
        return np.sort(sel)
    ann_arr = np.asarray(annotated, bool)
    ann_idx = np.flatnonzero(ann_arr)
    if len(ann_idx) == 0:
        return np.sort(sel)
    sc_arr = np.asarray(score, np.float64)
    fr_arr = np.asarray(formula_rank, np.int64)
    perm_a, _ = S.order(mol_arr[ann_idx], sc_arr[ann_idx], fr_arr[ann_idx], None)
    pm_a = mol_arr[ann_idx[perm_a]]
    starts_a = np.searchsorted(pm_a, pm_a)
    rank_a = np.arange(len(perm_a)) - starts_a
    sel_a = ann_idx[perm_a[rank_a < aq]]
    return np.unique(np.concatenate([sel, sel_a])).astype(np.int64)


def rows_stratified(mol: np.ndarray, score: np.ndarray, formula_rank: np.ndarray, annotated: np.ndarray,
                    n_pubchem: int = DEFAULT_PUBCHEM, all_annotated: bool = True, max_annotated: int | None = None) -> np.ndarray:
    """Stratified shortlist (sorted row indices): selects all annotated candidates per molecule (capped at
    `max_annotated` by `score` descending when set; `all_annotated=False, max_annotated=None` selects 0 annotated
    candidates) PLUS the top `n_pubchem` PubChem-only candidates per molecule by `score` descending, with deterministic
    tie-breaking via `formula_rank` ascending and original row order."""
    mol = np.asarray(mol, np.int64)
    sc = np.asarray(score, np.float64)
    fr = np.asarray(formula_rank, np.int64)
    ann = np.asarray(annotated, bool)
    n_pubchem = int(n_pubchem)
    if n_pubchem < 0:
        raise ValueError(f"n_pubchem {n_pubchem}: must be >= 0")
    if max_annotated is not None:
        max_annotated = int(max_annotated)
        if max_annotated < 0:
            raise ValueError(f"max_annotated {max_annotated}: must be >= 0")
    if len(mol) == 0:
        return np.zeros(0, np.int64)
    ann_idx = np.flatnonzero(ann)
    if len(ann_idx) == 0 or (not all_annotated and max_annotated is None) or max_annotated == 0:
        sel_ann = np.zeros(0, np.int64)
    elif all_annotated and max_annotated is None:
        sel_ann = ann_idx
    else:
        perm_a, _ = S.order(mol[ann_idx], sc[ann_idx], fr[ann_idx], None)
        pm_a = mol[ann_idx[perm_a]]
        starts_a = np.searchsorted(pm_a, pm_a)
        rank_a = np.arange(len(perm_a)) - starts_a
        sel_ann = ann_idx[perm_a[rank_a < max_annotated]]
    pub_idx = np.flatnonzero(~ann)
    if len(pub_idx) == 0 or n_pubchem == 0:
        sel_pub = np.zeros(0, np.int64)
    else:
        perm_p, _ = S.order(mol[pub_idx], sc[pub_idx], fr[pub_idx], None)
        pm_p = mol[pub_idx[perm_p]]
        starts_p = np.searchsorted(pm_p, pm_p)
        rank_p = np.arange(len(perm_p)) - starts_p
        sel_pub = pub_idx[perm_p[rank_p < n_pubchem]]
    return np.sort(np.concatenate([sel_ann, sel_pub])).astype(np.int64)


def probabilities(score: np.ndarray) -> np.ndarray:
    """One molecule's shortlist probabilities: a softmax of the shortlisted candidates' scores, in the order given."""
    s = np.asarray(score, np.float64)
    pi = np.exp(s - s.max())
    pi /= pi.sum()
    return pi


def check_centring(centring: str) -> str:
    if centring not in CENTRINGS:
        raise ValueError(f"the centring {centring!r} is not one of {list(CENTRINGS)} (pipeline/isomer_rank/shortlist.py)")
    return centring


def molecule_centre(score: np.ndarray, centring: str) -> np.ndarray:
    """One molecule's centring weights over its shortlisted candidates (`score`: their ranker scores, in order)."""
    if check_centring(centring) == EQUAL:
        return np.ones(len(score))
    return probabilities(score)


def centring_weights(mol: np.ndarray, short: np.ndarray, score: np.ndarray, centring: str = PROBABILITY) -> np.ndarray:
    """The centring weights of the fragment, loss and analogue scorers, one per shortlisted row (aligned with `short`,
    sorted), each molecule's over its shortlisted rows in row order: the `centring` of CENTRINGS (the probability
    centring reads the ranker's score `score`; the equal centring reads nothing)."""
    check_centring(centring)
    mol = np.asarray(mol, np.int64)
    out = np.empty(len(short))
    if len(short) == 0:
        return out
    if centring == EQUAL:
        return np.ones(len(short))
    m_of = mol[short]
    bounds = np.flatnonzero(np.r_[True, m_of[1:] != m_of[:-1], True])
    for i in range(len(bounds) - 1):
        out[bounds[i]:bounds[i + 1]] = probabilities(np.asarray(score)[short[bounds[i]:bounds[i + 1]]])
    return out


def apply_zero_prior_probe(
    *,
    out_dir,
    molecules: list[str],
    mol: np.ndarray,
    keys,
    short_base: np.ndarray,
    sw: dict,
    formula_llr: np.ndarray,
    formula_rank: np.ndarray,
    cos: np.ndarray | None,
    k: int,
    adaptive_threshold: int | None = None,
    large_n: int | None = None,
    log=print,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Probe 2 (`preshortlist-rescues-only`): save `S_base` to `base_shortlist_keys.parquet` and select `S_zero_prior`
    ranked strictly by `a * formula_llr + b * cosine` with ZERO prior, ZERO npflag, ZERO npobt."""
    from pathlib import Path
    import pyarrow as pa
    import pyarrow.parquet as pq

    mol_names = np.asarray(molecules, dtype=object)
    base_tbl = pa.table({
        "molecule_id": pa.array(mol_names[mol[short_base]].tolist() if len(short_base) else [], type=pa.string()),
        "key": keys.take(pa.array(short_base, type=pa.int64())) if len(short_base) else pa.array([], type=pa.string()),
    })
    pq.write_table(base_tbl, Path(out_dir) / "base_shortlist_keys.parquet")
    s1_zp = S.per_row(sw["a"], mol) * np.asarray(formula_llr, np.float64)
    if cos is not None:
        s1_zp = s1_zp + S.per_row(sw["b"], mol) * np.asarray(cos, np.float64)
    short_zp = rows(
        mol, s1_zp, formula_rank, k, first=None,
        adaptive_threshold=adaptive_threshold, large_n=large_n, annotated=None, annotated_quota=None,
    )
    base_mask = np.zeros(len(mol), dtype=bool)
    base_mask[short_base] = True
    n_net_new = int((~base_mask[short_zp]).sum())
    info = {
        "base_shortlist_file": "base_shortlist_keys.parquet",
        "base_shortlist_rows": int(len(short_base)),
        "zero_prior_shortlist_rows": int(len(short_zp)),
        "net_new_rows": n_net_new,
    }
    log(
        f"  shortlist_zero_prior_probe: saved S_base ({len(short_base):,} rows) to base_shortlist_keys.parquet; "
        f"selected S_zero_prior ({len(short_zp):,} rows, {n_net_new:,} net-new outside S_base); "
        "deep_reach & library promotion disabled"
    )
    return short_zp, s1_zp, info


def finalize_zero_prior_probe_scores(s: dict, prior: np.ndarray, short: np.ndarray, n_rows: int) -> np.ndarray:
    """Keep only `short` (`S_zero_prior`) ranked by exact zero-prior `score - prior`, setting `prior = 0`."""
    zero_sp = np.asarray(s["score"], dtype=np.float64) - np.asarray(prior, dtype=np.float64)
    in_short = np.zeros(n_rows, dtype=bool)
    in_short[short] = True
    s["score"] = np.where(in_short, zero_sp, float("-inf"))
    s["prior"] = np.zeros_like(prior)
    return s["prior"]
