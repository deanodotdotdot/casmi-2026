"""Variance-Safe, Rank-Calibrated Level-2 Meta-Reranker (0-CU Forensic Track).

Self-contained pure-NumPy runtime module (ZERO imports from `pipeline.results.*`, `legacy-pipeline`,
`torch`, `sklearn`, `xgboost`, or `lightgbm` at runtime — safe to bundle directly into Kaggle offline
`code.zip`). Optional training helpers import `scipy`/`sklearn`/`xgboost` lazily inside fit functions.

Hard safety invariants (preventing the Nov 18 `-0.039` spectral-shrinkage collapse):
  1. ZERO database-prior or identity features: strict forbidden-column & forbidden-substring guard
     rejects any molecule/candidate identity, annotation, NP-score, PubMed, taxonomy, or prior column.
     All database priors (`prior`, `pop`, `np_annotated`, `np_pubchem_only`, `npflag`, `npobt`,
     `q=1/3`, `a * formula_llr`) stay 100% FROZEN.
  2. EXACT 0% spectral-weight shrinkage: dev-locked variance renormalization enforces
     `mean_m std(new_spectral_m) == mean_m std(base_spectral_m)` so spectral evidence never shrinks
     relative to database priors.
  3. Shortlist-mean preservation (`preserve_shortlist_mean=True`): adds a per-molecule constant shift
     matching the baseline shortlist spectral mean, keeping within-shortlist ordering untouched while
     protecting the shortlist-vs-non-shortlist score boundary.
  4. Three pure-NumPy offline JSON model families (`format_version = "meta_reranker/v1"`):
     - `calibrated_linear_vp`: L2-regularized linear model over within-molecule calibrated
       (z-score + reciprocal-rank + gap-to-max) per-checkpoint & per-channel spectral features.
     - `residual_gbdt_vp`: variance-locked linear backbone + shallow heavily-regularized JSON-tree
       ensemble (`max_depth <= 3, min_child_samples >= 100`) capturing cross-model consensus and
       adduct/spectrum-context interactions in pure vectorized NumPy.
     - `residual_mlp_vp`: variance-locked linear backbone + compact 1-hidden-layer residual MLP
       evaluated in pure NumPy.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from clean.adducts import norm_adduct

FORMAT_VERSION = "meta_reranker/v1"
FAMILIES: tuple[str, ...] = ("calibrated_linear_vp", "residual_gbdt_vp", "residual_mlp_vp")
REGIMES: tuple[str, ...] = ("pos_mh", "pos_na_k", "pos_other", "neg_mh", "neg_other")
REGIME_SET: frozenset[str] = frozenset(REGIMES)
NA_K_ADDUCTS: frozenset[str] = frozenset({"[M+Na]+", "[M+K]+"})

FORBIDDEN_COLUMNS: frozenset[str] = frozenset({
    "smiles", "glacier_smiles", "key", "molecule_key", "metric_key", "inchikey", "inchi_key",
    "molecule_id", "case_id", "component_id", "annotated", "is_annotated", "obtainable",
    "np_score", "np_value", "np_share", "npflag", "npobt", "pubmed", "pmid_count",
    "patent_count", "n_taxa", "coconut", "in_coconut", "in_taxonomy", "in_pathway",
    "in_pubchemlite", "in_chebi", "in_norman", "chebi_id", "drugbank", "hmdb", "kegg",
    "lipidmaps", "metabolights", "metabolomics_workbench", "in_library", "pubchem_only",
    "in_pubchem", "prior", "prior_total", "dataset", "dataset_id", "fold", "scaffold_fold",
    "is_answer", "answer", "trained_on", "pfs", "score_release", "orig_row",
})

FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "smiles", "inchikey", "inchi_key", "annotated", "obtainable",
    "np_score", "np_share", "np_value", "npflag", "npobt",
    "pubmed", "pmid", "patent", "coconut", "prior", "dataset",
    "fold", "is_answer", "trained_on", "pubchem", "taxa", "taxonomy",
    "drugbank", "hmdb", "kegg", "chebi", "lipidmaps", "metabolights",
    "norman", "in_library",
)


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_feature_names(columns: Iterable[str]) -> list[str]:
    """Enforce the strict zero-identity feature contract.

    Raises `ValueError` if ANY feature name matches a forbidden identity, metadata, split, target,
    or database/documentation prior column name or substring.
    """
    cols = [str(c) for c in columns]
    if not cols:
        raise ValueError("meta_reranker feature list must be non-empty")
    if len(set(cols)) != len(cols):
        raise ValueError(f"meta_reranker feature list contains duplicates: {cols}")
    bad: list[str] = []
    for c in cols:
        low = c.strip().lower()
        if (
            low in FORBIDDEN_COLUMNS
            or low == "key"
            or low.endswith("_key")
            or any(tok in low for tok in FORBIDDEN_SUBSTRINGS)
        ):
            bad.append(c)
    if bad:
        raise ValueError(f"Forbidden identity/prior/metadata feature(s) in meta_reranker: {bad}")
    return cols


def _parse_finite_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} {val!r}: boolean is not allowed")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} {val!r}: must be a finite float") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} {val!r}: must be a finite float")
    return out


# ---------------------------------------------------------------------------------------------------
# Within-molecule statistics & rank-calibrated transforms (pure vectorized NumPy)
# ---------------------------------------------------------------------------------------------------

def per_molecule_std(values: np.ndarray, mol_short: np.ndarray, n_molecules: int) -> np.ndarray:
    """Sample std (`ddof=1`) per molecule over finite shortlist rows (`NaN` for < 2 finite rows)."""
    v = np.asarray(values, dtype=np.float64)
    m = np.asarray(mol_short, dtype=np.int64)
    out = np.full(int(n_molecules), np.nan, dtype=np.float64)
    fin = np.isfinite(v)
    if not fin.any():
        return out
    mf, vf = m[fin], v[fin]
    cnt = np.bincount(mf, minlength=int(n_molecules)).astype(np.float64)
    ok = cnt >= 2.0
    if not ok.any():
        return out
    mu = np.bincount(mf, weights=vf, minlength=int(n_molecules)) / np.maximum(cnt, 1.0)
    diff = vf - mu[mf]
    var = np.bincount(mf, weights=diff * diff, minlength=int(n_molecules)) / np.maximum(cnt - 1.0, 1.0)
    out[ok] = np.sqrt(np.maximum(var[ok], 0.0))
    return out


def within_mol_zscore(
    values: np.ndarray,
    mol_short: np.ndarray,
    n_molecules: int,
    *,
    clip: float = 5.0,
) -> np.ndarray:
    """Within-molecule z-score over finite rows (clipped to `[-clip, clip]`; `0.0` where NaN or constant)."""
    v = np.asarray(values, dtype=np.float64)
    m = np.asarray(mol_short, dtype=np.int64)
    out = np.zeros(len(v), dtype=np.float64)
    fin = np.isfinite(v)
    if not fin.any():
        return out
    mf, vf = m[fin], v[fin]
    cnt = np.bincount(mf, minlength=int(n_molecules)).astype(np.float64)
    mu = np.bincount(mf, weights=vf, minlength=int(n_molecules)) / np.maximum(cnt, 1.0)
    diff = vf - mu[mf]
    var = np.bincount(mf, weights=diff * diff, minlength=int(n_molecules)) / np.maximum(cnt - 1.0, 1.0)
    sd = np.sqrt(np.maximum(var, 0.0))
    ok = (cnt >= 2.0) & (sd > 1e-12)
    z = np.where(ok[mf], diff / np.where(ok[mf], sd[mf], 1.0), 0.0)
    if clip > 0.0:
        z = np.clip(z, -float(clip), float(clip))
    out[fin] = z
    return out


def within_mol_gap_to_max(
    values: np.ndarray,
    mol_short: np.ndarray,
    n_molecules: int,
) -> np.ndarray:
    """Within-molecule `values - max_m(values)` (`<= 0`; `0.0` where NaN)."""
    v = np.asarray(values, dtype=np.float64)
    m = np.asarray(mol_short, dtype=np.int64)
    out = np.zeros(len(v), dtype=np.float64)
    fin = np.isfinite(v)
    if not fin.any():
        return out
    mx = np.full(int(n_molecules), -np.inf, dtype=np.float64)
    np.maximum.at(mx, m[fin], v[fin])
    out[fin] = v[fin] - mx[m[fin]]
    return out


def within_mol_rrf(
    values: np.ndarray,
    mol_short: np.ndarray,
    n_molecules: int,
    *,
    rr_k: float = 10.0,
    ascending: bool = False,
) -> np.ndarray:
    """Tie-safe within-molecule reciprocal rank `1 / (avg_rank + rr_k)` (`0.0` where NaN).

    By default ranks descending (largest value gets rank 1 -> `1 / (1 + rr_k)`).
    Pass `ascending=True` for lower-is-better channels such as `glacier_rev_miss`.
    """
    v = np.asarray(values, dtype=np.float64)
    m = np.asarray(mol_short, dtype=np.int64)
    out = np.zeros(len(v), dtype=np.float64)
    fin_idx = np.flatnonzero(np.isfinite(v))
    if len(fin_idx) == 0:
        return out
    mf = m[fin_idx]
    vf = v[fin_idx] if ascending else -v[fin_idx]
    order = np.lexsort((vf, mf))
    sm = mf[order]
    sv = vf[order]
    n_fin = len(sm)
    # Segment starts for each molecule
    mol_starts = np.flatnonzero(np.r_[True, sm[1:] != sm[:-1]])
    pos_in_mol = np.arange(n_fin, dtype=np.float64) - np.repeat(
        mol_starts, np.diff(np.r_[mol_starts, n_fin])
    )
    # Tie-safe average rank for equal (mol, value) runs
    tie_starts = np.flatnonzero(np.r_[True, (sm[1:] != sm[:-1]) | (sv[1:] != sv[:-1])])
    tie_ends = np.r_[tie_starts[1:], n_fin]
    tie_lens = tie_ends - tie_starts
    avg_pos = pos_in_mol[tie_starts] + 0.5 * (tie_lens - 1.0)
    avg_rank = np.repeat(avg_pos, tie_lens) + 1.0  # 1-indexed
    rr = 1.0 / (avg_rank + float(rr_k))
    out[fin_idx[order]] = rr
    return out


def formula_top2_margin(
    formula_llr: np.ndarray,
    formula_key: np.ndarray,
    mol_short: np.ndarray,
    n_molecules: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(formula_llr_gap, formula_margin_top2, is_top_formula)` per shortlist row."""
    fllr = np.nan_to_num(np.asarray(formula_llr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    fkey = np.asarray(formula_key, dtype=np.uint64)
    m = np.asarray(mol_short, dtype=np.int64)
    n = len(fllr)
    gap = np.zeros(n, dtype=np.float64)
    margin = np.zeros(n, dtype=np.float64)
    is_top = np.zeros(n, dtype=np.float64)
    if n == 0:
        return gap, margin, is_top

    mx = np.full(int(n_molecules), -np.inf, dtype=np.float64)
    np.maximum.at(mx, m, fllr)
    gap = np.clip(fllr - mx[m], -25.0, 0.0)
    is_top = (gap >= -1e-9).astype(np.float64)

    # Distinct formula top-1 minus top-2 margin per molecule
    order = np.argsort(m, kind="stable")
    sm = m[order]
    sf = fllr[order]
    sk = fkey[order]
    starts = np.flatnonzero(np.r_[True, sm[1:] != sm[:-1]])
    ends = np.r_[starts[1:], n]
    mol_margin = np.full(int(n_molecules), 10.0, dtype=np.float64)
    for s, e in zip(starts.tolist(), ends.tolist()):
        mc = int(sm[s])
        # Deduplicate formula_key within this molecule
        uk, inv = np.unique(sk[s:e], return_inverse=True)
        if len(uk) < 2:
            mol_margin[mc] = 10.0  # single formula -> high confidence
        else:
            f_max = np.full(len(uk), -np.inf, dtype=np.float64)
            np.maximum.at(f_max, inv, sf[s:e])
            f_max.sort()
            mol_margin[mc] = float(np.clip(f_max[-1] - f_max[-2], 0.0, 10.0))
    margin = mol_margin[m]
    return gap, margin, is_top


def classify_regime(adducts: Iterable[str | None]) -> str:
    """Spectrum-only 5-regime classification matching `spectral_combiner_v2.classify_regime`."""
    ads: set[str] = set()
    for raw in adducts:
        if raw is None:
            continue
        s = str(raw).strip()
        if not s:
            continue
        na = norm_adduct(s)
        ads.add(na if na else s)
    if not ads:
        return "pos_mh"
    if "[M+H]+" in ads:
        return "pos_mh"
    if "[M-H]-" in ads:
        return "neg_mh"
    if ads <= NA_K_ADDUCTS:
        return "pos_na_k"
    if any(a.endswith("+") for a in ads):
        return "pos_other"
    if any(a.endswith("-") for a in ads):
        return "neg_other"
    return "pos_mh"


def extract_query_context(spectra: Mapping[str, Any], n_molecules: int) -> dict[str, np.ndarray]:
    """Extract pure spectrum-only query context arrays (length `n_molecules`): `regimes`,
    `log1p_n_peaks` (`log1p(mean_peaks_across_all_spectra)`), `log1p_n_spectra` (`log1p(n_spectra)`),
    and `query_entropy` (mean natural-log Shannon entropy across all spectra). Offline trainers MUST
    call this exact helper (never substitute external feature tables) to guarantee 0.0 train/serve skew."""
    n_mol = int(n_molecules)
    smol = np.asarray(spectra.get("mol", np.zeros(0, np.int64)), dtype=np.int64)
    off = np.asarray(spectra.get("off", np.zeros(1, np.int64)), dtype=np.int64)
    it = np.asarray(spectra.get("it", np.zeros(0, np.float64)), dtype=np.float64)
    adducts = spectra.get("adduct", [])

    n_spec = np.zeros(n_mol, dtype=np.float64)
    sum_peaks = np.zeros(n_mol, dtype=np.float64)
    sum_ent = np.zeros(n_mol, dtype=np.float64)
    by_mol_ads: list[list[str]] = [[] for _ in range(n_mol)]

    for i in range(len(smol)):
        mc = int(smol[i])
        if not (0 <= mc < n_mol):
            continue
        by_mol_ads[mc].append(adducts[i])
        a, b = int(off[i]), int(off[i + 1])
        npk = max(b - a, 0)
        n_spec[mc] += 1.0
        sum_peaks[mc] += float(npk)
        if npk > 0:
            p = it[a:b]
            s = float(p.sum())
            if s > 0.0:
                pn = p / s
                pn = pn[pn > 0.0]
                sum_ent[mc] += float(-np.sum(pn * np.log(pn)))

    mean_peaks = sum_peaks / np.maximum(n_spec, 1.0)
    mean_ent = sum_ent / np.maximum(n_spec, 1.0)
    regimes = [classify_regime(ads) for ads in by_mol_ads]
    return {
        "regimes": regimes,
        "log1p_n_peaks": np.log1p(mean_peaks),
        "log1p_n_spectra": np.log1p(n_spec),
        "query_entropy": mean_ent,
    }


# ---------------------------------------------------------------------------------------------------
# Feature builder (strictly zero-identity, rank-calibrated + cross-model consensus)
# ---------------------------------------------------------------------------------------------------

def build_meta_features(
    *,
    mol_short: np.ndarray,
    n_molecules: int,
    ranker_parts: Mapping[str, np.ndarray],
    ranker_names: Sequence[str],
    glacier_hybrid: np.ndarray | None = None,
    glacier_rich: Mapping[str, np.ndarray] | None = None,
    flare_v1: np.ndarray | None = None,
    flare_v2: np.ndarray | None = None,
    frag: np.ndarray | None = None,
    loss: np.ndarray | None = None,
    ana: np.ndarray | None = None,
    iceberg: np.ndarray | None = None,
    formula_llr: np.ndarray | None = None,
    formula_key: np.ndarray | None = None,
    regimes: Sequence[str] | None = None,
    query_ctx: Mapping[str, np.ndarray] | None = None,
    lib_sim: np.ndarray | None = None,
    include_rich_glacier: bool = True,
    include_library: bool = False,
    rr_k: float = 10.0,
) -> tuple[np.ndarray, list[str]]:
    """Build deterministic zero-identity feature matrix `(S, F)` and validated `feature_names`."""
    m = np.asarray(mol_short, dtype=np.int64)
    n = len(m)
    n_mol = int(n_molecules)
    feats: dict[str, np.ndarray] = {}

    def _arr_or_nan(x: np.ndarray | None) -> np.ndarray:
        if x is None:
            return np.full(n, np.nan, dtype=np.float64)
        a = np.asarray(x, dtype=np.float64)
        if a.shape != (n,):
            raise ValueError(f"feature input length mismatch: expected {n}, got {a.shape}")
        return a

    # 1. Per-checkpoint contrastive rankers + calibrated z-mean + checkpoint disagreement
    ckpt_z_list: list[np.ndarray] = []
    ckpt_rr_list: list[np.ndarray] = []
    ckpt_raw_list: list[np.ndarray] = []
    for rn in ranker_names:
        raw = _arr_or_nan(ranker_parts.get(rn))
        z = within_mol_zscore(raw, m, n_mol)
        rr = within_mol_rrf(raw, m, n_mol, rr_k=rr_k)
        gap = within_mol_gap_to_max(raw, m, n_mol)
        feats[f"rk_{rn}_z"] = z
        feats[f"rk_{rn}_rr"] = rr
        feats[f"rk_{rn}_gap"] = np.clip(gap, -2.0, 0.0)
        ckpt_z_list.append(z)
        ckpt_rr_list.append(rr)
        ckpt_raw_list.append(np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0))

    rk_z_stack = np.stack(ckpt_z_list, axis=0)
    rk_zmean_raw = np.mean(rk_z_stack, axis=0)
    rk_zmean_z = within_mol_zscore(rk_zmean_raw, m, n_mol)
    rk_zmean_rr = within_mol_rrf(rk_zmean_raw, m, n_mol, rr_k=rr_k)
    rk_zmean_gap = within_mol_gap_to_max(rk_zmean_raw, m, n_mol)
    rk_ckpt_std = np.std(rk_z_stack, axis=0) if len(ckpt_z_list) > 1 else np.zeros(n, dtype=np.float64)
    feats["rk_zmean_z"] = rk_zmean_z
    feats["rk_zmean_rr"] = rk_zmean_rr
    feats["rk_zmean_gap"] = np.clip(rk_zmean_gap, -5.0, 0.0)
    feats["rk_ckpt_std"] = rk_ckpt_std
    feats["rk_raw_mean"] = np.mean(np.stack(ckpt_raw_list, axis=0), axis=0)

    # 2. GLACIER (hybrid + optional rich cos/ent/fwd_cov/rev_miss) + ICEBERG backfill
    g_raw = _arr_or_nan(glacier_hybrid)
    g_present = np.isfinite(g_raw).astype(np.float64)
    g_z = within_mol_zscore(g_raw, m, n_mol)
    g_rr = within_mol_rrf(g_raw, m, n_mol, rr_k=rr_k)
    g_gap = within_mol_gap_to_max(g_raw, m, n_mol)
    feats["glacier_present"] = g_present
    feats["glacier_raw"] = np.nan_to_num(g_raw, nan=0.0, posinf=0.0, neginf=0.0)
    feats["glacier_z"] = g_z
    feats["glacier_rr"] = g_rr
    feats["glacier_gap"] = np.clip(g_gap, -1.0, 0.0)

    if include_rich_glacier:
        rich = glacier_rich or {}
        for cname, asc in (
            ("glacier_cos", False),
            ("glacier_ent", False),
            ("glacier_fwd_cov", False),
            ("glacier_rev_miss", True),
        ):
            r_arr = _arr_or_nan(rich.get(cname))
            r_z = within_mol_zscore(r_arr, m, n_mol)
            if asc:
                r_z = -r_z  # higher is always better in *_z
            feats[f"{cname}_raw"] = np.nan_to_num(r_arr, nan=0.0, posinf=0.0, neginf=0.0)
            feats[f"{cname}_z"] = r_z
            feats[f"{cname}_rr"] = within_mol_rrf(r_arr, m, n_mol, rr_k=rr_k, ascending=asc)

    # 3. FLARE v1 & FLARE v2
    f1_raw = _arr_or_nan(flare_v1)
    f1_pres = np.isfinite(f1_raw).astype(np.float64)
    f1_z = within_mol_zscore(f1_raw, m, n_mol)
    f1_rr = within_mol_rrf(f1_raw, m, n_mol, rr_k=rr_k)
    f1_gap = within_mol_gap_to_max(f1_raw, m, n_mol)
    feats["flare_v1_z"] = f1_z
    feats["flare_v1_rr"] = f1_rr
    feats["flare_v1_gap"] = np.clip(f1_gap, -2.0, 0.0)

    f2_raw = _arr_or_nan(flare_v2)
    f2_pres = np.isfinite(f2_raw).astype(np.float64)
    f2_z = within_mol_zscore(f2_raw, m, n_mol)
    f2_rr = within_mol_rrf(f2_raw, m, n_mol, rr_k=rr_k)
    f2_gap = within_mol_gap_to_max(f2_raw, m, n_mol)
    feats["flare_v2_z"] = f2_z
    feats["flare_v2_rr"] = f2_rr
    feats["flare_v2_gap"] = np.clip(f2_gap, -2.0, 0.0)
    feats["flare_v2_minus_v1_z"] = f2_z - f1_z

    # 4. Fragment, loss (non-negative evidence), analogue, ICEBERG
    for cname, arr in (("frag", frag), ("loss", loss), ("ana", ana)):
        a = _arr_or_nan(arr)
        feats[f"{cname}_raw"] = np.clip(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
        feats[f"{cname}_z"] = within_mol_zscore(a, m, n_mol)
        feats[f"{cname}_rr"] = within_mol_rrf(a, m, n_mol, rr_k=rr_k)

    ice_raw = _arr_or_nan(iceberg)
    ice_pres = np.isfinite(ice_raw).astype(np.float64)
    ice_z = within_mol_zscore(ice_raw, m, n_mol)
    ice_rr = within_mol_rrf(ice_raw, m, n_mol, rr_k=rr_k)
    ice_backfill_active = ((1.0 - g_present) * ice_pres).astype(np.float64)
    feats["iceberg_z"] = ice_z
    feats["iceberg_rr"] = ice_rr
    feats["iceberg_backfill_active"] = ice_backfill_active
    feats["sim_unified_z"] = np.where(g_present > 0.5, g_z, np.where(ice_pres > 0.5, ice_z, 0.0))
    feats["sim_unified_rr"] = np.where(g_present > 0.5, g_rr, np.where(ice_pres > 0.5, ice_rr, 0.0))

    # 5. Cross-model consensus interactions (active-channel masked)
    # 4 core modalities: ranker_zmean, unified simulator (GLACIER or ICEBERG backfill), FLARE v1, FLARE v2
    sim_pres = np.maximum(g_present, ice_pres)
    rk_pres = np.ones(n, dtype=np.float64)
    mod_z = np.stack([rk_zmean_z, feats["sim_unified_z"], f1_z, f2_z], axis=0)
    mod_rr = np.stack([rk_zmean_rr, feats["sim_unified_rr"], f1_rr, f2_rr], axis=0)
    mod_p = np.stack([rk_pres, sim_pres, f1_pres, f2_pres], axis=0)
    n_act = np.maximum(np.sum(mod_p, axis=0), 1.0)
    cons_z_mean = np.sum(mod_z * mod_p, axis=0) / n_act
    cons_z_var = np.sum(((mod_z - cons_z_mean[None, :]) ** 2) * mod_p, axis=0) / n_act
    cons_z_std = np.sqrt(np.maximum(cons_z_var, 0.0))
    cons_rr_mean = np.sum(mod_rr * mod_p, axis=0) / n_act
    cons_rr_max = np.max(np.where(mod_p > 0.5, mod_rr, -1.0), axis=0)
    cons_rr_min = np.min(np.where(mod_p > 0.5, mod_rr, 2.0), axis=0)
    cons_rr_min = np.where(cons_rr_min > 1.5, 0.0, cons_rr_min)
    cons_rr_max = np.where(cons_rr_max < 0.0, 0.0, cons_rr_max)

    flare_mean_z = (f1_z * f1_pres + f2_z * f2_pres) / np.maximum(f1_pres + f2_pres, 1.0)
    feats["consensus_z_mean"] = cons_z_mean
    feats["consensus_z_std"] = cons_z_std
    feats["consensus_rr_mean"] = cons_rr_mean
    feats["consensus_rr_max"] = cons_rr_max
    feats["consensus_rr_min"] = cons_rr_min
    feats["glacier_z_x_flare_z"] = np.clip(feats["sim_unified_z"] * flare_mean_z, -9.0, 9.0)
    feats["ranker_z_x_glacier_z"] = np.clip(rk_zmean_z * feats["sim_unified_z"], -9.0, 9.0)
    feats["ranker_z_x_flare_z"] = np.clip(rk_zmean_z * flare_mean_z, -9.0, 9.0)

    # 6. Formula posterior margin & spectrum-only adduct/query context
    if formula_llr is not None and formula_key is not None:
        f_gap, f_margin, f_top = formula_top2_margin(formula_llr, formula_key, m, n_mol)
    else:
        f_gap = np.zeros(n, dtype=np.float64)
        f_margin = np.full(n, 10.0, dtype=np.float64)
        f_top = np.ones(n, dtype=np.float64)
    feats["formula_llr_gap"] = f_gap
    feats["formula_margin_top2"] = f_margin
    feats["is_top_formula"] = f_top

    reg_list = list(regimes) if regimes is not None else ["pos_mh"] * n_mol
    reg_arr = np.array([reg_list[i] for i in m.tolist()], dtype=object) if n else np.zeros(0, dtype=object)
    for r in REGIMES:
        feats[f"regime_{r}"] = (reg_arr == r).astype(np.float64)

    qctx = query_ctx or {}
    for qname, default_val in (("log1p_n_peaks", 2.5), ("log1p_n_spectra", 0.693), ("query_entropy", 1.5)):
        qarr = qctx.get(qname)
        if qarr is not None and len(qarr) == n_mol:
            feats[qname] = np.asarray(qarr, dtype=np.float64)[m]
        else:
            feats[qname] = np.full(n, default_val, dtype=np.float64)

    # 7. Optional continuous library signal (strictly opt-in)
    if include_library:
        ls = _arr_or_nan(lib_sim)
        ls_fin = np.isfinite(ls)
        ls_clean = np.where(ls_fin, np.clip(ls, 0.0, 1.0), 0.0)
        feats["lib_sim_excess"] = np.maximum(0.0, ls_clean - 0.45)
        feats["lib_gap_to_max"] = within_mol_gap_to_max(np.where(ls_fin, ls_clean, np.nan), m, n_mol)
        feats["has_lib_hit"] = (ls_clean >= 0.45).astype(np.float64)

    fnames = validate_feature_names(list(feats.keys()))
    X = np.column_stack([feats[c] for c in fnames]) if n else np.zeros((0, len(fnames)), dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, fnames


# ---------------------------------------------------------------------------------------------------
# Pure-NumPy model evaluators (Linear, JSON-Tree GBDT, Residual MLP)
# ---------------------------------------------------------------------------------------------------

def eval_json_trees(trees: Sequence[Mapping[str, Any]], X: np.ndarray) -> np.ndarray:
    """Evaluate compact JSON decision trees in pure vectorized NumPy (supports `max_depth <= 6`, NaN-safe)."""
    n = X.shape[0]
    out = np.zeros(n, dtype=np.float64)
    if n == 0 or not trees:
        return out
    for t in trees:
        feat = np.asarray(t["feature"], dtype=np.int64)
        thresh = np.asarray(t["threshold"], dtype=np.float64)
        left = np.asarray(t["left"], dtype=np.int64)
        right = np.asarray(t["right"], dtype=np.int64)
        val = np.asarray(t["value"], dtype=np.float64)
        miss_left = np.asarray(t.get("missing_go_left", np.ones(len(feat), dtype=bool)), dtype=bool)
        weight = float(t.get("weight", 1.0))
        strict_less = bool(t.get("strict_less", False))
        f32_cmp = bool(t.get("float32_cmp", False))

        node = np.zeros(n, dtype=np.int64)
        # Depth bound prevents infinite loops even on corrupted files
        for _ in range(len(feat) + 1):
            f_idx = feat[node]
            active = f_idx >= 0
            if not active.any():
                break
            act_rows = np.flatnonzero(active)
            act_nodes = node[act_rows]
            x_val = X[act_rows, f_idx[act_rows]]
            thr_val = thresh[act_nodes]
            if f32_cmp:
                x_cmp = x_val.astype(np.float32)
                t_cmp = thr_val.astype(np.float32)
                cond = (x_cmp < t_cmp) if strict_less else (x_cmp <= t_cmp)
            else:
                cond = (x_val < thr_val) if strict_less else (x_val <= thr_val)
            go_left = np.where(np.isnan(x_val), miss_left[act_nodes], cond)
            node[act_rows] = np.where(go_left, left[act_nodes], right[act_nodes])
        out += weight * val[node]
    return out


def eval_residual_mlp(mlp: Mapping[str, Any], X_scaled: np.ndarray) -> np.ndarray:
    """Evaluate a 1-hidden-layer tanh residual MLP in pure NumPy."""
    if X_scaled.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    W1 = np.asarray(mlp["W1"], dtype=np.float64)
    b1 = np.asarray(mlp["b1"], dtype=np.float64)
    w2 = np.asarray(mlp["w2"], dtype=np.float64)
    b2 = float(mlp.get("b2", 0.0))
    h = np.tanh(X_scaled @ W1 + b1)
    return h @ w2 + b2


# ---------------------------------------------------------------------------------------------------
# Config validation, serialization, and variance-locked runtime scoring
# ---------------------------------------------------------------------------------------------------

def validate_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly validate a `meta_reranker/v1` JSON artifact (zero-identity guard + finite params)."""
    if not isinstance(cfg, Mapping):
        raise ValueError("meta_reranker config must be a JSON object")
    ver = str(cfg.get("format_version", ""))
    if ver != FORMAT_VERSION:
        raise ValueError(f"unsupported meta_reranker format_version {ver!r} (expected {FORMAT_VERSION!r})")
    family = str(cfg.get("family", ""))
    if family not in FAMILIES:
        raise ValueError(f"unsupported meta_reranker family {family!r} (one of {FAMILIES})")

    feature_names = validate_feature_names(cfg.get("feature_names") or ())
    d = len(feature_names)
    ranker_names = [str(r) for r in (cfg.get("ranker_names") or ())]
    if not ranker_names:
        raise ValueError("meta_reranker 'ranker_names' must be a non-empty list")

    mu = np.asarray(cfg.get("scaler_mean", np.zeros(d)), dtype=np.float64)
    sd = np.asarray(cfg.get("scaler_std", np.ones(d)), dtype=np.float64)
    if mu.shape != (d,) or sd.shape != (d,) or not (np.isfinite(mu).all() and np.isfinite(sd).all()):
        raise ValueError("meta_reranker scaler_mean / scaler_std must be finite length-D arrays")
    if (sd <= 0.0).any():
        raise ValueError("meta_reranker scaler_std must be strictly positive")

    lin_w = np.asarray(cfg.get("linear_weights", np.zeros(d)), dtype=np.float64)
    if lin_w.shape != (d,) or not np.isfinite(lin_w).all():
        raise ValueError("meta_reranker linear_weights must be a finite length-D array")

    target_std = _parse_finite_float(cfg.get("target_spectral_std"), "target_spectral_std")
    if target_std <= 0.0:
        raise ValueError(f"target_spectral_std={target_std} must be > 0")
    global_renorm = _parse_finite_float(cfg.get("global_renorm"), "global_renorm")
    if global_renorm <= 0.0:
        raise ValueError(f"global_renorm={global_renorm} must be > 0")
    residual_alpha = _parse_finite_float(cfg.get("residual_alpha", 1.0), "residual_alpha")
    use_base_backbone = bool(cfg.get("use_base_backbone", False))
    backbone_weight = _parse_finite_float(cfg.get("backbone_weight", 1.0 if use_base_backbone else 0.0), "backbone_weight")

    trees = list(cfg.get("trees") or [])
    if family == "residual_gbdt_vp":
        if not trees:
            raise ValueError("residual_gbdt_vp requires non-empty 'trees'")
        for ti, t in enumerate(trees):
            f_arr = np.asarray(t["feature"], dtype=np.int64)
            if f_arr.ndim != 1 or len(f_arr) == 0:
                raise ValueError(f"tree[{ti}] has empty/invalid 'feature' array")
            if (f_arr >= d).any():
                raise ValueError(f"tree[{ti}] references feature index >= {d}")

    mlp = cfg.get("mlp")
    if family == "residual_mlp_vp":
        if not isinstance(mlp, Mapping):
            raise ValueError("residual_mlp_vp requires 'mlp' dict")
        W1 = np.asarray(mlp["W1"], dtype=np.float64)
        b1 = np.asarray(mlp["b1"], dtype=np.float64)
        w2 = np.asarray(mlp["w2"], dtype=np.float64)
        if W1.ndim != 2 or W1.shape[0] != d or b1.shape != (W1.shape[1],) or w2.shape != (W1.shape[1],):
            raise ValueError(f"residual_mlp_vp weight shapes mismatch for D={d}")
        if not (np.isfinite(W1).all() and np.isfinite(b1).all() and np.isfinite(w2).all()):
            raise ValueError("residual_mlp_vp weights must be finite")

    raw_rr = cfg.get("regime_renorm")
    regime_renorm: dict[str, float] | None = None
    if isinstance(raw_rr, Mapping) and raw_rr:
        regime_renorm = {}
        for r in REGIMES:
            rv = _parse_finite_float(raw_rr.get(r, global_renorm), f"regime_renorm[{r!r}]")
            if rv <= 0.0:
                raise ValueError(f"regime_renorm[{r!r}]={rv} must be > 0")
            regime_renorm[r] = rv

    return {
        "format_version": FORMAT_VERSION,
        "family": family,
        "feature_names": feature_names,
        "ranker_names": ranker_names,
        "include_rich_glacier": bool(cfg.get("include_rich_glacier", True)),
        "include_library": bool(cfg.get("include_library", False)),
        "rr_k": _parse_finite_float(cfg.get("rr_k", 10.0), "rr_k"),
        "scaler_mean": mu.tolist(),
        "scaler_std": sd.tolist(),
        "linear_weights": lin_w.tolist(),
        "use_base_backbone": use_base_backbone,
        "backbone_weight": backbone_weight,
        "residual_alpha": residual_alpha,
        "trees": trees if family == "residual_gbdt_vp" else [],
        "mlp": dict(mlp) if (family == "residual_mlp_vp" and mlp is not None) else None,
        "target_spectral_std": target_std,
        "global_renorm": global_renorm,
        "regime_renorm": regime_renorm,
        "preserve_shortlist_mean": bool(cfg.get("preserve_shortlist_mean", True)),
        "provenance": dict(cfg.get("provenance") or {}),
    }


def save_config(cfg: Mapping[str, Any], path: str | Path) -> str:
    """Validate and atomically write a `meta_reranker.json` artifact; return its SHA-256."""
    clean = validate_config(cfg)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp")
    tmp.write_text(json.dumps(clean, indent=2) + "\n")
    tmp.replace(p)
    return file_sha256(p)


def load_config(path: str | Path, *, expected_sha256: str | None = None) -> tuple[dict[str, Any], str]:
    """Load, SHA-256 verify (when requested), and strictly validate a `meta_reranker.json` artifact."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"{p}: meta_reranker JSON artifact does not exist")
    digest = file_sha256(p)
    if expected_sha256 is not None and digest != str(expected_sha256):
        raise RuntimeError(
            f"{p}: meta_reranker SHA-256 mismatch ({digest[:12]}... != expected {str(expected_sha256)[:12]}...)"
        )
    raw = json.loads(p.read_text())
    return validate_config(raw), digest


def predict_raw(
    cfg: Mapping[str, Any],
    X: np.ndarray,
    feature_names: Sequence[str],
    base_spectral_short: np.ndarray | None = None,
) -> np.ndarray:
    """Predict un-renormalized pure-spectral score over shortlist feature matrix `X`."""
    want = list(cfg["feature_names"])
    if list(feature_names) != want:
        idx_map = {name: i for i, name in enumerate(feature_names)}
        missing = [w for w in want if w not in idx_map]
        if missing:
            raise ValueError(f"meta_reranker missing required features: {missing[:10]}")
        X_use = X[:, [idx_map[w] for w in want]]
    else:
        X_use = X

    X_use = np.nan_to_num(np.asarray(X_use, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.asarray(cfg["scaler_mean"], dtype=np.float64)
    sd = np.asarray(cfg["scaler_std"], dtype=np.float64)
    X_sc = (X_use - mu) / sd
    lin_w = np.asarray(cfg["linear_weights"], dtype=np.float64)
    lin_pred = X_sc @ lin_w

    if bool(cfg.get("use_base_backbone", False)):
        if base_spectral_short is None:
            raise ValueError("meta_reranker with use_base_backbone=True requires base_spectral_short")
        backbone = float(cfg.get("backbone_weight", 1.0)) * np.nan_to_num(
            np.asarray(base_spectral_short, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
        ) + lin_pred
    else:
        backbone = lin_pred

    fam = cfg["family"]
    alpha = float(cfg.get("residual_alpha", 1.0))
    if fam == "calibrated_linear_vp":
        return backbone
    if fam == "residual_gbdt_vp":
        return backbone + alpha * eval_json_trees(cfg["trees"], X_use)
    if fam == "residual_mlp_vp":
        return backbone + alpha * eval_residual_mlp(cfg["mlp"], X_sc)
    raise ValueError(f"unsupported family {fam!r}")


def apply_meta_reranker(
    cfg: Mapping[str, Any],
    mol_short: np.ndarray,
    n_molecules: int,
    X: np.ndarray,
    feature_names: Sequence[str],
    base_spectral_short: np.ndarray,
    regimes: Sequence[str] | None = None,
    *,
    without_cosine: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply variance-locked Level-2 meta-reranker strictly to shortlisted spectral scores.

    Database priors (`prior`) and formula terms (`a * formula_llr`) are NEVER passed in or modified.
    Applies dev-locked `global_renorm` (or per-regime `regime_renorm`) and optional per-molecule
    mean preservation (`preserve_shortlist_mean=True`) so the shortlist boundary stays intact.
    """
    m = np.asarray(mol_short, dtype=np.int64)
    n_mol = int(n_molecules)
    base = np.asarray(base_spectral_short, dtype=np.float64)
    if len(m) == 0:
        return base.copy(), {
            "molecules_reranked": 0,
            "mean_std_base": 0.0,
            "mean_std_new": 0.0,
            "shrinkage_pct": 0.0,
        }

    raw = predict_raw(cfg, X, feature_names, base_spectral_short=base)
    rr_map = cfg.get("regime_renorm")
    if rr_map and regimes is not None:
        renorm_by_mol = np.array([float(rr_map.get(r, cfg["global_renorm"])) for r in regimes], dtype=np.float64)
        scaled = raw * renorm_by_mol[m]
    else:
        scaled = raw * float(cfg["global_renorm"])

    # Preserve baseline shortlist spectral mean per molecule so non-shortlist boundary never drifts
    if bool(cfg.get("preserve_shortlist_mean", True)):
        cnt = np.bincount(m, minlength=n_mol).astype(np.float64)
        base_mu = np.bincount(m, weights=np.nan_to_num(base, nan=0.0, posinf=0.0, neginf=0.0), minlength=n_mol) / np.maximum(cnt, 1.0)
        new_mu = np.bincount(m, weights=scaled, minlength=n_mol) / np.maximum(cnt, 1.0)
        scaled = scaled + (base_mu[m] - new_mu[m])

    # Molecules without any ranker cosine keep their untouched baseline score
    if without_cosine is not None and np.asarray(without_cosine, bool).any():
        wc = np.asarray(without_cosine, bool)
        scaled = np.where(wc[m], base, scaled)

    std_base = per_molecule_std(base, m, n_mol)
    std_new = per_molecule_std(scaled, m, n_mol)
    ok = np.isfinite(std_base) & np.isfinite(std_new) & (std_base > 1e-12)
    mb = float(np.mean(std_base[ok])) if ok.any() else 0.0
    mn = float(np.mean(std_new[ok])) if ok.any() else 0.0
    shrink_pct = float((1.0 - mn / mb) * 100.0) if mb > 1e-12 else 0.0

    return scaled, {
        "molecules_reranked": int(np.unique(m).size),
        "mean_std_base": round(mb, 4),
        "mean_std_new": round(mn, 4),
        "shrinkage_pct": round(shrink_pct, 2),
    }


# ---------------------------------------------------------------------------------------------------
# Offline training & tree-export helpers (lazy imports of scipy / sklearn / xgboost — never at runtime)
# ---------------------------------------------------------------------------------------------------

def compute_variance_lock(
    raw_scores: np.ndarray,
    base_spectral_short: np.ndarray,
    mol_short: np.ndarray,
    n_molecules: int,
    regimes: Sequence[str] | None = None,
) -> tuple[float, float, dict[str, float]]:
    """Compute exact 0% spectral-shrinkage `global_renorm`, `target_std`, and per-regime `regime_renorm`."""
    sb = per_molecule_std(base_spectral_short, mol_short, n_molecules)
    sr = per_molecule_std(raw_scores, mol_short, n_molecules)
    ok = np.isfinite(sb) & np.isfinite(sr) & (sb > 1e-12) & (sr > 1e-12)
    target_std = float(np.mean(sb[ok])) if ok.any() else 1.0
    raw_std = float(np.mean(sr[ok])) if ok.any() else 1.0
    global_renorm = target_std / max(raw_std, 1e-12)

    regime_renorm: dict[str, float] = {r: global_renorm for r in REGIMES}
    if regimes is not None and ok.any():
        reg_arr = np.array(list(regimes), dtype=object)
        for r in REGIMES:
            rm = ok & (reg_arr == r)
            if int(rm.sum()) >= 15:
                r_base = float(np.mean(sb[rm]))
                r_raw = float(np.mean(sr[rm]))
                if r_raw > 1e-12:
                    regime_renorm[r] = r_base / r_raw
    return target_std, global_renorm, regime_renorm


def export_sklearn_gbdt_trees(est, *, learning_rate: float = 1.0) -> list[dict[str, Any]]:
    """Export a fitted sklearn `GradientBoostingRegressor`/`GradientBoostingClassifier` to JSON trees."""
    trees: list[dict[str, Any]] = []
    lr = float(learning_rate)
    for row in est.estimators_:
        tree_est = row[0] if hasattr(row, "__len__") else row
        tr = tree_est.tree_
        # sklearn uses feature == -2 for leaves
        feat = np.where(tr.feature >= 0, tr.feature, -1).astype(np.int64)
        vals = tr.value[:, 0, 0].astype(np.float64)
        trees.append({
            "feature": feat.tolist(),
            "threshold": tr.threshold.astype(np.float64).tolist(),
            "left": tr.children_left.astype(np.int64).tolist(),
            "right": tr.children_right.astype(np.int64).tolist(),
            "value": vals.tolist(),
            "missing_go_left": [True] * len(feat),
            "weight": lr,
        })
    return trees


def export_xgboost_trees(booster) -> list[dict[str, Any]]:
    """Export a fitted `xgboost.Booster` (or `XGBRanker.get_booster()`) to pure-NumPy JSON trees."""
    dumps = booster.get_dump(dump_format="json")
    trees: list[dict[str, Any]] = []
    for raw_json in dumps:
        root = json.loads(raw_json)
        # Flatten node tree into dense 0..M-1 arrays
        feat: list[int] = []
        thresh: list[float] = []
        left: list[int] = []
        right: list[int] = []
        val: list[float] = []
        miss_left: list[bool] = []

        def _visit(node: dict[str, Any]) -> int:
            idx = len(feat)
            if "leaf" in node:
                feat.append(-1)
                thresh.append(0.0)
                left.append(-1)
                right.append(-1)
                val.append(float(node["leaf"]))
                miss_left.append(True)
                return idx
            sp = str(node["split"])
            f_i = int(sp[1:]) if sp.startswith("f") and sp[1:].isdigit() else int(sp)
            sc = float(node["split_condition"])
            yes_id = int(node["yes"])
            no_id = int(node["no"])
            miss_id = int(node.get("missing", yes_id))
            feat.append(f_i)
            thresh.append(float(np.float32(sc)))
            left.append(-1)
            right.append(-1)
            val.append(0.0)
            miss_left.append(miss_id == yes_id)
            children = {int(c["nodeid"]): c for c in node["children"]}
            left[idx] = _visit(children[yes_id])
            right[idx] = _visit(children[no_id])
            return idx

        _visit(root)
        trees.append({
            "feature": feat,
            "threshold": thresh,
            "left": left,
            "right": right,
            "value": val,
            "missing_go_left": miss_left,
            "weight": 1.0,
            "strict_less": True,
            "float32_cmp": True,
        })
    return trees
