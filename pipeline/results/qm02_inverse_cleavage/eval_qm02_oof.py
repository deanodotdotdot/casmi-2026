"""Head-to-head 5-fold nested OOF evaluation for `QM-02` (Inverse Cleavage Enthalpy + Bond Stretch + Fukui).

Evaluates strictly on `dev04` (`all_fast_kill`, `enveda_0_4`, `timsbench`, `np_cho`,
`np_cho_light_le348`, and `Tanimoto >= 0.5` close-isomer pairwise accuracy vs `GLACIER v2`)
with ZERO CASMI reads:
  1. Reuses shared `build/qm_shared_cache/aimnet_cache_fast_kill_aimnet2.parquet` for neutral
     `E(M)`, neutral atomic charges, and lowest-energy ion `E([M+H]+)` / `E([M-H]-)`.
  2. Compares head-to-head against:
     - Shipped baseline (`wave_d_s4_t1a_v2_t1c`),
     - Archived `LCHO-02` (`lcho_ref_shift/oof_scores.parquet`),
     - Archived `LCHO-07` (`lcho_3d_ortho/oof_scores.parquet`),
     - Archived `LCHO-03` (`lcho_rda_losses/oof_scores.parquet`),
     - Archived `QM-01` (`qm01_mobile_proton/oof_scores.parquet`),
     - Combined `LCHO-all`, `LCHO-02 + QM-02`, and `LCHO-all + QM-02`.
  3. Enforces `coef >= 0` on ALL 7 positive mechanistic agreement features (`0%` prior shrinkage).
  4. Runs BOTH mandatory anti-leakage controls:
     - 5-seed within-formula shuffled-score null control (`mean <= +0.0002`),
     - 5-seed query-spectrum permutation test (`LCHO-07` static-prior guard).
  5. Exports pure-NumPy JSON (`qm02_combiner.json`, `0` `.joblib`, `max_abs_diff == 0.0`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import roc_auc_score

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.paths import INPUTS, OUT
from pipeline.qm.aimnet_runner import QMOutputItem, load_aimnet_cache
from pipeline.qm.conformers import extract_dev04_top25_smiles
from pipeline.qm.inverse_cleavage import (
    QM02_FEATURE_NAMES,
    CleavagePath,
    compute_condensed_fukui,
    enumerate_candidate_cleavage_paths,
    score_spectrum_qm02_interaction,
)
from pipeline.qm.mobile_proton import NonNegativeQMCombiner, center_shortlist_features
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

OUT_DIR = Path(__file__).resolve().parent
WORK_BUILD = OUT / "qm02_inverse_cleavage"
DEFAULT_SHARED_AIMNET = INPUTS / "qm_shared_cache" / "aimnet_cache_fast_kill_aimnet2.parquet"

ARCHIVED_BASELINES: dict[str, Path] = {
    "lcho02_ref_shift": ROOT / "pipeline" / "results" / "lcho_ref_shift" / "oof_scores.parquet",
    "lcho07_3d_ortho": ROOT / "pipeline" / "results" / "lcho_3d_ortho" / "oof_scores.parquet",
    "lcho03_rda_losses": ROOT / "pipeline" / "results" / "lcho_rda_losses" / "oof_scores.parquet",
    "qm01_mobile_proton": ROOT / "pipeline" / "results" / "qm01_mobile_proton" / "oof_scores.parquet",
}
LCHO_KEYS: tuple[str, ...] = ("lcho02_ref_shift", "lcho07_3d_ortho", "lcho03_rda_losses")


# ------------------------------------------------------------------------------ helpers


def load_dev_spectra_by_molecule(
    datasets: tuple[str, ...] = DC.DEV_DATASETS,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Load MS2 spectra for all `DEV_DATASETS` (strictly zero CASMI access)."""
    DC.assert_no_casmi(list(datasets))
    cols = [
        "molecule_id",
        "adduct",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "collision_energy_ev",
    ]
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in datasets:
        p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        df = pq.read_table(p, columns=cols).to_pandas()
        for mid, grp in df.groupby("molecule_id", sort=False):
            out[(str(ds), str(mid))] = grp.to_dict(orient="records")
    return out


def index_qm02_caches(
    shared_cache: Mapping[str, QMOutputItem],
    qm02_cache: Mapping[str, QMOutputItem],
    fukui_cache: Mapping[str, QMOutputItem] | None = None,
) -> dict[str, Any]:
    """Index parent neutral/ion energies, fragment energies, bond stretches, and Fukui triplets."""
    parent_neutral_e: dict[str, float] = {}
    parent_pos_e: dict[str, float] = {}
    parent_neg_e: dict[str, float] = {}
    shared_neutral_q: dict[str, np.ndarray] = {}

    for item in shared_cache.values():
        if not item.ok:
            continue
        smi = item.canonical_smiles
        e = float(item.energy_kcal)
        if item.charge == 0 and item.site_idx == -1:
            parent_neutral_e[smi] = e
            shared_neutral_q[smi] = item.charges
        elif item.charge == +1 and item.site_idx >= 0:
            if smi not in parent_pos_e or e < parent_pos_e[smi]:
                parent_pos_e[smi] = e
        elif item.charge == -1 and item.site_idx >= 0:
            if smi not in parent_neg_e or e < parent_neg_e[smi]:
                parent_neg_e[smi] = e

    frag_e: dict[str, float] = {}
    stretch_e: dict[str, dict[tuple[int, int], float]] = {}
    for key, item in qm02_cache.items():
        if not item.ok:
            continue
        if key.startswith("frag|"):
            frag_e[key] = float(item.energy_kcal)
        elif key.startswith("stretch|"):
            parts = key.split("|")
            if len(parts) == 3 and parts[2].startswith("b="):
                uv = parts[2][2:].split("_")
                if len(uv) == 2:
                    u, v = int(uv[0]), int(uv[1])
                    bk = (u, v) if u <= v else (v, u)
                    stretch_e.setdefault(item.canonical_smiles, {})[bk] = float(item.energy_kcal)

    fukui_q0: dict[str, np.ndarray] = {}
    fukui_qp: dict[str, np.ndarray] = {}
    fukui_qm: dict[str, np.ndarray] = {}
    if fukui_cache:
        for key, item in fukui_cache.items():
            if not item.ok or not key.startswith("fukui|"):
                continue
            smi = item.canonical_smiles
            if item.charge == 0:
                fukui_q0[smi] = item.charges
            elif item.charge == +1:
                fukui_qp[smi] = item.charges
            elif item.charge == -1:
                fukui_qm[smi] = item.charges

    fukui_triplets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for smi in set(fukui_qp.keys()) & set(fukui_qm.keys()):
        q0 = fukui_q0.get(smi, shared_neutral_q.get(smi))
        trip = compute_condensed_fukui(q0, fukui_qp.get(smi), fukui_qm.get(smi))
        if trip is not None:
            fukui_triplets[smi] = trip

    return {
        "parent_neutral_e": parent_neutral_e,
        "parent_pos_e": parent_pos_e,
        "parent_neg_e": parent_neg_e,
        "frag_e": frag_e,
        "stretch_e": stretch_e,
        "fukui_triplets": fukui_triplets,
    }


def compute_qm02_feature_matrix(
    shortlist_df: pd.DataFrame,
    spectra_by_mol: Mapping[tuple[str, str], list[dict[str, Any]]],
    indexed_qm: Mapping[str, Any],
    *,
    path_cache: dict[str, list[CleavagePath]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(raw_features [N, 7], qm_missing [N])` aligned to `shortlist_df`."""
    n = len(shortlist_df)
    n_feat = len(QM02_FEATURE_NAMES)
    raw = np.zeros((n, n_feat), dtype=np.float64)
    missing = np.ones(n, dtype=bool)
    p_cache = path_cache if path_cache is not None else {}

    parent_neutral_e = indexed_qm["parent_neutral_e"]
    parent_pos_e = indexed_qm["parent_pos_e"]
    parent_neg_e = indexed_qm["parent_neg_e"]
    frag_e = indexed_qm["frag_e"]
    stretch_e = indexed_qm["stretch_e"]
    fukui_triplets = indexed_qm["fukui_triplets"]

    for i, row in enumerate(shortlist_df.itertuples(index=False)):
        can = str(row.canonical_smiles)
        if not can:
            continue
        if can not in p_cache:
            p_cache[can] = enumerate_candidate_cleavage_paths(can, include_pos=True, include_neg=True)
        paths = p_cache[can]
        if not paths:
            continue
        spec_rows = spectra_by_mol.get((str(row.dataset), str(row.molecule_id)), [])
        if not spec_rows:
            continue
        feat, is_miss = score_spectrum_qm02_interaction(
            can,
            paths,
            spec_rows,
            parent_neutral_energy_kcal=parent_neutral_e.get(can),
            parent_pos_energy_kcal=parent_pos_e.get(can),
            parent_neg_energy_kcal=parent_neg_e.get(can),
            frag_energies_kcal=frag_e,
            stretch_energies_kcal=stretch_e.get(can, {}),
            fukui_triplet=fukui_triplets.get(can),
        )
        raw[i] = feat
        missing[i] = is_miss

    return raw, missing


def mrr_at_25_per_molecule(
    scores: np.ndarray,
    is_answer: np.ndarray,
    group_ids: np.ndarray,
) -> dict[Any, float]:
    """Compute MRR@25 per `group_id`."""
    rr_by_mol: dict[Any, float] = {}
    _, inv = np.unique(group_ids, return_inverse=True)
    n_groups = int(inv.max()) + 1 if len(inv) > 0 else 0
    for g in range(n_groups):
        idx = np.flatnonzero(inv == g)
        gid = group_ids[idx[0]]
        order = np.argsort(-np.asarray(scores[idx], dtype=np.float64), kind="mergesort")
        ans_ranks = np.flatnonzero(is_answer[idx[order]])
        if len(ans_ranks) > 0 and ans_ranks[0] < 25:
            rr_by_mol[gid] = 1.0 / float(ans_ranks[0] + 1)
        else:
            rr_by_mol[gid] = 0.0
    return rr_by_mol


def paired_bootstrap_ci(
    delta_by_mol: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Paired bootstrap mean + 95% CI + win/loss counts over molecules."""
    arr = np.asarray(delta_by_mol, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "better": 0, "worse": 0}
    mean = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.mean(arr[idx], axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "n": int(n),
        "mean": mean,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "better": int(np.sum(arr > 1e-12)),
        "worse": int(np.sum(arr < -1e-12)),
    }


def compute_close_isomer_metrics(
    shortlist_df: pd.DataFrame,
    qm_delta: np.ndarray,
    *,
    glacier_v2_scores: np.ndarray | None = None,
    tanimoto_min: float = 0.50,
) -> dict[str, Any]:
    """Compute `Tanimoto >= 0.5` close-isomer AUC and pairwise accuracy lift vs `GLACIER v2`."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache: dict[str, Any] = {}

    def _get_fp(can_smi: str):
        if can_smi not in fp_cache:
            m = Chem.MolFromSmiles(can_smi) if can_smi else None
            fp_cache[can_smi] = gen.GetFingerprint(m) if m is not None else None
        return fp_cache[can_smi]

    y_true: list[int] = []
    y_score: list[float] = []
    qm_wins = 0
    glacier_wins = 0
    combined_wins = 0
    n_pairs = 0
    n_mols = 0

    for _, grp in shortlist_df.groupby(["dataset", "molecule_id"], sort=False):
        idx = grp.index.to_numpy()
        ans_local = np.flatnonzero(grp["is_answer"].to_numpy(dtype=bool))
        if len(ans_local) == 0:
            continue
        ans_row = idx[ans_local[0]]
        ans_fp = _get_fp(str(shortlist_df.at[ans_row, "canonical_smiles"]))
        if ans_fp is None:
            continue
        ans_q = float(qm_delta[ans_row])
        ans_g = float(glacier_v2_scores[ans_row]) if glacier_v2_scores is not None else 0.0
        had_close = False
        for r in idx:
            if r == ans_row or bool(shortlist_df.at[r, "is_answer"]):
                continue
            cand_fp = _get_fp(str(shortlist_df.at[r, "canonical_smiles"]))
            if cand_fp is None:
                continue
            if float(DataStructs.TanimotoSimilarity(ans_fp, cand_fp)) >= tanimoto_min:
                had_close = True
                n_pairs += 1
                cq = float(qm_delta[r])
                y_true.extend([1, 0])
                y_score.extend([ans_q, cq])
                if ans_q > cq + 1e-12:
                    qm_wins += 1
                if glacier_v2_scores is not None:
                    cg = float(glacier_v2_scores[r])
                    if ans_g > cg + 1e-12:
                        glacier_wins += 1
                    if (ans_g + ans_q) > (cg + cq) + 1e-12:
                        combined_wins += 1
        if had_close:
            n_mols += 1

    if n_pairs == 0 or len(set(y_true)) < 2:
        return {
            "n_mols": int(n_mols),
            "n_close_pairs": int(n_pairs),
            "auc": float("nan"),
            "qm_pairwise_acc": float("nan"),
            "glacier_v2_pairwise_acc": float("nan"),
            "glacier_plus_qm_pairwise_acc": float("nan"),
            "pairwise_acc_lift_vs_glacier_v2": float("nan"),
        }
    g_acc = float(glacier_wins / n_pairs) if glacier_v2_scores is not None else float("nan")
    c_acc = float(combined_wins / n_pairs) if glacier_v2_scores is not None else float("nan")
    return {
        "n_mols": int(n_mols),
        "n_close_pairs": int(n_pairs),
        "auc": float(roc_auc_score(y_true, y_score)),
        "qm_pairwise_acc": float(qm_wins / n_pairs),
        "glacier_v2_pairwise_acc": g_acc,
        "glacier_plus_qm_pairwise_acc": c_acc,
        "pairwise_acc_lift_vs_glacier_v2": float(c_acc - g_acc) if glacier_v2_scores is not None else float("nan"),
    }


def run_nested_oof_qm02(
    x_centered: np.ndarray,
    base_scores: np.ndarray,
    is_answer: np.ndarray,
    group_ids: np.ndarray,
    folds: np.ndarray,
    *,
    l2_grid: tuple[float, ...] = (0.5, 2.0, 8.0, 32.0),
) -> tuple[np.ndarray, NonNegativeQMCombiner, list[dict[str, Any]]]:
    """Strict 5-fold nested OOF fit of `NonNegativeQMCombiner` (`coef >= 0`, `0%` shrinkage)."""
    oof_delta = np.zeros(len(base_scores), dtype=np.float64)
    uniq_folds = sorted({str(f) for f in folds if str(f) in {"0", "1", "2", "3", "4"}})
    fold_logs: list[dict[str, Any]] = []

    for val_fold in uniq_folds:
        val_mask = np.asarray([str(f) == val_fold for f in folds], dtype=bool)
        tr_mask = ~val_mask

        tr_folds = sorted({str(f) for f in folds[tr_mask] if str(f) in {"0", "1", "2", "3", "4"}})
        best_l2 = l2_grid[0]
        best_inner_mrr = -1.0

        for l2 in l2_grid:
            inner_delta = np.zeros(int(np.sum(tr_mask)), dtype=np.float64)
            tr_idx = np.flatnonzero(tr_mask)
            for inner_val in tr_folds:
                iv = np.asarray([str(folds[i]) == inner_val for i in tr_idx], dtype=bool)
                it = ~iv
                if not np.any(it) or not np.any(iv):
                    continue
                model_in = NonNegativeQMCombiner.fit(
                    x_centered[tr_idx[it]],
                    base_scores[tr_idx[it]],
                    is_answer[tr_idx[it]],
                    group_ids[tr_idx[it]],
                    feature_names=QM02_FEATURE_NAMES,
                    l2_reg=l2,
                )
                inner_delta[iv] = model_in.predict_delta(x_centered[tr_idx[iv]])
            rr = mrr_at_25_per_molecule(
                base_scores[tr_idx] + inner_delta,
                is_answer[tr_idx],
                group_ids[tr_idx],
            )
            mean_mrr = float(np.mean(list(rr.values()))) if rr else 0.0
            if mean_mrr > best_inner_mrr + 1e-12:
                best_inner_mrr = mean_mrr
                best_l2 = l2

        fold_model = NonNegativeQMCombiner.fit(
            x_centered[tr_mask],
            base_scores[tr_mask],
            is_answer[tr_mask],
            group_ids[tr_mask],
            feature_names=QM02_FEATURE_NAMES,
            l2_reg=best_l2,
        )
        oof_delta[val_mask] = fold_model.predict_delta(x_centered[val_mask])
        fold_logs.append(
            {
                "val_fold": val_fold,
                "best_l2": float(best_l2),
                "inner_mrr": round(best_inner_mrr, 6),
                "coef": {k: round(float(v), 6) for k, v in zip(QM02_FEATURE_NAMES, fold_model.coef)},
            }
        )

    median_l2 = float(np.median([fl["best_l2"] for fl in fold_logs])) if fold_logs else 2.0
    prod_model = NonNegativeQMCombiner.fit(
        x_centered,
        base_scores,
        is_answer,
        group_ids,
        feature_names=QM02_FEATURE_NAMES,
        l2_reg=median_l2,
    )
    return oof_delta, prod_model, fold_logs


def run_null_shuffle_control(
    oof_delta: np.ndarray,
    base_scores: np.ndarray,
    is_answer: np.ndarray,
    group_ids: np.ndarray,
    *,
    n_seeds: int = 5,
    base_seed: int = 20261204,
) -> dict[str, Any]:
    """5-seed within-formula shuffled-score null control (guard: mean lift `<= +0.0002`)."""
    base_rr = mrr_at_25_per_molecule(base_scores, is_answer, group_ids)
    keys = sorted(base_rr.keys())
    base_vec = np.array([base_rr[k] for k in keys], dtype=np.float64)

    _, inv = np.unique(group_ids, return_inverse=True)
    n_groups = int(inv.max()) + 1 if len(inv) > 0 else 0
    group_slices = [np.flatnonzero(inv == g) for g in range(n_groups)]

    lifts: list[float] = []
    for s in range(n_seeds):
        rng = np.random.default_rng(base_seed + s)
        shuf = oof_delta.copy()
        for idx in group_slices:
            shuf[idx] = shuf[rng.permutation(idx)]
        rr_s = mrr_at_25_per_molecule(base_scores + shuf, is_answer, group_ids)
        vec_s = np.array([rr_s[k] for k in keys], dtype=np.float64)
        lifts.append(float(np.mean(vec_s - base_vec)))

    return {
        "n_seeds": int(n_seeds),
        "seed_lifts": [round(x, 6) for x in lifts],
        "mean_lift": float(np.mean(lifts)),
        "max_lift": float(np.max(lifts)),
        "passed": bool(np.mean(lifts) <= 0.0002),
    }


def run_query_spectrum_permutation_test(
    shortlist_df: pd.DataFrame,
    spectra_by_mol: Mapping[tuple[str, str], list[dict[str, Any]]],
    indexed_qm: Mapping[str, Any],
    base_scores: np.ndarray,
    is_answer: np.ndarray,
    group_ids: np.ndarray,
    folds: np.ndarray,
    *,
    n_seeds: int = 5,
    base_seed: int = 20261300,
    path_cache: dict[str, list[CleavagePath]] | None = None,
) -> dict[str, Any]:
    """5-seed query-spectrum permutation test (`LCHO-07` static-prior guardrail)."""
    base_rr = mrr_at_25_per_molecule(base_scores, is_answer, group_ids)
    keys = sorted(base_rr.keys())
    base_vec = np.array([base_rr[k] for k in keys], dtype=np.float64)

    mol_keys = sorted(
        {
            (str(r.dataset), str(r.molecule_id))
            for r in shortlist_df[["dataset", "molecule_id"]].drop_duplicates().itertuples(index=False)
        }
    )

    p_cache = path_cache if path_cache is not None else {}
    lifts: list[float] = []
    for s in range(n_seeds):
        rng = np.random.default_rng(base_seed + s)
        perm_idx = rng.permutation(len(mol_keys))
        perm_spectra = {
            mol_keys[i]: spectra_by_mol.get(mol_keys[int(perm_idx[i])], [])
            for i in range(len(mol_keys))
        }
        raw_p, miss_p = compute_qm02_feature_matrix(
            shortlist_df, perm_spectra, indexed_qm, path_cache=p_cache
        )
        xc_p = center_shortlist_features(raw_p, miss_p, group_ids)
        oof_p, _, _ = run_nested_oof_qm02(xc_p, base_scores, is_answer, group_ids, folds)
        rr_p = mrr_at_25_per_molecule(base_scores + oof_p, is_answer, group_ids)
        vec_p = np.array([rr_p[k] for k in keys], dtype=np.float64)
        lifts.append(float(np.mean(vec_p - base_vec)))

    return {
        "n_seeds": int(n_seeds),
        "seed_lifts": [round(x, 6) for x in lifts],
        "mean_lift": float(np.mean(lifts)),
        "max_lift": float(np.max(lifts)),
        "passed": bool(np.mean(lifts) <= 0.0005),
    }


def load_archived_deltas_aligned(base_candidates: pd.DataFrame) -> dict[str, np.ndarray]:
    """Load archived `LCHO-02`, `LCHO-07`, `LCHO-03`, and `QM-01` OOF deltas aligned to `base_candidates`."""
    key_cols = ["dataset", "molecule_id", "key", "orig_row"]
    out: dict[str, np.ndarray] = {}
    for name, path in ARCHIVED_BASELINES.items():
        if not path.is_file():
            continue
        df = pd.read_parquet(path, columns=key_cols + ["oof_delta"])
        merged = base_candidates[key_cols].merge(df, on=key_cols, how="left")
        out[name] = merged["oof_delta"].fillna(0.0).to_numpy(dtype=np.float64)
    return out


def _slice_masks_by_gid(molecules: pd.DataFrame, elem_classes: np.ndarray) -> dict[str, set[str]]:
    """Build molecule `group_id` sets for `enveda_0_4`, `timsbench`, `np_cho`, `np_cho_light_le348`."""
    gids = (molecules["dataset"].astype(str) + "::" + molecules["molecule_id"].astype(str)).to_numpy()
    ds = molecules["dataset"].astype(str).to_numpy()
    is_cho = np.asarray(elem_classes, dtype=object) == "CHO"
    is_np = np.isin(
        ds,
        ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products"),
    )
    if "pubchem_only" in molecules.columns:
        is_pubchem_only = molecules["pubchem_only"].astype(bool).to_numpy()
    else:
        is_pubchem_only = np.zeros(len(molecules), dtype=bool)
    if "is_light_le348" in molecules.columns:
        is_light = molecules["is_light_le348"].astype(bool).to_numpy()
    else:
        mass_col = None
        for c in ("exact_mass", "neutral_mass", "monoisotopic_mass"):
            if c in molecules.columns:
                mass_col = c
                break
        if mass_col is not None:
            is_light = molecules[mass_col].to_numpy(dtype=np.float64) <= 348.0
        else:
            is_light = np.zeros(len(molecules), dtype=bool)
    return {
        "enveda_0_4": set(gids[ds == "enveda_natural_products"]),
        "timsbench": set(gids[ds == "timsbench_plant_standards"]),
        "np_cho": set(gids[is_np & is_cho]),
        "np_cho_light_le348": set(gids[is_np & is_cho & is_light]),
        "np_annotated": set(gids[is_np & ~is_pubchem_only]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="QM-02 strict 5-fold nested OOF evaluation on dev04")
    ap.add_argument("--qm02-cache", type=Path, required=True, help="QM-02 frag+stretch AIMNet2 cache")
    ap.add_argument("--fukui-cache", type=Path, default=None, help="Optional QM-02 Fukui AIMNet2 cache")
    ap.add_argument("--shared-cache", type=Path, default=DEFAULT_SHARED_AIMNET)
    ap.add_argument("--scope", choices=("fast_kill", "full_dev04"), default="fast_kill")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--cube-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--run-judge", action="store_true", help="Invoke official judge.py cube")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cube_dir = DC.resolve_cube_dir(args.cube_dir)
    _manifest, molecules, base, channels = DC.load_cube(cube_dir)
    elem_classes = DC.molecule_element_classes(molecules)

    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    nolib_by_ds: dict[str, np.ndarray] = {}

    def _capture(ds: str, ctx: dict[str, Any]):
        tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
        if str(ctx["mode"]) == "nolib":
            nolib_by_ds[str(ds)] = tot.copy()
        return tot, lib_v, cut_v

    judge._evaluate_arrangement_on_cube(
        molecules,
        base,
        channels,
        spec,
        tier="dev04",
        modes=("nolib",),
        hook=_capture,
        cube_dir=cube_dir,
    )

    nolib_full = np.zeros(len(base), dtype=np.float64)
    for ds, arr in nolib_by_ds.items():
        mask = base["dataset"].astype(str).to_numpy() == ds
        nolib_full[mask] = arr

    _, shortlist_df = extract_dev04_top25_smiles(
        molecules,
        base,
        nolib_full,
        scope=args.scope,
        top_k=args.top_k,
        element_classes=elem_classes,
    )
    key_cols = ["dataset", "molecule_id", "key", "orig_row"]
    base_aux = base[key_cols + ["is_answer"]].copy()
    base_aux["base_nolib"] = nolib_full
    base_aux["_base_idx"] = np.arange(len(base), dtype=np.int64)
    shortlist_df = shortlist_df.merge(base_aux, on=key_cols, how="left")
    mol_fold_map = dict(
        zip(
            zip(molecules["dataset"].astype(str), molecules["molecule_id"].astype(str)),
            molecules["fold"].astype(str),
        )
    )
    shortlist_df["fold"] = [
        mol_fold_map[(str(d), str(m))]
        for d, m in zip(shortlist_df["dataset"], shortlist_df["molecule_id"])
    ]
    shortlist_df["group_id"] = (
        shortlist_df["dataset"].astype(str) + "::" + shortlist_df["molecule_id"].astype(str)
    )

    # Extract GLACIER v2 hybrid score from cube channels for close-isomer pairwise check
    glacier_v2_short = None
    if "glacier_v2" in channels:
        g2_df = channels["glacier_v2"]
        score_col = "g2_hybrid" if "g2_hybrid" in g2_df.columns else "g2_cos"
        if score_col in g2_df.columns:
            merged_g2 = shortlist_df[key_cols].merge(
                g2_df[key_cols + [score_col]], on=key_cols, how="left"
            )
            glacier_v2_short = merged_g2[score_col].fillna(0.0).to_numpy(dtype=np.float64)

    spectra_by_mol = load_dev_spectra_by_molecule(DC.DEV_DATASETS)
    shared_c = load_aimnet_cache(args.shared_cache) if args.shared_cache.is_file() else {}
    qm02_c = load_aimnet_cache(args.qm02_cache)
    fukui_c = load_aimnet_cache(args.fukui_cache) if (args.fukui_cache and args.fukui_cache.is_file()) else None
    indexed_qm = index_qm02_caches(shared_c, qm02_c, fukui_c)

    path_cache: dict[str, list[CleavagePath]] = {}
    raw_x, qm_missing = compute_qm02_feature_matrix(
        shortlist_df, spectra_by_mol, indexed_qm, path_cache=path_cache
    )
    gids = shortlist_df["group_id"].to_numpy()
    x_centered = center_shortlist_features(raw_x, qm_missing, gids)

    base_s = shortlist_df["base_nolib"].to_numpy(dtype=np.float64)
    is_ans = shortlist_df["is_answer"].to_numpy(dtype=bool)
    folds = shortlist_df["fold"].to_numpy()

    oof_delta_short, prod_model, fold_logs = run_nested_oof_qm02(
        x_centered, base_s, is_ans, gids, folds
    )

    model_json = args.out_dir / "qm02_combiner.json"
    prod_model.save_json(model_json)
    reloaded = NonNegativeQMCombiner.load_json(model_json)
    parity_diff = float(np.max(np.abs(prod_model.predict_delta(x_centered) - reloaded.predict_delta(x_centered))))
    if parity_diff > 1e-12:
        raise RuntimeError(f"Pure-NumPy JSON parity failed: max_abs_diff={parity_diff}")

    null_ctrl = run_null_shuffle_control(oof_delta_short, base_s, is_ans, gids, n_seeds=5)
    perm_ctrl = run_query_spectrum_permutation_test(
        shortlist_df,
        spectra_by_mol,
        indexed_qm,
        base_s,
        is_ans,
        gids,
        folds,
        n_seeds=5,
        path_cache=path_cache,
    )
    close_iso = compute_close_isomer_metrics(
        shortlist_df, oof_delta_short, glacier_v2_scores=glacier_v2_short, tanimoto_min=0.50
    )

    # Per-feature univariate diagnostics (raw stats + close-isomer AUC)
    univariate_diag: dict[str, Any] = {}
    for fi, fname in enumerate(QM02_FEATURE_NAMES):
        col = raw_x[:, fi]
        col_c = x_centered[:, fi]
        ci_f = compute_close_isomer_metrics(
            shortlist_df, col_c, glacier_v2_scores=glacier_v2_short, tanimoto_min=0.50
        )
        univariate_diag[fname] = {
            "raw_mean": round(float(np.mean(col)), 6),
            "raw_std": round(float(np.std(col)), 6),
            "nonzero_frac": round(float(np.mean(col > 0.0)), 4),
            "auc_all": round(float(roc_auc_score(is_ans.astype(int), col_c)), 4)
            if len(set(is_ans.tolist())) == 2
            else float("nan"),
            "auc_tan_ge_050": round(float(ci_f["auc"]), 4) if np.isfinite(ci_f["auc"]) else None,
        }

    # Write aligned full-cube oof_scores.parquet
    full_delta = np.zeros(len(base), dtype=np.float64)
    full_delta[shortlist_df["_base_idx"].to_numpy(dtype=np.int64)] = oof_delta_short
    oof_df = base[key_cols].copy()
    oof_df["oof_delta"] = full_delta
    oof_parquet = args.out_dir / "oof_scores.parquet"
    pq.write_table(pa.Table.from_pandas(oof_df, preserve_index=False), oof_parquet, compression="zstd")

    # Head-to-head paired OOF MRR@25 across slices & archived baselines
    archived = load_archived_deltas_aligned(base)
    base_rr = mrr_at_25_per_molecule(base_s, is_ans, gids)
    qm_rr = mrr_at_25_per_molecule(base_s + oof_delta_short, is_ans, gids)
    mol_order = sorted(base_rr.keys())
    slices = _slice_masks_by_gid(molecules, elem_classes)

    def _by_slice(rr_a: Mapping[Any, float], rr_b: Mapping[Any, float]) -> dict[str, Any]:
        out_s: dict[str, Any] = {
            "all": paired_bootstrap_ci(np.array([rr_a[k] - rr_b[k] for k in mol_order]))
        }
        for sname, gid_set in slices.items():
            sub_k = [k for k in mol_order if k in gid_set]
            out_s[sname] = paired_bootstrap_ci(np.array([rr_a[k] - rr_b[k] for k in sub_k]))
        return out_s

    head_to_head: dict[str, Any] = {
        "qm02_vs_base_nolib": _by_slice(qm_rr, base_rr),
    }
    short_idx = shortlist_df["_base_idx"].to_numpy(dtype=np.int64)
    lcho_all_short = np.zeros(len(short_idx), dtype=np.float64)
    for bname, bdelta_full in archived.items():
        bd_short = bdelta_full[short_idx]
        if bname in LCHO_KEYS:
            lcho_all_short += bd_short
        b_rr = mrr_at_25_per_molecule(base_s + bd_short, is_ans, gids)
        comb_rr = mrr_at_25_per_molecule(base_s + bd_short + oof_delta_short, is_ans, gids)
        head_to_head[f"qm02_vs_{bname}_nolib"] = _by_slice(qm_rr, b_rr)
        head_to_head[f"{bname}_plus_qm02_vs_{bname}_nolib"] = _by_slice(comb_rr, b_rr)

    if any(k in archived for k in LCHO_KEYS):
        lall_rr = mrr_at_25_per_molecule(base_s + lcho_all_short, is_ans, gids)
        comb_all_rr = mrr_at_25_per_molecule(base_s + lcho_all_short + oof_delta_short, is_ans, gids)
        head_to_head["qm02_vs_lcho_all_nolib"] = _by_slice(qm_rr, lall_rr)
        head_to_head["lcho_all_plus_qm02_vs_lcho_all_nolib"] = _by_slice(comb_all_rr, lall_rr)

    report = {
        "scope": args.scope,
        "top_k": int(args.top_k),
        "n_shortlist_rows": int(len(shortlist_df)),
        "qm_coverage_frac": float(np.mean(~qm_missing)),
        "prod_coef": {k: round(float(v), 6) for k, v in zip(QM02_FEATURE_NAMES, prod_model.coef)},
        "json_parity_max_abs_diff": parity_diff,
        "fold_logs": fold_logs,
        "null_shuffle_control": null_ctrl,
        "query_spectrum_permutation_test": perm_ctrl,
        "close_isomer_tanimoto_ge_050": close_iso,
        "univariate_diagnostics": univariate_diag,
        "head_to_head_nolib": head_to_head,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    report_path = args.out_dir / "qm02_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    if args.run_judge:
        judge_json = args.out_dir / "judge_cube_dev04.json"
        cmd = [
            sys.executable,
            "-I",
            str(ROOT / "pipeline" / "evaluation" / "judge.py"),
            "cube",
            "--tier",
            "dev04",
            "--baseline",
            "wave_d_s4_t1a",
            "--hook",
            "pipeline.results.qm02_inverse_cleavage.cube_hook:apply_qm02_oof",
            "--out-json",
            str(judge_json),
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
