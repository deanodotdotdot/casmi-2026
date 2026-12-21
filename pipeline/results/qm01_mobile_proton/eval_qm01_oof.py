"""Head-to-head 5-fold nested OOF evaluation for `QM-01` (`AIMNet2` Mobile-Proton Boltzmann).

Evaluates strictly on `dev04` (`enveda_0_4`, `timsbench`, `np_cho`, `np_cho_light_le348`,
`np_0_4`, `dev_pubchem_only`, `gnps_0_4`, and the `Tanimoto >= 0.5` close-isomer near-miss
slice `AUC >= 0.55`) with ZERO CASMI reads:
  1. Compares head-to-head against:
     - Shipped baseline (`wave_d_s4_t1a_v2_t1c`),
     - Archived `LCHO-02` (`lcho_ref_shift/oof_scores.parquet`),
     - Archived `LCHO-07` (`lcho_3d_ortho/oof_scores.parquet`),
     - Archived `LCHO-03` (`lcho_rda_losses/oof_scores.parquet`),
     - Combined `LCHO-02 + QM-01` and `LCHO-all + QM-01`.
  2. Enforces `coef >= 0` on ALL 6 positive mechanistic agreement features (`0%` prior shrinkage).
  3. Runs BOTH mandatory anti-leakage controls:
     - 5-seed within-formula shuffled-score null control (`<= +0.0002`),
     - 5-seed query-spectrum permutation test (permuting query spectra across molecules while
       keeping candidate QM features fixed — proving `0` spectrum-blind static prior leakage!).
  4. Exports pure-NumPy JSON (`qm01_combiner.json`, `0` `.joblib`) with exact round-trip parity.
  5. Writes aligned 396,292-row `oof_scores.parquet` and optionally calls official
     `judge.py cube --tier dev04 --baseline wave_d_s4_t1a --hook ... --out-json ...`.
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
from pipeline.qm.conformers import extract_dev04_top25_smiles, strip_stereo_smiles
from pipeline.qm.mobile_proton import (
    QM01_FEATURE_NAMES,
    CandidateCleavageGraph,
    NonNegativeQMCombiner,
    build_candidate_cleavage_graph,
    center_shortlist_features,
    score_spectrum_qm_interaction,
)
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

OUT_DIR = Path(__file__).resolve().parent
WORK_BUILD = OUT / "qm01_mobile_proton"

LCHO_BASELINES: dict[str, Path] = {
    "lcho02_ref_shift": ROOT / "pipeline" / "results" / "lcho_ref_shift" / "oof_scores.parquet",
    "lcho07_3d_ortho": ROOT / "pipeline" / "results" / "lcho_3d_ortho" / "oof_scores.parquet",
    "lcho03_rda_losses": ROOT / "pipeline" / "results" / "lcho_rda_losses" / "oof_scores.parquet",
}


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


def index_aimnet_outputs(
    cache: Mapping[str, QMOutputItem],
) -> tuple[dict[str, np.ndarray], dict[str, dict[int, float]], dict[str, dict[int, float]]]:
    """Split `load_aimnet_cache` into neutral charges, `+1` site energies, and `-1` site energies."""
    neutral_charges: dict[str, np.ndarray] = {}
    pos_energies: dict[str, dict[int, float]] = {}
    neg_energies: dict[str, dict[int, float]] = {}
    for item in cache.values():
        if not item.ok:
            continue
        smi = item.canonical_smiles
        if item.charge == 0 and item.site_idx == -1:
            neutral_charges[smi] = item.charges
        elif item.charge == +1 and item.site_idx >= 0:
            pos_energies.setdefault(smi, {})[int(item.site_idx)] = float(item.energy_kcal)
        elif item.charge == -1 and item.site_idx >= 0:
            neg_energies.setdefault(smi, {})[int(item.site_idx)] = float(item.energy_kcal)
    return neutral_charges, pos_energies, neg_energies


def compute_qm01_feature_matrix(
    shortlist_df: pd.DataFrame,
    spectra_by_mol: Mapping[tuple[str, str], list[dict[str, Any]]],
    neutral_charges: Mapping[str, np.ndarray],
    pos_energies: Mapping[str, Mapping[int, float]],
    neg_energies: Mapping[str, Mapping[int, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(raw_features [N, 6], qm_missing [N])` aligned to `shortlist_df`."""
    n = len(shortlist_df)
    n_feat = len(QM01_FEATURE_NAMES)
    raw = np.zeros((n, n_feat), dtype=np.float64)
    missing = np.ones(n, dtype=bool)

    graph_cache: dict[str, CandidateCleavageGraph | None] = {}
    for i, row in enumerate(shortlist_df.itertuples(index=False)):
        can = str(row.canonical_smiles)
        if not can:
            continue
        if can not in graph_cache:
            graph_cache[can] = build_candidate_cleavage_graph(can)
        graph = graph_cache[can]
        if graph is None:
            continue
        spec_rows = spectra_by_mol.get((str(row.dataset), str(row.molecule_id)), [])
        if not spec_rows:
            continue
        feat, is_miss = score_spectrum_qm_interaction(
            graph,
            spec_rows,
            neutral_charges=neutral_charges.get(can),
            pos_site_energies_kcal=pos_energies.get(can),
            neg_site_energies_kcal=neg_energies.get(can),
        )
        raw[i] = feat
        missing[i] = is_miss

    return raw, missing


def mrr_at_25_per_molecule(
    scores: np.ndarray,
    is_answer: np.ndarray,
    group_ids: np.ndarray,
    *,
    lib_sim: np.ndarray | None = None,
    lib_cut: float | np.ndarray | None = None,
) -> dict[Any, float]:
    """Compute MRR@25 per `group_id` with optional hard library promotion parity."""
    rr_by_mol: dict[Any, float] = {}
    _, inv = np.unique(group_ids, return_inverse=True)
    n_groups = int(inv.max()) + 1 if len(inv) > 0 else 0
    for g in range(n_groups):
        idx = np.flatnonzero(inv == g)
        gid = group_ids[idx[0]]
        sc = np.asarray(scores[idx], dtype=np.float64)
        if lib_sim is not None and lib_cut is not None:
            ls = np.asarray(lib_sim[idx], dtype=np.float64)
            cut = lib_cut[idx] if isinstance(lib_cut, np.ndarray) else float(lib_cut)
            promo = np.isfinite(ls) & (ls >= cut)
            # Promoted candidates rank above non-promoted, ordered by lib_sim then score
            order = np.lexsort((-sc, -np.where(promo, ls, -1e9), ~promo))
        else:
            order = np.argsort(-sc, kind="mergesort")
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


def compute_close_isomer_tanimoto_auc(
    shortlist_df: pd.DataFrame,
    qm_delta: np.ndarray,
    *,
    tanimoto_min: float = 0.50,
) -> dict[str, Any]:
    """Compute within-query AUC on the `Tanimoto >= 0.5` close-isomer near-miss slice."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache: dict[str, Any] = {}

    def _get_fp(can_smi: str):
        if can_smi not in fp_cache:
            m = Chem.MolFromSmiles(can_smi) if can_smi else None
            fp_cache[can_smi] = gen.GetFingerprint(m) if m is not None else None
        return fp_cache[can_smi]

    y_true: list[int] = []
    y_score: list[float] = []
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
        ans_score = float(qm_delta[ans_row])
        had_close = False
        for r in idx:
            if r == ans_row or bool(shortlist_df.at[r, "is_answer"]):
                continue
            cand_fp = _get_fp(str(shortlist_df.at[r, "canonical_smiles"]))
            if cand_fp is None:
                continue
            sim = float(DataStructs.TanimotoSimilarity(ans_fp, cand_fp))
            if sim >= tanimoto_min:
                had_close = True
                n_pairs += 1
                y_true.append(1)
                y_score.append(ans_score)
                y_true.append(0)
                y_score.append(float(qm_delta[r]))
        if had_close:
            n_mols += 1

    if n_pairs == 0 or len(set(y_true)) < 2:
        return {"n_mols": int(n_mols), "n_close_pairs": int(n_pairs), "auc": float("nan")}
    return {
        "n_mols": int(n_mols),
        "n_close_pairs": int(n_pairs),
        "auc": float(roc_auc_score(y_true, y_score)),
    }


def run_nested_oof_qm01(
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

        # Inner 4-fold CV to choose L2 regularization strictly on training folds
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
            l2_reg=best_l2,
        )
        oof_delta[val_mask] = fold_model.predict_delta(x_centered[val_mask])
        fold_logs.append(
            {
                "val_fold": val_fold,
                "best_l2": float(best_l2),
                "inner_mrr": round(best_inner_mrr, 6),
                "coef": {k: round(float(v), 6) for k, v in zip(QM01_FEATURE_NAMES, fold_model.coef)},
            }
        )

    # Fit production model across all 5 dev folds with median chosen L2
    median_l2 = float(np.median([fl["best_l2"] for fl in fold_logs])) if fold_logs else 2.0
    prod_model = NonNegativeQMCombiner.fit(
        x_centered,
        base_scores,
        is_answer,
        group_ids,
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
    neutral_charges: Mapping[str, np.ndarray],
    pos_energies: Mapping[str, Mapping[int, float]],
    neg_energies: Mapping[str, Mapping[int, float]],
    base_scores: np.ndarray,
    is_answer: np.ndarray,
    group_ids: np.ndarray,
    folds: np.ndarray,
    *,
    n_seeds: int = 5,
    base_seed: int = 20261300,
) -> dict[str, Any]:
    """5-seed query-spectrum permutation test (`LCHO-07` graveyard guardrail).

    Permutes query spectra across molecules while keeping candidate QM features fixed,
    re-computes Spectrum x QM features, refits 5-fold OOF `NonNegativeQMCombiner`, and
    verifies zero spectrum-blind static prior leakage.
    """
    base_rr = mrr_at_25_per_molecule(base_scores, is_answer, group_ids)
    keys = sorted(base_rr.keys())
    base_vec = np.array([base_rr[k] for k in keys], dtype=np.float64)

    mol_keys = sorted(
        {
            (str(r.dataset), str(r.molecule_id))
            for r in shortlist_df[["dataset", "molecule_id"]].drop_duplicates().itertuples(index=False)
        }
    )

    lifts: list[float] = []
    for s in range(n_seeds):
        rng = np.random.default_rng(base_seed + s)
        perm_idx = rng.permutation(len(mol_keys))
        perm_spectra = {
            mol_keys[i]: spectra_by_mol.get(mol_keys[int(perm_idx[i])], [])
            for i in range(len(mol_keys))
        }
        raw_p, miss_p = compute_qm01_feature_matrix(
            shortlist_df, perm_spectra, neutral_charges, pos_energies, neg_energies
        )
        xc_p = center_shortlist_features(raw_p, miss_p, group_ids)
        oof_p, _, _ = run_nested_oof_qm01(xc_p, base_scores, is_answer, group_ids, folds)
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


def load_lcho_deltas_aligned(
    base_candidates: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Load archived `LCHO-02`, `LCHO-07`, `LCHO-03` OOF deltas aligned to `base_candidates`."""
    key_cols = ["dataset", "molecule_id", "key", "orig_row"]
    out: dict[str, np.ndarray] = {}
    for name, path in LCHO_BASELINES.items():
        if not path.is_file():
            continue
        df = pd.read_parquet(path, columns=key_cols + ["oof_delta"])
        merged = base_candidates[key_cols].merge(df, on=key_cols, how="left")
        out[name] = merged["oof_delta"].fillna(0.0).to_numpy(dtype=np.float64)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="QM-01 strict 5-fold nested OOF evaluation on dev04")
    ap.add_argument("--aimnet-cache", type=Path, required=True, help="AIMNet2 cache parquet")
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

    # 1. Frozen base stacked scores (`wave_d_s4_t1a_v2_t1c`)
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    base_scores_by_mode: dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, Any]]] = {}

    def _capture(ds: str, ctx: dict[str, Any]):
        tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
        mode = str(ctx["mode"])
        base_scores_by_mode.setdefault(mode, {})[str(ds)] = (
            tot.copy(),
            None if lib_v is None else lib_v.copy(),
            cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
        )
        return tot, lib_v, cut_v

    judge._evaluate_arrangement_on_cube(
        molecules,
        base,
        channels,
        spec,
        tier="dev04",
        modes=("noref", "twins", "nolib"),
        hook=_capture,
        cube_dir=cube_dir,
    )

    nolib_full = np.zeros(len(base), dtype=np.float64)
    for ds, (tot, _, _) in base_scores_by_mode["nolib"].items():
        mask = base["dataset"].astype(str).to_numpy() == ds
        nolib_full[mask] = tot

    # 2. Extract top-25 shortlist & join folds/is_answer/base_score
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

    # 3. Load spectra & AIMNet2 cache -> compute Spectrum x QM features
    spectra_by_mol = load_dev_spectra_by_molecule(DC.DEV_DATASETS)
    cache = load_aimnet_cache(args.aimnet_cache)
    neutral_q, pos_e, neg_e = index_aimnet_outputs(cache)

    raw_x, qm_missing = compute_qm01_feature_matrix(
        shortlist_df, spectra_by_mol, neutral_q, pos_e, neg_e
    )
    gids = shortlist_df["group_id"].to_numpy()
    x_centered = center_shortlist_features(raw_x, qm_missing, gids)

    base_s = shortlist_df["base_nolib"].to_numpy(dtype=np.float64)
    is_ans = shortlist_df["is_answer"].to_numpy(dtype=bool)
    folds = shortlist_df["fold"].to_numpy()

    # 4. Strict 5-fold nested OOF fit (`coef >= 0`, `0%` shrinkage)
    oof_delta_short, prod_model, fold_logs = run_nested_oof_qm01(
        x_centered, base_s, is_ans, gids, folds
    )

    # 5. Pure-NumPy JSON export & exact round-trip parity verification
    model_json = args.out_dir / "qm01_combiner.json"
    prod_model.save_json(model_json)
    reloaded = NonNegativeQMCombiner.load_json(model_json)
    parity_diff = float(np.max(np.abs(prod_model.predict_delta(x_centered) - reloaded.predict_delta(x_centered))))
    if parity_diff > 1e-12:
        raise RuntimeError(f"Pure-NumPy JSON parity failed: max_abs_diff={parity_diff}")

    # 6. Anti-leakage controls + Tanimoto >= 0.5 close-isomer AUC
    null_ctrl = run_null_shuffle_control(oof_delta_short, base_s, is_ans, gids, n_seeds=5)
    perm_ctrl = run_query_spectrum_permutation_test(
        shortlist_df, spectra_by_mol, neutral_q, pos_e, neg_e, base_s, is_ans, gids, folds, n_seeds=5
    )
    close_iso_auc = compute_close_isomer_tanimoto_auc(shortlist_df, oof_delta_short, tanimoto_min=0.50)

    # 7. Write aligned 396,292-row oof_scores.parquet & compare head-to-head vs LCHO baselines
    full_delta = np.zeros(len(base), dtype=np.float64)
    full_delta[shortlist_df["_base_idx"].to_numpy(dtype=np.int64)] = oof_delta_short
    oof_df = base[key_cols].copy()
    oof_df["oof_delta"] = full_delta
    oof_parquet = args.out_dir / "oof_scores.parquet"
    pq.write_table(pa.Table.from_pandas(oof_df, preserve_index=False), oof_parquet, compression="zstd")

    lcho_deltas = load_lcho_deltas_aligned(base)
    head_to_head: dict[str, Any] = {}
    base_rr_nolib = mrr_at_25_per_molecule(base_s, is_ans, gids)
    qm_rr_nolib = mrr_at_25_per_molecule(base_s + oof_delta_short, is_ans, gids)
    mol_order = sorted(base_rr_nolib.keys())
    head_to_head["qm01_vs_base_nolib"] = paired_bootstrap_ci(
        np.array([qm_rr_nolib[k] - base_rr_nolib[k] for k in mol_order])
    )
    short_idx = shortlist_df["_base_idx"].to_numpy(dtype=np.int64)
    lcho_all_short = np.zeros(len(short_idx), dtype=np.float64)
    for lname, ldelta_full in lcho_deltas.items():
        ld_short = ldelta_full[short_idx]
        lcho_all_short += ld_short
        l_rr = mrr_at_25_per_molecule(base_s + ld_short, is_ans, gids)
        comb_rr = mrr_at_25_per_molecule(base_s + ld_short + oof_delta_short, is_ans, gids)
        head_to_head[f"qm01_vs_{lname}_nolib"] = paired_bootstrap_ci(
            np.array([qm_rr_nolib[k] - l_rr[k] for k in mol_order])
        )
        head_to_head[f"{lname}_plus_qm01_vs_{lname}_nolib"] = paired_bootstrap_ci(
            np.array([comb_rr[k] - l_rr[k] for k in mol_order])
        )
    if lcho_deltas:
        lall_rr = mrr_at_25_per_molecule(base_s + lcho_all_short, is_ans, gids)
        comb_all_rr = mrr_at_25_per_molecule(base_s + lcho_all_short + oof_delta_short, is_ans, gids)
        head_to_head["qm01_vs_lcho_all_nolib"] = paired_bootstrap_ci(
            np.array([qm_rr_nolib[k] - lall_rr[k] for k in mol_order])
        )
        head_to_head["lcho_all_plus_qm01_vs_lcho_all_nolib"] = paired_bootstrap_ci(
            np.array([comb_all_rr[k] - lall_rr[k] for k in mol_order])
        )

    report = {
        "scope": args.scope,
        "top_k": int(args.top_k),
        "n_shortlist_rows": int(len(shortlist_df)),
        "qm_coverage_frac": float(np.mean(~qm_missing)),
        "prod_coef": {k: round(float(v), 6) for k, v in zip(QM01_FEATURE_NAMES, prod_model.coef)},
        "json_parity_max_abs_diff": parity_diff,
        "fold_logs": fold_logs,
        "null_shuffle_control": null_ctrl,
        "query_spectrum_permutation_test": perm_ctrl,
        "close_isomer_tanimoto_ge_050": close_iso_auc,
        "head_to_head_nolib": head_to_head,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    report_path = args.out_dir / "qm01_report.json"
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
            "pipeline.results.qm01_mobile_proton.cube_hook:apply_qm01_oof",
            "--out-json",
            str(judge_json),
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
