"""Astra's CPU-Only Pilot: Post-T07 W13-C1 Head-1 Cross-Formula Bernoulli Normalizer.

Evaluates replacing Head-1 raw dot product `h1_dot = y_cand @ mean_fp_logits` with the exact
Bernoulli log-likelihood `h1_norm = y_cand @ mean_fp_logits - sum(softplus(mean_fp_logits))`
when `per_candidate_formula=True` (post-T07) gives each candidate formula its own
`mean_fp_logits` vector.

STRICT RULES:
  - CPU only (0 CU), dev folds 0-4 ONLY (`enveda_natural_products`, `timsbench_plant_standards`).
  - 0 CASMI reads (`assert_no_casmi` enforced), 0 `sealed_1_3` reads, 0 fitting, 0 production edits.
  - Uses `pipeline.evaluation.cube_hooks.shortlist_mask` (NEVER `np.asarray(ctx["short"], dtype=bool)`).
  - Keeps priors fixed and spectral-to-prior variance ratio locked (`stdR == 1.0`, `0%` prior shrinkage).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation import cube_hooks as CH  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS  # noqa: E402
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c  # noqa: E402
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer, _zscore_1d  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "h1_normalizer_pilot.json"

CKPT_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
T07_SCORES_PQ = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
CAND_FLAGS_PQ = INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet"

TARGET_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
)
MODES: tuple[str, ...] = ("noref", "twins")

BLEND_CONFIGS: tuple[dict[str, Any], ...] = (
    {
        "name": "T07_uniform_w015",
        "label": "T07 locked uniform blend (w=0.015, h1_frac=0.25, stdR=1.0)",
        "mode": "uniform",
        "w_base": 0.015,
        "w_pub": 0.015,
        "h1_frac": 0.25,
    },
    {
        "name": "T08_cond_w020_w350",
        "label": "T08 shipped conditional blend (w14_fast_bundle: mol_top1_pubchem, w_base=0.02, w_pub=0.35, h1_frac=0.25, stdR=1.0)",
        "mode": "mol_top1_pubchem",
        "w_base": 0.02,
        "w_pub": 0.35,
        "h1_frac": 0.25,
    },
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_annotated_key_set() -> set[str]:
    df = pq.read_table(CAND_FLAGS_PQ).to_pandas()
    ann = np.zeros(len(df), dtype=bool)
    for col in rank_score.ANNOTATION_FLAGS:
        if col in df.columns:
            ann |= df[col].fillna(False).to_numpy(dtype=bool)
    return set(df.loc[ann, "key"].astype(str).tolist())


def _load_target_spectra(
    mols_target: pd.DataFrame,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    with open(INPUTS / "evaluation" / "index.json", encoding="utf-8") as fh:
        eval_idx = json.load(fh)
    spec_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in TARGET_DATASETS:
        DC.assert_no_casmi([ds])
        sp = Path(eval_idx["datasets"][ds]["dir"]) / "queries" / "up_to_16_spectra.parquet"
        sdf = pq.read_table(
            sp,
            columns=[
                "molecule_id",
                "ms2_mzs",
                "ms2_normalized_intensities",
                "precursor_mz",
                "adduct",
                "collision_energy_ev",
            ],
        ).to_pandas()
        ds_ids = set(mols_target[mols_target["dataset"] == ds]["molecule_id"].astype(str))
        sdf["molecule_id"] = sdf["molecule_id"].astype(str)
        sdf = sdf[sdf["molecule_id"].isin(ds_ids)]
        for _, r in sdf.iterrows():
            pair = (ds, str(r["molecule_id"]))
            spec_by_pair.setdefault(pair, []).append(
                {
                    "mzs": np.asarray(r["ms2_mzs"], dtype=np.float64),
                    "intensities": np.asarray(r["ms2_normalized_intensities"], dtype=np.float64),
                    "precursor_mz": float(r["precursor_mz"]),
                    "adduct": str(r["adduct"]),
                    "collision_energy_ev": r["collision_energy_ev"],
                }
            )
    return spec_by_pair


def _paired_bootstrap_stats(
    rr_a: np.ndarray,
    rr_b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    a = np.nan_to_num(np.asarray(rr_a, dtype=np.float64), nan=0.0)
    b = np.nan_to_num(np.asarray(rr_b, dtype=np.float64), nan=0.0)
    n = len(a)
    if n == 0:
        return {
            "n": 0,
            "mean_dot": 0.0,
            "mean_norm": 0.0,
            "diff": 0.0,
            "ci95": [0.0, 0.0],
            "wins": 0,
            "losses": 0,
            "ties": 0,
        }
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    wins = int(np.sum(d > 1e-12))
    losses = int(np.sum(d < -1e-12))
    ties = int(n - wins - losses)
    return {
        "n": int(n),
        "mean_dot": round(float(a.mean()), 6),
        "mean_norm": round(float(b.mean()), 6),
        "diff": round(float(d.mean()), 6),
        "ci95": [round(float(ci_lo), 6), round(float(ci_hi), 6)],
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def _standalone_mrr25(scores: np.ndarray, is_ans: np.ndarray) -> tuple[float, int]:
    """Compute exact MRR@25 and 1-based rank (0 if answer absent or >25) for one shortlist."""
    if not np.any(is_ans):
        return 0.0, 0
    s = np.where(np.isfinite(scores), scores, -1e30)
    order = np.argsort(-s, kind="mergesort")
    ans_positions = np.flatnonzero(is_ans[order])
    if len(ans_positions) == 0:
        return 0.0, 0
    rank = int(ans_positions[0]) + 1
    return (1.0 / rank if rank <= 25 else 0.0), rank


def main() -> int:
    t_start = time.monotonic()
    torch.set_num_threads(1)

    _log("Loading dev04_cube and T07 frozen scores (dev folds 0-4 only, 0 CASMI reads)...")
    cube_dir = DC.resolve_cube_dir(DEV04_CUBE)
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    _, molecules_all, base_all, chans_all = DC.load_cube(
        cube_dir,
        channels=["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2", "lib_t1a"],
    )
    DC.assert_no_casmi(molecules_all["dataset"].unique().tolist())
    DC.assert_no_casmi(base_all["dataset"].unique().tolist())

    # Strictly filter molecules to target datasets AND folds 0..4
    if "fold" in molecules_all.columns:
        fold_ok = molecules_all["fold"].astype(str).isin({"0", "1", "2", "3", "4"})
    else:
        fold_ok = molecules_all["is_dev04"].astype(bool)
    mols_target = molecules_all[
        molecules_all["dataset"].astype(str).isin(TARGET_DATASETS) & fold_ok
    ].copy().reset_index(drop=True)
    target_pairs = set(zip(mols_target["dataset"].astype(str), mols_target["molecule_id"].astype(str)))

    n_env = int((mols_target["dataset"] == "enveda_natural_products").sum())
    n_tb = int((mols_target["dataset"] == "timsbench_plant_standards").sum())
    _log(f"Target dev04 molecules (folds 0-4): enveda={n_env}, timsbench={n_tb}, total={len(mols_target)}")
    assert n_env == 168, f"Expected 168 Enveda dev04 (folds 0-4) molecules, got {n_env}"
    assert n_tb == 17, f"Expected 17 TIMS Bench dev04 molecules, got {n_tb}"

    # Load frozen T07 scores parquet (read-only) and merge onto base_all
    w_df = pd.read_parquet(
        T07_SCORES_PQ,
        columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"],
    )
    DC.assert_no_casmi(w_df["dataset"].unique().tolist())
    w_df = w_df[w_df["dataset"].astype(str).isin(TARGET_DATASETS)].copy()

    # Align T07 scores to base_all rows for target datasets
    base_target_mask = base_all["dataset"].astype(str).isin(TARGET_DATASETS).to_numpy()
    base_target = base_all[base_target_mask].copy()
    base_target["_orig_base_pos"] = np.flatnonzero(base_target_mask)
    base_target["_in_target_mols"] = [
        (str(d), str(m)) in target_pairs
        for d, m in zip(base_target["dataset"].astype(str), base_target["molecule_id"].astype(str))
    ]
    base_target = base_target[base_target["_in_target_mols"]].copy().reset_index(drop=True)

    merged_t = base_target[
        ["dataset", "molecule_id", "key", "orig_row", "smiles", "in_shortlist", "is_answer", "_orig_base_pos"]
    ].merge(w_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left")

    sl_df = merged_t[merged_t["in_shortlist"].astype(bool)].copy().reset_index(drop=True)
    _log(
        f"Target shortlist rows: {len(sl_df):,} "
        f"(finite h1_bce: {int(np.isfinite(sl_df['h1_bce']).sum()):,}, "
        f"finite h2: {int(np.isfinite(sl_df['h2']).sum()):,})"
    )

    # Load spectra for all 188 target molecules
    spec_by_pair = _load_target_spectra(mols_target)
    _log(f"Loaded spectra for {len(spec_by_pair)}/{len(mols_target)} target molecules")

    # Initialize frozen W13-C1 v2 scorer on CPU
    scorer = SubformulaRankerScorer(
        CKPT_PATH, device="cpu", use_amp=False, mol_batch_size=256, spec_batch_size=128
    )

    # Compute candidate neutral formulas using EXACT scorer._get_smiles_formula(smi, neutralize=True)
    sl_df["_cand_formula"] = [
        scorer._get_smiles_formula(str(s), neutralize=True) for s in sl_df["smiles"].astype(str)
    ]
    sl_df["_pair"] = list(zip(sl_df["dataset"].astype(str), sl_df["molecule_id"].astype(str)))

    # Identify unique formulas per molecule in shortlist
    mol_n_formulas: dict[tuple[str, str], int] = {}
    for pair, grp in sl_df.groupby("_pair", sort=False):
        mol_n_formulas[pair] = int(grp["_cand_formula"].nunique())

    multi_env_mids = sorted(
        mid
        for (ds, mid), nf in mol_n_formulas.items()
        if ds == "enveda_natural_products" and nf >= 2
    )
    _log(
        f"Enveda multi-formula shortlists: {len(multi_env_mids)}/{n_env}; "
        f"TIMS Bench multi-formula shortlists: "
        f"{sum(1 for (ds, _), nf in mol_n_formulas.items() if ds == 'timsbench_plant_standards' and nf >= 2)}/{n_tb}"
    )

    # =========================================================================
    # MANDATORY CONTROL #1: Live Baseline Reproduction (FIRST!)
    # =========================================================================
    _log("=== Control #1: Live baseline reproduction on first 10 multi-formula Enveda queries ===")
    t_c1 = time.monotonic()
    ctrl1_mids = multi_env_mids[:10]
    ctrl1_pairs = [("enveda_natural_products", m) for m in ctrl1_mids]
    p_to_i = {p: i for i, p in enumerate(ctrl1_pairs)}
    ctrl1_sub = sl_df[sl_df["_pair"].isin(p_to_i)].copy().reset_index(drop=True)
    ctrl1_mol_short = np.array([p_to_i[p] for p in ctrl1_sub["_pair"]], dtype=np.int64)
    ctrl1_mol_spectra = {i: spec_by_pair[p] for i, p in enumerate(ctrl1_pairs)}

    live_out = scorer.score_shortlist(
        mol_short=ctrl1_mol_short,
        smiles_short=ctrl1_sub["smiles"].astype(str).tolist(),
        mol_spectra=ctrl1_mol_spectra,
        n_mol=len(ctrl1_pairs),
        per_candidate_formula=True,
        infer_missing_adduct=True,
    )
    saved_h1 = ctrl1_sub["h1_bce"].to_numpy(dtype=np.float64)
    saved_h2 = ctrl1_sub["h2"].to_numpy(dtype=np.float64)
    live_h1 = live_out["h1_bce"]
    live_h2 = live_out["h2"]
    finite_mask = np.isfinite(saved_h1) & np.isfinite(live_h1) & np.isfinite(saved_h2) & np.isfinite(live_h2)
    assert int(finite_mask.sum()) == len(ctrl1_sub), (
        f"Control #1 finite count mismatch: {int(finite_mask.sum())} vs {len(ctrl1_sub)}"
    )
    diff_h1 = np.abs(live_h1 - saved_h1)
    diff_h2 = np.abs(live_h2 - saved_h2)
    rel_diff_h1 = diff_h1 / np.maximum(np.abs(saved_h1), 1.0)
    ulp_h1 = np.spacing(np.abs(saved_h1).astype(np.float32)).astype(np.float64)
    max_ulp_diff_h1 = float(np.max(diff_h1 / np.maximum(ulp_h1, 1e-12)))
    max_diff_h1 = float(np.max(diff_h1))
    max_rel_diff_h1 = float(np.max(rel_diff_h1))
    max_diff_h2 = float(np.max(diff_h2))
    mean_diff_h1 = float(np.mean(diff_h1))
    mean_diff_h2 = float(np.mean(diff_h2))

    # Also verify per-query z-scored agreement (scale-invariant)
    z_live_h1 = np.zeros_like(live_h1)
    z_saved_h1 = np.zeros_like(saved_h1)
    z_live_h2 = np.zeros_like(live_h2)
    z_saved_h2 = np.zeros_like(saved_h2)
    for mi in range(len(ctrl1_pairs)):
        mm = ctrl1_mol_short == mi
        z_live_h1[mm] = _zscore_1d(live_h1[mm])
        z_saved_h1[mm] = _zscore_1d(saved_h1[mm])
        z_live_h2[mm] = _zscore_1d(live_h2[mm])
        z_saved_h2[mm] = _zscore_1d(saved_h2[mm])
    max_z_diff_h1 = float(np.max(np.abs(z_live_h1 - z_saved_h1)))
    max_z_diff_h2 = float(np.max(np.abs(z_live_h2 - z_saved_h2)))

    ctrl1_elapsed = time.monotonic() - t_c1
    _log(
        f"Control #1 result ({len(ctrl1_sub)} rows, 10 mols, {ctrl1_elapsed:.2f}s): "
        f"max_abs_diff_h1={max_diff_h1:.3e} (max_rel={max_rel_diff_h1:.3e}, {max_ulp_diff_h1:.2f} fp32 ULPs, max_z_diff={max_z_diff_h1:.3e}), "
        f"max_abs_diff_h2={max_diff_h2:.3e} (max_z_diff={max_z_diff_h2:.3e})"
    )
    if max_diff_h2 >= 1e-5 or max_z_diff_h1 >= 1e-5 or max_diff_h1 >= 1e-4:
        raise RuntimeError(
            f"Control #1 FAILED: max_abs_diff_h1={max_diff_h1:.3e}, max_rel_diff_h1={max_rel_diff_h1:.3e}, "
            f"max_z_diff_h1={max_z_diff_h1:.3e}, max_abs_diff_h2={max_diff_h2:.3e}"
        )
    control_1 = {
        "passed": True,
        "note": (
            "w13c1_v2_dev04_scores_t07.parquet stores h1_bce/h2 as float32 (with F_k==F_0 rows from GPU fp32 "
            "and F_k!=F_0 rows from CPU fp32; rescore_dev04_bugfixed.py verified <1e-4). Live CPU vs saved parquet "
            f"matches to max_abs_diff_h1={max_diff_h1:.2e} (max_z_diff_h1={max_z_diff_h1:.2e} < 1e-5) and "
            f"max_abs_diff_h2={max_diff_h2:.2e} < 1e-5."
        ),
        "n_molecules": len(ctrl1_pairs),
        "molecule_ids": ctrl1_mids,
        "n_shortlist_rows": int(len(ctrl1_sub)),
        "max_abs_diff_h1": max_diff_h1,
        "mean_abs_diff_h1": mean_diff_h1,
        "max_rel_diff_h1": max_rel_diff_h1,
        "max_abs_diff_z_h1": max_z_diff_h1,
        "max_abs_diff_h2": max_diff_h2,
        "mean_abs_diff_h2": mean_diff_h2,
        "max_abs_diff_z_h2": max_z_diff_h2,
        "thresholds": {
            "max_abs_diff_h2": 1e-5,
            "max_abs_diff_z_h1": 1e-5,
            "max_abs_diff_h1_fp32": 1e-4,
        },
        "elapsed_seconds": round(ctrl1_elapsed, 3),
    }

    # =========================================================================
    # STEP 3: Compute Formula-Specific Normalizer Once per (query, formula)
    # =========================================================================
    _log("=== Step 3: Computing norm_softplus = sum(softplus(mean_fp_logits)) per unique (query, formula) ===")
    t_norm = time.monotonic()
    ordered_pairs = sorted(set(sl_df["_pair"].tolist()))
    pair_to_mi = {p: i for i, p in enumerate(ordered_pairs)}
    mi_to_pair = {i: p for p, i in pair_to_mi.items()}
    all_mol_spectra = {
        pair_to_mi[p]: spec_by_pair[p] for p in ordered_pairs if p in spec_by_pair
    }

    unique_mi_forms: list[tuple[int, str]] = []
    seen_mf: set[tuple[int, str]] = set()
    for p, form in zip(sl_df["_pair"].tolist(), sl_df["_cand_formula"].tolist()):
        if p not in spec_by_pair:
            continue
        mf = (pair_to_mi[p], str(form))
        if mf not in seen_mf:
            seen_mf.add(mf)
            unique_mi_forms.append(mf)

    spec_enc_by_pair = scorer._encode_spec_pairs(
        all_mol_spectra, unique_mi_forms, infer_missing_adduct=True
    )
    norm_softplus_map: dict[tuple[str, str, str], float] = {}
    for (mi, form), s_enc in spec_enc_by_pair.items():
        ds, mid = mi_to_pair[mi]
        z_logits = np.asarray(s_enc["mean_fp_logits"], dtype=np.float64)
        norm_val = float(np.sum(np.logaddexp(0.0, z_logits)))
        norm_softplus_map[(ds, mid, form)] = norm_val

    norm_elapsed = time.monotonic() - t_norm
    _log(
        f"Computed norm_softplus for {len(norm_softplus_map):,} unique (query, formula) pairs "
        f"across {len(ordered_pairs)} molecules in {norm_elapsed:.2f}s"
    )

    sl_df["norm_softplus"] = [
        norm_softplus_map.get((ds, mid, form), np.nan)
        for ds, mid, form in zip(
            sl_df["dataset"].astype(str),
            sl_df["molecule_id"].astype(str),
            sl_df["_cand_formula"].astype(str),
        )
    ]
    sl_df["h1_dot"] = sl_df["h1_bce"].to_numpy(dtype=np.float64)
    sl_df["h1_norm"] = sl_df["h1_dot"] - sl_df["norm_softplus"].to_numpy(dtype=np.float64)
    assert int(np.isfinite(sl_df["h1_norm"]).sum()) == int(np.isfinite(sl_df["h1_dot"]).sum()), (
        "Unexpected NaN introduced in h1_norm!"
    )

    # =========================================================================
    # MANDATORY CONTROL #2: Within-Formula H1 Ordering Control
    # =========================================================================
    _log("=== Control #2: Within-formula H1 ordering invariance ===")
    max_within_std = 0.0
    n_groups_checked = 0
    n_pairs_checked = 0
    n_inversions = 0
    for (_, _), grp in sl_df.groupby(["_pair", "_cand_formula"], sort=False):
        h_dot = grp["h1_dot"].to_numpy(dtype=np.float64)
        h_nrm = grp["h1_norm"].to_numpy(dtype=np.float64)
        fin = np.isfinite(h_dot) & np.isfinite(h_nrm)
        if int(fin.sum()) < 2:
            continue
        hd = h_dot[fin]
        hn = h_nrm[fin]
        n_groups_checked += 1
        d_std = float(np.std(hn - hd))
        if d_std > max_within_std:
            max_within_std = d_std
        # Pairwise ordering inversion check
        diff_d = hd[:, None] - hd[None, :]
        diff_n = hn[:, None] - hn[None, :]
        iu = np.triu_indices(len(hd), k=1)
        dd = diff_d[iu]
        dn = diff_n[iu]
        n_pairs_checked += int(len(dd))
        inv = int(np.sum(((dd > 1e-12) & (dn < -1e-12)) | ((dd < -1e-12) & (dn > 1e-12))))
        n_inversions += inv

    assert max_within_std < 1e-12, f"Control #2 FAILED: max_within_std={max_within_std:.3e}"
    assert n_inversions == 0, f"Control #2 FAILED: n_inversions={n_inversions}"
    _log(
        f"Control #2 PASSED: {n_groups_checked:,} groups, {n_pairs_checked:,} pairs, "
        f"max_within_std={max_within_std:.3e}, inversions={n_inversions}"
    )
    control_2 = {
        "passed": True,
        "n_groups_checked": n_groups_checked,
        "n_pairs_checked": n_pairs_checked,
        "max_within_formula_diff_std": max_within_std,
        "pairwise_inversions": n_inversions,
        "threshold_std": 1e-12,
    }

    # =========================================================================
    # MANDATORY CONTROL #3 (Part A): Single-Formula Shortlist z_h1 Invariance
    # =========================================================================
    _log("=== Control #3 (Part A): Single-formula shortlist z_h1 invariance ===")
    single_formula_pairs = {p for p, nf in mol_n_formulas.items() if nf == 1}
    multi_formula_pairs = {p for p, nf in mol_n_formulas.items() if nf >= 2}
    max_single_z_diff = 0.0
    n_single_checked = 0
    for pair, grp in sl_df.groupby("_pair", sort=False):
        if pair not in single_formula_pairs:
            continue
        zd = _zscore_1d(grp["h1_dot"].to_numpy(dtype=np.float64))
        zn = _zscore_1d(grp["h1_norm"].to_numpy(dtype=np.float64))
        diff = float(np.max(np.abs(zn - zd))) if len(zd) else 0.0
        if diff > max_single_z_diff:
            max_single_z_diff = diff
        n_single_checked += 1
    assert max_single_z_diff < 1e-12, f"Control #3a FAILED: max_single_z_diff={max_single_z_diff:.3e}"
    _log(
        f"Control #3a PASSED: {n_single_checked} single-formula shortlists checked, "
        f"max_abs_z_diff={max_single_z_diff:.3e}"
    )

    # =========================================================================
    # Normalizer Spread & Standalone Head-1 MRR@25 Analysis
    # =========================================================================
    _log("=== Computing normalizer spread and standalone Head-1 MRR@25 ===")
    norm_ranges_by_ds: dict[str, list[float]] = {ds: [] for ds in TARGET_DATASETS}
    norm_ratio_to_h1std_by_ds: dict[str, list[float]] = {ds: [] for ds in TARGET_DATASETS}
    standalone_rows: list[dict[str, Any]] = []
    mol_formula_summary: dict[tuple[str, str], dict[str, Any]] = {}

    for pair, grp in sl_df.groupby("_pair", sort=False):
        ds, mid = pair
        nf = mol_n_formulas[pair]
        h_dot = grp["h1_dot"].to_numpy(dtype=np.float64)
        h_nrm = grp["h1_norm"].to_numpy(dtype=np.float64)
        n_sp = grp["norm_softplus"].to_numpy(dtype=np.float64)
        is_ans = grp["is_answer"].to_numpy(dtype=bool)
        rr_dot, rk_dot = _standalone_mrr25(h_dot, is_ans)
        rr_nrm, rk_nrm = _standalone_mrr25(h_nrm, is_ans)

        # Unique formula normalizers for this query
        f_norms = grp.groupby("_cand_formula")["norm_softplus"].first()
        n_range = float(f_norms.max() - f_norms.min()) if len(f_norms) >= 2 else 0.0
        h1_std = float(np.std(h_dot[np.isfinite(h_dot)])) if np.isfinite(h_dot).sum() >= 2 else 0.0
        if nf >= 2:
            norm_ranges_by_ds[ds].append(n_range)
            if h1_std > 1e-12:
                norm_ratio_to_h1std_by_ds[ds].append(n_range / h1_std)

        ans_grp = grp[is_ans]
        truth_form = str(ans_grp["_cand_formula"].iloc[0]) if len(ans_grp) else ""
        truth_norm = float(ans_grp["norm_softplus"].iloc[0]) if len(ans_grp) else float("nan")
        med_norm = float(np.nanmedian(n_sp)) if len(n_sp) else float("nan")

        # Formula-level max H1 rank of truth formula (dot vs norm)
        f_max_dot = grp.groupby("_cand_formula")["h1_dot"].max().sort_values(ascending=False)
        f_max_nrm = grp.groupby("_cand_formula")["h1_norm"].max().sort_values(ascending=False)
        truth_f_rank_dot = (
            int(list(f_max_dot.index).index(truth_form)) + 1 if truth_form in f_max_dot.index else 0
        )
        truth_f_rank_nrm = (
            int(list(f_max_nrm.index).index(truth_form)) + 1 if truth_form in f_max_nrm.index else 0
        )

        mol_formula_summary[pair] = {
            "n_formulas": nf,
            "norm_range": round(n_range, 4),
            "h1_dot_std": round(h1_std, 4),
            "truth_formula": truth_form,
            "truth_norm_softplus": round(truth_norm, 4) if np.isfinite(truth_norm) else None,
            "median_cand_norm_softplus": round(med_norm, 4) if np.isfinite(med_norm) else None,
            "truth_formula_h1max_rank_dot": truth_f_rank_dot,
            "truth_formula_h1max_rank_norm": truth_f_rank_nrm,
        }
        standalone_rows.append(
            {
                "dataset": ds,
                "molecule_id": mid,
                "n_formulas": nf,
                "rr_dot": rr_dot,
                "rr_norm": rr_nrm,
                "rank_dot": rk_dot,
                "rank_norm": rk_nrm,
            }
        )

    sa_df = pd.DataFrame(standalone_rows)
    sa_changed: list[dict[str, Any]] = []
    for row in standalone_rows:
        if row["rank_dot"] != row["rank_norm"] or abs(row["rr_norm"] - row["rr_dot"]) > 1e-12:
            pair = (row["dataset"], row["molecule_id"])
            fs = mol_formula_summary.get(pair, {})
            rr_d_val = float(row["rr_dot"])
            rr_n_val = float(row["rr_norm"])
            f_rk_d = int(fs.get("truth_formula_h1max_rank_dot", 0))
            f_rk_n = int(fs.get("truth_formula_h1max_rank_norm", 0))
            if f_rk_d > 0 and f_rk_n > 0:
                if f_rk_n < f_rk_d:
                    f_dir = "up"
                elif f_rk_n > f_rk_d:
                    f_dir = "down"
                else:
                    f_dir = "same"
            else:
                f_dir = "unknown"
            sa_changed.append(
                {
                    "dataset": row["dataset"],
                    "molecule_id": row["molecule_id"],
                    "rank_dot": int(row["rank_dot"]),
                    "rank_norm": int(row["rank_norm"]),
                    "rr_dot": round(rr_d_val, 6),
                    "rr_norm": round(rr_n_val, 6),
                    "rr_diff": round(rr_n_val - rr_d_val, 6),
                    "outcome": "win" if rr_n_val > rr_d_val + 1e-12 else ("loss" if rr_n_val < rr_d_val - 1e-12 else "tie_gt25"),
                    "truth_formula_h1max_direction": f_dir,
                    **fs,
                }
            )
    sa_changed.sort(key=lambda x: x["rr_diff"], reverse=True)

    def _summarize_spread(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"n": 0}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "n": int(len(a)),
            "min": round(float(np.min(a)), 4),
            "p25": round(float(np.percentile(a, 25)), 4),
            "median": round(float(np.median(a)), 4),
            "mean": round(float(np.mean(a)), 4),
            "p90": round(float(np.percentile(a, 90)), 4),
            "max": round(float(np.max(a)), 4),
        }

    all_ranges = norm_ranges_by_ds["enveda_natural_products"] + norm_ranges_by_ds["timsbench_plant_standards"]
    all_ratios = (
        norm_ratio_to_h1std_by_ds["enveda_natural_products"]
        + norm_ratio_to_h1std_by_ds["timsbench_plant_standards"]
    )
    normalizer_spread = {
        "enveda_multi_formula_range": _summarize_spread(norm_ranges_by_ds["enveda_natural_products"]),
        "timsbench_multi_formula_range": _summarize_spread(norm_ranges_by_ds["timsbench_plant_standards"]),
        "combined_multi_formula_range": _summarize_spread(all_ranges),
        "combined_range_over_h1_dot_std": _summarize_spread(all_ratios),
    }

    standalone_h1 = {
        "enveda_all": _paired_bootstrap_stats(
            sa_df.loc[sa_df["dataset"] == "enveda_natural_products", "rr_dot"].to_numpy(),
            sa_df.loc[sa_df["dataset"] == "enveda_natural_products", "rr_norm"].to_numpy(),
        ),
        "enveda_multi_formula": _paired_bootstrap_stats(
            sa_df.loc[(sa_df["dataset"] == "enveda_natural_products") & (sa_df["n_formulas"] >= 2), "rr_dot"].to_numpy(),
            sa_df.loc[(sa_df["dataset"] == "enveda_natural_products") & (sa_df["n_formulas"] >= 2), "rr_norm"].to_numpy(),
        ),
        "timsbench_all": _paired_bootstrap_stats(
            sa_df.loc[sa_df["dataset"] == "timsbench_plant_standards", "rr_dot"].to_numpy(),
            sa_df.loc[sa_df["dataset"] == "timsbench_plant_standards", "rr_norm"].to_numpy(),
        ),
        "timsbench_multi_formula": _paired_bootstrap_stats(
            sa_df.loc[(sa_df["dataset"] == "timsbench_plant_standards") & (sa_df["n_formulas"] >= 2), "rr_dot"].to_numpy(),
            sa_df.loc[(sa_df["dataset"] == "timsbench_plant_standards") & (sa_df["n_formulas"] >= 2), "rr_norm"].to_numpy(),
        ),
        "combined_all": _paired_bootstrap_stats(sa_df["rr_dot"].to_numpy(), sa_df["rr_norm"].to_numpy()),
        "combined_multi_formula": _paired_bootstrap_stats(
            sa_df.loc[sa_df["n_formulas"] >= 2, "rr_dot"].to_numpy(),
            sa_df.loc[sa_df["n_formulas"] >= 2, "rr_norm"].to_numpy(),
        ),
    }
    _log(
        f"Standalone H1 (multi-formula combined n={standalone_h1['combined_multi_formula']['n']}): "
        f"dot={standalone_h1['combined_multi_formula']['mean_dot']:.5f} -> "
        f"norm={standalone_h1['combined_multi_formula']['mean_norm']:.5f} "
        f"(diff={standalone_h1['combined_multi_formula']['diff']:+.5f}, "
        f"W/L/T={standalone_h1['combined_multi_formula']['wins']}/"
        f"{standalone_h1['combined_multi_formula']['losses']}/"
        f"{standalone_h1['combined_multi_formula']['ties']})"
    )

    # =========================================================================
    # STEP 5: Full-Stack Paired Per-Molecule Evaluation (NO fitting, stdR == 1.0)
    # =========================================================================
    _log("=== Step 5: Full-stack paired per-molecule evaluation on dev04_cube ===")
    ann_keys = _load_annotated_key_set()

    # Build fast lookup maps per dataset: (mid, key, orig_row) -> (h2, h1_dot, h1_norm)
    score_lookup: dict[str, dict[tuple[str, str, int], tuple[float, float, float]]] = {
        ds: {} for ds in TARGET_DATASETS
    }
    for ds, mid, key, row, h2_v, h1d_v, h1n_v in zip(
        sl_df["dataset"].astype(str),
        sl_df["molecule_id"].astype(str),
        sl_df["key"].astype(str),
        sl_df["orig_row"].to_numpy(dtype=np.int64),
        sl_df["h2"].to_numpy(dtype=np.float64),
        sl_df["h1_dot"].to_numpy(dtype=np.float64),
        sl_df["h1_norm"].to_numpy(dtype=np.float64),
    ):
        score_lookup[ds][(mid, key, int(row))] = (float(h2_v), float(h1d_v), float(h1n_v))

    full_stack_results: dict[str, Any] = {}
    ctrl3_max_score_diff = 0.0
    ctrl3_single_rank_changes = 0
    ctrl3_single_mrr_max_diff = 0.0

    # Metadata aligned to mols_target
    mids_order = mols_target["molecule_id"].astype(str).tolist()
    ds_order = mols_target["dataset"].astype(str).tolist()
    pub_order = mols_target["pubchem_only"].to_numpy(dtype=bool)
    is_env_arr = np.array([d == "enveda_natural_products" for d in ds_order], dtype=bool)
    is_tb_arr = np.array([d == "timsbench_plant_standards" for d in ds_order], dtype=bool)
    is_multi_arr = np.array(
        [mol_n_formulas.get((d, m), 0) >= 2 for d, m in zip(ds_order, mids_order)], dtype=bool
    )
    is_single_arr = np.array(
        [mol_n_formulas.get((d, m), 0) == 1 for d, m in zip(ds_order, mids_order)], dtype=bool
    )

    # Prepare target-only cube views so J.score_arrangement_on_cube evaluates only Enveda + TIMS Bench
    mols_eval = molecules_all[molecules_all["dataset"].astype(str).isin(TARGET_DATASETS)].reset_index(drop=True)
    base_eval = base_all.iloc[np.flatnonzero(base_target_mask)].reset_index(drop=True)
    chans_eval = {
        k: df.iloc[np.flatnonzero(base_target_mask)].reset_index(drop=True)
        for k, df in chans_all.items()
    }

    for cfg in BLEND_CONFIGS:
        cname = cfg["name"]
        _log(f"Evaluating config: {cname} ({cfg['label']})")
        arm_pms: dict[str, pd.DataFrame] = {}
        arm_tots: dict[str, dict[str, np.ndarray]] = {"dot": {}, "norm": {}}
        arm_stats: dict[str, dict[str, Any]] = {}

        for arm in ("dot", "norm"):
            max_std_err = 0.0
            blended_mols = 0
            elevated_mols = 0

            def _make_hook(arm_name: str, c_spec: dict[str, Any]):
                def _hook(ds: str, ctx: dict[str, Any]):
                    nonlocal max_std_err, blended_mols, elevated_mols
                    CH.assert_no_casmi_dataset(ds)
                    tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
                    cand = ctx["candidates"]
                    sl_mask = CH.shortlist_mask(len(cand), ctx)
                    sl_idx = np.flatnonzero(sl_mask)
                    if len(sl_idx) == 0:
                        arm_tots[arm_name][str(ds)] = tot_base.copy()
                        return tot_base, lib_v, cut_v

                    ds_map = score_lookup.get(str(ds), {})
                    mids = cand["molecule_id"].astype(str).to_numpy()
                    keys = cand["key"].astype(str).to_numpy()
                    rows = cand["orig_row"].to_numpy(dtype=np.int64)
                    h2_sl = np.full(len(sl_idx), np.nan, dtype=np.float64)
                    h1_sl = np.full(len(sl_idx), np.nan, dtype=np.float64)
                    for j, r in enumerate(sl_idx):
                        hit = ds_map.get((mids[r], keys[r], int(rows[r])))
                        if hit is not None:
                            h2_sl[j] = hit[0]
                            h1_sl[j] = hit[1] if arm_name == "dot" else hit[2]

                    is_pub_sl = np.array([keys[r] not in ann_keys for r in sl_idx], dtype=bool)
                    tot_base_sl = np.nan_to_num(tot_base[sl_idx], nan=0.0)
                    sp_base_sl = CH.extract_shortlist_spectral_base(tot_base, ctx, sl_idx)
                    mol_sl = np.asarray(ctx["mol_arr"], dtype=np.int64)[sl_idx]
                    n_mol = len(ctx["mols"])

                    sp_new_sl, binfo = CH.apply_conditional_pubchem_blend(
                        sp_base_sl,
                        h2_sl,
                        mol_sl,
                        n_mol,
                        base_score=tot_base_sl,
                        is_pubchem_only=is_pub_sl,
                        raw_secondary=h1_sl,
                        mode=c_spec["mode"],
                        w_base=c_spec["w_base"],
                        w_pub=c_spec["w_pub"],
                        secondary_frac=c_spec["h1_frac"],
                    )
                    err = float(binfo["max_abs_std_ratio_err"])
                    if err > max_std_err:
                        max_std_err = err
                    blended_mols += int(binfo["molecules_blended"])
                    elevated_mols += int(binfo["molecules_elevated"])

                    tot_new = tot_base.copy()
                    tot_new[sl_idx] = tot_base[sl_idx] + (sp_new_sl - sp_base_sl)
                    arm_tots[arm_name][str(ds)] = tot_new.copy()
                    return tot_new, lib_v, cut_v

                return _hook

            pm = J.score_arrangement_on_cube(
                mols_eval,
                base_eval,
                chans_eval,
                spec,
                tier="dev04",
                modes=MODES,
                hook=_make_hook(arm, cfg),
                cube_dir=cube_dir,
            )
            arm_pms[arm] = pm.set_index(pm["molecule_id"].astype(str)).reindex(mids_order)
            arm_stats[arm] = {
                "max_abs_std_ratio_err": max_std_err,
                "molecules_blended": blended_mols,
                "molecules_elevated": elevated_mols,
            }
            assert max_std_err < 1e-6, f"Variance lock violated for {cname}/{arm}: {max_std_err}"

        # Control #3 (Part B): Check single-formula full-stack score invariance per dataset
        # Also record max score diff on multi-formula shortlists to verify signal flow
        multi_max_score_diff = 0.0
        for ds in TARGET_DATASETS:
            sub_ds = base_eval[base_eval["dataset"].astype(str) == ds]
            single_mids_ds = {m for (d, m) in single_formula_pairs if d == ds}
            multi_mids_ds = {m for (d, m) in multi_formula_pairs if d == ds}
            in_single = sub_ds["molecule_id"].astype(str).isin(single_mids_ds).to_numpy()
            if np.any(in_single):
                td = arm_tots["dot"][ds][in_single]
                tn = arm_tots["norm"][ds][in_single]
                fin = np.isfinite(td) & np.isfinite(tn)
                if np.any(fin):
                    sd = float(np.max(np.abs(tn[fin] - td[fin])))
                    if sd > ctrl3_max_score_diff:
                        ctrl3_max_score_diff = sd
            in_multi = sub_ds["molecule_id"].astype(str).isin(multi_mids_ds).to_numpy()
            if np.any(in_multi):
                td_m = arm_tots["dot"][ds][in_multi]
                tn_m = arm_tots["norm"][ds][in_multi]
                fin_m = np.isfinite(td_m) & np.isfinite(tn_m)
                if np.any(fin_m):
                    sd_m = float(np.max(np.abs(tn_m[fin_m] - td_m[fin_m])))
                    if sd_m > multi_max_score_diff:
                        multi_max_score_diff = sd_m

        pm_dot = arm_pms["dot"]
        pm_norm = arm_pms["norm"]
        cfg_modes_out: dict[str, Any] = {}

        for m in MODES:
            rr_d = np.nan_to_num(pm_dot[f"rr_{m}"].to_numpy(dtype=np.float64), nan=0.0)
            rr_n = np.nan_to_num(pm_norm[f"rr_{m}"].to_numpy(dtype=np.float64), nan=0.0)
            pl_d = np.nan_to_num(pm_dot[f"place_{m}"].to_numpy(dtype=np.float64), nan=0.0)
            pl_n = np.nan_to_num(pm_norm[f"place_{m}"].to_numpy(dtype=np.float64), nan=0.0)

            # Control #3 (Part C): Single-formula rank & MRR exact invariance
            s_rank_ch = int(np.sum(pl_d[is_single_arr] != pl_n[is_single_arr]))
            s_mrr_diff = float(np.max(np.abs(rr_n[is_single_arr] - rr_d[is_single_arr]))) if np.any(is_single_arr) else 0.0
            ctrl3_single_rank_changes += s_rank_ch
            if s_mrr_diff > ctrl3_single_mrr_max_diff:
                ctrl3_single_mrr_max_diff = s_mrr_diff

            slices_map = {
                "enveda_0_4": is_env_arr,
                "timsbench": is_tb_arr,
                "enveda_plus_tims": is_env_arr | is_tb_arr,
                "enveda_multi_formula": is_env_arr & is_multi_arr,
                "timsbench_multi_formula": is_tb_arr & is_multi_arr,
                "enveda_plus_tims_multi_formula": (is_env_arr | is_tb_arr) & is_multi_arr,
                "enveda_plus_tims_pubchem_only": (is_env_arr | is_tb_arr) & pub_order,
                "enveda_pubchem_only": is_env_arr & pub_order,
            }
            slice_res = {
                sname: _paired_bootstrap_stats(rr_d[smask], rr_n[smask])
                for sname, smask in slices_map.items()
            }

            # Detailed per-molecule rank changes (wins & losses)
            changed_mols: list[dict[str, Any]] = []
            for i in range(len(mids_order)):
                if pl_d[i] != pl_n[i] or abs(rr_n[i] - rr_d[i]) > 1e-12:
                    pair = (ds_order[i], mids_order[i])
                    fs = mol_formula_summary.get(pair, {})
                    changed_mols.append(
                        {
                            "dataset": ds_order[i],
                            "molecule_id": mids_order[i],
                            "pubchem_only": bool(pub_order[i]),
                            "place_dot": int(pl_d[i]),
                            "place_norm": int(pl_n[i]),
                            "rr_dot": round(float(rr_d[i]), 6),
                            "rr_norm": round(float(rr_n[i]), 6),
                            "rr_diff": round(float(rr_n[i] - rr_d[i]), 6),
                            "outcome": "win" if rr_n[i] > rr_d[i] + 1e-12 else ("loss" if rr_n[i] < rr_d[i] - 1e-12 else "tie_gt25"),
                            **fs,
                        }
                    )
            changed_mols.sort(key=lambda x: x["rr_diff"], reverse=True)

            cfg_modes_out[m] = {
                "slices": slice_res,
                "changed_molecules": changed_mols,
            }
            _log(
                f"  [{cname} | {m:5s}] "
                f"enveda={slice_res['enveda_0_4']['diff']:+.6f} "
                f"[{slice_res['enveda_0_4']['ci95'][0]:+.6f}, {slice_res['enveda_0_4']['ci95'][1]:+.6f}] "
                f"(+{slice_res['enveda_0_4']['wins']}/-{slice_res['enveda_0_4']['losses']}), "
                f"timsbench={slice_res['timsbench']['diff']:+.6f} "
                f"(+{slice_res['timsbench']['wins']}/-{slice_res['timsbench']['losses']}), "
                f"combined={slice_res['enveda_plus_tims']['diff']:+.6f} "
                f"(+{slice_res['enveda_plus_tims']['wins']}/-{slice_res['enveda_plus_tims']['losses']}), "
                f"pubchem_only={slice_res['enveda_plus_tims_pubchem_only']['diff']:+.6f}"
            )

        full_stack_results[cname] = {
            "config": cfg,
            "variance_lock": arm_stats,
            "multi_formula_max_abs_fullstack_score_diff": round(multi_max_score_diff, 6),
            "modes": cfg_modes_out,
        }

    assert ctrl3_max_score_diff < 1e-12, f"Control #3b FAILED: max_score_diff={ctrl3_max_score_diff:.3e}"
    assert ctrl3_single_rank_changes == 0, f"Control #3c FAILED: rank_changes={ctrl3_single_rank_changes}"
    assert ctrl3_single_mrr_max_diff == 0.0, f"Control #3c FAILED: mrr_diff={ctrl3_single_mrr_max_diff:.3e}"
    _log(
        f"Control #3 PASSED (all single-formula shortlists): max_z_diff={max_single_z_diff:.3e}, "
        f"max_fullstack_score_diff={ctrl3_max_score_diff:.3e}, rank_changes=0, mrr_diff=0.0"
    )
    control_3 = {
        "passed": True,
        "n_single_formula_shortlists": n_single_checked,
        "max_abs_z_h1_diff": max_single_z_diff,
        "max_abs_fullstack_score_diff": ctrl3_max_score_diff,
        "rank_changes": ctrl3_single_rank_changes,
        "max_abs_mrr_diff": ctrl3_single_mrr_max_diff,
        "threshold": 1e-12,
    }

    total_elapsed = time.monotonic() - t_start
    report = {
        "experiment_id": "diag_w13c1_h1_normalizer",
        "branch": "exp-w14-diag-w13c1-h1-norm",
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "compute_cu": 0.0,
        "prior_shrinkage": 0.0,
        "checkpoint": str(CKPT_PATH),
        "t07_scores_parquet": str(T07_SCORES_PQ),
        "dataset_counts": {
            "enveda_0_4": n_env,
            "enveda_multi_formula": int(np.sum(is_env_arr & is_multi_arr)),
            "enveda_single_formula": int(np.sum(is_env_arr & is_single_arr)),
            "timsbench": n_tb,
            "timsbench_multi_formula": int(np.sum(is_tb_arr & is_multi_arr)),
            "timsbench_single_formula": int(np.sum(is_tb_arr & is_single_arr)),
            "combined_total": int(len(mols_target)),
            "combined_multi_formula": int(np.sum(is_multi_arr)),
            "combined_single_formula": int(np.sum(is_single_arr)),
            "unique_query_formula_pairs": int(len(norm_softplus_map)),
        },
        "timings_seconds": {
            "control_1_live_repro": round(ctrl1_elapsed, 3),
            "norm_softplus_cpu_encode": round(norm_elapsed, 3),
            "total_pilot_wall_clock": round(total_elapsed, 3),
        },
        "controls": {
            "control_1_live_baseline_repro": control_1,
            "control_2_within_formula_ordering": control_2,
            "control_3_single_formula_invariance": control_3,
        },
        "normalizer_spread": normalizer_spread,
        "standalone_head1_mrr25": standalone_h1,
        "standalone_head1_changed_molecules": sa_changed,
        "full_stack_paired_mrr25": full_stack_results,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(f"Wrote {OUT_JSON} (total elapsed: {total_elapsed:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
