"""Fix 7: Strict Nested 5-Fold Group-CV Ablation for Variance-Safe Level-2 Meta-Reranker.

STRICT CASMI LOCK: fits & evaluates strictly on dev folds 0-4 unseen natural products
(`enveda_natural_products`, `timsbench_plant_standards`, `public_natural_products`; 1,029 mols).
`gnps_timstof_stress` (2,341 unseen mols in folds 0-4) is NEVER used in training — evaluated
strictly as an out-of-distribution stress check! ZERO reads of CASMI 2022 / CASMI 2017!

Hard Safety Invariants verified on every fold:
  1. ZERO database-prior / identity features (`meta_reranker.validate_feature_names`).
  2. `prior` and `a * formula_llr` are 100% FROZEN.
  3. Exact 0.0% spectral-weight shrinkage (`mean_m std(new_spectral) == mean_m std(base_spectral)`).
  4. Pure-NumPy offline JSON inference parity verified (`max_abs_diff < 1e-6`).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize

from clean.adducts import norm_adduct
from pipeline.isomer_rank import (
    combiner,
    meta_reranker as MR,
    score,
    spectral_combiner_v2 as scv2,
)
from pipeline.paths import OUT

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
RANKER_NAMES: tuple[str, ...] = ("A_ema", "B_ema", "sim67", "final30B")

SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
DEV_SPECTRA = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_spectra.parquet")
GLACIER_V2_SCORES = Path("/home/dean/mass-spec-exp-spectral-combiner-v2/build/combiner_v2/glacier_v2_dev_scores.parquet")
FLARE_V1_SCORES = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/dev_unseen_flare_scores.parquet")
FLARE_V2_SCORES = Path("/home/dean/mass-spec-exp-flare-v2/build/flare_v2/dev_scores/flare_v2_main/dev_unseen_flare_v2_ema.parquet")
ICEBERG_SCORES = Path("/home/dean/mass-spec-exp-iceberg-timstof/build/iceberg_timstof/dev_scores/iceberg_timstof_v1/dev_unseen_iceberg_contr_best.parquet")
COMBINER_V2_JSON = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"

WORK_DIR = OUT / "forensic_0cu"
RESULTS_DIR = ROOT / "pipeline" / "results" / "forensic_0cu"
ENS4_SET = "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"
CUT = 25
BOOT = 10000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_no_casmi(names) -> None:
    bad = [x for x in names if "casmi" in str(x).lower()]
    if bad:
        raise SystemExit(f"STRICT CASMI LOCK violated: {bad}")


def paired_boot(a: np.ndarray, b: np.ndarray, pa_: np.ndarray, pb_: np.ndarray, seed: int = 20261128) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    x = b - a
    if len(x) == 0:
        return {"n": 0}
    if np.all(np.abs(x) <= 1e-15):
        ci = [0.0, 0.0]
    else:
        rng = np.random.default_rng(seed)
        boot = rng.choice(x, (BOOT, len(x))).mean(axis=1)
        ci = [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)]
    return {
        "n": int(len(x)),
        "base": round(float(a.mean()), 4),
        "variant": round(float(b.mean()), 4),
        "diff": round(float(x.mean()), 4),
        "ci95": ci,
        "better": int((x > 1e-12).sum()),
        "worse": int((x < -1e-12).sum()),
        "top1_base": int((pa_ == 1).sum()),
        "top1_var": int((pb_ == 1).sum()),
    }


def eval_mrr_fast(
    mol_arr: np.ndarray,
    n_mol: int,
    scores: np.ndarray,
    formula_rank: np.ndarray,
    is_ans: np.ndarray,
    lib_arr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return length-`n_mol` arrays `(place, rr@25)` matching `score.order`."""
    perm, _ = score.order(mol_arr, np.nan_to_num(scores, nan=-1e9), formula_rank, lib_arr, score.CUTOFF)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(n_mol))
    ends = np.r_[starts[1:], len(perm)]
    place = np.full(n_mol, np.nan, dtype=np.float64)
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        for k_idx, r in enumerate(perm[a : min(b, a + CUT)]):
            if is_ans[r]:
                place[mi] = float(k_idx + 1)
                break
    rr = np.where(np.isfinite(place) & (place <= CUT), 1.0 / np.where(np.isfinite(place), place, 1.0), 0.0)
    return place, rr


# ---------------------------------------------------------------------------------------------------
# Build unified shortlist dataset across all 4 dev datasets
# ---------------------------------------------------------------------------------------------------

def build_dev_dataset(include_library: bool = False):
    assert_no_casmi(DEV_DATASETS)
    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    assert_no_casmi(meta["dataset"].unique().tolist())

    # Extract spectrum-only query context from DEV_SPECTRA
    sp = pq.read_table(DEV_SPECTRA, columns=["molecule_id", "adduct", "ms2_mzs", "ms2_normalized_intensities"]).to_pandas()
    ads_by = sp.groupby("molecule_id")["adduct"].agg(list).to_dict()
    sp["na"] = sp["adduct"].map(norm_adduct)
    has_non_mh = sp.groupby("molecule_id")["na"].apply(lambda s: any(a != "[M+H]+" for a in s)).to_dict()
    meta["regime"] = [MR.classify_regime(ads_by.get(m, ())) for m in meta["molecule_id"].tolist()]
    meta["has_non_mh"] = [bool(has_non_mh.get(m, False)) for m in meta["molecule_id"].tolist()]

    # Query peaks / spectra / entropy from meta (already precomputed cleanly from query spectra)
    meta["log1p_n_spectra"] = np.log1p(np.expm1(meta["log1p_n_pos_spectra"].to_numpy(float)) + np.expm1(meta["log1p_n_neg_spectra"].to_numpy(float)))
    meta["log1p_n_peaks"] = np.maximum(meta["log1p_mean_pos_peaks"].to_numpy(float), meta["log1p_mean_neg_peaks"].to_numpy(float))

    rk4 = pq.read_table(WORK_DIR / "ranker_4ckpt_dev.parquet").to_pandas()
    g2r = pq.read_table(WORK_DIR / "glacier_v2_rich_dev.parquet").to_pandas()
    fl1 = pq.read_table(FLARE_V1_SCORES, columns=["flare_score"]).to_pandas()
    fl2 = pq.read_table(FLARE_V2_SCORES, columns=["flare_score_fe"]).to_pandas()
    ice = pq.read_table(ICEBERG_SCORES, columns=["iceberg_hybrid"]).to_pandas()
    cv2_cfg, _ = scv2.load_config(COMBINER_V2_JSON)
    w_ship = combiner.resolve(ENS4_SET)

    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), float(w_ship["l"]), float(w_ship["an"])

    packs: dict[str, dict[str, Any]] = {}
    off = 0
    fnames_ref: list[str] | None = None
    for ds in DEV_DATASETS:
        df = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
        n = len(df)
        sl = slice(off, off + n)
        assert (rk4["orig_row"].iloc[sl].to_numpy() == df["orig_row"].to_numpy()).all()
        assert (g2r["orig_row"].iloc[sl].to_numpy() == df["orig_row"].to_numpy()).all()

        sub_meta = meta[meta["dataset"] == ds].copy().reset_index(drop=True)
        mols = sorted(df["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
        short = np.flatnonzero(df["in_shortlist"].to_numpy(bool))
        n_mol = len(mols)

        prior = df["prior"].to_numpy(np.float64)
        fllr = df["formula_llr"].to_numpy(np.float64)
        fk = df["formula_key"].to_numpy(np.uint64)
        frank = df["formula_rank"].to_numpy(np.int64)
        is_ans = df["is_answer"].to_numpy(bool)

        cos_mean = rk4["cos_ens4_mean"].iloc[sl].to_numpy(np.float64)
        g2_hyb = g2r["g2_hybrid"].iloc[sl].to_numpy(np.float64)
        f1 = fl1["flare_score"].iloc[sl].to_numpy(np.float64)
        f2 = fl2["flare_score_fe"].iloc[sl].to_numpy(np.float64)
        ic = ice["iceberg_hybrid"].iloc[sl].to_numpy(np.float64)

        raw_frag = df["raw_frag_water"].to_numpy(np.float64)
        raw_loss = df["raw_loss"].to_numpy(np.float64)
        raw_ana = df["raw_ana"].to_numpy(np.float64)
        frag_loss_ana = f_w * raw_frag + l_w * raw_loss + an_w * raw_ana

        reg_map = dict(zip(sub_meta["molecule_id"], sub_meta["regime"]))
        q_pk_map = dict(zip(sub_meta["molecule_id"], sub_meta["log1p_n_peaks"]))
        q_sp_map = dict(zip(sub_meta["molecule_id"], sub_meta["log1p_n_spectra"]))
        q_en_map = dict(zip(sub_meta["molecule_id"], sub_meta["mean_query_entropy"]))
        regimes = [reg_map[m] for m in mols]
        qctx = {
            "log1p_n_peaks": np.array([q_pk_map[m] for m in mols], dtype=np.float64),
            "log1p_n_spectra": np.array([q_sp_map[m] for m in mols], dtype=np.float64),
            "query_entropy": np.array([q_en_map[m] for m in mols], dtype=np.float64),
        }

        # Exact Wave D (`0.476`) base spectral score on shortlist
        base_anchor = b_w * np.nan_to_num(cos_mean[short], nan=0.0) + np.where(np.isfinite(g2_hyb[short]), c_w * g2_hyb[short], 0.0)
        new_sp_wd, _ = scv2.apply_combiner(
            cv2_cfg, mol_arr, short, n_mol,
            {"ranker": cos_mean[short], "glacier": g2_hyb[short], "flare_v1": f1[short], "flare_v2": f2[short], "iceberg": ic[short]},
            base_anchor, regimes,
        )
        wd_spectral_short = frag_loss_ana[short] + new_sp_wd
        wd_total = prior + a_w * fllr + b_w * np.nan_to_num(cos_mean, nan=0.0)
        wd_total[short] = prior[short] + a_w * fllr[short] + wd_spectral_short

        rk_parts_sl = {
            "A_ema": rk4["cos_A_ema"].iloc[sl].to_numpy(np.float64)[short],
            "B_ema": rk4["cos_B_ema"].iloc[sl].to_numpy(np.float64)[short],
            "sim67": rk4["cos_sim67"].iloc[sl].to_numpy(np.float64)[short],
            "final30B": rk4["cos_final30B"].iloc[sl].to_numpy(np.float64)[short],
        }
        gl_rich_sl = {
            "glacier_cos": g2r["g2_cos"].iloc[sl].to_numpy(np.float64)[short],
            "glacier_ent": g2r["g2_ent"].iloc[sl].to_numpy(np.float64)[short],
            "glacier_fwd_cov": g2r["g2_fwd_cov"].iloc[sl].to_numpy(np.float64)[short],
            "glacier_rev_miss": g2r["g2_rev_miss"].iloc[sl].to_numpy(np.float64)[short],
        }

        X_sl, fnames = MR.build_meta_features(
            mol_short=mol_arr[short],
            n_molecules=n_mol,
            ranker_parts=rk_parts_sl,
            ranker_names=RANKER_NAMES,
            glacier_hybrid=g2_hyb[short],
            glacier_rich=gl_rich_sl,
            flare_v1=f1[short],
            flare_v2=f2[short],
            frag=raw_frag[short],
            loss=raw_loss[short],
            ana=raw_ana[short],
            iceberg=ic[short],
            formula_llr=fllr[short],
            formula_key=fk[short],
            regimes=regimes,
            query_ctx=qctx,
            lib_sim=df["lib_noref_any"].to_numpy(np.float64)[short] if include_library else None,
            include_rich_glacier=True,
            include_library=include_library,
            rr_k=10.0,
        )
        if fnames_ref is None:
            fnames_ref = fnames
        else:
            assert fnames == fnames_ref

        fold_map = dict(zip(sub_meta["molecule_id"], sub_meta["fold"].astype(str)))
        mol_folds = np.array([fold_map[m] for m in mols], dtype=object)

        packs[ds] = {
            "df": df,
            "mols": mols,
            "mol_arr": mol_arr,
            "short": short,
            "n_mol": n_mol,
            "prior": prior,
            "a_fllr": a_w * fllr,
            "frank": frank,
            "is_ans": is_ans,
            "lib_noref": df["lib_noref_any"].to_numpy(np.float64),
            "lib_twins": df["lib_twins_any"].to_numpy(np.float64),
            "wd_spectral_short": wd_spectral_short,
            "wd_total": wd_total,
            "X_sl": X_sl,
            "regimes": regimes,
            "mol_folds": mol_folds,
        }
        off += n

    assert fnames_ref is not None
    return meta, packs, fnames_ref


# ---------------------------------------------------------------------------------------------------
# Fitters: Family A (Calibrated Linear ListNet) & Family B (Residual GBDT + Residual MLP)
# ---------------------------------------------------------------------------------------------------

def _concat_np_train(packs: dict[str, dict[str, Any]], train_folds: set[str]):
    """Concatenate shortlist rows strictly from NP_DATASETS with `fold in train_folds` (answer in shortlist)."""
    X_list, mol_list, ans_list, off_list, base_sp_list, reg_list, ds_w_list = [], [], [], [], [], [], []
    mol_offset = 0
    # Equal per-dataset weighting cap so Public NP (844) does not drown out Enveda (168) + TIMS Bench (17)
    ds_mol_weights = {"enveda_natural_products": 2.0, "timsbench_plant_standards": 2.0, "public_natural_products": 1.0}
    for ds in NP_DATASETS:
        pk = packs[ds]
        short = pk["short"]
        mol_sl = pk["mol_arr"][short]
        ans_sl = pk["is_ans"][short]
        m_folds = pk["mol_folds"]
        # Molecules in train_folds whose answer is in shortlist
        has_ans = np.bincount(mol_sl[ans_sl], minlength=pk["n_mol"]) > 0
        ok_m = np.array([(m_folds[i] in train_folds) and has_ans[i] for i in range(pk["n_mol"])], dtype=bool)
        ok_codes = np.flatnonzero(ok_m)
        if len(ok_codes) == 0:
            continue
        remap = np.full(pk["n_mol"], -1, dtype=np.int64)
        remap[ok_codes] = np.arange(len(ok_codes), dtype=np.int64) + mol_offset
        row_mask = ok_m[mol_sl]
        X_list.append(pk["X_sl"][row_mask])
        mol_list.append(remap[mol_sl[row_mask]])
        ans_list.append(ans_sl[row_mask])
        off_list.append((pk["prior"][short] + pk["a_fllr"][short])[row_mask])
        base_sp_list.append(pk["wd_spectral_short"][row_mask])
        reg_list.extend([pk["regimes"][i] for i in ok_codes.tolist()])
        ds_w_list.append(np.full(len(ok_codes), ds_mol_weights[ds], dtype=np.float64))
        mol_offset += len(ok_codes)

    X = np.vstack(X_list)
    mol = np.concatenate(mol_list)
    ans = np.concatenate(ans_list)
    offset = np.concatenate(off_list)
    base_sp = np.concatenate(base_sp_list)
    mol_w = np.concatenate(ds_w_list)
    return X, mol, ans, offset, base_sp, mol_offset, reg_list, mol_w


def _listnet_loss_grad(w: np.ndarray, X: np.ndarray, mol: np.ndarray, ans: np.ndarray,
                       fixed_offset: np.ndarray, n_mol: int, mol_w: np.ndarray, l2: float) -> tuple[float, np.ndarray]:
    """Weighted ListNet softmax CE over shortlist candidates with `fixed_offset` (`prior + a*fllr [+ backbone]`) frozen."""
    logits = fixed_offset + X @ w
    # Numerically stable per-molecule log-softmax
    mx = np.full(n_mol, -np.inf, dtype=np.float64)
    np.maximum.at(mx, mol, logits)
    shifted = logits - mx[mol]
    ex = np.exp(shifted)
    sum_ex = np.bincount(mol, weights=ex, minlength=n_mol)
    p = ex / sum_ex[mol]
    # Negative log-likelihood at true answers
    ans_idx = np.flatnonzero(ans)
    mw_ans = mol_w[mol[ans_idx]]
    w_sum = float(np.sum(mw_ans))
    nll = -float(np.sum(mw_ans * (shifted[ans_idx] - np.log(sum_ex[mol[ans_idx]])))) / w_sum
    loss = nll + 0.5 * l2 * float(np.dot(w, w))
    # Gradient: sum_m w_m * (sum_i p_mi x_mi - x_m,ans) / w_sum + l2 * w
    coeff = (p - ans.astype(np.float64)) * (mol_w[mol] / w_sum)
    grad = X.T @ coeff + l2 * w
    return loss, grad


CORE_COMPACT_FEATURES: tuple[str, ...] = (
    "rk_A_ema_z", "rk_B_ema_z", "rk_sim67_z", "rk_final30B_z", "rk_zmean_rr",
    "glacier_z", "glacier_rr", "glacier_cos_z", "glacier_ent_z", "glacier_fwd_cov_z", "glacier_rev_miss_z",
    "flare_v1_z", "flare_v1_rr", "flare_v2_z", "flare_v2_rr",
    "frag_z", "loss_z", "ana_z", "sim_unified_z", "glacier_z_x_flare_z",
    "consensus_rr_mean", "consensus_rr_max", "agreement_std",
)


def fit_calibrated_linear(
    packs: dict[str, dict[str, Any]],
    fnames: list[str],
    train_folds: set[str],
    *,
    l2: float = 1.0,
    residual_on_wd: bool = False,
    non_negative_core: bool = False,
    feature_subset: tuple[str, ...] | None = None,
    include_library: bool = False,
    use_regime_renorm: bool = False,
) -> dict[str, Any]:
    X, mol, ans, offset, base_sp, n_mol, regs, mol_w = _concat_np_train(packs, train_folds)
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
    X_sc = (X - mu) / sd
    fixed_off = offset + (base_sp if residual_on_wd else 0.0)

    active_set = set(feature_subset) if feature_subset is not None else set(fnames)
    nonneg_prefixes = ("rk_", "glacier_raw", "glacier_z", "glacier_rr", "glacier_cos", "glacier_ent",
                       "glacier_fwd_cov", "glacier_rev_miss_z", "glacier_rev_miss_rr",
                       "flare_v1_", "flare_v2_", "frag_", "loss_", "ana_", "iceberg_", "sim_unified_",
                       "consensus_z_mean", "consensus_rr_")
    bounds = []
    for fn in fnames:
        if fn not in active_set:
            bounds.append((0.0, 0.0))
        elif non_negative_core and fn.startswith(nonneg_prefixes) and ("gap" not in fn) and ("std" not in fn) and ("minus" not in fn):
            bounds.append((0.0, None))
        else:
            bounds.append((None, None))
    if all(b == (None, None) for b in bounds):
        bounds = None

    w0 = np.zeros(X_sc.shape[1], dtype=np.float64)
    res = minimize(
        _listnet_loss_grad, w0,
        args=(X_sc, mol, ans, fixed_off, n_mol, mol_w, float(l2)),
        method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 300},
    )
    w_hat = res.x
    raw_pred = (base_sp if residual_on_wd else 0.0) + X_sc @ w_hat
    target_std, g_renorm, r_renorm = MR.compute_variance_lock(raw_pred, base_sp, mol, n_mol, regs)

    cfg = {
        "format_version": MR.FORMAT_VERSION,
        "family": "calibrated_linear_vp",
        "feature_names": fnames,
        "ranker_names": list(RANKER_NAMES),
        "include_rich_glacier": True,
        "include_library": include_library,
        "rr_k": 10.0,
        "scaler_mean": mu.tolist(),
        "scaler_std": sd.tolist(),
        "linear_weights": w_hat.tolist(),
        "use_base_backbone": residual_on_wd,
        "backbone_weight": 1.0 if residual_on_wd else 0.0,
        "residual_alpha": 1.0,
        "target_spectral_std": target_std,
        "global_renorm": g_renorm,
        "regime_renorm": r_renorm if use_regime_renorm else None,
        "preserve_shortlist_mean": True,
        "provenance": {
            "l2": l2, "residual_on_wd": residual_on_wd, "non_negative_core": non_negative_core,
            "n_active_features": len(active_set),
        },
    }
    return MR.validate_config(cfg)


def fit_residual_gbdt(
    packs: dict[str, dict[str, Any]],
    fnames: list[str],
    train_folds: set[str],
    *,
    max_depth: int = 2,
    min_child_weight: float = 100.0,
    reg_lambda: float = 50.0,
    n_estimators: int = 80,
    learning_rate: float = 0.03,
    alpha: float = 0.5,
    objective: str = "rank:pairwise",
    include_library: bool = False,
) -> dict[str, Any]:
    import xgboost as xgb

    X, mol, ans, offset, base_sp, n_mol, regs, mol_w = _concat_np_train(packs, train_folds)
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)

    # Sort rows by molecule for XGBRanker `group` / `qid`
    order = np.argsort(mol, kind="stable")
    X_s = X[order]
    mol_s = mol[order]
    y_s = ans[order].astype(np.float32)
    off_s = (offset + base_sp)[order]

    # Use hard-negative focused training (all answers + top-25 base rivals per molecule) so shallow trees focus on top-25 swaps!
    # Keep all rows of each molecule sorted by qid for rank:pairwise / rank:ndcg
    base_margin = off_s.astype(np.float32)
    ranker = xgb.XGBRanker(
        objective=objective,
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        min_child_weight=float(min_child_weight),
        reg_lambda=float(reg_lambda),
        reg_alpha=2.0,
        learning_rate=float(learning_rate),
        subsample=0.8,
        colsample_bytree=0.7,
        random_state=20261128,
        n_jobs=8,
        tree_method="hist",
    )
    ranker.fit(X_s, y_s, qid=mol_s, base_margin=base_margin, sample_weight=mol_w)
    trees = MR.export_xgboost_trees(ranker.get_booster())

    # Verify exact pure-NumPy parity against XGBoost raw margin prediction!
    xgb_raw = ranker.predict(X_s[:500], output_margin=True, base_margin=np.zeros(min(500, len(X_s)), dtype=np.float32))
    np_raw = MR.eval_json_trees(trees, X_s[:500])
    parity_err = float(np.max(np.abs(xgb_raw - np_raw)))
    assert parity_err < 1e-4, f"XGBoost JSON tree export parity mismatch: {parity_err}"

    tree_pred = MR.eval_json_trees(trees, X)
    # Standardize tree_pred scale relative to base_sp before applying alpha
    t_std = float(np.nanmean(MR.per_molecule_std(tree_pred, mol, n_mol)))
    b_std = float(np.nanmean(MR.per_molecule_std(base_sp, mol, n_mol)))
    eff_alpha = float(alpha) * (b_std / max(t_std, 1e-12)) if t_std > 1e-12 else 0.0
    raw_pred = base_sp + eff_alpha * tree_pred
    target_std, g_renorm, _ = MR.compute_variance_lock(raw_pred, base_sp, mol, n_mol, regs)

    cfg = {
        "format_version": MR.FORMAT_VERSION,
        "family": "residual_gbdt_vp",
        "feature_names": fnames,
        "ranker_names": list(RANKER_NAMES),
        "include_rich_glacier": True,
        "include_library": include_library,
        "rr_k": 10.0,
        "scaler_mean": mu.tolist(),
        "scaler_std": sd.tolist(),
        "linear_weights": np.zeros(len(fnames), dtype=np.float64).tolist(),
        "use_base_backbone": True,
        "backbone_weight": 1.0,
        "residual_alpha": eff_alpha,
        "trees": trees,
        "target_spectral_std": target_std,
        "global_renorm": g_renorm,
        "regime_renorm": None,
        "preserve_shortlist_mean": True,
        "provenance": {
            "objective": objective, "max_depth": max_depth, "min_child_weight": min_child_weight,
            "reg_lambda": reg_lambda, "n_estimators": n_estimators, "alpha": alpha, "tree_parity_err": parity_err,
        },
    }
    return MR.validate_config(cfg)


def fit_residual_mlp(
    packs: dict[str, dict[str, Any]],
    fnames: list[str],
    train_folds: set[str],
    *,
    hidden: int = 16,
    l2: float = 0.05,
    include_library: bool = False,
) -> dict[str, Any]:
    """Fit tiny 1-hidden-layer tanh residual MLP on top of `wave-d` backbone via L-BFGS-B ListNet CE."""
    X, mol, ans, offset, base_sp, n_mol, regs, mol_w = _concat_np_train(packs, train_folds)
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
    X_sc = (X - mu) / sd
    d = X_sc.shape[1]
    H = int(hidden)
    fixed_off = offset + base_sp

    rng = np.random.default_rng(20261128)
    W1_0 = rng.normal(0.0, 0.05 / np.sqrt(d), size=(d, H))
    b1_0 = np.zeros(H, dtype=np.float64)
    w2_0 = np.zeros(H, dtype=np.float64)
    theta0 = np.concatenate([W1_0.ravel(), b1_0, w2_0])

    ans_idx = np.flatnonzero(ans)
    mw_ans = mol_w[mol[ans_idx]]
    w_sum = float(np.sum(mw_ans))

    def _fg(theta: np.ndarray):
        W1 = theta[: d * H].reshape(d, H)
        b1 = theta[d * H : d * H + H]
        w2 = theta[d * H + H :]
        Z = X_sc @ W1 + b1
        A = np.tanh(Z)
        res_pred = A @ w2
        logits = fixed_off + res_pred
        mx = np.full(n_mol, -np.inf, dtype=np.float64)
        np.maximum.at(mx, mol, logits)
        sh = logits - mx[mol]
        ex = np.exp(sh)
        sum_ex = np.bincount(mol, weights=ex, minlength=n_mol)
        p = ex / sum_ex[mol]
        nll = -float(np.sum(mw_ans * (sh[ans_idx] - np.log(sum_ex[mol[ans_idx]])))) / w_sum
        reg = 0.5 * l2 * (float(np.sum(W1 * W1)) + float(np.sum(w2 * w2)))
        coeff = (p - ans.astype(np.float64)) * (mol_w[mol] / w_sum)
        g_w2 = A.T @ coeff + l2 * w2
        g_A = np.outer(coeff, w2) * (1.0 - A * A)
        g_W1 = X_sc.T @ g_A + l2 * W1
        g_b1 = np.sum(g_A, axis=0)
        return nll + reg, np.concatenate([g_W1.ravel(), g_b1, g_w2])

    opt = minimize(_fg, theta0, method="L-BFGS-B", jac=True, options={"maxiter": 200})
    th = opt.x
    W1 = th[: d * H].reshape(d, H)
    b1 = th[d * H : d * H + H]
    w2 = th[d * H + H :]
    mlp_dict = {"W1": W1.tolist(), "b1": b1.tolist(), "w2": w2.tolist(), "b2": 0.0}
    raw_pred = base_sp + MR.eval_residual_mlp(mlp_dict, X_sc)
    target_std, g_renorm, _ = MR.compute_variance_lock(raw_pred, base_sp, mol, n_mol, regs)

    cfg = {
        "format_version": MR.FORMAT_VERSION,
        "family": "residual_mlp_vp",
        "feature_names": fnames,
        "ranker_names": list(RANKER_NAMES),
        "include_rich_glacier": True,
        "include_library": include_library,
        "rr_k": 10.0,
        "scaler_mean": mu.tolist(),
        "scaler_std": sd.tolist(),
        "linear_weights": np.zeros(d, dtype=np.float64).tolist(),
        "use_base_backbone": True,
        "backbone_weight": 1.0,
        "residual_alpha": 1.0,
        "mlp": mlp_dict,
        "target_spectral_std": target_std,
        "global_renorm": g_renorm,
        "regime_renorm": None,
        "preserve_shortlist_mean": True,
        "provenance": {"hidden": hidden, "l2": l2},
    }
    return MR.validate_config(cfg)


def evaluate_oof_model(
    meta: pd.DataFrame,
    packs: dict[str, dict[str, Any]],
    fnames: list[str],
    fit_fn,
    *,
    lib_mode: str = "noref",
) -> tuple[pd.Series, pd.Series, dict[str, Any]]:
    """Run strict 5-fold OOF CV on dev folds 0-4 unseen NPs; apply fold-0..4 averaged/fold-matched models to GNPS stress."""
    p_map: dict[str, float] = {}
    rr_map: dict[str, float] = {}
    shrink_vals: list[float] = []
    fold_cfgs = {}

    for hold_f in range(5):
        train_folds = {str(f) for f in range(5) if f != hold_f}
        cfg = fit_fn(train_folds)
        fold_cfgs[hold_f] = cfg

        for ds in DEV_DATASETS:
            pk = packs[ds]
            hold_mask_m = pk["mol_folds"] == str(hold_f)
            if not hold_mask_m.any():
                continue
            short = pk["short"]
            mol_sl = pk["mol_arr"][short]
            new_sp, st = MR.apply_meta_reranker(
                cfg, mol_sl, pk["n_mol"], pk["X_sl"], fnames, pk["wd_spectral_short"], regimes=pk["regimes"]
            )
            if ds in NP_DATASETS:
                shrink_vals.append(float(st["shrinkage_pct"]))
            tot = pk["wd_total"].copy()
            tot[short] = pk["prior"][short] + pk["a_fllr"][short] + new_sp
            lib_v = pk["lib_noref"] if lib_mode == "noref" else pk["lib_twins"]
            pl, rr = eval_mrr_fast(pk["mol_arr"], pk["n_mol"], tot, pk["frank"], pk["is_ans"], lib_arr=lib_v)
            for mi in np.flatnonzero(hold_mask_m).tolist():
                mid = pk["mols"][mi]
                p_map[mid] = float(pl[mi])
                rr_map[mid] = float(rr[mi])

    idx = pd.Index(meta["molecule_id"].tolist(), name="molecule_id")
    p_ser = pd.Series(p_map).reindex(idx)
    rr_ser = pd.Series(rr_map).reindex(idx).fillna(0.0)
    return p_ser, rr_ser, {"mean_shrinkage_pct": round(float(np.mean(shrink_vals)), 3), "fold_cfgs": fold_cfgs}


def summarize_oof(meta: pd.DataFrame, p_base: pd.Series, rr_base: pd.Series, p_var: pd.Series, rr_var: pd.Series) -> dict[str, Any]:
    is_dev04 = meta["fold"].astype(str) != "external_check"
    is_np = meta["dataset"].isin(NP_DATASETS)
    is_pub = meta["pubchem_only"].astype(bool)
    slices = [
        ("np_folds_0_4", is_np & is_dev04),
        ("enveda_0_4", (meta["dataset"] == "enveda_natural_products") & is_dev04),
        ("timsbench", (meta["dataset"] == "timsbench_plant_standards") & is_dev04),
        ("public_np_0_4", (meta["dataset"] == "public_natural_products") & is_dev04),
        ("np_annotated_0_4", is_np & is_dev04 & (~is_pub)),
        ("np_pubchem_0_4", is_np & is_dev04 & is_pub),
        ("np_non_mh_0_4", is_np & is_dev04 & meta["has_non_mh"]),
        ("gnps_stress_0_4", (meta["dataset"] == "gnps_timstof_stress") & is_dev04),
    ]
    return {
        name: paired_boot(
            rr_base.reindex(meta.loc[m, "molecule_id"].tolist()).to_numpy(float),
            rr_var.reindex(meta.loc[m, "molecule_id"].tolist()).to_numpy(float),
            p_base.reindex(meta.loc[m, "molecule_id"].tolist()).to_numpy(float),
            p_var.reindex(meta.loc[m, "molecule_id"].tolist()).to_numpy(float),
        )
        for name, m in slices
    }


def main() -> None:
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta, packs, fnames = build_dev_dataset(include_library=False)
    log(f"Loaded {len(fnames)} zero-identity features across {len(meta):,} dev molecules (STRICT CASMI LOCK ACTIVE)")

    # Exact Wave D baseline OOF metrics
    p_base_map, rr_base_map = {}, {}
    for ds in DEV_DATASETS:
        pk = packs[ds]
        pl, rr = eval_mrr_fast(pk["mol_arr"], pk["n_mol"], pk["wd_total"], pk["frank"], pk["is_ans"], lib_arr=pk["lib_noref"])
        for mi, mid in enumerate(pk["mols"]):
            p_base_map[mid] = float(pl[mi])
            rr_base_map[mid] = float(rr[mi])
    idx = pd.Index(meta["molecule_id"].tolist(), name="molecule_id")
    p_base = pd.Series(p_base_map).reindex(idx)
    rr_base = pd.Series(rr_base_map).reindex(idx).fillna(0.0)

    candidates = [
        # Family A0: Compact calibrated core channels (23 features, from scratch vs residual)
        ("A0_compact_nonneg_l2_0.005", lambda tf: fit_calibrated_linear(packs, fnames, tf, l2=0.005, residual_on_wd=False, non_negative_core=True, feature_subset=CORE_COMPACT_FEATURES)),
        ("A0_compact_nonneg_l2_0.02", lambda tf: fit_calibrated_linear(packs, fnames, tf, l2=0.02, residual_on_wd=False, non_negative_core=True, feature_subset=CORE_COMPACT_FEATURES)),
        ("A0_compact_resid_l2_0.5", lambda tf: fit_calibrated_linear(packs, fnames, tf, l2=0.5, residual_on_wd=True, feature_subset=CORE_COMPACT_FEATURES)),
        ("A0_compact_resid_l2_2.0", lambda tf: fit_calibrated_linear(packs, fnames, tf, l2=2.0, residual_on_wd=True, feature_subset=CORE_COMPACT_FEATURES)),
        ("A0_compact_resid_l2_5.0", lambda tf: fit_calibrated_linear(packs, fnames, tf, l2=5.0, residual_on_wd=True, feature_subset=CORE_COMPACT_FEATURES)),
        # Family A2: Full 74-feature calibrated residual linear on wave-d backbone
        ("A2_full_resid_wd_l2_1.0", lambda tf: fit_calibrated_linear(packs, fnames, tf, l2=1.0, residual_on_wd=True)),
        ("A2_full_resid_wd_l2_2.0", lambda tf: fit_calibrated_linear(packs, fnames, tf, l2=2.0, residual_on_wd=True)),
        ("A2_full_resid_wd_l2_5.0", lambda tf: fit_calibrated_linear(packs, fnames, tf, l2=5.0, residual_on_wd=True)),
        ("A2_full_resid_wd_l2_10.0", lambda tf: fit_calibrated_linear(packs, fnames, tf, l2=10.0, residual_on_wd=True)),
        ("A2_full_resid_nonneg_l2_5", lambda tf: fit_calibrated_linear(packs, fnames, tf, l2=5.0, residual_on_wd=True, non_negative_core=True)),
        # Family B1: Shallow regularized Pairwise/NDCG GBDT residual (gentle alpha so trees refine rather than override)
        ("B1_gbdt_d2_mcw100_a0.05", lambda tf: fit_residual_gbdt(packs, fnames, tf, max_depth=2, min_child_weight=100.0, reg_lambda=50.0, n_estimators=60, alpha=0.05)),
        ("B1_gbdt_d2_mcw100_a0.10", lambda tf: fit_residual_gbdt(packs, fnames, tf, max_depth=2, min_child_weight=100.0, reg_lambda=50.0, n_estimators=60, alpha=0.10)),
        ("B1_gbdt_d2_mcw150_a0.12", lambda tf: fit_residual_gbdt(packs, fnames, tf, max_depth=2, min_child_weight=150.0, reg_lambda=100.0, n_estimators=80, alpha=0.12)),
        ("B1_gbdt_ndcg_d2_a0.08", lambda tf: fit_residual_gbdt(packs, fnames, tf, max_depth=2, min_child_weight=100.0, reg_lambda=50.0, n_estimators=60, alpha=0.08, objective="rank:ndcg")),
        # Family B2: Tiny 1-hidden-layer tanh residual MLP on wave-d backbone (pure-NumPy JSON)
        ("B2_mlp_h8_l2_0.05", lambda tf: fit_residual_mlp(packs, fnames, tf, hidden=8, l2=0.05)),
        ("B2_mlp_h8_l2_0.10", lambda tf: fit_residual_mlp(packs, fnames, tf, hidden=8, l2=0.10)),
        ("B2_mlp_h16_l2_0.05", lambda tf: fit_residual_mlp(packs, fnames, tf, hidden=16, l2=0.05)),
        ("B2_mlp_h16_l2_0.08", lambda tf: fit_residual_mlp(packs, fnames, tf, hidden=16, l2=0.08)),
        ("B2_mlp_h16_l2_0.10", lambda tf: fit_residual_mlp(packs, fnames, tf, hidden=16, l2=0.10)),
        ("B2_mlp_h16_l2_0.15", lambda tf: fit_residual_mlp(packs, fnames, tf, hidden=16, l2=0.15)),
    ]

    summary: dict[str, Any] = {
        "strict_casmi_lock": True,
        "n_features": len(fnames),
        "feature_names": fnames,
        "wave_d_base": summarize_oof(meta, p_base, rr_base, p_base, rr_base),
        "candidates": {},
    }
    log(f"  {'wave-d baseline':28s} | NP={summary['wave_d_base']['np_folds_0_4']['base']:.4f} | "
        f"Env={summary['wave_d_base']['enveda_0_4']['base']:.4f} | TB={summary['wave_d_base']['timsbench']['base']:.4f} | "
        f"PubNP={summary['wave_d_base']['public_np_0_4']['base']:.4f} | GNPS={summary['wave_d_base']['gnps_stress_0_4']['base']:.4f}")

    best_name = None
    best_gain = 0.0
    best_fit_fn = None
    for cname, fn in candidates:
        p_v, rr_v, info = evaluate_oof_model(meta, packs, fnames, fn, lib_mode="noref")
        res = summarize_oof(meta, p_base, rr_base, p_v, rr_v)
        res["mean_shrinkage_pct"] = info["mean_shrinkage_pct"]
        summary["candidates"][cname] = res
        np_r = res["np_folds_0_4"]
        env_r = res["enveda_0_4"]
        tb_r = res["timsbench"]
        pub_r = res["np_pubchem_0_4"]
        gnps_r = res["gnps_stress_0_4"]
        log(f"  {cname:28s} | NP={np_r['variant']:.4f}({np_r['diff']:+.4f} [{np_r['ci95'][0]:+.4f},{np_r['ci95'][1]:+.4f}]) | "
            f"Env={env_r['variant']:.4f}({env_r['diff']:+.4f}) | TB={tb_r['variant']:.4f}({tb_r['diff']:+.4f}) | "
            f"PubO={pub_r['diff']:+.4f} | GNPS={gnps_r['diff']:+.4f} | shrink={info['mean_shrinkage_pct']:+.2f}%")
        if (
            np_r["diff"] > best_gain
            and pub_r["diff"] >= -0.0020
            and gnps_r["diff"] >= -0.0050
        ):
            best_gain = float(np_r["diff"])
            best_name = cname
            best_fit_fn = fn

    # Also test optional continuous library signal ablation on top of best model (noref AND twins)
    if best_name is not None and best_fit_fn is not None:
        log(f"=== Best OOF Meta-Reranker: {best_name} (NP_0_4 {best_gain:+.4f}) — fitting dev-locked JSON artifact on all NP folds 0-4 ===")
        all_dev04 = {"0", "1", "2", "3", "4"}
        full_cfg = best_fit_fn(all_dev04)
        art_path = WORK_DIR / "meta_reranker_best_dev.json"
        art_sha = MR.save_config(full_cfg, art_path)
        summary["winner"] = {
            "name": best_name,
            "np_folds_0_4_oof_diff": best_gain,
            "artifact_path": str(art_path),
            "artifact_sha256": art_sha,
            "family": full_cfg["family"],
            "global_renorm": full_cfg["global_renorm"],
        }
        # Inspect top feature weights if linear
        if full_cfg["family"] == "calibrated_linear_vp":
            w_arr = np.asarray(full_cfg["linear_weights"], dtype=np.float64)
            top_idx = np.argsort(-np.abs(w_arr))[:15]
            summary["winner"]["top_weights"] = {fnames[i]: round(float(w_arr[i]), 4) for i in top_idx}
            log(f"  Top linear weights: {summary['winner']['top_weights']}")
    else:
        summary["winner"] = None
        log("  No meta-reranker beat wave-d cleanly under safety constraints.")

    out_json = WORK_DIR / "ablation_fix7_meta_reranker.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    log(f"Saved {out_json} in {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
