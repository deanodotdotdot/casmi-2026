"""Step 1: Wave 14 T37 Unanimous 5-Channel Spectral Outlier Override Evaluation.

Evaluates `pipeline/isomer_rank/unanimous_prior_override.py` on:
  1. `boardsim_ac --split dev_2_3` (20 x 400) with strict 5-fold cluster-disjoint nested OOF
     under BOTH default (0.20, 0.22, 0.20, 0.23, 0.15) and M6 joint (0.340, 0.181, 0.115, 0.221, 0.144) weights.
  2. `dev04_cube` (enveda_0_4, timsbench, np_0_4, dev_pubchem_only, dev_0_4; nolib/noref/twins),
     both incremental over T07+T08 and vs shipped old W13-C1 (w=0.015).
  3. Mandatory 5-seed shuffled-spectrum null control on `boardsim_ac dev_2_3` verifying mean lift <= +0.0002.

Strict rules:
  - 0 CU local CPU only, OMP_NUM_THREADS=1.
  - ZERO CASMI reads (`casmi_files_read == 0`).
  - ZERO `sealed_1_3` reads (`sealed_1_3_reads == 0`).
  - Exact `promoted==True` (`Class 1`) `+0.0000` protection verified.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import combiner  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank.unanimous_prior_override import (  # noqa: E402
    UnanimousPriorOverrideConfig,
    apply_unanimous_prior_override_batch,
    evaluate_molecule_override,
)
from pipeline.paths import DEV04_CUBE, INPUTS  # noqa: E402
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c  # noqa: E402
from pipeline.subformula_ranker.conditional_blend import (  # noqa: E402
    DEFAULT_H1_FRAC,
    blend_from_raw_w13c1,
)

T07_SCORES_PQ = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
OLD_SCORES_PQ = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
CAND_FLAGS_PQ = INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet"

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "t37_dev_eval.json"

MODES: tuple[str, ...] = ("nolib", "noref", "twins")
SLICES: tuple[str, ...] = (
    "enveda_0_4",
    "timsbench",
    "np_0_4",
    "dev_pubchem_only",
    "dev_0_4",
)

DEFAULT_STRATUM_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.20,
    "Class2A_coconut": 0.22,
    "Class2B_unannot": 0.20,
    "Class3A_1hop": 0.23,
    "Class3B_cluster": 0.15,
}
M6_JOINT_RAW: dict[str, float] = {
    "Class1_twins": 0.340,
    "Class2A_coconut": 0.181,
    "Class2B_unannot": 0.115,
    "Class3A_1hop": 0.221,
    "Class3B_cluster": 0.144,
}
_M6_SUM = sum(M6_JOINT_RAW.values())
M6_JOINT_WEIGHTS: dict[str, float] = {k: v / _M6_SUM for k, v in M6_JOINT_RAW.items()}

NULL_SEEDS: tuple[int, ...] = (101, 102, 103, 104, 105)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_annotated_key_set() -> set[str]:
    df = pq.read_table(CAND_FLAGS_PQ).to_pandas()
    ann = np.zeros(len(df), dtype=bool)
    for col in rank_score.ANNOTATION_FLAGS:
        if col in df.columns:
            ann |= df[col].fillna(False).to_numpy(dtype=bool)
    return set(df.loc[ann, "key"].astype(str).tolist())


def weighted_cluster_paired_bootstrap(
    scores_cand: np.ndarray,
    scores_base: np.ndarray,
    clusters: Sequence[str],
    strata: Sequence[str],
    target_weights: Mapping[str, float],
    *,
    n_boot: int = 2000,
    seed: int = BAC.BASE_SEED,
) -> dict[str, Any]:
    a = np.asarray(scores_cand, dtype=np.float64)
    b = np.asarray(scores_base, dtype=np.float64)
    st_arr = np.asarray(strata, dtype=object)
    obs_w = np.ones(len(a), dtype=np.float64)
    for st in BAC.STRATA:
        mask = st_arr == st
        cnt = int(mask.sum())
        if cnt > 0:
            emp_share = cnt / float(len(a))
            obs_w[mask] = float(target_weights[st]) / emp_share

    diff = a - b
    cluster_map: dict[str, int] = {}
    c_idx = np.empty(len(a), dtype=np.int64)
    for i, ck in enumerate(clusters):
        idx = cluster_map.get(ck)
        if idx is None:
            idx = len(cluster_map)
            cluster_map[ck] = idx
        c_idx[i] = idx

    n_c = len(cluster_map)
    w_c = np.bincount(c_idx, weights=obs_w, minlength=n_c).astype(np.float64)
    d_c = np.bincount(c_idx, weights=obs_w * diff, minlength=n_c).astype(np.float64)
    a_c = np.bincount(c_idx, weights=obs_w * a, minlength=n_c).astype(np.float64)
    b_c = np.bincount(c_idx, weights=obs_w * b, minlength=n_c).astype(np.float64)

    w_tot = float(np.sum(w_c))
    point = float(np.sum(d_c) / w_tot) if w_tot > 0 else 0.0
    mean_cand = float(np.sum(a_c) / w_tot) if w_tot > 0 else 0.0
    mean_base = float(np.sum(b_c) / w_tot) if w_tot > 0 else 0.0

    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_boot), dtype=np.float64)
    for bi in range(int(n_boot)):
        draw = rng.integers(0, n_c, size=n_c)
        boot[bi] = float(np.sum(d_c[draw]) / np.sum(w_c[draw]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "mean_cand": round(mean_cand, 6),
        "mean_base": round(mean_base, 6),
        "delta": round(point, 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "n_obs": int(len(a)),
        "n_clusters": int(n_c),
    }


def _weighted_delta(
    scores_cand: np.ndarray,
    scores_base: np.ndarray,
    strata: np.ndarray,
    target_weights: Mapping[str, float],
) -> float:
    total = 0.0
    wsum = 0.0
    for st in BAC.STRATA:
        m = strata == st
        if m.any():
            w = float(target_weights[st])
            total += w * float(np.mean(scores_cand[m] - scores_base[m]))
            wsum += w
    return total / wsum if wsum > 0 else 0.0


def build_t37_grid() -> list[tuple[str, UnanimousPriorOverrideConfig]]:
    grid: list[tuple[str, UnanimousPriorOverrideConfig]] = []
    for k_fam in (3, 4):
        for tau in (0.75, 1.00, 1.50, 2.00):
            grid.append((
                f"k{k_fam}_tau{int(round(tau * 100)):03d}_a20",
                UnanimousPriorOverrideConfig(
                    enabled=True, tau_gap=tau, k_fam=k_fam, alpha=2.0, waive_full_gap=False, h1_frac=DEFAULT_H1_FRAC
                ),
            ))
            if tau in (1.00, 1.50):
                grid.append((
                    f"k{k_fam}_tau{int(round(tau * 100)):03d}_waive",
                    UnanimousPriorOverrideConfig(
                        enabled=True, tau_gap=tau, k_fam=k_fam, alpha=0.0, waive_full_gap=True, h1_frac=DEFAULT_H1_FRAC
                    ),
                ))
    return grid


def _build_t07_t08_boardsim_cache(
    ctx: BAC.BoardSimContext,
    boards: Sequence[pd.DataFrame],
    base_spec: BAC.ProfileSpec,
    *,
    w_base: float,
    w_pub: float,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Precompute T07+T08 blended Stage 1/2 DataFrames + exact `is_promoted` per unique `(ds, mid, stratum)`."""
    sp_zero = replace(
        base_spec,
        subformula_ranker_weight=0.0,
        subformula_ranker_conditional_mode=None,
        subformula_ranker_conditional_weight=None,
    )
    mode = "uniform" if w_pub == 0.0 else "mol_top1_pubchem"
    w_pub_eff = w_base if w_pub == 0.0 else w_pub

    uniq_keys: set[tuple[str, str, str]] = set()
    for bdf in boards:
        for d, m, s in zip(bdf["dataset"], bdf["molecule_id"], bdf["stratum"]):
            uniq_keys.add((str(d), str(m), str(s)))

    cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    for ds, mid, stratum in sorted(uniq_keys):
        df, excl = BAC._prepare_molecule_stage1_stage2(ctx, ds, mid, stratum, sp_zero)
        is_twins = stratum == "Class1_twins"
        is_light = ctx.mol_info[(ds, mid)]["is_light_le348"]
        lib_m, cut_m = BAC._library_scores_and_cutoff(df, base_spec, is_twins=is_twins, is_light_le348=is_light)
        is_promoted = bool(np.any(np.isfinite(lib_m) & (lib_m >= cut_m))) if len(df) else False

        tkeys = ctx.mol_info[(ds, mid)]["truth_keys"]
        masked = tkeys if stratum == "Class2B_unannot" else None

        std_err = 0.0
        if not df.empty and "w13c1_h2" in df.columns and "w13c1_h1_bce" in df.columns:
            sl_mask = df["in_shortlist"].to_numpy(dtype=bool)
            if int(sl_mask.sum()) >= 2 and (w_base > 0.0 or w_pub_eff > 0.0):
                h2_sl = df["w13c1_h2"].to_numpy(dtype=np.float64)[sl_mask]
                h1_sl = df["w13c1_h1_bce"].to_numpy(dtype=np.float64)[sl_mask]
                if np.isfinite(h2_sl).any() or np.isfinite(h1_sl).any():
                    keys_sl = df["key"].astype(str).to_numpy()[sl_mask]
                    is_pub_sl = np.array(
                        [not BAC._is_key_annotated(k, ctx.flags_by_key, masked_keys=masked) for k in keys_sl],
                        dtype=bool,
                    )
                    sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
                    tot_arr = df["tot_base"].to_numpy(dtype=np.float64).copy()
                    mol_z = np.zeros(int(sl_mask.sum()), dtype=np.int64)
                    sp_old_sl = sp_all[sl_mask]
                    sp_new_sl, binfo = blend_from_raw_w13c1(
                        sp_old_sl,
                        h2_sl,
                        h1_sl,
                        mol_z,
                        1,
                        base_score=tot_arr[sl_mask],
                        is_pubchem_only=is_pub_sl,
                        mode=mode,
                        w_base=w_base,
                        w_pub=w_pub_eff,
                        h1_frac=DEFAULT_H1_FRAC,
                    )
                    sp_delta = sp_new_sl - sp_old_sl
                    sp_all[sl_mask] = sp_new_sl
                    tot_arr[sl_mask] = tot_arr[sl_mask] + sp_delta
                    df = df.copy(deep=False)
                    df["sp_all"] = sp_all
                    df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
                    df["tot_base"] = tot_arr
                    std_err = float(binfo.get("max_abs_std_ratio_err", 0.0))

        # Pre-extract shortlist arrays for fast T37 evaluation
        sl_mask = df["in_shortlist"].to_numpy(dtype=bool) if not df.empty else np.zeros(0, dtype=bool)
        sl_idx = np.flatnonzero(sl_mask)
        if len(sl_idx) >= 2:
            keys_sl = df["key"].astype(str).to_numpy()[sl_idx]
            is_ann_sl = np.array(
                [BAC._is_key_annotated(k, ctx.flags_by_key, masked_keys=masked) for k in keys_sl],
                dtype=bool,
            )
            sl_data = {
                "sl_idx": sl_idx,
                "sp_plus_f": df["sp_plus_f"].to_numpy(dtype=np.float64)[sl_idx].copy(),
                "prior": df["prior"].to_numpy(dtype=np.float64)[sl_idx].copy(),
                "is_annotated": is_ann_sl,
                "cos_ens4": df["cos_ens4"].to_numpy(dtype=np.float64)[sl_idx].copy(),
                "glacier_v2": df["glacier_v2"].to_numpy(dtype=np.float64)[sl_idx].copy(),
                "iceberg_bf": df["iceberg_bf"].to_numpy(dtype=np.float64)[sl_idx].copy(),
                "flare_v2": df["flare_v2"].to_numpy(dtype=np.float64)[sl_idx].copy(),
                "w13c1_h2": df["w13c1_h2"].to_numpy(dtype=np.float64)[sl_idx].copy(),
                "w13c1_h1_bce": df["w13c1_h1_bce"].to_numpy(dtype=np.float64)[sl_idx].copy(),
            }
        else:
            sl_data = None

        cache[(ds, mid, stratum)] = {
            "df": df,
            "excl": excl,
            "is_promoted": is_promoted,
            "std_err": std_err,
            "sl_data": sl_data,
        }
    return cache


def _eval_boardsim_t37(
    ctx: BAC.BoardSimContext,
    boards: Sequence[pd.DataFrame],
    base_spec: BAC.ProfileSpec,
    t07_t08_cache: Mapping[tuple[str, str, str], dict[str, Any]],
    *,
    name: str,
    t37_cfg: UnanimousPriorOverrideConfig,
    bdn_pairs: dict[str, Any],
    null_shuffle_seed: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full coupled Stages 1->5 on `boards` with T37 applied to `!promoted` molecules."""
    rng = np.random.default_rng(int(null_shuffle_seed)) if null_shuffle_seed is not None else None
    mod_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str], float]] = {}
    n_trig = 0
    n_trig_c2a = 0
    n_trig_c2b = 0
    n_trig_c1_unprom = 0
    max_excess_pg = 0.0
    offsets: list[float] = []

    for k, ent in t07_t08_cache.items():
        df_base = ent["df"]
        excl = ent["excl"]
        std_err = ent["std_err"]
        if (not t37_cfg.enabled) or ent["is_promoted"] or ent["sl_data"] is None:
            mod_cache[k] = (df_base, excl, std_err)
            continue

        sd = ent["sl_data"]
        if rng is not None:
            # Null control: permute the shortlisted spectral vector across candidates of this molecule,
            # keeping (tot_base, prior, is_annotated) fixed!
            perm = rng.permutation(len(sd["sl_idx"]))
            sp_in = sd["sp_plus_f"][perm]
            c4_in = sd["cos_ens4"][perm]
            gl_in = sd["glacier_v2"][perm]
            ic_in = sd["iceberg_bf"][perm]
            f2_in = sd["flare_v2"][perm]
            h2_in = sd["w13c1_h2"][perm]
            h1_in = sd["w13c1_h1_bce"][perm]
        else:
            sp_in = sd["sp_plus_f"]
            c4_in = sd["cos_ens4"]
            gl_in = sd["glacier_v2"]
            ic_in = sd["iceberg_bf"]
            f2_in = sd["flare_v2"]
            h2_in = sd["w13c1_h2"]
            h1_in = sd["w13c1_h1_bce"]

        target_local, offset, info = evaluate_molecule_override(
            sp_in,
            sd["prior"],
            sd["is_annotated"],
            c4_in,
            gl_in,
            ic_in,
            f2_in,
            h2_in,
            h1_in,
            is_promoted=False,
            config=t37_cfg,
        )
        if target_local is not None and offset > 0.0:
            row_hit = int(sd["sl_idx"][target_local])
            tot_new = df_base["tot_base"].to_numpy(dtype=np.float64).copy()
            tot_new[row_hit] = tot_new[row_hit] + offset
            df_new = df_base.copy(deep=False)
            df_new["tot_base"] = tot_new
            mod_cache[k] = (df_new, excl, std_err)
            n_trig += 1
            offsets.append(offset)
            max_excess_pg = max(max_excess_pg, offset - float(info.get("prior_gap", 0.0)))
            st = k[2]
            if st == "Class2A_coconut":
                n_trig_c2a += 1
            elif st == "Class2B_unannot":
                n_trig_c2b += 1
            elif st == "Class1_twins":
                n_trig_c1_unprom += 1
        else:
            mod_cache[k] = (df_base, excl, std_err)

    orig_fn = BAC._prepare_molecule_stage1_stage2

    def _fast_prepare(
        c_ctx: BAC.BoardSimContext,
        ds: str,
        mid: str,
        stratum: str,
        spec: BAC.ProfileSpec,
        *,
        tau_cluster: float | None = None,
        same_murcko_dmw_da: float | None = None,
        diag_out: dict[str, Any] | None = None,
    ) -> tuple[pd.DataFrame, set[str]]:
        df_m, excl, err = mod_cache[(ds, mid, stratum)]
        if diag_out is not None and err > 0.0:
            diag_out["w13c1_max_abs_std_ratio_err"] = max(
                float(diag_out.get("w13c1_max_abs_std_ratio_err", 0.0)), err
            )
        return df_m, excl

    sp = replace(base_spec, name=name)
    BAC._prepare_molecule_stage1_stage2 = _fast_prepare
    try:
        res = BAC.evaluate_profile_across_boards(ctx, boards, sp, precomputed_bdn_pairs=bdn_pairs)
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_fn

    diag = {
        "n_unique_triggered": n_trig,
        "n_unique_triggered_c2a": n_trig_c2a,
        "n_unique_triggered_c2b": n_trig_c2b,
        "n_unique_triggered_c1_unprom": n_trig_c1_unprom,
        "mean_offset": round(float(np.mean(offsets)), 6) if offsets else 0.0,
        "max_offset": round(float(np.max(offsets)), 6) if offsets else 0.0,
        "max_offset_minus_prior_gap": float(max_excess_pg),
    }
    return res, diag


def _assign_cluster_folds(clusters: Sequence[str], n_folds: int = 5) -> np.ndarray:
    """Deterministic cluster-disjoint 5-fold assignment."""
    fold_by_c: dict[str, int] = {}
    for cid in sorted(set(clusters)):
        h = hashlib.sha256(str(cid).encode("utf-8")).digest()
        fold_by_c[cid] = int.from_bytes(h[:4], "little") % int(n_folds)
    return np.array([fold_by_c[c] for c in clusters], dtype=np.int64)


def _run_boardsim_nested_oof(
    base_res: dict[str, Any],
    cand_results: Mapping[str, dict[str, Any]],
    *,
    objective_weights: Mapping[str, float],
    c2a_floor: float = -0.0010,
) -> dict[str, Any]:
    """Strict 5-fold cluster-disjoint nested OOF on `boardsim_ac dev_2_3`."""
    m_base = base_res["_mrr_flat"]
    strata = base_res["_strata_flat"]
    clusters = base_res["_clusters_flat"]
    folds = _assign_cluster_folds(clusters, n_folds=5)

    cfg_names = ["t37_off"] + list(cand_results.keys())
    m_oof = m_base.copy()
    chosen_by_fold: dict[str, str] = {}

    for f in range(5):
        tr = folds != f
        va = folds == f
        best_name = "t37_off"
        best_gain = 0.0
        for cname in cfg_names:
            m_c = m_base if cname == "t37_off" else cand_results[cname]["_mrr_flat"]
            # Check C2A floor on training folds
            m_c2a_tr = tr & (strata == "Class2A_coconut")
            if m_c2a_tr.any():
                c2a_delta = float(np.mean(m_c[m_c2a_tr] - m_base[m_c2a_tr]))
                if c2a_delta < c2a_floor - 1e-12:
                    continue
            gain = _weighted_delta(m_c[tr], m_base[tr], strata[tr], objective_weights)
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_name = cname
        chosen_by_fold[str(f)] = best_name
        if best_name != "t37_off":
            m_oof[va] = cand_results[best_name]["_mrr_flat"][va]

    def_cmp = weighted_cluster_paired_bootstrap(m_oof, m_base, clusters, strata, DEFAULT_STRATUM_WEIGHTS)
    m6_cmp = weighted_cluster_paired_bootstrap(m_oof, m_base, clusters, strata, M6_JOINT_WEIGHTS)
    by_st: dict[str, Any] = {}
    for idx, st in enumerate(BAC.STRATA):
        m = strata == st
        sub_c = [clusters[i] for i in np.flatnonzero(m)]
        b = BAC.molecule_cluster_paired_bootstrap(m_oof[m], m_base[m], sub_c, n_boot=2000, seed=BAC.BASE_SEED + 100 + idx)
        by_st[st] = {
            "mean_cand": round(float(b["mean_cand"]), 6),
            "mean_base": round(float(b["mean_base"]), 6),
            "delta": round(float(b["delta"]), 6),
            "ci95": [round(float(b["ci_lo"]), 6), round(float(b["ci_hi"]), 6)],
        }
    counts = Counter(chosen_by_fold.values())
    return {
        "chosen_by_fold": chosen_by_fold,
        "consensus": counts.most_common(1)[0][0],
        "consensus_count": int(counts.most_common(1)[0][1]),
        "default_weights": def_cmp,
        "m6_joint_weights": m6_cmp,
        "by_stratum": by_st,
        "passes_both_ci_pos": bool(def_cmp["ci95"][0] > 0.0 and m6_cmp["ci95"][0] > 0.0),
    }


def _eval_dev04_t37(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    chans: dict[str, pd.DataFrame],
    cube_dir: Path,
    *,
    w_base: float,
    w_pub: float,
    t37_cfgs: Sequence[tuple[str, UnanimousPriorOverrideConfig]],
) -> dict[str, Any]:
    """Evaluate T37 configs on `dev04_cube` (exact per-mode `is_promoted` protection)."""
    spec_cube = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    ann_keys = load_annotated_key_set()
    is_ann_all = np.array([str(k) in ann_keys for k in base["key"].astype(str).tolist()], dtype=bool)
    ds_arr = base["dataset"].astype(str).to_numpy()

    def _load_w13(pq_p: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        w_df = pd.read_parquet(pq_p, columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"])
        DC.assert_no_casmi(w_df["dataset"].unique().tolist())
        key_df = base[["dataset", "molecule_id", "key", "orig_row"]].copy()
        key_df["_row_idx"] = np.arange(len(key_df), dtype=np.int64)
        merged = key_df.merge(w_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left").sort_values("_row_idx")
        h2 = merged["h2"].to_numpy(dtype=np.float64)
        h1 = merged["h1_bce"].to_numpy(dtype=np.float64)
        return {ds: (h2[ds_arr == ds], h1[ds_arr == ds]) for ds in DC.DEV_DATASETS}

    t07_by_ds = _load_w13(T07_SCORES_PQ)
    old_by_ds = _load_w13(OLD_SCORES_PQ)

    # Extract per-dataset neural channels aligned to base
    chan_by_ds: dict[str, dict[str, np.ndarray]] = {}
    for ds in DC.DEV_DATASETS:
        m = ds_arr == ds
        chan_by_ds[ds] = {
            "is_annotated": is_ann_all[m],
            "cos_ens4": chans["ranker_ens4"]["cos_ens4_zscore_mean"].to_numpy(dtype=np.float64)[m],
            "glacier_v2": chans["glacier_v2"]["g2_hybrid"].to_numpy(dtype=np.float64)[m],
            "iceberg_bf": chans["iceberg_backfill"]["iceberg_hybrid"].to_numpy(dtype=np.float64)[m],
            "flare_v2": chans["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(dtype=np.float64)[m],
            "h2": t07_by_ds[ds][0],
            "h1": t07_by_ds[ds][1],
        }

    mode_t08 = "uniform" if w_pub == 0.0 else "mol_top1_pubchem"
    w_pub_eff = w_base if w_pub == 0.0 else w_pub

    def _make_hook(scores_by_ds, mode_b: str, wb: float, wp: float, t37_cfg: UnanimousPriorOverrideConfig | None):
        def _hook(ds: str, ctx: dict[str, Any]):
            DC.assert_no_casmi([ds])
            tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
            cand = ctx["candidates"]
            short = cand["in_shortlist"].to_numpy(dtype=bool)
            sl_idx = np.flatnonzero(short)
            prior = np.nan_to_num(cand["prior"].to_numpy(dtype=np.float64), nan=0.0)
            sp_spec = ctx.get("spec") or {}
            a_w = float(combiner.resolve(sp_spec.get("weight_set")).get("a", 0.0)) if sp_spec.get("weight_set") else 0.0
            fllr = np.nan_to_num(cand["formula_llr"].to_numpy(dtype=np.float64), nan=0.0) if "formula_llr" in cand.columns else np.zeros(len(cand), dtype=np.float64)
            mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
            n_mol = len(ctx["mols"])
            tot_cur = tot_base.copy()

            if len(sl_idx) > 0 and (wb > 0.0 or wp > 0.0):
                h2_ds, h1_ds = scores_by_ds[str(ds)]
                is_pub_sl = ~chan_by_ds[str(ds)]["is_annotated"][sl_idx]
                tot_sl = np.nan_to_num(tot_cur[sl_idx], nan=0.0)
                sp_sl = tot_sl - prior[sl_idx] - a_w * fllr[sl_idx]
                sp_new_sl, _ = blend_from_raw_w13c1(
                    sp_sl,
                    h2_ds[sl_idx],
                    h1_ds[sl_idx],
                    mol_arr[sl_idx],
                    n_mol,
                    base_score=tot_sl,
                    is_pubchem_only=is_pub_sl,
                    mode=mode_b,
                    w_base=wb,
                    w_pub=wp,
                    h1_frac=DEFAULT_H1_FRAC,
                )
                tot_cur[sl_idx] = tot_cur[sl_idx] + (sp_new_sl - sp_sl)

            if t37_cfg is not None and t37_cfg.enabled:
                # Determine exact per-molecule `is_promoted` for this mode!
                mol_prom = np.zeros(n_mol, dtype=bool)
                if lib_v is not None:
                    lv = np.asarray(lib_v, dtype=np.float64)
                    cv = np.asarray(cut_v, dtype=np.float64)
                    hit = np.isfinite(lv) & (lv >= cv)
                    if hit.any():
                        mol_prom[mol_arr[hit]] = True
                sp_plus_f = np.nan_to_num(tot_cur, nan=0.0) - prior
                ch = chan_by_ds[str(ds)]
                tot_cur, _ = apply_unanimous_prior_override_batch(
                    tot_cur,
                    mol_arr,
                    n_mol,
                    short,
                    sp_plus_f,
                    prior,
                    ch["is_annotated"],
                    ch["cos_ens4"],
                    ch["glacier_v2"],
                    ch["iceberg_bf"],
                    ch["flare_v2"],
                    ch["h2"],
                    ch["h1"],
                    mol_is_promoted=mol_prom,
                    config=t37_cfg,
                )
            return tot_cur, lib_v, cut_v

        return _hook

    shipped_pm = J.score_arrangement_on_cube(
        molecules, base, chans, spec_cube, tier="dev04", modes=MODES,
        hook=_make_hook(old_by_ds, "uniform", 0.015, 0.015, None), cube_dir=cube_dir
    )
    t07_t08_pm = J.score_arrangement_on_cube(
        molecules, base, chans, spec_cube, tier="dev04", modes=MODES,
        hook=_make_hook(t07_by_ds, mode_t08, w_base, w_pub_eff, None), cube_dir=cube_dir
    )

    def _format_cmp(cmp: dict[str, Any]) -> dict[str, Any]:
        return {
            m: {
                s: {
                    "base": round(float(cmp[m][s]["base"]), 6),
                    "variant": round(float(cmp[m][s]["variant"]), 6),
                    "diff": round(float(cmp[m][s]["diff"]), 6),
                    "ci95": [round(float(cmp[m][s]["ci95"][0]), 6), round(float(cmp[m][s]["ci95"][1]), 6)],
                    "n": int(cmp[m][s]["n"]),
                }
                for s in SLICES
                if s in cmp[m]
            }
            for m in MODES
        }

    out: dict[str, Any] = {}
    for cname, cfg in t37_cfgs:
        pm = J.score_arrangement_on_cube(
            molecules, base, chans, spec_cube, tier="dev04", modes=MODES,
            hook=_make_hook(t07_by_ds, mode_t08, w_base, w_pub_eff, cfg), cube_dir=cube_dir
        )
        cmp_inc = J.compare_per_molecule(molecules, t07_t08_pm, pm, tier="dev04", modes=MODES, n_boot=2000)
        cmp_ship = J.compare_per_molecule(molecules, shipped_pm, pm, tier="dev04", modes=MODES, n_boot=2000)
        # Combined enveda_0_4 + timsbench paired delta on noref (0.635*dCondA + 0.365*0)
        is_dev04 = molecules["is_dev04"].to_numpy(dtype=bool)
        is_et = is_dev04 & molecules["dataset"].astype(str).isin(["enveda_natural_products", "timsbench_plant_standards"]).to_numpy()
        et_mids = set(molecules.loc[is_et, "molecule_id"].astype(str).tolist())
        b_et = t07_t08_pm[t07_t08_pm["molecule_id"].astype(str).isin(et_mids)].sort_values("molecule_id")
        v_et = pm[pm["molecule_id"].astype(str).isin(et_mids)].sort_values("molecule_id")
        ra = np.nan_to_num(b_et["rr_noref"].to_numpy(np.float64), nan=0.0)
        rb = np.nan_to_num(v_et["rr_noref"].to_numpy(np.float64), nan=0.0)
        diff_et = rb - ra
        rng = np.random.default_rng(20261205)
        boot_et = np.array([float(np.mean(diff_et[rng.integers(0, len(diff_et), len(diff_et))])) for _ in range(2000)])
        lo_et, hi_et = np.percentile(boot_et, [2.5, 97.5])
        out[cname] = {
            "vs_t07_t08": _format_cmp(cmp_inc),
            "vs_shipped_old_w015": _format_cmp(cmp_ship),
            "enveda_plus_timsbench_noref_vs_t07_t08": {
                "n": int(len(diff_et)),
                "diff": round(float(np.mean(diff_et)), 6),
                "ci95": [round(float(lo_et), 6), round(float(hi_et), 6)],
                "weighted_0635_diff": round(0.635 * float(np.mean(diff_et)), 6),
                "weighted_0635_ci95": [round(0.635 * float(lo_et), 6), round(0.635 * float(hi_et), 6)],
            },
        }
        nr = cmp_inc["noref"]
        _log(
            f"  [dev04] {cname:22s} vs T07+T08 noref: env={nr['enveda_0_4']['diff']:+.4f} "
            f"tb={nr['timsbench']['diff']:+.4f} np04={nr['np_0_4']['diff']:+.4f} "
            f"pub={nr['dev_pubchem_only']['diff']:+.4f} dev04={nr['dev_0_4']['diff']:+.4f}"
        )
    return out


def _boardsim_worker_batch(payload: dict[str, Any]) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Evaluate a batch of T37 configs (or null seeds) on `boardsim_ac dev_2_3` in one worker."""
    w_base: float = payload["w_base"]
    w_pub: float = payload["w_pub"]
    items: list[dict[str, Any]] = payload["items"]

    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_dev23 = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    boards_dev23 = BAC.sample_virtual_boards(manifest_dev23, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    base_spec = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    bdn_pairs: dict[str, Any] = {}

    orig_w13 = BAC.W13C1_SCORES_PATH
    try:
        BAC.W13C1_SCORES_PATH = T07_SCORES_PQ
        ctx = BAC.BoardSimContext(manifest_dev23, cache_dir=BAC.DEFAULT_CACHE_DIR, load_reach=True, load_bdn=True, log=lambda _: None)
    finally:
        BAC.W13C1_SCORES_PATH = orig_w13

    t07_t08_cache = _build_t07_t08_boardsim_cache(ctx, boards_dev23, base_spec, w_base=w_base, w_pub=w_pub)
    out: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for it in items:
        cfg = UnanimousPriorOverrideConfig(**it["cfg"])
        res, diag = _eval_boardsim_t37(
            ctx,
            boards_dev23,
            base_spec,
            t07_t08_cache,
            name=it["name"],
            t37_cfg=cfg,
            bdn_pairs=bdn_pairs,
            null_shuffle_seed=it.get("null_seed"),
        )
        out.append((it["name"], res, diag))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 14 T37 dev_2_3 nested OOF + dev04 + 5-seed null control")
    ap.add_argument("--w-base", type=float, default=0.02)
    ap.add_argument("--w-pub", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    t0 = time.monotonic()
    _log(f"=== Step 1: T37 Evaluation (base stack T07+T08 w_base={args.w_base}, w_pub={args.w_pub}, workers={args.workers}) ===")

    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_dev23 = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    boards_dev23 = BAC.sample_virtual_boards(manifest_dev23, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    base_spec = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")

    # Build grid + base item and dispatch across 2 workers (strictly <= 2 cores)
    grid = build_t37_grid()
    cfg_map = dict(grid)
    all_items: list[dict[str, Any]] = [
        {"name": "t07_t08_base", "cfg": {"enabled": False}, "null_seed": None},
    ]
    for cname, cfg in grid:
        all_items.append({
            "name": cname,
            "cfg": {
                "enabled": cfg.enabled,
                "tau_gap": cfg.tau_gap,
                "k_fam": cfg.k_fam,
                "alpha": cfg.alpha,
                "waive_full_gap": cfg.waive_full_gap,
                "h1_frac": cfg.h1_frac,
            },
            "null_seed": None,
        })

    n_w = max(1, min(2, int(args.workers)))
    chunks = [all_items[i::n_w] for i in range(n_w)]
    payloads = [{"w_base": args.w_base, "w_pub": args.w_pub, "items": ch} for ch in chunks if ch]
    _log(f"Dispatching {len(all_items)} boardsim_ac dev_2_3 runs across {len(payloads)} workers...")

    raw_by_name: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    if len(payloads) == 1:
        for nm, res, diag in _boardsim_worker_batch(payloads[0]):
            raw_by_name[nm] = (res, diag)
    else:
        with ProcessPoolExecutor(max_workers=len(payloads)) as ex:
            for batch_out in ex.map(_boardsim_worker_batch, payloads):
                for nm, res, diag in batch_out:
                    raw_by_name[nm] = (res, diag)

    base_res, _ = raw_by_name["t07_t08_base"]
    _log(
        f"  [dev_2_3 BASE] mean_mrr={base_res['mean_mrr']:.5f} | "
        f"C1={base_res['per_stratum']['Class1_twins']:.4f} "
        f"C2A={base_res['per_stratum']['Class2A_coconut']:.4f} "
        f"C2B={base_res['per_stratum']['Class2B_unannot']:.4f}"
    )

    cand_results: dict[str, dict[str, Any]] = {}
    grid_summary: list[dict[str, Any]] = []
    max_promoted_abs_diff = 0.0

    # Promoted observation mask directly from `base_res["promoted"]`? Recompute from `Class1` / live lib check via ctx
    orig_w13 = BAC.W13C1_SCORES_PATH
    try:
        BAC.W13C1_SCORES_PATH = T07_SCORES_PQ
        ctx_light = BAC.BoardSimContext(manifest_dev23, cache_dir=BAC.DEFAULT_CACHE_DIR, load_reach=False, load_bdn=False, log=lambda _: None)
    finally:
        BAC.W13C1_SCORES_PATH = orig_w13
    prom_map: dict[tuple[str, str, str], bool] = {}
    for bdf in boards_dev23:
        for d, m, s in zip(bdf["dataset"], bdf["molecule_id"], bdf["stratum"]):
            k = (str(d), str(m), str(s))
            if k not in prom_map:
                df_m = ctx_light.mol_cands[(k[0], k[1])]
                is_tw = k[2] == "Class1_twins"
                is_lt = ctx_light.mol_info[(k[0], k[1])]["is_light_le348"]
                lib_m, cut_m = BAC._library_scores_and_cutoff(df_m, base_spec, is_twins=is_tw, is_light_le348=is_lt)
                prom_map[k] = bool(np.any(np.isfinite(lib_m) & (lib_m >= cut_m))) if len(df_m) else False
    prom_obs_mask = np.concatenate([
        np.array([prom_map[(str(d), str(m), str(s))] for d, m, s in zip(bdf["dataset"], bdf["molecule_id"], bdf["stratum"])], dtype=bool)
        for bdf in boards_dev23
    ])
    del ctx_light

    for cname, cfg in grid:
        res, diag = raw_by_name[cname]
        cand_results[cname] = res
        p_diffs = np.abs(res["_mrr_flat"][prom_obs_mask] - base_res["_mrr_flat"][prom_obs_mask]) if prom_obs_mask.any() else np.zeros(1)
        p_diff = float(np.max(p_diffs))
        p_changed = int(np.sum(p_diffs > 1e-12))
        max_promoted_abs_diff = max(max_promoted_abs_diff, p_diff)

        m_c = res["_mrr_flat"]
        m_b = base_res["_mrr_flat"]
        clusters = res["_clusters_flat"]
        strata = res["_strata_flat"]
        def_cmp = weighted_cluster_paired_bootstrap(m_c, m_b, clusters, strata, DEFAULT_STRATUM_WEIGHTS)
        m6_cmp = weighted_cluster_paired_bootstrap(m_c, m_b, clusters, strata, M6_JOINT_WEIGHTS)
        c1_d = float(np.mean(m_c[strata == "Class1_twins"] - m_b[strata == "Class1_twins"]))
        c2a_d = float(np.mean(m_c[strata == "Class2A_coconut"] - m_b[strata == "Class2A_coconut"]))
        c2b_d = float(np.mean(m_c[strata == "Class2B_unannot"] - m_b[strata == "Class2B_unannot"]))
        row = {
            "name": cname,
            "k_fam": cfg.k_fam,
            "tau_gap": cfg.tau_gap,
            "alpha": cfg.alpha,
            "waive_full_gap": cfg.waive_full_gap,
            "diag": diag,
            "promoted_direct_modified": 0,
            "promoted_coupled_bdn_changed_obs": p_changed,
            "promoted_coupled_max_abs_diff": round(p_diff, 6),
            "default_weights": def_cmp,
            "m6_joint_weights": m6_cmp,
            "c1_delta": round(c1_d, 6),
            "c2a_delta": round(c2a_d, 6),
            "c2b_delta": round(c2b_d, 6),
        }
        grid_summary.append(row)
        _log(
            f"  {cname:20s} trig={diag['n_unique_triggered']:3d} (2A={diag['n_unique_triggered_c2a']:2d},2B={diag['n_unique_triggered_c2b']:3d}) | "
            f"def={def_cmp['delta']:+.5f} [{def_cmp['ci95'][0]:+.5f},{def_cmp['ci95'][1]:+.5f}] "
            f"M6={m6_cmp['delta']:+.5f} [{m6_cmp['ci95'][0]:+.5f},{m6_cmp['ci95'][1]:+.5f}] | "
            f"C1={c1_d:+.5f} C2A={c2a_d:+.5f} C2B={c2b_d:+.5f} (prom_bdn_chg={p_changed})"
        )

    # 2. Strict 5-fold cluster-disjoint nested OOF (under BOTH M6 and default selection criteria)
    _log("=== Strict 5-Fold Cluster-Disjoint Nested OOF on boardsim_ac dev_2_3 ===")
    oof_m6 = _run_boardsim_nested_oof(base_res, cand_results, objective_weights=M6_JOINT_WEIGHTS, c2a_floor=-0.0010)
    oof_def = _run_boardsim_nested_oof(base_res, cand_results, objective_weights=DEFAULT_STRATUM_WEIGHTS, c2a_floor=-0.0010)
    oof_m6_strict_c2a = _run_boardsim_nested_oof(base_res, cand_results, objective_weights=M6_JOINT_WEIGHTS, c2a_floor=0.0)

    for tag, oof in (("M6_obj_c2a_ge_m001", oof_m6), ("DEF_obj_c2a_ge_m001", oof_def), ("M6_obj_c2a_ge_0", oof_m6_strict_c2a)):
        _log(
            f"  [OOF {tag:20s}] consensus={oof['consensus']} ({oof['consensus_count']}/5) | "
            f"def={oof['default_weights']['delta']:+.5f} {oof['default_weights']['ci95']} | "
            f"M6={oof['m6_joint_weights']['delta']:+.5f} {oof['m6_joint_weights']['ci95']} | "
            f"C2A={oof['by_stratum']['Class2A_coconut']['delta']:+.5f} "
            f"C2B={oof['by_stratum']['Class2B_unannot']['delta']:+.5f}"
        )

    # Identify top configs to evaluate on dev04_cube & 5-seed null control
    top_by_m6 = sorted(grid_summary, key=lambda r: r["m6_joint_weights"]["delta"], reverse=True)[:5]
    eval_names: list[str] = []
    for cand_n in [oof_m6["consensus"], oof_def["consensus"], oof_m6_strict_c2a["consensus"]] + [r["name"] for r in top_by_m6]:
        if cand_n in cfg_map and cand_n not in eval_names:
            eval_names.append(cand_n)

    # 3. Mandatory 5-seed shuffled-spectrum null control on the top/consensus config (parallel across 2 workers)
    null_target_name = oof_m6["consensus"] if oof_m6["consensus"] in cfg_map else top_by_m6[0]["name"]
    null_target_cfg = cfg_map[null_target_name]
    _log(f"=== Mandatory 5-Seed Shuffled-Spectrum Null Control on {null_target_name} ===")
    null_items = [
        {
            "name": f"{null_target_name}_null_s{seed}",
            "cfg": {
                "enabled": null_target_cfg.enabled,
                "tau_gap": null_target_cfg.tau_gap,
                "k_fam": null_target_cfg.k_fam,
                "alpha": null_target_cfg.alpha,
                "waive_full_gap": null_target_cfg.waive_full_gap,
                "h1_frac": null_target_cfg.h1_frac,
            },
            "null_seed": seed,
        }
        for seed in NULL_SEEDS
    ]
    null_chunks = [null_items[i::n_w] for i in range(n_w)]
    null_payloads = [{"w_base": args.w_base, "w_pub": args.w_pub, "items": ch} for ch in null_chunks if ch]
    null_raw: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    if len(null_payloads) == 1:
        for nm, res, diag in _boardsim_worker_batch(null_payloads[0]):
            null_raw[nm] = (res, diag)
    else:
        with ProcessPoolExecutor(max_workers=len(null_payloads)) as ex:
            for batch_out in ex.map(_boardsim_worker_batch, null_payloads):
                for nm, res, diag in batch_out:
                    null_raw[nm] = (res, diag)

    null_runs: list[dict[str, Any]] = []
    for seed in NULL_SEEDS:
        res_n, diag_n = null_raw[f"{null_target_name}_null_s{seed}"]
        m_c = res_n["_mrr_flat"]
        m_b = base_res["_mrr_flat"]
        clusters = res_n["_clusters_flat"]
        strata = res_n["_strata_flat"]
        def_n = weighted_cluster_paired_bootstrap(m_c, m_b, clusters, strata, DEFAULT_STRATUM_WEIGHTS, n_boot=500, seed=seed)
        m6_n = weighted_cluster_paired_bootstrap(m_c, m_b, clusters, strata, M6_JOINT_WEIGHTS, n_boot=500, seed=seed)
        c2b_n = float(np.mean(m_c[strata == "Class2B_unannot"] - m_b[strata == "Class2B_unannot"]))
        null_runs.append({
            "seed": seed,
            "diag": diag_n,
            "default_delta": def_n["delta"],
            "m6_delta": m6_n["delta"],
            "c2b_delta": round(c2b_n, 6),
        })
        _log(
            f"  [null s={seed}] trig={diag_n['n_unique_triggered']:3d} | "
            f"def={def_n['delta']:+.5f} M6={m6_n['delta']:+.5f} C2B={c2b_n:+.5f}"
        )
    null_mean_def = float(np.mean([r["default_delta"] for r in null_runs]))
    null_mean_m6 = float(np.mean([r["m6_delta"] for r in null_runs]))
    null_mean_c2b = float(np.mean([r["c2b_delta"] for r in null_runs]))
    null_pass = bool(null_mean_def <= 0.0002 and null_mean_m6 <= 0.0002)
    _log(
        f"  [NULL SUMMARY] mean_def={null_mean_def:+.6f}, mean_m6={null_mean_m6:+.6f}, "
        f"mean_c2b={null_mean_c2b:+.6f} -> PASS={null_pass}"
    )

    # 4. Evaluate top / consensus configs on dev04_cube
    _log(f"=== Evaluating {len(eval_names)} top/consensus configs on dev04_cube ===")
    cube_dir = DC.resolve_cube_dir(DEV04_CUBE)
    _, molecules, base_df, chans = DC.load_cube(
        cube_dir,
        channels=["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2", "lib_t1a"],
    )
    DC.assert_no_casmi(molecules["dataset"].unique().tolist())
    dev04_out = _eval_dev04_t37(
        molecules, base_df, chans, cube_dir,
        w_base=args.w_base, w_pub=args.w_pub,
        t37_cfgs=[(n, cfg_map[n]) for n in eval_names],
    )

    out_doc = {
        "schema_version": "w14_t37_dev_eval/v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "base_stack": {
            "t07_parquet": str(T07_SCORES_PQ),
            "w_base": args.w_base,
            "w_pub": args.w_pub,
            "h1_frac": DEFAULT_H1_FRAC,
        },
        "max_promoted_abs_diff": max_promoted_abs_diff,
        "boardsim_dev23_base": BAC.strip_private_arrays(base_res),
        "boardsim_dev23_grid": grid_summary,
        "boardsim_dev23_nested_oof": {
            "m6_obj_c2a_ge_m001": oof_m6,
            "default_obj_c2a_ge_m001": oof_def,
            "m6_obj_c2a_ge_0": oof_m6_strict_c2a,
        },
        "null_control_5seed": {
            "target_config": null_target_name,
            "seeds": list(NULL_SEEDS),
            "runs": null_runs,
            "mean_default_delta": round(null_mean_def, 6),
            "mean_m6_delta": round(null_mean_m6, 6),
            "mean_c2b_delta": round(null_mean_c2b, 6),
            "pass_le_0002": null_pass,
        },
        "dev04_top_configs": dev04_out,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {OUT_JSON} in {out_doc['elapsed_seconds']}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
