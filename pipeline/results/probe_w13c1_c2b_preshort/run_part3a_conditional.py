"""Part 3A (Step 3): Conditional / Unannotated-Focused W13-C1 Weighting (Strict 5-Fold Nested OOF).

Tests whether giving W13-C1 higher weight ONLY on weak-margin, prior-vs-spectrum-disagreeing,
or unannotated/PubChem-only candidates (including H1-boosted h50_50 and pure H2) unlocks
boardsim_ac Class 2B (+0.005..+0.008) while holding strict enveda_0_4 >= 0 AND timsbench >= 0
across all 3 modes (noref, twins, nolib) with 0% prior shrinkage and w >= 0.

Strict rules:
  - 0-CU local CPU only (`OMP_NUM_THREADS=1`, `nice -n 10`).
  - ZERO CASMI reads (`assert_no_casmi` enforced; `casmi_files_read = 0`).
  - Exact per-molecule `stdR == 1.0000` variance lock (`0%` prior shrinkage, `w >= 0`).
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

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import combiner  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS  # noqa: E402
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c  # noqa: E402

W13C1_SCORES_PQ = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
CAND_FLAGS_PQ = INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet"
OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "part3a_conditional.json"

MODES: tuple[str, ...] = ("noref", "twins", "nolib")
SLICES: tuple[str, ...] = (
    "enveda_0_4",
    "timsbench",
    "np_0_4",
    "np_cho",
    "gnps_0_4",
    "dev_0_4",
    "dev_pubchem_only",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_annotated_key_set() -> set[str]:
    """Load exact set of annotated keys (`any(ANNOTATION_FLAGS)`) from cached index flags (0 CASMI)."""
    df = pq.read_table(CAND_FLAGS_PQ).to_pandas()
    ann = np.zeros(len(df), dtype=bool)
    for col in rank_score.ANNOTATION_FLAGS:
        if col in df.columns:
            ann |= df[col].fillna(False).to_numpy(dtype=bool)
    return set(df.loc[ann, "key"].astype(str).tolist())


def apply_conditional_varlock_1mol(
    sp_b: np.ndarray,
    tot_b: np.ndarray,
    zh2: np.ndarray,
    zh1: np.ndarray,
    is_pub: np.ndarray,
    *,
    rule: str,
    w_base: float,
    w_high: float,
    h1_frac: float,
    tau: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Apply exact per-molecule variance-locked conditional W13-C1 blend (stdR == 1.0000, w >= 0)."""
    n = len(sp_b)
    if n < 2:
        return sp_b.copy(), 0.0
    std_b = float(np.std(sp_b))
    if std_b <= 1e-12:
        return sp_b.copy(), 0.0
    z_blend = (1.0 - h1_frac) * zh2 + h1_frac * zh1
    if not np.any(z_blend != 0.0):
        return sp_b.copy(), 0.0

    # Determine per-candidate non-negative weights w_vec >= 0
    if rule == "cand_pub_boost":
        w_vec = np.where(is_pub, w_high, w_base)
    elif rule == "mol_top1_pub":
        top1 = int(np.argmax(tot_b))
        w_m = w_high if bool(is_pub[top1]) else w_base
        w_vec = np.full(n, w_m, dtype=np.float64)
    elif rule == "mol_top1sp_pub":
        top1_sp = int(np.argmax(sp_b))
        w_m = w_high if bool(is_pub[top1_sp]) else w_base
        w_vec = np.full(n, w_m, dtype=np.float64)
    elif rule == "mol_disagree":
        top1_tot = int(np.argmax(tot_b))
        top1_sp = int(np.argmax(sp_b))
        sp_gap = float(sp_b[top1_sp] - sp_b[top1_tot])
        w_m = w_high if (top1_tot != top1_sp and sp_gap >= tau) else w_base
        w_vec = np.full(n, w_m, dtype=np.float64)
    elif rule == "mol_weak_margin":
        if n >= 2:
            part = np.partition(tot_b, -2)
            margin = float(part[-1] - part[-2])
        else:
            margin = 999.0
        w_m = w_high if margin <= tau else w_base
        w_vec = np.full(n, w_m, dtype=np.float64)
    elif rule == "cand_pub_and_disagree":
        top1_tot = int(np.argmax(tot_b))
        top1_sp = int(np.argmax(sp_b))
        disagree = (top1_tot != top1_sp)
        w_vec = np.where(is_pub & disagree, w_high, w_base)
    else:
        raise ValueError(f"Unknown rule: {rule}")

    mean_b = float(np.mean(sp_b))
    sp_raw = sp_b + (w_vec * std_b) * z_blend
    std_r = float(np.std(sp_raw))
    if std_r <= 1e-12:
        return sp_b.copy(), 0.0
    sp_new = mean_b + (sp_raw - float(np.mean(sp_raw))) * (std_b / std_r)
    err = abs(float(np.std(sp_new)) / std_b - 1.0)
    return sp_new, err


def build_candidate_configs() -> list[dict[str, Any]]:
    """Grid of conditional rules (all w >= 0, 0% prior shrinkage)."""
    cfgs: list[dict[str, Any]] = []
    # 1. Candidate-level PubChem-only boost (w_base=0.015 on annotated, w_high on PubChem-only)
    for hf, htag in ((0.25, "h75_25"), (0.50, "h50_50"), (0.00, "pure_h2")):
        for wb in (0.0, 0.015):
            for wh in (0.05, 0.10, 0.15, 0.20, 0.25):
                cfgs.append({
                    "name": f"cand_pub_{htag}_b{int(wb*1000):03d}_p{int(wh*1000):03d}",
                    "rule": "cand_pub_boost",
                    "w_base": wb,
                    "w_high": wh,
                    "h1_frac": hf,
                    "tau": 0.0,
                })
    # 2. Molecule-level top1_tot is PubChem-only
    for hf, htag in ((0.25, "h75_25"), (0.00, "pure_h2")):
        for wh in (0.08, 0.15, 0.20, 0.25):
            cfgs.append({
                "name": f"mol_top1pub_{htag}_w{int(wh*1000):03d}",
                "rule": "mol_top1_pub",
                "w_base": 0.015 if hf > 0 else 0.0,
                "w_high": wh,
                "h1_frac": hf,
                "tau": 0.0,
            })
    # 3. Molecule-level top1_sp is PubChem-only (fires on Class 2B even when annotated decoy is rank 1!)
    for hf, htag in ((0.25, "h75_25"), (0.50, "h50_50"), (0.00, "pure_h2")):
        for wh in (0.08, 0.15, 0.20, 0.25):
            cfgs.append({
                "name": f"mol_top1sp_pub_{htag}_w{int(wh*1000):03d}",
                "rule": "mol_top1sp_pub",
                "w_base": 0.015 if hf > 0 else 0.0,
                "w_high": wh,
                "h1_frac": hf,
                "tau": 0.0,
            })
    # 4. Molecule-level prior-vs-spectrum disagreement
    for hf, htag in ((0.25, "h75_25"), (0.00, "pure_h2")):
        for tau in (0.0, 1.5):
            for wh in (0.10, 0.20):
                cfgs.append({
                    "name": f"mol_disagree_{htag}_t{int(tau*10):02d}_w{int(wh*1000):03d}",
                    "rule": "mol_disagree",
                    "w_base": 0.015 if hf > 0 else 0.0,
                    "w_high": wh,
                    "h1_frac": hf,
                    "tau": tau,
                })
    # 5. Molecule-level weak tot_base margin
    for hf, htag in ((0.25, "h75_25"), (0.00, "pure_h2")):
        for tau in (0.5, 1.5):
            for wh in (0.10, 0.20):
                cfgs.append({
                    "name": f"mol_weakm_{htag}_t{int(tau*10):02d}_w{int(wh*1000):03d}",
                    "rule": "mol_weak_margin",
                    "w_base": 0.015 if hf > 0 else 0.0,
                    "w_high": wh,
                    "h1_frac": hf,
                    "tau": tau,
                })
    # 6. Candidate-level PubChem-only AND prior-vs-spectrum disagree
    for hf, htag in ((0.25, "h75_25"), (0.00, "pure_h2")):
        for wh in (0.10, 0.15, 0.20, 0.25):
            cfgs.append({
                "name": f"cand_pub_dis_{htag}_w{int(wh*1000):03d}",
                "rule": "cand_pub_and_disagree",
                "w_base": 0.015 if hf > 0 else 0.0,
                "w_high": wh,
                "h1_frac": hf,
                "tau": 0.0,
            })
    return cfgs


def main() -> int:
    t0 = time.monotonic()
    cube_dir = DC.resolve_cube_dir(DEV04_CUBE)
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    _, molecules, base, chans = DC.load_cube(
        cube_dir, channels=["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2", "lib_t1a"]
    )
    DC.assert_no_casmi(molecules["dataset"].unique().tolist())

    # Align W13-C1 z_h2, z_h1_bce and candidate annotated flag
    w_df = pd.read_parquet(W13C1_SCORES_PQ, columns=["dataset", "molecule_id", "key", "orig_row", "z_h2", "z_h1_bce"])
    DC.assert_no_casmi(w_df["dataset"].unique().tolist())
    key_df = base[["dataset", "molecule_id", "key", "orig_row"]].copy()
    key_df["_row_idx"] = np.arange(len(key_df), dtype=np.int64)
    merged = key_df.merge(w_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left").sort_values("_row_idx")
    zh2_all = np.nan_to_num(merged["z_h2"].to_numpy(dtype=np.float64), nan=0.0)
    zh1_all = np.nan_to_num(merged["z_h1_bce"].to_numpy(dtype=np.float64), nan=0.0)

    ann_keys = load_annotated_key_set()
    is_pub_all = np.array([str(k) not in ann_keys for k in base["key"].astype(str).tolist()], dtype=bool)
    _log(f"Loaded {len(ann_keys):,} annotated keys; dev04_cube candidates is_pub={is_pub_all.mean()*100:.1f}%")

    ds_arr = base["dataset"].astype(str).to_numpy()
    by_ds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ds in DC.DEV_DATASETS:
        m = ds_arr == ds
        by_ds[ds] = (zh2_all[m], zh1_all[m], is_pub_all[m])

    # Baseline on dev04_cube
    base_pm = J.score_arrangement_on_cube(
        molecules, base, chans, spec, tier="dev04", modes=MODES, hook=apply_t1a_v2_t1c, cube_dir=cube_dir
    )

    cfgs = build_candidate_configs()
    _log(f"Evaluating {len(cfgs)} conditional W13-C1 configs on dev04_cube ...")

    cfg_pms: dict[str, pd.DataFrame] = {}
    cfg_summaries: dict[str, dict[str, Any]] = {}

    for cfg in cfgs:
        max_err = 0.0

        def _make_hook(c_spec: dict[str, Any]):
            def _hook(ds: str, ctx: dict[str, Any]):
                nonlocal max_err
                DC.assert_no_casmi([ds])
                tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
                short = np.asarray(ctx["short"], dtype=bool)
                sl_idx = np.flatnonzero(short)
                if len(sl_idx) == 0:
                    return tot_base, lib_v, cut_v
                zh2_ds, zh1_ds, pub_ds = by_ds[str(ds)]
                cand = ctx["candidates"]
                prior = np.nan_to_num(cand["prior"].to_numpy(dtype=np.float64), nan=0.0)
                sp_spec = ctx.get("spec") or {}
                a_w = float(combiner.resolve(sp_spec.get("weight_set")).get("a", 0.0)) if sp_spec.get("weight_set") else 0.0
                fllr = (
                    np.nan_to_num(cand["formula_llr"].to_numpy(dtype=np.float64), nan=0.0)
                    if "formula_llr" in cand.columns
                    else np.zeros(len(cand), dtype=np.float64)
                )
                sp_base_sl = np.nan_to_num(tot_base[sl_idx], nan=0.0) - prior[sl_idx] - a_w * fllr[sl_idx]
                tot_base_sl = np.nan_to_num(tot_base[sl_idx], nan=0.0)
                zh2_sl = zh2_ds[sl_idx]
                zh1_sl = zh1_ds[sl_idx]
                pub_sl = pub_ds[sl_idx]

                mol_sl = np.asarray(ctx["mol_arr"], dtype=np.int64)[sl_idx]
                n_mol = len(ctx["mols"])
                order = np.argsort(mol_sl, kind="mergesort")
                m_sorted = mol_sl[order]
                starts = np.searchsorted(m_sorted, np.arange(n_mol))
                ends = np.r_[starts[1:], len(m_sorted)]

                sp_new_sl = sp_base_sl.copy()
                for mi in range(n_mol):
                    a, b = int(starts[mi]), int(ends[mi])
                    if b - a < 2:
                        continue
                    idx = order[a:b]
                    sp_m, err = apply_conditional_varlock_1mol(
                        sp_base_sl[idx], tot_base_sl[idx], zh2_sl[idx], zh1_sl[idx], pub_sl[idx],
                        rule=c_spec["rule"], w_base=c_spec["w_base"], w_high=c_spec["w_high"],
                        h1_frac=c_spec["h1_frac"], tau=c_spec["tau"],
                    )
                    sp_new_sl[idx] = sp_m
                    if err > max_err:
                        max_err = err

                tot_new = tot_base.copy()
                tot_new[sl_idx] = tot_base[sl_idx] + (sp_new_sl - sp_base_sl)
                return tot_new, lib_v, cut_v

            return _hook

        pm = J.score_arrangement_on_cube(
            molecules, base, chans, spec, tier="dev04", modes=MODES, hook=_make_hook(cfg), cube_dir=cube_dir
        )
        cfg_pms[cfg["name"]] = pm
        cmp = J.compare_per_molecule(molecules, base_pm, pm, tier="dev04", modes=MODES, n_boot=500)
        strict_ok = all(
            float(cmp[m]["enveda_0_4"]["diff"]) >= -1e-9 and float(cmp[m]["timsbench"]["diff"]) >= -1e-9
            for m in MODES
        )
        nr = cmp["noref"]
        cfg_summaries[cfg["name"]] = {
            **cfg,
            "strict_env_tb_ge_0": strict_ok,
            "max_abs_std_ratio_err": round(max_err, 10),
            "modes": {
                m: {
                    s: {
                        "diff": round(float(cmp[m][s]["diff"]), 5),
                        "ci95": [round(float(cmp[m][s]["ci95"][0]), 5), round(float(cmp[m][s]["ci95"][1]), 5)],
                    }
                    for s in SLICES if s in cmp[m]
                }
                for m in MODES
            },
        }
        if strict_ok:
            _log(
                f"  [PASS] {cfg['name']:34s} env={nr['enveda_0_4']['diff']:+.4f} tb={nr['timsbench']['diff']:+.4f} "
                f"np04={nr['np_0_4']['diff']:+.4f} gnps={nr['gnps_0_4']['diff']:+.4f} "
                f"dev={nr['dev_0_4']['diff']:+.4f} pub={nr['dev_pubchem_only']['diff']:+.4f}"
            )

    # Strict 5-fold nested OOF selection!
    _log("=== Running strict 5-fold nested OOF selection (select on 4 folds, evaluate on held-out fold) ===")
    mols_dev = molecules[molecules["is_dev04"] == True].copy().reset_index(drop=True)  # noqa: E712
    folds = ["0", "1", "2", "3", "4"]
    mids_all = molecules["molecule_id"].astype(str).tolist()
    b_idx = base_pm.set_index(base_pm["molecule_id"].astype(str)).reindex(mids_all)

    # Pre-index every config's per-molecule rr_{m} and place_{m}
    cfg_indexed = {
        name: pm.set_index(pm["molecule_id"].astype(str)).reindex(mids_all)
        for name, pm in cfg_pms.items()
    }
    fold_arr = molecules["fold"].astype(str).to_numpy()
    is_dev04 = molecules["is_dev04"].to_numpy(dtype=bool)
    is_env = (molecules["dataset"].astype(str) == "enveda_natural_products").to_numpy() & is_dev04
    is_tb = (molecules["dataset"].astype(str) == "timsbench_plant_standards").to_numpy() & is_dev04
    is_pub_mol = molecules["pubchem_only"].to_numpy(dtype=bool) & is_dev04

    nested_chosen_by_fold: dict[str, str] = {}
    oof_pm = base_pm.set_index(base_pm["molecule_id"].astype(str)).reindex(mids_all).copy()

    for f_val in folds:
        tr = is_dev04 & (fold_arr != f_val)
        va = is_dev04 & (fold_arr == f_val)
        best_name = None
        best_pub_gain = -1e9
        for cfg in cfgs:
            cname = cfg["name"]
            v_idx = cfg_indexed[cname]
            # Check strict enveda_0_4 >= 0 and timsbench >= 0 on the 4 training folds across ALL 3 modes
            ok_tr = True
            for m in MODES:
                ra = np.nan_to_num(b_idx[f"rr_{m}"].to_numpy(np.float64), nan=0.0)
                rb = np.nan_to_num(v_idx[f"rr_{m}"].to_numpy(np.float64), nan=0.0)
                if (is_env & tr).any() and float((rb[is_env & tr] - ra[is_env & tr]).mean()) < -1e-9:
                    ok_tr = False
                    break
                if (is_tb & tr).any() and float((rb[is_tb & tr] - ra[is_tb & tr]).mean()) < -1e-9:
                    ok_tr = False
                    break
            if not ok_tr:
                continue
            ra_nr = np.nan_to_num(b_idx["rr_noref"].to_numpy(np.float64), nan=0.0)
            rb_nr = np.nan_to_num(v_idx["rr_noref"].to_numpy(np.float64), nan=0.0)
            pub_gain = float((rb_nr[is_pub_mol & tr] - ra_nr[is_pub_mol & tr]).mean())
            if pub_gain > best_pub_gain:
                best_pub_gain = pub_gain
                best_name = cname
        if best_name is None:
            best_name = "NONE_FALLBACK_BASE"
        nested_chosen_by_fold[f_val] = best_name
        if best_name in cfg_indexed:
            v_idx = cfg_indexed[best_name]
            for m in MODES:
                oof_pm.loc[va, f"rr_{m}"] = v_idx.loc[va, f"rr_{m}"]
                oof_pm.loc[va, f"place_{m}"] = v_idx.loc[va, f"place_{m}"]
        _log(f"  Fold {f_val} held-out -> selected {best_name} (train pubchem_only gain={best_pub_gain:+.5f})")

    oof_pm_reset = oof_pm.reset_index(drop=True)
    oof_cmp = J.compare_per_molecule(molecules, base_pm, oof_pm_reset, tier="dev04", modes=MODES, n_boot=2000)
    oof_strict = all(
        float(oof_cmp[m]["enveda_0_4"]["diff"]) >= -1e-9 and float(oof_cmp[m]["timsbench"]["diff"]) >= -1e-9
        for m in MODES
    )
    _log(
        f"  [NESTED 5-FOLD OOF] strict={oof_strict} "
        f"noref: env={oof_cmp['noref']['enveda_0_4']['diff']:+.4f} tb={oof_cmp['noref']['timsbench']['diff']:+.4f} "
        f"np04={oof_cmp['noref']['np_0_4']['diff']:+.4f} gnps={oof_cmp['noref']['gnps_0_4']['diff']:+.4f} "
        f"dev={oof_cmp['noref']['dev_0_4']['diff']:+.4f} pub={oof_cmp['noref']['dev_pubchem_only']['diff']:+.4f}"
    )

    # Select top strict-PASS rules from each family + nested consensus for boardsim_ac (20 x 400)!
    passing = [v for v in cfg_summaries.values() if v["strict_env_tb_ge_0"]]
    passing.sort(key=lambda x: x["modes"]["noref"]["dev_pubchem_only"]["diff"], reverse=True)
    # Pick best passing per rule family (up to 8 total) + top overall
    seen_rules: set[str] = set()
    to_boardsim: list[dict[str, Any]] = []
    for p in passing:
        if len(to_boardsim) < 3 or p["rule"] not in seen_rules:
            to_boardsim.append(p)
            seen_rules.add(p["rule"])
        if len(to_boardsim) >= 10:
            break
    # Also include consensus nested OOF choice if not already in list
    from collections import Counter
    counts = Counter(nested_chosen_by_fold.values())
    top_nested = counts.most_common(1)[0][0]
    if top_nested in cfg_summaries and all(x["name"] != top_nested for x in to_boardsim):
        to_boardsim.append(cfg_summaries[top_nested])

    _log(f"=== Evaluating {len(to_boardsim)} top strict-PASS conditional rules on boardsim_ac (20 x 400) ===")
    manifest_df, _ = BAD.build_timstof_np_expanded_manifest()
    boards = BAC.sample_virtual_boards(manifest_df, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    ctx = BAC.BoardSimContext(manifest_df, cache_dir=BAC.DEFAULT_CACHE_DIR, load_reach=True, load_bdn=True)
    bdn_pairs: dict[str, Any] = {}
    spec_base = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb", historical_lb=0.492)

    # Attach W13-C1 z_h2, z_h1_bce directly onto ctx.mol_cands so filter_candidates_by_exclusion preserves them!
    for ds in BAD.ALLOWED_DEV_DATASETS:
        m = ctx.cube_base["dataset"].astype(str).to_numpy() == ds
        sub_b = ctx.cube_base.loc[m, ["molecule_id"]].copy()
        sub_b["z_h2"] = zh2_all[m]
        sub_b["z_h1_bce"] = zh1_all[m]
        prim_mids = {mid for d, mid in ctx.mol_cands.keys() if d == ds}
        sub_b = sub_b[sub_b["molecule_id"].astype(str).isin(prim_mids)]
        for mid, grp in sub_b.groupby("molecule_id", sort=False):
            df_c = ctx.mol_cands[(ds, str(mid))]
            df_c["_w13c1_z_h2"] = grp["z_h2"].to_numpy(dtype=np.float64)
            df_c["_w13c1_z_h1"] = grp["z_h1_bce"].to_numpy(dtype=np.float64)

    # Baseline boardsim_ac
    base_res = BAC.evaluate_profile_across_boards(ctx, boards, spec_base, precomputed_bdn_pairs=bdn_pairs)
    _log(
        f"  [boardsim] BASE mean={base_res['mean_mrr']:.4f} "
        f"C1={base_res['per_stratum']['Class1_twins']:.4f} C2A={base_res['per_stratum']['Class2A_coconut']:.4f} "
        f"C2B={base_res['per_stratum']['Class2B_unannot']:.4f}"
    )

    # IMPORTANT: In Class2B_unannot, k* has its annotation flags MASKED!
    # So we hook _prepare_molecule_stage1_stage2 cleanly so that conditional W13-C1 sees the
    # EXACT post-Stage-1/2 `is_pub` (with k* masked as PubChem-only on Class 2B!) and `tot_base`!
    orig_prepare = BAC._prepare_molecule_stage1_stage2

    boardsim_results: dict[str, Any] = {
        "baseline": {
            "mean_mrr": round(float(base_res["mean_mrr"]), 5),
            "per_stratum": {k: round(float(v), 5) for k, v in base_res["per_stratum"].items()},
        },
        "rules": {},
    }

    for rspec in to_boardsim:
        rname = rspec["name"]

        def _wrapped_prepare(c_ctx, ds, mid, stratum, sp_spec, **kwargs):
            df, excl = orig_prepare(c_ctx, ds, mid, stratum, sp_spec, **kwargs)
            if df.empty or "_w13c1_z_h2" not in df.columns:
                return df, excl
            zh2_m = df["_w13c1_z_h2"].to_numpy(dtype=np.float64)
            zh1_m = df["_w13c1_z_h1"].to_numpy(dtype=np.float64)

            sl = df["in_shortlist"].to_numpy(dtype=bool)
            sl_idx = np.flatnonzero(sl)
            if len(sl_idx) < 2:
                return df, excl

            keys_sl = df["key"].astype(str).to_numpy()[sl_idx]
            is_pub_sl = np.array([k not in ann_keys for k in keys_sl], dtype=bool)
            if stratum == "Class2B_unannot":
                tkeys = c_ctx.mol_info[(ds, mid)]["truth_keys"]
                is_pub_sl |= np.array([k in tkeys for k in keys_sl], dtype=bool)

            sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
            tot_b = df["tot_base"].to_numpy(dtype=np.float64).copy()
            sp_new_sl, _ = apply_conditional_varlock_1mol(
                sp_all[sl_idx], tot_b[sl_idx], zh2_m[sl_idx], zh1_m[sl_idx], is_pub_sl,
                rule=rspec["rule"], w_base=rspec["w_base"], w_high=rspec["w_high"],
                h1_frac=rspec["h1_frac"], tau=rspec["tau"],
            )
            delta_sl = sp_new_sl - sp_all[sl_idx]
            sp_all[sl_idx] = sp_new_sl
            tot_b[sl_idx] = tot_b[sl_idx] + delta_sl
            df["sp_all"] = sp_all
            df["tot_base"] = tot_b
            df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
            return df, excl

        BAC._prepare_molecule_stage1_stage2 = _wrapped_prepare
        try:
            res = BAC.evaluate_profile_across_boards(ctx, boards, BAC.replace(spec_base, name=rname), precomputed_bdn_pairs=bdn_pairs)
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prepare

        cmp = BAC.compare_profiles(res, base_res, n_boot=2000)
        ov = cmp["overall"]
        by_s = cmp["by_stratum"]
        boardsim_results["rules"][rname] = {
            "rule_spec": {k: rspec[k] for k in ("rule", "w_base", "w_high", "h1_frac", "tau")},
            "dev04_strict_pass": rspec["strict_env_tb_ge_0"],
            "dev04_pubchem_noref_diff": rspec["modes"]["noref"]["dev_pubchem_only"]["diff"],
            "mean_mrr": round(float(res["mean_mrr"]), 5),
            "delta_overall": {"delta": round(float(ov["delta"]), 5), "ci95": [round(float(ov["ci_lo"]), 5), round(float(ov["ci_hi"]), 5)]},
            "delta_by_stratum": {
                s: {"delta": round(float(by_s[s]["delta"]), 5), "ci95": [round(float(by_s[s]["ci_lo"]), 5), round(float(by_s[s]["ci_hi"]), 5)]}
                for s in BAC.STRATA
            },
        }
        _log(
            f"  [boardsim] {rname:34s} ov={ov['delta']:+.4f} [{ov['ci_lo']:+.4f},{ov['ci_hi']:+.4f}] "
            f"C1={by_s['Class1_twins']['delta']:+.4f} C2A={by_s['Class2A_coconut']['delta']:+.4f} "
            f"C2B={by_s['Class2B_unannot']['delta']:+.4f} [{by_s['Class2B_unannot']['ci_lo']:+.4f},{by_s['Class2B_unannot']['ci_hi']:+.4f}]"
        )

    payload = {
        "casmi_files_read": 0,
        "n_configs_tested": len(cfgs),
        "n_strict_pass": len(passing),
        "nested_5fold_oof": {
            "chosen_by_fold": nested_chosen_by_fold,
            "strict_env_tb_ge_0": oof_strict,
            "modes": {
                m: {
                    s: {
                        "base": round(float(oof_cmp[m][s]["base"]), 5),
                        "val": round(float(oof_cmp[m][s]["variant"]), 5),
                        "diff": round(float(oof_cmp[m][s]["diff"]), 5),
                        "ci95": [round(float(oof_cmp[m][s]["ci95"][0]), 5), round(float(oof_cmp[m][s]["ci95"][1]), 5)],
                    }
                    for s in SLICES if s in oof_cmp[m]
                }
                for m in MODES
            },
        },
        "top_passing_configs": passing[:20],
        "all_configs": cfg_summaries,
        "boardsim_ac": boardsim_results,
        "wall_seconds": round(time.monotonic() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _log(f"Saved Part 3A conditional results -> {OUT_JSON} (total {payload['wall_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
