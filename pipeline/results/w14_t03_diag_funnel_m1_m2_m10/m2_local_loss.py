"""W14 T03 M2 — Updated Molecule-by-Molecule Local Loss Table on folds 0 to 4 (Enveda n=168, TIMS Bench n=17).

Ports `a2_local_loss.py` (from `research/pipeline-improvements-2026-12-03`) onto our current
0.492 stack:
  1. `wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal_p59v2`
  2. `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`
alongside the historical `wave_d_s4_t1a` (0.486) Condition-A baseline for direct diffing.

Assigns every molecule of `enveda_natural_products` (n=168) and `timsbench_plant_standards` (n=17)
to ONE mutually exclusive bucket summing strictly to 168, 17, and 185, and computes counterfactual
MRR@25 if each single stage made no error.

0 CU, ZERO CASMI reads.
Outputs:
  - `pipeline/results/w14_t03_diag_funnel_m1_m2_m10/m2_local_loss.json`
"""
from __future__ import annotations

import json
import math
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

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.evaluation import lao_runner as LR
from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import predicted_parent_index as PPI
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.results.w14_t03_diag_funnel_m1_m2_m10 import m1_common as C

TARGET_DATASETS: tuple[str, ...] = ("enveda_natural_products", "timsbench_plant_standards")
BUCKET_ORDER: tuple[str, ...] = (
    "place_1",
    "wrong_formula",
    "not_generated",
    "generated_cut_before_shortlist",
    "in_shortlist_not_in_25",
    "places_4_to_25",
    "places_2_to_3",
    "wrong_library_promotion",
)
CUT = 25
W13C1_SCORES_PQ = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
PROFILE_NAMES: tuple[str, ...] = (
    "wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal_p59v2",
    "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _rr(rank: float) -> float:
    return 1.0 / float(rank) if math.isfinite(rank) and 1.0 <= rank <= CUT else 0.0


def _best_rank_rows(rows: Sequence[Mapping[str, Any]], tkeys: set[str]) -> float:
    for idx, r in enumerate(rows[:CUT], start=1):
        if str(r.get("key", "")) in tkeys:
            return float(idx)
    return float("inf")


def _load_truth_formulas(ds: str, base_cube: pd.DataFrame) -> dict[str, set[int]]:
    C.ensure_non_casmi(ds)
    ed = next((INPUTS / "evaluation" / ds).iterdir())
    ans = pq.read_table(ed / "answers.parquet").to_pandas()
    out: dict[str, set[int]] = {}
    bc_ans = base_cube[(base_cube["dataset"].astype(str) == ds) & (base_cube["is_answer"].astype(bool))]
    for _, r in bc_ans.iterrows():
        out.setdefault(str(r["molecule_id"]), set()).add(int(r["formula_key"]))
    for _, r in ans.iterrows():
        cid = str(r["case_id"])
        fstr = str(r.get("formula") or "").strip().rstrip("+-")
        if fstr:
            parsed = rules.parse_formula(fstr)
            if parsed is not None and (parsed >= 0).all() and (parsed <= rules.KEY_MAX).all():
                out.setdefault(cid, set()).add(int(rules.pack_keys(np.asarray([parsed], dtype=np.int64))[0]))
        smi = str(r.get("answer_smiles") or "").strip()
        if smi:
            pmol = VNG._prepare_parent_mol(smi)
            if pmol is not None:
                cnts = VNG._mol_neutral_counts(pmol)
                if cnts is not None and (cnts >= 0).all() and (cnts <= rules.KEY_MAX).all():
                    out.setdefault(cid, set()).add(int(rules.pack_keys(np.asarray([cnts], dtype=np.int64))[0]))
    return out


def _summarize_bucket_rows(rows: list[dict[str, Any]], expected_n: int) -> dict[str, Any]:
    assert len(rows) == expected_n, f"Expected {expected_n} rows, got {len(rows)}"
    base_mrr = float(np.mean([r["rr"] for r in rows]))
    by_b: dict[str, dict[str, Any]] = {}
    total_check = 0
    for b in BUCKET_ORDER:
        sub = [r for r in rows if r["bucket"] == b]
        cnt = len(sub)
        total_check += cnt
        gain_stage = sum(r["rr_if_stage_no_error"] - r["rr"] for r in sub) / expected_n
        gain_p1 = sum(r["rr_ceiling_place1"] - r["rr"] for r in sub) / expected_n
        lost_vs_p1 = sum(1.0 - r["rr"] for r in sub) / expected_n if b != "place_1" else 0.0
        by_b[b] = {
            "count": cnt,
            "share_of_molecules": round(cnt / expected_n, 4),
            "current_mean_rr_in_bucket": round(float(np.mean([r["rr"] for r in sub])), 4) if cnt else None,
            "mrr_lost_vs_place1": round(lost_vs_p1, 4),
            "score_if_stage_no_error": round(base_mrr + gain_stage, 4),
            "delta_if_stage_no_error": round(gain_stage, 4),
            "score_if_bucket_at_place1": round(base_mrr + gain_p1, 4),
            "delta_if_bucket_at_place1": round(gain_p1, 4),
            "example_molecules": [r["molecule_id"] for r in sub[:5]],
        }
    assert total_check == expected_n, f"Bucket sum {total_check} != {expected_n}"
    return {
        "n_molecules": expected_n,
        "bucket_sum_check": total_check,
        "base_mrr25": round(base_mrr, 4),
        "total_lost_mrr25": round(1.0 - base_mrr, 4),
        "buckets": by_b,
        "per_molecule": rows,
    }


def _apply_w13c1_varlock(
    sp_all: np.ndarray,
    mol_arr: np.ndarray,
    z_h2: np.ndarray,
    z_h1: np.ndarray,
    *,
    weight: float = 0.015,
    h1_frac: float = 0.25,
) -> np.ndarray:
    """Apply exact 0%-prior-shrinkage per-molecule variance-locked W13-C1 blend."""
    out = sp_all.copy()
    z_blend = (1.0 - h1_frac) * np.nan_to_num(z_h2, nan=0.0) + h1_frac * np.nan_to_num(z_h1, nan=0.0)
    n_mols = int(mol_arr.max()) + 1 if len(mol_arr) else 0
    for mi in range(n_mols):
        idx = np.flatnonzero(mol_arr == mi)
        if len(idx) < 2:
            continue
        sp_b = sp_all[idx]
        fin = np.isfinite(sp_b)
        if fin.sum() < 2:
            continue
        std_b = float(np.std(sp_b[fin]))
        if std_b <= 1e-12:
            continue
        zb = z_blend[idx[fin]]
        if not np.any(zb != 0.0):
            continue
        mean_b = float(np.mean(sp_b[fin]))
        sp_raw = sp_b[fin] + (weight * std_b) * zb
        std_r = float(np.std(sp_raw))
        if std_r <= 1e-12:
            continue
        out[idx[fin]] = mean_b + (sp_raw - float(np.mean(sp_raw))) * (std_b / std_r)
    return out


def _build_ranked_rows_for_dataset(
    ds: str,
    mols_sub: pd.DataFrame,
    base_sub: pd.DataFrame,
    channels_sub: dict[str, pd.DataFrame],
    w13_aligned: pd.DataFrame,
    *,
    mode: str,
    use_w13c1: bool,
    w13c1_weight: float = 0.015,
    w13c1_h1_frac: float = 0.25,
) -> dict[str, list[dict[str, Any]]]:
    """Compute exact ranked candidate lists per molecule on `ds` under `t1a_v2 + t1c` (+ optional `w13c1`)."""
    kn = VNS.compute_wave_d_s4_known_for_dataset(ds, mols_sub, base_sub, channels_sub, tier="dev04")
    ds_idx = np.flatnonzero(base_sub["dataset"].astype(str).to_numpy() == ds)
    sub = base_sub.iloc[ds_idx].reset_index(drop=True)
    mols_k = kn["mols"]
    mol_arr = kn["mol_arr"]

    sp_all = kn["sp_all"].copy()
    tot_base = kn["tot_base"].copy()
    if use_w13c1:
        z_h2 = w13_aligned["z_h2"].to_numpy(np.float64)[ds_idx]
        z_h1 = w13_aligned["z_h1_bce"].to_numpy(np.float64)[ds_idx]
        sp_new = _apply_w13c1_varlock(sp_all, mol_arr, z_h2, z_h1, weight=w13c1_weight, h1_frac=w13c1_h1_frac)
        tot_base = tot_base + (sp_new - sp_all)
        sp_all = sp_new

    f_llr = np.nan_to_num(sub["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
    from pipeline.isomer_rank import combiner as rank_combiner
    w_ship = rank_combiner.resolve(BAD.DEFAULT_WEIGHT_SET)
    a_w = float(w_ship["a"])
    formula_term = a_w * f_llr
    prior_arr = np.nan_to_num(sub["prior"].to_numpy(np.float64), nan=0.0)
    frank_arr = kn["formula_rank"]

    if mode == "nolib":
        lib_sim = np.full(len(sub), np.nan, dtype=np.float64)
        lib_cut: float | np.ndarray = 0.75
        tot_final = tot_base
    else:
        lib_col = "lib_twins_t1a" if mode == "twins" else "lib_noref_t1a"
        lib_t1a = channels_sub["lib_t1a"][lib_col].to_numpy(np.float64)[ds_idx]
        # Build cube_hook context matching judge.py
        m_meta = mols_sub[mols_sub["dataset"] == ds].set_index("molecule_id")
        is_light_mol = np.array([bool(m_meta.at[m, "is_light_le348"]) for m in mols_k], dtype=bool)
        is_light_row = is_light_mol[mol_arr]
        ctx = {
            "mode": mode,
            "mols": mols_k,
            "mol_arr": mol_arr,
            "tot": tot_base,
            "lib_sim": lib_t1a,
            "lib_cut": 0.75,
            "frank": frank_arr,
            "keys": sub["key"].astype(str).to_numpy(),
            "smiles": sub["smiles"].fillna("").astype(str).to_numpy(),
            "fkeys": sub["formula_key"].to_numpy(np.uint64),
            "e180_mask": sub["e180_mask"].to_numpy(bool),
            "is_light_le348": is_light_row,
            "candidates": sub,
            "formula_rank": frank_arr,
            "base": sub,
            "molecules": mols_sub[mols_sub["dataset"] == ds].reset_index(drop=True),
            "channels": {k: v.iloc[ds_idx].reset_index(drop=True) for k, v in channels_sub.items()},
        }
        tot_final, lib_sim, lib_cut = apply_t1a_v2_t1c(ds, ctx)

    perm, prom = rank_score.order(mol_arr, np.nan_to_num(tot_final, nan=-1e9), frank_arr, lib_sim, lib_cut)

    # Group ordered rows per molecule_id
    by_mol: dict[str, list[dict[str, Any]]] = {str(m): [] for m in mols_k}
    keys_arr = sub["key"].astype(str).to_numpy()
    smis_arr = sub["smiles"].fillna("").astype(str).to_numpy()
    fks_arr = sub["formula_key"].to_numpy(np.uint64)
    in_sl_arr = sub["in_shortlist"].to_numpy(bool)
    sp_plus_f = sp_all + formula_term

    for idx_r in perm.tolist():
        mi = int(mol_arr[idx_r])
        mid = str(mols_k[mi])
        lst = by_mol[mid]
        lst.append({
            "molecule_id": mid,
            "key": str(keys_arr[idx_r]),
            "smiles": str(smis_arr[idx_r]),
            "rank": len(lst) + 1,
            "score": float(tot_final[idx_r]),
            "sp_plus_f": float(sp_plus_f[idx_r]),
            "prior": float(prior_arr[idx_r]),
            "formula": float(formula_term[idx_r]),
            "formula_key": int(fks_arr[idx_r]),
            "formula_rank": int(frank_arr[idx_r]),
            "promoted": bool(prom[idx_r]),
            "in_shortlist": bool(in_sl_arr[idx_r]),
            "is_generated": False,
            "source": "index",
        })
    return by_mol


def main() -> None:
    t0 = time.time()
    _log("=== W14 T03 M2: Updated Local Loss Table (0.492 stack) ===")

    cdir = DC.resolve_cube_dir()
    need_chans = ["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2", "lib_t1a"]
    mols_all = pq.read_table(cdir / "molecules.parquet").to_pandas()
    BAD.assert_no_casmi(mols_all["dataset"].unique().tolist())
    mols_sub = mols_all[mols_all["dataset"].isin(TARGET_DATASETS)].reset_index(drop=True)
    base_all = pq.read_table(cdir / "base_candidates.parquet").to_pandas()
    keep_mask = base_all["dataset"].isin(TARGET_DATASETS).to_numpy()
    base_sub = base_all.loc[keep_mask].reset_index(drop=True)
    channels_sub = {}
    for ch in need_chans:
        t_ch = pq.read_table(cdir / "channels" / f"{ch}.parquet").to_pandas()
        channels_sub[ch] = t_ch.loc[keep_mask].reset_index(drop=True)

    # Align W13-C1 scores onto base_sub
    w_df = pq.read_table(W13C1_SCORES_PQ, columns=["dataset", "molecule_id", "key", "orig_row", "z_h2", "z_h1_bce"]).to_pandas()
    BAD.assert_no_casmi(w_df["dataset"].unique().tolist())
    kdf = base_sub[["dataset", "molecule_id", "key", "orig_row"]].copy()
    kdf["_i"] = np.arange(len(kdf), dtype=np.int64)
    w13_aligned = kdf.merge(w_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left").sort_values("_i").reset_index(drop=True)

    truth = J._load_truth_keys(TARGET_DATASETS, base=base_sub)
    ref = Reference()
    idx = Index()
    e180 = C.load_e180_keys()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False, exclude_keys=e180)
    lib = MEG.MMPLibrary.from_json(INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json")
    pidx_coco = PPI.PredictedParentIndex(C.COCONUT_PARENTS_PQ, polarities=("pos", "neg"))

    # Load production specialist + shift specialist
    spec_v1, _, _ = LIR.load_production_specialist(INPUTS / "track2_reach_v3_placement" / "production_specialist_live_tiered")
    spec_sh, _, _ = LIR.load_production_specialist(INPUTS / "track2_w12_idea36_parent_shift" / "production_specialist_v1_shift")
    spec_w = J.preset_arrangement("wave_d_s4")
    cache_dir = INPUTS / "track2_reach_v2" / "score_cache"

    # Load historical 0.486 (wave_d_s4_t1a) baseline dirs for direct comparison
    hist_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", TARGET_DATASETS, ("noref", "twins", "nolib"))

    # Preload per-dataset FTI tables, known channels, stage2 scores, and live Reach pools
    ds_bundle: dict[str, dict[str, Any]] = {}
    for ds in TARGET_DATASETS:
        C.ensure_non_casmi(ds)
        mids_dev04 = mols_sub[(mols_sub["dataset"] == ds) & (mols_sub["fold"].astype(str) != "external_check")]["molecule_id"].astype(str).tolist()
        tfks_map = _load_truth_formulas(ds, base_sub)
        er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        fti_f = pq.read_table(er / "formula_to_isomer" / "formulas.parquet").to_pandas()
        fti_c = pq.read_table(er / "formula_to_isomer" / "candidates.parquet").to_pandas()
        fti_f_by_m = {str(m): set(g["formula_key"].astype(np.int64).tolist()) for m, g in fti_f.groupby("molecule_id", sort=False)}
        fti_c_by_m = {str(m): set(g["key"].astype(str).tolist()) for m, g in fti_c.groupby("molecule_id", sort=False)}
        bc_ds = base_sub[base_sub["dataset"].astype(str) == ds]
        bc_by_m = {str(m): g for m, g in bc_ds.groupby("molecule_id", sort=False)}

        known = VNS.compute_wave_d_s4_known_for_dataset(ds, mols_sub, base_sub, channels_sub, tier="dev04")
        mols_k = known["mols"]
        mol_to_idx = {str(m): i for i, m in enumerate(mols_k)}
        top2_map = {str(m): {int(t[0] if isinstance(t, (list, tuple)) else t) for t in flist} for m, flist in known["top_formulas"].items()}

        ds_sub_idx = np.flatnonzero(base_sub["dataset"].astype(str).to_numpy() == ds)
        rk_parts = [J._resolve_col(channels_sub, base_sub, c)[ds_sub_idx] for c in spec_w["ranker_cols"]]
        rk_z_all = scorers.combine_checkpoint_cosines(rk_parts, known["mol_arr"], mode="zscore_mean")
        gl_all = J._resolve_col(channels_sub, base_sub, spec_w["glacier_col"])[ds_sub_idx]
        f1_all = J._resolve_col(channels_sub, base_sub, spec_w["flare_v1_col"])[ds_sub_idx]
        f2_all = J._resolve_col(channels_sub, base_sub, spec_w["flare_v2_col"])[ds_sub_idx]
        known_ch_map = {
            (str(m_s), str(k_s)): (float(r_v), float(g_v), float(f1_v), float(f2_v))
            for m_s, k_s, r_v, g_v, f1_v, f2_v in zip(
                base_sub["molecule_id"].astype(str).to_numpy()[ds_sub_idx],
                base_sub["key"].astype(str).to_numpy()[ds_sub_idx],
                rk_z_all, gl_all, f1_all, f2_all,
            )
        }

        sc = pq.read_table(cache_dir / f"{ds}_stage2_scores.parquet").to_pandas().copy()
        sc["molecule_id"] = sc["molecule_id"].astype(str)
        sc["key"] = sc["key"].astype(str)
        vm = sc["molecule_id"].map(mol_to_idx)
        ok = vm.notna().to_numpy()
        sc = sc.loc[ok].reset_index(drop=True)
        vm_arr = vm.loc[ok].to_numpy(np.int64)
        rk_v = VNS._map_virtual_ranker_zscore(
            [sc[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")], vm_arr, known["rk_stats"]
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vm_arr, rk_v, sc["glacier_v2"].to_numpy(np.float64), sc["flare_v1"].to_numpy(np.float64),
            sc["flare_v2"].to_numpy(np.float64), sc["iceberg_bf"].to_numpy(np.float64), known["cv2_cfg"], known["comb_offsets"]
        )
        sc["rk_v"] = rk_v
        sc["sp_neural"] = sp_v
        smap = {
            (str(r.molecule_id), str(r.key)): {
                "sp_neural": float(r.sp_neural), "rk_v": float(r.rk_v), "ranker_z": float(r.rk_v),
                "cos_A_ema": float(r.cos_A_ema), "cos_B_ema": float(r.cos_B_ema),
                "cos_sim67": float(r.cos_sim67), "cos_final30B": float(r.cos_final30B),
                "glacier_v2": float(r.glacier_v2), "flare_v1": float(r.flare_v1),
                "flare_v2": float(r.flare_v2), "iceberg_bf": float(r.iceberg_bf),
            }
            for r in sc.itertuples(index=False)
        }

        # Load e180-filtered live Reach pools for Condition A & B (noref & twins)
        live_pools: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
        for mode_t in ("noref", "twins"):
            ldf = pq.read_table(cache_dir / "pools" / f"{ds}_{mode_t}_live.parquet").to_pandas()
            for cond_t in ("A", "B"):
                sub_l = ldf[ldf["condition"] == cond_t]
                by_m: dict[str, list[dict[str, Any]]] = {}
                for mid, g in sub_l.groupby("molecule_id", sort=False):
                    recs = [
                        r for r in g.to_dict(orient="records")
                        if str(r.get("best_parent_key") or "") not in e180
                    ]
                    by_m[str(mid)] = recs
                live_pools[(mode_t, cond_t)] = by_m

        # Raw Stage-1 pre-shortlist check on non-shortlisted Condition-B molecules
        spectra_path = er / "spectra" / "spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spectra_path, mols_k)
        hidden, _ = read_hide(er / "hide_noref.parquet", mols_k, ref)
        del_map = {m: set(truth.get(m, set())) for m in mols_k}
        non_sl_mols = [m for m in mids_dev04 if not ({str(g["key"]) for g in live_pools[("noref", "B")].get(m, [])} & del_map.get(m, set()))]
        raw_hits: set[str] = set()
        if non_sl_mols:
            rk_nr_hist = pq.read_table(hist_dirs[(ds, "noref")] / "ranked.parquet").to_pandas()
            by_nr_hist = {str(m): g.sort_values("rank", kind="mergesort").reset_index(drop=True) for m, g in rk_nr_hist.groupby("molecule_id", sort=False)}
            seeds_B = {}
            for mid in non_sl_mols:
                df_b = LR._remove_answers_from_base(by_nr_hist.get(mid, pd.DataFrame()), del_map[mid])
                seeds_B[mid] = [] if df_b.empty else [
                    {"smiles": str(r["smiles"]), "formula_key": int(r["formula_key"]), "rank": i, "score": float(r["score"]), "key": str(r["key"])}
                    for i, (_, r) in enumerate(df_b.head(5).iterrows(), start=1)
                ]
            cfg = DRW.WideStage1Config(vnp1_cap=10, vnp2_cap=6, regio_cap=10, use_flare_v2=True)
            sub_tf = {m: known["top_formulas"].get(m, []) for m in non_sl_mols}
            p1, _ = VNG.find_grounded_parents(non_sl_mols, sub_tf, flat_spec, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=del_map, max_parents_per_mol=cfg.max_vnp1_parents, min_modcos=cfg.min_gen_vnp1_modcos)
            v1_raw, _ = VNG.generate_grounded_virtual_candidates(p1, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=cfg.max_raw_vnp1_per_mol, processes=5)
            p2, _ = DRW.find_grounded_2step_parents(non_sl_mols, sub_tf, flat_spec, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=del_map, max_parents_per_mol=cfg.max_vnp2_parents, min_modcos=cfg.min_gen_vnp2_modcos)
            v2_raw, _ = DRW.generate_raw_2step_candidates(p2, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=cfg.max_raw_vnp2_per_mol, processes=5)
            vr_raw, _ = DRW.generate_raw_regio_swap_candidates(seeds_B, idx, deleted_keys_by_mol=del_map, max_candidates_per_mol=cfg.max_raw_regio_per_mol, paired_cap_per_seed=cfg.paired_cap_per_seed, include_paired=cfg.include_paired, processes=5)
            pm, _ = MEG.find_mmp_grounded_parents(non_sl_mols, sub_tf, flat_spec, ref, pidx, lib, hidden=hidden, excluded_parent_keys_by_mol=del_map, max_parents_per_mol=12, min_modcos=0.50)
            vm_p, _ = MEG.generate_mmp_parent_edits(pm, idx, lib, deleted_keys_by_mol=del_map, max_candidates_per_mol=64, max_products_per_parent=8)
            vm_s, _ = MEG.generate_mmp_seed_edits(seeds_B, idx, lib, deleted_keys_by_mol=del_map, max_candidates_per_mol=64, max_products_per_seed=12)
            for mid in non_sl_mols:
                tset = del_map[mid]
                raw_smis = set()
                hit = False
                for src_d in (v1_raw, v2_raw, vr_raw, vm_p, vm_s):
                    for r in src_d.get(mid, ()):
                        if str(r.get("key", "")) in tset:
                            hit = True
                            break
                        s = str(r.get("smiles", "")).strip()
                        if s:
                            raw_smis.add(s)
                    if hit:
                        break
                if not hit:
                    for s in raw_smis:
                        ck = structures.competition_key(s)
                        if ck and ck in tset:
                            hit = True
                            break
                if hit:
                    raw_hits.add(mid)

        ds_bundle[ds] = {
            "mids_dev04": mids_dev04,
            "tfks_map": tfks_map,
            "fti_f_by_m": fti_f_by_m,
            "fti_c_by_m": fti_c_by_m,
            "bc_by_m": bc_by_m,
            "known": known,
            "top2_map": top2_map,
            "known_ch_map": known_ch_map,
            "smap": smap,
            "live_pools": live_pools,
            "raw_hits": raw_hits,
            "flat_spec": flat_spec,
        }

    profiles_out: dict[str, Any] = {}
    for pname in PROFILE_NAMES:
        _log(f"Evaluating profile: {pname}")
        pspec = BAC.profile_spec_from_json(pname)
        policy = pspec.build_admission_policy()
        use_w13c1 = "w13c1" in pname
        w_sh = float(pspec.deep_reach_shift_blend_weight)

        cond_a: dict[str, Any] = {}
        cond_b: dict[str, Any] = {}
        p59v2_stats: dict[str, Any] = {}

        for ds in TARGET_DATASETS:
            b = ds_bundle[ds]
            mids_dev04 = b["mids_dev04"]
            tfks_map = b["tfks_map"]
            fti_f_by_m = b["fti_f_by_m"]
            fti_c_by_m = b["fti_c_by_m"]
            bc_by_m = b["bc_by_m"]
            known_ch_map = b["known_ch_map"]
            smap = b["smap"]
            live_pools = b["live_pools"]
            raw_hits = b["raw_hits"]

            by_nolib = _build_ranked_rows_for_dataset(ds, mols_sub, base_sub, channels_sub, w13_aligned, mode="nolib", use_w13c1=use_w13c1)
            by_mode_map = {
                "noref": _build_ranked_rows_for_dataset(ds, mols_sub, base_sub, channels_sub, w13_aligned, mode="noref", use_w13c1=use_w13c1),
                "twins": _build_ranked_rows_for_dataset(ds, mols_sub, base_sub, channels_sub, w13_aligned, mode="twins", use_w13c1=use_w13c1),
            }

            def _admit_for_mol(mid: str, known_rows: list[dict[str, Any]], raw_novs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
                fk_to_f: dict[int, tuple[float, int]] = {}
                for kr in known_rows[:CUT]:
                    fki = int(kr["formula_key"])
                    if fki not in fk_to_f:
                        fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                def_f = fk_to_f[int(known_rows[0]["formula_key"])] if known_rows else (0.0, 1)
                novs = []
                for g in raw_novs:
                    sc_row = smap.get((mid, str(g["key"])))
                    if sc_row is None or not math.isfinite(sc_row["sp_neural"]):
                        continue
                    f_val, f_rnk = fk_to_f.get(int(g["formula_key"]), def_f)
                    gc = dict(g)
                    gc.update(sc_row)
                    gc["formula"] = f_val
                    gc["formula_rank"] = f_rnk
                    gc["sp_plus_f"] = sc_row["sp_neural"] + f_val
                    novs.append(gc)
                if not novs:
                    return known_rows[:CUT], []
                ksp = [LIR.known_pure_sp_plus_f(r) for r in known_rows[:CUT]]
                fin_all = [x for x in ksp if math.isfinite(x)]
                fin_top5 = [x for x in ksp[:5] if math.isfinite(x)]
                arr = np.asarray([known_ch_map.get((mid, str(r["key"])), (np.nan, np.nan, np.nan, np.nan)) for r in known_rows[:CUT]], dtype=np.float64).reshape(-1, 4)
                kctx = {
                    "max_known_sp": max(fin_all) if fin_all else 0.0,
                    "top5_known_sp": max(fin_top5) if fin_top5 else (max(fin_all) if fin_all else 0.0),
                    "med_known_sp": float(np.median(fin_all)) if fin_all else 0.0,
                    "top1_known_sp": fin_all[0] if fin_all else 0.0,
                    "max_known_rk_v": float(np.nanmax(arr[:, 0])) if np.any(np.isfinite(arr[:, 0])) else 0.0,
                    "max_known_glacier_v2": float(np.nanmax(arr[:, 1])) if np.any(np.isfinite(arr[:, 1])) else 0.0,
                    "max_known_flare_v1": float(np.nanmax(arr[:, 2])) if np.any(np.isfinite(arr[:, 2])) else 0.0,
                    "max_known_flare_v2": float(np.nanmax(arr[:, 3])) if np.any(np.isfinite(arr[:, 3])) else 0.0,
                    **LIR.known_rank_context(fin_all),
                }
                X1 = LIR.extract_pool_features(novs, kctx, schema=spec_v1.feature_schema)
                probs = spec_v1.predict_proba(X1)
                if w_sh > 0.0:
                    Xsh = LIR.extract_pool_features(novs, kctx, schema=spec_sh.feature_schema)
                    probs = (1.0 - w_sh) * probs + w_sh * spec_sh.predict_proba(Xsh)
                adm = LIR.admit_specialist_candidates(known_rows[:CUT], novs, probs, policy, top_k=CUT)
                return adm, novs

            # Condition A (noref & twins, full end-to-end with Track 2 live Condition A)
            cond_a[ds] = {}
            for mode in ("noref", "twins"):
                rows_a: list[dict[str, Any]] = []
                for mid in mids_dev04:
                    tkeys = set(truth.get(mid, set()))
                    tfks = set(tfks_map.get(mid, set()))
                    kr_m = by_mode_map[mode].get(mid, [])
                    kr_n = by_nolib.get(mid, [])
                    adm_m, _ = _admit_for_mol(mid, kr_m, live_pools[(mode, "A")].get(mid, []))
                    adm_n, _ = _admit_for_mol(mid, kr_n, live_pools[(mode, "A")].get(mid, []))

                    # Full rank in candidate list (even if > 25) to separate in_shortlist_not_in_25
                    r_m_25 = _best_rank_rows(adm_m, tkeys)
                    r_m_full = r_m_25
                    if not math.isfinite(r_m_full):
                        for ri, kr in enumerate(kr_m, start=1):
                            if str(kr["key"]) in tkeys:
                                r_m_full = float(max(CUT + 1, ri))
                                break
                    r_n_25 = _best_rank_rows(adm_n, tkeys)
                    r_n_full = r_n_25
                    if not math.isfinite(r_n_full):
                        for ri, kr in enumerate(kr_n, start=1):
                            if str(kr["key"]) in tkeys:
                                r_n_full = float(max(CUT + 1, ri))
                                break

                    has_f = bool(tfks & fti_f_by_m.get(mid, set()))
                    in_c = bool(tkeys & fti_c_by_m.get(mid, set()))
                    bc_m = bc_by_m.get(mid, pd.DataFrame())
                    in_sl = bool(bc_m.loc[bc_m["is_answer"].astype(bool), "in_shortlist"].any()) if (not bc_m.empty and bc_m["is_answer"].any()) else False

                    if r_m_full == 1.0:
                        bkt = "place_1"
                    elif r_m_full > r_n_full:
                        bkt = "wrong_library_promotion"
                    elif not has_f:
                        bkt = "wrong_formula"
                    elif not in_c:
                        bkt = "not_generated"
                    elif not in_sl or not math.isfinite(r_m_full):
                        bkt = "generated_cut_before_shortlist"
                    elif r_m_full > CUT:
                        bkt = "in_shortlist_not_in_25"
                    elif 4.0 <= r_m_full <= 25.0:
                        bkt = "places_4_to_25"
                    else:
                        bkt = "places_2_to_3"

                    rr_c = _rr(r_m_full)
                    rr_fix = rr_c if bkt == "place_1" else (_rr(r_n_full) if bkt == "wrong_library_promotion" else 1.0)
                    rows_a.append({
                        "molecule_id": mid,
                        "bucket": bkt,
                        "rank": None if not math.isfinite(r_m_full) else int(r_m_full),
                        "rank_nolib": None if not math.isfinite(r_n_full) else int(r_n_full),
                        "rr": rr_c,
                        "rr_if_stage_no_error": rr_fix,
                        "rr_ceiling_place1": rr_c if bkt == "place_1" else 1.0,
                    })
                cond_a[ds][mode] = _summarize_bucket_rows(rows_a, len(mids_dev04))

            # Condition B (Leave-Answer-Out on noref)
            rows_b: list[dict[str, Any]] = []
            sl_ans_rrs: list[float] = []
            per_mol_cache = []
            fb_mids: list[str] = []
            live_keys_B: dict[str, set[str]] = {}

            for mid in mids_dev04:
                tkeys = set(truth.get(mid, set()))
                kr_b = [r for r in by_mode_map["noref"].get(mid, []) if str(r["key"]) not in tkeys]
                kr_b_nl = [r for r in by_nolib.get(mid, []) if str(r["key"]) not in tkeys]
                adm_b, novB = _admit_for_mol(mid, kr_b, live_pools[("noref", "B")].get(mid, []))
                adm_b_nl, _ = _admit_for_mol(mid, kr_b_nl, live_pools[("noref", "B")].get(mid, []))

                prom_B = any(bool(r.get("promoted", False)) for r in adm_b)
                n_adm_B = sum(1 for r in adm_b if bool(r.get("is_generated", False)))
                live_keys_B[mid] = {str(g["key"]) for g in novB}
                if (not prom_B) and (n_adm_B < 2):
                    fb_mids.append(mid)

                r_b = _best_rank_rows(adm_b, tkeys)
                r_b_nl = _best_rank_rows(adm_b_nl, tkeys)
                in_sl_b = any(str(g["key"]) in tkeys for g in novB)
                if in_sl_b:
                    sl_ans_rrs.append(_rr(r_b))
                per_mol_cache.append((mid, tkeys, kr_b, novB, r_b, r_b_nl, in_sl_b))

            # #59v2 isolated fallback Stage-1 check (hybrid_60_mp >= 0.45, max_parents=20, k=20)
            p59_disjoint_hits = 0
            if fb_mids:
                top_f_fb = {m: [int(t[0] if isinstance(t, (list, tuple)) else t) for t in b["known"]["top_formulas"].get(m, [])[:2]] for m in fb_mids}
                excl_fb = {m: set(truth.get(m, set())) for m in fb_mids}
                p59_parents, _ = PPI.find_predicted_grounded_parents(
                    fb_mids, top_f_fb, b["flat_spec"], pidx_coco,
                    excluded_parent_keys_by_mol=excl_fb,
                    max_parents_per_mol=20, min_modcos=0.45, min_matched_peaks=4,
                    metric="hybrid_60_mp",
                )
                p59_cands, _ = PPI.generate_predicted_parent_candidates(
                    p59_parents, idx=None, existing_live_keys_by_mol=live_keys_B,
                    max_virtual_per_mol=20, max_products_per_parent=12,
                )
                for m in fb_mids:
                    if any(str(c["key"]) in truth.get(m, set()) for c in p59_cands.get(m, [])):
                        p59_disjoint_hits += 1
            p59v2_stats[ds] = {"n_fb_lt2_mols": len(fb_mids), "p59v2_stage1_disjoint_hits_B": p59_disjoint_hits}

            cond_rr_sl = float(np.mean(sl_ans_rrs)) if sl_ans_rrs else 0.25
            for mid, tkeys, kr_b, novB, r_b, r_b_nl, in_sl_b in per_mol_cache:
                has_top2_f = bool(tfks_map.get(mid, set()) & b["top2_map"].get(mid, set()))
                in_raw_b = in_sl_b or (mid in raw_hits)
                if r_b == 1.0:
                    bkt = "place_1"
                elif r_b > r_b_nl:
                    bkt = "wrong_library_promotion"
                elif math.isfinite(r_b) and 2.0 <= r_b <= 3.0:
                    bkt = "places_2_to_3"
                elif math.isfinite(r_b) and 4.0 <= r_b <= 25.0:
                    bkt = "places_4_to_25"
                elif in_sl_b:
                    bkt = "in_shortlist_not_in_25"
                elif not has_top2_f:
                    bkt = "wrong_formula"
                elif in_raw_b:
                    bkt = "generated_cut_before_shortlist"
                else:
                    bkt = "not_generated"

                rr_c = _rr(r_b)
                if bkt == "wrong_library_promotion":
                    rr_fix = _rr(r_b_nl)
                elif bkt in ("places_2_to_3", "places_4_to_25"):
                    rr_fix = 0.5
                elif bkt == "in_shortlist_not_in_25":
                    rr_fix = 1.0 / 3.0
                elif bkt in ("generated_cut_before_shortlist", "not_generated", "wrong_formula"):
                    rr_fix = cond_rr_sl
                else:
                    rr_fix = rr_c

                rows_b.append({
                    "molecule_id": mid,
                    "bucket": bkt,
                    "rank": None if not math.isfinite(r_b) else int(r_b),
                    "rank_nolib": None if not math.isfinite(r_b_nl) else int(r_b_nl),
                    "rr": rr_c,
                    "rr_if_stage_no_error": rr_fix,
                    "rr_ceiling_place1": rr_c if bkt == "place_1" else 1.0,
                })

            summ_b = _summarize_bucket_rows(rows_b, len(mids_dev04))
            summ_b["conditional_mrr25_given_shortlisted"] = round(cond_rr_sl, 4)
            cond_b[ds] = summ_b

        cond_a["combined_185_noref"] = _summarize_bucket_rows(
            cond_a["enveda_natural_products"]["noref"]["per_molecule"] + cond_a["timsbench_plant_standards"]["noref"]["per_molecule"], 185
        )
        cond_b["combined_185_noref"] = _summarize_bucket_rows(
            cond_b["enveda_natural_products"]["per_molecule"] + cond_b["timsbench_plant_standards"]["per_molecule"], 185
        )
        for d in (
            cond_a["enveda_natural_products"]["noref"], cond_a["enveda_natural_products"]["twins"],
            cond_a["timsbench_plant_standards"]["noref"], cond_a["timsbench_plant_standards"]["twins"],
            cond_a["combined_185_noref"], cond_b["enveda_natural_products"],
            cond_b["timsbench_plant_standards"], cond_b["combined_185_noref"],
        ):
            d.pop("per_molecule", None)

        profiles_out[pname] = {
            "condition_A": cond_a,
            "condition_B_lao_noref": cond_b,
            "p59v2_isolated_fallback_stage1": p59v2_stats,
        }

        ev_a = cond_a["enveda_natural_products"]["noref"]
        tb_a = cond_a["timsbench_plant_standards"]["noref"]
        cb_a = cond_a["combined_185_noref"]
        ev_b = cond_b["enveda_natural_products"]
        cb_b = cond_b["combined_185_noref"]
        _log(
            f"  [{pname}] Cond-A noref MRR@25: enveda={ev_a['base_mrr25']:.4f} (p1={ev_a['buckets']['place_1']['count']}), "
            f"timsbench={tb_a['base_mrr25']:.4f} (p1={tb_a['buckets']['place_1']['count']}), "
            f"comb185={cb_a['base_mrr25']:.4f} | Cond-B LAO MRR@25: enveda={ev_b['base_mrr25']:.4f} (p1={ev_b['buckets']['place_1']['count']}), "
            f"comb185={cb_b['base_mrr25']:.4f}"
        )

    report = {
        "diagnostic": "m2_local_loss_updated_0492_stack",
        "scope": "folds 0 to 4 (enveda_0_4 n=168, timsbench n=17, combined n=185)",
        "casmi_files_read": 0,
        "profiles": profiles_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = C.RES_DIR / "m2_local_loss.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_json} ({report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
