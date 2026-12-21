"""W14 T13 — 0-CU `dev04` (Condition A `noref`/`twins` + Condition B LAO + Section 6.1 Joint Expected MRR) Evaluation.

Evaluates locked T13 arms (both conservative Place-2+ `H_top1 == 0.0` and Place-1-unlocked
`vouch_tier1_prob`) on `dev04_cube` (strictly `is_dev04 == True` & `fold != "external_check"`,
ZERO CASMI reads) directly against `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`:
  - Condition A (`noref` & `twins`): `enveda_0_4`, `timsbench`, `np_0_4`, `gnps_0_4`, `dev_0_4`, `dev_pubchem_only`
  - Condition B (LAO, `k*` deleted from DB): `enveda_0_4`, `timsbench`, `enveda_0_4 + timsbench`
  - Section 6.1 Joint Expected MRR on `enveda_0_4 + timsbench`:
      `0.635 * dMRR_CondA + 0.365 * dMRR_CondB` with paired bootstrap 95% CI!
"""
from __future__ import annotations

import argparse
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
from pipeline.isomer_rank import combiner as rank_combiner
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import INPUTS, OUT
from pipeline.subformula_ranker import scorer as SR_SCORER


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _paired_bootstrap(cand: np.ndarray, base: np.ndarray, *, n_boot: int = 2000, seed: int = 20261205) -> dict[str, Any]:
    diff = np.asarray(cand, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return {"n": 0, "cand": 0.0, "base": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "helped": 0, "harmed": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(n),
        "cand": round(float(np.mean(cand)), 6),
        "base": round(float(np.mean(base)), 6),
        "delta": round(float(np.mean(diff)), 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "helped": int((diff > 1e-12).sum()),
        "harmed": int((diff < -1e-12).sum()),
    }


def _is_parent_grounded(r: Mapping[str, Any]) -> bool:
    return bool(
        r.get("has_vnp1", False)
        or r.get("has_vnp2", False)
        or r.get("has_glyco_parent", False)
        or r.get("has_mmp_parent", False)
    )


def _load_vouch_map(cache_dir: Path, datasets: Sequence[str], mode: str) -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in datasets:
        for prefix in ("dev04_rest", "dev_2_3"):
            p = cache_dir / f"{prefix}_{ds}_{mode}.json"
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                for mid, rows in data.get("vouch_by_mol", {}).items():
                    out.setdefault((str(ds), str(mid)), rows)
    return out


def evaluate_dev04_arms(
    arms: Mapping[str, Mapping[str, Any]],
    *,
    cache_dir: Path,
    datasets: Sequence[str] = (
        "enveda_natural_products",
        "timsbench_plant_standards",
        "public_natural_products",
        "gnps_timstof_stress",
    ),
) -> dict[str, Any]:
    BAD.assert_no_casmi(datasets)
    t0 = time.time()
    spec = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    policy = spec.build_admission_policy()

    spec_v1, _, _ = LIR.load_production_specialist(BAC._resolve_profile_path(spec.deep_reach_specialist_dir))
    spec_sh, _, _ = LIR.load_production_specialist(BAC._resolve_profile_path(spec.deep_reach_shift_specialist_dir))
    w_sh = float(spec.deep_reach_shift_blend_weight)
    e180 = set(np.load(INPUTS / "isomer_rank/e180_only_keys.npy", allow_pickle=False).astype(str).tolist())

    _, cube_mols_raw, cube_base, cube_chans = DC.load_cube()
    cube_mols = cube_mols_raw.copy()
    if "is_dev04" in cube_mols.columns:
        cube_mols = cube_mols[cube_mols["is_dev04"].astype(bool)].copy()
    if "fold" in cube_mols.columns:
        cube_mols = cube_mols[cube_mols["fold"].astype(str) != "external_check"].copy()
    cube_mols = cube_mols[cube_mols["dataset"].isin(set(datasets))].reset_index(drop=True)

    # Load W13-C1 scores
    w13_df = pd.read_parquet(BAC.W13C1_SCORES_PATH)
    w13_lookup: dict[tuple[str, str, str], tuple[float, float]] = {}
    for r in w13_df.itertuples(index=False):
        w13_lookup[(str(r.dataset), str(r.molecule_id), str(r.key))] = (float(r.h2), float(r.h1_bce))

    w_ship = rank_combiner.resolve(BAD.DEFAULT_WEIGHT_SET)
    a_w = float(w_ship["a"])

    # Load candidate annotation flags
    all_keys = cube_base[cube_base["dataset"].isin(set(datasets))]["key"].astype(str).unique().tolist()
    flags_df = BAD.load_or_build_candidate_index_flags(sorted(all_keys), cache_dir=OUT / "boardsim_ctx_cache")
    flags_by_key = flags_df.set_index("key").to_dict(orient="index") if not flags_df.empty else {}

    vouch_noref = _load_vouch_map(cache_dir, datasets, "noref")
    vouch_twins = _load_vouch_map(cache_dir, datasets, "twins")

    # Load real Reach novel caches (Cond A & Cond B) using the exact BoardSimContext._load_reach_pools logic
    reach_novels: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    pools_dir = BAC.REACH_CACHE_DIR / "pools"
    kn_by_ds: dict[str, dict[str, Any]] = {}
    for ds in datasets:
        kn = VNS.compute_wave_d_s4_known_for_dataset(ds, cube_mols_raw, cube_base, cube_chans, tier="dev04")
        kn_by_ds[ds] = kn
        s2_path = BAC.REACH_CACHE_DIR / f"{ds}_stage2_scores.parquet"
        if not s2_path.is_file():
            continue
        ds_mids = set(cube_mols[cube_mols["dataset"] == ds]["molecule_id"].astype(str).tolist())
        mol_to_idx = {str(m): i for i, m in enumerate(kn["mols"])}
        s2_df = pq.read_table(s2_path).to_pandas()
        s2_df = s2_df[s2_df["molecule_id"].astype(str).isin(ds_mids)].reset_index(drop=True)
        if s2_df.empty:
            continue
        vmol = s2_df["molecule_id"].astype(str).map(mol_to_idx).to_numpy(dtype=np.int64)
        valid_m = vmol >= 0
        if not valid_m.all():
            s2_df = s2_df.loc[valid_m].reset_index(drop=True)
            vmol = vmol[valid_m]
        rk_v = VNS._map_virtual_ranker_zscore(
            [
                s2_df["cos_A_ema"].to_numpy(np.float64),
                s2_df["cos_B_ema"].to_numpy(np.float64),
                s2_df["cos_sim67"].to_numpy(np.float64),
                s2_df["cos_final30B"].to_numpy(np.float64),
            ],
            vmol,
            kn["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vmol,
            rk_v,
            s2_df["glacier_v2"].to_numpy(np.float64),
            s2_df["flare_v1"].to_numpy(np.float64),
            s2_df["flare_v2"].to_numpy(np.float64),
            s2_df["iceberg_bf"].to_numpy(np.float64),
            kn["cv2_cfg"],
            kn["comb_offsets"],
        )
        smap: dict[tuple[str, str], dict[str, float]] = {}
        for i_s, (m_s, k_s) in enumerate(zip(s2_df["molecule_id"].astype(str), s2_df["key"].astype(str))):
            smap[(m_s, k_s)] = {
                "sp_neural": float(sp_v[i_s]),
                "ranker_z": float(rk_v[i_s]),
                "glacier_v2": float(s2_df["glacier_v2"].iat[i_s]),
                "flare_v1": float(s2_df["flare_v1"].iat[i_s]),
                "flare_v2": float(s2_df["flare_v2"].iat[i_s]),
                "iceberg_bf": float(s2_df["iceberg_bf"].iat[i_s]),
            }
        for mode_tag in ("noref", "twins"):
            p_live = pools_dir / f"{ds}_{mode_tag}_live.parquet"
            if not p_live.is_file():
                continue
            ldf = pq.read_table(p_live).to_pandas()
            ldf = ldf[ldf["molecule_id"].astype(str).isin(ds_mids)].reset_index(drop=True)
            for (mid_l, cond_l), grp_l in ldf.groupby(["molecule_id", "condition"], sort=False):
                recs: list[dict[str, Any]] = []
                for r_l in grp_l.to_dict(orient="records"):
                    sc = smap.get((str(mid_l), str(r_l["key"])))
                    if sc is None or not math.isfinite(sc["sp_neural"]):
                        continue
                    rc = dict(r_l)
                    rc.update(sc)
                    recs.append(rc)
                reach_novels[(ds, f"{mode_tag}_{cond_l}", str(mid_l))] = recs

    # Evaluate CondA noref, CondA twins, and CondB noref (LAO) across all datasets
    results_by_arm: dict[str, dict[str, dict[str, Any]]] = {an: {} for an in arms}
    per_mol_records: dict[str, list[dict[str, Any]]] = {
        "condA_noref": [],
        "condA_twins": [],
        "condB_noref": [],
    }

    for ds in datasets:
        _log(f"[{ds}] Preparing dev04 known scores & W13-C1...")
        kn = kn_by_ds[ds]
        ds_idx = np.flatnonzero(cube_base["dataset"].astype(str).to_numpy() == ds)
        sub = cube_base.iloc[ds_idx].reset_index(drop=True)
        rk_arr = cube_chans["ranker_ens4"]["cos_ens4_zscore_mean"].to_numpy(dtype=np.float64)[ds_idx]
        gl_arr = cube_chans["glacier_v2"]["g2_hybrid"].to_numpy(dtype=np.float64)[ds_idx]
        f1_arr = cube_chans["flare_v1_v2"]["flare_v1_score_legacy"].to_numpy(dtype=np.float64)[ds_idx]
        f2_arr = cube_chans["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(dtype=np.float64)[ds_idx]
        ic_arr = cube_chans["iceberg_backfill"]["iceberg_hybrid"].to_numpy(dtype=np.float64)[ds_idx]
        lib_nr_t1a = cube_chans["lib_t1a"]["lib_noref_t1a"].to_numpy(dtype=np.float64)[ds_idx]
        lib_tw_t1a = cube_chans["lib_t1a"]["lib_twins_t1a"].to_numpy(dtype=np.float64)[ds_idx]
        fllr = np.nan_to_num(sub["formula_llr_fix3"].to_numpy(dtype=np.float64), nan=0.0)
        prior_arr = np.nan_to_num(sub["prior"].to_numpy(dtype=np.float64), nan=0.0)

        df_ds = pd.DataFrame({
            "molecule_id": sub["molecule_id"].astype(str).to_numpy(),
            "key": sub["key"].astype(str).to_numpy(),
            "smiles": sub["smiles"].astype(str).to_numpy(),
            "formula_key": sub["formula_key"].to_numpy(dtype=np.uint64),
            "formula_rank": kn["formula_rank"],
            "formula": a_w * fllr,
            "prior": prior_arr,
            "in_shortlist": sub["in_shortlist"].to_numpy(dtype=bool),
            "is_answer": sub["is_answer"].to_numpy(dtype=bool),
            "sp_all": kn["sp_all"],
            "tot_base": kn["tot_base"],
            "cos_ens4": rk_arr,
            "glacier_v2": gl_arr,
            "flare_v1": f1_arr,
            "flare_v2": f2_arr,
            "iceberg_bf": ic_arr,
            "e180_mask": sub["e180_mask"].to_numpy(dtype=bool),
            "lib_noref_hg": sub["lib_noref_hg"].to_numpy(dtype=np.float64),
            "lib_twins_hg": sub["lib_twins_hg"].to_numpy(dtype=np.float64),
            "lib_noref_t1a": lib_nr_t1a,
            "lib_twins_t1a": lib_tw_t1a,
        })
        ds_mols_df = cube_mols[cube_mols["dataset"] == ds]
        valid_mids = set(ds_mols_df["molecule_id"].astype(str).tolist())
        mol_info_ds = ds_mols_df.set_index(ds_mols_df["molecule_id"].astype(str)).to_dict(orient="index")

        for mid, grp in df_ds.groupby("molecule_id", sort=False):
            mid_s = str(mid)
            if mid_s not in valid_mids:
                continue
            minfo = mol_info_ds[mid_s]
            is_light = bool(minfo.get("is_light_le348", False))
            is_pubchem = bool(minfo.get("pubchem_only", False))
            g_full = grp.reset_index(drop=True)
            tkeys = set(g_full.loc[g_full["is_answer"], "key"].astype(str).tolist())
            if not tkeys:
                continue

            # Apply W13-C1 variance-locked blend on shortlist (exact shipped baseline)
            sl_m = g_full["in_shortlist"].to_numpy(dtype=bool)
            sp_all = g_full["sp_all"].to_numpy(dtype=np.float64).copy()
            tot_base = g_full["tot_base"].to_numpy(dtype=np.float64).copy()
            if int(sl_m.sum()) >= 2:
                h2_sl = np.array([w13_lookup.get((ds, mid_s, k), (np.nan, np.nan))[0] for k in g_full.loc[sl_m, "key"]], dtype=np.float64)
                h1_sl = np.array([w13_lookup.get((ds, mid_s, k), (np.nan, np.nan))[1] for k in g_full.loc[sl_m, "key"]], dtype=np.float64)
                if np.isfinite(h2_sl).any() or np.isfinite(h1_sl).any():
                    z_h2 = SR_SCORER._zscore_1d(h2_sl)
                    z_h1 = SR_SCORER._zscore_1d(h1_sl)
                    sp_old = sp_all[sl_m].copy()
                    sp_new, _ = SR_SCORER.apply_variance_locked_blend(
                        sp_old, z_h2, z_h1, np.zeros(int(sl_m.sum()), dtype=np.int64), 1,
                        weight=float(spec.subformula_ranker_weight), h1_frac=float(spec.subformula_ranker_h1_frac),
                    )
                    tot_base[sl_m] = tot_base[sl_m] + (sp_new - sp_old)
                    sp_all[sl_m] = sp_new
            g_full["sp_all"] = sp_all
            g_full["tot_base"] = tot_base
            g_full["sp_plus_f"] = sp_all + g_full["formula"].to_numpy(dtype=np.float64)

            for eval_tag, mode_tag, is_lao in (
                ("condA_noref", "noref", False),
                ("condA_twins", "twins", False),
                ("condB_noref", "noref", True),
            ):
                df_m = g_full[~g_full["key"].isin(tkeys)].reset_index(drop=True) if is_lao else g_full
                if df_m.empty:
                    continue
                is_tw = mode_tag == "twins"
                lib_m, cut_m = BAC._library_scores_and_cutoff(df_m, spec, is_twins=is_tw, is_light_le348=is_light)
                tot_m = df_m["tot_base"].to_numpy(dtype=np.float64)
                frank_m = df_m["formula_rank"].to_numpy(dtype=np.int32)
                perm, prom = rank_score.order(np.zeros(len(df_m), dtype=np.int64), np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
                is_promoted = bool(prom.any())
                top_perm = perm[: BAC.CUT]

                keys_m = df_m["key"].astype(str).to_numpy()
                sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
                f_m = df_m["formula"].to_numpy(dtype=np.float64)
                fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
                prior_m = df_m["prior"].to_numpy(dtype=np.float64)
                known_rows = []
                fk_to_f: dict[int, tuple[float, int]] = {}
                for rnk, idx in enumerate(top_perm, start=1):
                    ii = int(idx)
                    fki = int(fk_m[ii])
                    if fki not in fk_to_f:
                        fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
                    known_rows.append({
                        "molecule_id": mid_s, "key": str(keys_m[ii]), "rank": rnk,
                        "score": float(tot_m[ii]), "sp_plus_f": float(sp_f_m[ii]),
                        "prior": float(prior_m[ii]), "formula_key": fki,
                        "formula_rank": int(frank_m[ii]), "promoted": bool(prom[ii]),
                        "is_generated": False, "source": "index",
                    })
                default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)
                k_sp_vals = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
                k_f2_vals = [float(df_m["flare_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["flare_v2"].iat[int(idx)]))]
                k_g2_vals = [float(df_m["glacier_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["glacier_v2"].iat[int(idx)]))]
                known_ctx = {
                    "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
                    "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
                    "max_known_flare_v2": max(k_f2_vals) if k_f2_vals else 0.0,
                    "max_known_glacier_v2": max(k_g2_vals) if k_g2_vals else 0.0,
                    **LIR.known_rank_context(k_sp_vals),
                }

                cond_tag = "B" if is_lao else "A"
                parent_excl = set(e180) | (set(tkeys) if is_lao else set())
                raw_novs = reach_novels.get((ds, f"{mode_tag}_{cond_tag}", mid_s), ())
                filt_novs = BAD.filter_generated_by_parent_exclusion(raw_novs, parent_excl) if raw_novs else []
                novels = []
                for g in filt_novs:
                    fv, fr = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                    novels.append({**g, "formula": fv, "formula_rank": fr, "sp_plus_f": float(g["sp_neural"]) + fv})
                if novels:
                    X1 = LIR.extract_pool_features(novels, known_ctx, schema=spec_v1.feature_schema)
                    pr = spec_v1.predict_proba(X1)
                    Xsh = LIR.extract_pool_features(novels, known_ctx, schema=spec_sh.feature_schema)
                    pr = (1.0 - w_sh) * pr + w_sh * spec_sh.predict_proba(Xsh)
                    base_merged = LIR.admit_specialist_candidates(known_rows, novels, pr, policy, top_k=BAC.CUT)
                else:
                    base_merged = list(known_rows)

                b_keys = [str(r["key"]) for r in base_merged]
                mrr_b = BAC._mrr_at_k(b_keys, tkeys, k=BAC.CUT)

                # Build vouched rows
                v_map = vouch_twins if is_tw else vouch_noref
                vouched_rows: list[dict[str, Any]] = []
                vouched_probs = np.zeros(0, dtype=np.float64)
                if not is_promoted:
                    raw_v = v_map.get((ds, mid_s), ())
                    if raw_v:
                        filt_v = BAD.filter_generated_by_parent_exclusion(raw_v, parent_excl)
                        protected_top = {str(keys_m[int(idx)]) for idx in perm[:3]}
                        sl_df = df_m["in_shortlist"].to_numpy(dtype=bool)
                        key_to_row = {}
                        for rnk_pos, idx in enumerate(perm, start=1):
                            ii = int(idx)
                            if not sl_df[ii] or rnk_pos < 4:
                                continue
                            ks = str(keys_m[ii])
                            if ks in protected_top:
                                continue
                            if BAC._is_key_annotated(ks, flags_by_key, masked_keys=None):
                                continue
                            key_to_row[ks] = ii
                        for vr in filt_v:
                            vk = str(vr["key"])
                            ii = key_to_row.get(vk)
                            if ii is None:
                                continue
                            sp_n = float(df_m["sp_all"].iat[ii])
                            if not math.isfinite(sp_n):
                                continue
                            fv = float(f_m[ii])
                            vouched_rows.append({
                                **vr,
                                "molecule_id": mid_s, "key": vk,
                                "smiles": str(df_m["smiles"].iat[ii]),
                                "formula_key": int(fk_m[ii]), "formula_rank": int(frank_m[ii]),
                                "formula": fv, "sp_neural": sp_n, "sp_plus_f": sp_n + fv,
                                "glacier_v2": float(df_m["glacier_v2"].iat[ii]),
                                "rk_v": float(df_m["cos_ens4"].iat[ii]),
                                "flare_v1": float(df_m["flare_v1"].iat[ii]),
                                "flare_v2": float(df_m["flare_v2"].iat[ii]),
                                "iceberg_bf": float(df_m["iceberg_bf"].iat[ii]),
                                "is_vouched_db": True,
                            })
                        if vouched_rows:
                            Xv1 = LIR.extract_pool_features(vouched_rows, known_ctx, schema=spec_v1.feature_schema)
                            vp = spec_v1.predict_proba(Xv1)
                            Xvsh = LIR.extract_pool_features(vouched_rows, known_ctx, schema=spec_sh.feature_schema)
                            vp = (1.0 - w_sh) * vp + w_sh * spec_sh.predict_proba(Xvsh)
                            vouched_probs = vp

                rec_out: dict[str, Any] = {
                    "dataset": ds, "molecule_id": mid_s, "pubchem_only": is_pubchem,
                    "base_mrr": float(mrr_b),
                    "base_top1_hit": bool(b_keys and b_keys[0] in tkeys),
                }
                for arm_name, cfg in arms.items():
                    if not vouched_rows:
                        rec_out[f"mrr_{arm_name}"] = float(mrr_b)
                        rec_out[f"top1_harm_{arm_name}"] = False
                        continue
                    vr_a, vp_a = vouched_rows, vouched_probs
                    if bool(cfg.get("parent_grounded_only", False)):
                        ki = [j for j, r in enumerate(vr_a) if _is_parent_grounded(r)]
                        if not ki:
                            rec_out[f"mrr_{arm_name}"] = float(mrr_b)
                            rec_out[f"top1_harm_{arm_name}"] = False
                            continue
                        vr_a = [vr_a[j] for j in ki]
                        vp_a = vp_a[ki]
                    out_a = DRS.admit_vouched_db_candidates(
                        base_merged, vr_a, vp_a,
                        vouch_prob_threshold=float(cfg["vouch_prob_threshold"]),
                        vouch_min_place=int(cfg["vouch_min_place"]),
                        vouch_slot_margin=float(cfg["vouch_slot_margin"]),
                        vouch_kmax=int(cfg["vouch_kmax"]),
                        vouch_tier2_prob=cfg.get("vouch_tier2_prob"),
                        vouch_tier3_prob=cfg.get("vouch_tier3_prob"),
                        vouch_tier2_margin=float(cfg.get("vouch_tier2_margin", 1.5)),
                        vouch_tier1_prob=cfg.get("vouch_tier1_prob"),
                        vouch_tier1_margin=float(cfg.get("vouch_tier1_margin", 1.5)),
                        vouch_tier1_require_parent=bool(cfg.get("vouch_tier1_require_parent", True)),
                        vouch_regio_slot_margin=cfg.get("vouch_regio_slot_margin", 2.5),
                        top_k=BAC.CUT,
                    )
                    fk_a = [str(r["key"]) for r in out_a]
                    assert len(set(fk_a)) == len(fk_a), f"Dup keys on {ds}:{mid_s}"
                    rec_out[f"mrr_{arm_name}"] = float(BAC._mrr_at_k(fk_a, tkeys, k=BAC.CUT))
                    rec_out[f"top1_harm_{arm_name}"] = bool(rec_out["base_top1_hit"] and (not fk_a or fk_a[0] not in tkeys))
                per_mol_records[eval_tag].append(rec_out)

    # Aggregate slices and Section 6.1 joint expected MRR on enveda_0_4 + timsbench
    summary: dict[str, Any] = {"baseline_profile": spec.name, "arms": {}}
    for arm_name, cfg in arms.items():
        arm_res: dict[str, Any] = {"config": dict(cfg)}
        for eval_tag in ("condA_noref", "condA_twins", "condB_noref"):
            df_e = pd.DataFrame(per_mol_records[eval_tag])
            slices = {
                "enveda_0_4": df_e["dataset"] == "enveda_natural_products",
                "timsbench": df_e["dataset"] == "timsbench_plant_standards",
                "enveda_plus_timsbench": df_e["dataset"].isin({"enveda_natural_products", "timsbench_plant_standards"}),
                "np_0_4": df_e["dataset"] == "public_natural_products",
                "gnps_0_4": df_e["dataset"] == "gnps_timstof_stress",
                "dev_0_4": np.ones(len(df_e), dtype=bool),
                "dev_pubchem_only": df_e["pubchem_only"].astype(bool),
            }
            tag_res: dict[str, Any] = {}
            for sname, mask in slices.items():
                sub_e = df_e[mask]
                if sub_e.empty:
                    continue
                pb = _paired_bootstrap(sub_e[f"mrr_{arm_name}"].to_numpy(), sub_e["base_mrr"].to_numpy())
                pb["n_top1_harms"] = int(sub_e[f"top1_harm_{arm_name}"].sum())
                pb["H_top1"] = round(float(pb["n_top1_harms"]) / max(1, len(sub_e)), 6)
                tag_res[sname] = pb
            arm_res[eval_tag] = tag_res

        # Section 6.1 Joint Expected MRR on enveda_0_4 + timsbench: 0.635 * dMRR_CondA + 0.365 * dMRR_CondB
        df_a = pd.DataFrame(per_mol_records["condA_noref"])
        df_b = pd.DataFrame(per_mol_records["condB_noref"])
        df_a_et = df_a[df_a["dataset"].isin({"enveda_natural_products", "timsbench_plant_standards"})].set_index(["dataset", "molecule_id"])
        df_b_et = df_b[df_b["dataset"].isin({"enveda_natural_products", "timsbench_plant_standards"})].set_index(["dataset", "molecule_id"])
        common = df_a_et.index.intersection(df_b_et.index)
        d_a = df_a_et.loc[common, f"mrr_{arm_name}"].to_numpy() - df_a_et.loc[common, "base_mrr"].to_numpy()
        d_b = df_b_et.loc[common, f"mrr_{arm_name}"].to_numpy() - df_b_et.loc[common, "base_mrr"].to_numpy()
        d_joint = 0.635 * d_a + 0.365 * d_b
        arm_res["section_6_1_joint_enveda_timsbench"] = _paired_bootstrap(d_joint, np.zeros_like(d_joint))
        summary["arms"][arm_name] = arm_res

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms-json", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=OUT / "w14_t13_vouch_cache")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", default=[
        "enveda_natural_products",
        "timsbench_plant_standards",
        "public_natural_products",
        "gnps_timstof_stress",
    ])
    args = ap.parse_args()

    arms = json.loads(args.arms_json.read_text(encoding="utf-8"))
    report = evaluate_dev04_arms(arms, cache_dir=args.cache_dir, datasets=args.datasets)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote dev04 report to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
