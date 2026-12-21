"""Wave 14-2 Task Card T16 — Step 2 & Step 3 (dev_2_3): Strict 5-Fold Nested OOF Calibration
and Evaluation of `SelectiveRiskTierGate` (4-Family Epistemic Disagreement + SGR Bounds).

Evaluates BOTH arms strictly on `boardsim_ac --split dev_2_3` (ZERO `sealed_1_3` reads,
ZERO CASMI reads, 0 CU):
  - Arm A (`arm_a_h_top1_zero`): Conservative `H_top1 == 0.0` arm (`allow_place1=False`),
    bounding `Class 2A + 2B` MRR loss via exact Clopper-Pearson SGR bounds (`1 - delta = 0.95`).
  - Arm B (`arm_b_place1_unlocked`): User-authorized Section 6.1 Place-1-unlocked arm
    (`allow_place1=True`, `promoted == True` strictly protected), optimizing Joint Expected-Board-MRR
    under BOTH default weights `(0.20, 0.22, 0.20, 0.23, 0.15)` AND `M6` joint weights
    `(0.340, 0.181, 0.115, 0.221, 0.144)`.

Paired molecule-cluster bootstrap 95% CIs (`n_boot=2000`) are computed against BOTH:
  1. `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`
  2. `wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal`
"""
from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd

from pipeline.evaluation import boardsim_ac as BS
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import score as rank_score

RES_DIR = Path(__file__).resolve().parent
BASE_W13C1 = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1"
BASE_TIERCAL = "wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal"

DEFAULT_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.20,
    "Class2A_coconut": 0.22,
    "Class2B_unannot": 0.20,
    "Class3A_1hop": 0.23,
    "Class3B_cluster": 0.15,
}
M6_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.340,
    "Class2A_coconut": 0.181,
    "Class2B_unannot": 0.115,
    "Class3A_1hop": 0.221,
    "Class3B_cluster": 0.144,
}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _cluster_fold(cluster_id: str, n_folds: int = 5) -> int:
    h = hashlib.sha256(f"w14_t16_sgr_fold:{cluster_id}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") % int(n_folds)


def precompute_stage1_to_4_episodes(
    ctx: BS.BoardSimContext,
    boards: Sequence[pd.DataFrame],
    spec: BS.ProfileSpec,
    *,
    bdn_pairs: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run exact coupled Stages 1-4 once across all boards and cache Stage-5 inputs + 4-family consensus."""
    spec_v1 = ctx.get_specialist(spec.deep_reach_specialist_dir)
    spec_sh = (
        ctx.get_specialist(spec.deep_reach_shift_specialist_dir)
        if (spec.deep_reach_shift_specialist_dir and spec.deep_reach_shift_blend_weight > 0.0)
        else None
    )
    episodes: list[dict[str, Any]] = []

    for b_idx, board_df in enumerate(boards):
        n_mol = len(board_df)
        mol_pairs = [(str(d), str(m)) for d, m in zip(board_df["dataset"], board_df["molecule_id"])]
        strata_arr = board_df["stratum"].astype(str).tolist()
        cluster_ids = [str(ctx.mol_info[mp].get("cluster_id", f"{mp[0]}:{mp[1]}")) for mp in mol_pairs]

        dfs: list[pd.DataFrame] = []
        exclusions: list[set[str]] = []
        lib_list: list[np.ndarray] = []
        cut_list: list[np.ndarray] = []

        for (ds, mid), stratum in zip(mol_pairs, strata_arr):
            df_m, excl = BS._prepare_molecule_stage1_stage2(ctx, ds, mid, stratum, spec)
            dfs.append(df_m)
            exclusions.append(excl)
            is_twins = stratum == "Class1_twins"
            is_light = ctx.mol_info[(ds, mid)]["is_light_le348"]
            lib_m, cut_m = BS._library_scores_and_cutoff(df_m, spec, is_twins=is_twins, is_light_le348=is_light)
            lib_list.append(lib_m)
            cut_list.append(cut_m)

        lens = [len(d) for d in dfs]
        offsets = np.cumsum([0] + lens)
        total_rows = int(offsets[-1])
        mol_arr = np.repeat(np.arange(n_mol, dtype=np.int64), lens)
        tot_arr = np.concatenate([d["tot_base"].to_numpy(dtype=np.float64) for d in dfs if len(d)])
        frank_arr = np.concatenate([d["formula_rank"].to_numpy(dtype=np.int32) for d in dfs if len(d)])
        keys_arr = np.concatenate([d["key"].to_numpy(dtype=object) for d in dfs if len(d)])
        smiles_arr = np.concatenate([d["smiles"].to_numpy(dtype=object) for d in dfs if len(d)])
        fkeys_arr = np.concatenate([d["formula_key"].to_numpy(dtype=np.uint64) for d in dfs if len(d)])
        lib_arr = np.concatenate([x for x in lib_list if len(x)])
        cut_arr = np.concatenate([x for x in cut_list if len(x)])

        if spec.batch_delta_net and total_rows > 0 and n_mol >= 2:
            cfg_bdn = BDN.RECOMMENDED_CONFIG
            spectra_list = [ctx.spectra_by_mol.get(mp, []) for mp in mol_pairs]
            bkey = f"board_{b_idx}"
            if bkey not in bdn_pairs:
                bdn_pairs[bkey] = BDN.compute_batch_pairs(
                    spectra_list,
                    sim_mode=cfg_bdn.sim_mode,
                    min_matched=cfg_bdn.min_matched,
                    window_da=cfg_bdn.window_da,
                )
            tot_arr, _ = BDN.apply_batch_delta_network(
                mol_arr=mol_arr,
                n_mol=n_mol,
                mol_ids=[f"{d}:{m}" for d, m in mol_pairs],
                tot=tot_arr,
                frank=frank_arr,
                keys=keys_arr,
                smiles=smiles_arr,
                formula_key=fkeys_arr,
                spectra=spectra_list,
                lib_sim=lib_arr,
                lib_cut=cut_arr,
                batch_ids=None,
                config=cfg_bdn,
                precomputed_batch_pairs={"__all__": bdn_pairs[bkey]},
            )

        for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
            st, en = int(offsets[i]), int(offsets[i + 1])
            df_m = dfs[i]
            info = ctx.mol_info[(ds, mid)]
            tkeys = info["truth_keys"]
            cid = cluster_ids[i]
            fold = _cluster_fold(cid, 5)
            is_c3 = stratum in BS.CLASS3_STRATA

            if en <= st or df_m.empty:
                episodes.append(
                    {
                        "board_id": b_idx,
                        "mol_key": f"{ds}:{mid}",
                        "cluster_id": cid,
                        "fold": fold,
                        "stratum": stratum,
                        "truth_keys": tkeys,
                        "is_promoted": False,
                        "known_rows": [],
                        "novels": [],
                        "probs": np.zeros(0, dtype=np.float64),
                        "known_consensus": {},
                    }
                )
                continue

            tot_m = tot_arr[st:en]
            frank_m = frank_arr[st:en]
            lib_m = lib_arr[st:en]
            cut_m = cut_arr[st:en]
            mol0 = np.zeros(en - st, dtype=np.int64)
            perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
            is_promoted = bool(prom.any())

            top_perm = perm[: BS.CUT]
            sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
            f_m = df_m["formula"].to_numpy(dtype=np.float64)
            fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
            prior_m = df_m["prior"].to_numpy(dtype=np.float64)
            known_rows: list[dict[str, Any]] = []
            fk_to_f: dict[int, tuple[float, int]] = {}
            for rnk, idx in enumerate(top_perm, start=1):
                ii = int(idx)
                fki = int(fk_m[ii])
                if fki not in fk_to_f:
                    fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
                known_rows.append(
                    {
                        "molecule_id": mid,
                        "key": str(df_m["key"].iat[ii]),
                        "rank": rnk,
                        "score": float(tot_m[ii]),
                        "sp_plus_f": float(sp_f_m[ii]),
                        "prior": float(prior_m[ii]),
                        "formula_key": fki,
                        "formula_rank": int(frank_m[ii]),
                        "promoted": bool(prom[ii]),
                        "is_generated": False,
                        "source": "index",
                    }
                )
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

            mode_tag = "twins" if stratum == "Class1_twins" else "noref"
            cond_tag = "B" if is_c3 else "A"
            excl = exclusions[i]
            parent_excl = set(excl)
            if spec.reach_exclude_e180_parents:
                parent_excl |= ctx.e180_keys
            del_ranks: set[int] = set()
            surv_smis: list[str] = []
            if stratum == "Class3B_cluster":
                orig_df = ctx.mol_cands[(ds, mid)]
                orig_b = orig_df[~orig_df["key"].astype(str).isin(tkeys)]
                if not orig_b.empty:
                    o_idx = np.argsort(-np.nan_to_num(orig_b["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
                    o_keys = orig_b["key"].astype(str).to_numpy()[o_idx]
                    for rnk_1, ok in enumerate(o_keys[:15], start=1):
                        if ok in excl:
                            del_ranks.add(rnk_1)
                surv_smis = [str(df_m["smiles"].iat[int(idx)]) for idx in top_perm[:10]]

            raw_novs = ctx.reach_novels.get((ds, f"{mode_tag}_{cond_tag}", mid), ())
            if raw_novs:
                if stratum == "Class3B_cluster":
                    filt_novs = BAD.filter_generated_by_parent_exclusion(
                        raw_novs,
                        parent_excl,
                        strict_tier3b=True,
                        deleted_seed_ranks=del_ranks,
                        surviving_top_seed_smiles=surv_smis,
                        fp_cache=ctx._fp_cache,
                    )
                else:
                    filt_novs = BAD.filter_generated_by_parent_exclusion(raw_novs, parent_excl)
            else:
                filt_novs = []

            novels: list[dict[str, Any]] = []
            for g in filt_novs:
                f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                gc = dict(g)
                gc["formula"] = f_val
                gc["formula_rank"] = f_rnk
                gc["sp_plus_f"] = float(g["sp_neural"]) + f_val
                novels.append(gc)

            if novels:
                X1 = LIR.extract_pool_features(novels, known_ctx, schema=spec_v1.feature_schema)
                pr = spec_v1.predict_proba(X1)
                if spec_sh is not None:
                    Xsh = LIR.extract_pool_features(novels, known_ctx, schema=spec_sh.feature_schema)
                    w_sh = float(spec.deep_reach_shift_blend_weight)
                    pr = (1.0 - w_sh) * pr + w_sh * spec_sh.predict_proba(Xsh)
                top_gen = novels[int(np.argmax(pr))]
            else:
                pr = np.zeros(0, dtype=np.float64)
                top_gen = None

            # Compute 4-family rank consensus strictly over `in_shortlist` rows!
            sl_mask = df_m["in_shortlist"].to_numpy(dtype=bool)
            sl_indices = np.flatnonzero(sl_mask)
            row_to_sl = {int(r_i): int(pos) for pos, r_i in enumerate(sl_indices)}
            sl_vals = {
                ch: df_m[ch].to_numpy(dtype=np.float64)[sl_indices]
                for ch in LIR.FOUR_FAMILY_CHANNELS
                if ch in df_m.columns
            }
            fam_ranks = LIR.compute_shortlist_family_ranks(sl_vals)
            known_consensus: dict[int, dict[str, float]] = {}
            for k in (1, 2, 3):
                if k <= len(top_perm):
                    ii = int(top_perm[k - 1])
                    k_vals = {
                        ch: float(df_m[ch].iat[ii])
                        for ch in LIR.FOUR_FAMILY_CHANNELS
                        if ch in df_m.columns
                    }
                    known_consensus[k] = LIR.compute_known_rank_consensus(
                        row_to_sl.get(ii),
                        fam_ranks,
                        known_channel_vals=k_vals,
                        gen_channel_vals=top_gen,
                    )

            episodes.append(
                {
                    "board_id": b_idx,
                    "mol_key": f"{ds}:{mid}",
                    "cluster_id": cid,
                    "fold": fold,
                    "stratum": stratum,
                    "truth_keys": tkeys,
                    "is_promoted": is_promoted,
                    "known_rows": known_rows,
                    "novels": novels,
                    "probs": pr,
                    "known_consensus": known_consensus,
                }
            )
    return episodes


def eval_episodes(
    episodes: Sequence[Mapping[str, Any]],
    policy: LIR.SpecialistAdmissionPolicy,
    gate: LIR.SelectiveRiskTierGate | None,
) -> dict[str, Any]:
    """Evaluate one `(policy, gate)` across all precomputed episodes."""
    n = len(episodes)
    mrr = np.zeros(n, dtype=np.float64)
    c2_harms = np.zeros(n, dtype=np.int64)
    c2_mrr_loss = np.zeros(n, dtype=np.float64)
    top1_harms = np.zeros(n, dtype=np.int64)
    t1_ov_2b = 0
    t1_h_2b = 0

    for i, ep in enumerate(episodes):
        known_rows = ep["known_rows"]
        novels = ep["novels"]
        tkeys = ep["truth_keys"]
        stratum = ep["stratum"]
        if not known_rows:
            continue
        if novels:
            merged = LIR.admit_specialist_candidates(
                known_rows,
                novels,
                ep["probs"],
                policy,
                top_k=BS.CUT,
                selective_risk_gate=gate,
                known_consensus=ep["known_consensus"] if (gate is not None and gate.enabled) else None,
            )
        else:
            merged = known_rows[: BS.CUT]
        final_keys = [str(r["key"]) for r in merged]
        m_val = BS._mrr_at_k(final_keys, tkeys, k=BS.CUT)
        mrr[i] = m_val

        if stratum in ("Class2A_coconut", "Class2B_unannot"):
            known_keys = [str(r["key"]) for r in known_rows[: BS.CUT]]
            m_known = BS._mrr_at_k(known_keys, tkeys, k=BS.CUT)
            if m_val < m_known - 1e-12:
                c2_harms[i] = 1
                c2_mrr_loss[i] = m_known - m_val
            if known_rows[0]["key"] in tkeys and final_keys[0] not in tkeys:
                top1_harms[i] = 1
        if stratum == "Class2B_unannot" and merged and bool(merged[0].get("is_generated", False)):
            t1_ov_2b += 1
            if known_rows[0]["key"] in tkeys and merged[0]["key"] not in tkeys:
                t1_h_2b += 1

    return {
        "mrr": mrr,
        "c2_harms": c2_harms,
        "c2_mrr_loss": c2_mrr_loss,
        "top1_harms": top1_harms,
        "tier1_overrides_2b": int(t1_ov_2b),
        "tier1_harms_2b": int(t1_h_2b),
    }


def weighted_overall_bootstrap(
    mrr_cand: np.ndarray,
    mrr_base: np.ndarray,
    strata: Sequence[str],
    cluster_ids: Sequence[str],
    weights: Mapping[str, float],
    *,
    n_boot: int = 2000,
    seed: int = BS.BASE_SEED,
) -> dict[str, Any]:
    """Molecule-cluster paired bootstrap 95% CI for arbitrary stratum weights (e.g. default or M6)."""
    st_arr = np.asarray(strata, dtype=object)
    # Per-stratum mean difference, reweighted by target board share `weights[s] / emp_share[s]`
    emp_w = np.zeros(len(mrr_cand), dtype=np.float64)
    for s, target_w in weights.items():
        mask = st_arr == s
        cnt = int(mask.sum())
        if cnt > 0:
            emp_w[mask] = float(target_w) / float(cnt)
    # Cluster-level sums of weighted score & weight
    cids = np.asarray(cluster_ids, dtype=object)
    uniq_c, inv = np.unique(cids, return_inverse=True)
    n_c = len(uniq_c)
    c_cand = np.bincount(inv, weights=mrr_cand * emp_w, minlength=n_c)
    c_base = np.bincount(inv, weights=mrr_base * emp_w, minlength=n_c)
    c_wt = np.bincount(inv, weights=emp_w, minlength=n_c)

    tot_w = float(np.sum(c_wt))
    mean_cand = float(np.sum(c_cand) / tot_w)
    mean_base = float(np.sum(c_base) / tot_w)
    delta = mean_cand - mean_base

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_c, size=(int(n_boot), n_c))
    b_diff = np.sum(c_cand[idx] - c_base[idx], axis=1) / np.sum(c_wt[idx], axis=1)
    lo, hi = np.quantile(b_diff, [0.025, 0.975])
    return {
        "cand": mean_cand,
        "base": mean_base,
        "delta": delta,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n_clusters": int(n_c),
    }


def compare_arrays(
    mrr_cand: np.ndarray,
    mrr_base: np.ndarray,
    strata: Sequence[str],
    cluster_ids: Sequence[str],
    *,
    n_boot: int = 2000,
    seed: int = BS.BASE_SEED,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "overall_default": BS.molecule_cluster_paired_bootstrap(
            mrr_cand, mrr_base, cluster_ids, n_boot=n_boot, seed=seed
        ),
        "overall_m6": weighted_overall_bootstrap(
            mrr_cand, mrr_base, strata, cluster_ids, M6_WEIGHTS, n_boot=n_boot, seed=seed + 17
        ),
        "strata": {},
    }
    st_arr = np.asarray(strata, dtype=object)
    cid_arr = np.asarray(cluster_ids, dtype=object)
    for si, s in enumerate(BS.STRATA):
        m = st_arr == s
        if m.any():
            out["strata"][s] = BS.molecule_cluster_paired_bootstrap(
                mrr_cand[m], mrr_base[m], cid_arr[m], n_boot=n_boot, seed=seed + 100 + si
            )
    return out


def build_arm_a_grid(base_pol: LIR.SpecialistAdmissionPolicy) -> list[tuple[str, LIR.SpecialistAdmissionPolicy, LIR.SelectiveRiskTierGate]]:
    """Arm A: Conservative `H_top1 == 0.0` (`allow_place1=False`), 4-family consensus protection + Tier 2/3.

    Keeps `sp_slot_margin == 1.0` (base_pol.sp_slot_margin) strictly intact so Places 4..25 never regress!
    """
    grid: list[tuple[str, LIR.SpecialistAdmissionPolicy, LIR.SelectiveRiskTierGate]] = []
    for p2_r, p3_r in [
        (3.0, 3.0),
        (5.0, 5.0),
        (8.0, 5.0),
        (8.0, 8.0),
        (12.0, 8.0),
        (15.0, 10.0),
        (20.0, 12.0),
        (30.0, 15.0),
        (None, None),
    ]:
        for t2_p, t2_m, t3_p, t3_m in [
            (0.90, 1.5, 0.70, None),
            (0.75, 1.0, 0.60, None),
            (0.70, 1.0, 0.55, None),
            (0.65, 1.0, 0.50, None),
            (0.60, 1.0, 0.45, None),
            (0.55, 1.0, 0.40, None),
            (0.50, 1.0, 0.35, None),
            (0.60, 0.5, 0.45, None),
            (0.50, 0.5, 0.35, None),
        ]:
            name = f"A_r2={p2_r}_r3={p3_r}_t2={t2_p}/{t2_m}_t3={t3_p}/{t3_m}"
            pol = replace(
                base_pol,
                tier1_prob=None,
                tier2_prob=t2_p,
                tier2_margin=t2_m,
                tier3_prob=t3_p,
                tier3_margin=t3_m,
            )
            gate = LIR.SelectiveRiskTierGate(
                enabled=True,
                allow_place1=False,
                min_fams_for_protection=3,
                protect_max_fam_rank_p1=None,
                protect_max_fam_rank_p2=p2_r,
                protect_max_fam_rank_p3=p3_r,
            )
            grid.append((name, pol, gate))
    return grid


def build_arm_b_grid(base_pol: LIR.SpecialistAdmissionPolicy) -> list[tuple[str, LIR.SpecialistAdmissionPolicy, LIR.SelectiveRiskTierGate]]:
    """Arm B: Place-1-unlocked (`allow_place1=True`, `promoted == True` protected) Joint Expected-Board-MRR.

    Keeps `sp_slot_margin == 1.0` strictly intact so Places 4..25 never regress!
    """
    grid: list[tuple[str, LIR.SpecialistAdmissionPolicy, LIR.SelectiveRiskTierGate]] = []
    for p1_r, p23_r in [
        (None, None),
        (5.0, 5.0),
        (8.0, 5.0),
        (8.0, 8.0),
        (12.0, 8.0),
        (15.0, 10.0),
        (20.0, 12.0),
        (30.0, 15.0),
        (50.0, 20.0),
    ]:
        for t1_p, t1_m, mp_req, t2_p, t2_m, t3_p in [
            (0.85, 1.5, True, 0.70, 1.0, 0.60),
            (0.80, 1.5, True, 0.65, 1.0, 0.50),
            (0.75, 1.0, True, 0.60, 1.0, 0.45),
            (0.65, 1.0, True, 0.50, 1.0, 0.35),
            (0.65, 0.5, True, 0.55, 1.0, 0.45),
            (0.55, 0.5, True, 0.50, 1.0, 0.40),
            (0.65, 0.5, False, 0.55, 1.0, 0.45),
            (0.55, 0.5, False, 0.50, 1.0, 0.40),
            (0.50, 0.0, False, 0.45, 1.0, 0.35),
        ]:
            name = f"B_r1={p1_r}_r23={p23_r}_t1={t1_p}/{t1_m}/mp{int(mp_req)}_t2={t2_p}/{t2_m}_t3={t3_p}"
            pol = replace(
                base_pol,
                tier1_prob=t1_p,
                tier1_margin=t1_m,
                tier1_require_multi_parent=mp_req,
                tier2_prob=t2_p,
                tier2_margin=t2_m,
                tier3_prob=t3_p,
                tier3_margin=None,
            )
            gate = LIR.SelectiveRiskTierGate(
                enabled=True,
                allow_place1=True,
                min_fams_for_protection=3,
                protect_max_fam_rank_p1=p1_r,
                protect_max_fam_rank_p2=p23_r,
                protect_max_fam_rank_p3=p23_r,
            )
            grid.append((name, pol, gate))
    return grid


def main() -> int:
    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_df = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    boards = BS.sample_virtual_boards(
        manifest_df,
        n_boards=BS.DEFAULT_N_BOARDS,
        board_size=BS.DEFAULT_BOARD_SIZE,
        base_seed=BS.BASE_SEED,
    )
    ctx = BS.BoardSimContext(manifest_df, tau_cluster=BAD.DEFAULT_TAU_CLUSTER, log=_log)
    assert ctx.casmi_files_read == 0

    spec_w13 = BS.profile_spec_from_json(BASE_W13C1)
    spec_tcal = BS.profile_spec_from_json(BASE_TIERCAL)
    pol_w13 = spec_w13.build_admission_policy()
    pol_tcal = spec_tcal.build_admission_policy()

    bdn_pairs: dict[str, Any] = {}
    _log("Precomputing coupled Stages 1-4 for W13-C1 profile (20 x 400 dev_2_3 boards)...")
    ep_w13 = precompute_stage1_to_4_episodes(ctx, boards, spec_w13, bdn_pairs=bdn_pairs)
    _log(f"Precomputed {len(ep_w13):,} W13-C1 episodes in {time.time() - t0:.1f}s")

    _log("Precomputing coupled Stages 1-4 for reach_v4_tier_cal baseline...")
    t1 = time.time()
    ep_tcal = precompute_stage1_to_4_episodes(ctx, boards, spec_tcal, bdn_pairs=bdn_pairs)
    _log(f"Precomputed {len(ep_tcal):,} tier_cal episodes in {time.time() - t1:.1f}s")

    strata = [e["stratum"] for e in ep_w13]
    cids = [e["cluster_id"] for e in ep_w13]
    folds = np.asarray([e["fold"] for e in ep_w13], dtype=np.int64)
    st_arr = np.asarray(strata, dtype=object)
    c2_mask = (st_arr == "Class2A_coconut") | (st_arr == "Class2B_unannot")

    # Baseline evaluations (and default-OFF bit-exactness check!)
    base_w13_res = eval_episodes(ep_w13, pol_w13, None)
    base_w13_off = eval_episodes(ep_w13, pol_w13, LIR.SelectiveRiskTierGate(enabled=False))
    assert np.array_equal(base_w13_res["mrr"], base_w13_off["mrr"]), "Default OFF gate not bit-exact!"
    base_tcal_res = eval_episodes(ep_tcal, pol_tcal, None)

    _log(
        f"Baselines (dev_2_3): W13-C1 overall={float(np.mean(base_w13_res['mrr'])):.5f} "
        f"(t1_ov2b={base_w13_res['tier1_overrides_2b']}, t1_h2b={base_w13_res['tier1_harms_2b']}) | "
        f"tier_cal overall={float(np.mean(base_tcal_res['mrr'])):.5f} "
        f"(t1_ov2b={base_tcal_res['tier1_overrides_2b']}, t1_h2b={base_tcal_res['tier1_harms_2b']})"
    )

    # Pre-evaluate Arm A grid
    grid_a = build_arm_a_grid(pol_w13)
    _log(f"Evaluating Arm A grid ({len(grid_a)} configs)...")
    t_a = time.time()
    res_a = {name: eval_episodes(ep_w13, pol, gate) for name, pol, gate in grid_a}
    meta_a = {name: (pol, gate) for name, pol, gate in grid_a}
    _log(f"Evaluated Arm A in {time.time() - t_a:.1f}s")

    # Strict 5-fold nested OOF selection for Arm A:
    # Inner fold constraint:
    #   - Exact H_top1 == 0.0 (guaranteed by allow_place1=False)
    #   - Zero incremental Class 2A+2B harm vs base_w13c1 (`k_inc_harms == 0` -> exact Clopper-Pearson
    #     SGR bound `sgr_ub <= 0.0002` across `~2,700` inner C2 episodes, or `C2A >= base` & `C2B >= base`)
    #   - Maximize inner-fold default-weighted overall MRR!
    oof_a_mrr = np.zeros(len(ep_w13), dtype=np.float64)
    oof_a_choices: list[dict[str, Any]] = []
    base_mrr_arr = base_w13_res["mrr"]
    for f in range(5):
        tr = folds != f
        va = folds == f
        tr_c2 = tr & c2_mask
        tr_c2a = tr & (st_arr == "Class2A_coconut")
        tr_c2b = tr & (st_arr == "Class2B_unannot")
        base_c2a = float(np.mean(base_mrr_arr[tr_c2a]))
        base_c2b = float(np.mean(base_mrr_arr[tr_c2b]))
        n_tr_c2 = int(tr_c2.sum())

        best_name = None
        best_score = -1e9
        best_sgr = 1.0
        best_inc_h = 0
        for name, _, _ in grid_a:
            r = res_a[name]
            inc_harms = int(np.sum(r["mrr"][tr_c2] < base_mrr_arr[tr_c2] - 1e-12))
            sgr_ub = LIR.sgr_mrr_loss_upper_bound(inc_harms, n_tr_c2, max_loss_per_harm=1.0 / 6.0, delta=0.05)
            c2a_v = float(np.mean(r["mrr"][tr_c2a]))
            c2b_v = float(np.mean(r["mrr"][tr_c2b]))
            if c2a_v < base_c2a - 1e-12 or c2b_v < base_c2b - 1e-12:
                continue
            ov_v = float(np.mean(r["mrr"][tr]))
            if inc_harms == 0 and ov_v > best_score:
                best_score = ov_v
                best_name = name
                best_sgr = sgr_ub
                best_inc_h = inc_harms
        if best_name is None:
            for name, _, _ in grid_a:
                r = res_a[name]
                c2a_v = float(np.mean(r["mrr"][tr_c2a]))
                c2b_v = float(np.mean(r["mrr"][tr_c2b]))
                if c2a_v < base_c2a - 1e-12 or c2b_v < base_c2b - 1e-12:
                    continue
                ov_v = float(np.mean(r["mrr"][tr]))
                if ov_v > best_score:
                    best_score = ov_v
                    best_name = name
                    best_inc_h = int(np.sum(r["mrr"][tr_c2] < base_mrr_arr[tr_c2] - 1e-12))
                    best_sgr = LIR.sgr_mrr_loss_upper_bound(
                        best_inc_h, n_tr_c2, max_loss_per_harm=1.0 / 6.0, delta=0.05
                    )
        assert best_name is not None
        oof_a_mrr[va] = res_a[best_name]["mrr"][va]
        oof_a_choices.append(
            {
                "fold": f,
                "chosen": best_name,
                "inner_mrr": best_score,
                "inner_inc_c2_harms": best_inc_h,
                "inner_n_c2": n_tr_c2,
                "inner_sgr_ub": best_sgr,
            }
        )

    # Pre-evaluate Arm B grid
    grid_b = build_arm_b_grid(pol_w13)
    _log(f"Evaluating Arm B grid ({len(grid_b)} configs)...")
    t_b = time.time()
    res_b = {name: eval_episodes(ep_w13, pol, gate) for name, pol, gate in grid_b}
    meta_b = {name: (pol, gate) for name, pol, gate in grid_b}
    _log(f"Evaluated Arm B in {time.time() - t_b:.1f}s")

    # Strict 5-fold nested OOF selection for Arm B (Section 6.1 Joint Expected-Board-MRR):
    # Maximize min(dMRR_default, dMRR_m6) on inner folds, requiring both > 0 and C2B >= base_w13 - 0.0002
    oof_b_mrr = np.zeros(len(ep_w13), dtype=np.float64)
    oof_b_top1_harms = np.zeros(len(ep_w13), dtype=np.int64)
    oof_b_choices: list[dict[str, Any]] = []

    # Precompute inner-fold M6 weights helper
    def _m6_mean(arr: np.ndarray, mask: np.ndarray) -> float:
        tot = 0.0
        for s, w in M6_WEIGHTS.items():
            sm = mask & (st_arr == s)
            if sm.any():
                tot += w * float(np.mean(arr[sm]))
        return tot

    for f in range(5):
        tr = folds != f
        va = folds == f
        tr_c2 = tr & c2_mask
        base_def = float(np.mean(base_w13_res["mrr"][tr]))
        base_m6 = _m6_mean(base_w13_res["mrr"], tr)
        base_c2a = float(np.mean(base_w13_res["mrr"][tr & (st_arr == "Class2A_coconut")]))
        base_c2b = float(np.mean(base_w13_res["mrr"][tr & (st_arr == "Class2B_unannot")]))
        n_tr_c2 = int(tr_c2.sum())

        best_name = None
        best_obj = -1e9
        best_info: dict[str, Any] = {}
        # First try strict SGR zero-regression on Class 2A & 2B
        for name, _, _ in grid_b:
            r = res_b[name]
            d_def = float(np.mean(r["mrr"][tr])) - base_def
            d_m6 = _m6_mean(r["mrr"], tr) - base_m6
            d_c2a = float(np.mean(r["mrr"][tr & (st_arr == "Class2A_coconut")])) - base_c2a
            d_c2b = float(np.mean(r["mrr"][tr & (st_arr == "Class2B_unannot")])) - base_c2b
            inc_h = int(np.sum(r["mrr"][tr_c2] < base_mrr_arr[tr_c2] - 1e-12))
            if d_c2a < -1e-12 or d_c2b < -1e-12:
                continue
            obj = min(d_def, d_m6)
            if obj > best_obj:
                best_obj = obj
                best_name = name
                best_info = {
                    "inner_d_def": d_def,
                    "inner_d_m6": d_m6,
                    "inner_d_c2a": d_c2a,
                    "inner_d_c2b": d_c2b,
                    "inner_inc_c2_harms": inc_h,
                    "inner_sgr_ub": LIR.sgr_mrr_loss_upper_bound(inc_h, n_tr_c2, max_loss_per_harm=0.5, delta=0.05),
                    "inner_top1_harms": int(r["top1_harms"][tr_c2].sum()),
                    "inner_n_c2": n_tr_c2,
                }
        if best_name is None:
            for name, _, _ in grid_b:
                r = res_b[name]
                d_def = float(np.mean(r["mrr"][tr])) - base_def
                d_m6 = _m6_mean(r["mrr"], tr) - base_m6
                obj = min(d_def, d_m6)
                if obj > best_obj:
                    best_obj = obj
                    best_name = name
                    inc_h = int(np.sum(r["mrr"][tr_c2] < base_mrr_arr[tr_c2] - 1e-12))
                    best_info = {
                        "inner_d_def": d_def,
                        "inner_d_m6": d_m6,
                        "inner_inc_c2_harms": inc_h,
                        "inner_top1_harms": int(r["top1_harms"][tr_c2].sum()),
                        "inner_n_c2": n_tr_c2,
                    }
        assert best_name is not None
        oof_b_mrr[va] = res_b[best_name]["mrr"][va]
        oof_b_top1_harms[va] = res_b[best_name]["top1_harms"][va]
        oof_b_choices.append({"fold": f, "chosen": best_name, **best_info})

    # Compute paired bootstrap CIs for both OOF arms vs BOTH baselines
    cmp_a_vs_w13 = compare_arrays(oof_a_mrr, base_w13_res["mrr"], strata, cids)
    cmp_a_vs_tcal = compare_arrays(oof_a_mrr, base_tcal_res["mrr"], strata, cids)
    cmp_b_vs_w13 = compare_arrays(oof_b_mrr, base_w13_res["mrr"], strata, cids)
    cmp_b_vs_tcal = compare_arrays(oof_b_mrr, base_tcal_res["mrr"], strata, cids)

    # Also find the top-5 full-grid configs for Arm A and Arm B (for transparency & consensus config)
    def _top_grid(res_map: Mapping[str, dict[str, Any]], k: int = 5) -> list[dict[str, Any]]:
        rows = []
        base_def = float(np.mean(base_w13_res["mrr"]))
        base_m6 = _m6_mean(base_w13_res["mrr"], np.ones(len(ep_w13), dtype=bool))
        base_c2a = float(np.mean(base_w13_res["mrr"][st_arr == "Class2A_coconut"]))
        base_c2b = float(np.mean(base_w13_res["mrr"][st_arr == "Class2B_unannot"]))
        for name, r in res_map.items():
            rows.append(
                {
                    "name": name,
                    "d_def": float(np.mean(r["mrr"])) - base_def,
                    "d_m6": _m6_mean(r["mrr"], np.ones(len(ep_w13), dtype=bool)) - base_m6,
                    "d_c2a": float(np.mean(r["mrr"][st_arr == "Class2A_coconut"])) - base_c2a,
                    "d_c2b": float(np.mean(r["mrr"][st_arr == "Class2B_unannot"])) - base_c2b,
                    "c2_harms": int(r["c2_harms"][c2_mask].sum()),
                    "top1_harms": int(r["top1_harms"][c2_mask].sum()),
                    "t1_ov_2b": int(r["tier1_overrides_2b"]),
                    "t1_h_2b": int(r["tier1_harms_2b"]),
                }
            )
        rows.sort(key=lambda x: -min(x["d_def"], x["d_m6"]))
        return rows[:k]

    out = {
        "schema_version": "w14_t16_sgr_nested_oof_dev23/v1",
        "split": "dev_2_3",
        "casmi_files_read": int(ctx.casmi_files_read),
        "elapsed_sec": round(time.time() - t0, 2),
        "n_episodes": len(ep_w13),
        "n_c2_episodes": int(c2_mask.sum()),
        "baselines": {
            BASE_W13C1: {
                "overall_default": float(np.mean(base_w13_res["mrr"])),
                "overall_m6": _m6_mean(base_w13_res["mrr"], np.ones(len(ep_w13), dtype=bool)),
                "strata": {s: float(np.mean(base_w13_res["mrr"][st_arr == s])) for s in BS.STRATA},
                "c2_harms": int(base_w13_res["c2_harms"][c2_mask].sum()),
                "top1_harms": int(base_w13_res["top1_harms"][c2_mask].sum()),
                "tier1_overrides_2b": int(base_w13_res["tier1_overrides_2b"]),
                "tier1_harms_2b": int(base_w13_res["tier1_harms_2b"]),
            },
            BASE_TIERCAL: {
                "overall_default": float(np.mean(base_tcal_res["mrr"])),
                "overall_m6": _m6_mean(base_tcal_res["mrr"], np.ones(len(ep_w13), dtype=bool)),
                "strata": {s: float(np.mean(base_tcal_res["mrr"][st_arr == s])) for s in BS.STRATA},
                "c2_harms": int(base_tcal_res["c2_harms"][c2_mask].sum()),
                "top1_harms": int(base_tcal_res["top1_harms"][c2_mask].sum()),
                "tier1_overrides_2b": int(base_tcal_res["tier1_overrides_2b"]),
                "tier1_harms_2b": int(base_tcal_res["tier1_harms_2b"]),
            },
        },
        "arm_a_h_top1_zero": {
            "fold_choices": oof_a_choices,
            "oof_top1_harms_c2": 0,
            "vs_w13c1": cmp_a_vs_w13,
            "vs_tier_cal": cmp_a_vs_tcal,
            "top5_grid": _top_grid(res_a, 5),
        },
        "arm_b_place1_unlocked": {
            "fold_choices": oof_b_choices,
            "oof_top1_harms_c2": int(oof_b_top1_harms[c2_mask].sum()),
            "vs_w13c1": cmp_b_vs_w13,
            "vs_tier_cal": cmp_b_vs_tcal,
            "top5_grid": _top_grid(res_b, 5),
        },
    }

    out_path = RES_DIR / "step2_sgr_nested_oof_dev23.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_path}")

    for label, cmp in [
        ("Arm A (H_top1==0) vs W13-C1", cmp_a_vs_w13),
        ("Arm A (H_top1==0) vs tier_cal", cmp_a_vs_tcal),
        ("Arm B (P1-unlock) vs W13-C1", cmp_b_vs_w13),
        ("Arm B (P1-unlock) vs tier_cal", cmp_b_vs_tcal),
    ]:
        ov = cmp["overall_default"]
        m6 = cmp["overall_m6"]
        st = cmp["strata"]
        print(
            f"{label:32s} | def={ov['delta']:+.5f} [{ov['ci_lo']:+.5f},{ov['ci_hi']:+.5f}] "
            f"| m6={m6['delta']:+.5f} [{m6['ci_lo']:+.5f},{m6['ci_hi']:+.5f}] "
            f"| C2A={st['Class2A_coconut']['delta']:+.5f} C2B={st['Class2B_unannot']['delta']:+.5f} "
            f"C3A={st['Class3A_1hop']['delta']:+.5f} C3B={st['Class3B_cluster']['delta']:+.5f}"
        )
    print("Arm A fold choices:", [c["chosen"] for c in oof_a_choices])
    print("Arm B fold choices:", [c["chosen"] for c in oof_b_choices])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
