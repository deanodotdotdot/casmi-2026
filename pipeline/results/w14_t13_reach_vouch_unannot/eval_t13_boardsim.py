"""W14 T13 — 0-CU Coupled End-to-End `boardsim_ac` Evaluation (5-Fold Nested OOF on `dev_2_3`).

Evaluates T13 (`reach_vouch_unannotated_shortlist=True`, `#78`) directly against the shipped
`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1` baseline on `boardsim_ac` (20 x 400-mol
virtual boards) with:
  - Bit-exact verification (`0.0` diff) against `BAC.evaluate_board` when vouching is OFF.
  - Exact Stage 1 -> Stage 5 coupling (Class 2B masking, W13-C1, Track 1A library_match,
    Track 1C batch_delta_net, Track 2 live deep_reach + shift specialist).
  - Production `DRS.admit_vouched_db_candidates` with Place-1 lock (`tier1_prob=None`),
    `!promoted` lock, unannotated-only (`ANNOTATION_FLAGS` all False), base Rank >= 4,
    `cand_key != seed_key`, and exact top-25 key deduplication.
  - Strict 5-fold nested OOF over `dev04_cube` folds 0..4 on `dev_2_3`.
  - Optional ONE locked read on `sealed_1_3` ONLY when `--split sealed_1_3 --sealed-confirm-locked`
    and explicit `--locked-config-json` are passed.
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

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import score as rank_score
from pipeline.paths import INPUTS, OUT


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_vouch_cache(cache_dir: Path, scope: str, datasets: Sequence[str], mode: str = "noref") -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in datasets:
        p = cache_dir / f"{scope}_{ds}_{mode}.json"
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            for mid, rows in data.get("vouch_by_mol", {}).items():
                out[(str(ds), str(mid))] = rows
        else:
            found_any = False
            for alt in ("dev04_rest", "dev_2_3"):
                pa = cache_dir / f"{alt}_{ds}_{mode}.json"
                if pa.is_file():
                    found_any = True
                    data = json.loads(pa.read_text(encoding="utf-8"))
                    for mid, rows in data.get("vouch_by_mol", {}).items():
                        out.setdefault((str(ds), str(mid)), rows)
            if not found_any:
                raise FileNotFoundError(f"Missing vouch cache for {ds}: {p}")
    return out


def _is_parent_grounded(r: Mapping[str, Any]) -> bool:
    return bool(
        r.get("has_vnp1", False)
        or r.get("has_vnp2", False)
        or r.get("has_glyco_parent", False)
        or r.get("has_mmp_parent", False)
    )


def prepare_boardsim_post_stage5(
    ctx: BAC.BoardSimContext,
    boards: list[pd.DataFrame],
    spec: BAC.ProfileSpec,
    vouch_cache: Mapping[tuple[str, str], list[dict[str, Any]]],
    *,
    vouch_min_base_rank: int = 4,
    tau_cluster: float = BAD.DEFAULT_TAU_CLUSTER,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run exact Stages 1-5 on all 20 boards and pre-score eligible vouched_db rows once."""
    spec_v1 = ctx.get_specialist(spec.deep_reach_specialist_dir)
    spec_sh = (
        ctx.get_specialist(spec.deep_reach_shift_specialist_dir)
        if (spec.deep_reach_shift_specialist_dir and spec.deep_reach_shift_blend_weight > 0.0)
        else None
    )
    policy = spec.build_admission_policy()
    bdn_pairs: dict[str, Any] = {}

    board_states: list[dict[str, Any]] = []
    all_base_mrr: list[np.ndarray] = []
    all_strata: list[str] = []
    all_mol_keys: list[str] = []
    all_cluster_ids: list[str] = []

    n_elig_mols_by_stratum: dict[str, int] = {s: 0 for s in BAC.STRATA}
    n_vouch_rows_by_stratum: dict[str, int] = {s: 0 for s in BAC.STRATA}
    n_vouch_hits_truth_by_stratum: dict[str, int] = {s: 0 for s in BAC.STRATA}

    for b_idx, board_df in enumerate(boards):
        n_mol = len(board_df)
        mol_pairs = [(str(d), str(m)) for d, m in zip(board_df["dataset"], board_df["molecule_id"])]
        strata_arr = board_df["stratum"].astype(str).tolist()
        cluster_ids = [str(ctx.mol_info[mp].get("cluster_id", f"{mp[0]}:{mp[1]}")) for mp in mol_pairs]

        # Stages 1 & 2
        dfs: list[pd.DataFrame] = []
        exclusions: list[set[str]] = []
        lib_list: list[np.ndarray] = []
        cut_list: list[np.ndarray] = []
        for (ds, mid), stratum in zip(mol_pairs, strata_arr):
            df_m, excl = BAC._prepare_molecule_stage1_stage2(
                ctx, ds, mid, stratum, spec, tau_cluster=tau_cluster
            )
            dfs.append(df_m)
            exclusions.append(excl)
            is_twins = stratum == "Class1_twins"
            is_light = ctx.mol_info[(ds, mid)]["is_light_le348"]
            lib_m, cut_m = BAC._library_scores_and_cutoff(df_m, spec, is_twins=is_twins, is_light_le348=is_light)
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

        # Stage 4: Track 1C batch_delta_net
        if spec.batch_delta_net and total_rows > 0 and n_mol >= 2:
            cfg_bdn = BDN.RECOMMENDED_CONFIG
            spectra_list = [ctx.spectra_by_mol.get(mp, []) for mp in mol_pairs]
            board_id = int(board_df["board_id"].iat[0]) if "board_id" in board_df.columns else b_idx
            bkey = f"board_{board_id}"
            pairs = BDN.compute_batch_pairs(
                spectra_list,
                sim_mode=cfg_bdn.sim_mode,
                min_matched=cfg_bdn.min_matched,
                window_da=cfg_bdn.window_da,
            )
            bdn_pairs[bkey] = pairs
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
                precomputed_batch_pairs={"__all__": pairs},
            )

        # Stage 3 + Stage 5 (novel Reach) + pre-score vouched_db rows
        mol_entries: list[dict[str, Any]] = []
        base_mrr = np.zeros(n_mol, dtype=np.float64)

        for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
            st, en = int(offsets[i]), int(offsets[i + 1])
            df_m = dfs[i]
            info = ctx.mol_info[(ds, mid)]
            tkeys = info["truth_keys"]
            is_c3 = stratum in BAC.CLASS3_STRATA
            if en <= st:
                mol_entries.append({
                    "ds": ds, "mid": mid, "stratum": stratum, "tkeys": tkeys,
                    "base_merged": [], "vouched_rows": [], "vouched_probs": np.zeros(0, dtype=np.float64),
                    "base_mrr": 0.0, "base_top1_key": "",
                })
                continue

            tot_m = tot_arr[st:en]
            frank_m = frank_arr[st:en]
            lib_m = lib_arr[st:en]
            cut_m = cut_arr[st:en]
            mol0 = np.zeros(en - st, dtype=np.int64)
            perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
            is_promoted = bool(prom.any())

            top_perm = perm[: BAC.CUT]
            sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
            sp_all_m = df_m["sp_all"].to_numpy(dtype=np.float64)
            f_m = df_m["formula"].to_numpy(dtype=np.float64)
            fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
            prior_m = df_m["prior"].to_numpy(dtype=np.float64)
            sl_m = df_m["in_shortlist"].to_numpy(dtype=bool)
            keys_m_all = df_m["key"].astype(str).to_numpy()
            smiles_m_all = df_m["smiles"].astype(str).to_numpy()
            gl_m_all = df_m["glacier_v2"].to_numpy(dtype=np.float64)
            rk_m_all = df_m["cos_ens4"].to_numpy(dtype=np.float64)
            fl1_m_all = df_m["flare_v1"].to_numpy(dtype=np.float64)
            fl2_m_all = df_m["flare_v2"].to_numpy(dtype=np.float64)
            ice_m_all = df_m["iceberg_bf"].to_numpy(dtype=np.float64)

            known_rows: list[dict[str, Any]] = []
            fk_to_f: dict[int, tuple[float, int]] = {}
            for rnk, idx in enumerate(top_perm, start=1):
                ii = int(idx)
                fki = int(fk_m[ii])
                if fki not in fk_to_f:
                    fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
                known_rows.append({
                    "molecule_id": mid,
                    "key": str(keys_m_all[ii]),
                    "rank": rnk,
                    "score": float(tot_m[ii]),
                    "sp_plus_f": float(sp_f_m[ii]),
                    "prior": float(prior_m[ii]),
                    "formula_key": fki,
                    "formula_rank": int(frank_m[ii]),
                    "promoted": bool(prom[ii]),
                    "is_generated": False,
                    "source": "index",
                })
            default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)

            k_sp_vals = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
            k_f2_vals = [float(fl2_m_all[int(idx)]) for idx in top_perm if math.isfinite(float(fl2_m_all[int(idx)]))]
            k_g2_vals = [float(gl_m_all[int(idx)]) for idx in top_perm if math.isfinite(float(gl_m_all[int(idx)]))]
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
            if stratum == "Class2B_unannot":
                parent_excl |= set(tkeys)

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
                surv_smis = [str(smiles_m_all[int(idx)]) for idx in top_perm[:10]]

            def _filter_gen(rows_in: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
                if not rows_in:
                    return []
                if stratum == "Class3B_cluster":
                    return BAD.filter_generated_by_parent_exclusion(
                        rows_in,
                        parent_excl,
                        strict_tier3b=True,
                        deleted_seed_ranks=del_ranks,
                        surviving_top_seed_smiles=surv_smis,
                        fp_cache=ctx._fp_cache,
                    )
                return BAD.filter_generated_by_parent_exclusion(rows_in, parent_excl)

            raw_novs = ctx.reach_novels.get((ds, f"{mode_tag}_{cond_tag}", mid), ())
            filt_novs = _filter_gen(raw_novs)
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
                probs = spec_v1.predict_proba(X1)
                if spec_sh is not None:
                    Xsh = LIR.extract_pool_features(novels, known_ctx, schema=spec_sh.feature_schema)
                    w_sh = float(spec.deep_reach_shift_blend_weight)
                    probs = (1.0 - w_sh) * probs + w_sh * spec_sh.predict_proba(Xsh)
                base_merged = LIR.admit_specialist_candidates(known_rows, novels, probs, policy, top_k=BAC.CUT)
            else:
                base_merged = list(known_rows)

            b_keys = [str(r["key"]) for r in base_merged]
            mrr_b = BAC._mrr_at_k(b_keys, tkeys, k=BAC.CUT)
            base_mrr[i] = mrr_b

            # Build vouch-eligible unannotated shortlisted DB rows (rank >= vouch_min_base_rank, !promoted)
            vouched_rows: list[dict[str, Any]] = []
            vouched_probs = np.zeros(0, dtype=np.float64)
            if not is_promoted:
                # Base rank map across all ranked rows (1-indexed)
                protected_top = {str(keys_m_all[int(idx)]) for idx in perm[: vouch_min_base_rank - 1]}
                masked_keys = tkeys if stratum == "Class2B_unannot" else None
                raw_v_all = vouch_cache.get((ds, mid), ())
                if raw_v_all:
                    filt_v = _filter_gen(raw_v_all)
                    if filt_v:
                        # Map key -> row index in df_m for shortlisted unannotated keys below top-(min_base_rank-1)
                        key_to_row: dict[str, int] = {}
                        for rnk_pos, idx in enumerate(perm, start=1):
                            ii = int(idx)
                            if not sl_m[ii]:
                                continue
                            ks = str(keys_m_all[ii])
                            if ks in protected_top or rnk_pos < vouch_min_base_rank:
                                continue
                            if BAC._is_key_annotated(ks, ctx.flags_by_key, masked_keys=masked_keys):
                                continue
                            key_to_row[ks] = ii

                        for vr in filt_v:
                            vk = str(vr["key"])
                            ii = key_to_row.get(vk)
                            if ii is None:
                                continue
                            sp_n = float(sp_all_m[ii])
                            if not math.isfinite(sp_n):
                                continue
                            f_v = float(f_m[ii])
                            v_rec = {
                                **vr,
                                "molecule_id": mid,
                                "key": vk,
                                "smiles": str(smiles_m_all[ii]),
                                "formula_key": int(fk_m[ii]),
                                "formula_rank": int(frank_m[ii]),
                                "formula": f_v,
                                "sp_neural": sp_n,
                                "sp_plus_f": sp_n + f_v,
                                "glacier_v2": float(gl_m_all[ii]),
                                "rk_v": float(rk_m_all[ii]),
                                "flare_v1": float(fl1_m_all[ii]),
                                "flare_v2": float(fl2_m_all[ii]),
                                "iceberg_bf": float(ice_m_all[ii]),
                                "is_vouched_db": True,
                            }
                            vouched_rows.append(v_rec)

                        if vouched_rows:
                            Xv1 = LIR.extract_pool_features(vouched_rows, known_ctx, schema=spec_v1.feature_schema)
                            vp = spec_v1.predict_proba(Xv1)
                            if spec_sh is not None:
                                Xvsh = LIR.extract_pool_features(vouched_rows, known_ctx, schema=spec_sh.feature_schema)
                                w_sh = float(spec.deep_reach_shift_blend_weight)
                                vp = (1.0 - w_sh) * vp + w_sh * spec_sh.predict_proba(Xvsh)
                            vouched_probs = vp
                            n_elig_mols_by_stratum[stratum] += 1
                            n_vouch_rows_by_stratum[stratum] += len(vouched_rows)
                            if any(r["key"] in tkeys for r in vouched_rows):
                                n_vouch_hits_truth_by_stratum[stratum] += 1

            mol_entries.append({
                "ds": ds,
                "mid": mid,
                "stratum": stratum,
                "tkeys": tkeys,
                "base_merged": base_merged,
                "vouched_rows": vouched_rows,
                "vouched_probs": vouched_probs,
                "base_mrr": float(mrr_b),
                "base_top1_key": b_keys[0] if b_keys else "",
            })

        board_states.append({
            "board_id": b_idx,
            "mol_entries": mol_entries,
            "base_mrr": base_mrr,
            "strata": strata_arr,
            "mol_keys": [f"{d}:{m}" for d, m in mol_pairs],
            "cluster_ids": cluster_ids,
        })
        all_base_mrr.append(base_mrr)
        all_strata.extend(strata_arr)
        all_mol_keys.extend([f"{d}:{m}" for d, m in mol_pairs])
        all_cluster_ids.extend(cluster_ids)

    base_summary = {
        "base_mrr_all": np.concatenate(all_base_mrr),
        "strata_all": all_strata,
        "mol_keys_all": all_mol_keys,
        "cluster_ids_all": all_cluster_ids,
        "n_elig_mols_by_stratum": n_elig_mols_by_stratum,
        "n_vouch_rows_by_stratum": n_vouch_rows_by_stratum,
        "n_vouch_hits_truth_by_stratum": n_vouch_hits_truth_by_stratum,
        "bdn_pairs": bdn_pairs,
    }
    return board_states, base_summary


def evaluate_vouch_config(
    board_states: list[dict[str, Any]],
    cfg: Mapping[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Evaluate one T13 vouch config across all 20 precomputed boards."""
    p_thr = float(cfg["vouch_prob_threshold"])
    min_pl = int(cfg["vouch_min_place"])
    margin = float(cfg["vouch_slot_margin"])
    kmax = int(cfg["vouch_kmax"])
    pg_only = bool(cfg.get("parent_grounded_only", False))
    regio_margin = cfg.get("vouch_regio_slot_margin", 2.5)
    t2_prob = cfg.get("vouch_tier2_prob")
    t3_prob = cfg.get("vouch_tier3_prob")
    t2_margin = float(cfg.get("vouch_tier2_margin", 1.5))
    t1_prob = cfg.get("vouch_tier1_prob")
    t1_margin = float(cfg.get("vouch_tier1_margin", 1.5))
    t1_req_parent = bool(cfg.get("vouch_tier1_require_parent", True))

    cand_mrr_list: list[np.ndarray] = []
    n_top1_changes = 0
    n_top1_harms = 0
    n_dup_violations = 0
    n_promoted_by_stratum: dict[str, int] = {s: 0 for s in BAC.STRATA}
    n_helped_by_stratum: dict[str, int] = {s: 0 for s in BAC.STRATA}
    n_harmed_by_stratum: dict[str, int] = {s: 0 for s in BAC.STRATA}

    for bs in board_states:
        entries = bs["mol_entries"]
        mrr_b = np.zeros(len(entries), dtype=np.float64)
        for i, e in enumerate(entries):
            vr = e["vouched_rows"]
            vp = e["vouched_probs"]
            if not vr:
                mrr_b[i] = e["base_mrr"]
                continue
            if pg_only:
                keep_idx = [j for j, r in enumerate(vr) if _is_parent_grounded(r)]
                if not keep_idx:
                    mrr_b[i] = e["base_mrr"]
                    continue
                vr = [vr[j] for j in keep_idx]
                vp = vp[keep_idx]

            out = DRS.admit_vouched_db_candidates(
                e["base_merged"],
                vr,
                vp,
                vouch_prob_threshold=p_thr,
                vouch_min_place=min_pl,
                vouch_slot_margin=margin,
                vouch_kmax=kmax,
                vouch_tier2_prob=t2_prob,
                vouch_tier3_prob=t3_prob,
                vouch_tier2_margin=t2_margin,
                vouch_tier1_prob=t1_prob,
                vouch_tier1_margin=t1_margin,
                vouch_tier1_require_parent=t1_req_parent,
                vouch_regio_slot_margin=regio_margin,
                top_k=BAC.CUT,
            )
            fkeys = [str(r["key"]) for r in out]
            if len(set(fkeys)) != len(fkeys):
                n_dup_violations += 1
            if fkeys and e["base_top1_key"] and fkeys[0] != e["base_top1_key"]:
                n_top1_changes += 1
                if e["base_top1_key"] in e["tkeys"] and fkeys[0] not in e["tkeys"]:
                    n_top1_harms += 1

            m_new = BAC._mrr_at_k(fkeys, e["tkeys"], k=BAC.CUT)
            mrr_b[i] = m_new
            st = e["stratum"]
            if any(r.get("is_vouched_db") for r in out):
                n_promoted_by_stratum[st] += 1
            if m_new > e["base_mrr"] + 1e-12:
                n_helped_by_stratum[st] += 1
            elif m_new < e["base_mrr"] - 1e-12:
                n_harmed_by_stratum[st] += 1

        cand_mrr_list.append(mrr_b)

    stats = {
        "n_top1_changes": int(n_top1_changes),
        "n_top1_harms": int(n_top1_harms),
        "H_top1": round(float(n_top1_harms) / max(1, sum(len(bs["mol_entries"]) for bs in board_states)), 6),
        "n_dup_violations": int(n_dup_violations),
        "n_promoted_by_stratum": n_promoted_by_stratum,
        "n_helped_by_stratum": n_helped_by_stratum,
        "n_harmed_by_stratum": n_harmed_by_stratum,
    }
    return np.concatenate(cand_mrr_list), stats


DEFAULT_BOARD_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.20,
    "Class2A_coconut": 0.22,
    "Class2B_unannot": 0.20,
    "Class3A_1hop": 0.23,
    "Class3B_cluster": 0.15,
}
M6_BOARD_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.340,
    "Class2A_coconut": 0.181,
    "Class2B_unannot": 0.115,
    "Class3A_1hop": 0.221,
    "Class3B_cluster": 0.144,
}


def weighted_cluster_paired_bootstrap(
    cand_mrr: np.ndarray,
    base_mrr: np.ndarray,
    strata: Sequence[str],
    cluster_ids: Sequence[str],
    weights: Mapping[str, float],
    *,
    n_boot: int = 2000,
    seed: int = BAC.BASE_SEED,
) -> dict[str, float]:
    """Molecule-cluster paired bootstrap for a weighted combination of board strata."""
    st_arr = np.asarray(strata)
    cl_arr = np.asarray(cluster_ids)
    w_norm = {s: float(weights[s]) for s in BAC.STRATA}
    w_sum = sum(w_norm.values())
    w_norm = {s: v / w_sum for s, v in w_norm.items()}

    # Point estimate
    point_c = 0.0
    point_b = 0.0
    for s in BAC.STRATA:
        m = st_arr == s
        if m.any():
            point_c += w_norm[s] * float(np.mean(cand_mrr[m]))
            point_b += w_norm[s] * float(np.mean(base_mrr[m]))
    point_d = point_c - point_b

    # Pre-aggregate per cluster x stratum sums & counts for fast exact cluster bootstrap
    uniq_cl, inv_cl = np.unique(cl_arr, return_inverse=True)
    n_cl = len(uniq_cl)
    diff_arr = cand_mrr - base_mrr
    s_sum = np.zeros((len(BAC.STRATA), n_cl), dtype=np.float64)
    s_cnt = np.zeros((len(BAC.STRATA), n_cl), dtype=np.float64)
    w_vec = np.array([w_norm[s] for s in BAC.STRATA], dtype=np.float64)
    for si, s in enumerate(BAC.STRATA):
        m = st_arr == s
        if m.any():
            np.add.at(s_sum[si], inv_cl[m], diff_arr[m])
            np.add.at(s_cnt[si], inv_cl[m], 1.0)

    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, n_cl, size=n_cl)
        num = s_sum[:, pick].sum(axis=1)
        den = np.maximum(s_cnt[:, pick].sum(axis=1), 1.0)
        boot[b] = float(np.dot(w_vec, num / den))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "cand": round(point_c, 6),
        "base": round(point_b, 6),
        "delta": round(point_d, 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "n_clusters": int(n_cl),
    }


def summarize_paired(
    cand_mrr: np.ndarray,
    base_mrr: np.ndarray,
    strata: Sequence[str],
    cluster_ids: Sequence[str],
    *,
    n_boot: int = 2000,
) -> dict[str, Any]:
    ov = BAC.molecule_cluster_paired_bootstrap(cand_mrr, base_mrr, cluster_ids, n_boot=n_boot)
    ov_m6 = weighted_cluster_paired_bootstrap(cand_mrr, base_mrr, strata, cluster_ids, M6_BOARD_WEIGHTS, n_boot=n_boot)
    st_arr = np.asarray(strata)
    by_s: dict[str, Any] = {}
    for s in BAC.STRATA:
        mask = st_arr == s
        if not mask.any():
            continue
        by_s[s] = BAC.molecule_cluster_paired_bootstrap(
            cand_mrr[mask], base_mrr[mask], [cluster_ids[i] for i in np.flatnonzero(mask)], n_boot=n_boot
        )
    return {
        "overall": ov,
        "overall_m6_weights": ov_m6,
        "by_stratum": by_s,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev_2_3", "sealed_1_3"), default="dev_2_3")
    ap.add_argument("--sealed-confirm-locked", action="store_true")
    ap.add_argument("--locked-config-json", type=str, default=None)
    ap.add_argument("--cache-dir", type=Path, default=OUT / "w14_t13_vouch_cache")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    BAD.validate_split_lock(args.split, sealed_confirm_locked=args.sealed_confirm_locked)
    if args.split == "sealed_1_3" and not args.locked_config_json:
        raise SystemExit("sealed_1_3 requires --locked-config-json (NEVER sweep on sealed_1_3)!")

    t0 = time.time()
    spec = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    manifest_full = pd.read_parquet(INPUTS / "eval_boardsim_ac/timstof_np_expanded.parquet")
    BAD.assert_no_casmi(manifest_full["dataset"].unique().tolist())
    manifest_df = BAD.filter_manifest_by_split(
        manifest_full, split=args.split, sealed_confirm_locked=args.sealed_confirm_locked
    )
    boards = BAC.sample_virtual_boards(
        manifest_df, n_boards=BAC.DEFAULT_N_BOARDS, board_size=BAC.DEFAULT_BOARD_SIZE, base_seed=BAC.BASE_SEED
    )
    ctx = BAC.BoardSimContext(
        manifest_df,
        cache_dir=OUT / "boardsim_ctx_cache",
        tau_cluster=BAD.DEFAULT_TAU_CLUSTER,
        log=_log,
    )
    datasets = sorted(manifest_df[manifest_df["in_primary_pool"]]["dataset"].astype(str).unique().tolist())
    vouch_cache = _load_vouch_cache(args.cache_dir, args.split, datasets, mode="noref")

    _log(f"Preparing coupled Stages 1-5 on split={args.split} ({len(boards)} boards x {BAC.DEFAULT_BOARD_SIZE} mols)...")
    board_states, base_sum = prepare_boardsim_post_stage5(ctx, boards, spec, vouch_cache)

    # Bit-exact parity check against BAC.evaluate_board on board 0!
    ref_b0 = BAC.evaluate_board(
        ctx, boards[0], spec, tau_cluster=BAD.DEFAULT_TAU_CLUSTER, precomputed_bdn_pairs=base_sum["bdn_pairs"]
    )
    max_diff_b0 = float(np.max(np.abs(ref_b0["mrr"] - board_states[0]["base_mrr"])))
    _log(f"Bit-exact parity check vs BAC.evaluate_board (board 0): max_abs_diff = {max_diff_b0:.2e}")
    assert max_diff_b0 == 0.0, f"Parity mismatch vs BAC.evaluate_board: {max_diff_b0}"

    base_mrr = base_sum["base_mrr_all"]
    strata_all = base_sum["strata_all"]
    mol_keys_all = base_sum["mol_keys_all"]
    cluster_ids_all = base_sum["cluster_ids_all"]

    if args.split == "sealed_1_3":
        locked_cfg = json.loads(args.locked_config_json)
        cand_mrr, st = evaluate_vouch_config(board_states, locked_cfg)
        if locked_cfg.get("vouch_tier1_prob") is None:
            assert st["n_top1_changes"] == 0, f"Place-1 lock violated: {st['n_top1_changes']}"
        assert st["n_dup_violations"] == 0, f"Duplicate key violation: {st['n_dup_violations']}"
        paired = summarize_paired(cand_mrr, base_mrr, strata_all, cluster_ids_all, n_boot=2000)
        report = {
            "split": "sealed_1_3",
            "baseline_profile": spec.name,
            "locked_config": locked_cfg,
            "parity_max_abs_diff_b0": max_diff_b0,
            "vouch_diagnostics": {
                "n_elig_mols_by_stratum": base_sum["n_elig_mols_by_stratum"],
                "n_vouch_rows_by_stratum": base_sum["n_vouch_rows_by_stratum"],
                "n_vouch_hits_truth_by_stratum": base_sum["n_vouch_hits_truth_by_stratum"],
                **st,
            },
            "paired": paired,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        _log(f"Wrote locked sealed_1_3 report to {args.out_json}")
        return 0

    # Build fold map (folds 0..4 strictly from dev04_cube/molecules.parquet)
    m_cube = pd.read_parquet(INPUTS / "dev04_cube/molecules.parquet", columns=["dataset", "molecule_id", "fold", "is_dev04"])
    m_cube = m_cube[m_cube["is_dev04"].astype(bool) & (m_cube["fold"].astype(str) != "external_check")]
    fold_map = {f"{r.dataset}:{r.molecule_id}": int(r.fold) for r in m_cube.itertuples(index=False)}
    folds_all = np.array([fold_map[mk] for mk in mol_keys_all], dtype=np.int64)

    # Arm 1: Conservative Place 2+ (H_top1 == 0.0000 exact, vouch_tier1_prob=None)
    grid_p2: list[dict[str, Any]] = []
    for min_pl in (2, 3, 4):
        for p_thr in (0.08, 0.12, 0.25, 0.45):
            for margin in (0.0, 0.5, 1.0):
                for pg_only in (False, True):
                    grid_p2.append({
                        "arm": "place2_locked",
                        "vouch_min_place": min_pl,
                        "vouch_prob_threshold": p_thr,
                        "vouch_slot_margin": margin,
                        "vouch_kmax": 2,
                        "vouch_tier1_prob": None,
                        "parent_grounded_only": pg_only,
                        "vouch_regio_slot_margin": 2.5,
                    })

    # Arm 2: Place-1-unlocked (vouch_tier1_prob enabled on !promoted parent-grounded candidates)
    grid_p1: list[dict[str, Any]] = []
    for t1_p in (0.12, 0.25, 0.45, 0.65, 0.80):
        for t1_m in (0.0, 0.5, 1.0, 1.5, 2.0):
            for p_thr in (0.08, 0.12, 0.25):
                for margin in (0.0, 0.5):
                    if t1_p < p_thr:
                        continue
                    grid_p1.append({
                        "arm": "place1_unlocked",
                        "vouch_min_place": 2,
                        "vouch_prob_threshold": p_thr,
                        "vouch_slot_margin": margin,
                        "vouch_kmax": 2,
                        "vouch_tier1_prob": t1_p,
                        "vouch_tier1_margin": t1_m,
                        "vouch_tier1_require_parent": True,
                        "parent_grounded_only": True,
                        "vouch_regio_slot_margin": 2.5,
                    })

    def _run_arm_oof(arm_name: str, arm_grid: list[dict[str, Any]], require_zero_top1: bool) -> dict[str, Any]:
        _log(f"[{arm_name}] Evaluating {len(arm_grid)} configs on dev_2_3 (5-fold nested OOF)...")
        st_arr = np.asarray(strata_all)
        mrrs: list[np.ndarray] = []
        sums: list[dict[str, Any]] = []
        for ci, cfg in enumerate(arm_grid):
            cm, st = evaluate_vouch_config(board_states, cfg)
            if require_zero_top1:
                assert st["n_top1_changes"] == 0, f"Place-1 lock violated on {arm_name} cfg {ci}"
            assert st["n_dup_violations"] == 0, f"Duplicate violation on {arm_name} cfg {ci}"
            mrrs.append(cm)
            c2b_d = float(np.mean(cm[st_arr == "Class2B_unannot"] - base_mrr[st_arr == "Class2B_unannot"]))
            c2a_d = float(np.mean(cm[st_arr == "Class2A_coconut"] - base_mrr[st_arr == "Class2A_coconut"]))
            c3a_d = float(np.mean(cm[st_arr == "Class3A_1hop"] - base_mrr[st_arr == "Class3A_1hop"]))
            c3b_d = float(np.mean(cm[st_arr == "Class3B_cluster"] - base_mrr[st_arr == "Class3B_cluster"]))
            c1_d = float(np.mean(cm[st_arr == "Class1_twins"] - base_mrr[st_arr == "Class1_twins"]))
            ov_d = float(np.mean(cm - base_mrr))
            m6_d = (
                M6_BOARD_WEIGHTS["Class1_twins"] * c1_d
                + M6_BOARD_WEIGHTS["Class2A_coconut"] * c2a_d
                + M6_BOARD_WEIGHTS["Class2B_unannot"] * c2b_d
                + M6_BOARD_WEIGHTS["Class3A_1hop"] * c3a_d
                + M6_BOARD_WEIGHTS["Class3B_cluster"] * c3b_d
            ) / sum(M6_BOARD_WEIGHTS.values())
            sums.append({
                "idx": ci,
                "config": cfg,
                "delta_overall": round(ov_d, 6),
                "delta_overall_m6": round(m6_d, 6),
                "delta_Class2B": round(c2b_d, 6),
                "delta_Class2A": round(c2a_d, 6),
                "delta_Class3A": round(c3a_d, 6),
                "delta_Class3B": round(c3b_d, 6),
                "H_top1": st["H_top1"],
                "n_top1_changes": st["n_top1_changes"],
                "n_top1_harms": st["n_top1_harms"],
                "n_dup_violations": st["n_dup_violations"],
                "n_promoted_by_stratum": st["n_promoted_by_stratum"],
                "n_helped_by_stratum": st["n_helped_by_stratum"],
                "n_harmed_by_stratum": st["n_harmed_by_stratum"],
            })

        oof_mrr = base_mrr.copy()
        oof_picks: list[dict[str, Any]] = []
        for f in range(5):
            tr = folds_all != f
            te = folds_all == f
            best_ci: int | None = None
            best_score = 0.0
            for ci, cm in enumerate(mrrs):
                tr_ov = float(np.mean((cm - base_mrr)[tr]))
                tr_c2a = float(np.mean((cm - base_mrr)[tr & (st_arr == "Class2A_coconut")]))
                tr_c3a = float(np.mean((cm - base_mrr)[tr & (st_arr == "Class3A_1hop")]))
                tr_c3b = float(np.mean((cm - base_mrr)[tr & (st_arr == "Class3B_cluster")]))
                if require_zero_top1 and (tr_c2a < -0.0005 or tr_c3a < -0.0005 or tr_c3b < -0.0005):
                    continue
                if tr_ov > best_score:
                    best_score = tr_ov
                    best_ci = ci
            if best_ci is not None:
                oof_mrr[te] = mrrs[best_ci][te]
            oof_picks.append({
                "fold": f,
                "picked_idx": best_ci,
                "picked_config": arm_grid[best_ci] if best_ci is not None else None,
                "train_delta_overall": round(best_score, 6),
            })

        oof_paired = summarize_paired(oof_mrr, base_mrr, strata_all, cluster_ids_all, n_boot=2000)
        sorted_sums = sorted(sums, key=lambda x: (x["delta_overall"], x["delta_overall_m6"]), reverse=True)
        top5 = []
        for item in sorted_sums[:5]:
            top5.append({
                **item,
                "paired": summarize_paired(mrrs[item["idx"]], base_mrr, strata_all, cluster_ids_all, n_boot=2000),
            })
        _log(
            f"[{arm_name}] 5-fold OOF dev_2_3: "
            f"def={oof_paired['overall']['delta']:+.4f} [{oof_paired['overall']['ci_lo']:+.4f}, {oof_paired['overall']['ci_hi']:+.4f}] | "
            f"M6={oof_paired['overall_m6_weights']['delta']:+.4f} [{oof_paired['overall_m6_weights']['ci_lo']:+.4f}, {oof_paired['overall_m6_weights']['ci_hi']:+.4f}] | "
            f"C2B={oof_paired['by_stratum']['Class2B_unannot']['delta']:+.4f} [{oof_paired['by_stratum']['Class2B_unannot']['ci_lo']:+.4f}, {oof_paired['by_stratum']['Class2B_unannot']['ci_hi']:+.4f}] | "
            f"C2A={oof_paired['by_stratum']['Class2A_coconut']['delta']:+.4f}"
        )
        return {
            "nested_oof_5fold": {"picks": oof_picks, "paired": oof_paired},
            "top5_configs": top5,
            "all_grid_configs": sums,
        }

    arm_p2 = _run_arm_oof("place2_locked", grid_p2, require_zero_top1=True)
    arm_p1 = _run_arm_oof("place1_unlocked", grid_p1, require_zero_top1=False)

    report = {
        "split": "dev_2_3",
        "baseline_profile": spec.name,
        "parity_max_abs_diff_b0": max_diff_b0,
        "vouch_diagnostics": {
            "n_elig_mols_by_stratum": base_sum["n_elig_mols_by_stratum"],
            "n_vouch_rows_by_stratum": base_sum["n_vouch_rows_by_stratum"],
            "n_vouch_hits_truth_by_stratum": base_sum["n_vouch_hits_truth_by_stratum"],
        },
        "arm_place2_locked": arm_p2,
        "arm_place1_unlocked": arm_p1,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote dev_2_3 report to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
