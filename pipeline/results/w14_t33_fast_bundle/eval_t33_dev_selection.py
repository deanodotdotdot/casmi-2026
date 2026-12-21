"""Wave 14 T33 (`w14-fast-bundle`) DEV-ONLY Profile Selection (`dev_2_3` + `dev04`).

STRICT LOCKS:
  - ZERO `sealed_1_3` reads (`split="dev_2_3"` hard-enforced).
  - ZERO CASMI reads (`assert_no_casmi` hard-enforced).
  - Evaluates the complete stacked 4-upgrade bundle (`T07 + T08 + T27 + T15`):
    1. Compares `(w_base=0.015, w_pub=0.25)` vs `(w_base=0.02, w_pub=0.35)` on `dev_2_3`.
    2. Compares `w14_fast_armA` (T15 Arm A, `H_top1 == 0`) vs `w14_fast_armB` (T15 Arm B,
       Section 6.1 Place-1-unlocked, `protect_library_hits=True`) on BOTH:
       - `boardsim_ac dev_2_3` (default + M6 weights, C1/C2A/C2B/C3A/C3B, H_top1, promoted flips)
       - `dev04` (`enveda_0_4 + timsbench` Section 6.1 Joint `0.635*dCondA + 0.365*dCondB`,
         plus `np_0_4`, `gnps_0_4`, `dev_pubchem_only`, `H_top1`, promoted Cond A/B protection).
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import library_match as LM  # noqa: E402
from pipeline.isomer_rank import local_isomer_reranker as LIR  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank import specialist_multicond as SMC  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra, resolve  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.w14_t15_multicond_specialist import run_t15_multicond_specialist as T15R  # noqa: E402
from pipeline.subformula_ranker.conditional_blend import blend_from_raw_w13c1  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
T07_SCORES_PQ = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
OLD_SCORES_PQ = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
EXTLIB_0ISO_PQ = INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet"
ARMA_DIR = INPUTS / "w14_t15_multicond_specialist" / "specialist_v3_armA_htop1_zero_nonsealed"
ARMB_DIR = INPUTS / "w14_t15_multicond_specialist" / "specialist_v3_armB_place1_unlocked_nonsealed"
SHIPPED_SP_DIR = INPUTS / "track2_reach_v3_placement" / "production_specialist_live_tiered"
SHIFT_SP_DIR = INPUTS / "track2_w12_idea36_parent_shift" / "production_specialist_v1_shift"

M6_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.340 / 1.001,
    "Class2A_coconut": 0.181 / 1.001,
    "Class2B_unannot": 0.115 / 1.001,
    "Class3A_1hop": 0.221 / 1.001,
    "Class3B_cluster": 0.144 / 1.001,
}
DEFAULT_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.20,
    "Class2A_coconut": 0.22,
    "Class2B_unannot": 0.20,
    "Class3A_1hop": 0.23,
    "Class3B_cluster": 0.15,
}
CUT = 25


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_w13c1_map(pq_path: Path) -> dict[tuple[str, str, str], tuple[float, float]]:
    df = pq.read_table(pq_path, columns=["dataset", "molecule_id", "key", "h2", "h1_bce"]).to_pandas()
    BAD.assert_no_casmi(df["dataset"].unique().tolist())
    out: dict[tuple[str, str, str], tuple[float, float]] = {}
    for ds, mid, k, h2, h1 in zip(
        df["dataset"].astype(str),
        df["molecule_id"].astype(str),
        df["key"].astype(str),
        df["h2"].to_numpy(dtype=np.float64),
        df["h1_bce"].to_numpy(dtype=np.float64),
    ):
        out[(ds, mid, k)] = (float(h2), float(h1))
    return out


def _attach_w13c1_to_ctx(ctx: BAC.BoardSimContext, score_map: Mapping[tuple[str, str, str], tuple[float, float]]) -> None:
    for (ds, mid), df_m in ctx.mol_cands.items():
        if df_m.empty:
            continue
        keys = df_m["key"].astype(str).tolist()
        h2 = np.full(len(keys), np.nan, dtype=np.float64)
        h1 = np.full(len(keys), np.nan, dtype=np.float64)
        for i, k in enumerate(keys):
            hit = score_map.get((ds, mid, k))
            if hit is not None:
                h2[i], h1[i] = hit
        df_m["w13c1_h2"] = h2
        df_m["w13c1_h1_bce"] = h1


def _compute_extlib_map_for_molecules(
    ext_ref: Reference,
    mol_cand_map: Mapping[tuple[str, str], pd.DataFrame],
    *,
    cutoff: float = 0.82,
    min_matched: int = 4,
) -> dict[tuple[str, str], dict[str, float]]:
    """Precompute T27 0-isomer external library scores per `(ds, mid)` -> `{key: sim}` (sim >= cutoff)."""
    by_ds: dict[str, list[str]] = {}
    for ds, mid in mol_cand_map:
        BAD.assert_no_casmi([ds])
        by_ds.setdefault(ds, []).append(mid)

    out: dict[tuple[str, str], dict[str, float]] = {}
    for ds, mids in sorted(by_ds.items()):
        mids_s = sorted(set(mids))
        sp_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra"
        if not sp_path.exists():
            continue
        sp = read_spectra(resolve(sp_path), mids_s)
        mol_idx_list: list[int] = []
        keys_list: list[str] = []
        for mi, mid in enumerate(mids_s):
            df_m = mol_cand_map.get((ds, mid))
            if df_m is None or df_m.empty:
                continue
            ks = df_m["key"].astype(str).tolist()
            mol_idx_list.extend([mi] * len(ks))
            keys_list.extend(ks)
        if not keys_list:
            continue
        mol_arr = np.asarray(mol_idx_list, dtype=np.int64)
        ext_kidx = ext_ref.key_index(keys_list)
        if not (ext_kidx >= 0).any():
            continue
        lib_ext, _, _, _ = LM.library_matches(
            ext_ref,
            mol_arr,
            ext_kidx,
            sp,
            None,
            log=lambda *a: None,
            metric="entropy",
            cross_adduct=True,
            below_precursor=BELOW_PRECURSOR,
            min_matched_peaks=min_matched,
            adduct_floor=0.45,
            polarity_blend=0.75,
            min_linear_cosine=0.5,
        )
        hits = np.flatnonzero(np.isfinite(lib_ext) & (lib_ext >= float(cutoff)))
        for idx in hits:
            pair = (ds, mids_s[int(mol_arr[idx])])
            k = keys_list[int(idx)]
            v = float(lib_ext[idx])
            prev = out.setdefault(pair, {}).get(k, -1.0)
            if v > prev:
                out[pair][k] = v
    return out


def _apply_extlib_to_mol_lib(
    df_m: pd.DataFrame,
    lib_m: np.ndarray,
    cut_m: np.ndarray,
    ext_hits: Mapping[str, float] | None,
    *,
    ext_cutoff: float = 0.82,
) -> tuple[np.ndarray, np.ndarray]:
    """T27 semantics: ONLY fire on molecules with zero primary-library promotion."""
    if not ext_hits or df_m.empty:
        return lib_m, cut_m
    if bool((np.isfinite(lib_m) & (lib_m >= cut_m)).any()):
        return lib_m, cut_m
    lib_out = lib_m.copy()
    cut_out = cut_m.copy()
    keys = df_m["key"].astype(str).tolist()
    changed = False
    for i, k in enumerate(keys):
        v = ext_hits.get(k)
        if v is not None and v >= ext_cutoff:
            lib_out[i] = max(float(lib_out[i]) if math.isfinite(float(lib_out[i])) else -1.0, float(v))
            cut_out[i] = min(float(cut_out[i]), float(ext_cutoff))
            changed = True
    return (lib_out, cut_out) if changed else (lib_m, cut_m)


def _precompute_boardsim_with_t27(
    ctx: BAC.BoardSimContext,
    boards: Sequence[pd.DataFrame],
    spec: BAC.ProfileSpec,
    extlib_map: Mapping[tuple[str, str], Mapping[str, float]] | None,
    *,
    ext_cutoff: float = 0.82,
    precomputed_bdn: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run exact Stages 1-4 of boardsim_ac (with optional T27 gap-fill on unpromoted mols)."""
    if precomputed_bdn is None:
        precomputed_bdn = {}
    out_boards: list[dict[str, Any]] = []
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
            df_m, excl = BAC._prepare_molecule_stage1_stage2(ctx, ds, mid, stratum, spec)
            dfs.append(df_m)
            exclusions.append(excl)
            is_twins = stratum == "Class1_twins"
            is_light = ctx.mol_info[(ds, mid)]["is_light_le348"]
            lib_m, cut_m = BAC._library_scores_and_cutoff(df_m, spec, is_twins=is_twins, is_light_le348=is_light)
            if extlib_map is not None:
                lib_m, cut_m = _apply_extlib_to_mol_lib(df_m, lib_m, cut_m, extlib_map.get((ds, mid)), ext_cutoff=ext_cutoff)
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
            board_id = int(board_df["board_id"].iat[0]) if "board_id" in board_df.columns else b_idx
            bkey = f"board_{board_id}"
            if bkey not in precomputed_bdn:
                precomputed_bdn[bkey] = BDN.compute_batch_pairs(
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
                precomputed_batch_pairs={"__all__": precomputed_bdn[bkey]},
            )

        recs: list[dict[str, Any]] = []
        for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
            st, en = int(offsets[i]), int(offsets[i + 1])
            df_m = dfs[i]
            info = ctx.mol_info[(ds, mid)]
            tkeys = info["truth_keys"]
            is_c3 = stratum in BAC.CLASS3_STRATA
            if en <= st:
                recs.append({
                    "ds": ds, "mid": mid, "mol_key": f"{ds}:{mid}", "cluster_id": cluster_ids[i],
                    "stratum": stratum, "tkeys": tkeys, "known_rows": [], "novels": [],
                    "known_ctx_v1": {}, "known_ctx_v3": {}, "is_promoted": False,
                })
                continue

            tot_m = tot_arr[st:en]
            frank_m = frank_arr[st:en]
            lib_m = lib_arr[st:en]
            cut_m = cut_arr[st:en]
            mol0 = np.zeros(en - st, dtype=np.int64)
            perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
            is_promoted = bool(prom.any())
            top_perm = perm[:CUT]

            sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
            f_m = df_m["formula"].to_numpy(dtype=np.float64)
            fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
            prior_m = df_m["prior"].to_numpy(dtype=np.float64)
            gl_m = df_m["glacier_v2"].to_numpy(dtype=np.float64)
            rk_m = df_m["cos_ens4"].to_numpy(dtype=np.float64)
            f1_m = df_m["flare_v1"].to_numpy(dtype=np.float64)
            f2_m = df_m["flare_v2"].to_numpy(dtype=np.float64)

            known_rows: list[dict[str, Any]] = []
            fk_to_f: dict[int, tuple[float, int]] = {}
            for rnk, idx in enumerate(top_perm, start=1):
                ii = int(idx)
                fki = int(fk_m[ii])
                if fki not in fk_to_f:
                    fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
                known_rows.append({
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
                    "glacier_v2": float(gl_m[ii]),
                    "cos_ens4": float(rk_m[ii]),
                    "flare_v1": float(f1_m[ii]),
                    "flare_v2": float(f2_m[ii]),
                })

            default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)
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
                f_val, fr_val = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                nr = dict(g)
                nr["formula"] = f_val
                nr["formula_rank"] = fr_val
                nr["sp_plus_f"] = float(g["sp_neural"]) + f_val
                novels.append(nr)

            k_ctx_v1 = SMC.build_known_context(known_rows, shortlist_df=df_m, include_w13c1=False)
            k_ctx_v3 = SMC.build_known_context(known_rows, shortlist_df=df_m, include_w13c1=True)
            recs.append({
                "ds": ds,
                "mid": mid,
                "mol_key": f"{ds}:{mid}",
                "cluster_id": cluster_ids[i],
                "stratum": stratum,
                "tkeys": tkeys,
                "known_rows": known_rows,
                "novels": novels,
                "known_ctx_v1": k_ctx_v1,
                "known_ctx_v3": k_ctx_v3,
                "is_promoted": is_promoted,
            })
        out_boards.append({"board_id": b_idx, "recs": recs})
    return out_boards


def _eval_stage5_boards(
    pre_boards: Sequence[Mapping[str, Any]],
    *,
    shipped_sp: Any,
    shift_sp: Any,
    shipped_pol: LIR.SpecialistAdmissionPolicy,
    v3_models_by_fold: Mapping[int, SMC.MultiCondSpecialist] | None = None,
    fold_by_pair: Mapping[tuple[str, str], int] | None = None,
    v3_pol: LIR.SpecialistAdmissionPolicy | None = None,
    v3_blend_w: float = 1.0,
    parent_smiles_map: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Score Stage 5 across precomputed boards using STRICTLY out-of-fold v3 models."""
    murcko_cache: dict[str, str] = {}
    obs: list[dict[str, Any]] = []
    for b in pre_boards:
        bid = int(b["board_id"])
        for rec in b["recs"]:
            known_rows = rec["known_rows"]
            novels = rec["novels"]
            tkeys = rec["tkeys"]
            top1_known_hit = bool(known_rows and str(known_rows[0]["key"]) in tkeys)
            mrr_stage4 = 0.0
            for rnk, row in enumerate(known_rows[:CUT], start=1):
                if str(row["key"]) in tkeys:
                    mrr_stage4 = 1.0 / float(rnk)
                    break

            v3_model = None
            if v3_models_by_fold is not None and fold_by_pair is not None:
                pair = (str(rec["ds"]), str(rec["mid"]))
                f_id = fold_by_pair.get(pair)
                if f_id is None:
                    raise KeyError(f"Missing OOF cluster fold for {pair}; refusing in-sample fallback")
                v3_model = v3_models_by_fold[int(f_id)]

            if not known_rows or not novels:
                final_rows = known_rows[:CUT]
            else:
                probs_base = None
                if v3_model is None or v3_blend_w < 1.0:
                    X1 = LIR.extract_pool_features(novels, rec["known_ctx_v1"], schema=LIR.FEATURE_SCHEMA_V1)
                    Xsh = LIR.extract_pool_features(novels, rec["known_ctx_v1"], schema=LIR.FEATURE_SCHEMA_V1_SHIFT)
                    probs_base = 0.5 * shipped_sp.predict_proba(X1) + 0.5 * shift_sp.predict_proba(Xsh)
                if v3_model is not None and v3_pol is not None:
                    k_ctx = rec["known_ctx_v3"]
                    Xv3 = SMC.extract_multicond_features(
                        novels, k_ctx, schema=v3_model.feature_schema,
                        parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache,
                    )
                    pv3 = v3_model.predict_proba(Xv3)
                    probs = v3_blend_w * pv3 + (1.0 - v3_blend_w) * probs_base if (probs_base is not None and v3_blend_w < 1.0) else pv3
                    final_rows = LIR.admit_specialist_candidates(known_rows, novels, probs, v3_pol, top_k=CUT)
                else:
                    assert probs_base is not None
                    final_rows = LIR.admit_specialist_candidates(known_rows, novels, probs_base, shipped_pol, top_k=CUT)

            mrr = 0.0
            for rnk, row in enumerate(final_rows[:CUT], start=1):
                if str(row["key"]) in tkeys:
                    mrr = 1.0 / float(rnk)
                    break
            top1_final_hit = bool(final_rows and str(final_rows[0]["key"]) in tkeys)
            obs.append({
                "board_id": bid,
                "mol_key": rec["mol_key"],
                "cluster_id": rec["cluster_id"],
                "stratum": rec["stratum"],
                "is_promoted": bool(rec["is_promoted"]),
                "mrr": mrr,
                "mrr_stage4": mrr_stage4,
                "top1_known_hit": top1_known_hit,
                "top1_final_hit": top1_final_hit,
                "top1_flipped": bool(top1_known_hit and not top1_final_hit),
            })
    return obs


def _paired_boardsim_stats(
    cand_obs: Sequence[Mapping[str, Any]],
    base_obs: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Compute paired cluster-grouped 95% CIs for Default & M6 weights, per-stratum, H_top1, and promoted safety."""
    assert len(cand_obs) == len(base_obs)
    strata = sorted(DEFAULT_WEIGHTS.keys())
    clusters = sorted({str(o["cluster_id"]) for o in cand_obs})
    c_to_i = {c: i for i, c in enumerate(clusters)}
    n_c = len(clusters)

    # Cluster-level sums and counts per stratum
    c_diff_sum = {s: np.zeros(n_c, dtype=np.float64) for s in strata}
    c_cnt = {s: np.zeros(n_c, dtype=np.float64) for s in strata}
    c_base_sum = {s: np.zeros(n_c, dtype=np.float64) for s in strata}
    c_cand_sum = {s: np.zeros(n_c, dtype=np.float64) for s in strata}

    in_db_strata = set(BAC.IN_DB_STRATA)
    htop1_num = 0
    htop1_den = 0
    prom_top1_flips = 0
    prom_mrr_reg = 0
    prom_stage5_mrr_reg = 0

    for co, bo in zip(cand_obs, base_obs):
        s = str(co["stratum"])
        ci = c_to_i[str(co["cluster_id"])]
        d = float(co["mrr"]) - float(bo["mrr"])
        c_diff_sum[s][ci] += d
        c_base_sum[s][ci] += float(bo["mrr"])
        c_cand_sum[s][ci] += float(co["mrr"])
        c_cnt[s][ci] += 1.0
        if s in in_db_strata:
            htop1_den += 1
            if co["top1_flipped"]:
                htop1_num += 1
        if co["is_promoted"]:
            if co["top1_flipped"]:
                prom_top1_flips += 1
            if d < -1e-12:
                prom_mrr_reg += 1
            if float(co["mrr"]) - float(co.get("mrr_stage4", co["mrr"])) < -1e-12:
                prom_stage5_mrr_reg += 1

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_c, size=(n_boot, n_c))

    def _stratum_pt_ci(s: str) -> dict[str, float]:
        tot_n = float(c_cnt[s].sum())
        pt = float(c_diff_sum[s].sum() / tot_n) if tot_n > 0 else 0.0
        b_num = c_diff_sum[s][boot_idx].sum(axis=1)
        b_den = np.maximum(c_cnt[s][boot_idx].sum(axis=1), 1.0)
        b_vals = b_num / b_den
        lo, hi = np.quantile(b_vals, [0.025, 0.975])
        return {
            "base": round(float(c_base_sum[s].sum() / max(tot_n, 1.0)), 6),
            "cand": round(float(c_cand_sum[s].sum() / max(tot_n, 1.0)), 6),
            "delta": round(pt, 6),
            "ci_low": round(float(lo), 6),
            "ci_high": round(float(hi), 6),
        }

    def _weighted_pt_ci(weights: Mapping[str, float]) -> dict[str, float]:
        pt = 0.0
        b_tot = np.zeros(n_boot, dtype=np.float64)
        base_pt = 0.0
        cand_pt = 0.0
        for s, w in weights.items():
            tot_n = float(c_cnt[s].sum())
            if tot_n > 0:
                pt += w * float(c_diff_sum[s].sum() / tot_n)
                base_pt += w * float(c_base_sum[s].sum() / tot_n)
                cand_pt += w * float(c_cand_sum[s].sum() / tot_n)
            b_num = c_diff_sum[s][boot_idx].sum(axis=1)
            b_den = np.maximum(c_cnt[s][boot_idx].sum(axis=1), 1.0)
            b_tot += w * (b_num / b_den)
        lo, hi = np.quantile(b_tot, [0.025, 0.975])
        return {
            "base": round(base_pt, 6),
            "cand": round(cand_pt, 6),
            "delta": round(pt, 6),
            "ci_low": round(float(lo), 6),
            "ci_high": round(float(hi), 6),
        }

    return {
        "n_clusters": n_c,
        "n_obs": len(cand_obs),
        "default_weighted": _weighted_pt_ci(DEFAULT_WEIGHTS),
        "m6_weighted": _weighted_pt_ci(M6_WEIGHTS),
        "by_stratum": {s: _stratum_pt_ci(s) for s in strata},
        "h_top1_indb": round(-float(htop1_num) / max(htop1_den, 1), 6),
        "h_top1_indb_flips": int(htop1_num),
        "promoted_top1_flips": int(prom_top1_flips),
        "promoted_mrr_regressions": int(prom_mrr_reg),
        "promoted_stage5_mrr_regressions": int(prom_stage5_mrr_reg),
    }


def _eval_dev04_joint_and_slices(
    univ: Mapping[str, Any],
    *,
    w13_map: Mapping[tuple[str, str, str], tuple[float, float]],
    w_base: float,
    w_pub: float,
    cond_mode: str,
    extlib_map: Mapping[tuple[str, str], Mapping[str, float]] | None,
    shipped_sp: Any,
    shift_sp: Any,
    shipped_pol: LIR.SpecialistAdmissionPolicy,
    v3_models_by_fold: Mapping[int, SMC.MultiCondSpecialist] | None,
    fold_by_pair: Mapping[tuple[str, str], int] | None,
    v3_pol: LIR.SpecialistAdmissionPolicy | None,
    v3_blend_w: float,
    ann_keys: set[str],
    parent_smiles_map: Mapping[str, str] | None = None,
) -> dict[str, dict[tuple[str, str], dict[str, Any]]]:
    """Evaluate Cond A (in-DB) and Cond B (LAO) across all dev04 molecules (noref & twins) strictly OOF."""
    murcko_cache: dict[str, str] = {}
    out: dict[str, dict[tuple[str, str], dict[str, Any]]] = {"condA_noref": {}, "condB_noref": {}, "condA_twins": {}, "condB_twins": {}}

    for mode in ("noref", "twins"):
        is_twins = mode == "twins"
        for pair, df_orig in univ["mol_cands"].items():
            ds, mid = pair
            meta = univ["mol_meta"][pair]
            tkeys = meta["truth_keys"]
            df_m = df_orig.copy()
            if df_m.empty:
                continue

            # Apply W13-C1 (T07 + T08) on shortlist
            sl_mask = df_m["in_shortlist"].to_numpy(dtype=bool)
            sl_idx = np.flatnonzero(sl_mask)
            keys = df_m["key"].astype(str).tolist()
            h2_all = np.full(len(df_m), np.nan, dtype=np.float64)
            h1_all = np.full(len(df_m), np.nan, dtype=np.float64)
            for i, k in enumerate(keys):
                hit = w13_map.get((ds, mid, k))
                if hit is not None:
                    h2_all[i], h1_all[i] = hit
            df_m["w13c1_h2"] = h2_all
            df_m["w13c1_h1_bce"] = h1_all

            if len(sl_idx) >= 2 and (w_base > 0.0 or (cond_mode != "uniform" and w_pub > 0.0)):
                tot_sl = df_m["tot_base"].to_numpy(dtype=np.float64)[sl_idx]
                sp_sl = df_m["sp_all"].to_numpy(dtype=np.float64)[sl_idx]
                is_pub_sl = np.array([keys[i] not in ann_keys for i in sl_idx], dtype=bool)
                sp_new, _ = blend_from_raw_w13c1(
                    sp_sl,
                    h2_all[sl_idx],
                    h1_all[sl_idx],
                    np.zeros(len(sl_idx), dtype=np.int64),
                    1,
                    base_score=tot_sl,
                    is_pubchem_only=is_pub_sl,
                    mode=cond_mode,
                    w_base=w_base,
                    w_pub=w_pub,
                    h1_frac=0.25,
                )
                delta = sp_new - sp_sl
                sp_all = df_m["sp_all"].to_numpy(dtype=np.float64).copy()
                tot_all = df_m["tot_base"].to_numpy(dtype=np.float64).copy()
                sp_all[sl_idx] = sp_new
                tot_all[sl_idx] = tot_all[sl_idx] + delta
                df_m["sp_all"] = sp_all
                df_m["sp_plus_f"] = sp_all + df_m["formula"].to_numpy(dtype=np.float64)
                df_m["tot_base"] = tot_all

            # Library scores + optional T27 gap-fill
            lib_col = "lib_twins_t1a" if is_twins else "lib_noref_t1a"
            lib_m = df_m[lib_col].to_numpy(dtype=np.float64).copy()
            cut_m = np.where(df_m["e180_mask"].to_numpy(dtype=bool), 0.90, 0.75).astype(np.float64)
            if extlib_map is not None:
                lib_m, cut_m = _apply_extlib_to_mol_lib(df_m, lib_m, cut_m, extlib_map.get(pair), ext_cutoff=0.82)

            for cond in ("condA", "condB"):
                if cond == "condB":
                    keep_mask = np.array([k not in tkeys for k in keys], dtype=bool)
                    df_c = df_m.loc[keep_mask].reset_index(drop=True)
                    lib_c = lib_m[keep_mask]
                    cut_c = cut_m[keep_mask]
                else:
                    df_c = df_m
                    lib_c = lib_m
                    cut_c = cut_m

                if df_c.empty:
                    out[f"{cond}_{mode}"][pair] = {"mrr": 0.0, "promoted": False, "top1_flipped": False}
                    continue

                tot_c = df_c["tot_base"].to_numpy(dtype=np.float64)
                frank_c = df_c["formula_rank"].to_numpy(dtype=np.int32)
                mol0 = np.zeros(len(df_c), dtype=np.int64)
                perm, prom = rank_score.order(mol0, np.nan_to_num(tot_c, nan=-1e9), frank_c, lib_c, cut_c)
                is_prom = bool(prom.any())
                top_perm = perm[:CUT]
                sp_f_c = df_c["sp_plus_f"].to_numpy(dtype=np.float64)
                f_c = df_c["formula"].to_numpy(dtype=np.float64)
                fk_c = df_c["formula_key"].to_numpy(dtype=np.uint64)
                prior_c = df_c["prior"].to_numpy(dtype=np.float64)
                gl_c = df_c["glacier_v2"].to_numpy(dtype=np.float64)
                rk_c = df_c["cos_ens4"].to_numpy(dtype=np.float64)
                f1_c = df_c["flare_v1"].to_numpy(dtype=np.float64)
                f2_c = df_c["flare_v2"].to_numpy(dtype=np.float64)

                known_rows: list[dict[str, Any]] = []
                fk_to_f: dict[int, tuple[float, int]] = {}
                for rnk, idx in enumerate(top_perm, start=1):
                    ii = int(idx)
                    fki = int(fk_c[ii])
                    if fki not in fk_to_f:
                        fk_to_f[fki] = (float(f_c[ii]), int(frank_c[ii]))
                    known_rows.append({
                        "molecule_id": mid,
                        "key": str(df_c["key"].iat[ii]),
                        "rank": rnk,
                        "score": float(tot_c[ii]),
                        "sp_plus_f": float(sp_f_c[ii]),
                        "prior": float(prior_c[ii]),
                        "formula_key": fki,
                        "formula_rank": int(frank_c[ii]),
                        "promoted": bool(prom[ii]),
                        "is_generated": False,
                        "glacier_v2": float(gl_c[ii]),
                        "cos_ens4": float(rk_c[ii]),
                        "flare_v1": float(f1_c[ii]),
                        "flare_v2": float(f2_c[ii]),
                    })

                top1_k_hit = bool(known_rows and str(known_rows[0]["key"]) in tkeys)
                default_f_c = fk_to_f[int(fk_c[int(top_perm[0])])] if len(top_perm) else (0.0, 1)
                cond_tag = "B" if cond == "condB" else "A"
                raw_novs = univ["reach_novels"].get((ds, f"{mode}_{cond_tag}", mid), ())
                parent_excl = set(univ["e180_keys"])
                if cond == "condB":
                    parent_excl |= set(tkeys)
                filt_novs = BAD.filter_generated_by_parent_exclusion(raw_novs, parent_excl) if raw_novs else []
                novels: list[dict[str, Any]] = []
                known_key_set = set(df_c["key"].astype(str).tolist())
                for g in filt_novs:
                    if str(g["key"]) in known_key_set:
                        continue
                    f_val, fr_val = fk_to_f.get(int(g.get("formula_key", 0)), default_f_c)
                    nr = dict(g)
                    nr["formula"] = f_val
                    nr["formula_rank"] = fr_val
                    nr["sp_plus_f"] = float(g["sp_neural"]) + f_val
                    novels.append(nr)

                mrr_stage4 = 0.0
                for rnk, row in enumerate(known_rows[:CUT], start=1):
                    if str(row["key"]) in tkeys:
                        mrr_stage4 = 1.0 / float(rnk)
                        break

                v3_model = None
                if v3_models_by_fold is not None and fold_by_pair is not None:
                    f_id = fold_by_pair.get(pair)
                    if f_id is None:
                        raise KeyError(f"Missing OOF cluster fold for {pair}; refusing in-sample fallback")
                    v3_model = v3_models_by_fold[int(f_id)]

                if not novels:
                    final_rows = known_rows[:CUT]
                else:
                    k_ctx_v1 = SMC.build_known_context(known_rows, shortlist_df=df_c, include_w13c1=False)
                    probs_base = None
                    if v3_model is None or v3_blend_w < 1.0:
                        X1 = LIR.extract_pool_features(novels, k_ctx_v1, schema=LIR.FEATURE_SCHEMA_V1)
                        Xsh = LIR.extract_pool_features(novels, k_ctx_v1, schema=LIR.FEATURE_SCHEMA_V1_SHIFT)
                        probs_base = 0.5 * shipped_sp.predict_proba(X1) + 0.5 * shift_sp.predict_proba(Xsh)
                    if v3_model is not None and v3_pol is not None:
                        k_ctx_v3 = (
                            SMC.build_known_context(known_rows, shortlist_df=df_c, include_w13c1=True)
                            if v3_model.feature_schema == SMC.FEATURE_SCHEMA_V3_W13C1
                            else k_ctx_v1
                        )
                        Xv3 = SMC.extract_multicond_features(
                            novels, k_ctx_v3, schema=v3_model.feature_schema,
                            parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache,
                        )
                        pv3 = v3_model.predict_proba(Xv3)
                        probs = v3_blend_w * pv3 + (1.0 - v3_blend_w) * probs_base if (probs_base is not None and v3_blend_w < 1.0) else pv3
                        final_rows = LIR.admit_specialist_candidates(known_rows, novels, probs, v3_pol, top_k=CUT)
                    else:
                        assert probs_base is not None
                        final_rows = LIR.admit_specialist_candidates(known_rows, novels, probs_base, shipped_pol, top_k=CUT)

                mrr = 0.0
                for rnk, row in enumerate(final_rows[:CUT], start=1):
                    if str(row["key"]) in tkeys:
                        mrr = 1.0 / float(rnk)
                        break
                top1_f_hit = bool(final_rows and str(final_rows[0]["key"]) in tkeys)
                out[f"{cond}_{mode}"][pair] = {
                    "mrr": mrr,
                    "mrr_stage4": mrr_stage4,
                    "promoted": is_prom,
                    "top1_flipped": bool(top1_k_hit and not top1_f_hit),
                }
    return out


def _summarize_dev04_vs_base(
    cand: Mapping[str, Mapping[tuple[str, str], Mapping[str, Any]]],
    base: Mapping[str, Mapping[tuple[str, str], Mapping[str, Any]]],
    univ: Mapping[str, Any],
    *,
    ann_keys: set[str],
    w_cond_a: float = 0.635,
    w_cond_b: float = 0.365,
    n_boot: int = 2000,
    seed: int = 20261206,
) -> dict[str, Any]:
    def _boot_ci(arr: np.ndarray, s_off: int) -> dict[str, float]:
        pt = float(np.mean(arr)) if len(arr) else 0.0
        if len(arr) <= 1:
            return {"delta": round(pt, 6), "ci_low": round(pt, 6), "ci_high": round(pt, 6), "n": int(len(arr))}
        rng = np.random.default_rng(seed + s_off)
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        lo, hi = np.quantile(arr[idx].mean(axis=1), [0.025, 0.975])
        return {"delta": round(pt, 6), "ci_low": round(float(lo), 6), "ci_high": round(float(hi), 6), "n": int(len(arr))}

    mol_meta = univ["mol_meta"]
    summary: dict[str, Any] = {}
    for mode in ("noref", "twins"):
        ca = cand[f"condA_{mode}"]
        cb = cand[f"condB_{mode}"]
        ba = base[f"condA_{mode}"]
        bb = base[f"condB_{mode}"]
        pairs = sorted(set(ca) & set(cb) & set(ba) & set(bb))

        def _slice_stats(sel_pairs: list[tuple[str, str]], s_off: int) -> dict[str, Any]:
            da = np.array([ca[p]["mrr"] - ba[p]["mrr"] for p in sel_pairs], dtype=np.float64)
            db = np.array([cb[p]["mrr"] - bb[p]["mrr"] for p in sel_pairs], dtype=np.float64)
            dj = w_cond_a * da + w_cond_b * db
            flips_a = sum(1 for p in sel_pairs if ca[p]["top1_flipped"])
            prom_flips_a = sum(1 for p in sel_pairs if ca[p]["promoted"] and ca[p]["top1_flipped"])
            prom_reg_b = sum(1 for p in sel_pairs if cb[p]["promoted"] and (cb[p]["mrr"] - bb[p]["mrr"]) < -1e-12)
            prom_stage5_reg_b = sum(
                1 for p in sel_pairs if cb[p]["promoted"] and (cb[p]["mrr"] - cb[p].get("mrr_stage4", cb[p]["mrr"])) < -1e-12
            )
            return {
                "n": len(sel_pairs),
                "cond_a": _boot_ci(da, s_off + 1),
                "cond_b": _boot_ci(db, s_off + 2),
                "joint_sec61": _boot_ci(dj, s_off + 3),
                "h_top1_cond_a": round(-float(flips_a) / max(len(sel_pairs), 1), 6),
                "h_top1_flips": int(flips_a),
                "promoted_cond_a_top1_flips": int(prom_flips_a),
                "promoted_cond_b_regressions": int(prom_reg_b),
                "promoted_stage5_cond_b_regressions": int(prom_stage5_reg_b),
            }

        timstof_pairs = [p for p in pairs if p[0] in ("enveda_natural_products", "timsbench_plant_standards")]
        env_pairs = [p for p in pairs if p[0] == "enveda_natural_products"]
        tb_pairs = [p for p in pairs if p[0] == "timsbench_plant_standards"]
        np_pairs = [p for p in pairs if p[0] == "public_natural_products"]
        gnps_pairs = [p for p in pairs if p[0] == "gnps_timstof_stress"]
        pub_pairs = [p for p in pairs if str(mol_meta[p].get("primary_key", "")) not in ann_keys]

        summary[mode] = {
            "enveda_plus_timsbench": _slice_stats(timstof_pairs, 10),
            "enveda_0_4": _slice_stats(env_pairs, 20),
            "timsbench": _slice_stats(tb_pairs, 30),
            "np_0_4": _slice_stats(np_pairs, 40),
            "gnps_0_4": _slice_stats(gnps_pairs, 50),
            "dev_pubchem_only": _slice_stats(pub_pairs, 60),
            "all_dev04": _slice_stats(pairs, 70),
        }
    return summary


def main() -> int:
    t0 = time.time()
    _log("=== T33 DEV-ONLY Selection (boardsim_ac dev_2_3 + dev04; ZERO sealed_1_3, ZERO CASMI) ===")

    # 1. Load boardsim_ac dev_2_3 context ONLY (never sealed_1_3!)
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_dev = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    ctx = BAC.BoardSimContext(manifest_dev, log=_log)
    boards_dev23 = BAC.sample_virtual_boards(ctx.manifest_df, n_boards=20, board_size=400)
    _log(f"Loaded boardsim_ac dev_2_3: {len(boards_dev23)} boards x {len(boards_dev23[0])} mols")

    # 2. Load W13-C1 score maps (old shipped vs T07 bugfixed) and T27 0iso reference
    old_w13 = _load_w13c1_map(OLD_SCORES_PQ)
    t07_w13 = _load_w13c1_map(T07_SCORES_PQ)
    ext_ref = Reference.from_parquet(EXTLIB_0ISO_PQ)
    _log(f"Loaded T27 0iso extlib reference: {ext_ref.n:,} spectra, {len(ext_ref.keys):,} keys in {ext_ref.seconds_to_open} s")
    extlib_boardsim = _compute_extlib_map_for_molecules(ext_ref, ctx.mol_cands, cutoff=0.82, min_matched=4)
    _log(f"Precomputed T27 gap-fill hits on boardsim_ac universe: {len(extlib_boardsim)} mols with >=0.82 hit")

    # 3. Load policies/provenance from installed T15 artifacts AND train STRICT 5-fold cluster-disjoint OOF models
    #    on dev04_minus_sealed (ZERO in-sample *_nonsealed scoring on dev_2_3 or dev04!).
    shipped_sp, _, _ = LIR.load_production_specialist(SHIPPED_SP_DIR)
    shift_sp, _, _ = LIR.load_production_specialist(SHIFT_SP_DIR)
    shipped_pol = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
        tier3_prob=0.70, tier2_prob=0.90, tier2_margin=1.5,
        tier1_prob=0.96, tier1_margin=2.5, tier1_require_multi_parent=True,
        tail_kmax=5, tail_prob_threshold=0.04, tail_min_place=8, tail_slot_margin=0.0,
    )
    armA_sp_ref, armA_pol, armA_rec = SMC.load_multicond_specialist(ARMA_DIR)
    armA_w = float((armA_rec.get("provenance") or {}).get("blend_multicond_weight", 0.5))
    armB_sp_ref, armB_pol, armB_rec = SMC.load_multicond_specialist(ARMB_DIR)
    armB_w = float((armB_rec.get("provenance") or {}).get("blend_multicond_weight", 1.0))

    _log("Loading dev04 universe & training STRICT 5-fold cluster-disjoint OOF T15 models (dev04_minus_sealed)...")
    univ = T15R.load_dev04_universe()
    # Attach T07-corrected W13-C1 scores onto univ["mol_cands"] before episode construction
    for pair, cdf in univ["mol_cands"].items():
        if cdf.empty:
            continue
        ds_p, mid_p = pair
        ks_p = cdf["key"].astype(str).tolist()
        h2_a = np.full(len(ks_p), np.nan, dtype=np.float64)
        h1_a = np.full(len(ks_p), np.nan, dtype=np.float64)
        for ii_k, kk in enumerate(ks_p):
            hit = t07_w13.get((ds_p, mid_p, kk))
            if hit is not None:
                h2_a[ii_k], h1_a[ii_k] = hit
        cdf["w13c1_h2"] = h2_a
        cdf["w13c1_h1_bce"] = h1_a

    fold_by_pair: dict[tuple[str, str], int] = {
        pair: int(cf[1]) for pair, cf in univ["cluster_folds"].items()
    }
    eps_dev, ep_folds_dev = T15R.build_all_episodes(univ, mode="noref", exclude_sealed_clusters=True)
    _, oof_models_armA, oof_info_armA = T15R.run_oof_training(
        eps_dev,
        ep_folds_dev,
        schema=armA_sp_ref.feature_schema,
        parent_smiles_map=univ["parent_smiles_map"],
        cond_weights={c: 1.0 for c in SMC.CONDITION_NAMES},
    )
    _, oof_models_armB, oof_info_armB = T15R.run_oof_training(
        eps_dev,
        ep_folds_dev,
        schema=armB_sp_ref.feature_schema,
        parent_smiles_map=univ["parent_smiles_map"],
        cond_weights={c: 1.0 for c in SMC.CONDITION_NAMES},
    )
    _log(
        f"Trained strict 5-fold OOF T15 models on {len(eps_dev):,} non-sealed episodes: "
        f"ArmA ({armA_sp_ref.feature_schema}) folds={sorted(oof_models_armA)}, "
        f"ArmB ({armB_sp_ref.feature_schema}) folds={sorted(oof_models_armB)}"
    )

    # 4. Evaluate 0.492 baseline on dev_2_3
    _attach_w13c1_to_ctx(ctx, old_w13)
    base_spec = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    shared_bdn: dict[str, Any] = {}
    pre_base = _precompute_boardsim_with_t27(ctx, boards_dev23, base_spec, extlib_map=None, precomputed_bdn=shared_bdn)
    obs_base = _eval_stage5_boards(pre_base, shipped_sp=shipped_sp, shift_sp=shift_sp, shipped_pol=shipped_pol)
    _log("Evaluated base_0492 on dev_2_3")

    # 5. Evaluate T07 + T08 weight pairs + T27 on dev_2_3
    _attach_w13c1_to_ctx(ctx, t07_w13)
    pair_specs = {
        "w015_p250": replace(
            base_spec,
            subformula_ranker_weight=0.015,
            subformula_ranker_conditional_mode="mol_top1_pubchem",
            subformula_ranker_conditional_weight=0.25,
        ),
        "w020_p350": replace(
            base_spec,
            subformula_ranker_weight=0.02,
            subformula_ranker_conditional_mode="mol_top1_pubchem",
            subformula_ranker_conditional_weight=0.35,
        ),
    }
    pre_by_pair: dict[str, list[dict[str, Any]]] = {}
    t07_t08_t27_stats: dict[str, Any] = {}
    for pname, pspec in pair_specs.items():
        pre_p = _precompute_boardsim_with_t27(ctx, boards_dev23, pspec, extlib_map=extlib_boardsim, precomputed_bdn=shared_bdn)
        pre_by_pair[pname] = pre_p
        obs_p = _eval_stage5_boards(pre_p, shipped_sp=shipped_sp, shift_sp=shift_sp, shipped_pol=shipped_pol)
        t07_t08_t27_stats[pname] = _paired_boardsim_stats(obs_p, obs_base)
        _log(
            f"  T07+T08({pname})+T27 on dev_2_3: "
            f"def={t07_t08_t27_stats[pname]['default_weighted']['delta']:+.6f} "
            f"[{t07_t08_t27_stats[pname]['default_weighted']['ci_low']:+.6f}, {t07_t08_t27_stats[pname]['default_weighted']['ci_high']:+.6f}] | "
            f"M6={t07_t08_t27_stats[pname]['m6_weighted']['delta']:+.6f} "
            f"[{t07_t08_t27_stats[pname]['m6_weighted']['ci_low']:+.6f}, {t07_t08_t27_stats[pname]['m6_weighted']['ci_high']:+.6f}]"
        )

    # Lock better (w_base, w_pub) on dev_2_3 (both default and M6 strictly higher)
    win_pair = (
        "w020_p350"
        if (
            t07_t08_t27_stats["w020_p350"]["default_weighted"]["delta"] > t07_t08_t27_stats["w015_p250"]["default_weighted"]["delta"]
            and t07_t08_t27_stats["w020_p350"]["m6_weighted"]["delta"] > t07_t08_t27_stats["w015_p250"]["m6_weighted"]["delta"]
        )
        else "w015_p250"
    )
    win_w_base, win_w_pub = (0.02, 0.35) if win_pair == "w020_p350" else (0.015, 0.25)
    _log(f"Locked T07+T08 weight pair on dev_2_3: {win_pair} (w_base={win_w_base}, w_pub={win_w_pub})")

    # 6. Evaluate stacked w14_fast_armA vs w14_fast_armB on dev_2_3 (STRICT 5-fold OOF!)
    pre_win = pre_by_pair[win_pair]
    obs_armA = _eval_stage5_boards(
        pre_win, shipped_sp=shipped_sp, shift_sp=shift_sp, shipped_pol=shipped_pol,
        v3_models_by_fold=oof_models_armA, fold_by_pair=fold_by_pair, v3_pol=armA_pol, v3_blend_w=armA_w,
        parent_smiles_map=ctx.parent_smiles_map,
    )
    obs_armB = _eval_stage5_boards(
        pre_win, shipped_sp=shipped_sp, shift_sp=shift_sp, shipped_pol=shipped_pol,
        v3_models_by_fold=oof_models_armB, fold_by_pair=fold_by_pair, v3_pol=armB_pol, v3_blend_w=armB_w,
        parent_smiles_map=ctx.parent_smiles_map,
    )
    stats_armA_dev23 = _paired_boardsim_stats(obs_armA, obs_base)
    stats_armB_dev23 = _paired_boardsim_stats(obs_armB, obs_base)
    stats_armB_vs_armA_dev23 = _paired_boardsim_stats(obs_armB, obs_armA)
    for label, st in (("w14_fast_armA vs 0.492", stats_armA_dev23), ("w14_fast_armB vs 0.492", stats_armB_dev23), ("w14_fast_armB vs armA", stats_armB_vs_armA_dev23)):
        _log(
            f"  {label} (dev_2_3 OOF): "
            f"def={st['default_weighted']['delta']:+.6f} [{st['default_weighted']['ci_low']:+.6f}, {st['default_weighted']['ci_high']:+.6f}] | "
            f"M6={st['m6_weighted']['delta']:+.6f} [{st['m6_weighted']['ci_low']:+.6f}, {st['m6_weighted']['ci_high']:+.6f}] | "
            f"H_top1={st['h_top1_indb']:+.6f} | prom_flips={st['promoted_top1_flips']} "
            f"prom_reg_vs0492={st['promoted_mrr_regressions']} prom_stage5_reg={st['promoted_stage5_mrr_regressions']}"
        )

    # 7. Evaluate stacked w14_fast_armA vs w14_fast_armB on dev04 (STRICT 5-fold OOF; enveda_0_4 + timsbench Sec 6.1 Joint + all slices)
    _log("Evaluating Section 6.1 enveda_0_4 + timsbench & dev04 slices (STRICT 5-fold OOF)...")
    extlib_dev04 = _compute_extlib_map_for_molecules(ext_ref, univ["mol_cands"], cutoff=0.82, min_matched=4)
    flags_df = pq.read_table(INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet").to_pandas()
    ann_mask = np.zeros(len(flags_df), dtype=bool)
    for col in rank_score.ANNOTATION_FLAGS:
        if col in flags_df.columns:
            ann_mask |= flags_df[col].fillna(False).to_numpy(dtype=bool)
    ann_keys = set(flags_df.loc[ann_mask, "key"].astype(str).tolist())

    dev04_base = _eval_dev04_joint_and_slices(
        univ, w13_map=old_w13, w_base=0.015, w_pub=0.015, cond_mode="uniform",
        extlib_map=None, shipped_sp=shipped_sp, shift_sp=shift_sp, shipped_pol=shipped_pol,
        v3_models_by_fold=None, fold_by_pair=None, v3_pol=None, v3_blend_w=0.0, ann_keys=ann_keys,
        parent_smiles_map=ctx.parent_smiles_map,
    )
    dev04_armA = _eval_dev04_joint_and_slices(
        univ, w13_map=t07_w13, w_base=win_w_base, w_pub=win_w_pub, cond_mode="mol_top1_pubchem",
        extlib_map=extlib_dev04, shipped_sp=shipped_sp, shift_sp=shift_sp, shipped_pol=shipped_pol,
        v3_models_by_fold=oof_models_armA, fold_by_pair=fold_by_pair, v3_pol=armA_pol, v3_blend_w=armA_w, ann_keys=ann_keys,
        parent_smiles_map=ctx.parent_smiles_map,
    )
    dev04_armB = _eval_dev04_joint_and_slices(
        univ, w13_map=t07_w13, w_base=win_w_base, w_pub=win_w_pub, cond_mode="mol_top1_pubchem",
        extlib_map=extlib_dev04, shipped_sp=shipped_sp, shift_sp=shift_sp, shipped_pol=shipped_pol,
        v3_models_by_fold=oof_models_armB, fold_by_pair=fold_by_pair, v3_pol=armB_pol, v3_blend_w=armB_w, ann_keys=ann_keys,
        parent_smiles_map=ctx.parent_smiles_map,
    )
    sum_armA_dev04 = _summarize_dev04_vs_base(dev04_armA, dev04_base, univ, ann_keys=ann_keys)
    sum_armB_dev04 = _summarize_dev04_vs_base(dev04_armB, dev04_base, univ, ann_keys=ann_keys)
    sum_armB_vs_armA_dev04 = _summarize_dev04_vs_base(dev04_armB, dev04_armA, univ, ann_keys=ann_keys)

    for label, sm in (("w14_fast_armA vs 0.492", sum_armA_dev04), ("w14_fast_armB vs 0.492", sum_armB_dev04), ("w14_fast_armB vs armA", sum_armB_vs_armA_dev04)):
        et_nr = sm["noref"]["enveda_plus_timsbench"]
        et_tw = sm["twins"]["enveda_plus_timsbench"]
        _log(
            f"  {label} (dev04 enveda+timsbench N={et_nr['n']}): "
            f"noref joint={et_nr['joint_sec61']['delta']:+.6f} [{et_nr['joint_sec61']['ci_low']:+.6f}, {et_nr['joint_sec61']['ci_high']:+.6f}] "
            f"(A={et_nr['cond_a']['delta']:+.6f}, B={et_nr['cond_b']['delta']:+.6f}, prom_flips={et_nr['promoted_cond_a_top1_flips']}, prom_regB={et_nr['promoted_cond_b_regressions']}) | "
            f"twins joint={et_tw['joint_sec61']['delta']:+.6f} [{et_tw['joint_sec61']['ci_low']:+.6f}, {et_tw['joint_sec61']['ci_high']:+.6f}]"
        )

    # 8. Section 6.1 Gate decision: Arm B vs Arm A
    b_dev23_def_ci_pos = stats_armB_dev23["default_weighted"]["ci_low"] > 0.0 and stats_armB_vs_armA_dev23["default_weighted"]["delta"] > 0.0
    b_dev23_m6_ci_pos = stats_armB_dev23["m6_weighted"]["ci_low"] > 0.0 and stats_armB_vs_armA_dev23["m6_weighted"]["delta"] > 0.0
    b_dev04_joint_ci_pos = (
        sum_armB_dev04["noref"]["enveda_plus_timsbench"]["joint_sec61"]["ci_low"] > 0.0
        and sum_armB_dev04["twins"]["enveda_plus_timsbench"]["joint_sec61"]["ci_low"] > 0.0
        and sum_armB_vs_armA_dev04["noref"]["enveda_plus_timsbench"]["joint_sec61"]["ci_low"] > 0.0
    )
    b_prom_safe = (
        stats_armB_dev23["promoted_top1_flips"] == 0
        and stats_armB_dev23["promoted_mrr_regressions"] == 0
        and sum_armB_dev04["noref"]["all_dev04"]["promoted_cond_a_top1_flips"] == 0
        and sum_armB_dev04["noref"]["all_dev04"]["promoted_cond_b_regressions"] == 0
        and sum_armB_dev04["twins"]["all_dev04"]["promoted_cond_a_top1_flips"] == 0
        and sum_armB_dev04["twins"]["all_dev04"]["promoted_cond_b_regressions"] == 0
    )
    selected_arm = "w14_fast_armB" if (b_dev23_def_ci_pos and b_dev23_m6_ci_pos and b_dev04_joint_ci_pos and b_prom_safe) else "w14_fast_armA"
    _log(
        f"=== Section 6.1 Gate: selected={selected_arm} "
        f"(b_dev23_def={b_dev23_def_ci_pos}, b_dev23_m6={b_dev23_m6_ci_pos}, "
        f"b_dev04_joint={b_dev04_joint_ci_pos}, b_prom_safe={b_prom_safe}) in {time.time() - t0:.1f} s ==="
    )

    report = {
        "schema_version": "w14_t33_dev_selection/v2_strict_oof",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "t15_evaluation_protocol": "strict_5fold_cluster_disjoint_oof_dev04_minus_sealed",
        "t15_oof_episodes": len(eps_dev),
        "t15_oof_armA_info": oof_info_armA,
        "t15_oof_armB_info": oof_info_armB,
        "sealed_1_3_reads": 0,
        "casmi_files_read": 0,
        "locked_t07_t08_pair": {"name": win_pair, "w_base": win_w_base, "w_pub": win_w_pub, "h1_frac": 0.25},
        "t07_t08_t27_dev23_comparison": t07_t08_t27_stats,
        "boardsim_dev23": {
            "w14_fast_armA_vs_0492": stats_armA_dev23,
            "w14_fast_armB_vs_0492": stats_armB_dev23,
            "w14_fast_armB_vs_armA": stats_armB_vs_armA_dev23,
        },
        "dev04": {
            "w14_fast_armA_vs_0492": sum_armA_dev04,
            "w14_fast_armB_vs_0492": sum_armB_dev04,
            "w14_fast_armB_vs_armA": sum_armB_vs_armA_dev04,
        },
        "section_6_1_gate": {
            "b_dev23_def_ci_pos": b_dev23_def_ci_pos,
            "b_dev23_m6_ci_pos": b_dev23_m6_ci_pos,
            "b_dev04_joint_ci_pos": b_dev04_joint_ci_pos,
            "b_prom_safe": b_prom_safe,
            "selected_winner": selected_arm,
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_path = RES_DIR / "t33_dev_selection_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
