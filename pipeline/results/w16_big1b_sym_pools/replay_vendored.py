# Vendored unchanged from branch rex-swarm/4-045659/w16-big1c-c3-placer, c3_placer/replay.py (commit in README).
"""Per-molecule replay of the `boardsim_ac` coupled pipeline (stages 1, 2, 3 and 5), returning its parts.

`replay_molecule` is a line-for-line copy of `boardsim_ac.evaluate_board`'s per-molecule body with one difference:
it skips stage 4 (`batch_delta_net`), which couples the molecules of one virtual board. With a profile whose
`batch_delta_net` is False, `evaluate_board` and this replay give the same final list for every molecule
(`pipeline/tests/test_w16_big1c_c3_placer.py::test_replay_matches_evaluate_board`).

It returns what the placer needs and the evaluator hides: the final list (`base`), the known rows with their
channel scores, the filtered one-hop generated rows with the live specialist probabilities, the exclusion set and the
library promotion. No CASMI path is read; the context is a `boardsim_ac.BoardSimContext`.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import score as rank_score

CUT = BAC.CUT


def replay_molecule(ctx: "BAC.BoardSimContext", spec: "BAC.ProfileSpec", ds: str, mid: str, stratum: str,
                    *, prob_cache: dict | None = None) -> dict[str, Any]:
    df_m, excl = BAC._prepare_molecule_stage1_stage2(ctx, ds, mid, stratum, spec)
    info = ctx.mol_info[(ds, mid)]
    tkeys = set(info["truth_keys"])
    is_c3 = stratum in BAC.CLASS3_STRATA
    out: dict[str, Any] = {"dataset": ds, "molecule_id": mid, "stratum": stratum, "truth_keys": sorted(tkeys),
                           "excluded_keys": sorted(excl), "df": df_m, "base": [], "known_rows": [], "novels": [],
                           "probs": np.zeros(0), "promoted": False, "perm": np.zeros(0, np.int64)}
    if df_m.empty:
        return out
    is_twins = stratum == "Class1_twins"
    lib_m, cut_m = BAC._library_scores_and_cutoff(df_m, spec, is_twins=is_twins,
                                                  is_light_le348=info["is_light_le348"])
    tot_m = df_m["tot_base"].to_numpy(dtype=np.float64)
    frank_m = df_m["formula_rank"].to_numpy(dtype=np.int32)
    mol0 = np.zeros(len(df_m), dtype=np.int64)
    perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
    out["perm"], out["promoted"], out["prom"], out["lib"] = perm, bool(prom.any()), prom, lib_m
    top_perm = perm[:CUT]
    keys_m = df_m["key"].to_numpy(dtype=object)[top_perm]
    run_reach = bool(spec.deep_reach and str(spec.ablation_mode or "none").strip().lower() != "prior_only")
    if not run_reach or not spec.deep_reach_specialist_dir:
        out["base"] = [str(k) for k in keys_m.tolist()]
        return out
    spec_v1 = ctx.get_specialist(spec.deep_reach_specialist_dir)
    spec_sh = (ctx.get_specialist(spec.deep_reach_shift_specialist_dir)
               if (spec.deep_reach_shift_specialist_dir and spec.deep_reach_shift_blend_weight > 0.0) else None)
    policy = spec.build_admission_policy()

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
        known_rows.append({"molecule_id": mid, "key": str(df_m["key"].iat[ii]), "rank": rnk, "score": float(tot_m[ii]),
                           "sp_plus_f": float(sp_f_m[ii]), "prior": float(prior_m[ii]), "formula_key": fki,
                           "formula_rank": int(frank_m[ii]), "promoted": bool(prom[ii]), "is_generated": False,
                           "source": "index", "row": ii})
    default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)
    k_sp_vals = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
    k_f2 = [float(df_m["flare_v2"].iat[int(i)]) for i in top_perm if math.isfinite(float(df_m["flare_v2"].iat[int(i)]))]
    k_g2 = [float(df_m["glacier_v2"].iat[int(i)]) for i in top_perm if math.isfinite(float(df_m["glacier_v2"].iat[int(i)]))]
    known_ctx = {"max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
                 "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
                 "max_known_flare_v2": max(k_f2) if k_f2 else 0.0,
                 "max_known_glacier_v2": max(k_g2) if k_g2 else 0.0, **LIR.known_rank_context(k_sp_vals)}

    mode_tag = "twins" if stratum == "Class1_twins" else "noref"
    cond_tag = "B" if is_c3 else "A"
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

    def _filter_gen(rows_in):
        if not rows_in:
            return []
        if stratum == "Class3B_cluster":
            return BAD.filter_generated_by_parent_exclusion(rows_in, parent_excl, strict_tier3b=True,
                                                            deleted_seed_ranks=del_ranks,
                                                            surviving_top_seed_smiles=surv_smis,
                                                            fp_cache=ctx._fp_cache)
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
        pr = spec_v1.predict_proba(X1)
        if spec_sh is not None:
            Xsh = LIR.extract_pool_features(novels, known_ctx, schema=spec_sh.feature_schema)
            w_sh = float(spec.deep_reach_shift_blend_weight)
            pr = (1.0 - w_sh) * pr + w_sh * spec_sh.predict_proba(Xsh)
        merged = LIR.admit_specialist_candidates(known_rows, novels, pr, policy, top_k=CUT)
    else:
        pr = np.zeros(0, dtype=np.float64)
        merged = list(known_rows)
    out.update(base=[str(r["key"]) for r in merged], known_rows=known_rows, novels=novels, probs=np.asarray(pr),
               known_ctx=known_ctx, merged=merged, fk_to_f=fk_to_f, default_f=default_f,
               mode_tag=mode_tag, cond_tag=cond_tag)
    return out


def replay_mrr(rep: dict[str, Any]) -> float:
    return BAC._mrr_at_k(rep["base"], set(rep["truth_keys"]), k=CUT)


def replay_board(ctx, spec, board_df) -> np.ndarray:
    """MRR of every molecule of one board through `replay_molecule` (the parity test's comparison)."""
    return np.array([replay_mrr(replay_molecule(ctx, spec, str(d), str(m), str(s)))
                     for d, m, s in zip(board_df["dataset"], board_df["molecule_id"], board_df["stratum"])])


def strata_for(conditions: Sequence[str]) -> list[str]:
    from pipeline.c3_placer import schema as S

    return [S.COND_TO_STRATUM[c] for c in conditions]
