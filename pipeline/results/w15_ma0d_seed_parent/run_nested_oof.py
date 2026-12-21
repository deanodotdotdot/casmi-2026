"""MA-0D strict nested five-fold Specialist→Allocator evaluation.

Adapted from the MA-0C runner by the two swarm implementers. Both arms use
exactly the existing v3 W13-C1 known-context schema. Only the treatment receives
condition-specific measured-parent/DD feature updates. Every outer fold is absent
from all upstream fits; allocator training receives inner-OOF probabilities.
Truth-absent queries remain in the denominator. Novel W13-C1 scoring is absent.
"""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Any, Callable, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.results.w15_ma0d_seed_parent import strict_io  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import bayes_slot_allocator as BSA  # noqa: E402
from pipeline.isomer_rank import local_isomer_reranker as LIR  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank import specialist_multicond as SM  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w14_t33_fast_bundle import eval_t33_dev_selection as T33E  # noqa: E402
from pipeline.results.w14_t35_bayes_rank1_placer import run_t35_bayes_rank1_placer as R35  # noqa: E402
from pipeline.subformula_ranker.conditional_blend import blend_from_raw_w13c1  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "w15_ma0d_seed_parent"
SCORES_PQ = WORK_DIR / "reach_w13c1_scores.parquet"
EXTLIB_0ISO_PQ = INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet"
FOLDS = (0, 1, 2, 3, 4)
ARMS: dict[str, str] = {
    "w14_full": SM.FEATURE_SCHEMA_V3_W13C1,
    "ma0d": SM.FEATURE_SCHEMA_V3_W13C1,
}
ALLOC_CFG = BSA.BayesSlotAllocatorConfig(
    enabled=True, protect_library_hits=True, preserve_known_order=True,
    allow_novel=True, allow_vouched=True, lock_rank1=False, vouch_lock_rank1=True,
    rank1_known_scale=1.5, max_novel_insertions=3, max_vouch_insertions=2,
)
N_BOOT = 10_000
TRAIN_THREADS = max(1, min(12, int(os.environ.get("MA0D_THREADS", "6"))))
BRANCH = "rex-swarm/6-513da9/ma0d-seed-parent"

RowPatchFn = Callable[..., list]
_EPISODE_UNIVERSE = None
_EPISODE_FP_CACHE = {}


def _baseline_episode_job(pair):
    univ = _EPISODE_UNIVERSE
    ds, mid = pair
    cid, fold = univ["cluster_folds"][pair]
    cdf, meta = univ["mol_cands"].get(pair), univ["mol_meta"][pair]
    if cid in univ["sealed_clusters"] or cdf is None or cdf.empty:
        return [], fold
    eps = SM.build_five_condition_episodes_for_molecule(
        dataset=ds, molecule_id=mid, cluster_id=cid, truth_keys=meta["truth_keys"], truth_smiles=meta["smiles"],
        cand_df=cdf, cond_b_novels=univ["reach_novels"].get((ds, "noref_B", mid), ()),
        cond_a_novels=univ["reach_novels"].get((ds, "noref_A", mid), ()), flags_by_key=univ["flags_by_key"],
        weight_cfg=univ["weight_cfg"], parent_smiles_map=univ["parent_smiles_map"], e180_keys=univ["e180_keys"],
        include_w13c1=True, fp_cache=_EPISODE_FP_CACHE)
    return eps, fold


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# W13-C1 novel-score cache
# ---------------------------------------------------------------------------

def load_reach_w13c1_cache(path=None):
    # MA-0D changes only parent evidence; novel W13-C1 is the separate MA-0C arm.
    return {}


def attach_novel_w13c1(reach_novels, cache):
    return {"rows": sum(map(len, reach_novels.values())), "rows_with_w13c1": 0}


def _vouch_w13(*args):
    return {}


# ---------------------------------------------------------------------------
# Record precompute (features only; model-free)
# ---------------------------------------------------------------------------

def precompute_boardsim(
    ctx: BAC.BoardSimContext,
    boards: list,
    spec: BAC.ProfileSpec,
    t07_by_mol,
    extlib_map,
    vouch_cache,
    cluster_folds,
    parent_smiles_map,
    *,
    row_patch_fn: RowPatchFn | None = None,
    patch_arms: Sequence[str] = ("ma0d",),
    precomputed_bdn: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """T33 stack (`T07 + T08 + T27`) Stages 1-4 on `dev_2_3` boards; same logic as `eval_t34_phase1_oof.py`."""
    t0 = time.time()
    precomputed_bdn = {} if precomputed_bdn is None else precomputed_bdn
    murcko_cache: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    for b_idx, board_df in enumerate(boards):
        mol_pairs = [(str(d), str(m)) for d, m in zip(board_df["dataset"], board_df["molecule_id"])]
        strata_arr = board_df["stratum"].astype(str).tolist()
        n_mol = len(mol_pairs)
        dfs, exclusions, lib_list, cut_list = [], [], [], []
        for (ds, mid), stratum in zip(mol_pairs, strata_arr):
            df_m, excl = BAC._prepare_molecule_stage1_stage2(ctx, ds, mid, stratum, spec)
            R35.attach_t07_w13c1_to_df(df_m, t07_by_mol.get((ds, mid)))
            dfs.append(df_m)
            exclusions.append(excl)
            lib_m, cut_m = BAC._library_scores_and_cutoff(
                df_m, spec, is_twins=(stratum == "Class1_twins"), is_light_le348=ctx.mol_info[(ds, mid)]["is_light_le348"]
            )
            lib_m, cut_m = T33E._apply_extlib_to_mol_lib(df_m, lib_m, cut_m, extlib_map.get((ds, mid)), ext_cutoff=0.82)
            lib_list.append(lib_m)
            cut_list.append(cut_m)
        lens = [len(d) for d in dfs]
        offsets = np.cumsum([0] + lens)
        mol_arr = np.repeat(np.arange(n_mol, dtype=np.int64), lens)
        tot_arr = np.concatenate([d["tot_base"].to_numpy(dtype=np.float64) for d in dfs if len(d)])
        frank_arr = np.concatenate([d["formula_rank"].to_numpy(dtype=np.int32) for d in dfs if len(d)])
        keys_arr = np.concatenate([d["key"].to_numpy(dtype=object) for d in dfs if len(d)])
        smiles_arr = np.concatenate([d["smiles"].to_numpy(dtype=object) for d in dfs if len(d)])
        fkeys_arr = np.concatenate([d["formula_key"].to_numpy(dtype=np.uint64) for d in dfs if len(d)])
        lib_arr = np.concatenate([x for x in lib_list if len(x)])
        cut_arr = np.concatenate([x for x in cut_list if len(x)])
        if spec.batch_delta_net and int(offsets[-1]) > 0 and n_mol >= 2:
            cfg_bdn = BDN.RECOMMENDED_CONFIG
            spectra_list = [ctx.spectra_by_mol.get(mp, []) for mp in mol_pairs]
            board_id = int(board_df["board_id"].iat[0]) if "board_id" in board_df.columns else b_idx
            bkey = f"board_{board_id}"
            if bkey not in precomputed_bdn:
                precomputed_bdn[bkey] = BDN.compute_batch_pairs(
                    spectra_list, sim_mode=cfg_bdn.sim_mode, min_matched=cfg_bdn.min_matched, window_da=cfg_bdn.window_da,
                )
            tot_arr, _ = BDN.apply_batch_delta_network(
                mol_arr=mol_arr, n_mol=n_mol, mol_ids=[f"{d}:{m}" for d, m in mol_pairs],
                tot=tot_arr, frank=frank_arr, keys=keys_arr, smiles=smiles_arr,
                formula_key=fkeys_arr, spectra=spectra_list, lib_sim=lib_arr, lib_cut=cut_arr,
                batch_ids=None, config=cfg_bdn, precomputed_batch_pairs={"__all__": precomputed_bdn[bkey]},
            )
        recs: list[dict[str, Any]] = []
        for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
            st, en = int(offsets[i]), int(offsets[i + 1])
            df_m = dfs[i]
            info = ctx.mol_info[(ds, mid)]
            tkeys = info["truth_keys"]
            cid, fold = cluster_folds.get((ds, mid), (str(info.get("cluster_id", f"{ds}:{mid}")), 0))
            base = {
                "ds": ds, "mid": mid, "cluster_id": cid, "fold": int(fold), "stratum": stratum, "tkeys": tkeys,
            }
            if en <= st:
                recs.append({**base, **_empty_rec()})
                continue
            rec = _build_record(
                df_m=df_m, mid=mid, ds=ds, tkeys=tkeys, tot_m=tot_arr[st:en], frank_m=frank_arr[st:en],
                lib_m=lib_arr[st:en], cut_m=cut_arr[st:en], sp_all_override=None,
                ann_fn=lambda ks, _mk=(tkeys if stratum == "Class2B_unannot" else None): bool(
                    BAC._is_key_annotated(ks, ctx.flags_by_key, masked_keys=_mk)
                ),
                psmap=parent_smiles_map, mcache=murcko_cache, patch_arms=patch_arms,
                novel_source=lambda: ctx.reach_novels.get(
                    (ds, f"{'twins' if stratum == 'Class1_twins' else 'noref'}_{'B' if stratum in BAC.CLASS3_STRATA else 'A'}", mid), ()
                ),
                vouch_rows_raw=vouch_cache.get((ds, mid), ()),
                parent_excl=_boardsim_parent_excl(ctx, spec, stratum, exclusions[i]),
                vouch_extra_excl=set(tkeys) if stratum == "Class2B_unannot" else set(),
                gen_filter=_boardsim_gen_filter(ctx, ds, mid, stratum, tkeys, exclusions[i], df_m, tot_arr[st:en], frank_arr[st:en], lib_arr[st:en], cut_arr[st:en]),
                row_patch_fn=row_patch_fn, context=f"boardsim:{stratum}",
            )
            recs.append({**base, **rec})
        out.append({"board_idx": b_idx, "recs": recs})
        if (b_idx + 1) % 5 == 0:
            _log(f"  boardsim board {b_idx + 1}/{len(boards)} ({time.time() - t0:.0f}s)")
    _log(f"Precomputed boardsim dev_2_3 records in {time.time() - t0:.1f}s.")
    return out


def _empty_rec() -> dict[str, Any]:
    return {
        "is_promoted": False, "known_rows": [], "consensus_by_key": {},
        "novels": {a: [] for a in ARMS}, "vouched_rows": {a: [] for a in ARMS}, "Xn": {a: np.zeros((0, len(SM.FEATURES_BY_SCHEMA[s]))) for a, s in ARMS.items()},
        "Xv": {a: np.zeros((0, len(SM.FEATURES_BY_SCHEMA[s]))) for a, s in ARMS.items()},
    }


def _boardsim_parent_excl(ctx, spec, stratum: str, excl) -> set[str]:
    p = set(excl)
    if spec.reach_exclude_e180_parents:
        p |= set(ctx.e180_keys)
    return p


def _boardsim_gen_filter(ctx, ds, mid, stratum, tkeys, excl, df_m, tot_m, frank_m, lib_m, cut_m):
    """Exact `eval_t34_phase1_oof._filter_gen` (strict Tier 3B parent filtering for Class 3B)."""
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
        mol0 = np.zeros(len(df_m), dtype=np.int64)
        perm, _ = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
        smiles_m_all = df_m["smiles"].astype(str).to_numpy()
        surv_smis = [str(smiles_m_all[int(idx)]) for idx in perm[:R35.CUT][:10]]

    def _f(rows_in, p_excl: set[str]) -> list[dict[str, Any]]:
        if not rows_in:
            return []
        if stratum == "Class3B_cluster":
            return BAD.filter_generated_by_parent_exclusion(
                rows_in, p_excl, strict_tier3b=True, deleted_seed_ranks=del_ranks,
                surviving_top_seed_smiles=surv_smis, fp_cache=ctx._fp_cache,
            )
        return BAD.filter_generated_by_parent_exclusion(rows_in, p_excl)

    return _f


def _build_record(
    *,
    df_m,
    mid: str,
    ds: str,
    tkeys,
    tot_m: np.ndarray,
    frank_m: np.ndarray,
    lib_m: np.ndarray,
    cut_m: np.ndarray,
    sp_all_override: np.ndarray | None,
    ann_fn: Callable[[str], bool],
    psmap,
    mcache,
    novel_source: Callable[[], Sequence[Mapping[str, Any]]],
    vouch_rows_raw: Sequence[Mapping[str, Any]],
    parent_excl: set[str],
    vouch_extra_excl: set[str],
    gen_filter: Callable[[Sequence[Mapping[str, Any]], set[str]], list[dict[str, Any]]],
    row_patch_fn: RowPatchFn | None,
    context: str,
    sp_f_override: np.ndarray | None = None,
    patch_arms: Sequence[str] = ("ma0d",),
) -> dict[str, Any]:
    """Known top-25, `#78` vouched rows and novel rows for one (molecule, condition); exact T34 semantics."""
    mol0 = np.zeros(len(df_m), dtype=np.int64)
    perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
    is_promoted = bool(prom.any())
    top_perm = perm[:R35.CUT]
    sp_f_m = sp_f_override if sp_f_override is not None else df_m["sp_plus_f"].to_numpy(dtype=np.float64)
    sp_all_m = sp_all_override if sp_all_override is not None else df_m["sp_all"].to_numpy(dtype=np.float64)
    f_m = df_m["formula"].to_numpy(dtype=np.float64)
    fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
    prior_m = df_m["prior"].to_numpy(dtype=np.float64)
    sl_m = df_m["in_shortlist"].to_numpy(dtype=bool)
    keys_m_all = df_m["key"].astype(str).to_numpy()
    smiles_m_all = df_m["smiles"].astype(str).to_numpy()
    gl = df_m["glacier_v2"].to_numpy(dtype=np.float64)
    rk = df_m["cos_ens4"].to_numpy(dtype=np.float64)
    f1 = df_m["flare_v1"].to_numpy(dtype=np.float64)
    f2 = df_m["flare_v2"].to_numpy(dtype=np.float64)
    ice = df_m["iceberg_bf"].to_numpy(dtype=np.float64)
    h2_all = df_m["w13c1_h2"].to_numpy(dtype=np.float64)
    h1_all = df_m["w13c1_h1_bce"].to_numpy(dtype=np.float64)
    ann_all = np.array([ann_fn(str(k)) for k in keys_m_all], dtype=bool)

    consensus_by_key = BSA.compute_shortlist_consensus_by_key(
        keys_m_all, sl_m, {"cos_ens4": rk, "glacier_v2": gl, "flare_v2": f2, "w13c1_h2": h2_all},
        w13c1_h2=h2_all, w13c1_h1_bce=h1_all,
    )
    known_rows: list[dict[str, Any]] = []
    fk_to_f: dict[int, tuple[float, int]] = {}
    for rnk, idx in enumerate(top_perm, start=1):
        ii = int(idx)
        fki = int(fk_m[ii])
        fk_to_f.setdefault(fki, (float(f_m[ii]), int(frank_m[ii])))
        known_rows.append({
            "molecule_id": mid, "key": str(keys_m_all[ii]), "rank": rnk,
            "score": float(tot_m[ii]), "sp_plus_f": float(sp_f_m[ii]),
            "prior": float(prior_m[ii]), "formula_key": fki,
            "formula_rank": int(frank_m[ii]), "promoted": bool(prom[ii]),
            "is_generated": False, "source": "index", "is_annotated": bool(ann_all[ii]),
            "lib_sim": float(lib_m[ii]) if math.isfinite(float(lib_m[ii])) else 0.0,
            "glacier_v2": float(gl[ii]), "cos_ens4": float(rk[ii]),
            "flare_v1": float(f1[ii]), "flare_v2": float(f2[ii]),
        })
    default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)
    known_ctx = SM.build_known_context(known_rows, shortlist_df=df_m, include_w13c1=True)

    vouch_excl = set(parent_excl) | set(vouch_extra_excl)
    protected_top3 = {str(keys_m_all[int(idx)]) for idx in perm[:3]}
    key_to_row_rank: dict[str, tuple[int, int]] = {}
    for rnk_pos, idx in enumerate(perm, start=1):
        ii = int(idx)
        ks = str(keys_m_all[ii])
        if sl_m[ii] and not (ks in protected_top3 or rnk_pos < 4 or bool(ann_all[ii])):
            key_to_row_rank[ks] = (ii, rnk_pos)

    def _rows(patch: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        filt = gen_filter(novel_source(), parent_excl)
        if patch:
            filt = row_patch_fn(filt, dataset=ds, molecule_id=mid, context=context, parent_exclusions=frozenset(parent_excl))
        novels: list[dict[str, Any]] = []
        for g in filt:
            sv = float(g.get("sp_neural", float("nan")))
            if not math.isfinite(sv):
                continue
            f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
            novels.append({**g, "formula": float(f_val), "formula_rank": int(f_rnk), "sp_plus_f": sv + float(f_val)})
        vouched_rows: list[dict[str, Any]] = []
        filt_v = gen_filter(vouch_rows_raw, vouch_excl) if (not is_promoted and vouch_rows_raw) else []
        if patch and filt_v:
            filt_v = row_patch_fn(filt_v, dataset=ds, molecule_id=mid, context=f"{context}:vouched", parent_exclusions=frozenset(vouch_excl))
        for vr in filt_v:
            if not R35._is_parent_grounded(vr):
                continue
            vk = str(vr["key"])
            hit = key_to_row_rank.get(vk)
            if hit is None:
                continue
            ii, base_rnk = hit
            sp_n = float(sp_all_m[ii])
            if not math.isfinite(sp_n):
                continue
            f_v = float(f_m[ii])
            row = {k: v for k, v in vr.items() if k not in ("novel_w13c1_h2", "novel_w13c1_h1_bce")}
            vouched_rows.append({
                **row, "molecule_id": mid, "key": vk, "smiles": str(smiles_m_all[ii]),
                "formula_key": int(fk_m[ii]), "formula_rank": int(frank_m[ii]),
                "formula": f_v, "sp_neural": sp_n, "sp_plus_f": sp_n + f_v,
                "score": float(tot_m[ii]), "base_rank": int(base_rnk), "rank": int(base_rnk),
                "glacier_v2": float(gl[ii]), "ranker_z": float(rk[ii]),
                "flare_v1": float(f1[ii]), "flare_v2": float(f2[ii]), "iceberg_bf": float(ice[ii]),
                **_vouch_w13(h2_all, h1_all, ii),
            })
        return novels, vouched_rows

    # Arms in `patch_arms` see `row_patch_fn`-patched rows; the others see the unpatched rows.
    by_patch: dict[bool, tuple[list, list]] = {}
    novels_by_arm: dict[str, list[dict[str, Any]]] = {}
    vouched_by_arm: dict[str, list[dict[str, Any]]] = {}
    Xn: dict[str, np.ndarray] = {}
    Xv: dict[str, np.ndarray] = {}
    for arm, schema in ARMS.items():
        patch = row_patch_fn is not None and arm in patch_arms
        if patch not in by_patch:
            by_patch[patch] = _rows(patch)
        nov, vou = by_patch[patch]
        novels_by_arm[arm], vouched_by_arm[arm] = nov, vou
        Xn[arm] = SM.extract_multicond_features(nov, known_ctx, schema=schema, parent_smiles_map=psmap, murcko_cache=mcache)
        Xv[arm] = SM.extract_multicond_features(vou, known_ctx, schema=schema, parent_smiles_map=psmap, murcko_cache=mcache)
    return {
        "is_promoted": is_promoted, "known_rows": known_rows, "consensus_by_key": consensus_by_key,
        "novels": novels_by_arm, "vouched_rows": vouched_by_arm, "Xn": Xn, "Xv": Xv,
    }


def precompute_dev04(
    univ: Mapping[str, Any],
    *,
    mode: str,
    vouch_cache,
    extlib_map,
    apply_t08: bool,
    row_patch_fn: RowPatchFn | None = None,
    patch_arms: Sequence[str] = ("ma0d",),
    only_pairs: set[tuple[str, str]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """dev04 Cond A / Cond B records (`T33` stack when `apply_t08`, else the `0.492` stack)."""
    t0 = time.time()
    murcko_cache: dict[str, str] = {}
    out: dict[str, list[dict[str, Any]]] = {}
    for ds in R35.DEV04_DATASETS:
        _log(f"dev04 [{mode}] starting {ds}.")
        ds_recs: list[dict[str, Any]] = []
        for ds_k, mid in sorted(p for p in univ["mol_meta"] if p[0] == ds):
            if only_pairs is not None and (ds_k, mid) not in only_pairs:
                continue
            cdf = univ["mol_cands"].get((ds_k, mid))
            tkeys = univ["mol_meta"][(ds_k, mid)]["truth_keys"]
            _, fold = univ["cluster_folds"][(ds_k, mid)]
            if cdf is None or cdf.empty:
                empty = {"ds": ds_k, "mid": mid, "fold": int(fold), "tkeys": tkeys}
                ds_recs.append({**empty, "cond": {c: {**empty, **_empty_rec()} for c in ("A", "B")}})
                continue
            cond_recs: dict[str, dict[str, Any]] = {}
            for cond in ("A", "B"):
                df_m = cdf[~cdf["key"].astype(str).isin(tkeys)].reset_index(drop=True) if cond == "B" else cdf
                if df_m.empty:
                    cond_recs[cond] = {"ds": ds_k, "mid": mid, "fold": int(fold), "tkeys": tkeys, **_empty_rec()}
                    continue
                tot_base = df_m["tot_base"].to_numpy(dtype=np.float64)
                sp_all = df_m["sp_all"].to_numpy(dtype=np.float64)
                keys_all = df_m["key"].astype(str).to_numpy()
                ann_m = np.array([BAC._is_key_annotated(str(k), univ["flags_by_key"], masked_keys=None) for k in keys_all], dtype=bool)
                sl_m = df_m["in_shortlist"].to_numpy(dtype=bool)
                sp_override = None
                spf_override = None
                tot_m = tot_base
                if apply_t08 and bool(sl_m.any()):
                    sl_idx = np.flatnonzero(sl_m)
                    sp_new, _ = blend_from_raw_w13c1(
                        sp_all[sl_idx], df_m["w13c1_h2"].to_numpy(dtype=np.float64)[sl_idx],
                        df_m["w13c1_h1_bce"].to_numpy(dtype=np.float64)[sl_idx],
                        np.zeros(len(sl_idx), dtype=np.int64), 1, base_score=tot_base[sl_idx],
                        is_pubchem_only=~ann_m[sl_idx], mode="mol_top1_pubchem", w_base=0.02, w_pub=0.35, h1_frac=0.25,
                    )
                    sp_override = sp_all.copy()
                    sp_override[sl_idx] = sp_new
                    tot_m = tot_base.copy()
                    tot_m[sl_idx] = tot_base[sl_idx] + (sp_new - sp_all[sl_idx])
                    spf_override = sp_override + df_m["formula"].to_numpy(dtype=np.float64)
                lib_m = df_m[f"lib_{mode}_t1a"].to_numpy(dtype=np.float64)
                cut_m = np.full(len(df_m), 0.75, dtype=np.float64)
                cut_m = np.where(df_m["e180_mask"].to_numpy(dtype=bool), np.maximum(cut_m, 0.90), cut_m)
                if extlib_map is not None:
                    lib_m, cut_m = T33E._apply_extlib_to_mol_lib(df_m, lib_m, cut_m, extlib_map.get((ds_k, mid)), ext_cutoff=0.82)
                parent_excl = (set(tkeys) | set(univ["e180_keys"])) if cond == "B" else set(univ["e180_keys"])
                rec = _build_record(
                    df_m=df_m, mid=mid, ds=ds_k, tkeys=tkeys, tot_m=tot_m,
                    frank_m=df_m["formula_rank"].to_numpy(dtype=np.int32), lib_m=lib_m, cut_m=cut_m,
                    sp_all_override=sp_override, sp_f_override=spf_override,
                    ann_fn=lambda ks, _f=univ["flags_by_key"]: bool(BAC._is_key_annotated(ks, _f, masked_keys=None)),
                    psmap=univ["parent_smiles_map"], mcache=murcko_cache, patch_arms=patch_arms,
                    novel_source=lambda _c=cond: univ["reach_novels"].get((ds_k, f"{mode}_{_c}", mid), ()),
                    vouch_rows_raw=vouch_cache.get((ds_k, mid), ()),
                    parent_excl=parent_excl, vouch_extra_excl=set(),
                    gen_filter=lambda rows, p: BAD.filter_generated_by_parent_exclusion(rows, p) if rows else [],
                    row_patch_fn=row_patch_fn, context=f"dev04:{mode}_{cond}",
                )
                cond_recs[cond] = {"ds": ds_k, "mid": mid, "fold": int(fold), "tkeys": tkeys, **rec}
            ds_recs.append({"ds": ds_k, "mid": mid, "tkeys": tkeys, "fold": int(fold), "cond": cond_recs})
        out[ds] = ds_recs
        _log(f"dev04 [{mode}] finished {ds}: {len(ds_recs)} queries.")
    _log(f"Precomputed dev04 [{mode}] (t08={apply_t08}) in {time.time() - t0:.1f}s.")
    return out


# ---------------------------------------------------------------------------
# Nested T15 fits
# ---------------------------------------------------------------------------

def build_episodes(univ: Mapping[str, Any], *, row_patch_fn: RowPatchFn | None = None) -> tuple[list, np.ndarray]:
    """Non-sealed 5-condition episodes (identical to `R35.get_or_train_t15_oof_models`)."""
    t0 = time.time()
    where: dict[str, str] = {"dataset": "", "molecule_id": ""}
    fp_cache: dict[str, Any] = {}
    episodes: list[SM.EpisodeRecord] = []
    folds: list[int] = []
    if row_patch_fn is None:
        global _EPISODE_UNIVERSE
        _EPISODE_UNIVERSE = univ
        digest = hashlib.sha256(Path(SM.__file__).read_bytes() +
            (INPUTS / "dev04_cube/manifest.json").read_bytes() + b"ma0d-episode-cache-v1").hexdigest()[:20]
        cache_dir = OUT / "w15_ma0d_seed_parent/episode_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"baseline_{digest}.jsonl"
        if cache_path.is_file():
            with cache_path.open() as stream:
                for line in stream:
                    payload = json.loads(line)
                    ep = payload["episode"]
                    ep["truth_keys"] = frozenset(ep["truth_keys"])
                    ep["parent_exclusions"] = frozenset(ep.get("parent_exclusions", ()))
                    ep["y_gen"] = np.asarray(ep["y_gen"], dtype=np.float64)
                    pair = ep["dataset"], ep["molecule_id"]
                    if pair not in strict_io.dev04_pairs() or pair not in univ["cluster_folds"]:
                        raise PermissionError("baseline episode cache contains a non-development query")
                    cid, expected_fold = univ["cluster_folds"][pair]
                    if ep["cluster_id"] != cid or cid in univ["sealed_clusters"] or int(payload["fold"]) != int(expected_fold):
                        raise ValueError("baseline episode cache has stale cluster/fold provenance")
                    episodes.append(SM.EpisodeRecord(**ep))
                    folds.append(int(payload["fold"]))
            _log(f"Loaded {len(episodes):,} baseline episodes from the matching dev-only cache.")
            return episodes, np.asarray(folds, dtype=np.int64)
        temporary = cache_path.with_suffix(".tmp")
        stream = temporary.open("w")
        with ProcessPoolExecutor(max_workers=2, mp_context=get_context("fork")) as pool:
            for i, (eps, fold) in enumerate(pool.map(_baseline_episode_job, sorted(univ["mol_meta"]), chunksize=4)):
                episodes.extend(eps)
                folds.extend([int(fold)] * len(eps))
                for ep in eps:
                    stream.write(json.dumps({"fold": int(fold), "episode": asdict(ep)}, default=_json_default) + "\n")
                if (i + 1) % 500 == 0:
                    _log(f"Baseline episode queries finished {i+1}/{len(univ['mol_meta'])}")
        stream.close()
        temporary.replace(cache_path)
        _log(f"Built {len(episodes):,} non-sealed episodes in {time.time() - t0:.1f}s.")
        return episodes, np.asarray(folds, dtype=np.int64)
    for query_index, pair in enumerate(sorted(univ["mol_meta"].keys())):
        if query_index % 100 == 0:
            _log(f"Treatment episode queries {query_index}/{len(univ['mol_meta'])}; emitted {len(episodes):,} episodes.")
        ds, mid = pair
        cid, fold = univ["cluster_folds"][pair]
        if cid in univ["sealed_clusters"]:
            continue
        cdf = univ["mol_cands"].get(pair)
        if cdf is None or cdf.empty:
            continue
        meta = univ["mol_meta"][pair]
        novs_b = univ["reach_novels"].get((ds, "noref_B", mid), ())
        novs_a = univ["reach_novels"].get((ds, "noref_A", mid), ())
        if not novs_b and not novs_a:
            continue
        ep_callback = (lambda rows, *, condition, parent_exclusions: row_patch_fn(rows,
            dataset=ds, molecule_id=mid, context=f"episodes:{condition}", parent_exclusions=parent_exclusions)) if row_patch_fn else None
        eps = SM.build_five_condition_episodes_for_molecule(
            dataset=ds, molecule_id=mid, cluster_id=cid, truth_keys=meta["truth_keys"], truth_smiles=meta["smiles"],
            cand_df=cdf, cond_b_novels=novs_b, cond_a_novels=novs_a, flags_by_key=univ["flags_by_key"],
            weight_cfg=univ["weight_cfg"], parent_smiles_map=univ["parent_smiles_map"], e180_keys=univ["e180_keys"],
            include_w13c1=True, fp_cache=fp_cache, parent_pool_recompute=ep_callback,
        )
        for ep in eps:
            episodes.append(ep)
            folds.append(int(fold))
    _log(f"Built {len(episodes):,} non-sealed episodes in {time.time() - t0:.1f}s.")
    return episodes, np.asarray(folds, dtype=np.int64)


def fit_nested_t15(
    episodes_by_arm: Mapping[str, tuple[Sequence[SM.EpisodeRecord], np.ndarray]],
    psmap: Mapping[str, str],
) -> tuple[dict[tuple[str, int, int | None], SM.MultiCondSpecialist], dict[str, Any]]:
    """`models[(arm, f, None)]` = outer fold `f`; `models[(arm, f, g)]` = inner fold `g` of outer `f`."""
    from threadpoolctl import threadpool_limits

    mcache: dict[str, str] = {}
    models: dict[tuple[str, int, int | None], SM.MultiCondSpecialist] = {}
    stats: dict[str, Any] = {}
    for arm, schema in ARMS.items():
        t0 = time.time()
        episodes, ep_folds = episodes_by_arm[arm]
        X_list = [
            SM.extract_multicond_features(ep.novel_rows, ep.known_ctx, schema=schema, parent_smiles_map=psmap, murcko_cache=mcache)
            for ep in episodes
        ]
        y_list = [ep.y_gen for ep in episodes]
        row_f = np.concatenate([np.full(len(y), f, dtype=np.int64) for y, f in zip(y_list, ep_folds)])
        X_all = np.vstack(X_list)
        y_all = np.concatenate(y_list)
        if schema in getattr(SM, "W13C1_ROW_SCHEMAS", ()):
            j_has = SM.FEATURES_BY_SCHEMA[schema].index("has_novel_w13c1")
            stats[f"{arm}_episode_rows_has_novel_w13c1"] = round(float(np.mean(X_all[:, j_has])), 6)
        stats[f"{arm}_episode_rows"] = int(len(y_all))
        jobs: list[tuple[int, int | None]] = [(f, None) for f in FOLDS] + [(f, g) for f in FOLDS for g in FOLDS if g != f]
        with threadpool_limits(limits=TRAIN_THREADS):
            for f, g in jobs:
                held = {f} if g is None else {f, g}
                tr = ~np.isin(row_f, list(held))
                seed = 42 + f if g is None else 42 + 10 * (f + 1) + g
                models[(arm, f, g)] = SM.MultiCondSpecialist(
                    l2=5.0, hgbr_max_iter=180, feature_schema=schema, random_state=seed,
                ).fit(X_all[tr], y_all[tr])
                train_clusters = sorted({ep.cluster_id for ep, fold in zip(episodes, ep_folds) if int(fold) not in held})
                held_clusters = {ep.cluster_id for ep, fold in zip(episodes, ep_folds) if int(fold) in held}
                if set(train_clusters) & held_clusters:
                    raise RuntimeError("nested fit has an overlapping training/test cluster")
                SM.save_multicond_specialist(models[(arm, f, g)],
                    WORK_DIR / "nested_models" / arm / f"outer_{f}_inner_{g}", policy=R35.T15_ARMA_POLICY,
                    parity_X=X_all[tr][:1024], provenance={"held_folds": sorted(held),
                        "train_cluster_ids": train_clusters, "training_rows": int(tr.sum()),
                        "p_shipped_used": False, "feature_schema": schema})
        _log(f"Fit {len(jobs)} nested T15 models for arm={arm} ({schema}) in {time.time() - t0:.1f}s.")
    return models, stats


def attach_probabilities(
    recs: Sequence[dict[str, Any]],
    models: Mapping[tuple[str, int, int | None], SM.MultiCondSpecialist],
    *,
    inner: bool,
) -> None:
    """`p_out[arm]` from the outer model of the record's fold; with `inner`, `p_in[arm][f]` for every outer
    fold `f != record fold` from the inner model `(arm, f, record fold)`."""
    for r in recs:
        g = int(r["fold"])
        r["p_out"], r["pv_out"], r["p_in"], r["pv_in"] = {}, {}, {}, {}
        for arm in ARMS:
            xn, xv = r["Xn"][arm], r["Xv"][arm]
            m = models[(arm, g, None)]
            r["p_out"][arm] = m.predict_proba(xn) if len(xn) else np.zeros(0)
            r["pv_out"][arm] = m.predict_proba(xv) if len(xv) else np.zeros(0)
            if inner:
                r["p_in"][arm], r["pv_in"][arm] = {}, {}
                for f in FOLDS:
                    if f == g:
                        continue
                    mi = models[(arm, f, g)]
                    r["p_in"][arm][f] = mi.predict_proba(xn) if len(xn) else np.zeros(0)
                    r["pv_in"][arm][f] = mi.predict_proba(xv) if len(xv) else np.zeros(0)


def fit_outer_allocators(bs_recs: Sequence[dict[str, Any]]) -> tuple[dict[tuple[str, int], BSA.BayesSlotAllocator], dict[str, Any]]:
    allocs: dict[tuple[str, int], BSA.BayesSlotAllocator] = {}
    for arm in ARMS:
        for f in FOLDS:
            tr = [
                {**r, "novels": r["novels"][arm], "vouched_rows": r["vouched_rows"][arm],
                 "p_nov": r["p_in"][arm][f], "p_vouch_spec": r["pv_in"][arm][f]}
                for r in bs_recs if int(r["fold"]) != f
            ]
            allocs[(arm, f)] = R35.fit_allocator_on_records(tr, novel_prob_key="p_nov", l2=5.0)
            allocs[(arm, f)].metadata.update(outer_held_fold=f, p_shipped_used=False,
                specialist_probabilities="inner-OOF excluding both outer and record folds",
                training_cluster_ids=sorted({str(r["cluster_id"]) for r in tr}))
            export_dir = WORK_DIR / "nested_allocators" / arm
            export_dir.mkdir(parents=True, exist_ok=True)
            allocs[(arm, f)].save_json(export_dir / f"outer_{f}.json")
    return allocs, {}


def rank_with(r: Mapping[str, Any], arm: str, alloc: BSA.BayesSlotAllocator) -> list[dict[str, Any]]:
    if not r["known_rows"] and not r["novels"][arm] and not r["vouched_rows"][arm]:
        return []
    p_n, p_v = r["p_out"][arm], r["pv_out"][arm]
    nov, vou = r["novels"][arm], r["vouched_rows"][arm]
    pk, pn, pv = alloc.predict_posteriors(
        r["known_rows"], r["consensus_by_key"], novel_rows=nov, novel_spec_probs=p_n,
        vouched_rows=vou, vouched_spec_probs=p_v,
    )
    prom_fb = (
        LIR.admit_specialist_candidates(r["known_rows"], nov, p_n, R35.T15_ARMA_POLICY, top_k=R35.CUT)
        if (r["is_promoted"] and nov) else list(r["known_rows"][:R35.CUT])
    )
    return BSA.allocate_from_posteriors(
        r["known_rows"], pk, novel_rows=nov, p_novel=pn, vouched_rows=vou, p_vouched=pv,
        promoted_fallback_rows=prom_fb if r["is_promoted"] else None, config=ALLOC_CFG, top_k=R35.CUT,
    )


def head_aurocs(recs: Sequence[Mapping[str, Any]], arm: str, allocs) -> dict[str, float]:
    ky, kp, ny, np_, vy, vp = [], [], [], [], [], []
    for r in recs:
        if r["is_promoted"] or not r["known_rows"]:
            continue
        pk, pn, pv = allocs[(arm, int(r["fold"]))].predict_posteriors(
            r["known_rows"], r["consensus_by_key"], novel_rows=r["novels"][arm], novel_spec_probs=r["p_out"][arm],
            vouched_rows=r["vouched_rows"][arm], vouched_spec_probs=r["pv_out"][arm],
        )
        t = r["tkeys"]
        ky += [1 if str(x["key"]) in t else 0 for x in r["known_rows"]]
        kp += list(pk)
        ny += [1 if str(x["key"]) in t else 0 for x in r["novels"][arm]]
        np_ += list(pn)
        vy += [1 if str(x["key"]) in t else 0 for x in r["vouched_rows"][arm]]
        vp += list(pv)
    out = {}
    for name, y, p in (("known", ky, kp), ("novel", ny, np_), ("vouched", vy, vp)):
        out[f"{name}_head_auroc"] = round(float(roc_auc_score(y, p)), 5) if len(set(y)) == 2 else None
    return out


def spec_aurocs(recs: Sequence[Mapping[str, Any]], arm: str) -> dict[str, float | None]:
    ny, np_, vy, vp = [], [], [], []
    for r in recs:
        if r["is_promoted"]:
            continue
        t = r["tkeys"]
        ny += [1 if str(x["key"]) in t else 0 for x in r["novels"][arm]]
        np_ += list(r["p_out"][arm])
        vy += [1 if str(x["key"]) in t else 0 for x in r["vouched_rows"][arm]]
        vp += list(r["pv_out"][arm])
    return {
        "novel_specialist_auroc": round(float(roc_auc_score(ny, np_)), 5) if len(set(ny)) == 2 else None,
        "vouched_specialist_auroc": round(float(roc_auc_score(vy, vp)), 5) if len(set(vy)) == 2 else None,
    }


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def evaluate_boards(boards, rank_fn, *, label):
    harms, ids = [], []
    def recorded(rec):
        rows = rank_fn(rec)
        first = str(rows[0]["key"]) if rows else ""
        known = str(rec["known_rows"][0]["key"]) if rec["known_rows"] else ""
        harms.append(-float(known in rec["tkeys"] and first != known) if rec["stratum"] in BAC.IN_DB_STRATA else 0.)
        ids.append({"dataset": rec["ds"], "molecule_id": rec["mid"]})
        return rows
    result = R35._eval_ranker_on_boards(boards, recorded, label=label)
    result["h_top1_values"], result["query_ids"] = np.asarray(harms), ids
    return result

def paired_bootstrap_presets(cand: Mapping[str, Any], base: Mapping[str, Any], *, n_boot: int = N_BOOT, seed: int = 20261206) -> dict[str, Any]:
    """Cluster-paired bootstrap over all 3 `boardsim_ac` presets + per stratum (same estimator as T34)."""
    strata = list(BAC.STRATA)
    c = np.asarray(cand["mrr_arr"], dtype=np.float64)
    b = np.asarray(base["mrr_arr"], dtype=np.float64)
    if not (np.array_equal(cand["clusters_arr"], base["clusters_arr"]) and np.array_equal(cand["strata_arr"], base["strata_arr"])):
        raise RuntimeError("paired bootstrap: arms are not aligned record by record")
    st, cl = cand["strata_arr"], cand["clusters_arr"]
    _, inv = np.unique(cl, return_inverse=True)
    n_cl = int(inv.max()) + 1
    cs = np.zeros((n_cl, len(strata)))
    bs = np.zeros((n_cl, len(strata)))
    cnt = np.zeros((n_cl, len(strata)))
    for si, s in enumerate(strata):
        m = st == s
        np.add.at(cs[:, si], inv[m], c[m])
        np.add.at(bs[:, si], inv[m], b[m])
        np.add.at(cnt[:, si], inv[m], 1.0)
    tot = np.maximum(cnt.sum(axis=0), 1.0)
    cm, bm = cs.sum(axis=0) / tot, bs.sum(axis=0) / tot
    rng = np.random.default_rng(seed)
    bd = np.empty((n_boot, len(strata)))
    for lo in range(0, n_boot, 1000):
        idx = rng.integers(0, n_cl, size=(min(1000, n_boot - lo), n_cl))
        bd[lo:lo + len(idx)] = (cs[idx].sum(axis=1) - bs[idx].sum(axis=1)) / np.maximum(cnt[idx].sum(axis=1), 1.0)
    out: dict[str, Any] = {"n_clusters": n_cl, "n_records": int(len(c)), "n_boot": n_boot, "expected_board_mrr": {}, "per_stratum": {}}
    for pname, wmap in BAC.BOARD_WEIGHT_PRESETS.items():
        w = np.array([float(wmap[s]) for s in strata])
        lo_, hi_ = np.quantile(bd @ w, [0.025, 0.975])
        out["expected_board_mrr"][pname] = {
            "cand": float(cm @ w), "base": float(bm @ w), "delta": float((cm - bm) @ w), "ci95": [float(lo_), float(hi_)],
        }
    for si, s in enumerate(strata):
        lo_, hi_ = np.quantile(bd[:, si], [0.025, 0.975])
        out["per_stratum"][s] = {"cand": float(cm[si]), "base": float(bm[si]), "delta": float(cm[si] - bm[si]), "ci95": [float(lo_), float(hi_)]}
    out["h_top1_indb"] = {"cand": float(cand["h_top1_indb"]), "base": float(base["h_top1_indb"]), "delta": float(cand["h_top1_indb"] - base["h_top1_indb"])}
    if "h_top1_values" in cand and "h_top1_values" in base:
        mask = np.isin(st, list(BAC.IN_DB_STRATA))
        dh = np.asarray(cand["h_top1_values"]) - np.asarray(base["h_top1_values"])
        hs, hn = np.zeros(n_cl), np.zeros(n_cl)
        np.add.at(hs, inv[mask], dh[mask])
        np.add.at(hn, inv[mask], 1.)
        samples = []
        for lo in range(0, n_boot, 1000):
            idx = rng.integers(0, n_cl, size=(min(1000, n_boot-lo), n_cl))
            samples.extend(hs[idx].sum(1) / np.maximum(hn[idx].sum(1), 1.))
        out["h_top1_indb"]["ci95"] = np.quantile(samples, [.025, .975]).tolist()
    out["t1_harm_all"] = {"cand": int(cand["t1_harm_all"]), "base": int(base["t1_harm_all"])}
    out["mean_gen_in_top25"] = {"cand": float(cand["mean_gen_in_top25"]), "base": float(base["mean_gen_in_top25"])}
    return out


def mean_ci(d: np.ndarray, *, n_boot: int = N_BOOT, seed: int = 20261207) -> dict[str, Any]:
    d = np.asarray(d, dtype=np.float64)
    if len(d) == 0:
        return {"n": 0, "delta": 0.0, "ci95": [0.0, 0.0]}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for lo in range(0, n_boot, 1000):
        idx = rng.integers(0, len(d), size=(min(1000, n_boot - lo), len(d)))
        boots[lo:lo + len(idx)] = d[idx].mean(axis=1)
    lo_, hi_ = np.quantile(boots, [0.025, 0.975])
    return {
        "n": int(len(d)), "delta": float(d.mean()), "ci95": [float(lo_), float(hi_)],
        "n_better": int((d > 1e-12).sum()), "n_worse": int((d < -1e-12).sum()),
    }


def dev04_mode_compare(cand: Mapping[str, Any], base: Mapping[str, Any], univ: Mapping[str, Any]) -> dict[str, Any]:
    """Per-dataset and per-slice Cond A / Cond B / Section 6.1 Joint paired diffs (unrounded)."""
    ca, cb, ba, bb = cand["mrr_a"], cand["mrr_b"], base["mrr_a"], base["mrr_b"]
    ann = {
        p: any(BAC._is_key_annotated(str(tk), univ["flags_by_key"], masked_keys=None) for tk in meta["truth_keys"])
        for p, meta in univ["mol_meta"].items()
    }
    out: dict[str, Any] = {}
    slices: dict[str, Callable[[tuple[str, str]], bool]] = {
        "enveda_0_4": lambda p: p[0] == "enveda_natural_products",
        "timsbench": lambda p: p[0] == "timsbench_plant_standards",
        "enveda_0_4+timsbench": lambda p: p[0] in ("enveda_natural_products", "timsbench_plant_standards"),
        "public_np_0_4": lambda p: p[0] == "public_natural_products",
        "gnps_timstof_stress_0_4": lambda p: p[0] == "gnps_timstof_stress",
        "np_annotated": lambda p: bool(ann.get(p, False)),
        "dev_pubchem_only": lambda p: not bool(ann.get(p, False)),
        "dev04_all": lambda p: True,
    }
    for name, fn in slices.items():
        pa_ = sorted(p for p in ca if p in ba and fn(p))
        pb_ = sorted(p for p in cb if p in bb and fn(p))
        da = np.array([ca[p] - ba[p] for p in pa_])
        db = np.array([cb[p] - bb[p] for p in pb_])
        rec = {"cond_a": mean_ci(da), "cond_b": mean_ci(db)}
        both = sorted(set(pa_) & set(pb_))
        if both:
            dj = np.array([0.635 * (ca[p] - ba[p]) + 0.365 * (cb[p] - bb[p]) for p in both])
            rec["joint_6_1"] = mean_ci(dj)
            rec["cond_a_cand_mean"] = float(np.mean([ca[p] for p in pa_])) if pa_ else 0.0
            rec["cond_a_base_mean"] = float(np.mean([ba[p] for p in pa_])) if pa_ else 0.0
            rec["cond_b_cand_mean"] = float(np.mean([cb[p] for p in pb_])) if pb_ else 0.0
            rec["cond_b_base_mean"] = float(np.mean([bb[p] for p in pb_])) if pb_ else 0.0
        out[name] = rec
    per_mol: list[dict[str, Any]] = []
    all_mol = []
    for p in sorted(ca):
        if p[0] not in ("enveda_natural_products", "timsbench_plant_standards") or p not in ba:
            continue
        d_a = ca[p] - ba[p]
        d_b = (cb.get(p, 0.0) - bb.get(p, 0.0)) if (p in cb and p in bb) else None
        all_mol.append({"dataset": p[0], "molecule_id": p[1], "cond_a_diff": d_a, "cond_b_diff": d_b,
                        "joint_diff": .635*d_a+.365*d_b if d_b is not None else None,
                        "cond_a_cand": ca[p], "cond_a_base": ba[p], "cond_b_cand": cb.get(p), "cond_b_base": bb.get(p)})
        if d_a != 0.0 or (d_b is not None and d_b != 0.0):
            per_mol.append({"dataset": p[0], "molecule_id": p[1], "cond_a_diff": d_a, "cond_b_diff": d_b,
                            "cond_a_cand": ca[p], "cond_a_base": ba[p]})
    out["enveda_timsbench_nonzero_per_molecule"] = per_mol
    out["enveda_timsbench_all_per_molecule"] = all_mol
    out["enveda_timsbench_cond_a_regressions"] = sum(1 for x in per_mol if x["cond_a_diff"] < 0.0)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(
    argv: list[str] | None = None,
    *,
    row_patch_fn: RowPatchFn | None = None,
    patch_arms: Sequence[str] = ("ma0d",),
) -> int:
    strict_io.install_read_guards()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boards", type=int, default=BAC.DEFAULT_N_BOARDS)
    ap.add_argument("--smoke", action="store_true", help="tiny run: 2 boards, 120 dev04 molecules, no judge")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    R35.WORK_DIR = WORK_DIR / "r35_work"
    R35.RES_DIR = RES_DIR
    _log("=== MA-0D nested 5-fold OOF: measured-parent grounding on existing v3 Specialist features ===")

    t07_by_mol = R35.load_t07_raw_w13c1_map()
    univ = R35.load_dev04_universe(t07_by_mol)
    bad_pairs = [p for p in univ["mol_meta"] if p not in strict_io.dev04_pairs()]
    if bad_pairs:
        raise RuntimeError(f"{len(bad_pairs)} non-dev04 molecules in universe")
    cache = load_reach_w13c1_cache()
    att_univ = attach_novel_w13c1(univ["reach_novels"], cache)
    _log(f"Novel W13-C1 attached to dev04 universe pools: {att_univ}")
    dev_pairs = strict_io.dev04_pairs()
    vouch_noref = {k: v for k, v in R35.load_vouch_cache(R35.DEV04_DATASETS, mode="noref").items() if k in dev_pairs}
    vouch_twins = {k: v for k, v in R35.load_vouch_cache(R35.DEV04_DATASETS, mode="twins").items() if k in dev_pairs}
    for k, v in vouch_noref.items():
        vouch_twins.setdefault(k, v)

    built: dict[bool, tuple[list, np.ndarray]] = {}
    episodes_by_arm: dict[str, tuple[list, np.ndarray]] = {}
    for arm in ARMS:
        patch = row_patch_fn is not None and arm in patch_arms
        if patch not in built:
            eps_, folds_ = build_episodes(univ, row_patch_fn=row_patch_fn if patch else None)
            if args.smoke:
                keep = np.arange(len(eps_)) % 5 == 0
                eps_, folds_ = [e_ for e_, k_ in zip(eps_, keep) if k_], folds_[keep]
            built[patch] = (eps_, folds_)
        episodes_by_arm[arm] = built[patch]
    models, fit_stats = fit_nested_t15(episodes_by_arm, univ["parent_smiles_map"])
    del built, episodes_by_arm

    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_dev = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    del manifest_full
    bs_ctx = BAC.BoardSimContext(manifest_dev, log=_log)
    assert bs_ctx.casmi_files_read == 0
    att_bs = attach_novel_w13c1(bs_ctx.reach_novels, cache)
    _log(f"Novel W13-C1 attached to boardsim dev_2_3 pools: {att_bs}")
    n_boards = 2 if args.smoke else int(args.n_boards)
    boards = BAC.sample_virtual_boards(bs_ctx.manifest_df, n_boards=BAC.DEFAULT_N_BOARDS, board_size=BAC.DEFAULT_BOARD_SIZE)[:n_boards]
    ext_ref = Reference.from_parquet(EXTLIB_0ISO_PQ)
    extlib_bs = T33E._compute_extlib_map_for_molecules(ext_ref, bs_ctx.mol_cands, cutoff=0.82, min_matched=4)
    extlib_dev04 = T33E._compute_extlib_map_for_molecules(ext_ref, univ["mol_cands"], cutoff=0.82, min_matched=4)
    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_t33 = BAC.profile_spec_from_json("w14_fast_bundle")
    pol_0492 = spec_0492.build_admission_policy()
    ship_v1 = bs_ctx.get_specialist(spec_0492.deep_reach_specialist_dir)
    ship_sh = bs_ctx.get_specialist(spec_0492.deep_reach_shift_specialist_dir)
    w_sh = float(spec_0492.deep_reach_shift_blend_weight)

    # 0.492 reference on boards (cumulative framing): old W13-C1, no T08/T27, shipped specialist admission
    precomputed_bdn: dict[str, Any] = {}
    from pipeline.results.w14_t34_full_bundle import eval_t34_phase1_oof as T34E

    pre_0492 = T34E._precompute_boardsim_t34(
        bs_ctx, boards, spec_0492, t07_by_mol, None, vouch_noref, univ["cluster_folds"], univ["parent_smiles_map"],
        {f: models[("w14_full", f, None)] for f in FOLDS}, attach_t07=False, precomputed_bdn=precomputed_bdn,
    )
    res_0492 = evaluate_boards(
        pre_0492,
        lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_shipped"], pol_0492, top_k=R35.CUT) if r["novels"] else list(r["known_rows"][:R35.CUT]),
        label="shipped_0492",
    )
    del pre_0492
    T33E._attach_w13c1_to_ctx(bs_ctx, T33E._load_w13c1_map(T33E.T07_SCORES_PQ))
    pre_bs = precompute_boardsim(
        bs_ctx, boards, spec_t33, t07_by_mol, extlib_bs, vouch_noref, univ["cluster_folds"], univ["parent_smiles_map"],
        row_patch_fn=row_patch_fn, patch_arms=patch_arms, precomputed_bdn=precomputed_bdn,
    )
    bs_recs = [r for b in pre_bs for r in b["recs"]]
    attach_probabilities(bs_recs, models, inner=True)
    allocs, _ = fit_outer_allocators(bs_recs)
    _log("Fit 10 outer allocators (2 arms x 5 folds) on inner-OOF specialist probabilities.")

    res_bs = {arm: evaluate_boards(pre_bs, lambda r, _a=arm: rank_with(r, _a, allocs[(_a, int(r["fold"]))]), label=arm) for arm in ARMS}
    dev23 = {
        "ma0d_vs_w14_full": paired_bootstrap_presets(res_bs["ma0d"], res_bs["w14_full"]),
        "ma0d_vs_0492": paired_bootstrap_presets(res_bs["ma0d"], res_0492),
        "w14_full_vs_0492": paired_bootstrap_presets(res_bs["w14_full"], res_0492),
        "head_auroc": {arm: head_aurocs(bs_recs, arm, allocs) for arm in ARMS},
        "specialist_auroc": {arm: spec_aurocs(bs_recs, arm) for arm in ARMS},
    }
    e = dev23["ma0d_vs_w14_full"]["expected_board_mrr"]
    _log(f"dev_2_3 ma0d vs w14_full: default {e['default']['delta']:+.6f} {e['default']['ci95']} | "
         f"m6_sub1 {e['m6_sub1_calibrated']['delta']:+.6f} {e['m6_sub1_calibrated']['ci95']}")
    del pre_bs, bs_recs

    # dev04 (noref & twins)
    only_pairs = None
    if args.smoke:
        only_pairs = set(sorted(univ["mol_meta"])[:40]) | {p for p in univ["mol_meta"] if p[0] in ("enveda_natural_products", "timsbench_plant_standards")}
    dev04_out: dict[str, Any] = {}
    tag = f"_{args.tag}" if args.tag else ""
    for mode in ("noref", "twins"):
        vc = vouch_twins if mode == "twins" else vouch_noref
        pre_0492_d = T34E._precompute_dev04_t34(
            {**univ, "mol_meta": {p: m for p, m in univ["mol_meta"].items() if only_pairs is None or p in only_pairs}},
            mode=mode, vouch_cache=vc, extlib_map=None, ship_v1=ship_v1, ship_sh=ship_sh, w_sh=w_sh,
            arma_oof={f: models[("w14_full", f, None)] for f in FOLDS},
            oof_allocators={f: allocs[("w14_full", f)] for f in FOLDS}, apply_t08_cond=False,
        )
        pre_d = precompute_dev04(univ, mode=mode, vouch_cache=vc, extlib_map=extlib_dev04, apply_t08=True,
                                 row_patch_fn=row_patch_fn, patch_arms=patch_arms, only_pairs=only_pairs)
        all_d = [c for lst in pre_d.values() for e_ in lst for c in e_["cond"].values()]
        attach_probabilities(all_d, models, inner=False)
        res_0492_d = R35.write_dev04_and_judge(
            pre_0492_d, mode=mode, run_tag=f"ma0d_ref_0492{tag}",
            rank_fn=lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_shipped"], pol_0492, top_k=R35.CUT) if r["novels"] else list(r["known_rows"][:R35.CUT]),
            run_judge=False,
        )
        res_base = R35.write_dev04_and_judge(
            pre_d, mode=mode, run_tag=f"ma0d_nested_w14_full{tag}",
            rank_fn=lambda r: rank_with(r, "w14_full", allocs[("w14_full", int(r["fold"]))]), run_judge=False,
        )
        res_cand = R35.write_dev04_and_judge(
            pre_d, mode=mode, run_tag=f"ma0d_nested_candidate{tag}",
            rank_fn=lambda r: rank_with(r, "ma0d", allocs[("ma0d", int(r["fold"]))]), run_judge=False,
        )
        for key in ("mrr_a", "mrr_b"):
            for pair in res_base[key]:
                res_0492_d[key].setdefault(pair, 0.0)
        do_judge = not (args.no_judge or args.smoke)
        dev04_out[mode] = {
            "ma0d_vs_w14_full": dev04_mode_compare(res_cand, res_base, univ),
            "ma0d_vs_0492": dev04_mode_compare(res_cand, res_0492_d, univ),
            "w14_full_vs_0492": dev04_mode_compare(res_base, res_0492_d, univ),
            "judge_ma0d_vs_w14_full": run_judge(res_cand, res_base, mode=mode, run_tag=f"ma0d_vs_w14_full{tag}") if do_judge else None,
            "judge_ma0d_vs_0492": run_judge(res_cand, res_0492_d, mode=mode, run_tag=f"ma0d_vs_0492{tag}") if do_judge else None,
            "judge_w14_full_vs_0492": run_judge(res_base, res_0492_d, mode=mode, run_tag=f"w14_full_vs_0492{tag}") if do_judge else None,
            "specialist_auroc_cond_b": {arm: spec_aurocs([e_["cond"]["B"] for lst in pre_d.values() for e_ in lst if "B" in e_["cond"]], arm) for arm in ARMS},
            "ranked_dirs": {
                "ref_0492": [str(res_0492_d["dir_a"]), str(res_0492_d["dir_b"])],
                "w14_full": [str(res_base["dir_a"]), str(res_base["dir_b"])],
                "ma0d": [str(res_cand["dir_a"]), str(res_cand["dir_b"])],
            },
            "per_query_readings": [{"dataset": p[0], "molecule_id": p[1],
                "annotated": any(BAC._is_key_annotated(str(k), univ["flags_by_key"], masked_keys=None)
                    for k in univ["mol_meta"][p]["truth_keys"]),
                "baseline_a": res_base["mrr_a"][p], "baseline_b": res_base["mrr_b"][p],
                "treatment_a": res_cand["mrr_a"][p], "treatment_b": res_cand["mrr_b"][p]}
                for p in sorted(res_base["mrr_a"])],
        }
        j = dev04_out[mode]["ma0d_vs_w14_full"]["enveda_0_4+timsbench"]["joint_6_1"]
        _log(f"dev04 [{mode}] ma0d vs w14_full: enveda+tims joint {j['delta']:+.6f} {j['ci95']} | "
             f"judge={(dev04_out[mode]['judge_ma0d_vs_w14_full'] or {}).get('verdict')}")
        del pre_d, pre_0492_d, all_d

    gates = evaluate_gates(dev23, dev04_out)
    report = {
        "schema_version": "w15_ma0d_nested_oof/v1",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 1),
        "smoke": bool(args.smoke),
        "protocol": {
            "outer_folds": list(FOLDS), "inner": "4-fold (outer-training folds), cluster-disjoint",
            "arms": ARMS, "allocator": {k: getattr(ALLOC_CFG, k) for k in ("protect_library_hits", "max_novel_insertions", "max_vouch_insertions", "rank1_known_scale", "lock_rank1")},
            "p_shipped_in_allocator": False, "n_boot": N_BOOT, "n_boards": n_boards,
            "truth_absent_queries_in_denominator": True,
        },
        "novel_w13c1_attach": {"dev04_universe": att_univ, "boardsim_dev_2_3": att_bs},
        "fit_stats": fit_stats,
        "dev_2_3": dev23,
        "board_per_query_readings": {**res_bs, "reference_0492": res_0492},
        "dev04": dev04_out,
        "gates": gates,
        **strict_io.lock_receipt(),
    }
    name = "nested_oof_report_smoke.json" if args.smoke else f"nested_oof_report{tag}.json"
    (RES_DIR / name).write_text(json.dumps(report, indent=2, default=_json_default) + "\n", encoding="utf-8")
    _log(f"Wrote {RES_DIR / name} in {time.time() - t0:.1f}s. Gates: {json.dumps(gates['summary'])}")
    return 0


def run_judge(res: Mapping[str, Any], base: Mapping[str, Any] | None, *, mode: str, run_tag: str) -> dict[str, Any]:
    """`judge.py lao --tier dev04` on written ranked lists (this branch's name in the record)."""
    out_json = RES_DIR / f"judge_lao_{run_tag}_{mode}_dev04.json"
    cmd = [
        sys.executable, "-I", str(RES_DIR / "judge_dev_only.py"),
        "lao", "--tier", "dev04", "--mode", mode,
        "--cond-a-dir", str(res["dir_a"]), "--cond-b-dir", str(res["dir_b"]),
        "--branch", BRANCH, "--track", "track2", "--out-json", str(out_json), "--no-log",
    ]
    if base is not None:
        cmd += ["--base-a-dir", str(base["dir_a"]), "--base-b-dir", str(base["dir_b"]), "--verdict-mode", "incremental"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        _log(f"judge.py lao stderr:\n{proc.stderr}")
        raise RuntimeError(f"judge.py lao failed ({proc.returncode})")
    rep_ = json.loads(out_json.read_text(encoding="utf-8"))
    return {"verdict": rep_.get("verdict"), "reasons": rep_.get("reasons", []), "json": str(out_json.relative_to(ROOT))}


def evaluate_gates(dev23: Mapping[str, Any], dev04: Mapping[str, Any]) -> dict[str, Any]:
    e = dev23["ma0d_vs_w14_full"]["expected_board_mrr"]["m6_sub1_calibrated"]
    h = dev23["ma0d_vs_w14_full"]["h_top1_indb"]
    g: dict[str, Any] = {
        "dev_2_3_m6_sub1_ci_gt_0": bool(e["ci95"][0] > 0.0),
        "h_top1_non_degrading": bool(h["delta"] >= 0.0),
    }
    for mode, d in dev04.items():
        c = d["ma0d_vs_w14_full"]
        g[f"{mode}_enveda_tims_joint_ci_gt_0"] = bool(c["enveda_0_4+timsbench"]["joint_6_1"]["ci95"][0] > 0.0)
        g[f"{mode}_zero_cond_a_enveda_tims_regressions"] = bool(c["enveda_timsbench_cond_a_regressions"] == 0)
    g["summary"] = {"all_pass": all(v for k, v in g.items() if k != "summary")}
    return g


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


if __name__ == "__main__":
    raise SystemExit(main())
