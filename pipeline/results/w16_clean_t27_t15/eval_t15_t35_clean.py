"""Wave 16 Exp 3, tasks 1-2: clean stacking audit of T27, T15 (Arm A / Arm B) and T35 on `w15_ma1a_cv2_0492` (0 CU).

The clean base `w15_ma1a_cv2_0492` is rebuilt offline in both harnesses from the w15 study's saved scores:
  - shortlist neural spectral score replaced by `sp_sweep_4ch_w30_h0` (combiner_v2 4-channel swap, MA-1A pure h2 30%,
    per-fold out-of-fold channel scales; prior, formula and frag/loss/ana untouched; no external W13-C1, no T08);
  - `flare_v1` blanked (NaN) on known rows and on Track 2 generated candidates, so the production
    `flare_v1 -> flare_v2` fallbacks in `local_isomer_reranker` / `specialist_multicond` engage;
  - Track 2 generated candidates re-scored with the same fold config (correlation-aware missing-channel
    renormalisation + molecule shortlist mean anchor), exactly as `w15_ma1a_combiner_v2/eval_boardsim_dev23.py`;
  - the `w13c1_h2` / `w13c1_h1_bce` features that T15 Arm A and T35 consume are the MA-1A raw head scores (in production
    the clean profile's `subformula_ranker_file` is the MA-1A checkpoint, and fusion.py:828 fills `s["w13c1_h2"]` from it).
  `#59v2` and `#22` are on in the profile but neither offline harness models them (`boardsim_ac` lists them as
  unsupported knobs); every arm and the base share that omission, so paired differences are unaffected by it.

T15 and T35 are REFIT on the clean base: 5-condition episodes are rebuilt from the clean universe and 5-fold
cluster-disjoint out-of-fold T15 v3 models are trained (sealed_1_3 clusters excluded from training only: the dev04
evaluation below still scores their molecules; `boardsim_ac` reads split dev_2_3 only);
T35 Bayes allocators are refit 5-fold out-of-fold on clean `boardsim_ac dev_2_3` records with ZERO `p_shipped`.
NOT strictly nested: the allocator for outer fold f consumes T15 predictions from the shared 5-fold T15 models, whose
fold-g model (g != f) was trained on fold f labels. T35 numbers are therefore unsuitable for selection.
`p_shipped` (the shipped in-sample Stage 5 specialists) is used only by the base itself and by the as-shipped
T15 Arm A blend (`blend50`), which is reported for reference and flagged.

Strict locks: dev folds 0-4 only, `boardsim_ac` split `dev_2_3` only (`sealed_confirm_locked=False`), 0 CASMI reads.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads  # noqa: E402

configure_worker_threads(1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import bayes_slot_allocator as BSA  # noqa: E402
from pipeline.isomer_rank import local_isomer_reranker as LIR  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank import specialist_multicond as SM  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w14_t33_fast_bundle import eval_t33_dev_selection as T33E  # noqa: E402
from pipeline.results.w14_t34_full_bundle import eval_t34_phase1_oof as E34  # noqa: E402
from pipeline.results.w14_t35_bayes_rank1_placer import run_t35_bayes_rank1_placer as R35  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_boardsim_dev23 import _virtual_sp_missing_aware  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "w16_clean_t27_t15"
CV2_DIR = ROOT.parent / "mass-spec-w15-ma1a-combiner-v2" / "build" / "w15_ma1a_combiner_v2"
CV2_OOF_PQ = CV2_DIR / "oof_neural_scores.parquet"
CV2_CFGS = CV2_DIR / "combiner_v2_arms_configs.json"
MA1A_PQ = ROOT.parent / "mass-spec-6-513da9-ma1a-joint-rxn" / "build" / "w15_ma1a_lite" / "eval" / "ma1a_dev_scores.parquet"
EXTLIB_0ISO_PQ = INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet"
ARM = "sweep_4ch_w30_h0"
CUT = R35.CUT
TB = "timsbench_plant_standards"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------------------------- clean-base inputs


def load_clean_inputs() -> tuple[dict, dict, dict]:
    """Return ({(ds,mid): {key: (sp_ship, sp_w30)}}, {(ds,mid): {key: (h2, h1)}} for MA-1A, w30 fold configs)."""
    sp = pq.read_table(CV2_OOF_PQ, columns=["dataset", "molecule_id", "key", "sp_shipped_cv2", f"sp_{ARM}"]).to_pandas()
    ma = pq.read_table(MA1A_PQ, columns=["dataset", "molecule_id", "key", "h2", "h1_bce"]).to_pandas()
    for df in (sp, ma):
        bad = set(df["dataset"].astype(str).unique()) - set(DC.DEV_DATASETS)
        if bad:
            raise PermissionError(f"STRICT CASMI LOCK: non-dev datasets {sorted(bad)}")
    sp_lut: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
    for (ds, mid), g in sp.groupby(["dataset", "molecule_id"], sort=False):
        sp_lut[(str(ds), str(mid))] = {
            str(k): (float(a), float(b))
            for k, a, b in zip(g["key"].astype(str), g["sp_shipped_cv2"].to_numpy(np.float64), g[f"sp_{ARM}"].to_numpy(np.float64))
        }
    ma_lut: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
    for (ds, mid), g in ma.groupby(["dataset", "molecule_id"], sort=False):
        ma_lut[(str(ds), str(mid))] = {
            str(k): (float(a), float(b))
            for k, a, b in zip(g["key"].astype(str), g["h2"].to_numpy(np.float64), g["h1_bce"].to_numpy(np.float64))
        }
    cfgs = json.loads(CV2_CFGS.read_text())[ARM]
    return sp_lut, ma_lut, cfgs


def _fold_cfg(cfgs: Mapping[str, Any], ds: str, fold: str) -> Mapping[str, Any]:
    return cfgs["full_cfg"] if ds == TB else cfgs["fold_cfgs"][str(fold)]


def _comb_offset(cdf: pd.DataFrame, mm: Mapping[str, tuple[float, float]] | None, cfg: Mapping[str, Any]) -> float:
    """Molecule shortlist mean anchor (exact copy of the w15 boardsim recalibration)."""
    if cdf is None or not mm:
        return 0.0
    sl = cdf[cdf["in_shortlist"].to_numpy(dtype=bool)]
    sp_vals, raw = [], []
    for k, rk, gl, f2, ic in zip(sl["key"].astype(str), sl["cos_ens4"], sl["glacier_v2"], sl["flare_v2"], sl["iceberg_bf"]):
        hit = mm.get(k)
        if hit is None:
            continue
        sp_vals.append(hit[1])
        v = _virtual_sp_missing_aware(
            {"ranker_z": rk, "glacier_v2": gl, "flare_v1": float("nan"), "flare_v2": f2, "iceberg_bf": ic}, cfg, 0.0
        )
        if math.isfinite(v):
            raw.append(v)
    return (float(np.mean(sp_vals)) - float(np.mean(raw))) if (sp_vals and raw) else 0.0


def recalibrate_novels(
    reach_novels: dict, mol_cands: Mapping, sp_lut: Mapping, cfgs: Mapping, fold_of: Callable[[str, str], str]
) -> dict[str, int]:
    """In place: flare_v1 -> NaN and sp_neural re-scored with the w30 fold config + shortlist mean anchor."""
    n_rec = n_new = 0
    off_cache: dict[tuple[str, str], float] = {}
    for (ds, _mc, mid), recs in reach_novels.items():
        if not recs:
            continue
        cfg = _fold_cfg(cfgs, ds, fold_of(ds, mid))
        if (ds, mid) not in off_cache:
            off_cache[(ds, mid)] = _comb_offset(mol_cands.get((ds, mid)), sp_lut.get((ds, mid)), cfg)
        off = off_cache[(ds, mid)]
        for r in recs:
            r["flare_v1"] = float("nan")
            v = _virtual_sp_missing_aware(r, cfg, off)
            n_rec += 1
            if math.isfinite(v):
                r["sp_neural"] = v
                n_new += 1
    return {"novel_rows": n_rec, "rescored": n_new, "molecules": len(off_cache)}


def swap_df_to_clean(df: pd.DataFrame, mm: Mapping[str, tuple[float, float]] | None, ma: Mapping | None) -> dict[str, int]:
    """In place on a candidate frame with sp_all / tot_base / sp_plus_f / flare_v1 / w13c1_* columns."""
    df["flare_v1"] = np.nan
    stats = {"sl_rows": 0, "matched": 0, "parity_abs_err_max": 0.0}
    sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
    keys = df["key"].astype(str).to_numpy()
    if mm and len(sl_idx):
        sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
        tot = df["tot_base"].to_numpy(dtype=np.float64).copy()
        old = sp_all[sl_idx].copy()
        new = old.copy()
        for j, i in enumerate(sl_idx):
            hit = mm.get(keys[i])
            if hit is not None and math.isfinite(hit[1]):
                new[j] = hit[1]
                stats["matched"] += 1
                if math.isfinite(hit[0]) and math.isfinite(old[j]):
                    stats["parity_abs_err_max"] = max(stats["parity_abs_err_max"], abs(hit[0] - old[j]))
        sp_all[sl_idx] = new
        tot[sl_idx] = tot[sl_idx] + (new - old)
        df["sp_all"] = sp_all
        df["tot_base"] = tot
        df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
    stats["sl_rows"] = int(len(sl_idx))
    h2 = np.full(len(df), np.nan)
    h1 = np.full(len(df), np.nan)
    if ma:
        for i in sl_idx:
            hit = ma.get(keys[i])
            if hit is not None:
                h2[i], h1[i] = hit
    df["w13c1_h2"] = h2
    df["w13c1_h1_bce"] = h1
    return stats


# ------------------------------------------------------------------------------------- shared record construction


def _known_and_ctx(df_m, tot_m, frank_m, lib_m, cut_m, mid, ann_fn, sp_f_override=None):
    mol0 = np.zeros(len(df_m), dtype=np.int64)
    perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
    top_perm = perm[:CUT]
    sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64) if sp_f_override is None else sp_f_override
    f_m = df_m["formula"].to_numpy(dtype=np.float64)
    fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
    prior_m = df_m["prior"].to_numpy(dtype=np.float64)
    keys = df_m["key"].astype(str).to_numpy()
    gl = df_m["glacier_v2"].to_numpy(dtype=np.float64)
    rk = df_m["cos_ens4"].to_numpy(dtype=np.float64)
    f1 = df_m["flare_v1"].to_numpy(dtype=np.float64)
    f2 = df_m["flare_v2"].to_numpy(dtype=np.float64)
    known_rows: list[dict[str, Any]] = []
    fk_to_f: dict[int, tuple[float, int]] = {}
    for rnk, idx in enumerate(top_perm, start=1):
        ii = int(idx)
        fki = int(fk_m[ii])
        fk_to_f.setdefault(fki, (float(f_m[ii]), int(frank_m[ii])))
        known_rows.append({
            "molecule_id": mid, "key": str(keys[ii]), "rank": rnk, "score": float(tot_m[ii]),
            "sp_plus_f": float(sp_f_m[ii]), "prior": float(prior_m[ii]), "formula_key": fki,
            "formula_rank": int(frank_m[ii]), "promoted": bool(prom[ii]), "is_generated": False, "source": "index",
            "is_annotated": bool(ann_fn(str(keys[ii]))),
            "lib_sim": float(lib_m[ii]) if math.isfinite(float(lib_m[ii])) else 0.0,
            "glacier_v2": float(gl[ii]), "cos_ens4": float(rk[ii]), "flare_v1": float(f1[ii]), "flare_v2": float(f2[ii]),
        })
    default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)
    k_sp = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
    k_f2 = [float(f2[int(i)]) for i in top_perm if math.isfinite(float(f2[int(i)]))]
    k_g2 = [float(gl[int(i)]) for i in top_perm if math.isfinite(float(gl[int(i)]))]
    ctx_v1 = {
        "max_known_sp": max(k_sp) if k_sp else 0.0,
        "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
        "max_known_flare_v2": max(k_f2) if k_f2 else 0.0,
        "max_known_glacier_v2": max(k_g2) if k_g2 else 0.0,
        **LIR.known_rank_context(k_sp),
    }
    ctx_v3w = SM.build_known_context(known_rows, shortlist_df=df_m, include_w13c1=True)
    ctx_v3 = SM.build_known_context(known_rows, shortlist_df=df_m, include_w13c1=False)
    return perm, prom, known_rows, fk_to_f, default_f, ctx_v1, ctx_v3w, ctx_v3


def _score_novels(novels, ctx_v1, ctx_v3w, ctx_v3, fold, models, psm, mc):
    if not novels:
        z = np.zeros(0)
        return z, z, z
    X1 = LIR.extract_pool_features(novels, ctx_v1, schema=models["ship_v1"].feature_schema)
    p_ship = models["ship_v1"].predict_proba(X1)
    if models["ship_sh"] is not None and models["w_sh"] > 0.0:
        Xs = LIR.extract_pool_features(novels, ctx_v1, schema=models["ship_sh"].feature_schema)
        p_ship = (1.0 - models["w_sh"]) * p_ship + models["w_sh"] * models["ship_sh"].predict_proba(Xs)
    Xa = SM.extract_multicond_features(novels, ctx_v3w, schema=SM.FEATURE_SCHEMA_V3_W13C1, parent_smiles_map=psm, murcko_cache=mc)
    Xb = SM.extract_multicond_features(novels, ctx_v3, schema=SM.FEATURE_SCHEMA_V3, parent_smiles_map=psm, murcko_cache=mc)
    return p_ship, models["armA"][fold].predict_proba(Xa), models["armB"][fold].predict_proba(Xb)


def _vouched(perm, df_m, sl_m, tot_m, sp_m, mid, raw_v, ann_fn, filt_fn, ctx_v3w, fold, models, psm, mc):
    keys = df_m["key"].astype(str).to_numpy()
    smis = df_m["smiles"].astype(str).to_numpy()
    f_m = df_m["formula"].to_numpy(dtype=np.float64)
    fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
    fr_m = df_m["formula_rank"].to_numpy(dtype=np.int64)
    gl = df_m["glacier_v2"].to_numpy(dtype=np.float64)
    rk = df_m["cos_ens4"].to_numpy(dtype=np.float64)
    f1 = df_m["flare_v1"].to_numpy(dtype=np.float64)
    f2 = df_m["flare_v2"].to_numpy(dtype=np.float64)
    ice = df_m["iceberg_bf"].to_numpy(dtype=np.float64)
    out: list[dict[str, Any]] = []
    filt = filt_fn(raw_v) if raw_v else []
    if not filt:
        return out, np.zeros(0)
    top3 = {str(keys[int(i)]) for i in perm[:3]}
    k2r: dict[str, tuple[int, int]] = {}
    for rp, idx in enumerate(perm, start=1):
        ii = int(idx)
        if not sl_m[ii]:
            continue
        ks = str(keys[ii])
        if ks in top3 or rp < 4 or ann_fn(ks):
            continue
        k2r[ks] = (ii, rp)
    for vr in filt:
        if not R35._is_parent_grounded(vr):
            continue
        hit = k2r.get(str(vr["key"]))
        if hit is None:
            continue
        ii, br = hit
        sp_n = float(sp_m[ii])
        if not math.isfinite(sp_n):
            continue
        out.append({
            **vr, "molecule_id": mid, "key": str(vr["key"]), "smiles": str(smis[ii]), "formula_key": int(fk_m[ii]),
            "formula_rank": int(fr_m[ii]), "formula": float(f_m[ii]), "sp_neural": sp_n, "sp_plus_f": sp_n + float(f_m[ii]),
            "score": float(tot_m[ii]), "base_rank": int(br), "rank": int(br), "glacier_v2": float(gl[ii]),
            "ranker_z": float(rk[ii]), "flare_v1": float(f1[ii]), "flare_v2": float(f2[ii]), "iceberg_bf": float(ice[ii]),
        })
    if not out:
        return out, np.zeros(0)
    Xv = SM.extract_multicond_features(out, ctx_v3w, schema=SM.FEATURE_SCHEMA_V3_W13C1, parent_smiles_map=psm, murcko_cache=mc)
    return out, models["armA"][fold].predict_proba(Xv)


# ------------------------------------------------------------------------------------------------ boardsim_ac dev_2_3


def precompute_boardsim(ctx, boards, spec, univ, models, vouch_cache, extlib_map, *, ma_by_mol=None, pre_bdn=None):
    """Stages 1-4 of boardsim_ac (+ optional T27), then T15/T35 feature records (copy of T34 with Arm B added)."""
    t0 = time.time()
    pre_bdn = {} if pre_bdn is None else pre_bdn
    psm = univ["parent_smiles_map"]
    mc: dict[str, str] = {}
    out_boards = []
    for b_idx, board_df in enumerate(boards):
        n_mol = len(board_df)
        pairs = [(str(d), str(m)) for d, m in zip(board_df["dataset"], board_df["molecule_id"])]
        strata = board_df["stratum"].astype(str).tolist()
        dfs, excls, libs, cuts = [], [], [], []
        for (ds, mid), st in zip(pairs, strata):
            df_m, excl = BAC._prepare_molecule_stage1_stage2(ctx, ds, mid, st, spec)
            if ma_by_mol is not None:
                R35.attach_t07_w13c1_to_df(df_m, ma_by_mol.get((ds, mid)))
                sl_b = df_m["in_shortlist"].to_numpy(dtype=bool)
                df_m.loc[~sl_b, ["w13c1_h2", "w13c1_h1_bce"]] = np.nan
            dfs.append(df_m)
            excls.append(excl)
            lib_m, cut_m = BAC._library_scores_and_cutoff(
                df_m, spec, is_twins=st == "Class1_twins", is_light_le348=ctx.mol_info[(ds, mid)]["is_light_le348"]
            )
            if extlib_map is not None:
                lib_m, cut_m = T33E._apply_extlib_to_mol_lib(df_m, lib_m, cut_m, extlib_map.get((ds, mid)), ext_cutoff=0.82)
            libs.append(lib_m)
            cuts.append(cut_m)
        lens = [len(d) for d in dfs]
        offs = np.cumsum([0] + lens)
        mol_arr = np.repeat(np.arange(n_mol, dtype=np.int64), lens)
        cat = lambda col, dt: np.concatenate([d[col].to_numpy(dtype=dt) for d in dfs if len(d)])  # noqa: E731
        tot_arr = cat("tot_base", np.float64)
        frank_arr = cat("formula_rank", np.int32)
        lib_arr = np.concatenate([x for x in libs if len(x)])
        cut_arr = np.concatenate([x for x in cuts if len(x)])
        if spec.batch_delta_net and int(offs[-1]) > 0 and n_mol >= 2:
            cfg_bdn = BDN.RECOMMENDED_CONFIG
            spectra_list = [ctx.spectra_by_mol.get(mp, []) for mp in pairs]
            bkey = f"board_{int(board_df['board_id'].iat[0]) if 'board_id' in board_df.columns else b_idx}"
            if bkey not in pre_bdn:
                pre_bdn[bkey] = BDN.compute_batch_pairs(
                    spectra_list, sim_mode=cfg_bdn.sim_mode, min_matched=cfg_bdn.min_matched, window_da=cfg_bdn.window_da
                )
            tot_arr, _ = BDN.apply_batch_delta_network(
                mol_arr=mol_arr, n_mol=n_mol, mol_ids=[f"{d}:{m}" for d, m in pairs], tot=tot_arr, frank=frank_arr,
                keys=cat("key", object), smiles=cat("smiles", object), formula_key=cat("formula_key", np.uint64),
                spectra=spectra_list, lib_sim=lib_arr, lib_cut=cut_arr, batch_ids=None, config=cfg_bdn,
                precomputed_batch_pairs={"__all__": pre_bdn[bkey]},
            )
        recs = []
        for i, ((ds, mid), st) in enumerate(zip(pairs, strata)):
            s0, s1 = int(offs[i]), int(offs[i + 1])
            df_m = dfs[i]
            info = ctx.mol_info[(ds, mid)]
            tkeys = info["truth_keys"]
            cid, fold = univ["cluster_folds"].get((ds, mid), (str(info.get("cluster_id", f"{ds}:{mid}")), 0))
            fold = int(fold)
            base = {"ds": ds, "mid": mid, "mol_key": f"{ds}:{mid}", "cluster_id": cid, "fold": fold, "stratum": st, "tkeys": tkeys}
            if s1 <= s0:
                z = np.zeros(0)
                recs.append({**base, "is_promoted": False, "known_rows": [], "consensus_by_key": {}, "novels": [],
                             "p_shipped": z, "p_t15_armA_pure": z, "p_t15_armA_blend50": z, "p_t15_armB_pure": z,
                             "vouched_rows": [], "p_vouch_spec": z})
                continue
            tot_m, frank_m, lib_m, cut_m = tot_arr[s0:s1], frank_arr[s0:s1], lib_arr[s0:s1], cut_arr[s0:s1]
            masked = tkeys if st == "Class2B_unannot" else None
            ann_fn = lambda k, _m=masked: BAC._is_key_annotated(k, ctx.flags_by_key, masked_keys=_m)  # noqa: E731
            perm, prom, known_rows, fk_to_f, default_f, c1, c3w, c3 = _known_and_ctx(df_m, tot_m, frank_m, lib_m, cut_m, mid, ann_fn)
            sl_m = df_m["in_shortlist"].to_numpy(dtype=bool)
            consensus = BSA.compute_shortlist_consensus_by_key(
                df_m["key"].astype(str).to_numpy(), sl_m,
                {"cos_ens4": df_m["cos_ens4"].to_numpy(np.float64), "glacier_v2": df_m["glacier_v2"].to_numpy(np.float64),
                 "flare_v2": df_m["flare_v2"].to_numpy(np.float64), "w13c1_h2": df_m["w13c1_h2"].to_numpy(np.float64)},
                w13c1_h2=df_m["w13c1_h2"].to_numpy(np.float64), w13c1_h1_bce=df_m["w13c1_h1_bce"].to_numpy(np.float64),
            )
            is_c3 = st in BAC.CLASS3_STRATA
            excl = excls[i]
            p_excl = set(excl) | (ctx.e180_keys if spec.reach_exclude_e180_parents else set())
            del_ranks: set[int] = set()
            surv: list[str] = []
            if st == "Class3B_cluster":
                orig = ctx.mol_cands[(ds, mid)]
                ob = orig[~orig["key"].astype(str).isin(tkeys)]
                if not ob.empty:
                    oi = np.argsort(-np.nan_to_num(ob["tot_base"].to_numpy(np.float64), nan=-1e9), kind="mergesort")
                    for r1, ok in enumerate(ob["key"].astype(str).to_numpy()[oi][:15], start=1):
                        if ok in excl:
                            del_ranks.add(r1)
                surv = [str(df_m["smiles"].iat[int(j)]) for j in perm[:10]]

            def _filt(rows_in, pe):
                if not rows_in:
                    return []
                if st == "Class3B_cluster":
                    return BAD.filter_generated_by_parent_exclusion(
                        rows_in, pe, strict_tier3b=True, deleted_seed_ranks=del_ranks, surviving_top_seed_smiles=surv,
                        fp_cache=ctx._fp_cache,
                    )
                return BAD.filter_generated_by_parent_exclusion(rows_in, pe)

            mode_tag = "twins" if st == "Class1_twins" else "noref"
            raw = ctx.reach_novels.get((ds, f"{mode_tag}_{'B' if is_c3 else 'A'}", mid), ())
            novels = []
            for g in _filt(raw, p_excl):
                sv = float(g.get("sp_neural", float("nan")))
                if not math.isfinite(sv):
                    continue
                fv, fr = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                novels.append({**g, "formula": float(fv), "formula_rank": int(fr), "sp_plus_f": sv + float(fv)})
            p_ship, p_a, p_b = _score_novels(novels, c1, c3w, c3, fold, models, psm, mc)
            vrows, p_v = [], np.zeros(0)
            if not bool(prom.any()):
                vpe = set(p_excl) | (set(tkeys) if st == "Class2B_unannot" else set())
                vrows, p_v = _vouched(
                    perm, df_m, sl_m, tot_m, df_m["sp_all"].to_numpy(np.float64), mid, vouch_cache.get((ds, mid), ()),
                    ann_fn, lambda rv, _pe=vpe: _filt(rv, _pe), c3w, fold, models, psm, mc,
                )
            recs.append({**base, "is_promoted": bool(prom.any()), "known_rows": known_rows, "consensus_by_key": consensus,
                         "novels": novels, "p_shipped": p_ship, "p_t15_armA_pure": p_a,
                         "p_t15_armA_blend50": 0.5 * p_a + 0.5 * p_ship if len(p_a) else p_a, "p_t15_armB_pure": p_b,
                         "vouched_rows": vrows, "p_vouch_spec": p_v})
        out_boards.append({"board_idx": b_idx, "recs": recs})
    _log(f"precompute_boardsim[{spec.name}, t27={extlib_map is not None}] {time.time() - t0:.0f}s")
    return out_boards


def top1_hits(boards, rank_fn) -> np.ndarray:
    out = []
    for b in boards:
        for r in b["recs"]:
            m = rank_fn(r)
            out.append(bool(m) and str(m[0]["key"]) in r["tkeys"])
    return np.asarray(out, dtype=bool)


def compare_bs(cand, base, cand_top1, base_top1, strata) -> dict[str, Any]:
    out = E34._paired_bootstrap_presets(cand, base)
    c = np.asarray(cand["mrr_arr"])
    b = np.asarray(base["mrr_arr"])
    cl = np.asarray(cand["clusters_arr"])
    uc, inv = np.unique(cl, return_inverse=True)
    dsum = np.bincount(inv, weights=c - b, minlength=len(uc))
    cnt = np.bincount(inv, minlength=len(uc)).astype(np.float64)
    rng = np.random.default_rng(20261207)
    bi = rng.integers(0, len(uc), size=(2000, len(uc)))
    boots = dsum[bi].sum(axis=1) / cnt[bi].sum(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    indb = np.isin(np.asarray(strata), list(BAC.IN_DB_STRATA))
    lost = indb & base_top1 & ~cand_top1
    gained = indb & ~base_top1 & cand_top1
    out["overall"] = {"delta_exact": float((c - b).mean()), "delta": round(float((c - b).mean()), 6),
                      "ci95": [round(float(lo), 6), round(float(hi), 6)]}
    out["H_top1_paired_indb"] = {
        "lost": int(lost.sum()), "gained": int(gained.sum()), "n_indb": int(indb.sum()),
        "net_rate": round(float((gained.sum() - lost.sum()) / max(indb.sum(), 1)), 6),
    }
    out["exact_per_stratum"] = {s: float((c - b)[np.asarray(strata) == s].mean()) for s in BAC.STRATA}
    return out


# ---------------------------------------------------------------------------------------------------------- dev04


def precompute_dev04(univ, mode, vouch_cache, extlib_map, models, allocs):
    t0 = time.time()
    psm = univ["parent_smiles_map"]
    mc: dict[str, str] = {}
    out: dict[str, list] = {}
    for ds in R35.DEV04_DATASETS:
        lst = []
        for dsk, mid in [p for p in sorted(univ["mol_meta"]) if p[0] == ds]:
            cdf = univ["mol_cands"].get((dsk, mid))
            if cdf is None or cdf.empty:
                continue
            tkeys = univ["mol_meta"][(dsk, mid)]["truth_keys"]
            fold = int(univ["cluster_folds"][(dsk, mid)][1])
            cond_recs = {}
            for cond in ("A", "B"):
                df_m = cdf[~cdf["key"].astype(str).isin(tkeys)].reset_index(drop=True) if cond == "B" else cdf
                if df_m.empty:
                    continue
                tot_m = df_m["tot_base"].to_numpy(np.float64)
                frank_m = df_m["formula_rank"].to_numpy(np.int32)
                lib_m = df_m[f"lib_{'twins' if mode == 'twins' else 'noref'}_t1a"].to_numpy(np.float64)
                cut_m = np.where(df_m["e180_mask"].to_numpy(bool), 0.90, 0.75).astype(np.float64)
                if extlib_map is not None:
                    lib_m, cut_m = T33E._apply_extlib_to_mol_lib(df_m, lib_m, cut_m, extlib_map.get((dsk, mid)), ext_cutoff=0.82)
                ann_fn = lambda k: BAC._is_key_annotated(k, univ["flags_by_key"], masked_keys=None)  # noqa: E731
                perm, prom, known_rows, fk_to_f, default_f, c1, c3w, c3 = _known_and_ctx(df_m, tot_m, frank_m, lib_m, cut_m, mid, ann_fn)
                sl_m = df_m["in_shortlist"].to_numpy(bool)
                consensus = BSA.compute_shortlist_consensus_by_key(
                    df_m["key"].astype(str).to_numpy(), sl_m,
                    {"cos_ens4": df_m["cos_ens4"].to_numpy(np.float64), "glacier_v2": df_m["glacier_v2"].to_numpy(np.float64),
                     "flare_v2": df_m["flare_v2"].to_numpy(np.float64), "w13c1_h2": df_m["w13c1_h2"].to_numpy(np.float64)},
                    w13c1_h2=df_m["w13c1_h2"].to_numpy(np.float64), w13c1_h1_bce=df_m["w13c1_h1_bce"].to_numpy(np.float64),
                )
                pe = (set(tkeys) | univ["e180_keys"]) if cond == "B" else set(univ["e180_keys"])
                raw = univ["reach_novels"].get((dsk, f"{mode}_{cond}", mid), ())
                novels = []
                for g in (BAD.filter_generated_by_parent_exclusion(raw, pe) if raw else []):
                    sv = float(g.get("sp_neural", float("nan")))
                    if not math.isfinite(sv):
                        continue
                    fv, fr = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                    novels.append({**g, "formula": float(fv), "formula_rank": int(fr), "sp_plus_f": sv + float(fv)})
                p_ship, p_a, p_b = _score_novels(novels, c1, c3w, c3, fold, models, psm, mc)
                vrows, p_v = [], np.zeros(0)
                if not bool(prom.any()):
                    vrows, p_v = _vouched(
                        perm, df_m, sl_m, tot_m, df_m["sp_all"].to_numpy(np.float64), mid, vouch_cache.get((dsk, mid), ()),
                        ann_fn, lambda rv, _pe=pe: BAD.filter_generated_by_parent_exclusion(rv, _pe), c3w, fold, models, psm, mc,
                    )
                pk, pn, pv = allocs[fold].predict_posteriors(
                    known_rows, consensus, novel_rows=novels, novel_spec_probs=p_a, vouched_rows=vrows, vouched_spec_probs=p_v
                )
                cond_recs[cond] = {
                    "ds": dsk, "mid": mid, "fold": fold, "tkeys": tkeys, "is_promoted": bool(prom.any()),
                    "known_rows": known_rows, "novels": novels, "p_shipped": p_ship, "p_t15_armA_pure": p_a,
                    "p_t15_armA_blend50": 0.5 * p_a + 0.5 * p_ship if len(p_a) else p_a, "p_t15_armB_pure": p_b,
                    "vouched_rows": vrows, "p_vouch_spec": p_v, "p_known": pk, "p_novel": pn, "p_vouched": pv,
                }
            lst.append({"ds": dsk, "mid": mid, "tkeys": tkeys, "cond": cond_recs})
        out[ds] = lst
    _log(f"precompute_dev04[{mode}, t27={extlib_map is not None}] {time.time() - t0:.0f}s")
    return out


def dev04_slices(cand: Mapping, base: Mapping, pub_only: set, cand_t1: Mapping | None = None, base_t1: Mapping | None = None):
    """Cond A, Cond B and Joint (0.635 A + 0.365 B) per slice; exact unrounded deltas + 2,000-rep bootstrap."""
    defs = {
        "enveda_0_4": lambda p: p[0] == "enveda_natural_products",
        "timsbench": lambda p: p[0] == TB,
        "enveda+timsbench": lambda p: p[0] in ("enveda_natural_products", TB),
        "public_np_0_4": lambda p: p[0] == "public_natural_products",
        "np_0_4": lambda p: p[0] in ("enveda_natural_products", TB, "public_natural_products"),
        "dev_pubchem_only": lambda p: p in pub_only,
        "gnps_0_4": lambda p: p[0] == "gnps_timstof_stress",
        "dev_0_4": lambda p: True,
    }
    out: dict[str, Any] = {}
    rng = np.random.default_rng(20261207)
    for name, fn in defs.items():
        pairs = sorted(p for p in cand["mrr_a"] if fn(p) and p in base["mrr_a"] and p in cand["mrr_b"] and p in base["mrr_b"])
        if not pairs:
            continue
        da = np.array([cand["mrr_a"][p] - base["mrr_a"][p] for p in pairs])
        db = np.array([cand["mrr_b"][p] - base["mrr_b"][p] for p in pairs])
        dj = 0.635 * da + 0.365 * db
        rec: dict[str, Any] = {"n": len(pairs)}
        for lab, arr in (("cond_a", da), ("cond_b", db), ("joint", dj)):
            bi = rng.integers(0, len(arr), size=(2000, len(arr)))
            lo, hi = np.quantile(arr[bi].mean(axis=1), [0.025, 0.975])
            rec[lab] = {"delta_exact": float(arr.mean()), "ci95": [round(float(lo), 6), round(float(hi), 6)],
                        "wins": int((arr > 1e-12).sum()), "losses": int((arr < -1e-12).sum())}
        if cand_t1 is not None and base_t1 is not None:
            lost = sum(1 for p in pairs if base_t1.get(p, False) and not cand_t1.get(p, False))
            gained = sum(1 for p in pairs if not base_t1.get(p, False) and cand_t1.get(p, False))
            rec["cond_a_top1"] = {"lost": lost, "gained": gained}
        out[name] = rec
    return out


def dev04_top1(pre: Mapping, rank_fn) -> dict:
    out = {}
    for ds, lst in pre.items():
        for e in lst:
            r = e["cond"].get("A")
            if r is not None:
                m = rank_fn(r)
                out[(ds, e["mid"])] = bool(m) and str(m[0]["key"]) in e["tkeys"]
    return out


# ------------------------------------------------------------------------------------------------------------ main


def main() -> int:
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    R35.WORK_DIR, R35.RES_DIR = WORK_DIR, RES_DIR
    sp_lut, ma_lut, cfgs = load_clean_inputs()
    assert cfgs["full_cfg"]["global_weights"].get("flare_v1", 0.0) in (0.0, None) or "flare_v1" not in cfgs["full_cfg"]["channels"]

    # ---- dev04 universe (T35 loader) -> clean base
    univ = R35.load_dev04_universe(R35.load_t07_raw_w13c1_map())
    cube_fold = {(d, m): str(univ["mol_meta"][(d, m)]["orig_fold"]) for (d, m) in univ["mol_meta"]}
    swap_stats = {"sl_rows": 0, "matched": 0, "parity_abs_err_max": 0.0}
    for pair, cdf in univ["mol_cands"].items():
        s = swap_df_to_clean(cdf, sp_lut.get(pair), ma_lut.get(pair))
        swap_stats["sl_rows"] += s["sl_rows"]
        swap_stats["matched"] += s["matched"]
        swap_stats["parity_abs_err_max"] = max(swap_stats["parity_abs_err_max"], s["parity_abs_err_max"])
    nov_stats = recalibrate_novels(univ["reach_novels"], univ["mol_cands"], sp_lut, cfgs, lambda d, m: cube_fold.get((d, m), "0"))
    _log(f"dev04 clean swap: {swap_stats} | novels: {nov_stats}")

    # ---- T15 v3 strictly out-of-fold, refit on the clean universe (cached under this branch's build/)
    armA, armB = R35.get_or_train_t15_oof_models(univ)

    vouch_noref = R35.load_vouch_cache(R35.DEV04_DATASETS, mode="noref")
    vouch_twins = R35.load_vouch_cache(R35.DEV04_DATASETS, mode="twins")
    for k, v in vouch_noref.items():
        vouch_twins.setdefault(k, v)

    # ---- boardsim_ac dev_2_3 context
    man_full, _ = BAD.build_timstof_np_expanded_manifest()
    man_dev = BAD.filter_manifest_by_split(man_full, split="dev_2_3", sealed_confirm_locked=False)
    bctx = BAC.BoardSimContext(man_dev, log=_log)
    assert bctx.casmi_files_read == 0
    boards = BAC.sample_virtual_boards(bctx.manifest_df, n_boards=BAC.DEFAULT_N_BOARDS, board_size=BAC.DEFAULT_BOARD_SIZE)
    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_clean = replace(spec_0492, name="w15_ma1a_cv2_0492", subformula_ranker_weight=0.0)
    pol_0492 = spec_0492.build_admission_policy()
    models = {
        "ship_v1": bctx.get_specialist(spec_0492.deep_reach_specialist_dir),
        "ship_sh": bctx.get_specialist(spec_0492.deep_reach_shift_specialist_dir),
        "w_sh": float(spec_0492.deep_reach_shift_blend_weight),
        "armA": armA, "armB": armB,
    }
    ext_ref = Reference.from_parquet(EXTLIB_0ISO_PQ)
    extlib_bs = T33E._compute_extlib_map_for_molecules(ext_ref, bctx.mol_cands, cutoff=0.82, min_matched=4)
    extlib_dev = T33E._compute_extlib_map_for_molecules(ext_ref, univ["mol_cands"], cutoff=0.82, min_matched=4)
    _log(f"T27 hits: boardsim dev_2_3 {len(extlib_bs)} mols, dev04 {len(extlib_dev)} mols")

    pre_bdn: dict[str, Any] = {}
    ship_rank = lambda r: (  # noqa: E731
        LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_shipped"], pol_0492, top_k=CUT)
        if r["novels"] else list(r["known_rows"][:CUT])
    )
    # (P0) exact clean 0.492 reference, BEFORE the clean swap mutates the context
    pre_0492 = precompute_boardsim(bctx, boards, spec_0492, univ, models, vouch_noref, None, pre_bdn=pre_bdn)
    res_0492 = R35._eval_ranker_on_boards(pre_0492, ship_rank, label="0492")
    t1_0492 = top1_hits(pre_0492, ship_rank)
    pre_0492_t27 = precompute_boardsim(bctx, boards, spec_0492, univ, models, vouch_noref, extlib_bs, pre_bdn=pre_bdn)
    res_0492_t27 = R35._eval_ranker_on_boards(pre_0492_t27, ship_rank, label="0492+T27")
    t1_0492_t27 = top1_hits(pre_0492_t27, ship_rank)
    del pre_0492, pre_0492_t27

    # ---- swap boardsim context to the clean base
    cube_mols_fold = {(str(d), str(m)): str(f) for d, m, f in zip(bctx.cube_mols["dataset"], bctx.cube_mols["molecule_id"], bctx.cube_mols["fold"])}
    bs_nov_stats = recalibrate_novels(bctx.reach_novels, bctx.mol_cands, sp_lut, cfgs, lambda d, m: cube_mols_fold.get((d, m), "0"))
    bs_swap = {"sl_rows": 0, "matched": 0}
    orig_prep = BAC._prepare_molecule_stage1_stage2

    def clean_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        df, excl = orig_prep(c_ctx, ds, mid, stratum, sp_spec, **kw)
        if df.empty:
            return df, excl
        df = df.copy()
        s = swap_df_to_clean(df, sp_lut.get((str(ds), str(mid))), None)
        bs_swap["sl_rows"] += s["sl_rows"]
        bs_swap["matched"] += s["matched"]
        return df, excl

    BAC._prepare_molecule_stage1_stage2 = clean_prep
    bctx._prob_cache.clear()
    try:
        pre_c = precompute_boardsim(bctx, boards, spec_clean, univ, models, vouch_noref, None, ma_by_mol=ma_lut, pre_bdn=pre_bdn)
        pre_c27 = precompute_boardsim(bctx, boards, spec_clean, univ, models, vouch_noref, extlib_bs, ma_by_mol=ma_lut, pre_bdn=pre_bdn)
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
    _log(f"boardsim clean swap: {bs_swap} | novels: {bs_nov_stats}")

    # ---- T35 allocators: 5-fold cluster-disjoint OOF on clean dev_2_3 records, ZERO p_shipped
    all_recs = [r for b in pre_c for r in b["recs"]]
    allocs: dict[int, BSA.BayesSlotAllocator] = {}
    post: dict[int, tuple] = {}
    diag = {"k": ([], []), "n": ([], []), "v": ([], [])}
    for f in range(5):
        allocs[f] = R35.fit_allocator_on_records([r for r in all_recs if int(r["fold"]) != f], novel_prob_key="p_t15_armA_pure", l2=5.0)
    for pre in (pre_c, pre_c27):
        for b in pre:
            for r in b["recs"]:
                pk, pn, pv = allocs[int(r["fold"])].predict_posteriors(
                    r["known_rows"], r["consensus_by_key"], novel_rows=r["novels"], novel_spec_probs=r["p_t15_armA_pure"],
                    vouched_rows=r["vouched_rows"], vouched_spec_probs=r["p_vouch_spec"],
                )
                post[id(r)] = (pk, pn, pv)
                if pre is pre_c and not r["is_promoted"]:
                    for tag, rows, p in (("k", r["known_rows"], pk), ("n", r["novels"], pn), ("v", r["vouched_rows"], pv)):
                        if len(p):
                            diag[tag][0].extend(1 if str(x["key"]) in r["tkeys"] else 0 for x in rows)
                            diag[tag][1].extend(np.asarray(p).tolist())
    head_auroc = {f"{t}_head_auroc": round(float(roc_auc_score(*diag[t])), 5) for t in diag if len(set(diag[t][0])) > 1}
    _log(f"T35 clean OOF head AUROCs: {head_auroc}")

    cfg_rk15 = BSA.BayesSlotAllocatorConfig(
        enabled=True, protect_library_hits=True, preserve_known_order=True, allow_novel=True, allow_vouched=True,
        lock_rank1=False, vouch_lock_rank1=True, rank1_known_scale=1.5, max_novel_insertions=3, max_vouch_insertions=2,
    )
    cfg_lock = BSA.BayesSlotAllocatorConfig(
        enabled=True, protect_library_hits=True, preserve_known_order=True, allow_novel=True, allow_vouched=True,
        lock_rank1=True, vouch_lock_rank1=True, max_novel_insertions=3, max_vouch_insertions=2,
    )

    def t15(key: str, pol):
        return lambda r: (
            LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r[key], pol, top_k=CUT)
            if r["novels"] else list(r["known_rows"][:CUT])
        )

    def t35(cfg, post_src):
        def _f(r):
            fb = (LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armA_pure"], R35.T15_ARMA_POLICY, top_k=CUT)
                  if (r["is_promoted"] and r["novels"]) else list(r["known_rows"][:CUT]))
            pk, pn, pv = post_src(r)
            return BSA.allocate_from_posteriors(
                r["known_rows"], pk, novel_rows=r["novels"], p_novel=pn, vouched_rows=r["vouched_rows"], p_vouched=pv,
                promoted_fallback_rows=fb if r["is_promoted"] else None, config=cfg, top_k=CUT,
            )
        return _f

    bs_post = lambda r: post[id(r)]  # noqa: E731
    bs_arms = {
        "clean_base": (pre_c, ship_rank),
        "T27": (pre_c27, ship_rank),
        "T15_armA_pure": (pre_c, t15("p_t15_armA_pure", R35.T15_ARMA_POLICY)),
        "T15_armA_blend50_as_shipped": (pre_c, t15("p_t15_armA_blend50", R35.T15_ARMA_POLICY)),
        "T15_armB_pure": (pre_c, t15("p_t15_armB_pure", R35.T15_ARMB_POLICY)),
        "T35_rk15": (pre_c, t35(cfg_rk15, bs_post)),
        "T35_lockr1": (pre_c, t35(cfg_lock, bs_post)),
        "T27+T15_armA_pure": (pre_c27, t15("p_t15_armA_pure", R35.T15_ARMA_POLICY)),
    }
    strata = [r["stratum"] for b in pre_c for r in b["recs"]]
    bs_res = {k: R35._eval_ranker_on_boards(p, fn, label=k) for k, (p, fn) in bs_arms.items()}
    bs_t1 = {k: top1_hits(p, fn) for k, (p, fn) in bs_arms.items()}
    bs_out: dict[str, Any] = {
        "clean_base_vs_0492 (parity with w15 record)": compare_bs(bs_res["clean_base"], res_0492, bs_t1["clean_base"], t1_0492, strata),
        "T27_on_0492_vs_0492": compare_bs(res_0492_t27, res_0492, t1_0492_t27, t1_0492, strata),
    }
    for k in bs_arms:
        if k != "clean_base":
            bs_out[f"{k}_vs_clean_base"] = compare_bs(bs_res[k], bs_res["clean_base"], bs_t1[k], bs_t1["clean_base"], strata)
    for k, v in bs_out.items():
        eb = v["expected_board_mrr"]
        ps = v["per_stratum"]
        _log(
            f"[dev_2_3] {k:46s} m6_sub1={eb['m6_sub1_calibrated']['delta']:+.6f} {eb['m6_sub1_calibrated']['ci95']} "
            f"m6j={eb['m6_joint']['delta']:+.6f} ov={v['overall']['delta']:+.6f} {v['overall']['ci95']} "
            f"C1={ps['Class1_twins']['delta']:+.5f} C2A={ps['Class2A_coconut']['delta']:+.5f} C2B={ps['Class2B_unannot']['delta']:+.5f} "
            f"C3A={ps['Class3A_1hop']['delta']:+.5f} C3B={ps['Class3B_cluster']['delta']:+.5f} H1={v['H_top1_paired_indb']}"
        )

    # ---- dev04 (noref & twins): Cond A, Cond B, Joint + judge.py lao (incremental vs clean base)
    _, cmols, _, _ = DC.load_cube(INPUTS / "dev04_cube", channels=[])
    cmols = cmols[cmols["dataset"].isin(DC.DEV_DATASETS) & (cmols["is_dev04"] == True)]  # noqa: E712
    pub_only = {(str(d), str(m)) for d, m, p in zip(cmols["dataset"], cmols["molecule_id"], cmols["pubchem_only"]) if bool(p)}
    dev_out: dict[str, Any] = {}
    for mode in ("noref", "twins"):
        vc = vouch_twins if mode == "twins" else vouch_noref
        pre_d = precompute_dev04(univ, mode, vc, None, models, allocs)
        pre_d27 = precompute_dev04(univ, mode, vc, extlib_dev, models, allocs)
        d_post = lambda r: (r["p_known"], r["p_novel"], r["p_vouched"])  # noqa: E731
        d_arms = {
            "T27": (pre_d27, ship_rank),
            "T15_armA_pure": (pre_d, t15("p_t15_armA_pure", R35.T15_ARMA_POLICY)),
            "T15_armA_blend50_as_shipped": (pre_d, t15("p_t15_armA_blend50", R35.T15_ARMA_POLICY)),
            "T15_armB_pure": (pre_d, t15("p_t15_armB_pure", R35.T15_ARMB_POLICY)),
            "T35_rk15": (pre_d, t35(cfg_rk15, d_post)),
            "T35_lockr1": (pre_d, t35(cfg_lock, d_post)),
            "T27+T15_armA_pure": (pre_d27, t15("p_t15_armA_pure", R35.T15_ARMA_POLICY)),
        }
        base = R35.write_dev04_and_judge(pre_d, mode=mode, run_tag="w16_clean_base", rank_fn=ship_rank, run_judge=False)
        base_t1 = dev04_top1(pre_d, ship_rank)
        dev_out[mode] = {}
        for k, (p, fn) in d_arms.items():
            res = R35.write_dev04_and_judge(
                p, mode=mode, run_tag=f"w16_{k.replace('+', '_')}", rank_fn=fn,
                base_a_dir=base["dir_a"], base_b_dir=base["dir_b"], run_judge=True,
            )
            rep = res["report"] or {}
            dev_out[mode][k] = {
                "judge_lao_verdict": rep.get("verdict"), "judge_lao_reasons": rep.get("reasons", []),
                "judge_lao_json": Path(res["json_path"]).name if res["json_path"] else None,
                "slices": dev04_slices(res, base, pub_only, dev04_top1(p, fn), base_t1),
            }
            sl = dev_out[mode][k]["slices"]
            _log(
                f"[dev04 {mode}] {k:30s} judge={rep.get('verdict')} | " + " ".join(
                    f"{s}: A={sl[s]['cond_a']['delta_exact']:+.6f} B={sl[s]['cond_b']['delta_exact']:+.6f} J={sl[s]['joint']['delta_exact']:+.6f}"
                    for s in ("enveda_0_4", "timsbench", "np_0_4", "dev_pubchem_only") if s in sl
                )
            )

    rep = {
        "schema_version": "w16_clean_t15_t35_t27/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 1),
        "casmi_files_read": int(bctx.casmi_files_read),
        "sealed_1_3_scope": "boardsim_ac dev_2_3 only; dev04 evaluation scored all fold 0-4 molecules incl. sealed_1_3-cluster molecules (excluded from T15 training only)",
        "t35_strictly_nested": False,
        "p_shipped_used_in_t35": False,
        "inputs": {"cv2_scores": str(CV2_OOF_PQ), "cv2_cfgs": str(CV2_CFGS), "ma1a_scores": str(MA1A_PQ), "extlib": str(EXTLIB_0ISO_PQ)},
        "clean_base_construction": {"dev04_swap": swap_stats, "dev04_novels": nov_stats, "boardsim_swap": bs_swap, "boardsim_novels": bs_nov_stats},
        "t27_hit_molecules": {"boardsim_dev_2_3": len(extlib_bs), "dev04": len(extlib_dev)},
        "t35_oof_head_auroc": head_auroc,
        "boardsim_dev_2_3_abs": {k: {"default": v["default_mrr"], "m6": v["m6_mrr"], "per_stratum": v["per_stratum"],
                                     "mean_gen_in_top25": v["mean_gen_in_top25"]} for k, v in {**bs_res, "0492": res_0492}.items()},
        "boardsim_dev_2_3": bs_out,
        "dev04": dev_out,
    }
    (RES_DIR / "t15_t35_t27_clean_report.json").write_text(json.dumps(rep, indent=2, default=float) + "\n")
    _log(f"wrote t15_t35_t27_clean_report.json in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
