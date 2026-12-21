"""Wave 14-2 Task Card T15: Multi-Condition Database Episode Specialist & Tier Calibration.

Trains LocalIsomerSpecialist v3 (`specialist_multicond.py`) over 5 database-condition episodes
per training molecule (`LAO`, `LAO + nearest parent out`, `Cluster-out 0.72`, `Cluster-out 0.65`,
`Annotation-masked in-DB Class 2B negative control`), tests shortlist-z-scored W13-C1 known-context
features, calibrates placement tiers strictly via 5-fold cluster-disjoint nested OOF, exports
pure-NumPy JSON models (`max_abs_diff <= 1e-12`, zero `.joblib`/pickle), and evaluates strictly
paired against:
  - `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1` (0.492 base)
  - `wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal` (0.490)
on `boardsim_ac --split dev_2_3` and `judge.py lao --tier dev04` (`noref` & `twins`).

Zero GPU CU, zero CASMI reads, zero `final_slice_t1.txt` overlap, zero `sealed_1_3` training leakage.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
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
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank import specialist_multicond as SM
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import INPUTS, OUT
from pipeline.subformula_ranker import scorer as SR_SCORER

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "w14_t15_multicond_specialist"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
W13C1_SCORES_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
E180_KEYS_PATH = INPUTS / "isomer_rank" / "e180_only_keys.npy"
DEV04_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
CUT = 25


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_dev04_universe() -> dict[str, Any]:
    """Load all 3,390 dev04 molecules, candidate DataFrames, flags, live pools, and W13-C1 raw scores."""
    from pipeline.evaluation import identity as eval_identity

    t0 = time.time()
    BAD.assert_no_casmi(DEV04_DATASETS)
    prot_info = eval_identity.load_protected(ROOT / "legacy-pipeline" / "benchmark" / "frozen")
    t1_keys = frozenset(str(k) for k in prot_info["keys"] if k)
    weight_cfg = BAD.load_production_weight_config()

    e180_keys = (
        frozenset(
            k.decode("ascii") if isinstance(k, (bytes, np.bytes_)) else str(k)
            for k in rank_score.load_excluded_keys(E180_KEYS_PATH)
        )
        if E180_KEYS_PATH.is_file()
        else frozenset()
    )

    # Load boardsim_ac manifest to know exact sealed_1_3 molecules (for zero-leakage boardsim training)
    manifest_df, _ = BAD.build_timstof_np_expanded_manifest()
    if "board_split" not in manifest_df.columns:
        manifest_df = BAD.assign_congener_clusters(manifest_df)
    prim_m = manifest_df[manifest_df["in_primary_pool"] == True]  # noqa: E712
    sealed_pairs = {
        (str(d), str(m))
        for d, m in zip(
            prim_m.loc[prim_m["board_split"] == "sealed_1_3", "dataset"],
            prim_m.loc[prim_m["board_split"] == "sealed_1_3", "molecule_id"],
        )
    }
    sealed_ik14s = {
        str(k)
        for k in prim_m.loc[prim_m["board_split"] == "sealed_1_3", "primary_key"].tolist()
        if k
    }

    from pipeline.evaluation import catalog
    from pipeline.isomer_rank import combiner as rank_combiner

    _, cube_mols, cube_base, cube_chans = DC.load_cube(
        channels=["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2", "lib_t1a"],
    )
    mols_all = cube_mols[cube_mols["dataset"].astype(str).isin(DEV04_DATASETS)].copy()
    mols_all = mols_all[mols_all["is_dev04"] == True].copy().reset_index(drop=True)  # noqa: E712
    BAD.assert_no_casmi(mols_all["dataset"].unique().tolist())

    # Load primary_key, accepted_keys, primary_smiles from catalog
    mol_cands: dict[tuple[str, str], pd.DataFrame] = {}
    mol_meta: dict[tuple[str, str], dict[str, Any]] = {}
    known_by_ds: dict[str, dict[str, Any]] = {}
    all_cand_keys: set[str] = set()
    parent_smiles_map: dict[str, str] = {}

    for ds in DEV04_DATASETS:
        sub_m = mols_all[mols_all["dataset"].astype(str) == ds]
        pop = catalog.population(ds)
        ans = catalog.answers(ds)
        id_col = "case_id" if "case_id" in pop.columns else "molecule_id"
        pop_idx = pop.set_index(pop[id_col].astype(str))
        ans_id = "case_id" if "case_id" in ans.columns else "molecule_id"
        acc_map: dict[str, list[str]] = {}
        for m_id, mk in zip(ans[ans_id].astype(str), ans["metric_key"].astype(str)):
            acc_map.setdefault(m_id, []).append(mk)

        overlap_t1 = 0
        for row in sub_m.to_dict(orient="records"):
            mid = str(row["molecule_id"])
            if mid not in pop_idx.index:
                continue
            pk = str(pop_idx.at[mid, "primary_metric_key"])
            if pk in t1_keys:
                overlap_t1 += 1
                raise RuntimeError(f"final_slice_t1 protected key overlap detected: {ds}:{mid} ({pk})")
            smi = str(pop_idx.at[mid, "primary_answer_smiles"] or "")
            tkeys_set = {k.strip() for k in acc_map.get(mid, []) if k.strip()}
            if pk:
                tkeys_set.add(pk)
            mol_meta[(ds, mid)] = {
                "dataset": ds,
                "molecule_id": mid,
                "primary_key": pk,
                "truth_keys": frozenset(tkeys_set),
                "smiles": smi,
                "orig_fold": int(row.get("fold", 0)),
            }

    w_ship = rank_combiner.resolve(BAD.DEFAULT_WEIGHT_SET)
    a_w = float(w_ship["a"])
    b_w = float(w_ship["b"])

    for ds in DEV04_DATASETS:
        kn = VNS.compute_wave_d_s4_known_for_dataset(ds, cube_mols, cube_base, cube_chans, tier="dev04")
        known_by_ds[ds] = kn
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
            "formula_llr": fllr,
            "formula": a_w * fllr,
            "prior": prior_arr,
            "in_shortlist": sub["in_shortlist"].to_numpy(dtype=bool),
            "sp_all": kn["sp_all"],
            "tot_base": kn["tot_base"],
            "sp_plus_f": kn["sp_all"] + a_w * fllr,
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
            "b_w_cos": b_w * np.nan_to_num(rk_arr, nan=0.0),
        })
        ds_mids = {m for d, m in mol_meta if d == ds}
        df_ds = df_ds[df_ds["molecule_id"].isin(ds_mids)].reset_index(drop=True)
        all_cand_keys.update(df_ds["key"].unique().tolist())
        for k, smi in zip(df_ds["key"].tolist(), df_ds["smiles"].tolist()):
            if k not in parent_smiles_map and smi:
                parent_smiles_map[k] = smi
        for mid, grp in df_ds.groupby("molecule_id", sort=False):
            mol_cands[(ds, str(mid))] = grp.reset_index(drop=True)

    # Attach raw W13-C1 h2 / h1_bce (NEVER precomputed z_h2 / z_h1_bce!)
    if W13C1_SCORES_PATH.is_file():
        BAD.assert_no_casmi([W13C1_SCORES_PATH])
        wdf = pq.read_table(
            W13C1_SCORES_PATH,
            columns=["dataset", "molecule_id", "key", "h2", "h1_bce"],
        ).to_pandas()
        wdf = wdf[wdf["dataset"].astype(str).isin(DEV04_DATASETS)].copy()
        w_by_mol: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
        for (ds, mid), grp in wdf.groupby(["dataset", "molecule_id"], sort=False):
            pair = (str(ds), str(mid))
            if pair in mol_cands:
                w_by_mol[pair] = {
                    str(k): (float(h2), float(h1))
                    for k, h2, h1 in zip(
                        grp["key"].astype(str),
                        grp["h2"].to_numpy(np.float64),
                        grp["h1_bce"].to_numpy(np.float64),
                    )
                }
        for pair, cdf in mol_cands.items():
            mp = w_by_mol.get(pair)
            if not mp:
                cdf["w13c1_h2"] = np.nan
                cdf["w13c1_h1_bce"] = np.nan
            else:
                keys = cdf["key"].astype(str).tolist()
                h2_a = np.full(len(keys), np.nan, dtype=np.float64)
                h1_a = np.full(len(keys), np.nan, dtype=np.float64)
                for idx, k in enumerate(keys):
                    hit = mp.get(k)
                    if hit is not None:
                        h2_a[idx] = hit[0]
                        h1_a[idx] = hit[1]
                cdf["w13c1_h2"] = h2_a
                cdf["w13c1_h1_bce"] = h1_a

    # Load candidate index flags (cached)
    flags_df = BAD.load_or_build_candidate_index_flags(sorted(all_cand_keys), cache_dir=WORK_DIR / "flags_cache")
    flags_by_key = flags_df.set_index("key").to_dict(orient="index") if not flags_df.empty else {}

    # Load Track 2 live pools + Stage-2 scores
    pools_dir = CACHE_DIR / "pools"
    reach_novels: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    missing_parent_keys: set[str] = set()
    for ds in DEV04_DATASETS:
        s2_path = CACHE_DIR / f"{ds}_stage2_scores.parquet"
        if not s2_path.is_file():
            continue
        kn = known_by_ds[ds]
        mol_to_idx = {str(m): i for i, m in enumerate(kn["mols"])}
        s2_df = pq.read_table(s2_path).to_pandas()
        ds_mids = {m for d, m in mol_meta if d == ds}
        s2_df = s2_df[s2_df["molecule_id"].astype(str).isin(ds_mids)].reset_index(drop=True)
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
        for i, (m, k) in enumerate(zip(s2_df["molecule_id"].astype(str), s2_df["key"].astype(str))):
            smap[(m, k)] = {
                "sp_neural": float(sp_v[i]),
                "ranker_z": float(rk_v[i]),
                "glacier_v2": float(s2_df["glacier_v2"].iat[i]),
                "flare_v1": float(s2_df["flare_v1"].iat[i]),
                "flare_v2": float(s2_df["flare_v2"].iat[i]),
                "iceberg_bf": float(s2_df["iceberg_bf"].iat[i]),
            }
        for mode in ("noref", "twins"):
            p_live = pools_dir / f"{ds}_{mode}_live.parquet"
            if not p_live.is_file():
                continue
            ldf = pq.read_table(p_live).to_pandas()
            ldf = ldf[ldf["molecule_id"].astype(str).isin(ds_mids)].reset_index(drop=True)
            for (mid, cond), grp in ldf.groupby(["molecule_id", "condition"], sort=False):
                recs: list[dict[str, Any]] = []
                for r in grp.to_dict(orient="records"):
                    sc = smap.get((str(mid), str(r["key"])))
                    if sc is None or not math.isfinite(sc["sp_neural"]):
                        continue
                    rc = dict(r)
                    rc.update(sc)
                    pk = str(rc.get("best_parent_key") or "").strip()
                    if pk and pk not in parent_smiles_map:
                        missing_parent_keys.add(pk)
                    recs.append(rc)
                reach_novels[(ds, f"{mode}_{cond}", str(mid))] = recs

    if missing_parent_keys:
        extra_smis = BAD.load_or_build_key_smiles_map(sorted(missing_parent_keys), cache_dir=WORK_DIR / "flags_cache")
        parent_smiles_map.update(extra_smis)

    # Strict IK14 + T>=0.72 cluster-disjoint 5-fold assignment across ALL dev04 molecules
    mol_list = [mol_meta[p] for p in sorted(mol_meta.keys())]
    cluster_folds = SM.assign_cluster_disjoint_folds(mol_list, n_folds=5, tau_cluster=0.72)

    # Identify all clusters that touch ANY sealed_1_3 molecule or IK14
    sealed_clusters: set[str] = set()
    for pair, (cid, _f) in cluster_folds.items():
        meta = mol_meta[pair]
        if pair in sealed_pairs or meta["primary_key"] in sealed_ik14s:
            sealed_clusters.add(cid)

    _log(
        f"Loaded dev04 universe in {time.time()-t0:.1f}s: {len(mol_meta)} mols, "
        f"{len({cid for cid, _ in cluster_folds.values()})} clusters, "
        f"{len(sealed_clusters)} clusters touching sealed_1_3 (excluded from boardsim training)."
    )
    return {
        "mol_meta": mol_meta,
        "mol_cands": mol_cands,
        "flags_by_key": flags_by_key,
        "weight_cfg": weight_cfg,
        "e180_keys": e180_keys,
        "reach_novels": reach_novels,
        "parent_smiles_map": parent_smiles_map,
        "cluster_folds": cluster_folds,
        "sealed_clusters": sealed_clusters,
        "known_by_ds": known_by_ds,
        "final_slice_t1_protected_keys_count": int(len(t1_keys)),
        "final_slice_t1_overlap": int(sum(1 for m in mol_meta.values() if m["primary_key"] in t1_keys or bool(m["truth_keys"] & t1_keys))),
    }


def build_all_episodes(
    univ: dict[str, Any],
    *,
    mode: str = "noref",
    exclude_sealed_clusters: bool = False,
) -> tuple[list[SM.EpisodeRecord], list[int]]:
    """Build 5-condition episodes for all molecules in `univ` (optionally excluding sealed_1_3 clusters)."""
    t0 = time.time()
    mol_meta = univ["mol_meta"]
    mol_cands = univ["mol_cands"]
    reach_novels = univ["reach_novels"]
    cluster_folds = univ["cluster_folds"]
    sealed_clusters = univ["sealed_clusters"]
    fp_cache: dict[str, Any] = {}

    episodes: list[SM.EpisodeRecord] = []
    ep_folds: list[int] = []
    for pair in sorted(mol_meta.keys()):
        ds, mid = pair
        cid, fold = cluster_folds[pair]
        if exclude_sealed_clusters and cid in sealed_clusters:
            continue
        cdf = mol_cands.get(pair)
        if cdf is None or cdf.empty:
            continue
        meta = mol_meta[pair]
        novs_b = reach_novels.get((ds, f"{mode}_B", mid), ())
        novs_a = reach_novels.get((ds, f"{mode}_A", mid), ())
        if not novs_b and not novs_a:
            continue
        eps = SM.build_five_condition_episodes_for_molecule(
            dataset=ds,
            molecule_id=mid,
            cluster_id=cid,
            truth_keys=meta["truth_keys"],
            truth_smiles=meta["smiles"],
            cand_df=cdf,
            cond_b_novels=novs_b,
            cond_a_novels=novs_a,
            flags_by_key=univ["flags_by_key"],
            weight_cfg=univ["weight_cfg"],
            parent_smiles_map=univ["parent_smiles_map"],
            e180_keys=univ["e180_keys"],
            include_w13c1=True,
            fp_cache=fp_cache,
        )
        for ep in eps:
            episodes.append(ep)
            ep_folds.append(fold)

    counts = {c: sum(1 for e in episodes if e.condition == c) for c in SM.CONDITION_NAMES}
    pos_counts = {c: int(sum(e.y_gen.sum() for e in episodes if e.condition == c)) for c in SM.CONDITION_NAMES}
    _log(
        f"Built {len(episodes):,} 5-condition episodes ({mode}, excl_sealed={exclude_sealed_clusters}) "
        f"in {time.time()-t0:.1f}s: counts={counts}, pos={pos_counts}"
    )
    return episodes, ep_folds


def run_oof_training(
    episodes: Sequence[SM.EpisodeRecord],
    ep_folds: Sequence[int],
    *,
    schema: str,
    parent_smiles_map: Mapping[str, str],
    cond_weights: Mapping[str, float] | None = None,
    l2: float = 5.0,
    hgbr_max_iter: int = 180,
) -> tuple[list[np.ndarray], dict[int, SM.MultiCondSpecialist], dict[str, Any]]:
    """Strict 5-fold cluster-disjoint OOF training & prediction on 5-condition episodes."""
    murcko_cache: dict[str, str] = {}
    X_list = [
        SM.extract_multicond_features(
            ep.novel_rows,
            ep.known_ctx,
            schema=schema,
            parent_smiles_map=parent_smiles_map,
            murcko_cache=murcko_cache,
        )
        for ep in episodes
    ]
    cw = cond_weights or {c: 1.0 for c in SM.CONDITION_NAMES}

    folds = sorted({int(f) for f in ep_folds})
    ep_f = np.asarray(ep_folds, dtype=np.int64)
    oof_probs: list[np.ndarray] = [np.zeros(len(ep.novel_rows), dtype=np.float64) for ep in episodes]
    models: dict[int, SM.MultiCondSpecialist] = {}

    for f in folds:
        tr_idx = np.flatnonzero(ep_f != f)
        va_idx = np.flatnonzero(ep_f == f)
        X_tr = np.vstack([X_list[i] for i in tr_idx])
        y_tr = np.concatenate([episodes[i].y_gen for i in tr_idx])
        sw_tr = np.concatenate([
            np.full(len(episodes[i].y_gen), float(cw.get(episodes[i].condition, 1.0)), dtype=np.float64)
            for i in tr_idx
        ])
        spec = SM.MultiCondSpecialist(
            l2=l2,
            hgbr_max_iter=hgbr_max_iter,
            feature_schema=schema,
            random_state=42 + f,
        ).fit(X_tr, y_tr, sample_weight=sw_tr)
        models[f] = spec
        for i in va_idx:
            oof_probs[i] = spec.predict_proba(X_list[i])

    # Compute per-condition OOF AP/AUROC and Class 2B false-positive probability stats
    diag: dict[str, Any] = {"schema": schema, "cond_weights": dict(cw), "per_condition": {}}
    for c in SM.CONDITION_NAMES:
        ys = [episodes[i].y_gen for i in range(len(episodes)) if episodes[i].condition == c]
        ps = [oof_probs[i] for i in range(len(episodes)) if episodes[i].condition == c]
        if not ys:
            continue
        yc = np.concatenate(ys)
        pc = np.concatenate(ps)
        if yc.sum() > 0 and yc.sum() < len(yc):
            diag["per_condition"][c] = {
                "n_rows": int(len(yc)),
                "n_pos": int(yc.sum()),
                "ap": round(float(average_precision_score(yc, pc)), 5),
                "auroc": round(float(roc_auc_score(yc, pc)), 5),
                "mean_prob": round(float(np.mean(pc)), 5),
                "p95_prob": round(float(np.quantile(pc, 0.95)), 5),
            }
        else:
            # Class 2B negative control (all y == 0)
            max_per_ep = [float(np.max(p)) for p in ps if len(p)]
            diag["per_condition"][c] = {
                "n_rows": int(len(yc)),
                "n_pos": 0,
                "mean_prob": round(float(np.mean(pc)), 5),
                "mean_max_ep_prob": round(float(np.mean(max_per_ep)), 5) if max_per_ep else 0.0,
                "frac_ep_gt_070": round(float(np.mean([x >= 0.70 for x in max_per_ep])), 5) if max_per_ep else 0.0,
                "frac_ep_gt_082": round(float(np.mean([x >= 0.82 for x in max_per_ep])), 5) if max_per_ep else 0.0,
                "frac_ep_gt_090": round(float(np.mean([x >= 0.90 for x in max_per_ep])), 5) if max_per_ep else 0.0,
            }
    return oof_probs, models, diag


def precompute_boardsim_stage1_to_4(
    ctx: BAC.BoardSimContext,
    boards: Sequence[pd.DataFrame],
    base_spec: BAC.ProfileSpec,
) -> list[dict[str, Any]]:
    """Run exact Stages 1-4 of `boardsim_ac.evaluate_board` once per board so Stage 5 can be swapped cleanly."""
    t0 = time.time()
    precomputed_bdn: dict[str, Any] = {}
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
            df_m, excl = BAC._prepare_molecule_stage1_stage2(ctx, ds, mid, stratum, base_spec)
            dfs.append(df_m)
            exclusions.append(excl)
            is_twins = stratum == "Class1_twins"
            is_light = ctx.mol_info[(ds, mid)]["is_light_le348"]
            lib_m, cut_m = BAC._library_scores_and_cutoff(df_m, base_spec, is_twins=is_twins, is_light_le348=is_light)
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

        if base_spec.batch_delta_net and total_rows > 0 and n_mol >= 2:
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
                    "source": "index",
                    "glacier_v2": float(gl_m[ii]),
                    "cos_ens4": float(rk_m[ii]),
                    "flare_v1": float(f1_m[ii]),
                    "flare_v2": float(f2_m[ii]),
                })
            default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)

            k_sp_vals = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
            k_f2_vals = [float(df_m["flare_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["flare_v2"].iat[int(idx)]))]
            k_g2_vals = [float(df_m["glacier_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["glacier_v2"].iat[int(idx)]))]
            known_ctx_v1 = {
                "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
                "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
                "max_known_flare_v2": max(k_f2_vals) if k_f2_vals else 0.0,
                "max_known_glacier_v2": max(k_g2_vals) if k_g2_vals else 0.0,
                **LIR.known_rank_context(k_sp_vals),
            }
            known_ctx_v3 = SM.build_known_context(known_rows, shortlist_df=df_m, include_w13c1=True)

            mode_tag = "twins" if stratum == "Class1_twins" else "noref"
            cond_tag = "B" if is_c3 else "A"
            excl = exclusions[i]
            parent_excl = set(excl)
            if base_spec.reach_exclude_e180_parents:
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

            recs.append({
                "ds": ds,
                "mid": mid,
                "mol_key": f"{ds}:{mid}",
                "cluster_id": cluster_ids[i],
                "stratum": stratum,
                "tkeys": tkeys,
                "known_rows": known_rows,
                "novels": novels,
                "known_ctx_v1": known_ctx_v1,
                "known_ctx_v3": known_ctx_v3,
                "is_promoted": is_promoted,
            })
        out_boards.append({"board_id": b_idx, "recs": recs})

    _log(f"Precomputed Stages 1-4 for {len(out_boards)} boards in {time.time()-t0:.1f}s.")
    return out_boards


def eval_boardsim_stage5(
    precomp_boards: Sequence[Mapping[str, Any]],
    *,
    policy: LIR.SpecialistAdmissionPolicy,
    score_fn,
    label: str,
) -> dict[str, Any]:
    """Evaluate Stage 5 (Track 2 specialist + policy) over precomputed Stage 1-4 boards."""
    all_mrr: list[float] = []
    all_strata: list[str] = []
    all_mols: list[str] = []
    all_clusters: list[str] = []
    board_means: list[float] = []
    t1_ov_2b = 0
    t1_harm_2b = 0
    t1_harm_all = 0
    indb_count = 0

    prob_cache: dict[tuple[Any, ...], np.ndarray] = {}

    for b in precomp_boards:
        bm: list[float] = []
        for r in b["recs"]:
            known_rows = r["known_rows"]
            novels = r["novels"]
            tkeys = r["tkeys"]
            stratum = r["stratum"]
            base_top1_hit = bool(known_rows and known_rows[0]["key"] in tkeys)

            if not novels:
                merged = list(known_rows)
            else:
                ckey = (
                    r["ds"], r["mid"], stratum, len(novels),
                    round(float(r["known_ctx_v3"].get("max_known_sp", 0.0)), 4),
                    round(float(r["known_ctx_v3"].get("top1_known_sp", 0.0)), 4),
                )
                probs = prob_cache.get(ckey)
                if probs is None:
                    probs = score_fn(r)
                    prob_cache[ckey] = probs
                merged = LIR.admit_specialist_candidates(known_rows, novels, probs, policy, top_k=CUT)

            final_keys = [str(x["key"]) for x in merged]
            mrr_val = BAC._mrr_at_k(final_keys, tkeys, k=CUT)
            if stratum in BAC.IN_DB_STRATA:
                indb_count += 1
                if base_top1_hit and (not final_keys or final_keys[0] not in tkeys):
                    t1_harm_all += 1
            if stratum == "Class2B_unannot" and merged and bool(merged[0].get("is_generated", False)):
                t1_ov_2b += 1
                if base_top1_hit and merged[0]["key"] not in tkeys:
                    t1_harm_2b += 1

            bm.append(mrr_val)
            all_mrr.append(mrr_val)
            all_strata.append(stratum)
            all_mols.append(r["mol_key"])
            all_clusters.append(r["cluster_id"])
        board_means.append(float(np.mean(bm)))

    mrr_flat = np.asarray(all_mrr, dtype=np.float64)
    strata_flat = np.asarray(all_strata, dtype=object)
    return {
        "profile": label,
        "mean_mrr": float(np.mean(mrr_flat)),
        "board_std": float(np.std(board_means, ddof=1)) if len(board_means) > 1 else 0.0,
        "per_stratum": {st: float(np.mean(mrr_flat[strata_flat == st])) for st in BAC.STRATA},
        "tier1_overrides_2b": int(t1_ov_2b),
        "tier1_harms_2b": int(t1_harm_2b),
        "h_top1_flips_indb": int(t1_harm_all),
        "h_top1_indb": float(-t1_harm_all / indb_count) if indb_count else 0.0,
        "_mrr_flat": mrr_flat,
        "_strata_flat": strata_flat,
        "_mols_flat": all_mols,
        "_clusters_flat": all_clusters,
    }


DEFAULT_STRATUM_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.20,
    "Class2A_coconut": 0.22,
    "Class2B_unannot": 0.20,
    "Class3A_1hop": 0.23,
    "Class3B_cluster": 0.15,
}
M6_STRATUM_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.340 / 1.001,
    "Class2A_coconut": 0.181 / 1.001,
    "Class2B_unannot": 0.115 / 1.001,
    "Class3A_1hop": 0.221 / 1.001,
    "Class3B_cluster": 0.144 / 1.001,
}


def paired_boardsim_diff(
    cand: Mapping[str, Any],
    base: Mapping[str, Any],
    *,
    n_boot: int = 2000,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Cluster-grouped paired bootstrap 95% CIs under default AND M6 stratum weights."""
    clusters = np.asarray(base["_clusters_flat"], dtype=object)
    strata = np.asarray(base["_strata_flat"], dtype=object)
    d_all = np.asarray(cand["_mrr_flat"], dtype=np.float64) - np.asarray(base["_mrr_flat"], dtype=np.float64)

    def _boot_ci(mask: np.ndarray, s_off: int) -> dict[str, Any]:
        dm = d_all[mask]
        cm = clusters[mask]
        uniq_c, inv = np.unique(cm, return_inverse=True)
        c_sum = np.bincount(inv, weights=dm)
        c_cnt = np.bincount(inv).astype(np.float64)
        pt = float(np.sum(c_sum) / max(float(np.sum(c_cnt)), 1.0))
        rng = np.random.default_rng(seed + s_off)
        n_c = len(uniq_c)
        if n_c <= 1:
            return {"delta": round(pt, 6), "ci_low": round(pt, 6), "ci_high": round(pt, 6), "n_clusters": int(n_c)}
        idx = rng.integers(0, n_c, size=(n_boot, n_c))
        b_num = c_sum[idx].sum(axis=1)
        b_den = c_cnt[idx].sum(axis=1)
        boots = b_num / np.maximum(b_den, 1.0)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        return {
            "delta": round(pt, 6),
            "ci_low": round(float(lo), 6),
            "ci_high": round(float(hi), 6),
            "n_clusters": int(n_c),
        }

    def _boot_weighted(weights_map: Mapping[str, float], s_off: int) -> dict[str, Any]:
        # Reweight each observation so stratum total weight equals weights_map[stratum]
        w_obs = np.zeros(len(d_all), dtype=np.float64)
        for st, w_st in weights_map.items():
            m = strata == st
            cnt = int(m.sum())
            if cnt > 0:
                w_obs[m] = float(w_st) / float(cnt)
        uniq_c, inv = np.unique(clusters, return_inverse=True)
        c_num = np.bincount(inv, weights=d_all * w_obs)
        c_den = np.bincount(inv, weights=w_obs)
        pt = float(np.sum(c_num) / max(float(np.sum(c_den)), 1e-12))
        rng = np.random.default_rng(seed + s_off)
        n_c = len(uniq_c)
        if n_c <= 1:
            return {"delta": round(pt, 6), "ci_low": round(pt, 6), "ci_high": round(pt, 6), "n_clusters": int(n_c)}
        idx = rng.integers(0, n_c, size=(n_boot, n_c))
        boots = c_num[idx].sum(axis=1) / np.maximum(c_den[idx].sum(axis=1), 1e-12)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        return {
            "delta": round(pt, 6),
            "ci_low": round(float(lo), 6),
            "ci_high": round(float(hi), 6),
            "n_clusters": int(n_c),
        }

    return {
        "candidate": cand["profile"],
        "baseline": base["profile"],
        "overall": _boot_ci(np.ones(len(d_all), dtype=bool), 0),
        "overall_m6_weighted": _boot_weighted(M6_STRATUM_WEIGHTS, 100),
        "per_stratum": {
            st: _boot_ci(strata == st, idx + 1)
            for idx, st in enumerate(BAC.STRATA)
        },
    }


def compute_timstof_joint_expected_mrr(
    cand_dir_a: Path,
    cand_dir_b: Path,
    base_dir_a: Path,
    base_dir_b: Path,
    univ: Mapping[str, Any],
    *,
    w_cond_a: float = 0.635,
    w_cond_b: float = 0.365,
    n_boot: int = 2000,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Compute Section 6.1 Real Bruker timsTOF joint expected MRR on enveda_0_4 + timsbench (N=185)."""
    timstof_ds = ("enveda_natural_products", "timsbench_plant_standards")
    mol_meta = univ["mol_meta"]

    def _mrr_map(root_dir: Path) -> dict[tuple[str, str], float]:
        out: dict[tuple[str, str], float] = {}
        for ds in timstof_ds:
            p = root_dir / ds / "ranked.parquet"
            if not p.is_file():
                continue
            df = pq.read_table(p, columns=["molecule_id", "key", "rank"]).to_pandas()
            for mid, grp in df.groupby("molecule_id", sort=False):
                pair = (ds, str(mid))
                meta = mol_meta.get(pair)
                if meta is None:
                    continue
                tkeys = meta["truth_keys"]
                grp_s = grp.sort_values("rank")
                mrr = 0.0
                for k, rnk in zip(grp_s["key"].astype(str), grp_s["rank"].to_numpy(dtype=np.int64)):
                    if k in tkeys and int(rnk) <= CUT:
                        mrr = 1.0 / float(rnk)
                        break
                out[pair] = mrr
        return out

    ca = _mrr_map(cand_dir_a)
    cb = _mrr_map(cand_dir_b)
    ba = _mrr_map(base_dir_a)
    bb = _mrr_map(base_dir_b)
    pairs = sorted(set(ba.keys()) & set(bb.keys()) & set(ca.keys()) & set(cb.keys()))
    da = np.array([ca[p] - ba[p] for p in pairs], dtype=np.float64)
    db = np.array([cb[p] - bb[p] for p in pairs], dtype=np.float64)
    dj = w_cond_a * da + w_cond_b * db

    def _ci(arr: np.ndarray, s_off: int) -> dict[str, float]:
        pt = float(np.mean(arr)) if len(arr) else 0.0
        if len(arr) <= 1:
            return {"delta": round(pt, 6), "ci_low": round(pt, 6), "ci_high": round(pt, 6)}
        rng = np.random.default_rng(seed + s_off)
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        boots = arr[idx].mean(axis=1)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        return {"delta": round(pt, 6), "ci_low": round(float(lo), 6), "ci_high": round(float(hi), 6)}

    return {
        "n_molecules": int(len(pairs)),
        "weights": {"cond_a": w_cond_a, "cond_b": w_cond_b},
        "cond_a": _ci(da, 1),
        "cond_b": _ci(db, 2),
        "joint": _ci(dj, 3),
    }


def write_dev04_ranked_and_judge_lao(
    univ: dict[str, Any],
    *,
    mode: str,
    policy: LIR.SpecialistAdmissionPolicy,
    score_fn,
    run_tag: str,
    base_a_dir: Path | None = None,
    base_b_dir: Path | None = None,
) -> dict[str, Any]:
    """Write Condition-A and Condition-B ranked.parquet for all dev04 datasets and run `judge.py lao`."""
    out_root = WORK_DIR / "dev04_lao" / f"{run_tag}_{mode}"
    dir_a = out_root / "cond_a"
    dir_b = out_root / "cond_b"
    dir_a.mkdir(parents=True, exist_ok=True)
    dir_b.mkdir(parents=True, exist_ok=True)

    mol_meta = univ["mol_meta"]
    mol_cands = univ["mol_cands"]
    reach_novels = univ["reach_novels"]
    e180 = univ["e180_keys"]

    for ds in DEV04_DATASETS:
        rows_a: list[dict[str, Any]] = []
        rows_b: list[dict[str, Any]] = []
        ds_pairs = [p for p in sorted(mol_meta.keys()) if p[0] == ds]

        for ds_k, mid in ds_pairs:
            cdf = mol_cands.get((ds_k, mid))
            if cdf is None or cdf.empty:
                continue
            meta = mol_meta[(ds_k, mid)]
            tkeys = meta["truth_keys"]

            for cond, out_rows in (("A", rows_a), ("B", rows_b)):
                if cond == "B":
                    df_m = cdf[~cdf["key"].astype(str).isin(tkeys)].reset_index(drop=True)
                else:
                    df_m = cdf
                if df_m.empty:
                    continue
                tot_m = df_m["tot_base"].to_numpy(dtype=np.float64)
                frank_m = df_m["formula_rank"].to_numpy(dtype=np.int32)
                lib_m = df_m["lib_twins_t1a"].to_numpy(dtype=np.float64) if mode == "twins" else df_m["lib_noref_t1a"].to_numpy(dtype=np.float64)
                cut_m = np.full(len(df_m), 0.75, dtype=np.float64)
                e180_m = df_m["e180_mask"].to_numpy(dtype=bool)
                cut_m = np.where(e180_m, np.maximum(cut_m, 0.90), cut_m)
                mol0 = np.zeros(len(df_m), dtype=np.int64)
                perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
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
                        "source": "index",
                        "glacier_v2": float(gl_m[ii]),
                        "cos_ens4": float(rk_m[ii]),
                        "flare_v1": float(f1_m[ii]),
                        "flare_v2": float(f2_m[ii]),
                    })
                default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)

                parent_excl = (set(tkeys) | set(e180)) if cond == "B" else set(e180)
                raw_novs = reach_novels.get((ds_k, f"{mode}_{cond}", mid), ())
                filt_novs = BAD.filter_generated_by_parent_exclusion(raw_novs, parent_excl) if raw_novs else []
                novels: list[dict[str, Any]] = []
                for g in filt_novs:
                    f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                    gc = dict(g)
                    gc["formula"] = f_val
                    gc["formula_rank"] = f_rnk
                    gc["sp_plus_f"] = float(g["sp_neural"]) + f_val
                    novels.append(gc)

                if novels:
                    k_sp_vals = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
                    k_f2_vals = [float(df_m["flare_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["flare_v2"].iat[int(idx)]))]
                    k_g2_vals = [float(df_m["glacier_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["glacier_v2"].iat[int(idx)]))]
                    known_ctx_v1 = {
                        "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
                        "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
                        "max_known_flare_v2": max(k_f2_vals) if k_f2_vals else 0.0,
                        "max_known_glacier_v2": max(k_g2_vals) if k_g2_vals else 0.0,
                        **LIR.known_rank_context(k_sp_vals),
                    }
                    known_ctx_v3 = SM.build_known_context(known_rows, shortlist_df=df_m, include_w13c1=True)
                    probs = score_fn({
                        "ds": ds_k, "mid": mid, "novels": novels,
                        "known_ctx_v1": known_ctx_v1, "known_ctx_v3": known_ctx_v3,
                    })
                    merged = LIR.admit_specialist_candidates(known_rows, novels, probs, policy, top_k=CUT)
                else:
                    merged = known_rows

                for rnk, item in enumerate(merged[:CUT], start=1):
                    out_rows.append({
                        "molecule_id": mid,
                        "key": str(item["key"]),
                        "rank": int(rnk),
                        "score": float(item.get("score", 0.0)),
                        "is_generated": bool(item.get("is_generated", False)),
                        "promoted": bool(item.get("promoted", False)),
                    })

        mol_ids_ds = sorted({m for _d, m in ds_pairs})
        df_mols_ds = pd.DataFrame({"molecule_id": mol_ids_ds})
        for d_sub, r_list in ((dir_a / ds, rows_a), (dir_b / ds, rows_b)):
            d_sub.mkdir(parents=True, exist_ok=True)
            df_out = pd.DataFrame(r_list) if r_list else pd.DataFrame(columns=["molecule_id", "key", "rank", "score", "is_generated", "promoted"])
            pq.write_table(pa.Table.from_pandas(df_out, preserve_index=False), d_sub / "ranked.parquet")
            pq.write_table(pa.Table.from_pandas(df_mols_ds, preserve_index=False), d_sub / "molecules.parquet")

    out_json = RES_DIR / f"judge_lao_{run_tag}_{mode}_dev04.json"
    cmd = [
        sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"),
        "lao",
        "--tier", "dev04",
        "--mode", mode,
        "--cond-a-dir", str(dir_a),
        "--cond-b-dir", str(dir_b),
        "--branch", "exp-w14-t15-multicond-specialist",
        "--track", "track2",
        "--out-json", str(out_json),
        "--no-log",
    ]
    if base_a_dir is not None and base_b_dir is not None:
        cmd.extend(["--base-a-dir", str(base_a_dir), "--base-b-dir", str(base_b_dir), "--verdict-mode", "incremental"])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        _log(f"judge.py lao stderr:\n{res.stderr}")
        raise RuntimeError(f"judge.py lao failed ({res.returncode})")
    return {"dir_a": dir_a, "dir_b": dir_b, "json_path": out_json, "report": json.loads(out_json.read_text(encoding="utf-8"))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-sealed-locked", action="store_true", help="Run ONE locked sealed_1_3 evaluation ONLY after dev_2_3 + dev04 gates pass")
    ap.add_argument("--n-boards", type=int, default=BAC.DEFAULT_N_BOARDS)
    args = ap.parse_args()

    t_start = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load dev04 universe
    univ = load_dev04_universe()
    cluster_folds = univ["cluster_folds"]
    parent_smiles_map = univ["parent_smiles_map"]

    # 2. Build all dev04 5-condition episodes ONCE, then filter out sealed_1_3 clusters for boardsim training (ZERO sealed_1_3 leakage!)
    eps_dev04, folds_dev04 = build_all_episodes(univ, mode="noref", exclude_sealed_clusters=False)
    sealed_clusters = univ["sealed_clusters"]
    bs_idx = [i for i, ep in enumerate(eps_dev04) if ep.cluster_id not in sealed_clusters]
    eps_bs = [eps_dev04[i] for i in bs_idx]
    folds_bs = [folds_dev04[i] for i in bs_idx]
    _log(f"Filtered to {len(eps_bs):,} non-sealed episodes for boardsim_ac training (excluded {len(eps_dev04) - len(eps_bs):,} sealed_1_3 episodes).")

    # 3. Compare v3_multicond vs v3_multicond_w13c1 strictly via 5-fold cluster-disjoint OOF
    #    Calibrate BOTH Arm A (conservative H_top1 == 0.0) and Arm B (Place-1-unlocked Joint Expected-MRR)
    variant_configs = [
        ("v3_base_eq", SM.FEATURE_SCHEMA_V3, {"lao": 1.0, "lao_nearest_parent_out": 1.0, "cluster_out_072": 1.0, "cluster_out_065": 1.0, "class2b_masked_indb": 1.0}),
        ("v3_w13c1_eq", SM.FEATURE_SCHEMA_V3_W13C1, {"lao": 1.0, "lao_nearest_parent_out": 1.0, "cluster_out_072": 1.0, "cluster_out_065": 1.0, "class2b_masked_indb": 1.0}),
        ("v3_w13c1_c3b_c2b_up", SM.FEATURE_SCHEMA_V3_W13C1, {"lao": 1.0, "lao_nearest_parent_out": 1.0, "cluster_out_072": 2.0, "cluster_out_065": 1.5, "class2b_masked_indb": 2.0}),
    ]
    oof_results: dict[str, Any] = {}
    oof_models_by_var: dict[str, dict[int, SM.MultiCondSpecialist]] = {}
    cal_armA_by_var: dict[str, dict[str, Any]] = {}
    cal_armB_by_var: dict[str, dict[str, Any]] = {}

    for vname, schema, cw in variant_configs:
        _log(f"--- Training 5-fold cluster-disjoint OOF: {vname} ({schema}) ---")
        probs, models, diag = run_oof_training(
            eps_bs, folds_bs, schema=schema, parent_smiles_map=parent_smiles_map, cond_weights=cw
        )
        cal_a = SM.calibrate_tiers_nested_oof(
            eps_bs, probs, folds_bs, c2b_min_delta=-0.0020, require_zero_htop1=True, objective_mode="joint_board_mrr"
        )
        cal_b = SM.calibrate_tiers_nested_oof(
            eps_bs, probs, folds_bs, c2b_min_delta=None, require_zero_htop1=False, objective_mode="joint_board_mrr"
        )
        oof_results[vname] = {
            "oof_diag": diag,
            "armA_htop1_zero_cal": {k: v for k, v in cal_a.items() if k != "full_grid_oof_evals"},
            "armB_place1_unlocked_cal": {k: v for k, v in cal_b.items() if k != "full_grid_oof_evals"},
        }
        oof_models_by_var[vname] = models
        cal_armA_by_var[vname] = cal_a
        cal_armB_by_var[vname] = cal_b
        _log(
            f"  {vname}: C3B AP={diag['per_condition']['cluster_out_072']['ap']:.4f}, "
            f"LAO AP={diag['per_condition']['lao']['ap']:.4f}, "
            f"C2B mean_max_p={diag['per_condition']['class2b_masked_indb']['mean_max_ep_prob']:.4f} | "
            f"ArmA={cal_a['consensus_policy_name']} ({cal_a['consensus_votes']}/5, H_top1={cal_a['nested_oof_h_top1']:.5f}) | "
            f"ArmB={cal_b['consensus_policy_name']} ({cal_b['consensus_votes']}/5, H_top1={cal_b['nested_oof_h_top1']:.5f})"
        )

    # 4. Precompute boardsim_ac --split dev_2_3 (Stages 1-4)
    _log(f"Loading BoardSimContext (split=dev_2_3, n_boards={args.n_boards})...")
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_dev = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    bs_ctx = BAC.BoardSimContext(manifest_dev, log=_log)
    boards_dev = BAC.sample_virtual_boards(bs_ctx.manifest_df, n_boards=args.n_boards, board_size=BAC.DEFAULT_BOARD_SIZE)
    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_tier = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal")
    pol_0492 = spec_0492.build_admission_policy()
    pol_tier = spec_tier.build_admission_policy()

    precomp_dev = precompute_boardsim_stage1_to_4(bs_ctx, boards_dev, spec_0492)

    ship_v1 = bs_ctx.get_specialist(spec_0492.deep_reach_specialist_dir)
    ship_sh = bs_ctx.get_specialist(spec_0492.deep_reach_shift_specialist_dir)
    w_sh = float(spec_0492.deep_reach_shift_blend_weight)

    def _score_shipped(r: Mapping[str, Any]) -> np.ndarray:
        X1 = LIR.extract_pool_features(r["novels"], r["known_ctx_v1"], schema=ship_v1.feature_schema)
        p = ship_v1.predict_proba(X1)
        if ship_sh is not None and w_sh > 0.0:
            Xs = LIR.extract_pool_features(r["novels"], r["known_ctx_v1"], schema=ship_sh.feature_schema)
            p = (1.0 - w_sh) * p + w_sh * ship_sh.predict_proba(Xs)
        return p

    res_0492 = eval_boardsim_stage5(precomp_dev, policy=pol_0492, score_fn=_score_shipped, label="shipped_0492_base")
    res_tier_w13 = eval_boardsim_stage5(precomp_dev, policy=pol_tier, score_fn=_score_shipped, label="shipped_tier_cal_on_w13c1")
    precomp_dev_now13 = precompute_boardsim_stage1_to_4(bs_ctx, boards_dev, spec_tier)
    res_tier_exact = eval_boardsim_stage5(precomp_dev_now13, policy=pol_tier, score_fn=_score_shipped, label="shipped_tier_cal_exact")

    _log(
        f"dev_2_3 BASE 0.492: overall={res_0492['mean_mrr']:.5f} "
        f"C1={res_0492['per_stratum']['Class1_twins']:.5f} C2A={res_0492['per_stratum']['Class2A_coconut']:.5f} "
        f"C2B={res_0492['per_stratum']['Class2B_unannot']:.5f} C3A={res_0492['per_stratum']['Class3A_1hop']:.5f} "
        f"C3B={res_0492['per_stratum']['Class3B_cluster']:.5f} H_top1={res_0492['h_top1_indb']:.5f}"
    )
    _log(
        f"dev_2_3 TIER_CAL exact: overall={res_tier_exact['mean_mrr']:.5f} "
        f"C2B={res_tier_exact['per_stratum']['Class2B_unannot']:.5f} "
        f"C3A={res_tier_exact['per_stratum']['Class3A_1hop']:.5f} "
        f"C3B={res_tier_exact['per_stratum']['Class3B_cluster']:.5f} t1_harms_2b={res_tier_exact['tier1_harms_2b']}"
    )

    dev23_evals: dict[str, Any] = {}
    murcko_cache_bs: dict[str, str] = {}
    policy_grid = SM.default_tier_policy_grid()

    for arm_name, cal_map in (("armA_htop1_zero", cal_armA_by_var), ("armB_place1_unlocked", cal_armB_by_var)):
        for vname, schema, _cw in variant_configs:
            models = oof_models_by_var[vname]
            cons_name = cal_map[vname]["consensus_policy_name"]
            cons_pol = policy_grid[cons_name]

            for blend_w in (1.0, 0.5):
                tag = f"{arm_name}__{vname}__{cons_name}__w{int(blend_w*100)}"

                def _make_scorer(ms=models, sc=schema, bw=blend_w):
                    def _fn(r: Mapping[str, Any]) -> np.ndarray:
                        _, fold = cluster_folds[(r["ds"], r["mid"])]
                        X3 = SM.extract_multicond_features(
                            r["novels"], r["known_ctx_v3"], schema=sc,
                            parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache_bs,
                        )
                        p3 = ms[fold].predict_proba(X3)
                        if bw < 1.0:
                            ps = _score_shipped(r)
                            return bw * p3 + (1.0 - bw) * ps
                        return p3
                    return _fn

                ev = eval_boardsim_stage5(precomp_dev, policy=cons_pol, score_fn=_make_scorer(), label=tag)
                diff_0492 = paired_boardsim_diff(ev, res_0492)
                diff_tier = paired_boardsim_diff(ev, res_tier_exact)
                dev23_evals[tag] = {
                    "arm": arm_name,
                    "variant": vname,
                    "schema": schema,
                    "policy_name": cons_name,
                    "blend_multicond_weight": blend_w,
                    "mean_mrr": round(ev["mean_mrr"], 6),
                    "per_stratum": {k: round(v, 6) for k, v in ev["per_stratum"].items()},
                    "tier1_overrides_2b": ev["tier1_overrides_2b"],
                    "tier1_harms_2b": ev["tier1_harms_2b"],
                    "h_top1_flips_indb": ev["h_top1_flips_indb"],
                    "h_top1_indb": ev["h_top1_indb"],
                    "vs_0492_base": diff_0492,
                    "vs_tier_cal": diff_tier,
                }
                _log(
                    f"  {tag}: def {diff_0492['overall']['delta']:+.5f} [{diff_0492['overall']['ci_low']:+.5f}, {diff_0492['overall']['ci_high']:+.5f}] | "
                    f"M6 {diff_0492['overall_m6_weighted']['delta']:+.5f} [{diff_0492['overall_m6_weighted']['ci_low']:+.5f}, {diff_0492['overall_m6_weighted']['ci_high']:+.5f}] | "
                    f"C3B {diff_0492['per_stratum']['Class3B_cluster']['delta']:+.5f} | "
                    f"C3A {diff_0492['per_stratum']['Class3A_1hop']['delta']:+.5f} | "
                    f"C2B {diff_0492['per_stratum']['Class2B_unannot']['delta']:+.5f} | "
                    f"H_top1={ev['h_top1_indb']:.5f}"
                )

    # Pick best candidate for Arm A (H_top1==0) and best candidate for Arm B (Place-1-unlocked Joint MRR)
    def _pick_best_arm(arm_filter: str) -> tuple[str, dict[str, Any]]:
        cands = [(t, d) for t, d in dev23_evals.items() if d["arm"] == arm_filter]
        def _rk(item: tuple[str, dict[str, Any]]) -> tuple[int, int, float, float]:
            d = item[1]
            v0 = d["vs_0492_base"]
            ov_def = v0["overall"]["delta"]
            ov_m6 = v0["overall_m6_weighted"]["delta"]
            both_ci_pos = int(v0["overall"]["ci_low"] > 0.0 and v0["overall_m6_weighted"]["ci_low"] > 0.0)
            safe = int(d["h_top1_indb"] == 0.0) if arm_filter == "armA_htop1_zero" else 1
            return (safe, both_ci_pos, min(ov_def, ov_m6), ov_def)
        return max(cands, key=_rk)

    bestA_tag, bestA_info = _pick_best_arm("armA_htop1_zero")
    bestB_tag, bestB_info = _pick_best_arm("armB_place1_unlocked")
    _log(f"Selected Arm A (H_top1==0): {bestA_tag}")
    _log(f"Selected Arm B (Place-1-unlocked): {bestB_tag}")

    # 5. Export pure-NumPy JSON models + run full dev04 OOF judge.py lao + real timsTOF joint MRR for BOTH arms
    _log("Running full dev04 OOF judge.py lao (noref & twins) and real timsTOF joint MRR for Arm A and Arm B...")

    # Cache base_0492 judge.py lao outputs once per mode
    base_lao: dict[str, dict[str, Any]] = {}
    for mode in ("noref", "twins"):
        base_lao[mode] = write_dev04_ranked_and_judge_lao(
            univ, mode=mode, policy=pol_0492, score_fn=_score_shipped, run_tag="base_0492",
        )

    arm_outputs: dict[str, Any] = {}
    trained_full_models_cache: dict[tuple[str, str], dict[int, SM.MultiCondSpecialist]] = {}
    murcko_cache_exp: dict[str, str] = {}

    for arm_label, arm_tag, arm_info in (
        ("armA_htop1_zero", bestA_tag, bestA_info),
        ("armB_place1_unlocked", bestB_tag, bestB_info),
    ):
        vname = arm_info["variant"]
        schema = arm_info["schema"]
        pol_name = arm_info["policy_name"]
        pol = policy_grid[pol_name]
        bw = float(arm_info["blend_multicond_weight"])
        cw = dict(next(c for vn, _sc, c in variant_configs if vn == vname))

        # Fit & export non-sealed model (for locked sealed_1_3)
        X_bs_all = np.vstack([
            SM.extract_multicond_features(ep.novel_rows, ep.known_ctx, schema=schema, parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache_exp)
            for ep in eps_bs
        ])
        y_bs_all = np.concatenate([ep.y_gen for ep in eps_bs])
        sw_bs_all = np.concatenate([np.full(len(ep.y_gen), float(cw.get(ep.condition, 1.0)), dtype=np.float64) for ep in eps_bs])
        spec_ns = SM.MultiCondSpecialist(feature_schema=schema, random_state=42).fit(X_bs_all, y_bs_all, sample_weight=sw_bs_all)
        ns_dir = WORK_DIR / f"specialist_v3_{arm_label}_nonsealed"
        ns_rec = SM.save_multicond_specialist(
            spec_ns, ns_dir, policy=pol,
            provenance={"arm": arm_label, "split": "dev04_minus_sealed", "variant": vname, "blend_multicond_weight": bw, "timestamp": _utc_now()},
            parity_X=X_bs_all[:min(20000, len(X_bs_all))], max_parity_tol=1e-12,
        )

        # Full dev04 OOF models (cached if same variant/schema)
        ck = (vname, schema)
        if ck not in trained_full_models_cache:
            _, models_d04, _ = run_oof_training(
                eps_dev04, folds_dev04, schema=schema, parent_smiles_map=parent_smiles_map, cond_weights=cw
            )
            trained_full_models_cache[ck] = models_d04
        models_d04 = trained_full_models_cache[ck]

        # Fit & export full dev04 production model
        X_d04_all = np.vstack([
            SM.extract_multicond_features(ep.novel_rows, ep.known_ctx, schema=schema, parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache_exp)
            for ep in eps_dev04
        ])
        y_d04_all = np.concatenate([ep.y_gen for ep in eps_dev04])
        sw_d04_all = np.concatenate([np.full(len(ep.y_gen), float(cw.get(ep.condition, 1.0)), dtype=np.float64) for ep in eps_dev04])
        spec_prod = SM.MultiCondSpecialist(feature_schema=schema, random_state=42).fit(X_d04_all, y_d04_all, sample_weight=sw_d04_all)
        prod_dir = WORK_DIR / f"production_specialist_v3_{arm_label}"
        prod_rec = SM.save_multicond_specialist(
            spec_prod, prod_dir, policy=pol,
            provenance={"arm": arm_label, "split": "dev04_all", "variant": vname, "blend_multicond_weight": bw, "timestamp": _utc_now()},
            parity_X=X_d04_all[:min(20000, len(X_d04_all))], max_parity_tol=1e-12,
        )

        def _make_d04_scorer(ms=models_d04, sc=schema, b_w=bw):
            def _fn(r: Mapping[str, Any]) -> np.ndarray:
                _, fold = cluster_folds[(r["ds"], r["mid"])]
                X3 = SM.extract_multicond_features(
                    r["novels"], r["known_ctx_v3"], schema=sc,
                    parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache_exp,
                )
                p3 = ms[fold].predict_proba(X3)
                if b_w < 1.0:
                    ps = _score_shipped(r)
                    return b_w * p3 + (1.0 - b_w) * ps
                return p3
            return _fn

        judge_reports: dict[str, Any] = {}
        timstof_joint: dict[str, Any] = {}
        for mode in ("noref", "twins"):
            cand_j = write_dev04_ranked_and_judge_lao(
                univ, mode=mode, policy=pol, score_fn=_make_d04_scorer(), run_tag=f"t15_{arm_label}",
                base_a_dir=base_lao[mode]["dir_a"], base_b_dir=base_lao[mode]["dir_b"],
            )
            judge_reports[mode] = {
                "base_json": str(base_lao[mode]["json_path"].name),
                "cand_json": str(cand_j["json_path"].name),
                "verdict": cand_j["report"].get("verdict"),
                "slices": cand_j["report"].get("slices", {}),
            }
            tj = compute_timstof_joint_expected_mrr(
                cand_j["dir_a"], cand_j["dir_b"], base_lao[mode]["dir_a"], base_lao[mode]["dir_b"], univ
            )
            timstof_joint[mode] = tj
            _log(
                f"  [{arm_label}] {mode} timsTOF joint (N={tj['n_molecules']}): "
                f"CondA={tj['cond_a']['delta']:+.5f}, CondB={tj['cond_b']['delta']:+.5f}, "
                f"Joint={tj['joint']['delta']:+.5f} [{tj['joint']['ci_low']:+.5f}, {tj['joint']['ci_high']:+.5f}]"
            )

        # Evaluate Section 6.1 Joint Expected-Board-MRR Gate on dev_2_3 + dev04
        v0 = arm_info["vs_0492_base"]
        bs_def_ci_pos = bool(v0["overall"]["ci_low"] > 0.0)
        bs_m6_ci_pos = bool(v0["overall_m6_weighted"]["ci_low"] > 0.0)
        tims_joint_nr_pass = bool(timstof_joint["noref"]["joint"]["ci_low"] > 0.002)
        sec61_dev_pass = bool(bs_def_ci_pos and bs_m6_ci_pos and tims_joint_nr_pass)

        # Also check legacy T15 gate
        c3b_d = v0["per_stratum"]["Class3B_cluster"]["delta"]
        c3b_lo = v0["per_stratum"]["Class3B_cluster"]["ci_low"]
        c3a_d = v0["per_stratum"]["Class3A_1hop"]["delta"]
        c2b_d = v0["per_stratum"]["Class2B_unannot"]["delta"]
        legacy_dev_pass = bool(
            ((c3b_d >= 0.002 and c3b_lo > 0.0) or (v0["overall"]["ci_low"] > 0.0 and c3b_d > 0.0))
            and c3a_d >= -0.001
            and c2b_d >= 0.0
            and arm_info["h_top1_indb"] == 0.0
        )

        arm_outputs[arm_label] = {
            "selected_tag": arm_tag,
            "dev_2_3": arm_info,
            "dev04_lao_judge": judge_reports,
            "timstof_joint_expected_mrr": timstof_joint,
            "nonsealed_dir": str(ns_dir),
            "nonsealed_record": ns_rec,
            "production_dir": str(prod_dir),
            "production_record": prod_rec,
            "sec61_dev_gates_pass": sec61_dev_pass,
            "legacy_dev_gates_pass": legacy_dev_pass,
        }
        _log(
            f"  [{arm_label}] Gate check: sec61_dev_pass={sec61_dev_pass} "
            f"(def_ci_lo={v0['overall']['ci_low']:+.5f}, m6_ci_lo={v0['overall_m6_weighted']['ci_low']:+.5f}, "
            f"tims_joint_lo={timstof_joint['noref']['joint']['ci_low']:+.5f}), legacy_pass={legacy_dev_pass}"
        )

    any_dev_pass = any(a["sec61_dev_gates_pass"] or a["legacy_dev_gates_pass"] for a in arm_outputs.values())
    sealed_report: dict[str, Any] | None = None
    if args.run_sealed_locked and any_dev_pass:
        _log("Dev gates passed! Running ONE locked read on boardsim_ac --split sealed_1_3 --sealed-confirm-locked...")
        manifest_sealed = BAD.filter_manifest_by_split(manifest_full, split="sealed_1_3", sealed_confirm_locked=True)
        bs_sealed = BAC.BoardSimContext(manifest_sealed, log=_log)
        boards_sealed = BAC.sample_virtual_boards(bs_sealed.manifest_df, n_boards=args.n_boards, board_size=BAC.DEFAULT_BOARD_SIZE)
        precomp_sealed = precompute_boardsim_stage1_to_4(bs_sealed, boards_sealed, spec_0492)
        precomp_sealed_now13 = precompute_boardsim_stage1_to_4(bs_sealed, boards_sealed, spec_tier)

        res_s_0492 = eval_boardsim_stage5(precomp_sealed, policy=pol_0492, score_fn=_score_shipped, label="sealed_shipped_0492")
        res_s_tier = eval_boardsim_stage5(precomp_sealed_now13, policy=pol_tier, score_fn=_score_shipped, label="sealed_shipped_tier_cal")

        sealed_report = {
            "base_0492": {"mean_mrr": round(res_s_0492["mean_mrr"], 6), "per_stratum": {k: round(v, 6) for k, v in res_s_0492["per_stratum"].items()}},
            "tier_cal": {"mean_mrr": round(res_s_tier["mean_mrr"], 6), "per_stratum": {k: round(v, 6) for k, v in res_s_tier["per_stratum"].items()}},
            "arms": {},
        }
        murcko_sealed: dict[str, str] = {}
        for arm_label, aout in arm_outputs.items():
            spec_ns_loaded, pol_ns_loaded, _ = SM.load_multicond_specialist(aout["nonsealed_dir"])
            bw = float(aout["dev_2_3"]["blend_multicond_weight"])

            def _make_sealed_scorer(sp_l=spec_ns_loaded, b_w=bw):
                def _fn(r: Mapping[str, Any]) -> np.ndarray:
                    X3 = SM.extract_multicond_features(
                        r["novels"], r["known_ctx_v3"], schema=sp_l.feature_schema,
                        parent_smiles_map=parent_smiles_map, murcko_cache=murcko_sealed,
                    )
                    p3 = sp_l.predict_proba(X3)
                    if b_w < 1.0:
                        ps = _score_shipped(r)
                        return b_w * p3 + (1.0 - b_w) * ps
                    return p3
                return _fn

            res_s = eval_boardsim_stage5(precomp_sealed, policy=pol_ns_loaded, score_fn=_make_sealed_scorer(), label=f"sealed_{arm_label}")
            sealed_report["arms"][arm_label] = {
                "mean_mrr": round(res_s["mean_mrr"], 6),
                "per_stratum": {k: round(v, 6) for k, v in res_s["per_stratum"].items()},
                "tier1_overrides_2b": res_s["tier1_overrides_2b"],
                "tier1_harms_2b": res_s["tier1_harms_2b"],
                "h_top1_indb": res_s["h_top1_indb"],
                "vs_0492_base": paired_boardsim_diff(res_s, res_s_0492),
                "vs_tier_cal": paired_boardsim_diff(res_s, res_s_tier),
            }
            _log(f"SEALED_1_3 [{arm_label}] vs 0.492: {json.dumps(sealed_report['arms'][arm_label]['vs_0492_base'], indent=2)}")

    report = {
        "schema_version": "w14_t15_multicond_specialist_report/v2",
        "timestamp": _utc_now(),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "casmi_files_read": 0,
        "final_slice_t1_protected_keys_count": int(univ["final_slice_t1_protected_keys_count"]),
        "final_slice_t1_overlap": int(univ["final_slice_t1_overlap"]),
        "oof_variants": oof_results,
        "dev_2_3_baselines": {
            "shipped_0492_base": {
                "mean_mrr": round(res_0492["mean_mrr"], 6),
                "per_stratum": {k: round(v, 6) for k, v in res_0492["per_stratum"].items()},
                "tier1_overrides_2b": res_0492["tier1_overrides_2b"],
                "tier1_harms_2b": res_0492["tier1_harms_2b"],
                "h_top1_indb": res_0492["h_top1_indb"],
            },
            "shipped_tier_cal_exact": {
                "mean_mrr": round(res_tier_exact["mean_mrr"], 6),
                "per_stratum": {k: round(v, 6) for k, v in res_tier_exact["per_stratum"].items()},
                "tier1_overrides_2b": res_tier_exact["tier1_overrides_2b"],
                "tier1_harms_2b": res_tier_exact["tier1_harms_2b"],
                "h_top1_indb": res_tier_exact["h_top1_indb"],
            },
            "shipped_tier_cal_on_w13c1": {
                "mean_mrr": round(res_tier_w13["mean_mrr"], 6),
                "per_stratum": {k: round(v, 6) for k, v in res_tier_w13["per_stratum"].items()},
            },
        },
        "dev_2_3_candidates": dev23_evals,
        "arms": arm_outputs,
        "any_dev_gates_pass": any_dev_pass,
        "sealed_1_3_locked": sealed_report,
    }
    out_report = RES_DIR / "t15_multicond_report.json"
    out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote full report to {out_report} in {time.time()-t_start:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
