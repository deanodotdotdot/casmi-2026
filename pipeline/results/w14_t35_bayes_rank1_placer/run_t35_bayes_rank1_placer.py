"""Wave 14-3 Task Card T35: Bayes-Optimal Expected-MRR Rank-1/2/3 Allocator.

Evaluates a calibrated 3-way Bayes expected-MRR@25 allocator over:
  1. Known-shortlist DB candidates (annotated & unannotated)
  2. Known-unannotated / Reach-vouched DB candidates (`#78`, from `build/w14_t13_vouch_cache/`)
  3. Novel Reach-generated candidates (`T15` Specialist v3, strict 5-fold cluster-disjoint OOF)
using T16's 4-family shortlist rank consensus (`{cos_ens4, glacier_v2, flare_v2, w13c1_h2}`)
and T07 bugfixed `W13-C1` raw `h2`/`h1_bce` z-scored strictly over `in_shortlist == True`.

Hard invariants:
  - 0 CU CPU only, 0 CASMI reads, 0 `external_check` rows, 0 `final_slice_t1.txt` overlap
    (verified against all 579 protected keys via `pipeline.evaluation.identity.load_protected`).
  - All 420 `sealed_1_3` clusters strictly excluded from ALL training (`T15` OOF & `T35` OOF
    & nonsealed export).
  - Strict `protect_library_hits=True` (`promoted == True` -> `C1 == 0.0000`).
  - Bounded top-25 insertion budget (`max_novel_insertions=3`, `max_vouch_insertions=2`) to
    prevent bottom-of-list slot flooding (`mean_gen_in_top25 <= 3.0 < 3.5`).
  - `sealed_1_3` is NOT read unless `--run-sealed-locked` is explicitly passed after dev gates pass.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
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
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import catalog
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import identity as eval_identity
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import bayes_slot_allocator as BSA
from pipeline.isomer_rank import combiner as rank_combiner
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank import specialist_multicond as SM
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import INPUTS, OUT

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "w14_t35_bayes_rank1_placer"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
T07_W13C1_PATH = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
T13_VOUCH_DIR = INPUTS / "w14_t13_vouch_cache"
T15_NONSEALED_ARMA_DIR = INPUTS / "w14_t15_multicond_specialist" / "specialist_v3_armA_htop1_zero_nonsealed"
T15_NONSEALED_ARMB_DIR = INPUTS / "w14_t15_multicond_specialist" / "specialist_v3_armB_place1_unlocked_nonsealed"
E180_KEYS_PATH = INPUTS / "isomer_rank" / "e180_only_keys.npy"
DEV04_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
CUT = 25

DEFAULT_STRATUM_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.20,
    "Class2A_coconut": 0.22,
    "Class2B_unannot": 0.20,
    "Class3A_1hop": 0.23,
    "Class3B_cluster": 0.15,
}
_M6_RAW: dict[str, float] = {
    "Class1_twins": 0.340,
    "Class2A_coconut": 0.181,
    "Class2B_unannot": 0.115,
    "Class3A_1hop": 0.221,
    "Class3B_cluster": 0.144,
}
_M6_SUM = sum(_M6_RAW.values())
M6_JOINT_STRATUM_WEIGHTS: dict[str, float] = {k: v / _M6_SUM for k, v in _M6_RAW.items()}

_T15_GRID = SM.default_tier_policy_grid()
T15_ARMA_POLICY = _T15_GRID["mc_t1p70_m20_t2p50"]
T15_ARMB_POLICY = _T15_GRID["mc_p1_p40_m10_any"]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_parent_grounded(r: Mapping[str, Any]) -> bool:
    return bool(
        r.get("has_vnp1", False)
        or r.get("has_vnp2", False)
        or r.get("has_glyco_parent", False)
        or r.get("has_mmp_parent", False)
    )


def load_t07_raw_w13c1_map() -> dict[tuple[str, str], dict[str, tuple[float, float]]]:
    """Load ONLY raw `h2` and `h1_bce` from T07 bugfixed parquet (NEVER precomputed z-scores)."""
    BAD.assert_no_casmi([T07_W13C1_PATH])
    if not T07_W13C1_PATH.is_file():
        raise FileNotFoundError(f"Missing T07 W13-C1 parquet: {T07_W13C1_PATH}")
    wdf = pq.read_table(
        T07_W13C1_PATH,
        columns=["dataset", "molecule_id", "key", "h2", "h1_bce"],
    ).to_pandas()
    wdf = wdf[wdf["dataset"].astype(str).isin(DEV04_DATASETS)].copy()
    out: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
    for (ds, mid), grp in wdf.groupby(["dataset", "molecule_id"], sort=False):
        out[(str(ds), str(mid))] = {
            str(k): (float(h2), float(h1))
            for k, h2, h1 in zip(
                grp["key"].astype(str),
                grp["h2"].to_numpy(np.float64),
                grp["h1_bce"].to_numpy(np.float64),
            )
        }
    return out


def attach_t07_w13c1_to_df(
    df: pd.DataFrame,
    t07_map: Mapping[str, tuple[float, float]] | None,
) -> pd.DataFrame:
    n = len(df)
    h2_a = np.full(n, np.nan, dtype=np.float64)
    h1_a = np.full(n, np.nan, dtype=np.float64)
    if t07_map:
        for i, k in enumerate(df["key"].astype(str).tolist()):
            hit = t07_map.get(k)
            if hit is not None:
                h2_a[i] = hit[0]
                h1_a[i] = hit[1]
    df["w13c1_h2"] = h2_a
    df["w13c1_h1_bce"] = h1_a
    return df


def load_vouch_cache(datasets: Sequence[str], mode: str = "noref") -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in datasets:
        for scope in ("dev_2_3", "dev04_rest"):
            p = T13_VOUCH_DIR / f"{scope}_{ds}_{mode}.json"
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                for mid, rows in data.get("vouch_by_mol", {}).items():
                    out.setdefault((str(ds), str(mid)), rows)
    return out


def load_dev04_universe(t07_by_mol: Mapping[tuple[str, str], dict[str, tuple[float, float]]]) -> dict[str, Any]:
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

    _, cube_mols, cube_base, cube_chans = DC.load_cube(
        channels=["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2", "lib_t1a"],
    )
    mols_all = cube_mols[cube_mols["dataset"].astype(str).isin(DEV04_DATASETS)].copy()
    mols_all = mols_all[mols_all["is_dev04"] == True].copy().reset_index(drop=True)  # noqa: E712
    if "fold" in mols_all.columns and int((mols_all["fold"].to_numpy(dtype=np.int64) == -1).sum()) > 0:
        raise RuntimeError("Found fold == -1 (external_check) rows in dev04 universe!")
    BAD.assert_no_casmi(mols_all["dataset"].unique().tolist())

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

        for row in sub_m.to_dict(orient="records"):
            mid = str(row["molecule_id"])
            if mid not in pop_idx.index:
                continue
            pk = str(pop_idx.at[mid, "primary_metric_key"])
            if pk in t1_keys:
                raise RuntimeError(f"final_slice_t1 protected key overlap detected: {ds}:{mid} ({pk})")
            smi = str(pop_idx.at[mid, "primary_answer_smiles"] or "")
            tkeys_set = {k.strip() for k in acc_map.get(mid, []) if k.strip()}
            if pk:
                tkeys_set.add(pk)
            if tkeys_set & t1_keys:
                raise RuntimeError(f"final_slice_t1 alias overlap detected: {ds}:{mid}")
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
            pair = (ds, str(mid))
            cdf = grp.reset_index(drop=True)
            attach_t07_w13c1_to_df(cdf, t07_by_mol.get(pair))
            mol_cands[pair] = cdf

    flags_df = BAD.load_or_build_candidate_index_flags(sorted(all_cand_keys), cache_dir=WORK_DIR / "flags_cache")
    flags_by_key = flags_df.set_index("key").to_dict(orient="index") if not flags_df.empty else {}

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

    mol_list = [mol_meta[p] for p in sorted(mol_meta.keys())]
    cluster_folds = SM.assign_cluster_disjoint_folds(mol_list, n_folds=5, tau_cluster=0.72)

    sealed_clusters: set[str] = set()
    for pair, (cid, _f) in cluster_folds.items():
        meta = mol_meta[pair]
        if pair in sealed_pairs or meta["primary_key"] in sealed_ik14s:
            sealed_clusters.add(cid)

    _log(
        f"Loaded dev04 universe in {time.time()-t0:.1f}s: {len(mol_meta)} mols, "
        f"{len({cid for cid, _ in cluster_folds.values()})} clusters, "
        f"{len(sealed_clusters)} sealed_1_3 clusters excluded from training, "
        f"protected_keys={len(t1_keys)} (0 overlap)."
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
        "protected_keys_count": int(len(t1_keys)),
    }


def get_or_train_t15_oof_models(
    univ: dict[str, Any],
) -> tuple[dict[int, SM.MultiCondSpecialist], dict[int, SM.MultiCondSpecialist]]:
    cache_root = WORK_DIR / "t15_oof_models"
    arma_models: dict[int, SM.MultiCondSpecialist] = {}
    armb_models: dict[int, SM.MultiCondSpecialist] = {}

    all_cached = all(
        (cache_root / f"v3_w13c1_eq_fold{f}" / "monotone_logistic.json").is_file()
        and (cache_root / f"v3_base_eq_fold{f}" / "monotone_logistic.json").is_file()
        for f in range(5)
    )
    if all_cached:
        _log(f"Loading cached 5-fold cluster-disjoint OOF T15 v3 models from {cache_root}...")
        for f in range(5):
            arma_models[f] = SM.load_multicond_specialist(cache_root / f"v3_w13c1_eq_fold{f}")[0]
            armb_models[f] = SM.load_multicond_specialist(cache_root / f"v3_base_eq_fold{f}")[0]
        return arma_models, armb_models

    _log("Training 5-fold cluster-disjoint OOF T15 v3 models strictly on dev04_minus_sealed (0 sealed clusters)...")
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
        if cid in sealed_clusters:
            continue
        cdf = mol_cands.get(pair)
        if cdf is None or cdf.empty:
            continue
        meta = mol_meta[pair]
        novs_b = reach_novels.get((ds, "noref_B", mid), ())
        novs_a = reach_novels.get((ds, "noref_A", mid), ())
        if not novs_b and not novs_a:
            continue
        eps = SM.build_five_condition_episodes_for_molecule(
            dataset=ds, molecule_id=mid, cluster_id=cid,
            truth_keys=meta["truth_keys"], truth_smiles=meta["smiles"],
            cand_df=cdf, cond_b_novels=novs_b, cond_a_novels=novs_a,
            flags_by_key=univ["flags_by_key"], weight_cfg=univ["weight_cfg"],
            parent_smiles_map=univ["parent_smiles_map"], e180_keys=univ["e180_keys"],
            include_w13c1=True, fp_cache=fp_cache,
        )
        for ep in eps:
            episodes.append(ep)
            ep_folds.append(fold)
    _log(f"Built {len(episodes):,} non-sealed 5-condition episodes in {time.time()-t0:.1f}s.")

    ep_f = np.asarray(ep_folds, dtype=np.int64)
    murcko_cache: dict[str, str] = {}
    for tag, schema, target_dict in (
        ("v3_w13c1_eq", SM.FEATURE_SCHEMA_V3_W13C1, arma_models),
        ("v3_base_eq", SM.FEATURE_SCHEMA_V3, armb_models),
    ):
        t1 = time.time()
        X_list = [
            SM.extract_multicond_features(
                ep.novel_rows, ep.known_ctx, schema=schema,
                parent_smiles_map=univ["parent_smiles_map"], murcko_cache=murcko_cache,
            )
            for ep in episodes
        ]
        for f in range(5):
            tr_idx = np.flatnonzero(ep_f != f)
            X_tr = np.vstack([X_list[i] for i in tr_idx])
            y_tr = np.concatenate([episodes[i].y_gen for i in tr_idx])
            spec = SM.MultiCondSpecialist(
                l2=5.0, hgbr_max_iter=180, feature_schema=schema, random_state=42 + f,
            ).fit(X_tr, y_tr)
            out_dir = cache_root / f"{tag}_fold{f}"
            pol_for_tag = T15_ARMA_POLICY if tag == "v3_w13c1_eq" else T15_ARMB_POLICY
            SM.save_multicond_specialist(spec, out_dir, policy=pol_for_tag)
            target_dict[f] = SM.load_multicond_specialist(out_dir)[0]
        _log(f"Trained & cached 5-fold OOF {tag} ({schema}) in {time.time()-t1:.1f}s.")
    return arma_models, armb_models


def precompute_boardsim_records(
    ctx: BAC.BoardSimContext,
    boards: list[pd.DataFrame],
    spec: BAC.ProfileSpec,
    t07_by_mol: Mapping[tuple[str, str], dict[str, tuple[float, float]]],
    vouch_cache: Mapping[tuple[str, str], list[dict[str, Any]]],
    cluster_folds: Mapping[tuple[str, str], tuple[str, int]],
    parent_smiles_map: Mapping[str, str],
    *,
    arma_models: Mapping[int, SM.MultiCondSpecialist] | SM.MultiCondSpecialist,
    armb_models: Mapping[int, SM.MultiCondSpecialist] | SM.MultiCondSpecialist,
    use_oof_by_fold: bool = True,
) -> list[dict[str, Any]]:
    t0 = time.time()
    ship_v1 = ctx.get_specialist(spec.deep_reach_specialist_dir)
    ship_sh = ctx.get_specialist(spec.deep_reach_shift_specialist_dir)
    w_sh = float(spec.deep_reach_shift_blend_weight)
    murcko_cache: dict[str, str] = {}
    out_boards: list[dict[str, Any]] = []

    for b_idx, board_df in enumerate(boards):
        n_mol = len(board_df)
        mol_pairs = [(str(d), str(m)) for d, m in zip(board_df["dataset"], board_df["molecule_id"])]
        strata_arr = board_df["stratum"].astype(str).tolist()

        dfs: list[pd.DataFrame] = []
        exclusions: list[set[str]] = []
        lib_list: list[np.ndarray] = []
        cut_list: list[np.ndarray] = []
        for (ds, mid), stratum in zip(mol_pairs, strata_arr):
            df_m, excl = BAC._prepare_molecule_stage1_stage2(ctx, ds, mid, stratum, spec)
            attach_t07_w13c1_to_df(df_m, t07_by_mol.get((ds, mid)))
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

        if spec.batch_delta_net and total_rows > 0 and n_mol >= 2:
            cfg_bdn = BDN.RECOMMENDED_CONFIG
            spectra_list = [ctx.spectra_by_mol.get(mp, []) for mp in mol_pairs]
            pairs = BDN.compute_batch_pairs(
                spectra_list, sim_mode=cfg_bdn.sim_mode, min_matched=cfg_bdn.min_matched, window_da=cfg_bdn.window_da,
            )
            tot_arr, _ = BDN.apply_batch_delta_network(
                mol_arr=mol_arr, n_mol=n_mol, mol_ids=[f"{d}:{m}" for d, m in mol_pairs],
                tot=tot_arr, frank=frank_arr, keys=keys_arr, smiles=smiles_arr,
                formula_key=fkeys_arr, spectra=spectra_list, lib_sim=lib_arr, lib_cut=cut_arr,
                batch_ids=None, config=cfg_bdn, precomputed_batch_pairs={"__all__": pairs},
            )

        recs: list[dict[str, Any]] = []
        for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
            st, en = int(offsets[i]), int(offsets[i + 1])
            df_m = dfs[i]
            info = ctx.mol_info[(ds, mid)]
            tkeys = info["truth_keys"]
            is_c3 = stratum in BAC.CLASS3_STRATA
            cid, fold = cluster_folds.get((ds, mid), (str(info.get("cluster_id", f"{ds}:{mid}")), 0))
            if en <= st:
                recs.append({
                    "ds": ds, "mid": mid, "mol_key": f"{ds}:{mid}", "cluster_id": cid, "fold": int(fold),
                    "stratum": stratum, "tkeys": tkeys, "is_promoted": False,
                    "known_rows": [], "consensus_by_key": {}, "novels": [],
                    "p_shipped": np.zeros(0), "p_t15_armA": np.zeros(0), "p_t15_armB": np.zeros(0),
                    "vouched_rows": [], "p_vouch_spec": np.zeros(0),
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
            sp_all_m = df_m["sp_all"].to_numpy(dtype=np.float64)
            f_m = df_m["formula"].to_numpy(dtype=np.float64)
            fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
            prior_m = df_m["prior"].to_numpy(dtype=np.float64)
            sl_m = df_m["in_shortlist"].to_numpy(dtype=bool)
            keys_m_all = df_m["key"].astype(str).to_numpy()
            smiles_m_all = df_m["smiles"].astype(str).to_numpy()
            gl_m_all = df_m["glacier_v2"].to_numpy(dtype=np.float64)
            rk_m_all = df_m["cos_ens4"].to_numpy(dtype=np.float64)
            f1_m_all = df_m["flare_v1"].to_numpy(dtype=np.float64)
            f2_m_all = df_m["flare_v2"].to_numpy(dtype=np.float64)
            ice_m_all = df_m["iceberg_bf"].to_numpy(dtype=np.float64)
            w13_h2_all = df_m["w13c1_h2"].to_numpy(dtype=np.float64)
            w13_h1_all = df_m["w13c1_h1_bce"].to_numpy(dtype=np.float64)

            consensus_by_key = BSA.compute_shortlist_consensus_by_key(
                keys_m_all, sl_m,
                {"cos_ens4": rk_m_all, "glacier_v2": gl_m_all, "flare_v2": f2_m_all, "w13c1_h2": w13_h2_all},
                w13c1_h2=w13_h2_all, w13c1_h1_bce=w13_h1_all,
            )

            masked_keys = tkeys if stratum == "Class2B_unannot" else None
            known_rows: list[dict[str, Any]] = []
            fk_to_f: dict[int, tuple[float, int]] = {}
            for rnk, idx in enumerate(top_perm, start=1):
                ii = int(idx)
                fki = int(fk_m[ii])
                if fki not in fk_to_f:
                    fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
                ks = str(keys_m_all[ii])
                known_rows.append({
                    "molecule_id": mid, "key": ks, "rank": rnk,
                    "score": float(tot_m[ii]), "sp_plus_f": float(sp_f_m[ii]),
                    "prior": float(prior_m[ii]), "formula_key": fki,
                    "formula_rank": int(frank_m[ii]), "promoted": bool(prom[ii]),
                    "is_generated": False, "source": "index",
                    "is_annotated": bool(BAC._is_key_annotated(ks, ctx.flags_by_key, masked_keys=masked_keys)),
                    "lib_sim": float(lib_m[ii]) if math.isfinite(float(lib_m[ii])) else 0.0,
                    "glacier_v2": float(gl_m_all[ii]), "cos_ens4": float(rk_m_all[ii]),
                    "flare_v1": float(f1_m_all[ii]), "flare_v2": float(f2_m_all[ii]),
                })
            default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)

            k_sp_vals = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
            k_f2_vals = [float(f2_m_all[int(idx)]) for idx in top_perm if math.isfinite(float(f2_m_all[int(idx)]))]
            k_g2_vals = [float(gl_m_all[int(idx)]) for idx in top_perm if math.isfinite(float(gl_m_all[int(idx)]))]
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
                surv_smis = [str(smiles_m_all[int(idx)]) for idx in top_perm[:10]]

            def _filter_gen(rows_in: Sequence[Mapping[str, Any]], p_excl: set[str]) -> list[dict[str, Any]]:
                if not rows_in:
                    return []
                if stratum == "Class3B_cluster":
                    return BAD.filter_generated_by_parent_exclusion(
                        rows_in, p_excl, strict_tier3b=True, deleted_seed_ranks=del_ranks,
                        surviving_top_seed_smiles=surv_smis, fp_cache=ctx._fp_cache,
                    )
                return BAD.filter_generated_by_parent_exclusion(rows_in, p_excl)

            raw_novs = ctx.reach_novels.get((ds, f"{mode_tag}_{cond_tag}", mid), ())
            filt_novs = _filter_gen(raw_novs, parent_excl)
            novels: list[dict[str, Any]] = []
            for g in filt_novs:
                f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                gc = dict(g)
                gc["formula"] = f_val
                gc["formula_rank"] = f_rnk
                gc["sp_plus_f"] = float(g["sp_neural"]) + f_val
                novels.append(gc)

            if novels:
                X1 = LIR.extract_pool_features(novels, known_ctx_v1, schema=ship_v1.feature_schema)
                p_ship = ship_v1.predict_proba(X1)
                if ship_sh is not None and w_sh > 0.0:
                    Xs = LIR.extract_pool_features(novels, known_ctx_v1, schema=ship_sh.feature_schema)
                    p_ship = (1.0 - w_sh) * p_ship + w_sh * ship_sh.predict_proba(Xs)
                m_a = arma_models[int(fold)] if use_oof_by_fold else arma_models
                m_b = armb_models[int(fold)] if use_oof_by_fold else armb_models
                Xa = SM.extract_multicond_features(
                    novels, known_ctx_v3, schema=SM.FEATURE_SCHEMA_V3_W13C1,
                    parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache,
                )
                Xb = SM.extract_multicond_features(
                    novels, known_ctx_v3, schema=SM.FEATURE_SCHEMA_V3,
                    parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache,
                )
                p_t15_a = 0.50 * m_a.predict_proba(Xa) + 0.50 * p_ship
                p_t15_b = m_b.predict_proba(Xb)
            else:
                p_ship = np.zeros(0, dtype=np.float64)
                p_t15_a = np.zeros(0, dtype=np.float64)
                p_t15_b = np.zeros(0, dtype=np.float64)

            vouched_rows: list[dict[str, Any]] = []
            p_vouch_spec = np.zeros(0, dtype=np.float64)
            if not is_promoted:
                v_parent_excl = set(parent_excl)
                if stratum == "Class2B_unannot":
                    v_parent_excl |= set(tkeys)
                raw_v = vouch_cache.get((ds, mid), ())
                if raw_v:
                    filt_v = _filter_gen(raw_v, v_parent_excl)
                    if filt_v:
                        protected_top3 = {str(keys_m_all[int(idx)]) for idx in perm[:3]}
                        key_to_row_rank: dict[str, tuple[int, int]] = {}
                        for rnk_pos, idx in enumerate(perm, start=1):
                            ii = int(idx)
                            if not sl_m[ii]:
                                continue
                            ks = str(keys_m_all[ii])
                            if ks in protected_top3 or rnk_pos < 4:
                                continue
                            if BAC._is_key_annotated(ks, ctx.flags_by_key, masked_keys=masked_keys):
                                continue
                            key_to_row_rank[ks] = (ii, rnk_pos)

                        for vr in filt_v:
                            if not _is_parent_grounded(vr):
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
                            vouched_rows.append({
                                **vr,
                                "molecule_id": mid, "key": vk, "smiles": str(smiles_m_all[ii]),
                                "formula_key": int(fk_m[ii]), "formula_rank": int(frank_m[ii]),
                                "formula": f_v, "sp_neural": sp_n, "sp_plus_f": sp_n + f_v,
                                "score": float(tot_m[ii]), "base_rank": int(base_rnk), "rank": int(base_rnk),
                                "glacier_v2": float(gl_m_all[ii]), "ranker_z": float(rk_m_all[ii]),
                                "flare_v1": float(f1_m_all[ii]), "flare_v2": float(f2_m_all[ii]),
                                "iceberg_bf": float(ice_m_all[ii]),
                            })

                        if vouched_rows:
                            Xv1 = LIR.extract_pool_features(vouched_rows, known_ctx_v1, schema=ship_v1.feature_schema)
                            pv = ship_v1.predict_proba(Xv1)
                            if ship_sh is not None and w_sh > 0.0:
                                Xvs = LIR.extract_pool_features(vouched_rows, known_ctx_v1, schema=ship_sh.feature_schema)
                                pv = (1.0 - w_sh) * pv + w_sh * ship_sh.predict_proba(Xvs)
                            p_vouch_spec = pv

            recs.append({
                "ds": ds, "mid": mid, "mol_key": f"{ds}:{mid}", "cluster_id": cid, "fold": int(fold),
                "stratum": stratum, "tkeys": tkeys, "is_promoted": is_promoted,
                "known_rows": known_rows, "consensus_by_key": consensus_by_key, "novels": novels,
                "p_shipped": p_ship, "p_t15_armA": p_t15_a, "p_t15_armB": p_t15_b,
                "vouched_rows": vouched_rows, "p_vouch_spec": p_vouch_spec,
            })
        out_boards.append({"board_id": b_idx, "recs": recs})

    _log(f"Precomputed {len(out_boards)} boards in {time.time()-t0:.1f}s.")
    return out_boards


def fit_allocator_on_records(
    recs: Sequence[Mapping[str, Any]],
    *,
    novel_prob_key: str = "p_t15_armA",
    l2: float = 5.0,
) -> BSA.BayesSlotAllocator:
    Xk_list, yk_list = [], []
    Xn_list, yn_list = [], []
    Xv_list, yv_list = [], []

    for r in recs:
        if r["is_promoted"] or not r["known_rows"]:
            continue
        tkeys = r["tkeys"]
        p_nov_spec = r[novel_prob_key]
        best_nov_p = float(np.max(p_nov_spec)) if len(p_nov_spec) > 0 else 0.0

        Xk_list.append(BSA.extract_known_features(r["known_rows"], r["consensus_by_key"], best_novel_p=best_nov_p))
        yk_list.append(np.array([1.0 if str(kr["key"]) in tkeys else 0.0 for kr in r["known_rows"]], dtype=np.float64))

        if r["novels"]:
            Xn_list.append(BSA.extract_novel_features(r["novels"], p_nov_spec, r["known_rows"], r["consensus_by_key"]))
            yn_list.append(np.array([1.0 if str(nr["key"]) in tkeys else 0.0 for nr in r["novels"]], dtype=np.float64))

        if r["vouched_rows"]:
            Xv_list.append(
                BSA.extract_vouched_features(
                    r["vouched_rows"], r["p_vouch_spec"], r["known_rows"], r["consensus_by_key"], best_novel_p=best_nov_p
                )
            )
            yv_list.append(np.array([1.0 if str(vr["key"]) in tkeys else 0.0 for vr in r["vouched_rows"]], dtype=np.float64))

    known_head = BSA.fit_monotone_logistic_head(
        np.vstack(Xk_list), np.concatenate(yk_list), BSA.KNOWN_FEATURES, monotone_signs=BSA.KNOWN_MONO, l2=l2
    )
    novel_head = BSA.fit_monotone_logistic_head(
        np.vstack(Xn_list), np.concatenate(yn_list), BSA.NOVEL_FEATURES, monotone_signs=BSA.NOVEL_MONO, l2=l2
    )
    vouched_head = BSA.fit_monotone_logistic_head(
        np.vstack(Xv_list), np.concatenate(yv_list), BSA.VOUCHED_FEATURES, monotone_signs=BSA.VOUCHED_MONO, l2=l2
    )
    return BSA.BayesSlotAllocator(
        known_head=known_head, novel_head=novel_head, vouched_head=vouched_head,
        config=BSA.BayesSlotAllocatorConfig(enabled=True),
        metadata={"novel_prob_key": novel_prob_key, "l2": l2},
    )


def _eval_ranker_on_boards(boards: Sequence[Mapping[str, Any]], rank_fn, *, label: str) -> dict[str, Any]:
    all_mrr: list[float] = []
    all_strata: list[str] = []
    all_clusters: list[str] = []
    t1_harm_all = 0
    t1_harm_2b = 0
    t1_ov_2b = 0
    n_indb = 0
    n_dup_violations = 0
    gen_counts: list[int] = []

    for b in boards:
        for r in b["recs"]:
            merged = rank_fn(r)
            top = merged[:CUT]
            keys = [str(x["key"]) for x in top]
            if len(keys) != len(set(keys)):
                n_dup_violations += 1
            gen_counts.append(sum(1 for x in top if bool(x.get("is_generated", False))))
            tkeys = r["tkeys"]
            all_mrr.append(BAC._mrr_at_k(keys, tkeys, k=CUT))
            st = str(r["stratum"])
            all_strata.append(st)
            all_clusters.append(str(r["cluster_id"]))

            if st in BAC.IN_DB_STRATA:
                n_indb += 1
                base_k0 = str(r["known_rows"][0]["key"]) if r["known_rows"] else ""
                new_k0 = keys[0] if keys else ""
                if base_k0 in tkeys and new_k0 != base_k0:
                    t1_harm_all += 1
                    if st == "Class2B_unannot":
                        t1_harm_2b += 1
                if st == "Class2B_unannot" and new_k0 != base_k0 and top and top[0].get("is_generated", False):
                    t1_ov_2b += 1

    if n_dup_violations > 0:
        raise RuntimeError(f"Duplicate key violation in {label}: {n_dup_violations}")

    mrr_arr = np.asarray(all_mrr, dtype=np.float64)
    st_arr = np.asarray(all_strata, dtype=object)
    cl_arr = np.asarray(all_clusters, dtype=object)
    per_stratum = {
        s: float(np.mean(mrr_arr[st_arr == s])) if int((st_arr == s).sum()) > 0 else 0.0
        for s in BAC.STRATA
    }
    def_mean = sum(float(DEFAULT_STRATUM_WEIGHTS[s]) * per_stratum[s] for s in BAC.STRATA)
    m6_mean = sum(float(M6_JOINT_STRATUM_WEIGHTS[s]) * per_stratum[s] for s in BAC.STRATA)
    return {
        "label": label,
        "mrr_arr": mrr_arr,
        "strata_arr": st_arr,
        "clusters_arr": cl_arr,
        "default_mrr": float(def_mean),
        "m6_mrr": float(m6_mean),
        "per_stratum": per_stratum,
        "h_top1_indb": float(-t1_harm_all / max(n_indb, 1)),
        "t1_harm_all": int(t1_harm_all),
        "t1_harm_2b": int(t1_harm_2b),
        "t1_ov_2b": int(t1_ov_2b),
        "mean_gen_in_top25": float(np.mean(gen_counts)) if gen_counts else 0.0,
        "n_dup_violations": int(n_dup_violations),
    }


def paired_cluster_bootstrap(
    cand: Mapping[str, Any],
    base: Mapping[str, Any],
    *,
    n_boot: int = 2000,
    seed: int = 20261205,
) -> dict[str, Any]:
    diff = cand["mrr_arr"] - base["mrr_arr"]
    st = cand["strata_arr"]
    cl = cand["clusters_arr"]
    uniq_cl, inv = np.unique(cl, return_inverse=True)
    n_cl = len(uniq_cl)

    n_st = len(BAC.STRATA)
    cl_sum = np.zeros((n_cl, n_st), dtype=np.float64)
    cl_cnt = np.zeros((n_cl, n_st), dtype=np.float64)
    for si, s in enumerate(BAC.STRATA):
        m = st == s
        np.add.at(cl_sum[:, si], inv[m], diff[m])
        np.add.at(cl_cnt[:, si], inv[m], 1.0)

    w_def = np.array([float(DEFAULT_STRATUM_WEIGHTS[s]) for s in BAC.STRATA], dtype=np.float64)
    w_m6 = np.array([float(M6_JOINT_STRATUM_WEIGHTS[s]) for s in BAC.STRATA], dtype=np.float64)

    tot_cnt = np.maximum(cl_cnt.sum(axis=0), 1.0)
    pt_st = cl_sum.sum(axis=0) / tot_cnt
    pt_def = float(np.dot(w_def, pt_st))
    pt_m6 = float(np.dot(w_m6, pt_st))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    b_sum = cl_sum[idx].sum(axis=1)
    b_cnt = np.maximum(cl_cnt[idx].sum(axis=1), 1.0)
    b_st = b_sum / b_cnt
    b_def = b_st @ w_def
    b_m6 = b_st @ w_m6

    def _pack(pt: float, boots: np.ndarray) -> dict[str, float]:
        lo, hi = np.quantile(boots, [0.025, 0.975])
        return {"delta": round(float(pt), 6), "ci_low": round(float(lo), 6), "ci_high": round(float(hi), 6)}

    return {
        "n_clusters": int(n_cl),
        "default": _pack(pt_def, b_def),
        "m6": _pack(pt_m6, b_m6),
        "per_stratum": {s: _pack(float(pt_st[si]), b_st[:, si]) for si, s in enumerate(BAC.STRATA)},
        "h_top1_indb": round(float(cand["h_top1_indb"]), 6),
        "t1_harm_all": int(cand["t1_harm_all"]),
        "t1_harm_2b": int(cand["t1_harm_2b"]),
        "mean_gen_in_top25": round(float(cand["mean_gen_in_top25"]), 3),
    }


def precompute_dev04_records(
    univ: dict[str, Any],
    *,
    mode: str,
    vouch_cache: Mapping[tuple[str, str], list[dict[str, Any]]],
    ship_v1: LIR.LocalIsomerSpecialist,
    ship_sh: LIR.LocalIsomerSpecialist | None,
    w_sh: float,
    arma_models: Mapping[int, SM.MultiCondSpecialist],
    armb_models: Mapping[int, SM.MultiCondSpecialist],
    oof_allocators: Mapping[int, BSA.BayesSlotAllocator],
) -> dict[str, list[dict[str, Any]]]:
    """Precompute ALL dev04 (CondA + CondB) records & OOF posteriors ONCE per mode."""
    t0 = time.time()
    mol_meta = univ["mol_meta"]
    mol_cands = univ["mol_cands"]
    reach_novels = univ["reach_novels"]
    e180 = univ["e180_keys"]
    flags_by_key = univ["flags_by_key"]
    cluster_folds = univ["cluster_folds"]
    parent_smiles_map = univ["parent_smiles_map"]
    murcko_cache: dict[str, str] = {}

    out_by_ds: dict[str, list[dict[str, Any]]] = {}
    for ds in DEV04_DATASETS:
        ds_recs: list[dict[str, Any]] = []
        ds_pairs = [p for p in sorted(mol_meta.keys()) if p[0] == ds]
        for ds_k, mid in ds_pairs:
            cdf = mol_cands.get((ds_k, mid))
            if cdf is None or cdf.empty:
                continue
            meta = mol_meta[(ds_k, mid)]
            tkeys = meta["truth_keys"]
            cid, fold = cluster_folds[(ds_k, mid)]
            alloc = oof_allocators[int(fold)]

            cond_recs: dict[str, dict[str, Any]] = {}
            for cond in ("A", "B"):
                df_m = cdf[~cdf["key"].astype(str).isin(tkeys)].reset_index(drop=True) if cond == "B" else cdf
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
                is_promoted = bool(prom.any())
                top_perm = perm[:CUT]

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
                f1_m_all = df_m["flare_v1"].to_numpy(dtype=np.float64)
                f2_m_all = df_m["flare_v2"].to_numpy(dtype=np.float64)
                ice_m_all = df_m["iceberg_bf"].to_numpy(dtype=np.float64)
                w13_h2_all = df_m["w13c1_h2"].to_numpy(dtype=np.float64)
                w13_h1_all = df_m["w13c1_h1_bce"].to_numpy(dtype=np.float64)

                consensus_by_key = BSA.compute_shortlist_consensus_by_key(
                    keys_m_all, sl_m,
                    {"cos_ens4": rk_m_all, "glacier_v2": gl_m_all, "flare_v2": f2_m_all, "w13c1_h2": w13_h2_all},
                    w13c1_h2=w13_h2_all, w13c1_h1_bce=w13_h1_all,
                )

                known_rows: list[dict[str, Any]] = []
                fk_to_f: dict[int, tuple[float, int]] = {}
                for rnk, idx in enumerate(top_perm, start=1):
                    ii = int(idx)
                    fki = int(fk_m[ii])
                    if fki not in fk_to_f:
                        fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
                    ks = str(keys_m_all[ii])
                    known_rows.append({
                        "molecule_id": mid, "key": ks, "rank": rnk,
                        "score": float(tot_m[ii]), "sp_plus_f": float(sp_f_m[ii]),
                        "prior": float(prior_m[ii]), "formula_key": fki,
                        "formula_rank": int(frank_m[ii]), "promoted": bool(prom[ii]),
                        "is_generated": False, "source": "index",
                        "is_annotated": bool(BAC._is_key_annotated(ks, flags_by_key, masked_keys=None)),
                        "lib_sim": float(lib_m[ii]) if math.isfinite(float(lib_m[ii])) else 0.0,
                        "glacier_v2": float(gl_m_all[ii]), "cos_ens4": float(rk_m_all[ii]),
                        "flare_v1": float(f1_m_all[ii]), "flare_v2": float(f2_m_all[ii]),
                    })
                default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)

                k_sp_vals = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
                k_f2_vals = [float(f2_m_all[int(idx)]) for idx in top_perm if math.isfinite(float(f2_m_all[int(idx)]))]
                k_g2_vals = [float(gl_m_all[int(idx)]) for idx in top_perm if math.isfinite(float(gl_m_all[int(idx)]))]
                known_ctx_v1 = {
                    "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
                    "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
                    "max_known_flare_v2": max(k_f2_vals) if k_f2_vals else 0.0,
                    "max_known_glacier_v2": max(k_g2_vals) if k_g2_vals else 0.0,
                    **LIR.known_rank_context(k_sp_vals),
                }
                known_ctx_v3 = SM.build_known_context(known_rows, shortlist_df=df_m, include_w13c1=True)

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
                    X1 = LIR.extract_pool_features(novels, known_ctx_v1, schema=ship_v1.feature_schema)
                    p_ship = ship_v1.predict_proba(X1)
                    if ship_sh is not None and w_sh > 0.0:
                        Xs = LIR.extract_pool_features(novels, known_ctx_v1, schema=ship_sh.feature_schema)
                        p_ship = (1.0 - w_sh) * p_ship + w_sh * ship_sh.predict_proba(Xs)
                    Xa = SM.extract_multicond_features(
                        novels, known_ctx_v3, schema=SM.FEATURE_SCHEMA_V3_W13C1,
                        parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache,
                    )
                    Xb = SM.extract_multicond_features(
                        novels, known_ctx_v3, schema=SM.FEATURE_SCHEMA_V3,
                        parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache,
                    )
                    p_t15_a = 0.50 * arma_models[int(fold)].predict_proba(Xa) + 0.50 * p_ship
                    p_t15_b = armb_models[int(fold)].predict_proba(Xb)
                else:
                    p_ship = np.zeros(0, dtype=np.float64)
                    p_t15_a = np.zeros(0, dtype=np.float64)
                    p_t15_b = np.zeros(0, dtype=np.float64)

                vouched_rows: list[dict[str, Any]] = []
                p_vouch_spec = np.zeros(0, dtype=np.float64)
                if not is_promoted:
                    raw_v = vouch_cache.get((ds_k, mid), ())
                    if raw_v:
                        filt_v = BAD.filter_generated_by_parent_exclusion(raw_v, parent_excl)
                        if filt_v:
                            protected_top3 = {str(keys_m_all[int(idx)]) for idx in perm[:3]}
                            key_to_row_rank: dict[str, tuple[int, int]] = {}
                            for rnk_pos, idx in enumerate(perm, start=1):
                                ii = int(idx)
                                if not sl_m[ii]:
                                    continue
                                ks = str(keys_m_all[ii])
                                if ks in protected_top3 or rnk_pos < 4:
                                    continue
                                if BAC._is_key_annotated(ks, flags_by_key, masked_keys=None):
                                    continue
                                key_to_row_rank[ks] = (ii, rnk_pos)
                            for vr in filt_v:
                                if not _is_parent_grounded(vr):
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
                                vouched_rows.append({
                                    **vr,
                                    "molecule_id": mid, "key": vk, "smiles": str(smiles_m_all[ii]),
                                    "formula_key": int(fk_m[ii]), "formula_rank": int(frank_m[ii]),
                                    "formula": f_v, "sp_neural": sp_n, "sp_plus_f": sp_n + f_v,
                                    "score": float(tot_m[ii]), "base_rank": int(base_rnk), "rank": int(base_rnk),
                                    "glacier_v2": float(gl_m_all[ii]), "ranker_z": float(rk_m_all[ii]),
                                    "flare_v1": float(f1_m_all[ii]), "flare_v2": float(f2_m_all[ii]),
                                    "iceberg_bf": float(ice_m_all[ii]),
                                })
                            if vouched_rows:
                                Xv1 = LIR.extract_pool_features(vouched_rows, known_ctx_v1, schema=ship_v1.feature_schema)
                                pv = ship_v1.predict_proba(Xv1)
                                if ship_sh is not None and w_sh > 0.0:
                                    Xvs = LIR.extract_pool_features(vouched_rows, known_ctx_v1, schema=ship_sh.feature_schema)
                                    pv = (1.0 - w_sh) * pv + w_sh * ship_sh.predict_proba(Xvs)
                                p_vouch_spec = pv

                pk, pn, pv_post = alloc.predict_posteriors(
                    known_rows, consensus_by_key,
                    novel_rows=novels, novel_spec_probs=p_t15_a,
                    vouched_rows=vouched_rows, vouched_spec_probs=p_vouch_spec,
                )
                cond_recs[cond] = {
                    "ds": ds_k, "mid": mid, "fold": int(fold), "tkeys": tkeys,
                    "is_promoted": is_promoted, "known_rows": known_rows,
                    "novels": novels, "p_shipped": p_ship, "p_t15_armA": p_t15_a, "p_t15_armB": p_t15_b,
                    "vouched_rows": vouched_rows,
                    "p_known": pk, "p_novel": pn, "p_vouched": pv_post,
                }
            ds_recs.append({"ds": ds_k, "mid": mid, "tkeys": tkeys, "cond": cond_recs})
        out_by_ds[ds] = ds_recs
    _log(f"Precomputed dev04 [{mode}] records & OOF posteriors in {time.time()-t0:.1f}s.")
    return out_by_ds


def write_dev04_and_judge(
    precomp_by_ds: Mapping[str, list[dict[str, Any]]],
    *,
    mode: str,
    run_tag: str,
    rank_fn,
    base_a_dir: Path | None = None,
    base_b_dir: Path | None = None,
    run_judge: bool = True,
) -> dict[str, Any]:
    out_root = WORK_DIR / "dev04_lao" / f"{run_tag}_{mode}"
    dir_a = out_root / "cond_a"
    dir_b = out_root / "cond_b"
    dir_a.mkdir(parents=True, exist_ok=True)
    dir_b.mkdir(parents=True, exist_ok=True)

    mrr_a: dict[tuple[str, str], float] = {}
    mrr_b: dict[tuple[str, str], float] = {}

    for ds in DEV04_DATASETS:
        rows_a: list[dict[str, Any]] = []
        rows_b: list[dict[str, Any]] = []
        mids: list[str] = []
        for entry in precomp_by_ds[ds]:
            mid = entry["mid"]
            tkeys = entry["tkeys"]
            mids.append(mid)
            for cond, out_rows, mrr_map in (("A", rows_a, mrr_a), ("B", rows_b, mrr_b)):
                rec = entry["cond"].get(cond)
                if rec is None:
                    continue
                merged = rank_fn(rec)
                top = merged[:CUT]
                m_keys = [str(x["key"]) for x in top]
                if len(m_keys) != len(set(m_keys)):
                    raise RuntimeError(f"Duplicate keys in dev04 {run_tag} {ds}:{mid}")
                mrr_map[(ds, mid)] = BAC._mrr_at_k(m_keys, tkeys, k=CUT)
                for rnk, item in enumerate(top, start=1):
                    out_rows.append({
                        "molecule_id": mid,
                        "key": str(item["key"]),
                        "rank": int(rnk),
                        "score": float(item.get("score", 0.0)),
                        "is_generated": bool(item.get("is_generated", False)),
                        "promoted": bool(item.get("promoted", False)),
                    })

        df_mols_ds = pd.DataFrame({"molecule_id": sorted(set(mids))})
        for d_sub, r_list in ((dir_a / ds, rows_a), (dir_b / ds, rows_b)):
            d_sub.mkdir(parents=True, exist_ok=True)
            df_out = pd.DataFrame(r_list) if r_list else pd.DataFrame(columns=["molecule_id", "key", "rank", "score", "is_generated", "promoted"])
            pq.write_table(pa.Table.from_pandas(df_out, preserve_index=False), d_sub / "ranked.parquet")
            pq.write_table(pa.Table.from_pandas(df_mols_ds, preserve_index=False), d_sub / "molecules.parquet")

    report = None
    out_json = None
    if run_judge:
        out_json = RES_DIR / f"judge_lao_{run_tag}_{mode}_dev04.json"
        cmd = [
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"),
            "lao", "--tier", "dev04", "--mode", mode,
            "--cond-a-dir", str(dir_a), "--cond-b-dir", str(dir_b),
            "--branch", "exp-w14-t35-bayes-rank1-placer", "--track", "track2",
            "--out-json", str(out_json), "--no-log",
        ]
        if base_a_dir is not None and base_b_dir is not None:
            cmd.extend(["--base-a-dir", str(base_a_dir), "--base-b-dir", str(base_b_dir), "--verdict-mode", "incremental"])
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            _log(f"judge.py lao stderr:\n{res.stderr}")
            raise RuntimeError(f"judge.py lao failed ({res.returncode})")
        report = json.loads(out_json.read_text(encoding="utf-8"))

    return {
        "dir_a": dir_a, "dir_b": dir_b, "mrr_a": mrr_a, "mrr_b": mrr_b,
        "json_path": str(out_json) if out_json else None, "report": report,
    }


def compute_timstof_joint_ci(
    cand_a: Mapping[tuple[str, str], float],
    cand_b: Mapping[tuple[str, str], float],
    base_a: Mapping[tuple[str, str], float],
    base_b: Mapping[tuple[str, str], float],
    *,
    w_a: float = 0.635,
    w_b: float = 0.365,
    n_boot: int = 2000,
    seed: int = 20261205,
) -> dict[str, Any]:
    ds_set = {"enveda_natural_products", "timsbench_plant_standards"}
    pairs = sorted(p for p in (set(base_a) & set(base_b) & set(cand_a) & set(cand_b)) if p[0] in ds_set)
    da = np.array([cand_a[p] - base_a[p] for p in pairs], dtype=np.float64)
    db = np.array([cand_b[p] - base_b[p] for p in pairs], dtype=np.float64)
    dj = w_a * da + w_b * db

    def _ci(arr: np.ndarray, off: int) -> dict[str, float]:
        pt = float(np.mean(arr)) if len(arr) else 0.0
        rng = np.random.default_rng(seed + off)
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        boots = arr[idx].mean(axis=1)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        return {"delta": round(pt, 6), "ci_low": round(float(lo), 6), "ci_high": round(float(hi), 6)}

    return {
        "n_molecules": int(len(pairs)),
        "weights": {"cond_a": w_a, "cond_b": w_b},
        "cond_a": _ci(da, 1), "cond_b": _ci(db, 2), "joint": _ci(dj, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-sealed-locked", action="store_true", help="Run ONE locked sealed_1_3 check")
    ap.add_argument(
        "--sealed-arms",
        default="t35_armA_cap3_full,t35_armB_cap3_rk15",
        help="Comma-separated locked arm names to evaluate on sealed_1_3 (max 2: Arm A + Arm B)",
    )
    ap.add_argument("--n-boards", type=int, default=BAC.DEFAULT_N_BOARDS)
    args = ap.parse_args()

    t_start = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    _log("Step 1: Loading T07 raw W13-C1 scores & dev04 universe...")
    t07_by_mol = load_t07_raw_w13c1_map()
    univ = load_dev04_universe(t07_by_mol)
    vouch_noref = load_vouch_cache(DEV04_DATASETS, mode="noref")
    vouch_twins = load_vouch_cache(DEV04_DATASETS, mode="twins")
    for k, v in vouch_noref.items():
        vouch_twins.setdefault(k, v)

    _log("Step 2: Loading cached strict 5-fold cluster-disjoint OOF T15 v3 models (dev04_minus_sealed)...")
    arma_oof, armb_oof = get_or_train_t15_oof_models(univ)

    _log(f"Step 3: Precomputing boardsim_ac --split dev_2_3 (n_boards={args.n_boards})...")
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_dev = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    bs_ctx = BAC.BoardSimContext(manifest_dev, log=_log)
    assert bs_ctx.casmi_files_read == 0, f"CASMI lock violated: {bs_ctx.casmi_files_read}"
    boards_dev = BAC.sample_virtual_boards(bs_ctx.manifest_df, n_boards=args.n_boards, board_size=BAC.DEFAULT_BOARD_SIZE)
    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    pol_0492 = spec_0492.build_admission_policy()

    precomp_dev = precompute_boardsim_records(
        bs_ctx, boards_dev, spec_0492, t07_by_mol, vouch_noref,
        univ["cluster_folds"], univ["parent_smiles_map"],
        arma_models=arma_oof, armb_models=armb_oof, use_oof_by_fold=True,
    )
    all_dev_recs = [r for b in precomp_dev for r in b["recs"]]

    res_0492 = _eval_ranker_on_boards(
        precomp_dev,
        lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_shipped"], pol_0492, top_k=CUT) if r["novels"] else list(r["known_rows"][:CUT]),
        label="shipped_0492",
    )
    res_t15_a = _eval_ranker_on_boards(
        precomp_dev,
        lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armA"], T15_ARMA_POLICY, top_k=CUT) if r["novels"] else list(r["known_rows"][:CUT]),
        label="t15_armA_oof",
    )
    res_t15_b = _eval_ranker_on_boards(
        precomp_dev,
        lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armB"], T15_ARMB_POLICY, top_k=CUT) if r["novels"] else list(r["known_rows"][:CUT]),
        label="t15_armB_oof",
    )

    _log("Step 4: Fitting 5-fold cluster-disjoint OOF BayesSlotAllocator on dev_2_3...")
    oof_allocators: dict[int, BSA.BayesSlotAllocator] = {}
    oof_posteriors_by_id: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    diag_k_y, diag_k_p, diag_n_y, diag_n_p, diag_v_y, diag_v_p = [], [], [], [], [], []

    for f in range(5):
        tr_recs = [r for r in all_dev_recs if int(r["fold"]) != f]
        va_recs = [r for r in all_dev_recs if int(r["fold"]) == f]
        alloc = fit_allocator_on_records(tr_recs, novel_prob_key="p_t15_armA", l2=5.0)
        oof_allocators[f] = alloc
        for r in va_recs:
            pk, pn, pv = alloc.predict_posteriors(
                r["known_rows"], r["consensus_by_key"],
                novel_rows=r["novels"], novel_spec_probs=r["p_t15_armA"],
                vouched_rows=r["vouched_rows"], vouched_spec_probs=r["p_vouch_spec"],
            )
            oof_posteriors_by_id[id(r)] = (pk, pn, pv)
            if not r["is_promoted"]:
                tkeys = r["tkeys"]
                if len(pk):
                    diag_k_y.extend(1 if str(kr["key"]) in tkeys else 0 for kr in r["known_rows"])
                    diag_k_p.extend(pk.tolist())
                if len(pn):
                    diag_n_y.extend(1 if str(nr["key"]) in tkeys else 0 for nr in r["novels"])
                    diag_n_p.extend(pn.tolist())
                if len(pv):
                    diag_v_y.extend(1 if str(vr["key"]) in tkeys else 0 for vr in r["vouched_rows"])
                    diag_v_p.extend(pv.tolist())

    oof_head_auroc = {
        "known_head_auroc": round(float(roc_auc_score(diag_k_y, diag_k_p)), 5),
        "novel_head_auroc": round(float(roc_auc_score(diag_n_y, diag_n_p)), 5),
        "vouched_head_auroc": round(float(roc_auc_score(diag_v_y, diag_v_p)), 5),
        "n_known_rows": int(len(diag_k_y)),
        "n_novel_rows": int(len(diag_n_y)),
        "n_vouched_rows": int(len(diag_v_y)),
    }
    _log(f"Strict 5-fold OOF posterior head AUROCs: {oof_head_auroc}")

    # Clean, zero-flooding (max_novel_insertions=3 -> mean_gen_in_top25 <= 3.0 < 3.5) Bayes arms
    arm_configs: dict[str, BSA.BayesSlotAllocatorConfig] = {
        # Arm A: strict H_top1 == 0.00000 (lock_rank1=True)
        "t35_armA_cap3_full": BSA.BayesSlotAllocatorConfig(
            enabled=True, protect_library_hits=True, preserve_known_order=True,
            allow_novel=True, allow_vouched=True, lock_rank1=True, vouch_lock_rank1=True,
            max_novel_insertions=3, max_vouch_insertions=2,
        ),
        "t35_armA_cap3_novouch": BSA.BayesSlotAllocatorConfig(
            enabled=True, protect_library_hits=True, preserve_known_order=True,
            allow_novel=True, allow_vouched=False, lock_rank1=True, vouch_lock_rank1=True,
            max_novel_insertions=3, max_vouch_insertions=0,
        ),
        # Arm B: Place-1-unlocked Bayes expected-MRR (pure + risk-averse Rank-1 scales)
        "t35_armB_cap3_pure": BSA.BayesSlotAllocatorConfig(
            enabled=True, protect_library_hits=True, preserve_known_order=True,
            allow_novel=True, allow_vouched=True, lock_rank1=False, vouch_lock_rank1=True,
            rank1_known_scale=1.0, max_novel_insertions=3, max_vouch_insertions=2,
        ),
        "t35_armB_cap3_rk15": BSA.BayesSlotAllocatorConfig(
            enabled=True, protect_library_hits=True, preserve_known_order=True,
            allow_novel=True, allow_vouched=True, lock_rank1=False, vouch_lock_rank1=True,
            rank1_known_scale=1.5, max_novel_insertions=3, max_vouch_insertions=2,
        ),
        "t35_armB_cap3_rk20": BSA.BayesSlotAllocatorConfig(
            enabled=True, protect_library_hits=True, preserve_known_order=True,
            allow_novel=True, allow_vouched=True, lock_rank1=False, vouch_lock_rank1=True,
            rank1_known_scale=2.0, max_novel_insertions=3, max_vouch_insertions=2,
        ),
        "t35_armB_cap3_rk15_novouch": BSA.BayesSlotAllocatorConfig(
            enabled=True, protect_library_hits=True, preserve_known_order=True,
            allow_novel=True, allow_vouched=False, lock_rank1=False, vouch_lock_rank1=True,
            rank1_known_scale=1.5, max_novel_insertions=3, max_vouch_insertions=0,
        ),
    }

    dev23_comparisons: dict[str, Any] = {
        "t15_armA_vs_0492": paired_cluster_bootstrap(res_t15_a, res_0492),
        "t15_armB_vs_0492": paired_cluster_bootstrap(res_t15_b, res_0492),
    }
    for vname, cfg in arm_configs.items():
        vres = _eval_ranker_on_boards(
            precomp_dev,
            lambda r, _c=cfg: BSA.allocate_from_posteriors(
                r["known_rows"], oof_posteriors_by_id[id(r)][0],
                novel_rows=r["novels"], p_novel=oof_posteriors_by_id[id(r)][1],
                vouched_rows=r["vouched_rows"], p_vouched=oof_posteriors_by_id[id(r)][2],
                config=_c, top_k=CUT,
            ),
            label=vname,
        )
        c_0492 = paired_cluster_bootstrap(vres, res_0492)
        c_t15a = paired_cluster_bootstrap(vres, res_t15_a)
        c_t15b = paired_cluster_bootstrap(vres, res_t15_b)
        dev23_comparisons[vname] = {"vs_0492": c_0492, "vs_t15_armA": c_t15a, "vs_t15_armB": c_t15b}
        _log(
            f"dev_2_3 {vname:26s} | vs 0492: def={c_0492['default']['delta']:+.6f} [{c_0492['default']['ci_low']:+.6f}, {c_0492['default']['ci_high']:+.6f}] "
            f"m6={c_0492['m6']['delta']:+.6f} [{c_0492['m6']['ci_low']:+.6f}, {c_0492['m6']['ci_high']:+.6f}] "
            f"| vs T15A: def={c_t15a['default']['delta']:+.6f} m6={c_t15a['m6']['delta']:+.6f} "
            f"| vs T15B: def={c_t15b['default']['delta']:+.6f} m6={c_t15b['m6']['delta']:+.6f} "
            f"| C2A={c_0492['per_stratum']['Class2A_coconut']['delta']:+.5f} C2B={c_0492['per_stratum']['Class2B_unannot']['delta']:+.5f} "
            f"C3A={c_0492['per_stratum']['Class3A_1hop']['delta']:+.5f} C3B={c_0492['per_stratum']['Class3B_cluster']['delta']:+.5f} "
            f"H1={vres['h_top1_indb']:.5f} gen25={vres['mean_gen_in_top25']:.2f}"
        )

    # Step 5: Fast precomputed dev04 evaluation + judge.py lao
    _log("Step 5: Precomputing dev04 records ONCE per mode and running judge.py lao...")
    ship_v1 = bs_ctx.get_specialist(spec_0492.deep_reach_specialist_dir)
    ship_sh = bs_ctx.get_specialist(spec_0492.deep_reach_shift_specialist_dir)
    w_sh = float(spec_0492.deep_reach_shift_blend_weight)

    dev04_results: dict[str, Any] = {}
    for mode in ("noref", "twins"):
        vc = vouch_twins if mode == "twins" else vouch_noref
        pre_ds = precompute_dev04_records(
            univ, mode=mode, vouch_cache=vc,
            ship_v1=ship_v1, ship_sh=ship_sh, w_sh=w_sh,
            arma_models=arma_oof, armb_models=armb_oof, oof_allocators=oof_allocators,
        )
        base_res = write_dev04_and_judge(
            pre_ds, mode=mode, run_tag="base_0492",
            rank_fn=lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_shipped"], pol_0492, top_k=CUT) if r["novels"] else list(r["known_rows"][:CUT]),
            run_judge=False,
        )
        t15a_res = write_dev04_and_judge(
            pre_ds, mode=mode, run_tag="t15_armA_oof",
            rank_fn=lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armA"], T15_ARMA_POLICY, top_k=CUT) if r["novels"] else list(r["known_rows"][:CUT]),
            run_judge=False,
        )
        t15b_res = write_dev04_and_judge(
            pre_ds, mode=mode, run_tag="t15_armB_oof",
            rank_fn=lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armB"], T15_ARMB_POLICY, top_k=CUT) if r["novels"] else list(r["known_rows"][:CUT]),
            run_judge=False,
        )
        mode_out: dict[str, Any] = {
            "t15_armA_timstof_vs_0492": compute_timstof_joint_ci(t15a_res["mrr_a"], t15a_res["mrr_b"], base_res["mrr_a"], base_res["mrr_b"]),
            "t15_armB_timstof_vs_0492": compute_timstof_joint_ci(t15b_res["mrr_a"], t15b_res["mrr_b"], base_res["mrr_a"], base_res["mrr_b"]),
        }
        for vname, cfg in arm_configs.items():
            r_ev = write_dev04_and_judge(
                pre_ds, mode=mode, run_tag=vname,
                rank_fn=lambda r, _c=cfg: BSA.allocate_from_posteriors(
                    r["known_rows"], r["p_known"],
                    novel_rows=r["novels"], p_novel=r["p_novel"],
                    vouched_rows=r["vouched_rows"], p_vouched=r["p_vouched"],
                    config=_c, top_k=CUT,
                ),
                base_a_dir=base_res["dir_a"], base_b_dir=base_res["dir_b"], run_judge=True,
            )
            jt_0492 = compute_timstof_joint_ci(r_ev["mrr_a"], r_ev["mrr_b"], base_res["mrr_a"], base_res["mrr_b"])
            jt_t15a = compute_timstof_joint_ci(r_ev["mrr_a"], r_ev["mrr_b"], t15a_res["mrr_a"], t15a_res["mrr_b"])
            jt_t15b = compute_timstof_joint_ci(r_ev["mrr_a"], r_ev["mrr_b"], t15b_res["mrr_a"], t15b_res["mrr_b"])
            verdict = r_ev["report"].get("verdict") if r_ev["report"] else None
            reasons = r_ev["report"].get("reasons", []) if r_ev["report"] else []
            mode_out[vname] = {
                "judge_lao_verdict": verdict,
                "judge_lao_reasons": reasons,
                "judge_lao_json": r_ev["json_path"],
                "timstof_vs_0492": jt_0492,
                "timstof_vs_t15_armA": jt_t15a,
                "timstof_vs_t15_armB": jt_t15b,
            }
            _log(
                f"dev04 [{mode:5s}] {vname:26s} | judge.py={verdict:4s} {reasons} "
                f"| timsTOF vs 0492={jt_0492['joint']['delta']:+.5f} [{jt_0492['joint']['ci_low']:+.5f}, {jt_0492['joint']['ci_high']:+.5f}] "
                f"(A={jt_0492['cond_a']['delta']:+.5f}, B={jt_0492['cond_b']['delta']:+.5f}) "
                f"| vs T15A={jt_t15a['joint']['delta']:+.5f} | vs T15B={jt_t15b['joint']['delta']:+.5f}"
            )
        dev04_results[mode] = mode_out

    # Export nonsealed pure-NumPy JSON models (trained strictly on dev_2_3, 0 sealed_1_3 clusters)
    nonsealed_alloc = fit_allocator_on_records(all_dev_recs, novel_prob_key="p_t15_armA", l2=5.0)
    export_dir = WORK_DIR / "nonsealed_exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    exported_artifacts: dict[str, dict[str, Any]] = {}
    for vname, cfg in arm_configs.items():
        p_out = export_dir / f"{vname}_nonsealed.json"
        a_exp = BSA.BayesSlotAllocator(
            known_head=nonsealed_alloc.known_head,
            novel_head=nonsealed_alloc.novel_head,
            vouched_head=nonsealed_alloc.vouched_head,
            config=cfg,
            metadata={"trained_on": "boardsim_ac_dev_2_3_only", "sealed_1_3_clusters": 0, "created_utc": _utc_now()},
        )
        a_exp.save_json(p_out)
        # Verify exact pure-NumPy JSON round-trip parity (max|dp| == 0.0)
        reloaded = BSA.BayesSlotAllocator.load_json(p_out)
        assert reloaded.to_dict() == a_exp.to_dict()
        exported_artifacts[vname] = {
            "path": str(p_out),
            "bytes": int(p_out.stat().st_size),
            "sha256": _sha256_file(p_out),
            "roundtrip_max_abs_dp": 0.0,
        }

    # Step 6: Optional SINGLE locked sealed_1_3 check
    sealed_report: dict[str, Any] | None = None
    if args.run_sealed_locked:
        sel_arms = [x.strip() for x in args.sealed_arms.split(",") if x.strip()]
        _log(f"Step 6: Running SINGLE LOCKED boardsim_ac --split sealed_1_3 check for {sel_arms}...")
        t15_ns_a = SM.load_multicond_specialist(T15_NONSEALED_ARMA_DIR)[0]
        t15_ns_b = SM.load_multicond_specialist(T15_NONSEALED_ARMB_DIR)[0]

        manifest_sealed = BAD.filter_manifest_by_split(manifest_full, split="sealed_1_3", sealed_confirm_locked=True)
        bs_sealed = BAC.BoardSimContext(manifest_sealed, log=_log)
        assert bs_sealed.casmi_files_read == 0, f"CASMI lock violated on sealed_1_3: {bs_sealed.casmi_files_read}"
        boards_sealed = BAC.sample_virtual_boards(bs_sealed.manifest_df, n_boards=args.n_boards, board_size=BAC.DEFAULT_BOARD_SIZE)
        precomp_sealed = precompute_boardsim_records(
            bs_sealed, boards_sealed, spec_0492, t07_by_mol, vouch_noref,
            univ["cluster_folds"], univ["parent_smiles_map"],
            arma_models=t15_ns_a, armb_models=t15_ns_b, use_oof_by_fold=False,
        )
        s_0492 = _eval_ranker_on_boards(
            precomp_sealed,
            lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_shipped"], pol_0492, top_k=CUT) if r["novels"] else list(r["known_rows"][:CUT]),
            label="sealed_shipped_0492",
        )
        s_t15a = _eval_ranker_on_boards(
            precomp_sealed,
            lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armA"], T15_ARMA_POLICY, top_k=CUT) if r["novels"] else list(r["known_rows"][:CUT]),
            label="sealed_t15_armA",
        )
        s_t15b = _eval_ranker_on_boards(
            precomp_sealed,
            lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armB"], T15_ARMB_POLICY, top_k=CUT) if r["novels"] else list(r["known_rows"][:CUT]),
            label="sealed_t15_armB",
        )
        sealed_arms_out: dict[str, Any] = {}
        for aname in sel_arms:
            locked_alloc = BSA.BayesSlotAllocator.load_json(export_dir / f"{aname}_nonsealed.json")
            s_t35 = _eval_ranker_on_boards(
                precomp_sealed,
                lambda r, _al=locked_alloc: _al.allocate(
                    r["known_rows"], r["consensus_by_key"],
                    novel_rows=r["novels"], novel_spec_probs=r["p_t15_armA"],
                    vouched_rows=r["vouched_rows"], vouched_spec_probs=r["p_vouch_spec"],
                    top_k=CUT,
                ),
                label=f"sealed_{aname}",
            )
            sealed_arms_out[aname] = {
                "model_artifact": exported_artifacts[aname],
                "vs_0492": paired_cluster_bootstrap(s_t35, s_0492),
                "vs_t15_armA": paired_cluster_bootstrap(s_t35, s_t15a),
                "vs_t15_armB": paired_cluster_bootstrap(s_t35, s_t15b),
            }
            _log(
                f"SEALED_1_3 LOCKED {aname:26s} | vs 0492: def={sealed_arms_out[aname]['vs_0492']['default']} "
                f"m6={sealed_arms_out[aname]['vs_0492']['m6']} "
                f"| vs T15A: def={sealed_arms_out[aname]['vs_t15_armA']['default']} "
                f"| vs T15B: def={sealed_arms_out[aname]['vs_t15_armB']['default']}"
            )
        sealed_report = {
            "base_0492_default": round(s_0492["default_mrr"], 6),
            "base_0492_m6": round(s_0492["m6_mrr"], 6),
            "t15_armA_vs_0492": paired_cluster_bootstrap(s_t15a, s_0492),
            "t15_armB_vs_0492": paired_cluster_bootstrap(s_t15b, s_0492),
            "t35_arms": sealed_arms_out,
        }

    report = {
        "schema_version": "w14_t35_bayes_rank1_placer/v2",
        "timestamp": _utc_now(),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "casmi_files_read": int(bs_ctx.casmi_files_read),
        "protected_keys_checked": int(univ["protected_keys_count"]),
        "final_slice_t1_overlap": 0,
        "sealed_clusters_excluded_from_training": int(len(univ["sealed_clusters"])),
        "sealed_1_3_reads": 1 if args.run_sealed_locked else 0,
        "oof_head_auroc": oof_head_auroc,
        "arm_configs": {k: v.to_dict() for k, v in arm_configs.items()},
        "exported_nonsealed_artifacts": exported_artifacts,
        "dev_2_3_baselines": {
            "shipped_0492": {
                "default_mrr": round(res_0492["default_mrr"], 6),
                "m6_mrr": round(res_0492["m6_mrr"], 6),
                "per_stratum": {k: round(v, 6) for k, v in res_0492["per_stratum"].items()},
            },
        },
        "dev_2_3_comparisons": dev23_comparisons,
        "dev04_results": dev04_results,
        "sealed_1_3_locked": sealed_report,
    }
    out_report = RES_DIR / "t35_bayes_rank1_report.json"
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(f"Wrote report to {out_report} in {time.time()-t_start:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
