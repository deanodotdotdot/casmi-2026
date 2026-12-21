"""Part 2 — Stage 1 Benchmark: Same-Formula Regioisomer Generator Reach on Full NP04 Unseen (N = 980).

STRICT RULES:
  - Dev folds 0-4 ONLY (`enveda_natural_products`, `timsbench_plant_standards`, `public_natural_products`,
    `trained_on == False`). ZERO reads of CASMI 2022 transfer or CASMI 2017.
  - Strict zero leakage under Condition (B) Answer Deleted (`noref` and `nolib`):
    * Delete `is_ans == True` and recompute exact Wave D + S4 rankings on remaining candidates.
    * Seed generator ONLY with remaining Top-K known SMILES and their formula_keys.
    * Exclude `(all_index_keys_for_seed_formulas - {deleted_ans_key})` so the deleted answer behaves
      identically to a real Class-3 molecule absent from the 93M isomer index.
  - Writes ONLY to `/home/dean/mass-spec-exp-regio-gen/build/regio_gen/`.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any

WORKTREE_ROOT = Path("/home/dean/mass-spec-exp-regio-gen")
sys.path.insert(0, str(WORKTREE_ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.formula import rules as frules
from pipeline.formula_to_isomer import regio_gen as RG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import (
    combiner,
    meta_reranker as MR,
    score,
    scorers,
    spectral_combiner_v2 as scv2,
    stage,
)
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS

# Read-only cached Wave D + S4 inputs (dev folds 0-4 only)
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
DEV_CANDS = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_candidates.parquet")
DEV_SPECTRA = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_spectra.parquet")
FLARE_V1_SCORES = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/dev_unseen_flare_scores.parquet")
FLARE_V2_SCORES = Path("/home/dean/mass-spec-exp-flare-v2/build/flare_v2/dev_scores/flare_v2_main/dev_unseen_flare_v2_ema.parquet")
ICEBERG_SCORES = Path("/home/dean/mass-spec-exp-iceberg-timstof/build/iceberg_timstof/dev_scores/iceberg_timstof_v1/dev_unseen_iceberg_contr_best.parquet")
FORENSIC_DIR = Path("/home/dean/mass-spec-exp-forensic-0cu/build/forensic_0cu")
COMBINER_V2_JSON = WORKTREE_ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"
EVAL_RUNS = INPUTS / "evaluation_runs"
INDEX_DIR = INPUTS / "formula_to_isomer" / "index"

OUT_DIR = WORKTREE_ROOT / "build" / "regio_gen"

ALL_DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
DEV_FOLDS: frozenset[str] = frozenset({"0", "1", "2", "3", "4"})
ENS4_SET = "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"
CUT = 25


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_no_casmi(names) -> None:
    bad = [x for x in names if "casmi" in str(x).lower()]
    if bad:
        raise SystemExit(f"STRICT CASMI LOCK VIOLATED: {bad}")


def compute_dense_formula_rank(mol_arr: np.ndarray, frank: np.ndarray, n_mol: int) -> np.ndarray:
    out = np.zeros(len(mol_arr), dtype=np.int64)
    if len(mol_arr) == 0:
        return out
    order = np.lexsort((frank, mol_arr))
    ms = mol_arr[order]
    fs = frank[order]
    seg = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1]])
    ends = np.r_[seg[1:], len(order)]
    for a, b in zip(seg.tolist(), ends.tolist()):
        idxs = order[a:b]
        f_sub = fs[a:b]
        is_new = np.r_[True, f_sub[1:] != f_sub[:-1]]
        out[idxs] = np.cumsum(is_new)
    return out


def load_np_packs() -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    assert_no_casmi(NP_DATASETS)
    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    assert_no_casmi(meta["dataset"].unique().tolist())

    sp = pq.read_table(DEV_SPECTRA, columns=["molecule_id", "adduct"]).to_pandas()
    ads_by = sp.groupby("molecule_id")["adduct"].agg(list).to_dict()
    meta["regime"] = [MR.classify_regime(ads_by.get(m, ())) for m in meta["molecule_id"].tolist()]

    dev_cands = pq.read_table(DEV_CANDS, columns=["molecule_id", "key", "orig_row", "smiles"]).to_pandas()
    rk4 = pq.read_table(FORENSIC_DIR / "ranker_4ckpt_dev.parquet").to_pandas()
    g2r = pq.read_table(FORENSIC_DIR / "glacier_v2_rich_dev.parquet").to_pandas()
    fv2 = pq.read_table(FORENSIC_DIR / "frag_v2_dev.parquet").to_pandas()
    f3 = pq.read_table(FORENSIC_DIR / "fix3_formula_llr_dev.parquet").to_pandas()
    fl1 = pq.read_table(FLARE_V1_SCORES, columns=["flare_score"]).to_pandas()
    fl2 = pq.read_table(FLARE_V2_SCORES, columns=["flare_score_fe"]).to_pandas()
    ice = pq.read_table(ICEBERG_SCORES, columns=["iceberg_hybrid"]).to_pandas()

    cv2_cfg, _ = scv2.load_config(COMBINER_V2_JSON)
    w_ship = combiner.resolve(ENS4_SET)
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    excl_keys = score.load_excluded_keys(FORENSIC_DIR / "e180_only_keys.npy")
    idx_obj = Index(INDEX_DIR)

    packs: dict[str, dict[str, Any]] = {}
    off = 0
    for ds in ALL_DEV_DATASETS:
        df = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
        n = len(df)
        sl = slice(off, off + n)
        off += n
        if ds not in NP_DATASETS:
            continue
        c_sl = dev_cands.iloc[sl].reset_index(drop=True)
        assert df["molecule_id"].equals(c_sl["molecule_id"]), f"molecule_id mismatch in {ds}"
        assert df["key"].equals(c_sl["key"]), f"key mismatch in {ds}"
        assert df["orig_row"].equals(c_sl["orig_row"]), f"orig_row mismatch in {ds}"

        sub_meta = meta[meta["dataset"] == ds].copy().reset_index(drop=True)
        mols = sorted(df["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
        n_mol = len(mols)

        keys_pa = pa.array(df["key"].astype(str).tolist(), type=pa.string())
        key_index = ref.key_index(keys_pa)
        e180_mask = score.mask_excluded_keys(keys_pa, excl_keys)
        spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        spec = stage.read_spectra(spec_p, mols)

        lib_data: dict[str, dict[str, np.ndarray]] = {}
        for hk in ("noref", "twins"):
            hide_p = EVAL_RUNS / ds / "up_to_3_spectra" / f"hide_{hk}.parquet"
            hidden, _ = stage.read_hide(hide_p, mols, ref)
            l_hg, _, _, _ = stage.library_matches(
                ref,
                mol_arr,
                key_index,
                spec,
                hidden,
                log=lambda *a: None,
                metric="entropy",
                cross_adduct=True,
                min_matched_peaks=2,
                per_candidate_min_matched=np.where(e180_mask, 4, 2).astype(np.int64),
            )
            lib_data[hk] = {
                "hg_sim": l_hg,
                "hg_cut": np.where(e180_mask, 0.90, 0.70),
            }

        # Load pmid_count + patent_count for answer rows directly from memory-mapped isomer index
        ans_rows_idx = np.flatnonzero(df["is_answer"].to_numpy(bool))
        ans_mids = df["molecule_id"].to_numpy(object)[ans_rows_idx]
        ans_keys = df["key"].to_numpy(object)[ans_rows_idx]
        ans_fks = df["formula_key"].to_numpy(np.uint64)[ans_rows_idx]
        ans_pop_map: dict[str, tuple[int, int]] = {}
        for mid_v, k_v, fk_v in zip(ans_mids.tolist(), ans_keys.tolist(), ans_fks.tolist()):
            sub = idx_obj.entries(int(fk_v))
            pm, pa_c = 0, 0
            if sub.num_rows > 0:
                ks = sub.column("key").to_pylist()
                try:
                    j_pos = ks.index(str(k_v))
                    pm = int(sub.column("pmid_count")[j_pos].as_py() or 0)
                    pa_c = int(sub.column("patent_count")[j_pos].as_py() or 0)
                except ValueError:
                    pass
            ans_pop_map[str(mid_v)] = (pm, pa_c)

        reg_map = dict(zip(sub_meta["molecule_id"], sub_meta["regime"]))
        fold_map = dict(zip(sub_meta["molecule_id"], sub_meta["fold"].astype(str)))

        fk = df["formula_key"].to_numpy(np.uint64)
        fk_counts = frules.unpack_keys(fk)
        fk_masses = frules.mass_of(fk_counts)

        packs[ds] = {
            "mols": mols,
            "mol_arr": mol_arr,
            "n_mol": n_mol,
            "in_shortlist": df["in_shortlist"].to_numpy(bool),
            "prior": df["prior"].to_numpy(np.float64),
            "fllr_f3": f3["fix3_formula_llr"].iloc[sl].to_numpy(np.float64),
            "fk": fk,
            "fk_masses": fk_masses,
            "frank": df["formula_rank"].to_numpy(np.int64),
            "is_ans": df["is_answer"].to_numpy(bool),
            "smiles": c_sl["smiles"].to_numpy(dtype=object),
            "keys": df["key"].to_numpy(dtype=object),
            "cos_zmean": rk4["cos_ens4_zscore_mean"].iloc[sl].to_numpy(np.float64),
            "rk_parts": [
                rk4["cos_A_ema"].iloc[sl].to_numpy(np.float64),
                rk4["cos_B_ema"].iloc[sl].to_numpy(np.float64),
                rk4["cos_sim67"].iloc[sl].to_numpy(np.float64),
                rk4["cos_final30B"].iloc[sl].to_numpy(np.float64),
            ],
            "g2_hyb": g2r["g2_hybrid"].iloc[sl].to_numpy(np.float64),
            "f1": fl1["flare_score"].iloc[sl].to_numpy(np.float64),
            "f2": fl2["flare_score_fe"].iloc[sl].to_numpy(np.float64),
            "ic": ice["iceberg_hybrid"].iloc[sl].to_numpy(np.float64),
            "frag_v2": fv2["raw_frag_v2"].iloc[sl].to_numpy(np.float64),
            "loss_v2": fv2["raw_loss_v2"].iloc[sl].to_numpy(np.float64),
            "ana": df["raw_ana"].to_numpy(np.float64),
            "regimes": [reg_map[m] for m in mols],
            "mol_folds": np.array([fold_map[m] for m in mols], dtype=object),
            "lib": lib_data,
            "ans_pop_map": ans_pop_map,
        }
    return meta, packs, cv2_cfg, w_ship


def score_s4_subset(pk: dict[str, Any], cv2_cfg: dict[str, Any], w_ship: dict[str, Any], keep_mask: np.ndarray) -> dict[str, Any]:
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), max(0.0, float(w_ship["l"])), float(w_ship["an"])

    idx_keep = np.flatnonzero(keep_mask)
    mol_k = pk["mol_arr"][idx_keep]
    n_mol = pk["n_mol"]
    in_sh_k = pk["in_shortlist"][idx_keep]
    short_k = np.flatnonzero(in_sh_k)
    frank_k = pk["frank"][idx_keep]
    dense_frank_k = compute_dense_formula_rank(mol_k, frank_k, n_mol)

    parts_k = [p[idx_keep] for p in pk["rk_parts"]]
    rk_z = scorers.combine_checkpoint_cosines(parts_k, mol_k, mode="zscore_mean")
    prior_k = pk["prior"][idx_keep]
    fllr_k = pk["fllr_f3"][idx_keep]
    gl_k = pk["g2_hyb"][idx_keep]
    f1_k = pk["f1"][idx_keep]
    f2_k = pk["f2"][idx_keep]
    ic_k = pk["ic"][idx_keep]
    frag_k = pk["frag_v2"][idx_keep]
    loss_k = pk["loss_v2"][idx_keep]
    ana_k = pk["ana"][idx_keep]

    fla_k = f_w * frag_k + l_w * loss_k + an_w * ana_k
    base_anchor = b_w * np.nan_to_num(rk_z[short_k], nan=0.0) + np.where(
        np.isfinite(gl_k[short_k]), c_w * gl_k[short_k], 0.0
    )
    new_sp, _ = scv2.apply_combiner(
        cv2_cfg,
        mol_k,
        short_k,
        n_mol,
        {
            "ranker": rk_z[short_k],
            "glacier": gl_k[short_k],
            "flare_v1": f1_k[short_k],
            "flare_v2": f2_k[short_k],
            "iceberg": ic_k[short_k],
        },
        base_anchor,
        pk["regimes"],
    )
    sp_sl = fla_k[short_k] + new_sp
    tot_k = prior_k + a_w * fllr_k + b_w * np.nan_to_num(rk_z, nan=0.0)
    tot_k[short_k] = prior_k[short_k] + a_w * fllr_k[short_k] + sp_sl

    return {
        "idx_keep": idx_keep,
        "mol_k": mol_k,
        "in_sh_k": in_sh_k,
        "tot_k": tot_k,
        "dense_frank_k": dense_frank_k,
        "rk_z": rk_z,
    }


def rank_subset(pk: dict[str, Any], scored: dict[str, Any], *, lib_mode: str) -> tuple[np.ndarray, np.ndarray]:
    idx_keep = scored["idx_keep"]
    if lib_mode == "nolib":
        lib_v = None
        cut_v: float | np.ndarray = 0.70
    else:
        ld = pk["lib"][lib_mode]
        lib_v = ld["hg_sim"][idx_keep]
        cut_v = ld["hg_cut"][idx_keep]
    perm, promoted = score.order(
        scored["mol_k"],
        np.nan_to_num(scored["tot_k"], nan=-1e9),
        scored["dense_frank_k"],
        lib_v,
        cut_v,
    )
    return perm, promoted


def verify_parity(meta: pd.DataFrame, packs: dict[str, dict[str, Any]], cv2_cfg: dict[str, Any], w_ship: dict[str, Any]) -> dict[str, Any]:
    log("=== STEP 0: Wave D + S4 Parity Check on Unseen NP04 (Dev Folds 0-4) ===")
    rr_by_mode: dict[str, dict[str, float]] = {"nolib": {}, "noref": {}, "twins": {}}
    pl_by_mode: dict[str, dict[str, float]] = {"nolib": {}, "noref": {}, "twins": {}}
    for ds in NP_DATASETS:
        pk = packs[ds]
        sc = score_s4_subset(pk, cv2_cfg, w_ship, np.ones(len(pk["mol_arr"]), dtype=bool))
        max_z = float(np.nanmax(np.abs(sc["rk_z"] - pk["cos_zmean"])))
        assert max_z < 1e-12, f"{ds} zscore_mean parity mismatch: {max_z}"
        for mode in ("nolib", "noref", "twins"):
            perm, _ = rank_subset(pk, sc, lib_mode=mode)
            pm = sc["mol_k"][perm]
            starts = np.searchsorted(pm, np.arange(pk["n_mol"]))
            ends = np.r_[starts[1:], len(perm)]
            is_ans = pk["is_ans"]
            for mi, mid in enumerate(pk["mols"]):
                a, b = int(starts[mi]), int(ends[mi])
                pl = np.nan
                for k_i, r in enumerate(perm[a : min(b, a + CUT)]):
                    if is_ans[r]:
                        pl = float(k_i + 1)
                        break
                pl_by_mode[mode][mid] = pl
                rr_by_mode[mode][mid] = 1.0 / pl if np.isfinite(pl) else 0.0

    is_dev04 = meta["fold"].astype(str).isin(DEV_FOLDS)
    is_np = meta["dataset"].isin(NP_DATASETS)
    slices = [
        ("np_folds_0_4", is_np & is_dev04),
        ("enveda_0_4", (meta["dataset"] == "enveda_natural_products") & is_dev04),
        ("timsbench", (meta["dataset"] == "timsbench_plant_standards") & is_dev04),
        ("public_np_0_4", (meta["dataset"] == "public_natural_products") & is_dev04),
    ]
    out: dict[str, Any] = {}
    for mode in ("nolib", "noref", "twins"):
        s_rr = pd.Series(rr_by_mode[mode]).reindex(meta["molecule_id"]).fillna(0.0)
        s_pl = pd.Series(pl_by_mode[mode]).reindex(meta["molecule_id"])
        out[mode] = {}
        for sname, m in slices:
            mids = meta.loc[m, "molecule_id"].tolist()
            vals = s_rr.loc[mids].to_numpy(np.float64)
            pls = s_pl.loc[mids].to_numpy(np.float64)
            out[mode][sname] = {
                "n": int(len(vals)),
                "mrr25": round(float(vals.mean()), 4),
                "top1": int((pls == 1).sum()),
            }
            log(f"  {mode:6s} {sname:15s} (n={len(vals):4d}): MRR@25={vals.mean():.4f} | Top1={(pls == 1).sum():4d}")

    assert abs(out["nolib"]["np_folds_0_4"]["mrr25"] - 0.7532) <= 0.0002
    assert abs(out["noref"]["np_folds_0_4"]["mrr25"] - 0.6666) <= 0.0002
    assert abs(out["noref"]["enveda_0_4"]["mrr25"] - 0.7916) <= 0.0002
    assert out["noref"]["np_folds_0_4"]["top1"] == 549
    assert out["noref"]["enveda_0_4"]["top1"] == 114
    log("  PARITY PASSED (exact match to 0.6666 noref / 0.7532 nolib).")
    return out


# ----------------------------------------------------------------------------------- Worker for parallel generation

_WORKER_IDX: Index | None = None
_WORKER_FK_CACHE: dict[int, frozenset[str]] = {}


def _init_worker(index_path: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    global _WORKER_IDX, _WORKER_FK_CACHE
    _WORKER_IDX = Index(index_path)
    _WORKER_FK_CACHE = {}


def _known_keys_for_fks(fks: set[int]) -> set[str]:
    assert _WORKER_IDX is not None
    out: set[str] = set()
    for fk in fks:
        cached = _WORKER_FK_CACHE.get(fk)
        if cached is None:
            a, b = _WORKER_IDX.span(fk)
            cached = frozenset(_WORKER_IDX.table.slice(a, b - a).column("key").to_pylist()) if b > a else frozenset()
            if len(_WORKER_FK_CACHE) > 256:
                _WORKER_FK_CACHE.clear()
            _WORKER_FK_CACHE[fk] = cached
        out.update(cached)
    return out


def _eval_one_task(task: dict[str, Any]) -> dict[str, Any]:
    """Run Condition (B) generation for one (molecule, mode) seed list (strict zero leakage)."""
    from rdkit import Chem
    from pipeline.formula_to_isomer import structures

    task_id = task["task_id"]
    seeds_raw = task["seeds_top10"]  # list of (smiles, fk, rank, score)
    true_key = task["true_key"]
    true_plain_ik14 = task["true_plain_ik14"]
    seeds = [RG.SeedCandidate(smiles=s, formula_key=int(fk), rank=int(r), score=float(sc)) for s, fk, r, sc in seeds_raw]

    fks_5 = {s.formula_key for s in seeds[:5]}
    fks_10 = {s.formula_key for s in seeds[:10]}
    excl_5 = _known_keys_for_fks(fks_5)
    excl_5.discard(true_key)  # deleted answer behaves identically to an absent Class-3 structure!
    excl_10 = _known_keys_for_fks(fks_10)
    excl_10.discard(true_key)

    # 1. Fast two-stage K_seed = 5 (plain_ik14, uncapped -> feeds ens4_AB_ema before verify_exact_keys)
    t0 = time.perf_counter()
    cands_k5_fast = RG.generate_from_seeds(
        seeds[:5],
        exclude_keys=excl_5,
        max_candidates=None,
        key_mode="plain_ik14",
    )
    dt_k5_fast = time.perf_counter() - t0

    # 2. Standalone exact-key K_seed = 5 (production caps: pre_key_cap=350, max_candidates=300)
    t1 = time.perf_counter()
    cands_k5_exact = RG.generate_from_seeds(
        seeds[:5],
        exclude_keys=excl_5,
        key_mode="exact",
    )
    dt_k5_exact = time.perf_counter() - t1

    # 3. Fast K_seed = 10 uncapped (for K=1, 3, 5, 10 scaling curve)
    t2 = time.perf_counter()
    cands_k10_fast = RG.generate_from_seeds(
        seeds[:10],
        exclude_keys=excl_10,
        max_candidates=None,
        key_mode="plain_ik14",
    )
    dt_k10_fast = time.perf_counter() - t2

    # Verify exact competition_key matches strictly (zero plain_ik14 false positives!)
    match_iks = {true_key}
    if true_plain_ik14:
        match_iks.add(true_plain_ik14)

    hit_k5_exact_info = None
    for idx_c, c in enumerate(cands_k5_exact):
        if c.competition_key == true_key:
            hit_k5_exact_info = {
                "rank_in_gen": idx_c + 1,
                "families": list(c.families),
                "seed_ranks": list(c.seed_ranks),
                "n_routes": c.n_routes,
                "min_seed_rank": c.min_seed_rank,
            }
            break

    hit_k5_fast_info = None
    fam_counts_k5: dict[str, int] = {f: 0 for f in RG.EDIT_FAMILIES}
    fam_hits_k5: dict[str, bool] = {f: False for f in RG.EDIT_FAMILIES}
    for idx_c, c in enumerate(cands_k5_fast):
        for f in c.families:
            fam_counts_k5[f] += 1
        if c.competition_key in match_iks:
            if structures.competition_key(c.smiles) == true_key:
                if hit_k5_fast_info is None:
                    hit_k5_fast_info = {
                        "rank_in_gen": idx_c + 1,
                        "families": list(c.families),
                        "seed_ranks": list(c.seed_ranks),
                        "n_routes": c.n_routes,
                        "min_seed_rank": c.min_seed_rank,
                    }
                for f in c.families:
                    fam_hits_k5[f] = True

    # If exact_k5 caught a 3rd-tautomer match not caught by match_iks, record its families too
    if hit_k5_exact_info is not None and hit_k5_fast_info is None:
        hit_k5_fast_info = hit_k5_exact_info
        for f in hit_k5_exact_info["families"]:
            fam_hits_k5[f] = True

    # Compute exact reach & counts at K = 1, 3, 5, 10 from cands_k10_fast (exact competition_key verified on hit)
    k_counts = {1: 0, 3: 0, 5: 0, 10: 0}
    k_hits: dict[int, bool] = {1: False, 3: False, 5: False, 10: False}
    for c in cands_k10_fast:
        mr = c.min_seed_rank
        is_hit = False
        if c.competition_key in match_iks:
            is_hit = (structures.competition_key(c.smiles) == true_key)
        for kv in (1, 3, 5, 10):
            if mr <= kv:
                k_counts[kv] += 1
                if is_hit:
                    k_hits[kv] = True

    if hit_k5_exact_info is not None:
        mr_ex = hit_k5_exact_info["min_seed_rank"]
        for kv in (1, 3, 5, 10):
            if mr_ex <= kv:
                k_hits[kv] = True

    k_hits_exact = {1: False, 3: False, 5: False}
    if hit_k5_exact_info is not None:
        mr5 = hit_k5_exact_info["min_seed_rank"]
        for kv in (1, 3, 5):
            if mr5 <= kv:
                k_hits_exact[kv] = True

    # Serialize K=5 fast (uncapped) candidates for Stage 2 (ens4_AB_ema pre-filter -> verify_exact_keys!)
    cands_k5_rows = [
        (
            c.smiles,
            c.competition_key,
            int(c.formula_key),
            "|".join(c.families),
            int(c.n_routes),
            int(len(c.seed_ranks)),
            int(c.min_seed_rank),
            float(c.best_seed_score),
            bool(c.competition_key in match_iks and structures.competition_key(c.smiles) == true_key),
        )
        for c in cands_k5_fast
    ]

    return {
        "task_id": task_id,
        "dt_k5_fast": dt_k5_fast,
        "dt_k5_exact": dt_k5_exact,
        "dt_k10_fast": dt_k10_fast,
        "n_gen_k5_exact": len(cands_k5_exact),
        "n_gen_k1": k_counts[1],
        "n_gen_k3": k_counts[3],
        "n_gen_k5_fast": len(cands_k5_fast),
        "n_gen_k10_fast": k_counts[10],
        "hit_k1_fast": k_hits[1],
        "hit_k3_fast": k_hits[3],
        "hit_k5_fast": k_hits[5],
        "hit_k10_fast": k_hits[10],
        "hit_k1_exact": k_hits_exact[1],
        "hit_k3_exact": k_hits_exact[3],
        "hit_k5_exact": hit_k5_exact_info is not None,
        "hit_k5_fast_info": hit_k5_fast_info,
        "hit_k5_exact_info": hit_k5_exact_info,
        "fam_counts_k5": fam_counts_k5,
        "fam_hits_k5": fam_hits_k5,
        "cands_k5_rows": cands_k5_rows,
    }


def _summarize_slice(df: pd.DataFrame) -> dict[str, Any]:
    n = len(df)
    if n == 0:
        return {"n": 0}
    out: dict[str, Any] = {
        "n": int(n),
        "reach_k1_exact": round(float(df["hit_k1_exact"].mean()), 4),
        "reach_k3_exact": round(float(df["hit_k3_exact"].mean()), 4),
        "reach_k5_exact": round(float(df["hit_k5_exact"].mean()), 4),
        "reach_k1_uncapped": round(float(df["hit_k1_fast"].mean()), 4),
        "reach_k3_uncapped": round(float(df["hit_k3_fast"].mean()), 4),
        "reach_k5_uncapped": round(float(df["hit_k5_fast"].mean()), 4),
        "reach_k10_uncapped": round(float(df["hit_k10_fast"].mean()), 4),
        "hits_k1_uncapped": int(df["hit_k1_fast"].sum()),
        "hits_k3_uncapped": int(df["hit_k3_fast"].sum()),
        "hits_k5_uncapped": int(df["hit_k5_fast"].sum()),
        "hits_k5_exact": int(df["hit_k5_exact"].sum()),
        "hits_k10_uncapped": int(df["hit_k10_fast"].sum()),
        "n_gen_k5_fast_median": round(float(df["n_gen_k5_fast"].median()), 1),
        "n_gen_k5_fast_mean": round(float(df["n_gen_k5_fast"].mean()), 1),
        "n_gen_k5_fast_p90": round(float(df["n_gen_k5_fast"].quantile(0.90)), 1),
        "n_gen_k5_exact_median": round(float(df["n_gen_k5_exact"].median()), 1),
        "n_gen_k5_exact_mean": round(float(df["n_gen_k5_exact"].mean()), 1),
        "n_gen_k5_exact_p90": round(float(df["n_gen_k5_exact"].quantile(0.90)), 1),
        "n_gen_k10_median": round(float(df["n_gen_k10_fast"].median()), 1),
        "n_gen_k10_mean": round(float(df["n_gen_k10_fast"].mean()), 1),
        "dt_k5_fast_median_s": round(float(df["dt_k5_fast"].median()), 4),
        "dt_k5_fast_mean_s": round(float(df["dt_k5_fast"].mean()), 4),
        "dt_k5_fast_p90_s": round(float(df["dt_k5_fast"].quantile(0.90)), 4),
        "dt_k5_exact_median_s": round(float(df["dt_k5_exact"].median()), 4),
        "dt_k5_exact_mean_s": round(float(df["dt_k5_exact"].mean()), 4),
        "dt_k5_exact_p90_s": round(float(df["dt_k5_exact"].quantile(0.90)), 4),
        "proj_400mol_fast_1core_min": round(float(df["dt_k5_fast"].mean() * 400.0 / 60.0), 2),
        "proj_400mol_fast_4core_min": round(float(df["dt_k5_fast"].mean() * 400.0 / 60.0 / 4.0), 2),
        "proj_400mol_exact_1core_min": round(float(df["dt_k5_exact"].mean() * 400.0 / 60.0), 2),
        "proj_400mol_exact_4core_min": round(float(df["dt_k5_exact"].mean() * 400.0 / 60.0 / 4.0), 2),
    }
    return out


def _family_breakdown(df: pd.DataFrame) -> dict[str, Any]:
    n = len(df)
    fams = list(RG.EDIT_FAMILIES)
    solo: dict[str, dict[str, Any]] = {}
    hit_mat = np.column_stack([df[f"fhit_{f}"].to_numpy(bool) for f in fams])
    any_hit = hit_mat.any(axis=1)
    for fi, f in enumerate(fams):
        other_hit = np.delete(hit_mat, fi, axis=1).any(axis=1)
        unique_hits = int((hit_mat[:, fi] & (~other_hit)).sum())
        solo[f] = {
            "hits": int(hit_mat[:, fi].sum()),
            "recall": round(float(hit_mat[:, fi].mean()), 4),
            "unique_marginal_hits": unique_hits,
            "unique_marginal_pct": round(float(unique_hits / max(n, 1)), 4),
            "mean_cands": round(float(df[f"fcnt_{f}"].mean()), 1),
            "median_cands": round(float(df[f"fcnt_{f}"].median()), 1),
            "p90_cands": round(float(df[f"fcnt_{f}"].quantile(0.90)), 1),
        }

    # Greedy cumulative cover
    remaining = set(range(len(fams)))
    covered = np.zeros(n, dtype=bool)
    greedy: list[dict[str, Any]] = []
    while remaining:
        best_fi = max(remaining, key=lambda idx: (int((hit_mat[:, idx] & (~covered)).sum()), -df[f"fcnt_{fams[idx]}"].mean()))
        gain = int((hit_mat[:, best_fi] & (~covered)).sum())
        covered = covered | hit_mat[:, best_fi]
        remaining.remove(best_fi)
        greedy.append({
            "step": len(greedy) + 1,
            "family": fams[best_fi],
            "marginal_hits": gain,
            "cum_hits": int(covered.sum()),
            "cum_recall": round(float(covered.mean()), 4),
            "mean_cands": round(float(df[f"fcnt_{fams[best_fi]}"].mean()), 1),
        })
    return {"total_hits": int(any_hit.sum()), "total_recall": round(float(any_hit.mean()), 4), "per_family": solo, "greedy_cover": greedy}


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta, packs, cv2_cfg, w_ship = load_np_packs()
    parity = verify_parity(meta, packs, cv2_cfg, w_ship)

    # Build Condition (B) Answer Deleted seed tasks for noref and nolib across eligible NP04 (N = 980)
    log("=== Building Condition (B) Answer-Deleted Top-10 Seed Lists (noref & nolib) ===")
    mol_records: list[dict[str, Any]] = []
    unique_tasks: dict[tuple, dict[str, Any]] = {}
    task_map: dict[tuple[str, str], str] = {}  # (mode, molecule_id) -> task_id

    for ds in NP_DATASETS:
        pk = packs[ds]
        keep_B = ~pk["is_ans"]
        sc_B = score_s4_subset(pk, cv2_cfg, w_ship, keep_B)
        idx_keep = sc_B["idx_keep"]

        # Eligible molecules: unseen dev folds 0-4 AND true answer in K=100 shortlist
        ans_in_sh = np.zeros(pk["n_mol"], dtype=bool)
        ans_key_by_m: dict[int, str] = {}
        ans_pik_by_m: dict[int, str] = {}
        ans_mass_by_m: dict[int, float] = {}
        ans_fk_by_m: dict[int, int] = {}
        from rdkit import Chem
        for r in np.flatnonzero(pk["is_ans"]):
            mi = int(pk["mol_arr"][r])
            if pk["in_shortlist"][r]:
                ans_in_sh[mi] = True
            ans_key_by_m[mi] = str(pk["keys"][r])
            tm = Chem.MolFromSmiles(str(pk["smiles"][r]))
            if tm is not None:
                Chem.RemoveStereochemistry(tm)
                try:
                    ans_pik_by_m[mi] = Chem.MolToInchiKey(tm)[:14]
                except Exception:
                    ans_pik_by_m[mi] = ""
            else:
                ans_pik_by_m[mi] = ""
            ans_mass_by_m[mi] = float(pk["fk_masses"][r])
            ans_fk_by_m[mi] = int(pk["fk"][r])

        elig_mis = [
            mi for mi in range(pk["n_mol"])
            if ans_in_sh[mi] and str(pk["mol_folds"][mi]) in DEV_FOLDS
        ]
        log(f"  {ds}: eligible unseen dev04 = {len(elig_mis)}")

        for mode in ("noref", "nolib"):
            perm, _ = rank_subset(pk, sc_B, lib_mode=mode)
            pm = sc_B["mol_k"][perm]
            starts = np.searchsorted(pm, np.arange(pk["n_mol"]))
            ends = np.r_[starts[1:], len(perm)]

            for mi in elig_mis:
                mid = pk["mols"][mi]
                a, b = int(starts[mi]), int(ends[mi])
                top_rows_k = perm[a : min(b, a + 10)]
                orig_rows = idx_keep[top_rows_k]
                true_key = ans_key_by_m[mi]
                seeds_top10 = []
                for rk_i, (rk_row, orow) in enumerate(zip(top_rows_k.tolist(), orig_rows.tolist()), start=1):
                    k_seed = str(pk["keys"][orow])
                    assert k_seed != true_key, f"LEAKAGE: deleted answer {true_key} found in Condition B seeds for {mid}!"
                    seeds_top10.append((
                        str(pk["smiles"][orow]),
                        int(pk["fk"][orow]),
                        rk_i,
                        float(sc_B["tot_k"][rk_row]),
                    ))
                pmid_c, pat_c = pk["ans_pop_map"][mid]
                if mode == "noref":
                    mol_records.append({
                        "dataset": ds,
                        "molecule_id": mid,
                        "fold": str(pk["mol_folds"][mi]),
                        "true_key": true_key,
                        "true_fk": ans_fk_by_m[mi],
                        "true_mass": ans_mass_by_m[mi],
                        "ge500": bool(ans_mass_by_m[mi] >= 500.0),
                        "pmid_count": pmid_c,
                        "patent_count": pat_c,
                        "low_pop": bool(pmid_c + pat_c == 0),
                    })
                dedup_sig = (mid, true_key, tuple((s, fk, r) for s, fk, r, _ in seeds_top10))
                if dedup_sig not in unique_tasks:
                    tid = f"{mid}__{len(unique_tasks)}"
                    unique_tasks[dedup_sig] = {
                        "task_id": tid,
                        "molecule_id": mid,
                        "true_key": true_key,
                        "true_plain_ik14": ans_pik_by_m[mi],
                        "seeds_top10": seeds_top10,
                    }
                task_map[(mode, mid)] = unique_tasks[dedup_sig]["task_id"]

    n_elig = len(mol_records)
    assert n_elig == 980, f"expected 980 eligible NP04 molecules, got {n_elig}"
    # LPT schedule: longest/heaviest SMILES first so slow molecules start at t=0
    tasks_list = sorted(
        unique_tasks.values(),
        key=lambda t: (-max((len(s) for s, _, _, _ in t["seeds_top10"][:5]), default=0), t["task_id"]),
    )
    log(f"  Total eligible NP04 = {n_elig}; unique (molecule, Top-10 seed list) tasks across noref+nolib = {len(tasks_list)}")

    # Run generation in parallel across 28 CPU workers
    n_workers = min(28, os.cpu_count() or 1)
    log(f"=== Running Parallel Same-Formula Regioisomer Generation on {n_workers} CPU workers ===")
    t_gen0 = time.time()
    res_by_tid: dict[str, dict[str, Any]] = {}
    done = 0
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=get_context("spawn"),
        initializer=_init_worker,
        initargs=(str(INDEX_DIR),),
    ) as ex:
        futs = [ex.submit(_eval_one_task, t) for t in tasks_list]
        for fut in as_completed(futs):
            r = fut.result()
            res_by_tid[r["task_id"]] = r
            done += 1
            if done % 200 == 0 or done == len(tasks_list):
                log(f"  completed {done}/{len(tasks_list)} tasks ({time.time() - t_gen0:.1f}s)")
    gen_wall_s = time.time() - t_gen0
    log(f"  Generation complete in {gen_wall_s:.1f}s wall clock.")

    # Assemble per-molecule tables & save K=5 generated candidates for Stage 2
    summary: dict[str, Any] = {
        "strict_casmi_lock": True,
        "datasets": list(NP_DATASETS),
        "folds": sorted(DEV_FOLDS),
        "n_eligible_np04": n_elig,
        "unique_seed_tasks": len(tasks_list),
        "gen_wall_s_parallel": round(gen_wall_s, 2),
        "n_workers": n_workers,
        "parity": parity,
        "by_mode": {},
    }

    cand_k5_out_rows: list[dict[str, Any]] = []
    per_mol_frames: list[pd.DataFrame] = []

    for mode in ("noref", "nolib"):
        rows_m = []
        for rec in mol_records:
            mid = rec["molecule_id"]
            tid = task_map[(mode, mid)]
            r = res_by_tid[tid]
            row = {
                **rec,
                "mode": mode,
                "dt_k5_fast": r["dt_k5_fast"],
                "dt_k5_exact": r["dt_k5_exact"],
                "dt_k10_fast": r["dt_k10_fast"],
                "n_gen_k5_exact": r["n_gen_k5_exact"],
                "n_gen_k1": r["n_gen_k1"],
                "n_gen_k3": r["n_gen_k3"],
                "n_gen_k5_fast": r["n_gen_k5_fast"],
                "n_gen_k10_fast": r["n_gen_k10_fast"],
                "hit_k1_exact": r["hit_k1_exact"],
                "hit_k3_exact": r["hit_k3_exact"],
                "hit_k5_exact": r["hit_k5_exact"],
                "hit_k1_fast": r["hit_k1_fast"],
                "hit_k3_fast": r["hit_k3_fast"],
                "hit_k5_fast": r["hit_k5_fast"],
                "hit_k10_fast": r["hit_k10_fast"],
                "hit_k5_rank_in_gen": r["hit_k5_fast_info"]["rank_in_gen"] if r["hit_k5_fast_info"] else -1,
                "hit_k5_n_routes": r["hit_k5_fast_info"]["n_routes"] if r["hit_k5_fast_info"] else 0,
                "hit_k5_min_seed_rank": r["hit_k5_fast_info"]["min_seed_rank"] if r["hit_k5_fast_info"] else -1,
                "hit_k5_families": "|".join(r["hit_k5_fast_info"]["families"]) if r["hit_k5_fast_info"] else "",
            }
            for f in RG.EDIT_FAMILIES:
                row[f"fcnt_{f}"] = r["fam_counts_k5"][f]
                row[f"fhit_{f}"] = r["fam_hits_k5"][f]
            rows_m.append(row)

            # Save K=5 fast (uncapped) generated candidates for noref
            if mode == "noref":
                for smi, pik, fk, fams_s, n_rt, n_sd, min_rk, best_sc, is_ans_c in r["cands_k5_rows"]:
                    cand_k5_out_rows.append({
                        "dataset": rec["dataset"],
                        "molecule_id": mid,
                        "smiles": smi,
                        "plain_ik14": pik,
                        "formula_key": fk,
                        "families": fams_s,
                        "n_routes": n_rt,
                        "n_seeds": n_sd,
                        "min_seed_rank": min_rk,
                        "best_seed_score": best_sc,
                        "is_deleted_answer": is_ans_c,
                    })

        dfm = pd.DataFrame(rows_m)
        per_mol_frames.append(dfm)

        mode_sum: dict[str, Any] = {
            "slices": {
                "NP04_all": _summarize_slice(dfm),
                "Enveda_166": _summarize_slice(dfm[dfm["dataset"] == "enveda_natural_products"]),
                "TIMS_Bench_17": _summarize_slice(dfm[dfm["dataset"] == "timsbench_plant_standards"]),
                "Public_NP_797": _summarize_slice(dfm[dfm["dataset"] == "public_natural_products"]),
                "NP04_lt500": _summarize_slice(dfm[~dfm["ge500"]]),
                "NP04_ge500": _summarize_slice(dfm[dfm["ge500"]]),
                "Enveda_lt500": _summarize_slice(dfm[(dfm["dataset"] == "enveda_natural_products") & (~dfm["ge500"])]),
                "Enveda_ge500": _summarize_slice(dfm[(dfm["dataset"] == "enveda_natural_products") & (dfm["ge500"])]),
                "NP04_low_pop": _summarize_slice(dfm[dfm["low_pop"]]),
                "NP04_high_pop": _summarize_slice(dfm[~dfm["low_pop"]]),
                "Enveda_low_pop": _summarize_slice(dfm[(dfm["dataset"] == "enveda_natural_products") & (dfm["low_pop"])]),
                "Enveda_high_pop": _summarize_slice(dfm[(dfm["dataset"] == "enveda_natural_products") & (~dfm["low_pop"])]),
                "PublicNP_low_pop": _summarize_slice(dfm[(dfm["dataset"] == "public_natural_products") & (dfm["low_pop"])]),
                "PublicNP_high_pop": _summarize_slice(dfm[(dfm["dataset"] == "public_natural_products") & (~dfm["low_pop"])]),
            },
            "family_breakdown_k5_NP04": _family_breakdown(dfm),
            "family_breakdown_k5_Enveda": _family_breakdown(dfm[dfm["dataset"] == "enveda_natural_products"]),
            "family_breakdown_k5_ge500": _family_breakdown(dfm[dfm["ge500"]]),
        }
        summary["by_mode"][mode] = mode_sum

        log(f"\n=== STAGE 1 REACH SUMMARY ({mode}) ===")
        for sname in (
            "NP04_all", "Enveda_166", "TIMS_Bench_17", "Public_NP_797",
            "NP04_lt500", "NP04_ge500", "NP04_low_pop", "NP04_high_pop",
            "Enveda_low_pop", "Enveda_high_pop",
        ):
            s = mode_sum["slices"][sname]
            log(
                f"  {sname:17s} (n={s['n']:3d}): K1={s['reach_k1_uncapped']*100:5.1f}% | "
                f"K3={s['reach_k3_uncapped']*100:5.1f}% | K5={s['reach_k5_uncapped']*100:5.1f}% (cap300 {s['reach_k5_exact']*100:5.1f}%) | "
                f"K10={s['reach_k10_uncapped']*100:5.1f}% | med/mean/p90 n_gen={s['n_gen_k5_fast_median']:.0f}/{s['n_gen_k5_fast_mean']:.0f}/{s['n_gen_k5_fast_p90']:.0f} | "
                f"fast_dt={s['dt_k5_fast_median_s']:.3f}/{s['dt_k5_fast_mean_s']:.3f}s exact_dt={s['dt_k5_exact_median_s']:.3f}/{s['dt_k5_exact_mean_s']:.3f}s"
            )
        log("  Per-family K=5 (NP04):")
        for f, fstat in mode_sum["family_breakdown_k5_NP04"]["per_family"].items():
            log(
                f"    {f:16s}: recall={fstat['recall']*100:5.1f}% ({fstat['hits']:3d}) | "
                f"unique_marginal={fstat['unique_marginal_hits']:3d} ({fstat['unique_marginal_pct']*100:4.1f}%) | "
                f"med/mean/p90 cands={fstat['median_cands']:.0f}/{fstat['mean_cands']:.1f}/{fstat['p90_cands']:.0f}"
            )

    pd.concat(per_mol_frames, ignore_index=True).to_parquet(OUT_DIR / "stage1_reach_np04.parquet", index=False)
    pd.DataFrame(cand_k5_out_rows).to_parquet(OUT_DIR / "gen_cands_condB_noref_k5.parquet", index=False)
    summary["elapsed_total_s"] = round(time.time() - t_start, 2)
    (OUT_DIR / "stage1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(f"Saved Stage-1 outputs to {OUT_DIR} (total {summary['elapsed_total_s']}s).")


if __name__ == "__main__":
    main()
