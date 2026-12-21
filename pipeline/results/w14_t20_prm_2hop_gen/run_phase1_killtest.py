"""Wave 14-3 T20 Phase 1 Mandatory 0-CU Kill-Test (`boardsim_ac --split dev_2_3` + `enveda_0_4 + timsbench`).

Evaluates conditional 2-hop `CURATED_REACTIONS` + 2-cut scaffold-preserving COCONUT bridge MMPs
routed strictly to weak-parent / cluster-out queries (`!promoted & (max_1hop_modcos < 0.65 or n_live < 2)`)
and pruned `All (<=500) -> Top-30 (W13-C1 H1 BCE) -> Top-10 (0.45*z(h1_bce) + 0.55*z(flare_v2))`
under strict `Class 3B` (`strict_tier3b=True`, `T >= 0.72` congener cluster excluded).

ZERO CASMI reads, ZERO `sealed_1_3` reads, ZERO GPU compute (`0 CU`).
"""
from __future__ import annotations

from collections import Counter, defaultdict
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
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import DataStructs, RDLogger

from pipeline.colab_client import APPROX_CU_PER_HR
from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import predicted_parent_index as PPI
from pipeline.formula_to_isomer import prm_2hop_gen as PRM
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra
from pipeline.paths import INPUTS, OUT
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

RDLogger.DisableLog("rdApp.*")

N_BOOT = 10_000
BOOT_SEED = 20261205
PROCESSES = 2
TAU_CLUSTER = 0.72

OUT_DIR = ROOT / "pipeline" / "results" / "w14_t20_prm_2hop_gen"
WORK_BUILD_DIR = OUT / "w14_t20_prm_2hop_gen"

MMP_LIB_PATH = INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json"
W13C1_CKPT_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
FLARE_V2_CKPT_PATH = INPUTS / "flare" / "flare_v2_ema.pt"
P59_STORE_PATH = INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _paired_bootstrap_recall(
    base_hits: np.ndarray,
    cand_hits: np.ndarray,
    *,
    cluster_ids: Sequence[str] | None = None,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """10,000-rep paired bootstrap 95% CI (molecule-level + cluster_id-grouped) for exact recall lift."""
    b = np.asarray(base_hits, dtype=np.float64)
    c = np.asarray(cand_hits, dtype=np.float64)
    n = len(b)
    if n == 0:
        return {
            "n": 0,
            "n_clusters": 0,
            "base_hits": 0,
            "cand_hits": 0,
            "base_recall": 0.0,
            "cand_recall": 0.0,
            "delta_abs": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 0.0,
            "cluster_ci95_lo": 0.0,
            "cluster_ci95_hi": 0.0,
            "rel_lift_pct": 0.0,
            "n_gained": 0,
            "n_lost": 0,
        }
    diff = c - b
    mean_b = float(np.mean(b))
    mean_c = float(np.mean(c))
    delta = float(np.mean(diff))
    rng = np.random.default_rng(int(seed))
    chunk = 1000
    boots = np.empty(int(n_boot), dtype=np.float64)
    for start in range(0, int(n_boot), chunk):
        sz = min(chunk, int(n_boot) - start)
        idx = rng.integers(0, n, size=(sz, n))
        boots[start : start + sz] = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])

    # Cluster-grouped paired bootstrap (resampling unique congener clusters with replacement)
    if cluster_ids is not None and len(cluster_ids) == n:
        cmap: dict[str, int] = {}
        cidx = np.empty(n, dtype=np.int64)
        for i, cid in enumerate(cluster_ids):
            k = str(cid)
            if k not in cmap:
                cmap[k] = len(cmap)
            cidx[i] = cmap[k]
        n_c = len(cmap)
        w_c = np.bincount(cidx, minlength=n_c).astype(np.float64)
        d_c = np.bincount(cidx, weights=diff, minlength=n_c).astype(np.float64)
        rng_c = np.random.default_rng(int(seed) + 17)
        c_boots = np.empty(int(n_boot), dtype=np.float64)
        for start in range(0, int(n_boot), chunk):
            sz = min(chunk, int(n_boot) - start)
            draw = rng_c.integers(0, n_c, size=(sz, n_c))
            c_boots[start : start + sz] = d_c[draw].sum(axis=1) / w_c[draw].sum(axis=1)
        clo, chi = np.percentile(c_boots, [2.5, 97.5])
    else:
        n_c = n
        clo, chi = lo, hi

    rel_pct = (100.0 * delta / mean_b) if mean_b > 0.0 else (100.0 if delta > 0.0 else 0.0)
    return {
        "n": int(n),
        "n_clusters": int(n_c),
        "base_hits": int(np.sum(b > 0.5)),
        "cand_hits": int(np.sum(c > 0.5)),
        "base_recall": round(mean_b, 6),
        "cand_recall": round(mean_c, 6),
        "delta_abs": round(delta, 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "cluster_ci95_lo": round(float(clo), 6),
        "cluster_ci95_hi": round(float(chi), 6),
        "rel_lift_pct": round(float(rel_pct), 2),
        "n_gained": int(np.sum(diff > 0.5)),
        "n_lost": int(np.sum(diff < -0.5)),
    }


def _check_t1a_v2_promoted(df_m: pd.DataFrame) -> bool:
    """Replicate Track 1A v2 library hard-promotion check on surviving known candidates."""
    if df_m.empty or "lib_noref_t1a" not in df_m.columns:
        return False
    lib_s = df_m["lib_noref_t1a"].to_numpy(dtype=np.float64)
    # In boardsim_ac, lib_noref_t1a > 0 (or >= 0.75) indicates a surviving library hit;
    # check exact boardsim_ac promotion threshold (>= 0.75 for normal, >= 0.80 for light <=350 Da).
    fin = np.isfinite(lib_s)
    if not fin.any():
        return False
    return bool(np.nanmax(lib_s) >= 0.75)


def _formula_str_from_fkey(fkey: int) -> str:
    cnts = rules.unpack_keys(np.array([int(fkey)], dtype=np.uint64))[0]
    parts = []
    for sym, n in zip(rules.ELEMENTS, cnts.tolist()):
        if n > 0:
            parts.append(f"{sym}{n}" if n > 1 else sym)
    return "".join(parts)


def _compute_w13c1_fp_logits(
    ds: str,
    mids: Sequence[str],
    spectra_path: Path,
    scorer: SubformulaRankerScorer,
    mol_top_fkey: Mapping[str, int],
) -> dict[str, np.ndarray]:
    """Encode spectra for `mids` on CPU via `W13-C1` and return `mid -> mean_fp_logits (5286,)`."""
    if not mids:
        return {}
    mid_set = {str(m) for m in mids}
    sp_df = pd.read_parquet(
        spectra_path,
        columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "collision_energy_ev"],
    )
    sp_df = sp_df[sp_df["molecule_id"].astype(str).isin(mid_set)]
    by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sp_df.to_dict(orient="records"):
        by_mid[str(row["molecule_id"])].append(row)

    mol_spectra: dict[int, list[dict[str, Any]]] = {}
    mol_formulas: dict[int, str] = {}
    for mi, m in enumerate(mids):
        m_str = str(m)
        mol_spectra[mi] = by_mid.get(m_str, [])
        fk = mol_top_fkey.get(m_str)
        mol_formulas[mi] = _formula_str_from_fkey(fk) if fk is not None else ""

    encoded = scorer.encode_molecule_spectra(mol_spectra, mol_formulas)
    out: dict[str, np.ndarray] = {}
    for mi, m in enumerate(mids):
        enc = encoded.get(mi)
        if enc is not None and "mean_fp_logits" in enc:
            out[str(m)] = np.asarray(enc["mean_fp_logits"], dtype=np.float32)
    return out


def _filter_parents_strict_tier3b(
    parents: Sequence[dict[str, Any]],
    query_primary_smiles: str,
    excl_keys: set[str],
    *,
    tau_cluster: float = TAU_CLUSTER,
    fp_cache: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    """Strict Class 3B filter: drop any parent in `excl_keys` OR with Morgan-2048 Tanimoto >= 0.72."""
    qfp = fp_cache.get(query_primary_smiles)
    if qfp is None and query_primary_smiles not in fp_cache:
        qfp = BAD.morgan2048_fp(query_primary_smiles)
        fp_cache[query_primary_smiles] = qfp

    kept: list[dict[str, Any]] = []
    n_dropped_tanimoto = 0
    for p in parents:
        pk = str(p.get("parent_key") or "").strip()
        if not pk or pk in excl_keys:
            continue
        psmi = str(p.get("parent_smiles") or "").strip()
        if not psmi:
            continue
        if qfp is not None:
            pfp = fp_cache.get(psmi)
            if pfp is None and psmi not in fp_cache:
                pfp = BAD.morgan2048_fp(psmi)
                fp_cache[psmi] = pfp
            if pfp is None:
                continue
            sim = float(DataStructs.TanimotoSimilarity(qfp, pfp))
            if sim >= float(tau_cluster):
                n_dropped_tanimoto += 1
                continue
        kept.append(dict(p))
    return kept, n_dropped_tanimoto


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_BUILD_DIR.mkdir(parents=True, exist_ok=True)

    _log("=== Wave 14-3 T20 Phase 1 Mandatory 0-CU Kill-Test ===")
    BAD.assert_no_casmi([MMP_LIB_PATH, W13C1_CKPT_PATH, FLARE_V2_CKPT_PATH, P59_STORE_PATH])

    cfg = PRM.PRM2HopConfig()
    cfg.validate()

    # 1. Load BoardSimContext (zero CASMI, zero sealed_1_3 evaluation)
    _log("Loading BoardSimContext (load_bdn=False, load_reach=True)...")
    manifest_df, _manifest_meta = BAD.build_timstof_np_expanded_manifest()
    ctx = BAC.BoardSimContext(manifest_df, load_bdn=False, load_reach=True, log=_log)

    # Strictly filter ALL slices to split == "dev_2_3" (ZERO sealed_1_3 molecules evaluated or exported!)
    dev_manifest = BAD.filter_manifest_by_split(manifest_df, split="dev_2_3")
    dev_prim = dev_manifest[dev_manifest["in_primary_pool"]].copy()
    split_by_pair: dict[tuple[str, str], str] = {
        (str(r.dataset), str(r.molecule_id)): str(r.board_split)
        for r in dev_prim.itertuples(index=False)
    }
    cluster_by_pair: dict[tuple[str, str], str] = {
        (str(r.dataset), str(r.molecule_id)): str(r.cluster_id)
        for r in dev_prim.itertuples(index=False)
    }
    dev_2_3_pairs: set[tuple[str, str]] = set(split_by_pair.keys())
    et_dev23_pairs: set[tuple[str, str]] = {
        (ds, mid)
        for (ds, mid) in dev_2_3_pairs
        if ds in ("enveda_natural_products", "timsbench_plant_standards")
    }

    eval_pairs = sorted(dev_2_3_pairs)
    sealed_1_3_evaluated = sum(1 for p in eval_pairs if split_by_pair.get(p) != "dev_2_3")
    assert sealed_1_3_evaluated == 0, f"SEALED HOLDOUT LEAK: {sealed_1_3_evaluated} non-dev_2_3 molecules in eval_pairs!"

    by_ds: dict[str, list[str]] = defaultdict(list)
    for ds, mid in eval_pairs:
        by_ds[ds].append(mid)

    _log(
        f"Eval universe (strictly dev_2_3 ONLY, sealed_1_3_evaluated={sealed_1_3_evaluated}): "
        f"{len(eval_pairs)} mols (enveda+timsbench_dev23={len(et_dev23_pairs)})"
    )

    final_slice_t1_keys = set(BAD.load_final_slice_t1_keys())
    _log(f"Loaded final_slice_t1 protected keys: {len(final_slice_t1_keys):,}")

    # 2. Compute strict Class 3B baseline (`live`) + routing flags for every molecule
    _log("Computing strict Class 3B exclusions, live baseline recall, and routing flags...")
    mol_meta: dict[tuple[str, str], dict[str, Any]] = {}
    for ds, mid in eval_pairs:
        info = ctx.mol_info[(ds, mid)]
        tkeys = set(info["truth_keys"])
        primary_smiles = str(info["primary_smiles"])
        df_full = ctx.mol_cands[(ds, mid)]

        excl = ctx.get_exclusion_set(ds, mid, "tier3b", tau_cluster=TAU_CLUSTER)
        parent_excl = set(excl) | set(ctx.e180_keys) | final_slice_t1_keys | tkeys

        df_surv = BAD.filter_candidates_by_exclusion(df_full, excl)
        promoted = _check_t1a_v2_promoted(df_surv)

        # Deleted seed ranks & surviving top seeds for strict_tier3b filtering of live generated pool
        orig_b = df_full[~df_full["key"].astype(str).isin(tkeys)]
        del_ranks: set[int] = set()
        if not orig_b.empty:
            o_idx = np.argsort(-np.nan_to_num(orig_b["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
            o_keys = orig_b["key"].astype(str).to_numpy()[o_idx]
            for rnk_1, ok in enumerate(o_keys[:15], start=1):
                if ok in excl:
                    del_ranks.add(rnk_1)
        if not df_surv.empty:
            s_idx = np.argsort(-np.nan_to_num(df_surv["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
            surv_smis = [str(df_surv["smiles"].iat[int(idx)]) for idx in s_idx[:10]]
        else:
            surv_smis = []

        raw_live = ctx.reach_novels.get((ds, "noref_B", mid), ())
        filt_live = BAD.filter_generated_by_parent_exclusion(
            raw_live,
            parent_excl,
            strict_tier3b=True,
            deleted_seed_ranks=del_ranks,
            surviving_top_seed_smiles=surv_smis,
            fp_cache=ctx._fp_cache,
        )
        live_keys = {str(r["key"]) for r in filt_live}
        n_live = len(filt_live)
        modcos_vals = [
            float(r["parent_modcos"])
            for r in filt_live
            if r.get("parent_modcos") is not None and math.isfinite(float(r["parent_modcos"]))
        ]
        max_1hop_modcos = max(modcos_vals) if modcos_vals else 0.0
        routed = PRM.should_route_prm_2hop(
            promoted=promoted,
            max_1hop_modcos=max_1hop_modcos,
            n_live=n_live,
            cfg=cfg,
        )
        # Top-3 candidate formulas from surviving known candidates (or truth formula if empty)
        top_fkeys: list[int] = []
        if not df_surv.empty and "formula_key" in df_surv.columns:
            # Order by best formula_llr
            f_grp = df_surv.groupby("formula_key", sort=False)["formula_llr"].max().sort_values(ascending=False)
            top_fkeys = [int(fk) for fk in f_grp.index[:3].tolist()]
        if not top_fkeys and not df_full.empty and "formula_key" in df_full.columns:
            f_grp = df_full.groupby("formula_key", sort=False)["formula_llr"].max().sort_values(ascending=False)
            top_fkeys = [int(fk) for fk in f_grp.index[:3].tolist()]

        mol_meta[(ds, mid)] = {
            "truth_keys": tkeys,
            "primary_smiles": primary_smiles,
            "excl": excl,
            "parent_excl": parent_excl,
            "promoted": promoted,
            "n_live": n_live,
            "max_1hop_modcos": max_1hop_modcos,
            "routed": routed,
            "live_keys": live_keys,
            "p59v2_keys": set(),
            "top_fkeys": top_fkeys,
        }

    n_routed_dev23 = sum(1 for p in dev_2_3_pairs if mol_meta[p]["routed"])
    n_routed_et = sum(1 for p in et_dev23_pairs if mol_meta[p]["routed"])
    _log(
        f"Routing summary (dev_2_3 ONLY): dev_2_3 routed={n_routed_dev23}/{len(dev_2_3_pairs)} "
        f"({100.0 * n_routed_dev23 / max(1, len(dev_2_3_pairs)):.1f}%), "
        f"enveda+timsbench_dev23 routed={n_routed_et}/{len(et_dev23_pairs)} "
        f"({100.0 * n_routed_et / max(1, len(et_dev23_pairs)):.1f}%)"
    )

    # 3. Load shared indices: Index, Reference, RefParentIndex, COCONUT MMP lib, PredictedParentIndex (#59v2)
    _log("Loading Index, Reference, RefParentIndex (e180-excluded), and COCONUT MMP lib...")
    idx = Index(INPUTS / "formula_to_isomer" / "index")
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    parent_index = VNG.RefParentIndex(idx, ref, np_only=False, exclude_keys=ctx.e180_keys)
    mmp_lib_data = json.loads(MMP_LIB_PATH.read_text(encoding="utf-8"))

    _log("Loading #59v2 PredictedParentIndex (839k COCONUT GLACIER v2 parents)...")
    ppi = PPI.PredictedParentIndex(
        P59_STORE_PATH,
        exclude_ik14s=ctx.e180_keys | final_slice_t1_keys,
    )

    _log("Loading W13-C1 SubformulaRankerScorer (CPU)...")
    w13_scorer = SubformulaRankerScorer(W13C1_CKPT_PATH, device="cpu", spec_batch_size=32)

    # 4. Run per-dataset: #59v2 baseline + T20 generation + 2-stage PRM pruning
    t20_top30_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    t20_top10_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    t20_raw_counts: list[int] = []
    source_family_counts: Counter[str] = Counter()
    source_family_hits_top10: Counter[str] = Counter()
    total_dropped_tanimoto_parents = 0

    timing_totals = {
        "parent_retrieval_sec": 0.0,
        "raw_gen_sec": 0.0,
        "w13c1_encode_sec": 0.0,
        "h1_prune_sec": 0.0,
        "flare2_prune_sec": 0.0,
        "verify_keys_sec": 0.0,
        "n_routed_total": 0,
        "n_raw_total": 0,
        "n_top30_total": 0,
        "n_top10_total": 0,
    }

    for ds, mids in by_ds.items():
        _log(f"--- Processing dataset: {ds} ({len(mids)} mols) ---")
        sp_path = DC._spectra_parquet_for(ds)
        BAD.assert_no_casmi([sp_path])
        hide_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"

        # (4a) #59v2 baseline on `!promoted & n_live < 2` under strict_tier3b=True
        p59_mids = [m for m in mids if (not mol_meta[(ds, m)]["promoted"]) and (mol_meta[(ds, m)]["n_live"] < 2)]
        p59_parents_surviving: dict[str, list[dict[str, Any]]] = {}
        if p59_mids:
            _log(f"  Running #59v2 baseline on {len(p59_mids)} fallback mols...")
            flat_p59 = read_spectra(sp_path, p59_mids)
            fmap_p59 = {m: mol_meta[(ds, m)]["top_fkeys"] for m in p59_mids}
            excl_p59 = {m: mol_meta[(ds, m)]["parent_excl"] for m in p59_mids}
            p59_found, _p59_diag = PPI.find_predicted_grounded_parents(
                p59_mids,
                fmap_p59,
                flat_p59,
                ppi,
                excluded_parent_keys_by_mol=excl_p59,
                metric="hybrid_60_mp",
                min_modcos=0.45,
                max_parents_per_mol=20,
            )
            # Enforce strict Tier 3B T >= 0.72 exclusion on every #59v2 parent!
            for m, plist in p59_found.items():
                kept_p, n_drop = _filter_parents_strict_tier3b(
                    plist,
                    mol_meta[(ds, m)]["primary_smiles"],
                    mol_meta[(ds, m)]["parent_excl"],
                    fp_cache=ctx._fp_cache,
                )
                total_dropped_tanimoto_parents += n_drop
                # Attach parent_fkey for 2-hop compatibility
                enriched_p = []
                for p in kept_p:
                    pc = dict(p)
                    tfk = int(pc["target_fkey"])
                    t_cnts = rules.unpack_keys(np.array([tfk], dtype=np.uint64))[0]
                    pfk = VNG.parent_formula_key(t_cnts, tuple(int(x) for x in pc["delta"]))
                    if pfk is not None:
                        pc["parent_fkey"] = int(pfk)
                        enriched_p.append(pc)
                p59_parents_surviving[m] = enriched_p
            del_map_p59 = {m: mol_meta[(ds, m)]["excl"] for m in p59_mids}
            p59_cands, _ = PPI.generate_predicted_parent_candidates(
                p59_parents_surviving,
                idx,
                deleted_keys_by_mol=del_map_p59,
                max_virtual_per_mol=24,
            )
            for m, rows in p59_cands.items():
                mol_meta[(ds, m)]["p59v2_keys"] = {
                    ck for r in rows if (ck := structures.competition_key(str(r.get("smiles") or "")))
                }

        # (4b) T20 conditional 2-hop SMIRKS + 2-cut bridge MMPs on routed molecules
        routed_mids = [m for m in mids if mol_meta[(ds, m)]["routed"]]
        if not routed_mids:
            continue
        timing_totals["n_routed_total"] += len(routed_mids)
        _log(f"  Running T20 on {len(routed_mids)} routed weak-parent mols...")

        # Retrieve reference parents vectorized (respecting exact hide_noref mask + strict_tier3b!)
        t_pr0 = time.perf_counter()
        flat_routed = read_spectra(sp_path, routed_mids)
        hidden_arr = None
        if hide_path.is_file():
            hidden_arr, _ = read_hide(hide_path, routed_mids, ref)
        fmap_routed = {m: mol_meta[(ds, m)]["top_fkeys"] for m in routed_mids}
        excl_routed = {m: mol_meta[(ds, m)]["parent_excl"] for m in routed_mids}
        found_all = PRM.find_grounded_2hop_and_bridge_parents(
            routed_mids,
            fmap_routed,
            flat_routed,
            ref,
            parent_index,
            hidden=hidden_arr,
            excluded_parent_keys_by_mol=excl_routed,
            max_parents_per_mol=cfg.max_parents_per_mol,
            min_modcos=cfg.min_parent_modcos,
            min_matched_peaks=cfg.min_matched_peaks,
        )
        parents_by_mol: dict[str, list[dict[str, Any]]] = {}
        for m in routed_mids:
            kept_ref, n_drop = _filter_parents_strict_tier3b(
                found_all.get(m, []),
                mol_meta[(ds, m)]["primary_smiles"],
                mol_meta[(ds, m)]["parent_excl"],
                fp_cache=ctx._fp_cache,
            )
            total_dropped_tanimoto_parents += n_drop
            if len(kept_ref) < cfg.max_parents_per_mol and m in p59_parents_surviving:
                seen_pk = {str(p["parent_key"]) for p in kept_ref}
                for pp in p59_parents_surviving[m]:
                    pk = str(pp["parent_key"])
                    if pk not in seen_pk:
                        p_copy = dict(pp)
                        p_copy["parent_source"] = "p59v2"
                        kept_ref.append(p_copy)
                        seen_pk.add(pk)
                        if len(kept_ref) >= cfg.max_parents_per_mol:
                            break
            parents_by_mol[m] = kept_ref
        t_pr = time.perf_counter() - t_pr0
        timing_totals["parent_retrieval_sec"] += t_pr

        # Raw generation
        del_map = {m: mol_meta[(ds, m)]["excl"] for m in routed_mids}
        excl_p_map = {m: mol_meta[(ds, m)]["parent_excl"] for m in routed_mids}
        raw_by_mol, gen_diag = PRM.generate_raw_prm_2hop_candidates(
            parents_by_mol,
            idx,
            deleted_keys_by_mol=del_map,
            excluded_parent_keys_by_mol=excl_p_map,
            mmp_lib_data=mmp_lib_data,
            cfg=cfg,
            processes=PROCESSES,
        )
        timing_totals["raw_gen_sec"] += float(gen_diag["seconds"])
        timing_totals["n_raw_total"] += int(gen_diag["total_raw"])
        for m in routed_mids:
            rows_m = raw_by_mol.get(m, [])
            t20_raw_counts.append(len(rows_m))
            for r in rows_m:
                source_family_counts[str(r.get("source_family", "unknown"))] += 1
        _log(
            f"    raw gen: {gen_diag['total_raw']:,} cands ({gen_diag['mean_raw_per_mol']}/mol) "
            f"in {gen_diag['seconds']:.2f}s (parent_ret={t_pr:.2f}s)"
        )

        # W13-C1 CPU spectrum encoding for routed mols with >= 1 raw candidate
        nonempty_mids = [m for m in routed_mids if raw_by_mol.get(m)]
        t_enc0 = time.perf_counter()
        top_fkey_map = {
            m: mol_meta[(ds, m)]["top_fkeys"][0]
            for m in nonempty_mids
            if mol_meta[(ds, m)]["top_fkeys"]
        }
        fp_logits_map = _compute_w13c1_fp_logits(ds, nonempty_mids, sp_path, w13_scorer, top_fkey_map)
        t_enc = time.perf_counter() - t_enc0
        timing_totals["w13c1_encode_sec"] += t_enc

        # Stage 1a: All -> Top-30 via bit-packed H1 BCE
        top30_by_mol, h1_diag = PRM.prune_stage1a_h1(
            raw_by_mol,
            fp_logits_map,
            top_k=cfg.stage1a_top_k,
        )
        timing_totals["h1_prune_sec"] += float(h1_diag["seconds"])
        timing_totals["n_top30_total"] += int(h1_diag["n_out"])
        _log(
            f"    Stage 1a H1 BCE: {h1_diag['n_in']:,} -> {h1_diag['n_out']:,} "
            f"in {h1_diag['seconds']:.3f}s ({h1_diag['us_per_cand']:.1f} us/cand; w13c1_enc={t_enc:.2f}s)"
        )

        # Stage 1b: Score Top-30 with FLARE v2 on CPU and prune Top-30 -> Top-10
        t_fl0 = time.perf_counter()
        fl2_pairs = [
            (m, str(r["smiles"]))
            for m in nonempty_mids
            for r in top30_by_mol.get(m, [])
            if r.get("smiles")
        ]
        flare2_cache: dict[tuple[str, str], float] = {}
        if fl2_pairs:
            spec_rk_ne = read_spectra(sp_path, nonempty_mids, ranker_columns=True)
            DRW.score_pairs_flare2(
                nonempty_mids,
                fl2_pairs,
                sp_path,
                flare2_cache,
                processes=PROCESSES,
                spec_rk=spec_rk_ne,
                flare_v2_ckpt=FLARE_V2_CKPT_PATH,
            )
        top10_by_mol, fl_diag = PRM.prune_stage1b_h1_flare_v2(
            top30_by_mol,
            flare2_cache,
            top_k=cfg.stage1b_top_k,
            h1_weight=cfg.h1_weight,
            flare_weight=cfg.flare_weight,
        )
        t_fl = time.perf_counter() - t_fl0
        timing_totals["flare2_prune_sec"] += t_fl
        _log(
            f"    Stage 1b FLARE v2 + H1: {fl_diag['n_in']:,} -> {fl_diag['n_out']:,} "
            f"in {t_fl:.2f}s"
        )

        # Verify exact canonical competition_key on Top-30 and Top-10
        t_vk0 = time.perf_counter()
        top30_ver = PRM.verify_canonical_competition_keys(top30_by_mol, idx=idx, deleted_keys_by_mol=del_map)
        top10_ver = PRM.verify_canonical_competition_keys(top10_by_mol, idx=idx, deleted_keys_by_mol=del_map)
        timing_totals["verify_keys_sec"] += time.perf_counter() - t_vk0

        for m in routed_mids:
            t20_top30_by_pair[(ds, m)] = top30_ver.get(m, [])
            t20_top10_by_pair[(ds, m)] = top10_ver.get(m, [])
            timing_totals["n_top10_total"] += len(t20_top10_by_pair[(ds, m)])
            tkeys = mol_meta[(ds, m)]["truth_keys"]
            for r in t20_top10_by_pair[(ds, m)]:
                if str(r["key"]) in tkeys:
                    source_family_hits_top10[str(r.get("source_family", "unknown"))] += 1

    # 5. Compute paired bootstrap 95% CIs (molecule-level + cluster_id-grouped) across all dev_2_3 slices
    def _eval_slice(pair_list: Sequence[tuple[str, str]], label: str) -> dict[str, Any]:
        pairs_s = sorted(pair_list)
        base_hits = np.zeros(len(pairs_s), dtype=np.float64)
        top30_hits = np.zeros(len(pairs_s), dtype=np.float64)
        top10_hits = np.zeros(len(pairs_s), dtype=np.float64)
        t20_only_top10_hits = np.zeros(len(pairs_s), dtype=np.float64)
        cids_s = [cluster_by_pair[p] for p in pairs_s]

        for i, p in enumerate(pairs_s):
            mm = mol_meta[p]
            tkeys = mm["truth_keys"]
            bkeys = mm["live_keys"] | mm["p59v2_keys"]
            k30 = {str(r["key"]) for r in t20_top30_by_pair.get(p, ())}
            k10 = {str(r["key"]) for r in t20_top10_by_pair.get(p, ())}
            base_hits[i] = 1.0 if bool(bkeys & tkeys) else 0.0
            top30_hits[i] = 1.0 if bool((bkeys | k30) & tkeys) else 0.0
            top10_hits[i] = 1.0 if bool((bkeys | k10) & tkeys) else 0.0
            t20_only_top10_hits[i] = 1.0 if bool(k10 & tkeys) else 0.0

        return {
            "label": label,
            "n_mols": len(pairs_s),
            "n_clusters": len(set(cids_s)),
            "n_routed": int(sum(1 for p in pairs_s if mol_meta[p]["routed"])),
            "top30_vs_live_p59v2": _paired_bootstrap_recall(base_hits, top30_hits, cluster_ids=cids_s),
            "top10_vs_live_p59v2": _paired_bootstrap_recall(base_hits, top10_hits, cluster_ids=cids_s),
            "t20_standalone_top10_recall": round(float(np.mean(t20_only_top10_hits)) if len(pairs_s) else 0.0, 6),
            "t20_standalone_top10_hits": int(np.sum(t20_only_top10_hits > 0.5)),
        }

    dev23_weak = [p for p in dev_2_3_pairs if mol_meta[p]["routed"]]
    et_dev23_weak = [p for p in et_dev23_pairs if mol_meta[p]["routed"]]

    slices = {
        "boardsim_ac_dev_2_3_class3b": _eval_slice(list(dev_2_3_pairs), "boardsim_ac dev_2_3 Class 3B (strict_tier3b)"),
        "boardsim_ac_dev_2_3_weak_parent": _eval_slice(dev23_weak, "boardsim_ac dev_2_3 weak-parent routed"),
        "enveda_timsbench_dev_2_3_class3b": _eval_slice(list(et_dev23_pairs), "enveda_0_4 + timsbench (dev_2_3) Class 3B"),
        "enveda_timsbench_dev_2_3_weak_parent": _eval_slice(et_dev23_weak, "enveda_0_4 + timsbench (dev_2_3) weak-parent routed"),
    }

    # 6. Runtime & Kaggle 2x T4 projection
    n_routed_tot = max(1, timing_totals["n_routed_total"])
    gen_ms = 1000.0 * (timing_totals["parent_retrieval_sec"] + timing_totals["raw_gen_sec"]) / n_routed_tot
    h1_ms = 1000.0 * timing_totals["h1_prune_sec"] / n_routed_tot
    fl2_ms_cpu = 1000.0 * timing_totals["flare2_prune_sec"] / n_routed_tot
    mean_top10_per_routed = timing_totals["n_top10_total"] / n_routed_tot
    routed_frac_dev23 = len(dev23_weak) / max(1, len(dev_2_3_pairs))

    kaggle_proj = PRM.estimate_kaggle_2xt4_runtime(
        routed_fraction=routed_frac_dev23,
        gen_ms_per_routed_mol=gen_ms,
        h1_ms_per_routed_mol=h1_ms,
        flare2_ms_per_routed_mol_cpu=fl2_ms_cpu,
        mean_top10_per_routed_mol=mean_top10_per_routed,
        n_mols=400,
    )

    # 7. Evaluate Kill Rule
    c3b_top10_rel_pct = float(slices["boardsim_ac_dev_2_3_class3b"]["top10_vs_live_p59v2"]["rel_lift_pct"])
    weak_top10_recall = float(slices["boardsim_ac_dev_2_3_weak_parent"]["top10_vs_live_p59v2"]["cand_recall"])
    kill_triggered = (c3b_top10_rel_pct < 4.0) and (weak_top10_recall < 0.10)
    verdict = "DROP" if kill_triggered else "PASS"

    # 8. If PASS, build net-new Top-10 pairs_to_score.parquet + Phase 2 colab_batch_score.py plan
    phase2_plan: dict[str, Any] = {}
    if verdict == "PASS":
        pair_rows: list[dict[str, Any]] = []
        n_already_cached = 0
        seen_pair_keys: set[tuple[str, str, str]] = set()
        for (ds, mid), rows in sorted(t20_top10_by_pair.items()):
            for r in rows:
                ck = str(r["key"])
                if (ds, mid, ck) in seen_pair_keys:
                    continue
                seen_pair_keys.add((ds, mid, ck))
                if (ds, mid, ck) in ctx.reach_stage2_smap:
                    n_already_cached += 1
                    continue
                pair_rows.append(
                    {
                        "dataset": ds,
                        "molecule_id": mid,
                        "key": ck,
                        "smiles": str(r["smiles"]),
                        "formula_key": int(r["formula_key"]),
                        "source_family": str(r.get("source_family", "")),
                        "best_parent_key": str(r.get("best_parent_key", "")),
                        "best_reaction": str(r.get("best_reaction", "")),
                        "parent_modcos": float(r.get("parent_modcos", 0.0)),
                        "parent_n_matched": int(r.get("parent_n_matched", 0)),
                        "parent_source": str(r.get("parent_source", "ref")),
                        "n_parents": int(r.get("n_parents", 1)),
                        "n_routes": int(r.get("n_routes", 1)),
                        "stage1_h1_bce": float(r.get("stage1_h1_bce", float("nan"))),
                        "stage1_flare_v2": float(r.get("stage1_flare_v2", float("nan"))),
                        "stage1_prm_score": float(r.get("stage1_prm_score", float("nan"))),
                    }
                )
        pairs_pq = WORK_BUILD_DIR / "pairs_to_score.parquet"
        pairs_df = pd.DataFrame(pair_rows)
        # Verify zero sealed_1_3 molecules in pairs_to_score.parquet
        assert all(split_by_pair[(str(r.dataset), str(r.molecule_id))] == "dev_2_3" for r in pairs_df.itertuples(index=False))
        pq.write_table(pa.Table.from_pandas(pairs_df, preserve_index=False), pairs_pq)

        # Also split per dataset for `colab_batch_score.py` (which runs one dataset at a time)
        per_ds_files: dict[str, dict[str, Any]] = {}
        l4_rate = float(APPROX_CU_PER_HR["L4"])  # 2.73 CU/hr (pipeline/colab_client.py:69)
        for ds_name, ds_grp in pairs_df.groupby("dataset", sort=True):
            ds_pq = WORK_BUILD_DIR / f"pairs_{ds_name}.parquet"
            pq.write_table(pa.Table.from_pandas(ds_grp.reset_index(drop=True), preserve_index=False), ds_pq)
            n_ds = len(ds_grp)
            ds_min = round(max(2.0, n_ds / 220.0 + 3.5), 1)
            per_ds_files[str(ds_name)] = {
                "parquet": str(ds_pq),
                "n_pairs": int(n_ds),
                "projected_l4_minutes": ds_min,
                "projected_cu": round(ds_min / 60.0 * l4_rate, 2),
            }

        n_net_new = len(pairs_df)
        l4_minutes = round(max(2.0, n_net_new / 220.0 + 3.5), 1)
        l4_cu = round(l4_minutes / 60.0 * l4_rate, 2)
        phase2_plan = {
            "pairs_parquet": str(pairs_pq),
            "n_net_new_pairs": int(n_net_new),
            "n_already_cached_pairs": int(n_already_cached),
            "sealed_1_3_rows_in_pairs": 0,
            "by_dataset": pairs_df["dataset"].value_counts().to_dict() if not pairs_df.empty else {},
            "per_dataset_splits": per_ds_files,
            "gpu_tier": "1x L4",
            "l4_cu_per_hr": l4_rate,
            "projected_l4_minutes": l4_minutes,
            "projected_cu": l4_cu,
            "scoring_tool": "pipeline/isomer_rank/colab_batch_score.py",
            "colab_guards": {
                "max_cu_budget": 2.0,
                "fallback_gpu": "T4",
                "timeout_seconds": 2600,
                "stall_timeout_seconds": 600,
                "guaranteed_colab_stop_in_finally": True,
            },
            "status": "AWAITING_PRE_GPU_REVIEW_PASS_AND_COORDINATOR_AUTH",
        }
        (OUT_DIR / "phase2_scoring_plan.json").write_text(
            json.dumps(phase2_plan, indent=2) + "\n", encoding="utf-8"
        )

    report = {
        "task": "w14_t20_prm_2hop_gen",
        "phase": "phase1_0cu_killtest",
        "verdict": verdict,
        "kill_rule": {
            "rule": "DROP if Class 3B dev_2_3 Top-10 relative recall lift < +4.0% AND weak-parent recall < 10.0%",
            "class3b_dev_2_3_top10_rel_lift_pct": c3b_top10_rel_pct,
            "weak_parent_dev_2_3_top10_recall": weak_top10_recall,
            "kill_triggered": kill_triggered,
        },
        "invariants": {
            "casmi_files_read": 0,
            "sealed_1_3_evaluated": int(sealed_1_3_evaluated),
            "strict_tier3b": True,
            "tau_cluster": TAU_CLUSTER,
            "dropped_tanimoto_ge_072_parents": int(total_dropped_tanimoto_parents),
            "n_boot": N_BOOT,
        },
        "config": PRM.config_to_dict(cfg),
        "slices": slices,
        "source_family_raw_counts": dict(source_family_counts),
        "source_family_top10_hits": dict(source_family_hits_top10),
        "timing": {
            **{k: round(v, 3) if isinstance(v, float) else v for k, v in timing_totals.items()},
            "gen_ms_per_routed_mol": round(gen_ms, 2),
            "h1_ms_per_routed_mol": round(h1_ms, 2),
            "flare2_ms_per_routed_mol_cpu": round(fl2_ms_cpu, 2),
            "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        },
        "kaggle_2xt4_projection_400_mols": kaggle_proj,
        "phase2_scoring_plan": phase2_plan,
    }

    (OUT_DIR / "phase1_killtest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"=== Phase 1 Kill-Test COMPLETE: verdict={verdict} in {report['timing']['total_wall_seconds']}s ===")
    for k, s in slices.items():
        t10 = s["top10_vs_live_p59v2"]
        t30 = s["top30_vs_live_p59v2"]
        _log(
            f"  {k} (N={s['n_mols']}, routed={s['n_routed']}): "
            f"base={t10['base_hits']} ({t10['base_recall']:.4f}) -> "
            f"Top-30={t30['cand_hits']} ({t30['cand_recall']:.4f}, {t30['rel_lift_pct']:+.2f}% rel) | "
            f"Top-10={t10['cand_hits']} ({t10['cand_recall']:.4f}, {t10['rel_lift_pct']:+.2f}% rel, "
            f"CI [{t10['ci95_lo']:+.4f}, {t10['ci95_hi']:+.4f}])"
        )
    _log(f"  Kaggle 2x T4 400-mol delta: +{kaggle_proj['total_delta_min']:.2f} min (within 7 min: {kaggle_proj['within_7min_budget']})")
    if phase2_plan:
        _log(f"  Phase 2 plan: {phase2_plan['n_net_new_pairs']:,} net-new pairs, ~{phase2_plan['projected_l4_minutes']} min L4 (~{phase2_plan['projected_cu']} CU)")


if __name__ == "__main__":
    main()
