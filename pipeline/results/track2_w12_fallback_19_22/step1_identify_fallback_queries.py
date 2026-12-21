"""Step 1 (0-CU): Run strict 5-fold OOF `reach_v4_shift` baseline on dev04 and identify
exact isolated-fallback queries (`!promoted` and `n_live < 2`) per dataset, mode, and condition.

Writes worktree-local artifacts to `build/track2_w12_fallback_19_22/` and summary JSON to
`pipeline/results/track2_w12_fallback_19_22/step1_fallback_queries.json`.
Zero writes to `/home/dean/mass-spec/build/`, zero CASMI reads, zero GPU allocation.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import reference as REF
from pipeline.paths import GLACIER_V2_NEG_STORE, GLACIER_V2_POS_STORE, INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w8a_shift_slot import run_part1_slot_and_tier1 as P1
from pipeline.results.track2_w8a_shift_slot import run_part2_double_diff_shift as P36
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "track2_w12_fallback_19_22"
SIM_CACHE_PATH = WORK_DIR / "glacier_v2_shift_sim_cache.parquet"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
MODES: tuple[str, ...] = ("noref", "twins")
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CUT = 25
N_WORKERS = min(16, max(4, int(os.environ.get("SWARM_MAX_CORES", "16"))))

REACH_V4_POLICY = replace(
    P1.REACH_V3_P12,
    tier1_prob=0.96,
    tier1_margin=2.5,
    tail_kmax=5,
    tail_prob_threshold=0.04,
    tail_min_place=8,
    tail_slot_margin=0.0,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_or_load_shift_sims(
    items_by: Mapping[str, list[dict[str, Any]]],
    q_specs: Mapping[str, list[dict[str, Any]]],
) -> tuple[dict[tuple[str, str], tuple[np.ndarray, np.ndarray]], dict[str, str], dict[str, Any]]:
    all_parent_keys: set[str] = set()
    cand_smiles: dict[str, str] = {}
    needed_pkeys_pol: set[tuple[str, str]] = set()
    needed_ckeys_pol: set[tuple[str, str]] = set()

    for mode in MODES:
        for it in items_by[mode]:
            mid = str(it["molecule_id"])
            pols = {qs["polarity"] for qs in q_specs.get(mid, [])}
            if not pols:
                continue
            for novs in (it["novA"], it["novB"]):
                if not novs:
                    continue
                sp_arr = np.array([float(g.get("sp_plus_f", -1e9)) for g in novs], dtype=np.float64)
                for idx in np.argsort(-sp_arr, kind="mergesort")[: P36.TOP_K_SIM]:
                    g = novs[int(idx)]
                    pk = g.get("best_parent_key")
                    if not pk:
                        continue
                    pk_s = str(pk)
                    ck_s = str(g["key"])
                    all_parent_keys.add(pk_s)
                    cand_smiles[ck_s] = str(g.get("smiles", "") or "")
                    for pol in pols:
                        needed_pkeys_pol.add((pk_s, pol))
                        needed_ckeys_pol.add((ck_s, pol))

    tbl = pq.read_table(
        INPUTS / "clean" / "combined.parquet",
        columns=["molecule_key", "normalized_smiles"],
        filters=[("molecule_key", "in", sorted(all_parent_keys))],
    )
    parent_smiles: dict[str, str] = {}
    for mk, smi in zip(tbl["molecule_key"].to_pylist(), tbl["normalized_smiles"].to_pylist()):
        if mk and smi and str(mk) not in parent_smiles:
            parent_smiles[str(mk)] = str(smi)

    needed: dict[tuple[str, str], str] = {}
    for pk, pol in needed_pkeys_pol:
        if pk in parent_smiles:
            needed[(pk, pol)] = parent_smiles[pk]
    for ck, pol in needed_ckeys_pol:
        if ck in cand_smiles and cand_smiles[ck]:
            needed[(ck, pol)] = cand_smiles[ck]

    sims: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    if SIM_CACHE_PATH.is_file():
        df = pq.read_table(SIM_CACHE_PATH).to_pandas()
        for r in df.itertuples(index=False):
            m = np.asarray(r.mz, dtype=np.float64)
            w = np.sqrt(np.maximum(np.asarray(r.intensity, dtype=np.float64), 0.0))
            nrm = float(np.linalg.norm(w))
            if nrm > 0.0:
                w = w / nrm
            sims[(str(r.molecule_key), str(r.polarity))] = (m, w)
        _log(f"Loaded {len(sims):,} cached #36 sims from {SIM_CACHE_PATH}")

    missing = {kp: smi for kp, smi in needed.items() if kp not in sims}
    new_rows: list[tuple[str, str, list[float], list[float]]] = []
    if missing:
        for pol, sdir in (
            ("pos", GLACIER_V2_POS_STORE / "timsTOF" / "e35"),
            ("neg", GLACIER_V2_NEG_STORE / "MH_neg" / "timsTOF" / "e35"),
        ):
            want = {k for k, p in missing if p == pol}
            if not want or not sdir.is_dir():
                continue
            for pf in sorted(sdir.rglob("*.parquet")):
                t = pq.read_table(pf, columns=["molecule_key", "mz", "intensity"])
                mkeys = t["molecule_key"].to_pylist()
                hit_idx = [i for i, k in enumerate(mkeys) if str(k) in want and (str(k), pol) not in sims]
                if not hit_idx:
                    continue
                sub = t.take(hit_idx).to_pandas()
                for r in sub.itertuples(index=False):
                    k = str(r.molecule_key)
                    if (k, pol) in sims:
                        continue
                    mz_p, w_p = P36._prep_spectrum(r.mz, r.intensity, top_n=80, floor=0.002)
                    sims[(k, pol)] = (mz_p, w_p)
                    new_rows.append((k, pol, mz_p.astype(np.float32).tolist(), (w_p * w_p).astype(np.float32).tolist()))
        missing = {kp: smi for kp, smi in needed.items() if kp not in sims}

    sim_timing = {"n_simulated": len(missing), "n_parents_unique": len(parent_smiles), "n_workers": N_WORKERS, "elapsed_s": 0.0}
    if missing:
        by_pol: dict[str, list[tuple[str, str]]] = {"pos": [], "neg": []}
        for (k, pol), smi in sorted(missing.items()):
            by_pol[pol].append((k, smi))
        tasks = []
        for pol in ("pos", "neg"):
            arr = by_pol[pol]
            if not arr:
                continue
            csz = max(32, (len(arr) + N_WORKERS * 4 - 1) // (N_WORKERS * 4))
            for i in range(0, len(arr), csz):
                tasks.append((pol, arr[i : i + csz]))
        _log(f"Simulating {len(missing):,} missing #36 SMILES on {N_WORKERS} CPU workers...")
        t_s = time.time()
        with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=mp_worker_initializer) as ex:
            for part in ex.map(P36._sim_worker, tasks):
                new_rows.extend(part)
                for k, pol, ml, il in part:
                    m = np.asarray(ml, dtype=np.float64)
                    w = np.sqrt(np.maximum(np.asarray(il, dtype=np.float64), 0.0))
                    nrm = float(np.linalg.norm(w))
                    if nrm > 0.0:
                        w = w / nrm
                    sims[(k, pol)] = (m, w)
        sim_timing["elapsed_s"] = round(time.time() - t_s, 1)
        _log(f"Simulated {len(missing):,} #36 SMILES in {sim_timing['elapsed_s']}s")

    if new_rows:
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        seen = set()
        out_rows = []
        for k, pol, ml, il in new_rows:
            if (k, pol) not in seen:
                seen.add((k, pol))
                out_rows.append({"molecule_key": k, "polarity": pol, "mz": ml, "intensity": il})
        if SIM_CACHE_PATH.is_file():
            for r in pq.read_table(SIM_CACHE_PATH).to_pandas().itertuples(index=False):
                kp = (str(r.molecule_key), str(r.polarity))
                if kp not in seen:
                    seen.add(kp)
                    out_rows.append({"molecule_key": kp[0], "polarity": kp[1], "mz": list(r.mz), "intensity": list(r.intensity)})
        DC._atomic_write_parquet(SIM_CACHE_PATH, pd.DataFrame(out_rows))

    return sims, parent_smiles, sim_timing


def main() -> int:
    t0 = time.time()
    P36._register_shift_schema()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    masks = st["masks"]

    items_hyg: dict[str, list[dict[str, Any]]] = {}
    probs_v1: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for mode in MODES:
        raw_it = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        hyg_it = R51A._filter_items_e180(raw_it, e180)
        items_hyg[mode] = hyg_it
        pA, pB, diag = P2.run_oof(hyg_it, LIR.FEATURE_SCHEMA_V1)
        probs_v1[mode] = (pA, pB)
        _log(f"OOF hyg/v1/{mode}: AP={diag['mean_np_ap']}")

    ref = REF.Reference()
    q_specs, hide_by_ds_mode = P36.load_query_spectra_and_hides(ref)
    sims_e35, parent_smiles, sim_timing = build_or_load_shift_sims(items_hyg, q_specs)
    all_csmis = {
        str(g.get("smiles", ""))
        for m in MODES
        for it in items_hyg[m]
        for novs in (it["novA"], it["novB"])
        for g in novs
        if g.get("smiles")
    }
    mass_map = P36._exact_mass_map(sorted(set(parent_smiles.values()) | all_csmis))
    items_sh, _ = P36.attach_shift_features(items_hyg, ref, q_specs, hide_by_ds_mode, parent_smiles, sims_e35, mass_map)

    probs_sh: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for mode in MODES:
        pA, pB, diag = P2.run_oof(items_sh[mode], P36.SHIFT_SCHEMA_NAME)
        probs_sh[mode] = (pA, pB)
        _log(f"OOF hyg/v1_shift/{mode}: AP={diag['mean_np_ap']}")

    # Evaluate reach_v4_shift (0.50*p_v1 + 0.50*p_v1_shift) and collect exact fallback queries
    summary: dict[str, Any] = {"sim_timing": sim_timing, "by_mode": {}}
    fallback_queries: dict[str, dict[str, dict[str, list[str]]]] = {}

    for mode in MODES:
        pA_ens = [0.5 * a + 0.5 * b for a, b in zip(probs_v1[mode][0], probs_sh[mode][0])]
        pB_ens = [0.5 * a + 0.5 * b for a, b in zip(probs_v1[mode][1], probs_sh[mode][1])]
        ds_stats: dict[str, Any] = {}
        fq_mode: dict[str, dict[str, list[str]]] = {}

        for it, a, b in zip(items_sh[mode], pA_ens, pB_ens):
            ds = str(it["dataset"])
            mid = str(it["molecule_id"])
            if ds not in ds_stats:
                ds_stats[ds] = {
                    "n_total": 0,
                    "A_unpromoted": 0,
                    "A_unp_main_lt2": 0,
                    "A_unp_tot_lt2": 0,
                    "B_unpromoted": 0,
                    "B_unp_main_lt2": 0,
                    "B_unp_tot_lt2": 0,
                    "union_unp_main_lt2": 0,
                    "union_unp_tot_lt2": 0,
                }
                fq_mode[ds] = {
                    "A_unp_main_lt2": [],
                    "B_unp_main_lt2": [],
                    "A_unp_tot_lt2": [],
                    "B_unp_tot_lt2": [],
                }
            ds_stats[ds]["n_total"] += 1

            mA = LIR.admit_specialist_candidates(it["rows_A"], it["novA"], a, REACH_V4_POLICY, top_k=CUT)
            mB = LIR.admit_specialist_candidates(it["rows_B"], it["novB"], b, REACH_V4_POLICY, top_k=CUT)

            promA = bool(it["rows_A"][0].get("promoted", False)) if it["rows_A"] else False
            promB = bool(it["rows_B"][0].get("promoted", False)) if it["rows_B"] else False

            n_main_A = sum(
                1 for r in mA if r.get("is_generated") and float(r.get("specialist_prob", 0.0)) >= float(REACH_V4_POLICY.prob_threshold_slot1)
            )
            n_tot_A = sum(1 for r in mA if r.get("is_generated"))

            n_main_B = sum(
                1 for r in mB if r.get("is_generated") and float(r.get("specialist_prob", 0.0)) >= float(REACH_V4_POLICY.prob_threshold_slot1)
            )
            n_tot_B = sum(1 for r in mB if r.get("is_generated"))

            in_main = False
            in_tot = False
            if not promA:
                ds_stats[ds]["A_unpromoted"] += 1
                if n_main_A < 2:
                    ds_stats[ds]["A_unp_main_lt2"] += 1
                    fq_mode[ds]["A_unp_main_lt2"].append(mid)
                    in_main = True
                if n_tot_A < 2:
                    ds_stats[ds]["A_unp_tot_lt2"] += 1
                    fq_mode[ds]["A_unp_tot_lt2"].append(mid)
                    in_tot = True
            if not promB:
                ds_stats[ds]["B_unpromoted"] += 1
                if n_main_B < 2:
                    ds_stats[ds]["B_unp_main_lt2"] += 1
                    fq_mode[ds]["B_unp_main_lt2"].append(mid)
                    in_main = True
                if n_tot_B < 2:
                    ds_stats[ds]["B_unp_tot_lt2"] += 1
                    fq_mode[ds]["B_unp_tot_lt2"].append(mid)
                    in_tot = True
            if in_main:
                ds_stats[ds]["union_unp_main_lt2"] += 1
            if in_tot:
                ds_stats[ds]["union_unp_tot_lt2"] += 1

        summary["by_mode"][mode] = ds_stats
        fallback_queries[mode] = fq_mode
        tot_main = sum(v["union_unp_main_lt2"] for v in ds_stats.values())
        tot_tot = sum(v["union_unp_tot_lt2"] for v in ds_stats.values())
        _log(f"[{mode}] union (!promoted & n_main<2)={tot_main:,} | (!promoted & n_tot<2)={tot_tot:,}")
        for ds, v in ds_stats.items():
            _log(f"  {ds:26s} N={v['n_total']:4d} | A: unp={v['A_unpromoted']:4d} main<2={v['A_unp_main_lt2']:4d} tot<2={v['A_unp_tot_lt2']:4d} | B: unp={v['B_unpromoted']:4d} main<2={v['B_unp_main_lt2']:4d} tot<2={v['B_unp_tot_lt2']:4d}")

    summary["elapsed_seconds"] = round(time.time() - t0, 1)
    DC._atomic_write_json(RES_DIR / "step1_fallback_queries.json", summary)
    DC._atomic_write_json(WORK_DIR / "fallback_query_lists.json", fallback_queries)
    _log(f"Done in {summary['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
