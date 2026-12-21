"""Phase 1: Stage-1 Condition B reach of `mmp_edit` v2 over Unified Reach v2 Stage 1 (v1 library included).

For every dev04 dataset (folds 0-4 only; the `external_check` fold is never read), in Condition B
(`noref` hides, the answer deleted from the index and excluded as a parent):

1. Unified Reach v2 Stage 1, raw generator reach, exactly as the v1 failure audit
   (`pipeline/results/track2_mmp_edit/audit_misses.py`) ran it: `vnp1` (24/mol) -> `regio_swap`
   (120/mol) -> `vnp2` (24/mol) -> `glyco_recomb` (24 + 32/mol), each on the molecules still missed,
   then `mmp_edit` v1 with the v1 benchmark caps (`mine_and_benchmark.py`: Mode A 64/mol,
   Mode B 16 parents at `modcos >= 0.45`, top 200 deltas, 64/mol).
2. `mmp_edit` v1 and v2 on EVERY molecule at the same benchmark caps (v2: top 400 deltas, its own
   `MMPApplyConfig`), so the pool that v2 adds over v1 and its precision are measured on all molecules.
3. Truly disjoint rescues = molecules whose answer v2 generates and that step 1 misses.

ZERO reads of CASMI 2022 transfer or CASMI 2017; no GPU; writes only to this checkout's `build/` and to
`pipeline/results/track2_mmp_edit_v2/stage1_disjoint_dev04.json`.

Run: `SWARM_MAX_CORES=5 nice -n 10 .venv/bin/python -I pipeline/results/track2_mmp_edit_v2/stage1_benchmark.py`
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import deep_reach_gen as DRG
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT
from pipeline.threading_guard import mp_worker_initializer

DEV04 = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS = DEV04[:3]
FOLDS = {"0", "1", "2", "3", "4"}
V1_LIB = INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json"
V2_LIB = OUT / "track2_mmp_edit_v2" / "coconut_mmp_lib_v2.json"
CACHE = OUT / "track2_mmp_edit_v2" / "stage1"
RES_DIR = Path(__file__).resolve().parent

# Benchmark caps (identical to the v1 benchmark for both libraries; v2 also widens the delta list)
BENCH = {
    "mode_a_max_cands": 64,
    "mode_a_max_per_seed": 24,
    "mode_b_max_parents": 16,
    "mode_b_min_modcos": 0.45,
    "mode_b_max_cands": 64,
    "mode_b_max_per_parent": 16,
    "v1_top_n_deltas": 200,
    "v2_top_n_deltas": 400,
}

_W: dict[str, Any] = {}


def _winit(lib_path: str, cfg: dict | None) -> None:
    mp_worker_initializer()
    _W["idx"] = Index()
    _W["lib"] = MEG.MMPLibrary.from_json(Path(lib_path))
    _W["cfg"] = MEG.MMPApplyConfig(**cfg) if cfg is not None else None


def _wseed(args: tuple) -> dict:
    seeds, dels = args
    out, _ = MEG.generate_mmp_seed_edits(
        seeds, _W["idx"], _W["lib"], deleted_keys_by_mol=dels,
        max_candidates_per_mol=BENCH["mode_a_max_cands"], max_products_per_seed=BENCH["mode_a_max_per_seed"],
        apply_cfg=_W["cfg"],
    )
    return out


def _wparent(args: tuple) -> dict:
    parents, dels = args
    out, _ = MEG.generate_mmp_parent_edits(
        parents, _W["idx"], _W["lib"], deleted_keys_by_mol=dels,
        max_candidates_per_mol=BENCH["mode_b_max_cands"], max_products_per_parent=BENCH["mode_b_max_per_parent"],
        apply_cfg=_W["cfg"],
    )
    return out


def _chunks(mids: list[str], n: int) -> list[list[str]]:
    if not mids:
        return []
    size = max(1, int(np.ceil(len(mids) / max(1, n))))
    return [mids[i : i + size] for i in range(0, len(mids), size)]


def run_mmp_parallel(
    lib_path: Path,
    cfg: dict | None,
    seeds: dict[str, list[dict]],
    parents: dict[str, list[dict]],
    dels: dict[str, set[str]],
    processes: int,
) -> tuple[dict[str, list[dict]], dict[str, list[dict]], float]:
    """Mode A and Mode B candidate generation, parallel over molecule chunks (same functions as production)."""
    t0 = time.time()
    mids = sorted(set(seeds) | set(parents))
    chunks = _chunks(mids, processes * 6)
    out_a: dict[str, list[dict]] = {}
    out_b: dict[str, list[dict]] = {}
    with ProcessPoolExecutor(
        max_workers=processes, mp_context=get_context("spawn"), initializer=_winit, initargs=(str(lib_path), cfg),
    ) as ex:
        a_tasks = [({m: seeds.get(m, []) for m in ch}, {m: dels.get(m, set()) for m in ch}) for ch in chunks]
        b_tasks = [({m: parents.get(m, []) for m in ch}, {m: dels.get(m, set()) for m in ch}) for ch in chunks]
        for res in ex.map(_wseed, a_tasks):
            out_a.update(res)
        for res in ex.map(_wparent, b_tasks):
            out_b.update(res)
    return out_a, out_b, round(time.time() - t0, 1)


def _baseline_cascade(
    ds: str,
    mids: list[str],
    top_formulas: dict[str, list[int]],
    seeds_b: dict[str, list[dict]],
    del_map: dict[str, set[str]],
    ref: Reference,
    idx: Index,
    pidx: VNG.RefParentIndex,
    processes: int,
) -> dict[str, str]:
    """`deep_reach + glyco_recomb` raw Stage-1 cascade (audit_misses.py parameters). Returns mol -> hit source."""
    spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
    hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"
    hit: dict[str, str] = {}

    def _rem() -> list[str]:
        return [m for m in mids if m not in hit]

    rem = _rem()
    if rem:
        fs = VNS.load_flat_spectra(spectra_path, rem)
        hd, _ = read_hide(hide_p, rem, ref)
        p1, _ = VNG.find_grounded_parents(
            rem, {m: top_formulas[m] for m in rem}, fs, ref, pidx,
            hidden=hd, excluded_parent_keys_by_mol={m: del_map[m] for m in rem},
            max_parents_per_mol=12, min_modcos=0.45,
        )
        v1, _ = VNG.generate_grounded_virtual_candidates(
            p1, idx, deleted_keys_by_mol={m: del_map[m] for m in rem}, max_virtual_per_mol=24, processes=processes,
        )
        for m in rem:
            if {r["key"] for r in v1.get(m, ())} & del_map[m]:
                hit[m] = "vnp1"
    rem = _rem()
    if rem:
        vr, _ = DRG.generate_regio_swap_candidates(
            {m: seeds_b[m] for m in rem}, idx, deleted_keys_by_mol={m: del_map[m] for m in rem},
            max_candidates_per_mol=120, paired_cap_per_seed=32, include_paired=True, processes=processes,
        )
        for m in rem:
            if {r["key"] for r in vr.get(m, ())} & del_map[m]:
                hit[m] = "regio"
    rem = _rem()
    if rem:
        fs = VNS.load_flat_spectra(spectra_path, rem)
        hd, _ = read_hide(hide_p, rem, ref)
        p2, _ = DRG.find_grounded_2step_parents(
            rem, {m: top_formulas[m] for m in rem}, fs, ref, pidx,
            hidden=hd, excluded_parent_keys_by_mol={m: del_map[m] for m in rem},
            max_parents_per_mol=8, min_modcos=0.45,
        )
        v2, _ = DRG.generate_grounded_2step_candidates(
            p2, idx, deleted_keys_by_mol={m: del_map[m] for m in rem}, max_virtual_per_mol=24, processes=processes,
        )
        for m in rem:
            if {r["key"] for r in v2.get(m, ())} & del_map[m]:
                hit[m] = "vnp2"
    rem = _rem()
    if rem:
        fs = VNS.load_flat_spectra(spectra_path, rem)
        hd, _ = read_hide(hide_p, rem, ref)
        ms2_ev = GR.detect_ms2_conjugate_evidence(rem, fs)
        pg, _ = GR.find_grounded_conjugate_parents(
            rem, {m: top_formulas[m] for m in rem}, fs, ref, pidx,
            hidden=hd, excluded_parent_keys_by_mol={m: del_map[m] for m in rem},
            max_parents_per_mol=10, min_modcos=0.45,
        )
        vg1, _ = GR.generate_conjugate_recomb_candidates(
            pg, idx, ms2_evidence_by_mol=ms2_ev, deleted_keys_by_mol={m: del_map[m] for m in rem},
            max_virtual_per_mol=24, processes=processes,
        )
        vg2, _ = GR.generate_core_recomb_candidates(
            {m: seeds_b[m] for m in rem}, idx, deleted_keys_by_mol={m: del_map[m] for m in rem},
            max_candidates_per_mol=32, processes=processes,
        )
        for m in rem:
            if ({r["key"] for r in vg1.get(m, ())} | {r["key"] for r in vg2.get(m, ())}) & del_map[m]:
                hit[m] = "glyco"
    return hit


def _slim(rows: list[dict]) -> list[dict]:
    keep = ("key", "smiles", "formula_key", "mmp_count", "mmp_type", "mmp_tx", "source", "seed_rank", "parent_key", "parent_modcos")
    return [{k: r[k] for k in keep if k in r} for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=5)
    ap.add_argument("--datasets", nargs="*", default=list(DEV04))
    ap.add_argument("--v2-lib", type=Path, default=V2_LIB)
    ap.add_argument("--reuse", action="store_true", help="reuse cached per-dataset stage-1 results")
    args = ap.parse_args()
    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)

    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys(DEV04, base=base)
    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", DEV04, ("noref",))
    lib_v1 = MEG.MMPLibrary.from_json(V1_LIB)
    lib_v2 = MEG.MMPLibrary.from_json(args.v2_lib)
    cfg_v2 = MEG.MMPApplyConfig.from_library(lib_v2)
    cfg_v2_dict = asdict(cfg_v2)

    per_ds: dict[str, Any] = {}
    rescues: list[dict] = []
    for ds in args.datasets:
        t_ds = time.time()
        cache_p = CACHE / f"{ds}_stage1.json"
        sub = molecules[(molecules["dataset"].astype(str) == ds) & (molecules["fold"].astype(str).isin(FOLDS))]
        mids = sorted(m for m in sub["molecule_id"].astype(str).tolist() if truth.get(m))
        del_map = {m: set(truth[m]) for m in mids}
        if args.reuse and cache_p.is_file():
            rec = json.loads(cache_p.read_text(encoding="utf-8"))
        else:
            rk_df = pq.read_table(base_dirs[(ds, "noref")] / "ranked.parquet").to_pandas()
            by_mid = {str(m): g.sort_values("rank", kind="mergesort") for m, g in rk_df.groupby("molecule_id", sort=False)}
            top_formulas: dict[str, list[int]] = {}
            seeds_b: dict[str, list[dict]] = {}
            for m in mids:
                g = by_mid.get(m)
                if g is None or g.empty:
                    top_formulas[m], seeds_b[m] = [], []
                    continue
                gb = g[~g["key"].astype(str).isin(del_map[m])]
                seen_f: list[int] = []
                for fk in gb.sort_values("formula_rank", kind="mergesort")["formula_key"].to_numpy(np.uint64):
                    if int(fk) not in seen_f:
                        seen_f.append(int(fk))
                        if len(seen_f) >= 2:
                            break
                top_formulas[m] = seen_f
                seeds_b[m] = [
                    {"smiles": str(r["smiles"]), "formula_key": int(r["formula_key"]), "rank": i,
                     "score": float(r["score"]), "key": str(r["key"])}
                    for i, (_, r) in enumerate(gb.head(5).iterrows(), start=1)
                ]

            t_c = time.time()
            casc = _baseline_cascade(ds, mids, top_formulas, seeds_b, del_map, ref, idx, pidx, args.processes)
            sec_casc = round(time.time() - t_c, 1)
            print(f"[{ds}] cascade: {len(casc)}/{len(mids)} reached in {sec_casc}s", flush=True)

            spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
            hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"
            fs = VNS.load_flat_spectra(spectra_path, mids)
            hd, _ = read_hide(hide_p, mids, ref)
            par: dict[str, dict] = {}
            sec_par: dict[str, float] = {}
            for tag, lib, ndel in (("v1", lib_v1, BENCH["v1_top_n_deltas"]), ("v2", lib_v2, BENCH["v2_top_n_deltas"])):
                t_p = time.time()
                par[tag], _ = MEG.find_mmp_grounded_parents(
                    mids, top_formulas, fs, ref, pidx, lib, hidden=hd, excluded_parent_keys_by_mol=del_map,
                    top_n_deltas=ndel, max_parents_per_mol=BENCH["mode_b_max_parents"], min_modcos=BENCH["mode_b_min_modcos"],
                )
                sec_par[tag] = round(time.time() - t_p, 1)
            a1, b1, s1 = run_mmp_parallel(V1_LIB, None, seeds_b, par["v1"], del_map, args.processes)
            print(f"[{ds}] mmp v1: {s1}s (parents {sec_par['v1']}s)", flush=True)
            a2, b2, s2 = run_mmp_parallel(args.v2_lib, cfg_v2_dict, seeds_b, par["v2"], del_map, args.processes)
            print(f"[{ds}] mmp v2: {s2}s (parents {sec_par['v2']}s)", flush=True)
            rec = {
                "dataset": ds,
                "mids": mids,
                "cascade_hit": casc,
                "v1_a": {m: _slim(a1.get(m, [])) for m in mids},
                "v1_b": {m: _slim(b1.get(m, [])) for m in mids},
                "v2_a": {m: _slim(a2.get(m, [])) for m in mids},
                "v2_b": {m: _slim(b2.get(m, [])) for m in mids},
                "n_parents_v1": int(sum(len(v) for v in par["v1"].values())),
                "n_parents_v2": int(sum(len(v) for v in par["v2"].values())),
                "seconds": {"cascade": sec_casc, "parents": sec_par, "mmp_v1": s1, "mmp_v2": s2},
            }
            DC._atomic_write_json(cache_p, rec)

        # ---- analysis ----
        n = len(mids)
        casc = rec["cascade_hit"]
        cnt = Counter()
        added_total = 0
        added_ans = 0
        v2_total = 0
        v1_total = 0
        type_hits = Counter()
        for m in mids:
            tk = del_map[m]
            k_v1 = {r["key"] for r in rec["v1_a"][m]} | {r["key"] for r in rec["v1_b"][m]}
            v2_rows = rec["v2_a"][m] + rec["v2_b"][m]
            k_v2 = {r["key"] for r in v2_rows}
            added = k_v2 - k_v1
            v1_total += len(k_v1)
            v2_total += len(k_v2)
            added_total += len(added)
            added_ans += len(added & tk)
            hit_c = m in casc
            hit_v1 = bool(k_v1 & tk)
            hit_v2 = bool(k_v2 & tk)
            cnt["cascade"] += int(hit_c)
            cnt["v1"] += int(hit_v1)
            cnt["v2"] += int(hit_v2)
            cnt["baseline_reach"] += int(hit_c or hit_v1)
            cnt["with_v2_reach"] += int(hit_c or hit_v1 or hit_v2)
            cnt["v1_only_vs_v2"] += int(hit_v1 and not hit_v2)
            if hit_v2 and not (hit_c or hit_v1):
                hits_a = [r for r in rec["v2_a"][m] if r["key"] in tk]
                hits_b = [r for r in rec["v2_b"][m] if r["key"] in tk]
                best = (hits_b or hits_a)[0]
                pos_a = next((i for i, r in enumerate(rec["v2_a"][m], 1) if r["key"] in tk), None)
                pos_b = next((i for i, r in enumerate(rec["v2_b"][m], 1) if r["key"] in tk), None)
                fix = {"ring_edit": "b_ring_edit", "two_cut": "c_two_cut"}.get(best.get("mmp_type", ""), "a_one_cut")
                type_hits[fix] += 1
                rescues.append({
                    "dataset": ds,
                    "molecule_id": m,
                    "hit_mode_a": bool(hits_a),
                    "hit_mode_b": bool(hits_b),
                    "pos_in_mode_a": pos_a,
                    "pos_in_mode_b": pos_b,
                    "fix": fix,
                    "mmp_type": best.get("mmp_type"),
                    "mmp_tx": best.get("mmp_tx"),
                    "mmp_count": best.get("mmp_count"),
                    "parent_modcos": best.get("parent_modcos"),
                    "seed_rank": best.get("seed_rank"),
                })
        disjoint = cnt["with_v2_reach"] - cnt["baseline_reach"]
        per_ds[ds] = {
            "n_folds_0_4": n,
            "baseline_reach_unified_v2_stage1": cnt["baseline_reach"],
            "baseline_reach_pct": round(100.0 * cnt["baseline_reach"] / max(1, n), 2),
            "cascade_reach": cnt["cascade"],
            "v1_mmp_reach_alone": cnt["v1"],
            "v2_mmp_reach_alone": cnt["v2"],
            "v1_hit_but_v2_miss": cnt["v1_only_vs_v2"],
            "missed_by_baseline": n - cnt["baseline_reach"],
            "disjoint_rescues_v2": disjoint,
            "disjoint_by_fix": dict(type_hits),
            "reach_with_v2": cnt["with_v2_reach"],
            "reach_with_v2_pct": round(100.0 * cnt["with_v2_reach"] / max(1, n), 2),
            "mean_v1_pool_per_mol": round(v1_total / max(1, n), 2),
            "mean_v2_pool_per_mol": round(v2_total / max(1, n), 2),
            "mean_added_by_v2_per_mol": round(added_total / max(1, n), 2),
            "added_pool_answers": added_ans,
            "added_pool_precision": round(added_ans / max(1, added_total), 5),
            "n_parents_v1": rec.get("n_parents_v1"),
            "n_parents_v2": rec.get("n_parents_v2"),
            "seconds": rec.get("seconds"),
        }
        print(f"[{ds}] {json.dumps(per_ds[ds])} ({time.time()-t_ds:.1f}s)", flush=True)

    np_tot = Counter()
    for ds in NP_DATASETS:
        if ds not in per_ds:
            continue
        for k in ("n_folds_0_4", "baseline_reach_unified_v2_stage1", "missed_by_baseline", "disjoint_rescues_v2", "reach_with_v2", "added_pool_answers"):
            np_tot[k] += int(per_ds[ds][k])
    np_summary = dict(np_tot)
    if np_tot:
        np_summary["baseline_reach_pct"] = round(100.0 * np_tot["baseline_reach_unified_v2_stage1"] / max(1, np_tot["n_folds_0_4"]), 2)
        np_summary["reach_with_v2_pct"] = round(100.0 * np_tot["reach_with_v2"] / max(1, np_tot["n_folds_0_4"]), 2)
        np_summary["early_stop_threshold"] = 12
        np_summary["early_stop_triggered"] = bool(np_tot["disjoint_rescues_v2"] < 12)
    report = {
        "stage": "Stage-1 Condition B (noref), raw generator reach",
        "folds": sorted(FOLDS),
        "bench_caps": BENCH,
        "v1_library": str(V1_LIB),
        "v2_library": str(args.v2_lib),
        "v2_apply_config": cfg_v2_dict,
        "casmi_files_read": 0,
        "datasets": per_ds,
        "np_0_4_total": np_summary,
        "rescues": rescues,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = RES_DIR / "stage1_disjoint_dev04.json"
    if set(args.datasets) != set(DEV04):
        out_p = RES_DIR / f"stage1_disjoint_{'_'.join(sorted(d.split('_')[0] for d in args.datasets))}.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"np_0_4 total: {json.dumps(np_summary)}", flush=True)
    print(f"Wrote {out_p} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
