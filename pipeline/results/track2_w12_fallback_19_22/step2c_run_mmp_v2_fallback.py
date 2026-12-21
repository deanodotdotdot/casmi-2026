"""Step 2c (0-CU): Run Idea #19 (`mmp_edit` v2) STRICTLY on `reach_v4_shift`
isolated-fallback queries (`!promoted` & `n_live_main < 2`) across dev04, with `#51a`
e180-parent exclusion, Stage-1 `FLARE v2 + ens4_AB_ema` prefilter (top k=8 net-new vs
live pool), and audit exact uncached `(molecule_id, key)` pair counts (alone and union
with #22) vs installed `build/track2_reach_v2/score_cache/`.

Zero writes to main/build/, zero CASMI reads, zero GPU allocation.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_formula_rescue import phase2_pools as P2_22
from pipeline.results.track2_mmp_edit_v2 import stage1_benchmark as S1_19
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "track2_w12_fallback_19_22"
OUT_19 = WORK_DIR / "mmp19_fallback"
OUT_22 = WORK_DIR / "rescue22_fallback"
V2_LIB = WORK_DIR / "coconut_mmp_lib_v2.json"
INSTALLED = INPUTS / "track2_reach_v2" / "score_cache"
MODES: tuple[str, ...] = ("noref", "twins")
K_TOP = 8
SOURCE = "mmp_edit_v2"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _extract_seeds_and_top2(rk_df: pd.DataFrame, mols: list[str], del_map: dict[str, set[str]] | None) -> tuple[dict[str, list[dict]], dict[str, list[int]]]:
    by_mid = {str(m): g.sort_values("rank", kind="mergesort") for m, g in rk_df.groupby("molecule_id", sort=False)}
    seeds: dict[str, list[dict]] = {}
    top2: dict[str, list[int]] = {}
    for m in mols:
        df_m = by_mid.get(m)
        if df_m is None or df_m.empty:
            seeds[m] = []
            top2[m] = []
            continue
        if del_map is not None:
            df_m = df_m[~df_m["key"].astype(str).isin(del_map.get(m, set()))]
        seeds[m] = [
            {
                "smiles": str(r["smiles"]),
                "formula_key": int(r["formula_key"]),
                "rank": i,
                "score": float(r["score"]),
                "key": str(r["key"]),
            }
            for i, (_, r) in enumerate(df_m.head(5).iterrows(), start=1)
        ]
        fks: list[int] = []
        for fk in df_m["formula_key"].to_numpy(np.uint64):
            fi = int(fk)
            if fi not in fks:
                fks.append(fi)
                if len(fks) >= 2:
                    break
        top2[m] = fks
    return seeds, top2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=min(16, max(4, int(os.environ.get("SWARM_MAX_CORES", "16")))))
    args = ap.parse_args()

    t0 = time.time()
    if not V2_LIB.is_file():
        raise FileNotFoundError(f"Missing {V2_LIB}; run step2a_mine_mmp_v2_lib.py first")
    OUT_19.mkdir(parents=True, exist_ok=True)
    fq = json.loads((WORK_DIR / "fallback_query_lists.json").read_text(encoding="utf-8"))

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(tuple(DC.DEV_DATASETS), base=base)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", DC.DEV_DATASETS, MODES)

    idx = Index()
    ref = Reference()
    e180 = R51A._load_e180()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False, exclude_keys=e180)
    lib_v2 = MEG.MMPLibrary.from_json(V2_LIB)
    cfg_v2 = asdict(MEG.MMPApplyConfig.from_library(lib_v2))
    pf_cfg = DRW.WideStage1Config()
    _log(f"Loaded v2 lib ({len(lib_v2.transforms):,} transforms) + pidx (e180 excluded={getattr(pidx, 'n_excluded_keys', 0):,})")

    all_uncached_19: dict[str, dict[tuple[str, str], str]] = {ds: {} for ds in DC.DEV_DATASETS}
    all_uncached_union: dict[str, dict[tuple[str, str], str]] = {ds: {} for ds in DC.DEV_DATASETS}
    stats_out: dict[str, Any] = {"datasets": {}}

    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        ds_mols_set: set[str] = set()
        for mode in MODES:
            for cond in ("A", "B"):
                ds_mols_set.update(fq[mode][ds][f"{cond}_unp_main_lt2"])
        ds_mols = sorted(ds_mols_set)
        if not ds_mols:
            continue

        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        kmols = list(known["mols"])
        kset = set(kmols)
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        fs_all = VNS.load_flat_spectra(spectra_path, ds_mols)
        spec_rk = read_spectra(spectra_path, kmols, ranker_columns=True)

        sc_tbl = pq.read_table(INSTALLED / f"{ds}_stage2_scores.parquet", columns=["molecule_id", "key"])
        cached_keys = set(zip(sc_tbl["molecule_id"].to_pylist(), sc_tbl["key"].to_pylist()))

        # Load #22 uncached pairs for union count
        p22_path = OUT_22 / f"{ds}_uncached_pairs.parquet"
        if p22_path.is_file():
            df22 = pd.read_parquet(p22_path)
            for r in df22.itertuples(index=False):
                all_uncached_union[ds][(str(r.molecule_id), str(r.key))] = str(r.smiles)

        ds_dir = OUT_19 / ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        ens4_cache: dict[tuple[str, str], float] = {}
        fl2_cache: dict[tuple[str, str], float] = {}

        # Step A: generate raw v2 pools for all 4 (mode, cond) cases on fallback queries
        raw_pools: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
        all_pairs_to_pf: list[tuple[str, str]] = []
        ds_rec: dict[str, Any] = {"n_union_fallback_mols": len(ds_mols), "modes": {}}

        for mode in MODES:
            rk_df = pq.read_table(base_dirs[(ds, mode)] / "ranked.parquet").to_pandas()
            live = P2_22.live_pool(ds, mode)
            for cond in ("B", "A"):
                mols_c = [m for m in sorted(fq[mode][ds][f"{cond}_unp_main_lt2"]) if m in kset]
                sel_p = ds_dir / f"sel_{cond}_{mode}.json"
                if sel_p.is_file():
                    sel_d = json.loads(sel_p.read_text(encoding="utf-8"))
                    raw_pools[(mode, cond)] = sel_d
                    continue

                t_c = time.time()
                dels = {m: set(truth.get(m, set())) for m in mols_c} if cond == "B" else {m: set() for m in mols_c}
                seeds, top2 = _extract_seeds_and_top2(rk_df, mols_c, dels if cond == "B" else None)
                hid_c, _ = read_hide(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet", mols_c, ref)
                parents_b, _ = MEG.find_mmp_grounded_parents(
                    mols_c,
                    top2,
                    fs_all,
                    ref,
                    pidx,
                    lib_v2,
                    hidden=hid_c,
                    excluded_parent_keys_by_mol=dels if cond == "B" else None,
                    max_parents_per_mol=S1_19.BENCH["mode_b_max_parents"],
                    min_modcos=S1_19.BENCH["mode_b_min_modcos"],
                    top_n_deltas=S1_19.BENCH["v2_top_n_deltas"],
                )
                out_a, out_b, _ = S1_19.run_mmp_parallel(
                    V2_LIB, cfg_v2, seeds, parents_b, dels, processes=int(args.processes)
                )
                # Merge Mode B (grounded parent) then Mode A (seed), subtract live pool keys
                added: dict[str, list[dict[str, Any]]] = {}
                for m in mols_c:
                    have = live.get((m, cond), set())
                    seen: set[str] = set()
                    rows_m: list[dict[str, Any]] = []
                    for tag, src_rows in (("v2_b", out_b.get(m, ())), ("v2_a", out_a.get(m, ()))):
                        for r in src_rows:
                            k = str(r["key"])
                            if k in have or k in seen:
                                continue
                            # Leak guard
                            if cond == "B" and str(r.get("best_parent_key", "")) in dels[m]:
                                raise RuntimeError(f"Answer parent leak in #19 {ds}/{mode}/{cond}/{m}")
                            if str(r.get("best_parent_key", "")) in e180:
                                raise RuntimeError(f"e180 parent leak in #19 {ds}/{mode}/{cond}/{m}")
                            seen.add(k)
                            rows_m.append(dict(r, mode=tag))
                    if rows_m:
                        added[m] = rows_m
                        for r in rows_m:
                            all_pairs_to_pf.append((m, str(r["smiles"])))
                raw_pools[(mode, cond)] = added
                _log(f"[{ds}/{mode}/{cond}] #19 raw net-new={sum(len(v) for v in added.values()):,} on {len(added):,}/{len(mols_c):,} mols ({time.time() - t_c:.1f}s)")

        # Step B: Score all unique net-new pairs once with FLARE v2 + ens4_AB_ema
        if all_pairs_to_pf:
            uniq_pf = list(dict.fromkeys(all_pairs_to_pf))
            _log(f"[{ds}] Stage-1 prefiltering {len(uniq_pf):,} unique #19 (mol, smiles) pairs...")
            t_pf = time.time()
            n_proc = int(args.processes)
            DRW.score_pairs_ens4(
                kmols, uniq_pf, spectra_path, known["rk_stats"], ens4_cache,
                processes=max(1, n_proc - 2), threads=2, spec_rk=spec_rk,
            )
            DRW.score_pairs_flare2(
                kmols, uniq_pf, spectra_path, fl2_cache,
                processes=max(1, n_proc // 2), spec_rk=spec_rk,
            )
            _log(f"[{ds}] Stage-1 prefilter done in {time.time() - t_pf:.1f}s")

        # Step C: Select top K_TOP per molecule and save
        for mode in MODES:
            m_rec: dict[str, Any] = {}
            for cond in ("B", "A"):
                sel_p = ds_dir / f"sel_{cond}_{mode}.json"
                if sel_p.is_file():
                    sel_d = json.loads(sel_p.read_text(encoding="utf-8"))
                else:
                    added = raw_pools[(mode, cond)]
                    sel_d: dict[str, list[dict[str, Any]]] = {}
                    for m, pool in added.items():
                        e_map = {str(r["smiles"]): ens4_cache.get((m, str(r["smiles"])), float("nan")) for r in pool}
                        f_map = {str(r["smiles"]): fl2_cache.get((m, str(r["smiles"])), float("nan")) for r in pool}
                        sel = DRW.score_and_select_pool_for_mol(
                            pool, source=SOURCE, cap=K_TOP, ens4_scores=e_map, flare2_scores=f_map, cfg=pf_cfg, buffer_extra=0,
                        )
                        if sel:
                            # Normalize through merge_reach_v2_sources so flags match specialist schema
                            merged = DRS.merge_reach_v2_sources([m], {}, mmp_by_mol={m: sel}).get(m, [])
                            sel_d[m] = merged
                    DC._atomic_write_json(sel_p, sel_d)

                n_rows = 0
                for m, rows in sel_d.items():
                    n_rows += len(rows)
                    for r in rows:
                        mk = (str(m), str(r["key"]))
                        if mk not in cached_keys:
                            if mk not in all_uncached_19[ds]:
                                all_uncached_19[ds][mk] = str(r["smiles"])
                            if mk not in all_uncached_union[ds]:
                                all_uncached_union[ds][mk] = str(r["smiles"])
                m_rec[cond] = {
                    "n_fallback_mols": len(fq[mode][ds][f"{cond}_unp_main_lt2"]),
                    "n_sel_rows": n_rows,
                    "n_mols_with_sel": len(sel_d),
                }
            ds_rec["modes"][mode] = m_rec

        ds_rec["n_uncached_19"] = len(all_uncached_19[ds])
        ds_rec["n_uncached_union_19_22"] = len(all_uncached_union[ds])
        stats_out["datasets"][ds] = ds_rec
        _log(f"[{ds}] #19 uncached={len(all_uncached_19[ds]):,} | union(#19+#22) uncached={len(all_uncached_union[ds]):,}")

    tot_19 = sum(len(v) for v in all_uncached_19.values())
    tot_union = sum(len(v) for v in all_uncached_union.values())
    stats_out["total_uncached_19"] = tot_19
    stats_out["total_uncached_union_19_22"] = tot_union
    stats_out["elapsed_seconds"] = round(time.time() - t0, 1)
    DC._atomic_write_json(RES_DIR / "step2c_mmp19_fallback_stats.json", stats_out)

    # Write combined uncached pairs parquet for Stage-2 scoring (CPU or Colab plan)
    all_rows = []
    for ds in DC.DEV_DATASETS:
        rows_19 = [{"molecule_id": m, "key": k, "smiles": smi} for (m, k), smi in sorted(all_uncached_19[ds].items())]
        pd.DataFrame(rows_19, columns=["molecule_id", "key", "smiles"]).to_parquet(OUT_19 / f"{ds}_uncached_pairs.parquet", index=False)
        rows_u = [{"dataset": ds, "molecule_id": m, "key": k, "smiles": smi} for (m, k), smi in sorted(all_uncached_union[ds].items())]
        pd.DataFrame(rows_u, columns=["dataset", "molecule_id", "key", "smiles"]).to_parquet(WORK_DIR / f"{ds}_union_uncached_pairs.parquet", index=False)
        all_rows.extend(rows_u)
    pd.DataFrame(all_rows, columns=["dataset", "molecule_id", "key", "smiles"]).to_parquet(WORK_DIR / "all_union_uncached_pairs.parquet", index=False)

    _log(f"DONE #19 fallback Stage-1: total_uncached_19={tot_19:,}, total_uncached_union_19_22={tot_union:,} in {stats_out['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
