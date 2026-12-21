"""Step 2b (0-CU): Run Idea #22 (`formula_rescue_gen`) STRICTLY on `reach_v4_shift`
isolated-fallback queries (`!promoted` & `n_live_main < 2`) across dev04, with `#51a`
e180-parent exclusion, and audit exact uncached `(molecule_id, key)` pair counts vs
installed `build/track2_reach_v2/score_cache/`.

Zero writes to main/build/, zero CASMI reads, zero GPU allocation.
"""
from __future__ import annotations

import argparse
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
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import formula_rescue_gen as FRG
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_formula_rescue import phase1_stage1_bench as P1_22
from pipeline.results.track2_formula_rescue import phase2_pools as P2_22
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "track2_w12_fallback_19_22"
OUT_22 = WORK_DIR / "rescue22_fallback"
INSTALLED = INPUTS / "track2_reach_v2" / "score_cache"
V1_LIB = INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json"
MODES: tuple[str, ...] = ("noref", "twins")
CHUNK = 150


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=min(16, max(4, int(os.environ.get("SWARM_MAX_CORES", "16")))))
    args = ap.parse_args()

    t0 = time.time()
    OUT_22.mkdir(parents=True, exist_ok=True)
    fq = json.loads((WORK_DIR / "fallback_query_lists.json").read_text(encoding="utf-8"))

    _, molecules, base, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    truth = J._load_truth_keys(tuple(DC.DEV_DATASETS), base=base)
    idx = Index()
    ref = Reference()
    e180 = R51A._load_e180()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False, exclude_keys=e180)
    mass_index = FRG.ParentFormulaMassIndex(pidx)
    mmp_lib = MEG.MMPLibrary.from_json(V1_LIB)
    _log(f"Loaded index/ref/pidx (e180 excluded={getattr(pidx, 'n_excluded_keys', 0):,})")

    all_uncached_pairs: dict[str, dict[tuple[str, str], str]] = {ds: {} for ds in DC.DEV_DATASETS}
    stats_out: dict[str, Any] = {"datasets": {}}

    for ds in DC.DEV_DATASETS:
        # Union of all fallback molecules needed for this dataset across modes/conditions
        ds_mols_set: set[str] = set()
        for mode in MODES:
            for cond in ("A", "B"):
                ds_mols_set.update(fq[mode][ds][f"{cond}_unp_main_lt2"])
        ds_mols = sorted(ds_mols_set)
        if not ds_mols:
            continue

        del_map = {m: set(truth.get(m, set())) for m in ds_mols}
        top2 = P1_22._cube_top2(base, ds)
        covered = {m: top2.get(m, []) for m in ds_mols}
        windows = FRG.formula_windows_from_stage(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "formula", ds_mols)
        rank_a, rank_b = P1_22._formula_rankings(ds, ds_mols, idx, del_map)
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        fs_all = VNS.load_flat_spectra(spectra_path, ds_mols)
        ms2_ev = GR.detect_ms2_conjugate_evidence(ds_mols, fs_all)

        # Installed Stage-2 scored keys for deduping
        sc_tbl = pq.read_table(INSTALLED / f"{ds}_stage2_scores.parquet", columns=["molecule_id", "key"])
        cached_keys = set(zip(sc_tbl["molecule_id"].to_pylist(), sc_tbl["key"].to_pylist()))

        ds_dir = OUT_22 / ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        ds_rec: dict[str, Any] = {"n_union_fallback_mols": len(ds_mols), "modes": {}}

        for mode in MODES:
            live = P2_22.live_pool(ds, mode)
            m_rec: dict[str, Any] = {}
            for cond in ("B", "A"):
                mols_c = sorted(fq[mode][ds][f"{cond}_unp_main_lt2"])
                pool_p = ds_dir / f"pool_{cond}_{mode}.parquet"
                pref_p = ds_dir / f"pref_{cond}_{mode}.parquet"
                if pool_p.is_file() and pref_p.is_file():
                    df_raw = pd.read_parquet(pool_p)
                    df_pref = pd.read_parquet(pref_p)
                else:
                    t_c = time.time()
                    pool: dict[str, list[dict[str, Any]]] = {}
                    for c0 in range(0, len(mols_c), CHUNK):
                        chunk = mols_c[c0 : c0 + CHUNK]
                        hid_c, _ = read_hide(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet", chunk, ref)
                        pool_c, _ = FRG.run_formula_rescue_stage1(
                            chunk,
                            VNS.load_flat_spectra(spectra_path, chunk),
                            ref,
                            pidx,
                            idx,
                            P1_22.BENCH_CFG,
                            windows_by_mol=windows,
                            ranking_by_mol=rank_b if cond == "B" else rank_a,
                            covered_by_mol=covered,
                            hidden=hid_c,
                            excluded_parent_keys_by_mol=del_map if cond == "B" else None,
                            deleted_keys_by_mol=del_map if cond == "B" else None,
                            mass_index=mass_index,
                            mmp_lib=mmp_lib,
                            ms2_evidence_by_mol=ms2_ev,
                            processes=int(args.processes),
                        )
                        pool.update(pool_c)
                    # Leak guard: zero answer parents in Cond B, zero e180 parents everywhere
                    if cond == "B":
                        n_leak = sum(1 for m, rows in pool.items() for r in rows if str(r["parent_key"]) in del_map[m])
                        assert n_leak == 0, f"Leak detected in {ds}/{mode}/{cond}: {n_leak}"
                    n_e180 = sum(1 for rows in pool.values() for r in rows if str(r["parent_key"]) in e180)
                    assert n_e180 == 0, f"e180 parent leak in {ds}/{mode}/{cond}: {n_e180}"
                    df_raw = P1_22._rows_frame(pool, ds, cond, mode)
                    df_pref = P2_22.prefilter(df_raw, live, cond, cap=P2_22.CAP, budget=P2_22.BUDGET)
                    df_raw.to_parquet(pool_p, index=False)
                    df_pref.to_parquet(pref_p, index=False)
                    _log(f"[{ds}/{mode}/{cond}] #22 raw={len(df_raw):,} pref={len(df_pref):,} on {len(mols_c):,} fallback mols ({time.time() - t_c:.1f}s)")

                for r in df_pref.itertuples(index=False):
                    mk = (str(r.molecule_id), str(r.key))
                    if mk not in cached_keys and mk not in all_uncached_pairs[ds]:
                        all_uncached_pairs[ds][mk] = str(r.smiles)
                m_rec[cond] = {
                    "n_fallback_mols": len(mols_c),
                    "n_raw_rows": int(len(df_raw)),
                    "n_pref_rows": int(len(df_pref)),
                    "n_mols_with_pref": int(df_pref["molecule_id"].nunique()) if len(df_pref) else 0,
                }
            ds_rec["modes"][mode] = m_rec
        ds_rec["n_uncached_pairs"] = len(all_uncached_pairs[ds])
        stats_out["datasets"][ds] = ds_rec
        _log(f"[{ds}] #22 total unique uncached pairs = {len(all_uncached_pairs[ds]):,}")

    total_uncached = sum(len(v) for v in all_uncached_pairs.values())
    stats_out["total_uncached_pairs"] = total_uncached
    stats_out["elapsed_seconds"] = round(time.time() - t0, 1)
    DC._atomic_write_json(RES_DIR / "step2b_rescue22_fallback_stats.json", stats_out)

    # Save uncached pairs table per dataset
    for ds, mp in all_uncached_pairs.items():
        rows = [{"molecule_id": m, "key": k, "smiles": smi} for (m, k), smi in sorted(mp.items())]
        pd.DataFrame(rows, columns=["molecule_id", "key", "smiles"]).to_parquet(OUT_22 / f"{ds}_uncached_pairs.parquet", index=False)

    _log(f"DONE #22 fallback Stage-1: total_uncached_pairs={total_uncached:,} in {stats_out['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
