"""Phase 1 of Idea #22: is the answer the formula rescue reaches already in Reach v2's production Stage-1 pool?

`phase1_stage1_bench.py` calls a rescue disjoint only when a generous Reach v2 raw union (pre-filter, wide caps) lacks
the answer: a lower bound. This script rebuilds, for every molecule the rescue reaches in Condition B, the pool that
Reach v2 actually hands to Stage 2 in production (`deep_reach_stage`, `deep_reach_stage1_mode=flare_v2`):

  vnp1 (12 parents, modcos >= 0.50, 24 raw) + vnp2 (8 parents, >= 0.55, 16 raw) + regio (120 raw, 16 paired per seed)
  -> `deep_reach_wide.prefilter_wide_stage1` (ens4 screen 32 -> FLARE v2 + ens4 rank, caps 10 / 6 / 10)
  + glyco conjugate (8 parents, >= 0.55, 4 per molecule) + glyco core recomb (4)
  + mmp parent edits (12 parents, >= 0.50, top 120 deltas, 4 per molecule, 8 per parent) + mmp seed edits (4, 12 per seed)

in Condition B the way the Reach v2 dev04 evaluation did it (`deep_reach_wide.run_dev04_wide_plan`): the cube's top-2
formulas, seeds from the frozen `wave_d_s4_t1a` ranking without the answer, the mode's hide list, the answer's keys
excluded as parents and exempt from the known-key filter. The ens4 and FLARE v2 scores are computed on CPU.

Writes `phase1_reach_pool_check.json` beside itself. Reads no CASMI file and no molecule of the `external_check` fold.

  nice -n 10 env NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/results/track2_formula_rescue/phase1_reach_pool_check.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra
from pipeline.paths import INPUTS, OUT

HERE = Path(__file__).resolve().parent
CACHE = OUT / "track2_formula_rescue" / "phase1"
PROCESSES = int(os.environ.get("RESCUE_PROCESSES", "4"))


def _reached(ds: str, mode: str, truth: dict[str, set[str]]) -> dict[str, int]:
    p = CACHE / ds / f"pool_B_{mode}.parquet"
    if not p.is_file():
        return {}
    d = pd.read_parquet(p)
    d = d[np.array([k in truth.get(m, ()) for m, k in zip(d["molecule_id"], d["key"])], dtype=bool)]
    if d.empty:
        return {}
    return {str(m): int(v) for m, v in d.groupby("molecule_id")["pos"].min().items()}


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="*", default=list(DC.DEV_DATASETS))
    args = ap.parse_args(argv)
    DC.assert_no_casmi(args.datasets)
    t0 = time.time()
    out_p = HERE / "phase1_reach_pool_check.json"
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(DC.resolve_cube_dir(), channels=need_chans)
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)
    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    mmp_lib = MEG.MMPLibrary.from_json(INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json")
    cfg = DRW.WideStage1Config(vnp1_cap=10, vnp2_cap=6, regio_cap=10, use_flare_v2=True)
    cfg.validate()
    out: dict = json.loads(out_p.read_text()) if out_p.is_file() else {}
    out.setdefault("datasets", {})
    out["wide_config"] = {k: v for k, v in cfg.__dict__.items()}
    for ds in args.datasets:
        reached_by_mode = {mode: _reached(ds, mode, truth) for mode in ("noref", "twins")}
        all_reached = sorted(set().union(*[set(v) for v in reached_by_mode.values()]))
        if not all_reached:
            out["datasets"][ds] = {"modes": {}}
            continue
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        kmols = list(known["mols"])
        kpos = {m: i for i, m in enumerate(kmols)}
        ds_sub_idx = np.flatnonzero(base["dataset"].astype(str).to_numpy() == ds)
        spec_w = J.preset_arrangement("wave_d_s4")
        rk_parts = [J._resolve_col(channels, base, c)[ds_sub_idx] for c in spec_w["ranker_cols"]]
        rk_z_all = scorers.combine_checkpoint_cosines(rk_parts, known["mol_arr"], mode="zscore_mean")
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", [ds], ("noref", "twins"))
        ds_out: dict = {"modes": {}}
        for mode, reached in reached_by_mode.items():
            mols = [m for m in sorted(reached) if m in kpos]
            if not mols:
                ds_out["modes"][mode] = {"n_reached": 0}
                continue
            max_known_rk: dict[str, float] = {}
            for m in mols:
                mi = kpos[m]
                rows_m = known["order_m"][known["starts_m"][mi] : known["ends_m"][mi]]
                vals = rk_z_all[rows_m]
                fin = vals[np.isfinite(vals)]
                max_known_rk[m] = float(np.max(fin)) if len(fin) else -1e9
            rk_stats = [known["rk_stats"][kpos[m]] for m in mols]
            top2 = {m: known["top_formulas"][m] for m in mols}
            del_map = {m: set(truth[m]) for m in mols}
            rk_df = pq.read_table(base_dirs[(ds, mode)] / "ranked.parquet").to_pandas()
            rk_df = rk_df[rk_df["molecule_id"].astype(str).isin(set(mols))]
            seeds_b: dict[str, list[dict]] = {}
            for m in mols:
                g = rk_df[rk_df["molecule_id"].astype(str) == m].sort_values("rank", kind="mergesort")
                g = g[~g["key"].astype(str).isin(del_map[m])]
                seeds_b[m] = [
                    {"smiles": str(r["smiles"]), "formula_key": int(r["formula_key"]), "rank": i, "score": float(r["score"]), "key": str(r["key"])}
                    for i, (_, r) in enumerate(g.head(5).iterrows(), start=1)
                ]
            fs = VNS.load_flat_spectra(spectra_path, mols)
            spec_rk = read_spectra(spectra_path, list(mols), ranker_columns=True)
            hidden, _ = read_hide(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet", mols, ref)

            p1, _ = VNG.find_grounded_parents(mols, top2, fs, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=del_map,
                                              max_parents_per_mol=cfg.max_vnp1_parents, min_modcos=cfg.min_gen_vnp1_modcos)
            v1, _ = VNG.generate_grounded_virtual_candidates(p1, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=cfg.max_raw_vnp1_per_mol, processes=PROCESSES)
            p2, _ = DRW.find_grounded_2step_parents(mols, top2, fs, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=del_map,
                                                    max_parents_per_mol=cfg.max_vnp2_parents, min_modcos=cfg.min_gen_vnp2_modcos)
            v2, _ = DRW.generate_raw_2step_candidates(p2, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=cfg.max_raw_vnp2_per_mol, processes=PROCESSES)
            vr, _ = DRW.generate_raw_regio_swap_candidates(seeds_b, idx, deleted_keys_by_mol=del_map, max_candidates_per_mol=cfg.max_raw_regio_per_mol,
                                                           paired_cap_per_seed=cfg.paired_cap_per_seed, include_paired=cfg.include_paired, processes=PROCESSES)
            merged, _ = DRW.prefilter_wide_stage1(f"{ds}/{mode}/B", mols, v1, v2, vr, spectra_path, rk_stats, max_known_rk, idx, cfg,
                                                  deleted_keys_by_mol=del_map, spec_rk=spec_rk, processes=PROCESSES, log=print)
            ms2_ev = GR.detect_ms2_conjugate_evidence(mols, fs)
            gp, _ = GR.find_grounded_conjugate_parents(mols, top2, fs, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=del_map,
                                                       max_parents_per_mol=8, min_modcos=0.55)
            gpc, _ = GR.generate_conjugate_recomb_candidates(gp, idx, ms2_evidence_by_mol=ms2_ev, deleted_keys_by_mol=del_map, max_virtual_per_mol=4, processes=PROCESSES)
            gcc, _ = GR.generate_core_recomb_candidates(seeds_b, idx, deleted_keys_by_mol=del_map, max_candidates_per_mol=4, processes=PROCESSES)
            mp, _ = MEG.find_mmp_grounded_parents(mols, top2, fs, ref, pidx, mmp_lib, hidden=hidden, excluded_parent_keys_by_mol=del_map,
                                                  max_parents_per_mol=12, min_modcos=0.50)
            mpc, _ = MEG.generate_mmp_parent_edits(mp, idx, mmp_lib, deleted_keys_by_mol=del_map, max_candidates_per_mol=4, max_products_per_parent=8)
            msc, _ = MEG.generate_mmp_seed_edits(seeds_b, idx, mmp_lib, deleted_keys_by_mol=del_map, max_candidates_per_mol=4, max_products_per_seed=12)
            rows = []
            for m in mols:
                pool = {str(r["key"]) for r in merged.get(m, ())}
                pool |= {str(r["key"]) for src in (gpc, gcc, mpc, msc) for r in src.get(m, ())}
                in_pool = bool(pool & del_map[m])
                rows.append({"molecule_id": m, "rescue_pos": reached[m], "reach_v2_pool_size": len(pool), "answer_in_reach_v2_pool": in_pool})
            n_out = sum(1 for r in rows if not r["answer_in_reach_v2_pool"])
            ds_out["modes"][mode] = {
                "n_reached": len(rows),
                "n_reached_not_in_reach_v2_pool": n_out,
                "by_cap": {f"cap{k}": sum(1 for r in rows if not r["answer_in_reach_v2_pool"] and r["rescue_pos"] <= k) for k in (1, 2, 3, 4, 6, 8, 12, 16)},
                "molecules": rows,
            }
            print(f"[{ds}/{mode}] reached {len(rows)}, not in Reach v2 production pool {n_out} ({time.time() - t0:.0f}s)", flush=True)
        out["datasets"][ds] = ds_out
        out_p.write_text(json.dumps(out, indent=1, default=str) + "\n")
    out["casmi_files_read"] = 0
    out["elapsed_sec_last_run"] = round(time.time() - t0, 1)
    out_p.write_text(json.dumps(out, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
