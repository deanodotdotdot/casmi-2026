#!/usr/bin/env python3
"""Immediate 0-CU Stage-1 Coupled 5-Condition `boardsim_ac dev_2_3 m7_probes` Check.

Compares Stage-1-only W19A virtual placement against BOTH:
  - `base_0501`: shipped `0.501` (`w18_0500_lse_fiora_v2`)
  - `base_w18e`: `w18_0500_lse_fiora_k1idf_t27` (`postBDN_k1_idf_w0.35`)

Critical zero-leakage condition mapping (enforced per observation):
  - `Class1_twins`    -> `base` virtual pool (guarded by `library_max < 0.80`)
  - `Class2A_coconut` -> `3a` virtual pool (self excluded from lib_consensus / parents)
  - `Class2B_unannot` -> `3a` virtual pool
  - `Class3A_1hop`    -> `3a` virtual pool
  - `Class3B_cluster` -> `3b` virtual pool (strict `T < 0.72` parent + library exclusion)

Evaluates BOTH dedup modes (`top25` and `shortlist`) across:
  - `fill_3_8`       (Ranks 1-2 locked, insert top novel virtuals at Ranks 3-8, lib_max < 0.80)
  - `fill_2_8`       (Rank 1 locked, H_top1 == 0.0000, insert top novel virtuals at Ranks 2-8)
  - `fill_3_8_gated` (Ranks 1-2 locked, 5-fold OOF Stage-1 score floor)
  - `fill_2_8_gated` (Rank 1 locked, 5-fold OOF Stage-1 score floor)

Writes `pipeline/results/w19a_mass_vnp/stage1_boardsim_report.json`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.paths import OUT
from pipeline.results.w19a_mass_vnp import placement_utils as PU

WORK_DIR = OUT / "w19a_mass_vnp"
RES_DIR = Path(__file__).resolve().parent
TOP50_PQ = WORK_DIR / "top50_candidates_dev23.parquet"

SCORE_FLOOR_GRID: tuple[float, ...] = (-1e9, 0.0, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_stage1_virtual_lookup(path: Path = TOP50_PQ) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """Return `{(condition, dataset, molecule_id): [cand_dict, ...]}` sorted by rank asc."""
    df = pq.read_table(
        path,
        columns=["condition", "dataset", "molecule_id", "rank", "comp_key", "score_oof5", "score_fixed", "ps_modcos", "z_ens4", "z_h1", "n_par"],
    ).to_pandas()
    df = df.sort_values(["condition", "dataset", "molecule_id", "rank"], kind="mergesort")
    lut: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for (cond, ds, mid), grp in df.groupby(["condition", "dataset", "molecule_id"], sort=False):
        lut[(str(cond), str(ds), str(mid))] = [
            {
                "comp_key": str(r.comp_key),
                "score_oof5": float(r.score_oof5),
                "score_fixed": float(r.score_fixed),
                "ps_modcos": float(r.ps_modcos),
                "z_ens4": float(r.z_ens4),
                "z_h1": float(r.z_h1),
                "n_par": int(r.n_par),
            }
            for r in grp.itertuples(index=False)
        ]
    return lut


def eval_stage1_policy_vec(
    obs: Sequence[Mapping[str, Any]],
    arm_rows: Sequence[Mapping[str, Any]],
    virt_lut: Mapping[tuple[str, str, str], list[dict[str, Any]]],
    *,
    lock_k: int,
    max_insert: int,
    dedup_mode: str,
    score_floor_by_fold: Mapping[str, float] | float | None = None,
    lib_gate: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    n = len(obs)
    mrr_out = np.zeros(n, dtype=np.float64)
    r1_out = np.zeros(n, dtype=bool)
    n_ins_tot = 0
    n_mols_ins = 0
    n_lib_gated = 0

    for i, (om, ar) in enumerate(zip(obs, arm_rows)):
        st = str(om["stratum"])
        vcond = PU.STRATUM_TO_VIRT_COND[st]
        vcands = virt_lut.get((vcond, str(om["dataset"]), str(om["molecule_id"])), ())
        if isinstance(score_floor_by_fold, Mapping):
            sf = float(score_floor_by_fold[str(om["fold"])])
        else:
            sf = score_floor_by_fold

        sl_set = set(ar["shortlist_keys"]) if dedup_mode == "shortlist" else None
        final_keys, info = PU.place_virtual_candidates(
            ar["top25_keys"],
            vcands,
            lock_k=lock_k,
            max_insert=max_insert,
            lib_max=float(ar["lib_max"]),
            lib_gate=lib_gate,
            dedup_mode=dedup_mode,
            db_shortlist_keys=sl_set,
            score_key="score_oof5",
            score_floor=sf,
            top_k=25,
        )
        tset = set(om["truth_keys"])
        mrr_out[i] = PU.mrr_at_k(final_keys, tset, k=25)
        r1_out[i] = bool(final_keys and final_keys[0] in tset)
        if info["n_inserted"] > 0:
            n_ins_tot += int(info["n_inserted"])
            n_mols_ins += 1
        if info["lib_gated"]:
            n_lib_gated += 1

    diag = {
        "n_obs_inserted": int(n_mols_ins),
        "mean_inserted_when_active": round(n_ins_tot / max(1, n_mols_ins), 3),
        "n_obs_lib_gated": int(n_lib_gated),
    }
    return mrr_out, r1_out, diag


def _m7_score_on_mask(
    mrr_arr: np.ndarray,
    strata_arr: np.ndarray,
    mask: np.ndarray,
    m7_weights: Mapping[str, float],
) -> float:
    tot = 0.0
    for st, w in m7_weights.items():
        ms = mask & (strata_arr == st)
        if ms.any():
            tot += float(w) * float(mrr_arr[ms].mean())
    return tot


def fit_oof_score_floor(
    obs: Sequence[Mapping[str, Any]],
    arm_rows: Sequence[Mapping[str, Any]],
    virt_lut: Mapping[tuple[str, str, str], list[dict[str, Any]]],
    m7_weights: Mapping[str, float],
    *,
    lock_k: int,
    max_insert: int,
    dedup_mode: str,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, dict[str, Any]]:
    folds = np.asarray([str(o["fold"]) for o in obs], dtype=object)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    uniq_folds = sorted(set(folds.tolist()))

    # Precompute MRR vector for every candidate threshold in grid
    grid_vecs: dict[float, np.ndarray] = {}
    for sf in SCORE_FLOOR_GRID:
        v, _, _ = eval_stage1_policy_vec(
            obs, arm_rows, virt_lut,
            lock_k=lock_k, max_insert=max_insert, dedup_mode=dedup_mode,
            score_floor_by_fold=sf,
        )
        grid_vecs[sf] = v

    picked: dict[str, float] = {}
    for f in uniq_folds:
        tr = folds != f
        best_sf = max(
            SCORE_FLOOR_GRID,
            key=lambda sf: _m7_score_on_mask(grid_vecs[sf], strata, tr, m7_weights),
        )
        picked[f] = float(best_sf)

    mrr_oof, r1_oof, diag = eval_stage1_policy_vec(
        obs, arm_rows, virt_lut,
        lock_k=lock_k, max_insert=max_insert, dedup_mode=dedup_mode,
        score_floor_by_fold=picked,
    )
    return picked, mrr_oof, r1_oof, diag


def main() -> int:
    t0 = time.time()
    bs = PU.capture_boardsim_baselines(log=log)
    obs = bs["obs"]
    m7_weights = bs["m7_weights"]
    virt_lut = load_stage1_virtual_lookup(TOP50_PQ)
    log(f"Loaded Stage-1 virtual lookup: {len(virt_lut):,} (cond, ds, mol) lists")

    report: dict[str, Any] = {
        "schema_version": "w19a_stage1_boardsim/v1",
        "split": "dev_2_3",
        "n_boards": bs["n_boards"],
        "board_size": bs["board_size"],
        "n_obs": bs["n_obs"],
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "stratum_to_virt_cond": PU.STRATUM_TO_VIRT_COND,
        "lib_gate": 0.80,
        "score_floor_grid": list(SCORE_FLOOR_GRID),
        "baselines": {},
        "results": {},
    }

    for base_name in ("base_0501", "base_w18e"):
        arm_rows = bs["arms"][base_name]
        base_mrr = np.array([float(r["base_mrr"]) for r in arm_rows], dtype=np.float64)
        base_r1 = np.array(
            [bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_rows)],
            dtype=bool,
        )
        strata = np.asarray([o["stratum"] for o in obs], dtype=object)
        report["baselines"][base_name] = {
            "m7_probes_mrr": round(_m7_score_on_mask(base_mrr, strata, np.ones(len(obs), dtype=bool), m7_weights), 6),
            "by_stratum": {st: round(float(base_mrr[strata == st].mean()), 6) for st in BAC.STRATA},
        }
        report["results"][base_name] = {}
        log(f"\n=== Baseline: {base_name} (m7_probes={report['baselines'][base_name]['m7_probes_mrr']:.5f}) ===")

        for dedup_mode in ("top25", "shortlist"):
            report["results"][base_name][dedup_mode] = {}
            log(f"  -- dedup_mode={dedup_mode} --")

            # Fixed policies: fill_3_8 and fill_2_8
            for pol_name, lock_k, max_ins in (("fill_3_8", 2, 6), ("fill_2_8", 1, 7)):
                cmrr, cr1, diag = eval_stage1_policy_vec(
                    obs, arm_rows, virt_lut,
                    lock_k=lock_k, max_insert=max_ins, dedup_mode=dedup_mode,
                )
                summ = PU.summarize_coupled_vs_baseline(cmrr, base_mrr, cr1, base_r1, obs, m7_weights)
                assert summ["H_top1_overall"] == 0.0, f"Rank-1 lock broken on {pol_name}!"
                report["results"][base_name][dedup_mode][pol_name] = {
                    "lock_k": lock_k,
                    "max_insert": max_ins,
                    "diagnostics": diag,
                    **summ,
                }
                m7 = summ["m7_probes"]
                st_d = summ["by_stratum"]
                ev_d = summ["by_dataset"]["enveda_natural_products"]["m7_weighted_delta"]
                tb_d = summ["by_dataset"]["timsbench_plant_standards"]["m7_weighted_delta"]
                log(
                    f"    {pol_name:15s}: m7={m7['mean_cand']:.5f} (delta={m7['delta']:+.5f} "
                    f"[{m7['ci_lo']:+.5f},{m7['ci_hi']:+.5f}]) | "
                    f"C1={st_d['Class1_twins']['delta']:+.4f} C2A={st_d['Class2A_coconut']['delta']:+.4f} "
                    f"C2B={st_d['Class2B_unannot']['delta']:+.4f} C3A={st_d['Class3A_1hop']['delta']:+.4f} "
                    f"C3B={st_d['Class3B_cluster']['delta']:+.4f} | "
                    f"Enveda={ev_d:+.4f} TIMS={tb_d:+.4f} H_top1={summ['H_top1_overall']:.4f}"
                )

            # 5-fold OOF score-floor gated policies: fill_3_8_gated and fill_2_8_gated
            for pol_name, lock_k, max_ins in (("fill_3_8_gated", 2, 6), ("fill_2_8_gated", 1, 7)):
                picked, cmrr, cr1, diag = fit_oof_score_floor(
                    obs, arm_rows, virt_lut, m7_weights,
                    lock_k=lock_k, max_insert=max_ins, dedup_mode=dedup_mode,
                )
                summ = PU.summarize_coupled_vs_baseline(cmrr, base_mrr, cr1, base_r1, obs, m7_weights)
                assert summ["H_top1_overall"] == 0.0, f"Rank-1 lock broken on {pol_name}!"
                report["results"][base_name][dedup_mode][pol_name] = {
                    "lock_k": lock_k,
                    "max_insert": max_ins,
                    "oof_score_floor_by_fold": picked,
                    "diagnostics": diag,
                    **summ,
                }
                m7 = summ["m7_probes"]
                st_d = summ["by_stratum"]
                ev_d = summ["by_dataset"]["enveda_natural_products"]["m7_weighted_delta"]
                tb_d = summ["by_dataset"]["timsbench_plant_standards"]["m7_weighted_delta"]
                log(
                    f"    {pol_name:15s}: m7={m7['mean_cand']:.5f} (delta={m7['delta']:+.5f} "
                    f"[{m7['ci_lo']:+.5f},{m7['ci_hi']:+.5f}]) | "
                    f"C1={st_d['Class1_twins']['delta']:+.4f} C2A={st_d['Class2A_coconut']['delta']:+.4f} "
                    f"C2B={st_d['Class2B_unannot']['delta']:+.4f} C3A={st_d['Class3A_1hop']['delta']:+.4f} "
                    f"C3B={st_d['Class3B_cluster']['delta']:+.4f} | "
                    f"Enveda={ev_d:+.4f} TIMS={tb_d:+.4f} H_top1={summ['H_top1_overall']:.4f} floors={picked}"
                )

    report["total_seconds"] = round(time.time() - t0, 2)
    out_p = RES_DIR / "stage1_boardsim_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"\nSaved {out_p} in {report['total_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
