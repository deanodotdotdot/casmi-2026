#!/usr/bin/env python3
"""Wave 14 T10 — Step 2A: Matsuda (2024) `#76` 2nd-Rank Decoy FDR Kill-Test (0 CU).

Implements Matsuda (2024, doi:10.5702/massspectrometry.A0155) 2nd-rank decoy FDR:
  FDR_hat(c) = N_rank2(c) / N_rank1(c)
across each fold/batch per mass class (`<= 350 Da` vs `> 350 Da`) and compares
`FDR_hat(0.75)` against the true false-promotion rate `FDR_true(0.75)` on:
  1. `boardsim_ac --split dev_2_3` (`20 x 400` virtual boards: realistic 20% twins + 80% noref mix)
  2. `dev04_cube` (`DEV_DATASETS`, 5 folds, `noref`, `twins`, and 20% twins / 80% noref mixture)

Kill-test gate: DROP `#76` batch cutoff if `|FDR_hat(0.75) - FDR_true(0.75)| > 0.05`.

Hard rules: 0 CU, `casmi_files_read = 0`, `sealed_1_3` NOT read.
"""
from __future__ import annotations

import json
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

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.results.w14_t10_false_promo_guard import false_promo_guard as FPG
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent
PROFILE_NAME = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1"
CUTOFFS = (0.65, 0.70, 0.75, 0.80, 0.85, 0.90)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _eval_fdr_on_arrays(
    mol_ids: np.ndarray,
    n_mol: int,
    lib_sim: np.ndarray,
    keys: np.ndarray,
    is_answer: np.ndarray,
    mol_mask: np.ndarray,
    cutoffs: tuple[float, ...] = CUTOFFS,
) -> list[dict[str, Any]]:
    curve = FPG.compute_matsuda_fdr_curve(
        mol=mol_ids, n_mol=n_mol, lib_sim=lib_sim, cutoffs=cutoffs, keys=keys, mol_mask=mol_mask
    )
    # Compute true FDR(c): fraction of molecules with top-1 lib_sim >= c whose top-1 lib key is NOT an answer.
    order = np.argsort(mol_ids, kind="mergesort")
    m_sorted = mol_ids[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol), side="left")
    ends = np.searchsorted(m_sorted, np.arange(n_mol), side="right")

    top1_val = np.full(n_mol, -np.inf, dtype=np.float64)
    top1_true = np.zeros(n_mol, dtype=bool)
    for m in range(n_mol):
        if not mol_mask[m]:
            continue
        s, e = int(starts[m]), int(ends[m])
        if s >= e:
            continue
        idx = order[s:e]
        v = lib_sim[idx]
        fin = np.isfinite(v)
        if not np.any(fin):
            continue
        idx_f = idx[fin]
        v_f = v[fin]
        best_pos = int(np.argmax(v_f))
        best_val = float(v_f[best_pos])
        top1_val[m] = best_val
        # If tied at exact max lib_sim, true if any tied max is an answer
        tied_ans = bool(np.any(is_answer[idx_f[v_f == best_val]]))
        top1_true[m] = tied_ans

    sel = mol_mask
    t1v = top1_val[sel]
    t1t = top1_true[sel]
    out: list[dict[str, Any]] = []
    for row in curve:
        c = float(row["cutoff"])
        prom = t1v >= c
        n_prom = int(np.sum(prom))
        n_false = int(np.sum(prom & (~t1t)))
        fdr_true = float(n_false / n_prom) if n_prom > 0 else 0.0
        err = float(row["fdr_hat"] - fdr_true)
        out.append(
            {
                **row,
                "n_true_false_prom": n_false,
                "fdr_true": round(fdr_true, 5),
                "fdr_hat": round(float(row["fdr_hat"]), 5),
                "signed_error": round(err, 5),
                "abs_error": round(abs(err), 5),
            }
        )
    return out


def run_boardsim_dev23_killtest() -> dict[str, Any]:
    _log("Loading boardsim_ac dev_2_3 manifest and context...")
    spec = BAC.profile_spec_from_json(PROFILE_NAME)
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_df = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(
        manifest_df, n_boards=BAC.DEFAULT_N_BOARDS, board_size=BAC.DEFAULT_BOARD_SIZE, base_seed=BAC.BASE_SEED
    )
    ctx = BAC.BoardSimContext(manifest_df, tau_cluster=BAD.DEFAULT_TAU_CLUSTER, log=_log)

    per_board_rows: list[dict[str, Any]] = []
    all_mol_ids: list[np.ndarray] = []
    all_lib: list[np.ndarray] = []
    all_keys: list[np.ndarray] = []
    all_ans: list[np.ndarray] = []
    all_light: list[bool] = []
    mol_offset = 0

    for b_idx, board_df in enumerate(boards):
        n_mol = len(board_df)
        mol_pairs = [(str(ds), str(mid)) for ds, mid in zip(board_df["dataset"], board_df["molecule_id"])]
        strata_arr = board_df["stratum"].astype(str).to_numpy()

        b_mol: list[np.ndarray] = []
        b_lib: list[np.ndarray] = []
        b_keys: list[np.ndarray] = []
        b_ans: list[np.ndarray] = []
        b_light = np.zeros(n_mol, dtype=bool)

        for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
            df_m, _ = BAC._prepare_molecule_stage1_stage2(ctx, ds, mid, stratum, spec)
            is_light = bool(ctx.mol_info[(ds, mid)]["is_light_le348"])
            b_light[i] = is_light
            lib_m, _ = BAC._library_scores_and_cutoff(
                df_m, spec, is_twins=(stratum == "Class1_twins"), is_light_le348=is_light
            )
            tkeys = ctx.mol_info[(ds, mid)]["truth_keys"]
            k_arr = df_m["key"].astype(str).to_numpy()
            ans_m = np.array([k in tkeys for k in k_arr], dtype=bool)
            b_mol.append(np.full(len(df_m), i, dtype=np.int64))
            b_lib.append(lib_m)
            b_keys.append(k_arr)
            b_ans.append(ans_m)

        bm = np.concatenate(b_mol)
        bl = np.concatenate(b_lib)
        bk = np.concatenate(b_keys)
        ba = np.concatenate(b_ans)

        for cls_name, mask in (
            ("all", np.ones(n_mol, dtype=bool)),
            ("light_le348", b_light),
            ("heavy_gt348", ~b_light),
        ):
            curve = _eval_fdr_on_arrays(bm, n_mol, bl, bk, ba, mask, cutoffs=(0.75, 0.80))
            c75 = next(r for r in curve if abs(r["cutoff"] - 0.75) < 1e-9)
            c80 = next(r for r in curve if abs(r["cutoff"] - 0.80) < 1e-9)
            per_board_rows.append(
                {
                    "board_id": b_idx,
                    "mass_class": cls_name,
                    "fdr_hat_075": c75["fdr_hat"],
                    "fdr_true_075": c75["fdr_true"],
                    "abs_err_075": c75["abs_error"],
                    "fdr_hat_080": c80["fdr_hat"],
                    "fdr_true_080": c80["fdr_true"],
                    "abs_err_080": c80["abs_error"],
                }
            )

        all_mol_ids.append(bm + mol_offset)
        all_lib.append(bl)
        all_keys.append(bk)
        all_ans.append(ba)
        all_light.extend(b_light.tolist())
        mol_offset += n_mol

    am = np.concatenate(all_mol_ids)
    al = np.concatenate(all_lib)
    ak = np.concatenate(all_keys)
    aa = np.concatenate(all_ans)
    alight = np.array(all_light, dtype=bool)

    pooled = {
        "all": _eval_fdr_on_arrays(am, mol_offset, al, ak, aa, np.ones(mol_offset, dtype=bool)),
        "light_le348": _eval_fdr_on_arrays(am, mol_offset, al, ak, aa, alight),
        "heavy_gt348": _eval_fdr_on_arrays(am, mol_offset, al, ak, aa, ~alight),
    }

    df_pb = pd.DataFrame(per_board_rows)
    per_board_summary = {}
    for cls_name, grp in df_pb.groupby("mass_class"):
        per_board_summary[cls_name] = {
            "mean_fdr_hat_075": round(float(grp["fdr_hat_075"].mean()), 5),
            "mean_fdr_true_075": round(float(grp["fdr_true_075"].mean()), 5),
            "mean_abs_err_075": round(float(grp["abs_err_075"].mean()), 5),
            "max_abs_err_075": round(float(grp["abs_err_075"].max()), 5),
            "mean_fdr_hat_080": round(float(grp["fdr_hat_080"].mean()), 5),
            "mean_fdr_true_080": round(float(grp["fdr_true_080"].mean()), 5),
            "mean_abs_err_080": round(float(grp["abs_err_080"].mean()), 5),
        }

    return {
        "split": "dev_2_3",
        "n_boards": len(boards),
        "n_mol_obs": mol_offset,
        "pooled": pooled,
        "per_board_summary": per_board_summary,
    }


def run_dev04_cube_killtest() -> dict[str, Any]:
    _log("Loading dev04_cube for 5-fold Matsuda FDR kill-test...")
    cube_dir = INPUTS / "dev04_cube"
    mols_df = pq.read_table(
        cube_dir / "molecules.parquet",
        columns=["dataset", "molecule_id", "fold", "is_dev04", "is_light_le348", "neutral_mass"],
    ).to_pandas()
    DC.assert_no_casmi(mols_df["dataset"].unique().tolist())
    mols_df = mols_df[mols_df["is_dev04"].astype(bool)].copy().reset_index(drop=True)
    mols_df["mol_idx"] = np.arange(len(mols_df), dtype=np.int64)
    mol_map = {
        (str(ds), str(mid)): int(idx)
        for ds, mid, idx in zip(mols_df["dataset"], mols_df["molecule_id"], mols_df["mol_idx"])
    }
    n_mol = len(mols_df)
    is_light = (mols_df["neutral_mass"].to_numpy(dtype=np.float64) <= 350.0) | mols_df["is_light_le348"].to_numpy(dtype=bool)
    folds = mols_df["fold"].to_numpy(dtype=np.int64)

    base = pq.read_table(
        cube_dir / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "is_answer", "lib_noref_hg", "lib_twins_hg"],
    ).to_pandas()
    DC.assert_no_casmi(base["dataset"].unique().tolist())
    base["mol_idx"] = [mol_map.get((str(d), str(m)), -1) for d, m in zip(base["dataset"], base["molecule_id"])]
    base = base[base["mol_idx"] >= 0].copy()

    mol_arr = base["mol_idx"].to_numpy(dtype=np.int64)
    keys = base["key"].astype(str).to_numpy()
    ans = base["is_answer"].to_numpy(dtype=bool)
    lib_noref = base["lib_noref_hg"].to_numpy(dtype=np.float64)
    lib_twins = base["lib_twins_hg"].to_numpy(dtype=np.float64)

    # Deterministic 20% twins + 80% noref mixture per fold (matching boardsim_ac Class 1 share)
    rng = np.random.default_rng(20261205)
    is_twin_mol = rng.random(n_mol) < 0.20
    lib_mix = np.where(is_twin_mol[mol_arr], lib_twins, lib_noref)

    results: dict[str, Any] = {}
    for mode_name, lib_use in (("noref", lib_noref), ("twins", lib_twins), ("mix_20twins_80noref", lib_mix)):
        mode_res: dict[str, Any] = {"pooled": {}, "per_fold": {}}
        for cls_name, mask in (
            ("all", np.ones(n_mol, dtype=bool)),
            ("light_le350", is_light),
            ("heavy_gt350", ~is_light),
        ):
            mode_res["pooled"][cls_name] = _eval_fdr_on_arrays(mol_arr, n_mol, lib_use, keys, ans, mask)
            fold_rows = []
            for f in range(5):
                fmask = mask & (folds == f)
                if not np.any(fmask):
                    continue
                c75 = _eval_fdr_on_arrays(mol_arr, n_mol, lib_use, keys, ans, fmask, cutoffs=(0.75,))[0]
                fold_rows.append({"fold": f, **c75})
            mode_res["per_fold"][cls_name] = fold_rows
        results[mode_name] = mode_res
    return results


def main() -> int:
    t0 = time.time()
    bs = run_boardsim_dev23_killtest()
    d4 = run_dev04_cube_killtest()

    bs_all_075 = next(r for r in bs["pooled"]["all"] if abs(r["cutoff"] - 0.75) < 1e-9)
    bs_light_075 = next(r for r in bs["pooled"]["light_le348"] if abs(r["cutoff"] - 0.75) < 1e-9)
    bs_heavy_075 = next(r for r in bs["pooled"]["heavy_gt348"] if abs(r["cutoff"] - 0.75) < 1e-9)
    d4_mix_075 = next(r for r in d4["mix_20twins_80noref"]["pooled"]["all"] if abs(r["cutoff"] - 0.75) < 1e-9)
    d4_noref_075 = next(r for r in d4["noref"]["pooled"]["all"] if abs(r["cutoff"] - 0.75) < 1e-9)
    d4_twins_075 = next(r for r in d4["twins"]["pooled"]["all"] if abs(r["cutoff"] - 0.75) < 1e-9)

    max_err_primary = max(
        bs_all_075["abs_error"],
        bs_light_075["abs_error"],
        bs_heavy_075["abs_error"],
        d4_mix_075["abs_error"],
    )
    passed = bool(max_err_primary <= 0.05)

    report = {
        "experiment": "w14_t10_matsuda_fdr_76_killtest",
        "casmi_files_read": 0,
        "sealed_1_3_read": False,
        "gate_threshold_abs_err": 0.05,
        "verdict": "PASS" if passed else "DROP",
        "headline_075": {
            "boardsim_dev23_all": bs_all_075,
            "boardsim_dev23_light_le348": bs_light_075,
            "boardsim_dev23_heavy_gt348": bs_heavy_075,
            "dev04_mix_20twins_80noref_all": d4_mix_075,
            "dev04_noref_all": d4_noref_075,
            "dev04_twins_all": d4_twins_075,
            "max_abs_err_primary": round(float(max_err_primary), 5),
        },
        "boardsim_dev_2_3": bs,
        "dev04_cube": d4,
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_path = OUT_DIR / "matsuda_fdr_killtest.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_path} in {report['elapsed_s']}s")
    _log(f"VERDICT (#76 Matsuda FDR): {report['verdict']} (max_abs_err_primary={report['headline_075']['max_abs_err_primary']:.5f})")
    for k, v in report["headline_075"].items():
        if isinstance(v, dict):
            _log(
                f"  {k}: FDR_hat(0.75)={v['fdr_hat']:.4f}, FDR_true(0.75)={v['fdr_true']:.4f}, "
                f"|err|={v['abs_error']:.4f} (n1={v['n_rank1']}, n2={v['n_rank2']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
