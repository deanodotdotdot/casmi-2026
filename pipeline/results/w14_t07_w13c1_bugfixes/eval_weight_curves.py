"""Weight curve re-check (`w = 0.015..0.25`) for T07 (`W13-C1` Bugfixes #82 & Probe 3) on `dev04_cube` & `boardsim_ac dev_2_3`.

STRICT CASMI & SEALED-SPLIT LOCK:
  - ZERO reads of `build/evaluation/casmi*` or `fold == "external_check"`.
  - Tuning & weight sweep run strictly on `dev04_cube` and `boardsim_ac --split dev_2_3`.
  - `boardsim_ac --split sealed_1_3 --sealed-confirm-locked` is invoked ONLY via explicit
    `--run-sealed-once --locked-weight <w>` after the final config is locked.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.evaluation import boardsim_ac as BA  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent
OLD_SCORES_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
NEW_SCORES_PATH = OUT / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
PYTHON = str(ROOT / ".venv" / "bin" / "python")

WEIGHT_GRID: tuple[float, ...] = (0.0, 0.015, 0.020, 0.030, 0.050, 0.075, 0.100, 0.150, 0.200, 0.250)
BOARDSIM_DEV_WEIGHT_GRID: tuple[float, ...] = (0.0, 0.015, 0.020, 0.050, 0.100, 0.150, 0.250)
SLICES_OF_INTEREST: tuple[str, ...] = (
    "enveda_0_4",
    "timsbench",
    "np_0_4",
    "np_cho",
    "gnps_0_4",
    "dev_0_4",
    "dev_pubchem_only",
)
MODES: tuple[str, ...] = ("nolib", "noref", "twins")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _run_judge_cube(scores_path: Path, weight: float, out_json: Path, *, boot: int = 2000, use_cache: bool = True) -> dict[str, Any]:
    if use_cache and out_json.is_file():
        return json.loads(out_json.read_text(encoding="utf-8"))
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["W13C1_T07_SCORES_PARQUET"] = str(scores_path)
    env["W13C1_WEIGHT"] = str(weight)
    env["W13C1_H1_FRAC"] = "0.25"
    cmd = [
        PYTHON,
        "-I",
        str(ROOT / "pipeline" / "evaluation" / "judge.py"),
        "cube",
        "--tier",
        "dev04",
        "--baseline",
        "wave_d_s4_t1a",
        "--preset",
        "wave_d_s4_t1a",
        "--hook",
        "pipeline.results.w14_t07_w13c1_bugfixes.cube_hook:apply_w13c1_t07_varlock",
        "--boot",
        str(boot),
        "--no-log",
        "--out-json",
        str(out_json),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"judge.py cube failed (w={weight}, rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def _extract_judge_summary(jdoc: dict[str, Any], base_w0: dict[str, Any] | None = None) -> dict[str, Any]:
    rep = jdoc["report"]
    out: dict[str, Any] = {"verdict_vs_t1a": jdoc.get("verdict"), "modes": {}}
    for mode in MODES:
        m_out: dict[str, Any] = {}
        for sl in SLICES_OF_INTEREST:
            entry = rep[mode].get(sl)
            if entry is None:
                continue
            cand_val = float(entry["variant"])
            item = {
                "variant": round(cand_val, 5),
                "diff_vs_t1a": round(float(entry["diff"]), 5),
            }
            if base_w0 is not None and sl in base_w0["report"][mode]:
                b0 = float(base_w0["report"][mode][sl]["variant"])
                item["delta_vs_w0"] = round(cand_val - b0, 5)
            m_out[sl] = item
        out["modes"][mode] = m_out
    return out


def _run_boardsim_worker(payload: dict[str, Any]) -> dict[float, dict[str, Any]]:
    """Run `boardsim_ac` across weights for one scores parquet (`old` or `new`) in a worker process."""
    split: str = payload["split"]
    sealed_confirm_locked: bool = payload["sealed_confirm_locked"]
    weights: list[float] = payload["weights"]
    scores_path = Path(payload["scores_path"])
    tag: str = payload["tag"]
    n_boards: int = payload["n_boards"]
    board_size: int = payload["board_size"]
    seed: int = payload["seed"]
    base_profile: str = payload["base_profile"]

    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_df = BAD.filter_manifest_by_split(
        manifest_full, split=split, sealed_confirm_locked=sealed_confirm_locked
    )
    boards = BA.sample_virtual_boards(manifest_df, n_boards=n_boards, board_size=board_size, base_seed=seed)
    base_spec_w13 = BA.profile_spec_from_json(base_profile)
    spec_w0 = replace(
        base_spec_w13,
        name=f"{base_profile}__w0",
        subformula_ranker_weight=0.0,
        subformula_ranker_conditional_mode=None,
        subformula_ranker_conditional_weight=None,
    )

    orig_path = BA.W13C1_SCORES_PATH
    try:
        BA.W13C1_SCORES_PATH = scores_path
        ctx = BA.BoardSimContext(manifest_df, log=lambda _: None)
    finally:
        BA.W13C1_SCORES_PATH = orig_path

    by_w: dict[float, dict[str, Any]] = {}
    for w in weights:
        t_w = time.time()
        if w == 0.0:
            by_w[0.0] = BA.evaluate_profile_across_boards(ctx, boards, spec_w0)
        else:
            sp = replace(
                base_spec_w13,
                name=f"{tag}_w{w:.3f}",
                subformula_ranker_weight=float(w),
                subformula_ranker_h1_frac=0.25,
                subformula_ranker_conditional_mode=None,
                subformula_ranker_conditional_weight=None,
            )
            by_w[w] = BA.evaluate_profile_across_boards(ctx, boards, sp)
        print(
            f"[{time.strftime('%H:%M:%S')}] boardsim({split}) {tag} w={w:.3f}: "
            f"mrr={by_w[w]['mean_mrr']:.5f} ({time.time() - t_w:.1f}s)",
            flush=True,
        )
    return by_w


def _eval_boardsim_sweep(
    *,
    split: str,
    sealed_confirm_locked: bool,
    weights: list[float],
    n_boards: int = 20,
    board_size: int = 400,
    seed: int = 20261205,
    n_boot: int = 2000,
) -> dict[str, Any]:
    BAD.validate_split_lock(split, sealed_confirm_locked=sealed_confirm_locked)
    base_profile = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1"
    w_old = list(weights)
    w_new = [w for w in weights if w != 0.0]
    tasks: list[dict[str, Any]] = []
    # Split into up to 4 balanced workers (<= 4 MP workers budget)
    for tag, spath, wlist in (("old", OLD_SCORES_PATH, w_old), ("t07", NEW_SCORES_PATH, w_new)):
        mid_i = (len(wlist) + 1) // 2
        chunks = [c for c in (wlist[:mid_i], wlist[mid_i:]) if c]
        for ch in chunks:
            tasks.append({
                "split": split,
                "sealed_confirm_locked": sealed_confirm_locked,
                "weights": ch,
                "scores_path": str(spath),
                "tag": tag,
                "n_boards": n_boards,
                "board_size": board_size,
                "seed": seed,
                "base_profile": base_profile,
            })
    _log(f"Running boardsim_ac split={split} across {len(tasks)} parallel workers (<=4)...")
    old_by_w: dict[float, dict[str, Any]] = {}
    new_by_w: dict[float, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=min(4, len(tasks))) as ex:
        for task_p, res_map in zip(tasks, ex.map(_run_boardsim_worker, tasks)):
            if task_p["tag"] == "old":
                old_by_w.update(res_map)
            else:
                new_by_w.update(res_map)
    base_w0_res = old_by_w[0.0]

    rows: list[dict[str, Any]] = []
    for w in weights:
        if w == 0.0:
            continue
        p_old_vs_w0 = BA.compare_profiles(old_by_w[w], base_w0_res, n_boot=n_boot)
        p_new_vs_w0 = BA.compare_profiles(new_by_w[w], base_w0_res, n_boot=n_boot)
        p_new_vs_old = BA.compare_profiles(new_by_w[w], old_by_w[w], n_boot=n_boot)

        def _pack_paired(p: dict[str, Any]) -> dict[str, Any]:
            ov = p["overall"]
            out = {
                "overall_diff": round(float(ov["delta"]), 5),
                "overall_ci95": [round(float(ov["ci_lo"]), 5), round(float(ov["ci_hi"]), 5)],
                "strata": {},
            }
            for st_name, st_v in p.get("by_stratum", {}).items():
                out["strata"][st_name] = {
                    "diff": round(float(st_v["delta"]), 5),
                    "ci95": [round(float(st_v["ci_lo"]), 5), round(float(st_v["ci_hi"]), 5)],
                }
            return out

        rows.append({
            "weight": w,
            "old_overall_mrr": round(float(old_by_w[w]["mean_mrr"]), 5),
            "new_overall_mrr": round(float(new_by_w[w]["mean_mrr"]), 5),
            "w0_overall_mrr": round(float(base_w0_res["mean_mrr"]), 5),
            "old_max_std_ratio_err": float(old_by_w[w].get("w13c1_max_abs_std_ratio_err", 0.0)),
            "new_max_std_ratio_err": float(new_by_w[w].get("w13c1_max_abs_std_ratio_err", 0.0)),
            "old_vs_w0": _pack_paired(p_old_vs_w0),
            "new_vs_w0": _pack_paired(p_new_vs_w0),
            "new_vs_old": _pack_paired(p_new_vs_old),
        })

    return {
        "split": split,
        "casmi_files_read": 0,
        "n_boards": n_boards,
        "board_size": board_size,
        "seed": seed,
        "base_profile": base_profile,
        "w0_overall_mrr": round(float(base_w0_res["mean_mrr"]), 5),
        "weights": rows,
    }


def _check_ev_70f_ranks(weights: list[float]) -> list[dict[str, Any]]:
    """Directly verify rank of `ev-70f7877841ae4d90` in `timsbench` across nolib/noref/twins for old vs new."""
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.evaluation import judge as J
    from pipeline.results.w14_t07_w13c1_bugfixes import cube_hook as CH

    _, molecules, base, channels = DC.load_cube(DC.DEFAULT_SHARED_CUBE)
    mols_tb = molecules[molecules["dataset"] == "timsbench_plant_standards"].reset_index(drop=True)
    base_tb = base[base["dataset"] == "timsbench_plant_standards"].reset_index(drop=True)
    chans_tb = {
        k: v[v["dataset"] == "timsbench_plant_standards"].reset_index(drop=True)
        for k, v in channels.items()
    }
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=DC.DEFAULT_SHARED_CUBE)
    os.environ["W13C1_H1_FRAC"] = "0.25"

    rows: list[dict[str, Any]] = []
    for w in weights:
        os.environ["W13C1_WEIGHT"] = str(w)
        ranks_w: dict[str, Any] = {"weight": w}
        for label, spath in (("old", OLD_SCORES_PATH), ("new", NEW_SCORES_PATH)):
            os.environ["W13C1_T07_SCORES_PARQUET"] = str(spath)
            res_df = J.score_arrangement_on_cube(
                mols_tb,
                base_tb,
                chans_tb,
                spec,
                tier="dev04",
                modes=MODES,
                hook=CH.apply_w13c1_t07_varlock,
                cube_dir=DC.DEFAULT_SHARED_CUBE,
            )
            if "molecule_id" in res_df.columns:
                ev = res_df[res_df["molecule_id"].astype(str) == "ev-70f7877841ae4d90"].iloc[0]
            else:
                ev_idx = int(np.flatnonzero(mols_tb["molecule_id"].astype(str) == "ev-70f7877841ae4d90")[0])
                ev = res_df.iloc[ev_idx]
            for m in MODES:
                ranks_w[f"{label}_rank_{m}"] = int(ev[f"place_{m}"])
        rows.append(ranks_w)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dev-sweep", action="store_true")
    ap.add_argument("--run-sealed-once", action="store_true")
    ap.add_argument("--locked-weight", type=float, default=None)
    args = ap.parse_args()

    if args.run_dev_sweep:
        t0 = time.time()
        tmp_dir = OUT / "w14_t07_w13c1_bugfixes" / "judge_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        # 1. ev-70f7877841ae4d90 exact rank check across weight grid
        _log("Checking ev-70f7877841ae4d90 exact rank across weights (old vs new)...")
        ev_ranks = _check_ev_70f_ranks(list(WEIGHT_GRID))
        for r in ev_ranks:
            _log(
                f"  ev-70f7877841ae4d90 w={r['weight']:.3f}: "
                f"noref {r['old_rank_noref']}->{r['new_rank_noref']}, "
                f"nolib {r['old_rank_nolib']}->{r['new_rank_nolib']}, "
                f"twins {r['old_rank_twins']}->{r['new_rank_twins']}"
            )

        # 2. dev04_cube judge.py sweep for old and new
        _log("Running judge.py cube --tier dev04 baseline w=0.000...")
        j_w0 = _run_judge_cube(NEW_SCORES_PATH, 0.0, tmp_dir / "judge_w0.json")

        dev04_sweep: dict[str, list[dict[str, Any]]] = {"old": [], "new": []}
        for tag, spath in (("old", OLD_SCORES_PATH), ("new", NEW_SCORES_PATH)):
            for w in WEIGHT_GRID:
                if w == 0.0:
                    continue
                _log(f"Running judge.py cube --tier dev04 ({tag}, w={w:.3f})...")
                jdoc = _run_judge_cube(spath, w, tmp_dir / f"judge_{tag}_w{w:.3f}.json")
                summ = _extract_judge_summary(jdoc, j_w0)
                summ["weight"] = w
                dev04_sweep[tag].append(summ)

        # 3. boardsim_ac --split dev_2_3 sweep
        bs_dev23 = _eval_boardsim_sweep(
            split="dev_2_3",
            sealed_confirm_locked=False,
            weights=list(BOARDSIM_DEV_WEIGHT_GRID),
        )

        out = {
            "casmi_files_read": 0,
            "elapsed_seconds": round(time.time() - t0, 2),
            "weight_grid": list(WEIGHT_GRID),
            "ev_70f7877841ae4d90_ranks": ev_ranks,
            "dev04_w0_baseline": _extract_judge_summary(j_w0),
            "dev04_cube_sweep": dev04_sweep,
            "boardsim_dev_2_3_sweep": bs_dev23,
        }
        out_path = RESULTS_DIR / "weight_curve_dev04_and_dev23.json"
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        _log(f"Wrote {out_path}")

    if args.run_sealed_once:
        if args.locked_weight is None:
            raise ValueError("--locked-weight is required with --run-sealed-once")
        w_lock = float(args.locked_weight)
        _log(f"Running SINGLE LOCKED READ on boardsim_ac --split sealed_1_3 (w={w_lock:.3f})...")
        bs_sealed = _eval_boardsim_sweep(
            split="sealed_1_3",
            sealed_confirm_locked=True,
            weights=[0.0, w_lock],
        )
        out_sealed = RESULTS_DIR / "boardsim_sealed_1_3_locked.json"
        out_sealed.write_text(json.dumps(bs_sealed, indent=2), encoding="utf-8")
        _log(f"Wrote {out_sealed}")

        # Also save official judge.py cube --tier dev04 JSON for the locked weight (new & old)
        j_new_path = RESULTS_DIR / "judge_t07_locked_dev04.json"
        j_old_path = RESULTS_DIR / "judge_old_at_locked_w_dev04.json"
        _run_judge_cube(NEW_SCORES_PATH, w_lock, j_new_path)
        _run_judge_cube(OLD_SCORES_PATH, w_lock, j_old_path)
        _log(f"Wrote {j_new_path} and {j_old_path}")


if __name__ == "__main__":
    main()
