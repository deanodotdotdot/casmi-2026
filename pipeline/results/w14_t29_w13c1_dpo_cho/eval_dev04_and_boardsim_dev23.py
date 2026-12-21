"""Run fixed `dev04_cube` (`judge.py cube`) + `boardsim_ac dev_2_3` evaluation for T29 vs T07 vs ENS50 (`0 CU`).

Uses the branch-local fixed `cube_hook.py` (exact `ctx["short"]` shortlist mask) for BOTH:
  - `w0.08_unif`: uniform weight `0.08`
  - `T08_cond`: shipped `T08` conditional weight (`mol_top1_pubchem`, `w_base=0.02`, `w_pub=0.35`, `stdR==1.0`)
And evaluates `boardsim_ac --split dev_2_3` (`0` `sealed_1_3` reads, `0` CASMI reads) across
`T08_cond`, `w0.015_unif`, and `w0.08_unif`, saving `boardsim_dev23_t29_vs_t07.json` and
`dev04_fixed_comparison.json`.
"""
from __future__ import annotations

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

from pipeline.evaluation import boardsim_ac as BA  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent
PYTHON = str(ROOT / ".venv" / "bin" / "python")
HOOK_SPEC = "pipeline.results.w14_t29_w13c1_dpo_cho.cube_hook:apply_w13c1_t29_fixed"

SCORES_PATHS: dict[str, Path] = {
    "T07": INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet",
    "T29": OUT / "w14_t29_w13c1_dpo_cho" / "t29_ema_dev04_scores.parquet",
    "ENS50": OUT / "w14_t29_w13c1_dpo_cho" / "t07_t29_ens50_dev04_scores.parquet",
}

SLICES = (
    "enveda_0_4",
    "timsbench",
    "public_np_0_4",
    "np_0_4",
    "np_cho",
    "enveda_cho",
    "gnps_0_4",
    "dev_0_4",
    "dev_pubchem_only",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _run_judge(
    scores_path: Path,
    *,
    mode: str,
    w_base: float,
    w_pub: float,
    out_json: Path,
) -> dict[str, Any]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["W13C1_SCORES_PARQUET"] = str(scores_path)
    env["W13C1_COND_MODE"] = mode
    env["W13C1_W_BASE"] = str(w_base)
    env["W13C1_W_PUB"] = str(w_pub)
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
        HOOK_SPEC,
        "--boot",
        "2000",
        "--no-log",
        "--out-json",
        str(out_json),
    ]
    cp = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if cp.returncode != 0:
        raise RuntimeError(f"judge.py cube failed ({out_json.name}):\n{cp.stderr}\n{cp.stdout}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def _eval_boardsim_dev23() -> dict[str, Any]:
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_df = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    boards = BA.sample_virtual_boards(manifest_df, n_boards=20, board_size=400, base_seed=20261205)
    base_spec = BA.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")

    configs = [
        (
            "T08_cond_0.02_0.35",
            lambda tag: replace(
                base_spec,
                name=f"{tag}_t08_cond",
                subformula_ranker_weight=0.02,
                subformula_ranker_h1_frac=0.25,
                subformula_ranker_conditional_mode="mol_top1_pubchem",
                subformula_ranker_conditional_weight=0.35,
            ),
        ),
        (
            "w0.015_unif",
            lambda tag: replace(
                base_spec,
                name=f"{tag}_w0015",
                subformula_ranker_weight=0.015,
                subformula_ranker_h1_frac=0.25,
                subformula_ranker_conditional_mode=None,
                subformula_ranker_conditional_weight=None,
            ),
        ),
        (
            "w0.08_unif",
            lambda tag: replace(
                base_spec,
                name=f"{tag}_w008",
                subformula_ranker_weight=0.08,
                subformula_ranker_h1_frac=0.25,
                subformula_ranker_conditional_mode=None,
                subformula_ranker_conditional_weight=None,
            ),
        ),
    ]

    raw_res: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] = {
        "schema_version": "w14_t29_boardsim_dev23/v1",
        "split": "dev_2_3",
        "sealed_1_3_reads": 0,
        "casmi_files_read": 0,
        "n_boards": 20,
        "board_size": 400,
        "seed": 20261205,
        "configs": {},
    }

    for tag, p in SCORES_PATHS.items():
        orig = BA.W13C1_SCORES_PATH
        try:
            BA.W13C1_SCORES_PATH = p
            ctx = BA.BoardSimContext(manifest_df, log=lambda _: None)
        finally:
            BA.W13C1_SCORES_PATH = orig
        raw_res[tag] = {}
        for cfg_name, spec_fn in configs:
            ev = BA.evaluate_profile_across_boards(ctx, boards, spec_fn(tag))
            raw_res[tag][cfg_name] = ev
            _log(f"boardsim(dev_2_3) {tag:5s} | {cfg_name:18s} | mean_mrr={ev['mean_mrr']:.6f}")

    for cfg_name, _ in configs:
        c_out: dict[str, Any] = {
            "mean_mrr": {tag: round(float(raw_res[tag][cfg_name]["mean_mrr"]), 6) for tag in SCORES_PATHS},
            "paired_vs_T07": {},
        }
        for tag in ("T29", "ENS50"):
            cmp = BA.compare_profiles(raw_res[tag][cfg_name], raw_res["T07"][cfg_name], n_boot=2000, seed=20261205)
            c_out["paired_vs_T07"][f"{tag}_vs_T07"] = cmp
            ov = cmp["overall"]
            _log(
                f"PAIRED {cfg_name:18s} | {tag:5s} - T07: "
                f"delta={ov['delta']:+.6f} [{ov['ci_lo']:+.6f}, {ov['ci_hi']:+.6f}]"
            )
        summary["configs"][cfg_name] = c_out
    return summary


def main() -> int:
    t0 = time.monotonic()
    dev04_summary: dict[str, Any] = {
        "schema_version": "w14_t29_dev04_fixed_eval/v1",
        "hook": HOOK_SPEC,
        "casmi_files_read": 0,
        "configs": {},
    }

    judge_configs = [
        ("w0.08_unif", "uniform", 0.08, 0.08),
        ("T08_cond_0.02_0.35", "mol_top1_pubchem", 0.02, 0.35),
    ]
    for cfg_name, cond_mode, wb, wp in judge_configs:
        j_by_tag: dict[str, Any] = {}
        for tag, sp in SCORES_PATHS.items():
            out_j = RESULTS_DIR / f"judge_{tag.lower()}_{cfg_name.lower()}_dev04.json"
            _log(f"Running judge.py cube ({cfg_name}) for {tag}...")
            j_by_tag[tag] = _run_judge(sp, mode=cond_mode, w_base=wb, w_pub=wp, out_json=out_j)

        c_rec: dict[str, Any] = {}
        for mode in ("noref", "twins", "nolib"):
            c_rec[mode] = {}
            for sl in SLICES:
                v0 = float(j_by_tag["T07"]["report"][mode][sl]["variant"])
                v1 = float(j_by_tag["T29"]["report"][mode][sl]["variant"])
                v2 = float(j_by_tag["ENS50"]["report"][mode][sl]["variant"])
                c_rec[mode][sl] = {
                    "T07_var": round(v0, 5),
                    "T29_var": round(v1, 5),
                    "ENS50_var": round(v2, 5),
                    "T29_minus_T07": round(v1 - v0, 5),
                    "ENS50_minus_T07": round(v2 - v0, 5),
                    "T07_diff_vs_t1a": round(float(j_by_tag["T07"]["report"][mode][sl]["diff"]), 5),
                    "T29_diff_vs_t1a": round(float(j_by_tag["T29"]["report"][mode][sl]["diff"]), 5),
                    "ENS50_diff_vs_t1a": round(float(j_by_tag["ENS50"]["report"][mode][sl]["diff"]), 5),
                }
        dev04_summary["configs"][cfg_name] = c_rec

    (RESULTS_DIR / "dev04_fixed_comparison.json").write_text(
        json.dumps(dev04_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _log("Saved dev04_fixed_comparison.json")

    bs_summary = _eval_boardsim_dev23()
    bs_summary["wall_seconds"] = round(time.monotonic() - t0, 2)
    (RESULTS_DIR / "boardsim_dev23_t29_vs_t07.json").write_text(
        json.dumps(bs_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _log(f"Saved boardsim_dev23_t29_vs_t07.json (total {bs_summary['wall_seconds']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
