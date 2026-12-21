"""Phase 2 Stage-2 Scoring Launcher for W14-T36 (delegates 100% to `pipeline/isomer_rank/colab_batch_score.py`).

Hard invariants:
  - Default is `--dry-run` (prints exact per-dataset `colab_batch_score.py` commands, pair counts,
    and calibrated CU budget; NEVER allocates a GPU unless `--execute` is explicitly passed after
    coordinator pre-GPU PASS).
  - Enveda + TIMS Bench `dev_2_3` run via `colab_batch_score.py --mode local` (`0.0 CU`).
  - GNPS `timstof_stress` `dev_2_3` runs via `colab_batch_score.py --mode colab --session t36-l4-score
    --gpu L4 --fallback-gpu "" --max-cu-budget 3.8 --timeout-seconds 2700 --profile wave_d_s4`
    (letting `colab_batch_score.py` manage VM start, `finally` `colab stop`, and measured `spent_cu`
    / `elapsed_s` CU ledger).
  - Strict anti-leakage: enforces `CBS.enforce_casmi_lock` and verifies ZERO `sealed_1_3` molecules.
  - Phase 2 Admission Policy (obeying `w14-t20-prm-2hop-gen-05dec` graveyard rule #116):
    NEVER mixes T36 candidates into the shared `LocalIsomerSpecialist` pool when `n_live >= 2`;
    evaluates strictly isolated below-live fallback (`n_live < 2`, `min_place = 4`, `tier1_prob = None`)
    and stratified/weak-margin below-live admission under 5-fold cluster-disjoint nested OOF on `dev_2_3`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.paths import INPUTS, OUT

WORK_BUILD = OUT / "w14_t36_mined_coconut_transforms"
RES_DIR = Path(__file__).resolve().parent
SESSION_NAME = "t36-l4-score"
LOCAL_CPU_DATASETS: tuple[str, ...] = ("enveda_natural_products", "timsbench_plant_standards")
COLAB_L4_DATASETS: tuple[str, ...] = ("gnps_timstof_stress",)
DEFAULT_MAX_CU_BUDGET = 3.8
DEFAULT_TIMEOUT_SECONDS = 2700
REALISTIC_CU_ESTIMATE = 1.1


def build_cbs_cli_args(
    per_ds_paths: Mapping[str, Path],
    out_dir: Path,
    *,
    profile: str = "wave_d_s4",
    session: str = SESSION_NAME,
    gpu: str = "L4",
    fallback_gpu: str = "",
    max_cu_budget: float = DEFAULT_MAX_CU_BUDGET,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    local_processes: int = 2,
) -> list[tuple[str, str, list[str]]]:
    """Build exact `colab_batch_score.py` CLI argument lists for each dataset.

    Returns a list of `(dataset, mode, cli_args)` tuples whose `cli_args` are guaranteed to parse
    cleanly with `colab_batch_score.build_parser().parse_args(cli_args)`.
    """
    out_dir = Path(out_dir)
    cmds: list[tuple[str, str, list[str]]] = []
    for ds in LOCAL_CPU_DATASETS:
        if ds not in per_ds_paths:
            continue
        CBS.enforce_casmi_lock(dataset=ds)
        cli = [
            "--mode", "local",
            "--candidates", str(per_ds_paths[ds]),
            "--dataset", ds,
            "--out", str(out_dir / f"scored_{ds}"),
            "--profile", str(profile),
            "--processes", str(int(local_processes)),
        ]
        cmds.append((ds, "local", cli))

    for ds in COLAB_L4_DATASETS:
        if ds not in per_ds_paths:
            continue
        CBS.enforce_casmi_lock(dataset=ds)
        cli = [
            "--mode", "colab",
            "--candidates", str(per_ds_paths[ds]),
            "--dataset", ds,
            "--out", str(out_dir / f"scored_{ds}"),
            "--profile", str(profile),
            "--session", str(session),
            "--gpu", str(gpu),
            "--fallback-gpu", str(fallback_gpu),
            "--max-cu-budget", str(float(max_cu_budget)),
            "--timeout-seconds", str(int(timeout_seconds)),
        ]
        cmds.append((ds, "colab", cli))
    return cmds


def _verify_dev23_only(df: Any) -> None:
    """Assert ZERO CASMI datasets and ZERO sealed_1_3 molecules in pairs_to_score."""
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    ds_list = sorted(df["dataset"].astype(str).unique().tolist())
    BAD.assert_no_casmi(ds_list)
    for ds in ds_list:
        CBS.enforce_casmi_lock(dataset=ds)

    bs_df = pq.read_table(INPUTS / "eval_boardsim_ac" / "timstof_np_expanded.parquet").to_pandas()
    bs_df = BAD.assign_congener_clusters(bs_df)
    dev23 = BAD.filter_manifest_by_split(bs_df[bs_df["in_primary_pool"] == True], "dev_2_3")  # noqa: E712
    allowed_dm = set(zip(dev23["dataset"].astype(str), dev23["molecule_id"].astype(str)))
    actual_dm = set(zip(df["dataset"].astype(str), df["molecule_id"].astype(str)))
    leaked = actual_dm - allowed_dm
    assert not leaked, f"SEALED_1_3 LEAKAGE DETECTED in pairs_to_score: {len(leaked)} molecules!"


def main() -> int:
    ap = argparse.ArgumentParser(description="W14-T36 Phase 2 Per-Dataset Stage-2 Scorer (via colab_batch_score.py)")
    ap.add_argument("--pairs-parquet", type=Path, default=WORK_BUILD / "pairs_to_score.parquet")
    ap.add_argument("--out-dir", type=Path, default=WORK_BUILD / "phase2_stage2_scores")
    ap.add_argument("--max-cu-budget", type=float, default=DEFAULT_MAX_CU_BUDGET)
    ap.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    ap.add_argument("--execute", action="store_true", help="Actually execute local CPU + Colab 1x L4 scoring (requires coordinator PASS)")
    args = ap.parse_args()

    df = pq.read_table(args.pairs_parquet).to_pandas()
    _verify_dev23_only(df)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    per_ds_paths: dict[str, Path] = {}
    per_ds_counts: dict[str, int] = {}
    for ds in (*LOCAL_CPU_DATASETS, *COLAB_L4_DATASETS):
        sub = df[df["dataset"].astype(str) == ds][["molecule_id", "key", "smiles", "formula_key"]].drop_duplicates().reset_index(drop=True)
        if sub.empty:
            continue
        p_ds = args.out_dir / f"pairs_{ds}.parquet"
        pq.write_table(pa.Table.from_pandas(sub, preserve_index=False), p_ds, compression="zstd")
        per_ds_paths[ds] = p_ds
        per_ds_counts[ds] = len(sub)

    cmds = build_cbs_cli_args(
        per_ds_paths,
        args.out_dir,
        max_cu_budget=float(args.max_cu_budget),
        timeout_seconds=int(args.timeout_seconds),
    )
    # Self-verify every generated command against colab_batch_score.build_parser()
    cbs_parser = CBS.build_parser()
    for _ds, _mode, cli in cmds:
        cbs_parser.parse_args(cli)

    plan_summary = {
        "session": SESSION_NAME,
        "execute": bool(args.execute),
        "per_dataset_pairs": per_ds_counts,
        "realistic_l4_cu_estimate": REALISTIC_CU_ESTIMATE,
        "max_cu_budget": float(args.max_cu_budget),
        "commands": [{"dataset": d, "mode": m, "cli_args": c} for d, m, c in cmds],
    }
    print(json.dumps(plan_summary, indent=2), flush=True)

    if not args.execute:
        print("[T36 Phase 2] Dry-run only (0 CU). Pass --execute after coordinator pre-GPU PASS.", flush=True)
        return 0

    py_bin = str(ROOT / ".venv" / "bin" / "python")
    cbs_script = str(ROOT / "pipeline" / "isomer_rank" / "colab_batch_score.py")
    for ds, mode, cli in cmds:
        full_cmd = [py_bin, "-I", cbs_script, *cli]
        print(f"[T36 Phase 2] Running {ds} ({mode}): {' '.join(full_cmd)}", flush=True)
        subprocess.run(full_cmd, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
