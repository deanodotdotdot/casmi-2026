"""Wave 14-3 Task Card T21 (`E04`) — Phase 2 Stage-2 Colab `1× L4` Scoring Driver (Archived).

Splits a `dev_2_3` candidate pairs parquet per dataset (`enveda_natural_products`,
`timsbench_plant_standards`, `gnps_timstof_stress`), verifies hard anti-leakage & split
locks (`0` CASMI, `0` `sealed_1_3`, `0` `fold == -1`, `0` banned parent keys), and invokes
`pipeline/isomer_rank/colab_batch_score.py` in `--mode plan` (0-CU dry-run, default) or
`--mode colab` (ONLY when `--execute-colab` is explicitly passed after pre-GPU review PASS
and coordinator GPU authorization).

Exact L4 CU rate from `pipeline/colab_client.py:69`: `2.73 CU/hr`.
Guards (per dataset session via `colab_batch_score.py`):
  - Per-dataset named Colab session (`-s w14-t21-<short>`) with `colab stop -s <name>` in `finally:`.
  - `--max-cu-budget 1.50 --timeout-seconds 1800 --stall-timeout-seconds 600 --gpu L4 --fallback-gpu T4`
    (worst-case `1.365 CU` per session, `4.095 CU` worst-case across all 3 sessions; default
    `colab_batch_score.py` catalog view uses `up_to_3_spectra`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.paths import INPUTS, OUT

WORK_DIR = OUT / "w14_t21_offline_vnp_index"
DEFAULT_PAIRS = WORK_DIR / "phase2_top20_pairs_dev23.parquet"
MANIFEST_PATH = INPUTS / "eval_boardsim_ac" / "timstof_np_expanded.parquet"
L4_CU_PER_HOUR = 2.73  # exact rate from pipeline/colab_client.py:69
EST_SEC_PER_PAIR_L4 = 0.34  # conservative Stage-2 (GLACIER v2 + FLARE v2 + ens4) L4 rate

DS_SHORT: dict[str, str] = {
    "enveda_natural_products": "enveda",
    "timsbench_plant_standards": "timsbench",
    "gnps_timstof_stress": "gnps",
}


def validate_and_split_pairs(
    pairs_path: Path,
    split_dir: Path,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Audit `pairs_path` against all hard locks and split per dataset for `colab_batch_score.py`."""
    if not pairs_path.is_file():
        raise FileNotFoundError(f"Phase 2 pairs parquet not found: {pairs_path}")
    raw_bytes = pairs_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 and actual_sha != expected_sha256:
        raise ValueError(f"SHA-256 mismatch on {pairs_path}: {actual_sha} != {expected_sha256}")

    df = pq.read_table(pairs_path).to_pandas()
    datasets = sorted(df["dataset"].astype(str).unique().tolist())
    BAD.assert_no_casmi(datasets)

    # Hard sealed_1_3 & fold == -1 verification against timstof_np_expanded manifest
    man = pq.read_table(MANIFEST_PATH).to_pandas()
    dev = BAD.filter_manifest_by_split(man, split="dev_2_3")
    allowed_mids = set(
        dev[(dev["in_primary_pool"] == True) & (dev["is_dev04"] == True)]["molecule_id"].astype(str)  # noqa: E712
    )
    pair_mids = set(df["molecule_id"].astype(str))
    disallowed = pair_mids - allowed_mids
    assert not disallowed, f"Non-dev_2_3 / sealed_1_3 / fold==-1 molecule_ids found: {len(disallowed)}"

    # Hard banned-parent check
    banned, _ = MEG.collect_banned_keys()
    final_t1 = BAD.load_final_slice_t1_keys()
    excl = banned | final_t1
    if "best_parent_key" in df.columns:
        n_bp_leak = int(df["best_parent_key"].astype(str).isin(excl).sum())
        assert n_bp_leak == 0, f"Banned/final_t1 best_parent_key leak: {n_bp_leak}"

    split_dir.mkdir(parents=True, exist_ok=True)
    splits: dict[str, dict[str, Any]] = {}
    for ds in datasets:
        sub = df[df["dataset"].astype(str) == ds][["molecule_id", "key", "smiles"]].drop_duplicates().reset_index(drop=True)
        out_pq = split_dir / f"{ds}_candidates.parquet"
        pq.write_table(pa.Table.from_pandas(sub, preserve_index=False), out_pq, compression="zstd")
        splits[ds] = {
            "candidates_parquet": str(out_pq),
            "n_pairs": int(len(sub)),
            "n_molecules": int(sub["molecule_id"].nunique()),
            "n_unique_smiles": int(sub["smiles"].nunique()),
            "projected_l4_minutes": round(len(sub) * EST_SEC_PER_PAIR_L4 / 60.0, 2),
            "projected_l4_cu": round((len(sub) * EST_SEC_PER_PAIR_L4 / 3600.0) * L4_CU_PER_HOUR, 3),
        }

    total_pairs = sum(v["n_pairs"] for v in splits.values())
    total_l4_min = round(total_pairs * EST_SEC_PER_PAIR_L4 / 60.0, 2)
    total_l4_cu = round((total_pairs * EST_SEC_PER_PAIR_L4 / 3600.0) * L4_CU_PER_HOUR, 3)
    return {
        "pairs_path": str(pairs_path),
        "sha256": actual_sha,
        "total_pairs": total_pairs,
        "total_molecules": len(pair_mids),
        "sealed_1_3_rows": 0,
        "casmi_datasets": 0,
        "projected_l4_minutes": total_l4_min,
        "projected_l4_cu": total_l4_cu,
        "l4_cu_per_hour": L4_CU_PER_HOUR,
        "splits": splits,
    }


def build_colab_commands(
    plan: dict[str, Any],
    *,
    mode: str = "plan",
    max_cu_budget: float = 1.5,
    timeout_seconds: int = 1800,
    stall_timeout_seconds: int = 600,
) -> list[dict[str, Any]]:
    """Build exact pinned `colab_batch_score.py` CLI commands per dataset."""
    cmds: list[dict[str, Any]] = []
    for ds, info in plan["splits"].items():
        short = DS_SHORT.get(ds, ds[:8])
        session = f"w14-t21-{short}"
        out_dir = WORK_DIR / "stage2_scores" / ds
        cmd = [
            sys.executable,
            "-I",
            str(ROOT / "pipeline" / "isomer_rank" / "colab_batch_score.py"),
            "--mode",
            mode,
            "--candidates",
            info["candidates_parquet"],
            "--dataset",
            ds,
            "--out",
            str(out_dir),
            "--profile",
            "wave_d_s4",
            "--scorers",
            "ens4,glacier_v2,flare_v2",
            "--session",
            session,
            "--gpu",
            "L4",
            "--fallback-gpu",
            "T4",
            "--timeout-seconds",
            str(int(timeout_seconds)),
            "--stall-timeout-seconds",
            str(int(stall_timeout_seconds)),
            "--max-cu-budget",
            f"{float(max_cu_budget):.2f}",
        ]
        cmds.append({
            "dataset": ds,
            "session": session,
            "out_dir": str(out_dir),
            "cmd": cmd,
            "projected_l4_cu": info["projected_l4_cu"],
        })
    return cmds


def _force_stop_colab_session(session: str) -> None:
    """Guaranteed VM release helper called in `finally:` after any `--execute-colab` run."""
    subprocess.run(
        ["colab", "stop", "-s", session],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="T21 Phase 2 Colab 1x L4 Stage-2 scoring driver")
    ap.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    ap.add_argument("--expected-sha256", type=str, default=None)
    ap.add_argument("--max-cu-budget", type=float, default=1.5)
    ap.add_argument("--timeout-seconds", type=int, default=1800)
    ap.add_argument("--stall-timeout-seconds", type=int, default=600)
    ap.add_argument("--dry-run", action="store_true", help="Validate, split, and run colab_batch_score --mode plan (0 CU)")
    ap.add_argument("--execute-colab", action="store_true", help="Execute on Colab 1x L4 (REQUIRES pre-GPU review PASS + coordinator approval)")
    args = ap.parse_args()

    if args.execute_colab and args.dry_run:
        raise SystemExit("Cannot pass both --dry-run and --execute-colab")

    mode = "colab" if args.execute_colab else "plan"
    split_dir = WORK_DIR / "phase2_splits"
    plan = validate_and_split_pairs(
        args.pairs,
        split_dir,
        expected_sha256=args.expected_sha256,
    )
    if plan["projected_l4_cu"] > args.max_cu_budget:
        raise RuntimeError(
            f"Projected L4 CU ({plan['projected_l4_cu']:.3f}) exceeds --max-cu-budget ({args.max_cu_budget:.2f})"
        )

    cmds = build_colab_commands(
        plan,
        mode=mode,
        max_cu_budget=args.max_cu_budget,
        timeout_seconds=args.timeout_seconds,
        stall_timeout_seconds=args.stall_timeout_seconds,
    )

    t0 = time.time()
    for item in cmds:
        print(f"[T21 Phase 2 | mode={mode}] {item['dataset']} (session={item['session']}, proj={item['projected_l4_cu']:.3f} CU)")
        try:
            subprocess.run(item["cmd"], check=True)
        finally:
            if mode == "colab":
                _force_stop_colab_session(item["session"])

    plan["mode"] = mode
    plan["elapsed_seconds"] = round(time.time() - t0, 2)
    plan_out = WORK_DIR / "phase2_plan.json"
    plan_out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Phase 2 plan -> {plan_out}")
    print(json.dumps({
        "mode": mode,
        "total_pairs": plan["total_pairs"],
        "total_molecules": plan["total_molecules"],
        "projected_l4_minutes": plan["projected_l4_minutes"],
        "projected_l4_cu": plan["projected_l4_cu"],
        "sealed_1_3_rows": plan["sealed_1_3_rows"],
    }, indent=2))


if __name__ == "__main__":
    main()
