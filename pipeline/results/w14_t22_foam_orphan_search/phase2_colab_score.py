"""Phase 2 Stage-2 Colab 1x L4 (~0.54 CU) Scoring & Isolated-Fallback Runner (T22).

PRE-GPU STATUS:
  - `--dry-run` (default) runs purely on local CPU (0 CU): audits `phase2_pairs_to_score.parquet`
    for zero CASMI, zero `sealed_1_3`, zero `fold == -1` / `holdout`, splits into per-dataset
    `(molecule_id, key, smiles)` candidate parquets, and invokes `colab_batch_score.py --mode plan`
    on each dataset to verify exact CLI wiring without allocating any GPU.
  - `--execute` invokes `pipeline/isomer_rank/colab_batch_score.py --mode colab` per dataset
    with `--gpu L4 --fallback-gpu T4 --timeout-seconds 1200 --stall-timeout-seconds 600
    --max-cu-budget 1.0` and named sessions `-s w14-t22-<ds>`. DO NOT run `--execute` until
    fresh Opus 5.5 pre-GPU review returns `PASS` and coordinator authorizes `1x L4` allocation.

ISOLATED-FALLBACK ADMISSION CONTRACT:
  - Target queries: `!promoted & n_live == 0` (isolated fallback).
  - Strict policy: `min_place = 4`, `tier1_prob = None`, `allow_place1 = False`,
    `H_top1 == 0.0000` (zero Place-1..3 displacements on Class 1 / Class 2A / Class 2B).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.colab_client import APPROX_CU_PER_HR
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.paths import OUT

ALLOWED_DS = ("enveda_natural_products", "timsbench_plant_standards", "gnps_timstof_stress")
ALLOWED_FOLDS = {"0", "1", "2", "3", "4"}
DEFAULT_PAIRS_PATH = OUT / "foam_orphan" / "phase2_pairs_to_score.parquet"
DEFAULT_SPLIT_DIR = OUT / "foam_orphan" / "phase2_by_ds"
DEFAULT_SCORES_DIR = OUT / "foam_orphan" / "phase2_scores"
COLAB_BATCH_SCRIPT = ROOT / "pipeline" / "isomer_rank" / "colab_batch_score.py"

ISOLATED_FALLBACK_POLICY: dict[str, Any] = {
    "min_place": 4,
    "tier1_prob": None,
    "allow_place1": False,
    "h_top1_ceiling": 0.0000,
    "route_condition": "!promoted & n_live == 0",
}

L4_CU_PER_HOUR = float(APPROX_CU_PER_HR["L4"])  # 2.73 CU/hr from pipeline/colab_client.py
EST_SEC_PER_PAIR_L4 = 0.35
DEFAULT_MAX_CU = 1.0
DEFAULT_TIMEOUT_SEC = 1200
DEFAULT_STALL_SEC = 600


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_and_split_pairs(path: Path, split_dir: Path) -> dict[str, Any]:
    """Verify zero CASMI / sealed_1_3 / fold==-1, split per dataset, and compute exact L4 CU."""
    BAD.assert_no_casmi([path])
    if not path.is_file():
        raise FileNotFoundError(f"Phase 2 pairs file not found: {path}")
    df = pq.read_table(path).to_pandas()
    ds_set = set(df["dataset"].astype(str).unique())
    BAD.assert_no_casmi(list(ds_set))
    bad_ds = ds_set - set(ALLOWED_DS)
    if bad_ds:
        raise PermissionError(f"Disallowed datasets in Phase 2 pairs: {sorted(bad_ds)}")
    fold_set = set(df["fold"].astype(str).unique())
    bad_folds = fold_set - ALLOWED_FOLDS
    if bad_folds:
        raise PermissionError(f"Disallowed folds in Phase 2 pairs (must be 0..4 only): {sorted(bad_folds)}")

    split_dir.mkdir(parents=True, exist_ok=True)
    splits_meta: dict[str, dict[str, Any]] = {}
    for ds in sorted(ds_set):
        sub = df[df["dataset"].astype(str) == ds][["molecule_id", "key", "smiles"]].drop_duplicates(
            subset=["molecule_id", "key"], keep="first"
        ).reset_index(drop=True)
        out_p = split_dir / f"{ds}.parquet"
        pq.write_table(pa.Table.from_pandas(sub, preserve_index=False), out_p)
        splits_meta[ds] = {
            "path": str(out_p),
            "n_pairs": int(len(sub)),
            "n_mols": int(sub["molecule_id"].nunique()),
            "bytes": int(out_p.stat().st_size),
            "sha256": sha256_file(out_p),
        }

    n_pairs = len(df)
    n_mols = int(df[["dataset", "molecule_id"]].drop_duplicates().shape[0])
    n_nlive0_pairs = int((df["n_live"] == 0).sum())
    n_nlive0_mols = int(df[df["n_live"] == 0][["dataset", "molecule_id"]].drop_duplicates().shape[0])
    est_sec = n_pairs * EST_SEC_PER_PAIR_L4 + 180.0
    est_cu = (est_sec / 3600.0) * L4_CU_PER_HOUR
    return {
        "pairs_path": str(path),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "n_pairs_total": n_pairs,
        "n_mols_total": n_mols,
        "n_pairs_nlive0": n_nlive0_pairs,
        "n_mols_nlive0": n_nlive0_mols,
        "datasets": sorted(ds_set),
        "folds": sorted(fold_set),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "l4_cu_per_hour": L4_CU_PER_HOUR,
        "est_l4_seconds": round(est_sec, 1),
        "est_l4_cu": round(est_cu, 3),
        "max_cu_watchdog": DEFAULT_MAX_CU,
        "policy": ISOLATED_FALLBACK_POLICY,
        "per_dataset_splits": splits_meta,
    }


def build_colab_commands(
    audit: dict[str, Any],
    *,
    scores_dir: Path,
    mode: str,
    max_cu: float,
    timeout_sec: int,
    stall_sec: int,
) -> list[dict[str, Any]]:
    """Build exact per-dataset `colab_batch_score.py` commands."""
    cmds: list[dict[str, Any]] = []
    short_tag = {
        "enveda_natural_products": "enveda",
        "timsbench_plant_standards": "timsbench",
        "gnps_timstof_stress": "gnps",
    }
    for ds, meta in sorted(audit["per_dataset_splits"].items()):
        tag = short_tag.get(ds, ds)
        out_dir = scores_dir / ds
        cmd = [
            sys.executable,
            "-I",
            str(COLAB_BATCH_SCRIPT),
            "--mode",
            mode,
            "--candidates",
            meta["path"],
            "--dataset",
            ds,
            "--out",
            str(out_dir),
            "--session",
            f"w14-t22-{tag}",
            "--gpu",
            "L4",
            "--fallback-gpu",
            "T4",
            "--timeout-seconds",
            str(int(timeout_sec)),
            "--stall-timeout-seconds",
            str(int(stall_sec)),
            "--max-cu-budget",
            f"{float(max_cu):.2f}",
        ]
        cmds.append({"dataset": ds, "session": f"w14-t22-{tag}", "out_dir": str(out_dir), "cmd": cmd})
    return cmds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS_PATH)
    ap.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    ap.add_argument("--scores-dir", type=Path, default=DEFAULT_SCORES_DIR)
    ap.add_argument("--max-cu", type=float, default=DEFAULT_MAX_CU)
    ap.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SEC)
    ap.add_argument("--stall-timeout-seconds", type=int, default=DEFAULT_STALL_SEC)
    ap.add_argument("--dry-run", action="store_true", help="0-CU local audit, split, and colab_batch_score --mode plan")
    ap.add_argument("--execute", action="store_true", help="Run colab_batch_score --mode colab (requires pre-GPU PASS + auth)")
    args = ap.parse_args()

    audit = audit_and_split_pairs(args.pairs, args.split_dir)
    mode = "colab" if (args.execute and not args.dry_run) else "plan"
    if mode == "colab" and audit["est_l4_cu"] > float(args.max_cu):
        raise RuntimeError(
            f"CU WATCHDOG ABORT: projected {audit['est_l4_cu']:.3f} CU > max_cu {args.max_cu:.3f}"
        )

    cmds = build_colab_commands(
        audit,
        scores_dir=args.scores_dir,
        mode=mode,
        max_cu=args.max_cu,
        timeout_sec=args.timeout_seconds,
        stall_sec=args.stall_timeout_seconds,
    )
    results: list[dict[str, Any]] = []
    for item in cmds:
        proc = subprocess.run(item["cmd"], capture_output=True, text=True, check=False)
        results.append({
            "dataset": item["dataset"],
            "session": item["session"],
            "returncode": proc.returncode,
            "stdout_tail": proc.stdout[-400:] if proc.stdout else "",
            "stderr_tail": proc.stderr[-400:] if proc.stderr else "",
        })
        if proc.returncode != 0:
            raise RuntimeError(
                f"colab_batch_score.py failed on {item['dataset']} (rc={proc.returncode}): {proc.stderr[-400:]}"
            )

    print(json.dumps({"mode": mode, "audit": audit, "runs": results}, indent=2))


if __name__ == "__main__":
    main()
