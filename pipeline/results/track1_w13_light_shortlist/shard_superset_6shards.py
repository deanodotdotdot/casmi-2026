"""W13-A2 Step 1b: Shard Superset Boundary Table into 6 Balanced L4 Shards & Run 0-CU Plans.

Splits `build/w13a2_shortlist/colab_batch/boundary_superset_global_k200.parquet` (`394,143` rows)
strictly by `molecule_id` into 6 workload-balanced shards (`shard_{0..5}.parquet` +
`spectra_shard_{0..5}.parquet`) balanced by exact estimated `GLACIER v2` pos+neg simulation count,
then runs `pipeline/isomer_rank/colab_batch_score.py --mode plan` (`0 CU`) on each shard with:
  - `--gpu L4 --fallback-gpu ""` (L4-only, zero T4 fallback)
  - `--timeout-seconds 3300` (55 min, the hard MAX_TIMEOUT_SECONDS cap of colab_client.py)
  - `--max-cu-budget 3.0` (`2.503 CU` worst-case per shard, `15.015 CU` total worst-case)

STRICT RULES:
  - ZERO CASMI reads.
  - ZERO Colab GPU allocations.
  - Writes ONLY under worktree `build/w13a2_shortlist/colab_batch/shards/` and
    `pipeline/results/track1_w13_light_shortlist/colab_batch_plan_6shards.json`.
"""
from __future__ import annotations

import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from clean.adducts import norm_adduct
from pipeline.isomer_rank import simulated
from pipeline.paths import OUT

WORK_OUT = OUT / "w13a2_shortlist"
COLAB_BATCH_DIR = WORK_OUT / "colab_batch"
SHARD_DIR = COLAB_BATCH_DIR / "shards"
RESULT_DIR = ROOT / "pipeline" / "results" / "track1_w13_light_shortlist"

N_SHARDS = 6
TIMEOUT_SECONDS = 3300  # MAX_TIMEOUT_SECONDS in pipeline/colab_client.py (55 min)
MAX_CU_PER_SHARD = 3.0  # L4 @ 3300s = 2.503 CU worst-case
L4_SIMS_PER_SEC = 100.0  # conservative FP32 (TF32=False) L4 GLACIER v2 throughput
L4_FLARE_SMILES_PER_SEC = 180.0  # conservative L4 FLARE v1+v2 throughput


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def estimate_glacier_sims_per_mol(cand_df: pd.DataFrame, spec_df: pd.DataFrame) -> dict[str, int]:
    """Estimate exact GLACIER v2 pos+neg simulation jobs per molecule for balanced sharding."""
    pos_e_by_mol: dict[str, set[float]] = {}
    neg_ae_by_mol: dict[str, set[tuple[str, float]]] = {}

    for mid, add_raw, ce_val in zip(
        spec_df["molecule_id"].tolist(),
        spec_df["adduct"].tolist(),
        spec_df["collision_energy_ev"].tolist(),
    ):
        a = norm_adduct(add_raw)
        if a is None:
            continue
        is_neg = a.endswith("-")
        if not is_neg:
            # pos mode = "mh", null_energy = "merge204060"
            plan = simulated.resolve_energy_plan(ce_val, null_policy="merge204060")
            s = pos_e_by_mol.setdefault(str(mid), set())
            for e, _w in plan:
                s.add(float(e))
        else:
            # neg mode = "adduct_energy", null_energy = "35ev"
            plan = simulated.resolve_energy_plan(ce_val, null_policy="35ev")
            s = neg_ae_by_mol.setdefault(str(mid), set())
            for e, _w in plan:
                s.add((a, float(e)))

    uniq_smi_per_mol = cand_df.groupby("molecule_id")["smiles"].nunique().to_dict()
    est: dict[str, int] = {}
    for mid, n_smi in uniq_smi_per_mol.items():
        n_pos = len(pos_e_by_mol.get(str(mid), ()))
        n_neg = len(neg_ae_by_mol.get(str(mid), ()))
        est[str(mid)] = int(n_smi) * (n_pos + n_neg)
    return est


def run_colab_plan(cand_path: Path, spec_path: Path, out_dir: Path, session: str) -> tuple[dict[str, Any], list[str]]:
    base_cmd = [
        sys.executable,
        "-I",
        str(ROOT / "pipeline" / "isomer_rank" / "colab_batch_score.py"),
        "--candidates", str(cand_path),
        "--spectra", str(spec_path),
        "--out", str(out_dir),
        "--profile", "wave_d_s4_t1a_v2_t1c",
        "--scorers", "glacier_v2,flare_v1,flare_v2,iceberg",
        "--gpu", "L4",
        "--fallback-gpu", "",
        "--timeout-seconds", str(TIMEOUT_SECONDS),
        "--max-cu-budget", str(MAX_CU_PER_SHARD),
        "--session", session,
    ]
    plan_cmd = [base_cmd[0], base_cmd[1], base_cmd[2], "--mode", "plan", *base_cmd[3:]]
    colab_cmd = [".venv/bin/python", "-I", "pipeline/isomer_rank/colab_batch_score.py", "--mode", "colab", *base_cmd[3:]]
    res = subprocess.run(plan_cmd, capture_output=True, text=True, check=True)
    txt = res.stdout.strip()
    start = txt.find("{")
    if start < 0:
        raise RuntimeError(f"Expected JSON from colab_batch_score.py --mode plan, got:\n{txt}")
    return json.loads(txt[start:]), colab_cmd


def main() -> int:
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    sup_path = COLAB_BATCH_DIR / "boundary_superset_global_k200.parquet"
    spec_path = COLAB_BATCH_DIR / "dev04_spectra.parquet"

    cand_df = pd.read_parquet(sup_path)
    spec_df = pd.read_parquet(spec_path)

    # Strict CASMI lock check
    for col_name, df_chk in (("candidates.molecule_id", cand_df), ("spectra.molecule_id", spec_df)):
        if df_chk["molecule_id"].astype(str).str.lower().str.contains("casmi").any():
            raise PermissionError(f"STRICT CASMI LOCK violated in {col_name}")

    est_sims = estimate_glacier_sims_per_mol(cand_df, spec_df)
    total_est_sims = sum(est_sims.values())
    log(f"Loaded superset: {len(cand_df):,} rows, {len(est_sims):,} mols, est GLACIER v2 sims={total_est_sims:,}")

    # Longest-Processing-Time (LPT) greedy bin packing across N_SHARDS by estimated GLACIER v2 sims
    sorted_mols = sorted(est_sims.items(), key=lambda kv: (-kv[1], kv[0]))
    shard_mols: list[list[str]] = [[] for _ in range(N_SHARDS)]
    shard_loads = [0] * N_SHARDS
    for mid, load in sorted_mols:
        best_s = int(np.argmin(shard_loads))
        shard_mols[best_s].append(mid)
        shard_loads[best_s] += load

    # Write shards & verify disjoint union
    shard_records: list[dict[str, Any]] = []
    seen_mols: set[str] = set()
    total_rows_written = 0

    for si in range(N_SHARDS):
        mset = set(shard_mols[si])
        assert not (seen_mols & mset), f"Shard {si} overlaps previous shards!"
        seen_mols.update(mset)

        sc = cand_df[cand_df["molecule_id"].isin(mset)].reset_index(drop=True)
        ss = spec_df[spec_df["molecule_id"].isin(mset)].reset_index(drop=True)
        total_rows_written += len(sc)

        c_out = SHARD_DIR / f"shard_{si}.parquet"
        s_out = SHARD_DIR / f"spectra_shard_{si}.parquet"
        sc.to_parquet(c_out, index=False)
        ss.to_parquet(s_out, index=False)

        score_out = SHARD_DIR / f"scores_shard_{si}"
        session_name = f"w13a2-shard-{si}"
        plan_json, colab_cmd = run_colab_plan(c_out, s_out, score_out, session_name)

        n_uniq_smi = int(sc["smiles"].nunique())
        est_g2_min = shard_loads[si] / L4_SIMS_PER_SEC / 60.0
        est_fl_min = n_uniq_smi / L4_FLARE_SMILES_PER_SEC / 60.0
        est_total_min = est_g2_min + est_fl_min + 2.0  # +2 min overhead/ICEBERG

        shard_records.append({
            "shard_id": si,
            "session": session_name,
            "candidates_parquet": str(c_out),
            "spectra_parquet": str(s_out),
            "scores_out_dir": str(score_out),
            "n_molecules": len(mset),
            "n_rows": int(len(sc)),
            "n_unique_smiles": n_uniq_smi,
            "est_glacier_v2_sims": int(shard_loads[si]),
            "est_l4_minutes": round(est_total_min, 1),
            "fits_3300s_timeout": est_total_min <= 45.0,
            "colab_cmd": shlex.join(colab_cmd),
            "plan": plan_json,
        })
        log(
            f"  shard_{si}: mols={len(mset):>3}, rows={len(sc):>6,}, uniq_smi={n_uniq_smi:>6,}, "
            f"est_g2_sims={shard_loads[si]:>7,}, est_L4={est_total_min:4.1f} min, "
            f"worst_cu={plan_json['cu_budget']['worst_case_cu']}"
        )

    assert total_rows_written == len(cand_df), f"Row mismatch: {total_rows_written} != {len(cand_df)}"
    assert len(seen_mols) == len(est_sims), f"Molecule mismatch: {len(seen_mols)} != {len(est_sims)}"

    total_worst_cu = round(sum(r["plan"]["cu_budget"]["worst_case_cu"] for r in shard_records), 3)
    total_expected_cu = round(sum(r["est_l4_minutes"] / 60.0 * 2.73 for r in shard_records), 2)

    out_bundle = {
        "schema_version": "w13a2_colab_batch_plan_6shards/v1",
        "n_shards": N_SHARDS,
        "gpu": "L4",
        "fallback_gpu": "",
        "timeout_seconds": TIMEOUT_SECONDS,
        "max_cu_per_shard": MAX_CU_PER_SHARD,
        "total_rows": int(total_rows_written),
        "total_molecules": int(len(seen_mols)),
        "total_est_glacier_v2_sims": int(total_est_sims),
        "total_worst_case_cu": total_worst_cu,
        "total_expected_cu": total_expected_cu,
        "all_shards_within_budget": all(r["plan"]["cu_budget"]["within_budget"] for r in shard_records),
        "all_shards_fit_timeout": all(r["fits_3300s_timeout"] for r in shard_records),
        "all_shards_zero_cu_dry_run": all(r["plan"]["zero_cu_dry_run"] for r in shard_records),
        "shards": shard_records,
    }
    out_json = RESULT_DIR / "colab_batch_plan_6shards.json"
    out_json.write_text(json.dumps(out_bundle, indent=2) + "\n")
    log(
        f"Wrote {out_json} (total_rows={total_rows_written:,}, "
        f"total_expected_cu={total_expected_cu}, total_worst_case_cu={total_worst_cu})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
