"""Prepare 0-CU `colab_batch_score.py --mode plan` bundles for W12 #59 Stage-2 neural scoring.

Splits the 13,002 uncached `(molecule_id, key, smiles)` pairs from
`build/w12_coconut_glacier_parents/dev04_pos_stage1_candidates.parquet`
(full `mc >= 0.60`, `unprom_all` superset covering all 64 disjoint hits across dev04)
into per-dataset parquets and runs `colab_batch_score.py --mode plan` (0-CU dry run;
NEVER invokes `colab` CLI; strict CASMI lock enforced).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.paths import OUT

OUT_DIR = Path(__file__).resolve().parent
WORK_OUT = OUT / "w12_coconut_glacier_parents"
STAGE1_PQ = WORK_OUT / "dev04_pos_stage1_candidates.parquet"
PLAN_DIR = WORK_OUT / "stage2_plan"
DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    df = pd.read_parquet(STAGE1_PQ)
    unc = df[~df["in_stage2_cache"]].copy()
    PLAN_DIR.mkdir(parents=True, exist_ok=True)

    plans: dict[str, Any] = {}
    commands: list[str] = []
    total_uncached = 0
    for i, ds in enumerate(DATASETS, start=1):
        CBS.enforce_casmi_lock(dataset=ds)
        sub = (
            unc[unc["dataset"] == ds][["molecule_id", "key", "smiles"]]
            .drop_duplicates(subset=["molecule_id", "key"])
            .sort_values(["molecule_id", "key"])
            .reset_index(drop=True)
        )
        cand_pq = PLAN_DIR / f"{ds}_uncached_candidates.parquet"
        pq.write_table(pa.Table.from_pandas(sub, preserve_index=False), cand_pq, compression="zstd")
        out_ds = WORK_OUT / "stage2_scores" / ds
        session = f"w12-59-s2-{i}"
        plan = CBS.build_plan(
            candidates_path=cand_pq,
            out_dir=out_ds,
            dataset=ds,
            view="up_to_3_spectra",
            profile="wave_d_s4",
            scorers_sel=CBS.DEFAULT_SCORERS,
            session=session,
            gpu="L4",
            fallback_gpu="T4,A100",
            timeout_seconds=1800,
            max_cu_budget=6.0,
            max_active_sessions=6,
        )
        total_uncached += int(len(sub))
        cmd = (
            f".venv/bin/python -I pipeline/isomer_rank/colab_batch_score.py --mode colab "
            f"--candidates {cand_pq} --dataset {ds} --out {out_ds} "
            f"--profile wave_d_s4 --session {session} --gpu L4 --fallback-gpu T4,A100 "
            f"--timeout-seconds 1800 --max-cu-budget 6.0 --max-active-sessions 6"
        )
        commands.append(cmd)
        plans[ds] = {
            "n_uncached_pairs": int(len(sub)),
            "n_unique_smiles": int(sub["smiles"].nunique()),
            "n_unique_molecules": int(sub["molecule_id"].nunique()),
            "candidates_parquet": str(cand_pq),
            "candidates_sha256": _sha256(cand_pq),
            "out_dir": str(out_ds),
            "session": session,
            "coordinator_cmd": cmd,
            "plan": plan,
        }
        print(
            f"  [{ds}] pairs={len(sub):5d}, mols={sub['molecule_id'].nunique():4d}, "
            f"unique_smiles={sub['smiles'].nunique():5d}, cu_budget={plan['cu_budget']}",
            flush=True,
        )

    out_json = OUT_DIR / "stage2_colab_plans.json"
    summary = {
        "title": "W12 #59 Stage-2 Colab Batch Score Plans (0-CU Dry Run)",
        "total_uncached_pairs": total_uncached,
        "casmi_files_read": 0,
        "datasets": plans,
        "coordinator_commands": commands,
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} (total_uncached_pairs={total_uncached})", flush=True)


if __name__ == "__main__":
    main()
