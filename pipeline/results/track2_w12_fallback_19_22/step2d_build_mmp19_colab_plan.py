"""Step 2d (0-CU): Build `colab_batch_score.py --mode plan` for `#19` (`mmp_edit` v2)
uncached isolated-fallback Stage-2 pairs across `dev04`, plus combined `#19 + #22`
uncached pair audit (excluding pairs already scored in `rescue22_stage2/out/scores.parquet`).

Zero GPU allocation, zero CASMI reads, zero writes to main/build/.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.paths import INPUTS, OUT

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "track2_w12_fallback_19_22"
OUT_19 = WORK_DIR / "mmp19_fallback"
S2_22 = WORK_DIR / "rescue22_stage2" / "out" / "scores.parquet"
S2_19 = WORK_DIR / "mmp19_stage2"
PLAN_DIR = S2_19 / "colab_plan"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    t0 = time.time()
    S2_19.mkdir(parents=True, exist_ok=True)
    PLAN_DIR.mkdir(parents=True, exist_ok=True)

    already_22: set[tuple[str, str]] = set()
    if S2_22.is_file():
        t22 = pq.read_table(S2_22, columns=["molecule_id", "key"])
        already_22 = set(zip(t22["molecule_id"].to_pylist(), t22["key"].to_pylist()))

    dfs, sparts = [], []
    by_ds = {}
    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        df = pd.read_parquet(OUT_19 / f"{ds}_uncached_pairs.parquet")
        if len(df) == 0:
            by_ds[ds] = 0
            continue
        # Exclude any pair already scored in #22 local CPU run
        mask_new = [
            (str(m), str(k)) not in already_22
            for m, k in zip(df["molecule_id"].astype(str), df["key"].astype(str))
        ]
        df = df.loc[mask_new].reset_index(drop=True)
        by_ds[ds] = int(len(df))
        if len(df) == 0:
            continue
        df["dataset"] = ds
        dfs.append(df)
        mids = sorted(df["molecule_id"].astype(str).unique().tolist())
        sp = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        CBS.enforce_casmi_lock(dataset=ds, spectra_path=sp)
        sparts.append(pq.read_table(sp, filters=[("molecule_id", "in", mids)]))

    cand = pd.concat(dfs, ignore_index=True).sort_values(["molecule_id", "key"], kind="mergesort").reset_index(drop=True)
    cand_p = S2_19 / "candidates.parquet"
    spec_p = S2_19 / "spectra.parquet"
    pq.write_table(pa.Table.from_pandas(cand[["molecule_id", "key", "smiles"]], preserve_index=False), cand_p, compression="zstd")
    pq.write_table(pa.concat_tables(sparts, promote_options="default"), spec_p, compression="zstd")

    # Run colab_batch_score.py --mode plan (0 CU dry run)
    out_dir = S2_19 / "out"
    py = str(ROOT / ".venv" / "bin" / "python")
    cmd = [
        py, "-I", str(ROOT / "pipeline" / "isomer_rank" / "colab_batch_score.py"),
        "--mode", "plan",
        "--candidates", str(cand_p),
        "--spectra", str(spec_p),
        "--out", str(out_dir),
        "--profile", "wave_d_s4_t1a",
        "--scorers", "ens4,glacier_v2,flare_v1,flare_v2,iceberg",
        "--gpu", "A100",
        "--session", "w12-mmp19-fb-s2",
        "--timeout-seconds", "1500",
        "--max-cu-budget", "6.0",
        "--max-active-sessions", "6",
        "--no-local-stores",
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    plan_json = json.loads(res.stdout)
    (PLAN_DIR / "plan.json").write_text(json.dumps(plan_json, indent=2) + "\n", encoding="utf-8")

    summary = {
        "n_pairs_to_score": int(len(cand)),
        "n_molecules": int(cand["molecule_id"].nunique()),
        "n_unique_smiles": int(cand["smiles"].nunique()),
        "by_dataset": by_ds,
        "candidates_path": str(cand_p),
        "candidates_sha256": _sha256(cand_p),
        "spectra_path": str(spec_p),
        "spectra_sha256": _sha256(spec_p),
        "out_dir": str(out_dir),
        "plan_path": str(PLAN_DIR / "plan.json"),
        "within_budget": plan_json.get("within_budget"),
        "estimated_cu": plan_json.get("estimated_cu"),
        "casmi_files_read": 0,
        "coordinator_command": (
            f".venv/bin/python -I pipeline/isomer_rank/colab_batch_score.py --mode colab "
            f"--candidates {cand_p} --spectra {spec_p} --out {out_dir} --profile wave_d_s4_t1a "
            f"--scorers ens4,glacier_v2,flare_v1,flare_v2,iceberg --gpu A100 --session w12-mmp19-fb-s2 "
            f"--timeout-seconds 1500 --max-cu-budget 6.0 --max-active-sessions 6 --no-local-stores"
        ),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    DC._atomic_write_json(RES_DIR / "step2d_mmp19_colab_plan.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
