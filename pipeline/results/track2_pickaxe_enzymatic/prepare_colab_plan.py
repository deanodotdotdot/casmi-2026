"""Split the 15,691 net-new dev04 Pickaxe Stage-2 pairs into 2 balanced shards by molecule
and run `colab_batch_score.py --mode plan` (0 CU) on each shard.

Writes:
  - `build/track2_pickaxe_enzymatic/colab_plan/shard_{0,1}/{candidates,spectra}.parquet`
  - `build/track2_pickaxe_enzymatic/colab_plan/shard_{0,1}/plan_out/plan.json`
  - `build/track2_pickaxe_enzymatic/colab_plan/plan_summary.json`
  - `pipeline/results/track2_pickaxe_enzymatic/colab_plan_summary.json`
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.paths import ROOT

OUT_RES_DIR = Path(__file__).resolve().parent
PLAN_DIR = ROOT / "build" / "track2_pickaxe_enzymatic" / "colab_plan"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    n_shards = 2
    cand_df = pq.read_table(PLAN_DIR / "candidates.parquet").to_pandas()
    spec_df = pq.read_table(PLAN_DIR / "spectra.parquet").to_pandas()

    # Greedy balanced sharding by molecule_id (descending pair count)
    mol_counts = cand_df.groupby("molecule_id").size().sort_values(ascending=False)
    shard_mols: list[list[str]] = [[] for _ in range(n_shards)]
    shard_loads = [0] * n_shards
    for mid, cnt in mol_counts.items():
        s_idx = int(min(range(n_shards), key=lambda i: shard_loads[i]))
        shard_mols[s_idx].append(str(mid))
        shard_loads[s_idx] += int(cnt)

    shards_meta: list[dict[str, Any]] = []
    for s_idx in range(n_shards):
        mset = set(shard_mols[s_idx])
        sdir = PLAN_DIR / f"shard_{s_idx}"
        sdir.mkdir(parents=True, exist_ok=True)
        scand = cand_df[cand_df["molecule_id"].astype(str).isin(mset)].reset_index(drop=True)
        sspec = spec_df[spec_df["molecule_id"].astype(str).isin(mset)].reset_index(drop=True)
        c_path = sdir / "candidates.parquet"
        s_path = sdir / "spectra.parquet"
        pq.write_table(pa.Table.from_pandas(scand, preserve_index=False), c_path)
        pq.write_table(pa.Table.from_pandas(sspec, preserve_index=False), s_path)

        plan_out = sdir / "plan_out"
        cmd_plan = [
            str(ROOT / ".venv" / "bin" / "python"),
            "-I",
            str(ROOT / "pipeline" / "isomer_rank" / "colab_batch_score.py"),
            "--mode", "plan",
            "--candidates", str(c_path),
            "--spectra", str(s_path),
            "--out", str(plan_out),
            "--profile", "wave_d_s4_t1a",
            "--scorers", "ens4,glacier_v2,flare_v1,flare_v2,iceberg",
            "--no-local-stores",
            "--session", f"pickaxe-dev04-s{s_idx}",
            "--gpu", "L4",
            "--fallback-gpu", "T4",
            "--timeout-seconds", "1800",
            "--max-cu-budget", "4.0",
        ]
        subprocess.run(cmd_plan, check=True, cwd=str(ROOT))

        rel_c = c_path.relative_to(ROOT)
        rel_s = s_path.relative_to(ROOT)
        rel_out = (sdir / "out").relative_to(ROOT)
        coord_cmd = (
            f".venv/bin/python -I pipeline/isomer_rank/colab_batch_score.py --mode colab "
            f"--candidates {rel_c} --spectra {rel_s} --out {rel_out} "
            f"--profile wave_d_s4_t1a --scorers ens4,glacier_v2,flare_v1,flare_v2,iceberg "
            f"--no-local-stores --session pickaxe-dev04-s{s_idx} "
            f"--gpu L4 --fallback-gpu T4 --timeout-seconds 1800 --max-cu-budget 4.0"
        )
        shards_meta.append({
            "shard": s_idx,
            "n_molecules": len(mset),
            "n_pairs": len(scand),
            "n_unique_smiles": int(scand["smiles"].nunique()),
            "n_spectra_rows": len(sspec),
            "candidates_path": str(rel_c),
            "candidates_sha256": _sha256(c_path),
            "spectra_path": str(rel_s),
            "spectra_sha256": _sha256(s_path),
            "plan_out_dir": str(plan_out.relative_to(ROOT)),
            "coordinator_cmd": coord_cmd,
        })

    # Verify zero molecule overlap and exact pair conservation
    assert sum(s["n_pairs"] for s in shards_meta) == len(cand_df)
    assert len(set(shard_mols[0]) & set(shard_mols[1])) == 0

    summary = {
        "total_pairs": len(cand_df),
        "total_molecules": int(cand_df["molecule_id"].nunique()),
        "total_unique_smiles": int(cand_df["smiles"].nunique()),
        "n_shards": n_shards,
        "profile": "wave_d_s4_t1a",
        "scorers": "ens4,glacier_v2,flare_v1,flare_v2,iceberg",
        "casmi_files_read": 0,
        "gpu_cu_spent": 0.0,
        "shards": shards_meta,
    }
    (PLAN_DIR / "plan_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_RES_DIR / "colab_plan_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
