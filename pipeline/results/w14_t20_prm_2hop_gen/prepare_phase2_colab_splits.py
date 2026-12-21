"""Split `pairs_to_score.parquet` per dataset and emit pinned `colab_batch_score.py` commands (0 CU).

Usage:
  .venv/bin/python -I pipeline/results/w14_t20_prm_2hop_gen/prepare_phase2_colab_splits.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.colab_client import APPROX_CU_PER_HR
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.paths import OUT

WORK_BUILD_DIR = OUT / "w14_t20_prm_2hop_gen"
PROFILE = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1"
SESSION_SHORT = {
    "gnps_timstof_stress": "w14-t20-gnps",
    "enveda_natural_products": "w14-t20-enveda",
    "timsbench_plant_standards": "w14-t20-timsbench",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    pairs_pq = WORK_BUILD_DIR / "pairs_to_score.parquet"
    if not pairs_pq.is_file():
        raise FileNotFoundError(f"Missing {pairs_pq}; run run_phase1_killtest.py first.")

    df = pq.read_table(pairs_pq).to_pandas()
    manifest_df, _ = BAD.build_timstof_np_expanded_manifest()
    dev_df = BAD.filter_manifest_by_split(manifest_df, split="dev_2_3")
    dev_pairs = {
        (str(r.dataset), str(r.molecule_id))
        for r in dev_df[dev_df["in_primary_pool"]].itertuples(index=False)
    }

    sealed_rows = sum(1 for r in df.itertuples(index=False) if (str(r.dataset), str(r.molecule_id)) not in dev_pairs)
    assert sealed_rows == 0, f"Found {sealed_rows} non-dev_2_3 rows in {pairs_pq}!"

    l4_rate = float(APPROX_CU_PER_HR["L4"])
    summary = {
        "pairs_parquet": str(pairs_pq),
        "pairs_sha256": _sha256(pairs_pq),
        "n_total_pairs": int(len(df)),
        "sealed_1_3_rows": int(sealed_rows),
        "l4_cu_per_hr": l4_rate,
        "datasets": {},
    }

    for ds_name, grp in df.groupby("dataset", sort=True):
        ds = str(ds_name)
        out_pq = WORK_BUILD_DIR / f"pairs_{ds}.parquet"
        pq.write_table(pa.Table.from_pandas(grp.reset_index(drop=True), preserve_index=False), out_pq)
        sess = SESSION_SHORT.get(ds, f"w14-t20-{ds[:10]}")
        out_scores = WORK_BUILD_DIR / f"stage2_{ds}"
        n_ds = int(len(grp))
        proj_min = round(max(2.0, n_ds / 220.0 + 3.5), 1)
        cmd = (
            f".venv/bin/python -I pipeline/isomer_rank/colab_batch_score.py "
            f"--mode colab --candidates {out_pq} --dataset {ds} --out {out_scores} "
            f"--profile {PROFILE} --gpu L4 --fallback-gpu T4 "
            f"--timeout-seconds 2600 --stall-timeout-seconds 600 --max-cu-budget 2.0 "
            f"-s {sess}"
        )
        summary["datasets"][ds] = {
            "parquet": str(out_pq),
            "sha256": _sha256(out_pq),
            "n_pairs": n_ds,
            "projected_l4_minutes": proj_min,
            "projected_cu": round(proj_min / 60.0 * l4_rate, 2),
            "colab_command": cmd,
        }

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
