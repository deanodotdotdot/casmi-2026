"""Sharded scoring parity (CPU, 0 CU): the remote scorer with `--shard-jobs 3000` (4 shards, per-shard unit remap,
column trim) must give the same z as one shard, for checkpoint 0 of the benchmark bundle.

    .venv/bin/python -I pipeline/results/w16_reach_ana_ma1a/check_shard_parity.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.orth_anacross import scoring as SC  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w16_reach_ana_ma1a import colab_score_anacross as CS  # noqa: E402
from pipeline.results.w16_reach_ana_ma1a import score_reach_anacross as SRA  # noqa: E402

PACK = OUT / "w16_reach_ana_ma1a" / "ana_packs" / "bench2"


def main() -> int:
    bundle = PACK / "sample_bundle.npz"
    ident = SC.bundle_identity(bundle)
    dig, ju = ident["bundle_digest"], ident["job_units"]
    out = PACK / "z_shard_check"
    shutil.rmtree(out, ignore_errors=True)
    CS.remote_main([bundle], [Path(SRA.CKPTS[0])], out, batch_units=512, workers=0, shard_jobs=3000, blind_jobs=500, threads=6)
    z_sh = SRA.load_z(sorted(out.glob(f"{dig[:16]}_ck0_*.npz")), dig, len(ju), ju.shape[1])
    z_1 = SRA.load_z(sorted((PACK / "sample_z_local").glob(f"{dig[:16]}_ck0_*.npz")), dig, len(ju), ju.shape[1])
    both = np.isfinite(z_sh) & np.isfinite(z_1)
    meta = json.loads((out / "meta.json").read_text())
    rec = {"bundle_digest": dig, "jobs": int(len(ju)), "shards": len(list(out.glob("*_ck0_*.npz"))),
           "nan_pattern_equal": bool(np.array_equal(np.isfinite(z_sh), np.isfinite(z_1))),
           "max_abs_diff": float(np.max(np.abs(z_sh[both] - z_1[both]))) if both.any() else None,
           "blind_max_abs": meta["bundles"][0]["blind_max_abs"]}
    (Path(__file__).resolve().parent / "shard_parity.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
