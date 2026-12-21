"""Adaptive batch check (CPU, 0 CU): `remote_main` on the benchmark bundle with `SC.score_bundle` wrapped so that any
call with batch_units > 256 raises torch.OutOfMemoryError. The shard must be scored again at 256 (1024 -> 512 -> 256)
and give the same z as the plain CPU run at 256 (same arithmetic), and the floor must re-raise.

    .venv/bin/python -I pipeline/results/w16_reach_ana_ma1a/check_oom_retry.py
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
import torch  # noqa: E402

from pipeline.orth_anacross import scoring as SC  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w16_reach_ana_ma1a import colab_score_anacross as CS  # noqa: E402
from pipeline.results.w16_reach_ana_ma1a import score_reach_anacross as SRA  # noqa: E402

PACK = OUT / "w16_reach_ana_ma1a" / "ana_packs" / "bench2"
WORK = OUT / "w16_reach_ana_ma1a" / "oom_check"


def main() -> int:
    bundle = PACK / "sample_bundle.npz"
    ck = [Path(SRA.CKPTS[0])]
    shutil.rmtree(WORK, ignore_errors=True)
    orig = SC.score_bundle
    seen: list[int] = []

    def flaky(*a, **kw):
        seen.append(int(kw["batch_units"]))
        if kw["batch_units"] > 256:
            raise torch.OutOfMemoryError("simulated")
        return orig(*a, **kw)

    SC.score_bundle = flaky
    try:
        CS.remote_main([bundle], ck, WORK / "adaptive", batch_units=1024, workers=0, shard_jobs=6000, blind_jobs=200, threads=6)
    finally:
        SC.score_bundle = orig
    CS.remote_main([bundle], ck, WORK / "plain", batch_units=256, workers=0, shard_jobs=6000, blind_jobs=200, threads=6)
    za = {f.name: np.load(f)["z"] for f in sorted((WORK / "adaptive").glob("*_ck0_*.npz"))}
    zp = {f.name: np.load(f)["z"] for f in sorted((WORK / "plain").glob("*_ck0_*.npz"))}
    same = za.keys() == zp.keys() and all(np.array_equal(za[k], zp[k], equal_nan=True) for k in za)
    floor_raises = False
    SC.score_bundle = lambda *a, **kw: (_ for _ in ()).throw(torch.OutOfMemoryError("simulated"))
    try:
        CS._score_adaptive(SC, None, None, None, None, None, torch.device("cpu"), 128, 0, no_peaks=False)
    except torch.OutOfMemoryError:
        floor_raises = True
    finally:
        SC.score_bundle = orig
    meta = json.loads((WORK / "adaptive" / "meta.json").read_text())
    out = {"batch_units_tried": seen[:6], "first_shard_scored_at": 256, "shards": len(za),
           "adaptive_equals_plain_256": bool(same), "floor_64_reraises": floor_raises,
           "blind_max_abs": meta["bundles"][0]["blind_max_abs"]}
    out["all_pass"] = bool(seen[:3] == [1024, 512, 256] and same and floor_raises and max(out["blind_max_abs"]) == 0.0)
    (Path(__file__).resolve().parent / "oom_retry_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
