"""The Modal app for the ranker's training runs (docs/rankers/class2_ranker_plan.md, "Modal"). Every ranker checkpoint
from E0 to final30B75 was trained with it on one A100 (results/ranker/README.md). The commands to populate the volume
and launch a preset are in ranker/README.md; fetching from the volume for a new machine is in
docs/workflows/cloud_bootstrap.md.

Layout on the volume (`/vol`): combined.parquet (the cleaned library), pool.parquet (the candidate pool),
ssl_model.ckpt (DreaMS), fingerprints/ (the caches, created by the runs), checkpoints/<run>/, results/<run>.json,
benchmark/ (tier{1,2}_queries.parquet, tier{1,2}_answers.parquet and key_cache.parquet for scoring on Modal). The
code is mounted from this repository at container start (the ranker, clean, predict and benchmark packages).

  modal run ranker/modal_app.py --preset E0            # one A100, writes /vol/checkpoints/E0 and /vol/results/E0.json
  modal run ranker/modal_app.py --preset E0 --smoke    # the smoke configuration, on the GPU
  modal run ranker/modal_app.py --preset E0 --score --tier 1   # scores /vol/checkpoints/E0/best.pt on a CPU container
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
APP_NAME = "mass-spec-ranker"
GPU = os.environ.get("RANKER_GPU", "A100")  # the training GPU; the experiments run on the default A100 (docs/handoff/ranker_runs_handoff.md)
VOLUME_NAME = "mass-spec-ranker-data"
VOL = "/vol"
CODE = "/root/mass-spec"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install_from_pyproject(str(ROOT / "pyproject.toml"))
    .add_local_dir(str(ROOT / "ranker"), f"{CODE}/ranker")
    .add_local_dir(str(ROOT / "clean"), f"{CODE}/clean")
    .add_local_dir(str(ROOT / "predict"), f"{CODE}/predict")
    .add_local_dir(str(ROOT / "benchmark"), f"{CODE}/benchmark")
)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)  # created by hand: `modal volume create mass-spec-ranker-data`
app = modal.App(APP_NAME, image=image)


def _paths(preset: str) -> dict:
    """Config overrides pointing every input and output at the volume."""
    return {"library": f"{VOL}/combined.parquet", "pool": f"{VOL}/pool.parquet", "dreams_checkpoint": f"{VOL}/ssl_model.ckpt",
            "fingerprints_dir": f"{VOL}/fingerprints", "checkpoints_dir": f"{VOL}/checkpoints", "results_dir": f"{VOL}/results",
            "pool_cache_dir": VOL, "exclude_keys": f"{CODE}/benchmark/frozen/exclude_keys.txt", "device": "cuda", "processes": 16}


@app.function(gpu=GPU, volumes={VOL: volume}, timeout=24 * 3600, memory=96 * 1024, cpu=16)
def train_preset(preset: str, smoke: bool = False, overrides: dict | None = None) -> dict:
    import sys
    sys.path.insert(0, CODE)
    from ranker.train import make_config, train
    cfg = make_config(preset, smoke, **_paths(preset), **(overrides or {}))
    record = train(cfg)
    volume.commit()
    return {"run": record["run"], "best": record["best"], "elapsed_s": record["elapsed_s"]}


@app.function(volumes={VOL: volume}, timeout=6 * 3600, memory=64 * 1024, cpu=16)
def score_run(run: str, tier: int = 1, pool_tiers: str = "A") -> dict:
    """score.py on a CPU container; the benchmark's derived tables must be on the volume under benchmark/."""
    import sys
    sys.path.insert(0, CODE)
    import benchmark
    import ranker
    import ranker.score as S
    benchmark.BUILD = ranker.BENCHMARK_BUILD = S.BENCHMARK_BUILD = Path(f"{VOL}/benchmark")
    benchmark.RESULTS = Path(f"{VOL}/results/benchmark")
    ranker.BUILD = S.BUILD = Path(VOL)
    ranker.RESULTS = S.RESULTS = Path(f"{VOL}/results")
    ranker.FINGERPRINTS = S.FINGERPRINTS = Path(f"{VOL}/fingerprints")
    import benchmark.run as R
    import benchmark.scorer as SC
    R.RESULTS, R.BUILD, SC.BUILD, SC.KEY_CACHE = benchmark.RESULTS, benchmark.BUILD, benchmark.BUILD, benchmark.BUILD / "key_cache.parquet"
    rec = S.score(tier, "class2", f"{VOL}/checkpoints/{run}/best.pt", pool_tiers=pool_tiers, pool_path=f"{VOL}/pool.parquet", device="cpu", processes=16)
    volume.commit()
    return rec.get("benchmark", {})


@app.local_entrypoint()
def main(preset: str = "E0", smoke: bool = False, score: bool = False, tier: int = 1, run: str = "", overrides: str = ""):
    if score:
        print(json.dumps(score_run.remote(run or preset, tier), indent=1))
    else:
        print(json.dumps(train_preset.remote(preset, smoke, json.loads(overrides) if overrides else None), indent=1))
